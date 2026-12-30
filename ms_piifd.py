from __future__ import annotations
import time
from dataclasses import dataclass, asdict
from typing import Dict, List, Optional, Tuple
import cv2
import numpy as np


# === ZADANIE 1 & 2: Konfiguracja i wynik pipeline'u MS-PIIFD ===
@dataclass
class MSPIIFDConfig:
    n_octaves: int = 3
    n_layers: int = 2
    g_resize: float = 2.0
    g_sigma: float = 1.6
    harris_scale: int = 6
    harris_k: float = 0.04
    harris_thresh: float = 0.0
    nms_radius: int = 2
    n_points: int = 1000
    patch_size: int = 40
    nbs: int = 4
    nbo: int = 8
    int_flag: int = 1
    rot_flag: int = 1
    scl_flag: int = 0
    ori_peak_ratio: float = 0.8
    max_ratio: float = 0.92
    mutual_check: bool = False
    fsc_error: float = 5.0
    fsc_iters: int = 1200
    fsc_repeats: int = 2
    transform_model: str = "affine"   # rigid | similarity | affine | projective | tps
    tps_reg: float = 1e-2
    use_gradient_input: bool = False  # Zadanie 3: tryb gradientowy dla trudnych RGB+IR
    random_seed: int = 42

    def to_dict(self) -> Dict:
        return asdict(self)


@dataclass
class TPSModel:
    ctrl_src: np.ndarray
    weights: np.ndarray
    reg: float = 1e-2

    def transform_points(self, pts: np.ndarray) -> np.ndarray:
        pts = np.atleast_2d(np.asarray(pts, dtype=np.float64))
        K = _tps_kernel(pts, self.ctrl_src)
        return np.hstack([K, np.ones((len(pts), 1)), pts]) @ self.weights


@dataclass
class RegistrationResult:
    config: MSPIIFDConfig
    success: bool
    transform_model: str
    matrix_m2f: np.ndarray
    matrix_f2m: np.ndarray
    tps_m2f: Optional[TPSModel]
    tps_f2m: Optional[TPSModel]
    registered_image: np.ndarray
    registered_mask: np.ndarray
    valid_overlap_mask: np.ndarray
    keypoints_fixed: np.ndarray
    keypoints_moving: np.ndarray
    inliers_fixed: np.ndarray
    inliers_moving: np.ndarray
    best_octaves: Tuple[int, int]
    elapsed_seconds: float
    message: str = "OK"


# === ETAP 1: Preprocessing (jawny zamiennik Preproscessing.p / Readimage.p) ===
def to_gray_f64(img: np.ndarray) -> np.ndarray:
    a = np.asarray(img, dtype=np.float64)
    g = (0.299 * a[:, :, 0] + 0.587 * a[:, :, 1] + 0.114 * a[:, :, 2]) if a.ndim == 3 else a
    if g.max() > 1.0 + 1e-6:
        g = g / 255.0
    elif g.max() > g.min():
        g = (g - g.min()) / (g.max() - g.min())
    return np.clip(g, 0.0, 1.0)


def grad_mag_image(img: np.ndarray) -> np.ndarray:
    g = to_gray_f64(img).astype(np.float32)
    gx = cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3, borderType=cv2.BORDER_REPLICATE)
    gy = cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=3, borderType=cv2.BORDER_REPLICATE)
    mag = np.sqrt(gx * gx + gy * gy).astype(np.float64)
    p99 = float(np.percentile(mag, 99.5))
    return np.clip(mag / p99, 0.0, 1.0) if p99 > 1e-8 else mag


def preprocess_image(img: np.ndarray, mask: Optional[np.ndarray] = None, use_grad: bool = False) -> Tuple[np.ndarray, np.ndarray]:
    g = grad_mag_image(img) if use_grad else to_gray_f64(img)
    vm = np.ones(g.shape, dtype=bool) if mask is None else np.asarray(mask, dtype=bool)
    vals = g[vm]
    if vals.size and vals.max() - vals.min() > 1e-8:
        g = np.clip((g - vals.min()) / (vals.max() - vals.min()), 0.0, 1.0)
    return g * vm, vm


# === ETAP 2-3: Detekcja Harrisa + LNMS + odrzucanie brzegów (Detect_Harris_Points.m) ===
def detect_harris_points(img: np.ndarray, valid_mask: np.ndarray, cfg: MSPIIFDConfig, radius: int) -> np.ndarray:
    I = img.astype(np.float64) - float(np.min(img))
    m_val = float(np.mean(I))
    if m_val <= 1e-8:
        return np.zeros((0, 3), dtype=np.float64)
    I32 = ((I / m_val / 2.0) * 255.0).astype(np.float32)
    gx = cv2.Sobel(I32, cv2.CV_32F, 1, 0, ksize=3, borderType=cv2.BORDER_REPLICATE)
    gy = cv2.Sobel(I32, cv2.CV_32F, 0, 1, ksize=3, borderType=cv2.BORDER_REPLICATE)
    ks, sig = max(3, int(cfg.harris_scale) * 2 + 1), max(1.0, cfg.harris_scale / 3.0)
    gxx = cv2.GaussianBlur(gx * gx, (ks, ks), sig, borderType=cv2.BORDER_REPLICATE)
    gyy = cv2.GaussianBlur(gy * gy, (ks, ks), sig, borderType=cv2.BORDER_REPLICATE)
    gxy = cv2.GaussianBlur(gx * gy, (ks, ks), sig, borderType=cv2.BORDER_REPLICATE)
    resp = (gxx * gyy - gxy * gxy) - cfg.harris_k * (gxx + gyy) ** 2

    rad = max(1, int(radius))
    peaks = (resp == cv2.dilate(resp, np.ones((2 * rad + 1, 2 * rad + 1), np.uint8))) & (resp > max(0.0, cfg.harris_thresh))
    m = max(int(cfg.harris_scale), int(round(cfg.g_resize ** max(0, cfg.n_octaves - 2))), 1)
    msk = valid_mask.astype(np.uint8)
    if 2 * m >= min(msk.shape):
        return np.zeros((0, 3), dtype=np.float64)
    msk[:m, :] = msk[-m:, :] = msk[:, :m] = msk[:, -m:] = 0
    eroded = cv2.erode(msk, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * m + 1, 2 * m + 1))) > 0
    ys, xs = np.nonzero(peaks & eroded)
    if len(xs) < 4:
        return np.zeros((0, 3), dtype=np.float64)
    vals = resp[ys, xs].astype(np.float64)
    order = np.argsort(-vals)[: cfg.n_points]
    return np.column_stack([xs[order], ys[order], vals[order]]).astype(np.float64)


# === ETAP 4: Average_Squared_Grad, Main_Orientation, PIIFD_Descriptor ===
def average_squared_grad(I: np.ndarray, scale: int, int_flag: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    I32 = I.astype(np.float32)
    gx = cv2.Sobel(I32, cv2.CV_32F, 1, 0, ksize=3, borderType=cv2.BORDER_REPLICATE).astype(np.float64)
    gy = cv2.Sobel(I32, cv2.CV_32F, 0, 1, ksize=3, borderType=cv2.BORDER_REPLICATE).astype(np.float64)
    mag = np.ones_like(gx) if int_flag else np.sqrt(gx * gx + gy * gy)
    ang = np.mod(np.arctan2(gy, gx), np.pi)
    ks = max(3, int(scale) | 1)
    sig = max(0.5, scale / 6.0)
    gxx = cv2.GaussianBlur((gx * gx).astype(np.float32), (ks, ks), sig, borderType=cv2.BORDER_REPLICATE)
    gyy = cv2.GaussianBlur((gy * gy).astype(np.float32), (ks, ks), sig, borderType=cv2.BORDER_REPLICATE)
    gxy = cv2.GaussianBlur((gx * gy).astype(np.float32), (ks, ks), sig, borderType=cv2.BORDER_REPLICATE)
    theta = np.mod(np.arctan2(2.0 * gxy, gxx - gyy) / 2.0 + np.pi / 2.0, np.pi).astype(np.float64)
    return mag, ang, theta


def main_orientation(kps: np.ndarray, mag: np.ndarray, theta: np.ndarray, W: int, nbo: int, peak_ratio: float) -> np.ndarray:
    if len(kps) == 0:
        return np.zeros((0, 5), dtype=np.float64)
    h, w_img = theta.shape
    c = np.arange(-W, W + 1)
    xx, yy = np.meshgrid(c, c)
    circ = (xx * xx + yy * yy) < (W + 1) ** 2
    bins = np.clip(np.floor(theta * nbo / np.pi).astype(np.int32), 0, nbo - 1)
    out = []
    for row in kps:
        x, y = int(round(row[0])), int(round(row[1]))
        x1, x2, y1, y2 = max(0, x - W), min(w_img, x + W + 1), max(0, y - W), min(h, y + W + 1)
        if x2 <= x1 or y2 <= y1:
            continue
        cm = circ[y1 - (y - W) : y2 - (y - W), x1 - (x - W) : x2 - (x - W)]
        hist = np.bincount(bins[y1:y2, x1:x2][cm], weights=mag[y1:y2, x1:x2][cm], minlength=nbo)
        mx = float(hist.max())
        if mx <= 1e-12:
            continue
        found = False
        for o in range(nbo):
            aa, oo, bb = hist[(o - 1) % nbo], hist[o], hist[(o + 1) % nbo]
            if oo > aa and oo > bb and oo >= peak_ratio * mx:
                den = aa + bb - 2.0 * oo
                ob = (o + (0.5 * (aa - bb) / den if abs(den) > 1e-12 else 0.0)) % nbo
                out.append([row[0], row[1], row[2], row[3], float(np.mod((ob + 0.5) * np.pi / nbo, np.pi))])
                found = True
        if not found:
            out.append([row[0], row[1], row[2], row[3], float((int(np.argmax(hist)) + 0.5) * np.pi / nbo)])
    return np.asarray(out, dtype=np.float64) if out else np.zeros((0, 5), dtype=np.float64)


def piifd_descriptor(I: np.ndarray, kps: np.ndarray, cfg: MSPIIFDConfig) -> Tuple[np.ndarray, np.ndarray]:
    h, w_img = I.shape
    W, nbs, nbo = cfg.patch_size // 2, cfg.nbs, cfg.nbo
    dim = nbs * nbs * nbo
    if len(kps) == 0 or min(h, w_img) < 8:
        return np.zeros((0, 5)), np.zeros((0, dim), dtype=np.float32)

    mags, angs, th_map = average_squared_grad(I, cfg.patch_size, cfg.int_flag)
    kps_o = main_orientation(kps, mags, th_map, W, nbo, cfg.ori_peak_ratio) if cfg.rot_flag else np.column_stack([kps[:, :4], np.zeros(len(kps))])
    if len(kps_o) == 0:
        return np.zeros((0, 5)), np.zeros((0, dim), dtype=np.float32)

    wS, ss, half = nbs / 2.0, max(1.0, W / 2.0), nbs // 2
    inv_2wS2, sx, sy = 1.0 / (2.0 * wS * wS), nbs * nbo, nbo
    descs, keep = [], []

    for k, row in enumerate(kps_o):
        x, y, th = int(round(row[0])), int(round(row[1])), float(row[4])
        y1, y2, x1, x2 = max(0, y - W), min(h - 1, y + W + 1), max(0, x - W), min(w_img - 1, x + W + 1)
        if y2 - y1 < 4 or x2 - x1 < 4:
            continue
        pp = mags[y1:y2, x1:x2]
        if cfg.int_flag == 0:
            s = np.sort(pp.ravel())
            t1, t2, t3 = s[int(round(5 / 6 * (len(s) - 1)))], s[int(round(3 / 6 * (len(s) - 1)))], s[int(round(2 / 6 * (len(s) - 1)))]
            pp = np.where(pp >= t1, 1.0, np.where(pp >= t2, pp, np.where(pp >= t3, 0.5 * pp, 0.0)))

        dy, dx = np.arange(y1 - y, y2 - y, dtype=np.float64)[:, None], np.arange(x1 - x, x2 - x, dtype=np.float64)[None, :]
        st, ct = np.sin(th), np.cos(th)
        nx, ny = (ct * dx + st * dy) / ss, (-st * dx + ct * dy) / ss
        nt = (nbo / np.pi) * np.mod(angs[y1:y2, x1:x2] - th, np.pi)
        bw = (np.exp(-(nx * nx + ny * ny) * inv_2wS2) * pp).ravel()
        nx_f, ny_f, nt_f = nx.ravel(), ny.ravel(), nt.ravel()
        bx, by, bt = np.floor(nx_f - 0.5).astype(np.int32), np.floor(ny_f - 0.5).astype(np.int32), np.floor(nt_f).astype(np.int32)
        rx, ry, rt = nx_f - (bx + 0.5), ny_f - (by + 0.5), nt_f - bt

        flat = np.zeros(dim, dtype=np.float64)
        for dbx in (0, 1):
            ix, wx = bx + dbx + half, (1.0 - rx if dbx == 0 else rx)
            mx = (ix >= 0) & (ix < nbs)
            for dby in (0, 1):
                iy, wy = by + dby + half, (1.0 - ry if dby == 0 else ry)
                m = mx & (iy >= 0) & (iy < nbs)
                if not np.any(m):
                    continue
                bidx = ix[m] * sx + iy[m] * sy
                wxy, btv, rtv = bw[m] * wx[m] * wy[m], bt[m], rt[m]
                flat += np.bincount(bidx + (btv % nbo), weights=wxy * (1.0 - rtv), minlength=dim)
                flat += np.bincount(bidx + ((btv + 1) % nbo), weights=wxy * rtv, minlength=dim)

        des = flat.reshape((nbs, nbs, nbo))
        if cfg.rot_flag and nbs % 2 == 0:  # symetryczna kombinacja H i rot180(H)
            dq = des[::-1, ::-1, :]
            d1, d2 = des + dq, np.abs(des - dq)
            if d2.max() > 1e-12:
                d2 = d2 * (d1.max() / d2.max())
            des = np.concatenate([d1[:half], d2[:half]], axis=0)
        vec = des.ravel()
        nrm = float(np.linalg.norm(vec))
        if nrm > 1e-12:
            descs.append((vec / nrm).astype(np.float32))
            keep.append(k)
    return (kps_o[keep], np.vstack(descs)) if descs else (np.zeros((0, 5)), np.zeros((0, dim), dtype=np.float32))


# === ETAP 5: Piramida Gaussa i wieloskalowy PIIFD (Get_Multiscale_PIIFD.m) ===
def get_multiscale_piifd(I: np.ndarray, kps: np.ndarray, cfg: MSPIIFDConfig) -> List[List[Tuple[np.ndarray, np.ndarray]]]:
    sig = np.zeros(cfg.n_layers)
    sig[0] = cfg.g_sigma
    if cfg.n_layers > 1:
        k = 2.0 ** (1.0 / (cfg.n_layers - 1))
        for i in range(1, cfg.n_layers):
            sp = (k ** (i - 1)) * cfg.g_sigma
            sig[i] = np.sqrt(max(1e-6, (k * sp) ** 2 - sp * sp))
    pyr, I_t = [], I
    for o in range(cfg.n_octaves):
        kt = np.round(kps[:, :2] / (cfg.g_resize ** o))
        _, uidx = np.unique(kt, axis=0, return_index=True)
        uidx = np.sort(uidx)
        kcomb = np.hstack([kt[uidx], kps[uidx, :2]]) if len(kt) else np.zeros((0, 4))
        layers = []
        for l in range(cfg.n_layers):
            if o == 0 and l == 0:
                I_t = I.copy()
            elif l == 0:
                sf = 1.0 / (cfg.g_resize ** o)
                I_t = cv2.resize(I, (max(8, int(round(I.shape[1] * sf))), max(8, int(round(I.shape[0] * sf)))), interpolation=cv2.INTER_LINEAR)
            else:
                ks = 2 * max(1, int(round(2.0 * sig[l]))) + 1
                I_t = cv2.GaussianBlur(I_t.astype(np.float32), (ks, ks), float(sig[l]), borderType=cv2.BORDER_REPLICATE).astype(np.float64)
            ht, wt = I_t.shape
            ko = kcomb[(kcomb[:, 0] >= 2) & (kcomb[:, 0] < wt - 2) & (kcomb[:, 1] >= 2) & (kcomb[:, 1] < ht - 2)] if len(kcomb) else kcomb
            layers.append(piifd_descriptor(I_t, ko, cfg))
        pyr.append(layers)
    return pyr


# === ETAP 6: Dopasowanie, FSC (Fast Sample Consensus) i opcjonalny TPS ===
def _fit_model(src: np.ndarray, dst: np.ndarray, model: str) -> Optional[np.ndarray]:
    n = len(src)
    if model == "rigid" and n >= 2:
        cs, cd = src.mean(0), dst.mean(0)
        U, _, Vt = np.linalg.svd((src - cs).T @ (dst - cd))
        R = Vt.T @ U.T
        if np.linalg.det(R) < 0:
            Vt[-1] *= -1
            R = Vt.T @ U.T
        M = np.eye(3)
        M[:2, :2], M[:2, 2] = R, cd - R @ cs
        return M
    if model == "similarity" and n >= 2:
        A = np.zeros((2 * n, 4))
        b = np.zeros(2 * n)
        A[0::2, 0], A[0::2, 1], A[0::2, 2], b[0::2] = src[:, 0], -src[:, 1], 1.0, dst[:, 0]
        A[1::2, 0], A[1::2, 1], A[1::2, 3], b[1::2] = src[:, 1], src[:, 0], 1.0, dst[:, 1]
        p, _, r, _ = np.linalg.lstsq(A, b, rcond=None)
        return np.array([[p[0], -p[1], p[2]], [p[1], p[0], p[3]], [0.0, 0.0, 1.0]]) if r >= 4 else None
    if model == "affine" and n >= 3:
        p, _, r, _ = np.linalg.lstsq(np.hstack([src, np.ones((n, 1))]), dst, rcond=None)
        if r < 3:
            return None
        M = np.eye(3)
        M[:2] = p.T
        return M
    if model == "projective" and n >= 4:
        H, _ = cv2.findHomography(src.astype(np.float64), dst.astype(np.float64), 0)
        return H.astype(np.float64) if H is not None and np.all(np.isfinite(H)) else None
    return None


def _proj(M: np.ndarray, pts: np.ndarray) -> np.ndarray:
    p = np.hstack([pts, np.ones((len(pts), 1))]) @ M.T
    return p[:, :2] / np.where(np.abs(p[:, 2:3]) > 1e-12, p[:, 2:3], 1e-12)


def fsc_estimate(src: np.ndarray, dst: np.ndarray, model: str, err: float, iters: int, high_n: Optional[int], seed: int) -> Tuple[Optional[np.ndarray], np.ndarray]:
    n = len(src)
    em = "affine" if model == "tps" else model
    s = {"rigid": 2, "similarity": 2, "affine": 3, "projective": 4}.get(em, 3)
    if n < max(s + 1, 4):
        return None, np.zeros(n, dtype=bool)
    rng = np.random.default_rng(seed)
    pool = n if high_n is None else max(min(n, high_n), min(n, s * 4))
    best_inl, best_c, best_e, dmax = np.zeros(n, dtype=bool), 0, float("inf"), iters
    for it in range(iters):
        if it >= dmax:
            break
        idx = rng.choice(pool, size=s, replace=False)
        ss = src[idx]
        if np.min(np.linalg.norm(ss[:, None] - ss[None, :], axis=-1) + np.eye(s) * 1e9) < 2.0:
            continue
        M = _fit_model(ss, dst[idx], em)
        if M is None or not np.all(np.isfinite(M)) or not (0.05 < np.linalg.det(M[:2, :2]) <= 25.0):
            continue
        e = np.linalg.norm(_proj(M, src) - dst, axis=1)
        inl = e < err
        c = int(inl.sum())
        if c > best_c or (c == best_c and c > 0 and float(e[inl].sum()) < best_e):
            best_c, best_inl, best_e = c, inl, (float(e[inl].sum()) if c else float("inf"))
            p_in = c / float(n)
            if p_in > 0.15:
                pg = max(1e-9, min(1.0 - 1e-9, p_in ** s))
                dmax = min(iters, max(120, int(np.ceil(np.log(0.001) / np.log(1.0 - pg))) * 2))
    if best_c < max(s + 1, 4):
        return None, np.zeros(n, dtype=bool)
    M = _fit_model(src[best_inl], dst[best_inl], em)
    if M is None:
        return None, np.zeros(n, dtype=bool)
    fin = np.linalg.norm(_proj(M, src) - dst, axis=1) < err
    Mf = _fit_model(src[fin], dst[fin], em) if int(fin.sum()) >= max(s + 1, 4) else None
    return (Mf, fin) if Mf is not None else (M, best_inl)


def _tps_kernel(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    r2 = np.sum((a[:, None, :] - b[None, :, :]) ** 2, axis=-1)
    return r2 * np.log(r2 + 1e-12)


def fit_tps_model(src: np.ndarray, dst: np.ndarray, reg: float = 1e-2) -> TPSModel:
    n = len(src)
    alpha = float(np.mean(np.linalg.norm(src[:, None] - src[None, :], axis=-1))) + 1e-6
    A = np.zeros((n + 3, n + 3))
    A[:n, :n] = _tps_kernel(src, src) + reg * (alpha ** 2) * np.eye(n)
    P = np.hstack([np.ones((n, 1)), src])
    A[:n, n:], A[n:, :n] = P, P.T
    w = np.linalg.solve(A, np.vstack([dst, np.zeros((3, 2))]))
    return TPSModel(src.copy(), w, reg)


def _match_layer(k1: np.ndarray, d1: np.ndarray, k2: np.ndarray, d2: np.ndarray, cfg: MSPIIFDConfig, soff: int) -> Tuple[np.ndarray, np.ndarray]:
    if len(d1) < 6 or len(d2) < 6:
        return np.zeros((0, 5)), np.zeros((0, 5))
    dist2 = np.maximum(0.0, 2.0 - 2.0 * np.clip(d1 @ d2.T, -1.0, 1.0))
    part = np.argpartition(dist2, kth=1, axis=1)[:, :2]
    r = np.arange(len(d1))
    v0, v1 = dist2[r, part[:, 0]], dist2[r, part[:, 1]]
    sw = v1 < v0
    bi, bd, sd = np.where(sw, part[:, 1], part[:, 0]), np.sqrt(np.where(sw, v1, v0)), np.sqrt(np.where(sw, v0, v1))
    keep = (bd / np.maximum(sd, 1e-8)) <= cfg.max_ratio
    i1, i2, ds = np.nonzero(keep)[0], bi[keep], bd[keep]
    if cfg.mutual_check and len(i1):
        m = np.argmin(dist2, axis=0)[i2] == i1
        i1, i2, ds = i1[m], i2[m], ds[m]
    if len(i1) < 8:
        return np.zeros((0, 5)), np.zeros((0, 5))
    ord_ = np.argsort(ds)
    i1, i2 = i1[ord_], i2[ord_]
    _, u = np.unique(i2, return_index=True)
    u = np.sort(u)
    c1, c2 = k1[i1[u]], k2[i2[u]]
    if len(c1) < 8:
        return np.zeros((0, 5)), np.zeros((0, 5))
    em = "affine" if cfg.transform_model in ("affine", "tps") else cfg.transform_model
    best_m, best_c = np.zeros(len(c1), dtype=bool), 0
    for rep in range(max(1, cfg.fsc_repeats)):
        _, inl = fsc_estimate(c1[:, :2], c2[:, :2], em, cfg.fsc_error, cfg.fsc_iters, max(12, int(0.4 * len(c1))), cfg.random_seed + soff + rep * 97)
        if int(inl.sum()) > best_c:
            best_c, best_m = int(inl.sum()), inl
    return (c1[best_m], c2[best_m]) if best_c >= 4 else (np.zeros((0, 5)), np.zeros((0, 5)))


def multiscale_matching(df: list, dm: list, cfg: MSPIIFDConfig) -> Tuple[np.ndarray, np.ndarray, Tuple[int, int]]:
    pairs = [(o1, o2) for o1 in range(cfg.n_octaves) for o2 in range(cfg.n_octaves)] if cfg.scl_flag else [(o, o) for o in range(cfg.n_octaves)]
    bf, bm, bconf, boct = np.zeros((0, 2)), np.zeros((0, 2)), 0, (1, 1)
    for pi, (o1, o2) in enumerate(pairs):
        af, am = [], []
        for l1 in range(cfg.n_layers):
            for l2 in range(cfg.n_layers):
                c1, c2 = _match_layer(*df[o1][l1], *dm[o2][l2], cfg, pi * 1000 + l1 * 100 + l2 * 10)
                if len(c1) >= 4:
                    af.append(c1[:, 2:4])
                    am.append(c2[:, 2:4])
        if not af:
            continue
        pf, pm = np.vstack(af), np.vstack(am)
        _, u1 = np.unique(np.round(pf, 2), axis=0, return_index=True)
        pf, pm = pf[np.sort(u1)], pm[np.sort(u1)]
        _, u2 = np.unique(np.round(pm, 2), axis=0, return_index=True)
        pf, pm = pf[np.sort(u2)], pm[np.sort(u2)]
        if len(pf) < 4:
            continue
        eff_err = max(cfg.fsc_error, cfg.fsc_error * (cfg.g_resize ** max(o1, o2)) * 0.75)
        bi, mc = np.zeros(len(pf), dtype=bool), 0
        for rep in range(max(1, cfg.fsc_repeats)):
            _, inl = fsc_estimate(pm, pf, cfg.transform_model, eff_err, cfg.fsc_iters, None, cfg.random_seed + 5000 + pi * 131 + rep * 37)
            if int(inl.sum()) > mc:
                mc, bi = int(inl.sum()), inl
        if mc > bconf:
            bconf, bf, bm, boct = mc, pf[bi], pm[bi], (o1 + 1, o2 + 1)
    return bf, bm, boct


# === ETAP 7: Transformacja współrzędnych i resampling (zamiennik Transformation.p) ===
def apply_transform_points(pts_moving: np.ndarray, res: RegistrationResult) -> np.ndarray:
    pts = np.asarray(pts_moving, dtype=np.float64)
    return res.tps_m2f.transform_points(pts) if res.tps_m2f is not None else _proj(res.matrix_m2f, pts)


def warp_moving_to_fixed(moving: np.ndarray, fshape: Tuple[int, int], M: np.ndarray, mmask: Optional[np.ndarray] = None, tps_f2m: Optional[TPSModel] = None) -> Tuple[np.ndarray, np.ndarray]:
    hf, wf = fshape[:2]
    m_u8 = np.full(moving.shape[:2], 255, np.uint8) if mmask is None else (mmask.astype(np.uint8) * 255)
    if tps_f2m is not None:
        xs, ys = np.meshgrid(np.arange(wf, dtype=np.float64), np.arange(hf, dtype=np.float64))
        grid = np.column_stack([xs.ravel(), ys.ravel()])
        mapped = np.vstack([tps_f2m.transform_points(grid[i : i + 50000]) for i in range(0, len(grid), 50000)])
        mx, my = mapped[:, 0].reshape(hf, wf).astype(np.float32), mapped[:, 1].reshape(hf, wf).astype(np.float32)
        reg = cv2.remap(moving, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
        wmsk = cv2.remap(m_u8, mx, my, cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
        return reg, wmsk > 127
    reg = cv2.warpPerspective(moving, M, (wf, hf), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    wmsk = cv2.warpPerspective(m_u8, M, (wf, hf), flags=cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    return reg, wmsk > 127


def run_ms_piifd(fixed_img: np.ndarray, moving_img: np.ndarray, cfg: Optional[MSPIIFDConfig] = None) -> RegistrationResult:
    cfg = cfg or MSPIIFDConfig()
    t0 = time.perf_counter()
    fp, fm = preprocess_image(fixed_img, use_grad=cfg.use_gradient_input)
    mp, mm = preprocess_image(moving_img, use_grad=cfg.use_gradient_input)
    ar = np.sqrt((fp.shape[0] * fp.shape[1]) / max(1.0, mp.shape[0] * mp.shape[1]))
    rf, rm = (max(1, int(round(cfg.nms_radius * ar))), cfg.nms_radius) if ar >= 1 else (cfg.nms_radius, max(1, int(round(cfg.nms_radius / ar))))
    kf, km = detect_harris_points(fp, fm, cfg, rf), detect_harris_points(mp, mm, cfg, rm)

    inl_f, inl_m, boct = (multiscale_matching(get_multiscale_piifd(fp, kf, cfg), get_multiscale_piifd(mp, km, cfg), cfg) if min(len(kf), len(km)) >= 6 else (np.zeros((0, 2)), np.zeros((0, 2)), (1, 1)))
    M = _fit_model(inl_m, inl_f, "affine" if cfg.transform_model == "tps" else cfg.transform_model) if len(inl_f) >= 4 else None
    ok = bool(M is not None and abs(float(np.linalg.det(M))) >= 1e-10)
    M = M if ok else np.eye(3)
    tps_m2f = tps_f2m = None
    if ok and cfg.transform_model == "tps" and len(inl_f) >= 8:
        idx = np.linspace(0, len(inl_f) - 1, min(120, len(inl_f)), dtype=int)
        tps_m2f = fit_tps_model(inl_m[idx], inl_f[idx], cfg.tps_reg)
        tps_f2m = fit_tps_model(inl_f[idx], inl_m[idx], cfg.tps_reg)

    reg, rmask = warp_moving_to_fixed(moving_img, fp.shape, M, mm, tps_f2m)
    return RegistrationResult(cfg, ok, cfg.transform_model, M, np.linalg.inv(M), tps_m2f, tps_f2m, reg, rmask, fm & rmask, kf, km, inl_f, inl_m, boct, time.perf_counter() - t0, "OK" if ok else f"Brak zbieżności (inliers={len(inl_f)})")
