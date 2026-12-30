from __future__ import annotations
import csv, json, re
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Dict, List, Optional, Tuple
import cv2
import numpy as np


@dataclass
class DeformationSpec:
    name: str
    kind: str  # rigid | affine | elastic | mixed
    tx: float = 0.0
    ty: float = 0.0
    angle_deg: float = 0.0
    scale_x: float = 1.0
    scale_y: float = 1.0
    shear: float = 0.0
    amp_x: float = 0.0
    amp_y: float = 0.0
    period_x: float = 200.0
    period_y: float = 200.0
    coverage_ratio: float = 0.80

    def to_dict(self) -> Dict:
        return asdict(self)


@dataclass
class ImagePair:
    pair_id: str
    modality: str
    fixed: np.ndarray
    moving: np.ndarray
    gt_fixed: np.ndarray
    gt_moving: np.ndarray
    deformation: Optional[DeformationSpec] = None
    scene: Optional[np.ndarray] = None
    fixed_bbox_in_scene: Optional[Tuple[int, int, int, int]] = None


def generate_scene(w: int = 1024, h: int = 768, seed: int = 7) -> np.ndarray:
    """Domyślna bogata scena lotnicza (używana gdy brak --scene)."""
    rng = np.random.default_rng(seed)
    base = sum(wt * cv2.resize(rng.uniform(0, 1, (h // sc, w // sc, 3)).astype(np.float32), (w, h), interpolation=cv2.INTER_CUBIC)
               for sc, wt in [(64, 0.45), (32, 0.30), (16, 0.15), (8, 0.10)])
    img = np.clip(np.stack([65 + 95 * base[:, :, 0], 85 + 100 * base[:, :, 1], 55 + 85 * base[:, :, 2]], -1), 0, 255).astype(np.uint8)
    for _ in range(18):
        box = cv2.boxPoints(((float(rng.integers(80, w - 80)), float(rng.integers(80, h - 80))), (float(rng.integers(70, 210)), float(rng.integers(60, 170))), float(rng.uniform(-25, 25)))).astype(np.int32)
        cv2.fillPoly(img, [box], tuple(int(c) for c in rng.integers(55, 195, 3)))
        cv2.polylines(img, [box], True, (35, 40, 35), 2, cv2.LINE_AA)
    for p1, p2, t in [((0, int(h * 0.28)), (w, int(h * 0.35)), 24), ((0, int(h * 0.72)), (w, int(h * 0.65)), 20),
                      ((int(w * 0.25), 0), (int(w * 0.32), h), 22), ((int(w * 0.68), 0), (int(w * 0.60), h), 26),
                      ((int(w * 0.10), h), (int(w * 0.90), 0), 14)]:
        cv2.line(img, p1, p2, (45, 45, 50), t + 4, cv2.LINE_AA)
        cv2.line(img, p1, p2, (90, 92, 98), t, cv2.LINE_AA)
        cv2.line(img, p1, p2, (225, 225, 210), 2, cv2.LINE_AA)
    cv2.circle(img, (int(w * 0.48), int(h * 0.50)), 46, (90, 92, 98), 18, cv2.LINE_AA)
    for _ in range(85):
        bx, by, bw, bh, ang = int(rng.integers(40, w - 80)), int(rng.integers(40, h - 80)), int(rng.integers(20, 62)), int(rng.integers(18, 54)), float(rng.uniform(-35, 35))
        roof = cv2.boxPoints(((bx, by), (bw, bh), ang)).astype(np.int32)
        col = tuple(int(c) for c in rng.integers(120, 245, 3))
        cv2.fillPoly(img, [cv2.boxPoints(((bx + 5, by + 5), (bw, bh), ang)).astype(np.int32)], (25, 28, 30))
        cv2.fillPoly(img, [roof], col)
        cv2.polylines(img, [roof], True, (30, 30, 35), 2, cv2.LINE_AA)
        cv2.fillPoly(img, [cv2.boxPoints(((bx, by), (bw * 0.45, bh * 0.45), ang)).astype(np.int32)], tuple(max(10, c - 60) for c in col))
    for _ in range(160):
        tx, ty, r = int(rng.integers(15, w - 15)), int(rng.integers(15, h - 15)), int(rng.integers(5, 15))
        cv2.circle(img, (tx, ty), r, (int(rng.integers(25, 70)), int(rng.integers(80, 155)), int(rng.integers(25, 65))), -1, cv2.LINE_AA)
    return cv2.GaussianBlur(np.clip(img + rng.normal(0, 2.5, img.shape), 0, 255).astype(np.uint8), (3, 3), 0.6)


def load_or_create_scene(scene_path: Optional[str] = None) -> np.ndarray:
    if scene_path and Path(scene_path).is_file():
        bgr = cv2.imread(scene_path, cv2.IMREAD_COLOR)
        if bgr is not None:
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            if max(rgb.shape[:2]) > 1400:
                s = 1200.0 / max(rgb.shape[:2])
                rgb = cv2.resize(rgb, (int(rgb.shape[1] * s), int(rgb.shape[0] * s)), interpolation=cv2.INTER_AREA)
            return rgb
    return generate_scene()


def _affine_m2f(spec: DeformationSpec, cm: Tuple[float, float], cf: Tuple[float, float]) -> np.ndarray:
    th = np.deg2rad(spec.angle_deg)
    L = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]]) @ np.array([[spec.scale_x, spec.shear], [0.0, spec.scale_y]])
    M = np.eye(3)
    M[:2, :2], M[:2, 2] = L, np.array(cf) - L @ np.array(cm) + np.array([spec.tx, spec.ty])
    return M


def _map_m2f(pts: np.ndarray, spec: DeformationSpec, M: np.ndarray) -> np.ndarray:
    q = pts @ M[:2, :2].T + M[:2, 2]
    if abs(spec.amp_x) < 1e-12 and abs(spec.amp_y) < 1e-12:
        return q
    return np.column_stack([q[:, 0] + spec.amp_x * np.sin(2 * np.pi * q[:, 1] / spec.period_y),
                            q[:, 1] + spec.amp_y * np.sin(2 * np.pi * q[:, 0] / spec.period_x)])


def _inv_f2m(pts_f: np.ndarray, spec: DeformationSpec, M: np.ndarray) -> np.ndarray:
    q = pts_f.astype(np.float64).copy()
    if abs(spec.amp_x) > 1e-12 or abs(spec.amp_y) > 1e-12:
        wx, wy = 2 * np.pi / spec.period_y, 2 * np.pi / spec.period_x
        for _ in range(15):
            fx = q[:, 0] + spec.amp_x * np.sin(wx * q[:, 1]) - pts_f[:, 0]
            fy = q[:, 1] + spec.amp_y * np.sin(wy * q[:, 0]) - pts_f[:, 1]
            if max(float(np.abs(fx).max()), float(np.abs(fy).max())) < 1e-8:
                break
            a, b = spec.amp_x * wx * np.cos(wx * q[:, 1]), spec.amp_y * wy * np.cos(wy * q[:, 0])
            det = np.where(np.abs(1.0 - a * b) > 1e-8, 1.0 - a * b, 1e-8)
            q[:, 0] -= (fx - a * fy) / det
            q[:, 1] -= (-b * fx + fy) / det
    Mi = np.linalg.inv(M)
    return q @ Mi[:2, :2].T + Mi[:2, 2]


def apply_pseudo_ir(rgb: np.ndarray) -> np.ndarray:
    """Para RGB+IR: odwrócony kontrast I_neg = 1 - I na znormalizowanej intensywności."""
    g = (0.299 * rgb[:, :, 0] + 0.587 * rgb[:, :, 1] + 0.114 * rgb[:, :, 2]) / 255.0
    return cv2.cvtColor(np.round(np.clip(1.0 - g, 0.0, 1.0) * 255.0).astype(np.uint8), cv2.COLOR_GRAY2RGB)


def create_test_pair(scene: np.ndarray, spec: DeformationSpec, modality: str = "RGB+RGB", fixed_size=(560, 440), gt_grid=(8, 6), margin: int = 35) -> ImagePair:
    Hs, Ws = scene.shape[:2]
    wf, hf = min(fixed_size[0], int(Ws * 0.72)), min(fixed_size[1], int(Hs * 0.72))
    x0, y0 = (Ws - wf) // 2, (Hs - hf) // 2
    fixed = scene[y0 : y0 + hf, x0 : x0 + wf].copy()

    ss = float(np.sqrt(spec.coverage_ratio))
    wm, hm = int(round(wf * ss)), int(round(hf * ss))
    M = _affine_m2f(spec, ((wm - 1) / 2.0, (hm - 1) / 2.0), ((wf - 1) / 2.0, (hf - 1) / 2.0))

    xm, ym = np.meshgrid(np.arange(wm, dtype=np.float64), np.arange(hm, dtype=np.float64))
    pf = _map_m2f(np.column_stack([xm.ravel(), ym.ravel()]), spec, M)
    mov = cv2.remap(scene, (pf[:, 0] + x0).reshape(hm, wm).astype(np.float32), (pf[:, 1] + y0).reshape(hm, wm).astype(np.float32),
                    cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)
    if modality.upper() == "RGB+IR":
        mov = apply_pseudo_ir(mov)

    gx, gy = np.meshgrid(np.linspace(margin, wf - 1 - margin, gt_grid[0]), np.linspace(margin, hf - 1 - margin, gt_grid[1]))
    gt_f = np.column_stack([gx.ravel(), gy.ravel()])
    gt_m = _inv_f2m(gt_f, spec, M)
    ok = (gt_m[:, 0] >= 10) & (gt_m[:, 0] <= wm - 11) & (gt_m[:, 1] >= 10) & (gt_m[:, 1] <= hm - 11)
    return ImagePair(f"{spec.name}_{modality.replace('+', '_')}", modality, fixed, mov, gt_f[ok], gt_m[ok], spec, scene, (x0, y0, wf, hf))


# === ZADANIE 4: Loader zbioru UAV-TIRVIS i generator demo ===
def _parse_points(path: Path) -> Tuple[np.ndarray, np.ndarray]:
    if path.suffix.lower() == ".json":
        d = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(d, dict):
            for kf, km in [("fixed", "moving"), ("vis", "tir"), ("rgb", "ir"), ("rgb", "tir"), ("points_vis", "points_tir")]:
                if kf in d and km in d:
                    return np.asarray(d[kf], float), np.asarray(d[km], float)
            if "correspondences" in d:
                a = np.asarray(d["correspondences"], float)
                return a[:, :2], a[:, 2:4]
        a = np.asarray(d, float)
        return a[:, :2], a[:, 2:4]
    rows = [[float(v) for v in re.findall(r"[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?", ln)[:4]]
            for ln in path.read_text(encoding="utf-8", errors="ignore").splitlines() if ln.strip() and not ln.startswith("#")]
    a = np.asarray([r for r in rows if len(r) == 4], float)
    return a[:, :2], a[:, 2:4]


def _resize_with_gt(img: np.ndarray, pts: np.ndarray, max_w: int) -> Tuple[np.ndarray, np.ndarray]:
    if max_w > 0 and img.shape[1] > max_w:
        s = max_w / float(img.shape[1])
        return cv2.resize(img, (int(round(img.shape[1] * s)), int(round(img.shape[0] * s))), interpolation=cv2.INTER_AREA), pts * s
    return img, pts


def _load_xy_file(path: Path) -> np.ndarray:
    rows = [[float(v) for v in re.findall(r"[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?", ln)[:2]]
            for ln in path.read_text(encoding="utf-8", errors="ignore").splitlines() if ln.strip() and not ln.startswith("#")]
    return np.asarray([r for r in rows if len(r) == 2], dtype=np.float64)


def load_uav_tirvis_dataset(dataset_dir: str, max_width: int = 800) -> List[ImagePair]:
    root = Path(dataset_dir)
    img_ext, pts_ext = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}, {".txt", ".csv", ".tsv", ".json", ".pts"}

    # Format natywny UAV-TIRVIS: podkatalogi par (np. 1..8) z V.jpg/V.JPG, T.jpg/T.JPG, points_rgb.txt, points_thermal.txt
    sub_sorted = sorted((p for p in root.iterdir() if p.is_dir()), key=lambda p: (int(p.name) if p.name.isdigit() else 999999, p.name))
    cand_dirs = [root] + sub_sorted
    uav_pairs: List[ImagePair] = []
    for d in cand_dirs:
        files_low = {p.name.lower(): p for p in d.iterdir() if p.is_file()}
        if {"v.jpg", "t.jpg", "points_rgb.txt", "points_thermal.txt"} <= files_low.keys():
            vis = cv2.cvtColor(cv2.imread(str(files_low["v.jpg"])), cv2.COLOR_BGR2RGB)
            tir = cv2.cvtColor(cv2.imread(str(files_low["t.jpg"])), cv2.COLOR_BGR2RGB)
            gf, gm = _load_xy_file(files_low["points_rgb.txt"]), _load_xy_file(files_low["points_thermal.txt"])
            vis, gf = _resize_with_gt(vis, gf, max_width)
            tir, gm = _resize_with_gt(tir, gm, max_width)
            pid = d.name if d == root else f"{root.name}_pair{d.name}"
            uav_pairs.append(ImagePair(pid, "RGB+IR", vis, tir, gf, gm))
    if uav_pairs:
        return uav_pairs

    subdirs = {p.name.lower(): p for p in root.iterdir() if p.is_dir()}
    vdir = next((subdirs[k] for k in ("vis", "rgb", "visible", "fixed") if k in subdirs), None)
    tdir = next((subdirs[k] for k in ("tir", "ir", "thermal", "lwir", "moving") if k in subdirs), None)
    pdir = next((subdirs[k] for k in ("points", "gt", "correspondences", "landmarks", "annotations") if k in subdirs), root)

    pairs: List[ImagePair] = []
    if vdir and tdir:
        vfs = sorted(p for p in vdir.iterdir() if p.suffix.lower() in img_ext)
        tfs = sorted(p for p in tdir.iterdir() if p.suffix.lower() in img_ext)
        pfs = sorted(p for p in pdir.iterdir() if p.suffix.lower() in pts_ext)
        for i, (vf, tf) in enumerate(zip(vfs, tfs)):
            stem = re.sub(r"(_vis|_rgb|_tir|_ir|_fixed|_moving)$", "", vf.stem, flags=re.I)
            pf = next((c for c in pfs if stem.lower() in c.stem.lower()), pfs[i] if i < len(pfs) else None)
            if not pf:
                continue
            vis, tir = cv2.cvtColor(cv2.imread(str(vf)), cv2.COLOR_BGR2RGB), cv2.cvtColor(cv2.imread(str(tf)), cv2.COLOR_BGR2RGB)
            gf, gm = _parse_points(pf)
            vis, gf = _resize_with_gt(vis, gf, max_width)
            tir, gm = _resize_with_gt(tir, gm, max_width)
            pairs.append(ImagePair(f"uav_{i + 1:02d}_{stem}", "RGB+IR", vis, tir, gf, gm))
    else:
        grp: Dict[str, Dict[str, Path]] = {}
        for p in sorted(root.iterdir()):
            if not p.is_file():
                continue
            key = re.sub(r"(_vis|_rgb|_visible|_fixed|_tir|_ir|_thermal|_moving|_pts|_points|_gt|_corr)$", "", p.stem.lower())
            if p.suffix.lower() in img_ext:
                grp.setdefault(key, {})["tir" if any(t in p.stem.lower() for t in ("tir", "_ir", "thermal", "moving")) else "vis"] = p
            elif p.suffix.lower() in pts_ext:
                grp.setdefault(key, {})["pts"] = p
        for k, it in sorted(grp.items()):
            if {"vis", "tir", "pts"} <= it.keys():
                vis, tir = cv2.cvtColor(cv2.imread(str(it["vis"])), cv2.COLOR_BGR2RGB), cv2.cvtColor(cv2.imread(str(it["tir"])), cv2.COLOR_BGR2RGB)
                gf, gm = _parse_points(it["pts"])
                vis, gf = _resize_with_gt(vis, gf, max_width)
                tir, gm = _resize_with_gt(tir, gm, max_width)
                pairs.append(ImagePair(f"uav_{k}", "RGB+IR", vis, tir, gf, gm))
    return pairs


def create_demo_uav_tirvis_folder(output_dir: str, n_pairs: int = 5) -> Path:
    out = Path(output_dir)
    for sub in ("vis", "tir", "points"):
        (out / sub).mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(123)
    for i in range(n_pairs):
        spec = DeformationSpec(f"demo_{i + 1:02d}", "affine", float(rng.uniform(-22, 22)), float(rng.uniform(-18, 18)),
                               float(rng.uniform(-6, 6)), float(rng.uniform(0.95, 1.05)), float(rng.uniform(0.95, 1.05)), coverage_ratio=0.82)
        pair = create_test_pair(generate_scene(seed=100 + i), spec, "RGB+IR", gt_grid=(6, 5))
        cv2.imwrite(str(out / "vis" / f"pair_{i + 1:02d}_vis.png"), cv2.cvtColor(pair.fixed, cv2.COLOR_RGB2BGR))
        cv2.imwrite(str(out / "tir" / f"pair_{i + 1:02d}_tir.png"), cv2.cvtColor(pair.moving, cv2.COLOR_RGB2BGR))
        with (out / "points" / f"pair_{i + 1:02d}_points.csv").open("w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["x_vis", "y_vis", "x_tir", "y_tir"])
            w.writerows([[f"{a[0]:.4f}", f"{a[1]:.4f}", f"{b[0]:.4f}", f"{b[1]:.4f}"] for a, b in zip(pair.gt_fixed, pair.gt_moving)])
    return out
