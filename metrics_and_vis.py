from __future__ import annotations
import csv, json
from pathlib import Path
from typing import Dict, List, Optional
import cv2
import numpy as np
from data_prep import ImagePair
from ms_piifd import RegistrationResult, apply_transform_points, grad_mag_image, to_gray_f64


# === ZADANIE 1: Metryki TRE przed i po rejestracji ===
def compute_tre(gt_fixed: np.ndarray, gt_moving: np.ndarray, res: RegistrationResult, thr: float = 3.0) -> Dict:
    n = int(len(gt_fixed))
    if n == 0:
        return {k: 0.0 for k in ("n_gt", "tre_mean_before", "tre_median_before", "tre_frac_lt3_before",
                                 "tre_mean_after", "tre_median_after", "tre_frac_lt3_after", "tre_rel_diff_ratio", "tre_rel_diff_pct")}
    eb = np.linalg.norm(gt_moving - gt_fixed, axis=1)
    ea = np.linalg.norm(apply_transform_points(gt_moving, res) - gt_fixed, axis=1)
    mb, ma = float(eb.mean()), float(ea.mean())
    rel = (mb - ma) / mb if mb > 1e-12 else 0.0
    return {
        "n_gt": n,
        "tre_mean_before": mb, "tre_median_before": float(np.median(eb)), "tre_frac_lt3_before": float(np.mean(eb < thr) * 100.0),
        "tre_mean_after": ma,  "tre_median_after": float(np.median(ea)),  "tre_frac_lt3_after": float(np.mean(ea < thr) * 100.0),
        "tre_rel_diff_ratio": rel, "tre_rel_diff_pct": rel * 100.0,
    }


# === ZADANIE 4: Miary podobieństwa gradientowego (GMI, GNMI, GSSIM, GC, CD) ===
def compute_grad_metrics(fixed: np.ndarray, reg_moving: np.ndarray, overlap_mask: np.ndarray, bins: int = 64) -> Dict:
    m_u8 = (overlap_mask.astype(np.uint8)) * 255
    mask = cv2.erode(m_u8, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))) > 127
    if int(mask.sum()) < 64:
        mask = overlap_mask.astype(bool)
    if int(mask.sum()) < 64:
        return {"GMI": float("nan"), "GNMI": float("nan"), "GSSIM": float("nan"), "GC": float("nan"), "CD_px": float("nan")}

    gf, gm = grad_mag_image(fixed), grad_mag_image(reg_moving)
    vf, vm = gf[mask], gm[mask]

    # GMI i GNMI
    h2d, _, _ = np.histogram2d(vf, vm, bins=bins, range=[[0.0, 1.0], [0.0, 1.0]])
    pxy = h2d / max(1.0, float(h2d.sum()))
    px, py = pxy.sum(1), pxy.sum(0)
    H = lambda p: float(-np.sum(p[p > 0] * np.log2(p[p > 0])))
    hx, hy, hxy = H(px), H(py), H(pxy)
    gmi, gnmi = max(0.0, hx + hy - hxy), ((hx + hy) / hxy if hxy > 1e-12 else 1.0)

    # GSSIM
    a, b = gf.astype(np.float32), gm.astype(np.float32)
    blur = lambda x: cv2.GaussianBlur(x, (11, 11), 1.5, borderType=cv2.BORDER_REPLICATE)
    mf, mm = blur(a), blur(b)
    sf2, sm2, sfm = np.maximum(0.0, blur(a * a) - mf * mf), np.maximum(0.0, blur(b * b) - mm * mm), blur(a * b) - mf * mm
    c1, c2 = 0.01 ** 2, 0.03 ** 2
    gssim = float(np.mean((((2 * mf * mm + c1) * (2 * sfm + c2)) / ((mf * mf + mm * mm + c1) * (sf2 + sm2 + c2) + 1e-12))[mask]))

    # GC (Gradient Correlation)
    df, dm = vf - vf.mean(), vm - vm.mean()
    den = float(np.sqrt(np.sum(df * df) * np.sum(dm * dm)))
    gc = float(np.sum(df * dm) / den) if den > 1e-12 else 0.0

    # CD (Chamfer Distance na krawędziach w obszarze maski)
    ef = (gf >= max(float(np.percentile(vf, 88.0)), 1e-4)) & mask
    em = (gm >= max(float(np.percentile(vm, 88.0)), 1e-4)) & mask
    if ef.any() and em.any():
        dtf = cv2.distanceTransform((~ef).astype(np.uint8), cv2.DIST_L2, 5)
        dtm = cv2.distanceTransform((~em).astype(np.uint8), cv2.DIST_L2, 5)
        cd = 0.5 * (float(dtm[ef].mean()) + float(dtf[em].mean()))
    else:
        cd = float("nan")
    return {"GMI": gmi, "GNMI": gnmi, "GSSIM": gssim, "GC": gc, "CD_px": cd}


# === Wizualizacje i zapis artefaktów (Zadania 1-4) ===
def _u8(img: np.ndarray) -> np.ndarray:
    return np.clip(np.round(to_gray_f64(img) * 255.0), 0, 255).astype(np.uint8)


def make_gr_overlay(fixed: np.ndarray, other: np.ndarray, gradient: bool = False) -> np.ndarray:
    """Nakłada fixed (kanał G) i other (kanał R) — intensywnościowo lub gradientowo."""
    g = np.clip(np.round(grad_mag_image(fixed) * 255), 0, 255).astype(np.uint8) if gradient else _u8(fixed)
    r0 = np.clip(np.round(grad_mag_image(other) * 255), 0, 255).astype(np.uint8) if gradient else _u8(other)
    h, w = g.shape
    r = np.zeros((h, w), np.uint8)
    r[: min(h, r0.shape[0]), : min(w, r0.shape[1])] = r0[: min(h, r0.shape[0]), : min(w, r0.shape[1])]
    return np.stack([r, g, np.zeros_like(g)], axis=-1)


def save_pair_overview(pair: ImagePair, path: Path) -> None:
    """Zapisuje scenę źródłową, kadry fixed/moving i punkty GT (pkt 4 sprawozdania)."""
    fv, mv = pair.fixed.copy(), pair.moving.copy()
    for p in pair.gt_fixed:
        cv2.circle(fv, (int(round(p[0])), int(round(p[1]))), 4, (0, 255, 0), -1, cv2.LINE_AA)
    for p in pair.gt_moving:
        cv2.circle(mv, (int(round(p[0])), int(round(p[1]))), 4, (255, 60, 60), -1, cv2.LINE_AA)
    cv2.putText(fv, f"Fixed + GT (N={len(pair.gt_fixed)})", (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 0), 2)
    cv2.putText(mv, f"Moving ({pair.modality}) + GT", (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 0), 2)
    th = max(fv.shape[0], mv.shape[0])
    panels = []
    if pair.scene is not None:
        sc = pair.scene.copy()
        if pair.fixed_bbox_in_scene:
            x0, y0, w, h = pair.fixed_bbox_in_scene
            cv2.rectangle(sc, (x0, y0), (x0 + w, y0 + h), (0, 255, 0), 3)
        panels.append(cv2.resize(sc, (int(round(sc.shape[1] * th / sc.shape[0])), th), interpolation=cv2.INTER_AREA))
    for p in (fv, mv):
        pad = np.zeros((th, p.shape[1], 3), np.uint8)
        pad[: p.shape[0]] = p
        panels.append(pad)
    sep = np.full((th, 6, 3), 220, np.uint8)
    out = panels[0]
    for p in panels[1:]:
        out = np.hstack([out, sep, p])
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), cv2.cvtColor(out, cv2.COLOR_RGB2BGR))


def save_trial_artifacts(tdir: Path, pair: ImagePair, res: RegistrationResult, tre: Dict, gm: Optional[Dict] = None) -> None:
    tdir.mkdir(parents=True, exist_ok=True)
    reg = res.registered_image
    cv2.imwrite(str(tdir / "registered_moving.png"), cv2.cvtColor(reg, cv2.COLOR_RGB2BGR) if reg.ndim == 3 else reg)
    cv2.imwrite(str(tdir / "registered_mask.png"), res.registered_mask.astype(np.uint8) * 255)
    for name, img in [
        ("overlay_GR_before.png", make_gr_overlay(pair.fixed, pair.moving, False)),
        ("overlay_GR_after.png", make_gr_overlay(pair.fixed, reg, False)),
        ("overlay_grad_GR_before.png", make_gr_overlay(pair.fixed, pair.moving, True)),
        ("overlay_grad_GR_after.png", make_gr_overlay(pair.fixed, reg, True)),
    ]:
        cv2.imwrite(str(tdir / name), cv2.cvtColor(img, cv2.COLOR_RGB2BGR))

    # Zapis macierzy transformacji / pola TPS oraz pełnego raportu JSON próby
    np.save(str(tdir / "transform_matrix_m2f.npy"), res.matrix_m2f)
    if res.tps_m2f is not None:
        np.savez(str(tdir / "transform_tps_field.npz"), ctrl_src=res.tps_m2f.ctrl_src, weights=res.tps_m2f.weights, reg=res.tps_m2f.reg)
    rec = {
        "pair_id": pair.pair_id, "modality": pair.modality, "success": res.success, "n_inliers": len(res.inliers_fixed),
        "best_octaves": list(res.best_octaves), "elapsed_seconds": round(res.elapsed_seconds, 4),
        "matrix_m2f": res.matrix_m2f.tolist(), "has_tps_field": res.tps_m2f is not None,
        "config": res.config.to_dict(), "deformation": pair.deformation.to_dict() if pair.deformation else None,
        "tre": tre, "gradient_metrics": gm,
    }
    (tdir / "trial_report.json").write_text(json.dumps(rec, indent=2, ensure_ascii=False), encoding="utf-8")


def export_csv(rows: List[Dict], path: Path) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
