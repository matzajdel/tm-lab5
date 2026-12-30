from __future__ import annotations
import argparse, json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple
import numpy as np
from data_prep import DeformationSpec, ImagePair, create_demo_uav_tirvis_folder, create_test_pair, load_or_create_scene, load_uav_tirvis_dataset
from metrics_and_vis import compute_grad_metrics, compute_tre, export_csv, save_pair_overview, save_trial_artifacts
from ms_piifd import MSPIIFDConfig, RegistrationResult, run_ms_piifd


# ==============================================================================
# ZADANIE 2 (3.5): Automatyzacja eksperymentów bez modyfikowania kodu między próbami
# ==============================================================================
@dataclass
class ExperimentSpec:
    trial_name: str
    pair: ImagePair
    config: MSPIIFDConfig
    grad_metrics: bool = False
    save_artifacts: bool = True


def run_trial(spec: ExperimentSpec, out_root: Path) -> Tuple[Dict, RegistrationResult, Dict]:
    res = run_ms_piifd(spec.pair.fixed, spec.pair.moving, spec.config)
    tre = compute_tre(spec.pair.gt_fixed, spec.pair.gt_moving, res)
    gm = compute_grad_metrics(spec.pair.fixed, res.registered_image, res.valid_overlap_mask) if spec.grad_metrics else None
    if spec.save_artifacts:
        save_trial_artifacts(out_root / spec.trial_name, spec.pair, res, tre, gm)
    c = res.config
    row = {
        "trial_name": spec.trial_name, "modality": spec.pair.modality,
        "deformation": spec.pair.deformation.kind if spec.pair.deformation else "dataset",
        "grad_in": c.use_gradient_input, "oct": c.n_octaves, "lay": c.n_layers, "sigma": c.g_sigma,
        "patch": c.patch_size, "nbs": c.nbs, "nbo": c.nbo, "ratio": c.max_ratio, "fsc_err": c.fsc_error,
        "model": c.transform_model, "ok": res.success, "inliers": len(res.inliers_fixed), "n_gt": tre["n_gt"],
        "tre_before": round(tre["tre_mean_before"], 3), "med_before": round(tre["tre_median_before"], 3),
        "lt3_before_pct": round(tre["tre_frac_lt3_before"], 1),
        "tre_after": round(tre["tre_mean_after"], 3), "med_after": round(tre["tre_median_after"], 3),
        "lt3_after_pct": round(tre["tre_frac_lt3_after"], 1), "dTRE_pct": round(tre["tre_rel_diff_pct"], 2),
        "time_s": round(res.elapsed_seconds, 2),
    }
    if gm:
        row.update({k: round(v, 4) for k, v in gm.items()})
    return row, res, tre


def run_batch(specs: Sequence[ExperimentSpec], out_root: Path, csv_name: str) -> List[Dict]:
    out_root.mkdir(parents=True, exist_ok=True)
    rows = []
    for i, sp in enumerate(specs, 1):
        row, _, _ = run_trial(sp, out_root)
        rows.append(row)
        print(f"  [{i:02d}/{len(specs):02d}] {sp.trial_name:<30s} | inl={row['inliers']:3d} | "
              f"TRE: {row['tre_before']:6.2f} -> {row['tre_after']:5.2f} px (<3px: {row['lt3_after_pct']:5.1f}%, dTRE: {row['dTRE_pct']:+6.1f}%) | {row['time_s']:.2f}s")
    export_csv(rows, out_root / csv_name)
    (out_root / csv_name.replace(".csv", ".json")).write_text(json.dumps(rows, indent=2, ensure_ascii=False), encoding="utf-8")
    return rows


def load_configs_from_json(path: str) -> List[Tuple[str, MSPIIFDConfig]]:
    return [(x["name"], MSPIIFDConfig(**x.get("params", {}))) for x in json.loads(Path(path).read_text(encoding="utf-8"))]


# ==============================================================================
# ZADANIE 1 (3.0): Pełny pipeline MS-PIIFD na RGB+RGB i RGB+IR (4 konfiguracje)
# ==============================================================================
def run_zadanie1(scene: np.ndarray, out_dir: Path, custom_cfgs: Optional[List[Tuple[str, MSPIIFDConfig]]] = None) -> List[Dict]:
    print("\n=== ZADANIE 1 (3.0): MS-PIIFD na parach RGB+RGB i RGB+IR (4 konfiguracje) ===")
    z1 = out_dir / "zadanie1"
    deform = DeformationSpec("z1_base", "affine", tx=24.0, ty=-18.0, angle_deg=4.5, scale_x=1.03, scale_y=1.03, coverage_ratio=0.80)
    pairs = [create_test_pair(scene, deform, m) for m in ("RGB+RGB", "RGB+IR")]
    for p in pairs:
        save_pair_overview(p, z1 / f"overview_{p.modality.replace('+', '_')}_gt.png")

    cfgs = custom_cfgs or [
        ("cfg1_default",     MSPIIFDConfig(n_octaves=3, n_layers=2, g_sigma=1.6, n_points=800,  patch_size=40, nbs=4, nbo=8,  max_ratio=0.95, fsc_error=5.0, transform_model="affine")),
        ("cfg2_layers_nndr", MSPIIFDConfig(n_octaves=3, n_layers=3, g_sigma=1.4, n_points=1000, patch_size=36, nbs=4, nbo=8,  max_ratio=0.88, fsc_error=3.5, transform_model="affine")),
        ("cfg3_patch48_o12", MSPIIFDConfig(n_octaves=2, n_layers=3, g_sigma=1.6, n_points=1000, patch_size=48, nbs=4, nbo=12, max_ratio=0.90, fsc_error=3.0, transform_model="affine")),
        ("cfg4_sim_mutual",  MSPIIFDConfig(n_octaves=3, n_layers=3, g_sigma=1.2, n_points=1100, patch_size=40, nbs=4, nbo=8,  max_ratio=0.85, mutual_check=True, fsc_error=2.5, transform_model="similarity")),
    ]
    specs = [ExperimentSpec(f"{p.modality.replace('+', '_')}_{name}", p, cfg) for p in pairs for name, cfg in cfgs]
    return run_batch(specs, z1, "zadanie1_summary.csv")


# ==============================================================================
# ZADANIE 3 (4.0): Po 4 próby RGB+RGB i RGB+IR z rosnącymi zniekształceniami
# ==============================================================================
def run_zadanie3(scene: np.ndarray, out_dir: Path) -> List[Dict]:
    print("\n=== ZADANIE 3 (4.0): Rosnące zniekształcenia (sztywne/afiniczne/elastyczne/mieszane) ===")
    z3 = out_dir / "zadanie3"
    deforms = [
        (DeformationSpec("1_sztywne",   "rigid",   tx=28, ty=-22),                                                                     "rigid",  3.0),
        (DeformationSpec("2_afiniczne", "affine",  tx=-30, ty=24, angle_deg=9, scale_x=1.07, scale_y=1.04, shear=0.02),                "affine", 4.0),
        (DeformationSpec("3_elastyczne","elastic", tx=10, ty=-8, amp_x=9.0, amp_y=7.5, period_x=240, period_y=220),                    "tps",   14.0),
        (DeformationSpec("4_mieszane",  "mixed",   tx=34, ty=-26, angle_deg=-12, scale_x=1.09, scale_y=0.95, shear=-0.03, amp_x=10, amp_y=8.5, period_x=250, period_y=230), "tps", 16.0),
    ]
    rows = []
    for mod in ("RGB+RGB", "RGB+IR"):
        mtag = mod.replace("+", "_")
        for spec, model, fsc_err in deforms:
            pair = create_test_pair(scene, spec, mod)
            save_pair_overview(pair, z3 / f"overview_{mtag}_{spec.name}.png")
            cfg = MSPIIFDConfig(n_octaves=3, n_layers=3, g_sigma=1.5, harris_scale=5, n_points=1000, max_ratio=0.90, fsc_error=fsc_err, transform_model=model)
            row, res, tre = run_trial(ExperimentSpec(f"{mtag}_{spec.name}", pair, cfg), z3)
            # Fallback na obrazy gradientowe dla trudnych par RGB+IR (zgodnie z instrukcją)
            if mod == "RGB+IR" and (not res.success or tre["tre_mean_after"] >= tre["tre_mean_before"] * 0.85):
                cfg_g = MSPIIFDConfig(**{**cfg.to_dict(), "use_gradient_input": True})
                rg, res_g, tre_g = run_trial(ExperimentSpec(f"{mtag}_{spec.name}_grad", pair, cfg_g), z3)
                if res_g.success and tre_g["tre_mean_after"] < tre["tre_mean_after"]:
                    row = rg
            rows.append(row)
            print(f"  [{mtag:<7s}] {spec.name:<12s} | {row['model']:<6s} | grad={str(row['grad_in']):<5s} | inl={row['inliers']:3d} | "
                  f"TRE: {row['tre_before']:6.2f} -> {row['tre_after']:5.2f} px (<3px: {row['lt3_after_pct']:5.1f}%, dTRE: {row['dTRE_pct']:+6.1f}%)")
    export_csv(rows, z3 / "zadanie3_summary.csv")
    return rows


# ==============================================================================
# ZADANIE 4 (5.0): Ewaluacja na zbiorze UAV-TIRVIS + GMI, GNMI, GSSIM, GC, CD
# ==============================================================================
def run_zadanie4(out_dir: Path, uav_dir: Optional[str] = None, demo_uav: bool = False) -> Optional[Dict]:
    print("\n=== ZADANIE 4 (5.0): UAV-TIRVIS (TRE + GMI, GNMI, GSSIM, GC, CD) ===")
    z4 = out_dir / "zadanie4"
    z4.mkdir(parents=True, exist_ok=True)
    if uav_dir:
        dpath = Path(uav_dir)
    elif demo_uav:
        dpath = create_demo_uav_tirvis_folder(str(z4 / "demo_uav_tirvis"), n_pairs=5)
        print(f"  [DEMO] Utworzono zbiór testowy w strukturze UAV-TIRVIS: {dpath}")
    else:
        print("  Podaj --uav-dir <sciezka_do_zbioru_UAV_TIRVIS> (lub --demo-uav do testu).")
        return None

    pairs = load_uav_tirvis_dataset(str(dpath), max_width=800)
    if not pairs:
        print(f"  Brak poprawnych par w {dpath}")
        return None

    cfg = MSPIIFDConfig(n_octaves=3, n_layers=2, g_sigma=1.6, harris_scale=5, n_points=900, scl_flag=1, max_ratio=0.90, fsc_error=5.0, fsc_iters=800, fsc_repeats=1)
    rows = []
    for i, pair in enumerate(pairs):
        detailed = True  # zapis artefaktów dla par ze zbioru (do wyboru 2 par w sprawozdaniu pkt 6)
        if detailed:
            save_pair_overview(pair, z4 / f"overview_{pair.pair_id}.png")
        row, res, tre = run_trial(ExperimentSpec(pair.pair_id, pair, cfg, grad_metrics=True, save_artifacts=detailed), z4)
        if not res.success or tre["tre_mean_after"] >= tre["tre_mean_before"] * 0.9:
            rg, res_g, tre_g = run_trial(ExperimentSpec(f"{pair.pair_id}_grad", pair, MSPIIFDConfig(**{**cfg.to_dict(), "use_gradient_input": True}), True, detailed), z4)
            if res_g.success and tre_g["tre_mean_after"] < tre["tre_mean_after"]:
                row = rg
        rows.append(row)
        print(f"  [{i + 1:02d}/{len(pairs):02d}] {pair.pair_id:<18s} | inl={row['inliers']:3d} | TRE: {row['tre_before']:5.2f}->{row['tre_after']:4.2f} | "
              f"GMI={row['GMI']:.3f} GNMI={row['GNMI']:.3f} GSSIM={row['GSSIM']:.3f} GC={row['GC']:.3f} CD={row['CD_px']:.2f}px")

    export_csv(rows, z4 / "zadanie4_per_pair.csv")
    mean_k = lambda k: round(float(np.nanmean([r[k] for r in rows])), 4)
    avg = {
        "n_pairs": len(rows), "success_pct": round(100.0 * sum(r["ok"] for r in rows) / len(rows), 2),
        **{f"mean_{k}": mean_k(k) for k in ("n_gt", "tre_before", "med_before", "lt3_before_pct", "tre_after", "med_after", "lt3_after_pct", "dTRE_pct", "time_s", "GMI", "GNMI", "GSSIM", "GC", "CD_px")},
    }
    export_csv([avg], z4 / "zadanie4_dataset_averages.csv")
    (z4 / "zadanie4_dataset_averages.json").write_text(json.dumps(avg, indent=2), encoding="utf-8")
    print("  Średnie dla zbioru:", json.dumps(avg, indent=2))
    return avg


def main() -> None:
    p = argparse.ArgumentParser(description="Lab 5 — Wariant 5: MS-PIIFD (Zadania 1–4)")
    p.add_argument("--zadanie", default="all", choices=["all", "1", "2", "3", "4"])
    p.add_argument("--scene", default=None)
    p.add_argument("--configs-json", default=None)
    p.add_argument("--uav-dir", default=None)
    p.add_argument("--demo-uav", action="store_true")
    p.add_argument("--output-dir", default="results_ms_piifd")
    a = p.parse_args()

    out = Path(a.output_dir)
    scene = load_or_create_scene(a.scene)
    custom = load_configs_from_json(a.configs_json) if a.configs_json else None
    if a.zadanie in ("all", "1", "2"):
        run_zadanie1(scene, out, custom)
    if a.zadanie in ("all", "3"):
        run_zadanie3(scene, out)
    if a.zadanie in ("all", "4"):
        run_zadanie4(out, a.uav_dir, a.demo_uav)
    print(f"\nGotowe! Wyniki w: {out.resolve()}")


if __name__ == "__main__":
    main()
