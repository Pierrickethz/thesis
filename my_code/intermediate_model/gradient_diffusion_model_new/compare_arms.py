"""Compare diag_pipeline results across multiple ablation arms.

Usage (after all arms finished training + diag_pipeline ran):
    python3 compare_arms.py --suite logmag_n50_sweep
    python3 compare_arms.py --n_cases 50          # auto-discover all n50 arms
    python3 compare_arms.py --dirs outputs/gradient_ddpm_cp128_x0_progress_logmag001_n50 ...

Reads gradient_bottleneck_summary.json from each arm's diag_pipeline/ folder.
Falls back to rollout_eval_clip0.075.json if the summary is missing.
Prints a ranked table and writes compare_arms_<suite>.json.
"""
from __future__ import annotations
import argparse
import json
import math
from pathlib import Path

LOCAL = Path(__file__).resolve().parent

LOGMAG_N50_SWEEP_ARMS = (
    "x0_progress_logmag001",
    "x0_progress_logmag002",
    "x0_progress_logmag010",
    "x0_progress_logmag_dir005",
    "x0_progress_logmag_early_dir005",
    "x0_progress_logmag_wavy_dir005",
    "x0_progress_logmag_wavw05",
    "x0_progress_logmag_early_bigstep_soft",
    "x0_progress_logmag_wavy_bigstep_soft",
    "x0_progress_logmag_lr5e5",
    "x0_progress_logmag_lr2e4",
    "x0_progress_logmag_wide96",
)

LOGMAG_STRENGTH_N50_ARMS = (
    "x0_progress_logmag0005",
    "x0_progress_logmag001",
    "x0_progress_logmag002",
    "x0_progress_logmag0035",
    "x0_progress_logmag",
    "x0_progress_logmag0075",
    "x0_progress_logmag010",
    "x0_progress_logmag015",
)

LOGMAG_STEP_N50_ARMS = (
    "x0_progress_logmag_bwd2grad",
    "x0_progress_logmag_step2",
    "x0_progress_logmag_step3",
    "x0_progress_logmag_step5",
)

STEP5_SECOND_TRY_N50_ARMS = (
    "x0_progress_logmag0035",
    "x0_progress_logmag_beta002",
    "x0_progress_logmag_beta001",
    "x0_progress_logmag0035_beta002",
    "x0_progress_logmag0035_beta001",
    "x0_progress_logmag_bwd2grad",
    "x0_progress_logmag0035_bwd2grad",
    "x0_progress_logmag0035_dir002",
    "x0_progress_logmag0035_wavy_dir002",
)

LOGMAG_REFINE_N50_ARMS = (
    "x0_progress_logmag_lr5e5_dir002",
    "x0_progress_logmag_lr5e5_early_dir002",
    "x0_progress_logmag_lr5e5_early_dir005",
    "x0_progress_logmag_lr5e5_wavy_dir002",
    "x0_progress_logmag_lr5e5_wavw025",
    "x0_progress_logmag_lr5e5_wavw05",
)

LOGMAG_STATE_N50_ARMS = (
    "x0_progress_logmag_stateaug025",
    "x0_progress_logmag_stateaug050",
    "x0_progress_logmag_stateaug_all025",
    "x0_progress_logmag_lr5e5_stateaug025",
    "x0_progress_logmag_lr5e5_stateaug050",
    "x0_progress_logmag_lr5e5_stateaug025_dir002",
)

LOGMAG_NEXTGEN_N50_ARMS = (
    "x0_progress_logmag_selfcond",
    "x0_progress_logmag_selfcond_lr5e5",
    "x0_progress_logmag_selfcond_stateaug025",
    "x0_progress_logmag_selfcond_lr5e5_stateaug025",
    "x0_progress_logmag_dirvec005",
    "x0_progress_logmag_early_dirvec005",
    "x0_progress_logmag_lr5e5_early_dirvec005",
    "x0_progress_logmag_early_specialist",
    "x0_progress_logmag_lr5e5_early_specialist",
)

LOGMAG_HISTORY_N50_ARMS = (
    "x0_progress_logmag_hist_init",
    "x0_progress_logmag_hist_delta",
    "x0_progress_logmag_hist_both",
)

BWD2GRAD_WAVY_DIR_N50_ARMS = (
    "x0_progress_logmag_bwd2grad",
    "x0_progress_logmag_bwd2grad_wavy_dir005",
    "x0_progress_logmag_bwd2grad_wavy_dir010",
    "x0_progress_logmag_bwd2grad_wavy_dir020",
    "x0_progress_logmag_bwd2grad_wavy_dir050",
    "x0_progress_logmag_bwd2grad_wavy_dir100",
)

BWD2GRAD_WAVY_DIR_HIGH_N50_ARMS = (
    "x0_progress_logmag_bwd2grad_wavy_dir100",
    "x0_progress_logmag_bwd2grad_wavy_dir125",
    "x0_progress_logmag_bwd2grad_wavy_dir150",
    "x0_progress_logmag_bwd2grad_wavy_dir200",
    "x0_progress_logmag_bwd2grad_wavy_dir300",
    "x0_progress_logmag_bwd2grad_wavy_dir400",
    "x0_progress_logmag_bwd2grad_wavy_dir500",
)

BWD2GRAD_WAVY_DIR150_LOGMAG_N50_ARMS = (
    "x0_progress_logmag_bwd2grad_wavy_dir150",
    "x0_progress_logmag0005_bwd2grad_wavy_dir150",
    "x0_progress_logmag001_bwd2grad_wavy_dir150",
    "x0_progress_logmag002_bwd2grad_wavy_dir150",
    "x0_progress_logmag0035_bwd2grad_wavy_dir150",
    "x0_progress_logmag0075_bwd2grad_wavy_dir150",
    "x0_progress_logmag010_bwd2grad_wavy_dir150",
)

BWD2GRAD_WAVY_DIR150_EARLY_N50_ARMS = (
    "x0_progress_logmag_bwd2grad_wavy_dir150",
    "x0_progress_logmag_bwd2grad_wavy_dir150_early0125",
    "x0_progress_logmag_bwd2grad_wavy_dir150_early025",
    "x0_progress_logmag_bwd2grad_wavy_dir150_early0375",
    "x0_progress_logmag_bwd2grad_wavy_dir150_early050",
    "x0_progress_logmag_bwd2grad_wavy_dir150_early0625",
    "x0_progress_logmag_bwd2grad_wavy_dir150_early075",
)

SUITE_ARMS = {
    "logmag_n50_sweep": LOGMAG_N50_SWEEP_ARMS,
    "logmag_strength_n50": LOGMAG_STRENGTH_N50_ARMS,
    "logmag_step_n50": LOGMAG_STEP_N50_ARMS,
    "step5_second_try_n50": STEP5_SECOND_TRY_N50_ARMS,
    "logmag_refine_n50": LOGMAG_REFINE_N50_ARMS,
    "logmag_state_n50": LOGMAG_STATE_N50_ARMS,
    "logmag_nextgen_n50": LOGMAG_NEXTGEN_N50_ARMS,
    "logmag_history_n50": LOGMAG_HISTORY_N50_ARMS,
    "bwd2grad_wavy_dir_n50": BWD2GRAD_WAVY_DIR_N50_ARMS,
    "bwd2grad_wavy_dir_high_n50": BWD2GRAD_WAVY_DIR_HIGH_N50_ARMS,
    "bwd2grad_wavy_dir150_logmag_n50": BWD2GRAD_WAVY_DIR150_LOGMAG_N50_ARMS,
    "bwd2grad_wavy_dir150_early_n50": BWD2GRAD_WAVY_DIR150_EARLY_N50_ARMS,
}


def _load(path: Path):
    try:
        return json.loads(path.read_text())
    except Exception:
        return {}


def _f(v) -> str:
    if v is None or (isinstance(v, float) and not math.isfinite(v)):
        return "—"
    return f"{v:.3e}"


def _metrics_from_dir(d: Path) -> dict:
    """Extract key comparison metrics from one arm output dir."""
    summary = _load(d / "diag_pipeline" / "gradient_bottleneck_summary.json")
    km = summary.get("key_metrics", {})

    # fallback: read rollout JSON directly
    if not km.get("rollout_clip_0_075_xy_mse"):
        rj = _load(d / "diag_pipeline" / "rollout" / "rollout_eval_clip0.075.json") or \
             _load(d / "plots" / "rollout_eval_clip0.075.json")
        km["rollout_clip_0_075_xy_mse"] = rj.get("rollout_final_xy_mse_mean")
        km["rollout_clip_0_075_xy_mse_median"] = rj.get("rollout_final_xy_mse_median")

    if not km.get("one_step_xy_mse"):
        ms = _load(d / "eval" / "metrics_summary.json") or _load(d / "metrics" / "metrics_summary.json")
        km["one_step_xy_mse"] = (ms.get("DDM", {}).get("generation_metrics") or {}).get("xy_mse")

    return km


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--suite", choices=list(SUITE_ARMS), default=None)
    p.add_argument("--n_cases", type=int, default=None, help="Auto-discover all arms with this n (e.g. 50)")
    p.add_argument("--dirs", nargs="+", default=[], help="Explicit output dirs to compare")
    p.add_argument("--sort", default="rollout_clip", choices=["rollout_clip", "rollout_unclip", "one_step"],
                   help="Sort key")
    return p.parse_args()


def main():
    args = parse_args()

    dirs: list[Path] = []

    if args.suite:
        tag = f"n{args.n_cases}" if args.n_cases else "frac100"
        for arm in SUITE_ARMS[args.suite]:
            dirs.append(LOCAL / "outputs" / f"gradient_ddpm_cp128_{arm}_{tag}")

    elif args.n_cases:
        tag = f"_n{args.n_cases}"
        for d in sorted((LOCAL / "outputs").iterdir()):
            if d.is_dir() and tag in d.name:
                dirs.append(d)

    for d in args.dirs:
        dirs.append(Path(d))

    if not dirs:
        print("No arms found. Use --suite, --n_cases, or --dirs.")
        return

    rows = []
    for d in dirs:
        arm = d.name.replace("gradient_ddpm_cp128_", "")
        if not d.exists():
            rows.append({"arm": arm, "status": "not_trained", "dir": str(d)})
            continue
        km = _metrics_from_dir(d)
        rows.append({
            "arm": arm,
            "status": "ok" if km.get("rollout_clip_0_075_xy_mse") else "diag_missing",
            "rollout_clip": km.get("rollout_clip_0_075_xy_mse"),
            "rollout_unclip": km.get("rollout_unclipped_xy_mse"),
            "one_step": km.get("one_step_xy_mse"),
            "sw_xy_mse": km.get("smooth_to_wavy_xy_mse_median"),
            "sw_resid": km.get("smooth_to_wavy_model_residual_median"),
            "mag_ratio": km.get("global_magnitude_ratio_median"),
            "cos_norm": km.get("global_cos_norm_median"),
            "oracle_bottleneck": km.get("oracle_smooth_to_wavy_bottleneck"),
            "dir": str(d),
        })

    sort_key = {"rollout_clip": "rollout_clip", "rollout_unclip": "rollout_unclip", "one_step": "one_step"}[args.sort]
    rows.sort(key=lambda r: (r.get(sort_key) is None, r.get(sort_key) or float("inf")))

    # --- print table ---
    cols = [
        ("arm", 42),
        ("rollout_clip", 14),
        ("rollout_unclip", 14),
        ("one_step", 12),
        ("sw_xy_mse", 12),
        ("sw_resid", 10),
        ("mag_ratio", 10),
        ("oracle_bottleneck", 12),
        ("status", 12),
    ]
    header = "  ".join(f"{c:<{w}}" for c, w in cols)
    print("\n" + header)
    print("-" * len(header))
    for r in rows:
        row_str = "  ".join(
            f"{str(r.get(c, '—') if r.get(c) is not None else '—'):<{w}}"
            if c in ("arm", "oracle_bottleneck", "status")
            else f"{_f(r.get(c)):<{w}}"
            for c, w in cols
        )
        print(row_str)

    # --- save JSON ---
    suite_tag = args.suite or (f"n{args.n_cases}" if args.n_cases else "custom")
    out = LOCAL / f"compare_arms_{suite_tag}.json"
    out.write_text(json.dumps(rows, indent=2))
    print(f"\n-> {out}")


if __name__ == "__main__":
    main()
