"""
Hyperparameter sweep for Model_B_SDF_onestep — logged to Weights & Biases.

Setup (once on the cluster):
    pip install wandb
    wandb login          # paste your API key from wandb.ai/settings

Usage:
    python3 run_sweep.py                     # run all configs (1-6)
    python3 run_sweep.py --cfgs 1 3 5        # run specific config IDs
    python3 run_sweep.py --include-baseline  # also re-run cfg 0 (already done)
    python3 run_sweep.py --dry-run           # print plan without training

Ablation plan:
  cfg 0  scale=0.5  dir=1.0  cfg_g=1.0   BASELINE (already done, skipped by default)
  cfg 1  scale=0.1  dir=1.0  cfg_g=1.0   isolate: scale reduction only
  cfg 2  scale=0.0  dir=1.0  cfg_g=1.0   isolate: no scale loss
  cfg 3  scale=0.5  dir=1.0  cfg_g=1.5   isolate: CFG only
  cfg 4  scale=0.5  dir=1.5  cfg_g=1.0   isolate: moderate direction boost
  cfg 5  scale=0.1  dir=1.0  cfg_g=1.5   combine: scale + CFG
  cfg 6  scale=0.1  dir=1.5  cfg_g=1.5   combine: scale + direction + CFG

After all runs: go to wandb project → Table → Export CSV → send to Claude.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

import model
import pipeline

try:
    import wandb
    WANDB_AVAILABLE = True
except ImportError:
    WANDB_AVAILABLE = False
    print("WARNING: wandb not installed. Run: pip install wandb")


# ---------------------------------------------------------------------------
# Sweep configuration table
# ---------------------------------------------------------------------------

SWEEP_CONFIGS = [
    {"id": 0, "scale": 0.5, "dir": 1.0, "cfg_g": 1.0, "is_baseline": True},
    {"id": 1, "scale": 0.1, "dir": 1.0, "cfg_g": 1.0, "is_baseline": False},
    {"id": 2, "scale": 0.0, "dir": 1.0, "cfg_g": 1.0, "is_baseline": False},
    {"id": 3, "scale": 0.5, "dir": 1.0, "cfg_g": 1.5, "is_baseline": False},
    {"id": 4, "scale": 0.5, "dir": 1.5, "cfg_g": 1.0, "is_baseline": False},
    {"id": 5, "scale": 0.1, "dir": 1.0, "cfg_g": 1.5, "is_baseline": False},
    {"id": 6, "scale": 0.1, "dir": 1.5, "cfg_g": 1.5, "is_baseline": False},
]

WANDB_PROJECT = "model_b_sdf_sweep"


def _make_tag(cfg: dict) -> str:
    s = f"{cfg['scale']:.1f}".replace(".", "p")
    d = f"{cfg['dir']:.1f}".replace(".", "p")
    g = f"{cfg['cfg_g']:.1f}".replace(".", "p")
    return (
        f"crossattn_scale{s}_dir{d}_cfg{g}_sweep{cfg['id']}"
    )


def _collect_metrics(out_dir: Path) -> dict:
    """Read key metrics from the output JSON written by model.main()."""
    import json

    summary_json = out_dir / "metrics_summary_readable.json"
    if not summary_json.exists():
        return {}

    with open(summary_json) as f:
        full = json.load(f)

    gen   = full.get("one_step_generation", {})
    cond  = full.get("conditioning_response", {})
    train = full.get("training", {})
    gs    = gen.get("airfoil_statistics_generated_vs_true", {})

    agg   = cond.get("aggregate", {})
    best  = train.get("best", {})

    return {
        # geometry accuracy
        "xy_rmse_active":            gen.get("xy_rmse_active"),
        "xy_rmse":                   gen.get("xy_rmse"),
        "closer_to_init_active":     gen.get("closer_to_init_frac_active"),
        "delta_cosine_mean":         gen.get("delta_cosine_mean"),
        "sdf_mse":                   gen.get("sdf_mse"),
        "delta_mse":                 gen.get("delta_mse"),
        "contour_success_rate":      gen.get("contour_extraction_success_rate"),
        "n_active_pairs":            gen.get("n_active_pairs"),
        # conditioning health
        "rms_ratio_zero_over_true":  agg.get("mean_rms_ratio_zero_over_true"),
        "rms_ratio_shuf_over_true":  agg.get("mean_rms_ratio_shuf_over_true"),
        "pixel_corr_zero_vs_true":   agg.get("mean_pixel_corr_zero_vs_true"),
        "pixel_corr_shuf_vs_true":   agg.get("mean_pixel_corr_shuf_vs_true"),
        # training dynamics
        "best_val_epoch":            best.get("best_val_epoch"),
        "best_val_total":            best.get("best_val_total"),
        # airfoil geometry
        "max_thickness_gen":         gs.get("max_thickness_generated"),
        "max_thickness_true":        gs.get("max_thickness_true"),
        "mean_thickness_gen":        gs.get("mean_thickness_generated"),
        "mean_thickness_true":       gs.get("mean_thickness_true"),
        "le_thickness_mean_gen":     gs.get("le_thickness_mean_generated"),
        "le_thickness_mean_true":    gs.get("le_thickness_mean_true"),
        "le_thickness_max_gen":      gs.get("le_thickness_max_generated"),
        "le_thickness_max_true":     gs.get("le_thickness_max_true"),
        "max_camber_abs_gen":        gs.get("max_camber_abs_generated"),
        "max_camber_abs_true":       gs.get("max_camber_abs_true"),
        "x_max_thickness_gen":       gs.get("x_max_thickness_generated"),
        "x_max_thickness_true":      gs.get("x_max_thickness_true"),
    }


def run_one(cfg: dict, prepared_b, sweep_dir: Path, dry_run: bool = False) -> None:
    tag     = _make_tag(cfg)
    out_dir = sweep_dir / f"cfg{cfg['id']}"
    done_marker = out_dir / ".sweep_done"

    print(
        f"\n{'='*70}\n"
        f"  Sweep cfg {cfg['id']}: scale={cfg['scale']}  dir={cfg['dir']}  cfg_g={cfg['cfg_g']}\n"
        f"  wandb run name: {tag}\n"
        f"{'='*70}"
    )

    if done_marker.exists():
        print(f"  [SKIP] already completed ({done_marker})")
        return

    if dry_run:
        print("  [DRY RUN] skipping training.")
        return

    # ---- configure model constants -----------------------------------------
    model.SCALE_LOSS_WEIGHT               = cfg["scale"]
    model.DIRECTION_LOSS_WEIGHT           = cfg["dir"]
    model.CFG_GUIDANCE_SCALE              = cfg["cfg_g"]
    model.RUN_TAG                         = tag
    model.MODEL_B_SDF_ONESTEP_CHECKPOINT_TAG = tag
    model.OUTPUT_DIR                      = str(out_dir)
    model.CHECKPOINT_DIR = str(
        Path(pipeline.repo_root) / "my_code" / "checkpoints" / "Model_B_SDF_onestep"
    )
    model.DATA_DIR       = str(pipeline.data_dir_a)
    model.CACHE_DIR      = str(pipeline.cache_dir_a)
    model.DEVICE         = "auto"
    model.TRAIN_FRACTION = 100
    model.SEED           = pipeline.seed
    model.BATCH_SIZE     = pipeline.batch_size
    model.H              = pipeline.H
    model.W              = pipeline.W
    model.EPOCHS         = 1200
    model.LR             = 5e-4
    model.T              = 100
    model.CLAMP          = pipeline.clamp
    model.PAD_X_FRAC     = pipeline.pad_x_frac
    model.PAD_Y_FRAC     = pipeline.pad_y_frac
    model.FORCE_TRAIN    = True
    model.SAVE_TRAINING_PLOTS    = False
    model.SAVE_DIFFUSION_PLOTS   = True
    model.SAVE_DIFFUSION_CHECKPOINT = True

    # ---- init wandb run ----------------------------------------------------
    run = None
    if WANDB_AVAILABLE:
        run = wandb.init(
            project=WANDB_PROJECT,
            name=tag,
            config={
                "cfg_id":              cfg["id"],
                "scale_loss_weight":   cfg["scale"],
                "direction_loss_weight": cfg["dir"],
                "cfg_guidance_scale":  cfg["cfg_g"],
                # fixed hyperparams for context
                "epochs":              1200,
                "lr":                  5e-4,
                "T":                   100,
                "hid_dim":             128,
                "cross_dim":           128,
                "airfoil_band_weight": 20.0,
                "cfg_drop_prob":       0.10,
                "wsampler_1to1":       True,
                "architecture":        "crossattn_x0pred",
                "conditioning_mode":   "no_alpha_anywhere",
            },
            reinit=True,
        )

    # ---- train -------------------------------------------------------------
    t0 = time.time()
    model.main(prepared_b)
    elapsed = time.time() - t0

    # ---- collect and log metrics -------------------------------------------
    metrics = _collect_metrics(out_dir)
    metrics["elapsed_hours"] = round(elapsed / 3600, 2)

    if run is not None:
        wandb.log(metrics)
        run.finish()
        print(f"  Logged to wandb: {WANDB_PROJECT} / {tag}")

    # ---- local done marker -------------------------------------------------
    done_marker.touch()
    print(f"  Done in {elapsed/3600:.2f}h  →  {out_dir}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cfgs", nargs="+", type=int)
    parser.add_argument("--include-baseline", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument(
        "--sweep-dir",
        type=str,
        default=None,
        help="Override output root (default: outputs/../Model_B_SDF_onestep_sweep)",
    )
    args = parser.parse_args()

    if not WANDB_AVAILABLE and not args.dry_run:
        print("ERROR: wandb is required. Install with:  pip install wandb  then  wandb login")
        sys.exit(1)

    sweep_dir = (
        Path(args.sweep_dir)
        if args.sweep_dir
        else Path(pipeline.output_root_a).parent / "Model_B_SDF_onestep_sweep"
    )
    sweep_dir.mkdir(parents=True, exist_ok=True)

    if args.cfgs:
        cfgs = [c for c in SWEEP_CONFIGS if c["id"] in args.cfgs]
    else:
        cfgs = [c for c in SWEEP_CONFIGS if not c["is_baseline"] or args.include_baseline]

    print(f"\nWandB project : {WANDB_PROJECT}")
    print(f"Sweep dir     : {sweep_dir}")
    print(f"Running cfgs  : {[c['id'] for c in cfgs]}")
    if args.dry_run:
        print("[DRY RUN]\n")
        for c in cfgs:
            print(f"  cfg {c['id']:>2}: scale={c['scale']}  dir={c['dir']}  cfg_g={c['cfg_g']}  →  {_make_tag(c)}")
        return

    print("\nPreparing data (once for all configs)...")
    prepared_b = pipeline.prepare_data_b_onestep()

    for cfg in cfgs:
        run_one(cfg, prepared_b, sweep_dir)

    print("\n\nAll configs done.")
    print(f"Go to https://wandb.ai → project '{WANDB_PROJECT}' → Table → Export CSV")


if __name__ == "__main__":
    main()
