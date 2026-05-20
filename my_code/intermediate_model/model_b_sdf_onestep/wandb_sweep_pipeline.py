"""
wandb sweep agent for Model_B_SDF_onestep hyperparameter search.

Called by run_sweep.sh — do not run directly.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

import wandb
import model
import pipeline

# prepared once, reused across all agent runs
_prepared_b = None


SWEEP_CONFIG = {
    "method": "grid",
    "metric": {"name": "xy_rmse_active", "goal": "minimize"},
    "parameters": {
        "scale_loss_weight":    {"values": [0.0, 0.1, 0.5]},
        "direction_loss_weight": {"values": [1.0, 1.5]},
        "cfg_guidance_scale":   {"values": [1.0, 1.5]},
    },
}


def _make_tag(cfg) -> str:
    s = f"{cfg.scale_loss_weight:.1f}".replace(".", "p")
    d = f"{cfg.direction_loss_weight:.1f}".replace(".", "p")
    g = f"{cfg.cfg_guidance_scale:.1f}".replace(".", "p")
    return f"crossattn_scale{s}_dir{d}_cfg{g}"


def _collect_metrics(out_dir: Path) -> dict:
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
        "xy_rmse_active":             gen.get("xy_rmse_active"),
        "xy_rmse":                    gen.get("xy_rmse"),
        "closer_to_init_active":      gen.get("closer_to_init_frac_active"),
        "delta_cosine_mean":          gen.get("delta_cosine_mean"),
        "sdf_mse":                    gen.get("sdf_mse"),
        "delta_mse":                  gen.get("delta_mse"),
        "n_active_pairs":             gen.get("n_active_pairs"),
        "contour_success_rate":       gen.get("contour_extraction_success_rate"),
        "rms_ratio_zero_over_true":   agg.get("mean_rms_ratio_zero_over_true"),
        "rms_ratio_shuf_over_true":   agg.get("mean_rms_ratio_shuf_over_true"),
        "pixel_corr_zero_vs_true":    agg.get("mean_pixel_corr_zero_vs_true"),
        "pixel_corr_shuf_vs_true":    agg.get("mean_pixel_corr_shuf_vs_true"),
        "best_val_epoch":             best.get("best_val_epoch"),
        "best_val_total":             best.get("best_val_total"),
        "max_thickness_gen":          gs.get("max_thickness_generated"),
        "max_thickness_true":         gs.get("max_thickness_true"),
        "mean_thickness_gen":         gs.get("mean_thickness_generated"),
        "mean_thickness_true":        gs.get("mean_thickness_true"),
        "le_thickness_mean_gen":      gs.get("le_thickness_mean_generated"),
        "le_thickness_mean_true":     gs.get("le_thickness_mean_true"),
        "le_thickness_max_gen":       gs.get("le_thickness_max_generated"),
        "le_thickness_max_true":      gs.get("le_thickness_max_true"),
        "max_camber_abs_gen":         gs.get("max_camber_abs_generated"),
        "max_camber_abs_true":        gs.get("max_camber_abs_true"),
        "x_max_thickness_gen":        gs.get("x_max_thickness_generated"),
        "x_max_thickness_true":       gs.get("x_max_thickness_true"),
    }


def train() -> None:
    global _prepared_b

    with wandb.init() as run:
        cfg     = wandb.config
        tag     = _make_tag(cfg)
        out_dir = Path(pipeline.output_root_a).parent / "Model_B_SDF_onestep_sweep" / tag

        run.name = tag

        # ---- set model constants -------------------------------------------
        model.SCALE_LOSS_WEIGHT                  = cfg.scale_loss_weight
        model.DIRECTION_LOSS_WEIGHT              = cfg.direction_loss_weight
        model.CFG_GUIDANCE_SCALE                 = cfg.cfg_guidance_scale
        model.RUN_TAG                            = tag
        model.MODEL_B_SDF_ONESTEP_CHECKPOINT_TAG = tag
        model.OUTPUT_DIR     = str(out_dir)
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

        # ---- prepare data (once) -------------------------------------------
        if _prepared_b is None:
            print("Preparing data...")
            _prepared_b = pipeline.prepare_data_b_onestep()

        # ---- train ---------------------------------------------------------
        model.main(_prepared_b)

        # ---- log metrics ---------------------------------------------------
        metrics = _collect_metrics(out_dir)
        wandb.log(metrics)
        print(f"\nLogged {len(metrics)} metrics for run: {tag}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--sweep-name",    required=True)
    parser.add_argument("--wandb-project", required=True)
    parser.add_argument("--count",         type=int, default=50)
    args = parser.parse_args()

    sweep_config = {**SWEEP_CONFIG, "name": args.sweep_name}

    sweep_id = wandb.sweep(sweep_config, project=args.wandb_project)
    print(f"\nCreated sweep: {sweep_id}")
    print(f"Project: {args.wandb_project}  |  Name: {args.sweep_name}")
    print(f"Grid size: {3 * 2 * 2} = 12 combinations  (count cap: {args.count})\n")

    wandb.agent(sweep_id, function=train, count=args.count)


if __name__ == "__main__":
    main()
