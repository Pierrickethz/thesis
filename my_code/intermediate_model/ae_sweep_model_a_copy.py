from __future__ import annotations

import itertools
import json
from copy import deepcopy
from pathlib import Path

import pandas as pd

import pipeline as base
from models import model_a_copy as model_a


repo_root = Path(__file__).resolve().parent.parent.parent


SWEEP_NAME = "ae_only_model_a_copy"
FRACTIONS = [100]

# Edit these lists for your sweep ranges.
AE_CHANNEL_OPTIONS = [
    (8, 16, 32),
    (12, 24, 48),
    (16, 32, 64),
    (20, 40, 80),
    (24, 48, 96),
]
AE_LR_OPTIONS = [
    1.25e-4,
    2.5e-4,
    5e-4,
    1e-3,
    2e-3,
]
AE_BATCH_SIZE_OPTIONS = [
    32,
    48,
    64,
    80,
    96,
    112,
    128,
]
AE_NEAR_ZERO_THRESHOLD_OPTIONS = [
    0.00125,
    0.0025,
    0.005,
    0.0075,
    0.010,
    0.0125,
    0.015,
    0.0175,
    0.020,
]
AE_NEAR_ZERO_WEIGHT_OPTIONS = [
    0.0,
    0.01,
    0.02,
    0.05,
    0.1,
    0.2,
]
AE_EPOCH_OPTIONS = [
    60,
    90,
    120,
    150,
    180,
    210,
    240,
]
AE_GRAD_CLIP_OPTIONS = [
    0.125,
    0.25,
    0.375,
    0.5,
    0.625,
    0.75,
    0.875,
    1.0,
    1.125,
    1.25,
    1.375,
    1.5,
    1.625,
    1.75,
    1.875,
    2.0,
]

# Keep the rest of model_a_copy fixed.
SAVE_DIFFUSION_PLOTS = True
SAVE_TRAINING_PLOTS = False
SAVE_AE_CHECKPOINT = False
SAVE_DIFFUSION_CHECKPOINT = False


def ensure_dir(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    return path


def save_json(obj, path: Path) -> None:
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2)


def load_json(path: Path) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def format_float_tag(value: float) -> str:
    return f"{value:.0e}".replace("-0", "-").replace("+0", "")


def build_run_tag(config: dict) -> str:
    channels = "-".join(str(v) for v in config["channels"])
    return (
        f"ch{channels}_"
        f"lr{format_float_tag(config['lr'])}_"
        f"bs{config['batch_size']}_"
        f"nzt{str(config['near_zero_threshold']).replace('.', 'p')}_"
        f"nzw{str(config['near_zero_weight']).replace('.', 'p')}_"
        f"ep{config['epochs']}_"
        f"gc{str(config['grad_clip']).replace('.', 'p')}"
    )


def build_sweep_configs() -> list[dict]:
    configs = []
    for values in itertools.product(
        AE_CHANNEL_OPTIONS,
        AE_LR_OPTIONS,
        AE_BATCH_SIZE_OPTIONS,
        AE_NEAR_ZERO_THRESHOLD_OPTIONS,
        AE_NEAR_ZERO_WEIGHT_OPTIONS,
        AE_EPOCH_OPTIONS,
        AE_GRAD_CLIP_OPTIONS,
    ):
        channels, lr, batch_size, near_zero_threshold, near_zero_weight, epochs, grad_clip = values
        config = {
            "channels": tuple(channels),
            "lr": float(lr),
            "batch_size": int(batch_size),
            "near_zero_threshold": float(near_zero_threshold),
            "near_zero_weight": float(near_zero_weight),
            "epochs": int(epochs),
            "grad_clip": float(grad_clip),
        }
        config["run_tag"] = build_run_tag(config)
        configs.append(config)
    return configs


def configure_model_for_run(fraction: int, config: dict, run_root: Path) -> None:
    model_a.DATA_DIR = str(base.data_dir_a)
    model_a.CACHE_DIR = str(base.cache_dir_a)
    model_a.TRAIN_FRACTION = fraction
    model_a.OUTPUT_DIR = str(run_root / f"frac{fraction}")
    model_a.CHECKPOINT_DIR = str(run_root / "checkpoints")
    model_a.SEED = base.seed
    model_a.BATCH_SIZE = base.batch_size
    model_a.EPOCHS = base.epochs_a
    model_a.LR = base.lr
    model_a.H = base.H
    model_a.W = base.W
    model_a.T = base.t_a
    model_a.CLAMP = base.clamp
    model_a.PAD_X_FRAC = base.pad_x_frac
    model_a.PAD_Y_FRAC = base.pad_y_frac
    model_a.SDF_CACHE_CHUNK_SIZE = base.sdf_cache_chunk_size
    model_a.FORCE_TRAIN = base.force_train
    model_a.SAVE_TRAINING_PLOTS = SAVE_TRAINING_PLOTS
    model_a.SAVE_DIFFUSION_PLOTS = SAVE_DIFFUSION_PLOTS
    model_a.SAVE_AE_CHECKPOINT = SAVE_AE_CHECKPOINT
    model_a.SAVE_DIFFUSION_CHECKPOINT = SAVE_DIFFUSION_CHECKPOINT

    model_a.SDF_AE_CHANNELS = tuple(config["channels"])
    model_a.SDF_AE_LR = config["lr"]
    model_a.SDF_AE_BATCH_SIZE = config["batch_size"]
    model_a.SDF_AE_NEAR_ZERO_THRESHOLD = config["near_zero_threshold"]
    model_a.SDF_AE_NEAR_ZERO_WEIGHT = config["near_zero_weight"]
    model_a.SDF_AE_EPOCHS = config["epochs"]
    model_a.SDF_AE_GRAD_CLIP = config["grad_clip"]

    model_a.SDF_AE_CHECKPOINT_TAG = f"64x64_spatial16x16x4_copy_{config['run_tag']}"
    model_a.MODEL_A_NEW_CHECKPOINT_TAG = f"spatial16x16x4_copy_{config['run_tag']}"


def collect_run_metrics(run_output_dir: Path) -> dict:
    metrics_dir = run_output_dir / "metrics"
    ae_metrics = load_json(metrics_dir / "sdf_ae_test_metrics_a_new.json")
    generation_metrics = load_json(metrics_dir / "generation_metrics_a_new.json")
    noise_metrics = load_json(metrics_dir / "test_noise_metrics_a_new.json")
    metadata = load_json(run_output_dir / "run_metadata.json")
    return {
        "ae_recon_mse": ae_metrics.get("recon_mse"),
        "ae_recon_mae": ae_metrics.get("recon_mae"),
        "ae_valid_sdf_rate": ae_metrics.get("recon_valid_sdf_rate"),
        "ddm_test_total_loss": noise_metrics.get("test_total_loss"),
        "ddm_test_latent_loss": noise_metrics.get("test_latent_loss"),
        "ddm_test_alpha_loss": noise_metrics.get("test_alpha_loss"),
        "gen_mse": generation_metrics.get("mse"),
        "gen_mae": generation_metrics.get("mae"),
        "gen_chamfer": generation_metrics.get("chamfer_distance"),
        "gen_iou": generation_metrics.get("iou"),
        "checkpoint_tag": metadata.get("checkpoint_tag"),
        "ae_checkpoint_path": metadata.get("ae_checkpoint_path"),
    }


def main() -> None:
    prepared = base.prepare_data_a()
    sweep_root = ensure_dir(repo_root / "outputs" / "model_a_copy" / "ae_sweeps" / SWEEP_NAME)
    save_json(
        {
            "fractions": FRACTIONS,
            "ae_channels": [list(v) for v in AE_CHANNEL_OPTIONS],
            "ae_lr": AE_LR_OPTIONS,
            "ae_batch_size": AE_BATCH_SIZE_OPTIONS,
            "ae_near_zero_threshold": AE_NEAR_ZERO_THRESHOLD_OPTIONS,
            "ae_near_zero_weight": AE_NEAR_ZERO_WEIGHT_OPTIONS,
            "ae_epochs": AE_EPOCH_OPTIONS,
            "ae_grad_clip": AE_GRAD_CLIP_OPTIONS,
            "save_diffusion_plots": SAVE_DIFFUSION_PLOTS,
        },
        sweep_root / "sweep_config.json",
    )

    results: list[dict] = []
    configs = build_sweep_configs()
    print(f"Running {len(configs)} AE sweep configs for model_a_copy")

    for run_idx, config in enumerate(configs, start=1):
        print(f"\n[{run_idx}/{len(configs)}] {config['run_tag']}")
        for fraction in FRACTIONS:
            run_root = ensure_dir(sweep_root / config["run_tag"])
            configure_model_for_run(fraction=fraction, config=config, run_root=run_root)
            run_config = deepcopy(config)
            run_config["fraction"] = fraction
            save_json(run_config, run_root / "ae_run_config.json")

            status = "ok"
            error_message = None
            try:
                model_a.main(prepared)
                run_output_dir = run_root / f"frac{fraction}"
                metrics = collect_run_metrics(run_output_dir)
            except Exception as exc:
                status = "failed"
                error_message = str(exc)
                metrics = {}

            result_row = {
                "status": status,
                "error": error_message,
                "fraction": fraction,
                **config,
                **metrics,
            }
            results.append(result_row)
            pd.DataFrame(results).to_csv(sweep_root / "sweep_results.csv", index=False)
            save_json(results, sweep_root / "sweep_results.json")

    if results:
        ok_rows = [row for row in results if row["status"] == "ok" and row.get("gen_mse") is not None]
        if ok_rows:
            best = min(ok_rows, key=lambda row: row["gen_mse"])
            save_json(best, sweep_root / "best_by_gen_mse.json")
            print("\nBest config by gen_mse:")
            print(json.dumps(best, indent=2))


if __name__ == "__main__":
    main()
