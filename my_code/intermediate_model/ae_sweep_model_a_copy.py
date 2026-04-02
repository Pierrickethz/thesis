from __future__ import annotations

import argparse
import itertools
import json
import random
from copy import deepcopy
from pathlib import Path

import pandas as pd
import wandb

import pipeline as base
from models import model_a_copy as model_a


repo_root = Path(__file__).resolve().parent.parent.parent


SWEEP_NAME = "ae_only_model_a_copy"
FRACTIONS = [100]

# Edit these lists for your sweep ranges.
AE_CHANNEL_OPTIONS = [
    (8, 8, 8),
    (12, 12, 12),
    (16, 16, 16),
    (20, 20, 20),
    (24, 24, 24),
    (8, 16, 32),
    (12, 24, 48),
    (16, 32, 64),
    (20, 40, 80),
    (24, 48, 96),
    (16, 24, 32),
    (16, 32, 48),
    (24, 32, 48),
    (24, 40, 64),
    (32, 48, 64),
]
AE_LR_OPTIONS = [
    1e-4,
    1.25e-4,
    2e-4,
    2.5e-4,
    5e-4,
    7.5e-4,
    1e-3,
    1.5e-3,
    2e-3,
]
AE_BATCH_SIZE_OPTIONS = [
    16,
    32,
    48,
    64,
    80,
    96,
    112,
    128,
]
AE_NEAR_ZERO_THRESHOLD_OPTIONS = [
    0.001,
    0.00125,
    0.0025,
    0.00375,
    0.005,
    0.00625,
    0.0075,
    0.00875,
    0.010,
    0.01125,
    0.0125,
    0.01375,
    0.015,
    0.01625,
    0.0175,
    0.01875,
    0.020,
]
AE_NEAR_ZERO_WEIGHT_OPTIONS = [
    0.0,
    0.005,
    0.01,
    0.02,
    0.03,
    0.05,
    0.075,
    0.1,
    0.15,
    0.2,
]
AE_EPOCH_OPTIONS = [
    30,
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
    2.5,
    3.0,
]
AE_WEIGHT_DECAY_OPTIONS = [
    0.0,
    1e-6,
    1e-5,
    1e-4,
    1e-3,
]
AE_LOSS_TYPE_OPTIONS = [
    "mse",
    "l1",
    "mse_l1",
]
AE_NEAR_ZERO_LOSS_TYPE_OPTIONS = [
    "mse",
    "l1",
    "mse_l1",
]
AE_SCHEDULER_TYPE_OPTIONS = [
    "none",
    "plateau",
    "cosine",
]
AE_SCHEDULER_PATIENCE_OPTIONS = [
    5,
    10,
    20,
]
AE_SCHEDULER_FACTOR_OPTIONS = [
    0.125,
    0.25,
    0.5,
]
AE_EARLY_STOPPING_PATIENCE_OPTIONS = [
    None,
    10,
    20,
    30,
]
AE_MIN_DELTA_OPTIONS = [
    0.0,
    1e-6,
    1e-5,
    1e-4,
]
AE_ACTIVATION_OPTIONS = [
    "gelu",
    "silu",
    "leaky_relu",
]
AE_NORM_TYPE_OPTIONS = [
    "none",
    "batch",
    "group",
]
AE_DROPOUT_OPTIONS = [
    0.0,
    0.125,
    0.25,
]
AE_UPSAMPLE_MODE_OPTIONS = [
    "nearest",
    "bilinear",
]

# Keep the rest of model_a_copy fixed.
SAVE_DIFFUSION_PLOTS = True
SAVE_TRAINING_PLOTS = False
SAVE_AE_CHECKPOINT = False
SAVE_DIFFUSION_CHECKPOINT = False


def parse_args():
    parser = argparse.ArgumentParser(description="AE-only sweep for model_a_copy with fixed latent shape.")
    parser.add_argument("--count", type=int, default=None, help="Optional random subset size from the full config grid.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed used when --count is set.")
    parser.add_argument("--sweep-name", default=SWEEP_NAME, help="Output subfolder name under outputs/model_a_copy/ae_sweeps.")
    parser.add_argument("--wandb-project", default="model_a_copy_ae_sweep", help="W&B project name.")
    parser.add_argument("--wandb-group", default=None, help="Optional W&B group. Defaults to sweep-name.")
    parser.add_argument("--batch-size-configs", type=int, default=None, help="Optional number of configs per execution batch.")
    parser.add_argument("--batch-index", type=int, default=0, help="0-based batch index when --batch-size-configs is used.")
    return parser.parse_args()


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
        f"gc{str(config['grad_clip']).replace('.', 'p')}_"
        f"wd{format_float_tag(config['weight_decay'])}_"
        f"loss{config['loss_type']}_"
        f"nzloss{config['near_zero_loss_type']}_"
        f"sch{config['scheduler_type']}_"
        f"act{config['activation']}_"
        f"norm{config['norm_type']}_"
        f"do{str(config['dropout']).replace('.', 'p')}_"
        f"up{config['upsample_mode']}"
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
        AE_WEIGHT_DECAY_OPTIONS,
        AE_LOSS_TYPE_OPTIONS,
        AE_NEAR_ZERO_LOSS_TYPE_OPTIONS,
        AE_SCHEDULER_TYPE_OPTIONS,
        AE_SCHEDULER_PATIENCE_OPTIONS,
        AE_SCHEDULER_FACTOR_OPTIONS,
        AE_EARLY_STOPPING_PATIENCE_OPTIONS,
        AE_MIN_DELTA_OPTIONS,
        AE_ACTIVATION_OPTIONS,
        AE_NORM_TYPE_OPTIONS,
        AE_DROPOUT_OPTIONS,
        AE_UPSAMPLE_MODE_OPTIONS,
    ):
        (
            channels,
            lr,
            batch_size,
            near_zero_threshold,
            near_zero_weight,
            epochs,
            grad_clip,
            weight_decay,
            loss_type,
            near_zero_loss_type,
            scheduler_type,
            scheduler_patience,
            scheduler_factor,
            early_stopping_patience,
            min_delta,
            activation,
            norm_type,
            dropout,
            upsample_mode,
        ) = values
        config = {
            "channels": tuple(channels),
            "lr": float(lr),
            "batch_size": int(batch_size),
            "near_zero_threshold": float(near_zero_threshold),
            "near_zero_weight": float(near_zero_weight),
            "epochs": int(epochs),
            "grad_clip": float(grad_clip),
            "weight_decay": float(weight_decay),
            "loss_type": str(loss_type),
            "near_zero_loss_type": str(near_zero_loss_type),
            "scheduler_type": str(scheduler_type),
            "scheduler_patience": int(scheduler_patience),
            "scheduler_factor": float(scheduler_factor),
            "early_stopping_patience": None if early_stopping_patience is None else int(early_stopping_patience),
            "min_delta": float(min_delta),
            "activation": str(activation),
            "norm_type": str(norm_type),
            "dropout": float(dropout),
            "upsample_mode": str(upsample_mode),
        }
        config["run_tag"] = build_run_tag(config)
        configs.append(config)
    return configs


def sample_random_config(rng: random.Random) -> dict:
    config = {
        "channels": tuple(rng.choice(AE_CHANNEL_OPTIONS)),
        "lr": float(rng.choice(AE_LR_OPTIONS)),
        "batch_size": int(rng.choice(AE_BATCH_SIZE_OPTIONS)),
        "near_zero_threshold": float(rng.choice(AE_NEAR_ZERO_THRESHOLD_OPTIONS)),
        "near_zero_weight": float(rng.choice(AE_NEAR_ZERO_WEIGHT_OPTIONS)),
        "epochs": int(rng.choice(AE_EPOCH_OPTIONS)),
        "grad_clip": float(rng.choice(AE_GRAD_CLIP_OPTIONS)),
        "weight_decay": float(rng.choice(AE_WEIGHT_DECAY_OPTIONS)),
        "loss_type": str(rng.choice(AE_LOSS_TYPE_OPTIONS)),
        "near_zero_loss_type": str(rng.choice(AE_NEAR_ZERO_LOSS_TYPE_OPTIONS)),
        "scheduler_type": str(rng.choice(AE_SCHEDULER_TYPE_OPTIONS)),
        "scheduler_patience": int(rng.choice(AE_SCHEDULER_PATIENCE_OPTIONS)),
        "scheduler_factor": float(rng.choice(AE_SCHEDULER_FACTOR_OPTIONS)),
        "early_stopping_patience": rng.choice(AE_EARLY_STOPPING_PATIENCE_OPTIONS),
        "min_delta": float(rng.choice(AE_MIN_DELTA_OPTIONS)),
        "activation": str(rng.choice(AE_ACTIVATION_OPTIONS)),
        "norm_type": str(rng.choice(AE_NORM_TYPE_OPTIONS)),
        "dropout": float(rng.choice(AE_DROPOUT_OPTIONS)),
        "upsample_mode": str(rng.choice(AE_UPSAMPLE_MODE_OPTIONS)),
    }
    if config["early_stopping_patience"] is not None:
        config["early_stopping_patience"] = int(config["early_stopping_patience"])
    config["run_tag"] = build_run_tag(config)
    return config


def select_configs(count: int | None, seed: int) -> tuple[list[dict], int | None]:
    if count is None:
        configs = build_sweep_configs()
        return configs, len(configs)

    rng = random.Random(seed)
    configs: list[dict] = []
    seen_tags: set[str] = set()
    max_attempts = max(1000, count * 50)
    attempts = 0
    while len(configs) < count and attempts < max_attempts:
        cfg = sample_random_config(rng)
        attempts += 1
        if cfg["run_tag"] in seen_tags:
            continue
        seen_tags.add(cfg["run_tag"])
        configs.append(cfg)
    return configs, None


def slice_batch(configs: list[dict], batch_size_configs: int | None, batch_index: int) -> tuple[list[dict], dict]:
    if batch_size_configs is None:
        return configs, {
            "batch_size_configs": None,
            "batch_index": 0,
            "batch_count": 1,
            "batch_start": 0,
            "batch_end": len(configs),
        }
    if batch_size_configs <= 0:
        raise ValueError("batch_size_configs must be > 0")
    batch_count = (len(configs) + batch_size_configs - 1) // batch_size_configs
    if batch_index < 0 or batch_index >= batch_count:
        raise ValueError(f"batch_index must be in [0, {batch_count - 1}]")
    start = batch_index * batch_size_configs
    end = min(len(configs), start + batch_size_configs)
    return configs[start:end], {
        "batch_size_configs": batch_size_configs,
        "batch_index": batch_index,
        "batch_count": batch_count,
        "batch_start": start,
        "batch_end": end,
    }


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
    model_a.SDF_AE_WEIGHT_DECAY = config["weight_decay"]
    model_a.SDF_AE_LOSS_TYPE = config["loss_type"]
    model_a.SDF_AE_NEAR_ZERO_LOSS_TYPE = config["near_zero_loss_type"]
    model_a.SDF_AE_SCHEDULER_TYPE = config["scheduler_type"]
    model_a.SDF_AE_SCHEDULER_PATIENCE = config["scheduler_patience"]
    model_a.SDF_AE_SCHEDULER_FACTOR = config["scheduler_factor"]
    model_a.SDF_AE_EARLY_STOPPING_PATIENCE = config["early_stopping_patience"]
    model_a.SDF_AE_MIN_DELTA = config["min_delta"]
    model_a.SDF_AE_ACTIVATION = config["activation"]
    model_a.SDF_AE_NORM_TYPE = config["norm_type"]
    model_a.SDF_AE_DROPOUT = config["dropout"]
    model_a.SDF_AE_UPSAMPLE_MODE = config["upsample_mode"]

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
    args = parse_args()
    print("[ae_sweep_model_a_copy] starting prepare_data_a()")
    prepared = base.prepare_data_a()
    print("[ae_sweep_model_a_copy] finished prepare_data_a()")
    sweep_root = ensure_dir(repo_root / "outputs" / "model_a_copy" / "ae_sweeps" / args.sweep_name)
    selected_configs, full_grid_count = select_configs(count=args.count, seed=args.seed)
    print(f"[ae_sweep_model_a_copy] selected {len(selected_configs)} configs")
    configs, batch_info = slice_batch(selected_configs, batch_size_configs=args.batch_size_configs, batch_index=args.batch_index)
    print(
        "[ae_sweep_model_a_copy] batch info: "
        f"index={batch_info['batch_index']} "
        f"count={batch_info['batch_count']} "
        f"start={batch_info['batch_start']} "
        f"end={batch_info['batch_end']}"
    )
    wandb_group = args.wandb_group or args.sweep_name
    save_json(
        {
            "fractions": FRACTIONS,
            "full_grid_count": full_grid_count,
            "selected_count": len(selected_configs),
            "batch_selected_count": len(configs),
            "selection_seed": args.seed,
            "wandb_project": args.wandb_project,
            "wandb_group": wandb_group,
            **batch_info,
            "ae_channels": [list(v) for v in AE_CHANNEL_OPTIONS],
            "ae_lr": AE_LR_OPTIONS,
            "ae_batch_size": AE_BATCH_SIZE_OPTIONS,
            "ae_near_zero_threshold": AE_NEAR_ZERO_THRESHOLD_OPTIONS,
            "ae_near_zero_weight": AE_NEAR_ZERO_WEIGHT_OPTIONS,
            "ae_epochs": AE_EPOCH_OPTIONS,
            "ae_grad_clip": AE_GRAD_CLIP_OPTIONS,
            "ae_weight_decay": AE_WEIGHT_DECAY_OPTIONS,
            "ae_loss_type": AE_LOSS_TYPE_OPTIONS,
            "ae_near_zero_loss_type": AE_NEAR_ZERO_LOSS_TYPE_OPTIONS,
            "ae_scheduler_type": AE_SCHEDULER_TYPE_OPTIONS,
            "ae_scheduler_patience": AE_SCHEDULER_PATIENCE_OPTIONS,
            "ae_scheduler_factor": AE_SCHEDULER_FACTOR_OPTIONS,
            "ae_early_stopping_patience": AE_EARLY_STOPPING_PATIENCE_OPTIONS,
            "ae_min_delta": AE_MIN_DELTA_OPTIONS,
            "ae_activation": AE_ACTIVATION_OPTIONS,
            "ae_norm_type": AE_NORM_TYPE_OPTIONS,
            "ae_dropout": AE_DROPOUT_OPTIONS,
            "ae_upsample_mode": AE_UPSAMPLE_MODE_OPTIONS,
            "save_diffusion_plots": SAVE_DIFFUSION_PLOTS,
        },
        sweep_root / "sweep_config.json",
    )

    results: list[dict] = []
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
            metrics = {}
            wandb_run = wandb.init(
                project=args.wandb_project,
                group=wandb_group,
                name=f"{config['run_tag']}_frac{fraction}",
                config={
                    **run_config,
                    "latent_h": model_a.SDF_AE_LATENT_H,
                    "latent_w": model_a.SDF_AE_LATENT_W,
                    "latent_channels": model_a.SDF_AE_LATENT_CHANNELS,
                    "sweep_name": args.sweep_name,
                    **batch_info,
                },
                reinit=True,
            )
            try:
                model_a.main(prepared)
                run_output_dir = run_root / f"frac{fraction}"
                metrics = collect_run_metrics(run_output_dir)
            except Exception as exc:
                status = "failed"
                error_message = str(exc)
                wandb_run.summary["error"] = error_message

            result_row = {
                "status": status,
                "error": error_message,
                "fraction": fraction,
                **config,
                **metrics,
            }
            wandb.log(result_row)
            for key, value in result_row.items():
                if key not in {"error"}:
                    wandb_run.summary[key] = value
            wandb_run.finish()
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
