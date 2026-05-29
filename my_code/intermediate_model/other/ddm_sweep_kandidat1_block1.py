from __future__ import annotations

import argparse
import csv
import json
import random
from pathlib import Path

import pipeline as base
import wandb
from models import model_a_kandidat1 as model_a


repo_root = Path(__file__).resolve().parent.parent.parent

SWEEP_NAME = "ddm_kandidat1_block1_refine"
FRACTIONS = [100]

LR_MIN = 4.0e-4
LR_MAX = 5.5e-4
EPOCH_MIN = 190
EPOCH_MAX = 240
END_X_MIN = 7.2e-3
END_X_MAX = 8.2e-3


def parse_args():
    parser = argparse.ArgumentParser(description="Refinement DDM sweep for Kandidat 1 with fixed AE and Block 1 params.")
    parser.add_argument("--count", type=int, default=None, help="Optional random subset size from the block-1 grid.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed used when --count is set.")
    parser.add_argument("--sweep-name", default=SWEEP_NAME, help="Output subfolder name under outputs/kandidat1_pipeline/ddm_sweeps.")
    parser.add_argument("--wandb-project", default="kandidat1_ddm_sweep", help="W&B project name.")
    parser.add_argument("--wandb-group", default="ddm_kandidat1_block1_refine", help="W&B group name.")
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


def build_run_tag(config: dict) -> str:
    lr_tag = f"{config['lr']:.0e}".replace("-0", "-").replace("+0", "")
    end_x_tag = str(config["end_x"]).replace(".", "p")
    return f"lr{lr_tag}_ep{config['epochs']}_endx{end_x_tag}"


def sample_random_config(rng: random.Random) -> dict:
    lr = rng.uniform(LR_MIN, LR_MAX)
    end_x = rng.uniform(END_X_MIN, END_X_MAX)
    config = {
        "lr": float(round(lr, 8)),
        "epochs": int(rng.randint(EPOCH_MIN, EPOCH_MAX)),
        "end_x": float(round(end_x, 5)),
    }
    config["run_tag"] = build_run_tag(config)
    return config


def select_configs(count: int | None, seed: int) -> tuple[list[dict], int | None]:
    rng = random.Random(seed)
    if count is None:
        count = 20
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


def configure_model_for_run(fraction: int, config: dict, run_root: Path) -> None:
    model_a.DATA_DIR = str(base.data_dir_a)
    model_a.CACHE_DIR = str(base.cache_dir_a)
    model_a.TRAIN_FRACTION = fraction
    model_a.OUTPUT_DIR = str(run_root / f"frac{fraction}")
    model_a.CHECKPOINT_DIR = str(run_root / "checkpoints")
    model_a.SEED = base.seed
    model_a.BATCH_SIZE = base.batch_size
    model_a.EPOCHS = config["epochs"]
    model_a.LR = config["lr"]
    model_a.H = base.H
    model_a.W = base.W
    model_a.T = base.t_a
    model_a.CLAMP = base.clamp
    model_a.PAD_X_FRAC = base.pad_x_frac
    model_a.PAD_Y_FRAC = base.pad_y_frac
    model_a.SDF_CACHE_CHUNK_SIZE = base.sdf_cache_chunk_size
    model_a.FORCE_TRAIN = base.force_train
    model_a.SAVE_TRAINING_PLOTS = False
    model_a.SAVE_DIFFUSION_PLOTS = True
    model_a.SAVE_AE_CHECKPOINT = False
    model_a.SAVE_DIFFUSION_CHECKPOINT = False
    model_a.A_NEW_END_X = config["end_x"]
    model_a.MODEL_A_NEW_CHECKPOINT_TAG = f"spatial16x16x4_AE_kandidat1_{config['run_tag']}"


def collect_run_metrics(run_output_dir: Path) -> dict:
    metrics_dir = run_output_dir / "metrics"
    generation_metrics = load_json(metrics_dir / "generation_metrics_a_new.json")
    ae_metrics = load_json(metrics_dir / "sdf_ae_test_metrics_a_new.json")
    noise_metrics = load_json(metrics_dir / "test_noise_metrics_a_new.json")
    metadata = load_json(run_output_dir / "run_metadata.json")
    return {
        "generated_samples": generation_metrics.get("generated_samples"),
        "sdf_mse": generation_metrics.get("sdf_mse"),
        "sdf_mae": generation_metrics.get("sdf_mae"),
        "latent_mse": generation_metrics.get("latent_mse"),
        "aoa_mae": generation_metrics.get("aoa_mae"),
        "aoa_rmse": generation_metrics.get("aoa_rmse"),
        "aoa_bias": generation_metrics.get("aoa_bias"),
        "aoa_corr": generation_metrics.get("aoa_corr"),
        "contour_extraction_success_rate": generation_metrics.get("contour_extraction_success_rate"),
        "ae_recon_mse": ae_metrics.get("recon_mse"),
        "ae_recon_mae": ae_metrics.get("recon_mae"),
        "ae_recon_valid_sdf_rate": ae_metrics.get("recon_valid_sdf_rate"),
        "ddm_test_total_loss": noise_metrics.get("test_total_loss"),
        "ddm_test_latent_loss": noise_metrics.get("test_latent_loss"),
        "ddm_test_alpha_loss": noise_metrics.get("test_alpha_loss"),
        "checkpoint_tag": metadata.get("checkpoint_tag"),
        "ae_checkpoint_path": metadata.get("ae_checkpoint_path"),
        "run_metadata_checkpoint_path": metadata.get("checkpoint_path"),
    }


def write_csv(rows: list[dict], path: Path) -> None:
    if not rows:
        return
    fieldnames = []
    for row in rows:
        for key in row.keys():
            if key not in fieldnames:
                fieldnames.append(key)
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    args = parse_args()
    print("[ddm_sweep_kandidat1_block1] starting prepare_data_a()", flush=True)
    prepared_a = base.prepare_data_a()
    print("[ddm_sweep_kandidat1_block1] finished prepare_data_a()", flush=True)
    print("[ddm_sweep_kandidat1_block1] preparing shared Kandidat-1 AE", flush=True)
    ae_path = model_a.prime_ae(prepared_a)
    print(f"[ddm_sweep_kandidat1_block1] shared AE ready: {ae_path}", flush=True)

    sweep_root = ensure_dir(repo_root / "outputs" / "kandidat1_pipeline" / "ddm_sweeps" / args.sweep_name)
    configs, full_grid_count = select_configs(args.count, args.seed)
    print(f"[ddm_sweep_kandidat1_block1] selected {len(configs)} random configs", flush=True)

    save_json(
        {
            "fractions": FRACTIONS,
            "selection_seed": args.seed,
            "selected_count": len(configs),
            "full_grid_count": full_grid_count,
            "lr_min": LR_MIN,
            "lr_max": LR_MAX,
            "epoch_min": EPOCH_MIN,
            "epoch_max": EPOCH_MAX,
            "end_x_min": END_X_MIN,
            "end_x_max": END_X_MAX,
        },
        sweep_root / "sweep_config.json",
    )

    results: list[dict] = []
    for idx, config in enumerate(configs, start=1):
        print(f"\n[{idx}/{len(configs)}] {config['run_tag']}", flush=True)
        for fraction in FRACTIONS:
            run_root = ensure_dir(sweep_root / config["run_tag"])
            configure_model_for_run(fraction=fraction, config=config, run_root=run_root)
            save_json({**config, "fraction": fraction}, run_root / "ddm_run_config.json")
            run_output_dir = run_root / f"frac{fraction}"
            print(f"[ddm_sweep_kandidat1_block1] starting DDM run in {run_output_dir}", flush=True)
            print(f"[ddm_sweep_kandidat1_block1] run log: {run_output_dir / 'run.log'}", flush=True)

            status = "ok"
            error_message = None
            metrics = {}
            wandb_run = wandb.init(
                project=args.wandb_project,
                group=args.wandb_group,
                name=f"{config['run_tag']}_frac{fraction}",
                config={
                    **config,
                    "fraction": fraction,
                    "ae_checkpoint_tag": model_a.SDF_AE_CHECKPOINT_TAG,
                    "ae_source_run_tag": model_a.AE_SOURCE_RUN_TAG,
                    "model_checkpoint_tag": model_a.MODEL_A_NEW_CHECKPOINT_TAG,
                    "t": model_a.T,
                    "seed": args.seed,
                    "sweep_name": args.sweep_name,
                },
                reinit=True,
            )
            try:
                model_a.main(prepared_a)
                metrics = collect_run_metrics(run_output_dir)
                print(
                    f"[ddm_sweep_kandidat1_block1] finished run {config['run_tag']} "
                    f"sdf_mse={metrics.get('sdf_mse')} latent_mse={metrics.get('latent_mse')}",
                    flush=True,
                )
            except Exception as exc:
                status = "failed"
                error_message = str(exc)
                print(
                    f"[ddm_sweep_kandidat1_block1] run failed {config['run_tag']}: {error_message}",
                    flush=True,
                )

            row = {
                "status": status,
                "error": error_message,
                "fraction": fraction,
                **config,
                **metrics,
            }
            wandb.log(row)
            for key, value in row.items():
                if key != "error":
                    wandb_run.summary[key] = value
            if error_message:
                wandb_run.summary["error"] = error_message
            wandb_run.summary["run_output_dir"] = str(run_output_dir)
            wandb_run.finish()
            results.append(row)
            write_csv(results, sweep_root / "sweep_results.csv")
            save_json(results, sweep_root / "sweep_results.json")

    ok_rows = [r for r in results if r["status"] == "ok" and r.get("sdf_mse") is not None]
    if ok_rows:
        best_by_sdf = min(ok_rows, key=lambda r: r["sdf_mse"])
        save_json(best_by_sdf, sweep_root / "best_by_sdf_mse.json")
        best_by_latent = min(ok_rows, key=lambda r: r["latent_mse"])
        save_json(best_by_latent, sweep_root / "best_by_latent_mse.json")
        print("\nBest by sdf_mse:", json.dumps(best_by_sdf, indent=2), flush=True)
        print("\nBest by latent_mse:", json.dumps(best_by_latent, indent=2), flush=True)


if __name__ == "__main__":
    main()
