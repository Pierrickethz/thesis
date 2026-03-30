from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
import wandb

import pipeline_new_copy as base
from components import SDF
from models import model_a
from plotting.plotting import plot_sdf_autoencoder_reconstructions


repo_root = Path(__file__).resolve().parent.parent.parent
_PREPARED_CACHE: dict[str, Any] | None = None
_DATA_CACHE: dict[str, Any] | None = None


def parse_args():
    parser = argparse.ArgumentParser(description="Train and sweep the SDF autoencoder with W&B.")
    parser.add_argument(
        "--mode",
        choices=("train", "create-sweep", "agent", "create-and-agent", "random-search"),
        default="train",
        help="train: one run, create-sweep: create sweep only, agent: attach to existing sweep, create-and-agent: create and start local agent, random-search: run many W&B trials without the sweep API.",
    )
    parser.add_argument("--project", default="ae-sdf-sweep", help="W&B project name.")
    parser.add_argument("--entity", default=None, help="Optional W&B entity/team.")
    parser.add_argument("--sweep-id", default=None, help="Existing W&B sweep ID for --mode agent.")
    parser.add_argument("--count", type=int, default=40, help="Max number of runs for the local W&B agent.")
    parser.add_argument("--output-name", default="ae_sweeping", help="Output folder name under outputs/.")
    parser.add_argument("--train-fraction", type=float, default=100.0)
    parser.add_argument("--epochs", type=int, default=model_a.SDF_AE_EPOCHS)
    parser.add_argument("--batch-size", type=int, default=model_a.SDF_AE_BATCH_SIZE)
    parser.add_argument("--lr", type=float, default=model_a.SDF_AE_LR)
    parser.add_argument("--near-zero-threshold", type=float, default=model_a.SDF_AE_NEAR_ZERO_THRESHOLD)
    parser.add_argument("--near-zero-weight", type=float, default=model_a.SDF_AE_NEAR_ZERO_WEIGHT)
    parser.add_argument("--latent-channels", type=int, default=model_a.SDF_AE_LATENT_CHANNELS)
    parser.add_argument("--latent-h", type=int, default=model_a.SDF_AE_LATENT_H)
    parser.add_argument("--latent-w", type=int, default=model_a.SDF_AE_LATENT_W)
    parser.add_argument(
        "--channels",
        type=int,
        nargs=3,
        default=list(model_a.SDF_AE_CHANNELS),
        metavar=("C1", "C2", "C3"),
        help="AE encoder/decoder channels.",
    )
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--verbose-every", type=int, default=10)
    parser.add_argument("--seed", type=int, default=base.seed)
    parser.add_argument("--device", default=None, help="cpu or cuda; default auto")
    parser.add_argument("--save-plots", action="store_true", help="Save reconstruction plots for each run.")
    parser.add_argument("--disable-checkpoint", action="store_true", help="Do not save the best checkpoint for a run.")
    parser.add_argument("--checkpoint-tag", default=None, help="Custom checkpoint tag for single-run mode.")
    parser.add_argument("--sweep-config", default=None, help="Optional JSON file with a custom sweep configuration.")
    parser.add_argument("--sweep-method", choices=("bayes", "random", "grid"), default="bayes")
    parser.add_argument("--run-cap", type=int, default=None, help="Optional max number of runs stored in the sweep config.")
    parser.add_argument("--group", default="ae_random_search", help="W&B group for random-search runs.")
    return parser.parse_args()


def ensure_dir(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    return path


def save_json(obj, path: Path) -> None:
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2)


def sanitize_tag(value: str) -> str:
    cleaned = []
    for ch in value:
        if ch.isalnum() or ch in ("-", "_"):
            cleaned.append(ch)
        else:
            cleaned.append("_")
    return "".join(cleaned).strip("_") or "run"


def subset_sdf(sdf_np, fraction: float, seed: int):
    n_total = len(sdf_np)
    n_keep = max(1, min(n_total, int(round(n_total * fraction / 100.0))))
    idx = np.random.RandomState(seed).permutation(n_total)[:n_keep]
    return np.asarray(sdf_np[idx], dtype=np.float32), idx


def evaluate_latent_stats(model, sdf_np, device: str, batch_size: int = 128):
    model.eval()
    latents = []
    with torch.no_grad():
        for start in range(0, len(sdf_np), batch_size):
            end = min(start + batch_size, len(sdf_np))
            batch = torch.from_numpy(np.asarray(sdf_np[start:end], dtype=np.float32)).to(device)
            lat = model.encode_sdf(batch).detach().cpu().numpy()
            latents.append(lat)
    latents = np.concatenate(latents, axis=0)
    return {
        "latent_mean": float(latents.mean()),
        "latent_std": float(latents.std()),
        "latent_abs_mean": float(np.abs(latents).mean()),
        "latent_min": float(latents.min()),
        "latent_max": float(latents.max()),
        "latent_shape": list(latents.shape[1:]),
    }


def evaluate_sdf_autoencoder(model, sdf_np, device: str, batch_size: int = 128):
    model.eval()
    mse_sum = 0.0
    mae_sum = 0.0
    valid_sum = 0.0
    n_items = 0

    with torch.no_grad():
        for start in range(0, len(sdf_np), batch_size):
            end = min(start + batch_size, len(sdf_np))
            batch = torch.from_numpy(np.asarray(sdf_np[start:end], dtype=np.float32)).to(device)
            latent = model.encode_sdf(batch)
            recon, _, _ = model.decode_z(latent)
            mse_sum += F.mse_loss(recon, batch, reduction="sum").item()
            mae_sum += F.l1_loss(recon, batch, reduction="sum").item()
            _, valid_mask = SDF.sdf_validity_rate(recon)
            valid_sum += float(valid_mask.float().sum().item())
            n_items += int(batch.shape[0])

    num_values = n_items * int(np.prod(sdf_np.shape[1:]))
    return {
        "recon_mse": float(mse_sum / max(1, num_values)),
        "recon_mae": float(mae_sum / max(1, num_values)),
        "recon_valid_sdf_rate": float(valid_sum / max(1, n_items)),
        "n_test": int(n_items),
    }


def get_prepared_data():
    global _PREPARED_CACHE
    if _PREPARED_CACHE is None:
        model_a.set_seed(base.seed)
        _PREPARED_CACHE = base.prepare_data_a_new()
    return _PREPARED_CACHE


def get_dataset_cache():
    global _DATA_CACHE
    if _DATA_CACHE is not None:
        return _DATA_CACHE

    prepared = get_prepared_data()
    _DATA_CACHE = {
        "prepared": prepared,
        "target_sdf_train_np": np.load(prepared["cache_target_train"], mmap_mode="r"),
        "target_sdf_val_np": np.asarray(np.load(prepared["cache_target_val"], mmap_mode="r"), dtype=np.float32),
        "target_sdf_test_np": np.asarray(np.load(prepared["cache_target_test"], mmap_mode="r"), dtype=np.float32),
    }
    return _DATA_CACHE


def build_checkpoint_tag(config: dict[str, Any], run_id: str | None, override: str | None = None) -> str:
    if override:
        return override
    base_tag = (
        f"ae_h{base.H}_w{base.W}_lat{config['latent_h']}x{config['latent_w']}x{config['latent_channels']}"
        f"_ch{'-'.join(map(str, config['channels']))}_lr{config['lr']:.2e}_bs{config['batch_size']}"
        f"_nz{config['near_zero_weight']:.3f}"
    )
    if run_id:
        base_tag = f"{base_tag}_{sanitize_tag(run_id)}"
    return sanitize_tag(base_tag)


def build_run_config(args, wandb_config: Any | None = None) -> dict[str, Any]:
    config = {
        "train_fraction": float(args.train_fraction),
        "epochs": int(args.epochs),
        "batch_size": int(args.batch_size),
        "lr": float(args.lr),
        "near_zero_threshold": float(args.near_zero_threshold),
        "near_zero_weight": float(args.near_zero_weight),
        "latent_channels": int(args.latent_channels),
        "latent_h": int(args.latent_h),
        "latent_w": int(args.latent_w),
        "channels": [int(v) for v in args.channels],
        "grad_clip": float(args.grad_clip),
        "verbose_every": int(args.verbose_every),
        "seed": int(args.seed),
    }

    if wandb_config is not None:
        for key in list(config):
            if key in wandb_config:
                config[key] = wandb_config[key]

    config["channels"] = [int(v) for v in config["channels"]]
    config["batch_size"] = int(config["batch_size"])
    config["epochs"] = int(config["epochs"])
    config["latent_channels"] = int(config["latent_channels"])
    config["latent_h"] = int(config["latent_h"])
    config["latent_w"] = int(config["latent_w"])
    config["seed"] = int(config["seed"])
    config["train_fraction"] = float(config["train_fraction"])
    config["lr"] = float(config["lr"])
    config["near_zero_threshold"] = float(config["near_zero_threshold"])
    config["near_zero_weight"] = float(config["near_zero_weight"])
    config["grad_clip"] = float(config["grad_clip"])
    config["verbose_every"] = int(config["verbose_every"])
    return config


def default_sweep_config(args) -> dict[str, Any]:
    sweep = {
        "name": f"{args.output_name}_{args.sweep_method}",
        "method": args.sweep_method,
        "metric": {
            "name": "best_val_loss",
            "goal": "minimize",
        },
        "parameters": {
            "epochs": {"value": int(args.epochs)},
            "train_fraction": {"value": float(args.train_fraction)},
            "seed": {"value": int(args.seed)},
            "verbose_every": {"value": int(args.verbose_every)},
            "grad_clip": {"values": [0.5, 1.0, 2.0]},
            "lr": {
                "distribution": "log_uniform_values",
                "min": 1e-4,
                "max": 3e-3,
            },
            "batch_size": {"values": [32, 64, 128]},
            "near_zero_threshold": {"values": [0.003, 0.005, 0.01, 0.02]},
            "near_zero_weight": {"values": [0.0, 0.25, 0.5, 1.0, 2.0]},
            "latent_channels": {"values": [4, 8, 16]},
            "channels": {
                "values": [
                    [16, 32, 64],
                    [24, 48, 96],
                    [32, 64, 128],
                ]
            },
        },
        "early_terminate": {
            "type": "hyperband",
            "min_iter": max(8, min(20, int(args.epochs) // 4 if int(args.epochs) > 0 else 8)),
        },
    }
    if args.run_cap is not None:
        sweep["run_cap"] = int(args.run_cap)
    return sweep


def load_sweep_config(args) -> dict[str, Any]:
    if args.sweep_config is None:
        return default_sweep_config(args)
    with open(args.sweep_config, "r", encoding="utf-8") as f:
        return json.load(f)


def sample_random_search_config(args, trial_idx: int) -> dict[str, Any]:
    rng = np.random.default_rng(args.seed + trial_idx)
    lr = float(10 ** rng.uniform(np.log10(1e-4), np.log10(3e-3)))
    batch_size = int(rng.choice([32, 64, 128]))
    near_zero_threshold = float(rng.choice([0.003, 0.005, 0.01, 0.02]))
    near_zero_weight = float(rng.choice([0.0, 0.25, 0.5, 1.0, 2.0]))
    latent_channels = int(rng.choice([4, 8, 16]))
    grad_clip = float(rng.choice([0.5, 1.0, 2.0]))
    channels = list(rng.choice(
        np.asarray(
            [
                [16, 32, 64],
                [24, 48, 96],
                [32, 64, 128],
            ],
            dtype=np.int64,
        )
    ))
    return {
        "train_fraction": float(args.train_fraction),
        "epochs": int(args.epochs),
        "batch_size": batch_size,
        "lr": lr,
        "near_zero_threshold": near_zero_threshold,
        "near_zero_weight": near_zero_weight,
        "latent_channels": latent_channels,
        "latent_h": int(args.latent_h),
        "latent_w": int(args.latent_w),
        "channels": [int(v) for v in channels],
        "grad_clip": grad_clip,
        "verbose_every": int(args.verbose_every),
        "seed": int(args.seed + trial_idx),
    }


def log_history_to_wandb(history: dict[str, list[float]]) -> None:
    run = wandb.run
    if run is None:
        return

    run.define_metric("epoch")
    run.define_metric("train_loss", step_metric="epoch")
    run.define_metric("val_loss", step_metric="epoch", summary="min")
    run.define_metric("train_base_loss", step_metric="epoch")
    run.define_metric("val_base_loss", step_metric="epoch", summary="min")
    run.define_metric("train_near_zero_loss", step_metric="epoch")
    run.define_metric("val_near_zero_loss", step_metric="epoch", summary="min")
    run.define_metric("best_val_loss", summary="min")
    run.define_metric("best_val_base_loss", summary="min")

    for idx in range(len(history["train"])):
        payload = {
            "epoch": idx + 1,
            "train_loss": history["train"][idx],
            "val_loss": history["val"][idx],
            "train_base_loss": history["train_base"][idx],
            "val_base_loss": history["val_base"][idx],
            "train_near_zero_loss": history["train_near_zero"][idx],
            "val_near_zero_loss": history["val_near_zero"][idx],
        }
        wandb.log(payload)


def train_one_run(args, use_wandb: bool) -> dict[str, Any]:
    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    run = wandb.run if use_wandb else None
    config = build_run_config(args, wandb.config if use_wandb else None)
    model_a.set_seed(config["seed"])

    dataset_cache = get_dataset_cache()
    prepared = dataset_cache["prepared"]
    train_sdf_np, train_idx = subset_sdf(
        dataset_cache["target_sdf_train_np"],
        config["train_fraction"],
        config["seed"],
    )
    val_sdf_np = dataset_cache["target_sdf_val_np"]
    test_sdf_np = dataset_cache["target_sdf_test_np"]

    ae = SDF.SpatialSDFAutoencoder(
        H=base.H,
        W=base.W,
        latent_channels=config["latent_channels"],
        latent_h=config["latent_h"],
        latent_w=config["latent_w"],
        channels=tuple(config["channels"]),
    ).to(device)

    run_id = run.id if run is not None else "single_run"
    checkpoint_tag = build_checkpoint_tag(config, run_id, args.checkpoint_tag if not use_wandb else None)
    output_dir = ensure_dir(repo_root / "outputs" / args.output_name / sanitize_tag(run_id))
    plot_dir = ensure_dir(output_dir / "plots")
    metrics_dir = ensure_dir(output_dir / "metrics")
    checkpoint_dir = ensure_dir(repo_root / "checkpoints" / args.output_name)
    checkpoint_path = checkpoint_dir / f"sdf_ae_{checkpoint_tag}.pt"
    history_path = checkpoint_dir / f"sdf_ae_history_{checkpoint_tag}.json"

    ae, history, _ = SDF.SpatialSDFAutoencoder.train_model(
        model=ae,
        sdf_train_np=train_sdf_np,
        sdf_val_np=val_sdf_np,
        epochs=config["epochs"],
        batch_size=config["batch_size"],
        lr=config["lr"],
        device=device,
        grad_clip=config["grad_clip"],
        verbose_every=config["verbose_every"],
        near_zero_threshold=config["near_zero_threshold"],
        near_zero_weight=config["near_zero_weight"],
    )

    test_metrics = evaluate_sdf_autoencoder(ae, test_sdf_np, device=device)
    latent_stats = evaluate_latent_stats(ae, test_sdf_np, device=device)

    best_val_idx = int(np.nanargmin(np.asarray(history["val"], dtype=np.float64)))
    summary_metrics = {
        "best_epoch": best_val_idx + 1,
        "best_val_loss": float(history["val"][best_val_idx]),
        "best_val_base_loss": float(history["val_base"][best_val_idx]),
        "best_val_near_zero_loss": float(history["val_near_zero"][best_val_idx]),
        "final_train_loss": float(history["train"][-1]),
        "final_val_loss": float(history["val"][-1]),
        **test_metrics,
        **latent_stats,
    }

    full_config = {
        **config,
        "device": device,
        "checkpoint_tag": checkpoint_tag,
        "checkpoint_path": str(checkpoint_path),
        "train_indices_count": int(len(train_idx)),
        "output_dir": str(output_dir),
    }

    if not args.disable_checkpoint:
        torch.save(ae.state_dict(), checkpoint_path)
        save_json(history, history_path)

    if args.save_plots:
        plot_sdf_autoencoder_reconstructions(
            sdf_batch=test_sdf_np,
            sdf_model=ae,
            spec=prepared["spec"],
            sdf_to_airfoil_points_xy=SDF.sdf_to_airfoil_points_xy,
            plot_dir=plot_dir,
            device=device,
            filename="sdf_ae_reconstructions_sweep.png",
            seed=config["seed"],
        )

    save_json(full_config, metrics_dir / "ae_sweep_config.json")
    save_json(history, metrics_dir / "ae_sweep_history.json")
    save_json(test_metrics, metrics_dir / "ae_sweep_test_metrics.json")
    save_json(latent_stats, metrics_dir / "ae_sweep_latent_stats.json")
    save_json(summary_metrics, metrics_dir / "ae_sweep_summary.json")

    if use_wandb and run is not None:
        log_history_to_wandb(history)
        run.summary.update(summary_metrics)
        run.summary["checkpoint_path"] = str(checkpoint_path)
        run.summary["metrics_dir"] = str(metrics_dir)
        run.summary["train_indices_count"] = int(len(train_idx))
        run.config.update({"device": device}, allow_val_change=True)

    print(f"Run outputs saved to: {output_dir}")
    print(f"Best val loss: {summary_metrics['best_val_loss']:.12f} at epoch {summary_metrics['best_epoch']}")
    print(f"Test recon_mse: {summary_metrics['recon_mse']:.12f}")
    print(f"Test recon_mae: {summary_metrics['recon_mae']:.12f}")
    print(f"Valid SDF rate: {summary_metrics['recon_valid_sdf_rate']:.6f}")
    print(f"Latent std: {summary_metrics['latent_std']:.6f}")

    return {
        "config": full_config,
        "history": history,
        "summary": summary_metrics,
        "checkpoint_path": checkpoint_path,
        "metrics_dir": metrics_dir,
        "output_dir": output_dir,
    }


def sweep_train_entry(args, config_override: dict[str, Any] | None = None, group: str | None = None) -> None:
    with wandb.init(project=args.project, entity=args.entity, config=config_override, group=group) as run:
        train_one_run(args, use_wandb=True)


def create_sweep(args) -> str:
    sweep_config = load_sweep_config(args)
    sweep_id = wandb.sweep(sweep=sweep_config, project=args.project, entity=args.entity)
    sweep_dir = ensure_dir(repo_root / "outputs" / args.output_name / "sweeps")
    sweep_path = sweep_dir / f"{sanitize_tag(sweep_id.replace('/', '_'))}.json"
    save_json(sweep_config, sweep_path)
    print(f"Created sweep: {sweep_id}")
    print(f"Sweep config saved to: {sweep_path}")
    return sweep_id


def run_agent(args, sweep_id: str) -> None:
    wandb.agent(
        sweep_id=sweep_id,
        function=lambda: sweep_train_entry(args),
        project=args.project,
        entity=args.entity,
        count=args.count,
    )


def run_random_search(args) -> None:
    print(f"Starting random search with {args.count} runs in project '{args.project}'")
    for trial_idx in range(args.count):
        config_override = sample_random_search_config(args, trial_idx)
        print(
            f"[trial {trial_idx + 1}/{args.count}] "
            f"lr={config_override['lr']:.3e}, "
            f"batch_size={config_override['batch_size']}, "
            f"latent_channels={config_override['latent_channels']}, "
            f"channels={config_override['channels']}, "
            f"near_zero_weight={config_override['near_zero_weight']}, "
            f"near_zero_threshold={config_override['near_zero_threshold']}"
        )
        sweep_train_entry(args, config_override=config_override, group=args.group)


def main():
    args = parse_args()

    if args.mode == "train":
        train_one_run(args, use_wandb=False)
        return

    if args.mode == "create-sweep":
        create_sweep(args)
        return

    if args.mode == "agent":
        if not args.sweep_id:
            raise ValueError("--sweep-id is required for --mode agent")
        run_agent(args, args.sweep_id)
        return

    if args.mode == "create-and-agent":
        sweep_id = create_sweep(args)
        run_agent(args, sweep_id)
        return

    if args.mode == "random-search":
        run_random_search(args)
        return

    raise ValueError(f"Unsupported mode: {args.mode}")


if __name__ == "__main__":
    main()
