from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import wandb
from torch.utils.data import DataLoader, Subset

import pipeline_aurelio as base
from components import SDF as SDF_copy
from components import unet2D_a, sampler2D_a
from metrics.model_a_metrics import evaluate_block_a_latent_new
from models import model_aurelio
from sdf_test import chamfer_distance_xy, xy_roundtrip_metrics


repo_root = Path(__file__).resolve().parent.parent.parent
_PREPARED_CACHE: dict[tuple[int, int, float, float, float], dict[str, Any]] = {}

DEFAULT_AE_CHECKPOINT_CANDIDATES = [
    Path("/cluster/home/pdeboer/thesis/checkpoints/ae_sweeping")
    / f"sdf_ae_{model_aurelio.SDF_AE_CHECKPOINT_TAG}.pt",
    repo_root / "checkpoints" / "ae_sweeping" / f"sdf_ae_{model_aurelio.SDF_AE_CHECKPOINT_TAG}.pt",
    repo_root / "checkpoints" / "ae_playground_aurelio" / f"sdf_ae_{model_aurelio.SDF_AE_CHECKPOINT_TAG}.pt",
]


def parse_args():
    parser = argparse.ArgumentParser(description="Sweep DDM/Model-A parameters for Aurelio.")
    parser.add_argument(
        "--mode",
        choices=("train", "create-sweep", "agent", "create-and-agent", "random-search"),
        default="train",
    )
    parser.add_argument("--project", default="aurelio-ddm-sweep")
    parser.add_argument("--entity", default=None)
    parser.add_argument("--sweep-id", default=None)
    parser.add_argument("--count", type=int, default=200)
    parser.add_argument("--output-name", default="aurelio_sweep")
    parser.add_argument("--train-fraction", type=float, default=model_aurelio.TRAIN_FRACTION)
    parser.add_argument("--epochs", type=int, default=model_aurelio.EPOCHS)
    parser.add_argument("--batch-size", type=int, default=model_aurelio.BATCH_SIZE)
    parser.add_argument("--lr", type=float, default=model_aurelio.LR)
    parser.add_argument("--T", type=int, default=model_aurelio.T)
    parser.add_argument("--clamp", type=float, default=model_aurelio.CLAMP)
    parser.add_argument("--pad-x-frac", type=float, default=model_aurelio.PAD_X_FRAC)
    parser.add_argument("--pad-y-frac", type=float, default=model_aurelio.PAD_Y_FRAC)
    parser.add_argument("--hid-dim", type=int, default=64)
    parser.add_argument("--time-dim", type=int, default=64)
    parser.add_argument("--cond-dim", type=int, default=32)
    parser.add_argument("--start-x", type=float, default=model_aurelio.A_NEW_START_X)
    parser.add_argument("--end-x", type=float, default=model_aurelio.A_NEW_END_X)
    parser.add_argument("--start-alpha", type=float, default=model_aurelio.A_NEW_START_ALPHA)
    parser.add_argument("--end-alpha", type=float, default=model_aurelio.A_NEW_END_ALPHA)
    parser.add_argument("--weight-alpha", type=float, default=0.25)
    parser.add_argument("--unet-grad-clip", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=model_aurelio.SEED)
    parser.add_argument("--device", default=None)
    parser.add_argument("--ae-checkpoint-path", default=None)
    parser.add_argument("--save-plots", action="store_true")
    parser.add_argument("--save-checkpoint", action="store_true")
    parser.add_argument("--checkpoint-tag", default=None)
    parser.add_argument(
        "--objective",
        choices=(
            "val_xy_mse",
            "val_xy_chamfer_l2",
            "val_xy_chamfer_l2_penalized",
            "val_sdf_mse",
            "val_latent_mse",
            "val_aoa_mae",
            "val_aoa_rmse",
            "val_test_total_loss",
        ),
        default="val_xy_mse",
    )
    parser.add_argument("--group", default="aurelio_random_search")
    return parser.parse_args()


def ensure_dir(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    return path


def save_json(obj, path: Path) -> None:
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2)


def flatten_dict(data: dict[str, Any], prefix: str = "") -> dict[str, Any]:
    flat: dict[str, Any] = {}
    for key, value in data.items():
        flat_key = f"{prefix}{key}" if prefix else str(key)
        if isinstance(value, dict):
            flat.update(flatten_dict(value, prefix=f"{flat_key}_"))
        else:
            flat[flat_key] = value
    return flat


def print_run_config(config: dict[str, Any], ae_checkpoint_path: Path, run_id: str | None) -> None:
    print("=" * 80)
    print(f"Aurelio DDM run config{f' [{run_id}]' if run_id else ''}")
    print("AE loaded from checkpoint, no AE training:")
    print(ae_checkpoint_path)
    for key in sorted(config.keys()):
        print(f"{key}: {config[key]}")
    print("=" * 80)


def sanitize_tag(value: str) -> str:
    cleaned = []
    for ch in value:
        if ch.isalnum() or ch in ("-", "_"):
            cleaned.append(ch)
        else:
            cleaned.append("_")
    return "".join(cleaned).strip("_") or "run"


def round3(value: float) -> float:
    return float(round(float(value), 3))


def stepped_values(min_value: float, max_value: float, step: float = 0.125) -> list[float]:
    values = []
    current = float(min_value)
    max_value = float(max_value)
    while current <= max_value + 1e-9:
        values.append(round3(current))
        current += step
    if not values:
        values = [round3(min_value)]
    last = round3(max_value)
    if values[-1] != last:
        values.append(last)
    return values


def log_stepped_values(min_value: float, max_value: float, step: float = 0.125) -> list[float]:
    min_exp = float(np.log10(float(min_value)))
    max_exp = float(np.log10(float(max_value)))
    exps = []
    current = min_exp
    while current <= max_exp + 1e-9:
        exps.append(current)
        current += step
    if not exps:
        exps = [min_exp]
    if abs(exps[-1] - max_exp) > 1e-9:
        exps.append(max_exp)
    return [float(10 ** exp) for exp in exps]


def subset_indices(n_total: int, fraction: float, seed: int) -> np.ndarray:
    n_keep = max(1, min(n_total, int(round(n_total * fraction / 100.0))))
    return np.random.RandomState(seed).permutation(n_total)[:n_keep]


def resolve_ae_checkpoint(path_arg: str | None) -> Path:
    if path_arg:
        path = Path(path_arg).expanduser()
        if path.exists():
            return path
        raise FileNotFoundError(f"AE checkpoint not found: {path}")
    for candidate in DEFAULT_AE_CHECKPOINT_CANDIDATES:
        if candidate.exists():
            return candidate
    tried = "\n".join(str(p) for p in DEFAULT_AE_CHECKPOINT_CANDIDATES)
    raise FileNotFoundError(f"Could not find an Aurelio AE checkpoint. Tried:\n{tried}")


def get_prepared_data(h: int, w: int, clamp: float, pad_x_frac: float, pad_y_frac: float):
    cache_key = (int(h), int(w), float(clamp), float(pad_x_frac), float(pad_y_frac))
    if cache_key not in _PREPARED_CACHE:
        model_aurelio.set_seed(base.seed)
        base.H = int(h)
        base.W = int(w)
        base.clamp = float(clamp)
        base.pad_x_frac = float(pad_x_frac)
        base.pad_y_frac = float(pad_y_frac)
        _PREPARED_CACHE[cache_key] = base.prepare_data_a()
    return _PREPARED_CACHE[cache_key]


def load_fixed_autoencoder(device: str, checkpoint_path: Path):
    ae = model_aurelio.SDF.SpatialSDFAutoencoder(
        H=model_aurelio.H,
        W=model_aurelio.W,
        latent_channels=model_aurelio.SDF_AE_LATENT_CHANNELS,
        latent_h=model_aurelio.SDF_AE_LATENT_H,
        latent_w=model_aurelio.SDF_AE_LATENT_W,
        channels=model_aurelio.SDF_AE_CHANNELS,
    ).to(device)
    ae.load_state_dict(torch.load(checkpoint_path, map_location=device))
    ae.eval()
    return ae


def evaluate_noise_losses(unet, sampler, sdf_model, loader, device: str, T: int, weight_alpha: float):
    unet.eval()
    sdf_model.eval()
    total_sum = 0.0
    latent_sum = 0.0
    aoa_sum = 0.0
    n_items = 0

    with torch.no_grad():
        for _, _, c_batch, init_sdf_batch, target_sdf_batch in loader:
            c_batch = c_batch.to(device).float()
            init_sdf_batch = init_sdf_batch.to(device).float()
            target_sdf_batch = target_sdf_batch.to(device).float()

            x0_cond = sdf_model.encode_sdf(init_sdf_batch)
            x_0 = sdf_model.encode_sdf(target_sdf_batch)
            alpha_0 = c_batch[:, 3:4]

            bs = c_batch.shape[0]
            t = torch.randint(0, T, (bs,), device=device).long()

            x_noisy, x_noise = sampler.schedule_x.forward_diffusion_sample(x_0, t)
            alpha_noisy, alpha_noise = sampler.schedule_alpha.forward_diffusion_sample(alpha_0, t)
            alpha_noisy = alpha_noisy.view(bs, 1)
            alpha_noise = alpha_noise.view(bs, 1)

            x_noise_pred, alpha_noise_pred = unet(x_noisy, alpha_noisy, c_batch, x0_cond, t)
            total_loss, loss_x, loss_alpha = sampler.loss(
                x_noise=x_noise,
                x_noise_pred=x_noise_pred,
                alpha_noise=alpha_noise,
                alpha_noise_pred=alpha_noise_pred,
                weight_alpha=weight_alpha,
                return_components=True,
            )

            total_sum += float(total_loss.item()) * bs
            latent_sum += float(loss_x.item()) * bs
            aoa_sum += float(loss_alpha.item()) * bs
            n_items += bs

    return {
        "total_loss": float(total_sum / max(1, n_items)),
        "latent_noise_loss": float(latent_sum / max(1, n_items)),
        "aoa_noise_loss": float(aoa_sum / max(1, n_items)),
        "n_eval": int(n_items),
    }


def evaluate_generated_xy_metrics(
    unet,
    sampler,
    sdf_model,
    loader,
    device: str,
    spec,
    sdf_to_airfoil_points_xy,
    failure_penalty: float = 1.0,
):
    unet.eval()
    sdf_model.eval()

    xy_metric_rows: list[dict[str, float]] = []
    chamfer_rows: list[dict[str, float]] = []
    success_count = 0
    failed_count = 0
    n_eval = 0

    with torch.no_grad():
        for _, x_target_batch, c_batch, init_sdf_batch, _ in loader:
            x_target_batch = x_target_batch.to(device).float()
            c_batch = c_batch.to(device).float()
            init_sdf_batch = init_sdf_batch.to(device).float()

            x0_cond = sdf_model.encode_sdf(init_sdf_batch)
            gen_latent, _ = sampler.sample(model=unet, x0_cond=x0_cond, c=c_batch)
            gen_sdf, _, _ = sdf_model.decode_z(gen_latent)

            gen_sdf_np = gen_sdf.detach().cpu().numpy()
            x_target_np = x_target_batch.detach().cpu().numpy()

            bs = x_target_np.shape[0]
            for i in range(bs):
                n_eval += 1
                recon_xy = sdf_to_airfoil_points_xy(
                    gen_sdf_np[i],
                    spec=spec,
                    level=0.0,
                    min_points=10,
                    upsample_factor=8,
                    return_all_contours=False,
                )
                true_xy = np.asarray(x_target_np[i], dtype=np.float32)
                xy_metrics = xy_roundtrip_metrics(true_xy, recon_xy, n_points=256)
                chamfer_metrics = chamfer_distance_xy(true_xy, recon_xy, n_points=256)

                if xy_metrics is None or chamfer_metrics is None:
                    failed_count += 1
                    continue

                success_count += 1
                xy_metric_rows.append(xy_metrics)
                chamfer_rows.append(chamfer_metrics)

    def mean_metric(rows: list[dict[str, float]], key: str) -> float:
        if not rows:
            return float("nan")
        return float(np.mean([float(row[key]) for row in rows]))

    success_rate = float(success_count / max(1, n_eval))
    failed_rate = float(failed_count / max(1, n_eval))
    raw_xy_mse = mean_metric(xy_metric_rows, "xy_mse")
    raw_xy_rmse = mean_metric(xy_metric_rows, "xy_rmse")
    raw_mean_point_l2 = mean_metric(xy_metric_rows, "mean_point_l2")
    raw_chamfer_l2 = mean_metric(chamfer_rows, "chamfer_l2")

    if n_eval == 0:
        penalized_xy_rmse = float("nan")
        penalized_chamfer_l2 = float("nan")
    else:
        penalized_xy_rmse = float(
            (
                sum(float(row["xy_rmse"]) for row in xy_metric_rows)
                + failed_count * float(failure_penalty)
            )
            / n_eval
        )
        penalized_chamfer_l2 = float(
            (
                sum(float(row["chamfer_l2"]) for row in chamfer_rows)
                + failed_count * float(failure_penalty)
            )
            / n_eval
        )

    return {
        "xy_mse": raw_xy_mse,
        "xy_rmse": raw_xy_rmse,
        "xy_mean_point_l2": raw_mean_point_l2,
        "xy_contour_success_rate": success_rate,
        "xy_failed_count": int(failed_count),
        "xy_success_count": int(success_count),
        "xy_failed_rate": failed_rate,
        "xy_chamfer_l2": raw_chamfer_l2,
        "xy_chamfer_l2_penalized": penalized_chamfer_l2,
        "xy_rmse_penalized": penalized_xy_rmse,
        "xy_failure_penalty": float(failure_penalty),
        "n_xy_eval": int(n_eval),
    }


def train_model_latent(
    unet,
    sampler,
    sdf_model,
    train_loader,
    val_loader,
    device: str,
    T: int,
    num_epochs: int,
    lr: float,
    grad_clip: float,
    weight_alpha: float,
):
    history = {
        "train_total": [],
        "train_latent": [],
        "train_alpha": [],
        "val_total": [],
        "val_latent": [],
        "val_alpha": [],
    }
    opt = torch.optim.Adam(unet.parameters(), lr=lr)

    for epoch in range(1, num_epochs + 1):
        unet.train()
        train_total = 0.0
        train_x = 0.0
        train_alpha = 0.0
        n_train = 0

        for _, _, c_batch, init_sdf_batch, target_sdf_batch in train_loader:
            c_batch = c_batch.to(device).float()
            init_sdf_batch = init_sdf_batch.to(device).float()
            target_sdf_batch = target_sdf_batch.to(device).float()

            with torch.no_grad():
                x0_cond = sdf_model.encode_sdf(init_sdf_batch)
                x_0 = sdf_model.encode_sdf(target_sdf_batch)
            alpha_0 = c_batch[:, 3:4]

            bs = c_batch.shape[0]
            t = torch.randint(0, T, (bs,), device=device).long()

            x_noisy, x_noise = sampler.schedule_x.forward_diffusion_sample(x_0, t)
            alpha_noisy, alpha_noise = sampler.schedule_alpha.forward_diffusion_sample(alpha_0, t)
            alpha_noisy = alpha_noisy.view(bs, 1)
            alpha_noise = alpha_noise.view(bs, 1)

            x_noise_pred, alpha_noise_pred = unet(x_noisy, alpha_noisy, c_batch, x0_cond, t)
            total_loss, loss_x, loss_alpha = sampler.loss(
                x_noise=x_noise,
                x_noise_pred=x_noise_pred,
                alpha_noise=alpha_noise,
                alpha_noise_pred=alpha_noise_pred,
                weight_alpha=weight_alpha,
                return_components=True,
            )

            opt.zero_grad()
            total_loss.backward()
            torch.nn.utils.clip_grad_norm_(unet.parameters(), grad_clip)
            opt.step()

            train_total += float(total_loss.item()) * bs
            train_x += float(loss_x.item()) * bs
            train_alpha += float(loss_alpha.item()) * bs
            n_train += bs

        history["train_total"].append(train_total / max(1, n_train))
        history["train_latent"].append(train_x / max(1, n_train))
        history["train_alpha"].append(train_alpha / max(1, n_train))

        val_metrics = evaluate_noise_losses(unet, sampler, sdf_model, val_loader, device, T, weight_alpha)
        history["val_total"].append(val_metrics["total_loss"])
        history["val_latent"].append(val_metrics["latent_noise_loss"])
        history["val_alpha"].append(val_metrics["aoa_noise_loss"])

        if epoch == 1 or epoch % 10 == 0:
            print(
                f"Epoch {epoch:4d} | train {history['train_total'][-1]:.6e} | "
                f"val {history['val_total'][-1]:.6e} | "
                f"latent {history['val_latent'][-1]:.6e} | aoa {history['val_alpha'][-1]:.6e}"
            )

    return history


def build_checkpoint_tag(config: dict[str, Any], run_id: str | None, override: str | None = None) -> str:
    if override:
        return override
    base_tag = (
        f"aurelio_ddm_t{config['T']}_e{config['epochs']}_bs{config['batch_size']}_lr{config['lr']:.2e}"
        f"_hid{config['hid_dim']}_time{config['time_dim']}_cond{config['cond_dim']}"
        f"_sx{config['start_x']:.2e}_ex{config['end_x']:.2e}"
        f"_sa{config['start_alpha']:.2e}_ea{config['end_alpha']:.2e}"
        f"_wa{config['weight_alpha']:.3f}"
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
        "T": int(args.T),
        "clamp": float(args.clamp),
        "pad_x_frac": float(args.pad_x_frac),
        "pad_y_frac": float(args.pad_y_frac),
        "hid_dim": int(args.hid_dim),
        "time_dim": int(args.time_dim),
        "cond_dim": int(args.cond_dim),
        "start_x": float(args.start_x),
        "end_x": float(args.end_x),
        "start_alpha": float(args.start_alpha),
        "end_alpha": float(args.end_alpha),
        "weight_alpha": float(args.weight_alpha),
        "unet_grad_clip": float(args.unet_grad_clip),
        "seed": int(args.seed),
        "objective": str(args.objective),
    }
    if wandb_config is not None:
        for key in list(config):
            if key in wandb_config:
                config[key] = wandb_config[key]
    return config


def default_sweep_config(args) -> dict[str, Any]:
    lr_values = log_stepped_values(1e-5, 1e-2, step=0.125)
    start_x_values = log_stepped_values(1e-6, 1e-3, step=0.125)
    end_x_values = log_stepped_values(1e-3, 2e-2, step=0.125)
    start_alpha_values = log_stepped_values(1e-7, 1e-4, step=0.125)
    end_alpha_values = log_stepped_values(1e-4, 5e-3, step=0.125)
    metric_name_map = {
        "val_xy_mse": "val_xy_mse",
        "val_xy_chamfer_l2": "val_xy_chamfer_l2",
        "val_xy_chamfer_l2_penalized": "val_xy_chamfer_l2_penalized",
        "val_sdf_mse": "val_sdf_mse",
        "val_latent_mse": "val_latent_mse",
        "val_aoa_mae": "val_aoa_mae",
        "val_aoa_rmse": "val_aoa_rmse",
        "val_test_total_loss": "val_test_total_loss",
    }
    return {
        "name": f"{args.output_name}_{args.mode}",
        "method": "bayes",
        "metric": {"name": metric_name_map[args.objective], "goal": "minimize"},
        "parameters": {
            "train_fraction": {"value": float(args.train_fraction)},
            "seed": {"distribution": "int_uniform", "min": 1, "max": 100000},
            "epochs": {"distribution": "int_uniform", "min": 30, "max": 500},
            "batch_size": {"values": [8, 16, 24, 32, 48, 64, 96]},
            "lr": {"values": lr_values},
            "T": {"distribution": "int_uniform", "min": 1, "max": 1000},
            "clamp": {"value": float(args.clamp)},
            "pad_x_frac": {"value": float(args.pad_x_frac)},
            "pad_y_frac": {"value": float(args.pad_y_frac)},
            "hid_dim": {"value": int(args.hid_dim)},
            "time_dim": {"value": int(args.time_dim)},
            "cond_dim": {"value": int(args.cond_dim)},
            "start_x": {"values": start_x_values},
            "end_x": {"values": end_x_values},
            "start_alpha": {"values": start_alpha_values},
            "end_alpha": {"values": end_alpha_values},
            "weight_alpha": {"values": stepped_values(0.0, 1.0, step=0.125)},
            "unet_grad_clip": {"values": stepped_values(0.125, 5.0, step=0.125)},
        },
    }


def sample_random_search_config(args, trial_idx: int) -> dict[str, Any]:
    rng = np.random.default_rng(args.seed + trial_idx)
    lr_values = log_stepped_values(1e-5, 1e-2, step=0.125)
    start_x_values = log_stepped_values(1e-6, 1e-3, step=0.125)
    end_x_values = log_stepped_values(1e-3, 2e-2, step=0.125)
    start_alpha_values = log_stepped_values(1e-7, 1e-4, step=0.125)
    end_alpha_values = log_stepped_values(1e-4, 5e-3, step=0.125)
    return {
        "train_fraction": float(args.train_fraction),
        "epochs": int(rng.integers(30, 501)),
        "batch_size": int(rng.choice([8, 16, 24, 32, 48, 64, 96])),
        "lr": float(rng.choice(lr_values)),
        "T": int(rng.integers(1, 1001)),
        "clamp": float(args.clamp),
        "pad_x_frac": float(args.pad_x_frac),
        "pad_y_frac": float(args.pad_y_frac),
        "hid_dim": int(args.hid_dim),
        "time_dim": int(args.time_dim),
        "cond_dim": int(args.cond_dim),
        "start_x": float(rng.choice(start_x_values)),
        "end_x": float(rng.choice(end_x_values)),
        "start_alpha": float(rng.choice(start_alpha_values)),
        "end_alpha": float(rng.choice(end_alpha_values)),
        "weight_alpha": float(rng.choice(stepped_values(0.0, 1.0, step=0.125))),
        "unet_grad_clip": float(rng.choice(stepped_values(0.125, 5.0, step=0.125))),
        "seed": int(rng.integers(1, 100001)),
        "objective": str(args.objective),
    }


def log_history_to_wandb(history: dict[str, list[float]]) -> None:
    run = wandb.run
    if run is None:
        return
    run.define_metric("epoch")
    for key in ("train_total", "train_latent", "train_alpha", "val_total", "val_latent", "val_alpha"):
        run.define_metric(key, step_metric="epoch")
    for idx in range(len(history["train_total"])):
        wandb.log(
            {
                "epoch": idx + 1,
                "train_total": history["train_total"][idx],
                "train_latent": history["train_latent"][idx],
                "train_alpha": history["train_alpha"][idx],
                "val_total": history["val_total"][idx],
                "val_latent": history["val_latent"][idx],
                "val_alpha": history["val_alpha"][idx],
            }
        )


def train_one_run(args, use_wandb: bool) -> dict[str, Any]:
    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    run = wandb.run if use_wandb else None
    config = build_run_config(args, wandb.config if use_wandb else None)
    model_aurelio.set_seed(config["seed"])
    base.seed = int(config["seed"])

    prepared = get_prepared_data(model_aurelio.H, model_aurelio.W, config["clamp"], config["pad_x_frac"], config["pad_y_frac"])
    spec = prepared["spec"]

    train_dataset = model_aurelio.AirfoilPairConditionSDFDataset(
        prepared["init_airfoils_train_np"],
        prepared["target_airfoils_train_np"],
        prepared["c_train_np"],
        prepared["cache_init_train"],
        prepared["cache_target_train"],
    )
    val_dataset = model_aurelio.AirfoilPairConditionSDFDataset(
        prepared["init_airfoils_val_np"],
        prepared["target_airfoils_val_np"],
        prepared["c_val_np"],
        prepared["cache_init_val"],
        prepared["cache_target_val"],
    )
    test_dataset = model_aurelio.AirfoilPairConditionSDFDataset(
        prepared["init_airfoils_test_np"],
        prepared["target_airfoils_test_np"],
        prepared["c_test_np"],
        prepared["cache_init_test"],
        prepared["cache_target_test"],
    )

    train_idx = subset_indices(len(train_dataset), config["train_fraction"], config["seed"]).tolist()
    train_subset = Subset(train_dataset, train_idx)
    train_loader = DataLoader(train_subset, batch_size=config["batch_size"], shuffle=True, drop_last=len(train_subset) >= config["batch_size"])
    val_loader = DataLoader(val_dataset, batch_size=config["batch_size"], shuffle=False, drop_last=False)
    test_loader = DataLoader(test_dataset, batch_size=config["batch_size"], shuffle=False, drop_last=False)

    ae_checkpoint_path = resolve_ae_checkpoint(args.ae_checkpoint_path)
    sdf_model = load_fixed_autoencoder(device=device, checkpoint_path=ae_checkpoint_path)
    print("Using fixed Aurelio AE checkpoint (no AE training in this sweep):")
    print(ae_checkpoint_path)
    print_run_config(config, ae_checkpoint_path, run.id if run else "single_run")
    print("Starting DDM training...")

    unet = unet2D_a.SpatialLatentUNetAoAInit_a_new(
        latent_channels=model_aurelio.SDF_AE_LATENT_CHANNELS,
        c_dim=4,
        hid_dim=config["hid_dim"],
        time_dim=config["time_dim"],
        cond_dim=config["cond_dim"],
    ).to(device)

    sampler = sampler2D_a.SpatialSampler_AoA_a_new(
        T=config["T"],
        start_x=config["start_x"],
        end_x=config["end_x"],
        start_alpha=config["start_alpha"],
        end_alpha=config["end_alpha"],
        device=device,
    )

    history = train_model_latent(
        unet=unet,
        sampler=sampler,
        sdf_model=sdf_model,
        train_loader=train_loader,
        val_loader=val_loader,
        device=device,
        T=config["T"],
        num_epochs=config["epochs"],
        lr=config["lr"],
        grad_clip=config["unet_grad_clip"],
        weight_alpha=config["weight_alpha"],
    )

    val_noise = evaluate_noise_losses(unet, sampler, sdf_model, val_loader, device, config["T"], config["weight_alpha"])
    test_noise = evaluate_noise_losses(unet, sampler, sdf_model, test_loader, device, config["T"], config["weight_alpha"])

    sdf_to_airfoil_points_xy = SDF_copy.sdf_to_airfoil_points_xy
    val_block_metrics, _ = evaluate_block_a_latent_new(unet, sampler, sdf_model, val_loader, device, spec, sdf_to_airfoil_points_xy)
    test_block_metrics, _ = evaluate_block_a_latent_new(unet, sampler, sdf_model, test_loader, device, spec, sdf_to_airfoil_points_xy)
    val_xy_metrics = evaluate_generated_xy_metrics(unet, sampler, sdf_model, val_loader, device, spec, sdf_to_airfoil_points_xy)
    test_xy_metrics = evaluate_generated_xy_metrics(unet, sampler, sdf_model, test_loader, device, spec, sdf_to_airfoil_points_xy)

    output_dir = ensure_dir(repo_root / "outputs" / args.output_name / sanitize_tag(run.id if run else "single_run"))
    metrics_dir = ensure_dir(output_dir / "metrics")
    checkpoint_dir = ensure_dir(repo_root / "checkpoints" / args.output_name)
    checkpoint_tag = build_checkpoint_tag(config, run.id if run else "single_run", args.checkpoint_tag if not use_wandb else None)
    checkpoint_path = checkpoint_dir / f"model_aurelio_unet_{checkpoint_tag}.pt"

    if args.save_checkpoint:
        torch.save(unet.state_dict(), checkpoint_path)

    best_epoch = int(np.nanargmin(np.asarray(history["val_total"], dtype=np.float64))) + 1
    summary = {
        "best_epoch": best_epoch,
        "fixed_ae": True,
        "best_val_total_loss": float(np.nanmin(np.asarray(history["val_total"], dtype=np.float64))),
        "ae_checkpoint_path": str(ae_checkpoint_path),
        "checkpoint_tag": checkpoint_tag,
        "checkpoint_path": str(checkpoint_path),
        "train_indices_count": int(len(train_idx)),
        "val_test_total_loss": float(val_noise["total_loss"]),
        "val_test_latent_noise_loss": float(val_noise["latent_noise_loss"]),
        "val_test_aoa_noise_loss": float(val_noise["aoa_noise_loss"]),
        "test_total_loss": float(test_noise["total_loss"]),
        "test_latent_noise_loss": float(test_noise["latent_noise_loss"]),
        "test_aoa_noise_loss": float(test_noise["aoa_noise_loss"]),
        "val_sdf_mse": float(val_block_metrics["sdf_mse"]),
        "val_latent_mse": float(val_block_metrics["latent_mse"]),
        "val_aoa_mae": float(val_block_metrics["aoa_mae"]),
        "val_aoa_rmse": float(val_block_metrics["aoa_rmse"]),
        "val_xy_mse": float(val_xy_metrics["xy_mse"]),
        "val_xy_rmse": float(val_xy_metrics["xy_rmse"]),
        "val_xy_mean_point_l2": float(val_xy_metrics["xy_mean_point_l2"]),
        "val_xy_chamfer_l2": float(val_xy_metrics["xy_chamfer_l2"]),
        "val_xy_chamfer_l2_penalized": float(val_xy_metrics["xy_chamfer_l2_penalized"]),
        "val_xy_contour_success_rate": float(val_xy_metrics["xy_contour_success_rate"]),
        "test_sdf_mse": float(test_block_metrics["sdf_mse"]),
        "test_latent_mse": float(test_block_metrics["latent_mse"]),
        "test_aoa_mae": float(test_block_metrics["aoa_mae"]),
        "test_aoa_rmse": float(test_block_metrics["aoa_rmse"]),
        "test_contour_extraction_success_rate": float(test_block_metrics["contour_extraction_success_rate"]),
        "test_xy_mse": float(test_xy_metrics["xy_mse"]),
        "test_xy_rmse": float(test_xy_metrics["xy_rmse"]),
        "test_xy_mean_point_l2": float(test_xy_metrics["xy_mean_point_l2"]),
        "test_xy_chamfer_l2": float(test_xy_metrics["xy_chamfer_l2"]),
        "test_xy_chamfer_l2_penalized": float(test_xy_metrics["xy_chamfer_l2_penalized"]),
        "test_xy_contour_success_rate": float(test_xy_metrics["xy_contour_success_rate"]),
        "output_dir": str(output_dir),
    }
    summary.update(flatten_dict(val_block_metrics, prefix="val_block_"))
    summary.update(flatten_dict(test_block_metrics, prefix="test_block_"))
    summary.update(flatten_dict(val_xy_metrics, prefix="val_xy_eval_"))
    summary.update(flatten_dict(test_xy_metrics, prefix="test_xy_eval_"))

    save_json(config, metrics_dir / "aurelio_sweep_config.json")
    save_json(history, metrics_dir / "aurelio_sweep_history.json")
    save_json(val_noise, metrics_dir / "aurelio_sweep_val_noise_metrics.json")
    save_json(test_noise, metrics_dir / "aurelio_sweep_test_noise_metrics.json")
    save_json(val_block_metrics, metrics_dir / "aurelio_sweep_val_block_metrics.json")
    save_json(test_block_metrics, metrics_dir / "aurelio_sweep_test_block_metrics.json")
    save_json(val_xy_metrics, metrics_dir / "aurelio_sweep_val_xy_metrics.json")
    save_json(test_xy_metrics, metrics_dir / "aurelio_sweep_test_xy_metrics.json")
    save_json(summary, metrics_dir / "aurelio_sweep_summary_metrics.json")

    if use_wandb:
        log_history_to_wandb(history)
        wandb.log(summary)

    print(f"Run outputs saved to: {output_dir}")
    print(f"Best val total loss: {summary['best_val_total_loss']:.12f} at epoch {summary['best_epoch']}")
    print(f"Val xy_mse: {summary['val_xy_mse']:.12f}")
    print(f"Val xy_chamfer_l2: {summary['val_xy_chamfer_l2']:.12f}")
    print(f"Val xy_chamfer_l2_penalized: {summary['val_xy_chamfer_l2_penalized']:.12f}")
    print(f"Val sdf_mse: {summary['val_sdf_mse']:.12f}")
    print(f"Val latent_mse: {summary['val_latent_mse']:.12f}")
    print(f"Val aoa_mae: {summary['val_aoa_mae']:.12f}")
    print(f"Test xy_mse: {summary['test_xy_mse']:.12f}")
    print(f"Test xy_chamfer_l2: {summary['test_xy_chamfer_l2']:.12f}")
    print(f"Test xy_chamfer_l2_penalized: {summary['test_xy_chamfer_l2_penalized']:.12f}")
    print(f"Test sdf_mse: {summary['test_sdf_mse']:.12f}")
    print(f"Test latent_mse: {summary['test_latent_mse']:.12f}")
    print(f"Test aoa_mae: {summary['test_aoa_mae']:.12f}")
    return summary


def run_single(args):
    return train_one_run(args, use_wandb=False)


def run_create_sweep(args):
    sweep_id = wandb.sweep(default_sweep_config(args), project=args.project, entity=args.entity)
    print(sweep_id)
    return sweep_id


def _wandb_train():
    args = _WANDB_ARGS
    with wandb.init(project=args.project, entity=args.entity):
        train_one_run(args, use_wandb=True)


def run_agent(args):
    if not args.sweep_id:
        raise ValueError("--sweep-id is required for --mode agent")
    wandb.agent(args.sweep_id, function=_wandb_train, project=args.project, entity=args.entity, count=args.count)


def run_create_and_agent(args):
    sweep_id = run_create_sweep(args)
    args.sweep_id = sweep_id
    run_agent(args)


def run_random_search(args):
    for trial_idx in range(args.count):
        config_override = sample_random_search_config(args, trial_idx)
        with wandb.init(project=args.project, entity=args.entity, group=args.group, config=config_override):
            train_one_run(args, use_wandb=True)


_WANDB_ARGS = None


def main():
    global _WANDB_ARGS
    args = parse_args()
    _WANDB_ARGS = args

    if args.mode == "train":
        run_single(args)
    elif args.mode == "create-sweep":
        run_create_sweep(args)
    elif args.mode == "agent":
        run_agent(args)
    elif args.mode == "create-and-agent":
        run_create_and_agent(args)
    elif args.mode == "random-search":
        run_random_search(args)
    else:
        raise ValueError(f"Unsupported mode: {args.mode}")


if __name__ == "__main__":
    main()
