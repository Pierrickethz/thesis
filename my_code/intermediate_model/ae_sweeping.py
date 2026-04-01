from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
import wandb

import pipeline as base
from components import SDF
from components import SDF_sweep
from metrics.model_a_metrics import sdf_value_stats
from models import model_a
from plotting.plotting import plot_sdf_autoencoder_reconstructions
from sdf_test import chamfer_distance_xy, xy_roundtrip_metrics


repo_root = Path(__file__).resolve().parent.parent.parent
_PREPARED_CACHE: dict[tuple[int, int, float, float, float], dict[str, Any]] = {}
_DATA_CACHE: dict[tuple[int, int, float, float, float], dict[str, Any]] = {}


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
    parser.add_argument("--resolution", type=int, default=base.H, help="Square SDF/AE resolution used by default.")
    parser.add_argument("--data-h", type=int, default=base.H)
    parser.add_argument("--data-w", type=int, default=base.W)
    parser.add_argument("--model-h", type=int, default=base.H)
    parser.add_argument("--model-w", type=int, default=base.W)
    parser.add_argument("--clamp", type=float, default=base.clamp)
    parser.add_argument("--pad-x-frac", type=float, default=base.pad_x_frac)
    parser.add_argument("--pad-y-frac", type=float, default=base.pad_y_frac)
    parser.add_argument("--near-zero-threshold", type=float, default=model_a.SDF_AE_NEAR_ZERO_THRESHOLD)
    parser.add_argument("--near-zero-weight", type=float, default=model_a.SDF_AE_NEAR_ZERO_WEIGHT)
    parser.add_argument("--latent-channels", type=int, default=model_a.SDF_AE_LATENT_CHANNELS)
    parser.add_argument("--latent-h", type=int, default=None)
    parser.add_argument("--latent-w", type=int, default=None)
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
    parser.add_argument(
        "--objective",
        choices=("xy_mse", "recon_mse", "near_zero_sdf_mse", "xy_chamfer_l2"),
        default="xy_mse",
        help="Primary metric used for sweep selection.",
    )
    parser.add_argument(
        "--allow-mixed-resolution",
        action="store_true",
        help="Allow data/model resolutions to differ. By default the AE sweeps one square resolution end-to-end.",
    )
    parser.add_argument(
        "--allow-non-square",
        action="store_true",
        help="Allow H and W to differ. By default the AE sweeps square grids only.",
    )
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


def snap_from_min(value: float, min_value: float, max_value: float, step: float = 0.125) -> float:
    min_value = float(min_value)
    max_value = float(max_value)
    if max_value - min_value <= step:
        return round3(np.clip(value, min_value, max_value))
    idx = round((float(value) - min_value) / step)
    snapped = min_value + idx * step
    return round3(np.clip(snapped, min_value, max_value))


def subset_sdf(sdf_np, fraction: float, seed: int):
    n_total = len(sdf_np)
    n_keep = max(1, min(n_total, int(round(n_total * fraction / 100.0))))
    idx = np.random.RandomState(seed).permutation(n_total)[:n_keep]
    return np.asarray(sdf_np[idx], dtype=np.float32), idx


def resize_sdf_np(sdf_np: np.ndarray, target_h: int, target_w: int) -> np.ndarray:
    sdf_np = np.asarray(sdf_np, dtype=np.float32)
    if sdf_np.shape[-2:] == (target_h, target_w):
        return sdf_np
    tensor = torch.from_numpy(sdf_np)
    resized = F.interpolate(tensor, size=(target_h, target_w), mode="bilinear", align_corners=False)
    return resized.cpu().numpy().astype(np.float32)


def load_all_slice_airfoils():
    df_train, df_test, df_val = pd.read_pickle(base.data_dir_a / "train_test_val.pkl")
    airfoils_train, airfoils_test, airfoils_val = pd.read_pickle(base.data_dir_a / "train_test_val_airfoils.pkl")
    return {
        "train_airfoils_np": np.asarray(airfoils_train, dtype=np.float32),
        "val_airfoils_np": np.asarray(airfoils_val, dtype=np.float32),
        "test_airfoils_np": np.asarray(airfoils_test, dtype=np.float32),
        "train_rows": int(len(df_train)),
        "val_rows": int(len(df_val)),
        "test_rows": int(len(df_test)),
    }


def full_slice_cache_dir() -> Path:
    return ensure_dir(repo_root / "my_code" / "cache" / "ae_sweeping_full_slices")


def spec_cache_key(spec) -> str:
    spec_dict = {
        "H": int(spec.H),
        "W": int(spec.W),
        "clamp": float(spec.clamp),
        "x_min": float(spec.x_min),
        "x_max": float(spec.x_max),
        "y_min": float(spec.y_min),
        "y_max": float(spec.y_max),
    }
    payload = json.dumps(spec_dict, sort_keys=True).encode("utf-8")
    return hashlib.md5(payload).hexdigest()[:12]


def load_or_create_full_slice_sdf_cache(split_name: str, airfoils_np: np.ndarray, spec) -> Path:
    cache_dir = full_slice_cache_dir()
    cache_name = (
        f"sdf_all_slices_{split_name}_{int(spec.H)}x{int(spec.W)}_"
        f"cl{float(spec.clamp)}_{spec_cache_key(spec)}.npy"
    )
    cache_path = cache_dir / cache_name
    if cache_path.exists():
        return cache_path

    n_samples = int(airfoils_np.shape[0])
    sdf_np = np.lib.format.open_memmap(
        cache_path,
        mode="w+",
        dtype=np.float32,
        shape=(n_samples, 1, spec.H, spec.W),
    )
    chunk_size = int(base.sdf_cache_chunk_size)
    for start in range(0, n_samples, chunk_size):
        end = min(start + chunk_size, n_samples)
        sdf_np[start:end] = SDF.batch_airfoils_to_sdf(airfoils_np[start:end], spec, verbose=False)
        sdf_np.flush()
    return cache_path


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


def evaluate_sdf_autoencoder(
    model,
    sdf_np,
    device: str,
    batch_size: int = 128,
    near_zero_sigma: float = 0.01,
    compare_h: int | None = None,
    compare_w: int | None = None,
):
    model.eval()
    mse_sum = 0.0
    mae_sum = 0.0
    valid_sum = 0.0
    n_items = 0
    weighted_mse_sum = 0.0
    weighted_mae_sum = 0.0
    near_zero_mse_sum = 0.0
    near_zero_mae_sum = 0.0
    near_zero_count = 0
    recon_stats = []

    with torch.no_grad():
        for start in range(0, len(sdf_np), batch_size):
            end = min(start + batch_size, len(sdf_np))
            batch = torch.from_numpy(np.asarray(sdf_np[start:end], dtype=np.float32)).to(device)
            model_batch = batch
            if batch.shape[-2:] != (model.H, model.W):
                model_batch = F.interpolate(batch, size=(model.H, model.W), mode="bilinear", align_corners=False)
            latent = model.encode_sdf(model_batch)
            recon, _, _ = model.decode_z(latent)
            compare_batch = batch
            if compare_h is not None and compare_w is not None and recon.shape[-2:] != (compare_h, compare_w):
                recon = F.interpolate(recon, size=(compare_h, compare_w), mode="bilinear", align_corners=False)
            elif recon.shape[-2:] != batch.shape[-2:]:
                recon = F.interpolate(recon, size=batch.shape[-2:], mode="bilinear", align_corners=False)
            mse_sum += F.mse_loss(recon, batch, reduction="sum").item()
            mae_sum += F.l1_loss(recon, batch, reduction="sum").item()
            _, valid_mask = SDF.sdf_validity_rate(recon)
            valid_sum += float(valid_mask.float().sum().item())
            n_items += int(batch.shape[0])

            # Extra SDF-focused metrics that emphasize the reconstruction close to the zero contour.
            batch_np = batch.detach().cpu().numpy()
            recon_np = recon.detach().cpu().numpy()
            diff_np = recon_np - batch_np
            abs_true_np = np.abs(batch_np)
            weights = np.exp(-abs_true_np / max(near_zero_sigma, 1e-8)).astype(np.float32)
            weights = weights / max(float(weights.mean()), 1e-8)
            weighted_mse_sum += float(np.sum(weights * (diff_np ** 2)))
            weighted_mae_sum += float(np.sum(weights * np.abs(diff_np)))
            near_mask = abs_true_np < near_zero_sigma
            near_zero_count += int(np.sum(near_mask))
            if np.any(near_mask):
                near_zero_mse_sum += float(np.sum(diff_np[near_mask] ** 2))
                near_zero_mae_sum += float(np.sum(np.abs(diff_np[near_mask])))
            for item_idx in range(recon_np.shape[0]):
                recon_stats.append(sdf_value_stats(recon_np[item_idx]))

    num_values = n_items * int(np.prod(sdf_np.shape[1:]))
    recon_frac_neg_mean = float(np.mean([row["frac_neg"] for row in recon_stats])) if recon_stats else float("nan")
    recon_frac_pos_mean = float(np.mean([row["frac_pos"] for row in recon_stats])) if recon_stats else float("nan")
    recon_frac_near_zero_mean = (
        float(np.mean([row["frac_near_zero_1e-2"] for row in recon_stats])) if recon_stats else float("nan")
    )
    return {
        "recon_mse": float(mse_sum / max(1, num_values)),
        "recon_mae": float(mae_sum / max(1, num_values)),
        "sdf_mse": float(mse_sum / max(1, num_values)),
        "sdf_mae": float(mae_sum / max(1, num_values)),
        "weighted_sdf_mse": float(weighted_mse_sum / max(1, num_values)),
        "weighted_sdf_mae": float(weighted_mae_sum / max(1, num_values)),
        "near_zero_sdf_mse": float(near_zero_mse_sum / max(1, near_zero_count)),
        "near_zero_sdf_mae": float(near_zero_mae_sum / max(1, near_zero_count)),
        "near_zero_sigma": float(near_zero_sigma),
        "near_zero_frac": float(near_zero_count / max(1, num_values)),
        "recon_valid_sdf_rate": float(valid_sum / max(1, n_items)),
        "recon_frac_neg_mean": recon_frac_neg_mean,
        "recon_frac_pos_mean": recon_frac_pos_mean,
        "recon_frac_near_zero_1e2_mean": recon_frac_near_zero_mean,
        "n_test": int(n_items),
    }


def evaluate_xy_reconstruction(
    model,
    sdf_np,
    target_airfoils_np,
    spec,
    device: str,
    batch_size: int = 128,
    compare_h: int | None = None,
    compare_w: int | None = None,
    contour_min_points: int = 10,
    contour_upsample_factor: int = 8,
    failure_penalty: float = 1.0,
):
    model.eval()
    chamfer_vals = []
    xy_mse_vals = []
    xy_rmse_vals = []
    mean_point_l2_vals = []
    success_count = 0
    n_items = 0

    with torch.no_grad():
        for start in range(0, len(sdf_np), batch_size):
            end = min(start + batch_size, len(sdf_np))
            batch = torch.from_numpy(np.asarray(sdf_np[start:end], dtype=np.float32)).to(device)
            model_batch = batch
            if batch.shape[-2:] != (model.H, model.W):
                model_batch = F.interpolate(model_batch, size=(model.H, model.W), mode="bilinear", align_corners=False)
            latent = model.encode_sdf(model_batch)
            recon, _, _ = model.decode_z(latent)
            if compare_h is not None and compare_w is not None and recon.shape[-2:] != (compare_h, compare_w):
                recon = F.interpolate(recon, size=(compare_h, compare_w), mode="bilinear", align_corners=False)
            elif recon.shape[-2:] != batch.shape[-2:]:
                recon = F.interpolate(recon, size=batch.shape[-2:], mode="bilinear", align_corners=False)
            recon_np = recon.detach().cpu().numpy()

            for local_idx in range(recon_np.shape[0]):
                global_idx = start + local_idx
                recon_xy = SDF.sdf_to_airfoil_points_xy(
                    recon_np[local_idx],
                    spec=spec,
                    level=0.0,
                    min_points=contour_min_points,
                    upsample_factor=contour_upsample_factor,
                    return_all_contours=False,
                )
                original_xy = np.asarray(target_airfoils_np[global_idx], dtype=np.float32)
                chamfer_metrics = chamfer_distance_xy(original_xy, recon_xy)
                xy_metrics = xy_roundtrip_metrics(original_xy, recon_xy)
                if chamfer_metrics is not None and xy_metrics is not None:
                    success_count += 1
                    chamfer_vals.append(float(chamfer_metrics["chamfer_l2"]))
                    xy_mse_vals.append(float(xy_metrics["xy_mse"]))
                    xy_rmse_vals.append(float(xy_metrics["xy_rmse"]))
                    mean_point_l2_vals.append(float(xy_metrics["mean_point_l2"]))
                n_items += 1

    success_rate = float(success_count / max(1, n_items))
    mean_chamfer = float(np.mean(chamfer_vals)) if chamfer_vals else float("nan")
    mean_xy_mse = float(np.mean(xy_mse_vals)) if xy_mse_vals else float("nan")
    mean_xy_rmse = float(np.mean(xy_rmse_vals)) if xy_rmse_vals else float("nan")
    mean_point_l2 = float(np.mean(mean_point_l2_vals)) if mean_point_l2_vals else float("nan")
    failed_count = n_items - success_count
    penalized_chamfer = (
        float((np.sum(chamfer_vals) + failed_count * failure_penalty) / max(1, n_items))
        if n_items > 0
        else float("nan")
    )
    penalized_xy_rmse = (
        float((np.sum(xy_rmse_vals) + failed_count * failure_penalty) / max(1, n_items))
        if n_items > 0
        else float("nan")
    )
    return {
        "xy_chamfer_l2": mean_chamfer,
        "xy_mse": mean_xy_mse,
        "xy_rmse": mean_xy_rmse,
        "xy_mean_point_l2": mean_point_l2,
        "xy_contour_success_rate": success_rate,
        "xy_failed_count": int(failed_count),
        "xy_success_count": int(success_count),
        "xy_chamfer_l2_penalized": penalized_chamfer,
        "xy_rmse_penalized": penalized_xy_rmse,
        "xy_failure_penalty": float(failure_penalty),
        "n_xy_eval": int(n_items),
    }


def get_prepared_data(h: int, w: int, clamp: float, pad_x_frac: float, pad_y_frac: float):
    cache_key = (int(h), int(w), float(clamp), float(pad_x_frac), float(pad_y_frac))
    if cache_key not in _PREPARED_CACHE:
        model_a.set_seed(base.seed)
        base.H = int(h)
        base.W = int(w)
        base.clamp = float(clamp)
        base.pad_x_frac = float(pad_x_frac)
        base.pad_y_frac = float(pad_y_frac)
        _PREPARED_CACHE[cache_key] = base.prepare_data_a()
    return _PREPARED_CACHE[cache_key]


def get_dataset_cache(h: int, w: int, clamp: float, pad_x_frac: float, pad_y_frac: float):
    cache_key = (int(h), int(w), float(clamp), float(pad_x_frac), float(pad_y_frac))
    if cache_key in _DATA_CACHE:
        return _DATA_CACHE[cache_key]

    prepared = get_prepared_data(h, w, clamp, pad_x_frac, pad_y_frac)
    all_slices = load_all_slice_airfoils()
    spec = prepared["spec"]
    cache_train = load_or_create_full_slice_sdf_cache("train", all_slices["train_airfoils_np"], spec)
    cache_val = load_or_create_full_slice_sdf_cache("val", all_slices["val_airfoils_np"], spec)
    cache_test = load_or_create_full_slice_sdf_cache("test", all_slices["test_airfoils_np"], spec)
    _DATA_CACHE[cache_key] = {
        "prepared": prepared,
        "train_airfoils_np": all_slices["train_airfoils_np"],
        "val_airfoils_np": all_slices["val_airfoils_np"],
        "test_airfoils_np": all_slices["test_airfoils_np"],
        "target_sdf_train_np": np.load(cache_train, mmap_mode="r"),
        "target_sdf_val_np": np.asarray(np.load(cache_val, mmap_mode="r"), dtype=np.float32),
        "target_sdf_test_np": np.asarray(np.load(cache_test, mmap_mode="r"), dtype=np.float32),
    }
    return _DATA_CACHE[cache_key]


def build_checkpoint_tag(config: dict[str, Any], run_id: str | None, override: str | None = None) -> str:
    if override:
        return override
    base_tag = (
        f"ae_data{config['data_h']}x{config['data_w']}_model{config['model_h']}x{config['model_w']}"
        f"_lat{config['latent_h']}x{config['latent_w']}x{config['latent_channels']}"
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
        "resolution": int(args.resolution),
        "data_h": int(args.data_h),
        "data_w": int(args.data_w),
        "model_h": int(args.model_h),
        "model_w": int(args.model_w),
        "clamp": float(args.clamp),
        "pad_x_frac": float(args.pad_x_frac),
        "pad_y_frac": float(args.pad_y_frac),
        "near_zero_threshold": float(args.near_zero_threshold),
        "near_zero_weight": float(args.near_zero_weight),
        "latent_channels": int(args.latent_channels),
        "latent_h": None if args.latent_h is None else int(args.latent_h),
        "latent_w": None if args.latent_w is None else int(args.latent_w),
        "channels": [int(v) for v in args.channels],
        "grad_clip": float(args.grad_clip),
        "verbose_every": int(args.verbose_every),
        "seed": int(args.seed),
        "objective": str(args.objective),
        "allow_mixed_resolution": bool(args.allow_mixed_resolution),
        "allow_non_square": bool(args.allow_non_square),
    }

    if wandb_config is not None:
        for key in list(config):
            if key in wandb_config:
                config[key] = wandb_config[key]
        if all(key in wandb_config for key in ("channel_1", "channel_2", "channel_3")):
            config["channels"] = [
                int(wandb_config["channel_1"]),
                int(wandb_config["channel_2"]),
                int(wandb_config["channel_3"]),
            ]

    config["channels"] = [int(v) for v in config["channels"]]
    config["channels"] = sorted(config["channels"])
    config["channels"][1] = max(config["channels"][1], config["channels"][0] + 1)
    config["channels"][2] = max(config["channels"][2], config["channels"][1] + 1)
    config["resolution"] = int(config["resolution"])
    config["batch_size"] = int(config["batch_size"])
    config["epochs"] = int(config["epochs"])
    config["data_h"] = int(config["data_h"])
    config["data_w"] = int(config["data_w"])
    config["model_h"] = int(config["model_h"])
    config["model_w"] = int(config["model_w"])
    config["clamp"] = float(config["clamp"])
    config["pad_x_frac"] = float(config["pad_x_frac"])
    config["pad_y_frac"] = float(config["pad_y_frac"])
    config["latent_channels"] = int(config["latent_channels"])
    config["latent_h"] = int(config["latent_h"]) if config["latent_h"] is not None else config["model_h"] // 4
    config["latent_w"] = int(config["latent_w"]) if config["latent_w"] is not None else config["latent_h"]
    config["seed"] = int(config["seed"])
    config["train_fraction"] = float(config["train_fraction"])
    config["lr"] = float(config["lr"])
    config["near_zero_threshold"] = float(config["near_zero_threshold"])
    config["near_zero_weight"] = float(config["near_zero_weight"])
    config["grad_clip"] = float(config["grad_clip"])
    config["verbose_every"] = int(config["verbose_every"])
    config["objective"] = str(config["objective"])
    config["allow_mixed_resolution"] = bool(config["allow_mixed_resolution"])
    config["allow_non_square"] = bool(config["allow_non_square"])

    if not config["allow_non_square"]:
        config["data_h"] = config["resolution"]
        config["data_w"] = config["resolution"]
        config["model_h"] = config["resolution"]
        config["model_w"] = config["resolution"]
    if not config["allow_mixed_resolution"]:
        config["model_h"] = config["data_h"]
        config["model_w"] = config["data_w"]

    return config


def default_sweep_config(args) -> dict[str, Any]:
    metric_name_map = {
        "xy_mse": "best_val_xy_mse",
        "recon_mse": "best_val_recon_mse",
        "near_zero_sdf_mse": "best_val_near_zero_sdf_mse",
        "xy_chamfer_l2": "best_val_xy_chamfer_l2",
    }
    sweep = {
        "name": f"{args.output_name}_{args.sweep_method}",
        "method": args.sweep_method,
        "metric": {
            "name": metric_name_map[args.objective],
            "goal": "minimize",
        },
        "parameters": {
            "train_fraction": {"value": float(args.train_fraction)},
            "seed": {"distribution": "int_uniform", "min": 1, "max": 100000},
            "verbose_every": {"value": int(args.verbose_every)},
            "objective": {"value": str(args.objective)},
            "allow_mixed_resolution": {"value": bool(args.allow_mixed_resolution)},
            "allow_non_square": {"value": bool(args.allow_non_square)},
            "epochs": {"distribution": "int_uniform", "min": 20, "max": 500},
            "resolution": {"value": 64},
            "data_h": {"value": 64},
            "data_w": {"value": 64},
            "model_h": {"value": 64},
            "model_w": {"value": 64},
            "clamp": {"values": stepped_values(0.03, 0.2)},
            "pad_x_frac": {"values": stepped_values(0.02, 0.16)},
            "pad_y_frac": {"values": stepped_values(0.05, 0.25)},
            "grad_clip": {"values": stepped_values(0.25, 5.0)},
            "lr": {
                "distribution": "log_uniform_values",
                "min": 5e-5,
                "max": 5e-3,
            },
            "batch_size": {"distribution": "int_uniform", "min": 8, "max": 256},
            "near_zero_threshold": {"distribution": "uniform", "min": 0.001, "max": 0.03},
            "near_zero_weight": {"values": stepped_values(0.0, 8.0)},
            "latent_channels": {"distribution": "int_uniform", "min": 2, "max": 32},
            "latent_h": {"values": [8, 16, 32]},
            "channel_1": {"distribution": "int_uniform", "min": 8, "max": 64},
            "channel_2": {"distribution": "int_uniform", "min": 16, "max": 128},
            "channel_3": {"distribution": "int_uniform", "min": 32, "max": 256},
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
    resolution = 64
    data_h = resolution
    data_w = resolution
    model_h = resolution
    model_w = resolution
    lr = float(10 ** rng.uniform(np.log10(5e-5), np.log10(5e-3)))
    batch_size = int(rng.integers(8, 257))
    epochs = int(rng.integers(20, 501))
    clamp = snap_from_min(rng.uniform(0.03, 0.2), 0.03, 0.2)
    pad_x_frac = snap_from_min(rng.uniform(0.02, 0.16), 0.02, 0.16)
    pad_y_frac = snap_from_min(rng.uniform(0.05, 0.25), 0.05, 0.25)
    near_zero_threshold = float(rng.uniform(0.001, 0.03))
    near_zero_weight = snap_from_min(rng.uniform(0.0, 8.0), 0.0, 8.0)
    latent_channels = int(rng.integers(2, 33))
    grad_clip = snap_from_min(rng.uniform(0.25, 5.0), 0.25, 5.0)
    channel_1 = int(rng.integers(8, 65))
    channel_2 = int(rng.integers(16, 129))
    channel_3 = int(rng.integers(32, 257))
    channels = sorted([channel_1, channel_2, channel_3])
    channels[1] = max(channels[1], channels[0] + 1)
    channels[2] = max(channels[2], channels[1] + 1)
    return {
        "train_fraction": float(args.train_fraction),
        "epochs": epochs,
        "batch_size": batch_size,
        "lr": lr,
        "resolution": resolution,
        "data_h": data_h,
        "data_w": data_w,
        "model_h": model_h,
        "model_w": model_w,
        "clamp": clamp,
        "pad_x_frac": pad_x_frac,
        "pad_y_frac": pad_y_frac,
        "near_zero_threshold": near_zero_threshold,
        "near_zero_weight": near_zero_weight,
        "latent_channels": latent_channels,
        "latent_h": int(rng.choice([8, 16, 32])),
        "latent_w": None,
        "channels": [int(v) for v in channels],
        "grad_clip": grad_clip,
        "verbose_every": int(args.verbose_every),
        "seed": int(rng.integers(1, 100001)),
        "objective": str(args.objective),
        "allow_mixed_resolution": bool(args.allow_mixed_resolution),
        "allow_non_square": bool(args.allow_non_square),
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
    run.define_metric("best_val_recon_mse", summary="min")
    run.define_metric("best_val_near_zero_sdf_mse", summary="min")
    run.define_metric("best_val_xy_mse", summary="min")
    run.define_metric("best_val_xy_chamfer_l2", summary="min")
    run.define_metric("best_val_base_loss", summary="min")
    run.define_metric("val_recon_mse", summary="min")
    run.define_metric("val_weighted_sdf_mse", summary="min")
    run.define_metric("val_near_zero_sdf_mse", summary="min")
    run.define_metric("test_recon_mse", summary="min")
    run.define_metric("test_weighted_sdf_mse", summary="min")
    run.define_metric("test_near_zero_sdf_mse", summary="min")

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

    base.H = int(config["data_h"])
    base.W = int(config["data_w"])
    base.clamp = float(config["clamp"])
    base.pad_x_frac = float(config["pad_x_frac"])
    base.pad_y_frac = float(config["pad_y_frac"])
    dataset_cache = get_dataset_cache(
        config["data_h"],
        config["data_w"],
        config["clamp"],
        config["pad_x_frac"],
        config["pad_y_frac"],
    )
    prepared = dataset_cache["prepared"]
    train_sdf_np, train_idx = subset_sdf(
        dataset_cache["target_sdf_train_np"],
        config["train_fraction"],
        config["seed"],
    )
    val_sdf_np = dataset_cache["target_sdf_val_np"]
    test_sdf_np = dataset_cache["target_sdf_test_np"]
    val_target_airfoils_np = dataset_cache["val_airfoils_np"]
    test_target_airfoils_np = dataset_cache["test_airfoils_np"]

    expected_sdf_shape = (1, int(config["data_h"]), int(config["data_w"]))
    if tuple(train_sdf_np.shape[1:]) != expected_sdf_shape:
        raise ValueError(
            f"SDF preprocessing/encoder mismatch for train data: expected {expected_sdf_shape}, got {tuple(train_sdf_np.shape[1:])}"
        )
    if tuple(val_sdf_np.shape[1:]) != expected_sdf_shape:
        raise ValueError(
            f"SDF preprocessing/encoder mismatch for val data: expected {expected_sdf_shape}, got {tuple(val_sdf_np.shape[1:])}"
        )
    if tuple(test_sdf_np.shape[1:]) != expected_sdf_shape:
        raise ValueError(
            f"SDF preprocessing/encoder mismatch for test data: expected {expected_sdf_shape}, got {tuple(test_sdf_np.shape[1:])}"
        )
    if config["model_h"] > config["data_h"] or config["model_w"] > config["data_w"]:
        raise ValueError(
            f"Model grid must not exceed data grid for this search: data={config['data_h']}x{config['data_w']}, model={config['model_h']}x{config['model_w']}"
        )
    if config["model_h"] % config["latent_h"] != 0 or config["model_w"] % config["latent_w"] != 0:
        raise ValueError(
            f"Latent grid must divide model grid exactly: model={config['model_h']}x{config['model_w']}, "
            f"latent={config['latent_h']}x{config['latent_w']}"
        )
    scale_h = config["model_h"] // config["latent_h"]
    scale_w = config["model_w"] // config["latent_w"]
    if scale_h != scale_w or scale_h not in (2, 4, 8):
        raise ValueError(
            f"SDF_sweep supports only isotropic 2x/4x/8x downsampling: model={config['model_h']}x{config['model_w']}, "
            f"latent={config['latent_h']}x{config['latent_w']}"
        )

    train_model_sdf_np = resize_sdf_np(train_sdf_np, config["model_h"], config["model_w"])
    val_model_sdf_np = resize_sdf_np(val_sdf_np, config["model_h"], config["model_w"])
    test_model_sdf_np = resize_sdf_np(test_sdf_np, config["model_h"], config["model_w"])

    ae = SDF_sweep.SpatialSDFAutoencoder(
        H=config["model_h"],
        W=config["model_w"],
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

    ae, history, _ = SDF_sweep.SpatialSDFAutoencoder.train_model(
        model=ae,
        sdf_train_np=train_model_sdf_np,
        sdf_val_np=val_model_sdf_np,
        epochs=config["epochs"],
        batch_size=config["batch_size"],
        lr=config["lr"],
        device=device,
        grad_clip=config["grad_clip"],
        verbose_every=config["verbose_every"],
        near_zero_threshold=config["near_zero_threshold"],
        near_zero_weight=config["near_zero_weight"],
    )

    val_metrics = evaluate_sdf_autoencoder(
        ae,
        val_sdf_np,
        device=device,
        batch_size=config["batch_size"],
        near_zero_sigma=config["near_zero_threshold"],
        compare_h=config["data_h"],
        compare_w=config["data_w"],
    )
    test_metrics = evaluate_sdf_autoencoder(
        ae,
        test_sdf_np,
        device=device,
        batch_size=config["batch_size"],
        near_zero_sigma=config["near_zero_threshold"],
        compare_h=config["data_h"],
        compare_w=config["data_w"],
    )
    val_xy_metrics = evaluate_xy_reconstruction(
        ae,
        val_sdf_np,
        val_target_airfoils_np,
        spec=prepared["spec"],
        device=device,
        batch_size=config["batch_size"],
        compare_h=config["data_h"],
        compare_w=config["data_w"],
    )
    test_xy_metrics = evaluate_xy_reconstruction(
        ae,
        test_sdf_np,
        test_target_airfoils_np,
        spec=prepared["spec"],
        device=device,
        batch_size=config["batch_size"],
        compare_h=config["data_h"],
        compare_w=config["data_w"],
    )
    latent_stats = evaluate_latent_stats(ae, test_model_sdf_np, device=device)

    best_val_idx = int(np.nanargmin(np.asarray(history["val"], dtype=np.float64)))
    summary_metrics = {
        "best_epoch": best_val_idx + 1,
        "best_val_loss": float(history["val"][best_val_idx]),
        "best_val_recon_mse": float(val_metrics["recon_mse"]),
        "best_val_near_zero_sdf_mse": float(val_metrics["near_zero_sdf_mse"]),
        "best_val_xy_mse": float(val_xy_metrics["xy_mse"]),
        "best_val_xy_chamfer_l2": float(val_xy_metrics["xy_chamfer_l2"]),
        "best_val_base_loss": float(history["val_base"][best_val_idx]),
        "best_val_near_zero_loss": float(history["val_near_zero"][best_val_idx]),
        "final_train_loss": float(history["train"][-1]),
        "final_val_loss": float(history["val"][-1]),
        "val_recon_mse": float(val_metrics["recon_mse"]),
        "val_recon_mae": float(val_metrics["recon_mae"]),
        "val_sdf_mse": float(val_metrics["sdf_mse"]),
        "val_sdf_mae": float(val_metrics["sdf_mae"]),
        "val_weighted_sdf_mse": float(val_metrics["weighted_sdf_mse"]),
        "val_weighted_sdf_mae": float(val_metrics["weighted_sdf_mae"]),
        "val_near_zero_sdf_mse": float(val_metrics["near_zero_sdf_mse"]),
        "val_near_zero_sdf_mae": float(val_metrics["near_zero_sdf_mae"]),
        "val_recon_valid_sdf_rate": float(val_metrics["recon_valid_sdf_rate"]),
        "val_xy_chamfer_l2": float(val_xy_metrics["xy_chamfer_l2"]),
        "val_xy_chamfer_l2_penalized": float(val_xy_metrics["xy_chamfer_l2_penalized"]),
        "val_xy_mse": float(val_xy_metrics["xy_mse"]),
        "val_xy_rmse": float(val_xy_metrics["xy_rmse"]),
        "val_xy_mean_point_l2": float(val_xy_metrics["xy_mean_point_l2"]),
        "val_xy_contour_success_rate": float(val_xy_metrics["xy_contour_success_rate"]),
        "test_recon_mse": float(test_metrics["recon_mse"]),
        "test_recon_mae": float(test_metrics["recon_mae"]),
        "test_sdf_mse": float(test_metrics["sdf_mse"]),
        "test_sdf_mae": float(test_metrics["sdf_mae"]),
        "test_weighted_sdf_mse": float(test_metrics["weighted_sdf_mse"]),
        "test_weighted_sdf_mae": float(test_metrics["weighted_sdf_mae"]),
        "test_near_zero_sdf_mse": float(test_metrics["near_zero_sdf_mse"]),
        "test_near_zero_sdf_mae": float(test_metrics["near_zero_sdf_mae"]),
        "test_recon_valid_sdf_rate": float(test_metrics["recon_valid_sdf_rate"]),
        "test_xy_chamfer_l2": float(test_xy_metrics["xy_chamfer_l2"]),
        "test_xy_chamfer_l2_penalized": float(test_xy_metrics["xy_chamfer_l2_penalized"]),
        "test_xy_mse": float(test_xy_metrics["xy_mse"]),
        "test_xy_rmse": float(test_xy_metrics["xy_rmse"]),
        "test_xy_mean_point_l2": float(test_xy_metrics["xy_mean_point_l2"]),
        "test_xy_contour_success_rate": float(test_xy_metrics["xy_contour_success_rate"]),
        **latent_stats,
    }

    full_config = {
        **config,
        "device": device,
        "checkpoint_tag": checkpoint_tag,
        "checkpoint_path": str(checkpoint_path),
        "train_indices_count": int(len(train_idx)),
        "train_full_slice_count": int(len(dataset_cache["train_airfoils_np"])),
        "val_full_slice_count": int(len(dataset_cache["val_airfoils_np"])),
        "test_full_slice_count": int(len(dataset_cache["test_airfoils_np"])),
        "output_dir": str(output_dir),
    }

    if not args.disable_checkpoint:
        torch.save(ae.state_dict(), checkpoint_path)
        save_json(history, history_path)

    if args.save_plots:
        plot_sdf_autoencoder_reconstructions(
            sdf_batch=test_model_sdf_np,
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
    save_json(val_metrics, metrics_dir / "ae_sweep_val_metrics.json")
    save_json(test_metrics, metrics_dir / "ae_sweep_test_metrics.json")
    save_json(val_xy_metrics, metrics_dir / "ae_sweep_val_xy_metrics.json")
    save_json(test_xy_metrics, metrics_dir / "ae_sweep_test_xy_metrics.json")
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
    print(f"Objective: {config['objective']}")
    print(f"Best val loss: {summary_metrics['best_val_loss']:.12f} at epoch {summary_metrics['best_epoch']}")
    print(f"Val xy_chamfer_l2_penalized: {summary_metrics['val_xy_chamfer_l2_penalized']:.12f}")
    print(f"Val xy_contour_success_rate: {summary_metrics['val_xy_contour_success_rate']:.6f}")
    print(f"Val recon_mse: {summary_metrics['val_recon_mse']:.12f}")
    print(f"Val near_zero_sdf_mse: {summary_metrics['val_near_zero_sdf_mse']:.12f}")
    print(f"Test xy_chamfer_l2_penalized: {summary_metrics['test_xy_chamfer_l2_penalized']:.12f}")
    print(f"Test xy_contour_success_rate: {summary_metrics['test_xy_contour_success_rate']:.6f}")
    print(f"Test recon_mse: {summary_metrics['test_recon_mse']:.12f}")
    print(f"Test near_zero_sdf_mse: {summary_metrics['test_near_zero_sdf_mse']:.12f}")
    print(f"Test valid SDF rate: {summary_metrics['test_recon_valid_sdf_rate']:.6f}")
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
            f"epochs={config_override['epochs']}, "
            f"data={config_override['data_h']}x{config_override['data_w']}, "
            f"model={config_override['model_h']}x{config_override['model_w']}, "
            f"clamp={config_override['clamp']}, "
            f"pad=({config_override['pad_x_frac']},{config_override['pad_y_frac']}), "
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
