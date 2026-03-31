from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

import pipeline_new_copy as base
from components import SDF
from metrics.model_a_metrics import sdf_value_stats
from models import model_a
from plotting.plotting import plot_sdf_autoencoder_reconstructions


repo_root = Path(__file__).resolve().parent.parent.parent

ROSE_PLASMA_DEFAULTS = {
    "h": 256,
    "w": 256,
    "clamp": 0.03,
    "pad_x_frac": 0.05,
    "pad_y_frac": 0.05,
    "epochs": 220,
    "batch_size": 8,
    "lr": 1.12118813040186e-4,
    "near_zero_threshold": 0.005,
    "near_zero_weight": 1.0,
    "latent_channels": 24,
    "channels": (64, 128, 256),
    "grad_clip": 0.25,
}


def parse_args():
    parser = argparse.ArgumentParser(description="Playground for SDF -> latent -> SDF only.")
    parser.add_argument("--output-name", default="ae_playground_copy", help="Output folder name under outputs/.")
    parser.add_argument("--train-fraction", type=float, default=100.0)
    parser.add_argument("--epochs", type=int, default=ROSE_PLASMA_DEFAULTS["epochs"])
    parser.add_argument("--batch-size", type=int, default=ROSE_PLASMA_DEFAULTS["batch_size"])
    parser.add_argument("--lr", type=float, default=ROSE_PLASMA_DEFAULTS["lr"])
    parser.add_argument("--near-zero-threshold", type=float, default=ROSE_PLASMA_DEFAULTS["near_zero_threshold"])
    parser.add_argument("--near-zero-weight", type=float, default=ROSE_PLASMA_DEFAULTS["near_zero_weight"])
    parser.add_argument("--latent-channels", type=int, default=ROSE_PLASMA_DEFAULTS["latent_channels"])
    parser.add_argument("--latent-h", type=int, default=None, help="Defaults to H//4.")
    parser.add_argument("--latent-w", type=int, default=None, help="Defaults to W//4.")
    parser.add_argument(
        "--channels",
        type=int,
        nargs=3,
        default=list(ROSE_PLASMA_DEFAULTS["channels"]),
        metavar=("C1", "C2", "C3"),
        help="AE encoder/decoder channels.",
    )
    parser.add_argument("--h", type=int, default=ROSE_PLASMA_DEFAULTS["h"], help="SDF grid height.")
    parser.add_argument("--w", type=int, default=ROSE_PLASMA_DEFAULTS["w"], help="SDF grid width.")
    parser.add_argument("--clamp", type=float, default=ROSE_PLASMA_DEFAULTS["clamp"])
    parser.add_argument("--pad-x-frac", type=float, default=ROSE_PLASMA_DEFAULTS["pad_x_frac"])
    parser.add_argument("--pad-y-frac", type=float, default=ROSE_PLASMA_DEFAULTS["pad_y_frac"])
    parser.add_argument("--grad-clip", type=float, default=ROSE_PLASMA_DEFAULTS["grad_clip"])
    parser.add_argument("--seed", type=int, default=base.seed)
    parser.add_argument("--device", default=None, help="cpu or cuda; default auto")
    parser.add_argument("--load-checkpoint", action="store_true", help="Load AE checkpoint if it exists.")
    parser.add_argument("--save-checkpoint", action="store_true", help="Save trained AE checkpoint.")
    parser.add_argument("--skip-train", action="store_true", help="Do not train, only load/evaluate.")
    parser.add_argument("--checkpoint-tag", default=None, help="Custom AE checkpoint tag.")
    return parser.parse_args()


def ensure_dir(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    return path


def save_json(obj, path: Path) -> None:
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2)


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


def evaluate_sdf_autoencoder(
    model,
    sdf_np,
    device: str,
    batch_size: int = 128,
    near_zero_sigma: float = 0.01,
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
            recon, _, _ = model(batch)
            mse_sum += F.mse_loss(recon, batch, reduction="sum").item()
            mae_sum += F.l1_loss(recon, batch, reduction="sum").item()
            _, valid_mask = SDF.sdf_validity_rate(recon)
            valid_sum += float(valid_mask.float().sum().item())
            n_items += int(batch.shape[0])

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


def main():
    args = parse_args()

    if args.h % 4 != 0 or args.w % 4 != 0:
        raise ValueError(f"H and W must be divisible by 4 for the spatial AE, got {args.h}x{args.w}")
    if args.latent_h is None:
        args.latent_h = args.h // 4
    if args.latent_w is None:
        args.latent_w = args.w // 4
    if args.h // 4 != args.latent_h or args.w // 4 != args.latent_w:
        raise ValueError(
            f"Latent grid must match H//4 and W//4, got HxW={args.h}x{args.w} "
            f"and latent={args.latent_h}x{args.latent_w}"
        )

    model_a.set_seed(args.seed)

    base.H = args.h
    base.W = args.w
    base.clamp = args.clamp
    base.pad_x_frac = args.pad_x_frac
    base.pad_y_frac = args.pad_y_frac

    prepared = base.prepare_data_a_new()

    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    output_dir = ensure_dir(repo_root / "outputs" / args.output_name)
    plot_dir = ensure_dir(output_dir / "plots")
    metrics_dir = ensure_dir(output_dir / "metrics")
    checkpoint_dir = ensure_dir(repo_root / "checkpoints" / args.output_name)

    checkpoint_tag = args.checkpoint_tag or (
        f"ae_only_h{args.h}_w{args.w}_lat{args.latent_h}x{args.latent_w}x{args.latent_channels}"
        f"_ch{'-'.join(map(str, args.channels))}_lr{args.lr:.0e}"
    )
    checkpoint_path = checkpoint_dir / f"sdf_ae_{checkpoint_tag}.pt"
    history_path = checkpoint_dir / f"sdf_ae_history_{checkpoint_tag}.json"

    target_sdf_train_np = np.load(prepared["cache_target_train"], mmap_mode="r")
    target_sdf_val_np = np.load(prepared["cache_target_val"], mmap_mode="r")
    target_sdf_test_np = np.load(prepared["cache_target_test"], mmap_mode="r")

    train_sdf_np, train_idx = subset_sdf(target_sdf_train_np, args.train_fraction, args.seed)
    val_sdf_np = np.asarray(target_sdf_val_np, dtype=np.float32)
    test_sdf_np = np.asarray(target_sdf_test_np, dtype=np.float32)

    expected_shape = (1, args.h, args.w)
    for split_name, split_sdf_np in (
        ("train", train_sdf_np),
        ("val", val_sdf_np),
        ("test", test_sdf_np),
    ):
        actual_shape = tuple(split_sdf_np.shape[1:])
        if actual_shape != expected_shape:
            raise ValueError(
                f"{split_name} SDF shape mismatch: expected (*,{expected_shape[0]},{expected_shape[1]},{expected_shape[2]}), "
                f"got {tuple(split_sdf_np.shape)}"
            )

    ae = SDF.SpatialSDFAutoencoder(
        H=args.h,
        W=args.w,
        latent_channels=args.latent_channels,
        latent_h=args.latent_h,
        latent_w=args.latent_w,
        channels=tuple(args.channels),
    ).to(device)

    history = {"train": [], "val": []}
    if args.load_checkpoint and checkpoint_path.exists():
        ae.load_state_dict(torch.load(checkpoint_path, map_location=device))
        if history_path.exists():
            with open(history_path, "r", encoding="utf-8") as f:
                history = json.load(f)

    if not args.skip_train:
        ae, history, _ = SDF.SpatialSDFAutoencoder.train_model(
            model=ae,
            sdf_train_np=train_sdf_np,
            sdf_val_np=val_sdf_np,
            epochs=args.epochs,
            batch_size=args.batch_size,
            lr=args.lr,
            device=device,
            grad_clip=args.grad_clip,
            verbose_every=10,
            near_zero_threshold=args.near_zero_threshold,
            near_zero_weight=args.near_zero_weight,
        )
        if args.save_checkpoint:
            torch.save(ae.state_dict(), checkpoint_path)
            save_json(history, history_path)

    test_metrics = evaluate_sdf_autoencoder(ae, test_sdf_np, device=device)
    latent_stats = evaluate_latent_stats(ae, test_sdf_np, device=device)

    plot_sdf_autoencoder_reconstructions(
        sdf_batch=test_sdf_np,
        sdf_model=ae,
        spec=prepared["spec"],
        sdf_to_airfoil_points_xy=SDF.sdf_to_airfoil_points_xy,
        plot_dir=plot_dir,
        device=device,
        filename="sdf_ae_reconstructions_playground.png",
        seed=args.seed,
    )

    config = {
        "train_fraction": args.train_fraction,
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "lr": args.lr,
        "h": args.h,
        "w": args.w,
        "clamp": args.clamp,
        "pad_x_frac": args.pad_x_frac,
        "pad_y_frac": args.pad_y_frac,
        "near_zero_threshold": args.near_zero_threshold,
        "near_zero_weight": args.near_zero_weight,
        "latent_channels": args.latent_channels,
        "latent_h": args.latent_h,
        "latent_w": args.latent_w,
        "channels": list(args.channels),
        "grad_clip": args.grad_clip,
        "seed": args.seed,
        "device": device,
        "checkpoint_tag": checkpoint_tag,
        "checkpoint_path": str(checkpoint_path),
        "train_indices_count": int(len(train_idx)),
    }

    save_json(config, metrics_dir / "ae_playground_config.json")
    save_json(history, metrics_dir / "ae_playground_history.json")
    save_json(test_metrics, metrics_dir / "ae_playground_test_metrics.json")
    save_json(latent_stats, metrics_dir / "ae_playground_latent_stats.json")

    print(f"AE playground outputs saved to: {plot_dir}")
    print(f"AE playground metrics saved to: {metrics_dir}")
    print(f"AE recon_mse: {test_metrics['recon_mse']:.12f}")
    print(f"AE recon_mae: {test_metrics['recon_mae']:.12f}")
    print(f"AE valid_sdf_rate: {test_metrics['recon_valid_sdf_rate']:.6f}")
    print(f"Latent std: {latent_stats['latent_std']:.6f}")


if __name__ == "__main__":
    main()
