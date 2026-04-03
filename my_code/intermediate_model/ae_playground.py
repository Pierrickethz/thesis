from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

import pipeline as base
from components import SDF
from ae_sweeping import evaluate_sdf_autoencoder, evaluate_xy_reconstruction
from models import model_a
from plotting.plotting_a import plot_sdf_autoencoder_reconstructions


repo_root = Path(__file__).resolve().parent.parent.parent


def parse_args():
    parser = argparse.ArgumentParser(description="Playground for SDF -> latent -> SDF only.")
    parser.add_argument("--output-name", default="ae_playground", help="Output folder name under outputs/.")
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


def main():
    args = parse_args()

    model_a.set_seed(args.seed)
    prepared = base.prepare_data_a()

    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    output_dir = ensure_dir(repo_root / "outputs" / args.output_name)
    plot_dir = ensure_dir(output_dir / "plots")
    metrics_dir = ensure_dir(output_dir / "metrics")
    checkpoint_dir = ensure_dir(repo_root / "checkpoints" / args.output_name)

    checkpoint_tag = args.checkpoint_tag or model_a.SDF_AE_CHECKPOINT_TAG
    checkpoint_path = checkpoint_dir / f"sdf_ae_{checkpoint_tag}.pt"
    history_path = checkpoint_dir / f"sdf_ae_history_{checkpoint_tag}.json"

    target_sdf_train_np = np.load(prepared["cache_target_train"], mmap_mode="r")
    target_sdf_val_np = np.load(prepared["cache_target_val"], mmap_mode="r")
    target_sdf_test_np = np.load(prepared["cache_target_test"], mmap_mode="r")
    target_airfoils_val_np = prepared["target_airfoils_val_np"]
    target_airfoils_test_np = prepared["target_airfoils_test_np"]

    train_sdf_np, train_idx = subset_sdf(target_sdf_train_np, args.train_fraction, args.seed)
    val_sdf_np = np.asarray(target_sdf_val_np, dtype=np.float32)
    test_sdf_np = np.asarray(target_sdf_test_np, dtype=np.float32)

    ae = SDF.SpatialSDFAutoencoder(
        H=base.H,
        W=base.W,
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
            grad_clip=1.0,
            verbose_every=10,
            near_zero_threshold=args.near_zero_threshold,
            near_zero_weight=args.near_zero_weight,
        )
        if args.save_checkpoint:
            torch.save(ae.state_dict(), checkpoint_path)
            save_json(history, history_path)

    val_metrics = evaluate_sdf_autoencoder(
        ae,
        val_sdf_np,
        device=device,
        batch_size=args.batch_size,
        near_zero_sigma=args.near_zero_threshold,
        compare_h=base.H,
        compare_w=base.W,
    )
    test_metrics = evaluate_sdf_autoencoder(
        ae,
        test_sdf_np,
        device=device,
        batch_size=args.batch_size,
        near_zero_sigma=args.near_zero_threshold,
        compare_h=base.H,
        compare_w=base.W,
    )
    val_xy_metrics = evaluate_xy_reconstruction(
        ae,
        val_sdf_np,
        target_airfoils_val_np,
        spec=prepared["spec"],
        device=device,
        batch_size=args.batch_size,
        compare_h=base.H,
        compare_w=base.W,
    )
    test_xy_metrics = evaluate_xy_reconstruction(
        ae,
        test_sdf_np,
        target_airfoils_test_np,
        spec=prepared["spec"],
        device=device,
        batch_size=args.batch_size,
        compare_h=base.H,
        compare_w=base.W,
    )
    latent_stats = evaluate_latent_stats(ae, test_sdf_np, device=device)

    best_epoch = None
    best_val_loss = float("nan")
    best_val_base_loss = float("nan")
    best_val_near_zero_loss = float("nan")
    final_train_loss = float("nan")
    final_val_loss = float("nan")
    if history.get("val"):
        val_hist = np.asarray(history["val"], dtype=np.float64)
        if val_hist.size > 0 and np.any(np.isfinite(val_hist)):
            best_val_idx = int(np.nanargmin(val_hist))
            best_epoch = best_val_idx + 1
            best_val_loss = float(history["val"][best_val_idx])
            if history.get("val_base"):
                best_val_base_loss = float(history["val_base"][best_val_idx])
            if history.get("val_near_zero"):
                best_val_near_zero_loss = float(history["val_near_zero"][best_val_idx])
            if history.get("train"):
                final_train_loss = float(history["train"][-1])
            final_val_loss = float(history["val"][-1])

    summary_metrics = {
        "best_epoch": best_epoch,
        "best_val_loss": best_val_loss,
        "best_val_recon_mse": float(val_metrics["recon_mse"]),
        "best_val_near_zero_sdf_mse": float(val_metrics["near_zero_sdf_mse"]),
        "best_val_xy_mse": float(val_xy_metrics["xy_mse"]),
        "best_val_xy_chamfer_l2": float(val_xy_metrics["xy_chamfer_l2"]),
        "best_val_base_loss": best_val_base_loss,
        "best_val_near_zero_loss": best_val_near_zero_loss,
        "final_train_loss": final_train_loss,
        "final_val_loss": final_val_loss,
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
        "near_zero_threshold": args.near_zero_threshold,
        "near_zero_weight": args.near_zero_weight,
        "latent_channels": args.latent_channels,
        "latent_h": args.latent_h,
        "latent_w": args.latent_w,
        "channels": list(args.channels),
        "seed": args.seed,
        "device": device,
        "checkpoint_tag": checkpoint_tag,
        "checkpoint_path": str(checkpoint_path),
        "train_indices_count": int(len(train_idx)),
    }

    save_json(config, metrics_dir / "ae_playground_config.json")
    save_json(history, metrics_dir / "ae_playground_history.json")
    save_json(val_metrics, metrics_dir / "ae_playground_val_metrics.json")
    save_json(test_metrics, metrics_dir / "ae_playground_test_metrics.json")
    save_json(val_xy_metrics, metrics_dir / "ae_playground_val_xy_metrics.json")
    save_json(test_xy_metrics, metrics_dir / "ae_playground_test_xy_metrics.json")
    save_json(latent_stats, metrics_dir / "ae_playground_latent_stats.json")
    save_json(summary_metrics, metrics_dir / "ae_playground_summary_metrics.json")

    print(f"AE playground outputs saved to: {plot_dir}")
    print(f"AE playground metrics saved to: {metrics_dir}")
    print(f"Val xy_chamfer_l2_penalized: {summary_metrics['val_xy_chamfer_l2_penalized']:.12f}")
    print(f"Val recon_mse: {summary_metrics['val_recon_mse']:.12f}")
    print(f"Val near_zero_sdf_mse: {summary_metrics['val_near_zero_sdf_mse']:.12f}")
    print(f"Test xy_chamfer_l2_penalized: {summary_metrics['test_xy_chamfer_l2_penalized']:.12f}")
    print(f"Test recon_mse: {summary_metrics['test_recon_mse']:.12f}")
    print(f"Test near_zero_sdf_mse: {summary_metrics['test_near_zero_sdf_mse']:.12f}")
    print(f"Test valid SDF rate: {summary_metrics['test_recon_valid_sdf_rate']:.6f}")
    print(f"Latent std: {summary_metrics['latent_std']:.6f}")


if __name__ == "__main__":
    main()
