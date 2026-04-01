from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

import pipeline_aurelio as base
from components import SDF_aurelio as SDF
from models import model_aurelio as model_a
from plotting.plotting import plot_sdf_autoencoder_reconstructions


repo_root = Path(__file__).resolve().parent.parent.parent


def parse_args():
    parser = argparse.ArgumentParser(description="Playground for SDF -> latent -> SDF only.")
    parser.add_argument("--output-name", default="ae_playground_aurelio", help="Output folder name under outputs/.")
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

    base.seed = model_a.SEED
    base.H = model_a.H
    base.W = model_a.W
    base.clamp = model_a.CLAMP
    base.pad_x_frac = model_a.PAD_X_FRAC
    base.pad_y_frac = model_a.PAD_Y_FRAC

    model_a.set_seed(args.seed)
    prepared = base.prepare_data_a()

    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    output_dir = ensure_dir(repo_root / "outputs" / args.output_name)
    plot_dir = ensure_dir(output_dir / "plots")
    metrics_dir = ensure_dir(output_dir / "metrics")
    checkpoint_dir = ensure_dir(repo_root / "checkpoints" / args.output_name)

    checkpoint_tag = args.checkpoint_tag or (
        f"ae_only_h{base.H}_w{base.W}_lat{args.latent_h}x{args.latent_w}x{args.latent_channels}"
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
            grad_clip=model_a.SDF_AE_GRAD_CLIP,
            verbose_every=model_a.SDF_AE_VERBOSE_EVERY,
            near_zero_threshold=args.near_zero_threshold,
            near_zero_weight=args.near_zero_weight,
        )
        if args.save_checkpoint:
            torch.save(ae.state_dict(), checkpoint_path)
            save_json(history, history_path)

    test_metrics = model_a.evaluate_sdf_autoencoder(ae, test_sdf_np, device=device)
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
