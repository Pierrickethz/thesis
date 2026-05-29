from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from components import SDF


DEFAULT_H = 64
DEFAULT_W = 64
DEFAULT_LATENT_H = 16
DEFAULT_LATENT_W = 16
DEFAULT_LATENT_CHANNELS = 4
DEFAULT_CHANNELS = (16, 32, 64)
DEFAULT_EPOCHS = 120
DEFAULT_BATCH_SIZE = 64
DEFAULT_LR = 1e-3
DEFAULT_NEAR_ZERO_THRESHOLD = 0.010
DEFAULT_NEAR_ZERO_WEIGHT = 0.0
DEFAULT_CHECKPOINT_TAG = "64x64_spatial16x16x4_shared_v1"


def ensure_dir(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    return path


def save_json(obj, path: Path) -> None:
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2)


def components_dir() -> Path:
    return Path(__file__).resolve().parent


def default_device() -> str:
    return "cuda" if torch.cuda.is_available() else "cpu"


def checkpoint_paths(checkpoint_tag: str = DEFAULT_CHECKPOINT_TAG, base_dir: Path | None = None) -> tuple[Path, Path]:
    base_dir = components_dir() if base_dir is None else Path(base_dir)
    ensure_dir(base_dir)
    checkpoint_path = base_dir / f"sdf_ae_{checkpoint_tag}.pt"
    history_path = base_dir / f"sdf_ae_history_{checkpoint_tag}.json"
    return checkpoint_path, history_path


def build_autoencoder(
    H: int = DEFAULT_H,
    W: int = DEFAULT_W,
    latent_channels: int = DEFAULT_LATENT_CHANNELS,
    latent_h: int = DEFAULT_LATENT_H,
    latent_w: int = DEFAULT_LATENT_W,
    channels: tuple[int, int, int] = DEFAULT_CHANNELS,
    device: str | None = None,
):
    device = default_device() if device is None else device
    model = SDF.SpatialSDFAutoencoder(
        H=H,
        W=W,
        latent_channels=latent_channels,
        latent_h=latent_h,
        latent_w=latent_w,
        channels=channels,
    ).to(device)
    return model


def evaluate_autoencoder(model, sdf_np, device: str, batch_size: int = 128):
    model.eval()
    mse_sum = 0.0
    mae_sum = 0.0
    n_items = 0
    valid_sum = 0.0

    with torch.no_grad():
        for start in range(0, len(sdf_np), batch_size):
            end = min(start + batch_size, len(sdf_np))
            batch = torch.from_numpy(np.asarray(sdf_np[start:end], dtype=np.float32)).to(device)
            latent = model.encode_sdf(batch)
            recon, _, _ = model.decode_z(latent)
            mse_sum += torch.nn.functional.mse_loss(recon, batch, reduction="sum").item()
            mae_sum += torch.nn.functional.l1_loss(recon, batch, reduction="sum").item()
            _, valid_mask = SDF.sdf_validity_rate(recon)
            valid_sum += float(valid_mask.float().sum().item())
            n_items += int(batch.shape[0])

    num_values = n_items * int(np.prod(sdf_np.shape[1:]))
    return {
        "recon_mse": float(mse_sum / max(1, num_values)),
        "recon_mae": float(mae_sum / max(1, num_values)),
        "recon_valid_sdf_rate": float(valid_sum / max(1, n_items)),
        "n_eval": int(n_items),
    }


def load_or_train_autoencoder(
    train_sdf_np: np.ndarray,
    val_sdf_np: np.ndarray | None = None,
    *,
    device: str | None = None,
    checkpoint_tag: str = DEFAULT_CHECKPOINT_TAG,
    checkpoint_dir: Path | None = None,
    force_train: bool = False,
    save_checkpoint: bool = True,
    H: int = DEFAULT_H,
    W: int = DEFAULT_W,
    latent_channels: int = DEFAULT_LATENT_CHANNELS,
    latent_h: int = DEFAULT_LATENT_H,
    latent_w: int = DEFAULT_LATENT_W,
    channels: tuple[int, int, int] = DEFAULT_CHANNELS,
    epochs: int = DEFAULT_EPOCHS,
    batch_size: int = DEFAULT_BATCH_SIZE,
    lr: float = DEFAULT_LR,
    near_zero_threshold: float = DEFAULT_NEAR_ZERO_THRESHOLD,
    near_zero_weight: float = DEFAULT_NEAR_ZERO_WEIGHT,
):
    device = default_device() if device is None else device
    checkpoint_path, history_path = checkpoint_paths(checkpoint_tag=checkpoint_tag, base_dir=checkpoint_dir)

    model = build_autoencoder(
        H=H,
        W=W,
        latent_channels=latent_channels,
        latent_h=latent_h,
        latent_w=latent_w,
        channels=channels,
        device=device,
    )
    history = {"train": [], "val": []}

    if checkpoint_path.exists() and not force_train:
        model.load_state_dict(torch.load(checkpoint_path, map_location=device))
        if history_path.exists():
            with open(history_path, "r", encoding="utf-8") as f:
                history = json.load(f)
        print("loaded Autoencoder")
        return model, history, checkpoint_path

    print("trains Autoencoder")
    model, history, _ = SDF.SpatialSDFAutoencoder.train_model(
        model=model,
        sdf_train_np=np.asarray(train_sdf_np, dtype=np.float32),
        sdf_val_np=None if val_sdf_np is None else np.asarray(val_sdf_np, dtype=np.float32),
        epochs=epochs,
        batch_size=batch_size,
        lr=lr,
        device=device,
        grad_clip=1.0,
        verbose_every=10,
        near_zero_threshold=near_zero_threshold,
        near_zero_weight=near_zero_weight,
    )

    if save_checkpoint:
        torch.save(model.state_dict(), checkpoint_path)
        save_json(history, history_path)

    return model, history, checkpoint_path


def _load_default_training_data(data_source: str):
    if data_source == "b":
        import pipeline as base

        prepared = base.prepare_data_b()
        return (
            np.asarray(prepared["sdf_train_np"], dtype=np.float32),
            np.asarray(prepared["sdf_val_np"], dtype=np.float32),
        )

    import pipeline as base

    prepared = base.prepare_data_a()
    train_np = np.asarray(np.load(prepared["cache_target_train"], mmap_mode="r"), dtype=np.float32)
    val_np = np.asarray(np.load(prepared["cache_target_val"], mmap_mode="r"), dtype=np.float32)
    return train_np, val_np


def parse_args():
    parser = argparse.ArgumentParser(description="Shared SDF autoencoder trainer/loader.")
    parser.add_argument("--data-source", choices=["a", "b"], default="b")
    parser.add_argument("--device", default=None)
    parser.add_argument("--force-train", action="store_true")
    parser.add_argument("--checkpoint-tag", default=DEFAULT_CHECKPOINT_TAG)
    parser.add_argument("--epochs", type=int, default=DEFAULT_EPOCHS)
    parser.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE)
    parser.add_argument("--lr", type=float, default=DEFAULT_LR)
    return parser.parse_args()


def main():
    args = parse_args()
    train_np, val_np = _load_default_training_data(args.data_source)
    model, history, checkpoint_path = load_or_train_autoencoder(
        train_sdf_np=train_np,
        val_sdf_np=val_np,
        device=args.device,
        checkpoint_tag=args.checkpoint_tag,
        force_train=args.force_train,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
    )
    metrics = evaluate_autoencoder(model, val_np, device=default_device() if args.device is None else args.device)
    metrics_path = checkpoint_path.with_name(f"{checkpoint_path.stem}_val_metrics.json")
    save_json(
        {
            "checkpoint_path": str(checkpoint_path),
            "history_len": int(len(history.get("train", []))),
            "val_metrics": metrics,
        },
        metrics_path,
    )
    print(f"checkpoint: {checkpoint_path}")
    print(f"val recon_mse: {metrics['recon_mse']:.12f}")


if __name__ == "__main__":
    main()
