from __future__ import annotations

import json
import random
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset, Subset

from components import SDF
from components import sampler2D_a_new, unet2D_a_new
from metrics.model_a_new_metrics import evaluate_block_a_latent, test_evaluation_latent


class Tee:
    def __init__(self, *streams):
        self.streams = streams

    def write(self, data):
        for stream in self.streams:
            stream.write(data)
            stream.flush()

    def flush(self):
        for stream in self.streams:
            stream.flush()


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def ensure_dir(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    return path


def save_json(obj, path: Path) -> None:
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2)


def build_alpha_stats(c_train_np: np.ndarray):
    alpha_np = np.asarray(c_train_np[:, 3], dtype=np.float32)
    alpha_mean = float(np.mean(alpha_np))
    alpha_std = float(np.std(alpha_np))
    alpha_std = max(alpha_std, 1e-6)
    return {"mean": alpha_mean, "std": alpha_std}


def build_latent_stats(latent_np: np.ndarray, clip_k: float = 3.0):
    latent_np = np.asarray(latent_np, dtype=np.float32)
    std = np.std(latent_np, axis=0).astype(np.float32)
    std = np.maximum(std, 1e-6)
    return {
        "mean": latent_np.mean(axis=0).astype(np.float32),
        "std": std,
        "clip_k": float(clip_k),
    }


def normalize_alpha_tensor(alpha: torch.Tensor, alpha_stats: dict) -> torch.Tensor:
    return (alpha - alpha_stats["mean"]) / alpha_stats["std"]


def denormalize_alpha_tensor(alpha: torch.Tensor, alpha_stats: dict) -> torch.Tensor:
    return alpha * alpha_stats["std"] + alpha_stats["mean"]


def normalize_condition_tensor(c: torch.Tensor, alpha_stats: dict) -> torch.Tensor:
    c_norm = c.clone()
    c_norm[:, 3:4] = normalize_alpha_tensor(c_norm[:, 3:4], alpha_stats)
    return c_norm


DATA_DIR = None
OUTPUT_DIR = None
CHECKPOINT_DIR = None
CACHE_DIR = None

TRAIN_FRACTION = 100.0
SEED = 42
BATCH_SIZE = 32
EPOCHS = 160
LR = 3e-4
H = 64
W = 64
T = 120
CLAMP = 0.10
PAD_X_FRAC = 0.05
PAD_Y_FRAC = 0.10
FORWARD_PLOT_IDX = 222
FORCE_TRAIN = False
SAVE_TRAINING_PLOTS = False
SAVE_DIFFUSION_PLOTS = True
SAVE_AE_CHECKPOINT = True
SAVE_DIFFUSION_CHECKPOINT = True
MODEL_A_NEW_CHECKPOINT_TAG = "latent_sdfae_b24_t120_e160_v1"
A_NEW_START_X = 1e-4
A_NEW_END_X = 3e-3
A_NEW_START_ALPHA = 1e-5
A_NEW_END_ALPHA = 1.5e-3

SDF_AE_LATENT_IMG_DIM = 128
SDF_AE_BOTTLENECK_DIM = 24
SDF_AE_CHANNELS = (16, 32, 64)
SDF_AE_EPOCHS = 120
SDF_AE_BATCH_SIZE = 64
SDF_AE_LR = 1e-3
SDF_AE_CHECKPOINT_TAG = "64x64_latent128_b24_v3_basemse"
SDF_AE_NEAR_ZERO_THRESHOLD = 0.010
SDF_AE_NEAR_ZERO_WEIGHT = 0.0


def resolve_data_dir(repo_root: Path, data_dir_arg):
    if data_dir_arg is not None:
        return resolve_path_arg(data_dir_arg, repo_root)
    return (repo_root / "data" / "biased_data").resolve()


def resolve_path_arg(path_arg, base_dir: Path) -> Path:
    path = Path(path_arg).expanduser()
    if not path.is_absolute():
        path = base_dir / path
    return path.resolve()


class AirfoilPairConditionSDFDataset(Dataset):
    def __init__(
        self,
        init_airfoils_np: np.ndarray,
        target_airfoils_np: np.ndarray,
        conditions_np: np.ndarray,
        init_sdf_cache_path: Path,
        target_sdf_cache_path: Path,
    ):
        self.init_airfoils_np = np.asarray(init_airfoils_np, dtype=np.float32)
        self.target_airfoils_np = np.asarray(target_airfoils_np, dtype=np.float32)
        self.conditions_np = np.asarray(conditions_np, dtype=np.float32)
        self.init_sdf_cache_path = Path(init_sdf_cache_path)
        self.target_sdf_cache_path = Path(target_sdf_cache_path)
        self._init_sdf_np = None
        self._target_sdf_np = None

    def _ensure_sdf_open(self):
        if self._init_sdf_np is None:
            self._init_sdf_np = np.load(self.init_sdf_cache_path, mmap_mode="r")
        if self._target_sdf_np is None:
            self._target_sdf_np = np.load(self.target_sdf_cache_path, mmap_mode="r")

    def __len__(self):
        return int(self.conditions_np.shape[0])

    def __getitem__(self, idx: int):
        self._ensure_sdf_open()
        x_init = torch.from_numpy(self.init_airfoils_np[idx].copy())
        x_target = torch.from_numpy(self.target_airfoils_np[idx].copy())
        c = torch.from_numpy(self.conditions_np[idx].copy())
        init_sdf = torch.from_numpy(np.asarray(self._init_sdf_np[idx], dtype=np.float32))
        target_sdf = torch.from_numpy(np.asarray(self._target_sdf_np[idx], dtype=np.float32))
        return x_init, x_target, c, init_sdf, target_sdf


def train_or_load_sdf_autoencoder(
    sdf_model,
    train_sdf_np,
    val_sdf_np,
    checkpoint_path: Path,
    history_path: Path,
    device: str,
    save_checkpoint: bool = True,
):
    history = {"train": [], "val": []}

    if save_checkpoint and checkpoint_path.exists():
        sdf_model.load_state_dict(torch.load(checkpoint_path, map_location=device))
        sdf_model.eval()
        if history_path.exists():
            with open(history_path, "r", encoding="utf-8") as f:
                history = json.load(f)
        return sdf_model, history

    sdf_model, history, _ = SDF.SDFAutoencoder.train_model(
        model=sdf_model,
        sdf_train_np=train_sdf_np,
        sdf_val_np=val_sdf_np,
        epochs=SDF_AE_EPOCHS,
        batch_size=SDF_AE_BATCH_SIZE,
        lr=SDF_AE_LR,
        device=device,
        grad_clip=1.0,
        verbose_every=10,
        near_zero_threshold=SDF_AE_NEAR_ZERO_THRESHOLD,
        near_zero_weight=SDF_AE_NEAR_ZERO_WEIGHT,
    )
    if save_checkpoint:
        torch.save(sdf_model.state_dict(), checkpoint_path)
        save_json(history, history_path)
    return sdf_model, history


def encode_or_load_latents(
    sdf_model,
    sdf_cache_path: Path,
    latent_cache_path: Path,
    device: str,
    batch_size: int = 128,
):
    if latent_cache_path.exists():
        return np.load(latent_cache_path, mmap_mode="r")

    sdf_np = np.load(sdf_cache_path, mmap_mode="r")
    out = np.lib.format.open_memmap(
        latent_cache_path,
        mode="w+",
        dtype=np.float32,
        shape=(len(sdf_np), sdf_model.bottleneck_dim),
    )

    sdf_model.eval()
    with torch.no_grad():
        for start in range(0, len(sdf_np), batch_size):
            end = min(start + batch_size, len(sdf_np))
            sdf_batch = torch.from_numpy(np.asarray(sdf_np[start:end], dtype=np.float32)).to(device)
            latent_batch = sdf_model.encode_sdf(sdf_batch).detach().cpu().numpy().astype(np.float32)
            out[start:end] = latent_batch
            out.flush()

    return np.load(latent_cache_path, mmap_mode="r")


def evaluate_sdf_autoencoder(sdf_model, sdf_np, device: str, batch_size: int = 128):
    sdf_model.eval()
    mse_sum = 0.0
    mae_sum = 0.0
    n_items = 0
    valid_sum = 0.0

    with torch.no_grad():
        for start in range(0, len(sdf_np), batch_size):
            end = min(start + batch_size, len(sdf_np))
            batch = torch.from_numpy(np.asarray(sdf_np[start:end], dtype=np.float32)).to(device)
            latent = sdf_model.encode_sdf(batch)
            recon, _, _ = sdf_model.decode_z(latent)
            mse_sum += F.mse_loss(recon, batch, reduction="sum").item()
            mae_sum += F.l1_loss(recon, batch, reduction="sum").item()
            valid_rate, valid_mask = SDF.sdf_validity_rate(recon)
            valid_sum += float(valid_mask.float().sum().item())
            n_items += int(batch.shape[0])

    num_values = n_items * int(np.prod(sdf_np.shape[1:]))
    return {
        "recon_mse": float(mse_sum / num_values),
        "recon_mae": float(mae_sum / num_values),
        "recon_valid_sdf_rate": float(valid_sum / n_items),
        "n_test": int(n_items),
    }


def train_or_load_model_latent(
    unet,
    sampler,
    sdf_model,
    train_loader,
    val_loader,
    checkpoint_path: Path,
    history_path: Path,
    device: str,
    T: int,
    num_epochs: int,
    lr: float,
    alpha_stats: dict,
    save_checkpoint: bool = True,
):
    history = {
        "train_total": [],
        "train_latent": [],
        "train_alpha": [],
        "val_total": [],
        "val_latent": [],
        "val_alpha": [],
    }

    if save_checkpoint and checkpoint_path.exists():
        unet.load_state_dict(torch.load(checkpoint_path, map_location=device))
        unet.eval()
        if history_path.exists():
            with open(history_path, "r", encoding="utf-8") as f:
                history = json.load(f)
        return history

    opt = torch.optim.Adam(unet.parameters(), lr=lr)

    for epoch in range(1, num_epochs + 1):
        if epoch == 1:
            print(epoch, end="")
        else:
            print(f",{epoch}", end="")
        sys.stdout.flush()
        unet.train()

        train_total = 0.0
        train_x = 0.0
        train_alpha = 0.0
        n_train = 0

        for _, _, c_batch, init_sdf_batch, target_sdf_batch in train_loader:
            c_batch = c_batch.to(device).float()
            init_sdf_batch = init_sdf_batch.to(device).float()
            target_sdf_batch = target_sdf_batch.to(device).float()
            c_batch_norm = normalize_condition_tensor(c_batch, alpha_stats)

            with torch.no_grad():
                x0_cond = sdf_model.encode_sdf(init_sdf_batch)
                x_0 = sdf_model.encode_sdf(target_sdf_batch)
            alpha_0 = c_batch_norm[:, 3:4]

            bs = c_batch.shape[0]
            t = torch.randint(0, T, (bs,), device=device).long()

            x_noisy, x_noise = sampler.schedule_x.forward_diffusion_sample(x_0, t)
            alpha_noisy, alpha_noise = sampler.schedule_alpha.forward_diffusion_sample(alpha_0, t)
            alpha_noisy = alpha_noisy.view(bs, 1)
            alpha_noise = alpha_noise.view(bs, 1)

            x_noise_pred, alpha_noise_pred = unet(x_noisy, alpha_noisy, c_batch_norm, x0_cond, t)
            total_loss, loss_x, loss_alpha = sampler.loss(
                x_noise=x_noise,
                x_noise_pred=x_noise_pred,
                alpha_noise=alpha_noise,
                alpha_noise_pred=alpha_noise_pred,
                return_components=True,
            )

            opt.zero_grad()
            total_loss.backward()
            torch.nn.utils.clip_grad_norm_(unet.parameters(), 1.0)
            opt.step()

            train_total += total_loss.item() * bs
            train_x += loss_x.item() * bs
            train_alpha += loss_alpha.item() * bs
            n_train += bs

        history["train_total"].append(train_total / n_train)
        history["train_latent"].append(train_x / n_train)
        history["train_alpha"].append(train_alpha / n_train)

        unet.eval()
        val_total = 0.0
        val_x = 0.0
        val_alpha = 0.0
        n_val = 0

        with torch.no_grad():
            for _, _, c_batch, init_sdf_batch, target_sdf_batch in val_loader:
                c_batch = c_batch.to(device).float()
                init_sdf_batch = init_sdf_batch.to(device).float()
                target_sdf_batch = target_sdf_batch.to(device).float()
                c_batch_norm = normalize_condition_tensor(c_batch, alpha_stats)

                x0_cond = sdf_model.encode_sdf(init_sdf_batch)
                x_0 = sdf_model.encode_sdf(target_sdf_batch)
                alpha_0 = c_batch_norm[:, 3:4]

                bs = c_batch.shape[0]
                t = torch.randint(0, T, (bs,), device=device).long()

                x_noisy, x_noise = sampler.schedule_x.forward_diffusion_sample(x_0, t)
                alpha_noisy, alpha_noise = sampler.schedule_alpha.forward_diffusion_sample(alpha_0, t)
                alpha_noisy = alpha_noisy.view(bs, 1)
                alpha_noise = alpha_noise.view(bs, 1)

                x_noise_pred, alpha_noise_pred = unet(x_noisy, alpha_noisy, c_batch_norm, x0_cond, t)
                total_loss, loss_x, loss_alpha = sampler.loss(
                    x_noise=x_noise,
                    x_noise_pred=x_noise_pred,
                    alpha_noise=alpha_noise,
                    alpha_noise_pred=alpha_noise_pred,
                    return_components=True,
                )

                val_total += total_loss.item() * bs
                val_x += loss_x.item() * bs
                val_alpha += loss_alpha.item() * bs
                n_val += bs

        history["val_total"].append(val_total / n_val)
        history["val_latent"].append(val_x / n_val)
        history["val_alpha"].append(val_alpha / n_val)

    print()

    if save_checkpoint:
        torch.save(unet.state_dict(), checkpoint_path)
        save_json(history, history_path)
    return history


def main(prepared):
    from plotting.plotting import (
        plot_forward_diffusion_a_new,
        plot_reverse_diffusion_a_new,
        plot_sdf_autoencoder_reconstructions,
        plot_training_curves,
        plot_true_vs_generated_airfoils_a_new,
    )

    script_path = Path(__file__).resolve()
    module_root = script_path.parent.parent.resolve()
    repo_root = module_root.parent.resolve()
    data_dir = resolve_data_dir(repo_root, DATA_DIR)
    output_dir = ensure_dir(resolve_path_arg(OUTPUT_DIR, repo_root) if OUTPUT_DIR else repo_root / "outputs" / "model_a_new")
    checkpoint_dir = ensure_dir(resolve_path_arg(CHECKPOINT_DIR, repo_root) if CHECKPOINT_DIR else repo_root / "checkpoints" / "model_a_new")
    cache_dir = ensure_dir(resolve_path_arg(CACHE_DIR, repo_root) if CACHE_DIR else repo_root / "cache" / "model_a_new")
    plot_dir = ensure_dir(output_dir / "plots")
    metrics_dir = ensure_dir(output_dir / "metrics")
    latent_cache_dir = ensure_dir(cache_dir / "latents")
    log_path = output_dir / "run.log"
    log_file = open(log_path, "w", encoding="utf-8")
    old_stdout = sys.stdout
    old_stderr = sys.stderr
    sys.stdout = Tee(sys.__stdout__, log_file)
    sys.stderr = Tee(sys.__stderr__, log_file)

    try:
        set_seed(SEED)
        device = "cuda" if torch.cuda.is_available() else "cpu"
        sdf_to_airfoil_points_xy = SDF.sdf_to_airfoil_points_xy

        init_airfoils_train_np = prepared["init_airfoils_train_np"]
        target_airfoils_train_np = prepared["target_airfoils_train_np"]
        init_airfoils_val_np = prepared["init_airfoils_val_np"]
        target_airfoils_val_np = prepared["target_airfoils_val_np"]
        init_airfoils_test_np = prepared["init_airfoils_test_np"]
        target_airfoils_test_np = prepared["target_airfoils_test_np"]
        c_train_np = prepared["c_train_np"]
        c_val_np = prepared["c_val_np"]
        c_test_np = prepared["c_test_np"]
        alpha_stats = build_alpha_stats(c_train_np)
        spec = prepared["spec"]
        spec_dict = prepared["spec_dict"]
        cache_init_train = prepared["cache_init_train"]
        cache_target_train = prepared["cache_target_train"]
        cache_init_val = prepared["cache_init_val"]
        cache_target_val = prepared["cache_target_val"]
        cache_init_test = prepared["cache_init_test"]
        cache_target_test = prepared["cache_target_test"]
        pair_counts = prepared.get("pair_counts", {})

        save_json(spec_dict, metrics_dir / "sdf_spec_a_new.json")
        save_json(alpha_stats, metrics_dir / "alpha_stats_a_new.json")

        train_dataset = AirfoilPairConditionSDFDataset(
            init_airfoils_train_np,
            target_airfoils_train_np,
            c_train_np,
            cache_init_train,
            cache_target_train,
        )
        val_dataset = AirfoilPairConditionSDFDataset(
            init_airfoils_val_np,
            target_airfoils_val_np,
            c_val_np,
            cache_init_val,
            cache_target_val,
        )
        test_dataset = AirfoilPairConditionSDFDataset(
            init_airfoils_test_np,
            target_airfoils_test_np,
            c_test_np,
            cache_init_test,
            cache_target_test,
        )

        n_train_total = len(train_dataset)
        n_train_fraction = int(round(n_train_total * TRAIN_FRACTION / 100.0))
        n_train_fraction = max(1, min(n_train_total, n_train_fraction))
        train_idx = np.random.RandomState(SEED).permutation(n_train_total)[:n_train_fraction].tolist()
        train_subset = Subset(train_dataset, train_idx)
        train_loader = DataLoader(train_subset, batch_size=BATCH_SIZE, shuffle=True, drop_last=len(train_subset) >= BATCH_SIZE)
        val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False, drop_last=False)
        test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False, drop_last=False)

        sdf_model = SDF.SDFAutoencoder(
            H=H,
            W=W,
            latent_img_dim=SDF_AE_LATENT_IMG_DIM,
            bottleneck_dim=SDF_AE_BOTTLENECK_DIM,
            channels=SDF_AE_CHANNELS,
            compress_latent=True,
        ).to(device)
        ae_checkpoint_path = checkpoint_dir / f"sdf_ae_{SDF_AE_CHECKPOINT_TAG}.pt"
        ae_history_path = checkpoint_dir / f"sdf_ae_history_{SDF_AE_CHECKPOINT_TAG}.json"

        target_sdf_train_np = np.load(cache_target_train, mmap_mode="r")
        target_sdf_val_np = np.load(cache_target_val, mmap_mode="r")
        target_sdf_test_np = np.load(cache_target_test, mmap_mode="r")

        sdf_model, ae_history = train_or_load_sdf_autoencoder(
            sdf_model=sdf_model,
            train_sdf_np=target_sdf_train_np,
            val_sdf_np=target_sdf_val_np,
            checkpoint_path=ae_checkpoint_path,
            history_path=ae_history_path,
            device=device,
            save_checkpoint=SAVE_AE_CHECKPOINT,
        )
        save_json(ae_history, metrics_dir / "sdf_ae_history_a_new.json")

        ae_test_metrics = evaluate_sdf_autoencoder(sdf_model, target_sdf_test_np, device=device)
        save_json(ae_test_metrics, metrics_dir / "sdf_ae_test_metrics_a_new.json")

        latent_cache_init_train = latent_cache_dir / f"init_train_latent_b{SDF_AE_BOTTLENECK_DIM}.npy"
        latent_cache_target_train = latent_cache_dir / f"target_train_latent_b{SDF_AE_BOTTLENECK_DIM}.npy"
        latent_cache_init_val = latent_cache_dir / f"init_val_latent_b{SDF_AE_BOTTLENECK_DIM}.npy"
        latent_cache_target_val = latent_cache_dir / f"target_val_latent_b{SDF_AE_BOTTLENECK_DIM}.npy"
        latent_cache_init_test = latent_cache_dir / f"init_test_latent_b{SDF_AE_BOTTLENECK_DIM}.npy"
        latent_cache_target_test = latent_cache_dir / f"target_test_latent_b{SDF_AE_BOTTLENECK_DIM}.npy"

        encode_or_load_latents(sdf_model, cache_init_train, latent_cache_init_train, device=device)
        target_latent_train_np = encode_or_load_latents(sdf_model, cache_target_train, latent_cache_target_train, device=device)
        encode_or_load_latents(sdf_model, cache_init_val, latent_cache_init_val, device=device)
        encode_or_load_latents(sdf_model, cache_target_val, latent_cache_target_val, device=device)
        encode_or_load_latents(sdf_model, cache_init_test, latent_cache_init_test, device=device)
        encode_or_load_latents(sdf_model, cache_target_test, latent_cache_target_test, device=device)

        latent_stats_np = build_latent_stats(target_latent_train_np)
        latent_stats = {
            "mean": torch.from_numpy(latent_stats_np["mean"]).to(device),
            "std": torch.from_numpy(latent_stats_np["std"]).to(device),
            "clip_k": latent_stats_np["clip_k"],
        }

        unet = unet2D_a_new.SimpleLatentUNetAoAInit_a_new(
            latent_dim=SDF_AE_BOTTLENECK_DIM,
            c_dim=4,
            hid_dim=64,
            time_dim=64,
            cond_dim=32,
        ).to(device)

        sampler = sampler2D_a_new.SimpleSampler_AoA_a_new(
            T=T,
            start_x=A_NEW_START_X,
            end_x=A_NEW_END_X,
            start_alpha=A_NEW_START_ALPHA,
            end_alpha=A_NEW_END_ALPHA,
            device=device,
        )
        sampler.latent_stats = latent_stats

        checkpoint_path = checkpoint_dir / f"model_a_new_unet_{MODEL_A_NEW_CHECKPOINT_TAG}.pt"
        history_path = checkpoint_dir / f"model_a_new_unet_history_{MODEL_A_NEW_CHECKPOINT_TAG}.json"

        if FORCE_TRAIN and checkpoint_path.exists():
            checkpoint_path.unlink()
            if history_path.exists():
                history_path.unlink()

        history = train_or_load_model_latent(
            unet=unet,
            sampler=sampler,
            sdf_model=sdf_model,
            train_loader=train_loader,
            val_loader=val_loader,
            checkpoint_path=checkpoint_path,
            history_path=history_path,
            device=device,
            T=T,
            num_epochs=EPOCHS,
            lr=LR,
            alpha_stats=alpha_stats,
            save_checkpoint=SAVE_DIFFUSION_CHECKPOINT,
        )
        pd.DataFrame(history).to_csv(metrics_dir / "training_history_a_new.csv", index=False)
        save_json(history, metrics_dir / "training_history_a_new.json")

        test_metrics = test_evaluation_latent(unet, sampler, sdf_model, test_loader, device, T, alpha_stats)
        save_json(test_metrics, metrics_dir / "test_noise_metrics_a_new.json")

        if SAVE_TRAINING_PLOTS:
            history_for_plot = {
                "train_total": history["train_total"],
                "val_total": history["val_total"],
            }
            plot_training_curves(history_for_plot, test_metrics["test_total_loss"], plot_dir, filename="train_val_test_log_a_new.png")

        block_a_metrics, airfoil_stats_df = evaluate_block_a_latent(
            unet=unet,
            sampler=sampler,
            sdf_model=sdf_model,
            test_loader=test_loader,
            device=device,
            spec=spec,
            sdf_to_airfoil_points_xy=sdf_to_airfoil_points_xy,
            alpha_stats=alpha_stats,
        )
        save_json(block_a_metrics, metrics_dir / "block_a_reconstruction_shape_metrics_a_new.json")
        save_json(block_a_metrics, metrics_dir / "generation_metrics_a_new.json")
        airfoil_stats_df.to_csv(metrics_dir / "block_a_airfoil_statistics_per_sample_a_new.csv", index=False)

        if SAVE_DIFFUSION_PLOTS:
            init_sdf_val_for_plot = np.load(cache_init_val, mmap_mode="r")
            target_sdf_val_for_plot = np.load(cache_target_val, mmap_mode="r")
            init_sdf_test_for_plot = np.load(cache_init_test, mmap_mode="r")
            target_sdf_test_for_plot = np.load(cache_target_test, mmap_mode="r")

            plot_sdf_autoencoder_reconstructions(
                sdf_batch=target_sdf_test_for_plot,
                sdf_model=sdf_model,
                spec=spec,
                sdf_to_airfoil_points_xy=sdf_to_airfoil_points_xy,
                plot_dir=plot_dir,
                device=device,
                filename="sdf_ae_reconstructions_a_new.png",
                seed=SEED,
            )
            plot_forward_diffusion_a_new(
                target_sdf_val=target_sdf_val_for_plot,
                sdf_model=sdf_model,
                sampler=sampler,
                spec=spec,
                sdf_to_airfoil_points_xy=sdf_to_airfoil_points_xy,
                plot_dir=plot_dir,
                device=device,
                filename="forward_diffusion_latent_a_new.png",
                idx=FORWARD_PLOT_IDX,
            )
            plot_true_vs_generated_airfoils_a_new(
                init_sdf_test=init_sdf_test_for_plot,
                target_sdf_test=target_sdf_test_for_plot,
                c_test=c_test_np,
                sdf_model=sdf_model,
                sampler=sampler,
                unet=unet,
                spec=spec,
                sdf_to_airfoil_points_xy=sdf_to_airfoil_points_xy,
                plot_dir=plot_dir,
                device=device,
                filename="true_vs_generated_airfoils_a_new.png",
                alpha_mean=alpha_stats["mean"],
                alpha_std=alpha_stats["std"],
                seed=SEED,
            )
            plot_reverse_diffusion_a_new(
                init_sdf_val=init_sdf_val_for_plot,
                target_sdf_val=target_sdf_val_for_plot,
                c_val=c_val_np,
                sdf_model=sdf_model,
                sampler=sampler,
                unet=unet,
                spec=spec,
                sdf_to_airfoil_points_xy=sdf_to_airfoil_points_xy,
                plot_dir=plot_dir,
                device=device,
                filename="reverse_diffusion_latent_a_new.png",
                alpha_mean=alpha_stats["mean"],
                alpha_std=alpha_stats["std"],
                idx=FORWARD_PLOT_IDX,
            )

        save_json(
            {
                "data_dir": str(data_dir),
                "train_fraction": TRAIN_FRACTION,
                "n_train_fraction": n_train_fraction,
                "checkpoint_path": str(checkpoint_path),
                "ae_checkpoint_path": str(ae_checkpoint_path),
                "cache_init_train": str(cache_init_train),
                "cache_target_train": str(cache_target_train),
                "cache_init_val": str(cache_init_val),
                "cache_target_val": str(cache_target_val),
                "cache_init_test": str(cache_init_test),
                "cache_target_test": str(cache_target_test),
                "pair_counts": pair_counts,
                "seed": SEED,
                "alpha_mean": alpha_stats["mean"],
                "alpha_std": alpha_stats["std"],
                "latent_clip_k": latent_stats_np["clip_k"],
                "latent_mean_abs": float(np.mean(np.abs(latent_stats_np["mean"]))),
                "latent_std_mean": float(np.mean(latent_stats_np["std"])),
                "checkpoint_tag": MODEL_A_NEW_CHECKPOINT_TAG,
                "latent_dim": SDF_AE_BOTTLENECK_DIM,
                "latent_img_dim": SDF_AE_LATENT_IMG_DIM,
                "start_x": A_NEW_START_X,
                "end_x": A_NEW_END_X,
                "start_alpha": A_NEW_START_ALPHA,
                "end_alpha": A_NEW_END_ALPHA,
            },
            output_dir / "run_metadata.json",
        )
    finally:
        sys.stdout = old_stdout
        sys.stderr = old_stderr
        log_file.close()


if __name__ == "__main__":
    main()
