from __future__ import annotations

import json
import platform
import random
import socket
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset, Subset

if __package__:
    from .components import SDF, sampler2D_a, unet2D_a
    from .metrics import evaluate_block_a_latent_new, test_evaluation_latent_new
    from .plotting.plotting_a import (
        plot_forward_diffusion_a_new,
        plot_latent_chain_a_new,
        plot_reverse_diffusion_a_new,
        plot_sdf_autoencoder_reconstructions,
        plot_sdf_test_samples,
        plot_training_curves,
        plot_true_vs_generated_airfoils_a_new,
    )
else:
    _THIS_DIR = Path(__file__).resolve().parent
    if str(_THIS_DIR) not in sys.path:
        sys.path.insert(0, str(_THIS_DIR))
    from components import SDF, sampler2D_a, unet2D_a
    from metrics import evaluate_block_a_latent_new, test_evaluation_latent_new
    from plotting.plotting_a import (
        plot_forward_diffusion_a_new,
        plot_latent_chain_a_new,
        plot_reverse_diffusion_a_new,
        plot_sdf_autoencoder_reconstructions,
        plot_sdf_test_samples,
        plot_training_curves,
        plot_true_vs_generated_airfoils_a_new,
    )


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
    if hasattr(torch.backends, "cudnn"):
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    try:
        torch.use_deterministic_algorithms(True, warn_only=True)
    except Exception:
        pass


def ensure_dir(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    return path


def save_json(obj, path: Path) -> None:
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2)


def load_json(path: Path) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def save_torch_payload(obj, path: Path) -> None:
    torch.save(obj, path)


def collect_rng_state(device: str) -> dict:
    state = {
        "python_random_state": random.getstate(),
        "numpy_random_state": np.random.get_state(),
        "torch_rng_state": torch.get_rng_state(),
    }
    if device == "cuda" and torch.cuda.is_available():
        state["torch_cuda_rng_state_all"] = torch.cuda.get_rng_state_all()
    return state


def build_repro_metadata(device: str) -> dict:
    meta = {
        "torch_version": torch.__version__,
        "numpy_version": np.__version__,
        "pandas_version": pd.__version__,
        "device": device,
        "seed": SEED,
        "python_version": sys.version,
        "python_executable": sys.executable,
        "torch_module_path": str(Path(torch.__file__).resolve()),
        "platform": platform.platform(),
        "hostname": socket.gethostname(),
    }
    if device == "cuda" and torch.cuda.is_available():
        meta["cuda_device_name"] = torch.cuda.get_device_name(0)
        meta["cuda_version"] = torch.version.cuda
    return meta


DATA_DIR = None
OUTPUT_DIR = None
CHECKPOINT_DIR = None
CACHE_DIR = None
DEVICE = "auto"

TRAIN_FRACTION = 100.0
SEED = 42
BATCH_SIZE = 32
EPOCHS = 200
LR = 5e-4
H = 64
W = 64
T = 150
CLAMP = 0.10
PAD_X_FRAC = 0.05
PAD_Y_FRAC = 0.10
FORWARD_PLOT_IDX = 222
FORCE_TRAIN = True
SAVE_TRAINING_PLOTS = False
SAVE_DIFFUSION_PLOTS = True
SAVE_AE_CHECKPOINT = True
SAVE_DIFFUSION_CHECKPOINT = True

CONDITIONING_MODE = "no_alpha_anywhere"
ALPHA_LOSS_WEIGHT = 0.5
ALPHA_LOSS_TYPE = "mse"
ALPHA_PENALTY_WEIGHT = 1e-5
RUN_TAG = "no_alpha_anywhere_mse_aw0p5_ap1e-05_T150_endx0p0075_lr0p0005_ep200_r0_vae_beta1e-05_norm"
MODEL_A_NEW_CHECKPOINT_TAG = RUN_TAG
A_NEW_START_X = 1e-4
A_NEW_END_X = 7.5e-3
A_NEW_START_ALPHA = 1e-5
A_NEW_END_ALPHA = 1.5e-3

SDF_AE_LATENT_H = 16
SDF_AE_LATENT_W = 16
SDF_AE_LATENT_CHANNELS = 4
SDF_AE_CHANNELS = (16, 32, 64)
SDF_AE_EPOCHS = 120
SDF_AE_BATCH_SIZE = 64
SDF_AE_LR = 1e-3
SDF_AE_GRAD_CLIP = 1.0
USE_VARIATIONAL_AE = True
SDF_VAE_BETA = 1e-5
SDF_AE_CHECKPOINT_TAG = "64x64_spatial16x16x4_v1_vae_beta1e-05_norm"
SDF_AE_NEAR_ZERO_THRESHOLD = 0.010
SDF_AE_NEAR_ZERO_WEIGHT = 0.0

SOURCE_SWEEP_NAME = None
USE_SOURCE_SHARED_AE = False
USE_SOURCE_DDM_CHECKPOINT = False


def resolve_data_dir(repo_root: Path, data_dir_arg):
    if data_dir_arg is not None:
        return resolve_path_arg(data_dir_arg, repo_root)
    return (repo_root / "data" / "biased_data").resolve()


def resolve_path_arg(path_arg, base_dir: Path) -> Path:
    path = Path(path_arg).expanduser()
    if not path.is_absolute():
        path = base_dir / path
    return path.resolve()


def resolve_source_shared_ae_path(repo_root: Path) -> Path | None:
    if SOURCE_SWEEP_NAME is None:
        return None
    candidate_roots = [Path("/cluster/home/pdeboer/thesis"), repo_root]
    for root in candidate_roots:
        candidate = (
            root
            / "outputs"
            / "model_a"
            / "ddm_sweeps"
            / SOURCE_SWEEP_NAME
            / "shared_ae"
            / f"sdf_ae_{SDF_AE_CHECKPOINT_TAG}.pt"
        )
        if candidate.exists():
            return candidate
    return None


def resolve_source_ddm_checkpoint_path(repo_root: Path) -> Path | None:
    if SOURCE_SWEEP_NAME is None:
        return None
    candidate_roots = [Path("/cluster/home/pdeboer/thesis"), repo_root]
    for root in candidate_roots:
        candidate = (
            root
            / "outputs"
            / "model_a"
            / "ddm_sweeps"
            / SOURCE_SWEEP_NAME
            / RUN_TAG
            / "checkpoints"
            / f"model_a_unet_{RUN_TAG}.pt"
        )
        if candidate.exists():
            return candidate
    return None


def resolve_source_ddm_history_path(repo_root: Path) -> Path | None:
    if SOURCE_SWEEP_NAME is None:
        return None
    candidate_roots = [Path("/cluster/home/pdeboer/thesis"), repo_root]
    for root in candidate_roots:
        candidate = (
            root
            / "outputs"
            / "model_a"
            / "ddm_sweeps"
            / SOURCE_SWEEP_NAME
            / RUN_TAG
            / "checkpoints"
            / f"model_a_unet_history_{RUN_TAG}.json"
        )
        if candidate.exists():
            return candidate
    return None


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


class ConditioningModeWrapper(nn.Module):
    def __init__(self, base_unet: nn.Module, conditioning_mode: str):
        super().__init__()
        self.base_unet = base_unet
        self.conditioning_mode = conditioning_mode

    def _transform(self, alpha, c):
        alpha_in = alpha
        c_in = c

        if self.conditioning_mode in {"zero_alpha_in_c", "no_alpha_anywhere"} and c.shape[1] >= 4:
            c_in = c.clone()
            c_in[:, 3] = 0.0

        if self.conditioning_mode in {"no_alpha_input", "no_alpha_anywhere"}:
            alpha_in = torch.zeros_like(alpha)

        return alpha_in, c_in

    def forward(self, x, alpha, c, x0, t):
        alpha_in, c_in = self._transform(alpha, c)
        return self.base_unet(x, alpha_in, c_in, x0, t)


def train_or_load_sdf_autoencoder(
    sdf_model,
    train_sdf_np,
    val_sdf_np,
    checkpoint_path: Path,
    history_path: Path,
    device: str,
    save_checkpoint: bool = True,
):
    print(
        "[VAE-AE] setup "
        f"class={sdf_model.__class__.__name__} "
        f"checkpoint={checkpoint_path} "
        f"history={history_path} "
        f"use_source_shared_ae={USE_SOURCE_SHARED_AE} "
        f"save_checkpoint={save_checkpoint}",
        flush=True,
    )
    source_checkpoint = resolve_source_shared_ae_path(Path(__file__).resolve().parents[3]) if USE_SOURCE_SHARED_AE else None
    if source_checkpoint is not None:
        print(f"Loading shared AE from sweep: {source_checkpoint}")
        state_dict = torch.load(source_checkpoint, map_location=device)
        sdf_model.load_state_dict(state_dict)
        history = load_json(history_path) if history_path.exists() else {"train": [], "val": []}
        if save_checkpoint and not checkpoint_path.exists():
            torch.save(sdf_model.state_dict(), checkpoint_path)
            save_json(history, history_path)
        return sdf_model, history

    if checkpoint_path.exists():
        print(f"[VAE-AE] Loading local AE/VAE checkpoint: {checkpoint_path}", flush=True)
        state_dict = torch.load(checkpoint_path, map_location=device)
        sdf_model.load_state_dict(state_dict)
        history = load_json(history_path) if history_path.exists() else {"train": [], "val": []}
        debug_latent_normalization(sdf_model, train_sdf_np, device=device, batch_size=SDF_AE_BATCH_SIZE, label="loaded-train")
        debug_latent_normalization(sdf_model, val_sdf_np, device=device, batch_size=SDF_AE_BATCH_SIZE, label="loaded-val")
        return sdf_model, history

    print(
        "[VAE-AE] Training new AE/VAE "
        f"epochs={SDF_AE_EPOCHS} batch_size={SDF_AE_BATCH_SIZE} lr={SDF_AE_LR} "
        f"beta={SDF_VAE_BETA if USE_VARIATIONAL_AE else 'n/a'} "
        f"train_shape={tuple(train_sdf_np.shape)} val_shape={tuple(val_sdf_np.shape)}",
        flush=True,
    )
    history = {"train": [], "val": []}
    sdf_model, history, _ = sdf_model.__class__.train_model(
        model=sdf_model,
        sdf_train_np=train_sdf_np,
        sdf_val_np=val_sdf_np,
        epochs=SDF_AE_EPOCHS,
        batch_size=SDF_AE_BATCH_SIZE,
        lr=SDF_AE_LR,
        device=device,
        grad_clip=SDF_AE_GRAD_CLIP,
        verbose_every=10,
        near_zero_threshold=SDF_AE_NEAR_ZERO_THRESHOLD,
        near_zero_weight=SDF_AE_NEAR_ZERO_WEIGHT,
    )
    debug_latent_normalization(sdf_model, train_sdf_np, device=device, batch_size=SDF_AE_BATCH_SIZE, label="pre-norm-train")
    debug_latent_normalization(sdf_model, val_sdf_np, device=device, batch_size=SDF_AE_BATCH_SIZE, label="pre-norm-val")
    fit_latent_normalization_if_available(sdf_model, train_sdf_np, device=device, batch_size=SDF_AE_BATCH_SIZE)
    debug_latent_normalization(sdf_model, train_sdf_np, device=device, batch_size=SDF_AE_BATCH_SIZE, label="post-norm-train")
    debug_latent_normalization(sdf_model, val_sdf_np, device=device, batch_size=SDF_AE_BATCH_SIZE, label="post-norm-val")
    if save_checkpoint:
        print(f"[VAE-AE] Saving AE/VAE checkpoint: {checkpoint_path}", flush=True)
        torch.save(sdf_model.state_dict(), checkpoint_path)
        save_json(history, history_path)
    return sdf_model, history


def debug_latent_normalization(sdf_model, sdf_np, device: str, batch_size: int = 128, label: str = "latent"):
    if not hasattr(sdf_model, "encode_sdf_distribution"):
        return None

    sdf_model.eval()
    raw_sum = raw_sum2 = norm_sum = norm_sum2 = None
    raw_min = raw_max = norm_min = norm_max = None
    count = 0

    with torch.no_grad():
        for start in range(0, len(sdf_np), batch_size):
            end = min(start + batch_size, len(sdf_np))
            batch = torch.from_numpy(np.asarray(sdf_np[start:end], dtype=np.float32)).to(device)
            raw, _ = sdf_model.encode_sdf_distribution(batch)
            norm = sdf_model.encode_sdf(batch)
            raw_sum = raw.sum() if raw_sum is None else raw_sum + raw.sum()
            raw_sum2 = (raw ** 2).sum() if raw_sum2 is None else raw_sum2 + (raw ** 2).sum()
            norm_sum = norm.sum() if norm_sum is None else norm_sum + norm.sum()
            norm_sum2 = (norm ** 2).sum() if norm_sum2 is None else norm_sum2 + (norm ** 2).sum()
            raw_min = raw.min() if raw_min is None else torch.minimum(raw_min, raw.min())
            raw_max = raw.max() if raw_max is None else torch.maximum(raw_max, raw.max())
            norm_min = norm.min() if norm_min is None else torch.minimum(norm_min, norm.min())
            norm_max = norm.max() if norm_max is None else torch.maximum(norm_max, norm.max())
            count += int(raw.numel())

    raw_mean = raw_sum / max(1, count)
    raw_std = torch.sqrt((raw_sum2 / max(1, count) - raw_mean ** 2).clamp_min(0.0))
    norm_mean = norm_sum / max(1, count)
    norm_std = torch.sqrt((norm_sum2 / max(1, count) - norm_mean ** 2).clamp_min(0.0))
    print(
        f"[VAE-AE] {label} raw_mu mean={float(raw_mean):.6e} std={float(raw_std):.6e} "
        f"min={float(raw_min):.6e} max={float(raw_max):.6e} | "
        f"encoded mean={float(norm_mean):.6e} std={float(norm_std):.6e} "
        f"min={float(norm_min):.6e} max={float(norm_max):.6e}",
        flush=True,
    )
    return {
        "raw_mean": float(raw_mean),
        "raw_std": float(raw_std),
        "norm_mean": float(norm_mean),
        "norm_std": float(norm_std),
    }


def fit_latent_normalization_if_available(sdf_model, sdf_np, device: str, batch_size: int = 128):
    if not hasattr(sdf_model, "encode_sdf_distribution") or not hasattr(sdf_model, "set_latent_normalization"):
        return None

    sdf_model.eval()
    sum_z = None
    sum_z2 = None
    count = 0

    with torch.no_grad():
        for start in range(0, len(sdf_np), batch_size):
            end = min(start + batch_size, len(sdf_np))
            batch = torch.from_numpy(np.asarray(sdf_np[start:end], dtype=np.float32)).to(device)
            mu, _ = sdf_model.encode_sdf_distribution(batch)
            reduce_dims = (0, 2, 3)
            batch_sum = mu.sum(dim=reduce_dims, keepdim=True)
            batch_sum2 = (mu ** 2).sum(dim=reduce_dims, keepdim=True)
            batch_count = int(mu.shape[0] * mu.shape[2] * mu.shape[3])
            sum_z = batch_sum if sum_z is None else sum_z + batch_sum
            sum_z2 = batch_sum2 if sum_z2 is None else sum_z2 + batch_sum2
            count += batch_count

    mean = sum_z / max(1, count)
    var = (sum_z2 / max(1, count)) - mean ** 2
    std = torch.sqrt(var.clamp_min(1e-12))
    sdf_model.set_latent_normalization(mean, std)
    stats = {
        "latent_norm_mean": [float(v) for v in mean.view(-1).detach().cpu().tolist()],
        "latent_norm_std": [float(v) for v in std.view(-1).detach().cpu().tolist()],
    }
    print(
        "Fitted VAE latent normalization: "
        f"mean={stats['latent_norm_mean']} std={stats['latent_norm_std']}",
        flush=True,
    )
    return stats


def evaluate_sdf_autoencoder(sdf_model, sdf_np, device: str, batch_size: int = 128):
    sdf_model.eval()
    mse_sum = 0.0
    mae_sum = 0.0
    n_items = 0
    valid_sum = 0.0
    latent_mean_sum = 0.0
    latent_std_sum = 0.0
    latent_batches = 0

    with torch.no_grad():
        for start in range(0, len(sdf_np), batch_size):
            end = min(start + batch_size, len(sdf_np))
            batch = torch.from_numpy(np.asarray(sdf_np[start:end], dtype=np.float32)).to(device)
            latent = sdf_model.encode_sdf(batch)
            recon, _, _ = sdf_model.decode_z(latent)
            mse_sum += F.mse_loss(recon, batch, reduction="sum").item()
            mae_sum += F.l1_loss(recon, batch, reduction="sum").item()
            _, valid_mask = SDF.sdf_validity_rate(recon)
            valid_sum += float(valid_mask.float().sum().item())
            latent_mean_sum += float(latent.mean().detach().cpu().item())
            latent_std_sum += float(latent.std(unbiased=False).detach().cpu().item())
            latent_batches += 1
            n_items += int(batch.shape[0])

    num_values = n_items * int(np.prod(sdf_np.shape[1:]))
    return {
        "recon_mse": float(mse_sum / num_values),
        "recon_mae": float(mae_sum / num_values),
        "recon_valid_sdf_rate": float(valid_sum / n_items),
        "latent_mean": float(latent_mean_sum / max(1, latent_batches)),
        "latent_std": float(latent_std_sum / max(1, latent_batches)),
        "n_test": int(n_items),
    }


def compute_alpha_loss(pred: torch.Tensor, target: torch.Tensor, loss_type: str) -> torch.Tensor:
    if loss_type == "huber":
        return F.huber_loss(pred, target, delta=0.25)
    return F.mse_loss(pred, target)


def train_ddm_config(wrapper_unet, sampler, sdf_model, train_loader, val_loader, device: str):
    history = {
        "train_total": [],
        "train_latent": [],
        "train_alpha": [],
        "val_total": [],
        "val_latent": [],
        "val_alpha": [],
    }
    opt = torch.optim.Adam(wrapper_unet.parameters(), lr=LR)
    checkpoint_root = ensure_dir(Path(CHECKPOINT_DIR))
    latest_resume_path = checkpoint_root / "resume_checkpoint_latest.pt"
    best_resume_path = checkpoint_root / "resume_checkpoint_best_val.pt"
    best_val_total = float("inf")

    for epoch in range(1, EPOCHS + 1):
        if epoch == 1:
            print(epoch, end="")
        else:
            print(f",{epoch}", end="")
        sys.stdout.flush()
        wrapper_unet.train()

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

            x_noise_pred, alpha_noise_pred = wrapper_unet(x_noisy, alpha_noisy, c_batch, x0_cond, t)
            loss_x = F.mse_loss(x_noise_pred, x_noise)
            loss_alpha = compute_alpha_loss(alpha_noise_pred, alpha_noise, ALPHA_LOSS_TYPE)
            alpha_penalty = torch.mean(alpha_noise_pred ** 2)
            total_loss = loss_x + ALPHA_LOSS_WEIGHT * loss_alpha + ALPHA_PENALTY_WEIGHT * alpha_penalty

            opt.zero_grad()
            total_loss.backward()
            torch.nn.utils.clip_grad_norm_(wrapper_unet.parameters(), 1.0)
            opt.step()

            train_total += total_loss.item() * bs
            train_x += loss_x.item() * bs
            train_alpha += loss_alpha.item() * bs
            n_train += bs

        history["train_total"].append(train_total / n_train)
        history["train_latent"].append(train_x / n_train)
        history["train_alpha"].append(train_alpha / n_train)

        wrapper_unet.eval()
        val_total = 0.0
        val_x = 0.0
        val_alpha = 0.0
        n_val = 0

        with torch.no_grad():
            for _, _, c_batch, init_sdf_batch, target_sdf_batch in val_loader:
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

                x_noise_pred, alpha_noise_pred = wrapper_unet(x_noisy, alpha_noisy, c_batch, x0_cond, t)
                loss_x = F.mse_loss(x_noise_pred, x_noise)
                loss_alpha = compute_alpha_loss(alpha_noise_pred, alpha_noise, ALPHA_LOSS_TYPE)
                alpha_penalty = torch.mean(alpha_noise_pred ** 2)
                total_loss = loss_x + ALPHA_LOSS_WEIGHT * loss_alpha + ALPHA_PENALTY_WEIGHT * alpha_penalty

                val_total += total_loss.item() * bs
                val_x += loss_x.item() * bs
                val_alpha += loss_alpha.item() * bs
                n_val += bs

        history["val_total"].append(val_total / n_val)
        history["val_latent"].append(val_x / n_val)
        history["val_alpha"].append(val_alpha / n_val)

        resume_payload = {
            "epoch": epoch,
            "model_state_dict": wrapper_unet.state_dict(),
            "optimizer_state_dict": opt.state_dict(),
            "config": {
                "conditioning_mode": CONDITIONING_MODE,
                "alpha_loss_type": ALPHA_LOSS_TYPE,
                "alpha_loss_weight": ALPHA_LOSS_WEIGHT,
                "alpha_penalty_weight": ALPHA_PENALTY_WEIGHT,
                "T": T,
                "end_x": A_NEW_END_X,
                "lr": LR,
                "epochs": EPOCHS,
                "repeat_index": 1,
                "run_tag": RUN_TAG,
                "fraction": TRAIN_FRACTION,
                "device": device,
            },
            "history": history,
            "rng_state": collect_rng_state(device),
        }
        save_torch_payload(resume_payload, latest_resume_path)

        current_val_total = history["val_total"][-1]
        if current_val_total < best_val_total:
            best_val_total = current_val_total
            save_torch_payload(resume_payload, best_resume_path)

    print()
    return history, opt


def main(prepared):
    script_path = Path(__file__).resolve()
    repo_root = script_path.parents[3]
    data_dir = resolve_data_dir(repo_root, DATA_DIR)
    output_dir = ensure_dir(resolve_path_arg(OUTPUT_DIR, repo_root) if OUTPUT_DIR else repo_root / "outputs" / "model_kandidat1_1_vae")
    checkpoint_dir = ensure_dir(resolve_path_arg(CHECKPOINT_DIR, repo_root) if CHECKPOINT_DIR else repo_root / "my_code" / "checkpoints" / "model_kandidat1_1_vae")
    cache_dir = ensure_dir(resolve_path_arg(CACHE_DIR, repo_root) if CACHE_DIR else repo_root / "my_code" / "cache" / "model_kandidat1_1_vae")
    plot_dir = ensure_dir(output_dir / "plots")
    sdf_test_plot_dir = ensure_dir(plot_dir / "sdf_test")
    metrics_dir = ensure_dir(output_dir / "metrics")
    log_path = output_dir / "run.log"
    log_file = open(log_path, "w", encoding="utf-8")
    old_stdout = sys.stdout
    old_stderr = sys.stderr
    sys.stdout = Tee(sys.__stdout__, log_file)
    sys.stderr = Tee(sys.__stderr__, log_file)

    try:
        set_seed(SEED)
        if DEVICE == "cpu":
            device = "cpu"
        elif DEVICE == "cuda":
            if not torch.cuda.is_available():
                raise RuntimeError("Requested cuda for model_kandidat1_1, but CUDA is not available.")
            device = "cuda"
        else:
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

        loader_generator = torch.Generator()
        loader_generator.manual_seed(SEED)
        train_loader = DataLoader(
            train_subset,
            batch_size=BATCH_SIZE,
            shuffle=True,
            drop_last=len(train_subset) >= BATCH_SIZE,
            generator=loader_generator,
        )
        val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False, drop_last=False)
        test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False, drop_last=False)

        sdf_model_cls = SDF.VariationalSpatialSDFAutoencoder if USE_VARIATIONAL_AE else SDF.SpatialSDFAutoencoder
        sdf_model_kwargs = {
            "H": H,
            "W": W,
            "latent_channels": SDF_AE_LATENT_CHANNELS,
            "latent_h": SDF_AE_LATENT_H,
            "latent_w": SDF_AE_LATENT_W,
            "channels": SDF_AE_CHANNELS,
        }
        if USE_VARIATIONAL_AE:
            sdf_model_kwargs["beta"] = SDF_VAE_BETA
        sdf_model = sdf_model_cls(**sdf_model_kwargs).to(device)
        ae_root = ensure_dir(checkpoint_dir / "shared_ae")
        ae_checkpoint_path = ae_root / f"sdf_ae_{SDF_AE_CHECKPOINT_TAG}.pt"
        ae_history_path = ae_root / f"sdf_ae_history_{SDF_AE_CHECKPOINT_TAG}.json"
        print(
            "[VAE-PIPELINE] AE config "
            f"class={sdf_model_cls.__name__} use_variational={USE_VARIATIONAL_AE} beta={SDF_VAE_BETA} "
            f"tag={SDF_AE_CHECKPOINT_TAG} latent=({SDF_AE_LATENT_CHANNELS},{SDF_AE_LATENT_H},{SDF_AE_LATENT_W}) "
            f"checkpoint={ae_checkpoint_path}",
            flush=True,
        )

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
        print(f"[VAE-PIPELINE] AE test metrics: {json.dumps(ae_test_metrics, indent=2)}", flush=True)

        base_unet = unet2D_a.SpatialLatentUNetAoAInit_a_new(
            latent_channels=SDF_AE_LATENT_CHANNELS,
            c_dim=4,
            hid_dim=64,
            time_dim=64,
            cond_dim=32,
        ).to(device)
        unet = ConditioningModeWrapper(base_unet, CONDITIONING_MODE).to(device)

        sampler = sampler2D_a.SpatialSampler_AoA_a_new(
            T=T,
            start_x=A_NEW_START_X,
            end_x=A_NEW_END_X,
            start_alpha=A_NEW_START_ALPHA,
            end_alpha=A_NEW_END_ALPHA,
            device=device,
        )

        checkpoint_path = checkpoint_dir / f"model_a_unet_{MODEL_A_NEW_CHECKPOINT_TAG}.pt"
        history_path = checkpoint_dir / f"model_a_unet_history_{MODEL_A_NEW_CHECKPOINT_TAG}.json"
        print(
            "[VAE-DDM] config "
            f"run_tag={RUN_TAG} use_source_ddm={USE_SOURCE_DDM_CHECKPOINT} "
            f"T={T} end_x={A_NEW_END_X} lr={LR} epochs={EPOCHS} "
            f"conditioning={CONDITIONING_MODE} checkpoint={checkpoint_path}",
            flush=True,
        )

        source_ddm_checkpoint = resolve_source_ddm_checkpoint_path(repo_root) if USE_SOURCE_DDM_CHECKPOINT else None
        source_ddm_history = resolve_source_ddm_history_path(repo_root) if USE_SOURCE_DDM_CHECKPOINT else None
        if source_ddm_checkpoint is not None:
            print(f"Loading sweep DDM checkpoint: {source_ddm_checkpoint}")
            state_dict = torch.load(source_ddm_checkpoint, map_location=device)
            unet.load_state_dict(state_dict)
            history = load_json(source_ddm_history) if source_ddm_history is not None else {
                "train_total": [],
                "train_latent": [],
                "train_alpha": [],
                "val_total": [],
                "val_latent": [],
                "val_alpha": [],
            }
            optimizer = None
            if SAVE_DIFFUSION_CHECKPOINT and not checkpoint_path.exists():
                torch.save(unet.state_dict(), checkpoint_path)
                save_json(history, history_path)
        else:
            print("[VAE-DDM] Training new DDM on VAE-normalized latents", flush=True)
            history, optimizer = train_ddm_config(unet, sampler, sdf_model, train_loader, val_loader, device)
            if SAVE_DIFFUSION_CHECKPOINT:
                print(f"[VAE-DDM] Saving DDM checkpoint: {checkpoint_path}", flush=True)
                torch.save(unet.state_dict(), checkpoint_path)
                save_json(history, history_path)
                save_torch_payload(
                    {
                        "epoch": EPOCHS,
                        "model_state_dict": unet.state_dict(),
                        "optimizer_state_dict": optimizer.state_dict(),
                        "config": {
                            "conditioning_mode": CONDITIONING_MODE,
                            "alpha_loss_type": ALPHA_LOSS_TYPE,
                            "alpha_loss_weight": ALPHA_LOSS_WEIGHT,
                            "alpha_penalty_weight": ALPHA_PENALTY_WEIGHT,
                            "T": T,
                            "end_x": A_NEW_END_X,
                            "lr": LR,
                            "epochs": EPOCHS,
                            "repeat_index": 1,
                            "run_tag": RUN_TAG,
                            "fraction": TRAIN_FRACTION,
                            "device": device,
                        },
                        "history": history,
                        "rng_state": collect_rng_state(device),
                    },
                    checkpoint_dir / f"resume_checkpoint_final_{MODEL_A_NEW_CHECKPOINT_TAG}.pt",
                )
        pd.DataFrame(history).to_csv(metrics_dir / "training_history_a_new.csv", index=False)
        save_json(history, metrics_dir / "training_history_a_new.json")

        test_metrics = test_evaluation_latent_new(unet, sampler, sdf_model, test_loader, device, T)
        save_json(test_metrics, metrics_dir / "test_noise_metrics_a_new.json")
        print(f"[VAE-DDM] test noise metrics: {json.dumps(test_metrics, indent=2)}", flush=True)

        if SAVE_TRAINING_PLOTS:
            history_for_plot = {"train_total": history["train_total"], "val_total": history["val_total"]}
            plot_training_curves(history_for_plot, test_metrics["test_total_loss"], plot_dir, filename="train_val_test_log_a_new.png")

        block_a_metrics, airfoil_stats_df = evaluate_block_a_latent_new(
            unet=unet,
            sampler=sampler,
            sdf_model=sdf_model,
            test_loader=test_loader,
            device=device,
            spec=spec,
            sdf_to_airfoil_points_xy=sdf_to_airfoil_points_xy,
        )
        save_json(block_a_metrics, metrics_dir / "block_a_reconstruction_shape_metrics_a_new.json")
        save_json(block_a_metrics, metrics_dir / "generation_metrics_a_new.json")
        airfoil_stats_df.to_csv(metrics_dir / "block_a_airfoil_statistics_per_sample_a_new.csv", index=False)
        print(f"[VAE-DDM] generation metrics: {json.dumps(block_a_metrics, indent=2)}", flush=True)
        print(f"[VAE-PIPELINE] metrics_dir={metrics_dir}", flush=True)
        print(f"[VAE-PIPELINE] output_dir={output_dir}", flush=True)
        save_json(build_repro_metadata(device), output_dir / "reproducibility.json")
        save_torch_payload(collect_rng_state(device), output_dir / "rng_state_final.pt")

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
                plot_dir=sdf_test_plot_dir,
                device=device,
                filename="sdf_ae_reconstructions_a_new.png",
                seed=SEED,
            )
            plot_sdf_test_samples(
                sdf_batch=target_sdf_test_for_plot,
                spec=spec,
                sdf_to_airfoil_points_xy=sdf_to_airfoil_points_xy,
                plot_dir=sdf_test_plot_dir,
                n_samples=5,
                seed=SEED,
                prefix="target_sdf_test_a_new",
            )
            plot_forward_diffusion_a_new(
                target_sdf_val=target_sdf_val_for_plot,
                sdf_model=sdf_model,
                sampler=sampler,
                spec=spec,
                sdf_to_airfoil_points_xy=sdf_to_airfoil_points_xy,
                plot_dir=sdf_test_plot_dir,
                device=device,
                filename="forward_diffusion_sdf_a_new.png",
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
                plot_dir=sdf_test_plot_dir,
                device=device,
                filename="true_vs_generated_airfoils_a_new.png",
                seed=SEED,
                selected_indices=[108, 67, 139, 119, 42],
            )
            plot_latent_chain_a_new(
                init_airfoils_xy=init_airfoils_test_np,
                init_sdf=init_sdf_test_for_plot,
                c_test=c_test_np,
                sdf_model=sdf_model,
                sampler=sampler,
                unet=unet,
                spec=spec,
                sdf_to_airfoil_points_xy=sdf_to_airfoil_points_xy,
                plot_dir=sdf_test_plot_dir,
                device=device,
                filename="latent_chain_a_new.png",
                idx=min(FORWARD_PLOT_IDX, len(init_sdf_test_for_plot) - 1),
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
                plot_dir=sdf_test_plot_dir,
                device=device,
                filename="reverse_diffusion_sdf_a_new.png",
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
                "checkpoint_tag": MODEL_A_NEW_CHECKPOINT_TAG,
                "latent_shape": [SDF_AE_LATENT_CHANNELS, SDF_AE_LATENT_H, SDF_AE_LATENT_W],
                "start_x": A_NEW_START_X,
                "end_x": A_NEW_END_X,
                "start_alpha": A_NEW_START_ALPHA,
                "end_alpha": A_NEW_END_ALPHA,
                "conditioning_mode": CONDITIONING_MODE,
                "alpha_loss_type": ALPHA_LOSS_TYPE,
                "alpha_loss_weight": ALPHA_LOSS_WEIGHT,
                "alpha_penalty_weight": ALPHA_PENALTY_WEIGHT,
            },
            output_dir / "run_metadata.json",
        )
        save_json(
            {
                "conditioning_mode": CONDITIONING_MODE,
                "alpha_loss_type": ALPHA_LOSS_TYPE,
                "alpha_loss_weight": ALPHA_LOSS_WEIGHT,
                "alpha_penalty_weight": ALPHA_PENALTY_WEIGHT,
                "T": T,
                "end_x": A_NEW_END_X,
                "lr": LR,
                "epochs": EPOCHS,
                "run_tag": RUN_TAG,
            },
            output_dir / "ddm_run_config.json",
        )
    finally:
        sys.stdout = old_stdout
        sys.stderr = old_stderr
        log_file.close()
