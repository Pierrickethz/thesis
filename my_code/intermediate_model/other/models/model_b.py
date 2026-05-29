from __future__ import annotations

import hashlib
import json
import os
import random
import sys
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from components import AE, SDF, sampler2D_a, unet2D_a
from metrics.model_b_metrics import (
    evaluate_block_a_b,
    predict_delta_transition_b,
    sample_delta_transition_b,
    save_rows_to_csv,
    test_evaluation_b,
)
from plotting.plotting_b import (
    plot_forward_diffusion_b,
    plot_latent_chain_b,
    plot_reverse_diffusion_b,
    plot_sdf_autoencoder_reconstructions,
    plot_step_debug_b,
    plot_training_curves,
    plot_true_vs_generated_airfoils_b,
)


class Tee:
    def __init__(self, *streams):
        self.streams = streams

    def write(self, data):
        for s in self.streams:
            s.write(data)
            s.flush()

    def flush(self):
        for s in self.streams:
            s.flush()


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


def resolve_path_arg(path_arg, base_dir: Path) -> Path:
    path = Path(path_arg).expanduser()
    if not path.is_absolute():
        path = base_dir / path
    return path.resolve()


def _pick_debug_sample_index(x_curr, x_next):
    step_norm = torch.norm((x_next - x_curr).flatten(1), dim=1)
    if step_norm.numel() == 0:
        return 0
    return int(torch.argmax(step_norm).item())


def build_transition_conditions(c_current, c_next):
    return torch.cat([c_current, c_next], dim=1)


OPT_DATA_DIR = None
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
T = 150
CLAMP = 0.10
PAD_X_FRAC = 0.05
PAD_Y_FRAC = 0.10
SDF_CACHE_CHUNK_SIZE = 512
FORCE_TRAIN = False
SAVE_TRAINING_PLOTS = False
SAVE_DIFFUSION_PLOTS = True
FORWARD_PLOT_IDX = 222
ANALYSIS_SAMPLE_IDX = None

STEP_COMPRESSION = 1
MAX_INFERENCE_STEPS = 60
STEP_STOP_THRESHOLD = 1e-3
USE_NOISE_AUGMENTATION = True
NOISE_AUG_FACTOR = 1.0 / 3.0
STEP_SCALE = 1.0
STEP_CLIP = None
MODEL_B_CHECKPOINT_TAG = "delta_latent_spatial16x16x4_t150_e160_v1"
LATENT_DELTA_SCALE_MULTIPLIER = 1.0
DELTA_Z_RECON_LOSS_WEIGHT = 5.0
ALPHA_NEXT_LOSS_WEIGHT = 1.0
DISABLE_ALPHA_BRANCH = False
MIN_TRAIN_STEP_NORM = float(os.environ.get("MODEL_B_MIN_TRAIN_STEP_NORM", "0.02"))
DELTA_RATIO_MIN_TRUE_NORM = 1e-3

SDF_AE_LATENT_H = 16
SDF_AE_LATENT_W = 16
SDF_AE_LATENT_CHANNELS = 4
SDF_AE_CHANNELS = (16, 32, 64)
SDF_AE_EPOCHS = 120
SDF_AE_BATCH_SIZE = 64
SDF_AE_LR = 1e-3
SDF_AE_CHECKPOINT_TAG = AE.DEFAULT_CHECKPOINT_TAG
SDF_AE_NEAR_ZERO_THRESHOLD = 0.010
SDF_AE_NEAR_ZERO_WEIGHT = 0.0


class TrajectoryStepDataset(Dataset):
    def __init__(
        self,
        current_sdf_np: np.ndarray,
        next_sdf_np: np.ndarray,
        conditions_np: np.ndarray,
        next_conditions_np: np.ndarray,
    ):
        self.current_sdf_np = np.asarray(current_sdf_np, dtype=np.float32)
        self.next_sdf_np = np.asarray(next_sdf_np, dtype=np.float32)
        self.conditions_np = np.asarray(conditions_np, dtype=np.float32)
        self.next_conditions_np = np.asarray(next_conditions_np, dtype=np.float32)

    def __len__(self):
        return int(self.conditions_np.shape[0])

    def __getitem__(self, idx: int):
        x_curr = torch.from_numpy(self.current_sdf_np[idx].copy())
        x_next = torch.from_numpy(self.next_sdf_np[idx].copy())
        c = torch.from_numpy(self.conditions_np[idx].copy())
        c_next = torch.from_numpy(self.next_conditions_np[idx].copy())
        return x_curr, c, x_next, c_next


def filter_small_train_steps(
    current_sdf_np: np.ndarray,
    next_sdf_np: np.ndarray,
    conditions_np: np.ndarray,
    next_conditions_np: np.ndarray,
    min_step_norm: float,
):
    current_sdf_np = np.asarray(current_sdf_np, dtype=np.float32)
    next_sdf_np = np.asarray(next_sdf_np, dtype=np.float32)
    conditions_np = np.asarray(conditions_np, dtype=np.float32)
    next_conditions_np = np.asarray(next_conditions_np, dtype=np.float32)

    step_norms = np.linalg.norm(
        (next_sdf_np - current_sdf_np).reshape(current_sdf_np.shape[0], -1),
        axis=1,
    )
    keep_mask = step_norms >= float(min_step_norm)
    if not np.any(keep_mask):
        keep_mask = np.ones_like(step_norms, dtype=bool)

    filtered = {
        "current_sdf_np": current_sdf_np[keep_mask],
        "next_sdf_np": next_sdf_np[keep_mask],
        "conditions_np": conditions_np[keep_mask],
        "next_conditions_np": next_conditions_np[keep_mask],
        "step_norms_all": step_norms,
        "step_norms_kept": step_norms[keep_mask],
        "keep_mask": keep_mask,
    }
    return filtered


def resolve_data_dir(repo_root: Path, data_dir_arg):
    if data_dir_arg is not None:
        return resolve_path_arg(data_dir_arg, repo_root)
    return (repo_root / "data" / "biased_data").resolve()


def compute_latent_delta_normalization(sdf_model, current_sdf_np, next_sdf_np, device: str, batch_size: int = 128):
    sdf_model.eval()
    delta_sum = None
    n_items = 0
    with torch.no_grad():
        for start in range(0, len(current_sdf_np), batch_size):
            end = min(start + batch_size, len(current_sdf_np))
            curr = torch.from_numpy(np.asarray(current_sdf_np[start:end], dtype=np.float32)).to(device)
            nxt = torch.from_numpy(np.asarray(next_sdf_np[start:end], dtype=np.float32)).to(device)
            curr_lat = sdf_model.encode_sdf(curr)
            next_lat = sdf_model.encode_sdf(nxt)
            delta = next_lat - curr_lat
            batch_sum = delta.sum(dim=0)
            if delta_sum is None:
                delta_sum = batch_sum
            else:
                delta_sum = delta_sum + batch_sum
            n_items += int(delta.shape[0])
    if delta_sum is None:
        raise RuntimeError("Could not compute latent delta normalization: no training pairs found.")
    delta_mean = delta_sum / max(1, n_items)

    max_abs = None
    with torch.no_grad():
        for start in range(0, len(current_sdf_np), batch_size):
            end = min(start + batch_size, len(current_sdf_np))
            curr = torch.from_numpy(np.asarray(current_sdf_np[start:end], dtype=np.float32)).to(device)
            nxt = torch.from_numpy(np.asarray(next_sdf_np[start:end], dtype=np.float32)).to(device)
            curr_lat = sdf_model.encode_sdf(curr)
            next_lat = sdf_model.encode_sdf(nxt)
            delta = next_lat - curr_lat
            centered = (delta - delta_mean.unsqueeze(0)).abs().amax(dim=0)
            if max_abs is None:
                max_abs = centered
            else:
                max_abs = torch.maximum(max_abs, centered)
    if max_abs is None:
        raise RuntimeError("Could not compute latent delta normalization scale: no training pairs found.")
    max_abs = torch.clamp(max_abs, min=1e-6)
    return delta_mean.detach().cpu(), max_abs.detach().cpu()


def compute_alpha_normalization(current_conditions_np, next_conditions_np):
    curr_alpha = np.asarray(current_conditions_np, dtype=np.float32)[:, 3:4]
    next_alpha = np.asarray(next_conditions_np, dtype=np.float32)[:, 3:4]
    alpha_all = np.concatenate([curr_alpha, next_alpha], axis=0)
    alpha_mean = torch.from_numpy(alpha_all.mean(axis=0).astype(np.float32))
    alpha_centered = np.abs(alpha_all - alpha_mean.numpy().reshape(1, -1))
    alpha_scale = torch.from_numpy(np.maximum(alpha_centered.max(axis=0), 1e-6).astype(np.float32))
    return alpha_mean, alpha_scale


def normalize_alpha_tensor(alpha_raw, alpha_mean, alpha_scale):
    return torch.clamp((alpha_raw - alpha_mean) / alpha_scale, -1.0, 1.0)


def denormalize_alpha_tensor(alpha_norm, alpha_mean, alpha_scale):
    return alpha_norm * alpha_scale + alpha_mean


def normalize_condition_alpha(c_tensor, alpha_mean, alpha_scale):
    c_norm = c_tensor.clone()
    if c_norm.shape[1] >= 4:
        c_norm[:, 3:4] = normalize_alpha_tensor(c_norm[:, 3:4], alpha_mean, alpha_scale)
    return c_norm


def reconstruct_clean_delta(delta_noisy_z, z_next_noise_pred, t, schedule_x):
    alpha_bar_t = schedule_x.get(schedule_x.alpha_bars, t, delta_noisy_z.shape)
    return (delta_noisy_z - torch.sqrt(1.0 - alpha_bar_t) * z_next_noise_pred) / torch.sqrt(alpha_bar_t)


def train_or_load_model_b(unet, sampler, train_loader, val_loader, checkpoint_path: Path,
                          history_path: Path, device: str, T: int, num_epochs: int, lr: float,
                          sdf_model, latent_delta_scale: float, latent_delta_mean: float = 0.0,
                          alpha_scale: float = 1.0, alpha_mean: float = 0.0):
    #history
    if torch.is_tensor(latent_delta_mean):
        latent_delta_mean_t = latent_delta_mean.to(device=device, dtype=torch.float32)
    else:
        latent_delta_mean_t = torch.tensor(latent_delta_mean, device=device, dtype=torch.float32)
    if torch.is_tensor(latent_delta_scale):
        latent_delta_scale_t = latent_delta_scale.to(device=device, dtype=torch.float32)
    else:
        latent_delta_scale_t = torch.tensor(latent_delta_scale, device=device, dtype=torch.float32)
    if torch.is_tensor(alpha_mean):
        alpha_mean_t = alpha_mean.to(device=device, dtype=torch.float32).view(1, 1)
    else:
        alpha_mean_t = torch.tensor(alpha_mean, device=device, dtype=torch.float32).view(1, 1)
    if torch.is_tensor(alpha_scale):
        alpha_scale_t = alpha_scale.to(device=device, dtype=torch.float32).view(1, 1)
    else:
        alpha_scale_t = torch.tensor(alpha_scale, device=device, dtype=torch.float32).view(1, 1)
    norm_shift_abs_mean = float(latent_delta_mean_t.abs().mean().item())
    norm_scale_min = float(latent_delta_scale_t.min().item())
    norm_scale_max = float(latent_delta_scale_t.max().item())

    history = {
        "train_total": [],
        "train_x": [],
        "train_alpha": [],
        "train_delta_z": [],
        "train_delta_true_norm": [],
        "train_delta_pred_norm": [],
        "train_delta_ratio": [],
        "train_next_sdf_mse": [],
        "train_next_sdf_mae": [],
        "val_total": [],
        "val_x": [],
        "val_alpha": [],
        "val_delta_z": [],
        "val_delta_true_norm": [],
        "val_delta_pred_norm": [],
        "val_delta_ratio": [],
        "val_next_sdf_mse": [],
        "val_next_sdf_mae": [],
    }

    opt = torch.optim.Adam(unet.parameters(), lr=lr)
    first_train_shape = getattr(train_loader.dataset, "current_sdf_np", None)
    if first_train_shape is not None and len(first_train_shape) > 0:
        sdf_numel = int(np.prod(first_train_shape.shape[1:]))
    else:
        sdf_numel = int(H * W)


    for epoch in range(1, num_epochs + 1):
        #loggin
        if epoch == 1:
            print(epoch, end="")
        else:
            print(f",{epoch}", end="")
        sys.stdout.flush()
        unet.train()

        train_total = 0.0
        train_x = 0.0
        train_alpha = 0.0
        train_delta_z = 0.0
        train_delta_true_norm_sum = 0.0
        train_delta_pred_norm_sum = 0.0
        train_delta_ratio_sum = 0.0
        train_delta_ratio_count = 0
        train_next_sdf_mse_sum = 0.0
        train_next_sdf_mae_sum = 0.0
        n_train = 0
        train_debug_line = None

        #train loop
        for batch_idx, (x_curr, c_batch, x_next, c_next_batch) in enumerate(train_loader):
            x_curr = x_curr.to(device).float()
            c_batch = c_batch.to(device).float()
            x_next = x_next.to(device).float()
            c_next_batch = c_next_batch.to(device).float()
            c_batch_norm = normalize_condition_alpha(c_batch, alpha_mean_t, alpha_scale_t)
            c_next_batch_norm = normalize_condition_alpha(c_next_batch, alpha_mean_t, alpha_scale_t)
            alpha_next = c_next_batch_norm[:, 3:4]
            c_transition = build_transition_conditions(c_batch_norm, c_next_batch_norm)

            with torch.no_grad():
                z_curr = sdf_model.encode_sdf(x_curr)
                z_next = sdf_model.encode_sdf(x_next)
                delta_z_raw = z_next - z_curr
                delta_z = (delta_z_raw - latent_delta_mean_t) / latent_delta_scale_t
                delta_z = torch.clamp(delta_z, -1.0, 1.0)

            bs = x_curr.shape[0]
            t = torch.randint(0, T, (bs,), device=device).long()
            delta_noisy_z, z_next_noise = sampler.schedule_x.forward_diffusion_sample(delta_z, t)
            alpha_noisy, alpha_noise = sampler.schedule_alpha.forward_diffusion_sample(alpha_next, t)
            alpha_noisy = alpha_noisy.view(bs, 1)
            alpha_noise = alpha_noise.view(bs, 1)
            z_next_noise_pred, alpha_noise_pred = unet(delta_noisy_z, alpha_noisy, c_transition, z_curr, t)
            total_loss, loss_x, loss_alpha = sampler.loss(
                x_noise=z_next_noise,
                x_noise_pred=z_next_noise_pred,
                alpha_noise=alpha_noise,
                alpha_noise_pred=alpha_noise_pred,
                weight_alpha=0.0 if DISABLE_ALPHA_BRANCH else ALPHA_NEXT_LOSS_WEIGHT,
                return_components=True,
            )
            delta_z_pred = reconstruct_clean_delta(
                delta_noisy_z=delta_noisy_z,
                z_next_noise_pred=z_next_noise_pred,
                t=t,
                schedule_x=sampler.schedule_x,
            )
            loss_delta_z = F.mse_loss(delta_z_pred, delta_z)
            total_loss = total_loss + DELTA_Z_RECON_LOSS_WEIGHT * loss_delta_z
            delta_z_pred = torch.clamp(delta_z_pred, -1.0, 1.0)
            delta_z_pred_raw = delta_z_pred * latent_delta_scale_t + latent_delta_mean_t
            pred_next_latent = z_curr + delta_z_pred_raw
            pred_next_sdf, _, _ = sdf_model.decode_z(pred_next_latent)
            delta_true_norm = torch.norm(delta_z.flatten(1), dim=1)
            delta_pred_norm = torch.norm(delta_z_pred.flatten(1), dim=1)
            delta_ratio_mask = delta_true_norm > DELTA_RATIO_MIN_TRUE_NORM
            delta_ratio = delta_pred_norm.new_full(delta_pred_norm.shape, float("nan"))
            delta_ratio[delta_ratio_mask] = delta_pred_norm[delta_ratio_mask] / delta_true_norm[delta_ratio_mask]

            #adjust the weights    
            opt.zero_grad()
            total_loss.backward()
            torch.nn.utils.clip_grad_norm_(unet.parameters(), 1.0)
            opt.step()

            train_total += total_loss.item() * bs
            train_x += loss_x.item() * bs
            train_alpha += (0.0 if DISABLE_ALPHA_BRANCH else loss_alpha.item()) * bs
            train_delta_z += loss_delta_z.item() * bs
            train_delta_true_norm_sum += delta_true_norm.sum().item()
            train_delta_pred_norm_sum += delta_pred_norm.sum().item()
            if delta_ratio_mask.any():
                train_delta_ratio_sum += delta_ratio[delta_ratio_mask].sum().item()
                train_delta_ratio_count += int(delta_ratio_mask.sum().item())
            train_next_sdf_mse_sum += F.mse_loss(pred_next_sdf, x_next, reduction="sum").item()
            train_next_sdf_mae_sum += F.l1_loss(pred_next_sdf, x_next, reduction="sum").item()
            n_train += bs

            if batch_idx == 0:
                sample_idx = _pick_debug_sample_index(x_curr, x_next)
                train_debug_line = (
                    f"train_dbg i={sample_idx}"
                    f" zc={torch.norm(z_curr[sample_idx]).item():.3e}"
                    f" zn={torch.norm(z_next[sample_idx]).item():.3e}"
                    f" dz_raw={torch.norm(delta_z_raw[sample_idx]).item():.3e}"
                    f" shift_abs_mean={norm_shift_abs_mean:.3e}"
                    f" scale_min={norm_scale_min:.3e}"
                    f" scale_max={norm_scale_max:.3e}"
                    f" dz_norm={torch.norm(delta_z[sample_idx]).item():.3e}"
                    f" dz_noisy={torch.norm(delta_noisy_z[sample_idx]).item():.3e}"
                    f" noise={torch.norm(z_next_noise[sample_idx]).item():.3e}"
                    f" noise_pred={torch.norm(z_next_noise_pred[sample_idx]).item():.3e}"
                    f" dz_pred={torch.norm(delta_z_pred[sample_idx]).item():.3e}"
                    f" dz_pred_rescaled={torch.norm(delta_z_pred_raw[sample_idx]).item():.3e}"
                    f" pred_lat_step={torch.norm((pred_next_latent[sample_idx] - z_curr[sample_idx])).item():.3e}"
                    f" true_sdf_step={torch.norm((x_next[sample_idx] - x_curr[sample_idx])).item():.3e}"
                    f" pred_sdf_step={torch.norm((pred_next_sdf[sample_idx] - x_curr[sample_idx])).item():.3e}"
                )

        history["train_total"].append(train_total / max(1, n_train))
        history["train_x"].append(train_x / max(1, n_train))
        history["train_alpha"].append(train_alpha / max(1, n_train))
        history["train_delta_z"].append(train_delta_z / max(1, n_train))
        history["train_delta_true_norm"].append(train_delta_true_norm_sum / max(1, n_train))
        history["train_delta_pred_norm"].append(train_delta_pred_norm_sum / max(1, n_train))
        history["train_delta_ratio"].append(train_delta_ratio_sum / max(1, train_delta_ratio_count))
        history["train_next_sdf_mse"].append(train_next_sdf_mse_sum / max(1, n_train * sdf_numel))
        history["train_next_sdf_mae"].append(train_next_sdf_mae_sum / max(1, n_train * sdf_numel))

        #validation loop
        unet.eval()
        val_total = 0.0
        val_x = 0.0
        val_alpha = 0.0
        val_delta_z = 0.0
        val_delta_true_norm_sum = 0.0
        val_delta_pred_norm_sum = 0.0
        val_delta_ratio_sum = 0.0
        val_delta_ratio_count = 0
        val_next_sdf_mse_sum = 0.0
        val_next_sdf_mae_sum = 0.0
        n_val = 0
        val_debug_line = None
        with torch.no_grad():
            for batch_idx, (x_curr, c_batch, x_next, c_next_batch) in enumerate(val_loader):

                x_curr = x_curr.to(device).float()
                c_batch = c_batch.to(device).float()
                x_next = x_next.to(device).float()
                c_next_batch = c_next_batch.to(device).float()
                c_batch_norm = normalize_condition_alpha(c_batch, alpha_mean_t, alpha_scale_t)
                c_next_batch_norm = normalize_condition_alpha(c_next_batch, alpha_mean_t, alpha_scale_t)
                alpha_next = c_next_batch_norm[:, 3:4]
                c_transition = build_transition_conditions(c_batch_norm, c_next_batch_norm)

                z_curr = sdf_model.encode_sdf(x_curr)
                z_next = sdf_model.encode_sdf(x_next)
                delta_z_raw = z_next - z_curr
                delta_z = (delta_z_raw - latent_delta_mean_t) / latent_delta_scale_t
                delta_z = torch.clamp(delta_z, -1.0, 1.0)

                bs = x_curr.shape[0]
                t = torch.randint(0, T, (bs,), device=device).long()
                delta_noisy_z, z_next_noise = sampler.schedule_x.forward_diffusion_sample(delta_z, t)
                alpha_noisy, alpha_noise = sampler.schedule_alpha.forward_diffusion_sample(alpha_next, t)
                alpha_noisy = alpha_noisy.view(bs, 1)
                alpha_noise = alpha_noise.view(bs, 1)

                z_next_noise_pred, alpha_noise_pred = unet(delta_noisy_z, alpha_noisy, c_transition, z_curr, t)
                total_loss, loss_x, loss_alpha = sampler.loss(
                    x_noise=z_next_noise,
                    x_noise_pred=z_next_noise_pred,
                    alpha_noise=alpha_noise,
                    alpha_noise_pred=alpha_noise_pred,
                    weight_alpha=0.0 if DISABLE_ALPHA_BRANCH else ALPHA_NEXT_LOSS_WEIGHT,
                    return_components=True,
                )
                delta_z_pred = reconstruct_clean_delta(
                    delta_noisy_z=delta_noisy_z,
                    z_next_noise_pred=z_next_noise_pred,
                    t=t,
                    schedule_x=sampler.schedule_x,
                )
                loss_delta_z = F.mse_loss(delta_z_pred, delta_z)
                total_loss = total_loss + DELTA_Z_RECON_LOSS_WEIGHT * loss_delta_z
                delta_z_pred = torch.clamp(delta_z_pred, -1.0, 1.0)
                delta_z_pred_raw = delta_z_pred * latent_delta_scale_t + latent_delta_mean_t
                pred_next_latent = z_curr + delta_z_pred_raw
                pred_next_sdf, _, _ = sdf_model.decode_z(pred_next_latent)
                delta_true_norm = torch.norm(delta_z.flatten(1), dim=1)
                delta_pred_norm = torch.norm(delta_z_pred.flatten(1), dim=1)
                delta_ratio_mask = delta_true_norm > DELTA_RATIO_MIN_TRUE_NORM
                delta_ratio = delta_pred_norm.new_full(delta_pred_norm.shape, float("nan"))
                delta_ratio[delta_ratio_mask] = delta_pred_norm[delta_ratio_mask] / delta_true_norm[delta_ratio_mask]

                val_total += total_loss.item() * bs
                val_x += loss_x.item() * bs
                val_alpha += (0.0 if DISABLE_ALPHA_BRANCH else loss_alpha.item()) * bs
                val_delta_z += loss_delta_z.item() * bs
                val_delta_true_norm_sum += delta_true_norm.sum().item()
                val_delta_pred_norm_sum += delta_pred_norm.sum().item()
                if delta_ratio_mask.any():
                    val_delta_ratio_sum += delta_ratio[delta_ratio_mask].sum().item()
                    val_delta_ratio_count += int(delta_ratio_mask.sum().item())
                val_next_sdf_mse_sum += F.mse_loss(pred_next_sdf, x_next, reduction="sum").item()
                val_next_sdf_mae_sum += F.l1_loss(pred_next_sdf, x_next, reduction="sum").item()
                n_val += bs

                if batch_idx == 0:
                    sample_idx = _pick_debug_sample_index(x_curr, x_next)
                    val_debug_line = (
                        f"val_dbg i={sample_idx}"
                        f" zc={torch.norm(z_curr[sample_idx]).item():.3e}"
                        f" zn={torch.norm(z_next[sample_idx]).item():.3e}"
                        f" dz_raw={torch.norm(delta_z_raw[sample_idx]).item():.3e}"
                        f" shift_abs_mean={norm_shift_abs_mean:.3e}"
                        f" scale_min={norm_scale_min:.3e}"
                        f" scale_max={norm_scale_max:.3e}"
                        f" dz_norm={torch.norm(delta_z[sample_idx]).item():.3e}"
                        f" dz_noisy={torch.norm(delta_noisy_z[sample_idx]).item():.3e}"
                        f" noise={torch.norm(z_next_noise[sample_idx]).item():.3e}"
                        f" noise_pred={torch.norm(z_next_noise_pred[sample_idx]).item():.3e}"
                        f" dz_pred={torch.norm(delta_z_pred[sample_idx]).item():.3e}"
                        f" dz_pred_rescaled={torch.norm(delta_z_pred_raw[sample_idx]).item():.3e}"
                        f" pred_lat_step={torch.norm((pred_next_latent[sample_idx] - z_curr[sample_idx])).item():.3e}"
                        f" true_sdf_step={torch.norm((x_next[sample_idx] - x_curr[sample_idx])).item():.3e}"
                        f" pred_sdf_step={torch.norm((pred_next_sdf[sample_idx] - x_curr[sample_idx])).item():.3e}"
                    )

        history["val_total"].append(val_total / max(1, n_val))
        history["val_x"].append(val_x / max(1, n_val))
        history["val_alpha"].append(val_alpha / max(1, n_val))
        history["val_delta_z"].append(val_delta_z / max(1, n_val))
        history["val_delta_true_norm"].append(val_delta_true_norm_sum / max(1, n_val))
        history["val_delta_pred_norm"].append(val_delta_pred_norm_sum / max(1, n_val))
        history["val_delta_ratio"].append(val_delta_ratio_sum / max(1, val_delta_ratio_count))
        history["val_next_sdf_mse"].append(val_next_sdf_mse_sum / max(1, n_val * sdf_numel))
        history["val_next_sdf_mae"].append(val_next_sdf_mae_sum / max(1, n_val * sdf_numel))

        print(
            f" | dz_true {history['train_delta_true_norm'][-1]:.3e}"
            f" | dz_pred {history['train_delta_pred_norm'][-1]:.3e}"
            f" | dz_ratio {history['train_delta_ratio'][-1]:.3f}"
            f" | next_mse {history['train_next_sdf_mse'][-1]:.3e}"
            f" | val_dz_ratio {history['val_delta_ratio'][-1]:.3f}"
            f" | val_next_mse {history['val_next_sdf_mse'][-1]:.3e}",
            end=""
        )
        if train_debug_line is not None:
            print(f" | {train_debug_line}", end="")
        if val_debug_line is not None:
            print(f" | {val_debug_line}", end="")

    print()
    return history


@torch.no_grad()
def run_iterative_optimization_b(model, sampler, sdf_model, x_seed, c, c_next, step_scale,
                                 max_steps=20, stop_threshold=1e-3, step_clip=None,
                                 delta_scale: float = 1.0, delta_shift: float = 0.0,
                                 alpha_scale: float = 1.0, alpha_shift: float = 0.0,
                                 disable_alpha: bool = False,
                                 return_debug: bool = False):
    x_curr_sdf = x_seed.clone()
    z_curr = sdf_model.encode_sdf(x_curr_sdf)
    trajectory = [x_curr_sdf.clone()]
    delta_predictions = []
    debug_steps = []
    c_curr = c.clone()
    c_goal = c_next.clone()
    alpha_curr = c_curr[:, 3:4].clone()
    if torch.is_tensor(delta_shift):
        delta_shift_t = delta_shift.to(device=z_curr.device, dtype=torch.float32)
    else:
        delta_shift_t = torch.tensor(delta_shift, device=z_curr.device, dtype=torch.float32)
    if torch.is_tensor(delta_scale):
        delta_scale_t = delta_scale.to(device=z_curr.device, dtype=torch.float32)
    else:
        delta_scale_t = torch.tensor(delta_scale, device=z_curr.device, dtype=torch.float32)
    if torch.is_tensor(alpha_shift):
        alpha_shift_t = alpha_shift.to(device=z_curr.device, dtype=torch.float32).view(1, 1)
    else:
        alpha_shift_t = torch.tensor(alpha_shift, device=z_curr.device, dtype=torch.float32).view(1, 1)
    if torch.is_tensor(alpha_scale):
        alpha_scale_t = alpha_scale.to(device=z_curr.device, dtype=torch.float32).view(1, 1)
    else:
        alpha_scale_t = torch.tensor(alpha_scale, device=z_curr.device, dtype=torch.float32).view(1, 1)
    c_curr_norm = normalize_condition_alpha(c_curr, alpha_shift_t, alpha_scale_t)
    c_goal_norm = normalize_condition_alpha(c_goal, alpha_shift_t, alpha_scale_t)
    alpha_curr = c_goal_norm[:, 3:4].clone() if disable_alpha else c_curr_norm[:, 3:4].clone()

    for step_idx in range(max_steps):
        c_curr_norm[:, 3:4] = alpha_curr
        c_transition = build_transition_conditions(c_curr_norm, c_goal_norm)
        delta_z_pred_norm, alpha_next_norm, step_debug = predict_delta_transition_b(
            unet=model,
            sampler=sampler,
            z_curr=z_curr,
            c_transition=c_transition,
            alpha_target=c_goal_norm[:, 3:4],
            disable_alpha=disable_alpha,
        )
        delta_z_pred_norm = torch.clamp(delta_z_pred_norm, -1.0, 1.0)
        delta_z_pred = delta_z_pred_norm * delta_scale_t + delta_shift_t
        if disable_alpha:
            alpha_next = denormalize_alpha_tensor(c_goal_norm[:, 3:4], alpha_shift_t, alpha_scale_t)
        else:
            alpha_next = denormalize_alpha_tensor(alpha_next_norm.view(-1, 1), alpha_shift_t, alpha_scale_t)
        if step_clip is not None:
            delta_z_pred = torch.clamp(delta_z_pred, -step_clip, step_clip)

        z_next = z_curr + step_scale * delta_z_pred
        x_next_pred, _, _ = sdf_model.decode_z(z_next)
        delta_predictions.append(delta_z_pred.clone())
        if return_debug:
            debug_steps.append(
                {
                    "step": int(step_idx),
                    "z_curr_norm": float(torch.norm(z_curr).item()),
                    "delta_pred_norm": float(torch.norm(delta_z_pred).item()),
                    "delta_pred_abs_mean": step_debug["delta_pred_abs_mean"],
                    "delta_pred_abs_max": step_debug["delta_pred_abs_max"],
                    "alpha_curr": float(denormalize_alpha_tensor(alpha_curr.view(-1, 1), alpha_shift_t, alpha_scale_t).view(-1)[0].item()),
                    "alpha_next": float(alpha_next.view(-1)[0].item()),
                    "x_step_norm": float(torch.norm(x_next_pred - x_curr_sdf).item()),
                    "z_step_norm": float(torch.norm(z_next - z_curr).item()),
                }
            )
        x_curr_sdf = x_next_pred
        z_curr = z_next
        alpha_curr = c_goal_norm[:, 3:4].clone() if disable_alpha else alpha_next_norm.view(-1, 1)
        trajectory.append(x_curr_sdf.clone())

        step_norm = (step_scale * delta_z_pred).flatten(1).norm(dim=1).mean().item()
        if step_norm < stop_threshold:
            break

    if return_debug:
        return x_curr_sdf, alpha_curr, trajectory, delta_predictions, debug_steps
    return x_curr_sdf, alpha_curr, trajectory, delta_predictions


def main(prepared):
    #Path directory
    script_path = Path(__file__).resolve()
    module_root = script_path.parent.parent.resolve()
    repo_root = module_root.parent.resolve()
    data_dir = resolve_data_dir(repo_root, OPT_DATA_DIR)
    output_dir = ensure_dir(resolve_path_arg(OUTPUT_DIR, repo_root) if OUTPUT_DIR else repo_root / "outputs" / "model_b")
    checkpoint_dir = ensure_dir(resolve_path_arg(CHECKPOINT_DIR, repo_root) if CHECKPOINT_DIR else repo_root / "checkpoints" / "model_b")
    plot_dir = ensure_dir(output_dir / "plots")
    metrics_dir = ensure_dir(output_dir / "metrics")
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

        airfoils_train_np = prepared["airfoils_train_np"]
        airfoils_val_np = prepared["airfoils_val_np"]
        airfoils_test_np = prepared["airfoils_test_np"]
        spec = prepared["spec"]
        spec_dict = prepared["spec_dict"]
        cache_train = prepared["cache_train"]
        cache_val = prepared["cache_val"]
        cache_test = prepared["cache_test"]
        sdf_train_np = prepared["sdf_train_np"]
        sdf_val_np = prepared["sdf_val_np"]
        sdf_test_np = prepared["sdf_test_np"]
        train_trajectory = prepared["train_trajectory"]
        val_trajectory = prepared["val_trajectory"]
        test_trajectory = prepared["test_trajectory"]
        save_json(spec_dict, metrics_dir / "sdf_spec_b.json")

        n_train_total = len(train_trajectory["pair_curr_sdf_np"])
        n_train_fraction = int(round(n_train_total * TRAIN_FRACTION / 100.0))
        n_train_fraction = max(1, min(n_train_total, n_train_fraction))
        train_idx = np.random.RandomState(SEED).permutation(n_train_total)[:n_train_fraction]
        train_pair_curr_np = train_trajectory["pair_curr_sdf_np"][train_idx]
        train_pair_next_np = train_trajectory["pair_next_sdf_np"][train_idx]
        train_pair_conditions_np = train_trajectory["pair_conditions_np"][train_idx]
        train_pair_next_conditions_np = train_trajectory["pair_next_conditions_np"][train_idx]

        filtered_train = filter_small_train_steps(
            current_sdf_np=train_pair_curr_np,
            next_sdf_np=train_pair_next_np,
            conditions_np=train_pair_conditions_np,
            next_conditions_np=train_pair_next_conditions_np,
            min_step_norm=MIN_TRAIN_STEP_NORM,
        )
        train_pair_curr_np = filtered_train["current_sdf_np"]
        train_pair_next_np = filtered_train["next_sdf_np"]
        train_pair_conditions_np = filtered_train["conditions_np"]
        train_pair_next_conditions_np = filtered_train["next_conditions_np"]

        n_train_pairs_before_filter = int(filtered_train["step_norms_all"].shape[0])
        n_train_pairs_after_filter = int(filtered_train["step_norms_kept"].shape[0])
        n_train_pairs_filtered = n_train_pairs_before_filter - n_train_pairs_after_filter
        train_step_norm_min_all = float(filtered_train["step_norms_all"].min()) if n_train_pairs_before_filter > 0 else float("nan")
        train_step_norm_mean_all = float(filtered_train["step_norms_all"].mean()) if n_train_pairs_before_filter > 0 else float("nan")
        train_step_norm_min_kept = float(filtered_train["step_norms_kept"].min()) if n_train_pairs_after_filter > 0 else float("nan")
        train_step_norm_mean_kept = float(filtered_train["step_norms_kept"].mean()) if n_train_pairs_after_filter > 0 else float("nan")
        print(
            f"Model B train step filter: min_step_norm={MIN_TRAIN_STEP_NORM:.3e} "
            f"kept={n_train_pairs_after_filter}/{n_train_pairs_before_filter} "
            f"filtered={n_train_pairs_filtered} "
            f"all_min={train_step_norm_min_all:.3e} all_mean={train_step_norm_mean_all:.3e} "
            f"kept_min={train_step_norm_min_kept:.3e} kept_mean={train_step_norm_mean_kept:.3e}"
        )

        sdf_model = AE.build_autoencoder(
            H=H,
            W=W,
            latent_channels=SDF_AE_LATENT_CHANNELS,
            latent_h=SDF_AE_LATENT_H,
            latent_w=SDF_AE_LATENT_W,
            channels=SDF_AE_CHANNELS,
            device=device,
        )

        sdf_model, ae_history, ae_checkpoint_path = AE.load_or_train_autoencoder(
            train_sdf_np=sdf_train_np,
            val_sdf_np=sdf_val_np,
            device=device,
            checkpoint_tag=SDF_AE_CHECKPOINT_TAG,
            force_train=FORCE_TRAIN,
            save_checkpoint=True,
            H=H,
            W=W,
            latent_channels=SDF_AE_LATENT_CHANNELS,
            latent_h=SDF_AE_LATENT_H,
            latent_w=SDF_AE_LATENT_W,
            channels=SDF_AE_CHANNELS,
            epochs=SDF_AE_EPOCHS,
            batch_size=SDF_AE_BATCH_SIZE,
            lr=SDF_AE_LR,
            near_zero_threshold=SDF_AE_NEAR_ZERO_THRESHOLD,
            near_zero_weight=SDF_AE_NEAR_ZERO_WEIGHT,
        )
        save_json(ae_history, metrics_dir / "sdf_ae_history_b.json")

        ae_test_metrics = AE.evaluate_autoencoder(sdf_model, sdf_test_np, device=device)
        ae_test_metrics["checkpoint_path"] = str(ae_checkpoint_path)
        save_json(ae_test_metrics, metrics_dir / "sdf_ae_test_metrics_b.json")

        latent_delta_mean, latent_delta_scale = compute_latent_delta_normalization(
            sdf_model=sdf_model,
            current_sdf_np=train_pair_curr_np,
            next_sdf_np=train_pair_next_np,
            device=device,
            batch_size=SDF_AE_BATCH_SIZE,
        )
        alpha_mean, alpha_scale = compute_alpha_normalization(
            current_conditions_np=train_pair_conditions_np,
            next_conditions_np=train_pair_next_conditions_np,
        )
        latent_delta_scale *= LATENT_DELTA_SCALE_MULTIPLIER
        latent_delta_shift_abs_mean = float(latent_delta_mean.abs().mean().item())
        latent_delta_shift_min = float(latent_delta_mean.min().item())
        latent_delta_shift_max = float(latent_delta_mean.max().item())
        latent_delta_scale_min = float(latent_delta_scale.min().item())
        latent_delta_scale_max = float(latent_delta_scale.max().item())
        print(
            f"\nModel B latent delta normalization: shift_abs_mean={latent_delta_shift_abs_mean:.6e} "
            f"shift_min={latent_delta_shift_min:.6e} "
            f"shift_max={latent_delta_shift_max:.6e} "
            f"scale_min={latent_delta_scale_min:.6e} "
            f"scale_max={latent_delta_scale_max:.6e} "
            f"(multiplier={LATENT_DELTA_SCALE_MULTIPLIER:.3f})"
        )
        alpha_shift_mean = float(alpha_mean.view(-1)[0].item())
        alpha_scale_value = float(alpha_scale.view(-1)[0].item())
        print(
            f"Model B alpha normalization: shift={alpha_shift_mean:.6e} "
            f"scale={alpha_scale_value:.6e}"
        )

        train_dataset = TrajectoryStepDataset(
            train_pair_curr_np,
            train_pair_next_np,
            train_pair_conditions_np,
            train_pair_next_conditions_np,
        )
        val_dataset = TrajectoryStepDataset(
            val_trajectory["pair_curr_sdf_np"],
            val_trajectory["pair_next_sdf_np"],
            val_trajectory["pair_conditions_np"],
            val_trajectory["pair_next_conditions_np"],
        )
        test_dataset = TrajectoryStepDataset(
            test_trajectory["pair_curr_sdf_np"],
            test_trajectory["pair_next_sdf_np"],
            test_trajectory["pair_conditions_np"],
            test_trajectory["pair_next_conditions_np"],
        )

        #train loader with the three elements (x_t,x_{t+1},condition)
        train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, drop_last=len(train_dataset) >= BATCH_SIZE)
        val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False, drop_last=False)
        test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False, drop_last=False)

        unet = unet2D_a.SpatialLatentUNetAoAInit_a_new(
            latent_channels=SDF_AE_LATENT_CHANNELS,
            c_dim=train_trajectory["pair_conditions_np"].shape[1] + train_trajectory["pair_next_conditions_np"].shape[1],
            hid_dim=64,
            time_dim=64,
            cond_dim=32,
        ).to(device)

        sampler = sampler2D_a.SpatialSampler_AoA_a_new(
            T=T,
            start_x=1e-4,
            end_x=2e-2,
            start_alpha=1e-5,
            end_alpha=1.5e-3,
            device=device,
        )

        history = train_or_load_model_b(
            unet=unet,
            sampler=sampler,
            train_loader=train_loader,
            val_loader=val_loader,
            checkpoint_path=checkpoint_dir / f"model_b_unet_{MODEL_B_CHECKPOINT_TAG}.pt",
            history_path=checkpoint_dir / f"model_b_unet_history_{MODEL_B_CHECKPOINT_TAG}.json",
            device=device,
            T=T,
            num_epochs=EPOCHS,
            lr=LR,
            sdf_model=sdf_model,
            latent_delta_scale=latent_delta_scale,
            latent_delta_mean=latent_delta_mean,
            alpha_scale=alpha_scale,
            alpha_mean=alpha_mean,
        )

        save_json(history, metrics_dir / "training_history_b.json")

        test_metrics = test_evaluation_b(
            unet,
            sampler,
            sdf_model,
            test_loader,
            device,
            T,
            latent_delta_scale,
            latent_delta_mean=latent_delta_mean,
            alpha_scale=alpha_scale,
            alpha_mean=alpha_mean,
            disable_alpha=DISABLE_ALPHA_BRANCH,
        )
        test_metrics["step_scale"] = STEP_SCALE
        test_metrics["delta_scale_min"] = latent_delta_scale_min
        test_metrics["delta_scale_max"] = latent_delta_scale_max
        test_metrics["delta_shift_abs_mean"] = latent_delta_shift_abs_mean
        test_metrics["delta_shift_min"] = latent_delta_shift_min
        test_metrics["delta_shift_max"] = latent_delta_shift_max
        save_json(test_metrics, metrics_dir / "test_noise_metrics_b.json")
        print(
            "Model B test noise metrics: "
            f"total={test_metrics['test_total_loss']:.6e}, "
            f"x={test_metrics['test_x_loss']:.6e}, "
            f"alpha={test_metrics['test_alpha_loss']:.6e}, "
            f"delta_z={test_metrics.get('test_delta_z_loss', float('nan')):.6e}"
        )

        if SAVE_TRAINING_PLOTS:
            plot_training_curves(history, test_metrics["test_total_loss"], plot_dir, filename="train_val_test_log_b.png")

        def latent_iterative_optimizer(**kwargs):
            return run_iterative_optimization_b(sdf_model=sdf_model, **kwargs)

        block_a_metrics, rows = evaluate_block_a_b(
            unet=unet,
            sampler=sampler,
            init_sdf_np=test_trajectory["case_init_sdf_np"],
            first_next_sdf_np=test_trajectory["case_first_next_sdf_np"],
            final_sdf_np=test_trajectory["case_final_sdf_np"],
            c_np=test_trajectory["case_conditions_np"],
            final_c_np=test_trajectory["case_final_conditions_np"],
            inference_steps_np=test_trajectory["case_inference_steps_np"],
            device=device,
            spec=spec,
            sdf_to_airfoil_points_xy=sdf_to_airfoil_points_xy,
            iterative_optimizer=latent_iterative_optimizer,
            step_scale=STEP_SCALE,
            max_inference_steps=MAX_INFERENCE_STEPS,
            step_stop_threshold=STEP_STOP_THRESHOLD,
            step_compression=STEP_COMPRESSION,
            step_clip=STEP_CLIP,
            batch_size=BATCH_SIZE,
            delta_scale=latent_delta_scale,
            delta_shift=latent_delta_mean,
            alpha_scale=alpha_scale,
            alpha_shift=alpha_mean,
            disable_alpha=DISABLE_ALPHA_BRANCH,
        )
        save_json(block_a_metrics, metrics_dir / "block_a_reconstruction_shape_metrics_b.json")
        save_json(block_a_metrics, metrics_dir / "generation_metrics_b.json")
        save_rows_to_csv(rows, metrics_dir / "block_a_airfoil_statistics_per_sample_b.csv")
        print(
            "Model B generation metrics: "
            f"sdf_mse={block_a_metrics['sdf_mse']:.6e}, "
            f"step_mse={block_a_metrics['step_mse']:.6e}, "
            f"closer_than_init={block_a_metrics['gen_closer_than_init_rate']:.3f}, "
            f"delta_norm_ratio_mean={block_a_metrics.get('delta_z_norm_ratio_mean', float('nan')):.3f}"
        )

        analysis_case_idx = None
        analysis_case_num = None
        analysis_pair_idx = None
        analysis_slice_curr = None
        analysis_slice_next = None
        if ANALYSIS_SAMPLE_IDX is not None and len(test_trajectory["case_init_sdf_np"]) > 0:
            case_count = len(test_trajectory["case_init_sdf_np"])
            analysis_case_idx = max(0, min(int(ANALYSIS_SAMPLE_IDX), case_count - 1))
            analysis_case_num = int(test_trajectory["case_nums_np"][analysis_case_idx])
            analysis_pair_idx = int(test_trajectory["case_first_pair_idx_np"][analysis_case_idx])
            analysis_slice_curr = int(test_trajectory["pair_slice_curr_np"][analysis_pair_idx])
            analysis_slice_next = int(test_trajectory["pair_slice_next_np"][analysis_pair_idx])
        if analysis_case_idx is not None:
            print(
                "Model B analysis sample: "
                f"case_idx={analysis_case_idx}, case_num={analysis_case_num}, "
                f"pair_idx={analysis_pair_idx}, slice_curr={analysis_slice_curr}, slice_next={analysis_slice_next}"
            )
            with torch.no_grad():
                x_curr_analysis = torch.from_numpy(
                    np.asarray(test_trajectory["case_init_sdf_np"][analysis_case_idx:analysis_case_idx + 1], dtype=np.float32)
                ).to(device).float()
                x_next_analysis = torch.from_numpy(
                    np.asarray(test_trajectory["case_first_next_sdf_np"][analysis_case_idx:analysis_case_idx + 1], dtype=np.float32)
                ).to(device).float()
                c_analysis = torch.from_numpy(
                    np.asarray(test_trajectory["case_conditions_np"][analysis_case_idx:analysis_case_idx + 1], dtype=np.float32)
                ).to(device).float()
                c_next_analysis = torch.from_numpy(
                    np.asarray(test_trajectory["case_final_conditions_np"][analysis_case_idx:analysis_case_idx + 1], dtype=np.float32)
                ).to(device).float()
                if torch.is_tensor(latent_delta_mean):
                    latent_delta_mean_analysis = latent_delta_mean.to(device=device, dtype=torch.float32)
                else:
                    latent_delta_mean_analysis = torch.tensor(latent_delta_mean, device=device, dtype=torch.float32)
                if torch.is_tensor(latent_delta_scale):
                    latent_delta_scale_analysis = latent_delta_scale.to(device=device, dtype=torch.float32)
                else:
                    latent_delta_scale_analysis = torch.tensor(latent_delta_scale, device=device, dtype=torch.float32)
                if torch.is_tensor(alpha_mean):
                    alpha_mean_analysis = alpha_mean.to(device=device, dtype=torch.float32).view(1, 1)
                else:
                    alpha_mean_analysis = torch.tensor(alpha_mean, device=device, dtype=torch.float32).view(1, 1)
                if torch.is_tensor(alpha_scale):
                    alpha_scale_analysis = alpha_scale.to(device=device, dtype=torch.float32).view(1, 1)
                else:
                    alpha_scale_analysis = torch.tensor(alpha_scale, device=device, dtype=torch.float32).view(1, 1)
                c_analysis_norm = normalize_condition_alpha(c_analysis, alpha_mean_analysis, alpha_scale_analysis)
                c_next_analysis_norm = normalize_condition_alpha(c_next_analysis, alpha_mean_analysis, alpha_scale_analysis)
                z_curr_analysis = sdf_model.encode_sdf(x_curr_analysis)
                z_next_analysis = sdf_model.encode_sdf(x_next_analysis)
                delta_z_true_norm = ((z_next_analysis - z_curr_analysis) - latent_delta_mean_analysis) / latent_delta_scale_analysis
                delta_z_sampled_norm, alpha_analysis_norm, analysis_debug = sample_delta_transition_b(
                    unet=unet,
                    sampler=sampler,
                    z_curr=z_curr_analysis,
                    c_transition=build_transition_conditions(c_analysis_norm, c_next_analysis_norm),
                    alpha_start=c_next_analysis_norm[:, 3:4],
                    disable_alpha=DISABLE_ALPHA_BRANCH,
                )
                if DISABLE_ALPHA_BRANCH:
                    alpha_analysis = torch.zeros_like(c_next_analysis[:, 3:4])
                else:
                    alpha_analysis = denormalize_alpha_tensor(alpha_analysis_norm.view(-1, 1), alpha_mean_analysis, alpha_scale_analysis)
                delta_z_sampled = delta_z_sampled_norm * latent_delta_scale_analysis + latent_delta_mean_analysis
                z_next_sampled = z_curr_analysis + STEP_SCALE * delta_z_sampled
                x_next_sampled, _, _ = sdf_model.decode_z(z_next_sampled)
                print(
                    "Model B sampling debug: "
                    f"t={analysis_debug['t_index']}, "
                    f"zc_det={analysis_debug['z_curr_norm']:.6e}, "
                    f"zc={torch.norm(z_curr_analysis).item():.6e}, "
                    f"zn={torch.norm(z_next_analysis).item():.6e}, "
                    f"dz_true_raw={torch.norm(z_next_analysis - z_curr_analysis).item():.6e}, "
                    f"dz_true_norm={torch.norm(delta_z_true_norm).item():.6e}, "
                    f"dz_shift_abs_mean={latent_delta_shift_abs_mean:.6e}, "
                    f"alpha_target={c_next_analysis[:, 3:4].view(-1)[0].item():.6f}, "
                    f"alpha_target_norm={analysis_debug.get('alpha_target_norm', float('nan')):.6e}, "
                    f"dz_noisy_norm={analysis_debug['delta_noisy_norm']:.6e}, "
                    f"dz_noise_pred={analysis_debug['delta_noise_pred_norm']:.6e}, "
                    f"dz_sampled_norm={torch.norm(delta_z_sampled_norm).item():.6e}, "
                    f"dz_sampled_raw={torch.norm(delta_z_sampled).item():.6e}, "
                    f"dz_abs_mean={analysis_debug['delta_pred_abs_mean']:.6e}, "
                    f"dz_abs_max={analysis_debug['delta_pred_abs_max']:.6e}, "
                    f"true_sdf_step={torch.norm(x_next_analysis - x_curr_analysis).item():.6e}, "
                    f"pred_sdf_step={torch.norm(x_next_sampled - x_curr_analysis).item():.6e}, "
                    f"alpha_noisy_norm={analysis_debug['alpha_noisy_norm']:.6e}, "
                    f"alpha_noise_pred={analysis_debug['alpha_noise_pred_norm']:.6e}, "
                    f"alpha_pred_norm={analysis_debug['alpha_pred_norm']:.6e}, "
                    f"alpha_pred_mean={analysis_debug['alpha_pred_mean']:.6f}, "
                    f"alpha_sampled={alpha_analysis.view(-1)[0].item():.6f}"
                )
                _, _, _, _, rollout_debug = run_iterative_optimization_b(
                    model=unet,
                    sampler=sampler,
                    sdf_model=sdf_model,
                    x_seed=x_curr_analysis,
                    c=c_analysis,
                    c_next=c_next_analysis,
                    step_scale=STEP_SCALE,
                    max_steps=min(5, MAX_INFERENCE_STEPS),
                    stop_threshold=STEP_STOP_THRESHOLD,
                    step_clip=STEP_CLIP,
                    delta_scale=latent_delta_scale,
                    delta_shift=latent_delta_mean,
                    alpha_scale=alpha_scale,
                    alpha_shift=alpha_mean,
                    return_debug=True,
                )
                for step_info in rollout_debug:
                    print(
                        "Model B rollout debug: "
                        f"step={step_info['step']}, "
                        f"z_curr={step_info['z_curr_norm']:.6e}, "
                        f"dz={step_info['delta_pred_norm']:.6e}, "
                        f"dz_mean={step_info['delta_pred_abs_mean']:.6e}, "
                        f"dz_max={step_info['delta_pred_abs_max']:.6e}, "
                        f"z_step={step_info['z_step_norm']:.6e}, "
                        f"x_step={step_info['x_step_norm']:.6e}, "
                        f"alpha_curr={step_info['alpha_curr']:.6f}, "
                        f"alpha_next={step_info['alpha_next']:.6f}"
                    )

        if SAVE_DIFFUSION_PLOTS and len(test_dataset) > 0:
            plot_sdf_autoencoder_reconstructions(
                sdf_batch=sdf_test_np,
                sdf_model=sdf_model,
                spec=spec,
                sdf_to_airfoil_points_xy=sdf_to_airfoil_points_xy,
                plot_dir=plot_dir,
                device=device,
                filename="sdf_ae_reconstructions_b.png",
                seed=SEED,
            )

            plot_forward_diffusion_b(
                current_sdf=test_trajectory["pair_curr_sdf_np"],
                next_sdf=test_trajectory["pair_next_sdf_np"],
                sdf_model=sdf_model,
                sampler=sampler,
                spec=spec,
                sdf_to_airfoil_points_xy=sdf_to_airfoil_points_xy,
                plot_dir=plot_dir,
                device=device,
                filename="forward_diffusion_sdf_b.png",
                idx=analysis_pair_idx if analysis_pair_idx is not None else FORWARD_PLOT_IDX,
                delta_scale=latent_delta_scale,
                delta_shift=latent_delta_mean,
            )

            plot_idx = analysis_case_idx if analysis_case_idx is not None else max(
                0,
                min(FORWARD_PLOT_IDX, len(test_trajectory["case_init_sdf_np"]) - 1),
            )
            x_curr_example = torch.from_numpy(np.asarray(test_trajectory["case_init_sdf_np"][plot_idx:plot_idx + 1], dtype=np.float32)).to(device).float()
            x_next_example = torch.from_numpy(np.asarray(test_trajectory["case_first_next_sdf_np"][plot_idx:plot_idx + 1], dtype=np.float32)).to(device).float()
            c_example = torch.from_numpy(np.asarray(test_trajectory["case_conditions_np"][plot_idx:plot_idx + 1], dtype=np.float32)).to(device).float()
            c_next_example = torch.from_numpy(np.asarray(test_trajectory["case_final_conditions_np"][plot_idx:plot_idx + 1], dtype=np.float32)).to(device).float()
            plot_reverse_diffusion_b(
                x_curr=x_curr_example,
                x_next_true=x_next_example,
                c_tensor=build_transition_conditions(c_example, c_next_example),
                sdf_model=sdf_model,
                sampler=sampler,
                unet=unet,
                spec=spec,
                sdf_to_airfoil_points_xy=sdf_to_airfoil_points_xy,
                step_scale=STEP_SCALE,
                plot_dir=plot_dir,
                filename="reverse_diffusion_sdf_b.png",
                step_clip=STEP_CLIP,
                delta_scale=latent_delta_scale,
                delta_shift=latent_delta_mean,
                disable_alpha=DISABLE_ALPHA_BRANCH,
            )

            plot_true_vs_generated_airfoils_b(
                init_sdf=test_trajectory["case_init_sdf_np"],
                opt_sdf=test_trajectory["case_final_sdf_np"],
                c_test=test_trajectory["case_conditions_np"],
                c_true=test_trajectory["case_final_conditions_np"],
                sdf_model=sdf_model,
                sampler=sampler,
                unet=unet,
                spec=spec,
                sdf_to_airfoil_points_xy=sdf_to_airfoil_points_xy,
                plot_dir=plot_dir,
                device=device,
                filename="true_vs_generated_airfoils_b.png",
                iterative_optimizer=latent_iterative_optimizer,
                step_scale=STEP_SCALE,
                max_steps=MAX_INFERENCE_STEPS,
                stop_threshold=STEP_STOP_THRESHOLD,
                step_clip=STEP_CLIP,
                n_samples=1 if ANALYSIS_SAMPLE_IDX is not None else 4,
                seed=SEED,
                delta_scale=latent_delta_scale,
                delta_shift=latent_delta_mean,
                alpha_scale=alpha_scale,
                alpha_shift=alpha_mean,
                disable_alpha=DISABLE_ALPHA_BRANCH,
                intermediate_steps=(),
                selected_indices=[analysis_case_idx] if analysis_case_idx is not None else None,
            )

            chain_pair_count = len(test_trajectory["pair_curr_sdf_np"])
            if chain_pair_count > 0:
                if analysis_pair_idx is not None:
                    chain_indices = [analysis_pair_idx]
                else:
                    candidate_idx = [0, chain_pair_count // 2, chain_pair_count - 1]
                    chain_indices = []
                    for idx_val in candidate_idx:
                        idx_i = max(0, min(int(idx_val), chain_pair_count - 1))
                        if idx_i not in chain_indices:
                            chain_indices.append(idx_i)
                for chain_idx in chain_indices:
                    plot_step_debug_b(
                        current_sdf=test_trajectory["pair_curr_sdf_np"],
                        next_sdf=test_trajectory["pair_next_sdf_np"],
                        c_test=np.concatenate(
                            [test_trajectory["pair_conditions_np"], test_trajectory["pair_next_conditions_np"]],
                            axis=1,
                        ),
                        sdf_model=sdf_model,
                        sampler=sampler,
                        unet=unet,
                        spec=spec,
                        sdf_to_airfoil_points_xy=sdf_to_airfoil_points_xy,
                        plot_dir=plot_dir,
                        device=device,
                        filename=f"step_debug_b_idx{chain_idx:03d}.png",
                        idx=chain_idx,
                        step_scale=STEP_SCALE,
                        step_clip=STEP_CLIP,
                        delta_scale=latent_delta_scale,
                        delta_shift=latent_delta_mean,
                        alpha_scale=alpha_scale,
                        alpha_shift=alpha_mean,
                        disable_alpha=DISABLE_ALPHA_BRANCH,
                    )
                    plot_latent_chain_b(
                        current_sdf=test_trajectory["pair_curr_sdf_np"],
                        next_sdf=test_trajectory["pair_next_sdf_np"],
                        c_test=np.concatenate(
                            [test_trajectory["pair_conditions_np"], test_trajectory["pair_next_conditions_np"]],
                            axis=1,
                        ),
                        sdf_model=sdf_model,
                        sampler=sampler,
                        unet=unet,
                        spec=spec,
                        sdf_to_airfoil_points_xy=sdf_to_airfoil_points_xy,
                        plot_dir=plot_dir,
                        device=device,
                        filename=f"latent_chain_b_idx{chain_idx:03d}.png",
                        idx=chain_idx,
                        forward_steps=(0, 30, 150),
                        reverse_steps=(150, 30, 0),
                        delta_scale=latent_delta_scale,
                        delta_shift=latent_delta_mean,
                        alpha_scale=alpha_scale,
                        alpha_shift=alpha_mean,
                        seed=SEED,
                    )

        if ANALYSIS_SAMPLE_IDX is not None:
            analysis_idx = analysis_case_idx if analysis_case_idx is not None else max(0, min(int(ANALYSIS_SAMPLE_IDX), len(rows) - 1))
            analysis_rows = [row for row in rows if int(row.get("sample_index", -1)) == analysis_idx]
            if analysis_rows:
                analysis_row = dict(analysis_rows[0])
                if analysis_case_num is not None:
                    analysis_row["case_num"] = int(analysis_case_num)
                if analysis_pair_idx is not None:
                    analysis_row["pair_index"] = int(analysis_pair_idx)
                if analysis_slice_curr is not None:
                    analysis_row["slice_curr"] = int(analysis_slice_curr)
                if analysis_slice_next is not None:
                    analysis_row["slice_next"] = int(analysis_slice_next)
                save_json(analysis_row, metrics_dir / f"sample_metrics_b_idx{analysis_idx:03d}.json")
                print(
                    "Model B analysis metrics: "
                    f"sdf_mse={analysis_row.get('sdf_mse', float('nan')):.6e}, "
                    f"init_target_mse={analysis_row.get('init_target_sdf_mse_distance', float('nan')):.6e}, "
                    f"delta_true={analysis_row.get('delta_z_true_norm', float('nan')):.6e}, "
                    f"delta_pred={analysis_row.get('delta_z_pred_norm', float('nan')):.6e}, "
                    f"delta_ratio={analysis_row.get('delta_z_norm_ratio', float('nan')):.3f}, "
                    f"alpha_true={analysis_row.get('aoa_true', float('nan')):.3f}, "
                    f"alpha_pred={analysis_row.get('aoa_pred', float('nan')):.3f}"
                )

        save_json({
            "data_dir": str(data_dir),
            "train_fraction": TRAIN_FRACTION,
            "n_train_fraction": n_train_fraction,
            "n_train_pairs_before_filter": n_train_pairs_before_filter,
            "n_train_pairs_after_filter": n_train_pairs_after_filter,
            "n_train_pairs_filtered": n_train_pairs_filtered,
            "cache_train": str(cache_train),
            "cache_val": str(cache_val),
            "cache_test": str(cache_test),
            "n_airfoils_train": int(len(airfoils_train_np)),
            "n_airfoils_val": int(len(airfoils_val_np)),
            "n_airfoils_test": int(len(airfoils_test_np)),
            "n_train_pairs_total": int(train_trajectory["num_pairs"]),
            "n_val_pairs_total": int(val_trajectory["num_pairs"]),
            "n_test_pairs_total": int(test_trajectory["num_pairs"]),
            "n_test_cases_total": int(test_trajectory["num_cases"]),
            "min_train_step_norm": MIN_TRAIN_STEP_NORM,
            "delta_ratio_min_true_norm": DELTA_RATIO_MIN_TRUE_NORM,
            "train_step_norm_min_all": train_step_norm_min_all,
            "train_step_norm_mean_all": train_step_norm_mean_all,
            "train_step_norm_min_kept": train_step_norm_min_kept,
            "train_step_norm_mean_kept": train_step_norm_mean_kept,
            "seed": SEED,
            "step_scale": STEP_SCALE,
            "delta_scale_min": latent_delta_scale_min,
            "delta_scale_max": latent_delta_scale_max,
            "delta_shift_abs_mean": latent_delta_shift_abs_mean,
            "delta_shift_min": latent_delta_shift_min,
            "delta_shift_max": latent_delta_shift_max,
            "alpha_shift": alpha_shift_mean,
            "alpha_scale": alpha_scale_value,
            "latent_delta_scale_multiplier": LATENT_DELTA_SCALE_MULTIPLIER,
            "step_compression": STEP_COMPRESSION,
            "max_inference_steps": MAX_INFERENCE_STEPS,
            "checkpoint_tag": MODEL_B_CHECKPOINT_TAG,
        }, output_dir / "run_metadata.json")
    finally:
        sys.stdout = old_stdout
        sys.stderr = old_stderr
        log_file.close()
