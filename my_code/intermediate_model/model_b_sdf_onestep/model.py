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
from torch.utils.data import DataLoader, Dataset, Subset, WeightedRandomSampler

if __package__:
    from .components import SDF, sampler2D_a, unet2D_a
    from .metrics import evaluate_block_a, test_evaluation
    from .build_metric_summary import write_summary as write_metric_summary
    from .diagnose_conditioning_response import run_conditioning_response_diagnostic
    from .plotting.plotting_a import (
        plot_forward_diffusion_a,
        plot_reverse_diffusion_a,
        plot_sdf_chain_direct_a,
        plot_training_chain_direct_a,
        plot_training_curves,
        plot_true_vs_generated_airfoils_a,
    )
else:
    _THIS_DIR = Path(__file__).resolve().parent
    if str(_THIS_DIR) not in sys.path:
        sys.path.insert(0, str(_THIS_DIR))
    from components import SDF, sampler2D_a, unet2D_a
    from metrics import evaluate_block_a, test_evaluation
    from build_metric_summary import write_summary as write_metric_summary
    from diagnose_conditioning_response import run_conditioning_response_diagnostic
    from plotting.plotting_a import (
        plot_forward_diffusion_a,
        plot_reverse_diffusion_a,
        plot_sdf_chain_direct_a,
        plot_training_chain_direct_a,
        plot_training_curves,
        plot_true_vs_generated_airfoils_a,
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
EPOCHS = 500
LR = 5e-4
H = 64
W = 64
T = 100
CLAMP = 0.10
PAD_X_FRAC = 0.05
PAD_Y_FRAC = 0.10
FORWARD_PLOT_IDX = 222
FORCE_TRAIN = True
SAVE_TRAINING_PLOTS = False
SAVE_DIFFUSION_PLOTS = True
SAVE_DIFFUSION_CHECKPOINT = True

CONDITIONING_MODE = "no_alpha_anywhere"
# With CONDITIONING_MODE = "no_alpha_anywhere" the U-Net sees alpha_in=0 and c[:,3]=0,
# so the alpha_head can never recover alpha_noise from its inputs. Keeping alpha_loss
# active under that mode just adds an untrainable noise term to the gradient. Set both
# weights to 0 when alpha is fully suppressed; raise them again if you switch to a
# conditioning mode that lets alpha information into the network.
ALPHA_LOSS_WEIGHT = 0.0
ALPHA_LOSS_TYPE = "mse"
ALPHA_PENALTY_WEIGHT = 0.0
DELTA_RECON_LOSS_WEIGHT = 1.0
DIRECTION_LOSS_WEIGHT = 1.5   # sweep winner: dir1.5 + cfg1.5 gave best xy_rmse_active (0.01158, -29% vs baseline)
SCALE_LOSS_WEIGHT = 0.5       # sweep winner: scale=0.5 kept (scale=0.1 caused early best_val_epoch=101, unreliable)
SCALE_LOSS_MIN_NORM = 1.0     # min L2 norm of true x_0 (normalized, in [-1,1]) to include a sample in scale loss
                               # active pairs: norm ~2-5, near-zero pairs: norm ~0-0.1
DELTA_WEIGHT_LAMBDA = 5.0     # was 2.0 — stronger emphasis on high-delta pixels
DELTA_WEIGHT_MAX = 50.0       # was 10.0
AIRFOIL_BAND_EPS = 0.03       # slightly wider band (was 0.02)
AIRFOIL_BAND_WEIGHT = 20.0    # was 2.0 — 20× weight inside the narrow SDF band
BAND_ONLY_LOSS = False        # band-only hurt (conditioning collapsed); back to full-grid loss

# Classifier-Free Guidance (CFG)
# During training, c is zeroed with probability CFG_DROP_PROB so the model learns both
# the conditional and unconditional distributions. At inference, guided prediction is:
#   pred_guided = pred_uncond + CFG_GUIDANCE_SCALE * (pred_cond - pred_uncond)
# This pulls the prediction away from the unconditional mean, fixing constant-amplitude collapse.
CFG_DROP_PROB = 0.10          # fraction of training batches where c → zeros
CFG_GUIDANCE_SCALE = 1.5      # sweep winner: cfg=1.5 helps when dir=1.5 (amplifies better-trained direction signal)

# Learning-rate schedule
LR_SCHEDULE = "cosine"        # "cosine" | "none"
LR_MIN_FACTOR = 0.01          # eta_min = LR * LR_MIN_FACTOR for cosine schedule

RUN_TAG = "step5_sdf_crossattn_x0pred_no_alpha_anywhere_mse_aw0_ap0_dr1_dir1p5_T100_endx0p1_lr0p0005_ep1200_wsampler1to1_scale0p5_hid128_cross128_progress_cfg0p1_g1p5_bw20_cosLR_alpha_clcon_areacon_cdval_r0"
MODEL_B_SDF_ONESTEP_CHECKPOINT_TAG = RUN_TAG
A_NEW_START_X = 1e-4
A_NEW_END_X = 1e-1
A_NEW_START_ALPHA = 1e-5
A_NEW_END_ALPHA = 1.5e-3
A_NEW_NOISE_STD_X = 0.1
A_NEW_NOISE_STD_ALPHA = 0.1
DELTA_CLAMP = 2.0 * CLAMP

SDF_CHANNELS = 1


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
    """Pairs of (curr_sdf, next_sdf) for Model B onestep. Naming kept identical to the
    Model A dataset so downstream training/plotting/metrics code is unchanged: `init` is
    `curr`, `target` is `next` for the step prediction task.

    Two constructor styles are supported:
      A) pair-aligned caches (Model A legacy): pass init_sdf_cache_path + target_sdf_cache_path.
      B) full SDF cache + row indices (Model B onestep): pass full_sdf_cache_path +
         curr_idx + next_idx so each trajectory slice is stored only once on disk.
    """

    def __init__(
        self,
        init_airfoils_np: np.ndarray,
        target_airfoils_np: np.ndarray,
        conditions_np: np.ndarray,
        init_sdf_cache_path=None,
        target_sdf_cache_path=None,
        full_sdf_cache_path=None,
        curr_idx=None,
        next_idx=None,
    ):
        self.init_airfoils_np = np.asarray(init_airfoils_np, dtype=np.float32)
        self.target_airfoils_np = np.asarray(target_airfoils_np, dtype=np.float32)
        self.conditions_np = np.asarray(conditions_np, dtype=np.float32)

        self.full_sdf_cache_path = Path(full_sdf_cache_path) if full_sdf_cache_path is not None else None
        self.curr_idx = np.asarray(curr_idx, dtype=np.int64) if curr_idx is not None else None
        self.next_idx = np.asarray(next_idx, dtype=np.int64) if next_idx is not None else None

        self.init_sdf_cache_path = Path(init_sdf_cache_path) if init_sdf_cache_path is not None else None
        self.target_sdf_cache_path = Path(target_sdf_cache_path) if target_sdf_cache_path is not None else None

        if self.full_sdf_cache_path is None and (
            self.init_sdf_cache_path is None or self.target_sdf_cache_path is None
        ):
            raise ValueError(
                "AirfoilPairConditionSDFDataset needs either (init_sdf_cache_path + target_sdf_cache_path) "
                "or (full_sdf_cache_path + curr_idx + next_idx)."
            )
        if self.full_sdf_cache_path is not None and (self.curr_idx is None or self.next_idx is None):
            raise ValueError("full_sdf_cache_path requires curr_idx and next_idx.")

        self._init_sdf_np = None
        self._target_sdf_np = None
        self._full_sdf_np = None

    def _ensure_sdf_open(self):
        if self.full_sdf_cache_path is not None:
            if self._full_sdf_np is None:
                self._full_sdf_np = np.load(self.full_sdf_cache_path, mmap_mode="r")
        else:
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
        if self.full_sdf_cache_path is not None:
            curr_row = int(self.curr_idx[idx])
            next_row = int(self.next_idx[idx])
            init_sdf = torch.from_numpy(np.asarray(self._full_sdf_np[curr_row], dtype=np.float32).copy())
            target_sdf = torch.from_numpy(np.asarray(self._full_sdf_np[next_row], dtype=np.float32).copy())
        else:
            init_sdf = torch.from_numpy(np.asarray(self._init_sdf_np[idx], dtype=np.float32).copy())
            target_sdf = torch.from_numpy(np.asarray(self._target_sdf_np[idx], dtype=np.float32).copy())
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


def compute_alpha_loss(pred: torch.Tensor, target: torch.Tensor, loss_type: str) -> torch.Tensor:
    if loss_type == "huber":
        return F.huber_loss(pred, target, delta=0.25)
    return F.mse_loss(pred, target)


def clamp_raw_sdf_tensor(x: torch.Tensor) -> torch.Tensor:
    return torch.clamp(x, -CLAMP, CLAMP)


def clamp_delta_tensor(x: torch.Tensor) -> torch.Tensor:
    return torch.clamp(x, -DELTA_CLAMP, DELTA_CLAMP)


def normalize_delta01(x: torch.Tensor, delta_clamp: float) -> torch.Tensor:
    return torch.clamp(x / delta_clamp, -1.0, 1.0)


def denormalize_delta01(x_norm: torch.Tensor, delta_clamp: float) -> torch.Tensor:
    return torch.clamp(x_norm, -1.0, 1.0) * delta_clamp


def reconstruct_x0_from_noise(x_t: torch.Tensor, noise_pred: torch.Tensor, alpha_bars_t: torch.Tensor) -> torch.Tensor:
    return (x_t - torch.sqrt(1.0 - alpha_bars_t) * noise_pred) / torch.sqrt(torch.clamp(alpha_bars_t, min=1e-8))


def cosine_direction_loss(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    pred_flat = pred.view(pred.shape[0], -1)
    target_flat = target.view(target.shape[0], -1)
    cosine = F.cosine_similarity(pred_flat, target_flat, dim=1, eps=1e-8)
    return (1.0 - cosine).mean()


def amplitude_scale_loss(pred: torch.Tensor, target: torch.Tensor, min_true_norm: float = 0.5) -> torch.Tensor:
    """Penalise amplitude mismatch: |‖pred‖/‖true‖ - 1| for active samples only."""
    pred_flat = pred.view(pred.shape[0], -1)
    target_flat = target.view(target.shape[0], -1)
    true_norm = target_flat.norm(dim=1)
    active = true_norm > min_true_norm
    if active.sum() == 0:
        return torch.zeros((), device=pred.device, dtype=pred.dtype)
    ratio = pred_flat[active].norm(dim=1) / true_norm[active]
    return (ratio - 1.0).abs().mean()


def build_delta_weight_map(current_sdf_raw: torch.Tensor, delta_true_raw: torch.Tensor) -> torch.Tensor:
    """Emphasize rare active delta pixels and the band around the current airfoil.

    Most delta pixels are ~0, so a plain global MSE is dominated by background and
    encourages conservative near-zero predictions. The weight map combines:
    1. magnitude weighting from |delta_true|
    2. an additional boost near the current airfoil zero-level band
    """
    abs_delta = torch.abs(delta_true_raw)
    mean_abs = abs_delta.mean(dim=(1, 2, 3), keepdim=True).clamp_min(1e-8)
    scale = abs_delta / mean_abs
    airfoil_band = (torch.abs(current_sdf_raw) < AIRFOIL_BAND_EPS).float()
    weights = 1.0 + DELTA_WEIGHT_LAMBDA * scale + AIRFOIL_BAND_WEIGHT * airfoil_band
    return torch.clamp(weights, 1.0, DELTA_WEIGHT_MAX)


def weighted_delta_recon_loss(
    delta_pred_raw: torch.Tensor,
    delta_true_raw: torch.Tensor,
    current_sdf_raw: torch.Tensor,
) -> torch.Tensor:
    weights = build_delta_weight_map(current_sdf_raw, delta_true_raw)
    sq_err = (delta_pred_raw - delta_true_raw) ** 2
    return (sq_err * weights).mean()


def band_pixel_mse(
    pred: torch.Tensor,
    target: torch.Tensor,
    band_mask: torch.Tensor,
) -> torch.Tensor:
    """MSE averaged over band pixels only (not total grid pixels)."""
    n_band = band_mask.sum().clamp_min(1.0)
    return ((pred - target) ** 2 * band_mask).sum() / n_band


def train_ddm_config(wrapper_unet, sampler, train_loader, val_loader, device: str):
    history = {
        "train_total": [],
        "train_latent": [],
        "train_alpha": [],
        "train_delta_recon": [],
        "train_direction": [],
        "train_scale": [],
        "val_total": [],
        "val_latent": [],
        "val_alpha": [],
        "val_delta_recon": [],
        "val_direction": [],
        "val_scale": [],
    }
    opt = torch.optim.Adam(wrapper_unet.parameters(), lr=LR)
    if LR_SCHEDULE == "cosine":
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EPOCHS, eta_min=LR * LR_MIN_FACTOR)
    else:
        scheduler = None
    checkpoint_root = ensure_dir(Path(CHECKPOINT_DIR) / RUN_TAG)
    latest_resume_path = checkpoint_root / "resume_checkpoint_latest.pt"
    best_resume_path = checkpoint_root / "resume_checkpoint_best_val.pt"
    best_val_total = float("inf")
    best_val_epoch = 1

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
        train_delta_recon = 0.0
        train_direction = 0.0
        train_scale = 0.0
        n_train = 0

        for _, _, c_batch, init_sdf_batch, target_sdf_batch in train_loader:
            c_batch = c_batch.to(device).float()
            init_sdf_batch = init_sdf_batch.to(device).float()
            target_sdf_batch = target_sdf_batch.to(device).float()
            x0_cond = init_sdf_batch
            x_0 = normalize_delta01(clamp_delta_tensor(target_sdf_batch - init_sdf_batch), DELTA_CLAMP)
            alpha_0 = c_batch[:, 3:4]

            bs = c_batch.shape[0]
            t = torch.randint(0, T, (bs,), device=device).long()
            x_noisy, x_noise = sampler.schedule_x.forward_diffusion_sample(x_0, t)
            alpha_noisy, alpha_noise = sampler.schedule_alpha.forward_diffusion_sample(alpha_0, t)
            alpha_noisy = alpha_noisy.view(bs, 1)
            alpha_noise = alpha_noise.view(bs, 1)

            # CFG: randomly zero the full condition vector so the model learns the unconditional
            # distribution. At inference, guided prediction = uncond + scale*(cond - uncond).
            c_train = torch.zeros_like(c_batch) if (CFG_DROP_PROB > 0.0 and random.random() < CFG_DROP_PROB) else c_batch
            # x_0-prediction parameterization: the UNet's latent head outputs x_0_pred directly
            # (rather than eps_pred). The alpha branch is unchanged and still predicts alpha noise.
            x0_pred, alpha_noise_pred = wrapper_unet(x_noisy, alpha_noisy, c_train, x0_cond, t)
            x0_pred_clamped = torch.clamp(x0_pred, -1.0, 1.0)
            delta_pred_raw = denormalize_delta01(x0_pred_clamped, DELTA_CLAMP)
            delta_true_raw = denormalize_delta01(x_0, DELTA_CLAMP)
            if BAND_ONLY_LOSS:
                band_mask = (torch.abs(x0_cond) < AIRFOIL_BAND_EPS).float()
                x_0_tgt = x_0 * band_mask
                loss_x = band_pixel_mse(x0_pred, x_0_tgt, band_mask)
                delta_true_band = delta_true_raw * band_mask
                delta_pred_band = delta_pred_raw * band_mask
                loss_delta_recon = band_pixel_mse(delta_pred_band, delta_true_band, band_mask)
                loss_direction = cosine_direction_loss(delta_pred_band, delta_true_band)
            else:
                loss_x = F.mse_loss(x0_pred, x_0)
                loss_delta_recon = weighted_delta_recon_loss(delta_pred_raw, delta_true_raw, x0_cond)
                loss_direction = cosine_direction_loss(delta_pred_raw, delta_true_raw)
            # Scale loss in normalized x_0 space ([-1,1]): active pairs have norm ~2-5,
            # near-zero pairs have norm ~0, so SCALE_LOSS_MIN_NORM=1.0 filters correctly.
            loss_scale = amplitude_scale_loss(x0_pred_clamped, x_0, SCALE_LOSS_MIN_NORM)
            loss_alpha = compute_alpha_loss(alpha_noise_pred, alpha_noise, ALPHA_LOSS_TYPE)
            alpha_penalty = torch.mean(alpha_noise_pred ** 2)
            total_loss = (
                loss_x
                + DELTA_RECON_LOSS_WEIGHT * loss_delta_recon
                + DIRECTION_LOSS_WEIGHT * loss_direction
                + SCALE_LOSS_WEIGHT * loss_scale
                + ALPHA_LOSS_WEIGHT * loss_alpha
                + ALPHA_PENALTY_WEIGHT * alpha_penalty
            )

            opt.zero_grad()
            total_loss.backward()
            torch.nn.utils.clip_grad_norm_(wrapper_unet.parameters(), 1.0)
            opt.step()

            train_total += total_loss.item() * bs
            train_x += loss_x.item() * bs
            train_alpha += loss_alpha.item() * bs
            train_delta_recon += loss_delta_recon.item() * bs
            train_direction += loss_direction.item() * bs
            train_scale += loss_scale.item() * bs
            n_train += bs

        history["train_total"].append(train_total / n_train)
        history["train_latent"].append(train_x / n_train)
        history["train_alpha"].append(train_alpha / n_train)
        history["train_delta_recon"].append(train_delta_recon / n_train)
        history["train_direction"].append(train_direction / n_train)
        history["train_scale"].append(train_scale / n_train)

        # ---- Periodic training-loop diagnostic (every 50 epochs, plus epoch 1) ----
        if epoch == 1 or epoch % 50 == 0 or epoch == EPOCHS:
            wrapper_unet.eval()
            with torch.no_grad():
                for _, _, c_dbg, init_dbg, target_dbg in train_loader:
                    c_dbg = c_dbg.to(device).float()
                    init_dbg = init_dbg.to(device).float()
                    target_dbg = target_dbg.to(device).float()
                    x0_cond_dbg = init_dbg
                    x_0_dbg = normalize_delta01(
                        clamp_delta_tensor(target_dbg - init_dbg), DELTA_CLAMP
                    )
                    bs_dbg = c_dbg.shape[0]
                    alpha_dbg = c_dbg[:, 3:4]

                    # --- tensor stats at t=T/2 ---
                    t_mid = torch.full((bs_dbg,), T // 2, device=device, dtype=torch.long)
                    x_noisy_dbg, _ = sampler.schedule_x.forward_diffusion_sample(x_0_dbg, t_mid)
                    x0_pred_dbg, _ = wrapper_unet(x_noisy_dbg, alpha_dbg, c_dbg, x0_cond_dbg, t_mid)
                    band_mask = x_0_dbg.abs() > 0.05
                    n_band = int(band_mask.sum().item())
                    print(
                        f"\n  [epoch {epoch}/{EPOCHS}] train-batch diagnostic (t=T/2):"
                        f" x_0 RMS={float((x_0_dbg**2).mean().sqrt()):.4e},"
                        f" min/max=({float(x_0_dbg.min()):.4f}/{float(x_0_dbg.max()):.4f}),"
                        f" frac(|x_0|>0.05)={float(band_mask.float().mean()):.4f}"
                    )
                    print(
                        f"    x0_pred RMS={float((x0_pred_dbg**2).mean().sqrt()):.4e},"
                        f" min/max=({float(x0_pred_dbg.min()):.4f}/{float(x0_pred_dbg.max()):.4f}),"
                        f" pred/tgt ratio={float((x0_pred_dbg**2).mean().sqrt() / max(float((x_0_dbg**2).mean().sqrt()), 1e-12)):.4f}"
                    )
                    if n_band > 0:
                        pred_band_rms = float((x0_pred_dbg[band_mask]**2).mean().sqrt())
                        true_band_rms = float((x_0_dbg[band_mask]**2).mean().sqrt())
                        print(
                            f"    band-only (|x_0|>0.05, n={n_band}):"
                            f" x_0 RMS={true_band_rms:.4f}, x0_pred RMS={pred_band_rms:.4f},"
                            f" ratio={pred_band_rms / max(true_band_rms, 1e-12):.4f}"
                        )

                    # --- multi-timestep cosine similarity in raw delta space ---
                    cosine_parts = []
                    for t_val in [T // 10, T // 2, T * 9 // 10]:
                        t_fixed = torch.full((bs_dbg,), t_val, device=device, dtype=torch.long)
                        x_noisy_tv, _ = sampler.schedule_x.forward_diffusion_sample(x_0_dbg, t_fixed)
                        x0_pred_tv, _ = wrapper_unet(x_noisy_tv, alpha_dbg, c_dbg, x0_cond_dbg, t_fixed)
                        dp_tv = denormalize_delta01(torch.clamp(x0_pred_tv, -1.0, 1.0), DELTA_CLAMP)
                        dt_tv = denormalize_delta01(x_0_dbg, DELTA_CLAMP)
                        dp_flat = dp_tv.view(bs_dbg, -1)
                        dt_flat = dt_tv.view(bs_dbg, -1)
                        active_tv = dt_flat.norm(dim=1) > 0.5
                        n_active = int(active_tv.sum().item())
                        if n_active > 0:
                            cos_tv = float(F.cosine_similarity(dp_flat[active_tv], dt_flat[active_tv], dim=1).mean())
                        else:
                            cos_tv = float("nan")
                        cosine_parts.append(f"t={t_val:3d} cos={cos_tv:.3f} active={n_active}/{bs_dbg}")
                    print("    multi-t cosine: " + " | ".join(cosine_parts))

                    # --- raw delta magnitude at t=T/2 ---
                    dp_mid = denormalize_delta01(torch.clamp(x0_pred_dbg, -1.0, 1.0), DELTA_CLAMP)
                    dt_mid = denormalize_delta01(x_0_dbg, DELTA_CLAMP)
                    print(
                        f"    delta raw (t=T/2): true_mean_abs={float(dt_mid.abs().mean()):.4f}"
                        f"  pred_mean_abs={float(dp_mid.abs().mean()):.4f}"
                        f"  true_max={float(dt_mid.abs().max()):.4f}"
                        f"  pred_max={float(dp_mid.abs().max()):.4f}"
                    )
                    pred_norms = dp_mid.view(bs_dbg, -1).norm(dim=1)
                    true_norms = dt_mid.view(bs_dbg, -1).norm(dim=1)
                    pred_cv = float(pred_norms.std() / max(float(pred_norms.mean()), 1e-12))
                    true_cv = float(true_norms.std() / max(float(true_norms.mean()), 1e-12))
                    print(
                        f"    per-sample L2 norm | pred: mean={float(pred_norms.mean()):.4e}"
                        f"  std={float(pred_norms.std()):.4e}  cv={pred_cv:.3f}"
                        f" | true: mean={float(true_norms.mean()):.4e}"
                        f"  std={float(true_norms.std()):.4e}  cv={true_cv:.3f}"
                    )
                    break  # single batch only
            wrapper_unet.train()
        # --------------------------------------------------------------------------

        wrapper_unet.eval()
        val_total = 0.0
        val_x = 0.0
        val_alpha = 0.0
        val_delta_recon = 0.0
        val_direction = 0.0
        val_scale = 0.0
        n_val = 0

        with torch.no_grad():
            for _, _, c_batch, init_sdf_batch, target_sdf_batch in val_loader:
                c_batch = c_batch.to(device).float()
                init_sdf_batch = init_sdf_batch.to(device).float()
                target_sdf_batch = target_sdf_batch.to(device).float()
                x0_cond = init_sdf_batch
                x_0 = normalize_delta01(clamp_delta_tensor(target_sdf_batch - init_sdf_batch), DELTA_CLAMP)
                alpha_0 = c_batch[:, 3:4]

                bs = c_batch.shape[0]
                t = torch.randint(0, T, (bs,), device=device).long()
                x_noisy, x_noise = sampler.schedule_x.forward_diffusion_sample(x_0, t)
                alpha_noisy, alpha_noise = sampler.schedule_alpha.forward_diffusion_sample(alpha_0, t)
                alpha_noisy = alpha_noisy.view(bs, 1)
                alpha_noise = alpha_noise.view(bs, 1)

                x0_pred, alpha_noise_pred = wrapper_unet(x_noisy, alpha_noisy, c_batch, x0_cond, t)
                x0_pred_clamped = torch.clamp(x0_pred, -1.0, 1.0)
                delta_pred_raw = denormalize_delta01(x0_pred_clamped, DELTA_CLAMP)
                delta_true_raw = denormalize_delta01(x_0, DELTA_CLAMP)
                if BAND_ONLY_LOSS:
                    band_mask = (torch.abs(x0_cond) < AIRFOIL_BAND_EPS).float()
                    x_0_tgt = x_0 * band_mask
                    loss_x = band_pixel_mse(x0_pred, x_0_tgt, band_mask)
                    delta_true_band = delta_true_raw * band_mask
                    delta_pred_band = delta_pred_raw * band_mask
                    loss_delta_recon = band_pixel_mse(delta_pred_band, delta_true_band, band_mask)
                    loss_direction = cosine_direction_loss(delta_pred_band, delta_true_band)
                else:
                    loss_x = F.mse_loss(x0_pred, x_0)
                    loss_delta_recon = weighted_delta_recon_loss(delta_pred_raw, delta_true_raw, x0_cond)
                    loss_direction = cosine_direction_loss(delta_pred_raw, delta_true_raw)
                loss_scale = amplitude_scale_loss(x0_pred_clamped, x_0, SCALE_LOSS_MIN_NORM)
                loss_alpha = compute_alpha_loss(alpha_noise_pred, alpha_noise, ALPHA_LOSS_TYPE)
                alpha_penalty = torch.mean(alpha_noise_pred ** 2)
                total_loss = (
                    loss_x
                    + DELTA_RECON_LOSS_WEIGHT * loss_delta_recon
                    + DIRECTION_LOSS_WEIGHT * loss_direction
                    + SCALE_LOSS_WEIGHT * loss_scale
                    + ALPHA_LOSS_WEIGHT * loss_alpha
                    + ALPHA_PENALTY_WEIGHT * alpha_penalty
                )

                val_total += total_loss.item() * bs
                val_x += loss_x.item() * bs
                val_alpha += loss_alpha.item() * bs
                val_delta_recon += loss_delta_recon.item() * bs
                val_direction += loss_direction.item() * bs
                val_scale += loss_scale.item() * bs
                n_val += bs

        history["val_total"].append(val_total / n_val)
        history["val_latent"].append(val_x / n_val)
        history["val_alpha"].append(val_alpha / n_val)
        history["val_delta_recon"].append(val_delta_recon / n_val)
        history["val_direction"].append(val_direction / n_val)
        history["val_scale"].append(val_scale / n_val)

        if epoch == 1 or epoch % 50 == 0 or epoch == EPOCHS:
            current_lr = opt.param_groups[0]["lr"]
            print(
                f"  [epoch {epoch}/{EPOCHS}] LOSS SUMMARY | LR={current_lr:.2e}\n"
                f"    TRAIN | total={history['train_total'][-1]:.4f}"
                f"  mse={history['train_latent'][-1]:.4f}"
                f"  delta_recon={history['train_delta_recon'][-1]:.4f}"
                f"  direction={history['train_direction'][-1]:.4f}"
                f"  scale={history['train_scale'][-1]:.4f}\n"
                f"    VAL   | total={history['val_total'][-1]:.4f}"
                f"  mse={history['val_latent'][-1]:.4f}"
                f"  delta_recon={history['val_delta_recon'][-1]:.4f}"
                f"  direction={history['val_direction'][-1]:.4f}"
                f"  scale={history['val_scale'][-1]:.4f}"
            )

        resume_payload = {
            "epoch": epoch,
            "model_state_dict": wrapper_unet.state_dict(),
            "optimizer_state_dict": opt.state_dict(),
            "config": {
                "conditioning_mode": CONDITIONING_MODE,
                "alpha_loss_type": ALPHA_LOSS_TYPE,
                "alpha_loss_weight": ALPHA_LOSS_WEIGHT,
                "alpha_penalty_weight": ALPHA_PENALTY_WEIGHT,
                "delta_recon_loss_weight": DELTA_RECON_LOSS_WEIGHT,
                "direction_loss_weight": DIRECTION_LOSS_WEIGHT,
                "delta_weight_lambda": DELTA_WEIGHT_LAMBDA,
                "delta_weight_max": DELTA_WEIGHT_MAX,
                "airfoil_band_eps": AIRFOIL_BAND_EPS,
                "airfoil_band_weight": AIRFOIL_BAND_WEIGHT,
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
            best_val_epoch = epoch
            save_torch_payload(resume_payload, best_resume_path)

        if scheduler is not None:
            scheduler.step()

    print()
    print(f"  [training done] best_val_epoch={best_val_epoch}, best_val_total={best_val_total:.4f}")
    return history, opt, best_val_epoch, best_resume_path


def main(prepared):
    script_path = Path(__file__).resolve()
    repo_root = script_path.parents[3]
    data_dir = resolve_data_dir(repo_root, DATA_DIR)
    output_dir = ensure_dir(resolve_path_arg(OUTPUT_DIR, repo_root) if OUTPUT_DIR else repo_root / "outputs" / "Model_B_SDF_onestep")
    checkpoint_dir = ensure_dir(resolve_path_arg(CHECKPOINT_DIR, repo_root) if CHECKPOINT_DIR else repo_root / "my_code" / "checkpoints" / "Model_B_SDF_onestep")
    cache_dir = ensure_dir(resolve_path_arg(CACHE_DIR, repo_root) if CACHE_DIR else repo_root / "my_code" / "cache" / "Model_B_SDF_onestep")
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
                raise RuntimeError("Requested cuda for Model_B_SDF_onestep, but CUDA is not available.")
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
        # Model B onestep cache layout: one full SDF cache per split + per-pair indices.
        # Fall back to Model A layout (separate init/target caches) if those keys are present.
        cache_init_train = prepared.get("full_cache_train") or prepared.get("cache_init_train")
        cache_init_val = prepared.get("full_cache_val") or prepared.get("cache_init_val")
        cache_init_test = prepared.get("full_cache_test") or prepared.get("cache_init_test")
        cache_target_train = prepared.get("full_cache_train") or prepared.get("cache_target_train")
        cache_target_val = prepared.get("full_cache_val") or prepared.get("cache_target_val")
        cache_target_test = prepared.get("full_cache_test") or prepared.get("cache_target_test")
        full_cache_train = prepared.get("full_cache_train")
        full_cache_val = prepared.get("full_cache_val")
        full_cache_test = prepared.get("full_cache_test")
        pair_curr_idx_train = prepared.get("pair_curr_idx_train")
        pair_next_idx_train = prepared.get("pair_next_idx_train")
        pair_curr_idx_val = prepared.get("pair_curr_idx_val")
        pair_next_idx_val = prepared.get("pair_next_idx_val")
        pair_curr_idx_test = prepared.get("pair_curr_idx_test")
        pair_next_idx_test = prepared.get("pair_next_idx_test")
        step_size = prepared.get("step_size")
        pair_counts = prepared.get("pair_counts", {})
        delta_norm_stats = prepared["delta_norm_stats"]
        global DELTA_CLAMP
        DELTA_CLAMP = float(delta_norm_stats["clip_abs"])

        run_label = f"Model_B_SDF_onestep (step_size={step_size})" if step_size is not None else "Model_A_SDF"
        print(
            f"{run_label} delta normalization: "
            f"clip_abs={DELTA_CLAMP:.6e}, "
            f"min={delta_norm_stats['min']:.6e}, "
            f"max={delta_norm_stats['max']:.6e}, "
            f"abs_p99.5={delta_norm_stats['abs_p995']:.6e}"
        )

        save_json(spec_dict, metrics_dir / "sdf_spec_direct_sdf.json")
        save_json(delta_norm_stats, metrics_dir / "delta_norm_stats_direct_sdf.json")
        condition_norm_stats = prepared.get("condition_norm_stats")
        if condition_norm_stats is not None:
            save_json(condition_norm_stats, metrics_dir / "condition_norm_stats_direct_sdf.json")
            print(
                f"{run_label} conditioning z-score: "
                f"names={condition_norm_stats['names']}, "
                f"mean={[f'{x:.4e}' for x in condition_norm_stats['mean']]}, "
                f"std={[f'{x:.4e}' for x in condition_norm_stats['std']]}, "
                f"constant_channel_mask={condition_norm_stats['constant_channel_mask']}"
            )

        def _make_dataset(airfoils_curr, airfoils_next, c, full_cache, curr_idx, next_idx, fallback_init, fallback_target):
            if full_cache is not None and curr_idx is not None and next_idx is not None:
                return AirfoilPairConditionSDFDataset(
                    airfoils_curr,
                    airfoils_next,
                    c,
                    full_sdf_cache_path=full_cache,
                    curr_idx=curr_idx,
                    next_idx=next_idx,
                )
            return AirfoilPairConditionSDFDataset(
                airfoils_curr,
                airfoils_next,
                c,
                init_sdf_cache_path=fallback_init,
                target_sdf_cache_path=fallback_target,
            )

        train_dataset = _make_dataset(
            init_airfoils_train_np, target_airfoils_train_np, c_train_np,
            full_cache_train, pair_curr_idx_train, pair_next_idx_train,
            cache_init_train, cache_target_train,
        )
        val_dataset = _make_dataset(
            init_airfoils_val_np, target_airfoils_val_np, c_val_np,
            full_cache_val, pair_curr_idx_val, pair_next_idx_val,
            cache_init_val, cache_target_val,
        )
        test_dataset = _make_dataset(
            init_airfoils_test_np, target_airfoils_test_np, c_test_np,
            full_cache_test, pair_curr_idx_test, pair_next_idx_test,
            cache_init_test, cache_target_test,
        )

        # ---- Dataset-level sanity check ---------------------------------------
        # Pull a few samples from train and confirm they look like real (curr, next) pairs
        # rather than e.g. (curr, curr) duplicates.
        print("Model_B_SDF_onestep dataset sanity (first 3 train samples after Subset):")
        for sample_pos in range(min(3, len(train_dataset))):
            _, _, c_dbg, curr_sdf_dbg, next_sdf_dbg = train_dataset[sample_pos]
            curr_np = curr_sdf_dbg.detach().cpu().numpy()
            next_np = next_sdf_dbg.detach().cpu().numpy()
            d = next_np - curr_np
            print(
                f"  ds[{sample_pos}]: curr_sdf min/max=({float(curr_np.min()):.4f}/{float(curr_np.max()):.4f}) "
                f"next_sdf min/max=({float(next_np.min()):.4f}/{float(next_np.max()):.4f}) "
                f"|Δ|.max={float(np.max(np.abs(d))):.4e} |Δ|.mean={float(np.mean(np.abs(d))):.4e} "
                f"frac(|Δ|>1e-6)={float(np.mean(np.abs(d) > 1e-6)):.4f}  "
                f"c[z-scored]={[float(x) for x in c_dbg.detach().cpu().numpy()]}"
            )
        if step_size is not None:
            print(
                f"  step_size={step_size}, DELTA_CLAMP={DELTA_CLAMP:.4e}, "
                f"i.e. true Δ is clipped to ±{DELTA_CLAMP:.4e} before normalization to [-1, 1]."
            )
        # ----------------------------------------------------------------------

        n_train_total = len(train_dataset)
        n_train_fraction = int(round(n_train_total * TRAIN_FRACTION / 100.0))
        n_train_fraction = max(1, min(n_train_total, n_train_fraction))
        train_idx_arr = np.random.RandomState(SEED).permutation(n_train_total)[:n_train_fraction]
        train_subset = Subset(train_dataset, train_idx_arr.tolist())

        pair_weights_all = prepared.get("pair_sample_weights_train")
        num_samples_epoch = prepared.get("num_train_samples_per_epoch", n_train_fraction)
        n_active_train = prepared.get("n_active_train", n_train_fraction)

        if pair_weights_all is not None:
            # Weighted sampler: active pairs dominate each epoch, near-zero pairs are drawn
            # proportionally to ZERO_PAIR_SAMPLE_RATIO (set in pipeline.py).
            subset_weights = torch.tensor(
                pair_weights_all[train_idx_arr], dtype=torch.float32
            )
            num_samples_draw = min(num_samples_epoch, len(train_subset))
            train_sampler = WeightedRandomSampler(
                weights=subset_weights,
                num_samples=num_samples_draw,
                replacement=True,
            )
            train_loader = DataLoader(
                train_subset,
                batch_size=BATCH_SIZE,
                sampler=train_sampler,
                drop_last=num_samples_draw >= BATCH_SIZE,
            )
            print(
                f"[train loader] WeightedRandomSampler: {n_train_fraction} pairs in pool, "
                f"{num_samples_draw} drawn/epoch "
                f"(≈{n_active_train} active + {num_samples_draw - n_active_train} near-zero), "
                f"{num_samples_draw // BATCH_SIZE} batches/epoch"
            )
        else:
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

        base_unet = unet2D_a.SpatialLatentUNetAoA_CrossAttn(
            latent_channels=SDF_CHANNELS,
            c_dim=8,  # mach, reynolds, cl_target, alpha_curr, progress, cl_con, area_con, cd_val
            hid_dim=128,
            time_dim=64,
            cond_dim=32,
            cross_dim=128,
        ).to(device)
        unet = ConditioningModeWrapper(base_unet, CONDITIONING_MODE).to(device)

        sampler = sampler2D_a.SpatialSampler_AoA_a_new(
            T=T,
            start_x=A_NEW_START_X,
            end_x=A_NEW_END_X,
            start_alpha=A_NEW_START_ALPHA,
            end_alpha=A_NEW_END_ALPHA,
            noise_std_x=A_NEW_NOISE_STD_X,
            noise_std_alpha=A_NEW_NOISE_STD_ALPHA,
            device=device,
        )

        checkpoint_path = checkpoint_dir / f"model_b_sdf_onestep_unet_{MODEL_B_SDF_ONESTEP_CHECKPOINT_TAG}.pt"
        history_path = checkpoint_dir / f"model_b_sdf_onestep_unet_history_{MODEL_B_SDF_ONESTEP_CHECKPOINT_TAG}.json"

        best_val_epoch_used = None
        if checkpoint_path.exists() and history_path.exists() and not FORCE_TRAIN:
            print(f"Loading local DDM checkpoint: {checkpoint_path}")
            state_dict = torch.load(checkpoint_path, map_location=device, weights_only=False)
            unet.load_state_dict(state_dict)
            history = load_json(history_path) if history_path.exists() else {
                "train_total": [],
                "train_latent": [],
                "train_alpha": [],
                "val_total": [],
                "val_latent": [],
                "val_alpha": [],
            }
            optimizer = None
        else:
            history, optimizer, best_val_epoch_used, best_resume_path_train = train_ddm_config(
                unet, sampler, train_loader, val_loader, device
            )
            # Load best-val checkpoint for evaluation instead of the final (potentially overfit) epoch.
            if best_resume_path_train.exists():
                best_payload = torch.load(best_resume_path_train, map_location=device, weights_only=False)
                unet.load_state_dict(best_payload["model_state_dict"])
                print(
                    f"Evaluation uses best-val checkpoint: epoch {best_val_epoch_used},"
                    f" val_total={min(history['val_total']):.4f}"
                )
            if SAVE_DIFFUSION_CHECKPOINT:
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
                            "delta_recon_loss_weight": DELTA_RECON_LOSS_WEIGHT,
                            "direction_loss_weight": DIRECTION_LOSS_WEIGHT,
                            "delta_weight_lambda": DELTA_WEIGHT_LAMBDA,
                            "delta_weight_max": DELTA_WEIGHT_MAX,
                            "airfoil_band_eps": AIRFOIL_BAND_EPS,
                            "airfoil_band_weight": AIRFOIL_BAND_WEIGHT,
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
                    checkpoint_dir / f"resume_checkpoint_final_{MODEL_B_SDF_ONESTEP_CHECKPOINT_TAG}.pt",
                )
        metrics_dir.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(history).to_csv(metrics_dir / "training_history_direct_sdf.csv", index=False)
        save_json(history, metrics_dir / "training_history_direct_sdf.json")

        test_metrics = test_evaluation(
            unet,
            sampler,
            test_loader,
            device,
            T,
            delta_clamp=DELTA_CLAMP,
            sdf_clamp=CLAMP,
        )
        save_json(test_metrics, metrics_dir / "test_noise_metrics_direct_sdf.json")

        if SAVE_TRAINING_PLOTS:
            history_for_plot = {"train_total": history["train_total"], "val_total": history["val_total"]}
            plot_training_curves(history_for_plot, test_metrics["test_total_loss"], plot_dir, filename="train_val_test_log_direct_sdf.png")

        block_a_metrics, airfoil_stats_df = evaluate_block_a(
            unet=unet,
            sampler=sampler,
            test_loader=test_loader,
            device=device,
            spec=spec,
            sdf_to_airfoil_points_xy=sdf_to_airfoil_points_xy,
            delta_clamp=DELTA_CLAMP,
            guidance_scale=CFG_GUIDANCE_SCALE,
        )
        save_json(block_a_metrics, metrics_dir / "block_a_reconstruction_shape_metrics_direct_sdf.json")
        save_json(block_a_metrics, metrics_dir / "generation_metrics_direct_sdf.json")
        metrics_dir.mkdir(parents=True, exist_ok=True)
        airfoil_stats_df.to_csv(metrics_dir / "block_a_airfoil_statistics_per_sample_direct_sdf.csv", index=False)
        save_json(build_repro_metadata(device), output_dir / "reproducibility.json")
        save_torch_payload(collect_rng_state(device), output_dir / "rng_state_final.pt")

        if SAVE_DIFFUSION_PLOTS:
            # For Model B onestep the on-disk cache is the full SDF cache (one entry per
            # trajectory slice, not per pair). The plotters expect pair-aligned arrays —
            # build them in RAM by indexing the full cache with pair_curr/next_idx.
            def _load_pair_aligned(full_cache, pair_idx, fallback_cache):
                if full_cache is not None and pair_idx is not None:
                    full = np.load(full_cache, mmap_mode="r")
                    return np.asarray(full[pair_idx], dtype=np.float32)
                return np.load(fallback_cache, mmap_mode="r")

            init_sdf_val_for_plot = _load_pair_aligned(full_cache_val, pair_curr_idx_val, cache_init_val)
            target_sdf_val_for_plot = _load_pair_aligned(full_cache_val, pair_next_idx_val, cache_target_val)
            init_sdf_test_for_plot = _load_pair_aligned(full_cache_test, pair_curr_idx_test, cache_init_test)
            target_sdf_test_for_plot = _load_pair_aligned(full_cache_test, pair_next_idx_test, cache_target_test)
            init_sdf_train_for_plot = _load_pair_aligned(full_cache_train, pair_curr_idx_train, cache_init_train)
            target_sdf_train_for_plot = _load_pair_aligned(full_cache_train, pair_next_idx_train, cache_target_train)

            # ---- Plot-array sanity check -----------------------------------------
            # The pair-aligned arrays must match the same pair ordering as c_<split>_np,
            # the per-pair airfoils, and the curr/next idx arrays. We verify by spot-
            # checking that the SDF at position FORWARD_PLOT_IDX in init_sdf_*_for_plot
            # actually equals full_sdf[pair_curr_idx[FORWARD_PLOT_IDX]] for each split.
            def _check_plot_alignment(split: str, full_cache, pair_curr, pair_next, init_arr, target_arr):
                if full_cache is None or pair_curr is None:
                    return
                full = np.load(full_cache, mmap_mode="r")
                n_pairs = int(len(pair_curr))
                if n_pairs == 0:
                    print(f"  [{split} plot align] WARNING: no pairs.")
                    return
                idx = min(FORWARD_PLOT_IDX, n_pairs - 1)
                ref_curr = np.asarray(full[int(pair_curr[idx])], dtype=np.float32)
                ref_next = np.asarray(full[int(pair_next[idx])], dtype=np.float32)
                plot_curr = np.asarray(init_arr[idx], dtype=np.float32)
                plot_next = np.asarray(target_arr[idx], dtype=np.float32)
                curr_err = float(np.max(np.abs(ref_curr - plot_curr)))
                next_err = float(np.max(np.abs(ref_next - plot_next)))
                same_slice = bool(np.array_equal(plot_curr, plot_next))
                print(
                    f"  [{split} plot align] idx={idx} curr_err={curr_err:.4e}, "
                    f"next_err={next_err:.4e}, curr==next? {same_slice}, "
                    f"|Δ|.max={float(np.max(np.abs(plot_next - plot_curr))):.4e}"
                )
                if curr_err > 1e-6 or next_err > 1e-6:
                    print(f"    !! plot array at idx={idx} disagrees with the full cache via pair_idx.")
                if same_slice:
                    print(
                        f"    !! curr_sdf == next_sdf for pair idx={idx} — pair builder produced "
                        "a degenerate pair (no step happened)."
                    )

            _check_plot_alignment(
                "train", full_cache_train, pair_curr_idx_train, pair_next_idx_train,
                init_sdf_train_for_plot, target_sdf_train_for_plot,
            )
            _check_plot_alignment(
                "val", full_cache_val, pair_curr_idx_val, pair_next_idx_val,
                init_sdf_val_for_plot, target_sdf_val_for_plot,
            )
            _check_plot_alignment(
                "test", full_cache_test, pair_curr_idx_test, pair_next_idx_test,
                init_sdf_test_for_plot, target_sdf_test_for_plot,
            )
            # ----------------------------------------------------------------------

            plot_forward_diffusion_a(
                init_sdf_val=init_sdf_val_for_plot,
                target_sdf_val=target_sdf_val_for_plot,
                sampler=sampler,
                spec=spec,
                sdf_to_airfoil_points_xy=sdf_to_airfoil_points_xy,
                plot_dir=sdf_test_plot_dir,
                device=device,
                filename="forward_diffusion_sdf_direct.png",
                delta_clamp=DELTA_CLAMP,
                idx=FORWARD_PLOT_IDX,
            )
            plot_true_vs_generated_airfoils_a(
                init_sdf_test=init_sdf_test_for_plot,
                target_sdf_test=target_sdf_test_for_plot,
                c_test=c_test_np,
                sampler=sampler,
                unet=unet,
                spec=spec,
                sdf_to_airfoil_points_xy=sdf_to_airfoil_points_xy,
                plot_dir=sdf_test_plot_dir,
                device=device,
                filename="true_vs_generated_airfoils_direct_sdf.png",
                delta_clamp=DELTA_CLAMP,
                seed=SEED,
                n_samples=5,
            )
            plot_sdf_chain_direct_a(
                init_sdf=init_sdf_test_for_plot,
                target_sdf=target_sdf_test_for_plot,
                c_test=c_test_np,
                sampler=sampler,
                unet=unet,
                spec=spec,
                sdf_to_airfoil_points_xy=sdf_to_airfoil_points_xy,
                plot_dir=sdf_test_plot_dir,
                device=device,
                filename="sdf_chain_direct_a.png",
                delta_clamp=DELTA_CLAMP,
                idx=min(FORWARD_PLOT_IDX, len(init_sdf_test_for_plot) - 1),
                seed=SEED,
            )
            plot_training_chain_direct_a(
                init_sdf_train=init_sdf_train_for_plot,
                target_sdf_train=target_sdf_train_for_plot,
                c_train=c_train_np,
                sampler=sampler,
                unet=unet,
                spec=spec,
                plot_dir=sdf_test_plot_dir,
                device=device,
                filename="training_chain_direct_a.png",
                delta_clamp=DELTA_CLAMP,
                idx=min(FORWARD_PLOT_IDX, len(init_sdf_train_for_plot) - 1),
                seed=SEED,
            )
            plot_reverse_diffusion_a(
                init_sdf_val=init_sdf_val_for_plot,
                target_sdf_val=target_sdf_val_for_plot,
                c_val=c_val_np,
                sampler=sampler,
                unet=unet,
                spec=spec,
                sdf_to_airfoil_points_xy=sdf_to_airfoil_points_xy,
                plot_dir=sdf_test_plot_dir,
                device=device,
                filename="reverse_diffusion_sdf_direct.png",
                delta_clamp=DELTA_CLAMP,
                idx=FORWARD_PLOT_IDX,
            )

        save_json(
            {
                "data_dir": str(data_dir),
                "train_fraction": TRAIN_FRACTION,
                "n_train_fraction": n_train_fraction,
                "checkpoint_path": str(checkpoint_path),
                "cache_init_train": str(cache_init_train),
                "cache_target_train": str(cache_target_train),
                "cache_init_val": str(cache_init_val),
                "cache_target_val": str(cache_target_val),
                "cache_init_test": str(cache_init_test),
                "cache_target_test": str(cache_target_test),
                "pair_counts": pair_counts,
                "seed": SEED,
                "checkpoint_tag": MODEL_B_SDF_ONESTEP_CHECKPOINT_TAG,
                "representation": "direct_sdf_64x64",
                "training_target": "delta_sdf_next_minus_current",
                "input_shape": [SDF_CHANNELS, H, W],
                "start_x": A_NEW_START_X,
                "end_x": A_NEW_END_X,
                "start_alpha": A_NEW_START_ALPHA,
                "end_alpha": A_NEW_END_ALPHA,
                "noise_std_x": A_NEW_NOISE_STD_X,
                "noise_std_alpha": A_NEW_NOISE_STD_ALPHA,
                "conditioning_mode": CONDITIONING_MODE,
                "alpha_loss_type": ALPHA_LOSS_TYPE,
                "alpha_loss_weight": ALPHA_LOSS_WEIGHT,
                "alpha_penalty_weight": ALPHA_PENALTY_WEIGHT,
                "delta_recon_loss_weight": DELTA_RECON_LOSS_WEIGHT,
                "direction_loss_weight": DIRECTION_LOSS_WEIGHT,
                "delta_weight_lambda": DELTA_WEIGHT_LAMBDA,
                "delta_weight_max": DELTA_WEIGHT_MAX,
                "airfoil_band_eps": AIRFOIL_BAND_EPS,
                "airfoil_band_weight": AIRFOIL_BAND_WEIGHT,
                "delta_clamp": DELTA_CLAMP,
                "delta_normalization": "[-1,1] with train-set global clip",
                "sdf_normalization": "raw sdf in [-CLAMP, CLAMP]",
                "delta_norm_stats_path": str(metrics_dir / "delta_norm_stats_direct_sdf.json"),
                "step_size": int(step_size) if step_size is not None else None,
            },
            output_dir / "run_metadata.json",
        )
        save_json(
            {
                "conditioning_mode": CONDITIONING_MODE,
                "alpha_loss_type": ALPHA_LOSS_TYPE,
                "alpha_loss_weight": ALPHA_LOSS_WEIGHT,
                "alpha_penalty_weight": ALPHA_PENALTY_WEIGHT,
                "delta_recon_loss_weight": DELTA_RECON_LOSS_WEIGHT,
                "direction_loss_weight": DIRECTION_LOSS_WEIGHT,
                "delta_weight_lambda": DELTA_WEIGHT_LAMBDA,
                "delta_weight_max": DELTA_WEIGHT_MAX,
                "airfoil_band_eps": AIRFOIL_BAND_EPS,
                "airfoil_band_weight": AIRFOIL_BAND_WEIGHT,
                "T": T,
                "end_x": A_NEW_END_X,
                "noise_std_x": A_NEW_NOISE_STD_X,
                "noise_std_alpha": A_NEW_NOISE_STD_ALPHA,
                "lr": LR,
                "epochs": EPOCHS,
                "run_tag": RUN_TAG,
                "delta_clamp": DELTA_CLAMP,
            },
            output_dir / "ddm_run_config.json",
        )

        try:
            run_conditioning_response_diagnostic(
                unet=unet,
                sampler=sampler,
                test_loader=test_loader,
                device=device,
                output_dir=Path(output_dir),
                n_samples=8,
                seed=SEED,
            )
        except Exception as exc:
            print(f"WARNING: failed to run conditioning response diagnostic: {exc}")

        try:
            summary_path = write_metric_summary(Path(output_dir))
            print(f"Wrote metric summary: {summary_path}")
        except Exception as exc:
            print(f"WARNING: failed to write metric summary: {exc}")
    finally:
        sys.stdout = old_stdout
        sys.stderr = old_stderr
        log_file.close()
