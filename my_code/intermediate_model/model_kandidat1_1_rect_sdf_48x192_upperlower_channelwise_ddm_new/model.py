
from __future__ import annotations

import json
import random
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
    from .metrics import evaluate_block_a_latent_new, latent_debug_diagnostics, test_evaluation_latent_new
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
    from metrics import evaluate_block_a_latent_new, latent_debug_diagnostics, test_evaluation_latent_new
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
    with open(path, 'w', encoding='utf-8') as f:
        json.dump(obj, f, indent=2)


def load_json(path: Path) -> dict:
    with open(path, 'r', encoding='utf-8') as f:
        return json.load(f)


DATA_DIR = None
OUTPUT_DIR = None
CHECKPOINT_DIR = None
CACHE_DIR = None

TRAIN_FRACTION = 100.0
SEED = 42
BATCH_SIZE = 32
EPOCHS = 200
LR = 4e-4
WEIGHT_DECAY = 1e-5
DDM_HID_DIM = 32
H = 48
W = 192
T = 300
CLAMP = 0.10
PAD_X_FRAC = 0.05
PAD_Y_FRAC = 0.10
FORWARD_PLOT_IDX = 222
FORCE_TRAIN = True
SAVE_TRAINING_PLOTS = False
SAVE_DIFFUSION_PLOTS = True
SAVE_AE_CHECKPOINT = True
SAVE_DIFFUSION_CHECKPOINT = True
DDM_DROPOUT = 0.05
CHANNEL_SEED_OFFSET = 1000

CONDITIONING_MODE = "no_alpha_anywhere"
ALPHA_LOSS_WEIGHT = 0.5
ALPHA_PENALTY_WEIGHT = 0.0
RUN_TAG = "no_alpha_anywhere_aw0p5_ap0p0_T300_endx0p4000_lr4e-4_ep200_upperlower_curve_branch_channelwise_rownorm"
MODEL_A_NEW_CHECKPOINT_TAG = RUN_TAG
A_NEW_START_X = 1e-4
A_NEW_END_X = 4.0e-1
A_NEW_START_ALPHA = 1e-5
A_NEW_END_ALPHA = 1.5e-3

SDF_AE_LATENT_H = 4
SDF_AE_LATENT_W = 48
SDF_AE_LATENT_CHANNELS = 6
SDF_AE_CHANNELS = (16, 32, 64)
SDF_AE_EPOCHS = 120
SDF_AE_BATCH_SIZE = 64
SDF_AE_LR = 1e-3
SDF_AE_GRAD_CLIP = 1.0
SDF_AE_CHECKPOINT_TAG = "48x192_spatial4x48x6_v1_basemse_upperlower_curve_branch"
SDF_AE_NEAR_ZERO_THRESHOLD = 0.010
SDF_AE_NEAR_ZERO_WEIGHT = 0.0
SDF_AE_BRANCH_LOSS_WEIGHT = 0.12
SDF_AE_BRANCH_ROLE_WEIGHTS = {"upper": 1.0, "lower": 1.0, "curvature": 1.35, "global": 0.75}
SOURCE_AE_MODEL_DIRNAME = "model_kandidat1_1_rect_sdf_48x192_upperlower"

CHANNEL_FOCUS_WEIGHTS = [
    [3.0, 1.0, 1.0, 1.0, 1.0, 1.0],
    [1.0, 3.0, 1.0, 1.0, 1.0, 1.0],
    [1.0, 1.0, 3.0, 1.0, 1.0, 1.0],
    [1.0, 1.0, 1.0, 3.0, 1.0, 1.0],
    [1.0, 1.0, 1.0, 1.0, 3.0, 1.0],
    [1.0, 1.0, 1.0, 1.0, 1.0, 3.0],
]
CHANNEL_FOCUS_NAMES = [f"l{i+1}" for i in range(len(CHANNEL_FOCUS_WEIGHTS))]
CHANNEL_FOCUS_END_X = [4.0e-1, 4.0e-1, 4.0e-1, 4.0e-1, 4.0e-1, 4.0e-1]


class AirfoilPairConditionSDFDataset(Dataset):
    def __init__(self, init_airfoils_np, target_airfoils_np, conditions_np, init_sdf_cache_path, target_sdf_cache_path):
        self.init_airfoils_np = np.asarray(init_airfoils_np, dtype=np.float32)
        self.target_airfoils_np = np.asarray(target_airfoils_np, dtype=np.float32)
        self.conditions_np = np.asarray(conditions_np, dtype=np.float32)
        self.init_sdf_cache_path = Path(init_sdf_cache_path)
        self.target_sdf_cache_path = Path(target_sdf_cache_path)
        self._init_sdf_np = None
        self._target_sdf_np = None
    def _ensure_sdf_open(self):
        if self._init_sdf_np is None:
            self._init_sdf_np = np.load(self.init_sdf_cache_path, mmap_mode='r')
        if self._target_sdf_np is None:
            self._target_sdf_np = np.load(self.target_sdf_cache_path, mmap_mode='r')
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


class SpatialLatentUNetAoAInitChannelwise(nn.Module):
    def __init__(
        self,
        latent_channels: int,
        c_dim: int = 4,
        hid_dim: int = 64,
        time_dim: int = 64,
        cond_dim: int = 32,
    ):
        super().__init__()
        self.latent_channels = latent_channels
        self.time_dim = time_dim
        self.cond_dim = cond_dim

        self.c_mlp = nn.Sequential(
            nn.Linear(c_dim, cond_dim),
            nn.GELU(),
            nn.Linear(cond_dim, cond_dim),
            nn.GELU(),
        )
        self.alpha_mlp = nn.Sequential(
            nn.Linear(1, cond_dim),
            nn.GELU(),
            nn.Linear(cond_dim, cond_dim),
            nn.GELU(),
        )
        self.emb_mlp = nn.Sequential(
            nn.Linear(time_dim + cond_dim, hid_dim),
            nn.GELU(),
            nn.Linear(hid_dim, hid_dim),
            nn.GELU(),
        )

        in_ch = 1 + latent_channels + 1 + cond_dim
        block_cond_dim = cond_dim * 2

        self.in_conv = nn.Conv2d(in_ch, hid_dim, kernel_size=3, padding=1)
        self.down1 = unet2D_a.ConditionalResBlock2D(hid_dim, hid_dim, hid_dim, block_cond_dim, dropout_p=DDM_DROPOUT)
        self.pool1 = nn.AvgPool2d(2)
        self.down2 = unet2D_a.ConditionalResBlock2D(hid_dim, hid_dim * 2, hid_dim, block_cond_dim, dropout_p=DDM_DROPOUT)
        self.pool2 = nn.AvgPool2d(2)
        self.mid = unet2D_a.ConditionalResBlock2D(hid_dim * 2, hid_dim * 2, hid_dim, block_cond_dim, dropout_p=DDM_DROPOUT)
        self.dec2 = unet2D_a.ConditionalResBlock2D(hid_dim * 4, hid_dim, hid_dim, block_cond_dim, dropout_p=DDM_DROPOUT)
        self.dec1 = unet2D_a.ConditionalResBlock2D(hid_dim * 2, hid_dim, hid_dim, block_cond_dim, dropout_p=DDM_DROPOUT)

        self.latent_head = nn.Sequential(
            nn.Conv2d(hid_dim, hid_dim, kernel_size=3, padding=1),
            nn.GELU(),
            nn.Conv2d(hid_dim, 1, kernel_size=1),
        )
        self.alpha_head = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(hid_dim, hid_dim // 2),
            nn.GELU(),
            nn.Linear(hid_dim // 2, 1),
        )

    def forward(self, x, alpha, c, x0, t):
        if x.ndim != 4 or x.shape[1] != 1:
            raise ValueError(f"Expected x with shape [B,1,H,W], got {tuple(x.shape)}")
        if x0.ndim != 4 or x0.shape[1] != self.latent_channels:
            raise ValueError(
                f"Expected x0 with shape [B,{self.latent_channels},H,W], got {tuple(x0.shape)}"
            )
        if x.shape[0] != x0.shape[0] or x.shape[-2:] != x0.shape[-2:]:
            raise ValueError(f"x and x0 must align spatially, got {tuple(x.shape)} and {tuple(x0.shape)}")

        bsz, _, h, w = x.shape
        t_emb = unet2D_a.time_embed(t, self.time_dim, device=x.device)
        c_emb = self.c_mlp(c)
        alpha_emb = self.alpha_mlp(alpha.view(bsz, 1))
        cond_vec = torch.cat([c_emb, alpha_emb], dim=1)
        emb = self.emb_mlp(torch.cat([t_emb, c_emb], dim=1))

        alpha_map = alpha.view(bsz, 1, 1, 1).expand(bsz, 1, h, w)
        c_map = c_emb.unsqueeze(-1).unsqueeze(-1).expand(bsz, self.cond_dim, h, w)

        h1 = torch.cat([x, x0, alpha_map, c_map], dim=1)
        h1 = self.in_conv(h1)

        s1 = self.down1(h1, emb, cond_vec)
        h2 = self.pool1(s1)

        s2 = self.down2(h2, emb, cond_vec)
        h3 = self.pool2(s2)

        h3 = self.mid(h3, emb, cond_vec)

        h3 = F.interpolate(h3, size=s2.shape[-2:], mode="nearest")
        h3 = torch.cat([h3, s2], dim=1)
        h3 = self.dec2(h3, emb, cond_vec)

        h3 = F.interpolate(h3, size=s1.shape[-2:], mode="nearest")
        h3 = torch.cat([h3, s1], dim=1)
        h3 = self.dec1(h3, emb, cond_vec)

        latent_noise_pred = self.latent_head(h3)
        alpha_noise_pred = self.alpha_head(h3)
        return latent_noise_pred, alpha_noise_pred


class ChannelwiseConditioningModeWrapper(nn.Module):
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


class ChannelwiseSchedule:
    def __init__(self, schedules: list):
        self.schedules = schedules
        self.alpha_bars = torch.stack([schedule.alpha_bars for schedule in schedules], dim=0)
        self.gammas = torch.stack([schedule.gammas for schedule in schedules], dim=0)
        self.alphas = torch.stack([schedule.alphas for schedule in schedules], dim=0)

    def get(self, vals, t, x_shape):
        if vals.ndim == 1:
            out = vals[t]
            return out.view(-1, *([1] * (len(x_shape) - 1)))
        if vals.ndim != 2:
            raise ValueError(f"Expected vals with ndim 1 or 2, got shape {tuple(vals.shape)}")
        gathered = vals[:, t].transpose(0, 1).contiguous()
        return gathered.view(-1, vals.shape[0], *([1] * (len(x_shape) - 2)))

    def forward_diffusion_sample(self, x0, t):
        xt_parts = []
        noise_parts = []
        for ch, schedule in enumerate(self.schedules):
            xt_ch, noise_ch = schedule.forward_diffusion_sample(x0[:, ch:ch+1], t)
            xt_parts.append(xt_ch)
            noise_parts.append(noise_ch)
        return torch.cat(xt_parts, dim=1), torch.cat(noise_parts, dim=1)


class EnsembleChannelModel(nn.Module):
    def __init__(self, models: list[nn.Module]):
        super().__init__()
        self.models = nn.ModuleList(models)
    def forward(self, x, alpha, c, x0, t):
        latent_preds = []
        alpha_preds = []
        for i, model in enumerate(self.models):
            xi = x[:, i:i+1]
            lp, ap = model(xi, alpha, c, x0, t)
            latent_preds.append(lp)
            alpha_preds.append(ap)
        merged = torch.cat(latent_preds, dim=1)
        alpha_mean = torch.stack(alpha_preds, dim=0).mean(dim=0)
        return merged, alpha_mean


class ChannelwiseSamplerEnsemble:
    def __init__(self, samplers: list):
        if len(samplers) == 0:
            raise ValueError("samplers must not be empty")
        self.samplers = samplers
        self.T = samplers[0].T
        self.device = samplers[0].device
        self.schedule_x = ChannelwiseSchedule([sampler.schedule_x for sampler in samplers])
        self.schedule_alpha = samplers[0].schedule_alpha

    def loss(
        self,
        x_noise,
        x_noise_pred,
        alpha_noise,
        alpha_noise_pred,
        weight_x=1.0,
        weight_alpha=0.25,
        return_components=False,
    ):
        loss_x = F.mse_loss(x_noise_pred, x_noise)
        loss_alpha = F.mse_loss(alpha_noise_pred, alpha_noise)
        total = weight_x * loss_x + weight_alpha * loss_alpha
        if return_components:
            return total, loss_x, loss_alpha
        return total

    @torch.no_grad()
    def sample(
        self,
        model,
        x0_cond,
        c,
        alpha_start=None,
        snapshot_steps=None,
        return_snapshots=False,
        debug=False,
        debug_label="",
        debug_steps=None,
    ):
        batch_size = x0_cond.shape[0]
        device = x0_cond.device
        n_channels = x0_cond.shape[1]

        snapshots = {} if return_snapshots else None
        snapshot_steps = set(snapshot_steps or []) if return_snapshots else set()
        debug_steps = set(debug_steps or []) if debug else set()
        if debug and not debug_steps:
            debug_steps = {self.T - 1, max(0, self.T // 2), max(0, self.T // 5), 0}

        x = torch.randn_like(x0_cond)
        alpha = torch.randn(batch_size, 1, device=device) if alpha_start is None else alpha_start.clone()

        if return_snapshots and (self.T - 1) in snapshot_steps:
            snapshots[self.T - 1] = {"x": x.clone(), "alpha": alpha.clone()}

        for i in reversed(range(self.T)):
            t = torch.full((batch_size,), i, device=device, dtype=torch.long)
            x_noise_pred, alpha_noise_pred = model(x, alpha, c, x0_cond, t)

            x_parts = []
            for ch in range(n_channels):
                schedule = self.samplers[ch].schedule_x
                x_ch = x[:, ch:ch+1]
                pred_ch = x_noise_pred[:, ch:ch+1]
                gamma_t_x = schedule.get(schedule.gammas, t, x_ch.shape)
                alpha_t_x = schedule.get(schedule.alphas, t, x_ch.shape)
                alpha_bar_t_x = schedule.get(schedule.alpha_bars, t, x_ch.shape)
                z_x = torch.randn_like(x_ch) if i > 0 else torch.zeros_like(x_ch)
                x_next = (1.0 / torch.sqrt(alpha_t_x)) * (
                    x_ch - (gamma_t_x / torch.sqrt(1.0 - alpha_bar_t_x)) * pred_ch
                ) + torch.sqrt(gamma_t_x) * z_x
                x_parts.append(x_next)
            x = torch.cat(x_parts, dim=1)

            gamma_t_a = self.schedule_alpha.get(self.schedule_alpha.gammas, t, alpha.shape)
            alpha_t_a = self.schedule_alpha.get(self.schedule_alpha.alphas, t, alpha.shape)
            alpha_bar_t_a = self.schedule_alpha.get(self.schedule_alpha.alpha_bars, t, alpha.shape)
            z_a = torch.randn_like(alpha) if i > 0 else torch.zeros_like(alpha)
            alpha = (1.0 / torch.sqrt(alpha_t_a)) * (
                alpha - (gamma_t_a / torch.sqrt(1.0 - alpha_bar_t_a)) * alpha_noise_pred
            ) + torch.sqrt(gamma_t_a) * z_a

            if return_snapshots and i in snapshot_steps:
                snapshots[i] = {"x": x.clone(), "alpha": alpha.clone()}

        if return_snapshots:
            return x, alpha, snapshots
        return x, alpha


def train_or_load_sdf_autoencoder(sdf_model, train_sdf_np, val_sdf_np, checkpoint_path: Path, history_path: Path, device: str, save_checkpoint: bool = True):
    if checkpoint_path.exists():
        print(f"Loading local AE checkpoint: {checkpoint_path}")
        state_dict = torch.load(checkpoint_path, map_location=device)
        sdf_model.load_state_dict(state_dict)
        history = load_json(history_path) if history_path.exists() else {"train": [], "val": []}
        return sdf_model, history
    history = {"train": [], "val": []}
    sdf_model, history, _ = SDF.SpatialSDFAutoencoder.train_model(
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
        branch_loss_weight=SDF_AE_BRANCH_LOSS_WEIGHT,
        branch_role_weights=SDF_AE_BRANCH_ROLE_WEIGHTS,
    )
    if save_checkpoint:
        torch.save(sdf_model.state_dict(), checkpoint_path)
        save_json(history, history_path)
    return sdf_model, history


def evaluate_sdf_autoencoder(sdf_model, sdf_np, device: str, batch_size: int = 128):
    sdf_model.eval()
    mse_sum = mae_sum = valid_sum = 0.0
    n_items = 0
    with torch.no_grad():
        for start in range(0, len(sdf_np), batch_size):
            end = min(start + batch_size, len(sdf_np))
            batch = torch.from_numpy(np.asarray(sdf_np[start:end], dtype=np.float32)).to(device)
            latent = sdf_model.encode_sdf(batch)
            recon, _, _ = sdf_model.decode_z(latent)
            mse_sum += F.mse_loss(recon, batch, reduction='sum').item()
            mae_sum += F.l1_loss(recon, batch, reduction='sum').item()
            _, valid_mask = SDF.sdf_validity_rate(recon)
            valid_sum += float(valid_mask.float().sum().item())
            n_items += int(batch.shape[0])
    num_values = n_items * int(np.prod(sdf_np.shape[1:]))
    return {"recon_mse": float(mse_sum / num_values), "recon_mae": float(mae_sum / num_values), "recon_valid_sdf_rate": float(valid_sum / n_items), "n_test": int(n_items)}


def compute_latent_channel_stats(sdf_model, sdf_np, device: str, batch_size: int = 128):
    sdf_model.eval()
    sum_c = sumsq_c = None
    count = 0
    with torch.no_grad():
        for start in range(0, len(sdf_np), batch_size):
            end = min(start + batch_size, len(sdf_np))
            batch = torch.from_numpy(np.asarray(sdf_np[start:end], dtype=np.float32)).to(device)
            latent = sdf_model.encode_sdf(batch)
            dims = (0, 3)
            batch_sum = latent.sum(dim=dims)
            batch_sumsq = (latent ** 2).sum(dim=dims)
            batch_count = int(latent.shape[0] * latent.shape[3])
            sum_c = batch_sum if sum_c is None else sum_c + batch_sum
            sumsq_c = batch_sumsq if sumsq_c is None else sumsq_c + batch_sumsq
            count += batch_count
    mean = sum_c / max(1, count)
    var = sumsq_c / max(1, count) - mean ** 2
    std = torch.sqrt(torch.clamp(var, min=1e-8))
    return mean.detach().cpu(), std.detach().cpu()


def attach_latent_channel_stats(sdf_model, mean: torch.Tensor, std: torch.Tensor):
    sdf_model.latent_channel_mean = mean.unsqueeze(0).unsqueeze(-1)
    sdf_model.latent_channel_std = std.unsqueeze(0).unsqueeze(-1)


def normalize_latent_channels(sdf_model, latent: torch.Tensor) -> torch.Tensor:
    mean = getattr(sdf_model, 'latent_channel_mean', None)
    std = getattr(sdf_model, 'latent_channel_std', None)
    if mean is None or std is None:
        return latent
    return (latent - mean.to(latent.device, latent.dtype)) / std.to(latent.device, latent.dtype)


def build_ddm_model(device: str):
    base_unet = SpatialLatentUNetAoAInitChannelwise(
        latent_channels=SDF_AE_LATENT_CHANNELS,
        c_dim=4,
        hid_dim=DDM_HID_DIM,
        time_dim=64,
        cond_dim=32,
    ).to(device)
    return ChannelwiseConditioningModeWrapper(base_unet, CONDITIONING_MODE).to(device)


def train_ddm_config(wrapper_unet, sampler, sdf_model, train_loader, val_loader, device: str, channel_idx: int, focus_name: str):
    history = {
        'train_total': [], 'train_latent': [], 'train_alpha': [],
        'val_total': [], 'val_latent': [], 'val_alpha': [],
    }
    opt = torch.optim.Adam(wrapper_unet.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    for epoch in range(1, EPOCHS + 1):
        wrapper_unet.train()
        train_total = train_x = train_alpha = 0.0
        n_train = 0
        for _, _, c_batch, init_sdf_batch, target_sdf_batch in train_loader:
            c_batch = c_batch.to(device).float()
            init_sdf_batch = init_sdf_batch.to(device).float()
            target_sdf_batch = target_sdf_batch.to(device).float()
            with torch.no_grad():
                x0_cond = normalize_latent_channels(sdf_model, sdf_model.encode_sdf(init_sdf_batch))
                x_0_full = normalize_latent_channels(sdf_model, sdf_model.encode_sdf(target_sdf_batch))
                x_0 = x_0_full[:, channel_idx:channel_idx+1]
            alpha_0 = c_batch[:, 3:4]
            bs = c_batch.shape[0]
            t = torch.randint(0, T, (bs,), device=device).long()
            x_noisy, x_noise = sampler.schedule_x.forward_diffusion_sample(x_0, t)
            alpha_noisy, alpha_noise = sampler.schedule_alpha.forward_diffusion_sample(alpha_0, t)
            alpha_noisy = alpha_noisy.view(bs, 1)
            alpha_noise = alpha_noise.view(bs, 1)
            x_noise_pred, alpha_noise_pred = wrapper_unet(x_noisy, alpha_noisy, c_batch, x0_cond, t)
            loss_x = F.mse_loss(x_noise_pred, x_noise)
            loss_alpha = F.mse_loss(alpha_noise_pred, alpha_noise)
            alpha_penalty = torch.mean(alpha_noise_pred ** 2)
            total_loss = loss_x + ALPHA_LOSS_WEIGHT * loss_alpha + ALPHA_PENALTY_WEIGHT * alpha_penalty
            opt.zero_grad(); total_loss.backward(); torch.nn.utils.clip_grad_norm_(wrapper_unet.parameters(), 1.0); opt.step()
            train_total += total_loss.item() * bs
            train_x += loss_x.item() * bs
            train_alpha += loss_alpha.item() * bs
            n_train += bs
        history['train_total'].append(train_total / n_train)
        history['train_latent'].append(train_x / n_train)
        history['train_alpha'].append(train_alpha / n_train)

        wrapper_unet.eval()
        val_total = val_x = val_alpha = 0.0
        n_val = 0
        with torch.no_grad():
            for _, _, c_batch, init_sdf_batch, target_sdf_batch in val_loader:
                c_batch = c_batch.to(device).float()
                init_sdf_batch = init_sdf_batch.to(device).float()
                target_sdf_batch = target_sdf_batch.to(device).float()
                x0_cond = normalize_latent_channels(sdf_model, sdf_model.encode_sdf(init_sdf_batch))
                x_0_full = normalize_latent_channels(sdf_model, sdf_model.encode_sdf(target_sdf_batch))
                x_0 = x_0_full[:, channel_idx:channel_idx+1]
                alpha_0 = c_batch[:, 3:4]
                bs = c_batch.shape[0]
                t = torch.randint(0, T, (bs,), device=device).long()
                x_noisy, x_noise = sampler.schedule_x.forward_diffusion_sample(x_0, t)
                alpha_noisy, alpha_noise = sampler.schedule_alpha.forward_diffusion_sample(alpha_0, t)
                alpha_noisy = alpha_noisy.view(bs, 1)
                alpha_noise = alpha_noise.view(bs, 1)
                x_noise_pred, alpha_noise_pred = wrapper_unet(x_noisy, alpha_noisy, c_batch, x0_cond, t)
                loss_x = F.mse_loss(x_noise_pred, x_noise)
                loss_alpha = F.mse_loss(alpha_noise_pred, alpha_noise)
                alpha_penalty = torch.mean(alpha_noise_pred ** 2)
                total_loss = loss_x + ALPHA_LOSS_WEIGHT * loss_alpha + ALPHA_PENALTY_WEIGHT * alpha_penalty
                val_total += total_loss.item() * bs
                val_x += loss_x.item() * bs
                val_alpha += loss_alpha.item() * bs
                n_val += bs
        history['val_total'].append(val_total / n_val)
        history['val_latent'].append(val_x / n_val)
        history['val_alpha'].append(val_alpha / n_val)
        if epoch == 1 or epoch % 25 == 0 or epoch == EPOCHS:
            print(f"[DDM:{focus_name}] epoch={epoch:03d}")
            print(f"[DDM:{focus_name}] train_total={history['train_total'][-1]:.4e} val_total={history['val_total'][-1]:.4e} target_channel=l{channel_idx+1}")
    return history


def history_to_csv(history: dict, path: Path):
    ref_len = len(history.get('train_total', []))
    rows = []
    for ep in range(ref_len):
        row = {'epoch': ep + 1}
        for k, v in history.items():
            if isinstance(v, list) and len(v) > ep and np.isscalar(v[ep]):
                row[k] = v[ep]
        rows.append(row)
    pd.DataFrame(rows).to_csv(path, index=False)


def main(prepared):
    script_path = Path(__file__).resolve()
    repo_root = script_path.parents[3]
    output_dir = ensure_dir(Path(OUTPUT_DIR) if OUTPUT_DIR else repo_root / 'outputs' / 'model_kandidat1_1_rect_sdf_48x192_upperlower_channelwise_ddm_new')
    checkpoint_dir = ensure_dir(Path(CHECKPOINT_DIR) if CHECKPOINT_DIR else repo_root / 'my_code' / 'checkpoints' / 'model_kandidat1_1_rect_sdf_48x192_upperlower_channelwise_ddm_new')
    plot_dir = ensure_dir(output_dir / 'plots')
    sdf_test_plot_dir = ensure_dir(plot_dir / 'sdf_test')
    metrics_dir = ensure_dir(output_dir / 'metrics')
    log_path = output_dir / 'run.log'
    log_file = open(log_path, 'w', encoding='utf-8')
    old_stdout, old_stderr = sys.stdout, sys.stderr
    sys.stdout = Tee(sys.__stdout__, log_file)
    sys.stderr = Tee(sys.__stderr__, log_file)
    try:
        set_seed(SEED)
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
        sdf_to_airfoil_points_xy = SDF.sdf_to_airfoil_points_xy
        init_airfoils_train_np = prepared['init_airfoils_train_np']
        target_airfoils_train_np = prepared['target_airfoils_train_np']
        init_airfoils_val_np = prepared['init_airfoils_val_np']
        target_airfoils_val_np = prepared['target_airfoils_val_np']
        init_airfoils_test_np = prepared['init_airfoils_test_np']
        target_airfoils_test_np = prepared['target_airfoils_test_np']
        c_train_np = prepared['c_train_np']; c_val_np = prepared['c_val_np']; c_test_np = prepared['c_test_np']
        spec = prepared['spec']; spec_dict = prepared['spec_dict']
        cache_init_train = prepared['cache_init_train']; cache_target_train = prepared['cache_target_train']
        cache_init_val = prepared['cache_init_val']; cache_target_val = prepared['cache_target_val']
        cache_init_test = prepared['cache_init_test']; cache_target_test = prepared['cache_target_test']
        pair_counts = prepared.get('pair_counts', {})
        save_json(spec_dict, metrics_dir / 'sdf_spec_a_new.json')
        train_dataset = AirfoilPairConditionSDFDataset(init_airfoils_train_np, target_airfoils_train_np, c_train_np, cache_init_train, cache_target_train)
        val_dataset = AirfoilPairConditionSDFDataset(init_airfoils_val_np, target_airfoils_val_np, c_val_np, cache_init_val, cache_target_val)
        test_dataset = AirfoilPairConditionSDFDataset(init_airfoils_test_np, target_airfoils_test_np, c_test_np, cache_init_test, cache_target_test)
        n_train_total = len(train_dataset)
        n_train_fraction = int(round(n_train_total * TRAIN_FRACTION / 100.0))
        n_train_fraction = max(1, min(n_train_total, n_train_fraction))
        train_idx = np.random.RandomState(SEED).permutation(n_train_total)[:n_train_fraction].tolist()
        train_subset = Subset(train_dataset, train_idx)
        train_loader = DataLoader(train_subset, batch_size=BATCH_SIZE, shuffle=True, drop_last=len(train_subset) >= BATCH_SIZE)
        val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False, drop_last=False)
        test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False, drop_last=False)

        sdf_model = SDF.SpatialSDFAutoencoder(H=H, W=W, latent_channels=SDF_AE_LATENT_CHANNELS, latent_h=SDF_AE_LATENT_H, latent_w=SDF_AE_LATENT_W, channels=SDF_AE_CHANNELS).to(device)
        ae_root = ensure_dir(
            repo_root
            / 'my_code'
            / 'checkpoints'
            / SOURCE_AE_MODEL_DIRNAME
            / 'shared_ae'
        )
        ae_checkpoint_path = ae_root / f'sdf_ae_{SDF_AE_CHECKPOINT_TAG}.pt'
        ae_history_path = ae_root / f'sdf_ae_history_{SDF_AE_CHECKPOINT_TAG}.json'
        target_sdf_train_np = np.load(cache_target_train, mmap_mode='r')
        target_sdf_val_np = np.load(cache_target_val, mmap_mode='r')
        target_sdf_test_np = np.load(cache_target_test, mmap_mode='r')
        sdf_model, ae_history = train_or_load_sdf_autoencoder(sdf_model, target_sdf_train_np, target_sdf_val_np, ae_checkpoint_path, ae_history_path, device, save_checkpoint=SAVE_AE_CHECKPOINT)
        save_json(ae_history, metrics_dir / 'sdf_ae_history_a_new.json')
        latent_mean, latent_std = compute_latent_channel_stats(sdf_model, target_sdf_train_np, device=device)
        attach_latent_channel_stats(sdf_model, latent_mean, latent_std)
        save_json({'mean': latent_mean.tolist(), 'std': latent_std.tolist()}, metrics_dir / 'latent_channel_stats_a_new.json')
        ae_test_metrics = evaluate_sdf_autoencoder(sdf_model, target_sdf_test_np, device=device)
        save_json(ae_test_metrics, metrics_dir / 'sdf_ae_test_metrics_a_new.json')

        ddm_models = []
        ddm_histories = {}
        channel_samplers = []
        for channel_idx, focus_name in enumerate(CHANNEL_FOCUS_NAMES):
            channel_seed = SEED + CHANNEL_SEED_OFFSET + channel_idx
            set_seed(channel_seed)
            train_generator = torch.Generator()
            train_generator.manual_seed(channel_seed)
            train_loader = DataLoader(
                train_subset,
                batch_size=BATCH_SIZE,
                shuffle=True,
                drop_last=len(train_subset) >= BATCH_SIZE,
                generator=train_generator,
            )
            channel_end_x = CHANNEL_FOCUS_END_X[channel_idx]
            sampler = sampler2D_a.SpatialSampler_AoA_a_new(
                T=T,
                start_x=A_NEW_START_X,
                end_x=channel_end_x,
                start_alpha=A_NEW_START_ALPHA,
                end_alpha=A_NEW_END_ALPHA,
                device=device,
            )
            wrapper_unet = build_ddm_model(device)
            checkpoint_path = checkpoint_dir / f'model_a_unet_{MODEL_A_NEW_CHECKPOINT_TAG}_{focus_name}.pt'
            history_path = checkpoint_dir / f'model_a_unet_history_{MODEL_A_NEW_CHECKPOINT_TAG}_{focus_name}.json'
            history = train_ddm_config(wrapper_unet, sampler, sdf_model, train_loader, val_loader, device, channel_idx, focus_name)
            ddm_models.append(wrapper_unet)
            ddm_histories[focus_name] = history
            channel_samplers.append(sampler)
            if SAVE_DIFFUSION_CHECKPOINT:
                torch.save(wrapper_unet.state_dict(), checkpoint_path)
                save_json(history, history_path)
            history_to_csv(history, metrics_dir / f'training_history_{focus_name}_a_new.csv')
            save_json(history, metrics_dir / f'training_history_{focus_name}_a_new.json')

        ensemble_unet = EnsembleChannelModel(ddm_models).to(device)
        ensemble_sampler = ChannelwiseSamplerEnsemble(channel_samplers)
        history = ddm_histories[CHANNEL_FOCUS_NAMES[0]]
        test_metrics = test_evaluation_latent_new(ensemble_unet, ensemble_sampler, sdf_model, test_loader, device, T)
        save_json(test_metrics, metrics_dir / 'test_noise_metrics_a_new.json')
        debug_metrics = latent_debug_diagnostics(ensemble_unet, ensemble_sampler, sdf_model, test_loader, device, T)
        save_json(debug_metrics, metrics_dir / 'latent_debug_a_new.json')
        save_json(
            {
                k: {
                    'target_channel': i,
                    'end_x': CHANNEL_FOCUS_END_X[i],
                    'seed': SEED + CHANNEL_SEED_OFFSET + i,
                    'history_json': f'training_history_{k}_a_new.json',
                }
                for i, k in enumerate(CHANNEL_FOCUS_NAMES)
            },
            metrics_dir / 'channelwise_ddm_config_a_new.json',
        )

        if SAVE_TRAINING_PLOTS:
            history_for_plot = {'train_total': history['train_total'], 'val_total': history['val_total']}
            plot_training_curves(history_for_plot, test_metrics['test_total_loss'], plot_dir, filename='train_val_test_log_a_new.png')

        block_a_metrics, airfoil_stats_df = evaluate_block_a_latent_new(ensemble_unet, ensemble_sampler, sdf_model, test_loader, device, spec, sdf_to_airfoil_points_xy)
        save_json(block_a_metrics, metrics_dir / 'block_a_reconstruction_shape_metrics_a_new.json')
        save_json(block_a_metrics, metrics_dir / 'generation_metrics_a_new.json')
        airfoil_stats_df.to_csv(metrics_dir / 'block_a_airfoil_statistics_per_sample_a_new.csv', index=False)

        if SAVE_DIFFUSION_PLOTS:
            init_sdf_val_for_plot = np.load(cache_init_val, mmap_mode='r')
            target_sdf_val_for_plot = np.load(cache_target_val, mmap_mode='r')
            init_sdf_test_for_plot = np.load(cache_init_test, mmap_mode='r')
            target_sdf_test_for_plot = np.load(cache_target_test, mmap_mode='r')
            plot_sdf_autoencoder_reconstructions(target_sdf_test_for_plot, sdf_model, spec, sdf_to_airfoil_points_xy, sdf_test_plot_dir, device, 'sdf_ae_reconstructions_a_new.png', seed=SEED)
            plot_sdf_test_samples(target_sdf_test_for_plot, spec, sdf_to_airfoil_points_xy, sdf_test_plot_dir, n_samples=5, seed=SEED, prefix='target_sdf_test_a_new')
            plot_forward_diffusion_a_new(
                target_sdf_val_for_plot,
                sdf_model,
                ensemble_sampler,
                spec,
                sdf_to_airfoil_points_xy,
                sdf_test_plot_dir,
                device,
                'forward_diffusion_sdf_a_new.png',
                idx=FORWARD_PLOT_IDX,
                snapshot_steps=(0, 50, 150, 250, 300),
            )
            plot_true_vs_generated_airfoils_a_new(init_sdf_test_for_plot, target_sdf_test_for_plot, c_test_np, sdf_model, ensemble_sampler, ensemble_unet, spec, sdf_to_airfoil_points_xy, sdf_test_plot_dir, device, 'true_vs_generated_airfoils_a_new.png', seed=SEED, selected_indices=[108, 67, 139, 119, 42])
            plot_latent_chain_a_new(
                init_airfoils_test_np,
                init_sdf_test_for_plot,
                target_sdf_test_for_plot,
                c_test_np,
                sdf_model,
                ensemble_sampler,
                ensemble_unet,
                spec,
                sdf_to_airfoil_points_xy,
                sdf_test_plot_dir,
                device,
                'latent_chain_a_new.png',
                idx=min(FORWARD_PLOT_IDX, len(init_sdf_test_for_plot)-1),
                forward_steps=(0, 50, 150, 250, 300),
                reverse_steps=(300, 250, 150, 50, 0),
                seed=SEED,
            )
            plot_reverse_diffusion_a_new(
                init_sdf_val_for_plot,
                target_sdf_val_for_plot,
                c_val_np,
                sdf_model,
                ensemble_sampler,
                ensemble_unet,
                spec,
                sdf_to_airfoil_points_xy,
                sdf_test_plot_dir,
                device,
                'reverse_diffusion_sdf_a_new.png',
                idx=FORWARD_PLOT_IDX,
                snapshot_steps=(300, 250, 150, 50, 0),
            )

        save_json({
            'train_fraction': TRAIN_FRACTION,
            'n_train_fraction': n_train_fraction,
            'ae_checkpoint_path': str(ae_checkpoint_path),
            'pair_counts': pair_counts,
            'seed': SEED,
            'checkpoint_tag': MODEL_A_NEW_CHECKPOINT_TAG,
            'latent_shape': [SDF_AE_LATENT_CHANNELS, SDF_AE_LATENT_H, SDF_AE_LATENT_W],
            'start_x': A_NEW_START_X, 'end_x': A_NEW_END_X,
            'start_alpha': A_NEW_START_ALPHA, 'end_alpha': A_NEW_END_ALPHA,
            'conditioning_mode': CONDITIONING_MODE,
            'alpha_loss_weight': ALPHA_LOSS_WEIGHT,
            'alpha_penalty_weight': ALPHA_PENALTY_WEIGHT,
            'channel_focus_names': CHANNEL_FOCUS_NAMES,
            'channel_focus_end_x': CHANNEL_FOCUS_END_X,
            'ddm_dropout': DDM_DROPOUT,
            'ddm_hid_dim': DDM_HID_DIM,
            'weight_decay': WEIGHT_DECAY,
            'channel_seed_offset': CHANNEL_SEED_OFFSET,
            'channelwise_single_output': True,
            'source_ae_model_dirname': SOURCE_AE_MODEL_DIRNAME,
        }, output_dir / 'run_metadata.json')
        save_json({'run_tag': RUN_TAG, 'T': T, 'end_x': A_NEW_END_X, 'epochs': EPOCHS, 'lr': LR}, output_dir / 'ddm_run_config.json')
    finally:
        sys.stdout = old_stdout
        sys.stderr = old_stderr
        log_file.close()
