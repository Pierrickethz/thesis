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
from torch.utils.data import DataLoader, Dataset

try:
    if __package__:
        from ..model_a_newAE import model as bezier_a
        from ..model_a_newAE.ddm.samplers import BaselineSampler_AoA, get_index_from_list
        from ..model_a_newAE.ddm.unets import UNET
        from ..model_a_newAE.metrics import airfoil_statistics, renorm_airfoil, shape_distance
        from .plotting import plot_model_b_loss_history, plot_model_b_step_chain, plot_true_vs_generated
    else:
        raise ImportError
except Exception:
    import importlib.util

    _THIS_DIR = Path(__file__).resolve().parent
    _PARENT = _THIS_DIR.parent
    if str(_PARENT) not in sys.path:
        sys.path.insert(0, str(_PARENT))
    from model_a_newAE import model as bezier_a
    from model_a_newAE.ddm.samplers import BaselineSampler_AoA, get_index_from_list
    from model_a_newAE.ddm.unets import UNET
    from model_a_newAE.metrics import airfoil_statistics, renorm_airfoil, shape_distance
    _plotting_spec = importlib.util.spec_from_file_location("model_b_plotting", _THIS_DIR / "plotting.py")
    _plotting = importlib.util.module_from_spec(_plotting_spec)
    _plotting_spec.loader.exec_module(_plotting)
    plot_model_b_loss_history = _plotting.plot_model_b_loss_history
    plot_model_b_step_chain = _plotting.plot_model_b_step_chain
    plot_true_vs_generated = _plotting.plot_true_vs_generated


DATA_DIR = None
OUTPUT_DIR = None
DEVICE = "auto"

LOADING_AE = True
LOADING_DDM = True
TRAIN_FRACTION = 100.0
SEED = 42
BATCH_SIZE = 32
PLOT_SAMPLE_INDICES = [108, 67, 139, 42, 13]

AE_N_CONTROL_POINTS = 80
AE_UNRESTRICTED = bezier_a.AE_UNRESTRICTED
AE_DECODER_MODE = "piecewise"
AE_RESTRICTED_FREE_CP = 3
AE_N_DATA_POINTS = bezier_a.AE_N_DATA_POINTS
AE_CP_LAYERS = list(bezier_a.AE_CP_LAYERS)
AE_W_LAYERS = list(bezier_a.AE_W_LAYERS)
AE_BATCH_SIZE = bezier_a.AE_BATCH_SIZE
AE_EPOCHS = 2000
AE_REG_FAC = 0.0001
AE_LR_INIT = bezier_a.AE_LR_INIT
AE_USE_SCHEDULER = bezier_a.AE_USE_SCHEDULER
AE_SCHED_T_MAX = 2000
AE_STAT_INTERVAL = bezier_a.AE_STAT_INTERVAL
AE_MODEL_SAVE_INTERVAL = bezier_a.AE_MODEL_SAVE_INTERVAL
AE_W_MIN = bezier_a.AE_W_MIN
AE_W_MULTIPLIER = bezier_a.AE_W_MULTIPLIER
AE_FREE_W_MULTIPLIER = bezier_a.AE_FREE_W_MULTIPLIER
AE_HARD_TIP_FREE_SHOULDERS = getattr(bezier_a, "AE_HARD_TIP_FREE_SHOULDERS", False)
AE_HARD_TIP_DUPLICATE_TIP = getattr(bezier_a, "AE_HARD_TIP_DUPLICATE_TIP", True)
AE_HARD_TIP_USE_NEIGHBOR_GUIDES = getattr(bezier_a, "AE_HARD_TIP_USE_NEIGHBOR_GUIDES", False)
AE_HARD_TIP_NOSE_CAP = getattr(bezier_a, "AE_HARD_TIP_NOSE_CAP", False)
AE_HARD_TIP_FIXED_NOSE_ARC = getattr(bezier_a, "AE_HARD_TIP_FIXED_NOSE_ARC", False)
AE_LOSS_CONFIG = dict(bezier_a.AE_LOSS_CONFIG)

STEP_COMPRESSION = 5
MAX_INFERENCE_STEPS = 80
DELTA_Z_RECON_LOSS_WEIGHT = 1.0
ALPHA_NEXT_LOSS_WEIGHT = 0.1
MIN_TRAIN_STEP_NORM = 0.0

DDM_TRAIN_EPOCHS = 300
DDM_LR = 3e-4
DDM_LOSS_TYPE = "huber"
DDM_HUBER_DELTA = 0.5
DDM_GRAD_CLIP = 1.0
DDM_BATCH_TRAIN = 32
DDM_BATCH_TEST = 32
DDM_DECODED_THICKNESS_WEIGHT = 0.001
DDM_DECODED_THICKNESS_LE_WEIGHT = 2.0
DDM_DECODED_THICKNESS_LE_X = 0.35
DDM_DECODED_FRONT_CONTOUR_WEIGHT = 0.001
DDM_DECODED_FRONT_CONTOUR_X = 0.30
DDM_DECODED_FRONT_CONTOUR_LOWER_WEIGHT = 1.2
DDM_COND_GEOM_CL_GAIN = 1.0
DDM_COND_GEOM_AREA_GAIN = 0.6
DDM_COND_GEOM_PROGRESS_GAIN = 0.8
DDM_COND_GEOM_T_MAX_FRAC = 0.15
DIFFUSION_NOISE_STD = 0.1
STATE_NOISE_AUGMENT_ENABLE = True
STATE_NOISE_AUGMENT_SIGMA_FRAC = 1.0 / 3.0
WARM_START_ENABLE = True
WARM_START_HIDDEN_DIM = 512
WARM_START_LOSS_WEIGHT = 0.01

CONDITION_COLUMN_NAMES_FULL = ["mach", "reynolds", "cl_error_rel", "min_area", "progress"]
CONDITION_PRESET = "full"
CONDITION_PRESETS = {
    "full": ["mach", "reynolds", "cl_error_rel", "min_area", "progress"],
    "mach_cl": ["mach", "cl_error_rel"],
    "mach_cl_min_area": ["mach", "cl_error_rel", "min_area"],
    "mach_cl_min_area_progress": ["mach", "cl_error_rel", "min_area", "progress"],
}
MACH_CONDITION_SCALE = 2.5
CL_TARGET_CONDITION_SCALE = 1.0
USE_CONDITION_DELTAS = True
DELTA_CL_TARGET_CONDITION_SCALE = 1.0
USE_CL_TARGET_SPECIAL_BRANCH = False
USE_RELATIVE_CL_ERROR = True
USE_INITIAL_CASE_CONDITIONS_ONLY = True
CONDITION_NORM_MEAN = None
CONDITION_NORM_STD = None


def _condition_names_for_preset(preset: str):
    if preset not in CONDITION_PRESETS:
        raise ValueError(f"Unknown CONDITION_PRESET '{preset}'. Available: {sorted(CONDITION_PRESETS)}")
    return list(CONDITION_PRESETS[preset])


ACTIVE_CONDITION_NAMES = _condition_names_for_preset(CONDITION_PRESET)
ACTIVE_CONDITION_INDICES = [CONDITION_COLUMN_NAMES_FULL.index(name) for name in ACTIVE_CONDITION_NAMES]
CONDITION_DIM_SINGLE = len(ACTIVE_CONDITION_INDICES)

SAMPLER_CFG = {
    "T": 300,
    "start_x": 1e-4,
    "end_x": 0.02,
    "start_alpha": 1e-5,
    "end_alpha": 0.0015,
    # Forward/reverse epsilon is sampled as eps ~ N(0, DIFFUSION_NOISE_STD^2).
    "noise_std_x": DIFFUSION_NOISE_STD,
    "noise_std_alpha": DIFFUSION_NOISE_STD,
}

UNET_CFG = dict(bezier_a.UNET_CFG)
UNET_CFG.update(
    {
        "c_dim": 3 * CONDITION_DIM_SINGLE if USE_CONDITION_DELTAS else 2 * CONDITION_DIM_SINGLE,
        "latent_channels": 4,
        "N_dim": AE_N_CONTROL_POINTS if AE_UNRESTRICTED else AE_N_CONTROL_POINTS - AE_RESTRICTED_FREE_CP,
        "film_conditioning": False,
        "cross_attention_conditioning": True,
    }
)

LOCAL_ROOT = Path(__file__).resolve().parent
MODEL_A_ROOT = LOCAL_ROOT.parent / "model_a_newAE"
MODEL_ALIAS = "model_b"
SHARED_AE_SOURCE_ALIAS = "model_a_newAE"
AE_CHECKPOINT_DIR = LOCAL_ROOT / "checkpoint_ae"
AE_STATE_PATH = MODEL_A_ROOT / "checkpoint_ae" / "ae_state_dict.pt"
AE_STATS_PATH = MODEL_A_ROOT / "checkpoint_ae" / "ae_stats.pt"
MODEL_A_AE_STATE_PATH = AE_STATE_PATH
MODEL_A_AE_STATS_PATH = AE_STATS_PATH
DDM_CHECKPOINT_DIR = LOCAL_ROOT / "checkpoint_ddm"
DDM_STATE_PATH = None
DDM_STATS_PATH = None


def _variant_suffix() -> str:
    parts = []
    if USE_RELATIVE_CL_ERROR:
        parts.append("clerrrel")
    if USE_CONDITION_DELTAS:
        parts.append("withdelta")
    if DDM_DECODED_THICKNESS_WEIGHT > 0.0 or DDM_DECODED_FRONT_CONTOUR_WEIGHT > 0.0:
        parts.append("geomloss")
    if WARM_START_ENABLE:
        parts.append("warmstart")
    if USE_CL_TARGET_SPECIAL_BRANCH:
        parts.append("clbranch")
    if abs(float(MACH_CONDITION_SCALE) - 1.0) > 1e-8:
        parts.append(f"machx{int(round(float(MACH_CONDITION_SCALE) * 100)):03d}")
    if abs(float(CL_TARGET_CONDITION_SCALE) - 1.0) > 1e-8:
        parts.append(f"clx{int(round(float(CL_TARGET_CONDITION_SCALE) * 100)):03d}")
    if USE_CONDITION_DELTAS and "cl_error_rel" in ACTIVE_CONDITION_NAMES and abs(float(DELTA_CL_TARGET_CONDITION_SCALE) - 1.0) > 1e-8:
        parts.append(f"dclx{int(round(float(DELTA_CL_TARGET_CONDITION_SCALE) * 100)):03d}")
    if USE_INITIAL_CASE_CONDITIONS_ONLY:
        parts.append("initcond")
    if not parts:
        return "base"
    return "_".join(parts)


def _refresh_condition_variant_paths() -> None:
    global DDM_STATE_PATH, DDM_STATS_PATH
    variant_tag = condition_output_tag()
    DDM_STATE_PATH = DDM_CHECKPOINT_DIR / f"ddm_model_b_{variant_tag}_unet_state_dict.pt"
    DDM_STATS_PATH = DDM_CHECKPOINT_DIR / f"ddm_model_b_{variant_tag}_stats.pt"


def _special_condition_indices_for_current_setup():
    if not USE_CL_TARGET_SPECIAL_BRANCH or "cl_error_rel" not in ACTIVE_CONDITION_NAMES:
        return []
    cl_idx = ACTIVE_CONDITION_NAMES.index("cl_error_rel")
    single = CONDITION_DIM_SINGLE
    indices = [cl_idx, single + cl_idx]
    if USE_CONDITION_DELTAS:
        indices.append(2 * single + cl_idx)
    return indices


def set_condition_preset(preset: str) -> None:
    global CONDITION_PRESET, ACTIVE_CONDITION_NAMES, ACTIVE_CONDITION_INDICES, CONDITION_DIM_SINGLE
    CONDITION_PRESET = str(preset)
    ACTIVE_CONDITION_NAMES = _condition_names_for_preset(CONDITION_PRESET)
    ACTIVE_CONDITION_INDICES = [CONDITION_COLUMN_NAMES_FULL.index(name) for name in ACTIVE_CONDITION_NAMES]
    CONDITION_DIM_SINGLE = len(ACTIVE_CONDITION_INDICES)
    UNET_CFG["c_dim"] = 3 * CONDITION_DIM_SINGLE if USE_CONDITION_DELTAS else 2 * CONDITION_DIM_SINGLE
    UNET_CFG["special_condition_indices"] = _special_condition_indices_for_current_setup()
    _refresh_condition_variant_paths()


def condition_output_tag() -> str:
    return f"{CONDITION_PRESET}_{_variant_suffix()}"


UNET_CFG["special_condition_indices"] = _special_condition_indices_for_current_setup()
_refresh_condition_variant_paths()


class BezierStepLatentDataset(Dataset):
    def __init__(self, z_curr, z_next, c_curr, c_next, alpha_curr, alpha_next):
        self.z_curr = np.asarray(z_curr, dtype=np.float32)
        self.z_next = np.asarray(z_next, dtype=np.float32)
        self.c_curr = np.asarray(c_curr, dtype=np.float32)
        self.c_next = np.asarray(c_next, dtype=np.float32)
        self.alpha_curr = np.asarray(alpha_curr, dtype=np.float32).reshape(-1, 1)
        self.alpha_next = np.asarray(alpha_next, dtype=np.float32).reshape(-1, 1)

    def __len__(self):
        return int(self.z_curr.shape[0])

    def __getitem__(self, idx):
        return (
            torch.from_numpy(self.z_curr[idx].copy()),
            torch.from_numpy(self.z_next[idx].copy()),
            torch.from_numpy(self.c_curr[idx].copy()),
            torch.from_numpy(self.c_next[idx].copy()),
            torch.from_numpy(self.alpha_curr[idx].copy()),
            torch.from_numpy(self.alpha_next[idx].copy()),
        )


class WarmStartDeltaPredictor(nn.Module):
    def __init__(self, latent_shape, condition_dim: int, hidden_dim: int = 512):
        super().__init__()
        self.latent_shape = tuple(int(v) for v in latent_shape)
        latent_flat_dim = int(np.prod(self.latent_shape))
        in_dim = latent_flat_dim + int(condition_dim)
        self.backbone = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
        )
        self.delta_head = nn.Linear(hidden_dim, latent_flat_dim)
        self.alpha_head = nn.Linear(hidden_dim, 1)

    def forward(self, z_curr: torch.Tensor, c: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        x = torch.cat([z_curr.flatten(1), c.flatten(1)], dim=1)
        h = self.backbone(x)
        delta = torch.sigmoid(self.delta_head(h)).view(z_curr.shape[0], *self.latent_shape)
        alpha = torch.sigmoid(self.alpha_head(h))
        return delta, alpha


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
    def _json_default(value):
        if isinstance(value, np.ndarray):
            return value.tolist()
        if isinstance(value, (np.floating,)):
            return float(value)
        if isinstance(value, (np.integer,)):
            return int(value)
        if isinstance(value, (np.bool_,)):
            return bool(value)
        raise TypeError(f"Object of type {value.__class__.__name__} is not JSON serializable")

    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, default=_json_default)


def _format_metric_float(value: float):
    if not np.isfinite(value):
        return value
    abs_value = abs(float(value))
    if abs_value != 0.0 and abs_value < 1e-3:
        return f"{float(value):.6e}"
    return value


def format_metrics_for_readability(obj):
    if isinstance(obj, dict):
        return {key: format_metrics_for_readability(value) for key, value in obj.items()}
    if isinstance(obj, list):
        return [format_metrics_for_readability(value) for value in obj]
    if isinstance(obj, tuple):
        return [format_metrics_for_readability(value) for value in obj]
    if isinstance(obj, (float, np.floating)):
        return _format_metric_float(float(obj))
    return obj


def resolve_device() -> str:
    if DEVICE != "auto":
        return DEVICE
    return "cuda" if torch.cuda.is_available() else "cpu"


def normalize_conditions(c_np: np.ndarray) -> np.ndarray:
    c_arr = np.asarray(c_np, dtype=np.float32)
    if CONDITION_NORM_MEAN is None or CONDITION_NORM_STD is None:
        raise RuntimeError("Condition normalization stats are not set. Call set_condition_norm_stats(...) first.")
    c_sel = c_arr[:, np.asarray(ACTIVE_CONDITION_INDICES, dtype=np.int64)]
    mean_sel = np.asarray(CONDITION_NORM_MEAN, dtype=np.float32).reshape(1, -1)
    std_sel = np.asarray(CONDITION_NORM_STD, dtype=np.float32).reshape(1, -1)
    c_norm = ((c_sel - mean_sel) / std_sel).astype(np.float32)
    if "mach" in ACTIVE_CONDITION_NAMES and abs(float(MACH_CONDITION_SCALE) - 1.0) > 1e-8:
        mach_idx = ACTIVE_CONDITION_NAMES.index("mach")
        c_norm[:, mach_idx] *= float(MACH_CONDITION_SCALE)
    if "cl_error_rel" in ACTIVE_CONDITION_NAMES and abs(float(CL_TARGET_CONDITION_SCALE) - 1.0) > 1e-8:
        cl_idx = ACTIVE_CONDITION_NAMES.index("cl_error_rel")
        c_norm[:, cl_idx] *= float(CL_TARGET_CONDITION_SCALE)
    return c_norm


def compute_condition_normalization(c_curr_np, c_next_np):
    curr_sel = np.asarray(c_curr_np, dtype=np.float32)[:, np.asarray(ACTIVE_CONDITION_INDICES, dtype=np.int64)]
    next_sel = np.asarray(c_next_np, dtype=np.float32)[:, np.asarray(ACTIVE_CONDITION_INDICES, dtype=np.int64)]
    all_c = np.concatenate([curr_sel, next_sel], axis=0).astype(np.float32)
    mean = all_c.mean(axis=0).astype(np.float32)
    std = all_c.std(axis=0).astype(np.float32)
    std = np.maximum(std, 1e-6).astype(np.float32)
    return mean, std


def set_condition_norm_stats(mean, std):
    global CONDITION_NORM_MEAN, CONDITION_NORM_STD
    CONDITION_NORM_MEAN = np.asarray(mean, dtype=np.float32).copy()
    CONDITION_NORM_STD = np.maximum(np.asarray(std, dtype=np.float32), 1e-6).copy()


def build_condition_tensor(curr_np: np.ndarray, next_np: np.ndarray) -> np.ndarray:
    curr_arr = np.asarray(curr_np, dtype=np.float32)
    next_arr = np.asarray(next_np, dtype=np.float32)
    if curr_arr.shape != next_arr.shape:
        raise ValueError(f"Condition shape mismatch: curr {curr_arr.shape} vs next {next_arr.shape}")
    if USE_CONDITION_DELTAS:
        delta_arr = (next_arr - curr_arr).astype(np.float32)
        if "cl_error_rel" in ACTIVE_CONDITION_NAMES and abs(float(DELTA_CL_TARGET_CONDITION_SCALE) - 1.0) > 1e-8:
            cl_idx = ACTIVE_CONDITION_NAMES.index("cl_error_rel")
            delta_arr[:, cl_idx] *= float(DELTA_CL_TARGET_CONDITION_SCALE)
        return np.concatenate([curr_arr, next_arr, delta_arr], axis=1).astype(np.float32)
    return np.concatenate([curr_arr, next_arr], axis=1).astype(np.float32)


def denormalize_conditions(c_norm_np: np.ndarray) -> np.ndarray:
    if CONDITION_NORM_MEAN is None or CONDITION_NORM_STD is None:
        raise RuntimeError("Condition normalization stats are not set. Call set_condition_norm_stats(...) first.")
    c_arr = np.asarray(c_norm_np, dtype=np.float32).copy()
    if "mach" in ACTIVE_CONDITION_NAMES and abs(float(MACH_CONDITION_SCALE) - 1.0) > 1e-8:
        mach_idx = ACTIVE_CONDITION_NAMES.index("mach")
        c_arr[:, mach_idx] /= float(MACH_CONDITION_SCALE)
    if "cl_error_rel" in ACTIVE_CONDITION_NAMES and abs(float(CL_TARGET_CONDITION_SCALE) - 1.0) > 1e-8:
        cl_idx = ACTIVE_CONDITION_NAMES.index("cl_error_rel")
        c_arr[:, cl_idx] /= float(CL_TARGET_CONDITION_SCALE)
    mean_sel = np.asarray(CONDITION_NORM_MEAN, dtype=np.float32).reshape(1, -1)
    std_sel = np.asarray(CONDITION_NORM_STD, dtype=np.float32).reshape(1, -1)
    return c_arr * std_sel + mean_sel


def compute_alpha_normalization(alpha_curr_np, alpha_next_np):
    alpha_all = np.concatenate(
        [
            np.asarray(alpha_curr_np, dtype=np.float32).reshape(-1, 1),
            np.asarray(alpha_next_np, dtype=np.float32).reshape(-1, 1),
        ],
        axis=0,
    )
    mean = alpha_all.mean(axis=0).astype(np.float32)
    scale = np.maximum(np.abs(alpha_all - mean.reshape(1, -1)).max(axis=0), 1e-6).astype(np.float32)
    return mean, scale


def normalize_alpha(alpha_np, mean, scale):
    centered = (np.asarray(alpha_np, dtype=np.float32).reshape(-1, 1) - mean.reshape(1, -1)) / scale.reshape(1, -1)
    return np.clip(0.5 * (centered + 1.0), 0.0, 1.0)


def denormalize_alpha(alpha_norm, mean, scale):
    centered = 2.0 * np.asarray(alpha_norm, dtype=np.float32).reshape(-1, 1) - 1.0
    return centered * scale.reshape(1, -1) + mean.reshape(1, -1)


def compute_delta_normalization(z_curr_np, z_next_np):
    delta = np.asarray(z_next_np, dtype=np.float32) - np.asarray(z_curr_np, dtype=np.float32)
    mean = delta.mean(axis=0).astype(np.float32)
    scale = np.maximum(np.abs(delta - mean.reshape(1, *mean.shape)).max(axis=0), 1e-6).astype(np.float32)
    return mean, scale


def normalize_delta(delta_raw, mean, scale):
    centered = (delta_raw - mean) / scale
    return torch.clamp(0.5 * (centered + 1.0), 0.0, 1.0)


def denormalize_delta(delta_norm, mean, scale):
    centered = 2.0 * delta_norm - 1.0
    return centered * scale + mean


def augment_intermediate_state_with_corrected_target(
    z_curr: torch.Tensor,
    z_next: torch.Tensor,
    sigma_frac: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    delta_raw = z_next - z_curr
    flat = delta_raw.flatten(1)
    step_rms = torch.sqrt(torch.mean(flat * flat, dim=1, keepdim=True) + 1e-12)
    sigma = (float(sigma_frac) * step_rms).view(-1, *([1] * (z_curr.ndim - 1)))
    eps = sigma * torch.randn_like(z_curr)
    z_curr_aug = z_curr + eps
    delta_raw_aug = z_next - z_curr_aug
    return z_curr_aug, delta_raw_aug


def reconstruct_clean_delta(delta_noisy, noise_pred, t, schedule_x):
    alpha_bar_t = get_index_from_list(schedule_x.alphas_cumprod, t, delta_noisy.shape)
    return (delta_noisy - torch.sqrt(1.0 - alpha_bar_t) * noise_pred) / torch.sqrt(alpha_bar_t)


def base_loss(pred, target):
    if DDM_LOSS_TYPE == "huber":
        return F.huber_loss(pred, target, delta=DDM_HUBER_DELTA)
    return F.mse_loss(pred, target)


def predict_warm_start_initial_state(
    warm_start_head,
    z_curr: torch.Tensor,
    c: torch.Tensor,
    sampler,
    rng: torch.Generator | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    if warm_start_head is None or (not WARM_START_ENABLE):
        delta_init = 0.5 * torch.ones_like(z_curr)
        alpha_init = 0.5 * torch.ones((z_curr.shape[0], 1), device=z_curr.device, dtype=z_curr.dtype)
    else:
        delta_init, alpha_init = warm_start_head(z_curr, c)
    delta_start = torch.clamp(delta_init + sampler.noise_std_x * torch.randn(z_curr.shape, generator=rng, device=z_curr.device), 0.0, 1.0)
    alpha_start = torch.clamp(alpha_init + sampler.noise_std_alpha * torch.randn((z_curr.shape[0], 1), generator=rng, device=z_curr.device), 0.0, 1.0)
    return delta_start, alpha_start


def build_ae(device: str):
    ae = bezier_a.BAE(
        n_control_points=AE_N_CONTROL_POINTS,
        n_data_points=AE_N_DATA_POINTS,
        cp_layers=AE_CP_LAYERS,
        w_layers=AE_W_LAYERS,
        batch_size=AE_BATCH_SIZE,
        auto_batch=True,
        unrestricted=AE_UNRESTRICTED,
        decoder_mode=AE_DECODER_MODE,
        w_multiplier=AE_W_MULTIPLIER,
        free_w_multiplier=AE_FREE_W_MULTIPLIER,
        w_min=AE_W_MIN,
        x_scaler=bezier_a.AE_X_SCALER,
        y_scaler=bezier_a.AE_Y_SCALER,
    ).to(device)
    ensure_dir(AE_CHECKPOINT_DIR)
    ae.eval()
    return ae


def train_ae(
    bae_model,
    train_np: np.ndarray,
    val_np: np.ndarray,
    device: str,
    save_autoencoder: bool = True,
    bezier_save_name: str = "model_b_bezier_autoencoder",
    bae_stats_save_name: str = "model_b_bezier_autoencoder_stats",
):
    bezier_train = torch.tensor(bezier_a.normalize_xy(train_np), dtype=torch.float32)
    bezier_val = torch.tensor(bezier_a.normalize_xy(val_np), dtype=torch.float32)
    return bae_model.train_bae(
        bezier_train,
        bezier_val,
        device,
        bae_stats=None,
        save_autoencoder=save_autoencoder,
        n_epochs=AE_EPOCHS,
        batch_size=AE_BATCH_SIZE,
        lr_init=AE_LR_INIT,
        reg_fac=AE_REG_FAC,
        use_scheduler=AE_USE_SCHEDULER,
        T_max=AE_SCHED_T_MAX,
        model_save_interval=AE_MODEL_SAVE_INTERVAL,
        stat_interval=AE_STAT_INTERVAL,
        animate_bezier=False,
        bezier_save_name=bezier_save_name,
        bae_stats_save_name=bae_stats_save_name,
        use_fourier_features=False,
        loss_config=AE_LOSS_CONFIG,
    )


def train_or_load_ae(bae_model, train_airfoils_np: np.ndarray, val_airfoils_np: np.ndarray, device: str):
    ensure_dir(AE_CHECKPOINT_DIR)

    if LOADING_AE and not AE_STATE_PATH.exists():
        raise FileNotFoundError(
            f"Bezier AE checkpoint missing: {AE_STATE_PATH}. "
            f"Expected shared AE from {SHARED_AE_SOURCE_ALIAS}."
        )

    if LOADING_AE:
        print(f"Loading shared Bezier AE checkpoint from {SHARED_AE_SOURCE_ALIAS}: {AE_STATE_PATH}")
        bae_model.load_state_dict(torch.load(AE_STATE_PATH, map_location=device))
        ae_stats = torch.load(AE_STATS_PATH, map_location="cpu", weights_only=False) if AE_STATS_PATH.exists() else {}
    else:
        print("Training Bezier Model B AE from scratch.")
        train_ae(
            bae_model,
            np.asarray(train_airfoils_np, dtype=np.float32),
            np.asarray(val_airfoils_np, dtype=np.float32),
            device=device,
        )
        torch.save(bae_model.state_dict(), AE_STATE_PATH)
        internal_stats_path = Path("model_data") / "model_checkpoints" / "model_b_bezier_autoencoder_stats"
        ae_stats = torch.load(internal_stats_path, map_location="cpu", weights_only=False) if internal_stats_path.exists() else {}
        torch.save(ae_stats, AE_STATS_PATH)

    for param in bae_model.parameters():
        param.requires_grad_(False)
    bae_model.eval()
    return bae_model, ae_stats, bool(LOADING_AE)


def encode_airfoils(bae_model, x_np: np.ndarray, device: str, batch_size: int = 512) -> np.ndarray:
    return bezier_a.encode_airfoils(bae_model, x_np, device=device, batch_size=batch_size)


def decode_latents(bae_model, z_np: np.ndarray, device: str, batch_size: int = 512) -> np.ndarray:
    decoded = []
    old_auto_batch = getattr(bae_model, "auto_batch", False)
    if hasattr(bae_model, "change_auto_batch"):
        bae_model.change_auto_batch(True)
    with torch.no_grad():
        try:
            for start in range(0, len(z_np), batch_size):
                end = min(start + batch_size, len(z_np))
                z = torch.from_numpy(np.asarray(z_np[start:end], dtype=np.float32)).to(device)
                xy, _, _ = bae_model.decode_z(z, z_ae_mode=True, denormalize_output=True, normalized_data=False)
                decoded.append(xy.detach().cpu().numpy())
        finally:
            if hasattr(bae_model, "change_auto_batch"):
                bae_model.change_auto_batch(old_auto_batch)
    return np.concatenate(decoded, axis=0).astype(np.float32)


def decode_latents_tensor(bae_model, z_tensor: torch.Tensor) -> torch.Tensor:
    old_auto_batch = getattr(bae_model, "auto_batch", False)
    if hasattr(bae_model, "change_auto_batch"):
        bae_model.change_auto_batch(True)
    try:
        xy, _, _ = bae_model.decode_z(z_tensor, z_ae_mode=True, denormalize_output=True, normalized_data=False)
    finally:
        if hasattr(bae_model, "change_auto_batch"):
            bae_model.change_auto_batch(old_auto_batch)
    return xy


def _condition_geometry_weights(c_curr_norm: torch.Tensor, c_next_norm: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    curr_raw = torch.from_numpy(denormalize_conditions(c_curr_norm.detach().cpu().numpy())).to(c_curr_norm.device).float()
    next_raw = torch.from_numpy(denormalize_conditions(c_next_norm.detach().cpu().numpy())).to(c_next_norm.device).float()

    if "cl_error_rel" in ACTIVE_CONDITION_NAMES:
        cl_idx = ACTIVE_CONDITION_NAMES.index("cl_error_rel")
        cl_mag = torch.maximum(torch.abs(curr_raw[:, cl_idx]), torch.abs(next_raw[:, cl_idx]))
    else:
        cl_mag = torch.zeros(c_curr_norm.shape[0], device=c_curr_norm.device)

    if "min_area" in ACTIVE_CONDITION_NAMES:
        area_idx = ACTIVE_CONDITION_NAMES.index("min_area")
        area_state = torch.sigmoid(torch.maximum(c_curr_norm[:, area_idx], c_next_norm[:, area_idx]))
    else:
        area_state = torch.zeros(c_curr_norm.shape[0], device=c_curr_norm.device)

    if "progress" in ACTIVE_CONDITION_NAMES:
        prog_idx = ACTIVE_CONDITION_NAMES.index("progress")
        progress_state = torch.clamp(torch.maximum(curr_raw[:, prog_idx], next_raw[:, prog_idx]), 0.0, 1.0)
    else:
        progress_state = torch.zeros(c_curr_norm.shape[0], device=c_curr_norm.device)

    thickness_weight = 1.0 + DDM_COND_GEOM_AREA_GAIN * area_state + DDM_COND_GEOM_PROGRESS_GAIN * progress_state
    front_weight = 1.0 + DDM_COND_GEOM_CL_GAIN * cl_mag + 0.5 * DDM_COND_GEOM_PROGRESS_GAIN * progress_state
    return thickness_weight, front_weight


def compute_condition_aware_geometry_losses(
    bae_model,
    z_curr: torch.Tensor,
    z_next: torch.Tensor,
    delta_pred_norm: torch.Tensor,
    delta_mean: torch.Tensor,
    delta_scale: torch.Tensor,
    c_curr_norm: torch.Tensor,
    c_next_norm: torch.Tensor,
    t: torch.Tensor,
    sampler_T: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    geom_mask = (t < float(DDM_COND_GEOM_T_MAX_FRAC) * float(sampler_T)).float()
    active = torch.clamp(geom_mask.sum(), min=1.0)

    z_pred = z_curr + denormalize_delta(torch.clamp(delta_pred_norm, 0.0, 1.0), delta_mean, delta_scale)
    pred_xy = decode_latents_tensor(bae_model, z_pred)
    true_xy = decode_latents_tensor(bae_model, z_next)

    y_pred = pred_xy[:, 1, :]
    y_true = true_xy[:, 1, :]
    thickness_pred = y_pred - torch.flip(y_pred, dims=[1])
    thickness_true = y_true - torch.flip(y_true, dims=[1])
    x_mid = 0.5 * (pred_xy[:, 0, :] + torch.flip(pred_xy[:, 0, :], dims=[1]))
    lead_mask = (x_mid <= DDM_DECODED_THICKNESS_LE_X).float()
    point_weights = 1.0 + (DDM_DECODED_THICKNESS_LE_WEIGHT - 1.0) * lead_mask
    thickness_diff = F.huber_loss(thickness_pred, thickness_true, delta=0.01, reduction="none")
    thickness_per_sample = (thickness_diff * point_weights).mean(dim=1)

    front_mask = (true_xy[:, 0, :] <= DDM_DECODED_FRONT_CONTOUR_X).float()
    target_y = true_xy[:, 1, :]
    y_mid = 0.5 * (target_y.max(dim=1, keepdim=True).values + target_y.min(dim=1, keepdim=True).values)
    lower_mask = (target_y <= y_mid).float()
    front_point_weights = front_mask * (1.0 + (DDM_DECODED_FRONT_CONTOUR_LOWER_WEIGHT - 1.0) * lower_mask)
    front_diff = F.huber_loss(pred_xy, true_xy, delta=0.02, reduction="none").mean(dim=1)
    front_per_sample = (front_diff * front_point_weights).sum(dim=1) / torch.clamp(front_point_weights.sum(dim=1), min=1.0)

    thickness_weight, front_weight = _condition_geometry_weights(c_curr_norm, c_next_norm)
    thickness_loss = (thickness_per_sample * thickness_weight * geom_mask).sum() / active
    front_loss = (front_per_sample * front_weight * geom_mask).sum() / active
    return thickness_loss, front_loss

#encode the Airfoils into bezier latent space and build the training pairs.
def build_latent_split(bae_model, trajectory, device: str, batch_size: int = 512, filter_small_steps: bool = False):
    z_curr = encode_airfoils(bae_model, trajectory["pair_curr_airfoils_np"], device=device, batch_size=batch_size)
    z_next = encode_airfoils(bae_model, trajectory["pair_next_airfoils_np"], device=device, batch_size=batch_size)

    keep = np.ones(len(z_curr), dtype=bool)
    if filter_small_steps and MIN_TRAIN_STEP_NORM > 0.0:
        delta_norm = np.linalg.norm((z_next - z_curr).reshape(len(z_curr), -1), axis=1)
        keep = delta_norm >= float(MIN_TRAIN_STEP_NORM)

    return {
        "z_curr": z_curr[keep],
        "z_next": z_next[keep],
        "c_curr": trajectory["pair_conditions_np"][keep],
        "c_next": trajectory["pair_next_conditions_np"][keep],
        "alpha_curr": trajectory["pair_alpha_np"][keep],
        "alpha_next": trajectory["pair_next_alpha_np"][keep],
        "kept_pairs": int(keep.sum()),
        "dropped_pairs": int((~keep).sum()),
    }

#defines the batch size for training the ddm 
def resolve_loader_batch_size(mode, n_items: int) -> int:
    if mode == "full":
        return max(1, int(n_items))
    if isinstance(mode, int):
        return max(1, min(int(mode), max(1, int(n_items))))
    return max(1, min(int(BATCH_SIZE), max(1, int(n_items))))


def train_or_load_ddm(bae_model, unet, warm_start_head, sampler, train_loader, val_loader, norm_stats, device: str, csv_dir: Path):

    ensure_dir(DDM_CHECKPOINT_DIR)

    #if stored then load the DDM 
    if LOADING_DDM and DDM_STATE_PATH.exists() and DDM_STATS_PATH.exists():
        print(f"Loading Bezier Model B DDM checkpoint: {DDM_STATE_PATH}")
        try:
            state_obj = torch.load(DDM_STATE_PATH, map_location=device)
            if isinstance(state_obj, dict) and "unet" in state_obj:
                unet.load_state_dict(state_obj["unet"])
                if warm_start_head is not None and "warm_start_head" in state_obj:
                    warm_start_head.load_state_dict(state_obj["warm_start_head"])
            else:
                unet.load_state_dict(state_obj)
            stats = torch.load(DDM_STATS_PATH, map_location=device)
            return unet, stats.get("history", {"train_total": [], "val_total": []}), True
        except RuntimeError as exc:
            print("DDM checkpoint is incompatible with the current model architecture.")
            print(f"Reason: {exc}")
            print("Falling back to training Bezier Model B DDM from scratch.")

    #if not stored train freshly
    print("Training Bezier Model B DDM from scratch.")

    #history
    history = {
        "epoch": [],
        "train_total": [],
        "train_noise": [],
        "train_alpha": [],
        "train_delta_recon": [],
        "train_warmstart": [],
        "train_decoded_thickness": [],
        "train_decoded_front": [],
        "val_total": [],
        "val_noise": [],
        "val_alpha": [],
        "val_delta_recon": [],
        "val_warmstart": [],
        "val_decoded_thickness": [],
        "val_decoded_front": [],
    }

    #inizialize Adam Optimizer
    opt_params = list(unet.parameters())
    if warm_start_head is not None:
        opt_params += list(warm_start_head.parameters())
    opt = torch.optim.Adam(opt_params, lr=DDM_LR) 

    delta_mean = torch.from_numpy(norm_stats["delta_mean"]).to(device)
    delta_scale = torch.from_numpy(norm_stats["delta_scale"]).to(device)
    alpha_mean = torch.from_numpy(norm_stats["alpha_mean"]).to(device).view(1, 1)
    alpha_scale = torch.from_numpy(norm_stats["alpha_scale"]).to(device).view(1, 1)

    def run_epoch(loader, training: bool):
        unet.train(training)
        if warm_start_head is not None:
            warm_start_head.train(training)
        totals = np.zeros(7, dtype=np.float64)
        n_items = 0
        context = torch.enable_grad() if training else torch.no_grad()
        with context:
            for z_curr, z_next, c_curr, c_next, alpha_curr, alpha_next in loader:
                #take z_curr and z_next
                z_curr = z_curr.to(device).float()
                z_next = z_next.to(device).float()
                #conditions
                c = torch.from_numpy(
                    build_condition_tensor(
                        c_curr.detach().cpu().numpy(),
                        c_next.detach().cpu().numpy(),
                    )
                ).to(device).float()
                alpha_next = alpha_next.to(device).float()
                alpha_next_norm = torch.from_numpy(
                    normalize_alpha(
                        alpha_next.detach().cpu().numpy(),
                        alpha_mean.detach().cpu().numpy().reshape(-1),
                        alpha_scale.detach().cpu().numpy().reshape(-1),
                    )
                ).to(device).float()
                z_curr_model = z_curr
                delta_raw_target = z_next - z_curr
                if training and STATE_NOISE_AUGMENT_ENABLE:
                    z_curr_model, delta_raw_target = augment_intermediate_state_with_corrected_target(
                        z_curr=z_curr,
                        z_next=z_next,
                        sigma_frac=STATE_NOISE_AUGMENT_SIGMA_FRAC,
                    )
                #true normalized delta
                delta = normalize_delta(delta_raw_target, delta_mean, delta_scale)
                loss_warmstart = torch.tensor(0.0, device=device)
                if warm_start_head is not None and WARM_START_ENABLE:
                    delta_init_pred, alpha_init_pred = warm_start_head(z_curr_model, c)
                    loss_warmstart = F.mse_loss(delta_init_pred, delta) + F.mse_loss(alpha_init_pred, alpha_next_norm)
                bs = z_curr_model.shape[0]
                t = torch.randint(0, sampler.T, (bs,), device=device).long()
                #froward pass
                delta_noisy, delta_noise = sampler.schedule_x.forward_diffusion_sample(
                    delta,
                    t,
                    device=device,
                    noise_std=sampler.noise_std_x,
                )
                alpha_noisy, alpha_noise = sampler.schedule_AoA.forward_diffusion_sample(
                    alpha_next_norm,
                    t,
                    device=device,
                    noise_std=sampler.noise_std_alpha,
                )
                noise_pred, alpha_noise_pred = unet(delta_noisy, alpha_noisy.view(bs, 1), c, z_curr_model, t)
                #calculate losses
                loss_noise = base_loss(noise_pred, delta_noise)
                loss_alpha = base_loss(alpha_noise_pred, alpha_noise.view(bs, 1))
                delta_pred = reconstruct_clean_delta(delta_noisy, noise_pred, t, sampler.schedule_x)
                loss_delta_recon = F.mse_loss(delta_pred, delta)
                loss_decoded_thickness = torch.tensor(0.0, device=device)
                loss_decoded_front = torch.tensor(0.0, device=device)
                if DDM_DECODED_THICKNESS_WEIGHT > 0.0 or DDM_DECODED_FRONT_CONTOUR_WEIGHT > 0.0:
                    loss_decoded_thickness, loss_decoded_front = compute_condition_aware_geometry_losses(
                        bae_model=bae_model,
                        z_curr=z_curr_model,
                        z_next=z_next,
                        delta_pred_norm=delta_pred,
                        delta_mean=delta_mean,
                        delta_scale=delta_scale,
                        c_curr_norm=c_curr.to(device).float(),
                        c_next_norm=c_next.to(device).float(),
                        t=t,
                        sampler_T=sampler.T,
                    )
                total = (
                    loss_noise
                    + ALPHA_NEXT_LOSS_WEIGHT * loss_alpha
                    + DELTA_Z_RECON_LOSS_WEIGHT * loss_delta_recon
                    + WARM_START_LOSS_WEIGHT * loss_warmstart
                    + DDM_DECODED_THICKNESS_WEIGHT * loss_decoded_thickness
                    + DDM_DECODED_FRONT_CONTOUR_WEIGHT * loss_decoded_front
                )

                if training:
                    #adjust weights and backpropagate
                    opt.zero_grad()
                    total.backward()
                    torch.nn.utils.clip_grad_norm_(unet.parameters(), DDM_GRAD_CLIP)
                    opt.step()

                totals += np.asarray(
                    [
                        total.item(),
                        loss_noise.item(),
                        loss_alpha.item(),
                        loss_delta_recon.item(),
                        loss_warmstart.item(),
                        loss_decoded_thickness.item(),
                        loss_decoded_front.item(),
                    ],
                    dtype=np.float64,
                ) * bs
                n_items += bs

        return totals / max(1, n_items)

    #loop over amount of epoches
    for epoch in range(1, DDM_TRAIN_EPOCHS + 1):
        train_vals = run_epoch(train_loader, training=True)
        val_vals = run_epoch(val_loader, training=False)
        #store the history
        history["epoch"].append(epoch)
        for key, value in zip(("train_total", "train_noise", "train_alpha", "train_delta_recon", "train_warmstart", "train_decoded_thickness", "train_decoded_front"), train_vals):
            history[key].append(float(value))
        for key, value in zip(("val_total", "val_noise", "val_alpha", "val_delta_recon", "val_warmstart", "val_decoded_thickness", "val_decoded_front"), val_vals):
            history[key].append(float(value))
        print(
            f"DDM[{epoch}] train={train_vals[0]:.2e}, val={val_vals[0]:.2e}, "
            f"noise={val_vals[1]:.2e}, alpha={val_vals[2]:.2e}, delta={val_vals[3]:.2e}, "
            f"warm={val_vals[4]:.2e}, thk={val_vals[5]:.2e}, front={val_vals[6]:.2e}"
        )

    pd.DataFrame(history).to_csv(csv_dir / "training_history_bezier_model_b.csv", index=False)
    torch.save(
        {
            "unet": unet.state_dict(),
            "warm_start_head": warm_start_head.state_dict() if warm_start_head is not None else None,
        },
        DDM_STATE_PATH,
    )
    torch.save({"history": history}, DDM_STATS_PATH)
    return unet, history, False


def rollout_cases(bae_model, unet, warm_start_head, sampler, trajectory, norm_stats, device: str, seed: int = 42):
    rng = torch.Generator(device=device)
    rng.manual_seed(int(seed))
    z_curr = encode_airfoils(bae_model, trajectory["case_init_airfoils_np"], device=device)
    condition_paths = [normalize_conditions(np.asarray(c_path, dtype=np.float32))for c_path in trajectory["case_rollout_conditions_list"]]

    delta_mean = torch.from_numpy(norm_stats["delta_mean"]).to(device)
    delta_scale = torch.from_numpy(norm_stats["delta_scale"]).to(device)
    alpha_mean = norm_stats["alpha_mean"]
    alpha_scale = norm_stats["alpha_scale"]

    z = torch.from_numpy(z_curr).to(device).float()
    alpha_pred_all = torch.zeros((len(z_curr), 1), device=device)
    n_steps_per_case = np.asarray([min(MAX_INFERENCE_STEPS, max(1, len(c_path) - 1)) for c_path in condition_paths],dtype=np.int64,)
    max_steps = int(n_steps_per_case.max()) if len(n_steps_per_case) else 0

    unet.eval()
    if warm_start_head is not None:
        warm_start_head.eval()
    with torch.no_grad():
        for step_idx in range(max_steps):
            active_idx = np.nonzero(n_steps_per_case > step_idx)[0]
            if len(active_idx) == 0:
                continue
            c_curr_batch = np.concatenate(
                [
                    condition_paths[int(i)][step_idx : step_idx + 1]
                    for i in active_idx
                ],
                axis=0,
            )
            c_next_batch = np.concatenate(
                [
                    condition_paths[int(i)][step_idx + 1 : step_idx + 2]
                    for i in active_idx
                ],
                axis=0,
            )
            active_tensor_idx = torch.as_tensor(active_idx, dtype=torch.long, device=device)
            z_active = z.index_select(0, active_tensor_idx)
            c = torch.from_numpy(build_condition_tensor(c_curr_batch, c_next_batch)).to(device).float()
            noise_delta, alpha_noise = predict_warm_start_initial_state(
                warm_start_head=warm_start_head,
                z_curr=z_active,
                c=c,
                sampler=sampler,
                rng=rng,
            )
            #give prediction on geometry and alpha
            delta_norm, alpha_pred = sampler.sample_airfoil(unet, noise_delta, alpha_noise, c, z_active, T=sampler.T)
            delta_raw = denormalize_delta(torch.clamp(delta_norm, 0.0, 1.0), delta_mean, delta_scale)
            z[active_tensor_idx] = z_active + delta_raw
            alpha_pred_all[active_tensor_idx] = alpha_pred

    gen_latents = z.detach().cpu().numpy().astype(np.float32)
    gen_alpha = denormalize_alpha(alpha_pred_all.detach().cpu().numpy().astype(np.float32), alpha_mean, alpha_scale)
    gen_xy = decode_latents(bae_model, gen_latents, device=device)
    return gen_xy, gen_latents, gen_alpha, n_steps_per_case


def mean_stat_dicts(dict_list, key):
    vals = [float(d[key]) for d in dict_list if d is not None and key in d and np.isfinite(d[key])]
    return float(np.mean(vals)) if vals else float("nan")


def _row_l2_norm(arr: np.ndarray) -> np.ndarray:
    x = np.asarray(arr, dtype=np.float32)
    if x.ndim <= 1:
        return np.asarray([float(np.linalg.norm(x.reshape(-1)))], dtype=np.float32)
    return np.linalg.norm(x.reshape(x.shape[0], -1), axis=1).astype(np.float32)


def renorm_airfoil_batch(xy_batch: np.ndarray):
    batch = np.asarray(xy_batch, dtype=np.float32)
    valid_xy = []
    valid_indices = []
    for idx, xy in enumerate(batch):
        xy_r = renorm_airfoil(xy)
        if xy_r is None:
            continue
        valid_xy.append(np.asarray(xy_r, dtype=np.float32))
        valid_indices.append(int(idx))
    if not valid_xy:
        return np.empty((0, 2, 0), dtype=np.float32), np.asarray([], dtype=np.int64)
    return np.asarray(valid_xy, dtype=np.float32), np.asarray(valid_indices, dtype=np.int64)


def _safe_corrcoef(x_vals, y_vals) -> float:
    x = np.asarray(x_vals, dtype=np.float64)
    y = np.asarray(y_vals, dtype=np.float64)
    mask = np.isfinite(x) & np.isfinite(y)
    if int(mask.sum()) < 2:
        return float("nan")
    return float(np.corrcoef(x[mask], y[mask])[0, 1])


def build_debug_analysis(per_case_df: pd.DataFrame) -> dict:
    if per_case_df.empty:
        return {"n_cases": 0}

    feature_cols = [
        col
        for col in [
            "curr_mach",
            "curr_cl_error_rel",
            "curr_min_area",
            "curr_progress",
            "next_mach",
            "next_cl_error_rel",
            "next_min_area",
            "next_progress",
            "delta_mach",
            "delta_cl_error_rel",
            "delta_min_area",
            "delta_progress",
        ]
        if col in per_case_df.columns
    ]
    corr_xy = {col: _safe_corrcoef(per_case_df[col], per_case_df["xy_mse"]) for col in feature_cols}
    corr_aoa = {col: _safe_corrcoef(per_case_df[col], per_case_df["aoa_abs_error"]) for col in feature_cols}
    worst_cases = (
        per_case_df.sort_values("xy_mse", ascending=False)
        .head(10)[["case_num", "xy_mse", "xy_mae", "aoa_abs_error"] + [col for col in feature_cols if col in per_case_df.columns]]
        .to_dict(orient="records")
    )
    return {
        "n_cases": int(len(per_case_df)),
        "xy_mse_feature_correlations": corr_xy,
        "aoa_abs_error_feature_correlations": corr_aoa,
        "worst_cases_top10": worst_cases,
    }


def compute_geometry_error_metrics(pred_xy: np.ndarray, true_xy: np.ndarray) -> dict:
    pred = np.asarray(pred_xy, dtype=np.float32)
    true = np.asarray(true_xy, dtype=np.float32)
    if pred.shape != true.shape or pred.ndim != 3 or pred.shape[1] != 2:
        return {
            "point_error_mean_l2": float("nan"),
            "point_error_p95_l2": float("nan"),
            "point_error_max_l2": float("nan"),
            "middle_band_point_error_mean_l2": float("nan"),
            "middle_band_point_error_p95_l2": float("nan"),
            "middle_band_point_error_max_l2": float("nan"),
            "tip_error_l2": float("nan"),
            "tip_upper_1_error_l2": float("nan"),
            "tip_lower_1_error_l2": float("nan"),
        }

    point_l2 = np.linalg.norm(pred - true, axis=1)
    flat_l2 = point_l2.reshape(-1)
    x_ref = true[:, 0, :]
    middle_mask = (x_ref >= 0.15) & (x_ref <= 0.85)
    middle_vals = point_l2[middle_mask]
    tip_upper = np.linalg.norm(pred[:, :, 1] - true[:, :, 1], axis=1) if pred.shape[2] > 1 else np.full(pred.shape[0], np.nan, dtype=np.float32)
    tip_lower = np.linalg.norm(pred[:, :, -2] - true[:, :, -2], axis=1) if pred.shape[2] > 2 else np.full(pred.shape[0], np.nan, dtype=np.float32)
    tip_main = np.linalg.norm(pred[:, :, 0] - true[:, :, 0], axis=1)

    def _safe_percentile(arr, q):
        arr = np.asarray(arr, dtype=np.float64)
        arr = arr[np.isfinite(arr)]
        return float(np.percentile(arr, q)) if arr.size else float("nan")

    def _safe_mean(arr):
        arr = np.asarray(arr, dtype=np.float64)
        arr = arr[np.isfinite(arr)]
        return float(np.mean(arr)) if arr.size else float("nan")

    def _safe_max(arr):
        arr = np.asarray(arr, dtype=np.float64)
        arr = arr[np.isfinite(arr)]
        return float(np.max(arr)) if arr.size else float("nan")

    return {
        "point_error_mean_l2": _safe_mean(flat_l2),
        "point_error_p95_l2": _safe_percentile(flat_l2, 95),
        "point_error_max_l2": _safe_max(flat_l2),
        "middle_band_point_error_mean_l2": _safe_mean(middle_vals),
        "middle_band_point_error_p95_l2": _safe_percentile(middle_vals, 95),
        "middle_band_point_error_max_l2": _safe_max(middle_vals),
        "tip_error_l2": _safe_mean(tip_main),
        "tip_upper_1_error_l2": _safe_mean(tip_upper),
        "tip_lower_1_error_l2": _safe_mean(tip_lower),
    }


def _default_plot_indices(n_items: int):
    selected = [idx for idx in PLOT_SAMPLE_INDICES if idx < int(n_items)]
    if not selected:
        selected = list(range(min(5, int(n_items))))
    return selected


def predict_teacher_forced_pairs_detailed(bae_model, unet, warm_start_head, sampler, split, norm_stats, device: str, seed: int = 42):
    rng = torch.Generator(device=device)
    rng.manual_seed(int(seed))
    delta_mean = torch.from_numpy(norm_stats["delta_mean"]).to(device)
    delta_scale = torch.from_numpy(norm_stats["delta_scale"]).to(device)
    alpha_mean = norm_stats["alpha_mean"]
    alpha_scale = norm_stats["alpha_scale"]

    c_curr_norm = normalize_conditions(split["c_curr"])
    c_next_norm = normalize_conditions(split["c_next"])
    z_curr_np = np.asarray(split["z_curr"], dtype=np.float32)

    warm_latents = []
    warm_alpha = []
    warm_delta_norms = []
    pred_latents = []
    pred_alpha = []
    pred_delta_norms = []
    batch_size = resolve_loader_batch_size(DDM_BATCH_TEST, len(z_curr_np))

    unet.eval()
    if warm_start_head is not None:
        warm_start_head.eval()
    with torch.no_grad():
        for start in range(0, len(z_curr_np), batch_size):
            end = min(start + batch_size, len(z_curr_np))
            z_curr = torch.from_numpy(z_curr_np[start:end]).to(device).float()
            c = torch.from_numpy(build_condition_tensor(c_curr_norm[start:end], c_next_norm[start:end])).to(device).float()
            delta_start, alpha_start = predict_warm_start_initial_state(
                warm_start_head=warm_start_head,
                z_curr=z_curr,
                c=c,
                sampler=sampler,
                rng=rng,
            )
            warm_delta_raw = denormalize_delta(torch.clamp(delta_start, 0.0, 1.0), delta_mean, delta_scale)
            z_warm_next = z_curr + warm_delta_raw
            warm_latents.append(z_warm_next.detach().cpu().numpy().astype(np.float32))
            warm_delta_norms.append(delta_start.detach().cpu().numpy().astype(np.float32))
            warm_alpha.append(
                denormalize_alpha(
                    alpha_start.detach().cpu().numpy().astype(np.float32),
                    alpha_mean,
                    alpha_scale,
                ).astype(np.float32)
            )

            delta_norm, alpha_pred_norm = sampler.sample_airfoil(unet, delta_start, alpha_start, c, z_curr, T=sampler.T)
            delta_raw = denormalize_delta(torch.clamp(delta_norm, 0.0, 1.0), delta_mean, delta_scale)
            z_pred_next = z_curr + delta_raw
            pred_latents.append(z_pred_next.detach().cpu().numpy().astype(np.float32))
            pred_delta_norms.append(delta_norm.detach().cpu().numpy().astype(np.float32))
            pred_alpha.append(
                denormalize_alpha(
                    alpha_pred_norm.detach().cpu().numpy().astype(np.float32),
                    alpha_mean,
                    alpha_scale,
                ).astype(np.float32)
            )

    warm_latents_np = np.concatenate(warm_latents, axis=0) if warm_latents else np.zeros_like(z_curr_np)
    warm_alpha_np = np.concatenate(warm_alpha, axis=0) if warm_alpha else np.zeros((len(z_curr_np), 1), dtype=np.float32)
    warm_delta_norm_np = np.concatenate(warm_delta_norms, axis=0) if warm_delta_norms else np.zeros_like(z_curr_np)
    pred_latents_np = np.concatenate(pred_latents, axis=0) if pred_latents else np.zeros_like(z_curr_np)
    pred_alpha_np = np.concatenate(pred_alpha, axis=0) if pred_alpha else np.zeros((len(z_curr_np), 1), dtype=np.float32)
    pred_delta_norm_np = np.concatenate(pred_delta_norms, axis=0) if pred_delta_norms else np.zeros_like(z_curr_np)
    warm_xy = decode_latents(bae_model, warm_latents_np, device=device)
    gen_xy = decode_latents(bae_model, pred_latents_np, device=device)
    return {
        "warm_xy": warm_xy,
        "warm_latents": warm_latents_np,
        "warm_alpha": warm_alpha_np,
        "warm_delta_norm": warm_delta_norm_np,
        "gen_xy": gen_xy,
        "gen_latents": pred_latents_np,
        "gen_alpha": pred_alpha_np,
        "pred_delta_norm": pred_delta_norm_np,
    }


def predict_teacher_forced_pairs(bae_model, unet, warm_start_head, sampler, split, norm_stats, device: str, seed: int = 42):
    pred_bundle = predict_teacher_forced_pairs_detailed(
        bae_model=bae_model,
        unet=unet,
        warm_start_head=warm_start_head,
        sampler=sampler,
        split=split,
        norm_stats=norm_stats,
        device=device,
        seed=seed,
    )
    return pred_bundle["gen_xy"], pred_bundle["gen_latents"], pred_bundle["gen_alpha"]


def evaluate_teacher_forced_one_step(
    bae_model,
    unet,
    warm_start_head,
    sampler,
    split,
    trajectory,
    norm_stats,
    device: str,
    plot_dir: Path,
    *,
    dataset_label: str,
):
    pred_bundle = predict_teacher_forced_pairs_detailed(
        bae_model=bae_model,
        unet=unet,
        warm_start_head=warm_start_head,
        sampler=sampler,
        split=split,
        norm_stats=norm_stats,
        device=device,
        seed=SEED,
    )
    warm_xy = pred_bundle["warm_xy"]
    warm_latents = pred_bundle["warm_latents"]
    warm_alpha = pred_bundle["warm_alpha"]
    warm_delta_norm_saved = pred_bundle["warm_delta_norm"]
    gen_xy = pred_bundle["gen_xy"]
    gen_latents = pred_bundle["gen_latents"]
    gen_alpha = pred_bundle["gen_alpha"]
    curr_xy = np.asarray(trajectory["pair_curr_airfoils_np"], dtype=np.float32)
    target_xy = np.asarray(trajectory["pair_next_airfoils_np"], dtype=np.float32)
    curr_xy_r, curr_idx = renorm_airfoil_batch(curr_xy)
    warm_xy_r, warm_idx = renorm_airfoil_batch(warm_xy)
    gen_xy_r, gen_idx = renorm_airfoil_batch(gen_xy)
    target_xy_r, target_idx = renorm_airfoil_batch(target_xy)
    common_idx = np.intersect1d(np.intersect1d(np.intersect1d(curr_idx, warm_idx), gen_idx), target_idx)
    if len(common_idx) == 0:
        raise RuntimeError(f"No valid renormalized one-step samples available for {dataset_label}.")

    curr_xy_r = np.asarray([renorm_airfoil(curr_xy[int(i)]) for i in common_idx], dtype=np.float32)
    warm_xy_r = np.asarray([renorm_airfoil(warm_xy[int(i)]) for i in common_idx], dtype=np.float32)
    gen_xy_r = np.asarray([renorm_airfoil(gen_xy[int(i)]) for i in common_idx], dtype=np.float32)
    target_xy_r = np.asarray([renorm_airfoil(target_xy[int(i)]) for i in common_idx], dtype=np.float32)

    z_curr_np = np.asarray(split["z_curr"][common_idx], dtype=np.float32)
    z_next_np = np.asarray(split["z_next"][common_idx], dtype=np.float32)
    warm_latents = np.asarray(warm_latents[common_idx], dtype=np.float32)
    gen_latents = np.asarray(gen_latents[common_idx], dtype=np.float32)
    alpha_true = np.asarray(split["alpha_next"], dtype=np.float32).reshape(-1, 1)[common_idx]
    alpha_warm = np.asarray(warm_alpha[common_idx], dtype=np.float32)
    alpha_pred = np.asarray(gen_alpha[common_idx], dtype=np.float32)

    delta_mean = torch.from_numpy(norm_stats["delta_mean"]).to(device)
    delta_scale = torch.from_numpy(norm_stats["delta_scale"]).to(device)
    true_delta_norm = normalize_delta(
        torch.from_numpy(z_next_np).to(device).float() - torch.from_numpy(z_curr_np).to(device).float(),
        delta_mean,
        delta_scale,
    ).detach().cpu().numpy().astype(np.float32)
    pred_delta_norm = normalize_delta(
        torch.from_numpy(gen_latents).to(device).float() - torch.from_numpy(z_curr_np).to(device).float(),
        delta_mean,
        delta_scale,
    ).detach().cpu().numpy().astype(np.float32)
    warm_delta_norm = np.asarray(warm_delta_norm_saved[common_idx], dtype=np.float32)

    xy_diff = gen_xy_r - target_xy_r
    warm_xy_diff = warm_xy_r - target_xy_r
    xy_baseline_diff = curr_xy_r - target_xy_r
    xy_mse_per = np.mean(xy_diff**2, axis=(1, 2))
    warm_xy_mse_per = np.mean(warm_xy_diff**2, axis=(1, 2))
    xy_mae_per = np.mean(np.abs(xy_diff), axis=(1, 2))
    xy_baseline_mse_per = np.mean(xy_baseline_diff**2, axis=(1, 2))
    xy_improvement_per = xy_baseline_mse_per - xy_mse_per
    xy_improvement_ratio_per = xy_improvement_per / np.maximum(xy_baseline_mse_per, 1e-12)
    diffusion_gain_over_warm_per = warm_xy_mse_per - xy_mse_per
    latent_mse_per = np.mean((gen_latents - z_next_np) ** 2, axis=(1, 2))
    warm_latent_mse_per = np.mean((warm_latents - z_next_np) ** 2, axis=(1, 2))
    delta_norm_mse_per = np.mean((pred_delta_norm - true_delta_norm) ** 2, axis=(1, 2))
    warm_delta_norm_mse_per = np.mean((warm_delta_norm - true_delta_norm) ** 2, axis=(1, 2))
    geometry_metrics = compute_geometry_error_metrics(gen_xy_r, target_xy_r)
    gen_stats = [airfoil_statistics(xy) for xy in gen_xy_r]
    true_stats = [airfoil_statistics(xy) for xy in target_xy_r]
    shape_dists = [shape_distance(gen_xy_r[i], target_xy_r[i]) for i in range(len(gen_xy_r))]
    shape_mse_vals = [float(d["mse"]) for d in shape_dists if d is not None and np.isfinite(d["mse"])]
    shape_mae_vals = [float(d["mae"]) for d in shape_dists if d is not None and np.isfinite(d["mae"])]

    true_flat = true_delta_norm.reshape(len(common_idx), -1)
    pred_flat = pred_delta_norm.reshape(len(common_idx), -1)
    warm_flat = warm_delta_norm.reshape(len(common_idx), -1)
    delta_cosine_per = np.sum(true_flat * pred_flat, axis=1) / np.maximum(
        np.linalg.norm(true_flat, axis=1) * np.linalg.norm(pred_flat, axis=1),
        1e-12,
    )
    warm_delta_cosine_per = np.sum(true_flat * warm_flat, axis=1) / np.maximum(
        np.linalg.norm(true_flat, axis=1) * np.linalg.norm(warm_flat, axis=1),
        1e-12,
    )
    aoa_err_per = (alpha_pred - alpha_true).reshape(-1)
    aoa_warm_err_per = (alpha_warm - alpha_true).reshape(-1)
    z_curr_norm = _row_l2_norm(z_curr_np)
    z_next_norm = _row_l2_norm(z_next_np)
    warm_latent_norm = _row_l2_norm(warm_latents)
    gen_latent_norm = _row_l2_norm(gen_latents)
    true_delta_raw_norm = _row_l2_norm(z_next_np - z_curr_np)
    warm_delta_raw_norm = _row_l2_norm(warm_latents - z_curr_np)
    pred_delta_raw_norm = _row_l2_norm(gen_latents - z_curr_np)
    diffusion_delta_change_norm = _row_l2_norm(gen_latents - warm_latents)

    pair_case_nums = np.asarray(trajectory.get("pair_case_nums_np", np.arange(len(curr_xy), dtype=np.int64)), dtype=np.int64)[common_idx]
    pair_slice_curr = np.asarray(trajectory.get("pair_slice_curr_np", np.arange(len(curr_xy), dtype=np.int64)), dtype=np.int64)[common_idx]
    pair_slice_next = np.asarray(trajectory.get("pair_slice_next_np", pair_slice_curr + STEP_COMPRESSION), dtype=np.int64)[common_idx]
    rows = []
    for local_i, src_idx in enumerate(common_idx):
        stats_gen = gen_stats[local_i]
        stats_true = true_stats[local_i]
        shape_dist = shape_dists[local_i]
        rows.append(
            {
                "pair_index": int(src_idx),
                "case_num": int(pair_case_nums[local_i]),
                "step_curr": int(pair_slice_curr[local_i]),
                "step_next": int(pair_slice_next[local_i]),
                "xy_mse": float(xy_mse_per[local_i]),
                "warm_xy_mse": float(warm_xy_mse_per[local_i]),
                "xy_mae": float(xy_mae_per[local_i]),
                "xy_baseline_mse": float(xy_baseline_mse_per[local_i]),
                "xy_improvement": float(xy_improvement_per[local_i]),
                "xy_improvement_ratio": float(xy_improvement_ratio_per[local_i]),
                "diffusion_gain_over_warm": float(diffusion_gain_over_warm_per[local_i]),
                "latent_mse": float(latent_mse_per[local_i]),
                "warm_latent_mse": float(warm_latent_mse_per[local_i]),
                "delta_norm_mse": float(delta_norm_mse_per[local_i]),
                "warm_delta_norm_mse": float(warm_delta_norm_mse_per[local_i]),
                "delta_cosine": float(delta_cosine_per[local_i]),
                "warm_delta_cosine": float(warm_delta_cosine_per[local_i]),
                "aoa_error": float(aoa_err_per[local_i]),
                "aoa_warm_error": float(aoa_warm_err_per[local_i]),
                "aoa_abs_error": float(abs(aoa_err_per[local_i])),
                "aoa_true": float(alpha_true[local_i, 0]),
                "aoa_warm": float(alpha_warm[local_i, 0]),
                "aoa_pred": float(alpha_pred[local_i, 0]),
                "z_curr_norm": float(z_curr_norm[local_i]),
                "z_next_norm": float(z_next_norm[local_i]),
                "warm_latent_norm": float(warm_latent_norm[local_i]),
                "gen_latent_norm": float(gen_latent_norm[local_i]),
                "true_delta_raw_norm": float(true_delta_raw_norm[local_i]),
                "warm_delta_raw_norm": float(warm_delta_raw_norm[local_i]),
                "pred_delta_raw_norm": float(pred_delta_raw_norm[local_i]),
                "diffusion_delta_change_norm": float(diffusion_delta_change_norm[local_i]),
                "shape_mse": float(shape_dist["mse"]) if shape_dist is not None else float("nan"),
                "shape_mae": float(shape_dist["mae"]) if shape_dist is not None else float("nan"),
                "gen_max_thickness": float(stats_gen["max_thickness"]) if stats_gen is not None else float("nan"),
                "true_max_thickness": float(stats_true["max_thickness"]) if stats_true is not None else float("nan"),
                "gen_mean_thickness": float(stats_gen["mean_thickness"]) if stats_gen is not None else float("nan"),
                "true_mean_thickness": float(stats_true["mean_thickness"]) if stats_true is not None else float("nan"),
                "gen_x_max_thickness": float(stats_gen["x_max_thickness"]) if stats_gen is not None else float("nan"),
                "true_x_max_thickness": float(stats_true["x_max_thickness"]) if stats_true is not None else float("nan"),
                "gen_max_camber_abs": float(stats_gen["max_camber_abs"]) if stats_gen is not None else float("nan"),
                "true_max_camber_abs": float(stats_true["max_camber_abs"]) if stats_true is not None else float("nan"),
                "gen_mean_camber": float(stats_gen["mean_camber"]) if stats_gen is not None else float("nan"),
                "true_mean_camber": float(stats_true["mean_camber"]) if stats_true is not None else float("nan"),
                "gen_x_max_camber_abs": float(stats_gen["x_max_camber_abs"]) if stats_gen is not None else float("nan"),
                "true_x_max_camber_abs": float(stats_true["x_max_camber_abs"]) if stats_true is not None else float("nan"),
                "gen_le_thickness_mean": float(stats_gen["le_thickness_mean"]) if stats_gen is not None else float("nan"),
                "true_le_thickness_mean": float(stats_true["le_thickness_mean"]) if stats_true is not None else float("nan"),
                "gen_le_thickness_max": float(stats_gen["le_thickness_max"]) if stats_gen is not None else float("nan"),
                "true_le_thickness_max": float(stats_true["le_thickness_max"]) if stats_true is not None else float("nan"),
                "gen_le_camber_mean": float(stats_gen["le_camber_mean"]) if stats_gen is not None else float("nan"),
                "true_le_camber_mean": float(stats_true["le_camber_mean"]) if stats_true is not None else float("nan"),
            }
        )

    df = pd.DataFrame(rows)
    worst_idx = int(np.nanargmax(df["xy_mse"].to_numpy(dtype=np.float64))) if len(df) else 0
    metrics = {
        "metric_definition": f"model_b teacher-forced one-step pair evaluation on {dataset_label}",
        "generated_pairs": int(len(df)),
        "dropped_invalid_pairs": int(max(0, len(split["z_curr"]) - len(df))),
        "xy_mse": float(np.mean(xy_mse_per)),
        "xy_mae": float(np.mean(xy_mae_per)),
        "xy_rmse": float(np.sqrt(np.mean(xy_mse_per))),
        "xy_mse_sample_mean": float(np.mean(xy_mse_per)),
        "xy_mse_sample_median": float(np.median(xy_mse_per)),
        "xy_mse_sample_p90": float(np.percentile(xy_mse_per, 90)),
        "xy_mse_sample_p95": float(np.percentile(xy_mse_per, 95)),
        "xy_mse_sample_max": float(np.max(xy_mse_per)),
        "warm_xy_mse_mean": float(np.mean(warm_xy_mse_per)),
        "xy_improvement_ratio_mean": float(np.mean(xy_improvement_ratio_per)),
        "xy_improvement_ratio_median": float(np.median(xy_improvement_ratio_per)),
        "diffusion_gain_over_warm_mean": float(np.mean(diffusion_gain_over_warm_per)),
        "xy_worst_pair_index": int(df.iloc[worst_idx]["pair_index"]),
        "xy_worst_case_num": int(df.iloc[worst_idx]["case_num"]),
        "shape_mse": float(np.mean(shape_mse_vals)) if shape_mse_vals else float("nan"),
        "shape_mae": float(np.mean(shape_mae_vals)) if shape_mae_vals else float("nan"),
        "latent_mse": float(np.mean(latent_mse_per)),
        "warm_latent_mse": float(np.mean(warm_latent_mse_per)),
        "delta_norm_mse": float(np.mean(delta_norm_mse_per)),
        "warm_delta_norm_mse": float(np.mean(warm_delta_norm_mse_per)),
        "delta_cosine_mean": float(np.mean(delta_cosine_per)),
        "warm_delta_cosine_mean": float(np.mean(warm_delta_cosine_per)),
        "aoa_mae": float(np.mean(np.abs(aoa_err_per))),
        "aoa_warm_mae": float(np.mean(np.abs(aoa_warm_err_per))),
        "aoa_rmse": float(np.sqrt(np.mean(aoa_err_per**2))),
        "aoa_bias": float(np.mean(aoa_err_per)),
        "point_error_mean_l2": geometry_metrics["point_error_mean_l2"],
        "point_error_p95_l2": geometry_metrics["point_error_p95_l2"],
        "point_error_max_l2": geometry_metrics["point_error_max_l2"],
        "middle_band_point_error_mean_l2": geometry_metrics["middle_band_point_error_mean_l2"],
        "middle_band_point_error_p95_l2": geometry_metrics["middle_band_point_error_p95_l2"],
        "middle_band_point_error_max_l2": geometry_metrics["middle_band_point_error_max_l2"],
        "tip_error_l2": geometry_metrics["tip_error_l2"],
        "tip_upper_1_error_l2": geometry_metrics["tip_upper_1_error_l2"],
        "tip_lower_1_error_l2": geometry_metrics["tip_lower_1_error_l2"],
        "airfoil_statistics_generated_vs_true": {
            "max_thickness_generated": mean_stat_dicts(gen_stats, "max_thickness"),
            "max_thickness_true": mean_stat_dicts(true_stats, "max_thickness"),
            "mean_thickness_generated": mean_stat_dicts(gen_stats, "mean_thickness"),
            "mean_thickness_true": mean_stat_dicts(true_stats, "mean_thickness"),
            "x_max_thickness_generated": mean_stat_dicts(gen_stats, "x_max_thickness"),
            "x_max_thickness_true": mean_stat_dicts(true_stats, "x_max_thickness"),
            "max_camber_abs_generated": mean_stat_dicts(gen_stats, "max_camber_abs"),
            "max_camber_abs_true": mean_stat_dicts(true_stats, "max_camber_abs"),
            "mean_camber_generated": mean_stat_dicts(gen_stats, "mean_camber"),
            "mean_camber_true": mean_stat_dicts(true_stats, "mean_camber"),
            "x_max_camber_abs_generated": mean_stat_dicts(gen_stats, "x_max_camber_abs"),
            "x_max_camber_abs_true": mean_stat_dicts(true_stats, "x_max_camber_abs"),
            "le_thickness_mean_generated": mean_stat_dicts(gen_stats, "le_thickness_mean"),
            "le_thickness_mean_true": mean_stat_dicts(true_stats, "le_thickness_mean"),
            "le_thickness_max_generated": mean_stat_dicts(gen_stats, "le_thickness_max"),
            "le_thickness_max_true": mean_stat_dicts(true_stats, "le_thickness_max"),
            "le_camber_mean_generated": mean_stat_dicts(gen_stats, "le_camber_mean"),
            "le_camber_mean_true": mean_stat_dicts(true_stats, "le_camber_mean"),
        },
        "strategy": "model_b_teacher_forced_one_step",
    }

    plot_true_vs_generated(
        curr_xy_r,
        target_xy_r,
        gen_xy_r,
        alpha_true,
        alpha_pred,
        plot_dir,
        ensure_dir,
        filename=f"teacher_forced_one_step_{dataset_label}.png",
        selected_indices=_default_plot_indices(len(gen_xy_r)),
        titles=("current", "target next", "generated next"),
    )
    return metrics, df


def build_teacher_forced_debug_analysis(per_pair_df: pd.DataFrame) -> dict:
    if per_pair_df.empty:
        return {"n_pairs": 0}
    return {
        "n_pairs": int(len(per_pair_df)),
        "diffusion_better_than_warm_fraction": float(np.mean(per_pair_df["xy_mse"] < per_pair_df["warm_xy_mse"])),
        "diffusion_gain_over_warm_mean": float(np.mean(per_pair_df["diffusion_gain_over_warm"])),
        "diffusion_gain_over_warm_median": float(np.median(per_pair_df["diffusion_gain_over_warm"])),
        "warm_xy_mse_mean": float(np.mean(per_pair_df["warm_xy_mse"])),
        "full_xy_mse_mean": float(np.mean(per_pair_df["xy_mse"])),
        "warm_latent_mse_mean": float(np.mean(per_pair_df["warm_latent_mse"])),
        "full_latent_mse_mean": float(np.mean(per_pair_df["latent_mse"])),
        "true_delta_raw_norm_mean": float(np.mean(per_pair_df["true_delta_raw_norm"])),
        "pred_delta_raw_norm_mean": float(np.mean(per_pair_df["pred_delta_raw_norm"])),
        "diffusion_delta_change_norm_mean": float(np.mean(per_pair_df["diffusion_delta_change_norm"])),
        "xy_mse_vs_true_delta_raw_norm_corr": _safe_corrcoef(per_pair_df["xy_mse"], per_pair_df["true_delta_raw_norm"]),
        "xy_mse_vs_pred_delta_raw_norm_corr": _safe_corrcoef(per_pair_df["xy_mse"], per_pair_df["pred_delta_raw_norm"]),
        "xy_mse_vs_diffusion_delta_change_norm_corr": _safe_corrcoef(per_pair_df["xy_mse"], per_pair_df["diffusion_delta_change_norm"]),
        "worst_pairs_top10": (
            per_pair_df.sort_values("xy_mse", ascending=False)
            .head(10)[
                [
                    "pair_index",
                    "case_num",
                    "step_curr",
                    "step_next",
                    "xy_mse",
                    "warm_xy_mse",
                    "diffusion_gain_over_warm",
                    "latent_mse",
                    "warm_latent_mse",
                    "true_delta_raw_norm",
                    "pred_delta_raw_norm",
                    "diffusion_delta_change_norm",
                    "delta_cosine",
                    "warm_delta_cosine",
                ]
            ]
            .to_dict(orient="records")
        ),
    }


def collect_rollout_debug_traces(
    bae_model,
    unet,
    warm_start_head,
    sampler,
    trajectory,
    norm_stats,
    device: str,
    *,
    seed: int,
):
    case_init_xy = np.asarray(trajectory["case_init_airfoils_np"], dtype=np.float32)
    case_final_xy = np.asarray(trajectory["case_final_airfoils_np"], dtype=np.float32)
    case_nums = np.asarray(trajectory.get("case_nums_np", np.arange(len(case_init_xy), dtype=np.int64)), dtype=np.int64)
    selected_local_idx = np.asarray(_default_plot_indices(len(case_nums)), dtype=np.int64)
    if selected_local_idx.size == 0:
        return pd.DataFrame()

    rng = torch.Generator(device=device)
    rng.manual_seed(int(seed))
    delta_mean = torch.from_numpy(norm_stats["delta_mean"]).to(device)
    delta_scale = torch.from_numpy(norm_stats["delta_scale"]).to(device)
    target_latents = encode_airfoils(bae_model, case_final_xy[selected_local_idx], device=device)
    z = torch.from_numpy(encode_airfoils(bae_model, case_init_xy[selected_local_idx], device=device)).to(device).float()
    condition_paths = [
        normalize_conditions(np.asarray(trajectory["case_rollout_conditions_list"][int(i)], dtype=np.float32))
        for i in selected_local_idx
    ]
    n_steps_per_case = np.asarray([min(MAX_INFERENCE_STEPS, max(1, len(c_path) - 1)) for c_path in condition_paths], dtype=np.int64)
    max_steps = int(n_steps_per_case.max()) if len(n_steps_per_case) else 0
    target_xy_r = np.asarray([renorm_airfoil(x) for x in case_final_xy[selected_local_idx]], dtype=np.float32)
    rows = []

    unet.eval()
    if warm_start_head is not None:
        warm_start_head.eval()
    with torch.no_grad():
        for step_idx in range(max_steps):
            active_local = np.nonzero(n_steps_per_case > step_idx)[0]
            if len(active_local) == 0:
                continue
            active_tensor_idx = torch.as_tensor(active_local, dtype=torch.long, device=device)
            z_active = z.index_select(0, active_tensor_idx)
            c_curr_batch = np.concatenate([condition_paths[int(i)][step_idx: step_idx + 1] for i in active_local], axis=0)
            c_next_batch = np.concatenate([condition_paths[int(i)][step_idx + 1: step_idx + 2] for i in active_local], axis=0)
            c = torch.from_numpy(build_condition_tensor(c_curr_batch, c_next_batch)).to(device).float()
            delta_start, alpha_start = predict_warm_start_initial_state(
                warm_start_head=warm_start_head,
                z_curr=z_active,
                c=c,
                sampler=sampler,
                rng=rng,
            )
            warm_delta_raw = denormalize_delta(torch.clamp(delta_start, 0.0, 1.0), delta_mean, delta_scale)
            z_warm = z_active + warm_delta_raw
            delta_norm, _ = sampler.sample_airfoil(unet, delta_start, alpha_start, c, z_active, T=sampler.T)
            delta_raw = denormalize_delta(torch.clamp(delta_norm, 0.0, 1.0), delta_mean, delta_scale)
            z_next_pred = z_active + delta_raw

            z_active_np = z_active.detach().cpu().numpy().astype(np.float32)
            z_warm_np = z_warm.detach().cpu().numpy().astype(np.float32)
            z_next_pred_np = z_next_pred.detach().cpu().numpy().astype(np.float32)
            curr_xy = decode_latents(bae_model, z_active_np, device=device)
            warm_xy = decode_latents(bae_model, z_warm_np, device=device)
            pred_xy = decode_latents(bae_model, z_next_pred_np, device=device)

            for pos, local_i in enumerate(active_local):
                tgt_lat = target_latents[int(local_i)]
                tgt_xy = target_xy_r[int(local_i)]
                curr_xy_r = renorm_airfoil(curr_xy[pos])
                warm_xy_r = renorm_airfoil(warm_xy[pos])
                pred_xy_r = renorm_airfoil(pred_xy[pos])
                rows.append(
                    {
                        "selected_plot_index": int(selected_local_idx[int(local_i)]),
                        "case_num": int(case_nums[selected_local_idx[int(local_i)]]),
                        "rollout_step": int(step_idx),
                        "z_curr_norm": float(np.linalg.norm(z_active_np[pos].reshape(-1))),
                        "target_latent_distance_before": float(np.linalg.norm((z_active_np[pos] - tgt_lat).reshape(-1))),
                        "target_latent_distance_warm": float(np.linalg.norm((z_warm_np[pos] - tgt_lat).reshape(-1))),
                        "target_latent_distance_after": float(np.linalg.norm((z_next_pred_np[pos] - tgt_lat).reshape(-1))),
                        "warm_delta_raw_norm": float(np.linalg.norm(warm_delta_raw[pos].detach().cpu().numpy().reshape(-1))),
                        "pred_delta_raw_norm": float(np.linalg.norm(delta_raw[pos].detach().cpu().numpy().reshape(-1))),
                        "diffusion_delta_change_norm": float(np.linalg.norm((z_next_pred_np[pos] - z_warm_np[pos]).reshape(-1))),
                        "target_xy_mse_before": float(np.mean((np.asarray(curr_xy_r, dtype=np.float32) - tgt_xy) ** 2)) if curr_xy_r is not None else float("nan"),
                        "target_xy_mse_warm": float(np.mean((np.asarray(warm_xy_r, dtype=np.float32) - tgt_xy) ** 2)) if warm_xy_r is not None else float("nan"),
                        "target_xy_mse_after": float(np.mean((np.asarray(pred_xy_r, dtype=np.float32) - tgt_xy) ** 2)) if pred_xy_r is not None else float("nan"),
                        "diffusion_gain_over_warm": float(np.mean((np.asarray(warm_xy_r, dtype=np.float32) - tgt_xy) ** 2) - np.mean((np.asarray(pred_xy_r, dtype=np.float32) - tgt_xy) ** 2)) if (warm_xy_r is not None and pred_xy_r is not None) else float("nan"),
                    }
                )
            z[active_tensor_idx] = z_next_pred
    return pd.DataFrame(rows)


def build_rollout_trace_summary(trace_df: pd.DataFrame) -> dict:
    if trace_df.empty:
        return {"n_trace_rows": 0}
    return {
        "n_trace_rows": int(len(trace_df)),
        "selected_cases": sorted(int(v) for v in trace_df["case_num"].unique().tolist()),
        "mean_target_latent_distance_before": float(np.mean(trace_df["target_latent_distance_before"])),
        "mean_target_latent_distance_after": float(np.mean(trace_df["target_latent_distance_after"])),
        "mean_target_xy_mse_before": float(np.nanmean(trace_df["target_xy_mse_before"])),
        "mean_target_xy_mse_after": float(np.nanmean(trace_df["target_xy_mse_after"])),
        "mean_diffusion_gain_over_warm": float(np.nanmean(trace_df["diffusion_gain_over_warm"])),
        "diffusion_better_than_warm_fraction": float(np.nanmean(trace_df["diffusion_gain_over_warm"] > 0.0)),
        "distance_reduced_fraction": float(np.mean(trace_df["target_latent_distance_after"] < trace_df["target_latent_distance_before"])),
    }


def build_rollout_step_debug_metrics(trace_df: pd.DataFrame) -> pd.DataFrame:
    if trace_df.empty:
        return pd.DataFrame()
    grouped = (
        trace_df.groupby("rollout_step", as_index=False)
        .agg(
            n_cases=("case_num", "count"),
            target_latent_distance_before_mean=("target_latent_distance_before", "mean"),
            target_latent_distance_warm_mean=("target_latent_distance_warm", "mean"),
            target_latent_distance_after_mean=("target_latent_distance_after", "mean"),
            target_xy_mse_before_mean=("target_xy_mse_before", "mean"),
            target_xy_mse_warm_mean=("target_xy_mse_warm", "mean"),
            target_xy_mse_after_mean=("target_xy_mse_after", "mean"),
            diffusion_gain_over_warm_mean=("diffusion_gain_over_warm", "mean"),
            warm_delta_raw_norm_mean=("warm_delta_raw_norm", "mean"),
            pred_delta_raw_norm_mean=("pred_delta_raw_norm", "mean"),
            diffusion_delta_change_norm_mean=("diffusion_delta_change_norm", "mean"),
        )
        .sort_values("rollout_step")
        .reset_index(drop=True)
    )
    grouped["drift_over_steps"] = grouped["target_latent_distance_after_mean"] - grouped["target_latent_distance_before_mean"]
    return grouped


def evaluate_generation(bae_model, unet, warm_start_head, sampler, trajectory, norm_stats, device: str, plot_dir: Path):
    gen_xy, gen_latents, gen_alpha, n_steps_per_case = rollout_cases(bae_model, unet, warm_start_head, sampler, trajectory, norm_stats, device=device, seed=SEED)
    target_xy = np.asarray(trajectory["case_final_airfoils_np"], dtype=np.float32)
    init_xy = np.asarray(trajectory["case_init_airfoils_np"], dtype=np.float32)
    target_latents = encode_airfoils(bae_model, target_xy, device=device)
    case_nums = np.asarray(trajectory.get("case_nums_np", np.arange(len(target_xy), dtype=np.int64)), dtype=np.int64)

    gen_xy_r = np.asarray([renorm_airfoil(x) for x in gen_xy], dtype=np.float32)
    target_xy_r = np.asarray([renorm_airfoil(x) for x in target_xy], dtype=np.float32)
    diff = gen_xy_r - target_xy_r
    xy_mse_per = np.mean(diff**2, axis=(1, 2))
    xy_mae_per = np.mean(np.abs(diff), axis=(1, 2))
    alpha_true = np.asarray(trajectory["case_final_alpha_np"], dtype=np.float32).reshape(-1, 1)
    geometry_metrics = compute_geometry_error_metrics(gen_xy_r, target_xy_r)
    gen_stats = [airfoil_statistics(xy) for xy in gen_xy_r]
    true_stats = [airfoil_statistics(xy) for xy in target_xy_r]
    shape_dists = [shape_distance(gen_xy_r[i], target_xy_r[i]) for i in range(len(gen_xy_r))]
    shape_mse_vals = [float(d["mse"]) for d in shape_dists if d is not None and np.isfinite(d["mse"])]
    shape_mae_vals = [float(d["mae"]) for d in shape_dists if d is not None and np.isfinite(d["mae"])]
    worst_idx = int(np.argmax(xy_mse_per)) if len(xy_mse_per) else 0

    metrics = {
        "metric_definition": "model_b rollout final vs target final",
        "generated_samples": int(len(gen_xy_r)),
        "dropped_invalid_samples": 0,
        "xy_mse": float(np.mean(diff**2)),
        "xy_mae": float(np.mean(np.abs(diff))),
        "xy_rmse": float(np.sqrt(np.mean(diff**2))),
        "xy_mse_sample_mean": float(np.mean(xy_mse_per)),
        "xy_mse_sample_median": float(np.median(xy_mse_per)),
        "xy_mse_sample_p90": float(np.percentile(xy_mse_per, 90)),
        "xy_mse_sample_p95": float(np.percentile(xy_mse_per, 95)),
        "xy_mse_sample_max": float(np.max(xy_mse_per)),
        "xy_mae_sample_mean": float(np.mean(xy_mae_per)),
        "xy_mae_sample_median": float(np.median(xy_mae_per)),
        "xy_worst_sample_index": int(worst_idx),
        "xy_worst_case_num": int(case_nums[worst_idx]),
        "shape_mse": float(np.mean(shape_mse_vals)) if shape_mse_vals else float("nan"),
        "shape_mae": float(np.mean(shape_mae_vals)) if shape_mae_vals else float("nan"),
        "latent_mse": float(np.mean((gen_latents - target_latents) ** 2)),
        "aoa_mae": float(np.mean(np.abs(gen_alpha - alpha_true))),
        "aoa_rmse": float(np.sqrt(np.mean((gen_alpha - alpha_true) ** 2))),
        "aoa_true_mean": float(np.mean(alpha_true)),
        "aoa_true_std": float(np.std(alpha_true)),
        "aoa_pred_mean": float(np.mean(gen_alpha)),
        "aoa_pred_std": float(np.std(gen_alpha)),
        "aoa_bias": float(np.mean(gen_alpha - alpha_true)),
        "aoa_corr": float(np.corrcoef(alpha_true.reshape(-1), gen_alpha.reshape(-1))[0, 1]) if len(alpha_true) > 1 else float("nan"),
        "point_error_mean_l2": geometry_metrics["point_error_mean_l2"],
        "point_error_p95_l2": geometry_metrics["point_error_p95_l2"],
        "point_error_max_l2": geometry_metrics["point_error_max_l2"],
        "middle_band_point_error_mean_l2": geometry_metrics["middle_band_point_error_mean_l2"],
        "middle_band_point_error_p95_l2": geometry_metrics["middle_band_point_error_p95_l2"],
        "middle_band_point_error_max_l2": geometry_metrics["middle_band_point_error_max_l2"],
        "tip_error_l2": geometry_metrics["tip_error_l2"],
        "tip_upper_1_error_l2": geometry_metrics["tip_upper_1_error_l2"],
        "tip_lower_1_error_l2": geometry_metrics["tip_lower_1_error_l2"],
        "contour_extraction_success_rate": 1.0,
        "airfoil_statistics_generated_vs_true": {
            "max_thickness_generated": mean_stat_dicts(gen_stats, "max_thickness"),
            "max_thickness_true": mean_stat_dicts(true_stats, "max_thickness"),
            "mean_thickness_generated": mean_stat_dicts(gen_stats, "mean_thickness"),
            "mean_thickness_true": mean_stat_dicts(true_stats, "mean_thickness"),
            "x_max_thickness_generated": mean_stat_dicts(gen_stats, "x_max_thickness"),
            "x_max_thickness_true": mean_stat_dicts(true_stats, "x_max_thickness"),
            "max_camber_abs_generated": mean_stat_dicts(gen_stats, "max_camber_abs"),
            "max_camber_abs_true": mean_stat_dicts(true_stats, "max_camber_abs"),
            "mean_camber_generated": mean_stat_dicts(gen_stats, "mean_camber"),
            "mean_camber_true": mean_stat_dicts(true_stats, "mean_camber"),
            "x_max_camber_abs_generated": mean_stat_dicts(gen_stats, "x_max_camber_abs"),
            "x_max_camber_abs_true": mean_stat_dicts(true_stats, "x_max_camber_abs"),
            "le_thickness_mean_generated": mean_stat_dicts(gen_stats, "le_thickness_mean"),
            "le_thickness_mean_true": mean_stat_dicts(true_stats, "le_thickness_mean"),
            "le_thickness_max_generated": mean_stat_dicts(gen_stats, "le_thickness_max"),
            "le_thickness_max_true": mean_stat_dicts(true_stats, "le_thickness_max"),
            "le_camber_mean_generated": mean_stat_dicts(gen_stats, "le_camber_mean"),
            "le_camber_mean_true": mean_stat_dicts(true_stats, "le_camber_mean"),
        },
        "strategy": "model_b",
        "rollout_cases": int(len(gen_xy_r)),
        "rollout_steps_mean": float(np.mean(n_steps_per_case)) if len(n_steps_per_case) else float("nan"),
        "rollout_steps_median": float(np.median(n_steps_per_case)) if len(n_steps_per_case) else float("nan"),
        "rollout_steps_max": int(np.max(n_steps_per_case)) if len(n_steps_per_case) else 0,
    }
    per_case_df = pd.DataFrame(
        {
            "case_num": case_nums,
            "xy_mse": xy_mse_per,
            "xy_mae": xy_mae_per,
            "latent_mse": np.mean((gen_latents - target_latents) ** 2, axis=(1, 2)),
            "aoa_true": alpha_true.reshape(-1),
            "aoa_pred": gen_alpha.reshape(-1),
            "aoa_abs_error": np.abs(gen_alpha.reshape(-1) - alpha_true.reshape(-1)),
        }
    )
    if "case_conditions_np" in trajectory and "case_final_conditions_np" in trajectory:
        curr_cond = np.asarray(trajectory["case_conditions_np"], dtype=np.float32)
        next_cond = np.asarray(trajectory["case_final_conditions_np"], dtype=np.float32)
        for idx, name in enumerate(ACTIVE_CONDITION_NAMES):
            per_case_df[f"curr_{name}"] = curr_cond[:, idx]
            per_case_df[f"next_{name}"] = next_cond[:, idx]
            per_case_df[f"delta_{name}"] = next_cond[:, idx] - curr_cond[:, idx]
    for stat_name in ["max_thickness", "mean_thickness", "x_max_thickness", "max_camber_abs", "le_thickness_max"]:
        per_case_df[f"gen_{stat_name}"] = [
            float(stats.get(stat_name, np.nan)) if stats is not None else float("nan") for stats in gen_stats
        ]
        per_case_df[f"true_{stat_name}"] = [
            float(stats.get(stat_name, np.nan)) if stats is not None else float("nan") for stats in true_stats
        ]
        per_case_df[f"abs_err_{stat_name}"] = np.abs(per_case_df[f"gen_{stat_name}"] - per_case_df[f"true_{stat_name}"])
    plot_true_vs_generated(init_xy, target_xy_r, gen_xy_r, alpha_true, gen_alpha, plot_dir, ensure_dir)
    debug_analysis = build_debug_analysis(per_case_df)
    return metrics, per_case_df, debug_analysis


def main(prepared):
    set_seed(SEED)
    device = resolve_device()
    output_dir = ensure_dir(Path(OUTPUT_DIR or LOCAL_ROOT / "outputs" / f"frac{TRAIN_FRACTION:g}"))
    csv_dir = ensure_dir(output_dir / "metrics" / "csv")
    plot_dir = ensure_dir(output_dir / "plots")

    #Trajectory consist of pair_curr_airfoils_np, pair_next_airfoils_np, pair_conditions_np, pair_next_conditions_np, pair_slice_curr_np, pair_slice_next_np
    train_traj = prepared["train_trajectory"] 
    val_traj = prepared["val_trajectory"]
    test_traj = prepared["test_trajectory"]

    train_airfoils_np = np.asarray(prepared["airfoils_train_np"], dtype=np.float32)
    val_airfoils_np = np.asarray(prepared["airfoils_val_np"], dtype=np.float32)

    #Bezier Autonencoder initialization and training/loading
    bae_model = build_ae(device)
    bae_model, ae_stats, ae_loaded_from_checkpoint = train_or_load_ae(bae_model,train_airfoils_np,val_airfoils_np,device,)

    #determine number of training paires from the fraction
    n_train = max(1, int(len(train_traj["pair_curr_airfoils_np"]) * float(TRAIN_FRACTION) / 100.0))
    for key in list(train_traj.keys()):
        if key.startswith("pair_") and hasattr(train_traj[key], "__len__") and len(train_traj[key]) == len(train_traj["pair_curr_airfoils_np"]):
            train_traj[key] = train_traj[key][:n_train]

    #dictionary with {z_curr, z_next, alpha_curr, alpha_next, conditions, kept_pairs, dropped_pairs} for training and validation sets
    train_split = build_latent_split(bae_model, train_traj, device, filter_small_steps=True) 
    val_split = build_latent_split(bae_model, val_traj, device, filter_small_steps=False)
    test_split = build_latent_split(bae_model, test_traj, device, filter_small_steps=False)
    #normatization for delta and alpha
    condition_mean, condition_std = compute_condition_normalization(train_split["c_curr"], train_split["c_next"])
    set_condition_norm_stats(condition_mean, condition_std)
    delta_mean, delta_scale = compute_delta_normalization(train_split["z_curr"], train_split["z_next"])
    alpha_mean, alpha_scale = compute_alpha_normalization(train_split["alpha_curr"], train_split["alpha_next"])
    norm_stats = {
        "condition_mean": condition_mean,
        "condition_std": condition_std,
        "delta_mean": delta_mean,
        "delta_scale": delta_scale,
        "alpha_mean": alpha_mean,
        "alpha_scale": alpha_scale,
    }

    save_json(
        {
            "step_compression": STEP_COMPRESSION,
            "kept_pairs": train_split["kept_pairs"],
            "dropped_pairs": train_split["dropped_pairs"],
            "delta_scale_min": float(delta_scale.min()),
            "delta_scale_max": float(delta_scale.max()),
            "delta_scale_mean": float(delta_scale.mean()),
            "condition_mean": condition_mean.tolist(),
            "condition_std": condition_std.tolist(),
            "alpha_mean": alpha_mean.tolist(),
            "alpha_scale": alpha_scale.tolist(),
        },
        output_dir / "metrics" / "bezier_model_b_normalization.json",
    )

    if device == "cuda":
        torch.cuda.empty_cache()

    #Group the training batches and val batches with which we call TRAIN_LOADER and VAL_LOADER
    batch_train = resolve_loader_batch_size(DDM_BATCH_TRAIN, len(train_split["z_curr"]))
    batch_val = resolve_loader_batch_size(DDM_BATCH_TEST, len(val_split["z_curr"]))
    train_loader = DataLoader(
        BezierStepLatentDataset(
            train_split["z_curr"],
            train_split["z_next"],  
            normalize_conditions(train_split["c_curr"]),
            normalize_conditions(train_split["c_next"]),
            train_split["alpha_curr"],
            train_split["alpha_next"],
        ),
        batch_size=batch_train,
        shuffle=True,
        drop_last=False,
    )
    val_loader = DataLoader(
        BezierStepLatentDataset(
            val_split["z_curr"],
            val_split["z_next"],
            normalize_conditions(val_split["c_curr"]),
            normalize_conditions(val_split["c_next"]),
            val_split["alpha_curr"],
            val_split["alpha_next"],
        ),
        batch_size=batch_val,
        shuffle=False,
        drop_last=False,
    )

    #initialize the UNET and Sampler 
    unet = UNET(**UNET_CFG).to(device)
    warm_start_head = WarmStartDeltaPredictor(
        latent_shape=train_split["z_curr"].shape[1:],
        condition_dim=UNET_CFG["c_dim"],
        hidden_dim=WARM_START_HIDDEN_DIM,
    ).to(device)
    sampler = BaselineSampler_AoA(**SAMPLER_CFG)

    #Train the DDM or load from checkpoint if exists
    unet, history, loaded_ddm = train_or_load_ddm(bae_model, unet, warm_start_head, sampler, train_loader, val_loader, norm_stats, device, csv_dir)
    plot_model_b_loss_history(history, plot_dir, ensure_dir)

    val_one_step_metrics, val_one_step_df = evaluate_teacher_forced_one_step(
        bae_model=bae_model,
        unet=unet,
        warm_start_head=warm_start_head,
        sampler=sampler,
        split=val_split,
        trajectory=val_traj,
        norm_stats=norm_stats,
        device=device,
        plot_dir=plot_dir,
        dataset_label="val",
    )
    test_one_step_metrics, test_one_step_df = evaluate_teacher_forced_one_step(
        bae_model=bae_model,
        unet=unet,
        warm_start_head=warm_start_head,
        sampler=sampler,
        split=test_split,
        trajectory=test_traj,
        norm_stats=norm_stats,
        device=device,
        plot_dir=plot_dir,
        dataset_label="test",
    )
    val_one_step_df.to_csv(csv_dir / "teacher_forced_one_step_val_metrics.csv", index=False)
    test_one_step_df.to_csv(csv_dir / "teacher_forced_one_step_test_metrics.csv", index=False)
    val_one_step_debug = build_teacher_forced_debug_analysis(val_one_step_df)
    test_one_step_debug = build_teacher_forced_debug_analysis(test_one_step_df)
    save_json(val_one_step_metrics, output_dir / "metrics" / "teacher_forced_one_step_val_summary.json")
    save_json(test_one_step_metrics, output_dir / "metrics" / "teacher_forced_one_step_test_summary.json")
    save_json(val_one_step_debug, output_dir / "metrics" / "teacher_forced_one_step_val_debug.json")
    save_json(test_one_step_debug, output_dir / "metrics" / "teacher_forced_one_step_test_debug.json")
    save_json(
        format_metrics_for_readability(val_one_step_metrics),
        output_dir / "metrics" / "teacher_forced_one_step_val_summary_readable.json",
    )
    save_json(
        format_metrics_for_readability(test_one_step_metrics),
        output_dir / "metrics" / "teacher_forced_one_step_test_summary_readable.json",
    )

    #evaluate the DDM by rolling out the test trajectories with stepwise delta prediction and additive application.
    test_metrics, rollout_per_case_df, debug_analysis = evaluate_generation(bae_model, unet, warm_start_head, sampler, test_traj, norm_stats, device, plot_dir)
    set_seed(SEED)

    #chainplot,metric summary json and per case metric csv saving
    plot_model_b_step_chain(
        bae_model=bae_model,
        unet=unet,
        sampler=sampler,
        trajectory=test_traj,
        norm_stats=norm_stats,
        device=device,
        plot_dir=plot_dir,
        ensure_dir_fn=ensure_dir,
        normalize_conditions_fn=normalize_conditions,
        build_condition_tensor_fn=build_condition_tensor,
        normalize_delta_fn=normalize_delta,
        denormalize_delta_fn=denormalize_delta,
        decode_latents_fn=decode_latents,
        warm_start_head=warm_start_head,
        predict_warm_start_initial_state_fn=predict_warm_start_initial_state,
        renorm_airfoil_fn=renorm_airfoil,
        step_compression=STEP_COMPRESSION,
    )
    rollout_trace_df = collect_rollout_debug_traces(
        bae_model=bae_model,
        unet=unet,
        warm_start_head=warm_start_head,
        sampler=sampler,
        trajectory=test_traj,
        norm_stats=norm_stats,
        device=device,
        seed=SEED,
    )
    rollout_trace_df.to_csv(csv_dir / "rollout_selected_case_traces.csv", index=False)
    rollout_trace_summary = build_rollout_trace_summary(rollout_trace_df)
    rollout_step_debug_df = build_rollout_step_debug_metrics(rollout_trace_df)
    rollout_step_debug_df.to_csv(csv_dir / "rollout_step_debug_metrics.csv", index=False)
    rollout_per_case_df.to_csv(csv_dir / "rollout_per_case_metrics.csv", index=False)
    rollout_per_case_df.sort_values("xy_mse", ascending=False).head(100).to_csv(csv_dir / "rollout_debug_worst100.csv", index=False)
    save_json(test_metrics, output_dir / "metrics" / "metrics_summary.json")
    save_json(format_metrics_for_readability(test_metrics), output_dir / "metrics" / "metrics_summary_readable.json")
    save_json(debug_analysis, output_dir / "metrics" / "debug_analysis.json")
    save_json(rollout_trace_summary, output_dir / "metrics" / "rollout_trace_summary.json")
    save_json(rollout_step_debug_df.to_dict(orient="records"), output_dir / "metrics" / "rollout_step_debug_metrics.json")
    save_json(
        {
            "model": MODEL_ALIAS,
            "shared_from": SHARED_AE_SOURCE_ALIAS,
            "step_compression": STEP_COMPRESSION,
            "epochs": DDM_TRAIN_EPOCHS,
            "loaded_ae_from_checkpoint": bool(ae_loaded_from_checkpoint),
            "loaded_ddm_from_checkpoint": bool(loaded_ddm),
            "history_csv": "csv/training_history_bezier_model_b.csv",
            "teacher_forced_one_step_val_csv": "csv/teacher_forced_one_step_val_metrics.csv",
            "teacher_forced_one_step_test_csv": "csv/teacher_forced_one_step_test_metrics.csv",
            "teacher_forced_one_step_val_summary": "metrics/teacher_forced_one_step_val_summary.json",
            "teacher_forced_one_step_test_summary": "metrics/teacher_forced_one_step_test_summary.json",
            "teacher_forced_one_step_val_debug": "metrics/teacher_forced_one_step_val_debug.json",
            "teacher_forced_one_step_test_debug": "metrics/teacher_forced_one_step_test_debug.json",
            "rollout_per_case_metrics_csv": "csv/rollout_per_case_metrics.csv",
            "rollout_selected_case_traces_csv": "csv/rollout_selected_case_traces.csv",
            "rollout_trace_summary": "metrics/rollout_trace_summary.json",
            "rollout_step_debug_metrics_csv": "csv/rollout_step_debug_metrics.csv",
            "rollout_step_debug_metrics_json": "metrics/rollout_step_debug_metrics.json",
            "true_vs_generated_plot": "plots/true_vs_generated_bezier_model_b.png",
            "teacher_forced_one_step_val_plot": "plots/teacher_forced_one_step_val.png",
            "teacher_forced_one_step_test_plot": "plots/teacher_forced_one_step_test.png",
            "step_chain_plot": "plots/bezier_model_b_step_chain.png",
            "sampler": SAMPLER_CFG,
            "unet": UNET_CFG,
            "use_condition_deltas": bool(USE_CONDITION_DELTAS),
            "warm_start": {
                "enabled": bool(WARM_START_ENABLE),
                "hidden_dim": int(WARM_START_HIDDEN_DIM),
                "loss_weight": float(WARM_START_LOSS_WEIGHT),
            },
            "state_noise_augmentation": {
                "enabled": bool(STATE_NOISE_AUGMENT_ENABLE),
                "sigma_fraction_of_step_rms": float(STATE_NOISE_AUGMENT_SIGMA_FRAC),
                "applied_to": "z_curr_during_training_only",
                "target_correction": "delta_target = z_next - (z_curr + eps)",
            },
            "decoded_geometry_loss": {
                "decoded_thickness_weight": DDM_DECODED_THICKNESS_WEIGHT,
                "decoded_thickness_le_weight": DDM_DECODED_THICKNESS_LE_WEIGHT,
                "decoded_thickness_le_x": DDM_DECODED_THICKNESS_LE_X,
                "decoded_front_contour_weight": DDM_DECODED_FRONT_CONTOUR_WEIGHT,
                "decoded_front_contour_x": DDM_DECODED_FRONT_CONTOUR_X,
                "decoded_front_contour_lower_weight": DDM_DECODED_FRONT_CONTOUR_LOWER_WEIGHT,
                "condition_cl_gain": DDM_COND_GEOM_CL_GAIN,
                "condition_area_gain": DDM_COND_GEOM_AREA_GAIN,
                "condition_progress_gain": DDM_COND_GEOM_PROGRESS_GAIN,
                "condition_geom_t_max_frac": DDM_COND_GEOM_T_MAX_FRAC,
            },
            "ae_checkpoint": str(AE_STATE_PATH),
            "ddm_checkpoint": str(DDM_STATE_PATH),
            "ae_stats": ae_stats,
        },
        output_dir / "metrics" / "run_metadata.json",
    )
    print(f"Bezier Model B metrics: {output_dir / 'metrics' / 'metrics_summary.json'}")
