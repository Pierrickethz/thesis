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
        from .plotting import (
            plot_candidate_selector_loss_history,
            plot_combined_training_histories,
            plot_model_b_loss_history,
            plot_model_b_step_chain,
            plot_true_vs_generated,
        )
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
    plot_candidate_selector_loss_history = _plotting.plot_candidate_selector_loss_history
    plot_combined_training_histories = _plotting.plot_combined_training_histories
    plot_model_b_loss_history = _plotting.plot_model_b_loss_history
    plot_model_b_step_chain = _plotting.plot_model_b_step_chain
    plot_true_vs_generated = _plotting.plot_true_vs_generated


DATA_DIR = None
OUTPUT_DIR = None
DEVICE = "auto"

LOADING_AE = True
LOADING_DDM = True
LOADING_SCORER = True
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
WARM_START_ENABLE = True
WARM_START_HIDDEN_DIM = 512
WARM_START_LOSS_WEIGHT = 0.01
CANDIDATE_SELECTION_ENABLE = True
CANDIDATE_SELECTION_K = 8
CANDIDATE_SCORER_HIDDEN_DIM = 512
CANDIDATE_SCORER_EPOCHS = 40
CANDIDATE_SCORER_LR = 1e-3
CANDIDATE_SCORER_BATCH = 128
CANDIDATE_SCORER_TRAIN_PAIRS = 4096
CANDIDATE_SCORER_VAL_PAIRS = 1024
CANDIDATE_SCORER_ALPHA_WEIGHT = 0.1
CANDIDATE_SCORER_DELTA_WEIGHT = 0.25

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
MODEL_ALIAS = "model_b_candidate_step_selection"
SHARED_AE_SOURCE_ALIAS = "model_a_newAE"
AE_CHECKPOINT_DIR = LOCAL_ROOT / "checkpoint_ae"
AE_STATE_PATH = MODEL_A_ROOT / "checkpoint_ae" / "ae_state_dict.pt"
AE_STATS_PATH = MODEL_A_ROOT / "checkpoint_ae" / "ae_stats.pt"
MODEL_A_AE_STATE_PATH = AE_STATE_PATH
MODEL_A_AE_STATS_PATH = AE_STATS_PATH
DDM_CHECKPOINT_DIR = LOCAL_ROOT / "checkpoint_ddm"
DDM_STATE_PATH = None
DDM_STATS_PATH = None
SCORER_CHECKPOINT_DIR = LOCAL_ROOT / "checkpoint_selector"
SCORER_STATE_PATH = None
SCORER_STATS_PATH = None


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
    if CANDIDATE_SELECTION_ENABLE:
        parts.append(f"candselk{int(CANDIDATE_SELECTION_K):02d}")
    if not parts:
        return "base"
    return "_".join(parts)


def _refresh_condition_variant_paths() -> None:
    global DDM_STATE_PATH, DDM_STATS_PATH, SCORER_STATE_PATH, SCORER_STATS_PATH
    variant_tag = condition_output_tag()
    DDM_STATE_PATH = DDM_CHECKPOINT_DIR / f"ddm_model_b_{variant_tag}_unet_state_dict.pt"
    DDM_STATS_PATH = DDM_CHECKPOINT_DIR / f"ddm_model_b_{variant_tag}_stats.pt"
    SCORER_STATE_PATH = SCORER_CHECKPOINT_DIR / f"candidate_selector_{variant_tag}_state_dict.pt"
    SCORER_STATS_PATH = SCORER_CHECKPOINT_DIR / f"candidate_selector_{variant_tag}_stats.pt"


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


class CandidateScorerDataset(Dataset):
    def __init__(self, z_curr, c, delta_norm, alpha_pred_norm, quality):
        self.z_curr = np.asarray(z_curr, dtype=np.float32)
        self.c = np.asarray(c, dtype=np.float32)
        self.delta_norm = np.asarray(delta_norm, dtype=np.float32)
        self.alpha_pred_norm = np.asarray(alpha_pred_norm, dtype=np.float32).reshape(-1, 1)
        self.quality = np.asarray(quality, dtype=np.float32).reshape(-1, 1)

    def __len__(self):
        return int(self.z_curr.shape[0])

    def __getitem__(self, idx):
        return (
            torch.from_numpy(self.z_curr[idx].copy()),
            torch.from_numpy(self.c[idx].copy()),
            torch.from_numpy(self.delta_norm[idx].copy()),
            torch.from_numpy(self.alpha_pred_norm[idx].copy()),
            torch.from_numpy(self.quality[idx].copy()),
        )


class CandidateStepScorer(nn.Module):
    def __init__(self, latent_shape, condition_dim: int, hidden_dim: int = 512):
        super().__init__()
        self.latent_shape = tuple(int(v) for v in latent_shape)
        latent_flat_dim = int(np.prod(self.latent_shape))
        in_dim = latent_flat_dim + int(condition_dim) + latent_flat_dim + 1
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, 1),
        )

    def forward(
        self,
        z_curr: torch.Tensor,
        c: torch.Tensor,
        delta_norm: torch.Tensor,
        alpha_pred_norm: torch.Tensor,
    ) -> torch.Tensor:
        x = torch.cat(
            [
                z_curr.flatten(1),
                c.flatten(1),
                delta_norm.flatten(1),
                alpha_pred_norm.view(alpha_pred_norm.shape[0], 1),
            ],
            dim=1,
        )
        return self.net(x)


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


def _subsample_split(split: dict, max_pairs: int, seed: int) -> dict:
    n_items = int(len(split["z_curr"]))
    if max_pairs <= 0 or n_items <= max_pairs:
        return {key: (value.copy() if isinstance(value, np.ndarray) else value) for key, value in split.items()}
    rng = np.random.default_rng(int(seed))
    keep_idx = np.sort(rng.choice(n_items, size=int(max_pairs), replace=False))
    subset = {}
    for key, value in split.items():
        if isinstance(value, np.ndarray) and len(value) == n_items:
            subset[key] = value[keep_idx].copy()
        else:
            subset[key] = value
    subset["kept_pairs"] = int(len(keep_idx))
    subset["dropped_pairs"] = int(max(0, n_items - len(keep_idx)))
    return subset


def sample_candidate_bank(
    unet,
    warm_start_head,
    sampler,
    scorer,
    z_curr: torch.Tensor,
    c: torch.Tensor,
    delta_mean: torch.Tensor,
    delta_scale: torch.Tensor,
    rng: torch.Generator,
    num_candidates: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None]:
    delta_candidates = []
    alpha_candidates = []
    z_next_candidates = []
    score_candidates = []
    for _ in range(int(num_candidates)):
        delta_start, alpha_start = predict_warm_start_initial_state(
            warm_start_head=warm_start_head,
            z_curr=z_curr,
            c=c,
            sampler=sampler,
            rng=rng,
        )
        delta_norm, alpha_pred_norm = sampler.sample_airfoil(unet, delta_start, alpha_start, c, z_curr, T=sampler.T)
        delta_raw = denormalize_delta(torch.clamp(delta_norm, 0.0, 1.0), delta_mean, delta_scale)
        z_pred_next = z_curr + delta_raw
        delta_candidates.append(delta_norm)
        alpha_candidates.append(alpha_pred_norm)
        z_next_candidates.append(z_pred_next)
        if scorer is not None and CANDIDATE_SELECTION_ENABLE:
            score_candidates.append(scorer(z_curr, c, delta_norm, alpha_pred_norm))

    delta_stack = torch.stack(delta_candidates, dim=1)
    alpha_stack = torch.stack(alpha_candidates, dim=1)
    z_next_stack = torch.stack(z_next_candidates, dim=1)
    score_stack = torch.stack(score_candidates, dim=1).squeeze(-1) if score_candidates else None
    return delta_stack, alpha_stack, z_next_stack, score_stack


def select_best_candidate(
    delta_candidates: torch.Tensor,
    alpha_candidates: torch.Tensor,
    z_next_candidates: torch.Tensor,
    score_candidates: torch.Tensor | None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    batch_size = delta_candidates.shape[0]
    if score_candidates is None or score_candidates.numel() == 0:
        best_idx = torch.zeros(batch_size, dtype=torch.long, device=delta_candidates.device)
    else:
        best_idx = torch.argmax(score_candidates, dim=1)
    gather_delta = best_idx.view(batch_size, 1, 1, 1).expand(-1, 1, *delta_candidates.shape[2:])
    gather_alpha = best_idx.view(batch_size, 1, 1).expand(-1, 1, alpha_candidates.shape[-1])
    gather_z = best_idx.view(batch_size, 1, 1, 1).expand(-1, 1, *z_next_candidates.shape[2:])
    best_delta = torch.gather(delta_candidates, 1, gather_delta).squeeze(1)
    best_alpha = torch.gather(alpha_candidates, 1, gather_alpha).squeeze(1)
    best_z_next = torch.gather(z_next_candidates, 1, gather_z).squeeze(1)
    return best_delta, best_alpha, best_z_next, best_idx


def build_candidate_scorer_examples(
    unet,
    warm_start_head,
    sampler,
    split: dict,
    norm_stats: dict,
    device: str,
    *,
    num_candidates: int,
    max_pairs: int,
    seed: int,
):
    subset = _subsample_split(split, max_pairs=max_pairs, seed=seed)
    z_curr_np = np.asarray(subset["z_curr"], dtype=np.float32)
    z_next_np = np.asarray(subset["z_next"], dtype=np.float32)
    c_curr_norm = normalize_conditions(subset["c_curr"])
    c_next_norm = normalize_conditions(subset["c_next"])
    alpha_next_norm_np = normalize_alpha(subset["alpha_next"], norm_stats["alpha_mean"], norm_stats["alpha_scale"])
    delta_mean = torch.from_numpy(norm_stats["delta_mean"]).to(device)
    delta_scale = torch.from_numpy(norm_stats["delta_scale"]).to(device)
    alpha_next_norm_t = torch.from_numpy(alpha_next_norm_np.astype(np.float32)).to(device).float()
    true_delta_norm_t = normalize_delta(
        torch.from_numpy(z_next_np).to(device).float() - torch.from_numpy(z_curr_np).to(device).float(),
        delta_mean,
        delta_scale,
    )
    batch_size = resolve_loader_batch_size(CANDIDATE_SCORER_BATCH, len(z_curr_np))
    rng = torch.Generator(device=device)
    rng.manual_seed(int(seed))

    out_z_curr = []
    out_c = []
    out_delta = []
    out_alpha = []
    out_quality = []

    unet.eval()
    if warm_start_head is not None:
        warm_start_head.eval()
    with torch.no_grad():
        for start in range(0, len(z_curr_np), batch_size):
            end = min(start + batch_size, len(z_curr_np))
            z_curr = torch.from_numpy(z_curr_np[start:end]).to(device).float()
            z_next = torch.from_numpy(z_next_np[start:end]).to(device).float()
            c = torch.from_numpy(build_condition_tensor(c_curr_norm[start:end], c_next_norm[start:end])).to(device).float()
            true_delta_norm = true_delta_norm_t[start:end]
            alpha_true_norm = alpha_next_norm_t[start:end]

            delta_cands, alpha_cands, z_next_cands, _ = sample_candidate_bank(
                unet=unet,
                warm_start_head=warm_start_head,
                sampler=sampler,
                scorer=None,
                z_curr=z_curr,
                c=c,
                delta_mean=delta_mean,
                delta_scale=delta_scale,
                rng=rng,
                num_candidates=num_candidates,
            )

            for cand_idx in range(int(num_candidates)):
                delta_norm = delta_cands[:, cand_idx]
                alpha_pred_norm = alpha_cands[:, cand_idx]
                z_pred_next = z_next_cands[:, cand_idx]
                latent_mse = torch.mean((z_pred_next - z_next) ** 2, dim=(1, 2))
                delta_norm_mse = torch.mean((delta_norm - true_delta_norm) ** 2, dim=(1, 2))
                alpha_abs = torch.abs(alpha_pred_norm.view(-1, 1) - alpha_true_norm.view(-1, 1)).view(-1)
                quality = -(
                    latent_mse
                    + CANDIDATE_SCORER_DELTA_WEIGHT * delta_norm_mse
                    + CANDIDATE_SCORER_ALPHA_WEIGHT * alpha_abs
                )
                out_z_curr.append(z_curr.detach().cpu().numpy().astype(np.float32))
                out_c.append(c.detach().cpu().numpy().astype(np.float32))
                out_delta.append(delta_norm.detach().cpu().numpy().astype(np.float32))
                out_alpha.append(alpha_pred_norm.detach().cpu().numpy().astype(np.float32))
                out_quality.append(quality.detach().cpu().numpy().astype(np.float32).reshape(-1, 1))

    return {
        "z_curr": np.concatenate(out_z_curr, axis=0),
        "c": np.concatenate(out_c, axis=0),
        "delta_norm": np.concatenate(out_delta, axis=0),
        "alpha_pred_norm": np.concatenate(out_alpha, axis=0),
        "quality": np.concatenate(out_quality, axis=0),
    }


def train_or_load_candidate_scorer(
    unet,
    warm_start_head,
    scorer,
    sampler,
    train_split,
    val_split,
    norm_stats,
    device: str,
    csv_dir: Path,
):
    ensure_dir(SCORER_CHECKPOINT_DIR)
    if LOADING_SCORER and SCORER_STATE_PATH.exists() and SCORER_STATS_PATH.exists():
        print(f"Loading candidate selector checkpoint: {SCORER_STATE_PATH}")
        scorer.load_state_dict(torch.load(SCORER_STATE_PATH, map_location=device))
        stats = torch.load(SCORER_STATS_PATH, map_location="cpu", weights_only=False)
        return scorer, stats.get("history", {"epoch": [], "train_loss": [], "val_loss": []}), True

    print("Training candidate selector from sampled model_b step candidates.")
    train_examples = build_candidate_scorer_examples(
        unet=unet,
        warm_start_head=warm_start_head,
        sampler=sampler,
        split=train_split,
        norm_stats=norm_stats,
        device=device,
        num_candidates=CANDIDATE_SELECTION_K,
        max_pairs=CANDIDATE_SCORER_TRAIN_PAIRS,
        seed=SEED,
    )
    val_examples = build_candidate_scorer_examples(
        unet=unet,
        warm_start_head=warm_start_head,
        sampler=sampler,
        split=val_split,
        norm_stats=norm_stats,
        device=device,
        num_candidates=CANDIDATE_SELECTION_K,
        max_pairs=CANDIDATE_SCORER_VAL_PAIRS,
        seed=SEED + 1,
    )
    train_loader = DataLoader(
        CandidateScorerDataset(**train_examples),
        batch_size=resolve_loader_batch_size(CANDIDATE_SCORER_BATCH, len(train_examples["quality"])),
        shuffle=True,
        drop_last=False,
    )
    val_loader = DataLoader(
        CandidateScorerDataset(**val_examples),
        batch_size=resolve_loader_batch_size(CANDIDATE_SCORER_BATCH, len(val_examples["quality"])),
        shuffle=False,
        drop_last=False,
    )

    scorer = scorer.to(device)
    opt = torch.optim.Adam(scorer.parameters(), lr=CANDIDATE_SCORER_LR)
    history = {"epoch": [], "train_loss": [], "val_loss": []}

    def run_epoch(loader, training: bool):
        scorer.train(training)
        total = 0.0
        n_items = 0
        context = torch.enable_grad() if training else torch.no_grad()
        with context:
            for z_curr, c, delta_norm, alpha_pred_norm, quality in loader:
                z_curr = z_curr.to(device).float()
                c = c.to(device).float()
                delta_norm = delta_norm.to(device).float()
                alpha_pred_norm = alpha_pred_norm.to(device).float()
                quality = quality.to(device).float()
                pred = scorer(z_curr, c, delta_norm, alpha_pred_norm)
                loss = F.mse_loss(pred, quality)
                if training:
                    opt.zero_grad()
                    loss.backward()
                    opt.step()
                bs = z_curr.shape[0]
                total += float(loss.item()) * bs
                n_items += bs
        return total / max(1, n_items)

    for epoch in range(1, CANDIDATE_SCORER_EPOCHS + 1):
        train_loss = run_epoch(train_loader, training=True)
        val_loss = run_epoch(val_loader, training=False)
        history["epoch"].append(int(epoch))
        history["train_loss"].append(float(train_loss))
        history["val_loss"].append(float(val_loss))
        print(f"SCORER[{epoch}] train={train_loss:.2e}, val={val_loss:.2e}")

    pd.DataFrame(history).to_csv(csv_dir / "training_history_candidate_selector.csv", index=False)
    torch.save(scorer.state_dict(), SCORER_STATE_PATH)
    torch.save({"history": history}, SCORER_STATS_PATH)
    return scorer, history, False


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
                #true normalized delta
                delta = normalize_delta(z_next - z_curr, delta_mean, delta_scale)
                loss_warmstart = torch.tensor(0.0, device=device)
                if warm_start_head is not None and WARM_START_ENABLE:
                    delta_init_pred, alpha_init_pred = warm_start_head(z_curr, c)
                    loss_warmstart = F.mse_loss(delta_init_pred, delta) + F.mse_loss(alpha_init_pred, alpha_next_norm)
                bs = z_curr.shape[0]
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
                noise_pred, alpha_noise_pred = unet(delta_noisy, alpha_noisy.view(bs, 1), c, z_curr, t)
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
                        z_curr=z_curr,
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


def rollout_cases(bae_model, unet, warm_start_head, scorer, sampler, trajectory, norm_stats, device: str, seed: int = 42):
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
            delta_cands, alpha_cands, z_next_cands, score_cands = sample_candidate_bank(
                unet=unet,
                warm_start_head=warm_start_head,
                sampler=sampler,
                scorer=scorer,
                z_curr=z_active,
                c=c,
                delta_mean=delta_mean,
                delta_scale=delta_scale,
                rng=rng,
                num_candidates=CANDIDATE_SELECTION_K if CANDIDATE_SELECTION_ENABLE else 1,
            )
            _, alpha_pred, z_pred_next, _ = select_best_candidate(
                delta_candidates=delta_cands,
                alpha_candidates=alpha_cands,
                z_next_candidates=z_next_cands,
                score_candidates=score_cands,
            )
            z[active_tensor_idx] = z_pred_next
            alpha_pred_all[active_tensor_idx] = alpha_pred

    gen_latents = z.detach().cpu().numpy().astype(np.float32)
    gen_alpha = denormalize_alpha(alpha_pred_all.detach().cpu().numpy().astype(np.float32), alpha_mean, alpha_scale)
    gen_xy = decode_latents(bae_model, gen_latents, device=device)
    return gen_xy, gen_latents, gen_alpha, n_steps_per_case


def mean_stat_dicts(dict_list, key):
    vals = [float(d[key]) for d in dict_list if d is not None and key in d and np.isfinite(d[key])]
    return float(np.mean(vals)) if vals else float("nan")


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


def build_selected_rollout_paths(trajectory, selected_indices):
    case_nums = np.asarray(trajectory.get("case_nums_np", np.arange(len(selected_indices), dtype=np.int64)), dtype=np.int64)
    slice_paths = trajectory.get("case_rollout_slices_list", None)
    rows = []
    for idx in selected_indices:
        idx = int(idx)
        case_num = int(case_nums[idx]) if idx < len(case_nums) else int(idx)
        if slice_paths is not None and idx < len(slice_paths):
            slices = [int(v) for v in np.asarray(slice_paths[idx], dtype=np.int64).tolist()]
        else:
            n_steps = int(np.asarray(trajectory.get("case_inference_steps_np", np.asarray([0], dtype=np.int64)))[idx]) if idx < len(trajectory.get("case_inference_steps_np", [])) else 0
            slices = [int(i * STEP_COMPRESSION) for i in range(max(0, n_steps))]
            slices.append(int((n_steps + 1) * STEP_COMPRESSION))
        if not slices:
            path_str = f"Case_num: {case_num}: x_initial -> x_final"
        else:
            labels = [f"x_{int(s)}" for s in slices[:-1]]
            labels.append("x_final")
            path_str = f"Case_num: {case_num}: " + " -> ".join(labels)
        rows.append(
            {
                "plot_index": idx,
                "case_num": case_num,
                "slice_path": slices,
                "path_readable": path_str,
            }
        )
    return rows


def predict_teacher_forced_pairs(bae_model, unet, warm_start_head, scorer, sampler, split, norm_stats, device: str, seed: int = 42):
    rng = torch.Generator(device=device)
    rng.manual_seed(int(seed))
    delta_mean = torch.from_numpy(norm_stats["delta_mean"]).to(device)
    delta_scale = torch.from_numpy(norm_stats["delta_scale"]).to(device)
    alpha_mean = norm_stats["alpha_mean"]
    alpha_scale = norm_stats["alpha_scale"]

    c_curr_norm = normalize_conditions(split["c_curr"])
    c_next_norm = normalize_conditions(split["c_next"])
    z_curr_np = np.asarray(split["z_curr"], dtype=np.float32)
    z_next_np = np.asarray(split["z_next"], dtype=np.float32)

    pred_latents = []
    pred_alpha = []
    batch_size = resolve_loader_batch_size(DDM_BATCH_TEST, len(z_curr_np))

    unet.eval()
    if warm_start_head is not None:
        warm_start_head.eval()
    with torch.no_grad():
        for start in range(0, len(z_curr_np), batch_size):
            end = min(start + batch_size, len(z_curr_np))
            z_curr = torch.from_numpy(z_curr_np[start:end]).to(device).float()
            c = torch.from_numpy(build_condition_tensor(c_curr_norm[start:end], c_next_norm[start:end])).to(device).float()
            delta_cands, alpha_cands, z_next_cands, score_cands = sample_candidate_bank(
                unet=unet,
                warm_start_head=warm_start_head,
                sampler=sampler,
                scorer=scorer,
                z_curr=z_curr,
                c=c,
                delta_mean=delta_mean,
                delta_scale=delta_scale,
                rng=rng,
                num_candidates=CANDIDATE_SELECTION_K if CANDIDATE_SELECTION_ENABLE else 1,
            )
            _, alpha_pred_norm, z_pred_next, _ = select_best_candidate(
                delta_candidates=delta_cands,
                alpha_candidates=alpha_cands,
                z_next_candidates=z_next_cands,
                score_candidates=score_cands,
            )
            pred_latents.append(z_pred_next.detach().cpu().numpy().astype(np.float32))
            pred_alpha.append(
                denormalize_alpha(
                    alpha_pred_norm.detach().cpu().numpy().astype(np.float32),
                    alpha_mean,
                    alpha_scale,
                ).astype(np.float32)
            )

    gen_latents = np.concatenate(pred_latents, axis=0) if pred_latents else np.zeros_like(z_curr_np)
    gen_alpha = np.concatenate(pred_alpha, axis=0) if pred_alpha else np.zeros((len(z_curr_np), 1), dtype=np.float32)
    gen_xy = decode_latents(bae_model, gen_latents, device=device)
    return gen_xy, gen_latents, gen_alpha


def evaluate_teacher_forced_one_step(
    bae_model,
    unet,
    warm_start_head,
    scorer,
    sampler,
    split,
    trajectory,
    norm_stats,
    device: str,
    plot_dir: Path,
    *,
    dataset_label: str,
):
    gen_xy, gen_latents, gen_alpha = predict_teacher_forced_pairs(
        bae_model=bae_model,
        unet=unet,
        warm_start_head=warm_start_head,
        scorer=scorer,
        sampler=sampler,
        split=split,
        norm_stats=norm_stats,
        device=device,
        seed=SEED,
    )
    curr_xy = np.asarray(trajectory["pair_curr_airfoils_np"], dtype=np.float32)
    target_xy = np.asarray(trajectory["pair_next_airfoils_np"], dtype=np.float32)
    curr_xy_r, curr_idx = renorm_airfoil_batch(curr_xy)
    gen_xy_r, gen_idx = renorm_airfoil_batch(gen_xy)
    target_xy_r, target_idx = renorm_airfoil_batch(target_xy)
    common_idx = np.intersect1d(np.intersect1d(curr_idx, gen_idx), target_idx)
    if len(common_idx) == 0:
        raise RuntimeError(f"No valid renormalized one-step samples available for {dataset_label}.")

    curr_xy_r = np.asarray([renorm_airfoil(curr_xy[int(i)]) for i in common_idx], dtype=np.float32)
    gen_xy_r = np.asarray([renorm_airfoil(gen_xy[int(i)]) for i in common_idx], dtype=np.float32)
    target_xy_r = np.asarray([renorm_airfoil(target_xy[int(i)]) for i in common_idx], dtype=np.float32)

    z_curr_np = np.asarray(split["z_curr"][common_idx], dtype=np.float32)
    z_next_np = np.asarray(split["z_next"][common_idx], dtype=np.float32)
    gen_latents = np.asarray(gen_latents[common_idx], dtype=np.float32)
    alpha_true = np.asarray(split["alpha_next"], dtype=np.float32).reshape(-1, 1)[common_idx]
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

    xy_diff = gen_xy_r - target_xy_r
    xy_baseline_diff = curr_xy_r - target_xy_r
    xy_mse_per = np.mean(xy_diff**2, axis=(1, 2))
    xy_mae_per = np.mean(np.abs(xy_diff), axis=(1, 2))
    xy_baseline_mse_per = np.mean(xy_baseline_diff**2, axis=(1, 2))
    xy_improvement_per = xy_baseline_mse_per - xy_mse_per
    xy_improvement_ratio_per = xy_improvement_per / np.maximum(xy_baseline_mse_per, 1e-12)
    latent_mse_per = np.mean((gen_latents - z_next_np) ** 2, axis=(1, 2))
    delta_norm_mse_per = np.mean((pred_delta_norm - true_delta_norm) ** 2, axis=(1, 2))
    geometry_metrics = compute_geometry_error_metrics(gen_xy_r, target_xy_r)
    gen_stats = [airfoil_statistics(xy) for xy in gen_xy_r]
    true_stats = [airfoil_statistics(xy) for xy in target_xy_r]
    shape_dists = [shape_distance(gen_xy_r[i], target_xy_r[i]) for i in range(len(gen_xy_r))]
    shape_mse_vals = [float(d["mse"]) for d in shape_dists if d is not None and np.isfinite(d["mse"])]
    shape_mae_vals = [float(d["mae"]) for d in shape_dists if d is not None and np.isfinite(d["mae"])]

    true_flat = true_delta_norm.reshape(len(common_idx), -1)
    pred_flat = pred_delta_norm.reshape(len(common_idx), -1)
    delta_cosine_per = np.sum(true_flat * pred_flat, axis=1) / np.maximum(
        np.linalg.norm(true_flat, axis=1) * np.linalg.norm(pred_flat, axis=1),
        1e-12,
    )
    aoa_err_per = (alpha_pred - alpha_true).reshape(-1)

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
                "xy_mae": float(xy_mae_per[local_i]),
                "xy_baseline_mse": float(xy_baseline_mse_per[local_i]),
                "xy_improvement": float(xy_improvement_per[local_i]),
                "xy_improvement_ratio": float(xy_improvement_ratio_per[local_i]),
                "latent_mse": float(latent_mse_per[local_i]),
                "delta_norm_mse": float(delta_norm_mse_per[local_i]),
                "delta_cosine": float(delta_cosine_per[local_i]),
                "aoa_error": float(aoa_err_per[local_i]),
                "aoa_abs_error": float(abs(aoa_err_per[local_i])),
                "aoa_true": float(alpha_true[local_i, 0]),
                "aoa_pred": float(alpha_pred[local_i, 0]),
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
        "xy_improvement_ratio_mean": float(np.mean(xy_improvement_ratio_per)),
        "xy_improvement_ratio_median": float(np.median(xy_improvement_ratio_per)),
        "xy_worst_pair_index": int(df.iloc[worst_idx]["pair_index"]),
        "xy_worst_case_num": int(df.iloc[worst_idx]["case_num"]),
        "shape_mse": float(np.mean(shape_mse_vals)) if shape_mse_vals else float("nan"),
        "shape_mae": float(np.mean(shape_mae_vals)) if shape_mae_vals else float("nan"),
        "latent_mse": float(np.mean(latent_mse_per)),
        "delta_norm_mse": float(np.mean(delta_norm_mse_per)),
        "delta_cosine_mean": float(np.mean(delta_cosine_per)),
        "aoa_mae": float(np.mean(np.abs(aoa_err_per))),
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


def evaluate_generation(bae_model, unet, warm_start_head, scorer, sampler, trajectory, norm_stats, device: str, plot_dir: Path):
    gen_xy, gen_latents, gen_alpha, n_steps_per_case = rollout_cases(
        bae_model,
        unet,
        warm_start_head,
        scorer,
        sampler,
        trajectory,
        norm_stats,
        device=device,
        seed=SEED,
    )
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
        "strategy": "model_b_candidate_step_selection",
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
    selected_plot_indices = _default_plot_indices(len(gen_xy_r))
    selected_rollout_paths = build_selected_rollout_paths(trajectory, selected_plot_indices)
    save_json(selected_rollout_paths, plot_dir / "true_vs_generated_selected_rollout_paths.json")
    with open(plot_dir / "true_vs_generated_selected_rollout_paths.txt", "w", encoding="utf-8") as f:
        for row in selected_rollout_paths:
            f.write(row["path_readable"] + "\n")
    debug_analysis = build_debug_analysis(per_case_df)
    debug_analysis["selected_rollout_paths"] = selected_rollout_paths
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
    candidate_scorer = CandidateStepScorer(
        latent_shape=train_split["z_curr"].shape[1:],
        condition_dim=UNET_CFG["c_dim"],
        hidden_dim=CANDIDATE_SCORER_HIDDEN_DIM,
    ).to(device)
    sampler = BaselineSampler_AoA(**SAMPLER_CFG)

    #Train the DDM or load from checkpoint if exists
    unet, history, loaded_ddm = train_or_load_ddm(bae_model, unet, warm_start_head, sampler, train_loader, val_loader, norm_stats, device, csv_dir)
    candidate_scorer, scorer_history, loaded_scorer = train_or_load_candidate_scorer(
        unet=unet,
        warm_start_head=warm_start_head,
        scorer=candidate_scorer,
        sampler=sampler,
        train_split=train_split,
        val_split=val_split,
        norm_stats=norm_stats,
        device=device,
        csv_dir=csv_dir,
    )
    plot_model_b_loss_history(history, plot_dir, ensure_dir)
    plot_candidate_selector_loss_history(scorer_history, plot_dir, ensure_dir)
    plot_combined_training_histories(history, scorer_history, plot_dir, ensure_dir)

    val_one_step_metrics, val_one_step_df = evaluate_teacher_forced_one_step(
        bae_model=bae_model,
        unet=unet,
        warm_start_head=warm_start_head,
        scorer=candidate_scorer,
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
        scorer=candidate_scorer,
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
    save_json(val_one_step_metrics, output_dir / "metrics" / "teacher_forced_one_step_val_summary.json")
    save_json(test_one_step_metrics, output_dir / "metrics" / "teacher_forced_one_step_test_summary.json")
    save_json(
        format_metrics_for_readability(val_one_step_metrics),
        output_dir / "metrics" / "teacher_forced_one_step_val_summary_readable.json",
    )
    save_json(
        format_metrics_for_readability(test_one_step_metrics),
        output_dir / "metrics" / "teacher_forced_one_step_test_summary_readable.json",
    )

    #evaluate the DDM by rolling out the test trajectories with stepwise delta prediction and additive application.
    test_metrics, rollout_per_case_df, debug_analysis = evaluate_generation(
        bae_model,
        unet,
        warm_start_head,
        candidate_scorer,
        sampler,
        test_traj,
        norm_stats,
        device,
        plot_dir,
    )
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
    rollout_per_case_df.to_csv(csv_dir / "rollout_per_case_metrics.csv", index=False)
    rollout_per_case_df.sort_values("xy_mse", ascending=False).head(100).to_csv(csv_dir / "rollout_debug_worst100.csv", index=False)
    save_json(test_metrics, output_dir / "metrics" / "metrics_summary.json")
    save_json(format_metrics_for_readability(test_metrics), output_dir / "metrics" / "metrics_summary_readable.json")
    save_json(debug_analysis, output_dir / "metrics" / "debug_analysis.json")
    save_json(
        {
            "model": MODEL_ALIAS,
            "shared_from": SHARED_AE_SOURCE_ALIAS,
            "step_compression": STEP_COMPRESSION,
            "epochs": DDM_TRAIN_EPOCHS,
            "loaded_ae_from_checkpoint": bool(ae_loaded_from_checkpoint),
            "loaded_ddm_from_checkpoint": bool(loaded_ddm),
            "loaded_candidate_scorer_from_checkpoint": bool(loaded_scorer),
            "history_csv": "csv/training_history_bezier_model_b.csv",
            "candidate_selector_history_csv": "csv/training_history_candidate_selector.csv",
            "teacher_forced_one_step_val_csv": "csv/teacher_forced_one_step_val_metrics.csv",
            "teacher_forced_one_step_test_csv": "csv/teacher_forced_one_step_test_metrics.csv",
            "teacher_forced_one_step_val_summary": "metrics/teacher_forced_one_step_val_summary.json",
            "teacher_forced_one_step_test_summary": "metrics/teacher_forced_one_step_test_summary.json",
            "rollout_per_case_metrics_csv": "csv/rollout_per_case_metrics.csv",
            "true_vs_generated_plot": "plots/true_vs_generated_bezier_model_b.png",
            "teacher_forced_one_step_val_plot": "plots/teacher_forced_one_step_val.png",
            "teacher_forced_one_step_test_plot": "plots/teacher_forced_one_step_test.png",
            "step_chain_plot": "plots/bezier_model_b_step_chain.png",
            "ddm_loss_plot": "plots/train_test_loss_plot_ddm.png",
            "candidate_selector_loss_plot": "plots/train_val_loss_plot_candidate_selector.png",
            "combined_loss_plot": "plots/combined_training_loss_plots.png",
            "sampler": SAMPLER_CFG,
            "unet": UNET_CFG,
            "use_condition_deltas": bool(USE_CONDITION_DELTAS),
            "warm_start": {
                "enabled": bool(WARM_START_ENABLE),
                "hidden_dim": int(WARM_START_HIDDEN_DIM),
                "loss_weight": float(WARM_START_LOSS_WEIGHT),
            },
            "candidate_selection": {
                "enabled": bool(CANDIDATE_SELECTION_ENABLE),
                "num_candidates": int(CANDIDATE_SELECTION_K),
                "scorer_hidden_dim": int(CANDIDATE_SCORER_HIDDEN_DIM),
                "scorer_epochs": int(CANDIDATE_SCORER_EPOCHS),
                "scorer_lr": float(CANDIDATE_SCORER_LR),
                "train_pairs": int(CANDIDATE_SCORER_TRAIN_PAIRS),
                "val_pairs": int(CANDIDATE_SCORER_VAL_PAIRS),
                "loaded_from_checkpoint": bool(loaded_scorer),
                "state_path": str(SCORER_STATE_PATH),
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
            "candidate_selector_checkpoint": str(SCORER_STATE_PATH),
            "candidate_selector_history": scorer_history,
            "ae_stats": ae_stats,
        },
        output_dir / "metrics" / "run_metadata.json",
    )
    print(f"Bezier Model B candidate-step metrics: {output_dir / 'metrics' / 'metrics_summary.json'}")
