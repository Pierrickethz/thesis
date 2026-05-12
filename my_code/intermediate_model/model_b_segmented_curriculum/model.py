from __future__ import annotations

import json
import random
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

try:
    if __package__:
        from ..model_a_newAE import model as bezier_a
        from ..model_a_newAE.ddm.samplers import BaselineSampler_AoA, get_index_from_list
        from ..model_a_newAE.ddm.unets import UNET
        from ..model_a_newAE.metrics import airfoil_statistics, renorm_airfoil, shape_distance
    else:
        raise ImportError
except Exception:
    _THIS_DIR = Path(__file__).resolve().parent
    _PARENT = _THIS_DIR.parent
    if str(_PARENT) not in sys.path:
        sys.path.insert(0, str(_PARENT))
    from model_a_newAE import model as bezier_a
    from model_a_newAE.ddm.samplers import BaselineSampler_AoA, get_index_from_list
    from model_a_newAE.ddm.unets import UNET
    from model_a_newAE.metrics import airfoil_statistics, renorm_airfoil, shape_distance


DATA_DIR = None
OUTPUT_DIR = None
DEVICE = "auto"

LOADING_AE = True
LOADING_DDM = True
TRAIN_FRACTION = 100.0
SEED = 42
BATCH_SIZE = 32

AE_N_CONTROL_POINTS = 80
AE_UNRESTRICTED = bezier_a.AE_UNRESTRICTED
AE_TIP_STRATEGY = bezier_a.AE_TIP_STRATEGY
AE_DECODER_MODE = "piecewise"
AE_RESTRICTED_FREE_CP = bezier_a.AE_RESTRICTED_FREE_CP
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

STEP_COMPRESSION = 1
MAX_INFERENCE_STEPS = 80
DELTA_Z_RECON_LOSS_WEIGHT = 5.0
ALPHA_NEXT_LOSS_WEIGHT = 1.0
MIN_TRAIN_STEP_NORM = 0.0

DDM_TRAIN_EPOCHS = 300
DDM_LR = 3e-4
DDM_LOSS_TYPE = "huber"
DDM_HUBER_DELTA = 0.5
DDM_GRAD_CLIP = 1.0
DDM_BATCH_TRAIN = 32
DDM_BATCH_TEST = 32

SAMPLER_CFG = {
    "T": 150,
    "start_x": 1e-4,
    "end_x": 0.02,
    "start_alpha": 1e-5,
    "end_alpha": 0.0015,
}

UNET_CFG = dict(bezier_a.UNET_CFG)
UNET_CFG.update(
    {
        "c_dim": 17,
        "latent_channels": 4,
        "N_dim": AE_N_CONTROL_POINTS if (AE_UNRESTRICTED or AE_TIP_STRATEGY == "hard") else AE_N_CONTROL_POINTS - AE_RESTRICTED_FREE_CP,
    }
)

LOCAL_ROOT = Path(__file__).resolve().parent
MODEL_A_ROOT = LOCAL_ROOT.parent / "model_a_newAE"
MODEL_ALIAS = "model_b_segmented_curriculum"
SHARED_AE_SOURCE_ALIAS = "model_a_newAE"
AE_CHECKPOINT_DIR = LOCAL_ROOT / "checkpoint_ae"
AE_STATE_PATH = MODEL_A_ROOT / "checkpoint_ae" / "ae_state_dict.pt"
AE_STATS_PATH = MODEL_A_ROOT / "checkpoint_ae" / "ae_stats.pt"
MODEL_A_AE_STATE_PATH = AE_STATE_PATH
MODEL_A_AE_STATS_PATH = AE_STATS_PATH
DDM_CHECKPOINT_DIR = LOCAL_ROOT / "checkpoint_ddm"
DDM_STATE_PATH = DDM_CHECKPOINT_DIR / "ddm_model_b_segmented_curriculum_unet_state_dict.pt"
DDM_STATS_PATH = DDM_CHECKPOINT_DIR / "ddm_model_b_segmented_curriculum_stats.pt"

SEGMENTED_SURFACE_LOSS_WEIGHT = 2.0
TIP_TAIL_CURVATURE_LOSS_WEIGHT = 1.25
FRONT_BACK_CURVATURE_LOSS_WEIGHT = 1.0
SEGMENT_POINT_FRACTION = 0.10
SEGMENT_TAIL_FRACTION = 0.12
SEGMENT_REGION_WEIGHTS = {
    "tip_core": 2.0,
    "tail_core": 2.75,
    "front_upper": 3.0,
    "front_lower": 2.25,
    "back_upper": 2.0,
    "back_lower": 2.0,
}
CURRICULUM_PHASES = [
    ("tip_core", 90),
    ("front_upper", 100),
    ("back_upper", 85),
    ("tail_core", 110),
    ("back_lower", 85),
    ("front_lower", 100),
    ("joint", None),
]
SEGMENT_PLOT_COLORS = {
    "tip_core": "#e15759",
    "front_upper": "#f28e2b",
    "back_upper": "#59a14f",
    "tail_core": "#4e79a7",
    "back_lower": "#76b7b2",
    "front_lower": "#b07aa1",
}
LOCAL_SEGMENT_FEATURE_NAMES = [
    "tip_radius",
    "tip_curvature",
    "tip_thickness",
    "front_upper_curvature",
    "front_upper_thickness",
    "front_lower_curvature",
    "front_lower_thickness",
    "back_upper_curvature",
    "back_upper_thickness",
    "back_lower_curvature",
    "back_lower_thickness",
    "tail_angle",
    "tail_thickness",
]
PHASE_TO_FEATURE_INDICES = {
    "tip_core": [0, 1, 2],
    "front_upper": [3, 4],
    "back_upper": [7, 8],
    "tail_core": [11, 12],
    "back_lower": [9, 10],
    "front_lower": [5, 6],
}
LOCAL_SEGMENT_FEATURE_SCALES = np.asarray(
    [
        2.0,  # tip_radius
        2.0,  # tip_curvature
        2.0,  # tip_thickness
        2.25,  # front_upper_curvature
        1.0,  # front_upper_thickness
        2.0,  # front_lower_curvature
        1.0,  # front_lower_thickness
        2.0,  # back_upper_curvature
        1.0,  # back_upper_thickness
        2.0,  # back_lower_curvature
        1.0,  # back_lower_thickness
        3.0,  # tail_angle
        3.0,  # tail_thickness
    ],
    dtype=np.float32,
)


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
    mean, std = bezier_a.PARAMS_MEAN_STD
    return ((np.asarray(c_np, dtype=np.float32) - mean.reshape(1, -1)) / std.reshape(1, -1)).astype(np.float32)


def compute_local_feature_normalization(local_np: np.ndarray):
    arr = np.asarray(local_np, dtype=np.float32)
    mean = arr.mean(axis=0).astype(np.float32)
    std = np.maximum(arr.std(axis=0).astype(np.float32), 1e-6)
    return mean, std


def normalize_local_features(local_np: np.ndarray, mean: np.ndarray, std: np.ndarray) -> np.ndarray:
    return ((np.asarray(local_np, dtype=np.float32) - mean.reshape(1, -1)) / std.reshape(1, -1)).astype(np.float32)


def build_condition_vector(c_curr_np: np.ndarray, local_curr_np: np.ndarray, local_mean=None, local_std=None):
    c_curr_n = normalize_conditions(c_curr_np)
    local = np.asarray(local_curr_np, dtype=np.float32)
    if local_mean is not None and local_std is not None:
        local = normalize_local_features(local, local_mean, local_std)
    local = local * LOCAL_SEGMENT_FEATURE_SCALES.reshape(1, -1)
    return np.concatenate([c_curr_n, local], axis=1).astype(np.float32)


def mask_condition_for_phase(c_tensor: torch.Tensor, phase_name: str):
    if phase_name == "joint":
        return c_tensor
    idx = PHASE_TO_FEATURE_INDICES.get(phase_name, [])
    if not idx:
        return c_tensor
    c_out = c_tensor.clone()
    local_start = 4
    keep = {local_start + int(i) for i in idx}
    for col in range(local_start, c_out.shape[1]):
        if col not in keep:
            c_out[:, col] = 0.0
    return c_out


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
    return np.clip((np.asarray(alpha_np, dtype=np.float32).reshape(-1, 1) - mean.reshape(1, -1)) / scale.reshape(1, -1), -1.0, 1.0)


def denormalize_alpha(alpha_norm, mean, scale):
    return np.asarray(alpha_norm, dtype=np.float32).reshape(-1, 1) * scale.reshape(1, -1) + mean.reshape(1, -1)


def compute_delta_normalization(z_curr_np, z_next_np):
    delta = np.asarray(z_next_np, dtype=np.float32) - np.asarray(z_curr_np, dtype=np.float32)
    mean = delta.mean(axis=0).astype(np.float32)
    scale = np.maximum(np.abs(delta - mean.reshape(1, *mean.shape)).max(axis=0), 1e-6).astype(np.float32)
    return mean, scale


def normalize_delta(delta_raw, mean, scale):
    return torch.clamp((delta_raw - mean) / scale, -1.0, 1.0)


def denormalize_delta(delta_norm, mean, scale):
    return delta_norm * scale + mean


def _surface_segment_indices(n_points: int):
    if n_points < 12:
        all_idx = np.arange(n_points, dtype=np.int64)
        return {"global": all_idx}

    upper_end = n_points // 2
    upper_idx = np.arange(0, upper_end + 1, dtype=np.int64)
    lower_idx = np.arange(upper_end + 1, n_points, dtype=np.int64)

    tip_count = max(3, int(round(len(upper_idx) * SEGMENT_POINT_FRACTION)))
    tail_count = max(3, int(round(len(upper_idx) * SEGMENT_TAIL_FRACTION)))

    tip_upper = upper_idx[:tip_count]
    tail_upper = upper_idx[-tail_count:]
    tip_lower = lower_idx[-tip_count:] if len(lower_idx) else np.array([], dtype=np.int64)
    tail_lower = lower_idx[:tail_count] if len(lower_idx) else np.array([], dtype=np.int64)

    upper_core = upper_idx[tip_count:max(tip_count, len(upper_idx) - tail_count)]
    lower_core = lower_idx[min(tail_count, len(lower_idx)):max(min(tail_count, len(lower_idx)), len(lower_idx) - tip_count)]

    upper_split = len(upper_core) // 2
    lower_split = len(lower_core) // 2

    front_upper = upper_core[:upper_split]
    back_upper = upper_core[upper_split:]
    back_lower = lower_core[:lower_split]
    front_lower = lower_core[lower_split:]

    return {
        "tip_core": np.concatenate([tip_upper, tip_lower]).astype(np.int64),
        "tail_core": np.concatenate([tail_upper, tail_lower]).astype(np.int64),
        "front_upper": np.asarray(front_upper, dtype=np.int64),
        "front_lower": np.asarray(front_lower, dtype=np.int64),
        "back_upper": np.asarray(back_upper, dtype=np.int64),
        "back_lower": np.asarray(back_lower, dtype=np.int64),
        "global": np.arange(n_points, dtype=np.int64),
    }


def compute_segmented_surface_loss(pred_xy: torch.Tensor, true_xy: torch.Tensor):
    if pred_xy.ndim != 3 or true_xy.ndim != 3 or pred_xy.shape != true_xy.shape:
        zero = pred_xy.sum() * 0.0
        return zero, {}

    segment_map = _surface_segment_indices(int(pred_xy.shape[2]))
    total_weight = 0.0
    total_loss = pred_xy.sum() * 0.0
    region_losses = {}

    for region_name, weight in SEGMENT_REGION_WEIGHTS.items():
        idx = segment_map.get(region_name)
        if idx is None or len(idx) == 0:
            continue
        idx_t = torch.as_tensor(idx, dtype=torch.long, device=pred_xy.device)
        pred_region = pred_xy.index_select(2, idx_t)
        true_region = true_xy.index_select(2, idx_t)
        region_loss = F.smooth_l1_loss(pred_region, true_region, beta=0.01)
        region_losses[region_name] = region_loss
        total_loss = total_loss + float(weight) * region_loss
        total_weight += float(weight)

    if total_weight <= 0.0:
        zero = pred_xy.sum() * 0.0
        return zero, {}
    return total_loss / total_weight, region_losses


def get_curriculum_phase(epoch: int):
    elapsed = 0
    for phase_name, duration in CURRICULUM_PHASES:
        if duration is None:
            return phase_name
        elapsed += int(duration)
        if int(epoch) <= elapsed:
            return phase_name
    return CURRICULUM_PHASES[-1][0]


def compute_curriculum_surface_loss(pred_xy: torch.Tensor, true_xy: torch.Tensor, epoch: int):
    phase_name = get_curriculum_phase(epoch)
    if phase_name == "joint":
        loss, region_losses = compute_segmented_surface_loss(pred_xy, true_xy)
        return loss, region_losses, phase_name

    if pred_xy.ndim != 3 or true_xy.ndim != 3 or pred_xy.shape != true_xy.shape:
        zero = pred_xy.sum() * 0.0
        return zero, {}, phase_name

    segment_map = _surface_segment_indices(int(pred_xy.shape[2]))
    idx = segment_map.get(phase_name)
    if idx is None or len(idx) == 0:
        zero = pred_xy.sum() * 0.0
        return zero, {}, phase_name

    idx_t = torch.as_tensor(idx, dtype=torch.long, device=pred_xy.device)
    pred_region = pred_xy.index_select(2, idx_t)
    true_region = true_xy.index_select(2, idx_t)
    region_loss = F.smooth_l1_loss(pred_region, true_region, beta=0.01)
    return region_loss, {phase_name: region_loss}, phase_name


def compute_all_region_surface_losses(pred_xy: torch.Tensor, true_xy: torch.Tensor):
    if pred_xy.ndim != 3 or true_xy.ndim != 3 or pred_xy.shape != true_xy.shape:
        return {name: pred_xy.sum() * 0.0 for name in SEGMENT_REGION_WEIGHTS}

    segment_map = _surface_segment_indices(int(pred_xy.shape[2]))
    region_losses = {}
    for region_name in SEGMENT_REGION_WEIGHTS:
        idx = segment_map.get(region_name)
        if idx is None or len(idx) == 0:
            region_losses[region_name] = pred_xy.sum() * 0.0
            continue
        idx_t = torch.as_tensor(idx, dtype=torch.long, device=pred_xy.device)
        pred_region = pred_xy.index_select(2, idx_t)
        true_region = true_xy.index_select(2, idx_t)
        region_losses[region_name] = F.smooth_l1_loss(pred_region, true_region, beta=0.01)
    return region_losses


def compute_all_region_surface_mse(pred_xy: torch.Tensor, true_xy: torch.Tensor):
    if pred_xy.ndim != 3 or true_xy.ndim != 3 or pred_xy.shape != true_xy.shape:
        return {name: pred_xy.sum() * 0.0 for name in SEGMENT_REGION_WEIGHTS}

    segment_map = _surface_segment_indices(int(pred_xy.shape[2]))
    region_mse = {}
    for region_name in SEGMENT_REGION_WEIGHTS:
        idx = segment_map.get(region_name)
        if idx is None or len(idx) == 0:
            region_mse[region_name] = pred_xy.sum() * 0.0
            continue
        idx_t = torch.as_tensor(idx, dtype=torch.long, device=pred_xy.device)
        pred_region = pred_xy.index_select(2, idx_t)
        true_region = true_xy.index_select(2, idx_t)
        region_mse[region_name] = F.mse_loss(pred_region, true_region)
    return region_mse


def _region_curvature_loss(pred_xy: torch.Tensor, true_xy: torch.Tensor, region_name: str):
    if pred_xy.ndim != 3 or true_xy.ndim != 3 or pred_xy.shape != true_xy.shape:
        return pred_xy.sum() * 0.0
    segment_map = _surface_segment_indices(int(pred_xy.shape[2]))
    idx = segment_map.get(region_name)
    if idx is None or len(idx) < 3:
        return pred_xy.sum() * 0.0
    idx_t = torch.as_tensor(idx, dtype=torch.long, device=pred_xy.device)
    pred_region = pred_xy.index_select(2, idx_t)
    true_region = true_xy.index_select(2, idx_t)
    pred_curv = pred_region[:, :, :-2] - 2.0 * pred_region[:, :, 1:-1] + pred_region[:, :, 2:]
    true_curv = true_region[:, :, :-2] - 2.0 * true_region[:, :, 1:-1] + true_region[:, :, 2:]
    return F.mse_loss(pred_curv, true_curv)


def compute_tip_tail_curvature_loss(pred_xy: torch.Tensor, true_xy: torch.Tensor):
    tip_loss = _region_curvature_loss(pred_xy, true_xy, "tip_core")
    tail_loss = _region_curvature_loss(pred_xy, true_xy, "tail_core")
    return 0.5 * (tip_loss + tail_loss), {"tip_core": tip_loss, "tail_core": tail_loss}


def compute_front_back_curvature_loss(pred_xy: torch.Tensor, true_xy: torch.Tensor):
    losses = {
        "front_upper": _region_curvature_loss(pred_xy, true_xy, "front_upper"),
        "front_lower": _region_curvature_loss(pred_xy, true_xy, "front_lower"),
        "back_upper": _region_curvature_loss(pred_xy, true_xy, "back_upper"),
        "back_lower": _region_curvature_loss(pred_xy, true_xy, "back_lower"),
    }
    total = 0.25 * sum(losses.values())
    return total, losses


def reconstruct_clean_delta(delta_noisy, noise_pred, t, schedule_x):
    alpha_bar_t = get_index_from_list(schedule_x.alphas_cumprod, t, delta_noisy.shape)
    return (delta_noisy - torch.sqrt(1.0 - alpha_bar_t) * noise_pred) / torch.sqrt(alpha_bar_t)


def base_loss(pred, target):
    if DDM_LOSS_TYPE == "huber":
        return F.huber_loss(pred, target, delta=DDM_HUBER_DELTA)
    return F.mse_loss(pred, target)


def build_ae(device: str):
    ae = bezier_a.BAE(
        n_control_points=AE_N_CONTROL_POINTS,
        n_data_points=AE_N_DATA_POINTS,
        cp_layers=AE_CP_LAYERS,
        w_layers=AE_W_LAYERS,
        batch_size=AE_BATCH_SIZE,
        auto_batch=True,
        unrestricted=AE_UNRESTRICTED,
        tip_structure=AE_TIP_STRATEGY,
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
        print("Training Bezier Model B Segmented Curriculum AE from scratch.")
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
        "local_curr": trajectory["pair_local_features_np"][keep],
        "alpha_curr": trajectory["pair_alpha_np"][keep],
        "alpha_next": trajectory["pair_next_alpha_np"][keep],
        "kept_pairs": int(keep.sum()),
        "dropped_pairs": int((~keep).sum()),
    }


def make_loader(split, shuffle: bool, batch_size: int, local_mean: np.ndarray, local_std: np.ndarray):
    dataset = BezierStepLatentDataset(
        split["z_curr"],
        split["z_next"],
        build_condition_vector(split["c_curr"], split["local_curr"], local_mean, local_std),
        np.zeros((len(split["z_curr"]), 0), dtype=np.float32),
        split["alpha_curr"],
        split["alpha_next"],
    )
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle, drop_last=False)


def resolve_loader_batch_size(mode, n_items: int) -> int:
    if mode == "full":
        return max(1, int(n_items))
    if isinstance(mode, int):
        return max(1, min(int(mode), max(1, int(n_items))))
    return max(1, min(int(BATCH_SIZE), max(1, int(n_items))))


def train_or_load_ddm(unet, sampler, train_loader, val_loader, norm_stats, device: str, csv_dir: Path, bae_model):
    ensure_dir(DDM_CHECKPOINT_DIR)
    if LOADING_DDM and DDM_STATE_PATH.exists() and DDM_STATS_PATH.exists():
        print(f"Loading Bezier Model B Segmented Curriculum DDM checkpoint: {DDM_STATE_PATH}")
        try:
            unet.load_state_dict(torch.load(DDM_STATE_PATH, map_location=device))
            stats = torch.load(DDM_STATS_PATH, map_location=device)
            return unet, stats.get("history", {"train_total": [], "val_total": []}), True
        except RuntimeError as exc:
            print("DDM checkpoint is incompatible with the current model architecture.")
            print(f"Reason: {exc}")
            print("Falling back to training Bezier Model B Segmented Curriculum DDM from scratch.")

    print("Training Bezier Model B Segmented Curriculum DDM from scratch.")
    opt = torch.optim.Adam(unet.parameters(), lr=DDM_LR)
    delta_mean = torch.from_numpy(norm_stats["delta_mean"]).to(device)
    delta_scale = torch.from_numpy(norm_stats["delta_scale"]).to(device)
    alpha_mean = torch.from_numpy(norm_stats["alpha_mean"]).to(device).view(1, 1)
    alpha_scale = torch.from_numpy(norm_stats["alpha_scale"]).to(device).view(1, 1)

    history = {
        "epoch": [],
        "train_total": [],
        "train_noise": [],
        "train_alpha": [],
        "train_delta_recon": [],
        "train_latent_mse": [],
        "train_segment_surface": [],
        "train_tip_tail_curvature": [],
        "train_front_back_curvature": [],
        "train_curriculum_phase": [],
        "val_total": [],
        "val_noise": [],
        "val_alpha": [],
        "val_delta_recon": [],
        "val_latent_mse": [],
        "val_segment_surface": [],
        "val_tip_tail_curvature": [],
        "val_front_back_curvature": [],
        "val_curriculum_phase": [],
    }
    for region_name in SEGMENT_REGION_WEIGHTS:
        history[f"train_region_{region_name}"] = []
        history[f"val_region_{region_name}"] = []

    def run_epoch(loader, training: bool, epoch: int):
        unet.train(training)
        totals = np.zeros(7, dtype=np.float64)
        region_totals = {region_name: 0.0 for region_name in SEGMENT_REGION_WEIGHTS}
        n_items = 0
        last_phase_name = get_curriculum_phase(epoch)
        context = torch.enable_grad() if training else torch.no_grad()
        with context:
            for z_curr, z_next, c_curr, c_next, alpha_curr, alpha_next in loader:
                z_curr = z_curr.to(device).float()
                z_next = z_next.to(device).float()
                c = mask_condition_for_phase(c_curr.to(device).float(), last_phase_name)
                alpha_next = alpha_next.to(device).float()
                alpha_next_norm = torch.clamp((alpha_next - alpha_mean) / alpha_scale, -1.0, 1.0)
                delta = normalize_delta(z_next - z_curr, delta_mean, delta_scale)

                bs = z_curr.shape[0]
                t = torch.randint(0, sampler.T, (bs,), device=device).long()
                delta_noisy, delta_noise = sampler.schedule_x.forward_diffusion_sample(delta, t, device=device)
                alpha_noisy, alpha_noise = sampler.schedule_AoA.forward_diffusion_sample(alpha_next_norm, t, device=device)
                noise_pred, alpha_noise_pred = unet(delta_noisy, alpha_noisy.view(bs, 1), c, z_curr, t)

                loss_noise = base_loss(noise_pred, delta_noise)
                loss_alpha = base_loss(alpha_noise_pred, alpha_noise.view(bs, 1))
                delta_pred = reconstruct_clean_delta(delta_noisy, noise_pred, t, sampler.schedule_x)
                loss_delta_recon = F.mse_loss(delta_pred, delta)
                delta_pred_raw = denormalize_delta(torch.clamp(delta_pred, -1.0, 1.0), delta_mean, delta_scale)
                z_pred = z_curr + delta_pred_raw
                old_auto_batch = getattr(bae_model, "auto_batch", False)
                old_batch_size = getattr(bae_model, "batch_size", None)
                if hasattr(bae_model, "change_auto_batch"):
                    bae_model.change_auto_batch(True)
                if hasattr(bae_model, "change_batch_size"):
                    bae_model.change_batch_size(bs)
                try:
                    pred_xy, _, _ = bae_model.decode_z(z_pred, z_ae_mode=True, denormalize_output=True, normalized_data=False)
                    true_xy, _, _ = bae_model.decode_z(z_next, z_ae_mode=True, denormalize_output=True, normalized_data=False)
                finally:
                    if hasattr(bae_model, "change_batch_size") and old_batch_size is not None:
                        bae_model.change_batch_size(int(old_batch_size))
                    if hasattr(bae_model, "change_auto_batch"):
                        bae_model.change_auto_batch(old_auto_batch)
                loss_segment_surface, _, last_phase_name = compute_curriculum_surface_loss(pred_xy, true_xy, epoch)
                loss_tip_tail_curvature, _ = compute_tip_tail_curvature_loss(pred_xy, true_xy)
                loss_front_back_curvature, _ = compute_front_back_curvature_loss(pred_xy, true_xy)
                all_region_losses = compute_all_region_surface_losses(pred_xy, true_xy)
                all_region_mse = compute_all_region_surface_mse(pred_xy, true_xy)
                total = (
                    loss_noise
                    + ALPHA_NEXT_LOSS_WEIGHT * loss_alpha
                    + DELTA_Z_RECON_LOSS_WEIGHT * loss_delta_recon
                    + SEGMENTED_SURFACE_LOSS_WEIGHT * loss_segment_surface
                    + TIP_TAIL_CURVATURE_LOSS_WEIGHT * loss_tip_tail_curvature
                    + FRONT_BACK_CURVATURE_LOSS_WEIGHT * loss_front_back_curvature
                )

                if training:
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
                            loss_segment_surface.item(),
                            loss_tip_tail_curvature.item(),
                            loss_front_back_curvature.item(),
                        ],
                        dtype=np.float64,
                    ) * bs
                for region_name, region_loss in all_region_mse.items():
                    region_totals[region_name] += float(region_loss.item()) * bs
                n_items += bs

        region_means = {region_name: value / max(1, n_items) for region_name, value in region_totals.items()}
        return totals / max(1, n_items), region_means, last_phase_name

    for epoch in range(1, DDM_TRAIN_EPOCHS + 1):
        train_vals, train_region_means, train_phase_name = run_epoch(train_loader, training=True, epoch=epoch)
        val_vals, val_region_means, val_phase_name = run_epoch(val_loader, training=False, epoch=epoch)
        history["epoch"].append(epoch)
        for key, value in zip(("train_total", "train_noise", "train_alpha", "train_delta_recon", "train_segment_surface", "train_tip_tail_curvature", "train_front_back_curvature"), train_vals):
            history[key].append(float(value))
        for key, value in zip(("val_total", "val_noise", "val_alpha", "val_delta_recon", "val_segment_surface", "val_tip_tail_curvature", "val_front_back_curvature"), val_vals):
            history[key].append(float(value))
        history["train_latent_mse"].append(float(train_vals[3]))
        history["val_latent_mse"].append(float(val_vals[3]))
        history["train_curriculum_phase"].append(str(train_phase_name))
        history["val_curriculum_phase"].append(str(val_phase_name))
        for region_name in SEGMENT_REGION_WEIGHTS:
            history[f"train_region_{region_name}"].append(float(train_region_means[region_name]))
            history[f"val_region_{region_name}"].append(float(val_region_means[region_name]))
        print(
            f"DDM[{epoch}] train={train_vals[0]:.2e}, val={val_vals[0]:.2e}, "
            f"noise={val_vals[1]:.2e}, alpha={val_vals[2]:.2e}, latent_mse={val_vals[3]:.2e}, seg={val_vals[4]:.2e}, tiptail={val_vals[5]:.2e}, fbcurv={val_vals[6]:.2e}, phase={train_phase_name}"
        )

    pd.DataFrame(history).to_csv(csv_dir / "training_history_bezier_model_b.csv", index=False)
    torch.save(unet.state_dict(), DDM_STATE_PATH)
    torch.save({"history": history}, DDM_STATS_PATH)
    return unet, history, False


def rollout_cases(bae_model, unet, sampler, trajectory, norm_stats, device: str, seed: int = 42):
    rng = torch.Generator(device=device)
    rng.manual_seed(int(seed))
    z_curr = encode_airfoils(bae_model, trajectory["case_init_airfoils_np"], device=device)
    local_mean = np.asarray(norm_stats["local_mean"], dtype=np.float32)
    local_std = np.asarray(norm_stats["local_std"], dtype=np.float32)
    condition_paths = [
        build_condition_vector(
            np.asarray(c_path[:-1], dtype=np.float32),
            np.asarray(local_path[:-1], dtype=np.float32),
            local_mean,
            local_std,
        )
        for c_path, local_path in zip(trajectory["case_rollout_conditions_list"], trajectory["case_rollout_local_features_list"])
    ]

    delta_mean = torch.from_numpy(norm_stats["delta_mean"]).to(device)
    delta_scale = torch.from_numpy(norm_stats["delta_scale"]).to(device)
    alpha_mean = norm_stats["alpha_mean"]
    alpha_scale = norm_stats["alpha_scale"]

    z = torch.from_numpy(z_curr).to(device).float()
    alpha_pred_all = torch.zeros((len(z_curr), 1), device=device)
    n_steps_per_case = np.asarray(
        [min(MAX_INFERENCE_STEPS, max(1, len(c_path))) for c_path in condition_paths],
        dtype=np.int64,
    )
    max_steps = int(n_steps_per_case.max()) if len(n_steps_per_case) else 0

    unet.eval()
    with torch.no_grad():
        for step_idx in range(max_steps):
            active_idx = np.nonzero(n_steps_per_case > step_idx)[0]
            if len(active_idx) == 0:
                continue
            c_batch = np.concatenate(
                [
                    np.concatenate(
                        [
                            condition_paths[int(i)][step_idx : step_idx + 1],
                        ],
                        axis=0,
                    )
                    for i in active_idx
                ],
                axis=0,
            )
            active_tensor_idx = torch.as_tensor(active_idx, dtype=torch.long, device=device)
            z_active = z.index_select(0, active_tensor_idx)
            c = torch.from_numpy(c_batch).to(device).float()
            noise_delta = torch.randn(z_active.shape, generator=rng, device=device)
            alpha_noise = torch.randn((len(active_idx), 1), generator=rng, device=device)
            delta_norm, alpha_pred = sampler.sample_airfoil(unet, noise_delta, alpha_noise, c, z_active, T=sampler.T)
            delta_raw = denormalize_delta(torch.clamp(delta_norm, -1.0, 1.0), delta_mean, delta_scale)
            z[active_tensor_idx] = z_active + delta_raw
            alpha_pred_all[active_tensor_idx] = alpha_pred

    gen_latents = z.detach().cpu().numpy().astype(np.float32)
    gen_alpha = denormalize_alpha(alpha_pred_all.detach().cpu().numpy().astype(np.float32), alpha_mean, alpha_scale)
    gen_xy = decode_latents(bae_model, gen_latents, device=device)
    return gen_xy, gen_latents, gen_alpha, n_steps_per_case


def mean_stat_dicts(dict_list, key):
    vals = [float(d[key]) for d in dict_list if d is not None and key in d and np.isfinite(d[key])]
    return float(np.mean(vals)) if vals else float("nan")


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


def evaluate_generation(bae_model, unet, sampler, trajectory, norm_stats, device: str, plot_dir: Path):
    gen_xy, gen_latents, gen_alpha, n_steps_per_case = rollout_cases(bae_model, unet, sampler, trajectory, norm_stats, device=device, seed=SEED)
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
    segment_map = _surface_segment_indices(int(target_xy_r.shape[2])) if len(target_xy_r) else {"global": np.array([], dtype=np.int64)}
    region_metric_means = {}
    for region_name, idx in segment_map.items():
        if region_name == "global" or len(idx) == 0:
            continue
        region_diff = gen_xy_r[:, :, idx] - target_xy_r[:, :, idx]
        region_metric_means[f"{region_name}_xy_mse"] = float(np.mean(region_diff**2))
        region_metric_means[f"{region_name}_xy_mae"] = float(np.mean(np.abs(region_diff)))
    gen_stats = [airfoil_statistics(xy) for xy in gen_xy_r]
    true_stats = [airfoil_statistics(xy) for xy in target_xy_r]
    shape_dists = [shape_distance(gen_xy_r[i], target_xy_r[i]) for i in range(len(gen_xy_r))]
    shape_mse_vals = [float(d["mse"]) for d in shape_dists if d is not None and np.isfinite(d["mse"])]
    shape_mae_vals = [float(d["mae"]) for d in shape_dists if d is not None and np.isfinite(d["mae"])]
    worst_idx = int(np.argmax(xy_mse_per)) if len(xy_mse_per) else 0

    metrics = {
        "metric_definition": "model_b_segmented_curriculum rollout final vs target final",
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
        "strategy": "model_b_segmented_curriculum",
        "rollout_cases": int(len(gen_xy_r)),
        "rollout_steps_mean": float(np.mean(n_steps_per_case)) if len(n_steps_per_case) else float("nan"),
        "rollout_steps_median": float(np.median(n_steps_per_case)) if len(n_steps_per_case) else float("nan"),
        "rollout_steps_max": int(np.max(n_steps_per_case)) if len(n_steps_per_case) else 0,
        "segmented_surface_loss_weight": float(SEGMENTED_SURFACE_LOSS_WEIGHT),
        "segment_region_weights": dict(SEGMENT_REGION_WEIGHTS),
        "curriculum_phases": [(str(name), None if duration is None else int(duration)) for name, duration in CURRICULUM_PHASES],
        "local_segment_feature_names": list(LOCAL_SEGMENT_FEATURE_NAMES),
    }
    metrics.update(region_metric_means)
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
    plot_true_vs_generated(init_xy, target_xy_r, gen_xy_r, alpha_true, gen_alpha, plot_dir)
    return metrics, per_case_df


AIRFOIL_XLIM = (-0.02, 1.02)
AIRFOIL_YLIM = (-0.18, 0.18)


def _plot_airfoil(ax, xy, color="black", linewidth=1.4):
    pts = np.asarray(xy, dtype=np.float32)
    if pts.ndim == 2 and pts.shape[1] == 2:
        pts = pts.T
    if pts.ndim != 2 or pts.shape[0] != 2:
        ax.text(0.5, 0.5, "none", transform=ax.transAxes, ha="center", va="center")
    else:
        ax.plot(pts[0], pts[1], color=color, linewidth=linewidth)
    ax.set_xlim(*AIRFOIL_XLIM)
    ax.set_ylim(*AIRFOIL_YLIM)
    ax.set_aspect("equal")
    ax.axis("off")


def _latent_to_2d(latent):
    arr = np.asarray(latent, dtype=np.float32)
    if arr.ndim == 3 and arr.shape[0] == 1:
        arr = arr[0]
    elif arr.ndim == 3:
        arr = arr.reshape(arr.shape[0] * arr.shape[1], arr.shape[2])
    elif arr.ndim == 1:
        arr = arr[None, :]
    elif arr.ndim == 0:
        arr = arr.reshape(1, 1)
    return arr


def _plot_latent_heatmap(ax, latent, title="latent map"):
    arr = _latent_to_2d(latent)
    vmax = float(np.max(np.abs(arr))) if arr.size > 0 else 1.0
    if vmax < 1e-8:
        vmax = 1.0
    ax.imshow(arr, aspect="auto", cmap="plasma", vmin=-vmax, vmax=vmax)
    ax.set_title(title)
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_visible(False)


def plot_model_b_loss_history(history, plot_dir: Path):
    ensure_dir(plot_dir)
    if not history:
        return
    n_points = max(len(history.get("train_total", [])), len(history.get("val_total", [])), len(history.get("epoch", [])))
    if n_points <= 0:
        return
    fig, ax = plt.subplots(figsize=(8, 5))
    epochs = np.asarray(history.get("epoch") or list(range(1, n_points + 1)), dtype=np.float32)
    if "train_total" in history:
        ax.plot(epochs, history["train_total"], label="train", color="#1f77b4", linewidth=1.6)
    if "val_total" in history:
        ax.plot(epochs, history["val_total"], label="test", color="#d62728", linewidth=1.6)
    ax.set_title("Bezier Model B Segmented Curriculum Train vs Test Loss")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Loss")
    ax.grid(True, alpha=0.25)
    ax.legend()
    plt.tight_layout()
    plt.savefig(plot_dir / "train_test_loss_plot_ddm.png", dpi=200)
    plt.close(fig)


def plot_latent_mse_history(history, plot_dir: Path):
    ensure_dir(plot_dir)
    if not history or "epoch" not in history or len(history["epoch"]) == 0:
        return

    epochs = np.asarray(history["epoch"], dtype=np.float32)
    fig, ax = plt.subplots(figsize=(8, 5))
    if "train_latent_mse" in history:
        ax.plot(epochs, history["train_latent_mse"], label="train latent_mse", color="#1f77b4", linewidth=1.6)
    if "val_latent_mse" in history:
        ax.plot(epochs, history["val_latent_mse"], label="val latent_mse", color="#d62728", linewidth=1.6)
    ax.set_title("Bezier Model B Segmented Curriculum Latent MSE")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Latent MSE")
    ax.grid(True, alpha=0.25)
    ax.legend()
    plt.tight_layout()
    plt.savefig(plot_dir / "train_latent_mse_plot_ddm.png", dpi=200)
    plt.close(fig)


def plot_segment_region_loss_history(history, plot_dir: Path):
    ensure_dir(plot_dir)
    if not history or "epoch" not in history or len(history["epoch"]) == 0:
        return

    epochs = np.asarray(history["epoch"], dtype=np.float32)
    region_names = list(SEGMENT_REGION_WEIGHTS.keys())
    fig, axes = plt.subplots(3, 2, figsize=(12, 12), sharex=True)
    axes = np.asarray(axes).reshape(-1)

    for ax, region_name in zip(axes, region_names):
        train_key = f"train_region_{region_name}"
        val_key = f"val_region_{region_name}"
        if train_key in history:
            ax.plot(epochs, history[train_key], label="train", color="#1f77b4", linewidth=1.4)
        if val_key in history:
            ax.plot(epochs, history[val_key], label="val", color="#d62728", linewidth=1.4)
        ax.set_title(region_name)
        ax.grid(True, alpha=0.25)
        ax.set_ylabel("Region MSE")

    for ax in axes[-2:]:
        ax.set_xlabel("Epoch")
    if len(axes) > 0:
        axes[0].legend()

    plt.tight_layout()
    plt.savefig(plot_dir / "segment_region_mse_plot_ddm.png", dpi=200)
    plt.close(fig)


def _sample_delta_chain_snapshots(unet, sampler, c, z_curr, requested_steps, device):
    requested = {int(s) for s in requested_steps}
    delta = torch.randn_like(z_curr)
    alpha = torch.randn(z_curr.shape[0], 1, device=device)
    snapshots = {}
    with torch.no_grad():
        for i in range(sampler.T - 1, -1, -1):
            if i in requested:
                snapshots[i] = {"delta": delta.clone(), "alpha": alpha.clone()}
            t = torch.full((z_curr.shape[0],), i, device=device, dtype=torch.long)
            delta, alpha = sampler.sample_timestep(unet, delta, alpha, c, z_curr, t)
        snapshots[0] = {"delta": delta.clone(), "alpha": alpha.clone()}
    return delta, alpha, snapshots


def _find_pair_index_for_step(trajectory, step_idx: int):
    slice_curr = np.asarray(trajectory.get("pair_slice_curr_np", []), dtype=np.int64)
    hits = np.where(slice_curr == int(step_idx))[0]
    if len(hits):
        return int(hits[0])
    return int(max(0, min(int(step_idx), len(trajectory["pair_curr_airfoils_np"]) - 1)))


def _plot_segment_focus(ax, full_xy, segment_idx, title: str, color: str):
    xy = np.asarray(full_xy, dtype=np.float32)
    if xy.ndim == 2 and xy.shape[1] == 2:
        xy = xy.T
    ax.plot(xy[0], xy[1], color="#bdbdbd", linewidth=1.0, alpha=0.8)
    if segment_idx is not None and len(segment_idx):
        idx = np.asarray(segment_idx, dtype=np.int64)
        ax.plot(xy[0, idx], xy[1, idx], color=color, linewidth=2.0)
        ax.scatter(xy[0, idx], xy[1, idx], color=color, s=18, zorder=3)
    ax.set_xlim(*AIRFOIL_XLIM)
    ax.set_ylim(*AIRFOIL_YLIM)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.set_title(title)


def _segment_zoom_limits(states, segment_idx, region_name: str = "", pad_x: float = 0.015, pad_y: float = 0.010):
    idx = np.asarray(segment_idx, dtype=np.int64)
    if idx.size == 0:
        return AIRFOIL_XLIM, AIRFOIL_YLIM
    parsed_states = []
    for state_xy in states:
        xy = np.asarray(state_xy, dtype=np.float32)
        if xy.ndim == 2 and xy.shape[1] == 2:
            xy = xy.T
        parsed_states.append(xy)

    target_xy = parsed_states[-1]
    target_x = target_xy[0, idx]
    target_y = target_xy[1, idx]
    x_min = float(target_x.min())
    x_max = float(target_x.max())
    y_min = float(target_y.min())
    y_max = float(target_y.max())
    min_x_span = 0.12
    min_y_span = 0.05
    if region_name == "tip_core":
        min_x_span = 0.035
        min_y_span = 0.030
        pad_x = 0.004
        pad_y = 0.006
    elif region_name in {"front_upper", "front_lower", "back_upper", "back_lower"}:
        min_x_span = 0.09
        min_y_span = 0.04
        pad_x = 0.012
        pad_y = 0.009
    elif region_name == "tail_core":
        min_x_span = 0.045
        min_y_span = 0.05
        pad_x = 0.006
        pad_y = 0.008

    if x_max - x_min < min_x_span:
        center = 0.5 * (x_min + x_max)
        x_min = center - 0.5 * min_x_span
        x_max = center + 0.5 * min_x_span
    if y_max - y_min < min_y_span:
        center = 0.5 * (y_min + y_max)
        y_min = center - 0.5 * min_y_span
        y_max = center + 0.5 * min_y_span
    return (x_min - pad_x, x_max + pad_x), (y_min - pad_y, y_max + pad_y)


def _prepare_segment_chain_states(
    bae_model,
    unet,
    sampler,
    trajectory,
    norm_stats,
    device: str,
    pair_idx: int,
    forward_steps,
    reverse_steps,
):
    curr_xy_np = np.asarray(trajectory["pair_curr_airfoils_np"][pair_idx:pair_idx + 1], dtype=np.float32)
    next_xy_np = np.asarray(trajectory["pair_next_airfoils_np"][pair_idx:pair_idx + 1], dtype=np.float32)
    local_mean = np.asarray(norm_stats["local_mean"], dtype=np.float32)
    local_std = np.asarray(norm_stats["local_std"], dtype=np.float32)
    c_np = build_condition_vector(
        trajectory["pair_conditions_np"][pair_idx:pair_idx + 1],
        trajectory["pair_local_features_np"][pair_idx:pair_idx + 1],
        local_mean,
        local_std,
    )
    c = torch.from_numpy(c_np).to(device).float()

    delta_mean_t = torch.from_numpy(norm_stats["delta_mean"]).to(device)
    delta_scale_t = torch.from_numpy(norm_stats["delta_scale"]).to(device)

    with torch.no_grad():
        old_auto_batch = getattr(bae_model, "auto_batch", False)
        if hasattr(bae_model, "change_auto_batch"):
            bae_model.change_auto_batch(True)
        curr_xy = torch.from_numpy(curr_xy_np).to(device)
        next_xy = torch.from_numpy(next_xy_np).to(device)
        z_curr = bae_model.encode(curr_xy, z_ae_mode=True, scale_input=True)
        z_next = bae_model.encode(next_xy, z_ae_mode=True, scale_input=True)
        delta_true_norm = normalize_delta(z_next - z_curr, delta_mean_t, delta_scale_t)
        if hasattr(bae_model, "change_auto_batch"):
            bae_model.change_auto_batch(old_auto_batch)

    forward_items = []
    for t_value in forward_steps:
        t_i = min(max(int(t_value), 0), sampler.T - 1)
        t_forward = torch.tensor([t_i], device=device, dtype=torch.long)
        with torch.no_grad():
            noisy_delta, _ = sampler.schedule_x.forward_diffusion_sample(delta_true_norm, t_forward, device=device)
            noisy_latent = z_curr + denormalize_delta(torch.clamp(noisy_delta, -1.0, 1.0), delta_mean_t, delta_scale_t)
        noisy_xy = decode_latents(bae_model, noisy_latent.detach().cpu().numpy(), device=device)
        forward_items.append((f"current + noise_t_{t_i}", renorm_airfoil(noisy_xy[0]), "noise"))

    with torch.no_grad():
        delta_pred_norm, _, reverse_snapshots = _sample_delta_chain_snapshots(
            unet=unet,
            sampler=sampler,
            c=c,
            z_curr=z_curr,
            requested_steps=tuple(reverse_steps),
            device=device,
        )
        z_generated = z_curr + denormalize_delta(torch.clamp(delta_pred_norm, -1.0, 1.0), delta_mean_t, delta_scale_t)

    reverse_items = []
    for t_value in reverse_steps:
        t_i = min(max(int(t_value), 0), sampler.T - 1)
        snap = reverse_snapshots.get(t_i)
        if snap is None:
            continue
        delta_snap = snap["delta"]
        z_snap = z_curr + denormalize_delta(torch.clamp(delta_snap, -1.0, 1.0), delta_mean_t, delta_scale_t)
        denoised_xy = decode_latents(bae_model, z_snap.detach().cpu().numpy(), device=device)
        reverse_items.append((f"current + denoise_t_{t_i}", renorm_airfoil(denoised_xy[0]), "denoise"))

    generated_xy = decode_latents(bae_model, z_generated.detach().cpu().numpy(), device=device)
    current_r = renorm_airfoil(curr_xy_np[0])
    generated_r = renorm_airfoil(generated_xy[0])
    target_r = renorm_airfoil(next_xy_np[0])

    states = [(f"current s{int(trajectory['pair_slice_curr_np'][pair_idx])}", current_r, "current")]
    states.extend(forward_items)
    states.extend(reverse_items)
    states.append((f"generated s{int(trajectory['pair_slice_next_np'][pair_idx])}", generated_r, "generated"))
    states.append((f"target s{int(trajectory['pair_slice_next_np'][pair_idx])}", target_r, "target"))
    return states


def _plot_segment_state_cell(ax, state_xy, current_ref, target_ref, idx, xlim, ylim, state_key, title="", show_title=True):
    state_colors = {
        "current": "#4e79a7",
        "noise": "#e15759",
        "denoise": "#76b7b2",
        "generated": "#59a14f",
        "target": "#111111",
    }
    state_arr = np.asarray(state_xy, dtype=np.float32)
    if state_arr.ndim == 2 and state_arr.shape[1] == 2:
        state_arr = state_arr.T
    target_arr = np.asarray(target_ref, dtype=np.float32)
    if target_arr.ndim == 2 and target_arr.shape[1] == 2:
        target_arr = target_arr.T
    current_arr = np.asarray(current_ref, dtype=np.float32)
    if current_arr.ndim == 2 and current_arr.shape[1] == 2:
        current_arr = current_arr.T

    ax.plot(target_arr[0], target_arr[1], color="#d9d9d9", linewidth=0.9, alpha=0.9)
    ax.plot(current_arr[0, idx], current_arr[1, idx], color=state_colors["current"], linewidth=1.0, alpha=0.45, linestyle=":")
    ax.plot(target_arr[0, idx], target_arr[1, idx], color=state_colors["target"], linewidth=1.1, alpha=0.8, linestyle="--")
    if idx.size:
        line_width = 1.5 if state_key in {"noise", "denoise", "generated"} else 1.9
        marker_size = 6 if state_key in {"noise", "denoise", "generated"} else 9
        ax.plot(state_arr[0, idx], state_arr[1, idx], color=state_colors[state_key], linewidth=line_width, alpha=0.98)
        ax.scatter(state_arr[0, idx], state_arr[1, idx], color=state_colors[state_key], s=marker_size, zorder=3)
    ax.set_xlim(*xlim)
    ax.set_ylim(*ylim)
    ax.set_aspect("equal")
    ax.grid(alpha=0.15, linewidth=0.5)
    ax.tick_params(labelsize=6, length=2)
    if show_title:
        ax.set_title(title, fontsize=9)


def plot_segment_case_galleries(
    bae_model,
    unet,
    sampler,
    trajectory,
    norm_stats,
    device: str,
    plot_dir: Path,
    max_examples: int = 6,
    forward_steps=(0, 10, 50, 100, 149),
    reverse_steps=(149, 100, 50, 10, 0),
):
    ensure_dir(plot_dir)
    pair_count = len(trajectory["pair_curr_airfoils_np"])
    if pair_count == 0:
        return

    selected_pair_indices = np.linspace(0, pair_count - 1, num=min(max_examples, pair_count), dtype=int)
    segment_gallery_dir = ensure_dir(plot_dir / "segment_case_galleries")
    region_names = ["tip_core", "front_upper", "back_upper", "tail_core", "back_lower", "front_lower"]
    segment_map = _surface_segment_indices(int(np.asarray(trajectory["pair_curr_airfoils_np"][0]).shape[1]))

    for region_name in region_names:
        region_color = SEGMENT_PLOT_COLORS.get(region_name, "#333333")
        example_payload = []
        for pair_idx in selected_pair_indices:
            states = _prepare_segment_chain_states(
                bae_model=bae_model,
                unet=unet,
                sampler=sampler,
                trajectory=trajectory,
                norm_stats=norm_stats,
                device=device,
                pair_idx=int(pair_idx),
                forward_steps=forward_steps,
                reverse_steps=reverse_steps,
            )
            example_payload.append(
                {
                    "pair_idx": int(pair_idx),
                    "case_num": int(np.asarray(trajectory["pair_case_nums_np"])[pair_idx]),
                    "slice_curr": int(np.asarray(trajectory["pair_slice_curr_np"])[pair_idx]),
                    "slice_next": int(np.asarray(trajectory["pair_slice_next_np"])[pair_idx]),
                    "states": states,
                }
            )

        n_cols = len(example_payload[0]["states"])
        fig, axes = plt.subplots(len(example_payload), n_cols, figsize=(2.0 * n_cols, 2.35 * len(example_payload)))
        if len(example_payload) == 1:
            axes = np.asarray([axes])
        idx = np.asarray(segment_map.get(region_name, np.array([], dtype=np.int64)), dtype=np.int64)

        for row, payload in enumerate(example_payload):
            current_ref = payload["states"][0][1]
            target_ref = payload["states"][-1][1]
            xlim, ylim = _segment_zoom_limits([state_xy for _, state_xy, _ in payload["states"]], idx, region_name=region_name)
            for col, (title, state_xy, state_key) in enumerate(payload["states"]):
                ax = axes[row, col]
                _plot_segment_state_cell(
                    ax=ax,
                    state_xy=state_xy,
                    current_ref=current_ref,
                    target_ref=target_ref,
                    idx=idx,
                    xlim=xlim,
                    ylim=ylim,
                    state_key=state_key,
                    title=title,
                    show_title=(row == 0),
                )
                if col == 0:
                    ax.text(
                        -0.22,
                        0.5,
                        f"case {payload['case_num']}\ns{payload['slice_curr']}->{payload['slice_next']}",
                        transform=ax.transAxes,
                        ha="right",
                        va="center",
                        fontsize=8,
                        color=region_color,
                        fontweight="bold",
                    )
                if col > 0:
                    ax.set_yticklabels([])
                if row < len(example_payload) - 1:
                    ax.set_xticklabels([])

        legend_lines = [
            plt.Line2D([0], [0], color="#4e79a7", linestyle=":", linewidth=2, alpha=0.7, label="current ref"),
            plt.Line2D([0], [0], color="#111111", linestyle="--", linewidth=2, alpha=0.8, label="target ref"),
            plt.Line2D([0], [0], color="#e15759", linewidth=2.0, label="noise"),
            plt.Line2D([0], [0], color="#76b7b2", linewidth=2.0, label="denoise"),
            plt.Line2D([0], [0], color="#59a14f", linewidth=2.0, label="generated"),
        ]
        fig.legend(handles=legend_lines, loc="upper center", ncol=5, frameon=False, bbox_to_anchor=(0.5, 0.995))
        fig.suptitle(f"{region_name}: segment evolution across cases and steps", y=1.02, fontsize=13, color=region_color)
        plt.tight_layout(rect=(0, 0, 1, 0.98))
        plt.savefig(segment_gallery_dir / f"{region_name}_gallery.png", dpi=220)
        plt.close(fig)


def plot_segment_chain_example(
    bae_model,
    unet,
    sampler,
    trajectory,
    norm_stats,
    device: str,
    plot_dir: Path,
    filename: str = "segment_chain_example.png",
    step_idx: int = 0,
    forward_steps=(0, 10, 50, 100, 149),
    reverse_steps=(149, 100, 50, 10, 0),
):
    ensure_dir(plot_dir)
    if len(trajectory["pair_curr_airfoils_np"]) == 0:
        return

    pair_idx = _find_pair_index_for_step(trajectory, step_idx)
    curr_xy_np = np.asarray(trajectory["pair_curr_airfoils_np"][pair_idx:pair_idx + 1], dtype=np.float32)
    next_xy_np = np.asarray(trajectory["pair_next_airfoils_np"][pair_idx:pair_idx + 1], dtype=np.float32)
    local_mean = np.asarray(norm_stats["local_mean"], dtype=np.float32)
    local_std = np.asarray(norm_stats["local_std"], dtype=np.float32)
    c_np = build_condition_vector(
        trajectory["pair_conditions_np"][pair_idx:pair_idx + 1],
        trajectory["pair_local_features_np"][pair_idx:pair_idx + 1],
        local_mean,
        local_std,
    )
    c = torch.from_numpy(c_np).to(device).float()

    delta_mean_t = torch.from_numpy(norm_stats["delta_mean"]).to(device)
    delta_scale_t = torch.from_numpy(norm_stats["delta_scale"]).to(device)

    with torch.no_grad():
        old_auto_batch = getattr(bae_model, "auto_batch", False)
        if hasattr(bae_model, "change_auto_batch"):
            bae_model.change_auto_batch(True)
        curr_xy = torch.from_numpy(curr_xy_np).to(device)
        next_xy = torch.from_numpy(next_xy_np).to(device)
        z_curr = bae_model.encode(curr_xy, z_ae_mode=True, scale_input=True)
        z_next = bae_model.encode(next_xy, z_ae_mode=True, scale_input=True)
        delta_true_norm = normalize_delta(z_next - z_curr, delta_mean_t, delta_scale_t)
        if hasattr(bae_model, "change_auto_batch"):
            bae_model.change_auto_batch(old_auto_batch)

    forward_items = []
    for t_value in forward_steps:
        t_i = min(max(int(t_value), 0), sampler.T - 1)
        t_forward = torch.tensor([t_i], device=device, dtype=torch.long)
        with torch.no_grad():
            noisy_delta, _ = sampler.schedule_x.forward_diffusion_sample(delta_true_norm, t_forward, device=device)
            noisy_latent = z_curr + denormalize_delta(torch.clamp(noisy_delta, -1.0, 1.0), delta_mean_t, delta_scale_t)
        noisy_xy = decode_latents(bae_model, noisy_latent.detach().cpu().numpy(), device=device)
        forward_items.append((f"noise t={t_i}", renorm_airfoil(noisy_xy[0]), "noise"))

    with torch.no_grad():
        delta_pred_norm, _, reverse_snapshots = _sample_delta_chain_snapshots(
            unet=unet,
            sampler=sampler,
            c=c,
            z_curr=z_curr,
            requested_steps=tuple(reverse_steps),
            device=device,
        )
        z_generated = z_curr + denormalize_delta(torch.clamp(delta_pred_norm, -1.0, 1.0), delta_mean_t, delta_scale_t)

    reverse_items = []
    for t_value in reverse_steps:
        t_i = min(max(int(t_value), 0), sampler.T - 1)
        snap = reverse_snapshots.get(t_i)
        if snap is None:
            continue
        delta_snap = snap["delta"]
        z_snap = z_curr + denormalize_delta(torch.clamp(delta_snap, -1.0, 1.0), delta_mean_t, delta_scale_t)
        denoised_xy = decode_latents(bae_model, z_snap.detach().cpu().numpy(), device=device)
        reverse_items.append((f"reverse t={t_i}", renorm_airfoil(denoised_xy[0]), "denoise"))

    generated_xy = decode_latents(bae_model, z_generated.detach().cpu().numpy(), device=device)

    current_r = renorm_airfoil(curr_xy_np[0])
    generated_r = renorm_airfoil(generated_xy[0])
    target_r = renorm_airfoil(next_xy_np[0])

    segment_map = _surface_segment_indices(int(current_r.shape[1]))
    region_names = ["tip_core", "front_upper", "back_upper", "tail_core", "back_lower", "front_lower"]
    states = [(f"current s{int(trajectory['pair_slice_curr_np'][pair_idx])}", current_r, "current")]
    states.extend(forward_items)
    states.extend(reverse_items)
    states.append((f"generated s{int(trajectory['pair_slice_next_np'][pair_idx])}", generated_r, "generated"))
    states.append((f"target s{int(trajectory['pair_slice_next_np'][pair_idx])}", target_r, "target"))

    state_colors = {
        "current": "#4e79a7",
        "noise": "#e15759",
        "denoise": "#76b7b2",
        "generated": "#59a14f",
        "target": "#111111",
    }
    fig, axes = plt.subplots(len(region_names), len(states), figsize=(2.1 * len(states), 2.7 * len(region_names)))
    if len(region_names) == 1:
        axes = np.asarray([axes])
    for row, region_name in enumerate(region_names):
        seg_idx = segment_map.get(region_name, np.array([], dtype=np.int64))
        label_color = SEGMENT_PLOT_COLORS.get(region_name, "#333333")
        xlim, ylim = _segment_zoom_limits([state_xy for _, state_xy, _ in states], seg_idx, region_name=region_name)
        idx = np.asarray(seg_idx, dtype=np.int64)
        for col, (col_title, state_xy, state_key) in enumerate(states):
            ax = axes[row, col]
            state_arr = np.asarray(state_xy, dtype=np.float32)
            if state_arr.ndim == 2 and state_arr.shape[1] == 2:
                state_arr = state_arr.T
            target_arr = np.asarray(target_r, dtype=np.float32)
            if target_arr.ndim == 2 and target_arr.shape[1] == 2:
                target_arr = target_arr.T
            current_arr = np.asarray(current_r, dtype=np.float32)
            if current_arr.ndim == 2 and current_arr.shape[1] == 2:
                current_arr = current_arr.T

            ax.plot(target_arr[0], target_arr[1], color="#cfcfcf", linewidth=0.9, alpha=0.9)
            ax.plot(current_arr[0, idx], current_arr[1, idx], color=state_colors["current"], linewidth=1.2, alpha=0.45, linestyle=":")
            ax.plot(target_arr[0, idx], target_arr[1, idx], color=state_colors["target"], linewidth=1.4, alpha=0.8, linestyle="--")
            if idx.size:
                line_width = 1.6 if state_key in {"noise", "denoise", "generated"} else 2.0
                marker_size = 7 if state_key in {"noise", "denoise", "generated"} else 10
                ax.plot(state_arr[0, idx], state_arr[1, idx], color=state_colors[state_key], linewidth=line_width, alpha=0.98)
                ax.scatter(state_arr[0, idx], state_arr[1, idx], color=state_colors[state_key], s=marker_size, zorder=3)
            ax.set_xlim(*xlim)
            ax.set_ylim(*ylim)
            ax.set_aspect("equal")
            ax.grid(alpha=0.15, linewidth=0.5)
            ax.tick_params(labelsize=7, length=2)
            if row == 0:
                ax.set_title(col_title, fontsize=10)
            else:
                ax.set_title("")
            if col == 0:
                ax.text(
                    -0.18,
                    0.5,
                    region_name,
                    transform=ax.transAxes,
                    ha="right",
                    va="center",
                    fontsize=10,
                    color=label_color,
                    fontweight="bold",
                )
            if col > 0:
                ax.set_yticklabels([])
            if row < len(region_names) - 1:
                ax.set_xticklabels([])

    legend_lines = [
        plt.Line2D([0], [0], color=state_colors["current"], linestyle=":", linewidth=2, alpha=0.7, label="current ref"),
        plt.Line2D([0], [0], color=state_colors["target"], linestyle="--", linewidth=2, alpha=0.8, label="target ref"),
        plt.Line2D([0], [0], color=state_colors["noise"], linewidth=2.8, label="noise"),
        plt.Line2D([0], [0], color=state_colors["denoise"], linewidth=2.8, label="denoise"),
        plt.Line2D([0], [0], color=state_colors["generated"], linewidth=2.8, label="generated"),
    ]
    fig.legend(handles=legend_lines, loc="upper center", ncol=5, frameon=False, bbox_to_anchor=(0.5, 0.995))
    fig.suptitle("Segment evolution across forward and reverse diffusion steps", y=1.02, fontsize=13)
    plt.tight_layout(rect=(0, 0, 1, 0.98))
    plt.savefig(plot_dir / filename, dpi=220)
    plt.close(fig)


def plot_model_b_step_chain(
    bae_model,
    unet,
    sampler,
    trajectory,
    norm_stats,
    device: str,
    plot_dir: Path,
    filename: str = "bezier_model_b_segmented_curriculum_step_chain.png",
    step_indices=(0, 5),
    forward_steps=(0, 10, 50, 149),
    backward_steps=(149, 50, 10, 0),
):
    ensure_dir(plot_dir)
    if len(trajectory["pair_curr_airfoils_np"]) == 0:
        return

    delta_mean_t = torch.from_numpy(norm_stats["delta_mean"]).to(device)
    delta_scale_t = torch.from_numpy(norm_stats["delta_scale"]).to(device)
    columns_per_row = 2 + len(forward_steps) + len(backward_steps) + 2
    fig, ax = plt.subplots(
        2 * len(step_indices),
        columns_per_row,
        figsize=(2.55 * columns_per_row, 4.7 * len(step_indices)),
    )
    if len(step_indices) == 1:
        ax = np.asarray(ax).reshape(2, columns_per_row)

    unet.eval()
    bae_model.eval()
    for row_idx, step_idx in enumerate(step_indices):
        pair_idx = _find_pair_index_for_step(trajectory, step_idx)
        curr_xy_np = np.asarray(trajectory["pair_curr_airfoils_np"][pair_idx:pair_idx + 1], dtype=np.float32)
        next_xy_np = np.asarray(trajectory["pair_next_airfoils_np"][pair_idx:pair_idx + 1], dtype=np.float32)
        local_mean = np.asarray(norm_stats["local_mean"], dtype=np.float32)
        local_std = np.asarray(norm_stats["local_std"], dtype=np.float32)
        c_np = build_condition_vector(
            trajectory["pair_conditions_np"][pair_idx:pair_idx + 1],
            trajectory["pair_local_features_np"][pair_idx:pair_idx + 1],
            local_mean,
            local_std,
        )
        c = torch.from_numpy(c_np).to(device).float()

        with torch.no_grad():
            old_auto_batch = getattr(bae_model, "auto_batch", False)
            if hasattr(bae_model, "change_auto_batch"):
                bae_model.change_auto_batch(True)
            curr_xy = torch.from_numpy(curr_xy_np).to(device)
            next_xy = torch.from_numpy(next_xy_np).to(device)
            z_curr = bae_model.encode(curr_xy, z_ae_mode=True, scale_input=True)
            z_next = bae_model.encode(next_xy, z_ae_mode=True, scale_input=True)
            curr_recon, _, _ = bae_model.decode_z(z_curr, z_ae_mode=True, denormalize_output=True, normalized_data=False)
            delta_true_norm = normalize_delta(z_next - z_curr, delta_mean_t, delta_scale_t)
            if hasattr(bae_model, "change_auto_batch"):
                bae_model.change_auto_batch(old_auto_batch)

        forward_items = []
        for t_value in forward_steps:
            t_i = min(max(int(t_value), 0), sampler.T - 1)
            t = torch.tensor([t_i], device=device, dtype=torch.long)
            with torch.no_grad():
                noisy_delta, _ = sampler.schedule_x.forward_diffusion_sample(delta_true_norm, t, device=device)
                noisy_latent = z_curr + denormalize_delta(torch.clamp(noisy_delta, -1.0, 1.0), delta_mean_t, delta_scale_t)
            noisy_xy = decode_latents(bae_model, noisy_latent.detach().cpu().numpy(), device=device)
            forward_items.append(
                (f"forward t={int(t_value)}", renorm_airfoil(noisy_xy[0]), noisy_delta[0].detach().cpu().numpy())
            )

        with torch.no_grad():
            delta_pred_norm, _, reverse_snapshots = _sample_delta_chain_snapshots(
                unet=unet,
                sampler=sampler,
                c=c,
                z_curr=z_curr,
                requested_steps=backward_steps,
                device=device,
            )
            z_generated = z_curr + denormalize_delta(torch.clamp(delta_pred_norm, -1.0, 1.0), delta_mean_t, delta_scale_t)

        backward_items = []
        for t_value in backward_steps:
            t_i = min(max(int(t_value), 0), sampler.T - 1)
            snap = reverse_snapshots.get(t_i)
            if snap is None:
                continue
            delta_snap = snap["delta"]
            z_snap = z_curr + denormalize_delta(torch.clamp(delta_snap, -1.0, 1.0), delta_mean_t, delta_scale_t)
            snap_xy = decode_latents(bae_model, z_snap.detach().cpu().numpy(), device=device)
            backward_items.append(
                (f"reverse t={int(t_value)}", renorm_airfoil(snap_xy[0]), delta_snap[0].detach().cpu().numpy())
            )

        generated_xy = decode_latents(bae_model, z_generated.detach().cpu().numpy(), device=device)
        delta_generated_norm = normalize_delta(z_generated - z_curr, delta_mean_t, delta_scale_t)
        row_title = int(np.asarray(trajectory["pair_slice_curr_np"])[pair_idx]) if "pair_slice_curr_np" in trajectory else int(step_idx)
        next_title = int(np.asarray(trajectory["pair_slice_next_np"])[pair_idx]) if "pair_slice_next_np" in trajectory else row_title + STEP_COMPRESSION
        columns = [
            (f"x_{row_title} current", renorm_airfoil(curr_xy_np[0]), z_curr[0].detach().cpu().numpy(), "black"),
            ("encoded", renorm_airfoil(curr_recon[0].detach().cpu().numpy()), delta_true_norm[0].detach().cpu().numpy(), "#9467bd"),
        ]
        columns.extend([(title, xy, heat, "#9467bd") for title, xy, heat in forward_items])
        columns.extend([(title, xy, heat, "#9467bd") for title, xy, heat in backward_items])
        columns.extend(
            [
                (f"generated x_{next_title}", renorm_airfoil(generated_xy[0]), delta_generated_norm[0].detach().cpu().numpy(), "#9467bd"),
                (f"target next x_{next_title}", renorm_airfoil(next_xy_np[0]), delta_true_norm[0].detach().cpu().numpy(), "black"),
            ]
        )

        airfoil_row = 2 * row_idx
        heatmap_row = airfoil_row + 1
        for col_idx, (title, xy, heatmap, color) in enumerate(columns):
            _plot_airfoil(ax[airfoil_row, col_idx], xy, color=color)
            ax[airfoil_row, col_idx].set_title(title)
            _plot_latent_heatmap(ax[heatmap_row, col_idx], heatmap, title="gradient map")

    plt.tight_layout()
    plt.savefig(plot_dir / filename, dpi=200)
    plt.close(fig)


def plot_true_vs_generated(init_xy, target_xy, gen_xy, alpha_true, alpha_pred, plot_dir: Path, selected_indices=None):
    ensure_dir(plot_dir)
    if selected_indices is None:
        selected_indices = [idx for idx in [108, 67, 139, 42, 13] if idx < len(target_xy)]
        if not selected_indices:
            selected_indices = list(range(min(5, len(target_xy))))
    fig, ax = plt.subplots(len(selected_indices), 3, figsize=(12, 2.4 * len(selected_indices)))
    if len(selected_indices) == 1:
        ax = np.asarray([ax])
    for row, idx in enumerate(selected_indices):
        for col, (xy, title, color) in enumerate(
            [
                (init_xy[idx], "initial", "black"),
                (target_xy[idx], "target final", "black"),
                (gen_xy[idx], "generated final", "#9467bd"),
            ]
        ):
            axis = ax[row, col]
            axis.plot(xy[0], xy[1], color=color, linewidth=1.2)
            axis.set_title(title)
            axis.set_aspect("equal", adjustable="box")
            axis.axis("off")
        ax[row, 2].text(
            0.02,
            0.95,
            f"alpha true={float(alpha_true[idx]):.3f}\nalpha gen={float(alpha_pred[idx]):.3f}",
            transform=ax[row, 2].transAxes,
            ha="left",
            va="top",
            fontsize=8,
        )
    plt.tight_layout()
    plt.savefig(plot_dir / "true_vs_generated_bezier_model_b_segmented_curriculum.png", dpi=200)
    plt.close(fig)


def main(prepared):
    set_seed(SEED)
    device = resolve_device()
    output_dir = ensure_dir(Path(OUTPUT_DIR or LOCAL_ROOT / "outputs" / f"frac{TRAIN_FRACTION:g}"))
    csv_dir = ensure_dir(output_dir / "metrics" / "csv")
    plot_dir = ensure_dir(output_dir / "plots")

    train_traj = prepared["train_trajectory"]
    val_traj = prepared["val_trajectory"]
    test_traj = prepared["test_trajectory"]
    train_airfoils_np = np.asarray(prepared["airfoils_train_np"], dtype=np.float32)
    val_airfoils_np = np.asarray(prepared["airfoils_val_np"], dtype=np.float32)
    bae_model = build_ae(device)
    bae_model, ae_stats, ae_loaded_from_checkpoint = train_or_load_ae(
        bae_model,
        train_airfoils_np,
        val_airfoils_np,
        device,
    )

    n_train = max(1, int(len(train_traj["pair_curr_airfoils_np"]) * float(TRAIN_FRACTION) / 100.0))
    for key in list(train_traj.keys()):
        if key.startswith("pair_") and hasattr(train_traj[key], "__len__") and len(train_traj[key]) == len(train_traj["pair_curr_airfoils_np"]):
            train_traj[key] = train_traj[key][:n_train]

    train_split = build_latent_split(bae_model, train_traj, device, filter_small_steps=True)
    val_split = build_latent_split(bae_model, val_traj, device, filter_small_steps=False)
    delta_mean, delta_scale = compute_delta_normalization(train_split["z_curr"], train_split["z_next"])
    alpha_mean, alpha_scale = compute_alpha_normalization(train_split["alpha_curr"], train_split["alpha_next"])
    local_mean, local_std = compute_local_feature_normalization(train_split["local_curr"])
    norm_stats = {
        "delta_mean": delta_mean,
        "delta_scale": delta_scale,
        "alpha_mean": alpha_mean,
        "alpha_scale": alpha_scale,
        "local_mean": local_mean,
        "local_std": local_std,
    }
    save_json(
        {
            "step_compression": STEP_COMPRESSION,
            "kept_pairs": train_split["kept_pairs"],
            "dropped_pairs": train_split["dropped_pairs"],
            "delta_scale_min": float(delta_scale.min()),
            "delta_scale_max": float(delta_scale.max()),
            "delta_scale_mean": float(delta_scale.mean()),
            "alpha_mean": alpha_mean.tolist(),
            "alpha_scale": alpha_scale.tolist(),
            "local_feature_names": list(LOCAL_SEGMENT_FEATURE_NAMES),
            "local_mean": local_mean.tolist(),
            "local_std": local_std.tolist(),
        },
        output_dir / "metrics" / "bezier_model_b_segmented_curriculum_normalization.json",
    )

    if device == "cuda":
        torch.cuda.empty_cache()

    batch_train = resolve_loader_batch_size(DDM_BATCH_TRAIN, len(train_split["z_curr"]))
    batch_val = resolve_loader_batch_size(DDM_BATCH_TEST, len(val_split["z_curr"]))
    train_loader = make_loader(train_split, shuffle=True, batch_size=batch_train, local_mean=local_mean, local_std=local_std)
    val_loader = make_loader(val_split, shuffle=False, batch_size=batch_val, local_mean=local_mean, local_std=local_std)

    unet = UNET(**UNET_CFG).to(device)
    sampler = BaselineSampler_AoA(**SAMPLER_CFG)
    unet, history, loaded_ddm = train_or_load_ddm(unet, sampler, train_loader, val_loader, norm_stats, device, csv_dir, bae_model)
    plot_model_b_loss_history(history, plot_dir)
    plot_latent_mse_history(history, plot_dir)
    plot_segment_region_loss_history(history, plot_dir)
    history_df = pd.DataFrame(history)
    history_df.to_csv(csv_dir / "training_history_bezier_model_b.csv", index=False)
    history_df.loc[:, ["epoch", "train_latent_mse", "val_latent_mse", "train_curriculum_phase", "val_curriculum_phase"]].to_csv(
        csv_dir / "latent_mse_history.csv",
        index=False,
    )
    segment_csv_cols = ["epoch", "train_curriculum_phase", "val_curriculum_phase"]
    for region_name in SEGMENT_REGION_WEIGHTS:
        segment_csv_cols.append(f"train_region_{region_name}")
        segment_csv_cols.append(f"val_region_{region_name}")
    history_df.loc[:, segment_csv_cols].to_csv(csv_dir / "segment_region_mse_history.csv", index=False)

    test_metrics, rollout_per_case_df = evaluate_generation(bae_model, unet, sampler, test_traj, norm_stats, device, plot_dir)
    set_seed(SEED)
    plot_model_b_step_chain(
        bae_model=bae_model,
        unet=unet,
        sampler=sampler,
        trajectory=test_traj,
        norm_stats=norm_stats,
        device=device,
        plot_dir=plot_dir,
    )
    plot_segment_chain_example(
        bae_model=bae_model,
        unet=unet,
        sampler=sampler,
        trajectory=test_traj,
        norm_stats=norm_stats,
        device=device,
        plot_dir=plot_dir,
        step_idx=0,
        forward_steps=tuple(min(t, sampler.T - 1) for t in (0, 10, 50, 100, 149)),
        reverse_steps=tuple(min(t, sampler.T - 1) for t in (149, 100, 50, 10, 0)),
    )
    plot_segment_case_galleries(
        bae_model=bae_model,
        unet=unet,
        sampler=sampler,
        trajectory=test_traj,
        norm_stats=norm_stats,
        device=device,
        plot_dir=plot_dir,
        max_examples=6,
        forward_steps=tuple(min(t, sampler.T - 1) for t in (0, 10, 50, 100, 149)),
        reverse_steps=tuple(min(t, sampler.T - 1) for t in (149, 100, 50, 10, 0)),
    )
    rollout_per_case_df.to_csv(csv_dir / "rollout_per_case_metrics.csv", index=False)
    save_json(test_metrics, output_dir / "metrics" / "metrics_summary.json")
    save_json(format_metrics_for_readability(test_metrics), output_dir / "metrics" / "metrics_summary_readable.json")
    save_json(
        {
            "model": MODEL_ALIAS,
            "shared_from": SHARED_AE_SOURCE_ALIAS,
            "step_compression": STEP_COMPRESSION,
            "epochs": DDM_TRAIN_EPOCHS,
            "loaded_ae_from_checkpoint": bool(ae_loaded_from_checkpoint),
            "loaded_ddm_from_checkpoint": bool(loaded_ddm),
            "history_csv": "csv/training_history_bezier_model_b.csv",
            "latent_mse_history_csv": "csv/latent_mse_history.csv",
            "segment_region_mse_history_csv": "csv/segment_region_mse_history.csv",
            "rollout_per_case_metrics_csv": "csv/rollout_per_case_metrics.csv",
            "true_vs_generated_plot": "plots/true_vs_generated_bezier_model_b_segmented_curriculum.png",
            "step_chain_plot": "plots/bezier_model_b_segmented_curriculum_step_chain.png",
            "segment_chain_example_plot": "plots/segment_chain_example.png",
            "segment_case_gallery_dir": "plots/segment_case_galleries",
            "train_latent_mse_plot": "plots/train_latent_mse_plot_ddm.png",
            "segment_region_mse_plot": "plots/segment_region_mse_plot_ddm.png",
            "sampler": SAMPLER_CFG,
            "unet": UNET_CFG,
            "ae_checkpoint": str(AE_STATE_PATH),
            "ddm_checkpoint": str(DDM_STATE_PATH),
            "segmented_surface_loss_weight": float(SEGMENTED_SURFACE_LOSS_WEIGHT),
            "segment_region_weights": dict(SEGMENT_REGION_WEIGHTS),
            "tip_tail_curvature_loss_weight": float(TIP_TAIL_CURVATURE_LOSS_WEIGHT),
            "front_back_curvature_loss_weight": float(FRONT_BACK_CURVATURE_LOSS_WEIGHT),
            "curriculum_phases": [(str(name), None if duration is None else int(duration)) for name, duration in CURRICULUM_PHASES],
            "local_segment_feature_names": list(LOCAL_SEGMENT_FEATURE_NAMES),
            "local_segment_feature_scales": LOCAL_SEGMENT_FEATURE_SCALES.tolist(),
            "ae_stats": ae_stats,
        },
        output_dir / "metrics" / "run_metadata.json",
    )
    print(f"Bezier Model B Segmented Curriculum metrics: {output_dir / 'metrics' / 'metrics_summary.json'}")
