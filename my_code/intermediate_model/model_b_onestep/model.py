from __future__ import annotations

import json
import random
import shutil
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
        from ..model_a_newAE.bezier_ae import BAE
        from ..model_a import model as bezier_a
        from ..model_a.ddm.samplers import BaselineSampler_AoA, get_index_from_list
        from ..model_a.ddm.unets import UNET
        from ..model_a.metrics import airfoil_statistics, renorm_airfoil, shape_distance
    else:
        raise ImportError
except Exception:
    _THIS_DIR = Path(__file__).resolve().parent
    _PARENT = _THIS_DIR.parent
    if str(_PARENT) not in sys.path:
        sys.path.insert(0, str(_PARENT))
    from model_a_newAE.bezier_ae import BAE
    from model_a import model as bezier_a
    from model_a.ddm.samplers import BaselineSampler_AoA, get_index_from_list
    from model_a.ddm.unets import UNET
    from model_a.metrics import airfoil_statistics, renorm_airfoil, shape_distance


DATA_DIR = None
OUTPUT_DIR = None
DEVICE = "auto"

LOADING_AE = True
LOADING_DDM = False
TRAIN_FRACTION = 100.0
SEED = 42
BATCH_SIZE = 32
RUN_VARIANT_TAG = "base"

AE_N_CONTROL_POINTS = 80
AE_N_DATA_POINTS = 192
AE_CP_LAYERS = [384, 384, 384]
AE_W_LAYERS = [384, 384, 384]
AE_BATCH_SIZE = 8192
AE_EPOCHS = 2000
AE_REG_FAC = 0.0001
AE_LR_INIT = 1e-3
AE_USE_SCHEDULER = True
AE_SCHED_T_MAX = 2000
AE_STAT_INTERVAL = 1
AE_MODEL_SAVE_INTERVAL = 100
AE_W_MIN = 0.10
AE_W_MULTIPLIER = 2.0
AE_FREE_W_MULTIPLIER = 3.0
AE_UNRESTRICTED = False
AE_TIP_STRATEGY = "soft"
AE_DECODER_MODE = "global"
AE_RESTRICTED_FREE_CP = 6 if AE_TIP_STRATEGY == "hard" else 3
AE_LOSS_CONFIG = {
    "point_weight": 1.0,
    "front_point_weight": 0.35,
    "front_x_max": 0.15,
    "front_upper_curvature_weight": 0.0,
    "front_upper_curvature_x_max": 0.20,
    "front_curvature_weight": 1.20,
    "front_curvature_x_max": 0.45,
    "back_curvature_weight": 0.30,
    "back_curvature_x_min": 0.55,
    "back_upper_curvature_weight": 0.45,
    "back_upper_curvature_x_min": 0.55,
    "tail_point_weight": 0.35,
    "tail_x_min": 0.88,
    "diff1_weight": 0.25,
    "diff2_weight": 0.3,
    "tip_structure": AE_TIP_STRATEGY,
    "tip_x_alignment_weight": 0.12,
    "tip_y_symmetry_weight": 0.12,
    "tip_sharpness_weight": 0.0,
    "tip_point_enforce_weight": 0.0,
    "tip_side_point_enforce_weight": 0.0,
    "tip_weight_boost_weight": 0.0,
    "tip_weight_symmetry_weight": 0.0,
    "tip_weight_order_weight": 0.0,
    "tip_polygon_tangent_weight": 0.0,
    "tip_polygon_curvature_weight": 0.0,
    "tip_roundness_curvature_weight": 0.0,
    "tip_roundness_symmetry_weight": 0.0,
    "tip_exit_min_angle_weight": 0.0,
    "tip_exit_min_angle_deg": 28.0,
    "tip_curve_curvature_weight": 0.0,
    "tip_curve_curvature_window": 2,
    "tip_min_radius_weight": 0.0,
    "tip_min_radius": 0.01,
    "tip_local_convexity_weight": 0.0,
    "tip_local_convexity_margin": 5e-4,
    "tip_local_cp_laplacian_weight": 0.0,
    "tip_local_min_spacing_weight": 0.0,
    "tip_local_min_spacing": 0.012,
    "tip_local_outlier_weight": 0.0,
    "tip_local_outlier_radius": 0.02,
    "tip_first_point_symmetry_weight": 0.0,
    "tip_first_point_radius_weight": 0.0,
    "tip_first_point_radius_target": 0.010,
    "tip_first_point_tangent_weight": 0.0,
    "tip_curvature_symmetry_weight": 0.12,
    "tip_duplicate_point": True,
    "tip_weight_target": 1.6,
    "tip_weight_targets_hard": None,
    "middle_weight_boost_weight": 0.0,
    "middle_weight_target": 2.2,
    "middle_weight_x_start": 0.2,
    "middle_weight_x_end": 0.8,
}
AE_X_SCALER = [0.25, 1.0]
AE_Y_SCALER = [0.0, 5.0]

STEP_COMPRESSION = 5
TRAJECTORY_PAIR_MODE = "local_step"
USE_INITIAL_CASE_CONDITIONS_ONLY = False  # dynamic cols (cl_con, area_con, cd_val, alpha) from current slice
CONDITION_COLUMN_NAMES_FULL = ["mach", "reynolds", "cl_target", "progress", "cl_con", "area_con", "cd_val"]
CONDITION_PRESETS = {
    "full": ["mach", "reynolds", "cl_target", "progress", "cl_con", "area_con", "cd_val"],
    "mach_cl_progress": ["mach", "cl_target", "progress"],
    "mach_cl_progress_clcon": ["mach", "cl_target", "progress", "cl_con"],
    "mach_re_cltarget_progress": ["mach", "reynolds", "cl_target", "progress"],
}
CONDITION_PRESET = "full"
USE_PROGRESS_CONDITION = False  # progress is now part of the 7D condition vector, not a separate append
CONDITION_NORM_MEAN = None
CONDITION_NORM_STD = None
MAX_INFERENCE_STEPS = 80
DELTA_Z_RECON_LOSS_WEIGHT = 1.0
ALPHA_NEXT_LOSS_WEIGHT = 0.1
ONE_STEP_XY_RECON_LOSS_WEIGHT = 0.0
ONE_STEP_DO_NO_HARM_LOSS_WEIGHT = 0.0
DELTA_DIRECTION_LOSS_WEIGHT = 0.0
DELTA_NORM_LOSS_WEIGHT = 0.0
DELTA_MAGNITUDE_GUARD_LOSS_WEIGHT = 0.0
DELTA_MAGNITUDE_MAX_RATIO = 1.25
SMALL_STEP_DELTA_RECON_LOSS_WEIGHT = 2.0
SMALL_STEP_DELTA_WEIGHT_REFERENCE = 0.4
SMALL_STEP_DELTA_WEIGHT_MAX = 8.0
LARGE_STEP_WEIGHT_ENABLE = True
LARGE_STEP_WEIGHT_STRENGTH = 1.0
LARGE_STEP_WEIGHT_POWER = 1.0
EVAL_DELTA_SCALING_ENABLE = False
EVAL_DELTA_SCALING_MODE = "pred_norm_bucket"
EVAL_DELTA_SCALING_SMALL_FACTOR = 0.90
EVAL_DELTA_SCALING_MEDIUM_FACTOR = 1.00
EVAL_DELTA_SCALING_LARGE_FACTOR = 1.10
EVAL_DELTA_SCALING_SMALL_REL_THRESHOLD = 0.85
EVAL_DELTA_SCALING_LARGE_REL_THRESHOLD = 1.15
ONE_STEP_XY_RECON_MAX_BATCH = 512
MIN_TRAIN_STEP_NORM = 0.0

CHAIN_CASE_SPECS = [
    {"case_num": 84, "step_indices": (0, 5, 10, 15)},
    {"case_num": 333, "step_indices": (0, 5, 10, 15)},
    {"case_num": 110, "step_indices": (0, 5, 10, 15)},
]

DDM_TRAIN_EPOCHS = 300
DDM_LR = 3e-4
DDM_LOSS_TYPE = "huber"
DDM_HUBER_DELTA = 0.5
DDM_GRAD_CLIP = 1.0
DDM_BATCH_TRAIN = 64
DDM_BATCH_TEST = 64

DDM_DIAG_SAMPLE_EVERY = 10
DDM_DIAG_SAMPLE_BATCH = 64

SAMPLER_CFG = {
    "T": 150,
    "start_x": 1e-4,
    "end_x": 0.02,
    "start_alpha": 1e-5,
    "end_alpha": 0.0015,
    "noise_std_x": 0.1,
    "noise_std_alpha": 0.1,
}

UNET_CFG = dict(bezier_a.UNET_CFG)
UNET_CFG.update(
    {
        "c_dim": 0,
        "latent_channels": 4,
        "N_dim": AE_N_CONTROL_POINTS if (AE_UNRESTRICTED or AE_TIP_STRATEGY == "hard") else AE_N_CONTROL_POINTS - AE_RESTRICTED_FREE_CP,
        "down_channels": [32, 64],
        "middle_channel": 64,
        "up_channels": [64, 32],
    }
)

LOCAL_ROOT = Path(__file__).resolve().parent
MODEL_A_ROOT = LOCAL_ROOT.parent / "model_a_newAE"
MODEL_ALIAS = "model_b_onestep"
SHARED_AE_SOURCE_ALIAS = "model_a_newAE"
AE_CHECKPOINT_DIR = LOCAL_ROOT / "checkpoint_ae"
AE_STATE_PATH = AE_CHECKPOINT_DIR / "ae_state_dict.pt"
AE_STATS_PATH = AE_CHECKPOINT_DIR / "ae_stats.pt"
MODEL_A_AE_STATE_PATH = MODEL_A_ROOT / "checkpoint_ae" / "ae_state_dict.pt"
MODEL_A_AE_STATS_PATH = MODEL_A_ROOT / "checkpoint_ae" / "ae_stats.pt"
DDM_CHECKPOINT_DIR = LOCAL_ROOT / "checkpoint_ddm"
DDM_STATE_PATH = None
DDM_STATS_PATH = None


def _condition_names_for_preset(preset: str):
    if preset not in CONDITION_PRESETS:
        raise ValueError(f"Unknown CONDITION_PRESET '{preset}'. Available: {sorted(CONDITION_PRESETS)}")
    return list(CONDITION_PRESETS[preset])


ACTIVE_CONDITION_NAMES = _condition_names_for_preset(CONDITION_PRESET)
ACTIVE_CONDITION_INDICES = [CONDITION_COLUMN_NAMES_FULL.index(name) for name in ACTIVE_CONDITION_NAMES]


def update_condition_dim() -> None:
    base_dim = 2 * len(ACTIVE_CONDITION_INDICES)
    if USE_PROGRESS_CONDITION:
        base_dim += 2
    UNET_CFG["c_dim"] = int(base_dim)


def build_variant_tag() -> str:
    progress_tag = "prog" if USE_PROGRESS_CONDITION else "noprog"
    return f"{CONDITION_PRESET}_{progress_tag}_{RUN_VARIANT_TAG}"


def refresh_checkpoint_paths() -> None:
    global DDM_STATE_PATH, DDM_STATS_PATH
    variant = build_variant_tag()
    DDM_STATE_PATH = DDM_CHECKPOINT_DIR / f"ddm_model_b_onestep_{variant}_unet_state_dict.pt"
    DDM_STATS_PATH = DDM_CHECKPOINT_DIR / f"ddm_model_b_onestep_{variant}_stats.pt"


def set_condition_preset(preset: str) -> None:
    global CONDITION_PRESET, ACTIVE_CONDITION_NAMES, ACTIVE_CONDITION_INDICES
    CONDITION_PRESET = str(preset)
    ACTIVE_CONDITION_NAMES = _condition_names_for_preset(CONDITION_PRESET)
    ACTIVE_CONDITION_INDICES = [CONDITION_COLUMN_NAMES_FULL.index(name) for name in ACTIVE_CONDITION_NAMES]
    update_condition_dim()
    refresh_checkpoint_paths()


def set_run_variant_tag(tag: str) -> None:
    global RUN_VARIANT_TAG
    RUN_VARIANT_TAG = str(tag)
    refresh_checkpoint_paths()


def set_use_progress_condition(enabled: bool) -> None:
    # Progress is now embedded in the 7D condition vector (index 3).
    # Enabling the separate append would double-count it and corrupt c_dim.
    if bool(enabled):
        raise ValueError(
            "USE_PROGRESS_CONDITION cannot be enabled: progress is already at index 3 "
            "of CONDITION_COLUMN_NAMES_FULL and handled inside _conditions_for_rows."
        )
    global USE_PROGRESS_CONDITION
    USE_PROGRESS_CONDITION = False
    update_condition_dim()
    refresh_checkpoint_paths()


update_condition_dim()
refresh_checkpoint_paths()


class BezierStepLatentDataset(Dataset):
    def __init__(self, z_curr, z_next, x_curr, x_next, c_input, alpha_curr, alpha_next):
        self.z_curr = np.asarray(z_curr, dtype=np.float32)
        self.z_next = np.asarray(z_next, dtype=np.float32)
        self.x_curr = np.asarray(x_curr, dtype=np.float32)
        self.x_next = np.asarray(x_next, dtype=np.float32)
        self.c_input = np.asarray(c_input, dtype=np.float32)
        self.alpha_curr = np.asarray(alpha_curr, dtype=np.float32).reshape(-1, 1)
        self.alpha_next = np.asarray(alpha_next, dtype=np.float32).reshape(-1, 1)

    def __len__(self):
        return int(self.z_curr.shape[0])

    def __getitem__(self, idx):
        return (
            torch.from_numpy(self.z_curr[idx].copy()),
            torch.from_numpy(self.z_next[idx].copy()),
            torch.from_numpy(self.x_curr[idx].copy()),
            torch.from_numpy(self.x_next[idx].copy()),
            torch.from_numpy(self.c_input[idx].copy()),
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


def _format_metric_float(value):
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
    if CONDITION_NORM_MEAN is None or CONDITION_NORM_STD is None:
        raise RuntimeError("Condition normalization stats are not set.")
    c_arr = np.asarray(c_np, dtype=np.float32)
    c_sel = c_arr[:, np.asarray(ACTIVE_CONDITION_INDICES, dtype=np.int64)]
    mean = np.asarray(CONDITION_NORM_MEAN, dtype=np.float32).reshape(1, -1)
    std = np.asarray(CONDITION_NORM_STD, dtype=np.float32).reshape(1, -1)
    return ((c_sel - mean) / std).astype(np.float32)


def compute_condition_normalization(c_curr_np, c_next_np):
    curr_sel = np.asarray(c_curr_np, dtype=np.float32)[:, np.asarray(ACTIVE_CONDITION_INDICES, dtype=np.int64)]
    next_sel = np.asarray(c_next_np, dtype=np.float32)[:, np.asarray(ACTIVE_CONDITION_INDICES, dtype=np.int64)]
    all_c = np.concatenate([curr_sel, next_sel], axis=0).astype(np.float32)
    mean = all_c.mean(axis=0).astype(np.float32)
    std = np.maximum(all_c.std(axis=0).astype(np.float32), 1e-6)
    return mean, std


def set_condition_norm_stats(mean, std) -> None:
    global CONDITION_NORM_MEAN, CONDITION_NORM_STD
    CONDITION_NORM_MEAN = np.asarray(mean, dtype=np.float32).copy()
    CONDITION_NORM_STD = np.maximum(np.asarray(std, dtype=np.float32), 1e-6).copy()


def normalize_progress(slice_np, max_slice: int) -> np.ndarray:
    denom = max(float(max_slice), 1.0)
    return np.clip(np.asarray(slice_np, dtype=np.float32).reshape(-1, 1) / denom, 0.0, 1.0).astype(np.float32)


def build_condition_inputs(c_curr_np: np.ndarray, c_next_np: np.ndarray, slice_curr_np, slice_next_np, max_slice: int) -> np.ndarray:
    c_curr_norm = normalize_conditions(c_curr_np)
    c_next_norm = normalize_conditions(c_next_np)
    parts = [c_curr_norm]
    if USE_PROGRESS_CONDITION:
        progress_curr = normalize_progress(slice_curr_np, max_slice)
        parts.append(progress_curr)
    parts.append(c_next_norm)
    if USE_PROGRESS_CONDITION:
        progress_next = normalize_progress(slice_next_np, max_slice)
        parts.append(progress_next)
    return np.concatenate(parts, axis=1).astype(np.float32)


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


def apply_eval_delta_scaling(delta_norm: torch.Tensor, c: torch.Tensor | None = None) -> torch.Tensor:
    if (not EVAL_DELTA_SCALING_ENABLE) or delta_norm.numel() == 0:
        return delta_norm
    if EVAL_DELTA_SCALING_MODE != "pred_norm_bucket":
        return delta_norm

    flat = delta_norm.flatten(1)
    pred_l2 = torch.linalg.vector_norm(flat, dim=1)
    mean_l2 = torch.clamp(pred_l2.mean(), min=1e-6)
    relative_norm = pred_l2 / mean_l2

    factors = torch.full_like(pred_l2, float(EVAL_DELTA_SCALING_MEDIUM_FACTOR))
    factors = torch.where(
        relative_norm <= float(EVAL_DELTA_SCALING_SMALL_REL_THRESHOLD),
        factors.new_full(factors.shape, float(EVAL_DELTA_SCALING_SMALL_FACTOR)),
        factors,
    )
    factors = torch.where(
        relative_norm >= float(EVAL_DELTA_SCALING_LARGE_REL_THRESHOLD),
        factors.new_full(factors.shape, float(EVAL_DELTA_SCALING_LARGE_FACTOR)),
        factors,
    )
    view_shape = (delta_norm.shape[0],) + (1,) * (delta_norm.ndim - 1)
    return delta_norm * factors.view(view_shape)


def resolve_loader_batch_size(config_value, fallback: int, n_items: int) -> int:
    if isinstance(config_value, str):
        if config_value == "full":
            return max(1, int(n_items))
        return max(1, int(fallback))
    try:
        return max(1, min(int(config_value), int(n_items)))
    except Exception:
        return max(1, int(fallback))


def reconstruct_clean_delta(delta_noisy, noise_pred, t, schedule_x):
    alpha_bar_t = get_index_from_list(schedule_x.alphas_cumprod, t, delta_noisy.shape)
    return (delta_noisy - torch.sqrt(1.0 - alpha_bar_t) * noise_pred) / torch.sqrt(alpha_bar_t)


def base_loss(pred, target):
    if DDM_LOSS_TYPE == "huber":
        return F.huber_loss(pred, target, delta=DDM_HUBER_DELTA)
    return F.mse_loss(pred, target)


def normalize_xy(x_np: np.ndarray) -> np.ndarray:
    x = np.asarray(x_np, dtype=np.float32).copy()
    x[:, 0, :] = (x[:, 0, :] - AE_X_SCALER[0]) * AE_X_SCALER[1]
    x[:, 1, :] = (x[:, 1, :] - AE_Y_SCALER[0]) * AE_Y_SCALER[1]
    return x


def build_ae(device: str):
    ae = BAE(
        n_control_points=AE_N_CONTROL_POINTS,
        n_data_points=AE_N_DATA_POINTS,
        cp_layers=AE_CP_LAYERS,
        w_layers=AE_W_LAYERS,
        batch_size=1,
        auto_batch=False,
        w_multiplier=AE_W_MULTIPLIER,
        free_w_multiplier=AE_FREE_W_MULTIPLIER,
        w_min=AE_W_MIN,
        unrestricted=AE_UNRESTRICTED,
        tip_structure=AE_TIP_STRATEGY,
        decoder_mode=AE_DECODER_MODE,
        activation=torch.nn.GELU(),
        activation_cp=torch.nn.GELU(),
        activation_w=torch.nn.GELU(),
        learn_weights=True,
        n_channels=2,
        no_activ=False,
        x_scaler=AE_X_SCALER,
        y_scaler=AE_Y_SCALER,
    ).to(device)
    ensure_dir(AE_CHECKPOINT_DIR)
    if LOADING_AE and not AE_STATE_PATH.exists() and MODEL_A_AE_STATE_PATH.exists():
        print(f"Copying shared Bezier AE checkpoint from {SHARED_AE_SOURCE_ALIAS}: {MODEL_A_AE_STATE_PATH}")
        shutil.copy2(MODEL_A_AE_STATE_PATH, AE_STATE_PATH)
        if MODEL_A_AE_STATS_PATH.exists():
            shutil.copy2(MODEL_A_AE_STATS_PATH, AE_STATS_PATH)
    if LOADING_AE and not AE_STATE_PATH.exists():
        raise FileNotFoundError(
            f"Bezier AE checkpoint missing: {AE_STATE_PATH}. "
            f"Expected local {MODEL_ALIAS} checkpoint or source {MODEL_A_AE_STATE_PATH}."
        )
    if LOADING_AE:
        print(f"Loading {MODEL_ALIAS} Bezier AE checkpoint: {AE_STATE_PATH}")
        ae.load_state_dict(torch.load(AE_STATE_PATH, map_location=device))
    ae.eval()
    return ae


def train_ae(bae_model, train_np: np.ndarray, val_np: np.ndarray, device: str) -> None:
    bezier_train = torch.tensor(normalize_xy(train_np), dtype=torch.float32)
    bezier_val = torch.tensor(normalize_xy(val_np), dtype=torch.float32)
    bae_model.train_bae(
        bezier_train,
        bezier_val,
        device,
        bae_stats=None,
        save_autoencoder=True,
        n_epochs=AE_EPOCHS,
        batch_size=AE_BATCH_SIZE,
        lr_init=AE_LR_INIT,
        reg_fac=AE_REG_FAC,
        use_scheduler=AE_USE_SCHEDULER,
        T_max=AE_SCHED_T_MAX,
        model_save_interval=AE_MODEL_SAVE_INTERVAL,
        stat_interval=AE_STAT_INTERVAL,
        animate_bezier=False,
        bezier_save_name="model_b_onestep_bezier_autoencoder",
        bae_stats_save_name="model_b_onestep_bezier_autoencoder_stats",
        use_fourier_features=False,
        loss_config=AE_LOSS_CONFIG,
    )
    bae_model.eval()


def train_or_load_ae(bae_model, train_np: np.ndarray, val_np: np.ndarray, device: str):
    ensure_dir(AE_CHECKPOINT_DIR)
    if LOADING_AE and AE_STATE_PATH.exists():
        ae_stats = torch.load(AE_STATS_PATH, map_location="cpu", weights_only=False) if AE_STATS_PATH.exists() else {}
        for param in bae_model.parameters():
            param.requires_grad_(False)
        return bae_model, ae_stats, True

    print("Training Bezier Model B One-Step AE from scratch.")
    train_ae(
        bae_model,
        np.asarray(train_np, dtype=np.float32),
        np.asarray(val_np, dtype=np.float32),
        device=device,
    )
    torch.save(bae_model.state_dict(), AE_STATE_PATH)
    internal_stats_path = Path("model_data") / "model_checkpoints" / "model_b_onestep_bezier_autoencoder_stats"
    ae_stats = torch.load(internal_stats_path, map_location="cpu", weights_only=False) if internal_stats_path.exists() else {}
    torch.save(ae_stats, AE_STATS_PATH)
    for param in bae_model.parameters():
        param.requires_grad_(False)
    return bae_model, ae_stats, False


def encode_airfoils(bae_model, x_np: np.ndarray, device: str, batch_size: int = 512) -> np.ndarray:
    bae_model.eval()
    encoded = []
    with torch.no_grad():
        try:
            bae_model.change_auto_batch(True)
        except Exception:
            pass
        for start in range(0, len(x_np), batch_size):
            end = min(start + batch_size, len(x_np))
            x_batch = torch.from_numpy(normalize_xy(x_np[start:end])).to(device)
            z_batch = bae_model.encode(x_batch, z_ae_mode=True, normalize_output=False)
            encoded.append(z_batch.detach().cpu().numpy().astype(np.float32))
        try:
            bae_model.change_auto_batch(False)
        except Exception:
            pass
    return np.concatenate(encoded, axis=0) if encoded else np.empty((0,), dtype=np.float32)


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


def normalize_xy_tensor(xy: torch.Tensor) -> torch.Tensor:
    xy_norm = xy.clone()
    xy_norm[:, 0, :] = (xy_norm[:, 0, :] - float(AE_X_SCALER[0])) * float(AE_X_SCALER[1])
    xy_norm[:, 1, :] = (xy_norm[:, 1, :] - float(AE_Y_SCALER[0])) * float(AE_Y_SCALER[1])
    return xy_norm


def one_step_xy_losses(
    bae_model,
    z_pred_next: torch.Tensor,
    x_curr_true: torch.Tensor,
    x_target_next_true: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    if ONE_STEP_XY_RECON_LOSS_WEIGHT <= 0.0 and ONE_STEP_DO_NO_HARM_LOSS_WEIGHT <= 0.0:
        zero = z_pred_next.new_tensor(0.0)
        return zero, zero
    if z_pred_next.shape[0] > ONE_STEP_XY_RECON_MAX_BATCH:
        idx = torch.randperm(z_pred_next.shape[0], device=z_pred_next.device)[:ONE_STEP_XY_RECON_MAX_BATCH]
        z_pred_next = z_pred_next.index_select(0, idx)
        x_curr_true = x_curr_true.index_select(0, idx)
        x_target_next_true = x_target_next_true.index_select(0, idx)

    old_auto_batch = getattr(bae_model, "auto_batch", False)
    if hasattr(bae_model, "change_auto_batch"):
        bae_model.change_auto_batch(True)
    try:
        pred_xy, _, _ = bae_model.decode_z(z_pred_next, z_ae_mode=True, denormalize_output=True, normalized_data=False)
    finally:
        if hasattr(bae_model, "change_auto_batch"):
            bae_model.change_auto_batch(old_auto_batch)

    pred_xy_norm = normalize_xy_tensor(pred_xy)
    target_xy_norm = normalize_xy_tensor(x_target_next_true)
    curr_xy_norm = normalize_xy_tensor(x_curr_true)
    pred_mse_per = torch.mean((pred_xy_norm - target_xy_norm) ** 2, dim=(1, 2))
    baseline_mse_per = torch.mean((curr_xy_norm - target_xy_norm) ** 2, dim=(1, 2))
    xy_recon_loss = torch.mean(pred_mse_per)
    do_no_harm_loss = torch.mean(F.relu(pred_mse_per - baseline_mse_per))
    return xy_recon_loss, do_no_harm_loss


def delta_magnitude_guard_loss(delta_pred: torch.Tensor, delta_true: torch.Tensor) -> torch.Tensor:
    if DELTA_MAGNITUDE_GUARD_LOSS_WEIGHT <= 0.0:
        return delta_pred.new_tensor(0.0)
    pred_l2 = torch.linalg.vector_norm(delta_pred.flatten(1), dim=1)
    true_l2 = torch.linalg.vector_norm(delta_true.flatten(1), dim=1)
    allowed_l2 = float(DELTA_MAGNITUDE_MAX_RATIO) * true_l2 + 0.05
    excess = F.relu(pred_l2 - allowed_l2)
    return torch.mean((excess / torch.clamp(true_l2 + 0.05, min=0.05)) ** 2)


def delta_direction_norm_losses(delta_pred: torch.Tensor, delta_true: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    pred_flat = delta_pred.flatten(1)
    true_flat = delta_true.flatten(1)
    pred_norm = torch.linalg.vector_norm(pred_flat, dim=1)
    true_norm = torch.linalg.vector_norm(true_flat, dim=1)
    pred_dir = pred_flat / torch.clamp(pred_norm.unsqueeze(1), min=1e-6)
    true_dir = true_flat / torch.clamp(true_norm.unsqueeze(1), min=1e-6)
    cosine = torch.sum(pred_dir * true_dir, dim=1).clamp(-1.0, 1.0)
    direction_loss = torch.mean(1.0 - cosine)
    norm_loss = F.huber_loss(torch.log1p(pred_norm), torch.log1p(true_norm), delta=0.25)
    return direction_loss, norm_loss


def weighted_delta_recon_loss(delta_pred: torch.Tensor, delta_true: torch.Tensor) -> torch.Tensor:
    per_sample_mse = torch.mean((delta_pred - delta_true) ** 2, dim=tuple(range(1, delta_true.ndim)))
    if not LARGE_STEP_WEIGHT_ENABLE or LARGE_STEP_WEIGHT_STRENGTH <= 0.0:
        return torch.mean(per_sample_mse)
    true_norm = torch.linalg.vector_norm(delta_true.flatten(1), dim=1)
    norm_scale = torch.clamp(torch.mean(true_norm.detach()), min=1e-6)
    relative_norm = torch.clamp(true_norm / norm_scale, min=0.0)
    weights = 1.0 + float(LARGE_STEP_WEIGHT_STRENGTH) * torch.pow(relative_norm, float(LARGE_STEP_WEIGHT_POWER))
    weights = weights / torch.clamp(torch.mean(weights.detach()), min=1e-6)
    return torch.mean(per_sample_mse * weights)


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
        "x_curr": np.asarray(trajectory["pair_curr_airfoils_np"][keep], dtype=np.float32),
        "x_next": np.asarray(trajectory["pair_next_airfoils_np"][keep], dtype=np.float32),
        "c_curr": trajectory["pair_conditions_np"][keep],
        "c_next": trajectory["pair_next_conditions_np"][keep],
        "slice_curr": np.asarray(trajectory["pair_slice_curr_np"][keep], dtype=np.int64),
        "slice_next": np.asarray(trajectory["pair_slice_next_np"][keep], dtype=np.int64),
        "alpha_curr": trajectory["pair_alpha_np"][keep],
        "alpha_next": trajectory["pair_next_alpha_np"][keep],
        "kept_pairs": int(keep.sum()),
        "dropped_pairs": int((~keep).sum()),
    }


def make_loader(split, shuffle: bool, batch_size: int, max_slice: int):
    dataset = BezierStepLatentDataset(
        split["z_curr"],
        split["z_next"],
        split["x_curr"],
        split["x_next"],
        build_condition_inputs(split["c_curr"], split["c_next"], split["slice_curr"], split["slice_next"], max_slice),
        split["alpha_curr"],
        split["alpha_next"],
    )
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle, drop_last=False)


def _val_sampling_diagnostic(bae_model, unet, sampler, val_loader, delta_mean, delta_scale, device, max_samples: int = 64, every_epoch: bool = True):
    """Run the actual diffusion sampling chain on a small val batch — mirrors inference, not one-step recon.

    Returns a dict of diagnostics. Returns NaNs (skipping work) when every_epoch=False.
    """
    nan_result = {
        "smpl_cos": float("nan"),
        "smpl_mag": float("nan"),
        "smpl_closer": float("nan"),
        "smpl_z_ratio": float("nan"),
        "smpl_xy_rmse": float("nan"),
        "smpl_decoded_thick": float("nan"),
        "smpl_decoded_camber": float("nan"),
        "smpl_true_thick": float("nan"),
        "smpl_true_camber": float("nan"),
    }
    if not every_epoch:
        return nan_result

    unet.eval()
    bae_model.eval()
    cos_chunks, mag_chunks, closer_chunks = [], [], []
    z_pred_norms, z_true_norms = [], []
    xy_rmse_per = []
    gen_thick, gen_camber, true_thick, true_camber = [], [], [], []
    n_done = 0

    with torch.no_grad():
        for z_curr, z_next, x_curr_true, x_next_true, c_input, alpha_curr, alpha_next in val_loader:
            if n_done >= max_samples:
                break
            z_curr = z_curr.to(device).float()
            z_next = z_next.to(device).float()
            c = c_input.to(device).float()
            bs = z_curr.shape[0]
            take = min(bs, max_samples - n_done)
            if take < bs:
                z_curr = z_curr[:take]
                z_next = z_next[:take]
                c = c[:take]
                x_next_true = x_next_true[:take]
                bs = take

            noise_delta = sampler.noise_std_x * torch.randn(z_curr.shape, device=device)
            alpha_noise = sampler.noise_std_alpha * torch.randn((bs, 1), device=device)
            delta_norm, _ = sampler.sample_airfoil(unet, noise_delta, alpha_noise, c, z_curr, T=sampler.T)
            delta_norm_clamped = torch.clamp(delta_norm, 0.0, 1.0)
            delta_raw = denormalize_delta(delta_norm_clamped, delta_mean, delta_scale)
            z_pred_next = z_curr + delta_raw

            true_delta_raw = z_next - z_curr
            pred_flat = delta_raw.flatten(1)
            true_flat = true_delta_raw.flatten(1)
            p_n = torch.linalg.vector_norm(pred_flat, dim=1)
            t_n = torch.linalg.vector_norm(true_flat, dim=1)
            cos_chunks.append((torch.sum(pred_flat * true_flat, dim=1) / torch.clamp(p_n * t_n, min=1e-6)).cpu())
            mag_chunks.append((p_n / torch.clamp(t_n, min=1e-6)).cpu())
            d_pred = torch.sum((z_pred_next - z_next) ** 2, dim=tuple(range(1, z_next.ndim)))
            d_curr = torch.sum((z_curr - z_next) ** 2, dim=tuple(range(1, z_next.ndim)))
            closer_chunks.append((d_pred < d_curr).float().cpu())
            z_pred_norms.append(torch.linalg.vector_norm(z_pred_next.flatten(1), dim=1).cpu())
            z_true_norms.append(torch.linalg.vector_norm(z_next.flatten(1), dim=1).cpu())

            try:
                xy_pred_t, _, _ = bae_model.decode_z(z_pred_next, z_ae_mode=True, denormalize_output=True, normalized_data=False)
                xy_pred_np = xy_pred_t.detach().cpu().numpy()
            except Exception as exc:
                print(f"  [diag] decode failed: {exc}")
                xy_pred_np = None
            x_next_np = x_next_true.detach().cpu().numpy() if torch.is_tensor(x_next_true) else np.asarray(x_next_true)
            if xy_pred_np is not None:
                for i in range(bs):
                    try:
                        xy_g_r = renorm_airfoil(xy_pred_np[i])
                        if xy_g_r is not None:
                            s_g = airfoil_statistics(xy_g_r)
                            if s_g is not None:
                                gen_thick.append(float(s_g.get("max_thickness", float("nan"))))
                                gen_camber.append(float(s_g.get("max_camber_abs", float("nan"))))
                    except Exception:
                        pass
                    try:
                        xy_t_r = renorm_airfoil(x_next_np[i])
                        if xy_t_r is not None:
                            s_t = airfoil_statistics(xy_t_r)
                            if s_t is not None:
                                true_thick.append(float(s_t.get("max_thickness", float("nan"))))
                                true_camber.append(float(s_t.get("max_camber_abs", float("nan"))))
                    except Exception:
                        pass
                    xy_rmse_per.append(float(np.sqrt(np.mean((xy_pred_np[i] - x_next_np[i]) ** 2))))
            n_done += bs

    if n_done == 0:
        return nan_result

    return {
        "smpl_cos": float(torch.cat(cos_chunks).mean().item()),
        "smpl_mag": float(torch.cat(mag_chunks).mean().item()),
        "smpl_closer": float(torch.cat(closer_chunks).mean().item()),
        "smpl_z_ratio": float((torch.cat(z_pred_norms) / torch.clamp(torch.cat(z_true_norms), min=1e-6)).mean().item()),
        "smpl_xy_rmse": float(np.mean(xy_rmse_per)) if xy_rmse_per else float("nan"),
        "smpl_decoded_thick": float(np.mean(gen_thick)) if gen_thick else float("nan"),
        "smpl_decoded_camber": float(np.mean(gen_camber)) if gen_camber else float("nan"),
        "smpl_true_thick": float(np.mean(true_thick)) if true_thick else float("nan"),
        "smpl_true_camber": float(np.mean(true_camber)) if true_camber else float("nan"),
    }


def train_or_load_ddm(bae_model, unet, sampler, train_loader, val_loader, norm_stats, device: str, csv_dir: Path):
    ensure_dir(DDM_CHECKPOINT_DIR)
    if LOADING_DDM and DDM_STATE_PATH.exists() and DDM_STATS_PATH.exists():
        print(f"Loading Bezier Model B One-Step DDM checkpoint: {DDM_STATE_PATH}")
        unet.load_state_dict(torch.load(DDM_STATE_PATH, map_location=device))
        stats = torch.load(DDM_STATS_PATH, map_location=device)
        return unet, stats.get("history", {"train_total": [], "val_total": []}), True

    print("Training Bezier Model B One-Step DDM from scratch.")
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
        "train_delta_direction": [],
        "train_delta_norm": [],
        "train_xy_recon": [],
        "train_do_no_harm": [],
        "train_delta_magnitude_guard": [],
        "train_mag_ratio": [],
        "train_closer_frac": [],
        "train_clamp_frac": [],
        "val_total": [],
        "val_noise": [],
        "val_alpha": [],
        "val_delta_recon": [],
        "val_delta_direction": [],
        "val_delta_norm": [],
        "val_xy_recon": [],
        "val_do_no_harm": [],
        "val_delta_magnitude_guard": [],
        "val_mag_ratio": [],
        "val_closer_frac": [],
        "val_clamp_frac": [],
        "smpl_cos": [],
        "smpl_mag": [],
        "smpl_closer": [],
        "smpl_z_ratio": [],
        "smpl_xy_rmse": [],
        "smpl_decoded_thick": [],
        "smpl_decoded_camber": [],
    }

    def run_epoch(loader, training: bool):
        unet.train(training)
        bae_model.eval()
        totals = np.zeros(12, dtype=np.float64)
        n_items = 0
        context = torch.enable_grad() if training else torch.no_grad()
        with context:
            for z_curr, z_next, x_curr_true, x_next_true, c_input, alpha_curr, alpha_next in loader:
                z_curr = z_curr.to(device).float()
                z_next = z_next.to(device).float()
                x_curr_true = x_curr_true.to(device).float()
                x_next_true = x_next_true.to(device).float()
                c = c_input.to(device).float()
                alpha_next = alpha_next.to(device).float()
                alpha_next_norm = torch.clamp(0.5 * (((alpha_next - alpha_mean) / alpha_scale) + 1.0), 0.0, 1.0)
                delta = normalize_delta(z_next - z_curr, delta_mean, delta_scale)

                bs = z_curr.shape[0]
                t = torch.randint(0, sampler.T, (bs,), device=device).long()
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

                loss_noise = base_loss(noise_pred, delta_noise)
                loss_alpha = base_loss(alpha_noise_pred, alpha_noise.view(bs, 1))
                delta_pred = reconstruct_clean_delta(delta_noisy, noise_pred, t, sampler.schedule_x)
                loss_delta_recon = weighted_delta_recon_loss(delta_pred, delta)
                loss_delta_direction, loss_delta_norm = delta_direction_norm_losses(delta_pred, delta)
                loss_delta_magnitude_guard = delta_magnitude_guard_loss(delta_pred, delta)
                z_pred_next = z_curr + denormalize_delta(torch.clamp(delta_pred, 0.0, 1.0), delta_mean, delta_scale)
                loss_xy_recon, loss_do_no_harm = one_step_xy_losses(
                    bae_model,
                    z_pred_next,
                    x_curr_true,
                    x_next_true,
                )
                total = (
                    loss_noise
                    + ALPHA_NEXT_LOSS_WEIGHT * loss_alpha
                    + DELTA_Z_RECON_LOSS_WEIGHT * loss_delta_recon
                    + DELTA_DIRECTION_LOSS_WEIGHT * loss_delta_direction
                    + DELTA_NORM_LOSS_WEIGHT * loss_delta_norm
                    + ONE_STEP_XY_RECON_LOSS_WEIGHT * loss_xy_recon
                    + ONE_STEP_DO_NO_HARM_LOSS_WEIGHT * loss_do_no_harm
                    + DELTA_MAGNITUDE_GUARD_LOSS_WEIGHT * loss_delta_magnitude_guard
                )

                if training:
                    opt.zero_grad()
                    total.backward()
                    torch.nn.utils.clip_grad_norm_(unet.parameters(), DDM_GRAD_CLIP)
                    opt.step()

                with torch.no_grad():
                    _dp_raw = delta_pred.detach()
                    _dp = _dp_raw.flatten(1)
                    _dt = delta.detach().flatten(1)
                    _pred_l2 = torch.linalg.vector_norm(_dp, dim=1)
                    _true_l2 = torch.linalg.vector_norm(_dt, dim=1)
                    mag_ratio_val = (_pred_l2 / torch.clamp(_true_l2, min=1e-6)).mean().item()
                    clamp_frac_val = ((_dp_raw < 0.0) | (_dp_raw > 1.0)).float().mean().item()
                    _z_pred = z_curr.detach() + denormalize_delta(_dp_raw, delta_mean, delta_scale)
                    _d_pred = torch.sum((_z_pred - z_next.detach()) ** 2, dim=tuple(range(1, z_next.ndim)))
                    _d_curr = torch.sum((z_curr.detach() - z_next.detach()) ** 2, dim=tuple(range(1, z_next.ndim)))
                    closer_frac_val = (_d_pred < _d_curr).float().mean().item()

                totals += np.asarray(
                    [
                        total.item(),
                        loss_noise.item(),
                        loss_alpha.item(),
                        loss_delta_recon.item(),
                        loss_delta_direction.item(),
                        loss_delta_norm.item(),
                        loss_xy_recon.item(),
                        loss_do_no_harm.item(),
                        loss_delta_magnitude_guard.item(),
                        mag_ratio_val,
                        closer_frac_val,
                        clamp_frac_val,
                    ],
                    dtype=np.float64,
                ) * bs
                n_items += bs

        return totals / max(1, n_items)

    for epoch in range(1, DDM_TRAIN_EPOCHS + 1):
        train_vals = run_epoch(train_loader, training=True)
        val_vals = run_epoch(val_loader, training=False)
        history["epoch"].append(epoch)
        for key, value in zip(
            (
                "train_total",
                "train_noise",
                "train_alpha",
                "train_delta_recon",
                "train_delta_direction",
                "train_delta_norm",
                "train_xy_recon",
                "train_do_no_harm",
                "train_delta_magnitude_guard",
                "train_mag_ratio",
                "train_closer_frac",
                "train_clamp_frac",
            ),
            train_vals,
        ):
            history[key].append(float(value))
        for key, value in zip(
            (
                "val_total",
                "val_noise",
                "val_alpha",
                "val_delta_recon",
                "val_delta_direction",
                "val_delta_norm",
                "val_xy_recon",
                "val_do_no_harm",
                "val_delta_magnitude_guard",
                "val_mag_ratio",
                "val_closer_frac",
                "val_clamp_frac",
            ),
            val_vals,
        ):
            history[key].append(float(value))

        smpl = _val_sampling_diagnostic(
            bae_model, unet, sampler, val_loader, delta_mean, delta_scale, device,
            max_samples=DDM_DIAG_SAMPLE_BATCH,
            every_epoch=epoch % DDM_DIAG_SAMPLE_EVERY == 0 or epoch == 1 or epoch == DDM_TRAIN_EPOCHS,
        )
        for key in ("smpl_cos", "smpl_mag", "smpl_closer", "smpl_z_ratio", "smpl_xy_rmse", "smpl_decoded_thick", "smpl_decoded_camber"):
            history[key].append(float(smpl.get(key, float("nan"))))
        print(
            f"DDM[{epoch}] train={train_vals[0]:.2e}, val={val_vals[0]:.2e}, "
            f"noise={val_vals[1]:.2e}, alpha={val_vals[2]:.2e}, "
            f"delta={val_vals[3]:.2e}, dir={val_vals[4]:.2e}(cos={1.0-val_vals[4]:.3f}), "
            f"norm={val_vals[5]:.2e}, xy={val_vals[6]:.2e}, harm={val_vals[7]:.2e}, "
            f"mag={val_vals[9]:.2f}, closer={val_vals[10]:.3f}, clamp={val_vals[11]:.3f}"
        )
        if not np.isnan(smpl.get("smpl_cos", float("nan"))):
            print(
                f"  SAMPLE[{epoch}] "
                f"cos={smpl['smpl_cos']:.3f}, mag={smpl['smpl_mag']:.2f}, "
                f"closer={smpl['smpl_closer']:.3f}, z_ratio={smpl['smpl_z_ratio']:.2f}, "
                f"xy_rmse={smpl['smpl_xy_rmse']:.3f}, "
                f"gen_thick={smpl['smpl_decoded_thick']:.3f}(true={smpl.get('smpl_true_thick', float('nan')):.3f}), "
                f"gen_camber={smpl['smpl_decoded_camber']:.3f}(true={smpl.get('smpl_true_camber', float('nan')):.3f})"
            )

    pd.DataFrame(history).to_csv(csv_dir / "training_history_bezier_model_b_onestep.csv", index=False)
    torch.save(unet.state_dict(), DDM_STATE_PATH)
    torch.save({"history": history}, DDM_STATS_PATH)
    return unet, history, False


def rollout_cases(bae_model, unet, sampler, trajectory, norm_stats, device: str, seed: int = 42):
    rng = torch.Generator(device=device)
    rng.manual_seed(int(seed))
    z_curr = encode_airfoils(bae_model, trajectory["case_init_airfoils_np"], device=device)
    condition_paths = [
        np.asarray(c_path, dtype=np.float32)
        for c_path in trajectory["case_rollout_conditions_list"]
    ]
    slice_paths = [
        np.asarray(s_path, dtype=np.int64)
        for s_path in trajectory["case_rollout_slices_list"]
    ]
    max_slice = int(norm_stats.get("max_slice", 1))

    delta_mean = torch.from_numpy(norm_stats["delta_mean"]).to(device)
    delta_scale = torch.from_numpy(norm_stats["delta_scale"]).to(device)
    alpha_mean = norm_stats["alpha_mean"]
    alpha_scale = norm_stats["alpha_scale"]

    z = torch.from_numpy(z_curr).to(device).float()
    alpha_pred_all = torch.zeros((len(z_curr), 1), device=device)
    n_steps_per_case = np.asarray(
        [min(MAX_INFERENCE_STEPS, max(1, len(c_path) - 1)) for c_path in condition_paths],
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
                    build_condition_inputs(
                        condition_paths[int(i)][step_idx : step_idx + 1],
                        condition_paths[int(i)][step_idx + 1 : step_idx + 2],
                        slice_paths[int(i)][step_idx : step_idx + 1],
                        slice_paths[int(i)][step_idx + 1 : step_idx + 2],
                        max_slice=max_slice,
                    )
                    for i in active_idx
                ],
                axis=0,
            )
            active_tensor_idx = torch.as_tensor(active_idx, dtype=torch.long, device=device)
            z_active = z.index_select(0, active_tensor_idx)
            c = torch.from_numpy(c_batch).to(device).float()
            noise_delta = sampler.noise_std_x * torch.randn(z_active.shape, generator=rng, device=device)
            alpha_noise = sampler.noise_std_alpha * torch.randn((len(active_idx), 1), generator=rng, device=device)
            delta_norm, alpha_pred = sampler.sample_airfoil(unet, noise_delta, alpha_noise, c, z_active, T=sampler.T)
            delta_norm = apply_eval_delta_scaling(delta_norm, c)
            delta_raw = denormalize_delta(torch.clamp(delta_norm, 0.0, 1.0), delta_mean, delta_scale)
            z[active_tensor_idx] = z_active + delta_raw
            alpha_pred_all[active_tensor_idx] = alpha_pred

    gen_latents = z.detach().cpu().numpy().astype(np.float32)
    gen_alpha = denormalize_alpha(alpha_pred_all.detach().cpu().numpy().astype(np.float32), alpha_mean, alpha_scale)
    gen_xy = decode_latents(bae_model, gen_latents, device=device)
    return gen_xy, gen_latents, gen_alpha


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
    gen_xy, gen_latents, gen_alpha = rollout_cases(bae_model, unet, sampler, trajectory, norm_stats, device=device, seed=SEED)
    target_xy = np.asarray(trajectory["case_final_airfoils_np"], dtype=np.float32)
    init_xy = np.asarray(trajectory["case_init_airfoils_np"], dtype=np.float32)
    target_latents = encode_airfoils(bae_model, target_xy, device=device)

    gen_xy_r, valid_idx = renorm_airfoil_batch(gen_xy)
    target_xy_r, target_valid_idx = renorm_airfoil_batch(target_xy)
    common_idx = np.intersect1d(valid_idx, target_valid_idx)
    if len(common_idx) == 0:
        raise RuntimeError("No valid renormalized generated/target airfoils available for evaluation.")
    gen_xy_r = np.asarray([renorm_airfoil(gen_xy[int(i)]) for i in common_idx], dtype=np.float32)
    target_xy_r = np.asarray([renorm_airfoil(target_xy[int(i)]) for i in common_idx], dtype=np.float32)
    init_xy_r = np.asarray([renorm_airfoil(init_xy[int(i)]) for i in common_idx], dtype=np.float32)
    case_nums_valid = np.asarray(trajectory.get("case_nums_np", np.arange(len(gen_xy), dtype=np.int64)), dtype=np.int64)[common_idx]
    gen_alpha_valid = np.asarray(gen_alpha[common_idx], dtype=np.float32)
    alpha_true = np.asarray(trajectory["case_final_alpha_np"], dtype=np.float32).reshape(-1, 1)[common_idx]
    target_latents_valid = np.asarray(target_latents[common_idx], dtype=np.float32)
    gen_latents_valid = np.asarray(gen_latents[common_idx], dtype=np.float32)

    diff = gen_xy_r - target_xy_r
    rollout_xy_mse = float(np.mean(diff**2))
    rollout_xy_mae = float(np.mean(np.abs(diff)))
    rollout_xy_rmse = float(np.sqrt(rollout_xy_mse))
    xy_mse_per = np.mean(diff**2, axis=(1, 2))
    xy_mae_per = np.mean(np.abs(diff), axis=(1, 2))
    geometry_metrics = compute_geometry_error_metrics(gen_xy_r, target_xy_r)
    gen_stats = [airfoil_statistics(xy) for xy in gen_xy_r]
    true_stats = [airfoil_statistics(xy) for xy in target_xy_r]
    shape_dists = [shape_distance(gen_xy_r[i], target_xy_r[i]) for i in range(len(gen_xy_r))]
    shape_mse_vals = [float(d["mse"]) for d in shape_dists if d is not None and np.isfinite(d["mse"])]
    shape_mae_vals = [float(d["mae"]) for d in shape_dists if d is not None and np.isfinite(d["mae"])]
    worst_idx = int(np.argmax(xy_mse_per)) if len(xy_mse_per) else 0

    metrics = {
        "metric_definition": "full iterative rollout generated final vs target final, renorm_airfoil same point order",
        "generated_cases": int(len(gen_xy_r)),
        "dropped_invalid_cases": int(len(gen_xy) - len(gen_xy_r)),
        "rollout_xy_mse": rollout_xy_mse,
        "rollout_xy_mae": rollout_xy_mae,
        "rollout_xy_rmse": rollout_xy_rmse,
        "xy_mse": rollout_xy_mse,
        "xy_mae": rollout_xy_mae,
        "xy_rmse": rollout_xy_rmse,
        "xy_mse_sample_mean": float(np.mean(xy_mse_per)),
        "xy_mse_sample_median": float(np.median(xy_mse_per)),
        "xy_mse_sample_p90": float(np.percentile(xy_mse_per, 90)),
        "xy_mse_sample_p95": float(np.percentile(xy_mse_per, 95)),
        "xy_mse_sample_max": float(np.max(xy_mse_per)),
        "xy_mae_sample_mean": float(np.mean(xy_mae_per)),
        "xy_mae_sample_median": float(np.median(xy_mae_per)),
        "xy_worst_sample_index": int(worst_idx),
        "xy_worst_case_num": int(case_nums_valid[worst_idx]),
        "shape_mse": float(np.mean(shape_mse_vals)) if shape_mse_vals else float("nan"),
        "shape_mae": float(np.mean(shape_mae_vals)) if shape_mae_vals else float("nan"),
        "latent_mse": float(np.mean((gen_latents_valid - target_latents_valid) ** 2)),
        "aoa_mae": float(np.mean(np.abs(gen_alpha_valid - alpha_true))),
        "aoa_rmse": float(np.sqrt(np.mean((gen_alpha_valid - alpha_true) ** 2))),
        "aoa_bias": float(np.mean(gen_alpha_valid - alpha_true)),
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
    }
    plot_true_vs_generated(init_xy_r, target_xy_r, gen_xy_r, alpha_true, gen_alpha_valid, plot_dir)
    return metrics


def evaluate_pair_indices(bae_model, unet, sampler, trajectory, norm_stats, device: str, pair_indices):
    pair_indices = np.asarray(pair_indices, dtype=np.int64)
    if len(pair_indices) == 0:
        return [], {}

    delta_mean = torch.from_numpy(norm_stats["delta_mean"]).to(device)
    delta_scale = torch.from_numpy(norm_stats["delta_scale"]).to(device)
    alpha_mean = norm_stats["alpha_mean"]
    alpha_scale = norm_stats["alpha_scale"]

    curr_xy_np = np.asarray(trajectory["pair_curr_airfoils_np"][pair_indices], dtype=np.float32)
    next_xy_np = np.asarray(trajectory["pair_next_airfoils_np"][pair_indices], dtype=np.float32)
    z_curr_np = encode_airfoils(bae_model, curr_xy_np, device=device)
    z_next_np = encode_airfoils(bae_model, next_xy_np, device=device)
    max_slice = int(np.max(trajectory.get("pair_slice_next_np", trajectory.get("pair_slice_curr_np", np.asarray([1], dtype=np.int64)))))
    c_np = build_condition_inputs(
        trajectory["pair_conditions_np"][pair_indices],
        trajectory["pair_next_conditions_np"][pair_indices],
        trajectory["pair_slice_curr_np"][pair_indices],
        trajectory["pair_slice_next_np"][pair_indices],
        max_slice=max_slice,
    )

    with torch.no_grad():
        z_curr = torch.from_numpy(z_curr_np).to(device).float()
        c = torch.from_numpy(c_np).to(device).float()
        noise_delta = torch.randn_like(z_curr)
        alpha_noise = torch.randn((len(pair_indices), 1), device=device)
        delta_norm, alpha_pred_norm = sampler.sample_airfoil(unet, noise_delta, alpha_noise, c, z_curr, T=sampler.T)
        delta_norm = apply_eval_delta_scaling(delta_norm, c)
        delta_raw = denormalize_delta(torch.clamp(delta_norm, 0.0, 1.0), delta_mean, delta_scale)
        z_gen = z_curr + delta_raw

    gen_latents = z_gen.detach().cpu().numpy().astype(np.float32)
    gen_xy = decode_latents(bae_model, gen_latents, device=device)
    curr_valid, curr_idx = renorm_airfoil_batch(curr_xy_np)
    gen_valid, gen_idx = renorm_airfoil_batch(gen_xy)
    target_valid, target_idx = renorm_airfoil_batch(next_xy_np)
    common_idx = np.intersect1d(np.intersect1d(curr_idx, gen_idx), target_idx)
    if len(common_idx) == 0:
        return [], {}
    curr_xy_r = np.asarray([renorm_airfoil(curr_xy_np[int(i)]) for i in common_idx], dtype=np.float32)
    gen_xy_r = np.asarray([renorm_airfoil(gen_xy[int(i)]) for i in common_idx], dtype=np.float32)
    target_xy_r = np.asarray([renorm_airfoil(next_xy_np[int(i)]) for i in common_idx], dtype=np.float32)
    z_curr_np = np.asarray(z_curr_np[common_idx], dtype=np.float32)
    z_next_np = np.asarray(z_next_np[common_idx], dtype=np.float32)
    gen_latents = np.asarray(gen_latents[common_idx], dtype=np.float32)
    alpha_pred = np.asarray(denormalize_alpha(alpha_pred_norm.detach().cpu().numpy().astype(np.float32), alpha_mean, alpha_scale)[common_idx], dtype=np.float32)
    alpha_true = np.asarray(trajectory["pair_next_alpha_np"][pair_indices], dtype=np.float32).reshape(-1, 1)[common_idx]
    pair_indices = np.asarray(pair_indices[common_idx], dtype=np.int64)

    xy_diff = gen_xy_r - target_xy_r
    xy_baseline_diff = curr_xy_r - target_xy_r
    latent_diff = gen_latents - z_next_np
    geometry_pair_metrics = compute_geometry_error_metrics(gen_xy_r, target_xy_r)
    point_l2_per_point = np.linalg.norm(xy_diff, axis=1)
    point_error_mean_l2_per = np.mean(point_l2_per_point, axis=1)
    point_error_max_l2_per = np.max(point_l2_per_point, axis=1)
    x_ref = target_xy_r[:, 0, :]
    middle_mask = (x_ref >= 0.15) & (x_ref <= 0.85)
    middle_band_point_error_mean_l2_per = np.asarray(
        [
            float(np.mean(point_l2_per_point[i][middle_mask[i]])) if np.any(middle_mask[i]) else float("nan")
            for i in range(len(point_l2_per_point))
        ],
        dtype=np.float32,
    )
    tip_error_l2_per = np.linalg.norm(gen_xy_r[:, :, 0] - target_xy_r[:, :, 0], axis=1)
    tip_upper_1_error_l2_per = (
        np.linalg.norm(gen_xy_r[:, :, 1] - target_xy_r[:, :, 1], axis=1)
        if gen_xy_r.shape[2] > 1
        else np.full(len(gen_xy_r), np.nan, dtype=np.float32)
    )
    tip_lower_1_error_l2_per = (
        np.linalg.norm(gen_xy_r[:, :, -2] - target_xy_r[:, :, -2], axis=1)
        if gen_xy_r.shape[2] > 2
        else np.full(len(gen_xy_r), np.nan, dtype=np.float32)
    )
    true_delta_norm = normalize_delta(
        torch.from_numpy(z_next_np).to(device).float() - torch.from_numpy(z_curr_np).to(device).float(),
        delta_mean,
        delta_scale,
    ).detach().cpu().numpy().astype(np.float32)
    pred_delta_norm = delta_norm.detach().cpu().numpy().astype(np.float32)
    delta_error_norm = pred_delta_norm - true_delta_norm
    true_delta_raw = z_next_np - z_curr_np
    pred_delta_raw = gen_latents - z_curr_np

    xy_mse_per = np.mean(xy_diff**2, axis=(1, 2))
    xy_mae_per = np.mean(np.abs(xy_diff), axis=(1, 2))
    xy_baseline_mse_per = np.mean(xy_baseline_diff**2, axis=(1, 2))
    xy_improvement_per = xy_baseline_mse_per - xy_mse_per
    xy_improvement_ratio_per = xy_improvement_per / np.maximum(xy_baseline_mse_per, 1e-12)
    latent_mse_per = np.mean(latent_diff**2, axis=tuple(range(1, latent_diff.ndim)))
    delta_norm_mse_per = np.mean(delta_error_norm**2, axis=tuple(range(1, delta_error_norm.ndim)))
    true_delta_norm_l2_per = np.sqrt(np.sum(true_delta_norm**2, axis=tuple(range(1, true_delta_norm.ndim))))
    pred_delta_norm_l2_per = np.sqrt(np.sum(pred_delta_norm**2, axis=tuple(range(1, pred_delta_norm.ndim))))
    delta_norm_l2_ratio_per = pred_delta_norm_l2_per / np.maximum(true_delta_norm_l2_per, 1e-12)
    true_delta_raw_l2_per = np.sqrt(np.sum(true_delta_raw**2, axis=tuple(range(1, true_delta_raw.ndim))))
    pred_delta_raw_l2_per = np.sqrt(np.sum(pred_delta_raw**2, axis=tuple(range(1, pred_delta_raw.ndim))))
    delta_raw_l2_ratio_per = pred_delta_raw_l2_per / np.maximum(true_delta_raw_l2_per, 1e-12)
    true_flat = true_delta_norm.reshape(len(pair_indices), -1)
    pred_flat = pred_delta_norm.reshape(len(pair_indices), -1)
    delta_cosine_per = np.sum(true_flat * pred_flat, axis=1) / (
        np.maximum(np.linalg.norm(true_flat, axis=1) * np.linalg.norm(pred_flat, axis=1), 1e-12)
    )
    aoa_err_per = (alpha_pred - alpha_true).reshape(-1)

    pair_slice_curr = np.asarray(trajectory.get("pair_slice_curr_np", np.zeros(len(trajectory["pair_curr_airfoils_np"]))), dtype=np.int64)
    pair_slice_next = np.asarray(trajectory.get("pair_slice_next_np", pair_slice_curr + STEP_COMPRESSION), dtype=np.int64)
    pair_case_nums = np.asarray(trajectory.get("pair_case_nums_np", np.arange(len(pair_slice_curr))), dtype=np.int64)

    rows = []
    for local_i, pair_idx in enumerate(pair_indices):
        stats_gen = airfoil_statistics(gen_xy_r[local_i])
        stats_true = airfoil_statistics(target_xy_r[local_i])
        shape_dist = shape_distance(gen_xy_r[local_i], target_xy_r[local_i])
        rows.append(
            {
                "step_curr": int(pair_slice_curr[pair_idx]),
                "step_next": int(pair_slice_next[pair_idx]),
                "case_num": int(pair_case_nums[pair_idx]),
                "pair_index": int(pair_idx),
                "xy_mse": float(xy_mse_per[local_i]),
                "xy_mae": float(xy_mae_per[local_i]),
                "xy_baseline_mse": float(xy_baseline_mse_per[local_i]),
                "xy_improvement": float(xy_improvement_per[local_i]),
                "xy_improvement_ratio": float(xy_improvement_ratio_per[local_i]),
                "point_error_mean_l2": float(point_error_mean_l2_per[local_i]),
                "point_error_max_l2": float(point_error_max_l2_per[local_i]),
                "middle_band_point_error_mean_l2": float(middle_band_point_error_mean_l2_per[local_i]),
                "tip_error_l2": float(tip_error_l2_per[local_i]),
                "tip_upper_1_error_l2": float(tip_upper_1_error_l2_per[local_i]),
                "tip_lower_1_error_l2": float(tip_lower_1_error_l2_per[local_i]),
                "latent_mse": float(latent_mse_per[local_i]),
                "delta_norm_mse": float(delta_norm_mse_per[local_i]),
                "true_delta_norm_l2": float(true_delta_norm_l2_per[local_i]),
                "pred_delta_norm_l2": float(pred_delta_norm_l2_per[local_i]),
                "delta_norm_l2_ratio": float(delta_norm_l2_ratio_per[local_i]),
                "true_delta_raw_l2": float(true_delta_raw_l2_per[local_i]),
                "pred_delta_raw_l2": float(pred_delta_raw_l2_per[local_i]),
                "delta_raw_l2_ratio": float(delta_raw_l2_ratio_per[local_i]),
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

    arrays = {
        "gen_latents": gen_latents,
        "gen_xy": gen_xy_r,
        "curr_xy": curr_xy_r,
        "target_xy": target_xy_r,
        "z_curr": z_curr_np,
        "z_next": z_next_np,
        "delta_true_norm": true_delta_norm,
        "delta_pred_norm": pred_delta_norm,
        "delta_error_norm": delta_error_norm,
        "alpha_pred": alpha_pred,
        "alpha_true": alpha_true,
        "xy_mse_per": xy_mse_per,
        "xy_mae_per": xy_mae_per,
        "xy_baseline_mse_per": xy_baseline_mse_per,
        "xy_improvement_ratio_per": xy_improvement_ratio_per,
        "point_error_mean_l2_per": point_error_mean_l2_per,
        "point_error_max_l2_per": point_error_max_l2_per,
        "middle_band_point_error_mean_l2_per": middle_band_point_error_mean_l2_per,
        "tip_error_l2_per": tip_error_l2_per,
        "tip_upper_1_error_l2_per": tip_upper_1_error_l2_per,
        "tip_lower_1_error_l2_per": tip_lower_1_error_l2_per,
        "latent_mse_per": latent_mse_per,
        "delta_norm_mse_per": delta_norm_mse_per,
        "delta_norm_l2_ratio_per": delta_norm_l2_ratio_per,
        "delta_raw_l2_ratio_per": delta_raw_l2_ratio_per,
        "delta_cosine_per": delta_cosine_per,
        "aoa_err_per": aoa_err_per,
        "geometry_summary": geometry_pair_metrics,
    }
    return rows, arrays


def plot_case_step_debug(
    bae_model,
    unet,
    sampler,
    trajectory,
    norm_stats,
    device: str,
    plot_dir: Path,
    case_num: int,
    step_indices=(0, 5, 10, 15),
    filename: str | None = None,
):
    ensure_dir(plot_dir)
    filename = filename or f"case{int(case_num)}_step_debug.png"
    pair_slice_curr = np.asarray(trajectory.get("pair_slice_curr_np", []), dtype=np.int64)
    pair_case_nums = np.asarray(trajectory.get("pair_case_nums_np", []), dtype=np.int64)
    row_payloads = []
    for step_idx in step_indices:
        pair_indices = np.where((pair_slice_curr == int(step_idx)) & (pair_case_nums == int(case_num)))[0]
        if len(pair_indices) == 0:
            continue
        pair_idx = int(pair_indices[0])
        set_seed(SEED + int(case_num) + int(step_idx))
        rows, arrays = evaluate_pair_indices(bae_model, unet, sampler, trajectory, norm_stats, device, [pair_idx])

        curr_xy = renorm_airfoil(trajectory["pair_curr_airfoils_np"][pair_idx])
        target_xy = arrays["target_xy"][0]
        gen_xy = arrays["gen_xy"][0]
        true_delta = arrays["delta_true_norm"][0]
        pred_delta = arrays["delta_pred_norm"][0]
        delta_error = arrays["delta_error_norm"][0]
        row_payloads.append((rows[0], curr_xy, target_xy, gen_xy, true_delta, pred_delta, delta_error))

    if not row_payloads:
        return None

    col_titles = ["current", "target next", "generated next", "true delta", "pred delta", "delta error"]
    fig, ax = plt.subplots(len(row_payloads), len(col_titles), figsize=(18, 2.7 * len(row_payloads)))
    if len(row_payloads) == 1:
        ax = np.asarray([ax])

    for row_idx, (row, curr_xy, target_xy, gen_xy, true_delta, pred_delta, delta_error) in enumerate(row_payloads):
        row_label = (
            f"x_{int(row['step_curr'])}->x_{int(row['step_next'])} | "
            f"xy={row['xy_mse']:.2e}, base={row['xy_baseline_mse']:.2e}, "
            f"impr={100.0 * row['xy_improvement_ratio']:.1f}%, "
            f"dcos={row['delta_cosine']:.2f}, dmag={row['delta_norm_l2_ratio']:.2f}, "
            f"aoa_err={row['aoa_error']:.2f}"
        )
        airfoil_items = [
            (curr_xy, "black"),
            (target_xy, "black"),
            (gen_xy, "#9467bd"),
        ]
        for col_idx, (xy, color) in enumerate(airfoil_items):
            _plot_airfoil(ax[row_idx, col_idx], xy, color=color, linewidth=1.6)
            ax[row_idx, col_idx].set_title(col_titles[col_idx])
        heatmaps = [true_delta, pred_delta, delta_error]
        for heat_idx, heat in enumerate(heatmaps, start=3):
            _plot_latent_heatmap(ax[row_idx, heat_idx], heat, title=col_titles[heat_idx])
        ax[row_idx, 0].text(
            -0.02,
            1.18,
            row_label,
            transform=ax[row_idx, 0].transAxes,
            ha="left",
            va="bottom",
            fontsize=9,
            color="black",
        )

    plt.tight_layout()
    out_path = plot_dir / filename
    plt.savefig(out_path, dpi=220)
    plt.close(fig)
    return str(out_path)


def evaluate_one_step_transitions(
    bae_model,
    unet,
    sampler,
    trajectory,
    norm_stats,
    device: str,
    csv_dir: Path,
    step_indices=(0, 5, 10, 15),
):
    ensure_dir(csv_dir)
    pair_slice_curr = np.asarray(trajectory.get("pair_slice_curr_np", []), dtype=np.int64)
    pair_slice_next = np.asarray(trajectory.get("pair_slice_next_np", []), dtype=np.int64)
    pair_case_nums = np.asarray(trajectory.get("pair_case_nums_np", np.arange(len(pair_slice_curr))), dtype=np.int64)
    if len(pair_slice_curr) == 0:
        return {"steps": [], "csv": None}

    rows = []
    summaries = []
    unet.eval()
    bae_model.eval()
    for step_idx in step_indices:
        pair_indices = np.where(pair_slice_curr == int(step_idx))[0]
        if len(pair_indices) == 0:
            summaries.append(
                {
                    "step_curr": int(step_idx),
                    "step_next": int(step_idx + STEP_COMPRESSION),
                    "n_pairs": 0,
                }
            )
            continue

        set_seed(SEED + int(step_idx))
        step_rows, arrays = evaluate_pair_indices(bae_model, unet, sampler, trajectory, norm_stats, device, pair_indices)
        rows.extend(step_rows)
        xy_mse_per = arrays["xy_mse_per"]
        xy_mae_per = arrays["xy_mae_per"]
        xy_baseline_mse_per = arrays["xy_baseline_mse_per"]
        xy_improvement_ratio_per = arrays["xy_improvement_ratio_per"]
        latent_mse_per = arrays["latent_mse_per"]
        delta_norm_mse_per = arrays["delta_norm_mse_per"]
        delta_norm_l2_ratio_per = arrays["delta_norm_l2_ratio_per"]
        delta_raw_l2_ratio_per = arrays["delta_raw_l2_ratio_per"]
        delta_cosine_per = arrays["delta_cosine_per"]
        aoa_err_per = arrays["aoa_err_per"]
        step_next_values = pair_slice_next[pair_indices] if len(pair_slice_next) else np.full(len(pair_indices), int(step_idx + STEP_COMPRESSION))

        summaries.append(
            {
                "step_curr": int(step_idx),
                "step_next": int(step_next_values[0]),
                "n_pairs": int(len(pair_indices)),
                "xy_mse_mean": float(np.mean(xy_mse_per)),
                "xy_mse_median": float(np.median(xy_mse_per)),
                "xy_mse_p90": float(np.percentile(xy_mse_per, 90)),
                "xy_mae_mean": float(np.mean(xy_mae_per)),
                "xy_baseline_mse_mean": float(np.mean(xy_baseline_mse_per)),
                "xy_improvement_ratio_mean": float(np.mean(xy_improvement_ratio_per)),
                "latent_mse_mean": float(np.mean(latent_mse_per)),
                "delta_norm_mse_mean": float(np.mean(delta_norm_mse_per)),
                "delta_norm_l2_ratio_mean": float(np.mean(delta_norm_l2_ratio_per)),
                "delta_raw_l2_ratio_mean": float(np.mean(delta_raw_l2_ratio_per)),
                "delta_cosine_mean": float(np.mean(delta_cosine_per)),
                "aoa_mae": float(np.mean(np.abs(aoa_err_per))),
                "aoa_bias": float(np.mean(aoa_err_per)),
                "worst_case_num": int(pair_case_nums[pair_indices[int(np.argmax(xy_mse_per))]]),
                "worst_xy_mse": float(np.max(xy_mse_per)),
            }
        )

    csv_path = csv_dir / "one_step_transition_metrics.csv"
    pd.DataFrame(rows).to_csv(csv_path, index=False)
    return {"steps": summaries, "csv": f"csv/{csv_path.name}"}


def summarize_one_step_metrics(rows, total_requested_pairs: int) -> dict:
    df = pd.DataFrame(rows)
    if df.empty:
        return {
            "metric_definition": "single-step generated next vs target next, renorm_airfoil same point order",
            "generated_pairs": 0,
            "dropped_invalid_pairs": int(total_requested_pairs),
        }

    xy_mse_per = df["xy_mse"].to_numpy(dtype=np.float64)
    xy_mae_per = df["xy_mae"].to_numpy(dtype=np.float64)
    shape_mse_per = df["shape_mse"].to_numpy(dtype=np.float64)
    shape_mae_per = df["shape_mae"].to_numpy(dtype=np.float64)
    aoa_err_per = df["aoa_error"].to_numpy(dtype=np.float64)
    worst_idx = int(np.nanargmax(xy_mse_per)) if len(xy_mse_per) else 0

    def _mean(col):
        vals = df[col].to_numpy(dtype=np.float64)
        vals = vals[np.isfinite(vals)]
        return float(np.mean(vals)) if vals.size else float("nan")

    def _p95(col):
        vals = df[col].to_numpy(dtype=np.float64)
        vals = vals[np.isfinite(vals)]
        return float(np.percentile(vals, 95)) if vals.size else float("nan")

    def _max(col):
        vals = df[col].to_numpy(dtype=np.float64)
        vals = vals[np.isfinite(vals)]
        return float(np.max(vals)) if vals.size else float("nan")

    metrics = {
        "metric_definition": "single-step generated next vs target next, renorm_airfoil same point order",
        "generated_pairs": int(len(df)),
        "dropped_invalid_pairs": int(max(0, total_requested_pairs - len(df))),
        "xy_mse": float(np.mean(xy_mse_per)),
        "xy_mae": float(np.mean(xy_mae_per)),
        "xy_rmse": float(np.sqrt(np.mean(xy_mse_per))),
        "xy_mse_sample_mean": float(np.mean(xy_mse_per)),
        "xy_mse_sample_median": float(np.median(xy_mse_per)),
        "xy_mse_sample_p90": float(np.percentile(xy_mse_per, 90)),
        "xy_mse_sample_p95": float(np.percentile(xy_mse_per, 95)),
        "xy_mse_sample_max": float(np.max(xy_mse_per)),
        "xy_mae_sample_mean": float(np.mean(xy_mae_per)),
        "xy_mae_sample_median": float(np.median(xy_mae_per)),
        "xy_worst_pair_index": int(df.iloc[worst_idx]["pair_index"]),
        "xy_worst_case_num": int(df.iloc[worst_idx]["case_num"]),
        "shape_mse": float(np.nanmean(shape_mse_per)),
        "shape_mae": float(np.nanmean(shape_mae_per)),
        "latent_mse": _mean("latent_mse"),
        "aoa_mae": float(np.mean(np.abs(aoa_err_per))),
        "aoa_rmse": float(np.sqrt(np.mean(aoa_err_per**2))),
        "aoa_bias": float(np.mean(aoa_err_per)),
        "point_error_mean_l2": _mean("point_error_mean_l2"),
        "point_error_p95_l2": _p95("point_error_mean_l2"),
        "point_error_max_l2": _max("point_error_max_l2"),
        "middle_band_point_error_mean_l2": _mean("middle_band_point_error_mean_l2"),
        "middle_band_point_error_p95_l2": _p95("middle_band_point_error_mean_l2"),
        "middle_band_point_error_max_l2": _max("middle_band_point_error_mean_l2"),
        "tip_error_l2": _mean("tip_error_l2"),
        "tip_upper_1_error_l2": _mean("tip_upper_1_error_l2"),
        "tip_lower_1_error_l2": _mean("tip_lower_1_error_l2"),
        "airfoil_statistics_generated_vs_true": {
            "max_thickness_generated": _mean("gen_max_thickness"),
            "max_thickness_true": _mean("true_max_thickness"),
            "mean_thickness_generated": _mean("gen_mean_thickness"),
            "mean_thickness_true": _mean("true_mean_thickness"),
            "x_max_thickness_generated": _mean("gen_x_max_thickness"),
            "x_max_thickness_true": _mean("true_x_max_thickness"),
            "max_camber_abs_generated": _mean("gen_max_camber_abs"),
            "max_camber_abs_true": _mean("true_max_camber_abs"),
            "mean_camber_generated": _mean("gen_mean_camber"),
            "mean_camber_true": _mean("true_mean_camber"),
            "x_max_camber_abs_generated": _mean("gen_x_max_camber_abs"),
            "x_max_camber_abs_true": _mean("true_x_max_camber_abs"),
            "le_thickness_mean_generated": _mean("gen_le_thickness_mean"),
            "le_thickness_mean_true": _mean("true_le_thickness_mean"),
            "le_thickness_max_generated": _mean("gen_le_thickness_max"),
            "le_thickness_max_true": _mean("true_le_thickness_max"),
            "le_camber_mean_generated": _mean("gen_le_camber_mean"),
            "le_camber_mean_true": _mean("true_le_camber_mean"),
        },
    }
    return metrics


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
    ax.set_title("Bezier Model B Train vs Test Loss")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Loss")
    ax.grid(True, alpha=0.25)
    ax.legend()
    plt.tight_layout()
    plt.savefig(plot_dir / "train_test_loss_plot_ddm.png", dpi=200)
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


def _find_pair_index_for_step(trajectory, step_idx: int, case_num: int | None = None):
    slice_curr = np.asarray(trajectory.get("pair_slice_curr_np", []), dtype=np.int64)
    mask = slice_curr == int(step_idx)
    if case_num is not None and "pair_case_nums_np" in trajectory:
        case_nums = np.asarray(trajectory["pair_case_nums_np"], dtype=np.int64)
        mask = mask & (case_nums == int(case_num))
    hits = np.where(mask)[0]
    if len(hits):
        return int(hits[0])
    return int(max(0, min(int(step_idx), len(trajectory["pair_curr_airfoils_np"]) - 1)))


def export_case_step_metrics(
    bae_model,
    unet,
    sampler,
    trajectory,
    norm_stats,
    device: str,
    csv_dir: Path,
    case_num: int,
    step_indices=(0, 5, 10, 15),
):
    ensure_dir(csv_dir)
    pair_slice_curr = np.asarray(trajectory.get("pair_slice_curr_np", []), dtype=np.int64)
    pair_case_nums = np.asarray(trajectory.get("pair_case_nums_np", []), dtype=np.int64)
    rows = []
    for step_idx in step_indices:
        pair_indices = np.where((pair_slice_curr == int(step_idx)) & (pair_case_nums == int(case_num)))[0]
        if len(pair_indices) == 0:
            continue
        set_seed(SEED + int(case_num) + int(step_idx))
        step_rows, _ = evaluate_pair_indices(bae_model, unet, sampler, trajectory, norm_stats, device, pair_indices[:1])
        rows.extend(step_rows)
    csv_path = csv_dir / f"case{int(case_num)}_step_metrics.csv"
    pd.DataFrame(rows).to_csv(csv_path, index=False)
    return rows, f"csv/{csv_path.name}"


def resolve_chain_case_specs(trajectory, preferred_specs=None):
    preferred_specs = preferred_specs or CHAIN_CASE_SPECS
    pair_slice_curr = np.asarray(trajectory.get("pair_slice_curr_np", []), dtype=np.int64)
    pair_case_nums = np.asarray(trajectory.get("pair_case_nums_np", []), dtype=np.int64)
    resolved = []
    for spec in preferred_specs:
        case_num = int(spec["case_num"])
        requested_steps = [int(s) for s in spec.get("step_indices", (0, 5, 10, 15))]
        mask = pair_case_nums == case_num
        if not mask.any():
            continue
        available_steps = sorted(set(pair_slice_curr[mask].tolist()))
        chosen_steps = [step for step in requested_steps if step in available_steps]
        if not chosen_steps:
            chosen_steps = available_steps[: min(4, len(available_steps))]
        if not chosen_steps:
            continue
        resolved.append(
            {
                "case_num": case_num,
                "step_indices": tuple(int(s) for s in chosen_steps),
                "available_steps": [int(s) for s in available_steps],
            }
        )
    return resolved


def collect_selected_case_step_metrics(
    bae_model,
    unet,
    sampler,
    trajectory,
    norm_stats,
    device: str,
    csv_dir: Path,
    selected_specs,
):
    ensure_dir(csv_dir)
    pair_slice_curr = np.asarray(trajectory.get("pair_slice_curr_np", []), dtype=np.int64)
    pair_case_nums = np.asarray(trajectory.get("pair_case_nums_np", []), dtype=np.int64)

    def _nanmean(rows_local, key):
        vals = [float(r[key]) for r in rows_local if key in r and np.isfinite(r[key])]
        return float(np.mean(vals)) if vals else float("nan")

    rows = []
    per_case = []
    for spec in selected_specs:
        case_num = int(spec["case_num"])
        case_rows = []
        for step_idx in spec["step_indices"]:
            pair_indices = np.where((pair_slice_curr == int(step_idx)) & (pair_case_nums == case_num))[0]
            if len(pair_indices) == 0:
                continue
            pair_idx = int(pair_indices[0])
            set_seed(SEED + case_num + int(step_idx))
            step_rows, _ = evaluate_pair_indices(bae_model, unet, sampler, trajectory, norm_stats, device, [pair_idx])
            if not step_rows:
                continue
            row = dict(step_rows[0])
            row["requested_step_curr"] = int(step_idx)
            rows.append(row)
            case_rows.append(row)
        if case_rows:
            per_case.append(
                {
                    "case_num": case_num,
                    "step_indices": [int(r["step_curr"]) for r in case_rows],
                    "n_steps": int(len(case_rows)),
                    "xy_mse_mean": float(np.mean([r["xy_mse"] for r in case_rows])),
                    "xy_mae_mean": float(np.mean([r["xy_mae"] for r in case_rows])),
                    "latent_mse_mean": float(np.mean([r["latent_mse"] for r in case_rows])),
                    "delta_cosine_mean": float(np.mean([r["delta_cosine"] for r in case_rows])),
                    "aoa_abs_error_mean": float(np.mean([r["aoa_abs_error"] for r in case_rows])),
                    "shape_mse_mean": _nanmean(case_rows, "shape_mse"),
                    "shape_mae_mean": _nanmean(case_rows, "shape_mae"),
                    "gen_max_thickness_mean": _nanmean(case_rows, "gen_max_thickness"),
                    "true_max_thickness_mean": _nanmean(case_rows, "true_max_thickness"),
                    "gen_mean_thickness_mean": _nanmean(case_rows, "gen_mean_thickness"),
                    "true_mean_thickness_mean": _nanmean(case_rows, "true_mean_thickness"),
                    "gen_x_max_thickness_mean": _nanmean(case_rows, "gen_x_max_thickness"),
                    "true_x_max_thickness_mean": _nanmean(case_rows, "true_x_max_thickness"),
                    "gen_max_camber_abs_mean": _nanmean(case_rows, "gen_max_camber_abs"),
                    "true_max_camber_abs_mean": _nanmean(case_rows, "true_max_camber_abs"),
                    "gen_mean_camber_mean": _nanmean(case_rows, "gen_mean_camber"),
                    "true_mean_camber_mean": _nanmean(case_rows, "true_mean_camber"),
                    "gen_le_thickness_mean_mean": _nanmean(case_rows, "gen_le_thickness_mean"),
                    "true_le_thickness_mean_mean": _nanmean(case_rows, "true_le_thickness_mean"),
                    "gen_le_thickness_max_mean": _nanmean(case_rows, "gen_le_thickness_max"),
                    "true_le_thickness_max_mean": _nanmean(case_rows, "true_le_thickness_max"),
                    "gen_le_camber_mean_mean": _nanmean(case_rows, "gen_le_camber_mean"),
                    "true_le_camber_mean_mean": _nanmean(case_rows, "true_le_camber_mean"),
                }
            )

    csv_path = csv_dir / "selected_case_step_metrics.csv"
    pd.DataFrame(rows).to_csv(csv_path, index=False)

    readable_path = csv_dir / "selected_case_step_metrics_readable.md"
    with open(readable_path, "w", encoding="utf-8") as f:
        f.write("# Selected One-Step Case Metrics\n\n")
        for case_summary in per_case:
            f.write(
                f"## Case {int(case_summary['case_num'])}\n"
                f"- Steps: {', '.join(str(int(s)) for s in case_summary['step_indices'])}\n"
                f"- Mean xy MSE: {case_summary['xy_mse_mean']:.2e}\n"
                f"- Mean xy MAE: {case_summary['xy_mae_mean']:.2e}\n"
                f"- Mean latent MSE: {case_summary['latent_mse_mean']:.2e}\n"
                f"- Mean delta cosine: {case_summary['delta_cosine_mean']:.3f}\n"
                f"- Mean |AoA error|: {case_summary['aoa_abs_error_mean']:.3f}\n\n"
                f"- Mean shape MSE: {case_summary['shape_mse_mean']:.2e}\n"
                f"- Mean shape MAE: {case_summary['shape_mae_mean']:.2e}\n"
                f"- Mean max thickness: gen={case_summary['gen_max_thickness_mean']:.4f}, true={case_summary['true_max_thickness_mean']:.4f}\n"
                f"- Mean thickness mean: gen={case_summary['gen_mean_thickness_mean']:.4f}, true={case_summary['true_mean_thickness_mean']:.4f}\n"
                f"- Mean x(max thickness): gen={case_summary['gen_x_max_thickness_mean']:.4f}, true={case_summary['true_x_max_thickness_mean']:.4f}\n"
                f"- Mean max |camber|: gen={case_summary['gen_max_camber_abs_mean']:.4f}, true={case_summary['true_max_camber_abs_mean']:.4f}\n"
                f"- Mean camber mean: gen={case_summary['gen_mean_camber_mean']:.4f}, true={case_summary['true_mean_camber_mean']:.4f}\n"
                f"- Mean LE thickness mean: gen={case_summary['gen_le_thickness_mean_mean']:.4f}, true={case_summary['true_le_thickness_mean_mean']:.4f}\n"
                f"- Mean LE thickness max: gen={case_summary['gen_le_thickness_max_mean']:.4f}, true={case_summary['true_le_thickness_max_mean']:.4f}\n"
                f"- Mean LE camber mean: gen={case_summary['gen_le_camber_mean_mean']:.4f}, true={case_summary['true_le_camber_mean_mean']:.4f}\n\n"
            )
            for row in [r for r in rows if int(r["case_num"]) == int(case_summary["case_num"])]:
                f.write(
                    f"- slice {int(row['step_curr'])} -> {int(row['step_next'])}: "
                    f"xy_mse={row['xy_mse']:.2e}, "
                    f"xy_mae={row['xy_mae']:.2e}, "
                    f"latent_mse={row['latent_mse']:.2e}, "
                    f"delta_cosine={row['delta_cosine']:.3f}, "
                    f"aoa_err={row['aoa_error']:.3f}, "
                    f"shape_mse={row['shape_mse']:.2e}, "
                    f"shape_mae={row['shape_mae']:.2e}, "
                    f"tmax(gen/true)={row['gen_max_thickness']:.4f}/{row['true_max_thickness']:.4f}, "
                    f"x_tmax(gen/true)={row['gen_x_max_thickness']:.4f}/{row['true_x_max_thickness']:.4f}, "
                    f"|camber|max(gen/true)={row['gen_max_camber_abs']:.4f}/{row['true_max_camber_abs']:.4f}, "
                    f"LE_tmax(gen/true)={row['gen_le_thickness_max']:.4f}/{row['true_le_thickness_max']:.4f}\n"
                )
            f.write("\n")

    return {
        "selected_cases": per_case,
        "csv": f"csv/{csv_path.name}",
        "readable_md": f"csv/{readable_path.name}",
        "rows": rows,
    }


def plot_model_b_step_chain(
    bae_model,
    unet,
    sampler,
    trajectory,
    norm_stats,
    device: str,
    plot_dir: Path,
    filename: str = "bezier_model_b_onestep_chain.png",
    step_indices=(0, 5, 10, 15),
    case_num: int | None = None,
    step_metric_rows=None,
    forward_steps=(0, 10, 50, 149),
    backward_steps=(149, 50, 10, 0),
):
    ensure_dir(plot_dir)
    if len(trajectory["pair_curr_airfoils_np"]) == 0:
        return

    delta_mean_t = torch.from_numpy(norm_stats["delta_mean"]).to(device)
    delta_scale_t = torch.from_numpy(norm_stats["delta_scale"]).to(device)
    max_slice = int(np.max(trajectory.get("pair_slice_next_np", trajectory.get("pair_slice_curr_np", np.asarray([1], dtype=np.int64)))))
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
    metrics_by_pair = {}
    if step_metric_rows:
        metrics_by_pair = {int(row["pair_index"]): row for row in step_metric_rows}
    plot_trace_rows = []
    old_auto_batch = getattr(bae_model, "auto_batch", False)
    if hasattr(bae_model, "change_auto_batch"):
        bae_model.change_auto_batch(True)
    try:
        for row_idx, step_idx in enumerate(step_indices):
            pair_idx = _find_pair_index_for_step(trajectory, step_idx, case_num=case_num)
            if "pair_slice_curr_np" in trajectory:
                actual_step_curr = int(np.asarray(trajectory["pair_slice_curr_np"])[pair_idx])
                if actual_step_curr != int(step_idx):
                    raise RuntimeError(
                        f"Chain plot step mismatch for case {case_num}: requested step {int(step_idx)} "
                        f"but selected pair_idx {int(pair_idx)} has step_curr={actual_step_curr}."
                    )
            if case_num is not None and "pair_case_nums_np" in trajectory:
                actual_case = int(np.asarray(trajectory["pair_case_nums_np"])[pair_idx])
                if actual_case != int(case_num):
                    raise RuntimeError(
                        f"Chain plot case mismatch: requested case {int(case_num)} "
                        f"but selected pair_idx {int(pair_idx)} belongs to case {actual_case}."
                    )
            curr_xy_np = np.asarray(trajectory["pair_curr_airfoils_np"][pair_idx:pair_idx + 1], dtype=np.float32)
            next_xy_np = np.asarray(trajectory["pair_next_airfoils_np"][pair_idx:pair_idx + 1], dtype=np.float32)
            c_np = build_condition_inputs(
                trajectory["pair_conditions_np"][pair_idx:pair_idx + 1],
                trajectory["pair_next_conditions_np"][pair_idx:pair_idx + 1],
                trajectory["pair_slice_curr_np"][pair_idx:pair_idx + 1],
                trajectory["pair_slice_next_np"][pair_idx:pair_idx + 1],
                max_slice=max_slice,
            )
            c = torch.from_numpy(c_np).to(device).float()

            with torch.no_grad():
                curr_xy = torch.from_numpy(curr_xy_np).to(device)
                next_xy = torch.from_numpy(next_xy_np).to(device)
                z_curr = bae_model.encode(curr_xy, z_ae_mode=True, scale_input=True)
                z_next = bae_model.encode(next_xy, z_ae_mode=True, scale_input=True)
                curr_recon, _, _ = bae_model.decode_z(z_curr, z_ae_mode=True, denormalize_output=True, normalized_data=False)
                delta_true_norm = normalize_delta(z_next - z_curr, delta_mean_t, delta_scale_t)

            with torch.no_grad():
                forward_items = []
                for t_value in forward_steps:
                    t_i = min(max(int(t_value), 0), sampler.T - 1)
                    t = torch.tensor([t_i], device=device, dtype=torch.long)
                    noisy_delta, _ = sampler.schedule_x.forward_diffusion_sample(
                        delta_true_norm,
                        t,
                        device=device,
                        noise_std=sampler.noise_std_x,
                    )
                    noisy_latent = z_curr + denormalize_delta(torch.clamp(noisy_delta, 0.0, 1.0), delta_mean_t, delta_scale_t)
                    noisy_xy = decode_latents(bae_model, noisy_latent.detach().cpu().numpy(), device=device)
                    forward_items.append(
                        (f"forward t={int(t_value)}", renorm_airfoil(noisy_xy[0]), noisy_delta[0].detach().cpu().numpy())
                    )

                delta_pred_norm, _, reverse_snapshots = _sample_delta_chain_snapshots(
                    unet=unet,
                    sampler=sampler,
                    c=c,
                    z_curr=z_curr,
                    requested_steps=backward_steps,
                    device=device,
                )
                delta_pred_norm = apply_eval_delta_scaling(delta_pred_norm, c)
                z_generated = z_curr + denormalize_delta(torch.clamp(delta_pred_norm, 0.0, 1.0), delta_mean_t, delta_scale_t)

                backward_items = []
                for t_value in backward_steps:
                    t_i = min(max(int(t_value), 0), sampler.T - 1)
                    snap = reverse_snapshots.get(t_i)
                    if snap is None:
                        continue
                    delta_snap = apply_eval_delta_scaling(snap["delta"], c)
                    z_snap = z_curr + denormalize_delta(torch.clamp(delta_snap, 0.0, 1.0), delta_mean_t, delta_scale_t)
                    snap_xy = decode_latents(bae_model, z_snap.detach().cpu().numpy(), device=device)
                    backward_items.append(
                        (f"reverse t={int(t_value)}", renorm_airfoil(snap_xy[0]), delta_snap[0].detach().cpu().numpy())
                    )

                generated_xy = decode_latents(bae_model, z_generated.detach().cpu().numpy(), device=device)
                delta_generated_norm = normalize_delta(z_generated - z_curr, delta_mean_t, delta_scale_t)
            row_title = int(np.asarray(trajectory["pair_slice_curr_np"])[pair_idx]) if "pair_slice_curr_np" in trajectory else int(step_idx)
            next_title = int(np.asarray(trajectory["pair_slice_next_np"])[pair_idx]) if "pair_slice_next_np" in trajectory else row_title + STEP_COMPRESSION
            actual_case = int(np.asarray(trajectory["pair_case_nums_np"])[pair_idx]) if "pair_case_nums_np" in trajectory else None
            plot_trace_rows.append(
                {
                    "row_index": int(row_idx),
                    "requested_case_num": None if case_num is None else int(case_num),
                    "actual_case_num": actual_case,
                    "requested_step_curr": int(step_idx),
                    "actual_step_curr": int(row_title),
                    "actual_step_next": int(next_title),
                    "pair_index": int(pair_idx),
                }
            )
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
            if pair_idx in metrics_by_pair:
                row_metrics = metrics_by_pair[pair_idx]
                ax[airfoil_row, 0].text(
                    0.0,
                    1.22,
                    (
                        f"case {int(row_metrics['case_num'])} | "
                        f"xy_mse={row_metrics['xy_mse']:.2e} | "
                        f"latent_mse={row_metrics['latent_mse']:.2e} | "
                        f"aoa_err={row_metrics['aoa_error']:.2f}"
                    ),
                    transform=ax[airfoil_row, 0].transAxes,
                    ha="left",
                    va="bottom",
                    fontsize=8,
                    color="black",
                )
    finally:
        if hasattr(bae_model, "change_auto_batch"):
            bae_model.change_auto_batch(old_auto_batch)

    plt.tight_layout()
    out_path = plot_dir / filename
    plt.savefig(out_path, dpi=200)
    plt.close(fig)
    save_json({"plot_filename": str(out_path.name), "rows": plot_trace_rows}, plot_dir / f"{Path(filename).stem}_trace.json")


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
    plt.savefig(plot_dir / "true_vs_generated_bezier_model_b.png", dpi=200)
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
    train_airfoils = np.asarray(prepared["airfoils_train_np"], dtype=np.float32)
    val_airfoils = np.asarray(prepared["airfoils_val_np"], dtype=np.float32)
    bae_model = build_ae(device)
    bae_model, ae_stats, ae_loaded_from_checkpoint = train_or_load_ae(bae_model, train_airfoils, val_airfoils, device)

    n_train = max(1, int(len(train_traj["pair_curr_airfoils_np"]) * float(TRAIN_FRACTION) / 100.0))
    for key in list(train_traj.keys()):
        if key.startswith("pair_") and hasattr(train_traj[key], "__len__") and len(train_traj[key]) == len(train_traj["pair_curr_airfoils_np"]):
            train_traj[key] = train_traj[key][:n_train]

    train_split = build_latent_split(bae_model, train_traj, device, filter_small_steps=True)
    val_split = build_latent_split(bae_model, val_traj, device, filter_small_steps=False)
    test_split = build_latent_split(bae_model, test_traj, device, filter_small_steps=False)
    max_slice = int(
        max(
            np.max(train_traj.get("pair_slice_next_np", np.asarray([1], dtype=np.int64))),
            np.max(val_traj.get("pair_slice_next_np", np.asarray([1], dtype=np.int64))),
            np.max(test_traj.get("pair_slice_next_np", np.asarray([1], dtype=np.int64))),
        )
    )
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
        "max_slice": max_slice,
    }
    save_json(
        {
            "step_compression": STEP_COMPRESSION,
            "trajectory_pair_mode": TRAJECTORY_PAIR_MODE,
            "kept_pairs": train_split["kept_pairs"],
            "dropped_pairs": train_split["dropped_pairs"],
            "condition_preset": CONDITION_PRESET,
            "active_condition_names": list(ACTIVE_CONDITION_NAMES),
            "use_progress_condition": bool(USE_PROGRESS_CONDITION),
            "condition_mean": condition_mean.tolist(),
            "condition_std": condition_std.tolist(),
            "delta_scale_min": float(delta_scale.min()),
            "delta_scale_max": float(delta_scale.max()),
            "delta_scale_mean": float(delta_scale.mean()),
            "alpha_mean": alpha_mean.tolist(),
            "alpha_scale": alpha_scale.tolist(),
            "max_slice": max_slice,
        },
        output_dir / "metrics" / "bezier_model_b_normalization.json",
    )

    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    batch_train = resolve_loader_batch_size(DDM_BATCH_TRAIN, BATCH_SIZE, len(train_split["z_curr"]))
    batch_val = resolve_loader_batch_size(DDM_BATCH_TEST, BATCH_SIZE, len(val_split["z_curr"]))
    train_loader = make_loader(train_split, shuffle=True, batch_size=batch_train, max_slice=max_slice)
    val_loader = make_loader(val_split, shuffle=False, batch_size=batch_val, max_slice=max_slice)

    unet = UNET(**UNET_CFG).to(device)
    sampler = BaselineSampler_AoA(**SAMPLER_CFG)
    unet, history, loaded_ddm = train_or_load_ddm(bae_model, unet, sampler, train_loader, val_loader, norm_stats, device, csv_dir)
    plot_model_b_loss_history(history, plot_dir)

    test_metrics = evaluate_generation(bae_model, unet, sampler, test_traj, norm_stats, device, plot_dir)
    all_test_pair_indices = np.arange(len(test_traj["pair_curr_airfoils_np"]), dtype=np.int64)
    all_one_step_rows, _ = evaluate_pair_indices(
        bae_model=bae_model,
        unet=unet,
        sampler=sampler,
        trajectory=test_traj,
        norm_stats=norm_stats,
        device=device,
        pair_indices=all_test_pair_indices,
    )
    one_step_summary = summarize_one_step_metrics(all_one_step_rows, total_requested_pairs=len(all_test_pair_indices))
    pd.DataFrame(all_one_step_rows).to_csv(csv_dir / "one_step_all_pair_metrics.csv", index=False)
    save_json(one_step_summary, output_dir / "metrics" / "one_step_metrics_summary.json")
    save_json(
        format_metrics_for_readability(one_step_summary),
        output_dir / "metrics" / "one_step_metrics_summary_readable.json",
    )
    one_step_metrics = evaluate_one_step_transitions(
        bae_model=bae_model,
        unet=unet,
        sampler=sampler,
        trajectory=test_traj,
        norm_stats=norm_stats,
        device=device,
        csv_dir=csv_dir,
        step_indices=(0, 5, 10, 15),
    )
    set_seed(SEED)
    selected_chain_specs = resolve_chain_case_specs(test_traj)
    selected_case_step_metrics = collect_selected_case_step_metrics(
        bae_model=bae_model,
        unet=unet,
        sampler=sampler,
        trajectory=test_traj,
        norm_stats=norm_stats,
        device=device,
        csv_dir=csv_dir,
        selected_specs=selected_chain_specs,
    )
    selected_chain_plots = []
    selected_rows = selected_case_step_metrics["rows"]
    for spec in selected_chain_specs:
        case_num = int(spec["case_num"])
        case_rows = [row for row in selected_rows if int(row["case_num"]) == case_num]
        debug_plot = plot_case_step_debug(
            bae_model=bae_model,
            unet=unet,
            sampler=sampler,
            trajectory=test_traj,
            norm_stats=norm_stats,
            device=device,
            plot_dir=plot_dir,
            case_num=case_num,
            step_indices=spec["step_indices"],
            filename=f"case{case_num}_step_debug.png",
        )
        chain_filename = f"bezier_model_b_onestep_case{case_num}_chain.png"
        plot_model_b_step_chain(
            bae_model=bae_model,
            unet=unet,
            sampler=sampler,
            trajectory=test_traj,
            norm_stats=norm_stats,
            device=device,
            plot_dir=plot_dir,
            filename=chain_filename,
            step_indices=spec["step_indices"],
            case_num=case_num,
            step_metric_rows=case_rows,
        )
        selected_chain_plots.append(
            {
                "case_num": case_num,
                "step_indices": [int(s) for s in spec["step_indices"]],
                "chain_plot": f"plots/{chain_filename}",
                "debug_plot": str(Path(debug_plot).relative_to(output_dir)) if debug_plot else None,
            }
        )
    summary = {
        "AE": {
            "model": MODEL_ALIAS,
            "shared_from": SHARED_AE_SOURCE_ALIAS,
            "shared_model_a_ae": False,
            "n_control_points": AE_N_CONTROL_POINTS,
            "checkpoint": str(AE_STATE_PATH),
            "source_checkpoint": None,
            "loaded_from_checkpoint": bool(ae_loaded_from_checkpoint),
            "stats": ae_stats,
        },
        "DDM_Model_B_Onestep": {
            "model": MODEL_ALIAS,
            "run_variant_tag": RUN_VARIANT_TAG,
            "step_compression": STEP_COMPRESSION,
            "trajectory_pair_mode": TRAJECTORY_PAIR_MODE,
            "condition_preset": CONDITION_PRESET,
            "active_condition_names": list(ACTIVE_CONDITION_NAMES),
            "use_progress_condition": bool(USE_PROGRESS_CONDITION),
            "use_initial_case_conditions_only": bool(USE_INITIAL_CASE_CONDITIONS_ONLY),
            "epochs": DDM_TRAIN_EPOCHS,
            "delta_direction_loss_weight": DELTA_DIRECTION_LOSS_WEIGHT,
            "delta_direction_definition": "mean(1 - cosine(delta_pred, delta_true)) on flattened normalized latent deltas",
            "delta_norm_loss_weight": DELTA_NORM_LOSS_WEIGHT,
            "delta_norm_definition": "Huber loss between log(1 + ||delta_pred||_2) and log(1 + ||delta_true||_2)",
            "large_step_weight_enable": LARGE_STEP_WEIGHT_ENABLE,
            "large_step_weight_strength": LARGE_STEP_WEIGHT_STRENGTH,
            "large_step_weight_power": LARGE_STEP_WEIGHT_POWER,
            "large_step_weight_definition": "sample-wise weighting on delta reconstruction loss using relative ||delta_true||_2",
            "one_step_xy_recon_loss_weight": ONE_STEP_XY_RECON_LOSS_WEIGHT,
            "one_step_do_no_harm_loss_weight": ONE_STEP_DO_NO_HARM_LOSS_WEIGHT,
            "do_no_harm_definition": "mean relu(pred_next_xy_mse - current_to_target_next_xy_mse), using AE-normalized decoded xy",
            "delta_magnitude_guard_loss_weight": DELTA_MAGNITUDE_GUARD_LOSS_WEIGHT,
            "delta_magnitude_max_ratio": DELTA_MAGNITUDE_MAX_RATIO,
            "delta_magnitude_guard_definition": "mean relu(||delta_pred||_2 - (max_ratio * ||delta_true||_2 + 0.05))^2 normalized by (||delta_true||_2 + 0.05)^2",
            "one_step_xy_recon_max_batch": ONE_STEP_XY_RECON_MAX_BATCH,
            "sampler": SAMPLER_CFG,
            "unet": UNET_CFG,
            "loaded_from_checkpoint": bool(loaded_ddm),
            "history_csv": "csv/training_history_bezier_model_b_onestep.csv",
            "generation_metrics": test_metrics,
            "one_step_metrics_summary": one_step_summary,
            "one_step_all_pair_metrics_csv": "csv/one_step_all_pair_metrics.csv",
            "one_step_transition_metrics": one_step_metrics,
            "selected_case_step_metrics": {
                "csv": selected_case_step_metrics["csv"],
                "readable_md": selected_case_step_metrics["readable_md"],
                "selected_cases": selected_case_step_metrics["selected_cases"],
            },
            "selected_chain_plots": selected_chain_plots,
        },
    }
    save_json(summary, output_dir / "metrics" / "metrics_summary.json")
    print(f"Bezier Model B metrics: {output_dir / 'metrics' / 'metrics_summary.json'}")
    return summary
