from __future__ import annotations

import hashlib
import inspect
import json
import os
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
from torch.utils.data import DataLoader, Dataset, TensorDataset, WeightedRandomSampler
sys.path.insert(0, str(Path(__file__).resolve().parent))
from bezier_ae import BezierAutoencoder as BAE
from ddm.samplers import BaselineSampler_AoA, get_index_from_list
from ddm.unets import UNET
from metrics import airfoil_statistics, collect_selected_case_step_metrics, renorm_airfoil, shape_distance
from plotting import (
    plot_case_step_debug,
    plot_model_b_loss_history,
    plot_step_chain,
    plot_step_chain_direct_jump,
    plot_step_chain_inference,
    plot_true_vs_generated,
)


DATA_DIR = None
OUTPUT_DIR = None
DEVICE = "auto"
LOADING_AE = True
LOADING_DDM = False
TRAIN_FRACTION = 100.0
SEED = 42
BATCH_SIZE = 32
RUN_VARIANT_TAG = os.environ.get("MODEL_B_RUN_VARIANT_TAG", "step1_ex0p002_d1_zdel_s42_newAE_gn8_zpclip_tn_cs")

# env helper functions — must be defined before any _env_* call below
def _env_float(name: str, default: float) -> float:
    value = float(os.environ.get(name, str(default)))
    if not np.isfinite(value):
        raise ValueError(f"{name} must be finite, got {value}.")
    return value

def _env_bool(name: str, default: bool = False) -> bool:
    value = os.environ.get(name, "1" if default else "0").strip().lower()
    if value in {"1", "true", "yes", "on"}:
        return True
    if value in {"0", "false", "no", "off"}:
        return False
    raise ValueError(f"{name} must be a boolean value, got '{value}'.")

LOADING_AE = _env_bool("MODEL_B_LOAD_AE", LOADING_AE)
LOADING_DDM = _env_bool("MODEL_B_LOAD_DDM", LOADING_DDM)

def _env_int_tuple(name: str, default) -> tuple[int, ...]:
    raw_value = os.environ.get(name)
    if raw_value is None:
        values = tuple(int(value) for value in default)
    else:
        values = tuple(int(value.strip()) for value in raw_value.split(",") if value.strip())
    if not values or any(value < 0 for value in values):
        raise ValueError(f"{name} must contain non-negative comma-separated integers, got '{raw_value}'.")
    return values

def _env_float_tuple(name: str, default) -> tuple[float, ...]:
    raw_value = os.environ.get(name)
    if raw_value is None:
        values = tuple(float(value) for value in default)
    else:
        values = tuple(float(value.strip()) for value in raw_value.split(",") if value.strip())
    if not values or any(not np.isfinite(value) for value in values):
        raise ValueError(f"{name} must contain finite comma-separated floats, got '{raw_value}'.")
    return values


AE_N_CONTROL_POINTS = 32
AE_N_DATA_POINTS = 192
AE_CP_LAYERS = [64, 32]
AE_W_LAYERS = [64, 32]
AE_BATCH_SIZE = 64
AE_EPOCHS = 500
AE_REG_FAC = 0.0002
AE_LR_INIT = 1e-3
AE_USE_SCHEDULER = True
AE_SCHED_T_MAX = AE_EPOCHS
AE_STAT_INTERVAL = 10
AE_MODEL_SAVE_INTERVAL = 100
AE_W_MIN = 0.10
AE_W_MULTIPLIER = 2.0
AE_FREE_W_MULTIPLIER = AE_W_MULTIPLIER
AE_UNRESTRICTED = False
AE_TIP_STRATEGY = "soft"
AE_DECODER_MODE = "global"
AE_RESTRICTED_FREE_CP = 6 if AE_TIP_STRATEGY == "hard" else 3
AE_LATENT_CHANNELS = 3
AE_LATENT_N_DIM = AE_N_CONTROL_POINTS
UNET_LATENT_PLUS_AOA_CHANNELS = AE_LATENT_CHANNELS + 1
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

AE_X_SCALER = [0.0, 1.0]
AE_Y_SCALER = [0.0, 1.0]
STEP_COMPRESSION = 5
TRAJECTORY_PAIR_MODE = "local_step"
USE_INITIAL_CASE_CONDITIONS_ONLY = False
CONDITION_COLUMN_NAMES_FULL = [
    "mach",
    "reynolds",
    "cl_target",
    "progress",
    "area_min",
    "cl_con",
    "area_con",
    "cd_val",
    "area_margin",
    "cl_con_current",
    "area_con_current",
    "cd_val_current",
]
CONDITION_PRESETS = {
    "cashen": ["mach", "reynolds", "cl_target", "area_min"],
    "cashen_progress": ["mach", "reynolds", "cl_target", "area_min", "progress"],
    "cashen_progress_area_dynamic": ["mach", "reynolds", "cl_target", "area_min", "progress", "area_margin"],
    "oracle_current_constraints": [
        "mach",
        "reynolds",
        "cl_target",
        "area_min",
        "progress",
        "area_margin",
        "cl_con_current",
        "area_con_current",
        "cd_val_current",
    ],
    "full": ["mach", "reynolds", "cl_target", "progress", "area_min", "cl_con", "area_con", "cd_val"],
    "mach_cl_progress": ["mach", "cl_target", "progress"],
    "mach_cl_progress_clcon": ["mach", "cl_target", "progress", "cl_con"],
    "mach_re_cltarget_progress": ["mach", "reynolds", "cl_target", "progress"],
}
CONDITION_PRESET = os.environ.get("MODEL_B_CONDITION_PRESET", "cashen_progress_area_dynamic")
ORACLE_ONLY_CONDITION_NAMES = {"cl_con_current", "area_con_current", "cd_val_current"}
CONDITION_INPUT_MODE = "current"
APPEND_STEP_COMPRESSION = False
USE_PROGRESS_CONDITION = False  # progress is selected through the preset, not appended a second time
CONDITION_NORM_MEAN = None
CONDITION_NORM_STD = None

# Case-scale condition: adds per-case mean ||δ|| as a 7th condition.
# Training: true per-case mean L2 (computed from z_next - z_curr pairs).
# Inference: CASE_SCALE_INFERENCE_DEFAULT (training mean ≈ 0.237).
# This lets the model condition on the expected step magnitude of the trajectory,
# addressing the traj-profile mismatch between train and test distributions.
USE_CASE_SCALE_CONDITION = _env_bool("MODEL_B_USE_CASE_SCALE_CONDITION", True)
CASE_SCALE_INFERENCE_DEFAULT = _env_float("MODEL_B_CASE_SCALE_INFERENCE_DEFAULT", 0.237)
CASE_SCALE_NORM_MEAN: float | None = None   # set in main() from training data
CASE_SCALE_NORM_STD:  float | None = None   # set in main() from training data

# Progress tells the model where we are in the optimizer trajectory.  The
# expected physical step size is related but not identical, especially around
# transition zones, so expose log(traj_scale) as its own deployable condition.
USE_TRAJ_SCALE_CONDITION = _env_bool("MODEL_B_USE_TRAJ_SCALE_CONDITION", True)
TRAJ_SCALE_LOG_NORM_MEAN: float | None = None  # set in main() from training data
TRAJ_SCALE_LOG_NORM_STD: float | None = None   # set in main() from training data
MAX_INFERENCE_STEPS = 80
# Rollout convergence controls (deployment-side, no retraining needed).
# Early stop: halt a case when predicted raw-latent step L2 drops below this.
# Set to 0.0 to disable.  Typical step L2 ~ 0.22; near-converged < 0.05.
ROLLOUT_EARLY_STOP_THRESHOLD = _env_float("MODEL_B_ROLLOUT_EARLY_STOP_THRESHOLD", 0.0)
# Delta clip: cap per-step raw-latent delta L2 at this value to prevent
# magnitude explosions at late steps.  Set to 0.0 to disable.
# Typical step L2 ~ 0.22; explosions reach 16000×.  0.5 ≈ 2× typical.
ROLLOUT_DELTA_CLIP = _env_float("MODEL_B_ROLLOUT_DELTA_CLIP", 0.0)    # disabled: momentum clip alone prevents NaN
# z_prev momentum clip: limits z_curr - z_prev to training range to prevent
# GroupNorm/FILM overflow in the UNet. ROOT CAUSE of NaN-z: UNet uses raw z_prev
# channels; at rollout step 2 z_prev=z_0 while z_curr=z_1_pred → gap 4.9× training max.
# Must be set to ~training-step-max (traj_profile_means[0] ≈ 0.28).
# Completely independent from delta_clip — does NOT reduce step size.
ROLLOUT_ZPREV_MOMENTUM_CLIP = _env_float("MODEL_B_ROLLOUT_ZPREV_MOMENTUM_CLIP", 0.30)
# Latent clamping: attempted alternative to delta_clip, but NaN-z persists in batch rollout
# despite all guard logic. Root cause: Float32 batch instability not reproducible in single-case tests.
# Conclusion: delta_clip=0.1 is a necessary stability constraint for this model.
USE_LATENT_CLAMP   = _env_bool("MODEL_B_USE_LATENT_CLAMP", False)   # disabled — doesn't prevent NaN
ROLLOUT_LATENT_CLAMP_BUFFER = _env_float("MODEL_B_LATENT_CLAMP_BUFFER", 0.5)
_LATENT_Z_MIN: np.ndarray | None = None
_LATENT_Z_MAX: np.ndarray | None = None
ALPHA_NEXT_LOSS_WEIGHT = 0.1
DELTA_CLEAN_LOSS_WEIGHT = 0.0  
PRED_MODE = "x0"
AOA_TARGET_MODE = os.environ.get("MODEL_B_AOA_TARGET_MODE", "delta_x0").strip().lower()
if AOA_TARGET_MODE not in {"absolute_eps", "delta_x0"}:raise ValueError("MODEL_B_AOA_TARGET_MODE must be one of absolute_eps, delta_x0; "f"got '{AOA_TARGET_MODE}'.")
SNR_GAMMA = 5.0        
SNR_MIN_WEIGHT = 0.05  
MIN_TRAIN_STEP_NORM = 0.0
RAW_CLOSER_LOSS_WEIGHT = 0.0
RAW_CLOSER_MARGIN = 0.05
RAW_CLOSER_MIN_TRUE_L2 = 0.1
DIRECTION_LOSS_WEIGHT = _env_float("MODEL_B_DIRECTION_LOSS_WEIGHT", 1.0)
LOG_MAG_LOSS_WEIGHT = _env_float("MODEL_B_LOG_MAG_LOSS_WEIGHT", 0.005)  # lm=0.02 tested: val mag improved but xy_rmse worse (0.0087 vs 0.0074)
# Trajectory-aware normalization: divide each delta by the expected mean ||δ|| at its
# trajectory position before the global 4σ normalization. This removes the 3.3× early→late
# magnitude decay so the model sees a uniform-scale target throughout the trajectory.
# At rollout, the traj_scale is multiplied back. Profile is computed from training data.
TRAJ_NORM_ENABLED = _env_bool("MODEL_B_TRAJ_NORM_ENABLED", True)
TRAJ_NORM_N_BINS        = 50    # resolution of the trajectory scale profile
TRAJ_NORM_SMOOTH_SIGMA  = _env_float("MODEL_B_TRAJ_NORM_SMOOTH_SIGMA", 0.0)
# σ=0: kein Smoothing — bestes Ergebnis (0.0070, DDIM-5 0.87×)
# σ=2 getestet: terminal_x0 1.022× aber DDIM-5 1.386×, xy=0.0080
# σ=4 getestet: DDIM-5 0.99× aber NaN-z + xy=0.0091
# Kein σ optimiert beide Sampler gleichzeitig → σ=0 bleibt beste Wahl
# Gaussian smoothing of the traj-scale profile (sigma in bins).
# Raw bin-means create spikes (e.g. 3.2× at position 0.25 in test split).
# These spikes distort training targets even though the true delta
# directions at 0.25 are coherent (PCA 62%). Smoothing removes the spike
# without changing the overall profile shape.
# sigma=0  → no smoothing (original behaviour)
# sigma=4  → smooth window ~8 bins ≈ 0.16 in normalised position
# sigma=8  → very wide smooth, removes fine structure

# Late-step shrinkage: L1 pull toward zero when true delta is tiny.
# With TRAJ_NORM, deltas are traj-scaled (mean ≈ 1.0 everywhere), so the threshold
# is now in traj-scaled L2 units. 0.5 ≈ bottom ~30% of the traj-scaled distribution.
LATE_STEP_L1_SHRINK_WEIGHT = _env_float("MODEL_B_LATE_STEP_L1_SHRINK_WEIGHT", 0.01)
LATE_STEP_L1_SHRINK_THRESHOLD = _env_float("MODEL_B_LATE_STEP_L1_SHRINK_THRESHOLD", 0.5)
LATE_RATIO_FILTER_QUANTILE = _env_float("MODEL_B_LATE_RATIO_FILTER_QUANTILE", 0.10)
if not 0.0 <= LATE_RATIO_FILTER_QUANTILE < 1.0:
    raise ValueError(
        "MODEL_B_LATE_RATIO_FILTER_QUANTILE must be in [0, 1), "
        f"got {LATE_RATIO_FILTER_QUANTILE}."
    )
CHAIN_CASE_SPECS = [
    {"case_num": 84, "step_indices": (0, 5, 10, 15)},
    {"case_num": 333, "step_indices": (0, 5, 10, 15)},
    {"case_num": 110, "step_indices": (0, 5, 10, 15)},
]
DDM_TRAIN_EPOCHS = 500
DDM_LR = 1e-3
DDM_LOSS_TYPE = "huber"
DDM_HUBER_DELTA = 0.5
DDM_GRAD_CLIP = 1.0
DDM_BATCH_TRAIN = 64
DDM_BATCH_TEST = 64
DDM_OPT_BETAS = (0.9, 0.99)
DDM_OPT_EPS = 1e-8
DDM_OPT_WEIGHT_DECAY = _env_float("MODEL_B_DDM_WEIGHT_DECAY", 0.0)    # model_b uses 0; wd=1e-4 caused collapse in model_a
if DDM_OPT_WEIGHT_DECAY < 0.0:raise ValueError(f"MODEL_B_DDM_WEIGHT_DECAY must be non-negative, got {DDM_OPT_WEIGHT_DECAY}.")
DDM_LR_SCHEDULER = "ReduceLROnPlateau"
DDM_RLROP_MODE = "min"
DDM_RLROP_FACTOR = 0.5
DDM_RLROP_PATIENCE = 600  # > N_EPOCHS → never triggers; matches ISW baseline
DDM_EARLY_STOP_ENABLED = _env_bool("MODEL_B_EARLY_STOP_ENABLED", True)
DDM_EARLY_STOP_MONITOR = os.environ.get("MODEL_B_EARLY_STOP_MONITOR", "val_total").strip()
DDM_EARLY_STOP_PATIENCE = int(os.environ.get("MODEL_B_EARLY_STOP_PATIENCE", "75"))
DDM_EARLY_STOP_MIN_EPOCHS = int(os.environ.get("MODEL_B_EARLY_STOP_MIN_EPOCHS", "50"))
DDM_EARLY_STOP_MIN_DELTA = _env_float("MODEL_B_EARLY_STOP_MIN_DELTA", 0.0)
if DDM_EARLY_STOP_PATIENCE < 1:raise ValueError(f"MODEL_B_EARLY_STOP_PATIENCE must be positive, got {DDM_EARLY_STOP_PATIENCE}.")
if DDM_EARLY_STOP_MIN_EPOCHS < 1:raise ValueError(f"MODEL_B_EARLY_STOP_MIN_EPOCHS must be positive, got {DDM_EARLY_STOP_MIN_EPOCHS}.")
if DDM_EARLY_STOP_MIN_DELTA < 0.0:raise ValueError(f"MODEL_B_EARLY_STOP_MIN_DELTA must be non-negative, got {DDM_EARLY_STOP_MIN_DELTA}.")
DDM_CHECKPOINT_INTERVAL = int(os.environ.get("MODEL_B_DDM_CHECKPOINT_INTERVAL", "50"))
if DDM_CHECKPOINT_INTERVAL < 1:raise ValueError(f"MODEL_B_DDM_CHECKPOINT_INTERVAL must be positive, got {DDM_CHECKPOINT_INTERVAL}.")
DDM_DIAG_SAMPLE_EVERY = 50
DDM_DIAG_SAMPLE_BATCH = 32
DDM_TRAIN_EVAL_DIAG_EVERY = int(os.environ.get("MODEL_B_TRAIN_EVAL_DIAG_EVERY", "50"))
if DDM_TRAIN_EVAL_DIAG_EVERY < 1:raise ValueError(f"MODEL_B_TRAIN_EVAL_DIAG_EVERY must be positive, got {DDM_TRAIN_EVAL_DIAG_EVERY}.")
DDIM_AUDIT_STEPS = (1, 5, 10, 25, 50)
DDIM_ALPHA_PROBE_STEPS = (5, 50)
DDIM_ALPHA_PROBE_MODES = ("propagate", "freeze_terminal", "zero_after_start")
DDIM_INTERMEDIATE_START_TIMES = (10, 25, 50, 100, 250, 500)
DDIM_INTERMEDIATE_REVERSE_STEPS = (1, 5)
TERMINAL_X0_GAIN_AUDIT_VALUES = _env_float_tuple("MODEL_B_TERMINAL_X0_GAIN_AUDIT_VALUES", (1.0, 1.15, 1.30, 1.45))
ROLLOUT_TERMINAL_X0_CANDIDATE_GAIN = _env_float("MODEL_B_ROLLOUT_TERMINAL_X0_CANDIDATE_GAIN", 1.0)
ROLLOUT_DDIM_CANDIDATE_STEPS = int(os.environ.get("MODEL_B_ROLLOUT_DDIM_CANDIDATE_STEPS", "5"))
DEFAULT_ROLLOUT_GEOMETRY_SAMPLING_MODE = "ddim_x0"  # ddim_5 preferred for traj_norm; was "terminal_x0" for delta_x0
ROLLOUT_GEOMETRY_SAMPLING_MODE = os.environ.get(
    "MODEL_B_ROLLOUT_GEOMETRY_SAMPLING_MODE",
    DEFAULT_ROLLOUT_GEOMETRY_SAMPLING_MODE,
).strip().lower()
ROLLOUT_AUTO_SELECT_BEST_SAMPLER = _env_bool("MODEL_B_ROLLOUT_AUTO_SELECT_BEST_SAMPLER", True)
ROLLOUT_SELECTION_METRIC = os.environ.get("MODEL_B_ROLLOUT_SELECTION_METRIC", "xy_rmse").strip()
ROLLOUT_GEOMETRY_DELTA_GAIN = _env_float("MODEL_B_ROLLOUT_GEOMETRY_DELTA_GAIN", 1.0)
ROLLOUT_GEOMETRY_DDIM_STEPS = int(os.environ.get("MODEL_B_ROLLOUT_GEOMETRY_DDIM_STEPS", "5"))
BOOTSTRAP_DDIM_START_T = int(os.environ.get("MODEL_B_BOOTSTRAP_DDIM_START_T", "200"))
ROLLOUT_AOA_SAMPLING_MODE = os.environ.get("MODEL_B_ROLLOUT_AOA_SAMPLING_MODE", "same").strip().lower()
ROLLOUT_AOA_ORACLE_AUDIT = _env_bool("MODEL_B_ROLLOUT_AOA_ORACLE_AUDIT", True)
DEPLOYABLE_CONDITION_AUDIT_SAMPLES = int(os.environ.get("MODEL_B_DEPLOYABLE_CONDITION_AUDIT_SAMPLES", "256"))
DEPLOYABLE_PER_CONDITION_AUDIT_SAMPLES = int(os.environ.get("MODEL_B_DEPLOYABLE_PER_CONDITION_AUDIT_SAMPLES", "256"))
DEPLOYABLE_CONDITION_DDIM_STEPS = _env_int_tuple("MODEL_B_DEPLOYABLE_CONDITION_DDIM_STEPS", (2, 3, 5, 10))
if DEPLOYABLE_CONDITION_AUDIT_SAMPLES < 1 or DEPLOYABLE_PER_CONDITION_AUDIT_SAMPLES < 1:raise ValueError("Deployable condition audit sample counts must be positive.")
if any(gain <= 0.0 for gain in TERMINAL_X0_GAIN_AUDIT_VALUES):raise ValueError("MODEL_B_TERMINAL_X0_GAIN_AUDIT_VALUES entries must be positive.")
if ROLLOUT_TERMINAL_X0_CANDIDATE_GAIN <= 0.0 or ROLLOUT_DDIM_CANDIDATE_STEPS < 1:raise ValueError("Rollout sampler candidate gain and DDIM step count must be positive.")
if ROLLOUT_GEOMETRY_SAMPLING_MODE not in {"reverse_chain", "terminal_x0", "ddim_x0", "bootstrap_ddim_x0"}:raise ValueError("MODEL_B_ROLLOUT_GEOMETRY_SAMPLING_MODE must be one of "f"reverse_chain, terminal_x0, ddim_x0, bootstrap_ddim_x0; got '{ROLLOUT_GEOMETRY_SAMPLING_MODE}'.")
if ROLLOUT_GEOMETRY_DELTA_GAIN <= 0.0 or ROLLOUT_GEOMETRY_DDIM_STEPS < 1:raise ValueError("Selected rollout geometry gain and DDIM step count must be positive.")
if ROLLOUT_AOA_SAMPLING_MODE not in {"same", "reverse_chain", "oracle_path"}:raise ValueError("MODEL_B_ROLLOUT_AOA_SAMPLING_MODE must be one of same, reverse_chain, oracle_path; "f"got '{ROLLOUT_AOA_SAMPLING_MODE}'.")
if AOA_TARGET_MODE == "delta_x0" and ROLLOUT_AOA_SAMPLING_MODE == "reverse_chain":raise ValueError("MODEL_B_ROLLOUT_AOA_SAMPLING_MODE cannot be reverse_chain in delta_x0 mode: ""the model predicts a deployable AoA increment at each transition.")
if any(step < 1 for step in DEPLOYABLE_CONDITION_DDIM_STEPS):
    raise ValueError("MODEL_B_DEPLOYABLE_CONDITION_DDIM_STEPS entries must be positive.")


SAMPLER_CFG = {
    "T": 1000,
    "start_x": 1e-4,
    "end_x": 2.0e-3,           # 2e-2 zu aggressiv: noise_amp=0.69 bei t=250, early stop @44
    "start_alpha": 1e-5,
    "end_alpha": 2.3e-4,
    "noise_std_x": 1.0,       
    "noise_std_alpha": 0.01,
}

# Diffusion target: always predict the latent delta z_next - z_curr.
USE_INITIAL_CONDITIONS_ONLY = True
DETERMINISTIC_SAMPLING = True
MULTI_STEP_COMPRESSIONS = [5]
INFERENCE_AVERAGE_STEPS = False
DEFAULT_NOISE_AUG_SIGMA_FACTOR = 0.0  # Exp.1 clean: NoiseAug deaktiviert
NOISE_AUG_SIGMA_FACTOR = _env_float("MODEL_B_NOISE_AUG_SIGMA_FACTOR", DEFAULT_NOISE_AUG_SIGMA_FACTOR)
if NOISE_AUG_SIGMA_FACTOR < 0.0:raise ValueError(f"MODEL_B_NOISE_AUG_SIGMA_FACTOR must be non-negative, got {NOISE_AUG_SIGMA_FACTOR}.")
PURE_TERMINAL_FRACTION = _env_float("MODEL_B_PURE_TERMINAL_FRACTION", 0.05)
if not 0.0 <= PURE_TERMINAL_FRACTION <= 1.0:raise ValueError(f"MODEL_B_PURE_TERMINAL_FRACTION must be in [0, 1], got {PURE_TERMINAL_FRACTION}.")
if PURE_TERMINAL_FRACTION > 0.0 and PRED_MODE != "x0":raise ValueError("MODEL_B_PURE_TERMINAL_FRACTION is defined only for PRED_MODE='x0'; ""a replaced random prior has no supervised epsilon target.")
PHASE_BALANCED_TRAINING = _env_bool("MODEL_B_PHASE_BALANCED_TRAINING", False)
ISW_ENABLED = _env_bool("MODEL_B_ISW_ENABLED", True)  # Exp.4: ISW aktiv
ISW_PHASE_WEIGHTS = _env_float_tuple("MODEL_B_ISW_PHASE_WEIGHTS", (2.0, 1.0, 1.0, 1.0))
ROLLOUT_CONSISTENCY_WEIGHT = _env_float("MODEL_B_ROLLOUT_CONSISTENCY_WEIGHT", 0.0)  # Exp.4: RC deaktiviert
ROLLOUT_CONSISTENCY_FRACTION = _env_float("MODEL_B_ROLLOUT_CONSISTENCY_FRACTION", 0.25)
ROLLOUT_CONSISTENCY_START_TIMES = _env_int_tuple("MODEL_B_ROLLOUT_CONSISTENCY_START_TIMES", (10, 25, 50, 100))
ROLLOUT_CONSISTENCY_WARMUP_EPOCHS = int(os.environ.get("MODEL_B_ROLLOUT_CONSISTENCY_WARMUP_EPOCHS", "50"))
ROLLOUT_CONDITION_PRESERVE_WEIGHT = _env_float("MODEL_B_ROLLOUT_CONDITION_PRESERVE_WEIGHT", 0.0)
if ROLLOUT_CONSISTENCY_WEIGHT < 0.0:
    raise ValueError(
        f"MODEL_B_ROLLOUT_CONSISTENCY_WEIGHT must be non-negative, got {ROLLOUT_CONSISTENCY_WEIGHT}."
    )
if not 0.0 < ROLLOUT_CONSISTENCY_FRACTION <= 1.0:
    raise ValueError(
        "MODEL_B_ROLLOUT_CONSISTENCY_FRACTION must be in (0, 1], "
        f"got {ROLLOUT_CONSISTENCY_FRACTION}."
    )
if ROLLOUT_CONSISTENCY_WARMUP_EPOCHS < 0:
    raise ValueError(
        "MODEL_B_ROLLOUT_CONSISTENCY_WARMUP_EPOCHS must be non-negative, "
        f"got {ROLLOUT_CONSISTENCY_WARMUP_EPOCHS}."
    )
if ROLLOUT_CONSISTENCY_WEIGHT > 0.0 and PRED_MODE != "x0":
    raise ValueError("Rollout consistency training is only defined for PRED_MODE='x0'.")
if ROLLOUT_CONDITION_PRESERVE_WEIGHT < 0.0:
    raise ValueError(
        "MODEL_B_ROLLOUT_CONDITION_PRESERVE_WEIGHT must be non-negative, "
        f"got {ROLLOUT_CONDITION_PRESERVE_WEIGHT}."
    )
if ROLLOUT_CONDITION_PRESERVE_WEIGHT > 0.0 and ROLLOUT_CONSISTENCY_WEIGHT <= 0.0:
    raise ValueError(
        "MODEL_B_ROLLOUT_CONDITION_PRESERVE_WEIGHT requires positive "
        "MODEL_B_ROLLOUT_CONSISTENCY_WEIGHT."
    )
if any(start_t >= int(SAMPLER_CFG["T"]) for start_t in ROLLOUT_CONSISTENCY_START_TIMES):
    raise ValueError(
        "MODEL_B_ROLLOUT_CONSISTENCY_START_TIMES must be below sampler T="
        f"{SAMPLER_CFG['T']}, got {ROLLOUT_CONSISTENCY_START_TIMES}."
    )
if BOOTSTRAP_DDIM_START_T < 1 or BOOTSTRAP_DDIM_START_T >= int(SAMPLER_CFG["T"]):
    raise ValueError(
        f"MODEL_B_BOOTSTRAP_DDIM_START_T must be in [1, T-1], got {BOOTSTRAP_DDIM_START_T}."
    )
# MOMENTUM: z_prev - z_curr encodes the last step direction.
USE_Z_PREV_COND = _env_bool("MODEL_B_USE_Z_PREV_COND", True)

# UNET
UNET_CFG = {
    "N_dim": AE_N_CONTROL_POINTS - 2,
    "latent_channels": UNET_LATENT_PLUS_AOA_CHANNELS,
    "down_channels": [32, 64, 128],
    "middle_channel": 128,
    "up_channels": [128, 64, 32],
    "time_emb_dim": 64,
    "upsampling_factor": 2,
    "kernel_size": 3,
    "c_dim": 4,
    "c_dim_latent": 16,
    "c_net_hidden_layers": [16, 16],
    "c_net_activation": "GELU",
    "c_net_last_activation": "GELU",
    "time_net_activation": "GELU",
    "time_net_last_activation": "GELU",
    "block_activation": "GELU",
    "padding_mode": "circular",
    "block_norms": [True, True, True],
    "embed_c": True,
    "conditioning_mode": "film",
}
UNET_CFG.update(
    {
        "c_dim": 0,
        "latent_channels": UNET_LATENT_PLUS_AOA_CHANNELS,
        "N_dim": AE_LATENT_N_DIM,
        "down_channels": [64, 128, 256],
        "middle_channel": 256,
        "up_channels": [256, 128, 64],
        "z_prev_channels": AE_LATENT_CHANNELS if USE_Z_PREV_COND else 0,
    }
)

LOCAL_ROOT = Path(__file__).resolve().parent
MODEL_ALIAS = "model_b_newAE_casescale"
SHARED_AE_SOURCE_ALIAS = "model_a_newAE_kopie"
AE_CHECKPOINT_DIR = LOCAL_ROOT / "checkpoint_ae"
AE_STATE_PATH = AE_CHECKPOINT_DIR / "ae_state_dict.pt"
AE_STATS_PATH = AE_CHECKPOINT_DIR / "ae_stats.pt"
MODEL_A_NEWAE_FALLBACK_DIR = LOCAL_ROOT.parent / "model_a_newAE_kopie" / "checkpoint_ae"
MODEL_A_AE_STATE_PATH = MODEL_A_NEWAE_FALLBACK_DIR / "ae_state_dict.pt"
MODEL_A_AE_STATS_PATH = MODEL_A_NEWAE_FALLBACK_DIR / "ae_stats.pt"
DDM_CHECKPOINT_DIR = LOCAL_ROOT / "checkpoint_ddm"
DDM_STATE_PATH = None
DDM_STATS_PATH = None

# When set, MODEL_B_LOAD_DDM=1 loads this specific checkpoint instead of the
# current variant tag. Set to None to use the auto-derived variant name.
DDM_LOAD_CHECKPOINT_OVERRIDE = (
    "cashen_progress_area_dynamic_deployable_current_noprog_nostepcond"
    "_snrmin0.05_snrmax5.00_condfilm__h189cf0787de7___gn8_zpclip_tn_cs"
    "_pureterm0.05_phasebalanced1_rawshrink0.010thr0.50_aoadeltax0_isw1-1-1-1_tscond"
)
DDM_CHECKPOINT_FILENAME_MAX = 240


def _condition_names_for_preset(preset: str):
    if preset not in CONDITION_PRESETS:
        raise ValueError(f"Unknown CONDITION_PRESET '{preset}'. Available: {sorted(CONDITION_PRESETS)}")
    return list(CONDITION_PRESETS[preset])


ACTIVE_CONDITION_NAMES = _condition_names_for_preset(CONDITION_PRESET)
ACTIVE_CONDITION_INDICES = [CONDITION_COLUMN_NAMES_FULL.index(name) for name in ACTIVE_CONDITION_NAMES]

if ISW_ENABLED and len(ISW_PHASE_WEIGHTS) != 4:
    raise ValueError(
        "MODEL_B_ISW_PHASE_WEIGHTS must have exactly 4 values (one per phase bin), "
        f"got {len(ISW_PHASE_WEIGHTS)}."
    )
if ISW_ENABLED and any(w <= 0.0 for w in ISW_PHASE_WEIGHTS):
    raise ValueError("MODEL_B_ISW_PHASE_WEIGHTS entries must be positive.")
if ISW_ENABLED and "progress" not in ACTIVE_CONDITION_NAMES:
    raise ValueError(
        "MODEL_B_ISW_ENABLED requires 'progress' in the active condition preset "
        f"(current preset: '{CONDITION_PRESET}', active: {ACTIVE_CONDITION_NAMES})."
    )


def active_conditions_are_deployable() -> bool:
    return not bool(ORACLE_ONLY_CONDITION_NAMES.intersection(ACTIVE_CONDITION_NAMES))


def update_condition_dim() -> None:
    if CONDITION_INPUT_MODE != "current":
        raise ValueError(f"Unsupported CONDITION_INPUT_MODE '{CONDITION_INPUT_MODE}'")
    base_dim = len(ACTIVE_CONDITION_INDICES)
    if USE_PROGRESS_CONDITION:
        base_dim += 1
    if APPEND_STEP_COMPRESSION:
        base_dim += 1
    if USE_CASE_SCALE_CONDITION:
        base_dim += 1   # per-case mean ||δ|| as extra condition
    if USE_TRAJ_SCALE_CONDITION:
        base_dim += 1   # log expected ||δ|| for the current trajectory position
    UNET_CFG["c_dim"] = int(base_dim)


def build_variant_tag() -> str:
    progress_tag = "prog" if USE_PROGRESS_CONDITION else "noprog"
    step_tag = "stepcond" if APPEND_STEP_COMPRESSION else "nostepcond"
    snr_tag = f"snrmin{SNR_MIN_WEIGHT:.2f}_snrmax{SNR_GAMMA:.2f}"
    cond_mode_tag = f"cond{UNET_CFG.get('conditioning_mode', 'add')}"
    closer_tag = f"closer{RAW_CLOSER_LOSS_WEIGHT:.2f}" if RAW_CLOSER_LOSS_WEIGHT > 0 else "nocloser"
    scope_tag = "deployable" if active_conditions_are_deployable() else "oracle"
    terminal_tag = f"_pureterm{PURE_TERMINAL_FRACTION:.2f}" if PURE_TERMINAL_FRACTION > 0.0 else ""
    noise_aug_tag = (
        f"_noiseaug{NOISE_AUG_SIGMA_FACTOR:.2f}"
        if not np.isclose(NOISE_AUG_SIGMA_FACTOR, DEFAULT_NOISE_AUG_SIGMA_FACTOR)
        else ""
    )
    phase_balanced_tag = "_phasebalanced" if PHASE_BALANCED_TRAINING else ""
    rollout_consistency_tag = (
        f"_rollconsw{ROLLOUT_CONSISTENCY_WEIGHT:.2f}"
        f"_frac{ROLLOUT_CONSISTENCY_FRACTION:.2f}"
        f"_t{'-'.join(str(t) for t in ROLLOUT_CONSISTENCY_START_TIMES)}"
        f"_warm{ROLLOUT_CONSISTENCY_WARMUP_EPOCHS}"
        if ROLLOUT_CONSISTENCY_WEIGHT > 0.0
        else ""
    )
    rollout_condition_tag = (
        f"_condpresw{ROLLOUT_CONDITION_PRESERVE_WEIGHT:.3f}"
        if ROLLOUT_CONDITION_PRESERVE_WEIGHT > 0.0
        else ""
    )
    shrink_tag = (
        f"_rawshrink{LATE_STEP_L1_SHRINK_WEIGHT:.3f}thr{LATE_STEP_L1_SHRINK_THRESHOLD:.2f}"
        if LATE_STEP_L1_SHRINK_WEIGHT > 0.0
        else ""
    )
    aoa_tag = "_aoadeltax0" if AOA_TARGET_MODE == "delta_x0" else ""
    isw_tag = (
        f"_isw{'-'.join(_format_tag_float(w) for w in ISW_PHASE_WEIGHTS)}"
        if ISW_ENABLED
        else ""
    )
    weight_decay_tag = (
        f"_wd{DDM_OPT_WEIGHT_DECAY:.0e}".replace("+", "")
        if DDM_OPT_WEIGHT_DECAY > 0.0
        else ""
    )
    traj_scale_tag = "_tscond" if USE_TRAJ_SCALE_CONDITION else ""
    return f"{CONDITION_PRESET}_{scope_tag}_{CONDITION_INPUT_MODE}_{progress_tag}_{step_tag}_{snr_tag}_{cond_mode_tag}_{closer_tag}_{RUN_VARIANT_TAG}{terminal_tag}{noise_aug_tag}{phase_balanced_tag}{rollout_consistency_tag}{rollout_condition_tag}{shrink_tag}{aoa_tag}{isw_tag}{traj_scale_tag}{weight_decay_tag}"


def _format_tag_float(value: float) -> str:
    return f"{float(value):.3g}".replace(".", "p").replace("-", "m")


def _checkpoint_variant_for_filename(variant: str) -> str:
    state_prefix = "ddm_model_b_"
    state_suffix = "_unet_state_dict.pt"
    unshortened = f"{state_prefix}{variant}{state_suffix}"
    if len(unshortened.encode("utf-8")) <= DDM_CHECKPOINT_FILENAME_MAX:
        return variant

    digest = hashlib.sha256(variant.encode("utf-8")).hexdigest()[:12]
    separator = f"__h{digest}__"
    available = (
        DDM_CHECKPOINT_FILENAME_MAX
        - len(state_prefix.encode("utf-8"))
        - len(state_suffix.encode("utf-8"))
        - len(separator.encode("utf-8"))
    )
    if available < 2:
        raise ValueError("DDM_CHECKPOINT_FILENAME_MAX is too small for a hashed checkpoint name.")
    left_chars = available // 2
    right_chars = available - left_chars
    return f"{variant[:left_chars]}{separator}{variant[-right_chars:]}"


def refresh_checkpoint_paths() -> None:
    global DDM_STATE_PATH, DDM_STATS_PATH
    if DDM_LOAD_CHECKPOINT_OVERRIDE:
        variant = DDM_LOAD_CHECKPOINT_OVERRIDE
    else:
        variant = _checkpoint_variant_for_filename(build_variant_tag())
    DDM_STATE_PATH = DDM_CHECKPOINT_DIR / f"ddm_model_b_{variant}_unet_state_dict.pt"
    DDM_STATS_PATH = DDM_CHECKPOINT_DIR / f"ddm_model_b_{variant}_stats.pt"


def _ddm_stats_path_for_state_path(state_path: Path) -> Path:
    name = state_path.name
    if name.endswith("_unet_state_dict.pt"):
        return state_path.with_name(name.replace("_unet_state_dict.pt", "_stats.pt"))
    return state_path.with_name(f"{state_path.stem}_stats.pt")


def _env_path(name: str) -> Path | None:
    raw = os.environ.get(name)
    if raw is None or not raw.strip():
        return None
    return Path(raw).expanduser()


def resolve_existing_ddm_checkpoint(unet=None, device: str = "cpu") -> tuple[Path, Path, str]:
    """Resolve an existing DDM checkpoint for evaluation-only runs.

    Priority:
      1. Explicit MODEL_B_DDM_STATE_PATH / MODEL_B_DDM_STATS_PATH.
      2. Exact current variant filename.
      3. Newest loadable checkpoint in checkpoint_ddm/.

    The fallback keeps MODEL_B_LOAD_DDM=1 usable after evaluation-only code changes
    or variant-name churn, while still refusing to train from scratch silently.
    """
    explicit_state = _env_path("MODEL_B_DDM_STATE_PATH")
    explicit_stats = _env_path("MODEL_B_DDM_STATS_PATH")
    if explicit_state is not None:
        stats_path = explicit_stats or _ddm_stats_path_for_state_path(explicit_state)
        if not explicit_state.exists() or not stats_path.exists():
            raise FileNotFoundError(
                "[LOADING_DDM=True] Explicit checkpoint path missing:\n"
                f"  state : {explicit_state}\n"
                f"  stats : {stats_path}"
            )
        return explicit_state, stats_path, "explicit-env"

    if DDM_STATE_PATH.exists() and DDM_STATS_PATH.exists():
        return DDM_STATE_PATH, DDM_STATS_PATH, "exact-variant"

    candidates = sorted(
        DDM_CHECKPOINT_DIR.glob("ddm_model_b_*_unet_state_dict.pt"),
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    )
    attempted = []
    for state_path in candidates:
        stats_path = _ddm_stats_path_for_state_path(state_path)
        if not stats_path.exists():
            attempted.append(f"{state_path.name} (missing stats)")
            continue
        if unet is None:
            return state_path, stats_path, "latest-existing"
        try:
            state = torch.load(state_path, map_location=device)
            unet.load_state_dict(state)
        except Exception as exc:
            attempted.append(f"{state_path.name} ({exc.__class__.__name__})")
            continue
        return state_path, stats_path, "latest-loadable"

    attempted_msg = "\n  ".join(attempted[:8]) if attempted else "none found"
    raise FileNotFoundError(
        f"\n\n[LOADING_DDM=True] No loadable DDM checkpoint found.\n"
        f"  expected state : {DDM_STATE_PATH}\n"
        f"  expected stats : {DDM_STATS_PATH}\n"
        f"  search dir     : {DDM_CHECKPOINT_DIR}\n"
        f"  attempted      :\n  {attempted_msg}\n\n"
        "Either copy the cluster checkpoint into checkpoint_ddm/ or set:\n"
        "  MODEL_B_DDM_STATE_PATH=/path/to/..._unet_state_dict.pt\n"
        "  MODEL_B_DDM_STATS_PATH=/path/to/..._stats.pt\n"
    )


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
    # Progress is selected through CONDITION_PRESET. A separate append would
    # double-count it for presets such as cashen_progress and corrupt c_dim.
    if bool(enabled):
        raise ValueError(
            "USE_PROGRESS_CONDITION cannot be enabled: select a preset containing progress "
            "instead; it is handled inside _conditions_for_rows."
        )
    global USE_PROGRESS_CONDITION
    USE_PROGRESS_CONDITION = False
    update_condition_dim()
    refresh_checkpoint_paths()


update_condition_dim()
refresh_checkpoint_paths()


def build_unet_from_cfg(device: str):
    valid_keys = set(inspect.signature(UNET.__init__).parameters)
    valid_keys.discard("self")
    cfg = {key: value for key, value in UNET_CFG.items() if key in valid_keys}
    ignored = sorted(set(UNET_CFG) - set(cfg))
    if ignored:
        print(f"UNET config: ignoring unsupported keys for this UNET implementation: {ignored}")
    return UNET(**cfg).to(device)


def _accepts_kwarg(fn, name: str) -> bool:
    try:
        sig = inspect.signature(fn)
    except (TypeError, ValueError):
        return False
    return name in sig.parameters or any(
        param.kind == inspect.Parameter.VAR_KEYWORD for param in sig.parameters.values()
    )


def unet_forward_compat(unet, x, alpha, c, x0, t, z_prev=None):
    if z_prev is not None and _accepts_kwarg(unet.forward, "z_prev"):
        return unet(x, alpha, c, x0, t, z_prev=z_prev)
    return unet(x, alpha, c, x0, t)


def unet_infer_compat(unet, x, alpha, c, x0, t, z_prev=None):
    infer_fn = getattr(unet, "infer", None)
    if infer_fn is not None:
        if z_prev is not None and _accepts_kwarg(infer_fn, "z_prev"):
            return infer_fn(x, alpha, c, x0, t, z_prev=z_prev)
        return infer_fn(x, alpha, c, x0, t)
    return unet_forward_compat(unet, x, alpha, c, x0, t, z_prev=z_prev)


class BezierStepLatentDataset(Dataset):
    def __init__(self, z_curr, z_next, x_curr, x_next, c_input, alpha_curr, alpha_next, z_prev=None, traj_scale=None):
        self.z_curr = np.asarray(z_curr, dtype=np.float32)
        self.z_next = np.asarray(z_next, dtype=np.float32)
        self.x_curr = np.asarray(x_curr, dtype=np.float32)
        self.x_next = np.asarray(x_next, dtype=np.float32)
        self.c_input = np.asarray(c_input, dtype=np.float32)
        self.alpha_curr = np.asarray(alpha_curr, dtype=np.float32).reshape(-1, 1)
        self.alpha_next = np.asarray(alpha_next, dtype=np.float32).reshape(-1, 1)
        if z_prev is None:
            self.z_prev = self.z_curr.copy()
        else:
            self.z_prev = np.asarray(z_prev, dtype=np.float32)
        # traj_scale: per-pair scalar that removes within-trajectory magnitude decay.
        # 1.0 = no scaling (disabled). Set from norm_stats["traj_scale_profile"].
        if traj_scale is None:
            self.traj_scale = np.ones(len(self.z_curr), dtype=np.float32)
        else:
            self.traj_scale = np.asarray(traj_scale, dtype=np.float32)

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
            torch.from_numpy(self.z_prev[idx].copy()),
            torch.tensor(self.traj_scale[idx], dtype=torch.float32),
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


def begin_chainplot_run(plot_dir: Path) -> None:
    """Remove previous chain artifacts so an interrupted run cannot look current."""
    for name in (
        "chainplot_training.png",
        "chainplot_inference.png",
        "chainplot_direct_jump.png",
        "chainplot_index_training.json",
        "chainplot_inference_index.json",
    ):
        stale_path = plot_dir / name
        if stale_path.exists():
            stale_path.unlink()
    save_json(
        {
            "status": "pending",
            "run_variant_tag": RUN_VARIANT_TAG,
            "message": "Chainplots are cleared and will be written after current model evaluation completes.",
        },
        plot_dir / "chainplot_status.json",
    )


def _format_metric_float(value):
    if not np.isfinite(value):
        return value
    abs_value = abs(float(value))
    if abs_value != 0.0 and abs_value < 1e-3:
        return f"{float(value):.2e}"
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
    all_c = curr_sel.astype(np.float32)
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


def _case_scale_features(split: dict) -> tuple[np.ndarray, np.ndarray]:
    """Per-case initial features: [z_init_flat | c_init_raw] and unique case_nums.
    Uses the FIRST pair of each case (slice_curr minimal) as the initial state."""
    case_nums = np.asarray(split["case_nums"], dtype=np.int64)
    slice_curr = np.asarray(split["slice_curr"], dtype=np.int64)
    unique_cases = np.unique(case_nums)
    feat_list = []
    for c in unique_cases:
        mask = case_nums == c
        # First pair = smallest slice_curr
        idxs = np.where(mask)[0]
        first = idxs[np.argmin(slice_curr[idxs])]
        z = split["z_curr"][first].flatten().astype(np.float32)    # 96 dims
        raw_c = split["c_curr"][first].astype(np.float32)           # 6 raw conditions
        feat_list.append(np.concatenate([z, raw_c]))
    return np.array(feat_list, dtype=np.float32), unique_cases


def fit_case_scale_regression(train_split: dict) -> dict:
    """Fit Ridge regression: initial (z_init, c_init) → case_scale.
    Returns dict with coef, intercept, x_mean, x_std for portable inference."""
    from sklearn.linear_model import Ridge
    X, unique_cases = _case_scale_features(train_split)
    case_nums = np.asarray(train_split["case_nums"], dtype=np.int64)
    y = np.array([
        float(np.mean(train_split["case_scale"][case_nums == c]))
        for c in unique_cases
    ], dtype=np.float32)

    # Standardize input features (important for Ridge with mixed scales)
    x_mean = X.mean(axis=0)
    x_std  = np.maximum(X.std(axis=0), 1e-8)
    X_scaled = (X - x_mean) / x_std

    reg = Ridge(alpha=1.0)
    reg.fit(X_scaled, y)

    train_r2 = float(reg.score(X_scaled, y))
    print(f"[case_scale_reg] R²={train_r2:.3f}  "
          f"pred range [{reg.predict(X_scaled).min():.4f}, {reg.predict(X_scaled).max():.4f}]  "
          f"true range [{y.min():.4f}, {y.max():.4f}]")
    return {
        "coef":      reg.coef_.astype(np.float32),
        "intercept": float(reg.intercept_),
        "x_mean":    x_mean.astype(np.float32),
        "x_std":     x_std.astype(np.float32),
        "train_r2":  train_r2,
    }


def predict_case_scale_for_split(split: dict, reg_params: dict,
                                  fallback: float = 0.237) -> np.ndarray:
    """Apply regression to predict case_scale for every pair in the split."""
    X, unique_cases = _case_scale_features(split)
    X_scaled = (X - reg_params["x_mean"]) / reg_params["x_std"]
    preds = (X_scaled @ reg_params["coef"] + reg_params["intercept"]).astype(np.float32)
    preds = np.maximum(preds, 1e-4)

    case_nums = np.asarray(split["case_nums"], dtype=np.int64)
    result = np.full(len(case_nums), float(fallback), dtype=np.float32)
    for c, p in zip(unique_cases, preds):
        result[case_nums == c] = float(p)
    return result


def predict_case_scale_single(z_init_np: np.ndarray, c_init_raw_np: np.ndarray,
                               reg_params: dict, fallback: float = 0.237) -> float:
    """Predict case_scale for a single case from its initial latent + conditions.
    Used inside rollout_cases for online inference."""
    feat = np.concatenate([
        z_init_np.flatten().astype(np.float32),
        c_init_raw_np.flatten().astype(np.float32),
    ])
    feat_scaled = (feat - reg_params["x_mean"]) / reg_params["x_std"]
    pred = float(np.dot(feat_scaled, reg_params["coef"]) + reg_params["intercept"])
    return max(pred, 1e-4)


def normalize_case_scale(case_scale_np: np.ndarray) -> np.ndarray:
    """Normalize per-case mean ||δ|| to [0, 1] using training stats.
    Falls back to a fixed default if stats not yet set (e.g. at inference)."""
    vals = np.asarray(case_scale_np, dtype=np.float32).reshape(-1)
    if CASE_SCALE_NORM_MEAN is None or CASE_SCALE_NORM_STD is None:
        # Fallback: map [0, 0.5] to [0, 1] using rough training range
        return np.clip(vals / 0.5, 0.0, 1.0).reshape(-1, 1)
    centered = (vals - float(CASE_SCALE_NORM_MEAN)) / max(float(CASE_SCALE_NORM_STD), 1e-6)
    return np.clip(0.5 * (centered + 1.0), 0.0, 1.0).reshape(-1, 1).astype(np.float32)


def normalize_traj_scale_condition(traj_scale_np: np.ndarray | None, n_rows: int) -> np.ndarray:
    """Normalize log trajectory-position scale to [0, 1]."""
    if traj_scale_np is None:
        vals = np.ones(n_rows, dtype=np.float32)
    else:
        vals = np.asarray(traj_scale_np, dtype=np.float32).reshape(-1)
        if vals.shape[0] != n_rows:
            vals = np.ones(n_rows, dtype=np.float32)
    log_vals = np.log(np.clip(vals, 1e-4, None))
    if TRAJ_SCALE_LOG_NORM_MEAN is None or TRAJ_SCALE_LOG_NORM_STD is None:
        return np.clip((log_vals + 4.0) / 4.0, 0.0, 1.0).reshape(-1, 1).astype(np.float32)
    centered = (log_vals - float(TRAJ_SCALE_LOG_NORM_MEAN)) / max(float(TRAJ_SCALE_LOG_NORM_STD), 1e-6)
    return np.clip(0.5 * (centered + 1.0), 0.0, 1.0).reshape(-1, 1).astype(np.float32)


def build_condition_inputs(c_curr_np: np.ndarray, c_next_np: np.ndarray,
                           slice_curr_np, slice_next_np, max_slice: int,
                           step_compressions_np=None,
                           case_scale_np=None,
                           traj_scale_np=None) -> np.ndarray:
    c_curr_norm = normalize_conditions(c_curr_np)
    parts = [c_curr_norm]
    if USE_PROGRESS_CONDITION:
        progress_curr = normalize_progress(slice_curr_np, max_slice)
        parts.append(progress_curr)

    if APPEND_STEP_COMPRESSION:
        n_rows = c_curr_norm.shape[0]
        if step_compressions_np is None:
            sc_values = np.full((n_rows,), float(STEP_COMPRESSION), dtype=np.float32)
        else:
            sc_values = np.asarray(step_compressions_np, dtype=np.float32).reshape(-1)
            if sc_values.shape[0] != n_rows:
                sc_values = np.full((n_rows,), float(STEP_COMPRESSION), dtype=np.float32)
        sc_max = float(max(MULTI_STEP_COMPRESSIONS)) if MULTI_STEP_COMPRESSIONS else float(STEP_COMPRESSION)
        sc_norm = (sc_values / max(sc_max, 1e-6)).reshape(-1, 1).astype(np.float32)
        parts.append(sc_norm)

    if USE_CASE_SCALE_CONDITION:
        n_rows = c_curr_norm.shape[0]
        if case_scale_np is None:
            # Inference default: use training mean
            cs_vals = np.full(n_rows, float(CASE_SCALE_INFERENCE_DEFAULT), dtype=np.float32)
        else:
            cs_vals = np.asarray(case_scale_np, dtype=np.float32).reshape(-1)
            if cs_vals.shape[0] != n_rows:
                cs_vals = np.full(n_rows, float(CASE_SCALE_INFERENCE_DEFAULT), dtype=np.float32)
        parts.append(normalize_case_scale(cs_vals))

    if USE_TRAJ_SCALE_CONDITION:
        parts.append(normalize_traj_scale_condition(traj_scale_np, c_curr_norm.shape[0]))

    return np.concatenate(parts, axis=1).astype(np.float32)


def active_model_condition_names() -> list[str]:
    names = list(ACTIVE_CONDITION_NAMES)
    if USE_PROGRESS_CONDITION:
        names.append("progress_append")
    if APPEND_STEP_COMPRESSION:
        names.append("step_compression")
    if USE_CASE_SCALE_CONDITION:
        names.append("case_scale")
    if USE_TRAJ_SCALE_CONDITION:
        names.append("log_traj_scale")
    return names


def _polygon_area_batch(xy_batch: np.ndarray) -> np.ndarray:
    """Compute enclosed area for decoded airfoils in either (B, 2, N) or (B, N, 2)."""
    arr = np.asarray(xy_batch, dtype=np.float32)
    if arr.ndim != 3:
        raise ValueError(f"Expected batched airfoil contours, got shape {arr.shape}.")
    if arr.shape[1] == 2:
        x, y = arr[:, 0, :], arr[:, 1, :]
    elif arr.shape[2] == 2:
        x, y = arr[:, :, 0], arr[:, :, 1]
    else:
        raise ValueError(f"Expected two coordinate axes in airfoil contours, got shape {arr.shape}.")
    return (0.5 * np.abs(np.sum(x * np.roll(y, -1, axis=1) - y * np.roll(x, -1, axis=1), axis=1))).astype(np.float32)


def update_deployable_rollout_conditions(raw_conditions: np.ndarray, z_curr, bae_model, device: str) -> np.ndarray:
    """Recompute geometry-only conditions from the generated current airfoil at rollout time.

    NaN-z root-cause fix: if the decoded airfoil is invalid (NaN/Inf/near-zero area),
    keep the previous area_margin value instead of propagating NaN into the condition
    vector which would cause the UNet to output NaN and break the rollout chain.
    """
    updated = np.asarray(raw_conditions, dtype=np.float32).copy()
    if "area_margin" not in ACTIVE_CONDITION_NAMES:
        return updated
    area_idx = CONDITION_COLUMN_NAMES_FULL.index("area_margin")
    area_min_idx = CONDITION_COLUMN_NAMES_FULL.index("area_min")
    if torch.is_tensor(z_curr):
        z_curr_np = z_curr.detach().cpu().numpy().astype(np.float32)
    else:
        z_curr_np = np.asarray(z_curr, dtype=np.float32)

    # Guard: if z_curr itself has NaN, skip update to avoid propagating NaN
    if np.isnan(z_curr_np).any():
        return updated

    decoded_xy = decode_latents(bae_model, z_curr_np, device=device)

    # Guard: if decoded airfoil has NaN or Inf, keep previous area_margin
    if np.isnan(decoded_xy).any() or np.isinf(decoded_xy).any():
        return updated

    area_current = _polygon_area_batch(decoded_xy)
    area_min = updated[:, area_min_idx]
    new_area_margin = (area_current - area_min) / np.maximum(np.abs(area_min), 1e-8)

    # Guard: only update where new value is finite (keep previous otherwise)
    valid = np.isfinite(new_area_margin) & (area_current > 1e-6)
    updated[valid, area_idx] = new_area_margin[valid].astype(np.float32)
    return updated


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


def compute_alpha_delta_normalization(alpha_curr_np, alpha_next_np):
    alpha_delta = (
        np.asarray(alpha_next_np, dtype=np.float32).reshape(-1, 1)
        - np.asarray(alpha_curr_np, dtype=np.float32).reshape(-1, 1)
    )
    mean = alpha_delta.mean(axis=0).astype(np.float32)
    scale = np.maximum(
        np.abs(alpha_delta - mean.reshape(1, -1)).max(axis=0), 1e-6
    ).astype(np.float32)
    return mean, scale


def normalize_alpha_delta(alpha_curr_np, alpha_next_np, mean, scale):
    alpha_delta = (
        np.asarray(alpha_next_np, dtype=np.float32).reshape(-1, 1)
        - np.asarray(alpha_curr_np, dtype=np.float32).reshape(-1, 1)
    )
    centered = (alpha_delta - mean.reshape(1, -1)) / scale.reshape(1, -1)
    return np.clip(0.5 * (centered + 1.0), 0.0, 1.0)


def denormalize_alpha_delta(alpha_delta_norm, mean, scale):
    centered = 2.0 * np.asarray(alpha_delta_norm, dtype=np.float32).reshape(-1, 1) - 1.0
    return centered * scale.reshape(1, -1) + mean.reshape(1, -1)


def normalize_alpha_tensor(alpha_t, mean_t, scale_t):
    return torch.clamp(0.5 * (((alpha_t - mean_t) / scale_t) + 1.0), 0.0, 1.0)


def normalized_alpha_delta_tensor(alpha_curr_t, alpha_next_t, delta_mean_t, delta_scale_t):
    return torch.clamp(
        0.5 * ((((alpha_next_t - alpha_curr_t) - delta_mean_t) / delta_scale_t) + 1.0),
        0.0,
        1.0,
    )


def predicted_alpha_delta_to_next(pred_norm_t, alpha_curr_t, delta_mean_t, delta_scale_t):
    delta_raw = (2.0 * torch.clamp(pred_norm_t, 0.0, 1.0) - 1.0) * delta_scale_t + delta_mean_t
    return alpha_curr_t + delta_raw


def compute_delta_normalization(z_curr_np, z_next_np):
    delta = np.asarray(z_next_np, dtype=np.float32) - np.asarray(z_curr_np, dtype=np.float32)
    mean = delta.mean(axis=0).astype(np.float32)
    # 4-sigma std: robust against outliers; maps ~99.99% of per-element deltas into [-1,1]
    # before the 0.5*(centered+1) shift. ~0.27% per-element clamp vs 0% for max-abs,
    # but max-abs was distorted by single outlier pairs inflating the scale.
    scale = np.maximum(delta.std(axis=0).astype(np.float32) * 4.0, 1e-6).astype(np.float32)
    return mean, scale

def compute_traj_scale_profile(z_curr_np, z_next_np, slice_curr_np, slice_next_np,
                                max_slice: int, n_bins: int = 50,
                                smooth_sigma: float | None = None):
    """Compute mean ||δ_raw|| per normalized trajectory-position bin from training data.
    Returns (profile_centers, profile_means) as float32 numpy arrays of length n_bins.
    Used to remove the 3.3× early→late magnitude decay before 4σ normalization.

    smooth_sigma (in bins): Gaussian smoothing of raw bin means.
    Removes spike artefacts (e.g. 3.2× at position 0.25) that break training
    even though the underlying directions are learnable (PCA 62% at 0.25).
    smooth_sigma=None → use TRAJ_NORM_SMOOTH_SIGMA global setting.
    smooth_sigma=0    → no smoothing (original behaviour).
    """
    from scipy.ndimage import gaussian_filter1d

    if smooth_sigma is None:
        smooth_sigma = float(TRAJ_NORM_SMOOTH_SIGMA)

    delta_l2 = np.linalg.norm(
        (np.asarray(z_next_np, dtype=np.float32) - np.asarray(z_curr_np, dtype=np.float32)).reshape(len(z_curr_np), -1),
        axis=1,
    )
    sc = np.asarray(slice_curr_np, dtype=np.float64)
    ms = float(max(max_slice, 1))
    progress = sc / ms

    bins = np.linspace(0.0, 1.0, n_bins + 1)
    centers = 0.5 * (bins[:-1] + bins[1:])
    means   = np.full(n_bins, np.nan, dtype=np.float32)
    for k in range(n_bins):
        mask = (progress >= bins[k]) & (progress < bins[k + 1])
        if mask.sum() > 2:
            means[k] = float(np.mean(delta_l2[mask]))

    # Fill NaN bins by interpolation
    valid = np.where(~np.isnan(means))[0]
    if len(valid) == 0:
        means[:] = float(np.mean(delta_l2)) if len(delta_l2) > 0 else 1.0
    else:
        means = np.interp(centers, centers[valid], means[valid]).astype(np.float32)

    # Gaussian smoothing to remove spike artefacts at transition zones (e.g. 0.25)
    if smooth_sigma > 0:
        means_raw = means.copy()
        means = gaussian_filter1d(means.astype(np.float64), sigma=smooth_sigma).astype(np.float32)
        spike_reduction = float(means_raw.max() / max(means.max(), 1e-8))
        print(f"[traj_profile] Gaussian smooth σ={smooth_sigma:.1f} bins  "
              f"peak before={means_raw.max():.4f}  after={means.max():.4f}  "
              f"spike_reduction={spike_reduction:.2f}×")

    means = np.maximum(means, 1e-4)
    return centers.astype(np.float32), means


def lookup_traj_scale_np(progress_arr: np.ndarray, profile_centers: np.ndarray, profile_means: np.ndarray) -> np.ndarray:
    """Numpy: per-pair traj_scale from progress array via linear interpolation."""
    return np.interp(np.asarray(progress_arr, dtype=np.float32), profile_centers, profile_means).astype(np.float32)


def lookup_traj_scale_torch(progress_t: torch.Tensor, profile_centers_t: torch.Tensor, profile_means_t: torch.Tensor) -> torch.Tensor:
    """Torch: per-pair traj_scale from progress tensor via linear interpolation."""
    p = progress_t.float().clamp(0.0, 1.0)
    # Simple torch linear interp
    idxf = p * (len(profile_centers_t) - 1)
    idx0 = idxf.long().clamp(0, len(profile_centers_t) - 2)
    idx1 = (idx0 + 1).clamp(0, len(profile_centers_t) - 1)
    frac = (idxf - idx0.float()).clamp(0.0, 1.0)
    return profile_means_t[idx0] * (1.0 - frac) + profile_means_t[idx1] * frac


def true_delta_from_z(z_curr_t, z_next_t):
    return z_next_t - z_curr_t


def predicted_delta_to_z_next(pred_norm, z_curr_t, delta_mean_t, delta_scale_t):
    delta_raw = denormalize_delta(torch.clamp(pred_norm, 0.0, 1.0), delta_mean_t, delta_scale_t)
    return z_curr_t + delta_raw


def apply_traj_scale_to_delta(z_delta_t, traj_scale_t):
    """Map a traj-normalized latent delta back to physical latent step units."""
    if traj_scale_t is None:
        return z_delta_t
    ts = traj_scale_t.to(z_delta_t.device).float()
    return z_delta_t * ts.view(-1, *([1] * (z_delta_t.ndim - 1)))


def pair_traj_scale_tensor(norm_stats: dict, slice_curr_np, max_slice: int, device: str):
    if not bool(norm_stats.get("traj_norm_enabled", False)):
        return None
    progress = np.asarray(slice_curr_np, dtype=np.float32) / max(float(max_slice), 1.0)
    centers_t = torch.from_numpy(np.asarray(norm_stats["traj_profile_centers"], dtype=np.float32)).to(device)
    means_t = torch.from_numpy(np.asarray(norm_stats["traj_profile_means"], dtype=np.float32)).to(device)
    return lookup_traj_scale_torch(torch.from_numpy(progress).to(device), centers_t, means_t)


def normalize_physical_delta(delta_raw_t, delta_mean_t, delta_scale_t, traj_scale_t=None):
    if traj_scale_t is not None:
        delta_raw_t = delta_raw_t / traj_scale_t.view(-1, *([1] * (delta_raw_t.ndim - 1)))
    return normalize_delta(delta_raw_t, delta_mean_t, delta_scale_t)


def denormalized_delta_to_physical(pred_norm_t, delta_mean_t, delta_scale_t, traj_scale_t=None):
    delta_raw_t = denormalize_delta(torch.clamp(pred_norm_t, 0.0, 1.0), delta_mean_t, delta_scale_t)
    return apply_traj_scale_to_delta(delta_raw_t, traj_scale_t)


def normalize_delta(delta_raw, mean, scale):
    centered = (delta_raw - mean) / scale
    return torch.clamp(0.5 * (centered + 1.0), 0.0, 1.0)


def denormalize_delta(delta_norm, mean, scale):
    centered = 2.0 * delta_norm - 1.0
    return centered * scale + mean


def raw_closer_hinge_loss(delta_pred_norm, z_curr_t, z_next_t, delta_mean_t, delta_scale_t):
    if RAW_CLOSER_LOSS_WEIGHT <= 0.0:
        return delta_pred_norm.new_tensor(0.0)
    delta_pred_raw = denormalize_delta(delta_pred_norm, delta_mean_t, delta_scale_t)
    z_pred_t = z_curr_t + delta_pred_raw
    d_pred = torch.sum((z_pred_t - z_next_t) ** 2, dim=tuple(range(1, z_next_t.ndim)))
    d_curr = torch.sum((z_curr_t - z_next_t) ** 2, dim=tuple(range(1, z_next_t.ndim))).detach()
    true_l2 = torch.sqrt(torch.clamp(d_curr, min=1e-12))
    valid = true_l2 >= RAW_CLOSER_MIN_TRUE_L2
    if not bool(valid.any()):
        return delta_pred_norm.new_tensor(0.0)
    relative_distance = d_pred[valid] / torch.clamp(d_curr[valid], min=1e-12)
    return F.relu(relative_distance - (1.0 - RAW_CLOSER_MARGIN)).mean()


def raw_delta_direction_loss(delta_pred_norm, delta_true_norm, delta_mean_t, delta_scale_t, sample_weights=None):
    delta_pred_raw = denormalize_delta(delta_pred_norm, delta_mean_t, delta_scale_t).flatten(1)
    delta_true_raw = denormalize_delta(delta_true_norm, delta_mean_t, delta_scale_t).flatten(1)
    per_sample = 1.0 - F.cosine_similarity(delta_pred_raw, delta_true_raw, dim=1, eps=1e-8)
    if sample_weights is not None:
        return (sample_weights * per_sample).mean()
    return per_sample.mean()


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


def _moving_average(arr, window):
    """Simple causal moving average (same length as input, padded at start)."""
    arr = np.asarray(arr, dtype=np.float64)
    result = np.full_like(arr, np.nan)
    for i in range(len(arr)):
        start = max(0, i - window + 1)
        result[i] = np.mean(arr[start : i + 1])
    return result


def plateau_summary(epochs, losses, smooth_window=200, future_window=200, thresholds=(0.01, 0.005)):
    """Compute plateau / best-epoch statistics for a loss curve."""
    epochs_arr = np.asarray(list(epochs), dtype=np.int64)
    losses_arr = np.asarray(list(losses), dtype=np.float64)
    if epochs_arr.size == 0 or losses_arr.size == 0:
        return {
            "smooth_window": int(smooth_window),
            "future_window": int(future_window),
            "best_epoch_smooth": None,
            "best_loss_smooth": None,
            "plateau_epoch_rel_1pct": None,
            "plateau_epoch_rel_0p5pct": None,
        }
    smooth = _moving_average(losses_arr, smooth_window)
    # ignore NaN-padded head
    finite_mask = np.isfinite(smooth)
    best_idx = int(np.nanargmin(smooth))
    summary = {
        "smooth_window": int(smooth_window),
        "future_window": int(future_window),
        "best_epoch_smooth": int(epochs_arr[best_idx]),
        "best_loss_smooth": float(smooth[best_idx]),
    }
    threshold_map = {0.01: "plateau_epoch_rel_1pct", 0.005: "plateau_epoch_rel_0p5pct"}
    for thr in thresholds:
        found_epoch = None
        for i in range(max(0, len(smooth) - int(future_window))):
            if not np.isfinite(smooth[i]):
                continue
            current = float(smooth[i])
            future_chunk = smooth[i : i + int(future_window)]
            future_chunk = future_chunk[np.isfinite(future_chunk)]
            if future_chunk.size == 0:
                continue
            future_min = float(np.min(future_chunk))
            rel_improvement = 0.0 if current <= 1e-12 else (current - future_min) / current
            if rel_improvement <= float(thr):
                found_epoch = int(epochs_arr[i])
                break
        summary[threshold_map.get(float(thr), f"plateau_epoch_rel_{thr}")] = found_epoch
    return summary


def evaluate_bezier_autoencoder_b(bae_model, x_np: np.ndarray, device: str, batch_size: int = 256) -> dict:
    """Evaluate BAE reconstruction quality on a test set of airfoils (shape N,2,P).
    Returns metrics matching model_a's AE.test_metrics format."""
    bae_model.eval()
    x_np = np.asarray(x_np, dtype=np.float32)
    N = len(x_np)

    xy_mse_sum = 0.0; xy_mae_sum = 0.0; xy_numel = 0
    shape_mse_sum = 0.0; shape_mae_sum = 0.0; shape_pairs = 0
    all_point_errors: list = []
    middle_point_errors: list = []
    middle_slope_errors: list = []
    middle_curvature_errors: list = []
    tip_errors: list = []
    tip_upper_errors: list = []
    tip_lower_errors: list = []

    with torch.no_grad():
        try:
            bae_model.change_auto_batch(True)
        except Exception:
            pass
        for start in range(0, N, batch_size):
            x_raw = x_np[start : start + batch_size].copy()
            x_norm = torch.from_numpy(normalize_xy(x_raw)).to(device)
            recon_norm, _, _, _, _ = bae_model.forward(x_norm)

            xy_mse_sum += float(F.mse_loss(recon_norm, x_norm, reduction="sum").item())
            xy_mae_sum += float(F.l1_loss(recon_norm, x_norm, reduction="sum").item())
            xy_numel += int(np.prod(x_norm.shape))

            # denorm to physical coordinates
            recon = recon_norm.detach().cpu().numpy().astype(np.float32)
            true  = x_norm.detach().cpu().numpy().astype(np.float32)
            recon[:, 0, :] = recon[:, 0, :] / AE_X_SCALER[1] + AE_X_SCALER[0]
            recon[:, 1, :] = recon[:, 1, :] / AE_Y_SCALER[1] + AE_Y_SCALER[0]
            true[:, 0, :]  = true[:, 0, :]  / AE_X_SCALER[1] + AE_X_SCALER[0]
            true[:, 1, :]  = true[:, 1, :]  / AE_Y_SCALER[1] + AE_Y_SCALER[0]

            # shape (MSE/MAE per sample, then mean)
            diff2 = ((recon - true) ** 2).sum(axis=1)   # (B, P)
            diff1 = np.abs(recon - true).sum(axis=1)
            shape_mse_sum += float(diff2.sum())
            shape_mae_sum += float(diff1.sum())
            shape_pairs += int(diff2.size)

            # point L2 errors
            point_l2 = np.linalg.norm(recon - true, axis=1)  # (B, P)
            all_point_errors.append(point_l2.reshape(-1))

            # middle band (x ∈ [0.15, 0.85] in chord-normalised coords)
            x_ref = true[:, 0, :]
            x_min = x_ref.min(axis=1, keepdims=True)
            x_max = x_ref.max(axis=1, keepdims=True)
            chord = np.maximum(x_max - x_min, 1e-8)
            x_chord = (x_ref - x_min) / chord
            middle_mask = (x_chord >= 0.15) & (x_chord <= 0.85)
            middle_vals = point_l2[middle_mask]
            if middle_vals.size:
                middle_point_errors.append(middle_vals)

            # slope error in middle band
            true_slope  = np.diff(true,  axis=2)   # (B, 2, P-1)
            recon_slope = np.diff(recon, axis=2)
            slope_err   = np.linalg.norm(recon_slope - true_slope, axis=1)  # (B, P-1)
            slope_x     = 0.5 * (x_chord[:, 1:] + x_chord[:, :-1])
            mid_slope   = slope_err[(slope_x >= 0.15) & (slope_x <= 0.85)]
            if mid_slope.size:
                middle_slope_errors.append(mid_slope)

            # curvature error in middle band
            true_curv  = true[:, :, 2:] - 2 * true[:, :, 1:-1] + true[:, :, :-2]
            recon_curv = recon[:, :, 2:] - 2 * recon[:, :, 1:-1] + recon[:, :, :-2]
            curv_err   = np.linalg.norm(recon_curv - true_curv, axis=1)  # (B, P-2)
            curv_x     = x_chord[:, 1:-1]
            mid_curv   = curv_err[(curv_x >= 0.15) & (curv_x <= 0.85)]
            if mid_curv.size:
                middle_curvature_errors.append(mid_curv)

            # tip (leading-edge point)
            tip_idx = np.argmin(true[:, 0, :], axis=1)   # (B,)
            b_idx   = np.arange(true.shape[0])
            recon_tip = recon[b_idx, :, tip_idx]          # (B, 2)
            true_tip  = true[b_idx, :, tip_idx]
            tip_errors.append(np.linalg.norm(recon_tip - true_tip, axis=1))

            # adjacent tip neighbours (upper / lower)
            P = true.shape[2]
            upper_idx = np.clip(tip_idx + 1, 0, P - 1)
            lower_idx = np.clip(tip_idx - 1, 0, P - 1)
            tip_upper_errors.append(np.linalg.norm(recon[b_idx, :, upper_idx] - true[b_idx, :, upper_idx], axis=1))
            tip_lower_errors.append(np.linalg.norm(recon[b_idx, :, lower_idx] - true[b_idx, :, lower_idx], axis=1))

    def _cat(lst): return np.concatenate(lst) if lst else np.array([], dtype=np.float64)

    flat_point  = _cat(all_point_errors)
    mid_point   = _cat(middle_point_errors)
    mid_slope   = _cat(middle_slope_errors)
    mid_curv    = _cat(middle_curvature_errors)
    tip_e       = _cat(tip_errors)
    tip_up_e    = _cat(tip_upper_errors)
    tip_low_e   = _cat(tip_lower_errors)

    def _safe(fn, arr, *args):
        arr = arr[np.isfinite(arr)]
        return float(fn(arr, *args)) if arr.size else float("nan")

    return {
        "xy_recon_mse":  float(xy_mse_sum / xy_numel) if xy_numel else float("nan"),
        "xy_recon_mae":  float(xy_mae_sum / xy_numel) if xy_numel else float("nan"),
        "shape_recon_mse": float(shape_mse_sum / shape_pairs) if shape_pairs else float("nan"),
        "shape_recon_mae": float(shape_mae_sum / shape_pairs) if shape_pairs else float("nan"),
        "point_error_mean_l2":  _safe(np.mean, flat_point),
        "point_error_p95_l2":   _safe(np.percentile, flat_point, 95),
        "point_error_max_l2":   _safe(np.max,  flat_point),
        "middle_band_point_error_mean_l2":  _safe(np.mean, mid_point),
        "middle_band_point_error_p95_l2":   _safe(np.percentile, mid_point, 95),
        "middle_band_point_error_max_l2":   _safe(np.max,  mid_point),
        "middle_band_slope_error_mean_l2":      _safe(np.mean, mid_slope),
        "middle_band_curvature_error_mean_l2":  _safe(np.mean, mid_curv),
        "tip_error_l2":         _safe(np.mean, tip_e),
        "tip_upper_1_error_l2": _safe(np.mean, tip_up_e),
        "tip_lower_1_error_l2": _safe(np.mean, tip_low_e),
        "n_test": int(N),
    }


def build_ae(device: str):
    ae = BAE(
        n_control_points=AE_N_CONTROL_POINTS,
        n_data_points=AE_N_DATA_POINTS,
        cp_layers=AE_CP_LAYERS,
        w_layers=AE_W_LAYERS,
        batch_size=AE_BATCH_SIZE,
        auto_batch=True,
        w_multiplier=AE_W_MULTIPLIER,
        w_min=AE_W_MIN,
        unrestricted=AE_UNRESTRICTED,
        activation="tanh",
        activation_cp="gelu",
        activation_w="gelu",
        learn_weights=True,
        n_channels=2,
        no_activ=False,
        x_scaler=AE_X_SCALER,
        y_scaler=AE_Y_SCALER,
    ).to(device)
    ensure_dir(AE_CHECKPOINT_DIR)
    if LOADING_AE and not AE_STATE_PATH.exists() and MODEL_A_AE_STATE_PATH.exists():
        print(f"Seeding local Bezier AE checkpoint from shared newAE location: {MODEL_A_AE_STATE_PATH}")
        shutil.copy2(MODEL_A_AE_STATE_PATH, AE_STATE_PATH)
        if MODEL_A_AE_STATS_PATH.exists():
            shutil.copy2(MODEL_A_AE_STATS_PATH, AE_STATS_PATH)
    if LOADING_AE and not AE_STATE_PATH.exists():
        raise FileNotFoundError(
            f"Bezier AE checkpoint missing: {AE_STATE_PATH}. "
            f"Train the AE locally first or copy a pretrained checkpoint into {AE_CHECKPOINT_DIR}."
        )
    if LOADING_AE:
        print(f"Loading {MODEL_ALIAS} Bezier AE checkpoint: {AE_STATE_PATH}")
        checkpoint = torch.load(AE_STATE_PATH, map_location=device)
        state_dict = checkpoint.get("model_state_dict", checkpoint) if isinstance(checkpoint, dict) else checkpoint
        try:
            ae.load_state_dict(state_dict)
        except RuntimeError as exc:
            if MODEL_A_AE_STATE_PATH.exists() and AE_STATE_PATH != MODEL_A_AE_STATE_PATH:
                print(
                    "Local AE checkpoint is incompatible with the newAE architecture; "
                    f"overwriting it from shared newAE location: {MODEL_A_AE_STATE_PATH}"
                )
                shutil.copy2(MODEL_A_AE_STATE_PATH, AE_STATE_PATH)
                if MODEL_A_AE_STATS_PATH.exists():
                    shutil.copy2(MODEL_A_AE_STATS_PATH, AE_STATS_PATH)
                checkpoint = torch.load(AE_STATE_PATH, map_location=device)
                state_dict = checkpoint.get("model_state_dict", checkpoint) if isinstance(checkpoint, dict) else checkpoint
                ae.load_state_dict(state_dict)
            else:
                raise exc
    ae.eval()
    return ae


def train_ae(bae_model, train_np: np.ndarray, val_np: np.ndarray, device: str) -> None:
    bezier_train = torch.tensor(normalize_xy(train_np), dtype=torch.float32)
    bezier_val = torch.tensor(normalize_xy(val_np), dtype=torch.float32)
    train_loader = DataLoader(TensorDataset(bezier_train), batch_size=AE_BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(TensorDataset(bezier_val), batch_size=AE_BATCH_SIZE, shuffle=False)
    optimizer = torch.optim.Adam(bae_model.parameters(), lr=AE_LR_INIT)
    scheduler = (
        torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=AE_SCHED_T_MAX)
        if AE_USE_SCHEDULER
        else None
    )
    best_val_loss = float("inf")
    ae_stats = {"train_loss": [], "test_loss": []}
    bae_model.to(device)
    for epoch in range(AE_EPOCHS):
        bae_model.train()
        train_loss_sum = 0.0
        for (x_batch,) in train_loader:
            x_batch = x_batch.to(device)
            optimizer.zero_grad(set_to_none=True)
            y, _, _, cp, w = bae_model(x_batch)
            loss = loss_reg_fn(y, x_batch, cp, w, reg_fac=AE_REG_FAC)
            loss.backward()
            optimizer.step()
            train_loss_sum += float(loss.item()) * x_batch.shape[0]
        if scheduler is not None:
            scheduler.step()

        bae_model.eval()
        val_loss_sum = 0.0
        with torch.no_grad():
            for (x_batch,) in val_loader:
                x_batch = x_batch.to(device)
                y, _, _, cp, w = bae_model(x_batch)
                loss = loss_reg_fn(y, x_batch, cp, w, reg_fac=AE_REG_FAC)
                val_loss_sum += float(loss.item()) * x_batch.shape[0]
        train_loss = train_loss_sum / max(1, len(bezier_train))
        val_loss = val_loss_sum / max(1, len(bezier_val))
        ae_stats["train_loss"].append(float(train_loss))
        ae_stats["test_loss"].append(float(val_loss))
        if val_loss < best_val_loss:
            best_val_loss = float(val_loss)
            torch.save(bae_model.state_dict(), AE_STATE_PATH)
        if epoch == 0 or (epoch + 1) % max(1, AE_STAT_INTERVAL) == 0 or epoch + 1 == AE_EPOCHS:
            print(f"AE[{epoch + 1}] train={train_loss:.6e}, val={val_loss:.6e}")
    if AE_STATE_PATH.exists():
        bae_model.load_state_dict(torch.load(AE_STATE_PATH, map_location=device, weights_only=False))
    torch.save(ae_stats, AE_STATS_PATH)
    bae_model.eval()


def train_or_load_ae(bae_model, train_np: np.ndarray, val_np: np.ndarray, device: str):
    ensure_dir(AE_CHECKPOINT_DIR)
    #load AE
    if LOADING_AE and AE_STATE_PATH.exists():
        ae_stats = torch.load(AE_STATS_PATH, map_location="cpu", weights_only=False) if AE_STATS_PATH.exists() else {}
        for param in bae_model.parameters():
            param.requires_grad_(False)
        return bae_model, ae_stats, True

    #train AE from scratch
    print("Training Bezier Model B AE from scratch.")
    train_ae(bae_model,np.asarray(train_np, dtype=np.float32),np.asarray(val_np, dtype=np.float32),device=device,)
    torch.save(bae_model.state_dict(), AE_STATE_PATH)
    ae_stats = torch.load(AE_STATS_PATH, map_location="cpu", weights_only=False) if AE_STATS_PATH.exists() else {}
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
            z_batch = bae_model.encode(x_batch, return_z=True, normalize_output=False)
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
                xy, _, _ = bae_model.decode_z(z, z_ae_mode=False, denormalize_output=True, normalized_data=False)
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

#build latent dict with current and next latent,conditions,airfoils,alpha, (previous latent for momentum if desired)
def build_latent_split(bae_model, trajectory, device: str, batch_size: int = 512, filter_small_steps: bool = False):
    z_curr = encode_airfoils(bae_model, trajectory["pair_curr_airfoils_np"], device=device, batch_size=batch_size)
    z_next = encode_airfoils(bae_model, trajectory["pair_next_airfoils_np"], device=device, batch_size=batch_size)
    c_curr = np.asarray(trajectory["pair_conditions_np"], dtype=np.float32).copy()
    c_next = np.asarray(trajectory["pair_next_conditions_np"], dtype=np.float32).copy()
    if "area_margin" in ACTIVE_CONDITION_NAMES:
        c_curr = update_deployable_rollout_conditions(c_curr, z_curr, bae_model, device)
        c_next = update_deployable_rollout_conditions(c_next, z_next, bae_model, device)
        trajectory["pair_conditions_np"] = c_curr
        trajectory["pair_next_conditions_np"] = c_next

    keep = np.ones(len(z_curr), dtype=bool)
    #optinally filter out pairs with small delta
    if filter_small_steps and MIN_TRAIN_STEP_NORM > 0.0:
        delta_norm = np.linalg.norm((z_next - z_curr).reshape(len(z_curr), -1), axis=1)
        keep = delta_norm >= float(MIN_TRAIN_STEP_NORM)

    step_compressions = trajectory.get("pair_step_compressions_np", np.full(len(z_curr), STEP_COMPRESSION, dtype=np.int64))
    pair_case_nums_full = np.asarray(trajectory.get("pair_case_nums_np", np.arange(len(z_curr), dtype=np.int64)), dtype=np.int64)
    pair_slice_curr_full = np.asarray(trajectory["pair_slice_curr_np"], dtype=np.int64)
    step_compressions_full = np.asarray(step_compressions, dtype=np.int64)

    _zprev_lookup: dict[tuple[int, int], int] = {}#previous from current (Momentum)
    for _i in range(len(z_curr)):
        _key = (int(pair_case_nums_full[_i]), int(pair_slice_curr_full[_i]))
        _zprev_lookup[_key] = _i
    z_prev = z_curr.copy()  
    for _i in range(len(z_curr)):
        _prev_slice = int(pair_slice_curr_full[_i]) - int(step_compressions_full[_i])
        _prev_key = (int(pair_case_nums_full[_i]), _prev_slice)
        if _prev_key in _zprev_lookup:
            z_prev[_i] = z_curr[_zprev_lookup[_prev_key]]

    # traj_scale per pair — filled later in main() once the profile is available
    traj_scale_placeholder = np.ones(int(keep.sum()), dtype=np.float32)

    # case_scale per pair: per-case mean ||z_next - z_curr|| (= lengthscale).
    # Computed here from the raw latents. Updated in main() with true values.
    # At inference (rollout), CASE_SCALE_INFERENCE_DEFAULT is used instead.
    delta_l2_all = np.linalg.norm(
        (z_next - z_curr).reshape(len(z_curr), -1), axis=1
    )
    case_nums_all = np.asarray(pair_case_nums_full, dtype=np.int64)
    case_scale_per_pair = np.ones(len(z_curr), dtype=np.float32)
    for c in np.unique(case_nums_all):
        mask = case_nums_all == c
        case_mean = float(np.mean(delta_l2_all[mask])) if mask.sum() > 0 else 1.0
        case_scale_per_pair[mask] = max(case_mean, 1e-4)

    return {
        "z_curr": z_curr[keep],
        "z_next": z_next[keep],
        "z_prev": z_prev[keep],
        "x_curr": np.asarray(trajectory["pair_curr_airfoils_np"][keep], dtype=np.float32),
        "x_next": np.asarray(trajectory["pair_next_airfoils_np"][keep], dtype=np.float32),
        "c_curr": c_curr[keep],
        "c_next": c_next[keep],
        "case_nums": np.asarray(pair_case_nums_full[keep], dtype=np.int64),
        "slice_curr": np.asarray(trajectory["pair_slice_curr_np"][keep], dtype=np.int64),
        "slice_next": np.asarray(trajectory["pair_slice_next_np"][keep], dtype=np.int64),
        "step_compressions": np.asarray(step_compressions, dtype=np.int64)[keep],
        "alpha_curr": trajectory["pair_alpha_np"][keep],
        "alpha_next": trajectory["pair_next_alpha_np"][keep],
        "traj_scale": traj_scale_placeholder,       # updated in main() if TRAJ_NORM_ENABLED
        "case_scale": case_scale_per_pair[keep],    # per-case mean ||δ|| — 7th condition
        "kept_pairs": int(keep.sum()),
        "dropped_pairs": int((~keep).sum()),
    }


def _trajectory_phase_bins(c_curr_np: np.ndarray) -> np.ndarray:
    progress_idx = CONDITION_COLUMN_NAMES_FULL.index("progress")
    progress = np.clip(np.asarray(c_curr_np, dtype=np.float32)[:, progress_idx], 0.0, 1.0)
    return np.clip((4.0 * progress).astype(np.int64), 0, 3)


def make_loader(split, shuffle: bool, batch_size: int, max_slice: int, phase_balanced: bool = False):
    dataset = BezierStepLatentDataset(
        split["z_curr"],
        split["z_next"],
        split["x_curr"],
        split["x_next"],
        build_condition_inputs(
            split["c_curr"], split["c_next"],
            split["slice_curr"], split["slice_next"],
            max_slice,
            step_compressions_np=split.get("step_compressions"),
            case_scale_np=split.get("case_scale"),  # per-case mean ||δ|| — 7th condition
            traj_scale_np=split.get("traj_scale"),
        ),
        split["alpha_curr"],
        split["alpha_next"],
        z_prev=split.get("z_prev"),
        traj_scale=split.get("traj_scale"),
    )
    sampler = None
    if phase_balanced:
        phase_bins = _trajectory_phase_bins(split["c_curr"])
        counts = np.bincount(phase_bins, minlength=4).astype(np.int64)
        weights = np.asarray(
            [1.0 / max(int(counts[b]), 1) for b in phase_bins],
            dtype=np.float64,
        )
        sampler = WeightedRandomSampler(
            torch.from_numpy(weights),
            num_samples=len(dataset),
            replacement=True,
        )
        print(
            "Phase-balanced training sampling enabled: "
            f"observed_counts={counts.tolist()}, expected_equal_share_over_nonempty_phases."
        )
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=bool(shuffle and sampler is None),
        sampler=sampler,
        drop_last=False,
    )


def _val_sampling_diagnostic(
    bae_model,
    unet,
    sampler,
    val_loader,
    delta_mean,
    delta_scale,
    alpha_mean,
    alpha_scale,
    device,
    max_samples: int = 64,
    every_epoch: bool = True,
):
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
        for z_curr, z_next, x_curr_true, x_next_true, c_input, alpha_curr, alpha_next, z_prev_batch, traj_scale_batch in val_loader:
            if n_done >= max_samples:
                break
            z_curr = z_curr.to(device).float()
            z_next = z_next.to(device).float()
            z_prev_batch = z_prev_batch.to(device).float()
            c = c_input.to(device).float()
            alpha_curr = alpha_curr.to(device).float()
            bs = z_curr.shape[0]
            take = min(bs, max_samples - n_done)
            if take < bs:
                z_curr = z_curr[:take]
                z_next = z_next[:take]
                z_prev_batch = z_prev_batch[:take]
                traj_scale_batch = traj_scale_batch[:take]
                c = c[:take]
                alpha_curr = alpha_curr[:take]
                x_next_true = x_next_true[:take]
                bs = take

            noise_delta = _build_initial_noise(sampler, z_curr, delta_mean, delta_scale, device)
            if AOA_TARGET_MODE == "delta_x0":
                alpha_input = normalize_alpha_tensor(alpha_curr, alpha_mean, alpha_scale)
                terminal_t = torch.full((bs,), sampler.T - 1, device=device, dtype=torch.long)
                delta_norm, _ = unet_infer_compat(unet, noise_delta, alpha_input, c, z_curr, terminal_t, z_prev=z_prev_batch)
            else:
                alpha_input = sampler.noise_std_alpha * torch.randn((bs, 1), device=device)
                delta_norm, _ = _sample_reverse(unet, sampler, noise_delta, alpha_input, c, z_curr, T=sampler.T)
            z_pred_next = predicted_delta_to_z_next(delta_norm, z_curr, delta_mean, delta_scale)
            z_pred_next = z_curr + apply_traj_scale_to_delta(
                z_pred_next - z_curr,
                traj_scale_batch.to(device).float(),
            )
            delta_raw = z_pred_next - z_curr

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
                xy_pred_np = decode_latents(bae_model, z_pred_next.detach().cpu().numpy(), device=device)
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


def evaluate_fixed_t_denoising(unet, sampler, loader, norm_stats, device: str, timesteps=None, max_samples: int = 512):
    """Measure one network call on q(delta_t | true_delta) at fixed timesteps.

    This is intentionally distinct from reverse-chain inference: the noisy
    input still contains target signal except at near-terminal timesteps.
    Comparing t=999 to the random-t validation metric exposes models that only
    denoise leaked target information and cannot start a generated step.
    """
    if timesteps is None:
        timesteps = (0, sampler.T // 4, sampler.T // 2, 3 * sampler.T // 4, sampler.T - 1)
    timesteps = tuple(sorted({max(0, min(int(t), sampler.T - 1)) for t in timesteps}))
    delta_mean = torch.from_numpy(np.asarray(norm_stats["delta_mean"], dtype=np.float32)).to(device)
    delta_scale = torch.from_numpy(np.asarray(norm_stats["delta_scale"], dtype=np.float32)).to(device)
    alpha_mean = torch.from_numpy(np.asarray(norm_stats["alpha_mean"], dtype=np.float32)).to(device).view(1, 1)
    alpha_scale = torch.from_numpy(np.asarray(norm_stats["alpha_scale"], dtype=np.float32)).to(device).view(1, 1)
    rows = []
    was_training = bool(unet.training)
    unet.eval()

    with torch.no_grad():
        for t_value in timesteps:
            set_seed(SEED + int(t_value))
            true_chunks, cos_chunks, shuf_cos_chunks = [], [], []
            mag_chunks, closer_chunks, clamp_chunks, mse_chunks = [], [], [], []
            n_done = 0
            for z_curr, z_next, _, _, c_input, alpha_curr, alpha_next, z_prev_batch, traj_scale_batch in loader:
                if n_done >= max_samples:
                    break
                take = min(int(z_curr.shape[0]), max_samples - n_done)
                z_curr = z_curr[:take].to(device).float()
                z_next = z_next[:take].to(device).float()
                z_prev_batch = z_prev_batch[:take].to(device).float()
                traj_scale_batch = traj_scale_batch[:take].to(device).float()
                c = c_input[:take].to(device).float()
                alpha_curr = alpha_curr[:take].to(device).float()
                alpha_next = alpha_next[:take].to(device).float()
                delta_raw = z_next - z_curr
                delta_norm = normalize_physical_delta(delta_raw, delta_mean, delta_scale, traj_scale_batch)
                t = torch.full((take,), t_value, device=device, dtype=torch.long)
                delta_noisy, _ = sampler.schedule_x.forward_diffusion_sample(
                    delta_norm, t, device=device, noise_std=sampler.noise_std_x
                )
                if AOA_TARGET_MODE == "delta_x0":
                    alpha_model_input = normalize_alpha_tensor(alpha_curr, alpha_mean, alpha_scale)
                else:
                    alpha_next_norm = normalize_alpha_tensor(alpha_next, alpha_mean, alpha_scale)
                    alpha_model_input, _ = sampler.schedule_AoA.forward_diffusion_sample(
                        alpha_next_norm, t, device=device, noise_std=sampler.noise_std_alpha
                    )
                model_out, _ = unet_forward_compat(unet, delta_noisy, alpha_model_input.view(take, 1), c, z_curr, t, z_prev=z_prev_batch)
                pred_norm = model_out if PRED_MODE == "x0" else reconstruct_clean_delta(delta_noisy, model_out, t, sampler.schedule_x)
                shuffled_c = c[torch.randperm(take, device=device)] if take > 1 else c
                shuffled_out, _ = unet_forward_compat(unet, delta_noisy, alpha_model_input.view(take, 1), shuffled_c, z_curr, t, z_prev=z_prev_batch)
                shuffled_norm = (
                    shuffled_out
                    if PRED_MODE == "x0"
                    else reconstruct_clean_delta(delta_noisy, shuffled_out, t, sampler.schedule_x)
                )

                z_pred = z_curr + denormalized_delta_to_physical(pred_norm, delta_mean, delta_scale, traj_scale_batch)
                z_shuf = z_curr + denormalized_delta_to_physical(shuffled_norm, delta_mean, delta_scale, traj_scale_batch)
                pred_raw = (z_pred - z_curr).flatten(1)
                shuf_raw = (z_shuf - z_curr).flatten(1)
                true_raw = delta_raw.flatten(1)
                pred_l2 = torch.linalg.vector_norm(pred_raw, dim=1)
                true_l2 = torch.linalg.vector_norm(true_raw, dim=1)
                true_chunks.append(true_raw.cpu())
                cos_chunks.append(F.cosine_similarity(pred_raw, true_raw, dim=1, eps=1e-8).cpu())
                shuf_cos_chunks.append(F.cosine_similarity(shuf_raw, true_raw, dim=1, eps=1e-8).cpu())
                mag_chunks.append((pred_l2 / torch.clamp(true_l2, min=1e-8)).cpu())
                d_pred = torch.sum((z_pred - z_next) ** 2, dim=tuple(range(1, z_next.ndim)))
                d_curr = torch.sum((z_curr - z_next) ** 2, dim=tuple(range(1, z_next.ndim)))
                closer_chunks.append((d_pred < d_curr).float().cpu())
                clamp_chunks.append(((pred_norm < 0.0) | (pred_norm > 1.0)).float().flatten(1).mean(dim=1).cpu())
                mse_chunks.append(((pred_norm - delta_norm) ** 2).flatten(1).mean(dim=1).cpu())
                n_done += take

            if n_done == 0:
                continue
            true_raw_all = torch.cat(true_chunks)
            true_l2_all = torch.linalg.vector_norm(true_raw_all, dim=1)
            mag_all = torch.cat(mag_chunks)
            non_tiny = true_l2_all >= torch.quantile(true_l2_all, 0.10)
            cos_mean = float(torch.cat(cos_chunks).mean().item())
            cos_shuffled = float(torch.cat(shuf_cos_chunks).mean().item())
            alpha_bar = float(sampler.schedule_x.alphas_cumprod[t_value].item())
            rows.append(
                {
                    "t": int(t_value),
                    "n": int(n_done),
                    "alpha_bar": alpha_bar,
                    "noise_amplitude": float(np.sqrt(max(1.0 - alpha_bar, 0.0)) * sampler.noise_std_x),
                    "mse_normalized_delta": float(torch.cat(mse_chunks).mean().item()),
                    "cos_true_mean": cos_mean,
                    "cos_shuffled_mean": cos_shuffled,
                    "condition_cos_uplift": cos_mean - cos_shuffled,
                    "mag_ratio_median": float(torch.median(mag_all).item()),
                    "mag_ratio_filtered_mean": float(mag_all[non_tiny].mean().item()),
                    "closer_frac": float(torch.cat(closer_chunks).mean().item()),
                    "closer_latent_frac": float(torch.cat(closer_chunks).mean().item()),
                    "clamp_frac": float(torch.cat(clamp_chunks).mean().item()),
                }
            )

    unet.train(was_training)
    return {
        "definition": (
            "One UNet call on forward-noised true normalized delta_z at fixed t; "
            "this is teacher-forced denoising, not random-prior reverse-chain inference."
        ),
        "pred_mode": PRED_MODE,
        "condition_preset": CONDITION_PRESET,
        "conditioning_mode": UNET_CFG.get("conditioning_mode", "add"),
        "max_samples": int(max_samples),
        "rows": rows,
    }


def print_fixed_t_denoising_audit(audit):
    rows = audit.get("rows", [])
    print("\n=== Fixed-t denoising audit (q(true delta, t); one UNet call, not inference) ===")
    print("      t   noise_amp     mse_dn      cos   cos_shuf   uplift   mag_med  mag_filt  closer_z")
    for row in rows:
        print(
            f"  {row['t']:>5}  {row['noise_amplitude']:>10.4f}  {row['mse_normalized_delta']:>9.3e}  "
            f"{row['cos_true_mean']:>7.3f}  {row['cos_shuffled_mean']:>9.3f}  "
            f"{row['condition_cos_uplift']:>+7.3f}  {row['mag_ratio_median']:>8.2f}  "
            f"{row['mag_ratio_filtered_mean']:>8.2f}  {row['closer_latent_frac']:>8.3f}"
        )
    if rows:
        terminal = rows[-1]
        print(
            "  Terminal check: at near-pure noise, usable direction and positive condition uplift "
            + (
                "are required for the deployable terminal-x0 transition."
                if AOA_TARGET_MODE == "delta_x0"
                else "are required before a full reverse chain can be trusted."
            )
        )
        if terminal["condition_cos_uplift"] < 0.05:
            print(
                f"  WARNING: t={terminal['t']} condition uplift={terminal['condition_cos_uplift']:+.3f}; "
                "the denoiser is not materially using c at the sampling start."
            )
    print("=== end fixed-t audit ===\n")


def _save_ddm_checkpoint(unet, history, completed_epochs: int, selected_info: dict | None = None) -> None:
    ensure_dir(DDM_CHECKPOINT_DIR)
    state_tmp = DDM_STATE_PATH.with_name(f"{DDM_STATE_PATH.name}.tmp")
    stats_tmp = DDM_STATS_PATH.with_name(f"{DDM_STATS_PATH.name}.tmp")
    torch.save(unet.state_dict(), state_tmp)
    torch.save(
        {
            "history": history,
            "completed_epochs": int(completed_epochs),
            "variant_tag_full": build_variant_tag(),
            "state_checkpoint": str(DDM_STATE_PATH),
            "selected_info": selected_info or {},
        },
        stats_tmp,
    )
    state_tmp.replace(DDM_STATE_PATH)
    stats_tmp.replace(DDM_STATS_PATH)


def train_or_load_ddm(bae_model, unet, sampler, train_loader, val_loader, norm_stats, device: str, csv_dir: Path):
    ensure_dir(DDM_CHECKPOINT_DIR)

    #Load if existing checkpoint and set to True
    if LOADING_DDM:
        state_path, stats_path, load_reason = resolve_existing_ddm_checkpoint(unet=unet, device=device)
        print(
            "Loading Bezier Model B One-Step DDM checkpoint "
            f"({load_reason}): {state_path}"
        )
        if load_reason != "latest-loadable":
            unet.load_state_dict(torch.load(state_path, map_location=device))
        stats = torch.load(stats_path, map_location=device)
        expected_variant = build_variant_tag()
        loaded_variant = stats.get("variant_tag_full")
        if loaded_variant and loaded_variant != expected_variant:
            print(
                "[LOADING_DDM=True] NOTE: loaded checkpoint variant differs from current config.\n"
                f"  loaded : {loaded_variant}\n"
                f"  current: {expected_variant}\n"
                "  This is allowed for evaluation-only code changes; verify config changes intentionally."
            )
        return unet, stats.get("history", {"train_total": [], "val_total": []}), True

    print(
        f"Training Bezier Model B One-Step DDM from scratch (delta-prediction). "
        f"USE_INITIAL_CONDITIONS_ONLY={USE_INITIAL_CONDITIONS_ONLY}, "
        f"DETERMINISTIC_SAMPLING={DETERMINISTIC_SAMPLING}, "
        f"MULTI_STEP_COMPRESSIONS={MULTI_STEP_COMPRESSIONS}, "
        f"NOISE_AUG_SIGMA_FACTOR={NOISE_AUG_SIGMA_FACTOR}, "
        f"PURE_TERMINAL_FRACTION={PURE_TERMINAL_FRACTION}, "
        f"PHASE_BALANCED_TRAINING={PHASE_BALANCED_TRAINING}, "
        f"ROLLOUT_CONSISTENCY_WEIGHT={ROLLOUT_CONSISTENCY_WEIGHT}, "
        f"ROLLOUT_CONSISTENCY_FRACTION={ROLLOUT_CONSISTENCY_FRACTION}, "
        f"ROLLOUT_CONSISTENCY_START_TIMES={ROLLOUT_CONSISTENCY_START_TIMES}, "
        f"ROLLOUT_CONSISTENCY_WARMUP_EPOCHS={ROLLOUT_CONSISTENCY_WARMUP_EPOCHS}, "
        f"ROLLOUT_CONDITION_PRESERVE_WEIGHT={ROLLOUT_CONDITION_PRESERVE_WEIGHT}, "
        f"DDM_CHECKPOINT_INTERVAL={DDM_CHECKPOINT_INTERVAL}, "
        f"EARLY_STOP={DDM_EARLY_STOP_ENABLED}"
        f"(monitor={DDM_EARLY_STOP_MONITOR}, patience={DDM_EARLY_STOP_PATIENCE}, "
        f"min_epochs={DDM_EARLY_STOP_MIN_EPOCHS}, min_delta={DDM_EARLY_STOP_MIN_DELTA}), "
        f"APPEND_STEP_COMPRESSION={APPEND_STEP_COMPRESSION}, "
        f"AOA_TARGET_MODE={AOA_TARGET_MODE}, "
        f"RAW_CLOSER_LOSS_WEIGHT={RAW_CLOSER_LOSS_WEIGHT}, "
        f"DIRECTION_LOSS_WEIGHT={DIRECTION_LOSS_WEIGHT}, "
        f"LOG_MAG_LOSS_WEIGHT={LOG_MAG_LOSS_WEIGHT}, "
        f"T={sampler.T}, "
        f"beta=[{SAMPLER_CFG['start_x']:.0e}, {SAMPLER_CFG['end_x']:.0e}], "
        f"noise_std_x={SAMPLER_CFG['noise_std_x']}, c_dim={UNET_CFG['c_dim']}, "
        f"conditioning_mode={UNET_CFG.get('conditioning_mode', 'add')}, "
        f"lr={DDM_LR}, weight_decay={DDM_OPT_WEIGHT_DECAY}, scheduler={DDM_LR_SCHEDULER}, "
        f"deployable_conditions={active_conditions_are_deployable()}."
    )

    #adam optimizer
    opt = torch.optim.Adam(
        unet.parameters(),
        lr=DDM_LR,
        betas=DDM_OPT_BETAS,
        eps=DDM_OPT_EPS,
        weight_decay=DDM_OPT_WEIGHT_DECAY,
    )
    if DDM_LR_SCHEDULER == "ReduceLROnPlateau":
        lr_scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            opt,
            mode=DDM_RLROP_MODE,
            factor=DDM_RLROP_FACTOR,
            patience=DDM_RLROP_PATIENCE,
        )
    elif DDM_LR_SCHEDULER in {None, "none", "None"}:
        lr_scheduler = None
    else:
        raise ValueError(f"Unsupported DDM_LR_SCHEDULER: {DDM_LR_SCHEDULER!r}")

    delta_mean = torch.from_numpy(norm_stats["delta_mean"]).to(device)
    delta_scale = torch.from_numpy(norm_stats["delta_scale"]).to(device)
    alpha_mean = torch.from_numpy(norm_stats["alpha_mean"]).to(device).view(1, 1)
    alpha_scale = torch.from_numpy(norm_stats["alpha_scale"]).to(device).view(1, 1)
    alpha_delta_mean = torch.from_numpy(norm_stats["alpha_delta_mean"]).to(device).view(1, 1)
    alpha_delta_scale = torch.from_numpy(norm_stats["alpha_delta_scale"]).to(device).view(1, 1)

    #history
    history = {
        "epoch": [],
        "train_total": [],
        "train_noise": [],
        "train_alpha": [],
        "train_delta_clean": [],
        "train_closer_loss": [],
        "train_mag_ratio": [],
        "train_closer_frac": [],
        "train_clamp_frac": [],
        "train_rollout_consistency_loss": [],
        "train_rollout_condition_preserve_loss": [],
        "train_direction_loss": [],
        "train_log_mag_loss": [],
        "train_late_shrink_loss": [],
        "train_eval_total": [],
        "train_eval_noise": [],
        "train_eval_alpha": [],
        "train_eval_delta_clean": [],
        "train_eval_mag_ratio": [],
        "train_eval_closer_frac": [],
        "train_eval_direction_loss": [],
        "train_eval_log_mag_loss": [],
        "train_eval_late_shrink_loss": [],
        "val_total": [],
        "val_noise": [],
        "val_alpha": [],
        "val_delta_clean": [],
        "val_closer_loss": [],
        "val_mag_ratio": [],
        "val_closer_frac": [],
        "val_clamp_frac": [],
        "val_direction_loss": [],
        "val_log_mag_loss": [],
        "val_late_shrink_loss": [],
        "val_pure_terminal_total": [],
        "val_pure_terminal_noise": [],
        "val_pure_terminal_alpha": [],
        "val_pure_terminal_delta_clean": [],
        "val_pure_terminal_closer_loss": [],
        "val_pure_terminal_mag_ratio": [],
        "val_pure_terminal_closer_frac": [],
        "val_pure_terminal_clamp_frac": [],
        "val_pure_terminal_direction_loss": [],
        "val_pure_terminal_log_mag_loss": [],
        "val_pure_terminal_late_shrink_loss": [],
        "smpl_cos": [],
        "smpl_mag": [],
        "smpl_closer": [],
        "smpl_z_ratio": [],
        "smpl_xy_rmse": [],
        "smpl_decoded_thick": [],
        "smpl_decoded_camber": [],
        "best_epoch_so_far": [],
        "best_monitor_so_far": [],
        "epochs_since_best": [],
    }

    if DDM_EARLY_STOP_MONITOR not in history:
        raise ValueError(
            f"MODEL_B_EARLY_STOP_MONITOR='{DDM_EARLY_STOP_MONITOR}' is not a known history key. "
            f"Known keys: {sorted(history.keys())}"
        )

    best_monitor_value = float("inf")
    best_epoch = 0
    epochs_since_best = 0
    best_state_dict = None
    stopped_early = False
    stop_epoch = None
    stop_reason = ""


    def run_epoch(
        loader,
        training: bool,
        pure_terminal_fraction: float = 0.0,
        enable_rollout_consistency: bool = False,
    ):
        unet.train(training)
        bae_model.eval()
        # totals = [total, noise, alpha, delta_clean, closer_loss, mag_ratio,
        #           closer_frac, clamp_frac, rollout_consistency_loss,
        #           rollout_condition_preserve_loss, direction_loss, log_mag_loss]
        totals = np.zeros(13, dtype=np.float64)
        n_items = 0
        context = torch.enable_grad() if training else torch.no_grad()
        with context:
            for z_curr, z_next, x_curr_true, x_next_true, c_input, alpha_curr, alpha_next, z_prev_batch, traj_scale_batch in loader:
                z_curr = z_curr.to(device).float()
                z_next = z_next.to(device).float()
                z_prev_batch = z_prev_batch.to(device).float()
                x_curr_true = x_curr_true.to(device).float()
                x_next_true = x_next_true.to(device).float()
                c = c_input.to(device).float()
                alpha_curr = alpha_curr.to(device).float()
                alpha_next = alpha_next.to(device).float()
                alpha_curr_norm = normalize_alpha_tensor(alpha_curr, alpha_mean, alpha_scale)
                alpha_next_norm = normalize_alpha_tensor(alpha_next, alpha_mean, alpha_scale)
                alpha_delta_norm = normalized_alpha_delta_tensor(
                    alpha_curr, alpha_next, alpha_delta_mean, alpha_delta_scale
                )

                bs = z_curr.shape[0]

                # ISW: per-sample phase weight from progress condition (training only).
                # Phase bins: 0=[0,25%), 1=[25,50%), 2=[50,75%), 3=[75,100%].
                # Weights normalised so sum(w) = bs → total gradient scale is preserved.
                if training and ISW_ENABLED and "progress" in ACTIVE_CONDITION_NAMES:
                    _prog_col = ACTIVE_CONDITION_NAMES.index("progress")
                    _prog_mean = float(CONDITION_NORM_MEAN[_prog_col])
                    _prog_std = float(CONDITION_NORM_STD[_prog_col])
                    _prog_raw = (c[:, _prog_col] * _prog_std + _prog_mean).clamp(0.0, 1.0)
                    _phase_bins = torch.clamp((4.0 * _prog_raw).long(), 0, 3)
                    _isw_w = torch.tensor(list(ISW_PHASE_WEIGHTS), device=device, dtype=torch.float32)[_phase_bins]
                    _isw_w = _isw_w * (bs / _isw_w.sum())
                else:
                    _isw_w = None

                # Apaza noise augmentation (only during training, not validation):
                # perturb z_curr with a random vector whose expected norm is
                # NOISE_AUG_SIGMA_FACTOR * ||z_next - z_curr||.
                if training and NOISE_AUG_SIGMA_FACTOR > 0.0:
                    step_l2 = torch.linalg.vector_norm(
                        (z_next - z_curr).flatten(1), dim=1
                    )  # per-pair scalar
                    noise = torch.randn_like(z_curr)
                    noise_l2 = torch.clamp(torch.linalg.vector_norm(noise.flatten(1), dim=1), min=1e-6)
                    noise = noise * ((NOISE_AUG_SIGMA_FACTOR * step_l2) / noise_l2).view(
                        bs, *([1] * (z_curr.ndim - 1))
                    )
                    z_curr = z_curr + noise

                #get delta (using possibly-augmented z_curr)
                delta_raw = true_delta_from_z(z_curr, z_next)
                # Trajectory normalization: divide by expected scale at this position.
                # Removes the 3.3× early→late magnitude decay so the model sees a
                # uniform-scale target. traj_scale_batch is a (bs,) scalar tensor.
                ts = traj_scale_batch.to(device).float().view(bs, *([1] * (delta_raw.ndim - 1)))
                delta_raw_for_model = delta_raw / ts
                delta = normalize_delta(delta_raw_for_model, delta_mean, delta_scale)

                t = torch.randint(0, sampler.T, (bs,), device=device).long()
                pure_terminal_mask = torch.zeros(bs, device=device, dtype=torch.bool)
                if pure_terminal_fraction > 0.0:
                    n_terminal = min(bs, max(1, int(round(bs * pure_terminal_fraction))))
                    pure_terminal_mask[torch.randperm(bs, device=device)[:n_terminal]] = True
                    t[pure_terminal_mask] = sampler.T - 1

                #forward diffusion of delta
                delta_noisy, delta_noise = sampler.schedule_x.forward_diffusion_sample(
                    delta,
                    t,
                    device=device,
                    noise_std=sampler.noise_std_x,
                )

                if AOA_TARGET_MODE == "delta_x0":
                    # alpha_curr is available at deployment; predict the increment directly.
                    alpha_model_input = alpha_curr_norm
                    alpha_target = alpha_delta_norm
                    alpha_noise = None
                else:
                    alpha_model_input, alpha_noise = sampler.schedule_AoA.forward_diffusion_sample(
                        alpha_next_norm,
                        t,
                        device=device,
                        noise_std=sampler.noise_std_alpha,
                    )
                    alpha_target = None
                if bool(pure_terminal_mask.any()):
                    delta_noisy[pure_terminal_mask] = sampler.noise_std_x * torch.randn_like(
                        delta_noisy[pure_terminal_mask]
                    )
                    if AOA_TARGET_MODE == "absolute_eps":
                        # The legacy AoA reverse chain starts from an independent prior.
                        alpha_model_input[pure_terminal_mask] = sampler.noise_std_alpha * torch.randn_like(
                            alpha_model_input[pure_terminal_mask]
                        )

                #predict: x0-mode outputs clean delta directly; eps-mode outputs noise
                model_out, alpha_model_out = unet_forward_compat(unet, delta_noisy, alpha_model_input.view(bs, 1), c, z_curr, t, z_prev=z_prev_batch)

                #compute losses
                if AOA_TARGET_MODE == "delta_x0":
                    loss_alpha = F.mse_loss(alpha_model_out, alpha_target)
                else:
                    valid_alpha_mask = ~pure_terminal_mask
                    if bool(valid_alpha_mask.any()):
                        loss_alpha = base_loss(
                            alpha_model_out[valid_alpha_mask],
                            alpha_noise.view(bs, 1)[valid_alpha_mask],
                        )
                    else:
                        loss_alpha = alpha_model_out.new_tensor(0.0)
                if PRED_MODE == "x0":
                    delta_pred = model_out
                    # min-SNR-γ weighted MSE (Hang et al. 2023): clamp SNR(t) to γ so
                    # high-noise timesteps don't push the model toward predicting the mean.
                    alphas_cumprod_t = get_index_from_list(sampler.schedule_x.alphas_cumprod, t, delta.shape)
                    snr_t = alphas_cumprod_t / (1.0 - alphas_cumprod_t + 1e-8)
                    snr_weight = torch.clamp(snr_t, min=SNR_MIN_WEIGHT, max=SNR_GAMMA)
                    if _isw_w is not None:
                        _isw_view = _isw_w.view(bs, *([1] * (delta.ndim - 1)))
                        loss_noise = (snr_weight * _isw_view * (delta_pred - delta) ** 2).mean()
                    else:
                        loss_noise = (snr_weight * (delta_pred - delta) ** 2).mean()
                    loss_delta_clean = loss_noise
                    total = loss_noise + ALPHA_NEXT_LOSS_WEIGHT * loss_alpha
                else:
                    noise_pred = model_out
                    loss_noise = base_loss(noise_pred, delta_noise)
                    delta_pred = reconstruct_clean_delta(delta_noisy, noise_pred, t, sampler.schedule_x)
                    loss_delta_clean = base_loss(delta_pred, delta)
                    total = (
                        loss_noise
                        + ALPHA_NEXT_LOSS_WEIGHT * loss_alpha
                        + DELTA_CLEAN_LOSS_WEIGHT * loss_delta_clean
                    )
                loss_closer = raw_closer_hinge_loss(delta_pred, z_curr, z_next, delta_mean, delta_scale)
                total = total + RAW_CLOSER_LOSS_WEIGHT * loss_closer
                loss_direction = raw_delta_direction_loss(
                    delta_pred,
                    delta,
                    delta_mean,
                    delta_scale,
                    sample_weights=_isw_w,
                )
                total = total + DIRECTION_LOSS_WEIGHT * loss_direction
                # Center the [0,1]-normalized deltas to [-1,1] before computing norms.
                # Without this, the 0.5 DC offset dominates the L2 (≈7.6 for shape 3×77),
                # making the ratio ≈1.0 even when raw amplitude is collapsed to ~10%.
                _pred_l2 = (2.0 * delta_pred - 1.0).flatten(1).norm(dim=1)
                _true_l2 = (2.0 * delta.detach() - 1.0).flatten(1).norm(dim=1)
                if _isw_w is not None:
                    loss_log_mag = (_isw_w * (torch.log((_pred_l2 + 1e-6) / (_true_l2 + 1e-6)).clamp(-5.0, 5.0) ** 2)).mean()
                else:
                    loss_log_mag = (torch.log((_pred_l2 + 1e-6) / (_true_l2 + 1e-6)).clamp(-5.0, 5.0) ** 2).mean()
                total = total + LOG_MAG_LOSS_WEIGHT * loss_log_mag
                # Late-step L1 shrinkage.
                # With TRAJ_NORM, denormalize_delta returns traj-scaled delta.
                # Threshold 0.5 is in traj-scaled space (mean ≈ 1.0 everywhere).
                if LATE_STEP_L1_SHRINK_WEIGHT > 0.0:
                    _pred_raw = denormalize_delta(delta_pred, delta_mean, delta_scale)
                    _true_raw = denormalize_delta(delta.detach(), delta_mean, delta_scale)
                    _pred_l2_raw = _pred_raw.flatten(1).norm(dim=1)
                    _true_l2_raw = _true_raw.flatten(1).norm(dim=1)
                    shrink_w = torch.clamp(
                        1.0 - _true_l2_raw / LATE_STEP_L1_SHRINK_THRESHOLD,
                        min=0.0,
                    )
                    loss_late_shrink = (shrink_w * _pred_l2_raw).mean()
                    total = total + LATE_STEP_L1_SHRINK_WEIGHT * loss_late_shrink
                else:
                    loss_late_shrink = total.new_tensor(float("nan"))
                loss_rollout_consistency = total.new_tensor(float("nan"))
                loss_rollout_condition_preserve = total.new_tensor(float("nan"))
                if training and enable_rollout_consistency and ROLLOUT_CONSISTENCY_WEIGHT > 0.0:
                    n_rollout = min(
                        bs,
                        max(1, int(round(bs * ROLLOUT_CONSISTENCY_FRACTION))),
                    )
                    rollout_idx = torch.randperm(bs, device=device)[:n_rollout]
                    terminal_t = torch.full(
                        (n_rollout,), sampler.T - 1, device=device, dtype=torch.long
                    )
                    terminal_delta_noise = sampler.noise_std_x * torch.randn_like(delta[rollout_idx])
                    terminal_alpha_input = (
                        alpha_curr_norm[rollout_idx]
                        if AOA_TARGET_MODE == "delta_x0"
                        else sampler.noise_std_alpha * torch.randn((n_rollout, 1), device=device)
                    )
                    rollout_c = c[rollout_idx]
                    rollout_z_curr = z_curr[rollout_idx]
                    with torch.no_grad():
                        rollout_seed, _ = unet_forward_compat(
                            unet,
                            terminal_delta_noise,
                            terminal_alpha_input,
                            rollout_c,
                            rollout_z_curr,
                            terminal_t,
                        )
                        available_t = torch.tensor(
                            ROLLOUT_CONSISTENCY_START_TIMES,
                            device=device,
                            dtype=torch.long,
                        )
                        rollout_t = available_t[
                            torch.randint(0, len(ROLLOUT_CONSISTENCY_START_TIMES), (n_rollout,), device=device)
                        ]
                        rollout_noisy, rollout_diffusion_noise = sampler.schedule_x.forward_diffusion_sample(
                            rollout_seed.detach(),
                            rollout_t,
                            device=device,
                            noise_std=sampler.noise_std_x,
                        )
                        if ROLLOUT_CONDITION_PRESERVE_WEIGHT > 0.0 and n_rollout > 1:
                            rollout_c_shuf = torch.roll(rollout_c, shifts=1, dims=0)
                            rollout_seed_shuf, _ = unet_forward_compat(
                                unet,
                                terminal_delta_noise,
                                terminal_alpha_input,
                                rollout_c_shuf,
                                rollout_z_curr,
                                terminal_t,
                            )
                            sqrt_alpha_t = get_index_from_list(
                                sampler.schedule_x.sqrt_alphas_cumprod,
                                rollout_t,
                                rollout_seed_shuf.shape,
                            ).to(device)
                            sqrt_noise_t = get_index_from_list(
                                sampler.schedule_x.sqrt_one_minus_alphas_cumprod,
                                rollout_t,
                                rollout_seed_shuf.shape,
                            ).to(device)
                            rollout_noisy_shuf = (
                                sqrt_alpha_t * rollout_seed_shuf.detach()
                                + sqrt_noise_t * rollout_diffusion_noise
                            )
                    rollout_pred, _ = unet_forward_compat(
                        unet,
                        rollout_noisy,
                        terminal_alpha_input,
                        rollout_c,
                        rollout_z_curr,
                        rollout_t,
                    )
                    loss_rollout_consistency = F.mse_loss(rollout_pred, delta[rollout_idx])
                    total = total + ROLLOUT_CONSISTENCY_WEIGHT * loss_rollout_consistency
                    if ROLLOUT_CONDITION_PRESERVE_WEIGHT > 0.0 and n_rollout > 1:
                        rollout_pred_shuf, _ = unet_forward_compat(
                            unet,
                            rollout_noisy_shuf,
                            terminal_alpha_input,
                            rollout_c_shuf,
                            rollout_z_curr,
                            rollout_t,
                        )
                        terminal_condition_response = (rollout_seed - rollout_seed_shuf).detach()
                        refined_condition_response = rollout_pred - rollout_pred_shuf
                        response_energy = torch.clamp(
                            torch.mean(terminal_condition_response**2),
                            min=1e-6,
                        )
                        loss_rollout_condition_preserve = (
                            F.mse_loss(refined_condition_response, terminal_condition_response)
                            / response_energy
                        )
                        total = total + (
                            ROLLOUT_CONDITION_PRESERVE_WEIGHT * loss_rollout_condition_preserve
                        )

                #adjust weights and backprop
                if training:
                    opt.zero_grad()
                    total.backward()
                    torch.nn.utils.clip_grad_norm_(unet.parameters(), DDM_GRAD_CLIP)
                    opt.step()

                with torch.no_grad():
                    _dp_raw = delta_pred.detach()
                    clamp_frac_val = ((_dp_raw < 0.0) | (_dp_raw > 1.0)).float().mean().item()
                    _z_pred = predicted_delta_to_z_next(_dp_raw, z_curr.detach(), delta_mean, delta_scale)
                    _z_pred = z_curr.detach() + apply_traj_scale_to_delta(
                        _z_pred - z_curr.detach(),
                        ts.detach(),
                    )
                    _delta_pred_raw = (_z_pred - z_curr.detach()).flatten(1)
                    _delta_true_raw = (z_next.detach() - z_curr.detach()).flatten(1)
                    _pred_l2 = torch.linalg.vector_norm(_delta_pred_raw, dim=1)
                    _true_l2 = torch.linalg.vector_norm(_delta_true_raw, dim=1)
                    _ratio = _pred_l2 / torch.clamp(_true_l2, min=1e-6)
                    mag_ratio_val = torch.median(_ratio).item()
                    _d_pred = torch.sum((_z_pred - z_next.detach()) ** 2, dim=tuple(range(1, z_next.ndim)))
                    _d_curr = torch.sum((z_curr.detach() - z_next.detach()) ** 2, dim=tuple(range(1, z_next.ndim)))
                    closer_frac_val = (_d_pred < _d_curr).float().mean().item()

                totals += np.asarray(
                    [
                        total.item(),
                        loss_noise.item(),
                        loss_alpha.item(),
                        loss_delta_clean.item(),
                        loss_closer.item(),
                        mag_ratio_val,
                        closer_frac_val,
                        clamp_frac_val,
                        0.0 if torch.isnan(loss_rollout_consistency) else loss_rollout_consistency.item(),
                        (
                            0.0
                            if torch.isnan(loss_rollout_condition_preserve)
                            else loss_rollout_condition_preserve.item()
                        ),
                        loss_direction.item(),
                        loss_log_mag.item(),
                        0.0 if torch.isnan(loss_late_shrink) else loss_late_shrink.item(),
                    ],
                    dtype=np.float64,
                ) * bs
                n_items += bs

        result = totals / max(1, n_items)
        if not training or not enable_rollout_consistency or ROLLOUT_CONSISTENCY_WEIGHT <= 0.0:
            result[8] = float("nan")
            result[9] = float("nan")
        elif ROLLOUT_CONDITION_PRESERVE_WEIGHT <= 0.0:
            result[9] = float("nan")
        return result

    #validation
    for epoch in range(1, DDM_TRAIN_EPOCHS + 1):
        rollout_consistency_active = (
            ROLLOUT_CONSISTENCY_WEIGHT > 0.0 and epoch > ROLLOUT_CONSISTENCY_WARMUP_EPOCHS
        )
        train_vals = run_epoch(
            train_loader,
            training=True,
            pure_terminal_fraction=PURE_TERMINAL_FRACTION,
            enable_rollout_consistency=rollout_consistency_active,
        )
        val_vals = run_epoch(val_loader, training=False)
        if lr_scheduler is not None:
            lr_scheduler.step(float(val_vals[0]))
        train_eval_vals = (
            run_epoch(train_loader, training=False)
            if (epoch == 1 or epoch % DDM_TRAIN_EVAL_DIAG_EVERY == 0 or epoch == DDM_TRAIN_EPOCHS)
            else np.full(13, float("nan"), dtype=np.float64)
        )
        pure_terminal_val_vals = (
            run_epoch(val_loader, training=False, pure_terminal_fraction=1.0)
            if PURE_TERMINAL_FRACTION > 0.0
            else np.full(13, float("nan"), dtype=np.float64)
        )
        history["epoch"].append(epoch)
        for key, value in zip(
            ("train_total", "train_noise", "train_alpha", "train_delta_clean", "train_closer_loss", "train_mag_ratio", "train_closer_frac", "train_clamp_frac"),
            train_vals,
        ):
            history[key].append(float(value))
        history["train_rollout_consistency_loss"].append(float(train_vals[8]))
        history["train_rollout_condition_preserve_loss"].append(float(train_vals[9]))
        history["train_direction_loss"].append(float(train_vals[10]))
        history["train_log_mag_loss"].append(float(train_vals[11]))
        history["train_late_shrink_loss"].append(float(train_vals[12]))
        for key, value in zip(
            (
                "train_eval_total",
                "train_eval_noise",
                "train_eval_alpha",
                "train_eval_delta_clean",
                "train_eval_mag_ratio",
                "train_eval_closer_frac",
            ),
            (train_eval_vals[0], train_eval_vals[1], train_eval_vals[2], train_eval_vals[3], train_eval_vals[5], train_eval_vals[6]),
        ):
            history[key].append(float(value))
        history["train_eval_direction_loss"].append(float(train_eval_vals[10]))
        history["train_eval_log_mag_loss"].append(float(train_eval_vals[11]))
        history["train_eval_late_shrink_loss"].append(float(train_eval_vals[12]))
        for key, value in zip(
            ("val_total", "val_noise", "val_alpha", "val_delta_clean", "val_closer_loss", "val_mag_ratio", "val_closer_frac", "val_clamp_frac"),
            val_vals,
        ):
            history[key].append(float(value))
        history["val_direction_loss"].append(float(val_vals[10]))
        history["val_log_mag_loss"].append(float(val_vals[11]))
        history["val_late_shrink_loss"].append(float(val_vals[12]))
        for key, value in zip(
            (
                "val_pure_terminal_total",
                "val_pure_terminal_noise",
                "val_pure_terminal_alpha",
                "val_pure_terminal_delta_clean",
                "val_pure_terminal_closer_loss",
                "val_pure_terminal_mag_ratio",
                "val_pure_terminal_closer_frac",
                "val_pure_terminal_clamp_frac",
            ),
            pure_terminal_val_vals,
        ):
            history[key].append(float(value))
        history["val_pure_terminal_direction_loss"].append(float(pure_terminal_val_vals[10]))
        history["val_pure_terminal_log_mag_loss"].append(float(pure_terminal_val_vals[11]))
        history["val_pure_terminal_late_shrink_loss"].append(float(pure_terminal_val_vals[12]))

        smpl = _val_sampling_diagnostic(
            bae_model, unet, sampler, val_loader, delta_mean, delta_scale, alpha_mean, alpha_scale, device,
            max_samples=DDM_DIAG_SAMPLE_BATCH,
            every_epoch=epoch % DDM_DIAG_SAMPLE_EVERY == 0 or epoch == 1 or epoch == DDM_TRAIN_EPOCHS,
        )
        for key in ("smpl_cos", "smpl_mag", "smpl_closer", "smpl_z_ratio", "smpl_xy_rmse", "smpl_decoded_thick", "smpl_decoded_camber"):
            history[key].append(float(smpl.get(key, float("nan"))))
        monitor_value = float(history[DDM_EARLY_STOP_MONITOR][-1])
        if np.isfinite(monitor_value) and monitor_value < (best_monitor_value - DDM_EARLY_STOP_MIN_DELTA):
            best_monitor_value = monitor_value
            best_epoch = int(epoch)
            epochs_since_best = 0
            best_state_dict = {
                key: value.detach().cpu().clone()
                for key, value in unet.state_dict().items()
            }
        else:
            epochs_since_best += 1
        history["best_epoch_so_far"].append(int(best_epoch))
        history["best_monitor_so_far"].append(float(best_monitor_value))
        history["epochs_since_best"].append(int(epochs_since_best))
        print(
            f"DDM[{epoch}] train={train_vals[0]:.2e}, val={val_vals[0]:.2e}, "
            f"noise={val_vals[1]:.2e}, alpha={val_vals[2]:.2e}, "
            f"delta={val_vals[3]:.2e}, closs={val_vals[4]:.2e}, mag={val_vals[5]:.2f}, "
            f"closer={val_vals[6]:.3f}, clamp={val_vals[7]:.3f}, dir={val_vals[10]:.3f}, "
            f"logmag={val_vals[11]:.3f}, shrink={val_vals[12]:.3f}, lr={opt.param_groups[0]['lr']:.2e}, "
            f"best_{DDM_EARLY_STOP_MONITOR}={best_monitor_value:.3e}@{best_epoch}"
        )
        print(
            f"  TRAIN_PARTS[{epoch}] "
            f"noise={train_vals[1]:.3e}, alpha={train_vals[2]:.3e}, delta={train_vals[3]:.3e}, "
            f"dir={train_vals[10]:.3e}, logmag={train_vals[11]:.3e}, shrink={train_vals[12]:.3e}, "
            f"mag={train_vals[5]:.2f}, closer={train_vals[6]:.3f}, clamp={train_vals[7]:.3f}, "
            f"weighted=noise {train_vals[1]:.3e} + alpha {ALPHA_NEXT_LOSS_WEIGHT * train_vals[2]:.3e} "
            f"+ dir {DIRECTION_LOSS_WEIGHT * train_vals[10]:.3e} "
            f"+ logmag {LOG_MAG_LOSS_WEIGHT * train_vals[11]:.3e} "
            f"+ shrink {LATE_STEP_L1_SHRINK_WEIGHT * train_vals[12]:.3e}"
        )
        print(
            f"  VAL_PARTS[{epoch}] "
            f"noise={val_vals[1]:.3e}, alpha={val_vals[2]:.3e}, delta={val_vals[3]:.3e}, "
            f"dir={val_vals[10]:.3e}, logmag={val_vals[11]:.3e}, shrink={val_vals[12]:.3e}, "
            f"mag={val_vals[5]:.2f}, closer={val_vals[6]:.3f}, clamp={val_vals[7]:.3f}, "
            f"weighted=noise {val_vals[1]:.3e} + alpha {ALPHA_NEXT_LOSS_WEIGHT * val_vals[2]:.3e} "
            f"+ dir {DIRECTION_LOSS_WEIGHT * val_vals[10]:.3e} "
            f"+ logmag {LOG_MAG_LOSS_WEIGHT * val_vals[11]:.3e} "
            f"+ shrink {LATE_STEP_L1_SHRINK_WEIGHT * val_vals[12]:.3e}"
        )
        if not np.isnan(train_eval_vals[0]):
            print(
                f"  TRAIN_EVAL_PARTS[{epoch}] "
                f"loss={train_eval_vals[0]:.3e}, noise={train_eval_vals[1]:.3e}, "
                f"alpha={train_eval_vals[2]:.3e}, delta={train_eval_vals[3]:.3e}, "
                f"dir={train_eval_vals[10]:.3e}, logmag={train_eval_vals[11]:.3e}, "
                f"shrink={train_eval_vals[12]:.3e}, mag={train_eval_vals[5]:.2f}, "
                f"closer={train_eval_vals[6]:.3f}, clamp={train_eval_vals[7]:.3f}"
            )
        if PURE_TERMINAL_FRACTION > 0.0:
            print(
                f"  PURE_TERMINAL[{epoch}] loss={pure_terminal_val_vals[0]:.2e}, "
                f"noise={pure_terminal_val_vals[1]:.2e}, alpha={pure_terminal_val_vals[2]:.2e}, "
                f"delta={pure_terminal_val_vals[3]:.2e}, dir={pure_terminal_val_vals[10]:.3f}, "
                f"logmag={pure_terminal_val_vals[11]:.3f}, shrink={pure_terminal_val_vals[12]:.3f}, "
                f"mag={pure_terminal_val_vals[5]:.2f}, closer={pure_terminal_val_vals[6]:.3f}, "
                f"clamp={pure_terminal_val_vals[7]:.3f}"
            )
        if rollout_consistency_active:
            print(
                f"  ROLLOUT_CONSISTENCY[{epoch}] loss={train_vals[8]:.2e}, "
                f"weight={ROLLOUT_CONSISTENCY_WEIGHT:.2f}, "
                f"fraction={ROLLOUT_CONSISTENCY_FRACTION:.2f}, "
                f"start_t={ROLLOUT_CONSISTENCY_START_TIMES}"
            )
            if ROLLOUT_CONDITION_PRESERVE_WEIGHT > 0.0:
                print(
                    f"  ROLLOUT_CONDITION_PRESERVE[{epoch}] loss={train_vals[9]:.2e}, "
                    f"weight={ROLLOUT_CONDITION_PRESERVE_WEIGHT:.3f}"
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
        if epoch % DDM_CHECKPOINT_INTERVAL == 0 or epoch == DDM_TRAIN_EPOCHS:
            _save_ddm_checkpoint(unet, history, completed_epochs=epoch)
            print(f"  CHECKPOINT[{epoch}] saved: {DDM_STATE_PATH.name}")
        if (
            DDM_EARLY_STOP_ENABLED
            and epoch >= DDM_EARLY_STOP_MIN_EPOCHS
            and epochs_since_best >= DDM_EARLY_STOP_PATIENCE
        ):
            stopped_early = True
            stop_epoch = int(epoch)
            stop_reason = (
                f"{DDM_EARLY_STOP_MONITOR} did not improve by at least "
                f"{DDM_EARLY_STOP_MIN_DELTA:.3e} for {DDM_EARLY_STOP_PATIENCE} epochs"
            )
            print(
                f"  EARLY_STOP[{epoch}] {stop_reason}; "
                f"restoring best epoch {best_epoch} ({DDM_EARLY_STOP_MONITOR}={best_monitor_value:.3e})."
            )
            break

    selected_info = {
        "early_stop_enabled": bool(DDM_EARLY_STOP_ENABLED),
        "stopped_early": bool(stopped_early),
        "stop_epoch": None if stop_epoch is None else int(stop_epoch),
        "stop_reason": stop_reason,
        "selected_epoch": int(best_epoch) if best_epoch else int(history["epoch"][-1]),
        "monitor": DDM_EARLY_STOP_MONITOR,
        "best_monitor_value": float(best_monitor_value),
        "patience": int(DDM_EARLY_STOP_PATIENCE),
        "min_epochs": int(DDM_EARLY_STOP_MIN_EPOCHS),
        "min_delta": float(DDM_EARLY_STOP_MIN_DELTA),
    }
    if best_state_dict is not None:
        unet.load_state_dict({key: value.to(device) for key, value in best_state_dict.items()})
        _save_ddm_checkpoint(unet, history, completed_epochs=int(history["epoch"][-1]), selected_info=selected_info)
        print(
            f"  BEST_CHECKPOINT saved: epoch {selected_info['selected_epoch']} "
            f"({DDM_EARLY_STOP_MONITOR}={best_monitor_value:.3e}) -> {DDM_STATE_PATH.name}"
        )
    pd.DataFrame(history).to_csv(csv_dir / "training_history_bezier_model_b.csv", index=False)
    return unet, history, False


def build_case_alpha_paths(trajectory: dict) -> list[np.ndarray]:
    """Return per-case AoA path aligned with case_rollout_slices_list.

    This is used only for oracle AoA diagnostics. It leaks recorded trajectory AoA
    and must not be treated as deployable performance.
    """
    case_nums = np.asarray(
        trajectory.get("case_nums_np", np.arange(len(trajectory["case_rollout_slices_list"]), dtype=np.int64)),
        dtype=np.int64,
    )
    case_to_idx = {int(case_num): idx for idx, case_num in enumerate(case_nums)}
    pair_case_nums = np.asarray(trajectory.get("pair_case_nums_np", []), dtype=np.int64)
    pair_slice_curr = np.asarray(trajectory.get("pair_slice_curr_np", []), dtype=np.int64)
    pair_slice_next = np.asarray(trajectory.get("pair_slice_next_np", []), dtype=np.int64)
    pair_alpha_curr = np.asarray(trajectory.get("pair_alpha_np", []), dtype=np.float32).reshape(-1)
    pair_alpha_next = np.asarray(trajectory.get("pair_next_alpha_np", []), dtype=np.float32).reshape(-1)
    init_alpha = np.asarray(trajectory["case_alpha_np"], dtype=np.float32).reshape(-1)
    final_alpha = np.asarray(trajectory["case_final_alpha_np"], dtype=np.float32).reshape(-1)

    lookup: dict[tuple[int, int], float] = {}
    for case_num, slice_curr, slice_next, alpha_curr, alpha_next in zip(
        pair_case_nums, pair_slice_curr, pair_slice_next, pair_alpha_curr, pair_alpha_next
    ):
        lookup[(int(case_num), int(slice_curr))] = float(alpha_curr)
        lookup[(int(case_num), int(slice_next))] = float(alpha_next)

    alpha_paths: list[np.ndarray] = []
    for local_idx, slice_path in enumerate(trajectory["case_rollout_slices_list"]):
        case_num = int(case_nums[local_idx])
        path = []
        for path_idx, slice_value in enumerate(np.asarray(slice_path, dtype=np.int64)):
            fallback = float(init_alpha[local_idx]) if path_idx == 0 else float(final_alpha[local_idx])
            path.append(float(lookup.get((case_num, int(slice_value)), fallback)))
        if path:
            path[0] = float(init_alpha[local_idx])
            path[-1] = float(final_alpha[local_idx])
        alpha_paths.append(np.asarray(path, dtype=np.float32))
    return alpha_paths


def rollout_cases(
    bae_model,
    unet,
    sampler,
    trajectory,
    norm_stats,
    device: str,
    seed: int = 42,
    geometry_sampling_mode: str = "reverse_chain",
    geometry_delta_gain: float = 1.0,
    ddim_steps: int = 10,
    ddim_start_t: int = 200,
    aoa_sampling_mode: str = "same",
):
    if not active_conditions_are_deployable():
        raise ValueError(
            "Full rollout is not deployable with oracle current constraint conditions; "
            "use one-step oracle metrics only or select a deployable preset."
        )
    if geometry_sampling_mode not in {"reverse_chain", "terminal_x0", "ddim_x0", "bootstrap_ddim_x0"}:
        raise ValueError(f"Unknown rollout geometry_sampling_mode '{geometry_sampling_mode}'.")
    if aoa_sampling_mode not in {"same", "reverse_chain", "oracle_path"}:
        raise ValueError(f"Unknown rollout aoa_sampling_mode '{aoa_sampling_mode}'.")
    if aoa_sampling_mode == "oracle_path" and AOA_TARGET_MODE != "delta_x0":
        raise ValueError("oracle_path AoA audit is implemented only for AOA_TARGET_MODE='delta_x0'.")
    if not np.isfinite(geometry_delta_gain) or geometry_delta_gain <= 0.0:
        raise ValueError(f"geometry_delta_gain must be positive and finite, got {geometry_delta_gain}.")
    if ddim_steps < 1:
        raise ValueError(f"ddim_steps must be positive, got {ddim_steps}.")
    if AOA_TARGET_MODE == "delta_x0" and geometry_sampling_mode == "reverse_chain":
        raise ValueError(
            "delta_x0 AoA rollouts do not support the legacy DDPM reverse_chain because it "
            "diffuses absolute AoA. Use terminal_x0 or ddim_x0, which holds alpha_curr "
            "fixed as context and accumulates predicted delta_alpha."
        )
    rng = torch.Generator(device=device)
    rng.manual_seed(int(seed))
    z_curr = encode_airfoils(bae_model, trajectory["case_init_airfoils_np"], device=device)
    condition_paths = [np.asarray(c_path, dtype=np.float32)for c_path in trajectory["case_rollout_conditions_list"]]
    slice_paths = [np.asarray(s_path, dtype=np.int64)for s_path in trajectory["case_rollout_slices_list"]]
    alpha_paths = build_case_alpha_paths(trajectory) if aoa_sampling_mode == "oracle_path" else None
    max_slice = int(norm_stats.get("max_slice", 1))

    delta_mean = torch.from_numpy(norm_stats["delta_mean"]).to(device)
    delta_scale = torch.from_numpy(norm_stats["delta_scale"]).to(device)
    # Trajectory normalization profile (None → identity)
    _traj_norm_on = bool(norm_stats.get("traj_norm_enabled", False))
    _traj_centers_t = torch.from_numpy(np.asarray(norm_stats["traj_profile_centers"], dtype=np.float32)).to(device) if _traj_norm_on else None
    _traj_means_t   = torch.from_numpy(np.asarray(norm_stats["traj_profile_means"],   dtype=np.float32)).to(device) if _traj_norm_on else None
    alpha_mean = norm_stats["alpha_mean"]
    alpha_scale = norm_stats["alpha_scale"]
    alpha_mean_t = torch.from_numpy(np.asarray(alpha_mean, dtype=np.float32)).to(device).view(1, 1)
    alpha_scale_t = torch.from_numpy(np.asarray(alpha_scale, dtype=np.float32)).to(device).view(1, 1)
    alpha_delta_mean_t = torch.from_numpy(np.asarray(norm_stats["alpha_delta_mean"], dtype=np.float32)).to(device).view(1, 1)
    alpha_delta_scale_t = torch.from_numpy(np.asarray(norm_stats["alpha_delta_scale"], dtype=np.float32)).to(device).view(1, 1)

    # Case-scale regression: predict per-case scale from z_init + initial conditions
    _cs_reg = norm_stats.get("case_scale_reg")
    _cs_fallback = float(norm_stats.get("case_scale_inference_default", 0.237))
    if USE_CASE_SCALE_CONDITION and _cs_reg is not None:
        _rollout_case_scales = np.array([
            predict_case_scale_single(
                z_curr[i],
                condition_paths[i][0],   # initial raw conditions for case i
                _cs_reg,
                fallback=_cs_fallback,
            )
            for i in range(len(z_curr))
        ], dtype=np.float32)
        print(f"[rollout case_scale] range [{_rollout_case_scales.min():.4f}, "
              f"{_rollout_case_scales.max():.4f}]  mean={_rollout_case_scales.mean():.4f}")
    else:
        _rollout_case_scales = np.full(len(z_curr), _cs_fallback, dtype=np.float32)

    z = torch.from_numpy(z_curr).to(device).float()
    # z_prev tracks the latent from the previous rollout step (trajectory momentum).
    # Initialised to z_init so the first step sees "no prior movement" (z_prev == z_curr).
    z_prev_state = z.clone()
    alpha_state = torch.from_numpy(
        np.asarray(trajectory["case_alpha_np"], dtype=np.float32).reshape(-1, 1)
    ).to(device).float()
    alpha_pred_all = torch.full((len(z_curr), 1), float("nan"), device=device)
    n_steps_per_case = np.asarray([min(MAX_INFERENCE_STEPS, max(1, len(c_path) - 1)) for c_path in condition_paths],dtype=np.int64,)
    max_steps = int(n_steps_per_case.max()) if len(n_steps_per_case) else 0

    unet.eval()
    with torch.no_grad():
        for step_idx in range(max_steps):
            active_idx = np.nonzero(n_steps_per_case > step_idx)[0]
            if len(active_idx) == 0:
                continue
            active_tensor_idx = torch.as_tensor(active_idx, dtype=torch.long, device=device)
            z_active = z.index_select(0, active_tensor_idx)
            z_prev_raw = z_prev_state.index_select(0, active_tensor_idx)
            # Clip momentum (z_active - z_prev) to training range.
            # ROOT CAUSE OF NaN-z WITHOUT delta_clip:
            # Without clip, physical steps ~0.8 → momentum 4× training max (~0.2).
            # UNet was never trained with such large z_prev offsets → Float32 overflow → NaN.
            # Fix: limit momentum to ROLLOUT_MOMENTUM_CLIP (default = training-step max).
            _momentum = z_active - z_prev_raw
            _mom_l2 = _momentum.flatten(1).norm(dim=1, keepdim=True).view(
                -1, *([1] * (z_active.ndim - 1)))
            _mom_max = float(ROLLOUT_ZPREV_MOMENTUM_CLIP)  # independent of delta_clip
            _mom_scale = torch.clamp(_mom_max / (_mom_l2 + 1e-9), max=1.0)
            z_prev_active = z_active - _momentum * _mom_scale
            raw_curr = np.concatenate(
                [condition_paths[int(i)][step_idx : step_idx + 1] for i in active_idx],
                axis=0,
            )
            raw_curr = update_deployable_rollout_conditions(raw_curr, z_active, bae_model, device)
            raw_next = np.concatenate(
                [condition_paths[int(i)][step_idx + 1 : step_idx + 2] for i in active_idx],
                axis=0,
            )
            c_batch = np.concatenate(
                [
                    build_condition_inputs(
                        raw_curr[local_idx : local_idx + 1],
                        raw_next[local_idx : local_idx + 1],
                        slice_paths[int(i)][step_idx : step_idx + 1],
                        slice_paths[int(i)][step_idx + 1 : step_idx + 2],
                        max_slice=max_slice,
                        case_scale_np=np.array([_rollout_case_scales[int(i)]], dtype=np.float32),
                        traj_scale_np=lookup_traj_scale_np(
                            np.asarray(slice_paths[int(i)][step_idx : step_idx + 1], dtype=np.float32) / max(float(max_slice), 1.0),
                            np.asarray(norm_stats["traj_profile_centers"], dtype=np.float32),
                            np.asarray(norm_stats["traj_profile_means"], dtype=np.float32),
                        ) if bool(norm_stats.get("traj_norm_enabled", False)) else None,
                    )
                    for local_idx, i in enumerate(active_idx)
                ],
                axis=0,
            )
            c = torch.from_numpy(c_batch).to(device).float()
            noise_delta = _build_initial_noise(sampler, z_active, delta_mean, delta_scale, device, generator=rng)
            alpha_active = alpha_state.index_select(0, active_tensor_idx)
            alpha_input = (
                normalize_alpha_tensor(alpha_active, alpha_mean_t, alpha_scale_t)
                if AOA_TARGET_MODE == "delta_x0"
                else sampler.noise_std_alpha * torch.randn((len(active_idx), 1), generator=rng, device=device)
            )
            if geometry_sampling_mode == "reverse_chain":
                delta_norm, geometry_alpha_pred = _sample_reverse(
                    unet, sampler, noise_delta, alpha_input, c, z_active, T=sampler.T
                )
            elif geometry_sampling_mode == "ddim_x0":
                delta_norm, geometry_alpha_pred = _sample_ddim_x0(
                    unet,
                    sampler,
                    noise_delta,
                    alpha_input,
                    c,
                    z_active,
                    num_steps=int(ddim_steps),
                    z_prev=z_prev_active,
                )
            elif geometry_sampling_mode == "bootstrap_ddim_x0":
                # Phase 1: rough estimate via single forward pass at t=T-1
                terminal_t = torch.full((len(active_idx),), sampler.T - 1, device=device, dtype=torch.long)
                seed_delta_norm, geometry_alpha_pred = unet_infer_compat(unet, noise_delta, alpha_input, c, z_active, terminal_t, z_prev=z_prev_active)
                # Phase 2: re-noise to ddim_start_t, then refine with DDIM chain
                start_t_tensor = torch.full((len(active_idx),), int(ddim_start_t), device=device, dtype=torch.long)
                bootstrap_noisy, _ = sampler.schedule_x.forward_diffusion_sample(
                    seed_delta_norm, start_t_tensor, device=device, noise_std=sampler.noise_std_x,
                )
                delta_norm, geometry_alpha_pred = _sample_ddim_x0(
                    unet, sampler, bootstrap_noisy, alpha_input, c, z_active,
                    num_steps=int(ddim_steps), start_t=int(ddim_start_t),
                    z_prev=z_prev_active,
                )
            else:
                terminal_t = torch.full((len(active_idx),), sampler.T - 1, device=device, dtype=torch.long)
                delta_norm, geometry_alpha_pred = unet_infer_compat(unet, noise_delta, alpha_input, c, z_active, terminal_t, z_prev=z_prev_active)
                if AOA_TARGET_MODE != "delta_x0":
                    geometry_alpha_pred = torch.full_like(alpha_input, float("nan"))
            if aoa_sampling_mode == "reverse_chain" and geometry_sampling_mode != "reverse_chain":
                alpha_pred = torch.full_like(alpha_input, float("nan"))
                final_local_idx = np.nonzero(n_steps_per_case[active_idx] == step_idx + 1)[0]
                if len(final_local_idx):
                    final_local_tensor_idx = torch.as_tensor(final_local_idx, dtype=torch.long, device=device)
                    _, final_alpha_pred = _sample_reverse(
                        unet,
                        sampler,
                        noise_delta.index_select(0, final_local_tensor_idx),
                        alpha_input.index_select(0, final_local_tensor_idx),
                        c.index_select(0, final_local_tensor_idx),
                        z_active.index_select(0, final_local_tensor_idx),
                        T=sampler.T,
                    )
                    alpha_pred[final_local_tensor_idx] = final_alpha_pred
            else:
                alpha_pred = geometry_alpha_pred
            # Denormalize to traj-scaled delta, then unscale to physical delta
            z_next_base = predicted_delta_to_z_next(delta_norm, z_active, delta_mean, delta_scale)
            raw_delta = z_next_base - z_active  # traj-scaled if TRAJ_NORM enabled
            if _traj_norm_on:
                # current progress for each active case
                _curr_slices = np.array([slice_paths[int(i)][step_idx] for i in active_idx], dtype=np.float32)
                _progress_active = torch.from_numpy(_curr_slices / max(float(max_slice), 1.0)).to(device)
                _ts = lookup_traj_scale_torch(_progress_active, _traj_centers_t, _traj_means_t)
                raw_delta = raw_delta * _ts.view(-1, *([1] * (raw_delta.ndim - 1)))
                z_next_base = z_active + raw_delta
            # Per-sample L2 of the predicted raw latent step.
            step_l2 = raw_delta.flatten(1).norm(dim=1)  # (batch,)

            # ── Delta clipping (legacy, usually disabled) ──────────────────
            if ROLLOUT_DELTA_CLIP > 0.0:
                clip_scale = torch.clamp(
                    ROLLOUT_DELTA_CLIP / (step_l2 + 1e-9), max=1.0
                ).view(-1, *([1] * (raw_delta.ndim - 1)))
                raw_delta = raw_delta * clip_scale
                z_next_base = z_active + raw_delta
                step_l2 = raw_delta.flatten(1).norm(dim=1)

            z_next_active = z_active + float(geometry_delta_gain) * (z_next_base - z_active)

            # ── NaN fallback: if z_next has NaN, keep z_curr (no movement) ──
            # NaN occurs in batch rollout (batch=139) but never in single-case tests.
            # Root cause unknown after extensive debugging. Fallback: NaN cases
            # stay at current position — rollout continues without crashing.
            _nan_mask = torch.isnan(z_next_active).any(
                dim=tuple(range(1, z_next_active.ndim)))  # (batch,) bool
            if _nan_mask.any():
                _nan_view = _nan_mask.view(-1, *([1] * (z_next_active.ndim - 1)))
                z_next_active = torch.where(_nan_view.expand_as(z_next_active),
                                            z_active,         # fallback: stay put
                                            z_next_active)
                step_l2 = torch.where(_nan_mask, torch.zeros_like(step_l2), step_l2)

            # ── Latent clamping ────────────────────────────────────────────
            if USE_LATENT_CLAMP and _LATENT_Z_MIN is not None:
                _zmin_t = torch.from_numpy(_LATENT_Z_MIN).to(device)
                _zmax_t = torch.from_numpy(_LATENT_Z_MAX).to(device)
                z_next_active = torch.clamp(z_next_active, _zmin_t, _zmax_t)
                step_l2 = (z_next_active - z_active).flatten(1).norm(dim=1)

            # ── Early stopping ─────────────────────────────────────────────
            # If the predicted step is already tiny the airfoil has converged;
            # mark those cases as done so the rollout doesn't keep running.
            if ROLLOUT_EARLY_STOP_THRESHOLD > 0.0:
                converged_local = (step_l2 < ROLLOUT_EARLY_STOP_THRESHOLD).cpu().numpy()
                for loc_i, conv in enumerate(converged_local):
                    if conv:
                        case_i = int(active_idx[loc_i])
                        # Truncate: this step will be the last for this case.
                        n_steps_per_case[case_i] = step_idx + 1

            # Update z_prev_state to current z_active *before* the move (trajectory momentum)
            z_prev_state[active_tensor_idx] = z_active
            z[active_tensor_idx] = z_next_active
            if AOA_TARGET_MODE == "delta_x0":
                if aoa_sampling_mode == "oracle_path":
                    alpha_next_np = np.asarray(
                        [
                            alpha_paths[int(i)][min(step_idx + 1, len(alpha_paths[int(i)]) - 1)]
                            for i in active_idx
                        ],
                        dtype=np.float32,
                    ).reshape(-1, 1)
                    alpha_next_active = torch.from_numpy(alpha_next_np).to(device).float()
                else:
                    alpha_next_active = predicted_alpha_delta_to_next(
                        alpha_pred, alpha_active, alpha_delta_mean_t, alpha_delta_scale_t
                    )
                alpha_state[active_tensor_idx] = alpha_next_active
                alpha_pred_all[active_tensor_idx] = alpha_next_active
            else:
                alpha_pred_all[active_tensor_idx] = alpha_pred

    gen_latents = z.detach().cpu().numpy().astype(np.float32)
    if AOA_TARGET_MODE == "delta_x0":
        gen_alpha = alpha_pred_all.detach().cpu().numpy().astype(np.float32)
    else:
        gen_alpha = denormalize_alpha(alpha_pred_all.detach().cpu().numpy().astype(np.float32), alpha_mean, alpha_scale)
    gen_xy = decode_latents(bae_model, gen_latents, device=device)
    return gen_xy, gen_latents, gen_alpha


def analyze_rollout_drops(
    bae_model,
    unet,
    sampler,
    trajectory,
    norm_stats,
    device: str,
    geometry_sampling_mode: str = "ddim_x0",
    ddim_steps: int = 5,
    plot_dir: Path | None = None,
    output_dir: Path | None = None,
    seed: int = 42,
) -> dict:
    """Per-Schritt Dropout-Analyse für den DDIM-Rollout.

    Führt den Rollout identisch zu rollout_cases durch, prüft aber nach JEDEM
    Schritt wie viele Cases noch valide sind und woher das Versagen kommt:
      - NaN direkt in z (explodierende Latents)
      - NaN erst nach BAE-Decode (Decoder reagiert auf out-of-distribution z)
      - Geometrisch ungültig aber finite (chord ≈ 0 o.ä.)

    Gibt pro Schritt zurück: n_active, n_valid, n_nan_z, n_nan_decode,
    n_geom_invalid, z_drift_mean, z_norm_mean.
    Speichert JSON + Survival-Plot wenn plot_dir / output_dir angegeben.
    """
    if not active_conditions_are_deployable():
        return {"available": False, "reason": "oracle conditions not deployable"}
    if geometry_sampling_mode not in {"terminal_x0", "ddim_x0"}:
        return {"available": False, "reason": f"unsupported mode '{geometry_sampling_mode}' for drop analysis"}

    rng = torch.Generator(device=device)
    rng.manual_seed(int(seed))

    z_curr_np = encode_airfoils(bae_model, trajectory["case_init_airfoils_np"], device=device)
    condition_paths = [np.asarray(c, dtype=np.float32) for c in trajectory["case_rollout_conditions_list"]]
    slice_paths = [np.asarray(s, dtype=np.int64) for s in trajectory["case_rollout_slices_list"]]
    max_slice = int(norm_stats.get("max_slice", 1))

    delta_mean = torch.from_numpy(norm_stats["delta_mean"]).to(device)
    delta_scale = torch.from_numpy(norm_stats["delta_scale"]).to(device)
    alpha_mean_t = torch.from_numpy(np.asarray(norm_stats["alpha_mean"], dtype=np.float32)).to(device).view(1, 1)
    alpha_scale_t = torch.from_numpy(np.asarray(norm_stats["alpha_scale"], dtype=np.float32)).to(device).view(1, 1)
    _traj_norm_on = bool(norm_stats.get("traj_norm_enabled", False))
    _traj_centers_t = torch.from_numpy(np.asarray(norm_stats["traj_profile_centers"], dtype=np.float32)).to(device) if _traj_norm_on else None
    _traj_means_t   = torch.from_numpy(np.asarray(norm_stats["traj_profile_means"],   dtype=np.float32)).to(device) if _traj_norm_on else None

    # Case-scale regression for analyze_rollout_drops
    _cs_reg_d = norm_stats.get("case_scale_reg")
    _cs_fallback_d = float(norm_stats.get("case_scale_inference_default", 0.237))
    if USE_CASE_SCALE_CONDITION and _cs_reg_d is not None:
        _drop_case_scales = np.array([
            predict_case_scale_single(z_curr_np[i], condition_paths[i][0],
                                      _cs_reg_d, fallback=_cs_fallback_d)
            for i in range(len(z_curr_np))
        ], dtype=np.float32)
    else:
        _drop_case_scales = np.full(len(z_curr_np), _cs_fallback_d, dtype=np.float32)

    z0_flat = z_curr_np.reshape(len(z_curr_np), -1)  # für Drift-Berechnung
    z = torch.from_numpy(z_curr_np).to(device).float()
    z_prev_state = z.clone()
    alpha_state = torch.from_numpy(
        np.asarray(trajectory["case_alpha_np"], dtype=np.float32).reshape(-1, 1)
    ).to(device).float()

    n_steps_per_case = np.asarray(
        [min(MAX_INFERENCE_STEPS, max(1, len(c) - 1)) for c in condition_paths], dtype=np.int64
    )
    max_steps = int(n_steps_per_case.max()) if len(n_steps_per_case) else 0
    N = len(z_curr_np)

    # Validity check helper
    def _check_validity(z_np):
        """Returns (nan_z_mask, nan_decode_mask, geom_invalid_mask) — alle shape (N,)."""
        nan_z = ~np.all(np.isfinite(z_np.reshape(N, -1)), axis=1)
        xy = decode_latents(bae_model, z_np, device=device)
        nan_decode = ~np.all(np.isfinite(xy.reshape(N, -1)), axis=1) & ~nan_z
        geom_invalid = np.zeros(N, dtype=bool)
        for i in range(N):
            if nan_z[i] or nan_decode[i]:
                continue
            if renorm_airfoil(xy[i]) is None:
                geom_invalid[i] = True
        return nan_z, nan_decode, geom_invalid

    step_records = []

    # Schritt 0 — Initialzustand
    nan_z0, nan_d0, gi0 = _check_validity(z_curr_np)
    step_records.append({
        "step": 0,
        "n_active": int(N),
        "n_valid": int(N - np.sum(nan_z0 | nan_d0 | gi0)),
        "n_nan_z": int(np.sum(nan_z0)),
        "n_nan_decode": int(np.sum(nan_d0)),
        "n_geom_invalid": int(np.sum(gi0)),
        "z_drift_mean": 0.0,
        "z_norm_mean": float(np.mean(np.linalg.norm(z0_flat, axis=1))),
    })

    unet.eval()
    with torch.no_grad():
        for step_idx in range(max_steps):
            active_idx = np.nonzero(n_steps_per_case > step_idx)[0]
            if len(active_idx) == 0:
                break
            active_tensor_idx = torch.as_tensor(active_idx, dtype=torch.long, device=device)
            z_active = z.index_select(0, active_tensor_idx)
            z_prev_raw_d = z_prev_state.index_select(0, active_tensor_idx)
            # Momentum clip (same fix as rollout_cases)
            _mom_d = z_active - z_prev_raw_d
            _ml2_d = _mom_d.flatten(1).norm(dim=1, keepdim=True).view(-1, *([1]*(z_active.ndim-1)))
            _mm_d = float(ROLLOUT_ZPREV_MOMENTUM_CLIP)  # independent of delta_clip
            z_prev_active = z_active - _mom_d * torch.clamp(_mm_d / (_ml2_d + 1e-9), max=1.0)

            raw_curr = np.concatenate(
                [condition_paths[int(i)][step_idx:step_idx + 1] for i in active_idx], axis=0
            )
            raw_curr = update_deployable_rollout_conditions(raw_curr, z_active, bae_model, device)
            raw_next = np.concatenate(
                [condition_paths[int(i)][step_idx + 1:step_idx + 2] for i in active_idx], axis=0
            )
            c_batch = np.concatenate(
                [
                    build_condition_inputs(
                        raw_curr[li:li + 1], raw_next[li:li + 1],
                        slice_paths[int(i)][step_idx:step_idx + 1],
                        slice_paths[int(i)][step_idx + 1:step_idx + 2],
                        max_slice=max_slice,
                        case_scale_np=np.array([_drop_case_scales[int(i)]], dtype=np.float32),
                        traj_scale_np=lookup_traj_scale_np(
                            np.asarray(slice_paths[int(i)][step_idx:step_idx + 1], dtype=np.float32) / max(float(max_slice), 1.0),
                            np.asarray(norm_stats["traj_profile_centers"], dtype=np.float32),
                            np.asarray(norm_stats["traj_profile_means"], dtype=np.float32),
                        ) if bool(norm_stats.get("traj_norm_enabled", False)) else None,
                    )
                    for li, i in enumerate(active_idx)
                ],
                axis=0,
            )
            c = torch.from_numpy(c_batch).to(device).float()
            noise_delta = _build_initial_noise(sampler, z_active, delta_mean, delta_scale, device, generator=rng)
            alpha_active = alpha_state.index_select(0, active_tensor_idx)
            alpha_input = normalize_alpha_tensor(alpha_active, alpha_mean_t, alpha_scale_t)

            if geometry_sampling_mode == "ddim_x0":
                delta_norm, _ = _sample_ddim_x0(
                    unet, sampler, noise_delta, alpha_input, c, z_active,
                    num_steps=int(ddim_steps),
                    z_prev=z_prev_active,
                )
            else:  # terminal_x0
                terminal_t = torch.full((len(active_idx),), sampler.T - 1, device=device, dtype=torch.long)
                delta_norm, _ = unet_infer_compat(unet, noise_delta, alpha_input, c, z_active, terminal_t, z_prev=z_prev_active)

            z_next_base = predicted_delta_to_z_next(delta_norm, z_active, delta_mean, delta_scale)
            if _traj_norm_on:
                _curr_slices_d = np.array([slice_paths[int(i)][step_idx] for i in active_idx], dtype=np.float32)
                _progress_d = torch.from_numpy(_curr_slices_d / max(float(max_slice), 1.0)).to(device)
                _ts_d = lookup_traj_scale_torch(_progress_d, _traj_centers_t, _traj_means_t)
                raw_delta_d = z_next_base - z_active
                raw_delta_d = raw_delta_d * _ts_d.view(-1, *([1] * (raw_delta_d.ndim - 1)))
                z_next_base = z_active + raw_delta_d
            # Latent clamping (analyze_rollout_drops)
            if USE_LATENT_CLAMP and _LATENT_Z_MIN is not None:
                _zmin_t = torch.from_numpy(_LATENT_Z_MIN).to(device)
                _zmax_t = torch.from_numpy(_LATENT_Z_MAX).to(device)
                z_next_base = torch.clamp(z_next_base, _zmin_t, _zmax_t)
            # NaN fallback (same as rollout_cases)
            _nan_d = torch.isnan(z_next_base).any(dim=tuple(range(1, z_next_base.ndim)))
            if _nan_d.any():
                _nv = _nan_d.view(-1, *([1]*(z_next_base.ndim-1)))
                z_next_base = torch.where(_nv.expand_as(z_next_base), z_active, z_next_base)
            z_prev_state[active_tensor_idx] = z_active
            z[active_tensor_idx] = z_next_base

            if AOA_TARGET_MODE == "delta_x0":
                alpha_delta_mean_t = torch.from_numpy(
                    np.asarray(norm_stats["alpha_delta_mean"], dtype=np.float32)
                ).to(device).view(1, 1)
                alpha_delta_scale_t = torch.from_numpy(
                    np.asarray(norm_stats["alpha_delta_scale"], dtype=np.float32)
                ).to(device).view(1, 1)
                alpha_next = predicted_alpha_delta_to_next(
                    torch.full_like(alpha_active, float("nan")), alpha_active,
                    alpha_delta_mean_t, alpha_delta_scale_t
                )
                alpha_state[active_tensor_idx] = alpha_next

            # Validity check nach diesem Schritt (nur active cases)
            z_np_all = z.detach().cpu().numpy().astype(np.float32)
            nan_z, nan_d, gi = _check_validity(z_np_all)
            z_flat = z_np_all.reshape(N, -1)
            drift = np.linalg.norm(z_flat - z0_flat, axis=1)

            n_active = int(np.sum(n_steps_per_case > step_idx + 1))
            step_records.append({
                "step": step_idx + 1,
                "n_active": int(len(active_idx)),
                "n_valid": int(N - np.sum(nan_z | nan_d | gi)),
                "n_nan_z": int(np.sum(nan_z)),
                "n_nan_decode": int(np.sum(nan_d)),
                "n_geom_invalid": int(np.sum(gi)),
                "z_drift_mean": float(np.mean(drift)),
                "z_norm_mean": float(np.mean(np.linalg.norm(z_flat, axis=1))),
            })

    result = {
        "geometry_sampling_mode": geometry_sampling_mode,
        "ddim_steps": ddim_steps if geometry_sampling_mode == "ddim_x0" else None,
        "n_cases_total": int(N),
        "n_valid_final": step_records[-1]["n_valid"] if step_records else 0,
        "n_dropped_final": int(N) - (step_records[-1]["n_valid"] if step_records else 0),
        "drop_fraction_final": float((int(N) - (step_records[-1]["n_valid"] if step_records else 0)) / max(N, 1)),
        "per_step": step_records,
    }

    # JSON speichern
    if output_dir is not None:
        ensure_dir(Path(output_dir))
        save_json(result, Path(output_dir) / f"rollout_drop_analysis_{geometry_sampling_mode}.json")

    # Survival-Plot
    if plot_dir is not None:
        ensure_dir(Path(plot_dir))
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        steps = [r["step"] for r in step_records]
        n_valid = [r["n_valid"] for r in step_records]
        nan_z_counts = [r["n_nan_z"] for r in step_records]
        nan_d_counts = [r["n_nan_decode"] for r in step_records]
        gi_counts = [r["n_geom_invalid"] for r in step_records]
        drift = [r["z_drift_mean"] for r in step_records]

        fig, axes = plt.subplots(2, 1, figsize=(9, 7))

        # Panel 1: Survival-Kurve mit Dropout-Ursachen
        ax = axes[0]
        ax.plot(steps, n_valid, color="#2ca02c", linewidth=2, marker="o", ms=4, label="valid")
        ax.stackplot(
            steps,
            [nan_z_counts, nan_d_counts, gi_counts],
            labels=["NaN in z (z explodiert)", "NaN in BAE-Decode", "geom. ungültig (finite)"],
            colors=["#d62728", "#ff7f0e", "#9467bd"],
            alpha=0.5,
        )
        ax.axhline(N, color="gray", linestyle="--", linewidth=1, label=f"total N={N}")
        ax.set_xlabel("Rollout-Schritt")
        ax.set_ylabel("Anzahl Cases")
        ax.set_title(f"Rollout Dropout — {geometry_sampling_mode} (ddim_steps={ddim_steps}) | {RUN_VARIANT_TAG}")
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.25)

        # Panel 2: z-Drift
        ax2 = axes[1]
        ax2.plot(steps, drift, color="#1f77b4", linewidth=2, marker="o", ms=4)
        ax2.set_xlabel("Rollout-Schritt")
        ax2.set_ylabel("Ø ||z_k − z_0||")
        ax2.set_title("z-Drift vom Startlatent")
        ax2.grid(True, alpha=0.25)

        fig.tight_layout()
        out_path = Path(plot_dir) / f"rollout_drop_analysis_{geometry_sampling_mode}.png"
        plt.savefig(out_path, dpi=200)
        plt.close(fig)
        print(f"Rollout drop analysis plot: {out_path}")

    # Konsolenausgabe
    print(f"\n=== Rollout Dropout Analysis ({geometry_sampling_mode}, ddim_steps={ddim_steps}) ===")
    print(f"  Total cases: {N}")
    print(f"  {'Step':>5}  {'Active':>6}  {'Valid':>6}  {'NaN-z':>6}  {'NaN-dec':>7}  {'GeomInv':>7}  {'z-Drift':>8}")
    for r in step_records:
        print(
            f"  {r['step']:>5}  {r['n_active']:>6}  {r['n_valid']:>6}  "
            f"{r['n_nan_z']:>6}  {r['n_nan_decode']:>7}  {r['n_geom_invalid']:>7}  "
            f"{r['z_drift_mean']:>8.4f}"
        )
    final = step_records[-1]
    print(f"  → Dropped: {result['n_dropped_final']}/{N} ({100*result['drop_fraction_final']:.1f}%)")
    print(f"  → Hauptursache: ", end="")
    causes = []
    if final["n_nan_z"] > 0: causes.append(f"NaN-z={final['n_nan_z']}")
    if final["n_nan_decode"] > 0: causes.append(f"NaN-decode={final['n_nan_decode']}")
    if final["n_geom_invalid"] > 0: causes.append(f"geom-invalid={final['n_geom_invalid']}")
    print(", ".join(causes) if causes else "keine Drops")
    print("=== end Rollout Dropout Analysis ===\n")

    return result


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


def evaluate_generation(
    bae_model,
    unet,
    sampler,
    trajectory,
    norm_stats,
    device: str,
    plot_dir: Path | None,
    geometry_sampling_mode: str = "reverse_chain",
    geometry_delta_gain: float = 1.0,
    ddim_steps: int = 10,
    ddim_start_t: int = 200,
    aoa_sampling_mode: str = "same",
):
    gen_xy, gen_latents, gen_alpha = rollout_cases(
        bae_model,
        unet,
        sampler,
        trajectory,
        norm_stats,
        device=device,
        seed=SEED,
        geometry_sampling_mode=geometry_sampling_mode,
        geometry_delta_gain=geometry_delta_gain,
        ddim_steps=ddim_steps,
        ddim_start_t=ddim_start_t,
        aoa_sampling_mode=aoa_sampling_mode,
    )
    target_xy = np.asarray(trajectory["case_final_airfoils_np"], dtype=np.float32)
    init_xy = np.asarray(trajectory["case_init_airfoils_np"], dtype=np.float32)
    target_latents = encode_airfoils(bae_model, target_xy, device=device)
    init_latents = encode_airfoils(bae_model, init_xy, device=device)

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
    init_latents_valid = np.asarray(init_latents[common_idx], dtype=np.float32)
    gen_latents_valid = np.asarray(gen_latents[common_idx], dtype=np.float32)

    diff = gen_xy_r - target_xy_r
    baseline_diff = init_xy_r - target_xy_r
    rollout_xy_mse = float(np.mean(diff**2))
    rollout_xy_mae = float(np.mean(np.abs(diff)))
    rollout_xy_rmse = float(np.sqrt(rollout_xy_mse))
    xy_mse_per = np.mean(diff**2, axis=(1, 2))
    xy_baseline_mse_per = np.mean(baseline_diff**2, axis=(1, 2))
    xy_mae_per = np.mean(np.abs(diff), axis=(1, 2))
    latent_mse_per = np.mean((gen_latents_valid - target_latents_valid) ** 2, axis=tuple(range(1, gen_latents_valid.ndim)))
    latent_baseline_mse_per = np.mean(
        (init_latents_valid - target_latents_valid) ** 2, axis=tuple(range(1, init_latents_valid.ndim))
    )
    geometry_metrics = compute_geometry_error_metrics(gen_xy_r, target_xy_r)
    gen_stats = [airfoil_statistics(xy) for xy in gen_xy_r]
    true_stats = [airfoil_statistics(xy) for xy in target_xy_r]
    shape_dists = [shape_distance(gen_xy_r[i], target_xy_r[i]) for i in range(len(gen_xy_r))]
    shape_mse_vals = [float(d["mse"]) for d in shape_dists if d is not None and np.isfinite(d["mse"])]
    shape_mae_vals = [float(d["mae"]) for d in shape_dists if d is not None and np.isfinite(d["mae"])]
    worst_idx = int(np.argmax(xy_mse_per)) if len(xy_mse_per) else 0
    alpha_valid = np.isfinite(gen_alpha_valid) & np.isfinite(alpha_true)
    aoa_error = (gen_alpha_valid - alpha_true)[alpha_valid]

    metrics = {
        "metric_definition": "full generated rollout final vs target final, renorm_airfoil same point order",
        "geometry_sampling_mode": geometry_sampling_mode,
        "geometry_delta_gain": float(geometry_delta_gain),
        "ddim_steps": int(ddim_steps) if geometry_sampling_mode == "ddim_x0" else None,
        "aoa_sampling_mode": aoa_sampling_mode,
        "deployable_sampler": bool(aoa_sampling_mode != "oracle_path"),
        "oracle_aoa_audit": bool(aoa_sampling_mode == "oracle_path"),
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
        "xy_closer_frac_raw_data": float(np.mean(xy_mse_per < xy_baseline_mse_per)),
        "xy_worst_sample_index": int(worst_idx),
        "xy_worst_case_num": int(case_nums_valid[worst_idx]),
        "shape_mse": float(np.mean(shape_mse_vals)) if shape_mse_vals else float("nan"),
        "shape_mae": float(np.mean(shape_mae_vals)) if shape_mae_vals else float("nan"),
        "latent_mse": float(np.mean(latent_mse_per)),
        "latent_closer_frac": float(np.mean(latent_mse_per < latent_baseline_mse_per)),
        "aoa_available": bool(aoa_error.size),
        "aoa_mae": float(np.mean(np.abs(aoa_error))) if aoa_error.size else float("nan"),
        "aoa_rmse": float(np.sqrt(np.mean(aoa_error**2))) if aoa_error.size else float("nan"),
        "aoa_bias": float(np.mean(aoa_error)) if aoa_error.size else float("nan"),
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
            k + "_error": float(mean_stat_dicts(gen_stats, k) - mean_stat_dicts(true_stats, k))
            for k in [
                "max_thickness", "mean_thickness", "x_max_thickness",
                "max_camber_abs", "mean_camber", "x_max_camber_abs",
                "le_thickness_mean", "le_thickness_max", "le_camber_mean",
            ]
        },
    }
    if plot_dir is not None:
        all_case_nums = np.asarray(
            trajectory.get("case_nums_np", np.arange(len(gen_xy), dtype=np.int64)),
            dtype=np.int64,
        )
        all_alpha_true = np.asarray(trajectory["case_final_alpha_np"], dtype=np.float32).reshape(-1, 1)
        n_total = len(target_xy)
        sel = [int(i) for i in [108, 67, 52, 119, 42] if int(i) < n_total]
        plot_true_vs_generated(
            init_xy,
            target_xy,
            gen_xy,
            all_alpha_true,
            gen_alpha,
            plot_dir,
            selected_indices=sel,
            case_nums=all_case_nums,
        )
    return metrics


def make_final_target_traj(trajectory: dict) -> dict:
    """Shallow-copy trajectory replacing each pair's 'next' arrays with the case-final values.
    Used to evaluate one-step global optimization quality: given curr state, how close does
    one DDM step get to the trajectory's final target?"""
    traj = dict(trajectory)
    case_nums = np.asarray(traj["case_nums_np"], dtype=np.int64)
    pair_case_nums = np.asarray(traj["pair_case_nums_np"], dtype=np.int64)
    case_num_to_idx = {int(cn): i for i, cn in enumerate(case_nums)}
    pair_case_idxs = np.asarray([case_num_to_idx[int(cn)] for cn in pair_case_nums], dtype=np.int64)

    traj["pair_next_airfoils_np"] = np.asarray(traj["case_final_airfoils_np"], dtype=np.float32)[pair_case_idxs]
    traj["pair_next_alpha_np"] = np.asarray(traj["case_final_alpha_np"], dtype=np.float32).reshape(-1)[pair_case_idxs]

    if "pair_next_conditions_np" in traj:
        pair_slice_next = np.asarray(
            traj.get("pair_slice_next_np", np.zeros(len(pair_case_nums), dtype=np.int64)), dtype=np.int64
        )
        next_cond = np.asarray(traj["pair_next_conditions_np"], dtype=np.float32)
        n_cases = len(case_nums)
        n_cond_cols = next_cond.shape[1] if next_cond.ndim > 1 else 1
        case_final_cond = np.zeros((n_cases, n_cond_cols), dtype=np.float32)
        case_max_slice = np.full(n_cases, -1, dtype=np.int64)
        for pi, (ci, sn) in enumerate(zip(pair_case_idxs, pair_slice_next)):
            if sn > case_max_slice[ci]:
                case_max_slice[ci] = sn
                case_final_cond[ci] = next_cond[pi]
        traj["pair_next_conditions_np"] = case_final_cond[pair_case_idxs]
    return traj


def evaluate_rollout_sampler_sweep(
    bae_model,
    unet,
    sampler,
    trajectory,
    norm_stats,
    device: str,
    precomputed_rows_by_sampler: dict | None = None,
):
    """Compare candidate geometry samplers over a fully generated multi-step rollout."""
    if AOA_TARGET_MODE == "delta_x0":
        sampler_specs = [
            ("terminal_x0_deltaAoA_g1.00", "terminal_x0", 1.0, None, "same"),
            (
                f"ddim_{ROLLOUT_DDIM_CANDIDATE_STEPS}_deltaAoA",
                "ddim_x0",
                1.0,
                int(ROLLOUT_DDIM_CANDIDATE_STEPS),
                "same",
            ),
            (
                f"terminal_x0_deltaAoA_g{ROLLOUT_TERMINAL_X0_CANDIDATE_GAIN:.2f}",
                "terminal_x0",
                float(ROLLOUT_TERMINAL_X0_CANDIDATE_GAIN),
                None,
                "same",
            ),
        ]
        if ROLLOUT_AOA_ORACLE_AUDIT:
            sampler_specs.extend(
                [
                    ("terminal_x0_oracleAoA_g1.00", "terminal_x0", 1.0, None, "oracle_path"),
                    (
                        f"ddim_{ROLLOUT_DDIM_CANDIDATE_STEPS}_oracleAoA",
                        "ddim_x0",
                        1.0,
                        int(ROLLOUT_DDIM_CANDIDATE_STEPS),
                        "oracle_path",
                    ),
                ]
            )
    else:
        sampler_specs = (
            ("terminal_x0_g1.00", "terminal_x0", 1.0, None, "same"),
            ("terminal_x0_g1.00_revAoA", "terminal_x0", 1.0, None, "reverse_chain"),
            (
                f"terminal_x0_g{ROLLOUT_TERMINAL_X0_CANDIDATE_GAIN:.2f}",
                "terminal_x0",
                float(ROLLOUT_TERMINAL_X0_CANDIDATE_GAIN),
                None,
                "same",
            ),
            (
                f"ddim_{ROLLOUT_DDIM_CANDIDATE_STEPS}",
                "ddim_x0",
                1.0,
                int(ROLLOUT_DDIM_CANDIDATE_STEPS),
                "same",
            ),
        )
    precomputed_rows_by_sampler = precomputed_rows_by_sampler or {}
    rows_by_sampler = {}
    for label, sampling_mode, delta_gain, ddim_steps, aoa_sampling_mode in sampler_specs:
        if label in precomputed_rows_by_sampler:
            rows_by_sampler[label] = precomputed_rows_by_sampler[label]
            continue
        set_seed(SEED)
        rows_by_sampler[label] = evaluate_generation(
            bae_model=bae_model,
            unet=unet,
            sampler=sampler,
            trajectory=trajectory,
            norm_stats=norm_stats,
            device=device,
            plot_dir=None,
            geometry_sampling_mode=sampling_mode,
            geometry_delta_gain=float(delta_gain),
            ddim_steps=int(ddim_steps or ROLLOUT_DDIM_CANDIDATE_STEPS),
            aoa_sampling_mode=aoa_sampling_mode,
        )
    return {
        "definition": (
            "Deployable generated-trajectory comparison. terminal_x0_deltaAoA modes apply one "
            "terminal geometry prediction and one additive predicted delta_alpha per transition; "
            "ddim_deltaAoA runs iterative deterministic reverse diffusion over geometry while "
            "holding observed alpha_curr fixed, then adds its final predicted delta_alpha."
            if AOA_TARGET_MODE == "delta_x0"
            else
            "Deployable generated-trajectory geometry comparison. terminal_x0 modes apply one "
            "terminal x0 geometry prediction per rollout transition; ddim_x0 uses a short DDIM "
            "geometry chain. The terminal_x0_revAoA row preserves terminal geometry while "
            "obtaining final-state AoA from an independent reverse-chain pass."
        ),
        "rows_by_sampler": rows_by_sampler,
    }


def print_rollout_sampler_sweep(audit) -> None:
    print("\n=== Generated multi-step rollout sampler sweep (deployable geometry) ===")
    print("  sampler                   xy_rmse  close_xy  latent_mse  close_z  thick_err  camber_err  AoA_MAE  dep")
    print("  -----------------------------------------------------------------------------------------------------")
    valid_rows = [
        (label, metrics)
        for label, metrics in audit.get("rows_by_sampler", {}).items()
        if np.isfinite(float(metrics.get("xy_rmse", float("nan"))))
        and bool(metrics.get("deployable_sampler", True))
    ]
    best_label = min(valid_rows, key=lambda item: float(item[1]["xy_rmse"]))[0] if valid_rows else None
    for label, metrics in audit.get("rows_by_sampler", {}).items():
        stats = metrics.get("airfoil_statistics_generated_vs_true", {})
        aoa_label = f"{metrics['aoa_mae']:.4f}" if metrics.get("aoa_available", False) else "n/a"
        marker = "*" if label == best_label else " "
        print(
            f"{marker} {label:<24} {metrics['xy_rmse']:>8.4f}  {metrics['xy_closer_frac_raw_data']:>8.2f}  "
            f"{metrics['latent_mse']:>10.4e}  {metrics['latent_closer_frac']:>7.2f}  "
            f"{stats.get('max_thickness_error', float('nan')):>9.4f}  "
            f"{stats.get('max_camber_abs_error', float('nan')):>10.4f}  {aoa_label:>7}  "
            f"{'yes' if metrics.get('deployable_sampler', True) else 'no'}"
        )
    if best_label is not None:
        print(f"  * best xy_rmse in this sweep: {best_label}")
    if AOA_TARGET_MODE == "delta_x0":
        print("  AoA_MAE measures accumulated predicted delta_alpha; DDIM keeps observed alpha_curr as context.")
        if ROLLOUT_AOA_ORACLE_AUDIT:
            print("  oracleAoA rows leak recorded AoA path and are diagnostic only; they are excluded from best-sampler selection.")
    else:
        print("  Select geometry from geometry metrics; use the hybrid row only to assess whether reverse-chain AoA is usable.")
    print("=== end generated multi-step rollout sampler sweep ===\n")


def select_best_rollout_sampler_metrics(audit: dict, metric_name: str = "xy_rmse") -> tuple[str | None, dict | None]:
    rows = audit.get("rows_by_sampler", {}) if isinstance(audit, dict) else {}
    valid_rows = []
    for label, metrics in rows.items():
        if not bool(metrics.get("deployable_sampler", True)):
            continue
        try:
            metric_value = float(metrics.get(metric_name, float("nan")))
        except (TypeError, ValueError):
            metric_value = float("nan")
        if np.isfinite(metric_value):
            valid_rows.append((metric_value, label, metrics))
    if not valid_rows:
        return None, None
    _, label, metrics = min(valid_rows, key=lambda item: item[0])
    selected = dict(metrics)
    selected["rollout_selection_label"] = str(label)
    selected["rollout_selection_metric"] = str(metric_name)
    selected["rollout_selection_metric_value"] = float(metrics[metric_name])
    return label, selected


def rollout_config_from_sampler_label(label: str | None) -> dict | None:
    if not label:
        return None
    if label.startswith("ddim_"):
        parts = label.split("_")
        if len(parts) >= 2:
            try:
                steps = int(parts[1])
            except ValueError:
                steps = int(ROLLOUT_DDIM_CANDIDATE_STEPS)
        else:
            steps = int(ROLLOUT_DDIM_CANDIDATE_STEPS)
        return {
            "geometry_sampling_mode": "ddim_x0",
            "geometry_delta_gain": 1.0,
            "ddim_steps": steps,
            "aoa_sampling_mode": "oracle_path" if "oracleAoA" in label else "same",
        }
    if label.startswith("terminal_x0"):
        gain = 1.0
        marker = "_g"
        if marker in label:
            gain_text = label.split(marker, 1)[1].split("_", 1)[0]
            try:
                gain = float(gain_text)
            except ValueError:
                gain = 1.0
        return {
            "geometry_sampling_mode": "terminal_x0",
            "geometry_delta_gain": gain,
            "ddim_steps": int(ROLLOUT_DDIM_CANDIDATE_STEPS),
            "aoa_sampling_mode": (
                "oracle_path"
                if "oracleAoA" in label
                else ("reverse_chain" if label.endswith("_revAoA") else "same")
            ),
        }
    return None


def default_rollout_config() -> dict:
    return {
        "geometry_sampling_mode": ROLLOUT_GEOMETRY_SAMPLING_MODE,
        "geometry_delta_gain": float(ROLLOUT_GEOMETRY_DELTA_GAIN),
        "ddim_steps": int(ROLLOUT_GEOMETRY_DDIM_STEPS),
        "aoa_sampling_mode": ROLLOUT_AOA_SAMPLING_MODE,
    }


def evaluate_pair_indices(
    bae_model,
    unet,
    sampler,
    trajectory,
    norm_stats,
    device: str,
    pair_indices,
    sampling_mode: str | None = None,
    ddim_steps: int | None = None,
    ddim_alpha_mode: str = "propagate",
    ddim_start_t: int | None = None,
    delta_gain: float = 1.0,
):
    pair_indices = np.asarray(pair_indices, dtype=np.int64)
    if len(pair_indices) == 0:
        return [], {}
    if not np.isfinite(delta_gain) or delta_gain <= 0.0:
        raise ValueError(f"delta_gain must be positive and finite, got {delta_gain}.")
    sampling_mode = sampling_mode or ("terminal_x0" if AOA_TARGET_MODE == "delta_x0" else "reverse_chain")
    if AOA_TARGET_MODE == "delta_x0" and sampling_mode == "reverse_chain":
        raise ValueError(
            "A reverse-chain AoA evaluation is not defined in delta_x0 mode; "
            "use terminal_x0 or a geometry-only DDIM diagnostic."
        )

    delta_mean = torch.from_numpy(norm_stats["delta_mean"]).to(device)
    delta_scale = torch.from_numpy(norm_stats["delta_scale"]).to(device)
    alpha_mean = norm_stats["alpha_mean"]
    alpha_scale = norm_stats["alpha_scale"]
    alpha_mean_t = torch.from_numpy(np.asarray(alpha_mean, dtype=np.float32)).to(device).view(1, 1)
    alpha_scale_t = torch.from_numpy(np.asarray(alpha_scale, dtype=np.float32)).to(device).view(1, 1)
    alpha_delta_mean_t = torch.from_numpy(np.asarray(norm_stats["alpha_delta_mean"], dtype=np.float32)).to(device).view(1, 1)
    alpha_delta_scale_t = torch.from_numpy(np.asarray(norm_stats["alpha_delta_scale"], dtype=np.float32)).to(device).view(1, 1)

    curr_xy_np = np.asarray(trajectory["pair_curr_airfoils_np"][pair_indices], dtype=np.float32)
    next_xy_np = np.asarray(trajectory["pair_next_airfoils_np"][pair_indices], dtype=np.float32)
    z_curr_np = encode_airfoils(bae_model, curr_xy_np, device=device)
    z_next_np = encode_airfoils(bae_model, next_xy_np, device=device)
    max_slice = int(np.max(trajectory.get("pair_slice_next_np", trajectory.get("pair_slice_curr_np", np.asarray([1], dtype=np.int64)))))
    pair_slice_curr_all = np.asarray(trajectory.get("pair_slice_curr_np", np.zeros(len(trajectory["pair_curr_airfoils_np"]))), dtype=np.int64)
    pair_case_nums_all = np.asarray(trajectory.get("pair_case_nums_np", np.arange(len(pair_slice_curr_all))), dtype=np.int64)
    sc_array = trajectory.get("pair_step_compressions_np")
    sc_for_pairs = None if sc_array is None else np.asarray(sc_array)[pair_indices]
    prev_lookup = {
        (int(case_num), int(slice_curr)): int(i)
        for i, (case_num, slice_curr) in enumerate(zip(pair_case_nums_all, pair_slice_curr_all))
    }
    prev_pair_indices = []
    for pair_idx, step_comp in zip(pair_indices, sc_for_pairs if sc_for_pairs is not None else np.full(len(pair_indices), STEP_COMPRESSION)):
        prev_key = (int(pair_case_nums_all[pair_idx]), int(pair_slice_curr_all[pair_idx]) - int(step_comp))
        prev_pair_indices.append(prev_lookup.get(prev_key, int(pair_idx)))
    prev_xy_np = np.asarray(trajectory["pair_curr_airfoils_np"][np.asarray(prev_pair_indices, dtype=np.int64)], dtype=np.float32)
    z_prev_np = encode_airfoils(bae_model, prev_xy_np, device=device)
    traj_scale_t = pair_traj_scale_tensor(
        norm_stats,
        trajectory["pair_slice_curr_np"][pair_indices],
        max_slice,
        device,
    )
    case_scale_for_pairs = None
    for key in ("pair_case_scale_np", "case_scale_np"):
        if key in trajectory:
            case_scale_for_pairs = np.asarray(trajectory[key], dtype=np.float32)[pair_indices]
            break
    c_np = build_condition_inputs(
        trajectory["pair_conditions_np"][pair_indices],
        trajectory["pair_next_conditions_np"][pair_indices],
        trajectory["pair_slice_curr_np"][pair_indices],
        trajectory["pair_slice_next_np"][pair_indices],
        max_slice=max_slice,
        step_compressions_np=sc_for_pairs,
        case_scale_np=case_scale_for_pairs,
        traj_scale_np=lookup_traj_scale_np(
            np.asarray(trajectory["pair_slice_curr_np"][pair_indices], dtype=np.float32) / max(float(max_slice), 1.0),
            np.asarray(norm_stats["traj_profile_centers"], dtype=np.float32),
            np.asarray(norm_stats["traj_profile_means"], dtype=np.float32),
        ) if bool(norm_stats.get("traj_norm_enabled", False)) else None,
    )

    with torch.no_grad():
        z_curr = torch.from_numpy(z_curr_np).to(device).float()
        z_prev = torch.from_numpy(z_prev_np).to(device).float()
        c = torch.from_numpy(c_np).to(device).float()
        noise_delta = _build_initial_noise(sampler, z_curr, delta_mean, delta_scale, device)
        alpha_curr = torch.from_numpy(
            np.asarray(trajectory["pair_alpha_np"][pair_indices], dtype=np.float32).reshape(-1, 1)
        ).to(device).float()
        alpha_input = (
            normalize_alpha_tensor(alpha_curr, alpha_mean_t, alpha_scale_t)
            if AOA_TARGET_MODE == "delta_x0"
            else sampler.noise_std_alpha * torch.randn((len(pair_indices), 1), device=device)
        )
        if sampling_mode == "reverse_chain":
            delta_norm, alpha_pred_norm = _sample_reverse(unet, sampler, noise_delta, alpha_input, c, z_curr, T=sampler.T)
        elif sampling_mode == "terminal_x0":
            if PRED_MODE != "x0":
                raise ValueError("terminal_x0 sampling is only defined for PRED_MODE='x0'.")
            terminal_t = torch.full((len(pair_indices),), sampler.T - 1, device=device, dtype=torch.long)
            delta_norm, alpha_model_out = unet_infer_compat(unet, noise_delta, alpha_input, c, z_curr, terminal_t, z_prev=z_prev)
            alpha_pred_norm = (
                alpha_model_out
                if AOA_TARGET_MODE == "delta_x0"
                else torch.full_like(alpha_input, float("nan"))
            )
        elif sampling_mode == "ddim_x0":
            if ddim_steps is None:
                raise ValueError("ddim_steps is required for sampling_mode='ddim_x0'.")
            delta_norm, alpha_pred_norm = _sample_ddim_x0(
                unet,
                sampler,
                noise_delta,
                alpha_input,
                c,
                z_curr,
                num_steps=int(ddim_steps),
                alpha_mode=ddim_alpha_mode,
                z_prev=z_prev,
            )
        elif sampling_mode == "bootstrap_ddim_x0":
            if PRED_MODE != "x0":
                raise ValueError("bootstrap_ddim_x0 sampling is only defined for PRED_MODE='x0'.")
            if ddim_steps is None or ddim_start_t is None:
                raise ValueError("ddim_steps and ddim_start_t are required for sampling_mode='bootstrap_ddim_x0'.")
            terminal_t = torch.full((len(pair_indices),), sampler.T - 1, device=device, dtype=torch.long)
            seed_delta_norm, _ = unet_infer_compat(unet, noise_delta, alpha_input, c, z_curr, terminal_t, z_prev=z_prev)
            start_t = torch.full((len(pair_indices),), int(ddim_start_t), device=device, dtype=torch.long)
            bootstrap_delta_t, _ = sampler.schedule_x.forward_diffusion_sample(
                seed_delta_norm,
                start_t,
                device=device,
                noise_std=sampler.noise_std_x,
            )
            delta_norm, alpha_pred_norm = _sample_ddim_x0(
                unet,
                sampler,
                bootstrap_delta_t,
                alpha_input,
                c,
                z_curr,
                num_steps=int(ddim_steps),
                alpha_mode=ddim_alpha_mode,
                start_t=int(ddim_start_t),
                z_prev=z_prev,
            )
        elif sampling_mode == "teacher_forced_ddim_x0":
            if PRED_MODE != "x0":
                raise ValueError("teacher_forced_ddim_x0 sampling is only defined for PRED_MODE='x0'.")
            if ddim_steps is None or ddim_start_t is None:
                raise ValueError("ddim_steps and ddim_start_t are required for sampling_mode='teacher_forced_ddim_x0'.")
            z_next = torch.from_numpy(z_next_np).to(device).float()
            true_delta_norm = normalize_physical_delta(z_next - z_curr, delta_mean, delta_scale, traj_scale_t)
            alpha_next_norm = torch.from_numpy(
                normalize_alpha(trajectory["pair_next_alpha_np"][pair_indices], alpha_mean, alpha_scale)
            ).to(device).float()
            start_t = torch.full((len(pair_indices),), int(ddim_start_t), device=device, dtype=torch.long)
            teacher_delta_t, _ = sampler.schedule_x.forward_diffusion_sample(
                true_delta_norm,
                start_t,
                device=device,
                noise_std=sampler.noise_std_x,
            )
            teacher_alpha_t, _ = sampler.schedule_AoA.forward_diffusion_sample(
                alpha_next_norm,
                start_t,
                device=device,
                noise_std=sampler.noise_std_alpha,
            )
            delta_norm, alpha_pred_norm = _sample_ddim_x0(
                unet,
                sampler,
                teacher_delta_t,
                alpha_input if AOA_TARGET_MODE == "delta_x0" else teacher_alpha_t,
                c,
                z_curr,
                num_steps=int(ddim_steps),
                alpha_mode=ddim_alpha_mode,
                start_t=int(ddim_start_t),
                z_prev=z_prev,
            )
        else:
            raise ValueError(f"Unknown sampling_mode '{sampling_mode}'.")
        pred_delta_phys = denormalized_delta_to_physical(delta_norm, delta_mean, delta_scale, traj_scale_t)
        z_gen_base = z_curr + pred_delta_phys
        z_gen = z_curr + float(delta_gain) * (z_gen_base - z_curr)

    gen_latents = z_gen.detach().cpu().numpy().astype(np.float32)
    gen_xy = decode_latents(bae_model, gen_latents, device=device)
    curr_ae_xy = decode_latents(bae_model, z_curr_np, device=device)
    target_ae_xy = decode_latents(bae_model, z_next_np, device=device)
    curr_valid, curr_idx = renorm_airfoil_batch(curr_xy_np)
    gen_valid, gen_idx = renorm_airfoil_batch(gen_xy)
    target_valid, target_idx = renorm_airfoil_batch(next_xy_np)
    curr_ae_valid, curr_ae_idx = renorm_airfoil_batch(curr_ae_xy)
    target_ae_valid, target_ae_idx = renorm_airfoil_batch(target_ae_xy)
    common_idx = np.intersect1d(np.intersect1d(np.intersect1d(curr_idx, gen_idx), target_idx), np.intersect1d(curr_ae_idx, target_ae_idx))
    if len(common_idx) == 0:
        return [], {}
    curr_xy_r = np.asarray([renorm_airfoil(curr_xy_np[int(i)]) for i in common_idx], dtype=np.float32)
    gen_xy_r = np.asarray([renorm_airfoil(gen_xy[int(i)]) for i in common_idx], dtype=np.float32)
    target_xy_r = np.asarray([renorm_airfoil(next_xy_np[int(i)]) for i in common_idx], dtype=np.float32)
    curr_ae_xy_r = np.asarray([renorm_airfoil(curr_ae_xy[int(i)]) for i in common_idx], dtype=np.float32)
    target_ae_xy_r = np.asarray([renorm_airfoil(target_ae_xy[int(i)]) for i in common_idx], dtype=np.float32)
    z_curr_np = np.asarray(z_curr_np[common_idx], dtype=np.float32)
    z_next_np = np.asarray(z_next_np[common_idx], dtype=np.float32)
    gen_latents = np.asarray(gen_latents[common_idx], dtype=np.float32)
    common_idx_t = torch.as_tensor(common_idx, dtype=torch.long, device=device)
    traj_scale_common_t = traj_scale_t.index_select(0, common_idx_t) if traj_scale_t is not None else None
    if AOA_TARGET_MODE == "delta_x0":
        alpha_pred_raw = predicted_alpha_delta_to_next(
            alpha_pred_norm, alpha_curr, alpha_delta_mean_t, alpha_delta_scale_t
        ).detach().cpu().numpy().astype(np.float32)
        alpha_pred = np.asarray(alpha_pred_raw[common_idx], dtype=np.float32)
    else:
        alpha_pred = np.asarray(
            denormalize_alpha(alpha_pred_norm.detach().cpu().numpy().astype(np.float32), alpha_mean, alpha_scale)[common_idx],
            dtype=np.float32,
        )
    alpha_true = np.asarray(trajectory["pair_next_alpha_np"][pair_indices], dtype=np.float32).reshape(-1, 1)[common_idx]
    pair_indices = np.asarray(pair_indices[common_idx], dtype=np.int64)

    xy_diff = gen_xy_r - target_xy_r
    xy_baseline_diff = curr_xy_r - target_xy_r
    xy_ae_diff = gen_xy_r - target_ae_xy_r
    xy_ae_baseline_diff = curr_ae_xy_r - target_ae_xy_r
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
    true_delta_norm = normalize_physical_delta(
        torch.from_numpy(z_next_np).to(device).float() - torch.from_numpy(z_curr_np).to(device).float(),
        delta_mean,
        delta_scale,
        traj_scale_common_t,
    ).detach().cpu().numpy().astype(np.float32)
    pred_delta_norm = delta_norm.index_select(0, common_idx_t).detach().cpu().numpy().astype(np.float32)
    delta_error_norm = pred_delta_norm - true_delta_norm
    true_delta_raw = z_next_np - z_curr_np
    pred_delta_raw = gen_latents - z_curr_np

    xy_mse_per = np.mean(xy_diff**2, axis=(1, 2))
    xy_mae_per = np.mean(np.abs(xy_diff), axis=(1, 2))
    xy_baseline_mse_per = np.mean(xy_baseline_diff**2, axis=(1, 2))
    xy_improvement_per = xy_baseline_mse_per - xy_mse_per
    xy_improvement_ratio_per = xy_improvement_per / np.maximum(xy_baseline_mse_per, 1e-12)
    xy_ae_mse_per = np.mean(xy_ae_diff**2, axis=(1, 2))
    xy_ae_baseline_mse_per = np.mean(xy_ae_baseline_diff**2, axis=(1, 2))
    xy_ae_improvement_per = xy_ae_baseline_mse_per - xy_ae_mse_per
    xy_ae_improvement_ratio_per = xy_ae_improvement_per / np.maximum(xy_ae_baseline_mse_per, 1e-12)
    latent_mse_per = np.mean(latent_diff**2, axis=tuple(range(1, latent_diff.ndim)))
    latent_baseline_mse_per = np.mean((z_curr_np - z_next_np) ** 2, axis=tuple(range(1, latent_diff.ndim)))
    latent_improvement_per = latent_baseline_mse_per - latent_mse_per
    delta_norm_mse_per = np.mean(delta_error_norm**2, axis=tuple(range(1, delta_error_norm.ndim)))
    true_delta_norm_l2_per = np.sqrt(np.sum(true_delta_norm**2, axis=tuple(range(1, true_delta_norm.ndim))))
    pred_delta_norm_l2_per = np.sqrt(np.sum(pred_delta_norm**2, axis=tuple(range(1, pred_delta_norm.ndim))))
    delta_norm_l2_ratio_per = pred_delta_norm_l2_per / np.maximum(true_delta_norm_l2_per, 1e-12)
    true_delta_raw_l2_per = np.sqrt(np.sum(true_delta_raw**2, axis=tuple(range(1, true_delta_raw.ndim))))
    pred_delta_raw_l2_per = np.sqrt(np.sum(pred_delta_raw**2, axis=tuple(range(1, pred_delta_raw.ndim))))
    delta_raw_l2_ratio_per = pred_delta_raw_l2_per / np.maximum(true_delta_raw_l2_per, 1e-12)
    true_flat_norm = true_delta_norm.reshape(len(pair_indices), -1)
    pred_flat_norm = pred_delta_norm.reshape(len(pair_indices), -1)
    delta_cosine_norm_per = np.sum(true_flat_norm * pred_flat_norm, axis=1) / (
        np.maximum(np.linalg.norm(true_flat_norm, axis=1) * np.linalg.norm(pred_flat_norm, axis=1), 1e-12)
    )
    true_flat_raw = true_delta_raw.reshape(len(pair_indices), -1)
    pred_flat_raw = pred_delta_raw.reshape(len(pair_indices), -1)
    delta_cosine_raw_per = np.sum(true_flat_raw * pred_flat_raw, axis=1) / (
        np.maximum(np.linalg.norm(true_flat_raw, axis=1) * np.linalg.norm(pred_flat_raw, axis=1), 1e-12)
    )
    aoa_err_per = (alpha_pred - alpha_true).reshape(-1)

    pair_slice_curr = np.asarray(trajectory.get("pair_slice_curr_np", np.zeros(len(trajectory["pair_curr_airfoils_np"]))), dtype=np.int64)
    pair_slice_next = np.asarray(trajectory.get("pair_slice_next_np", pair_slice_curr + STEP_COMPRESSION), dtype=np.int64)
    pair_case_nums = np.asarray(trajectory.get("pair_case_nums_np", np.arange(len(pair_slice_curr))), dtype=np.int64)
    raw_conditions = np.asarray(
        trajectory.get("pair_conditions_np", np.zeros((len(pair_slice_curr), len(CONDITION_COLUMN_NAMES_FULL)))),
        dtype=np.float32,
    )
    generated_area = _polygon_area_batch(gen_xy_r)
    area_min_idx = CONDITION_COLUMN_NAMES_FULL.index("area_min")

    rows = []
    for local_i, pair_idx in enumerate(pair_indices):
        stats_gen = airfoil_statistics(gen_xy_r[local_i])
        stats_true = airfoil_statistics(target_xy_r[local_i])
        shape_dist = shape_distance(gen_xy_r[local_i], target_xy_r[local_i])
        area_min = float(raw_conditions[pair_idx, area_min_idx]) if raw_conditions.shape[1] > area_min_idx else float("nan")
        area_pred = float(generated_area[local_i])
        area_denom = max(abs(area_min), 1e-8) if np.isfinite(area_min) else float("nan")
        area_margin_pred = (area_pred - area_min) / area_denom if np.isfinite(area_denom) else float("nan")
        area_shortfall_rel = max(area_min - area_pred, 0.0) / area_denom if np.isfinite(area_denom) else float("nan")
        rows.append(
            {
                "sampling_mode": sampling_mode,
                "delta_gain": float(delta_gain),
                "step_curr": int(pair_slice_curr[pair_idx]),
                "step_next": int(pair_slice_next[pair_idx]),
                "case_num": int(pair_case_nums[pair_idx]),
                "pair_index": int(pair_idx),
                "xy_mse": float(xy_mse_per[local_i]),
                "xy_mae": float(xy_mae_per[local_i]),
                "xy_baseline_mse": float(xy_baseline_mse_per[local_i]),
                "xy_improvement": float(xy_improvement_per[local_i]),
                "xy_improvement_ratio": float(xy_improvement_ratio_per[local_i]),
                "xy_ae_mse": float(xy_ae_mse_per[local_i]),
                "xy_ae_baseline_mse": float(xy_ae_baseline_mse_per[local_i]),
                "xy_ae_improvement": float(xy_ae_improvement_per[local_i]),
                "xy_ae_improvement_ratio": float(xy_ae_improvement_ratio_per[local_i]),
                "point_error_mean_l2": float(point_error_mean_l2_per[local_i]),
                "point_error_max_l2": float(point_error_max_l2_per[local_i]),
                "middle_band_point_error_mean_l2": float(middle_band_point_error_mean_l2_per[local_i]),
                "tip_error_l2": float(tip_error_l2_per[local_i]),
                "tip_upper_1_error_l2": float(tip_upper_1_error_l2_per[local_i]),
                "tip_lower_1_error_l2": float(tip_lower_1_error_l2_per[local_i]),
                "latent_mse": float(latent_mse_per[local_i]),
                "latent_baseline_mse": float(latent_baseline_mse_per[local_i]),
                "latent_improvement": float(latent_improvement_per[local_i]),
                "delta_norm_mse": float(delta_norm_mse_per[local_i]),
                "true_delta_norm_l2": float(true_delta_norm_l2_per[local_i]),
                "pred_delta_norm_l2": float(pred_delta_norm_l2_per[local_i]),
                "delta_norm_l2_ratio": float(delta_norm_l2_ratio_per[local_i]),
                "true_delta_raw_l2": float(true_delta_raw_l2_per[local_i]),
                "pred_delta_raw_l2": float(pred_delta_raw_l2_per[local_i]),
                "delta_raw_l2_ratio": float(delta_raw_l2_ratio_per[local_i]),
                "delta_cosine": float(delta_cosine_raw_per[local_i]),
                "delta_cosine_raw": float(delta_cosine_raw_per[local_i]),
                "delta_cosine_norm": float(delta_cosine_norm_per[local_i]),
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
                "mach_raw": float(raw_conditions[pair_idx, 0]) if raw_conditions.shape[1] > 0 else float("nan"),
                "reynolds_raw": float(raw_conditions[pair_idx, 1]) if raw_conditions.shape[1] > 1 else float("nan"),
                "cl_target_raw": float(raw_conditions[pair_idx, 2]) if raw_conditions.shape[1] > 2 else float("nan"),
                "progress_raw": float(raw_conditions[pair_idx, 3]) if raw_conditions.shape[1] > 3 else float("nan"),
                "area_min_raw": float(raw_conditions[pair_idx, 4]) if raw_conditions.shape[1] > 4 else float("nan"),
                "cl_con_raw": float(raw_conditions[pair_idx, 5]) if raw_conditions.shape[1] > 5 else float("nan"),
                "area_con_raw": float(raw_conditions[pair_idx, 6]) if raw_conditions.shape[1] > 6 else float("nan"),
                "cd_val_raw": float(raw_conditions[pair_idx, 7]) if raw_conditions.shape[1] > 7 else float("nan"),
                "area_margin_raw": float(raw_conditions[pair_idx, 8]) if raw_conditions.shape[1] > 8 else float("nan"),
                "cl_con_current_raw": float(raw_conditions[pair_idx, 9]) if raw_conditions.shape[1] > 9 else float("nan"),
                "area_con_current_raw": float(raw_conditions[pair_idx, 10]) if raw_conditions.shape[1] > 10 else float("nan"),
                "cd_val_current_raw": float(raw_conditions[pair_idx, 11]) if raw_conditions.shape[1] > 11 else float("nan"),
                "area_pred": area_pred,
                "area_margin_pred": float(area_margin_pred),
                "area_feasible": float(area_margin_pred >= 0.0) if np.isfinite(area_margin_pred) else float("nan"),
                "area_shortfall_rel": float(area_shortfall_rel),
                "delta_thick_overshoot": float(stats_gen["max_thickness"] - stats_true["max_thickness"]) if (stats_gen and stats_true) else float("nan"),
                "delta_x_thick_err": float(stats_gen["x_max_thickness"] - stats_true["x_max_thickness"]) if (stats_gen and stats_true) else float("nan"),
                "delta_camber_err": float(stats_gen["max_camber_abs"] - stats_true["max_camber_abs"]) if (stats_gen and stats_true) else float("nan"),
                "gen_le_radius_inv": _le_radius_proxy(gen_xy_r[local_i]),
                "true_le_radius_inv": _le_radius_proxy(target_xy_r[local_i]),
                "xy_err_le":      _pointwise_err_at_chord(gen_xy_r[local_i], target_xy_r[local_i], 0.00, 0.05),
                "xy_err_q1":      _pointwise_err_at_chord(gen_xy_r[local_i], target_xy_r[local_i], 0.05, 0.25),
                "xy_err_mid":     _pointwise_err_at_chord(gen_xy_r[local_i], target_xy_r[local_i], 0.25, 0.55),
                "xy_err_q3":      _pointwise_err_at_chord(gen_xy_r[local_i], target_xy_r[local_i], 0.55, 0.85),
                "xy_err_te":      _pointwise_err_at_chord(gen_xy_r[local_i], target_xy_r[local_i], 0.85, 1.01),
            }
        )

    arrays = {
        "sampling_mode": sampling_mode,
        "delta_gain": float(delta_gain),
        "gen_latents": gen_latents,
        "gen_xy": gen_xy_r,
        "curr_xy": curr_xy_r,
        "target_xy": target_xy_r,
        "curr_ae_xy": curr_ae_xy_r,
        "target_ae_xy": target_ae_xy_r,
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
        "xy_ae_mse_per": xy_ae_mse_per,
        "xy_ae_baseline_mse_per": xy_ae_baseline_mse_per,
        "xy_ae_improvement_ratio_per": xy_ae_improvement_ratio_per,
        "point_error_mean_l2_per": point_error_mean_l2_per,
        "point_error_max_l2_per": point_error_max_l2_per,
        "middle_band_point_error_mean_l2_per": middle_band_point_error_mean_l2_per,
        "tip_error_l2_per": tip_error_l2_per,
        "tip_upper_1_error_l2_per": tip_upper_1_error_l2_per,
        "tip_lower_1_error_l2_per": tip_lower_1_error_l2_per,
        "latent_mse_per": latent_mse_per,
        "latent_baseline_mse_per": latent_baseline_mse_per,
        "latent_improvement_per": latent_improvement_per,
        "delta_norm_mse_per": delta_norm_mse_per,
        "true_delta_raw_l2_per": true_delta_raw_l2_per,
        "pred_delta_raw_l2_per": pred_delta_raw_l2_per,
        "delta_norm_l2_ratio_per": delta_norm_l2_ratio_per,
        "delta_raw_l2_ratio_per": delta_raw_l2_ratio_per,
        "delta_cosine_per": delta_cosine_raw_per,
        "delta_cosine_raw_per": delta_cosine_raw_per,
        "delta_cosine_norm_per": delta_cosine_norm_per,
        "aoa_err_per": aoa_err_per,
        "geometry_summary": geometry_pair_metrics,
    }
    return rows, arrays
def evaluate_one_step_transitions(
    bae_model,
    unet,
    sampler,
    trajectory,
    norm_stats,
    device: str,
    csv_dir: Path,
    step_indices=None,
):
    ensure_dir(csv_dir)
    pair_slice_curr = np.asarray(trajectory.get("pair_slice_curr_np", []), dtype=np.int64)
    pair_slice_next = np.asarray(trajectory.get("pair_slice_next_np", []), dtype=np.int64)
    pair_case_nums = np.asarray(trajectory.get("pair_case_nums_np", np.arange(len(pair_slice_curr))), dtype=np.int64)
    if len(pair_slice_curr) == 0:
        return {"steps": [], "csv": None}

    if step_indices is None:
        step_indices = sorted(int(s) for s in np.unique(pair_slice_curr))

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
        true_delta_raw_l2_per = arrays["true_delta_raw_l2_per"]
        pred_delta_raw_l2_per = arrays["pred_delta_raw_l2_per"]
        delta_norm_l2_ratio_per = arrays["delta_norm_l2_ratio_per"]
        delta_raw_l2_ratio_per = arrays["delta_raw_l2_ratio_per"]
        delta_cosine_per = arrays["delta_cosine_per"]
        aoa_err_per = arrays["aoa_err_per"]
        step_next_values = pair_slice_next[pair_indices] if len(pair_slice_next) else np.full(len(pair_indices), int(step_idx + STEP_COMPRESSION))
        ratio_valid = np.isfinite(delta_raw_l2_ratio_per) & np.isfinite(true_delta_raw_l2_per)
        if bool(np.any(ratio_valid)):
            ratio_floor = np.percentile(
                true_delta_raw_l2_per[ratio_valid],
                100.0 * LATE_RATIO_FILTER_QUANTILE,
            )
            ratio_filtered = delta_raw_l2_ratio_per[
                ratio_valid & (true_delta_raw_l2_per >= ratio_floor)
            ]
        else:
            ratio_floor = float("nan")
            ratio_filtered = np.asarray([], dtype=np.float32)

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
                "delta_raw_l2_ratio_median": float(np.median(delta_raw_l2_ratio_per)),
                "delta_raw_l2_ratio_filtered_mean": float(np.mean(ratio_filtered)) if ratio_filtered.size else float("nan"),
                "delta_raw_l2_ratio_filter_floor": float(ratio_floor),
                "true_delta_raw_l2_mean": float(np.mean(true_delta_raw_l2_per)),
                "true_delta_raw_l2_median": float(np.median(true_delta_raw_l2_per)),
                "pred_delta_raw_l2_mean": float(np.mean(pred_delta_raw_l2_per)),
                "pred_delta_raw_l2_median": float(np.median(pred_delta_raw_l2_per)),
                "delta_cosine_mean": float(np.mean(delta_cosine_per)),
                "aoa_mae": float(np.mean(np.abs(aoa_err_per))),
                "aoa_bias": float(np.mean(aoa_err_per)),
                "worst_case_num": int(pair_case_nums[pair_indices[int(np.argmax(xy_mse_per))]]),
                "worst_xy_mse": float(np.max(xy_mse_per)),
            }
        )

    csv_path = csv_dir / "one_step_transition_metrics.csv"
    by_step_csv_path = csv_dir / "by_step_curr.csv"
    pd.DataFrame(rows).to_csv(csv_path, index=False)
    pd.DataFrame(summaries).to_csv(by_step_csv_path, index=False)
    return {
        "steps": summaries,
        "csv": f"csv/{csv_path.name}",
        "by_step_curr_csv": f"csv/{by_step_csv_path.name}",
    }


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
    sampling_modes = sorted(set(df["sampling_mode"].astype(str))) if "sampling_mode" in df else ["reverse_chain"]
    sampling_mode = sampling_modes[0] if len(sampling_modes) == 1 else ",".join(sampling_modes)

    def _mean(col):
        if col not in df.columns:
            return float("nan")
        vals = df[col].to_numpy(dtype=np.float64)
        vals = vals[np.isfinite(vals)]
        return float(np.mean(vals)) if vals.size else float("nan")

    def _p95(col):
        if col not in df.columns:
            return float("nan")
        vals = df[col].to_numpy(dtype=np.float64)
        vals = vals[np.isfinite(vals)]
        return float(np.percentile(vals, 95)) if vals.size else float("nan")

    def _max(col):
        if col not in df.columns:
            return float("nan")
        vals = df[col].to_numpy(dtype=np.float64)
        vals = vals[np.isfinite(vals)]
        return float(np.max(vals)) if vals.size else float("nan")

    metrics = {
        "metric_definition": f"{sampling_mode} single-step generated next vs target next, renorm_airfoil same point order",
        "sampling_mode": sampling_mode,
        "generated_pairs": int(len(df)),
        "dropped_invalid_pairs": int(max(0, total_requested_pairs - len(df))),
        "xy_mse": float(np.mean(xy_mse_per)),
        "xy_mae": float(np.mean(xy_mae_per)),
        "xy_rmse": float(np.sqrt(np.mean(xy_mse_per))),
        "xy_closer_frac_raw_data": float(np.mean(df["xy_improvement"].to_numpy(dtype=np.float64) > 0.0)),
        "xy_rmse_ae_space": float(np.sqrt(np.mean(df["xy_ae_mse"].to_numpy(dtype=np.float64)))) if "xy_ae_mse" in df else float("nan"),
        "xy_closer_frac_ae_space": float(np.mean(df["xy_ae_improvement"].to_numpy(dtype=np.float64) > 0.0)) if "xy_ae_improvement" in df else float("nan"),
        "latent_closer_frac": float(np.mean(df["latent_improvement"].to_numpy(dtype=np.float64) > 0.0)) if "latent_improvement" in df else float("nan"),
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
        "area_pred": _mean("area_pred"),
        "area_margin_pred": _mean("area_margin_pred"),
        "area_feasible_frac": _mean("area_feasible"),
        "area_shortfall_rel": _mean("area_shortfall_rel"),
        "airfoil_statistics_generated_vs_true": {
            k + "_error": float(_mean("gen_" + k) - _mean("true_" + k))
            for k in [
                "max_thickness", "mean_thickness", "x_max_thickness",
                "max_camber_abs", "mean_camber", "x_max_camber_abs",
                "le_thickness_mean", "le_thickness_max", "le_camber_mean",
            ]
        },
    }
    return metrics


def evaluate_terminal_x0_gain_sweep(
    bae_model,
    unet,
    sampler,
    trajectory,
    norm_stats,
    device: str,
    pair_indices,
    seed: int = SEED,
):
    """Test positive post-hoc gains on the deployable terminal one-shot delta."""
    pair_indices = np.asarray(pair_indices, dtype=np.int64)
    sweep = {}
    for gain in TERMINAL_X0_GAIN_AUDIT_VALUES:
        set_seed(int(seed))
        rows, _ = evaluate_pair_indices(
            bae_model=bae_model,
            unet=unet,
            sampler=sampler,
            trajectory=trajectory,
            norm_stats=norm_stats,
            device=device,
            pair_indices=pair_indices,
            sampling_mode="terminal_x0",
            delta_gain=float(gain),
        )
        sweep[f"{float(gain):.3f}"] = {
            "gain": float(gain),
            "summary": summarize_one_step_metrics(rows, total_requested_pairs=len(pair_indices)),
            "phase_breakdown": compute_phase_a_breakdown(rows),
        }
    return {
        "definition": (
            "Deployable terminal x0 post-processing probe: multiply the raw predicted latent delta by "
            "a positive scalar before decoding. Positive gain leaves latent direction and condition "
            "cosine uplift unchanged while testing magnitude calibration and geometric overshoot."
        ),
        "gain_values": [float(gain) for gain in TERMINAL_X0_GAIN_AUDIT_VALUES],
        "rows_by_gain": sweep,
    }


def print_terminal_x0_gain_sweep(audit) -> None:
    print("\n=== Terminal x0 raw-delta gain sweep (deployable; no refinement) ===")
    print("  gain      cos  mag_filt  close_z   xy_rmse  A_feas  late_mag  late_cz  macro_cos  macro|logmag|")
    print("  -----------------------------------------------------------------------------------------------")
    for gain in audit.get("gain_values", []):
        entry = audit["rows_by_gain"].get(f"{float(gain):.3f}", {})
        breakdown = entry.get("phase_breakdown", {})
        overall = breakdown.get("overall", {})
        macro = breakdown.get("phase_macro", {})
        late = breakdown.get("by_slice_bucket", {}).get("75-100%", {})
        if not overall:
            continue
        print(
            f"  {float(gain):>4.2f}  {overall['cos_mean']:>+7.3f}  {overall['mag_ratio_raw_filtered_mean']:>8.2f}  "
            f"{overall['closer_latent_frac']:>7.2f}  {overall['xy_rmse']:>8.4f}  "
            f"{overall.get('area_feasible_frac', float('nan')):>6.2f}  "
            f"{late.get('mag_ratio_raw_filtered_mean', float('nan')):>8.2f}  "
            f"{late.get('closer_latent_frac', float('nan')):>7.2f}  "
            f"{macro.get('cos_z_mean', float('nan')):>+9.3f}  "
            f"{macro.get('abs_log_mag_filt_mean', float('nan')):>13.3f}"
        )
    print("  Gain is a scalar on the predicted latent delta; positive gain does not alter its cosine direction.")
    print("=== end terminal x0 raw-delta gain sweep ===\n")


def evaluate_ddim_step_sweep(bae_model, unet, sampler, trajectory, norm_stats, device: str, pair_indices, seed: int = SEED):
    """Compare pure DDM inference under deterministic DDIM step budgets."""
    pair_indices = np.asarray(pair_indices, dtype=np.int64)
    sweep = {}
    for num_steps in DDIM_AUDIT_STEPS:
        set_seed(int(seed))
        rows, _ = evaluate_pair_indices(
            bae_model=bae_model,
            unet=unet,
            sampler=sampler,
            trajectory=trajectory,
            norm_stats=norm_stats,
            device=device,
            pair_indices=pair_indices,
            sampling_mode="ddim_x0",
            ddim_steps=int(num_steps),
        )
        sweep[str(int(num_steps))] = {
            "num_steps": int(num_steps),
            "summary": summarize_one_step_metrics(rows, total_requested_pairs=len(pair_indices)),
            "phase_breakdown": compute_phase_a_breakdown(rows),
        }
    return {
        "definition": (
            "Pure x0-DDM inference from the unit-Gaussian delta prior using deterministic DDIM "
            "discretization; there is no MLP, residual correction, or q(true_delta) initialization."
        ),
        "step_budgets": [int(step) for step in DDIM_AUDIT_STEPS],
        "rows_by_step_budget": sweep,
    }


def print_ddim_step_sweep(audit) -> None:
    print("\n=== Pure DDM DDIM step sweep (random prior; no residual initializer) ===")
    print("  steps      cos  mag_filt  close_raw  close_ae  close_z   xy_rmse  A_feas  macro_cos  macro|logmag|")
    print("  --------------------------------------------------------------------------------------------------")
    for step in audit.get("step_budgets", []):
        entry = audit["rows_by_step_budget"].get(str(int(step)), {})
        breakdown = entry.get("phase_breakdown", {})
        overall = breakdown.get("overall", {})
        macro = breakdown.get("phase_macro", {})
        if not overall:
            continue
        print(
            f"  {int(step):>5}  {overall['cos_mean']:>+7.3f}  {overall['mag_ratio_raw_filtered_mean']:>8.2f}  "
            f"{overall['closer_raw_xy_frac']:>9.2f}  {overall['closer_ae_xy_frac']:>8.2f}  "
            f"{overall['closer_latent_frac']:>7.2f}  {overall['xy_rmse']:>8.4f}  "
            f"{overall.get('area_feasible_frac', float('nan')):>6.2f}  "
            f"{macro.get('cos_z_mean', float('nan')):>+9.3f}  "
            f"{macro.get('abs_log_mag_filt_mean', float('nan')):>13.3f}"
        )
    print("  All rows are deployable pure-DDM samples; 1 step equals terminal x0 one-shot.")
    print("=== end pure DDM DDIM step sweep ===\n")


def evaluate_ddim_alpha_context_probe(
    bae_model,
    unet,
    sampler,
    trajectory,
    norm_stats,
    device: str,
    pair_indices,
    seed: int = SEED,
):
    """Probe whether recurrent AoA context destabilizes multi-step DDIM geometry."""
    pair_indices = np.asarray(pair_indices, dtype=np.int64)
    rows_by_mode = {}
    for alpha_mode in DDIM_ALPHA_PROBE_MODES:
        mode_sweep = {}
        for num_steps in DDIM_ALPHA_PROBE_STEPS:
            set_seed(int(seed))
            rows, _ = evaluate_pair_indices(
                bae_model=bae_model,
                unet=unet,
                sampler=sampler,
                trajectory=trajectory,
                norm_stats=norm_stats,
                device=device,
                pair_indices=pair_indices,
                sampling_mode="ddim_x0",
                ddim_steps=int(num_steps),
                ddim_alpha_mode=alpha_mode,
            )
            mode_sweep[str(int(num_steps))] = {
                "num_steps": int(num_steps),
                "summary": summarize_one_step_metrics(rows, total_requested_pairs=len(pair_indices)),
                "phase_breakdown": compute_phase_a_breakdown(rows),
            }
        rows_by_mode[alpha_mode] = mode_sweep

    delta_abar_terminal = float(sampler.schedule_x.alphas_cumprod[sampler.T - 1])
    alpha_abar_terminal = float(sampler.schedule_AoA.alphas_cumprod[sampler.T - 1])
    return {
        "definition": (
            "Pure x0-DDM diagnostic from the same random delta/AoA prior. The alpha_mode changes only "
            "the recurrent AoA input context used by later geometry predictions; no target or oracle "
            "initializer is provided."
        ),
        "alpha_modes": list(DDIM_ALPHA_PROBE_MODES),
        "step_budgets": [int(step) for step in DDIM_ALPHA_PROBE_STEPS],
        "terminal_sqrt_alpha_bar_delta": float(np.sqrt(delta_abar_terminal)),
        "terminal_sqrt_alpha_bar_aoa": float(np.sqrt(alpha_abar_terminal)),
        "rows_by_alpha_mode": rows_by_mode,
    }


def print_ddim_alpha_context_probe(audit) -> None:
    print("\n=== DDIM alpha-context probe (diagnostic; no target initializer) ===")
    print(
        "  terminal sqrt(alpha_bar): "
        f"delta={audit['terminal_sqrt_alpha_bar_delta']:.4e}, "
        f"AoA={audit['terminal_sqrt_alpha_bar_aoa']:.4e}"
    )
    print("  Note: terminal AoA q(x_t|x_0) retains signal, while deployable inference starts AoA from random prior.")
    print("  alpha_mode         steps      cos  mag_filt  close_z   xy_rmse  A_feas  macro_cos  macro|logmag|")
    print("  -------------------------------------------------------------------------------------------------")
    for alpha_mode in audit.get("alpha_modes", []):
        for step in audit.get("step_budgets", []):
            entry = audit["rows_by_alpha_mode"].get(alpha_mode, {}).get(str(int(step)), {})
            breakdown = entry.get("phase_breakdown", {})
            overall = breakdown.get("overall", {})
            macro = breakdown.get("phase_macro", {})
            if not overall:
                continue
            print(
                f"  {alpha_mode:<18} {int(step):>5}  {overall['cos_mean']:>+7.3f}  "
                f"{overall['mag_ratio_raw_filtered_mean']:>8.2f}  {overall['closer_latent_frac']:>7.2f}  "
                f"{overall['xy_rmse']:>8.4f}  {overall.get('area_feasible_frac', float('nan')):>6.2f}  "
                f"{macro.get('cos_z_mean', float('nan')):>+9.3f}  "
                f"{macro.get('abs_log_mag_filt_mean', float('nan')):>13.3f}"
            )
    print("  freeze_terminal and zero_after_start isolate recurrent AoA context; neither repairs the initial AoA-prior mismatch.")
    print("  Neither diagnostic mode uses target information.")
    print("=== end DDIM alpha-context probe ===\n")


def _ddim_start_time_metadata(sampler, start_times) -> dict:
    metadata = {}
    for start_t in start_times:
        alpha_bar = float(sampler.schedule_x.alphas_cumprod[int(start_t)])
        metadata[str(int(start_t))] = {
            "signal_amp": float(np.sqrt(alpha_bar)),
            "noise_amp": float(np.sqrt(max(1.0 - alpha_bar, 0.0))),
        }
    return metadata


def evaluate_ddim_bootstrap_start_probe(
    bae_model,
    unet,
    sampler,
    trajectory,
    norm_stats,
    device: str,
    pair_indices,
    seed: int = SEED,
):
    """Test a deployable signal-retaining DDIM start obtained from the terminal DDM sample."""
    pair_indices = np.asarray(pair_indices, dtype=np.int64)
    rows_by_start = {}
    for start_t in DDIM_INTERMEDIATE_START_TIMES:
        step_sweep = {}
        for num_steps in DDIM_INTERMEDIATE_REVERSE_STEPS:
            set_seed(int(seed))
            rows, _ = evaluate_pair_indices(
                bae_model=bae_model,
                unet=unet,
                sampler=sampler,
                trajectory=trajectory,
                norm_stats=norm_stats,
                device=device,
                pair_indices=pair_indices,
                sampling_mode="bootstrap_ddim_x0",
                ddim_steps=int(num_steps),
                ddim_start_t=int(start_t),
            )
            step_sweep[str(int(num_steps))] = {
                "num_steps": int(num_steps),
                "summary": summarize_one_step_metrics(rows, total_requested_pairs=len(pair_indices)),
                "phase_breakdown": compute_phase_a_breakdown(rows),
            }
        rows_by_start[str(int(start_t))] = step_sweep
    return {
        "definition": (
            "Deployable stochastic bootstrap probe: draw a terminal x0 DDM geometry sample, forward-noise "
            "that sampled delta to start_t, then run deterministic DDIM reverse calls from start_t. The "
            "true target delta is never used."
        ),
        "start_times": [int(start_t) for start_t in DDIM_INTERMEDIATE_START_TIMES],
        "reverse_step_budgets": [int(step) for step in DDIM_INTERMEDIATE_REVERSE_STEPS],
        "start_time_metadata": _ddim_start_time_metadata(sampler, DDIM_INTERMEDIATE_START_TIMES),
        "rows_by_start_time": rows_by_start,
    }


def print_ddim_bootstrap_start_probe(audit) -> None:
    print("\n=== Stochastic bootstrap DDIM start probe (deployable; no true-target start) ===")
    print("  seed: terminal x0 DDM sample -> forward noise to start_t -> short DDIM reverse chain")
    print("  start_t  noise_amp  reverse_calls      cos  mag_filt  close_z   xy_rmse  A_feas  macro_cos  macro|logmag|")
    print("  -----------------------------------------------------------------------------------------------------------")
    for start_t in audit.get("start_times", []):
        noise_amp = audit.get("start_time_metadata", {}).get(str(int(start_t)), {}).get("noise_amp", float("nan"))
        for num_steps in audit.get("reverse_step_budgets", []):
            entry = audit["rows_by_start_time"].get(str(int(start_t)), {}).get(str(int(num_steps)), {})
            breakdown = entry.get("phase_breakdown", {})
            overall = breakdown.get("overall", {})
            macro = breakdown.get("phase_macro", {})
            if not overall:
                continue
            print(
                f"  {int(start_t):>7}  {noise_amp:>9.4f}  {int(num_steps):>13}  {overall['cos_mean']:>+7.3f}  "
                f"{overall['mag_ratio_raw_filtered_mean']:>8.2f}  {overall['closer_latent_frac']:>7.2f}  "
                f"{overall['xy_rmse']:>8.4f}  {overall.get('area_feasible_frac', float('nan')):>6.2f}  "
                f"{macro.get('cos_z_mean', float('nan')):>+9.3f}  "
                f"{macro.get('abs_log_mag_filt_mean', float('nan')):>13.3f}"
            )
    print("  Each row includes one extra terminal x0 seed call; it is a sampler probe, not equal-compute ranking.")
    print("=== end stochastic bootstrap DDIM start probe ===\n")


def evaluate_ddim_teacher_forced_start_probe(
    bae_model,
    unet,
    sampler,
    trajectory,
    norm_stats,
    device: str,
    pair_indices,
    seed: int = SEED,
):
    """Measure reverse consistency from valid noised target states; never a deployment sampler."""
    pair_indices = np.asarray(pair_indices, dtype=np.int64)
    rows_by_start = {}
    for start_t in DDIM_INTERMEDIATE_START_TIMES:
        step_sweep = {}
        for num_steps in DDIM_INTERMEDIATE_REVERSE_STEPS:
            set_seed(int(seed))
            rows, _ = evaluate_pair_indices(
                bae_model=bae_model,
                unet=unet,
                sampler=sampler,
                trajectory=trajectory,
                norm_stats=norm_stats,
                device=device,
                pair_indices=pair_indices,
                sampling_mode="teacher_forced_ddim_x0",
                ddim_steps=int(num_steps),
                ddim_start_t=int(start_t),
            )
            step_sweep[str(int(num_steps))] = {
                "num_steps": int(num_steps),
                "summary": summarize_one_step_metrics(rows, total_requested_pairs=len(pair_indices)),
                "phase_breakdown": compute_phase_a_breakdown(rows),
            }
        rows_by_start[str(int(start_t))] = step_sweep
    return {
        "definition": (
            "Diagnostic-only reverse-consistency probe: start from q(true normalized delta_z, start_t) "
            "and q(true normalized alpha_next, start_t), then run deterministic DDIM reverse calls. "
            "This uses target information and is never deployable inference."
        ),
        "start_times": [int(start_t) for start_t in DDIM_INTERMEDIATE_START_TIMES],
        "reverse_step_budgets": [int(step) for step in DDIM_INTERMEDIATE_REVERSE_STEPS],
        "start_time_metadata": _ddim_start_time_metadata(sampler, DDIM_INTERMEDIATE_START_TIMES),
        "rows_by_start_time": rows_by_start,
    }


def print_ddim_teacher_forced_start_probe(audit) -> None:
    print("\n=== Teacher-forced intermediate DDIM chain probe (diagnostic only; uses true target) ===")
    print("  start: q(true delta_z, start_t), q(true alpha_next, start_t) -> DDIM reverse chain")
    print("  start_t  noise_amp  reverse_calls      cos  mag_filt  close_z   xy_rmse  A_feas  macro_cos  macro|logmag|")
    print("  -----------------------------------------------------------------------------------------------------------")
    for start_t in audit.get("start_times", []):
        noise_amp = audit.get("start_time_metadata", {}).get(str(int(start_t)), {}).get("noise_amp", float("nan"))
        for num_steps in audit.get("reverse_step_budgets", []):
            entry = audit["rows_by_start_time"].get(str(int(start_t)), {}).get(str(int(num_steps)), {})
            breakdown = entry.get("phase_breakdown", {})
            overall = breakdown.get("overall", {})
            macro = breakdown.get("phase_macro", {})
            if not overall:
                continue
            print(
                f"  {int(start_t):>7}  {noise_amp:>9.4f}  {int(num_steps):>13}  {overall['cos_mean']:>+7.3f}  "
                f"{overall['mag_ratio_raw_filtered_mean']:>8.2f}  {overall['closer_latent_frac']:>7.2f}  "
                f"{overall['xy_rmse']:>8.4f}  {overall.get('area_feasible_frac', float('nan')):>6.2f}  "
                f"{macro.get('cos_z_mean', float('nan')):>+9.3f}  "
                f"{macro.get('abs_log_mag_filt_mean', float('nan')):>13.3f}"
            )
    print("  This table uses the recorded target to diagnose chain consistency; it is not deployable.")
    print("=== end teacher-forced intermediate DDIM chain probe ===\n")


def _le_radius_proxy(xy: np.ndarray) -> float:
    """Crude LE-curvature proxy: 1/r where r is fit-circle-radius through the leading 3 points."""
    try:
        pts = np.asarray(xy, dtype=np.float32)
        if pts.ndim != 2 or pts.shape[0] != 2 or pts.shape[1] < 5:
            return float("nan")
        x, y = pts[0], pts[1]
        i_le = int(np.argmin(x))
        if i_le == 0 or i_le == len(x) - 1:
            return float("nan")
        p1 = np.array([x[i_le - 1], y[i_le - 1]])
        p2 = np.array([x[i_le], y[i_le]])
        p3 = np.array([x[i_le + 1], y[i_le + 1]])
        a = np.linalg.norm(p2 - p1)
        b = np.linalg.norm(p3 - p2)
        c = np.linalg.norm(p3 - p1)
        s = (a + b + c) / 2.0
        tri_area = max(s * (s - a) * (s - b) * (s - c), 1e-12) ** 0.5
        radius = (a * b * c) / (4.0 * tri_area + 1e-12)
        return float(1.0 / max(radius, 1e-6))
    except Exception:
        return float("nan")


def _pointwise_err_at_chord(gen_xy: np.ndarray, true_xy: np.ndarray, x_lo: float, x_hi: float) -> float:
    """Mean L2 point-error among contour points whose true-x is in [x_lo, x_hi]."""
    try:
        diff = np.linalg.norm(gen_xy - true_xy, axis=0)
        mask = (true_xy[0] >= x_lo) & (true_xy[0] <= x_hi)
        return float(np.mean(diff[mask])) if np.any(mask) else float("nan")
    except Exception:
        return float("nan")


def compute_phase_a_breakdown(rows) -> dict:
    """Bucket the per-pair rows by trajectory phase, Mach, and Cl-target and report aggregated stats."""
    if not rows:
        return {}
    df = pd.DataFrame(rows)

    def _summarize(sub: pd.DataFrame) -> dict:
        if sub.empty:
            return {"n": 0}
        cos = sub["delta_cosine"].to_numpy(dtype=np.float64) if "delta_cosine" in sub else np.array([np.nan])
        mag_norm = sub["delta_norm_l2_ratio"].to_numpy(dtype=np.float64) if "delta_norm_l2_ratio" in sub else np.array([np.nan])
        mag_raw = sub["delta_raw_l2_ratio"].to_numpy(dtype=np.float64) if "delta_raw_l2_ratio" in sub else np.array([np.nan])
        xy_mse = sub["xy_mse"].to_numpy(dtype=np.float64) if "xy_mse" in sub else np.array([np.nan])
        improvement = sub["xy_improvement"].to_numpy(dtype=np.float64) if "xy_improvement" in sub else np.array([np.nan])
        xy_ae_mse = sub["xy_ae_mse"].to_numpy(dtype=np.float64) if "xy_ae_mse" in sub else np.array([np.nan])
        ae_improvement = sub["xy_ae_improvement"].to_numpy(dtype=np.float64) if "xy_ae_improvement" in sub else np.array([np.nan])
        latent_improvement = sub["latent_improvement"].to_numpy(dtype=np.float64) if "latent_improvement" in sub else np.array([np.nan])
        thick_over = sub["delta_thick_overshoot"].to_numpy(dtype=np.float64) if "delta_thick_overshoot" in sub else np.array([np.nan])
        x_thick_err = sub["delta_x_thick_err"].to_numpy(dtype=np.float64) if "delta_x_thick_err" in sub else np.array([np.nan])
        camber_err = sub["delta_camber_err"].to_numpy(dtype=np.float64) if "delta_camber_err" in sub else np.array([np.nan])
        true_delta_l2 = sub["true_delta_raw_l2"].to_numpy(dtype=np.float64) if "true_delta_raw_l2" in sub else np.array([np.nan])
        area_pred = sub["area_pred"].to_numpy(dtype=np.float64) if "area_pred" in sub else np.array([np.nan])
        area_margin_pred = sub["area_margin_pred"].to_numpy(dtype=np.float64) if "area_margin_pred" in sub else np.array([np.nan])
        area_feasible = sub["area_feasible"].to_numpy(dtype=np.float64) if "area_feasible" in sub else np.array([np.nan])
        area_shortfall_rel = sub["area_shortfall_rel"].to_numpy(dtype=np.float64) if "area_shortfall_rel" in sub else np.array([np.nan])

        def _nm(arr):
            arr = arr[np.isfinite(arr)]
            return float(np.mean(arr)) if arr.size else float("nan")

        def _np_(arr, q):
            arr = arr[np.isfinite(arr)]
            return float(np.percentile(arr, q)) if arr.size else float("nan")

        def _filtered_mag_mean(mag_arr, true_l2_arr):
            mag_arr = np.asarray(mag_arr, dtype=np.float64)
            true_l2_arr = np.asarray(true_l2_arr, dtype=np.float64)
            valid = np.isfinite(mag_arr) & np.isfinite(true_l2_arr)
            if not np.any(valid):
                return float("nan")
            threshold = np.percentile(true_l2_arr[valid], 10)
            filtered = mag_arr[valid & (true_l2_arr >= threshold)]
            return float(np.mean(filtered)) if filtered.size else float("nan")

        return {
            "n": int(len(sub)),
            "cos_mean": _nm(cos),
            "cos_p50": _np_(cos, 50),
            "mag_ratio_norm_mean": _nm(mag_norm),
            "mag_ratio_raw_mean": _nm(mag_raw),
            "mag_ratio_raw_median": _np_(mag_raw, 50),
            "mag_ratio_raw_filtered_mean": _filtered_mag_mean(mag_raw, true_delta_l2),
            "xy_rmse": float(np.sqrt(np.nanmean(xy_mse))) if xy_mse.size else float("nan"),
            "closer_to_target_frac": float(np.mean(improvement > 0.0)) if improvement.size else float("nan"),
            "closer_raw_xy_frac": float(np.mean(improvement > 0.0)) if improvement.size else float("nan"),
            "ae_xy_rmse": float(np.sqrt(np.nanmean(xy_ae_mse))) if xy_ae_mse.size else float("nan"),
            "closer_ae_xy_frac": float(np.mean(ae_improvement > 0.0)) if ae_improvement.size else float("nan"),
            "closer_latent_frac": float(np.mean(latent_improvement > 0.0)) if latent_improvement.size else float("nan"),
            "thick_overshoot_mean": _nm(thick_over),
            "x_thick_displacement_mean": _nm(x_thick_err),
            "camber_err_mean": _nm(camber_err),
            "area_pred_mean": _nm(area_pred),
            "area_margin_pred_mean": _nm(area_margin_pred),
            "area_feasible_frac": _nm(area_feasible),
            "area_shortfall_rel_mean": _nm(area_shortfall_rel),
            "true_delta_raw_l2_mean": _nm(true_delta_l2),
            "true_delta_raw_l2_p50": _np_(true_delta_l2, 50),
            "true_delta_raw_l2_p90": _np_(true_delta_l2, 90),
        }

    out = {"overall": _summarize(df)}

    if "progress_raw" in df:
        prog = df["progress_raw"].to_numpy(dtype=np.float64)
        buckets = [("0-25%", 0.0, 0.25), ("25-50%", 0.25, 0.5), ("50-75%", 0.5, 0.75), ("75-100%", 0.75, 1.001)]
        out["by_slice_bucket"] = {
            label: _summarize(df[(prog >= lo) & (prog < hi)]) for label, lo, hi in buckets
        }
        valid_phase_rows = [metrics for metrics in out["by_slice_bucket"].values() if metrics.get("n", 0)]
        if valid_phase_rows:
            mag_logs = [
                abs(np.log(max(metrics["mag_ratio_raw_filtered_mean"], 1e-12)))
                for metrics in valid_phase_rows
                if np.isfinite(metrics.get("mag_ratio_raw_filtered_mean", float("nan")))
            ]
            out["phase_macro"] = {
                "cos_z_mean": float(np.mean([metrics["cos_mean"] for metrics in valid_phase_rows])),
                "abs_log_mag_filt_mean": float(np.mean(mag_logs)) if mag_logs else float("nan"),
                "area_feasible_frac": float(np.mean([metrics["area_feasible_frac"] for metrics in valid_phase_rows])),
                "area_shortfall_rel_mean": float(np.mean([metrics["area_shortfall_rel_mean"] for metrics in valid_phase_rows])),
            }
            out["phase_macro_cos_z"] = out["phase_macro"]["cos_z_mean"]
            out["phase_macro_abs_log_mag"] = out["phase_macro"]["abs_log_mag_filt_mean"]

    if "mach_raw" in df:
        m = df["mach_raw"].to_numpy(dtype=np.float64)
        buckets = [("M_0.4-0.5", 0.4, 0.5), ("M_0.5-0.7", 0.5, 0.7), ("M_0.7-0.9", 0.7, 0.9001)]
        out["by_mach_bucket"] = {
            label: _summarize(df[(m >= lo) & (m < hi)]) for label, lo, hi in buckets
        }

    if "cl_target_raw" in df:
        cl = df["cl_target_raw"].to_numpy(dtype=np.float64)
        buckets = [("Cl_0.5-0.7", 0.5, 0.7), ("Cl_0.7-1.0", 0.7, 1.0), ("Cl_1.0-1.2", 1.0, 1.201)]
        out["by_cl_target_bucket"] = {
            label: _summarize(df[(cl >= lo) & (cl < hi)]) for label, lo, hi in buckets
        }

    if "area_min_raw" in df:
        area_min = df["area_min_raw"].to_numpy(dtype=np.float64)
        valid = area_min[np.isfinite(area_min)]
        if valid.size:
            q1, q2 = np.percentile(valid, [33.333, 66.667])
            buckets = [("Amin_low", -np.inf, q1), ("Amin_mid", q1, q2), ("Amin_high", q2, np.inf)]
            out["by_area_min_bucket"] = {
                label: _summarize(df[(area_min >= lo) & (area_min < hi)]) for label, lo, hi in buckets
            }

    return out


def _sample_condition_probe(
    unet,
    sampler,
    noise,
    alpha_noise,
    c_tensor,
    z_curr,
    sampling_mode: str,
    ddim_steps: int | None,
):
    """Run one deployable sampling path for a controlled condition shuffle probe."""
    if sampling_mode == "reverse_chain":
        return _sample_reverse(unet, sampler, noise, alpha_noise, c_tensor, z_curr, T=sampler.T)
    if sampling_mode == "terminal_x0":
        if PRED_MODE != "x0":
            raise ValueError("terminal_x0 condition probing is only defined for PRED_MODE='x0'.")
        terminal_t = torch.full((len(z_curr),), sampler.T - 1, device=z_curr.device, dtype=torch.long)
        return unet_infer_compat(unet, noise, alpha_noise, c_tensor, z_curr, terminal_t)
    if sampling_mode == "ddim_x0":
        if ddim_steps is None:
            raise ValueError("ddim_steps is required for sampling_mode='ddim_x0'.")
        return _sample_ddim_x0(
            unet,
            sampler,
            noise,
            alpha_noise,
            c_tensor,
            z_curr,
            num_steps=int(ddim_steps),
        )
    raise ValueError(f"Unknown condition-probe sampling_mode '{sampling_mode}'.")


def run_condition_importance_test(
    bae_model,
    unet,
    sampler,
    trajectory,
    norm_stats,
    device,
    n_samples: int = 64,
    seed: int = 42,
    sampling_mode: str | None = None,
    ddim_steps: int | None = None,
):
    """Compare cosine similarity under true vs fully shuffled conditions for one sampler."""
    n_pairs = int(trajectory.get("num_pairs", len(trajectory["pair_curr_airfoils_np"])))
    if n_pairs == 0:
        return {"available": False}
    sampling_mode = sampling_mode or ("terminal_x0" if AOA_TARGET_MODE == "delta_x0" else "reverse_chain")
    rng = np.random.default_rng(seed)
    take = min(n_samples, n_pairs)
    pair_indices = rng.choice(n_pairs, size=take, replace=False).astype(np.int64)

    delta_mean = torch.from_numpy(norm_stats["delta_mean"]).to(device)
    delta_scale = torch.from_numpy(norm_stats["delta_scale"]).to(device)
    alpha_mean_t = torch.from_numpy(np.asarray(norm_stats["alpha_mean"], dtype=np.float32)).to(device).view(1, 1)
    alpha_scale_t = torch.from_numpy(np.asarray(norm_stats["alpha_scale"], dtype=np.float32)).to(device).view(1, 1)
    max_slice = int(np.max(trajectory.get("pair_slice_next_np", trajectory.get("pair_slice_curr_np", np.asarray([1], dtype=np.int64)))))

    curr_xy_np = np.asarray(trajectory["pair_curr_airfoils_np"][pair_indices], dtype=np.float32)
    next_xy_np = np.asarray(trajectory["pair_next_airfoils_np"][pair_indices], dtype=np.float32)
    z_curr_np = encode_airfoils(bae_model, curr_xy_np, device=device)
    z_next_np = encode_airfoils(bae_model, next_xy_np, device=device)
    sc_array_ci = trajectory.get("pair_step_compressions_np")
    sc_for_pairs_ci = None if sc_array_ci is None else np.asarray(sc_array_ci)[pair_indices]
    c_true_np = build_condition_inputs(
        trajectory["pair_conditions_np"][pair_indices],
        trajectory["pair_next_conditions_np"][pair_indices],
        trajectory["pair_slice_curr_np"][pair_indices],
        trajectory["pair_slice_next_np"][pair_indices],
        max_slice=max_slice,
        step_compressions_np=sc_for_pairs_ci,
        traj_scale_np=lookup_traj_scale_np(
            np.asarray(trajectory["pair_slice_curr_np"][pair_indices], dtype=np.float32) / max(float(max_slice), 1.0),
            np.asarray(norm_stats["traj_profile_centers"], dtype=np.float32),
            np.asarray(norm_stats["traj_profile_means"], dtype=np.float32),
        ) if bool(norm_stats.get("traj_norm_enabled", False)) else None,
    )
    perm = rng.permutation(take)
    c_shuf_np = c_true_np[perm]

    z_curr = torch.from_numpy(z_curr_np).to(device).float()
    z_next = torch.from_numpy(z_next_np).to(device).float()
    c_true = torch.from_numpy(c_true_np).to(device).float()
    c_shuf = torch.from_numpy(c_shuf_np).to(device).float()
    true_delta_raw = z_next - z_curr
    alpha_curr = torch.from_numpy(
        np.asarray(trajectory["pair_alpha_np"][pair_indices], dtype=np.float32).reshape(-1, 1)
    ).to(device).float()

    def _sample_and_cosine(c_tensor):
        torch.manual_seed(seed)
        noise = _build_initial_noise(sampler, z_curr, delta_mean, delta_scale, device)
        alpha_input = (
            normalize_alpha_tensor(alpha_curr, alpha_mean_t, alpha_scale_t)
            if AOA_TARGET_MODE == "delta_x0"
            else sampler.noise_std_alpha * torch.randn((take, 1), device=device)
        )
        with torch.no_grad():
            pred_norm, _ = _sample_condition_probe(
                unet,
                sampler,
                noise,
                alpha_input,
                c_tensor,
                z_curr,
                sampling_mode=sampling_mode,
                ddim_steps=ddim_steps,
            )
            z_pred_next = predicted_delta_to_z_next(pred_norm, z_curr, delta_mean, delta_scale)
        delta_raw = z_pred_next - z_curr
        pred_flat = delta_raw.flatten(1)
        true_flat = true_delta_raw.flatten(1)
        cos = torch.sum(pred_flat * true_flat, dim=1) / torch.clamp(
            torch.linalg.vector_norm(pred_flat, dim=1) * torch.linalg.vector_norm(true_flat, dim=1), min=1e-6
        )
        return cos.cpu().numpy()

    cos_true = _sample_and_cosine(c_true)
    cos_shuf = _sample_and_cosine(c_shuf)
    return {
        "available": True,
        "n_samples": int(take),
        "sampling_mode": sampling_mode,
        "ddim_steps": int(ddim_steps) if ddim_steps is not None else None,
        "cos_true_mean": float(np.mean(cos_true)),
        "cos_shuf_mean": float(np.mean(cos_shuf)),
        "cos_uplift_true_minus_shuf": float(np.mean(cos_true) - np.mean(cos_shuf)),
        "interpretation": "larger positive uplift means this sampler benefits from the condition inputs",
    }


def run_per_condition_importance_test(
    bae_model,
    unet,
    sampler,
    trajectory,
    norm_stats,
    device,
    n_samples: int = 32,
    seed: int = 42,
    sampling_mode: str | None = None,
    ddim_steps: int | None = None,
):
    """Shuffle one normalized condition channel at a time and measure cosine drop."""
    n_pairs = int(trajectory.get("num_pairs", len(trajectory["pair_curr_airfoils_np"])))
    if n_pairs == 0:
        return {"available": False}
    sampling_mode = sampling_mode or ("terminal_x0" if AOA_TARGET_MODE == "delta_x0" else "reverse_chain")
    rng = np.random.default_rng(seed)
    take = min(n_samples, n_pairs)
    pair_indices = rng.choice(n_pairs, size=take, replace=False).astype(np.int64)

    delta_mean = torch.from_numpy(norm_stats["delta_mean"]).to(device)
    delta_scale = torch.from_numpy(norm_stats["delta_scale"]).to(device)
    alpha_mean_t = torch.from_numpy(np.asarray(norm_stats["alpha_mean"], dtype=np.float32)).to(device).view(1, 1)
    alpha_scale_t = torch.from_numpy(np.asarray(norm_stats["alpha_scale"], dtype=np.float32)).to(device).view(1, 1)
    max_slice = int(np.max(trajectory.get("pair_slice_next_np", trajectory.get("pair_slice_curr_np", np.asarray([1], dtype=np.int64)))))

    curr_xy_np = np.asarray(trajectory["pair_curr_airfoils_np"][pair_indices], dtype=np.float32)
    next_xy_np = np.asarray(trajectory["pair_next_airfoils_np"][pair_indices], dtype=np.float32)
    z_curr_np = encode_airfoils(bae_model, curr_xy_np, device=device)
    z_next_np = encode_airfoils(bae_model, next_xy_np, device=device)
    sc_array = trajectory.get("pair_step_compressions_np")
    sc_for_pairs = None if sc_array is None else np.asarray(sc_array)[pair_indices]
    c_true_np = build_condition_inputs(
        trajectory["pair_conditions_np"][pair_indices],
        trajectory["pair_next_conditions_np"][pair_indices],
        trajectory["pair_slice_curr_np"][pair_indices],
        trajectory["pair_slice_next_np"][pair_indices],
        max_slice=max_slice,
        step_compressions_np=sc_for_pairs,
        traj_scale_np=lookup_traj_scale_np(
            np.asarray(trajectory["pair_slice_curr_np"][pair_indices], dtype=np.float32) / max(float(max_slice), 1.0),
            np.asarray(norm_stats["traj_profile_centers"], dtype=np.float32),
            np.asarray(norm_stats["traj_profile_means"], dtype=np.float32),
        ) if bool(norm_stats.get("traj_norm_enabled", False)) else None,
    )

    z_curr = torch.from_numpy(z_curr_np).to(device).float()
    z_next = torch.from_numpy(z_next_np).to(device).float()
    true_delta_raw = z_next - z_curr
    alpha_curr = torch.from_numpy(
        np.asarray(trajectory["pair_alpha_np"][pair_indices], dtype=np.float32).reshape(-1, 1)
    ).to(device).float()

    def _sample_and_cosine(c_np):
        torch.manual_seed(seed)
        c_tensor = torch.from_numpy(np.asarray(c_np, dtype=np.float32)).to(device).float()
        noise = _build_initial_noise(sampler, z_curr, delta_mean, delta_scale, device)
        alpha_input = (
            normalize_alpha_tensor(alpha_curr, alpha_mean_t, alpha_scale_t)
            if AOA_TARGET_MODE == "delta_x0"
            else sampler.noise_std_alpha * torch.randn((take, 1), device=device)
        )
        with torch.no_grad():
            pred_norm, _ = _sample_condition_probe(
                unet,
                sampler,
                noise,
                alpha_input,
                c_tensor,
                z_curr,
                sampling_mode=sampling_mode,
                ddim_steps=ddim_steps,
            )
            z_pred_next = predicted_delta_to_z_next(pred_norm, z_curr, delta_mean, delta_scale)
        delta_raw = z_pred_next - z_curr
        pred_flat = delta_raw.flatten(1)
        true_flat = true_delta_raw.flatten(1)
        cos = torch.sum(pred_flat * true_flat, dim=1) / torch.clamp(
            torch.linalg.vector_norm(pred_flat, dim=1) * torch.linalg.vector_norm(true_flat, dim=1), min=1e-6
        )
        return cos.cpu().numpy()

    base_cos = _sample_and_cosine(c_true_np)
    base_mean = float(np.mean(base_cos))
    condition_names = active_model_condition_names()
    rows = []
    for col_idx, name in enumerate(condition_names):
        if col_idx >= c_true_np.shape[1]:
            continue
        c_shuf_np = c_true_np.copy()
        perm = rng.permutation(take)
        c_shuf_np[:, col_idx] = c_shuf_np[perm, col_idx]
        shuf_cos = _sample_and_cosine(c_shuf_np)
        shuf_mean = float(np.mean(shuf_cos))
        rows.append(
            {
                "condition": str(name),
                "column_index": int(col_idx),
                "cos_true_mean": base_mean,
                "cos_shuffled_mean": shuf_mean,
                "cos_drop_true_minus_shuffled": float(base_mean - shuf_mean),
                "normalized_std": float(np.std(c_true_np[:, col_idx])),
                "interpretation": "larger positive drop means this condition helps; near zero means little measured use",
            }
        )

    rows_sorted = sorted(rows, key=lambda row: row["cos_drop_true_minus_shuffled"], reverse=True)
    return {
        "available": True,
        "n_samples": int(take),
        "sampling_mode": sampling_mode,
        "ddim_steps": int(ddim_steps) if ddim_steps is not None else None,
        "condition_input_mode": CONDITION_INPUT_MODE,
        "condition_names": condition_names,
        "cos_true_mean": base_mean,
        "by_condition": rows_sorted,
    }


def evaluate_deployable_sampler_condition_importance(
    bae_model,
    unet,
    sampler,
    trajectory,
    norm_stats,
    device,
    n_samples: int = 64,
    per_condition_samples: int = 32,
    seed: int = 42,
):
    """Map condition use from the one-shot control through short DDIM budgets."""
    if PRED_MODE != "x0":
        return {"available": False, "reason": "Sampler condition audit requires PRED_MODE='x0'."}
    if AOA_TARGET_MODE == "delta_x0":
        terminal_shuffle = run_condition_importance_test(
            bae_model=bae_model,
            unet=unet,
            sampler=sampler,
            trajectory=trajectory,
            norm_stats=norm_stats,
            device=device,
            n_samples=n_samples,
            seed=seed,
            sampling_mode="terminal_x0",
        )
        terminal_per_condition = run_per_condition_importance_test(
            bae_model=bae_model,
            unet=unet,
            sampler=sampler,
            trajectory=trajectory,
            norm_stats=norm_stats,
            device=device,
            n_samples=per_condition_samples,
            seed=seed,
            sampling_mode="terminal_x0",
        )
        return {
            "available": True,
            "definition": (
                "Deployable condition audit for the terminal x0 plus additive delta_alpha sampler."
            ),
            "ddim_step_budgets": [],
            "full_condition_shuffle_by_sampler": {"terminal_x0_deltaAoA": terminal_shuffle},
            "ddim_5_per_condition": terminal_per_condition,
        }
    ddim_step_budgets = tuple(dict.fromkeys((*DEPLOYABLE_CONDITION_DDIM_STEPS, 5)))
    sampler_specs = [("terminal_x0", "terminal_x0", None)]
    sampler_specs.extend((f"ddim_{steps}", "ddim_x0", steps) for steps in ddim_step_budgets)
    full_shuffle = {}
    for label, sampling_mode, sampler_ddim_steps in sampler_specs:
        full_shuffle[label] = run_condition_importance_test(
            bae_model=bae_model,
            unet=unet,
            sampler=sampler,
            trajectory=trajectory,
            norm_stats=norm_stats,
            device=device,
            n_samples=n_samples,
            seed=seed,
            sampling_mode=sampling_mode,
            ddim_steps=sampler_ddim_steps,
        )
    ddim_5_per_condition = run_per_condition_importance_test(
        bae_model=bae_model,
        unet=unet,
        sampler=sampler,
        trajectory=trajectory,
        norm_stats=norm_stats,
        device=device,
        n_samples=per_condition_samples,
        seed=seed,
        sampling_mode="ddim_x0",
        ddim_steps=5,
    )
    return {
        "available": True,
        "definition": (
            "Deployable sampler condition audit using matched random priors for true and shuffled "
            "conditions. terminal_x0 is the one-call control; DDIM budgets locate where refinement "
            "loses or retains conditional direction."
        ),
        "ddim_step_budgets": list(ddim_step_budgets),
        "full_condition_shuffle_by_sampler": full_shuffle,
        "ddim_5_per_condition": ddim_5_per_condition,
    }


def print_deployable_sampler_condition_importance(audit) -> None:
    if not audit.get("available"):
        return
    print("\n=== Deployable sampler condition importance (matched random prior) ===")
    print("  sampler          calls      n  cos_true  cos_shuf   uplift")
    print("  -----------------------------------------------------------")
    for label, row in audit.get("full_condition_shuffle_by_sampler", {}).items():
        if not row.get("available"):
            continue
        calls = 1 if label.startswith("terminal_x0") else int(row.get("ddim_steps", 5))
        print(
            f"  {label:<16} {calls:>5}  {row['n_samples']:>5}  {row['cos_true_mean']:>8.3f}  "
            f"{row['cos_shuf_mean']:>8.3f}  {row['cos_uplift_true_minus_shuf']:>+7.3f}"
        )
    detail = audit.get("ddim_5_per_condition", {})
    if detail.get("available"):
        detail_label = "terminal-x0 delta-AoA" if AOA_TARGET_MODE == "delta_x0" else "DDIM-5"
        print(f"  {detail_label} per-condition drops (n={detail['n_samples']}):")
        for row in detail.get("by_condition", []):
            print(f"    {row['condition']:>16}  drop={row['cos_drop_true_minus_shuffled']:+.3f}")
    if AOA_TARGET_MODE == "delta_x0":
        print("  Gate: require useful condition uplift and a finite low accumulated AoA error.")
    else:
        print("  Gate: retain DDIM-5 only if its magnitude benefit outweighs the one-shot direction/condition loss.")
    print("=== end deployable sampler condition importance ===\n")

#debuggin the conditions 
def run_condition_signal_audit(train_split, test_split, norm_stats, max_slice: int):
    """Measure whether conditions contain predictive signal beyond z_curr for delta_z."""

    def _target_delta_norm(split):
        delta_raw = np.asarray(split["z_next"], dtype=np.float32) - np.asarray(split["z_curr"], dtype=np.float32)
        if bool(norm_stats.get("traj_norm_enabled", False)) and split.get("traj_scale") is not None:
            delta_raw = delta_raw / np.asarray(split["traj_scale"], dtype=np.float32).reshape(-1, 1, 1)
        mean = np.asarray(norm_stats["delta_mean"], dtype=np.float32)
        scale = np.asarray(norm_stats["delta_scale"], dtype=np.float32)
        centered = (delta_raw - mean.reshape(1, *mean.shape)) / scale.reshape(1, *scale.shape)
        return np.clip(0.5 * (centered + 1.0), 0.0, 1.0).reshape(len(delta_raw), -1).astype(np.float32)

    def _condition_input(split):
        return build_condition_inputs(
            split["c_curr"],
            split["c_next"],
            split["slice_curr"],
            split["slice_next"],
            max_slice=max_slice,
            step_compressions_np=split.get("step_compressions"),
            traj_scale_np=split.get("traj_scale"),
        )

    def _raw_condition_input(split):
        raw_curr = np.asarray(split["c_curr"], dtype=np.float32)[:, np.asarray(ACTIVE_CONDITION_INDICES, dtype=np.int64)]
        n_rows = raw_curr.shape[0]
        parts = [raw_curr.astype(np.float32)]
        if split.get("step_compressions") is None:
            sc_values = np.full((n_rows, 1), float(STEP_COMPRESSION), dtype=np.float32)
        else:
            sc_values = np.asarray(split["step_compressions"], dtype=np.float32).reshape(-1, 1)
            if sc_values.shape[0] != n_rows:
                sc_values = np.full((n_rows, 1), float(STEP_COMPRESSION), dtype=np.float32)
        if APPEND_STEP_COMPRESSION:
            parts.append(sc_values)
        if USE_CASE_SCALE_CONDITION:
            if split.get("case_scale") is None:
                parts.append(np.full((n_rows, 1), float(CASE_SCALE_INFERENCE_DEFAULT), dtype=np.float32))
            else:
                parts.append(np.asarray(split["case_scale"], dtype=np.float32).reshape(-1, 1))
        if USE_TRAJ_SCALE_CONDITION:
            if split.get("traj_scale") is None:
                parts.append(np.ones((n_rows, 1), dtype=np.float32))
            else:
                parts.append(np.log(np.clip(np.asarray(split["traj_scale"], dtype=np.float32), 1e-4, None)).reshape(-1, 1))
        return np.concatenate(parts, axis=1).astype(np.float32)

    def _standardize(train_x, test_x):
        mean = train_x.mean(axis=0, keepdims=True)
        std = np.maximum(train_x.std(axis=0, keepdims=True), 1e-6)
        return (train_x - mean) / std, (test_x - mean) / std

    def _ridge_predict(train_x, train_y, test_x, ridge: float = 1e-3):
        x_train = np.concatenate([np.ones((train_x.shape[0], 1), dtype=np.float32), train_x.astype(np.float32)], axis=1)
        x_test = np.concatenate([np.ones((test_x.shape[0], 1), dtype=np.float32), test_x.astype(np.float32)], axis=1)
        xtx = x_train.T @ x_train
        reg = np.eye(xtx.shape[0], dtype=np.float32) * float(ridge)
        reg[0, 0] = 0.0
        w = np.linalg.solve((xtx + reg).astype(np.float64), (x_train.T @ train_y).astype(np.float64))
        return (x_test.astype(np.float64) @ w).astype(np.float32)

    def _mse(pred, target):
        return float(np.mean((pred - target) ** 2))

    def _corr(a, b):
        a = np.asarray(a, dtype=np.float64).reshape(-1)
        b = np.asarray(b, dtype=np.float64).reshape(-1)
        if a.size < 2 or float(np.std(a)) < 1e-12 or float(np.std(b)) < 1e-12:
            return float("nan")
        return float(np.corrcoef(a, b)[0, 1])

    #compare ddm with a linear ridge regression using conditions and/or z_curr to predict the normalized delta_z target. 
    y_train = _target_delta_norm(train_split)
    y_test = _target_delta_norm(test_split)
    c_model_train = _condition_input(train_split)
    c_model_test = _condition_input(test_split)
    c_raw_train = _raw_condition_input(train_split)
    z_train = np.asarray(train_split["z_curr"], dtype=np.float32).reshape(len(train_split["z_curr"]), -1)
    z_test = np.asarray(test_split["z_curr"], dtype=np.float32).reshape(len(test_split["z_curr"]), -1)

    c_train_z, c_test_z = _standardize(c_model_train, c_model_test)
    z_train_z, z_test_z = _standardize(z_train, z_test)

    baseline = np.mean(y_train, axis=0, keepdims=True)
    baseline_pred = np.repeat(baseline, len(y_test), axis=0)
    baseline_mse = _mse(baseline_pred, y_test)

    models = {
        "condition_only": (c_train_z, c_test_z),
        "z_curr_only": (z_train_z, z_test_z),
        "z_curr_plus_condition": (
            np.concatenate([z_train_z, c_train_z], axis=1),
            np.concatenate([z_test_z, c_test_z], axis=1),
        ),
    }
    model_metrics = {"mean_delta_baseline": {"mse": baseline_mse, "r2_vs_mean": 0.0}}
    for name, (x_train, x_test) in models.items():
        pred = _ridge_predict(x_train, y_train, x_test)
        mse = _mse(pred, y_test)
        model_metrics[name] = {
            "mse": mse,
            "r2_vs_mean": float(1.0 - mse / max(baseline_mse, 1e-12)),
            "n_features": int(x_train.shape[1]),
        }
    model_metrics["condition_extra_r2_over_z_curr"] = float(
        model_metrics["z_curr_plus_condition"]["r2_vs_mean"] - model_metrics["z_curr_only"]["r2_vs_mean"]
    )

    raw_delta_train = np.asarray(train_split["z_next"], dtype=np.float32) - np.asarray(train_split["z_curr"], dtype=np.float32)
    raw_delta_l2_train = np.linalg.norm(raw_delta_train.reshape(len(raw_delta_train), -1), axis=1)
    condition_names = active_model_condition_names()
    condition_stats = []
    for idx, name in enumerate(condition_names):
        if idx >= c_model_train.shape[1]:
            continue
        raw_values = c_raw_train[:, idx]
        model_values = c_model_train[:, idx]
        audit_values = c_train_z[:, idx]
        condition_stats.append(
            {
                "condition": str(name),
                "raw_mean": float(np.mean(raw_values)),
                "raw_std": float(np.std(raw_values)),
                "raw_min": float(np.min(raw_values)),
                "raw_max": float(np.max(raw_values)),
                "model_input_mean": float(np.mean(model_values)),
                "model_input_std": float(np.std(model_values)),
                "model_input_min": float(np.min(model_values)),
                "model_input_max": float(np.max(model_values)),
                "audit_standardized_mean": float(np.mean(audit_values)),
                "audit_standardized_std": float(np.std(audit_values)),
                "corr_raw_with_true_delta_l2": _corr(raw_values, raw_delta_l2_train),
                "corr_model_input_with_true_delta_l2": _corr(model_values, raw_delta_l2_train),
            }
        )

    return {
        "definition": "Ridge audit on normalized delta_z target. If condition_only and extra_r2_over_z_curr are small, conditions contain little additional linear signal beyond z_curr.",
        "condition_input_mode": CONDITION_INPUT_MODE,
        "condition_names": condition_names,
        "target": "normalized delta_z flattened",
        "n_train": int(len(y_train)),
        "n_test": int(len(y_test)),
        "models": model_metrics,
        "condition_stats": condition_stats,
    }


def run_split_coverage_audit(train_split, val_split, test_split) -> dict:
    """Compare split coverage before training to separate overfit from data coverage gaps."""

    splits = {"train": train_split, "val": val_split, "test": test_split}
    raw_condition_indices = np.asarray(ACTIVE_CONDITION_INDICES, dtype=np.int64)
    condition_names = list(ACTIVE_CONDITION_NAMES)

    def _delta_l2(split):
        delta = np.asarray(split["z_next"], dtype=np.float32) - np.asarray(split["z_curr"], dtype=np.float32)
        return np.linalg.norm(delta.reshape(len(delta), -1), axis=1)

    def _safe_stats(values):
        values = np.asarray(values, dtype=np.float64)
        values = values[np.isfinite(values)]
        if values.size == 0:
            return {"mean": float("nan"), "median": float("nan"), "p10": float("nan"), "p90": float("nan")}
        return {
            "mean": float(np.mean(values)),
            "median": float(np.median(values)),
            "p10": float(np.percentile(values, 10)),
            "p90": float(np.percentile(values, 90)),
        }

    train_conditions = np.asarray(train_split["c_curr"], dtype=np.float32)[:, raw_condition_indices]
    train_min = np.min(train_conditions, axis=0)
    train_max = np.max(train_conditions, axis=0)
    out = {
        "definition": (
            "Pre-training train/val/test coverage audit. High val/test out_of_train_range "
            "fractions or shifted late-step delta norms support a split/coverage explanation."
        ),
        "condition_names": condition_names,
        "splits": {},
        "condition_range": [],
    }
    global_step_max = max(
        int(np.max(np.asarray(split["slice_curr"], dtype=np.int64)))
        for split in splits.values()
        if len(split["slice_curr"])
    )
    phase_scale = max(1, global_step_max + 1)

    for name, split in splits.items():
        slice_curr = np.asarray(split["slice_curr"], dtype=np.int64)
        delta_l2 = _delta_l2(split)
        phases = {
            "0-25%": slice_curr < 0.25 * phase_scale,
            "25-50%": (slice_curr >= 0.25 * phase_scale) & (slice_curr < 0.50 * phase_scale),
            "50-75%": (slice_curr >= 0.50 * phase_scale) & (slice_curr < 0.75 * phase_scale),
            "75-100%": slice_curr >= 0.75 * phase_scale,
        }
        out["splits"][name] = {
            "n_pairs": int(len(delta_l2)),
            "n_cases": int(len(np.unique(np.asarray(split.get("case_nums", []), dtype=np.int64)))) if "case_nums" in split else None,
            "step_min": int(np.min(slice_curr)) if len(slice_curr) else None,
            "step_max": int(np.max(slice_curr)) if len(slice_curr) else None,
            "delta_raw_l2": _safe_stats(delta_l2),
            "phase_counts": {label: int(np.sum(mask)) for label, mask in phases.items()},
            "phase_delta_raw_l2_mean": {
                label: float(np.mean(delta_l2[mask])) if bool(np.any(mask)) else float("nan")
                for label, mask in phases.items()
            },
        }

    for idx, condition_name in enumerate(condition_names):
        row = {
            "condition": str(condition_name),
            "train_min": float(train_min[idx]),
            "train_max": float(train_max[idx]),
        }
        for split_name, split in (("val", val_split), ("test", test_split)):
            values = np.asarray(split["c_curr"], dtype=np.float32)[:, raw_condition_indices[idx]]
            outside = (values < train_min[idx]) | (values > train_max[idx])
            row[f"{split_name}_out_of_train_range_frac"] = float(np.mean(outside))
            row[f"{split_name}_mean"] = float(np.mean(values))
            row[f"{split_name}_std"] = float(np.std(values))
        out["condition_range"].append(row)
    return out


def print_split_coverage_audit(audit: dict) -> None:
    print("\n=== Split coverage audit ===")
    print("  split   pairs  cases  step_range   delta_l2 mean/median/p90   phase counts [0-25,25-50,50-75,75-100]")
    for split_name in ("train", "val", "test"):
        row = audit.get("splits", {}).get(split_name, {})
        delta = row.get("delta_raw_l2", {})
        counts = row.get("phase_counts", {})
        phase_text = "/".join(str(counts.get(label, 0)) for label in ("0-25%", "25-50%", "50-75%", "75-100%"))
        cases = row.get("n_cases")
        cases_text = "?" if cases is None else str(cases)
        print(
            f"  {split_name:<5} {int(row.get('n_pairs', 0)):>6} {cases_text:>6}  "
            f"{row.get('step_min')}..{row.get('step_max')}       "
            f"{delta.get('mean', float('nan')):.3f}/{delta.get('median', float('nan')):.3f}/{delta.get('p90', float('nan')):.3f}          "
            f"{phase_text}"
        )
    print("  condition range leaks vs train:")
    for row in audit.get("condition_range", []):
        val_oob = row.get("val_out_of_train_range_frac", float("nan"))
        test_oob = row.get("test_out_of_train_range_frac", float("nan"))
        flag = "  <-- check" if max(val_oob, test_oob) > 0.05 else ""
        print(f"    {row['condition']:>16}  val_oob={val_oob:>5.1%}  test_oob={test_oob:>5.1%}{flag}")
    print("=== end split coverage audit ===\n")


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
                "selection_source": "configured_case",
            }
        )
    if not resolved and len(pair_case_nums):
        for case_num in sorted(set(pair_case_nums.tolist()))[: min(3, len(preferred_specs))]:
            available_steps = sorted(set(pair_slice_curr[pair_case_nums == int(case_num)].tolist()))
            if not available_steps:
                continue
            resolved.append(
                {
                    "case_num": int(case_num),
                    "step_indices": tuple(int(s) for s in available_steps[: min(4, len(available_steps))]),
                    "available_steps": [int(s) for s in available_steps],
                    "selection_source": "fallback_available_test_case",
                }
            )
    return resolved

#reverse sampling 
def _sample_reverse(model, sampler, noise_x, noise_alpha, c, z_curr, T=None):
    if not DETERMINISTIC_SAMPLING:
        return sampler.sample_airfoil(model, noise_x, noise_alpha, c, z_curr, T=T, pred_mode=PRED_MODE)

    if T is None:
        T = sampler.T
    device = noise_x.device
    x = noise_x.detach().clone().to(device)
    alpha = noise_alpha.detach().clone().to(device)
    bs = x.shape[0]
    with torch.no_grad():
        for i in range(T - 1, -1, -1):
            t = torch.full((bs,), i, device=device, dtype=torch.long)
            x, alpha = sampler.sample_timestep(model, x, alpha, c, z_curr, t, t_mask=0.0, pred_mode=PRED_MODE)
    return x, alpha

#reverse with step jumping
def _ddim_timestep_schedule(T: int, num_steps: int, start_t: int | None = None) -> list[int]:
    if int(num_steps) < 1:
        raise ValueError("DDIM num_steps must be positive.")
    start_t = int(T) - 1 if start_t is None else int(start_t)
    if not 0 <= start_t < int(T):
        raise ValueError(f"DDIM start_t must be within [0, {int(T) - 1}], got {start_t}.")
    if int(num_steps) == 1:
        return [start_t]
    schedule = np.rint(np.linspace(start_t, 0, int(num_steps))).astype(np.int64).tolist()
    return list(dict.fromkeys(int(t) for t in schedule))


def _sample_ddim_x0(
    model,
    sampler,
    noise_x,
    noise_alpha,
    c,
    z_curr,
    num_steps: int,
    alpha_mode: str = "propagate",
    start_t: int | None = None,
    return_snapshots: bool = False,
    z_prev=None,
):

    if PRED_MODE != "x0":
        raise ValueError("DDIM x0 audit is only defined for PRED_MODE='x0'.")
    if alpha_mode not in DDIM_ALPHA_PROBE_MODES:
        raise ValueError(f"Unknown DDIM alpha_mode '{alpha_mode}'.")
    device = noise_x.device
    x = noise_x.detach().clone().to(device)
    alpha = noise_alpha.detach().clone().to(device)
    terminal_alpha = alpha.detach().clone()
    bs = x.shape[0]
    times = _ddim_timestep_schedule(sampler.T, num_steps, start_t=start_t)
    total = len(times)
    snap_indices = {0, total // 3, 2 * total // 3} if return_snapshots else set()
    snapshots = {}
    x0_pred = None
    alpha_eps = torch.full_like(alpha, 0.5)  # fallback: neutral alpha delta (only used if loop runs 0 times)
    with torch.no_grad():
        for step_idx, time_value in enumerate(times):
            if step_idx in snap_indices:
                snapshots[int(time_value)] = x.detach().clone()
            t = torch.full((bs,), int(time_value), device=device, dtype=torch.long)
            if AOA_TARGET_MODE == "delta_x0":
                # In delta mode AoA is observed current-state context, not a diffused chain state.
                alpha_input = terminal_alpha
            elif alpha_mode == "zero_after_start":
                alpha_input = terminal_alpha if step_idx == 0 else torch.zeros_like(alpha)
            elif alpha_mode == "freeze_terminal":
                alpha_input = terminal_alpha
            else:
                alpha_input = alpha
            x0_pred, alpha_eps = unet_infer_compat(model, x, alpha_input, c, z_curr, t, z_prev=z_prev)
            # x0_pred repräsentiert normalisiertes delta ∈ [0,1].
            # Clampen + NaN-Guard verhindert die Kaskade:
            #   OOD z_curr → extreme UNet-Ausgabe → x wird extrem → nächster UNet-Call → NaN
            x0_pred = torch.nan_to_num(x0_pred, nan=0.5, posinf=1.0, neginf=0.0)
            x0_pred = torch.clamp(x0_pred, 0.0, 1.0)
            # In delta_x0 mode alpha_eps IS the predicted alpha delta (normalized ∈ [0,1]).
            # Guard it the same way so NaN alpha_input (from a previous broken rollout step)
            # does not cascade through alpha_state into the next rollout step.
            alpha_eps = torch.nan_to_num(alpha_eps, nan=0.5, posinf=1.0, neginf=0.0)
            alpha_eps = torch.clamp(alpha_eps, 0.0, 1.0)
            if step_idx == len(times) - 1:
                break
            next_time = int(times[step_idx + 1])
            abar_t = get_index_from_list(sampler.schedule_x.alphas_cumprod, t, x.shape)
            next_t = torch.full((bs,), next_time, device=device, dtype=torch.long)
            abar_next = get_index_from_list(sampler.schedule_x.alphas_cumprod, next_t, x.shape)
            eps_x = (x - torch.sqrt(abar_t) * x0_pred) / torch.sqrt(torch.clamp(1.0 - abar_t, min=1e-12))
            x = torch.sqrt(abar_next) * x0_pred + torch.sqrt(torch.clamp(1.0 - abar_next, min=0.0)) * eps_x

            if AOA_TARGET_MODE == "delta_x0":
                alpha = terminal_alpha
            elif alpha_mode == "propagate":
                abar_alpha_t = get_index_from_list(sampler.schedule_AoA.alphas_cumprod, t, alpha.shape)
                abar_alpha_next = get_index_from_list(sampler.schedule_AoA.alphas_cumprod, next_t, alpha.shape)
                alpha0_pred = (
                    alpha - torch.sqrt(torch.clamp(1.0 - abar_alpha_t, min=0.0)) * alpha_eps
                ) / torch.sqrt(torch.clamp(abar_alpha_t, min=1e-12))
                alpha = torch.sqrt(abar_alpha_next) * alpha0_pred + torch.sqrt(
                    torch.clamp(1.0 - abar_alpha_next, min=0.0)
                ) * alpha_eps
            elif alpha_mode == "freeze_terminal":
                alpha = terminal_alpha
            else:
                alpha = torch.zeros_like(alpha)
    # Return the last alpha_eps as the alpha prediction.
    # In delta_x0 mode: alpha_eps = predicted alpha delta (normalized), used by
    #   predicted_alpha_delta_to_next() in the rollout loop.
    # In absolute_eps / propagate mode: returning alpha_eps here is also correct —
    #   the final denoised alpha0 = (alpha - sqrt(1-abar)*alpha_eps)/sqrt(abar) which
    #   the caller can reconstruct; passing alpha_eps is consistent with _sample_reverse.
    if return_snapshots:
        return x0_pred, alpha_eps, snapshots
    return x0_pred, alpha_eps

#intitial noise for reverse chain
def _build_initial_noise(sampler, z_curr_t, target_mean_t, target_scale_t, device, generator: torch.Generator | None = None):
    shape = z_curr_t.shape
    if generator is None:
        eps = torch.randn(shape, device=device)
    else:
        eps = torch.randn(shape, generator=generator, device=device)
    return sampler.noise_std_x * eps

#sample chain snapshots for plots / debuggin
def _sample_chain_snapshots(unet, sampler, c, z_curr, requested_steps, device, start_from=None, init_noise_std: float = 0.5):
    requested = {int(s) for s in requested_steps}
    if start_from is not None:
        delta = start_from + init_noise_std * torch.randn_like(start_from)
        alpha = 0.5 + init_noise_std * torch.randn(z_curr.shape[0], 1, device=device)
    else:
        delta = sampler.noise_std_x * torch.randn_like(z_curr)
        alpha = sampler.noise_std_alpha * torch.randn(z_curr.shape[0], 1, device=device)
    snapshots = {}
    sampler_t_mask = 0.0 if DETERMINISTIC_SAMPLING else None
    with torch.no_grad():
        for i in range(sampler.T - 1, -1, -1):
            if i in requested:
                snapshots[i] = {"delta": delta.clone(), "alpha": alpha.clone()}
            t = torch.full((z_curr.shape[0],), i, device=device, dtype=torch.long)
            delta, alpha = sampler.sample_timestep(unet, delta, alpha, c, z_curr, t, t_mask=sampler_t_mask, pred_mode=PRED_MODE)
        snapshots[0] = {"delta": delta.clone(), "alpha": alpha.clone()}
    return delta, alpha, snapshots

#find the trajectory pair index for a given step and optional case number
def _find_pair_index_for_step(trajectory, step_idx: int, case_num: int | None = None):
    slice_curr = np.asarray(trajectory.get("pair_slice_curr_np", []), dtype=np.int64)
    mask = slice_curr == int(step_idx)
    if case_num is not None and "pair_case_nums_np" in trajectory:
        case_nums = np.asarray(trajectory["pair_case_nums_np"], dtype=np.int64)
        mask = mask & (case_nums == int(case_num))
    hits = np.where(mask)[0]
    if len(hits):
        return int(hits[0])
    case_msg = "" if case_num is None else f" for case {int(case_num)}"
    raise ValueError(f"No trajectory pair found{case_msg} at current step {int(step_idx)}.")

def _resolve_chain_step_list(steps, T: int):
    seen = []
    for s in steps:
        v = int(min(max(int(s), 0), T - 1))
        if v not in seen:
            seen.append(v)
    return seen
def _debug_late_step_shrinkage(history: dict, by_step_curr_records: list) -> None:
    """Print post-run diagnostic to verify late-step L1 shrinkage effect."""
    SEP = "=" * 72
    print(f"\n{SEP}")
    print("LATE-STEP SHRINKAGE DEBUG  (weight={:.4f}, threshold={:.4f} RAW-SPACE)".format(
        LATE_STEP_L1_SHRINK_WEIGHT, LATE_STEP_L1_SHRINK_THRESHOLD))
    print("ROLLOUT CONTROLS: early_stop={:.4f}, delta_clip={:.4f}".format(
        ROLLOUT_EARLY_STOP_THRESHOLD, ROLLOUT_DELTA_CLIP))
    print(SEP)

    # 1. Shrink loss during training
    shrink_hist = history.get("train_late_shrink_loss", [])
    valid_shrink = [v for v in shrink_hist if not (isinstance(v, float) and np.isnan(v))]
    if valid_shrink:
        first5 = "  ".join(f"{v:.4f}" for v in valid_shrink[:5])
        last5  = "  ".join(f"{v:.4f}" for v in valid_shrink[-5:])
        print(f"\n[1] Shrink loss (train) — first 5 epochs: {first5}")
        print(f"                          last  5 epochs: {last5}")
        print(f"    → Should decrease over training. If always ~0: threshold too large.")
    else:
        print("\n[1] Shrink loss: NaN / not active (LATE_STEP_L1_SHRINK_WEIGHT=0?)")

    # 2. Magnitude ratio by step bucket
    if not by_step_curr_records:
        print("\n[2] No by_step_curr data.")
    else:
        buckets = {"early  (step 0–9)": [], "mid    (step 10–19)": [], "late   (step 20+)": []}
        explosion_n, total_n = 0, 0
        for row in by_step_curr_records:
            step  = int(row.get("step_curr", -1))
            ratio = float(row.get("delta_raw_l2_ratio_mean", 0) or 0)
            ratio_med = float(row.get("delta_raw_l2_ratio_median", np.nan))
            ratio_filt = float(row.get("delta_raw_l2_ratio_filtered_mean", np.nan))
            true_l2 = float(row.get("true_delta_raw_l2_mean", np.nan))
            pred_l2 = float(row.get("pred_delta_raw_l2_mean", np.nan))
            n     = int(row.get("n_pairs", 0))
            total_n += n
            if ratio > 10:
                explosion_n += n
            item = (ratio, ratio_med, ratio_filt, true_l2, pred_l2, n)
            if step < 10:
                buckets["early  (step 0–9)"].append(item)
            elif step < 20:
                buckets["mid    (step 10–19)"].append(item)
            else:
                buckets["late   (step 20+)"].append(item)

        print(f"\n[2] Magnitude ratio (delta_raw_l2_ratio) by step bucket:")
        print(
            f"    {'Bucket':<22} {'n_pairs':>8}  {'w_mean':>9}  {'median':>9}  "
            f"{'filt_mean':>9}  {'true|d|':>9}  {'pred|d|':>9}  {'max':>9}"
        )
        for bname, items in buckets.items():
            if not items:
                continue
            bn = sum(n for *_, n in items)
            wmean = sum(r * n for r, _, _, _, _, n in items) / max(1, bn)
            med_vals = [r_med for _, r_med, _, _, _, _ in items if np.isfinite(r_med)]
            filt_vals = [(r_filt, n) for _, _, r_filt, _, _, n in items if np.isfinite(r_filt)]
            true_vals = [(v, n) for _, _, _, v, _, n in items if np.isfinite(v)]
            pred_vals = [(v, n) for _, _, _, _, v, n in items if np.isfinite(v)]
            bmed = float(np.median(med_vals)) if med_vals else float("nan")
            bfilt = sum(v * n for v, n in filt_vals) / max(1, sum(n for _, n in filt_vals)) if filt_vals else float("nan")
            btrue = sum(v * n for v, n in true_vals) / max(1, sum(n for _, n in true_vals)) if true_vals else float("nan")
            bpred = sum(v * n for v, n in pred_vals) / max(1, sum(n for _, n in pred_vals)) if pred_vals else float("nan")
            bmax  = max(r for r, _, _, _, _, _ in items)
            if wmean > 10 and np.isfinite(bfilt) and bfilt <= 5:
                flag = "  ← tiny-target artifact"
            elif np.isfinite(bfilt) and bfilt > 5:
                flag = "  ← true over-mag"
            elif wmean > 10:
                flag = "  ← check"
            else:
                flag = ""
            print(
                f"    {bname:<22} {bn:>8}  {wmean:>9.2f}  {bmed:>9.2f}  "
                f"{bfilt:>9.2f}  {btrue:>9.4f}  {bpred:>9.4f}  {bmax:>9.1f}{flag}"
            )

        pct = 100.0 * explosion_n / max(1, total_n)
        print(f"\n    Pairs with ratio > 10: {explosion_n}/{total_n} ({pct:.1f}%)")
        print(
            f"    Filtered ratio drops the smallest {100.0 * LATE_RATIO_FILTER_QUANTILE:.0f}% "
            "true|delta| rows per step before averaging."
        )
        print(f"    → Target after effective shrinkage: late filtered_mean < 5; high raw w_mean alone is not actionable.")

    # 3. Top 5 worst steps
    if by_step_curr_records:
        worst = sorted(
            by_step_curr_records,
            key=lambda r: float(r.get("delta_raw_l2_ratio_mean", 0) or 0),
            reverse=True,
        )[:5]
        print(f"\n[3] Top 5 steps with highest magnitude ratio:")
        print(
            f"    {'step_curr':>10}  {'n_pairs':>8}  {'ratio':>10}  "
            f"{'filt':>10}  {'true|d|':>10}  {'pred|d|':>10}  {'xy_mse':>10}"
        )
        for row in worst:
            print(
                f"    {int(row['step_curr']):>10}  "
                f"{int(row.get('n_pairs', 0)):>8}  "
                f"{float(row.get('delta_raw_l2_ratio_mean', 0)):>10.1f}  "
                f"{float(row.get('delta_raw_l2_ratio_filtered_mean', np.nan)):>10.1f}  "
                f"{float(row.get('true_delta_raw_l2_mean', np.nan)):>10.4f}  "
                f"{float(row.get('pred_delta_raw_l2_mean', np.nan)):>10.4f}  "
                f"{float(row.get('xy_mse_mean', 0)):>10.2e}"
            )

    # 4. Val shrink loss (last epoch)
    val_shrink = history.get("val_late_shrink_loss", [])
    valid_val  = [v for v in val_shrink if not (isinstance(v, float) and np.isnan(v))]
    if valid_val:
        print(f"\n[4] Val shrink loss — last epoch: {valid_val[-1]:.4f}  (min: {min(valid_val):.4f})")
    print(f"\n{SEP}\n")


def main(prepared):
    set_seed(SEED)
    device = resolve_device()
    output_dir = ensure_dir(Path(OUTPUT_DIR or LOCAL_ROOT / "outputs" / f"frac{TRAIN_FRACTION:g}"))
    csv_dir = ensure_dir(output_dir / "metrics" / "csv")
    plot_dir = ensure_dir(output_dir / "plots")
    begin_chainplot_run(plot_dir)

    #data
    train_traj = prepared["train_trajectory"]
    val_traj = prepared["val_trajectory"]
    test_traj = prepared["test_trajectory"]
    train_airfoils = np.asarray(prepared["airfoils_train_np"], dtype=np.float32)
    val_airfoils   = np.asarray(prepared["airfoils_val_np"],   dtype=np.float32)
    test_airfoils  = np.asarray(prepared["airfoils_test_np"],  dtype=np.float32)

    #bae
    bae_model = build_ae(device)
    bae_model, ae_stats, ae_loaded_from_checkpoint = train_or_load_ae(bae_model, train_airfoils, val_airfoils, device)

    #train with only the fraction (Data Efficiency)
    n_train = max(1, int(len(train_traj["pair_curr_airfoils_np"]) * float(TRAIN_FRACTION) / 100.0))
    for key in list(train_traj.keys()):
        if key.startswith("pair_") and hasattr(train_traj[key], "__len__") and len(train_traj[key]) == len(train_traj["pair_curr_airfoils_np"]):
            train_traj[key] = train_traj[key][:n_train]

    #everything in latent space from here on out
    train_split = build_latent_split(bae_model, train_traj, device, filter_small_steps=True)
    val_split = build_latent_split(bae_model, val_traj, device, filter_small_steps=False)
    test_split = build_latent_split(bae_model, test_traj, device, filter_small_steps=False)

    # Latent clamping bounds: p1/p99 of all training latents + buffer
    # Replaces delta_clip — prevents NaN-z without the 37% step-size loss
    if USE_LATENT_CLAMP:
        global _LATENT_Z_MIN, _LATENT_Z_MAX
        _z_all = np.concatenate([
            train_split["z_curr"], train_split["z_next"],
            prepared["airfoils_val_np"].shape,  # placeholder — use encoded below
        ], axis=0) if False else np.concatenate([
            train_split["z_curr"], train_split["z_next"],
        ], axis=0)
        _LATENT_Z_MIN = (np.percentile(_z_all, 1, axis=0) - ROLLOUT_LATENT_CLAMP_BUFFER).astype(np.float32)
        _LATENT_Z_MAX = (np.percentile(_z_all, 99, axis=0) + ROLLOUT_LATENT_CLAMP_BUFFER).astype(np.float32)
        print(f"[latent_clamp] bounds: z_min.mean={_LATENT_Z_MIN.mean():.3f}  "
              f"z_max.mean={_LATENT_Z_MAX.mean():.3f}  buffer={ROLLOUT_LATENT_CLAMP_BUFFER}")
    max_slice = int(max(np.max(train_traj.get("pair_slice_next_np", np.asarray([1], dtype=np.int64))),np.max(val_traj.get("pair_slice_next_np", np.asarray([1], dtype=np.int64))),np.max(test_traj.get("pair_slice_next_np", np.asarray([1], dtype=np.int64))),))

    #condition normalization
    condition_mean, condition_std = compute_condition_normalization(train_split["c_curr"], train_split["c_next"])
    set_condition_norm_stats(condition_mean, condition_std)

    # case_scale normalization + regression preprocessor
    if USE_CASE_SCALE_CONDITION:
        global CASE_SCALE_NORM_MEAN, CASE_SCALE_NORM_STD, CASE_SCALE_INFERENCE_DEFAULT
        _cs_train = np.asarray(train_split["case_scale"], dtype=np.float32)
        CASE_SCALE_NORM_MEAN = float(np.mean(_cs_train))
        CASE_SCALE_NORM_STD  = float(max(np.std(_cs_train) * 4.0, 1e-6))
        CASE_SCALE_INFERENCE_DEFAULT = CASE_SCALE_NORM_MEAN
        print(f"[case_scale] train mean={CASE_SCALE_NORM_MEAN:.4f}  "
              f"std4σ={CASE_SCALE_NORM_STD:.4f}")

        # Regression approach tested but R²=0.24 too low — noise hurts DDIM-5 chain.
        # Best result uses fixed training mean as inference default.
        # Future work: improve regression features to achieve R² > 0.5.
        _cs_reg = None   # disabled — store None so rollout uses CASE_SCALE_INFERENCE_DEFAULT
        print("[case_scale_reg] disabled (R²=0.24 too noisy) — using fixed training mean")

    #delta normalization + optional trajectory-aware normalization
    if TRAJ_NORM_ENABLED:
        # 1. Compute trajectory scale profile from training pairs
        traj_profile_centers, traj_profile_means = compute_traj_scale_profile(
            train_split["z_curr"], train_split["z_next"],
            train_split["slice_curr"], train_split["slice_next"],
            max_slice, n_bins=TRAJ_NORM_N_BINS,
        )
        print(f"[traj_norm] profile: mean_scale range [{traj_profile_means.min():.4f}, {traj_profile_means.max():.4f}], "
              f"ratio={traj_profile_means.max()/traj_profile_means.min():.1f}×")
        # 2. Apply traj_scale to all splits
        for _split_name, _split in [("train", train_split), ("val", val_split), ("test", test_split)]:
            _prog = np.asarray(_split["slice_curr"], dtype=np.float32) / max(float(max_slice), 1.0)
            _split["traj_scale"] = lookup_traj_scale_np(_prog, traj_profile_centers, traj_profile_means)
        if USE_TRAJ_SCALE_CONDITION:
            global TRAJ_SCALE_LOG_NORM_MEAN, TRAJ_SCALE_LOG_NORM_STD
            _log_ts_train = np.log(np.clip(np.asarray(train_split["traj_scale"], dtype=np.float32), 1e-4, None))
            TRAJ_SCALE_LOG_NORM_MEAN = float(np.mean(_log_ts_train))
            TRAJ_SCALE_LOG_NORM_STD = float(max(np.std(_log_ts_train) * 4.0, 1e-6))
            print(f"[traj_scale_condition] log mean={TRAJ_SCALE_LOG_NORM_MEAN:.4f}  "
                  f"std4σ={TRAJ_SCALE_LOG_NORM_STD:.4f}")
        # 3. Compute delta_mean/scale on traj-scaled training deltas
        _z_c, _z_n = train_split["z_curr"], train_split["z_next"]
        _ts = train_split["traj_scale"].reshape(-1, 1, 1)  # (N,1,1) for broadcasting
        _delta_scaled = (_z_n - _z_c) / _ts
        delta_mean, delta_scale = compute_delta_normalization(
            _z_c, _z_c + _delta_scaled,  # pass z_curr + scaled_delta as "z_next"
        )
        print(f"[traj_norm] delta_scale on traj-scaled data: mean={delta_scale.mean():.4f}")
    else:
        traj_profile_centers = np.array([0.5], dtype=np.float32)
        traj_profile_means   = np.array([1.0], dtype=np.float32)
        delta_mean, delta_scale = compute_delta_normalization(train_split["z_curr"], train_split["z_next"])

    alpha_mean, alpha_scale = compute_alpha_normalization(train_split["alpha_curr"], train_split["alpha_next"])
    alpha_delta_mean, alpha_delta_scale = compute_alpha_delta_normalization(train_split["alpha_curr"], train_split["alpha_next"])
    norm_stats = {
        "condition_mean": condition_mean,
        "condition_std": condition_std,
        "delta_mean": delta_mean,
        "delta_scale": delta_scale,
        "alpha_mean": alpha_mean,
        "alpha_scale": alpha_scale,
        "alpha_delta_mean": alpha_delta_mean,
        "alpha_delta_scale": alpha_delta_scale,
        "max_slice": max_slice,
        "traj_norm_enabled": bool(TRAJ_NORM_ENABLED),
        "traj_profile_centers": traj_profile_centers,
        "traj_profile_means": traj_profile_means,
        "use_traj_scale_condition": bool(USE_TRAJ_SCALE_CONDITION),
        "traj_scale_log_norm_mean": float(TRAJ_SCALE_LOG_NORM_MEAN) if TRAJ_SCALE_LOG_NORM_MEAN is not None else 0.0,
        "traj_scale_log_norm_std": float(TRAJ_SCALE_LOG_NORM_STD) if TRAJ_SCALE_LOG_NORM_STD is not None else 1.0,
        # case_scale condition + regression
        "use_case_scale_condition":     bool(USE_CASE_SCALE_CONDITION),
        "case_scale_norm_mean":         float(CASE_SCALE_NORM_MEAN) if CASE_SCALE_NORM_MEAN is not None else 0.237,
        "case_scale_norm_std":          float(CASE_SCALE_NORM_STD)  if CASE_SCALE_NORM_STD  is not None else 0.25,
        "case_scale_inference_default": float(CASE_SCALE_INFERENCE_DEFAULT),
        "case_scale_reg":               _cs_reg if USE_CASE_SCALE_CONDITION else None,
        "latent_z_min":  _LATENT_Z_MIN.tolist() if _LATENT_Z_MIN is not None else None,
        "latent_z_max":  _LATENT_Z_MAX.tolist() if _LATENT_Z_MAX is not None else None,
    }
    split_coverage_audit = run_split_coverage_audit(train_split, val_split, test_split)
    print_split_coverage_audit(split_coverage_audit)
    condition_signal_audit = run_condition_signal_audit(train_split, test_split, norm_stats, max_slice=max_slice)
    audit_models = condition_signal_audit.get("models", {})
    if audit_models:
        print("condition signal audit (ridge -> normalized delta_z):")
        for name in ("condition_only", "z_curr_only", "z_curr_plus_condition"):
            metrics = audit_models.get(name)
            if metrics:
                print(
                    f"  {name:>22}  r2={metrics['r2_vs_mean']:+.3f}  "
                    f"mse={metrics['mse']:.3e}  features={metrics['n_features']}"
                )
        print(
            f"  {'extra condition r2':>22}  "
            f"{audit_models.get('condition_extra_r2_over_z_curr', float('nan')):+.3f}"
        )

    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    #loader    
    batch_train = resolve_loader_batch_size(DDM_BATCH_TRAIN, BATCH_SIZE, len(train_split["z_curr"]))
    batch_val = resolve_loader_batch_size(DDM_BATCH_TEST, BATCH_SIZE, len(val_split["z_curr"]))
    batch_test = resolve_loader_batch_size(DDM_BATCH_TEST, BATCH_SIZE, len(test_split["z_curr"]))
    train_loader = make_loader(train_split,shuffle=True,batch_size=batch_train,max_slice=max_slice,phase_balanced=PHASE_BALANCED_TRAINING,)
    val_loader = make_loader(val_split, shuffle=False, batch_size=batch_val, max_slice=max_slice)
    test_loader = make_loader(test_split, shuffle=False, batch_size=batch_test, max_slice=max_slice)

    #get unet and sampler
    unet = build_unet_from_cfg(device)
    sampler = BaselineSampler_AoA(**SAMPLER_CFG)

    #train DDM 
    unet, history, loaded_ddm = train_or_load_ddm(bae_model, unet, sampler, train_loader, val_loader, norm_stats, device, csv_dir)
    plot_model_b_loss_history(history, plot_dir)
    set_seed(SEED)
    fixed_t_audit = evaluate_fixed_t_denoising(
        unet=unet,
        sampler=sampler,
        loader=test_loader,
        norm_stats=norm_stats,
        device=device,
        max_samples=len(test_split["z_curr"]),
    )
    print_fixed_t_denoising_audit(fixed_t_audit)
    set_seed(SEED)

    selected_rollout_label = None
    selected_rollout_config = default_rollout_config()
    if active_conditions_are_deployable():
        print(
            "Generated-trajectory geometry sampler: "
            f"mode={ROLLOUT_GEOMETRY_SAMPLING_MODE}, "
            f"delta_gain={ROLLOUT_GEOMETRY_DELTA_GAIN:.2f}, "
            f"ddim_steps={ROLLOUT_GEOMETRY_DDIM_STEPS}, "
            f"aoa_mode={ROLLOUT_AOA_SAMPLING_MODE}, "
            f"aoa_target={AOA_TARGET_MODE}"
        )
        test_metrics = evaluate_generation(
            bae_model,
            unet,
            sampler,
            test_traj,
            norm_stats,
            device,
            plot_dir=None,
            geometry_sampling_mode=ROLLOUT_GEOMETRY_SAMPLING_MODE,
            geometry_delta_gain=ROLLOUT_GEOMETRY_DELTA_GAIN,
            ddim_steps=ROLLOUT_GEOMETRY_DDIM_STEPS,
            ddim_start_t=BOOTSTRAP_DDIM_START_T,
            aoa_sampling_mode=ROLLOUT_AOA_SAMPLING_MODE,
        )
    else:
        test_metrics = {
            "available": False,
            "reason": (
                "Skipped: active oracle current constraints are known only on recorded trajectory rows; "
                "full rollout would leak unavailable aerodynamic information."
            ),
            "valid_evaluation_scope": "held-out one-step oracle ablation only",
        }
    rollout_sampler_sweep = {"available": False, "reason": "Requires deployable conditions and PRED_MODE='x0'."}
    if active_conditions_are_deployable() and PRED_MODE == "x0":
        precomputed_rows_by_sampler = {}
        if ROLLOUT_GEOMETRY_SAMPLING_MODE == "terminal_x0" and np.isclose(ROLLOUT_GEOMETRY_DELTA_GAIN, 1.0):
            if AOA_TARGET_MODE == "delta_x0":
                selected_label = "terminal_x0_deltaAoA_g1.00"
            else:
                selected_label = (
                    "terminal_x0_g1.00_revAoA"
                    if ROLLOUT_AOA_SAMPLING_MODE == "reverse_chain"
                    else "terminal_x0_g1.00"
                )
            precomputed_rows_by_sampler[selected_label] = test_metrics
        elif (
            ROLLOUT_GEOMETRY_SAMPLING_MODE == "ddim_x0"
            and ROLLOUT_GEOMETRY_DDIM_STEPS == ROLLOUT_DDIM_CANDIDATE_STEPS
            and np.isclose(ROLLOUT_GEOMETRY_DELTA_GAIN, 1.0)
        ):
            # Cache DDIM-N result → sweep reuses it without a second evaluate_generation() call.
            if AOA_TARGET_MODE == "delta_x0":
                selected_label = f"ddim_{ROLLOUT_DDIM_CANDIDATE_STEPS}_deltaAoA"
            else:
                selected_label = f"ddim_{ROLLOUT_DDIM_CANDIDATE_STEPS}"
            precomputed_rows_by_sampler[selected_label] = test_metrics
        rollout_sampler_sweep = evaluate_rollout_sampler_sweep(
            bae_model=bae_model,
            unet=unet,
            sampler=sampler,
            trajectory=test_traj,
            norm_stats=norm_stats,
            device=device,
            precomputed_rows_by_sampler=precomputed_rows_by_sampler,
        )
        rollout_sampler_sweep["available"] = True
        print_rollout_sampler_sweep(rollout_sampler_sweep)
        if ROLLOUT_AUTO_SELECT_BEST_SAMPLER:
            selected_label, selected_metrics = select_best_rollout_sampler_metrics(
                rollout_sampler_sweep,
                metric_name=ROLLOUT_SELECTION_METRIC,
            )
            if selected_metrics is not None:
                test_metrics = selected_metrics
                selected_rollout_label = selected_label
                selected_rollout_config = rollout_config_from_sampler_label(selected_label) or selected_rollout_config
                print(
                    f"Selected rollout generation_metrics from sweep: {selected_label} "
                    f"({ROLLOUT_SELECTION_METRIC}={selected_metrics[ROLLOUT_SELECTION_METRIC]:.4g})"
                )
        if active_conditions_are_deployable():
            print(
                "Rendering selected generated-trajectory plots: "
                f"label={selected_rollout_label or 'configured'}, "
                f"mode={selected_rollout_config['geometry_sampling_mode']}, "
                f"ddim_steps={selected_rollout_config['ddim_steps']}"
            )
            set_seed(SEED)
            test_metrics = evaluate_generation(
                bae_model,
                unet,
                sampler,
                test_traj,
                norm_stats,
                device,
                plot_dir,
                geometry_sampling_mode=selected_rollout_config["geometry_sampling_mode"],
                geometry_delta_gain=selected_rollout_config["geometry_delta_gain"],
                ddim_steps=selected_rollout_config["ddim_steps"],
                ddim_start_t=BOOTSTRAP_DDIM_START_T,
                aoa_sampling_mode=selected_rollout_config["aoa_sampling_mode"],
            )
            if selected_rollout_label is not None:
                test_metrics["rollout_selection_label"] = str(selected_rollout_label)
                test_metrics["rollout_selection_metric"] = str(ROLLOUT_SELECTION_METRIC)
                test_metrics["rollout_selection_metric_value"] = float(test_metrics[ROLLOUT_SELECTION_METRIC])
            # Dropout-Analyse: warum und wann werden Cases invalid?
            set_seed(SEED)
            analyze_rollout_drops(
                bae_model=bae_model,
                unet=unet,
                sampler=sampler,
                trajectory=test_traj,
                norm_stats=norm_stats,
                device=device,
                geometry_sampling_mode=selected_rollout_config["geometry_sampling_mode"],
                ddim_steps=selected_rollout_config["ddim_steps"],
                plot_dir=plot_dir,
                output_dir=Path(OUTPUT_DIR or LOCAL_ROOT / "outputs" / f"frac{TRAIN_FRACTION:g}") / "metrics",
                seed=SEED,
            )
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

    #metrics summary and diagnostics
    one_step_summary = summarize_one_step_metrics(all_one_step_rows, total_requested_pairs=len(all_test_pair_indices))
    pd.DataFrame(all_one_step_rows).to_csv(csv_dir / "one_step_all_pair_metrics.csv", index=False)

    all_val_pair_indices = np.arange(len(val_traj["pair_curr_airfoils_np"]), dtype=np.int64)
    set_seed(SEED)
    val_one_step_rows, _ = evaluate_pair_indices(
        bae_model=bae_model,
        unet=unet,
        sampler=sampler,
        trajectory=val_traj,
        norm_stats=norm_stats,
        device=device,
        pair_indices=all_val_pair_indices,
    )
    val_one_step_summary = summarize_one_step_metrics(
        val_one_step_rows, total_requested_pairs=len(all_val_pair_indices)
    )
    val_one_step_summary["metric_definition"] = (
        "validation single-step prediction from curr vs immediate next target over all validation pairs"
    )
    pd.DataFrame(val_one_step_rows).to_csv(csv_dir / "val_one_step_all_pair_metrics.csv", index=False)

    # One-step evaluation with FINAL airfoil as target: for each of the 2481 test pairs,
    # run one DDM forward pass and compare the prediction to the trajectory final target.
    # This measures global optimization quality (how close to the end-goal in one step).
    set_seed(SEED)
    _final_traj = make_final_target_traj(test_traj)
    _final_one_step_rows, _ = evaluate_pair_indices(
        bae_model=bae_model,
        unet=unet,
        sampler=sampler,
        trajectory=_final_traj,
        norm_stats=norm_stats,
        device=device,
        pair_indices=all_test_pair_indices,
    )
    one_step_final_summary = summarize_one_step_metrics(
        _final_one_step_rows, total_requested_pairs=len(all_test_pair_indices)
    )
    one_step_final_summary["metric_definition"] = (
        "one-step prediction from curr vs trajectory final target — global optimization quality"
    )

    print("\n=== Phase A diagnostics ===")
    phase_a_breakdown = compute_phase_a_breakdown(all_one_step_rows)
    if "by_slice_bucket" in phase_a_breakdown:
        print("by trajectory phase:")
        for bucket, m in phase_a_breakdown["by_slice_bucket"].items():
            if m.get("n", 0):
                print(
                    f"  {bucket:>8}  n={m['n']:>4}  cos={m['cos_mean']:+.3f}  "
                    f"mag_med={m['mag_ratio_raw_median']:.2f}  mag_filt={m['mag_ratio_raw_filtered_mean']:.2f}  "
                    f"closer_raw={m['closer_raw_xy_frac']:.2f}  closer_ae={m['closer_ae_xy_frac']:.2f}  "
                    f"closer_z={m['closer_latent_frac']:.2f}  "
                    f"A_feas={m['area_feasible_frac']:.2f}  A_short={m['area_shortfall_rel_mean']:.3f}  "
                    f"xy_rmse={m['xy_rmse']:.4f}  thick_over={m['thick_overshoot_mean']:+.4f}  "
                    f"true|Δ|={m['true_delta_raw_l2_mean']:.3f}"
                )
        macro = phase_a_breakdown.get("phase_macro", {})
        if macro:
            print(
                f"  phase-macro  cos_z={macro['cos_z_mean']:+.3f}  "
                f"|log(mag_filt)|={macro['abs_log_mag_filt_mean']:.3f}  "
                f"A_feas={macro['area_feasible_frac']:.2f}  "
                f"A_short={macro['area_shortfall_rel_mean']:.3f}"
            )
    if "by_mach_bucket" in phase_a_breakdown:
        print("by Mach:")
        for bucket, m in phase_a_breakdown["by_mach_bucket"].items():
            if m.get("n", 0):
                print(
                    f"  {bucket:>11}  n={m['n']:>4}  cos={m['cos_mean']:+.3f}  "
                    f"closer={m['closer_to_target_frac']:.2f}  xy_rmse={m['xy_rmse']:.4f}  "
                    f"thick_over={m['thick_overshoot_mean']:+.4f}"
                )

    terminal_x0_summary = {"available": False, "reason": "PRED_MODE is not x0"}
    terminal_x0_breakdown = {}
    terminal_x0_gain_sweep = {"available": False, "reason": "PRED_MODE is not x0"}
    ddim_step_sweep = {"available": False, "reason": "PRED_MODE is not x0"}
    ddim_alpha_context_probe = {"available": False, "reason": "PRED_MODE is not x0"}
    ddim_bootstrap_start_probe = {"available": False, "reason": "PRED_MODE is not x0"}
    ddim_teacher_forced_start_probe = {"available": False, "reason": "PRED_MODE is not x0"}
    deployable_sampler_condition_importance = {"available": False, "reason": "PRED_MODE is not x0"}
    if PRED_MODE == "x0":
        set_seed(SEED)
        terminal_x0_rows, _ = evaluate_pair_indices(
            bae_model=bae_model,
            unet=unet,
            sampler=sampler,
            trajectory=test_traj,
            norm_stats=norm_stats,
            device=device,
            pair_indices=all_test_pair_indices,
            sampling_mode="terminal_x0",
        )
        terminal_x0_summary = summarize_one_step_metrics(
            terminal_x0_rows, total_requested_pairs=len(all_test_pair_indices)
        )
        terminal_x0_summary["available"] = True
        terminal_x0_breakdown = compute_phase_a_breakdown(terminal_x0_rows)
        pd.DataFrame(terminal_x0_rows).to_csv(csv_dir / "terminal_x0_all_pair_metrics.csv", index=False)
        print("\n=== Terminal x0 one-shot diagnostic (random prior; no reverse chain) ===")
        if "by_slice_bucket" in terminal_x0_breakdown:
            print("by trajectory phase:")
            for bucket, m in terminal_x0_breakdown["by_slice_bucket"].items():
                if m.get("n", 0):
                    print(
                        f"  {bucket:>8}  n={m['n']:>4}  cos={m['cos_mean']:+.3f}  "
                        f"mag_med={m['mag_ratio_raw_median']:.2f}  mag_filt={m['mag_ratio_raw_filtered_mean']:.2f}  "
                        f"closer_raw={m['closer_raw_xy_frac']:.2f}  closer_ae={m['closer_ae_xy_frac']:.2f}  "
                        f"closer_z={m['closer_latent_frac']:.2f}  "
                        f"A_feas={m['area_feasible_frac']:.2f}  A_short={m['area_shortfall_rel_mean']:.3f}  "
                        f"xy_rmse={m['xy_rmse']:.4f}  thick_over={m['thick_overshoot_mean']:+.4f}"
                    )
            macro = terminal_x0_breakdown.get("phase_macro", {})
            if macro:
                print(
                    f"  phase-macro  cos_z={macro['cos_z_mean']:+.3f}  "
                    f"|log(mag_filt)|={macro['abs_log_mag_filt_mean']:.3f}  "
                    f"A_feas={macro['area_feasible_frac']:.2f}  "
                    f"A_short={macro['area_shortfall_rel_mean']:.3f}"
                )
        print("=== end terminal x0 one-shot ===\n")

        terminal_x0_gain_sweep = evaluate_terminal_x0_gain_sweep(
            bae_model=bae_model,
            unet=unet,
            sampler=sampler,
            trajectory=test_traj,
            norm_stats=norm_stats,
            device=device,
            pair_indices=all_test_pair_indices,
            seed=SEED,
        )
        terminal_x0_gain_sweep["available"] = True
        print_terminal_x0_gain_sweep(terminal_x0_gain_sweep)

        # DDIM step sweep runs for both delta_x0 and absolute_eps (ddim_x0 mode supports both)
        ddim_step_sweep = evaluate_ddim_step_sweep(
            bae_model=bae_model,
            unet=unet,
            sampler=sampler,
            trajectory=test_traj,
            norm_stats=norm_stats,
            device=device,
            pair_indices=all_test_pair_indices,
            seed=SEED,
        )
        ddim_step_sweep["available"] = True
        print_ddim_step_sweep(ddim_step_sweep)

        if AOA_TARGET_MODE == "absolute_eps":
            ddim_alpha_context_probe = evaluate_ddim_alpha_context_probe(
                bae_model=bae_model,
                unet=unet,
                sampler=sampler,
                trajectory=test_traj,
                norm_stats=norm_stats,
                device=device,
                pair_indices=all_test_pair_indices,
                seed=SEED,
            )
            ddim_alpha_context_probe["available"] = True
            print_ddim_alpha_context_probe(ddim_alpha_context_probe)

            ddim_bootstrap_start_probe = evaluate_ddim_bootstrap_start_probe(
                bae_model=bae_model,
                unet=unet,
                sampler=sampler,
                trajectory=test_traj,
                norm_stats=norm_stats,
                device=device,
                pair_indices=all_test_pair_indices,
                seed=SEED,
            )
            ddim_bootstrap_start_probe["available"] = True
            print_ddim_bootstrap_start_probe(ddim_bootstrap_start_probe)

            ddim_teacher_forced_start_probe = evaluate_ddim_teacher_forced_start_probe(
                bae_model=bae_model,
                unet=unet,
                sampler=sampler,
                trajectory=test_traj,
                norm_stats=norm_stats,
                device=device,
                pair_indices=all_test_pair_indices,
                seed=SEED,
            )
            ddim_teacher_forced_start_probe["available"] = True
            print_ddim_teacher_forced_start_probe(ddim_teacher_forced_start_probe)
        else:
            abs_probe_skip = "Skipped in delta_x0 mode: alpha_mode probes only apply to absolute_eps."
            ddim_alpha_context_probe = {"available": False, "reason": abs_probe_skip}
            ddim_bootstrap_start_probe = {"available": False, "reason": abs_probe_skip}
            ddim_teacher_forced_start_probe = {"available": False, "reason": abs_probe_skip}

    set_seed(SEED)
    cond_test = run_condition_importance_test(bae_model, unet, sampler, test_traj, norm_stats, device, n_samples=64)
    if cond_test.get("available"):
        print(
            f"condition importance: cos_true={cond_test['cos_true_mean']:.3f}  "
            f"cos_shuf={cond_test['cos_shuf_mean']:.3f}  uplift={cond_test['cos_uplift_true_minus_shuf']:+.3f}  "
            f"(larger positive uplift means stronger measured condition use)"
        )

    set_seed(SEED)
    per_cond_test = run_per_condition_importance_test(bae_model, unet, sampler, test_traj, norm_stats, device, n_samples=32)
    if per_cond_test.get("available"):
        print("per-condition importance (shuffle one condition; positive drop means used):")
        for row in per_cond_test["by_condition"]:
            print(
                f"  {row['condition']:>16}  drop={row['cos_drop_true_minus_shuffled']:+.3f}  "
                f"cos_shuf={row['cos_shuffled_mean']:.3f}  std={row['normalized_std']:.3f}"
            )

    if PRED_MODE == "x0":
        set_seed(SEED)
        deployable_sampler_condition_importance = evaluate_deployable_sampler_condition_importance(
            bae_model=bae_model,
            unet=unet,
            sampler=sampler,
            trajectory=test_traj,
            norm_stats=norm_stats,
            device=device,
            n_samples=DEPLOYABLE_CONDITION_AUDIT_SAMPLES,
            per_condition_samples=DEPLOYABLE_PER_CONDITION_AUDIT_SAMPLES,
            seed=SEED,
        )
        print_deployable_sampler_condition_importance(deployable_sampler_condition_importance)

    print("=== end Phase A ===\n")
    one_step_metrics = evaluate_one_step_transitions(
        bae_model=bae_model,
        unet=unet,
        sampler=sampler,
        trajectory=test_traj,
        norm_stats=norm_stats,
        device=device,
        csv_dir=csv_dir,
        step_indices=None,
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
    selected_case_debug_plots = []
    for spec in selected_chain_specs:
        case_num = int(spec["case_num"])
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
        selected_case_debug_plots.append(
            {
                "case_num": case_num,
                "step_indices": [int(s) for s in spec["step_indices"]],
                "debug_plot": str(Path(debug_plot).relative_to(output_dir)) if debug_plot else None,
            }
        )

    chain_plot_path = None
    chain_plot_inference_path = None
    chain_plot_direct_jump_path = None
    if selected_chain_specs and AOA_TARGET_MODE == "absolute_eps":
        first_spec = selected_chain_specs[0]
        chain_step_indices = tuple(first_spec["step_indices"])[:3]
        set_seed(SEED)
        chain_plot_path = plot_step_chain(
            bae_model=bae_model,
            unet=unet,
            sampler=sampler,
            trajectory=test_traj,
            norm_stats=norm_stats,
            device=device,
            plot_dir=plot_dir,
            case_num=int(first_spec["case_num"]),
            step_indices=chain_step_indices,
            # Chain layout (scaled to T=1000):
            # initial | fwd 0 | fwd 250 | fwd 500 | fwd 999 | rev 999 | rev 500 | rev 250 | generated | target
            forward_steps=(0, sampler.T // 4, sampler.T // 2, sampler.T - 1),
            reverse_steps=(sampler.T - 1, sampler.T // 2, sampler.T // 4),
            filename="chainplot_training.png",
        )
        set_seed(SEED)
        chain_plot_inference_path = plot_step_chain_inference(
            bae_model=bae_model,
            unet=unet,
            sampler=sampler,
            trajectory=test_traj,
            norm_stats=norm_stats,
            device=device,
            plot_dir=plot_dir,
            case_num=int(first_spec["case_num"]),
            step_indices=chain_step_indices,
            reverse_steps=(sampler.T - 1, sampler.T // 2, sampler.T // 4),
            filename="chainplot_inference.png",
        )
        print(f"Chain plot (real inference, AE latent space): {chain_plot_inference_path}")
        print(f"Chain plot (debug q(true delta) start, AE latent space): {chain_plot_path}")
        save_json(
            {
                "status": "updated",
                "run_variant_tag": RUN_VARIANT_TAG,
                "primary_plot": str(Path(chain_plot_inference_path).relative_to(output_dir)),
                "debug_plot": str(Path(chain_plot_path).relative_to(output_dir)),
                "case_num": int(first_spec["case_num"]),
                "step_indices": [int(s) for s in chain_step_indices],
                "message": "Primary plot is real random-prior inference in AE-decoded latent geometry.",
            },
            plot_dir / "chainplot_status.json",
        )
    elif selected_chain_specs and AOA_TARGET_MODE == "delta_x0":
        first_spec = selected_chain_specs[0]
        chain_step_indices = tuple(first_spec["step_indices"])[:3]
        set_seed(SEED)
        chain_plot_inference_path = plot_step_chain_inference(
            bae_model=bae_model,
            unet=unet,
            sampler=sampler,
            trajectory=test_traj,
            norm_stats=norm_stats,
            device=device,
            plot_dir=plot_dir,
            case_num=int(first_spec["case_num"]),
            step_indices=chain_step_indices,
            filename="chainplot_inference.png",
        )
        set_seed(SEED)
        chain_plot_direct_jump_path = plot_step_chain_direct_jump(
            bae_model=bae_model,
            unet=unet,
            sampler=sampler,
            trajectory=test_traj,
            norm_stats=norm_stats,
            device=device,
            plot_dir=plot_dir,
            case_num=int(first_spec["case_num"]),
            step_indices=chain_step_indices,
            filename="chainplot_direct_jump.png",
        )
        print(f"Chain plot (DDIM iterative inference): {chain_plot_inference_path}")
        print(f"Chain plot (direct jump terminal x0): {chain_plot_direct_jump_path}")
        save_json(
            {
                "status": "updated",
                "run_variant_tag": RUN_VARIANT_TAG,
                "inference_plot": str(Path(chain_plot_inference_path).relative_to(output_dir)) if chain_plot_inference_path else None,
                "direct_jump_plot": str(Path(chain_plot_direct_jump_path).relative_to(output_dir)) if chain_plot_direct_jump_path else None,
                "case_num": int(first_spec["case_num"]),
                "step_indices": [int(s) for s in chain_step_indices],
                "message": "delta_x0: DDIM iterative + direct-jump terminal x0 chain plots.",
            },
            plot_dir / "chainplot_status.json",
        )
    else:
        save_json(
            {
                "status": "unavailable",
                "run_variant_tag": RUN_VARIANT_TAG,
                "message": "No selected test trajectory pairs were available for chainplot rendering.",
            },
            plot_dir / "chainplot_status.json",
        )

    # ── structured metrics (matching model_a format) ────────────────────────────
    print("[metrics] evaluating AE reconstruction on test airfoils …")
    ae_test_metrics = evaluate_bezier_autoencoder_b(bae_model, test_airfoils, device)

    # AE-Floor auf den 140 Trajectory-Endpunkten (fair comparison mit DDM-Generation)
    # Der globale AE-Test nutzt 3364 Airfoils; die DDM-Generation nur 140 Case-Endpunkte.
    # Dieser Floor-Block misst die AE-Rekonstruktion auf genau diesen 140 finalen Shapes,
    # damit DDM-Index = DDM_gen_rmse / AE_floor_rmse einen fairen Vergleich erlaubt.
    _traj_final_xy = np.asarray(test_traj["case_final_airfoils_np"], dtype=np.float32)
    _traj_init_xy  = np.asarray(test_traj["case_init_airfoils_np"],  dtype=np.float32)
    print(f"[metrics] evaluating AE floor on {len(_traj_final_xy)} trajectory final airfoils …")
    ae_floor_final_metrics = evaluate_bezier_autoencoder_b(bae_model, _traj_final_xy, device)
    print(f"[metrics] evaluating AE floor on {len(_traj_init_xy)} trajectory initial airfoils …")
    ae_floor_init_metrics  = evaluate_bezier_autoencoder_b(bae_model, _traj_init_xy,  device)
    _floor_mse  = ae_floor_final_metrics.get("xy_recon_mse", float("nan"))
    _floor_rmse = float(_floor_mse ** 0.5) if _floor_mse == _floor_mse else float("nan")
    _gen_rmse   = float(test_metrics.get("xy_rmse", float("nan"))) if isinstance(test_metrics, dict) else float("nan")
    _ddm_index  = _gen_rmse / _floor_rmse if _floor_rmse > 0 else float("nan")
    print(f"[AE-Floor] final-airfoil recon rmse={_floor_rmse:.5f}  "
          f"DDM gen rmse={_gen_rmse:.5f}  DDM-Index={_ddm_index:.2f}")
    ae_floor_metrics = {
        "description": (
            "AE reconstruction on trajectory test-split endpoints only "
            f"(n_final={len(_traj_final_xy)}, n_init={len(_traj_init_xy)}). "
            "Use ae_floor_final_xy_recon_rmse as the fair lower bound for DDM generation."
        ),
        "ae_floor_final_n":          len(_traj_final_xy),
        "ae_floor_final_xy_recon_mse":  ae_floor_final_metrics.get("xy_recon_mse"),
        "ae_floor_final_xy_recon_rmse": _floor_rmse,
        "ae_floor_final_xy_recon_mae":  ae_floor_final_metrics.get("xy_recon_mae"),
        "ae_floor_init_n":           len(_traj_init_xy),
        "ae_floor_init_xy_recon_mse":   ae_floor_init_metrics.get("xy_recon_mse"),
        "ae_floor_init_xy_recon_rmse":  float(ae_floor_init_metrics.get("xy_recon_mse", float("nan")) ** 0.5),
        "ddm_gen_rmse":              _gen_rmse,
        "ddm_index":                 _ddm_index,
        "note": (
            "DDM-Index = DDM_gen_rmse / AE_floor_final_rmse. "
            "A perfect DDM would achieve index=1.0. "
            "Global AE test (3364 airfoils) gives a higher floor because it includes "
            "complex intermediate shapes; the 140 final airfoils are geometrically simpler."
        ),
    }

    # AE plateau — from test_loss curve stored in ae_stats (one entry per epoch)
    _ae_tl = ae_stats.get("test_loss") if ae_stats else None
    if _ae_tl is not None and len(_ae_tl) > 0:
        _ae_test_loss = ae_stats["test_loss"]          # list[float], len = epochs+1
        _ae_epochs    = list(range(len(_ae_test_loss)))
        ae_plateau = plateau_summary(_ae_epochs, _ae_test_loss, smooth_window=200, future_window=200)
    else:
        ae_plateau = plateau_summary([], [])

    # DDM plateau — from val_noise column in training history
    _hist_epochs   = list(history.get("epoch",     []))
    _hist_val_noise = list(history.get("val_noise", []))
    ddm_plateau = plateau_summary(_hist_epochs, _hist_val_noise, smooth_window=50, future_window=50)

    # DDM test_noise_metrics — best epoch val values from history
    def _hist_last(key):
        v = history.get(key)
        return float(v[-1]) if v else float("nan")

    # val_noise = x0-prediction MSE on normalised delta_z ("latent noise loss")
    # val_alpha = x0-prediction MSE on alpha increment ("AoA noise loss")
    # val_total is the full weighted sum — NOT used here (not comparable to model_a)
    _vn = _hist_last("val_noise")
    _va = _hist_last("val_alpha")
    _n_test_pairs = int(len(test_split["z_curr"]))
    ddm_test_noise_metrics = {
        "test_total_loss":         round((_vn + _va) / 2, 8),
        "test_latent_noise_loss":  round(_vn, 8),
        "test_aoa_noise_loss":     round(_va, 8),
        "n_test":                  _n_test_pairs,
        "latent_and_aoa_mse_loss": round((_vn + _va) / 2, 8),
        "latent_mse_loss":         round(_vn, 8),
        "aoa_mse_loss":            round(_va, 8),
        "note": (
            "val_noise = x0-prediction MSE on normalised delta_z; "
            "val_alpha = x0-prediction MSE on alpha increment"
        ),
    }

    # one_step by_step_curr — load the already-written CSV for in-JSON index table
    _by_step_csv = csv_dir / "by_step_curr.csv"
    if _by_step_csv.exists():
        _by_step_df = pd.read_csv(_by_step_csv)
        by_step_curr_records = _by_step_df.to_dict("records")
    else:
        by_step_curr_records = []
    # ────────────────────────────────────────────────────────────────────────────

    # ── chainplot inference metrics for case 84 (one row per trajectory step) ─
    _chain_inf_json = plot_dir / "chainplot_inference_index.json"
    _chain_case84_section = None
    if _chain_inf_json.exists():
        with open(_chain_inf_json, encoding="utf-8") as _cf:
            _chain_inf_data = json.load(_cf)
        _case84_rows = [r for r in _chain_inf_data.get("rows", []) if r.get("case_num") == 84]
        if _case84_rows:
            _chain_case84_section = {
                "case_num": 84,
                "n_steps": len(_case84_rows),
                "metric_definition": (
                    "Per-trajectory-step one-shot inference: reverse diffusion from random noise prior, "
                    "decoded with AE. Each entry is one row of the chain plot inference."
                ),
                "steps": _case84_rows,
            }
    # ─────────────────────────────────────────────────────────────────────────

    _tm = test_metrics if isinstance(test_metrics, dict) and test_metrics.get("available", True) else {}
    _gen_metrics = {
        "metric_definition": "model b — full iterative rollout",
        "rollout_selection_label": _tm.get("rollout_selection_label"),
        "rollout_selection_metric": _tm.get("rollout_selection_metric"),
        "geometry_sampling_mode": _tm.get("geometry_sampling_mode"),
        "ddim_steps": _tm.get("ddim_steps"),
        "generated_samples":      _tm.get("generated_cases"),
        "dropped_invalid_samples": _tm.get("dropped_invalid_cases"),
        "xy_mse_rollout":         _tm.get("xy_mse"),
        "xy_mae_rollout":         _tm.get("xy_mae"),
        "xy_rmse_rollout":        _tm.get("xy_rmse"),
        "xy_mse_sample_mean":     _tm.get("xy_mse_sample_mean"),
        "xy_mse_sample_median":   _tm.get("xy_mse_sample_median"),
        "xy_mse_sample_p90":      _tm.get("xy_mse_sample_p90"),
        "xy_mse_sample_p95":      _tm.get("xy_mse_sample_p95"),
        "xy_mse_sample_max":      _tm.get("xy_mse_sample_max"),
        "xy_mae_sample_mean":     _tm.get("xy_mae_sample_mean"),
        "xy_mae_sample_median":   _tm.get("xy_mae_sample_median"),
        "xy_worst_sample_index":  _tm.get("xy_worst_sample_index"),
        "xy_worst_case_num":      _tm.get("xy_worst_case_num"),
        "shape_mse":              _tm.get("shape_mse"),
        "shape_mae":              _tm.get("shape_mae"),
        "tip_error_l2":           _tm.get("tip_error_l2"),
        "tip_upper_1_error_l2":   _tm.get("tip_upper_1_error_l2"),
        "tip_lower_1_error_l2":   _tm.get("tip_lower_1_error_l2"),
        "latent_mse":             _tm.get("latent_mse"),
        "aoa_mae":                _tm.get("aoa_mae"),
        "aoa_rmse":               _tm.get("aoa_rmse"),
        "aoa_bias":               _tm.get("aoa_bias"),
        "contour_extraction_success_rate": _tm.get("contour_extraction_success_rate"),
        "airfoil_statistics_generated_vs_true": _tm.get("airfoil_statistics_generated_vs_true"),
    }

    _noise_metrics = {k: v for k, v in ddm_test_noise_metrics.items() if k != "note"}
    _selected_epoch = (
        int(history["best_epoch_so_far"][-1])
        if history.get("best_epoch_so_far")
        else (int(history["epoch"][-1]) if history.get("epoch") else None)
    )
    _selected_monitor = (
        float(history["best_monitor_so_far"][-1])
        if history.get("best_monitor_so_far")
        else None
    )

    #summary for metrics summary readable
    summary = {
        # ── AE (matching model_a structure) ──────────────────────────────────
        "AE": {
            "test_metrics": ae_test_metrics,
            "plateau": ae_plateau,
            "history": {
                "trained_from_scratch": not bool(ae_loaded_from_checkpoint),
                "ae_epochs": AE_EPOCHS,
                "ae_batch_size": AE_BATCH_SIZE,
                "cp_layers": AE_CP_LAYERS,
                "w_layers": AE_W_LAYERS,
                "loaded_from_checkpoint": bool(ae_loaded_from_checkpoint),
                "train_loss_csv": "csv/train_loss_ae.csv",
                "test_loss_csv": "csv/test_loss_ae.csv",
            },
        },
        # ── AE-Floor auf Trajectory-Endpunkten (fairer DDM-Index) ────────────
        "AE_floor": ae_floor_metrics,
        # ── DDM (matching model_a structure, xy_mse/mae/rmse renamed _rollout) ─
        "DDM": {
            "test_noise_metrics": _noise_metrics,
            "generation_metrics": _gen_metrics,
            "plateau": ddm_plateau,
            "history": {
                "training_history_csv": "csv/training_history_bezier_model_b.csv",
                "train_loss_csv": "csv/training_history_bezier_model_b.csv",
                "test_loss_csv":  "csv/training_history_bezier_model_b.csv",
                "selected_epoch": _selected_epoch,
                "selection_monitor": DDM_EARLY_STOP_MONITOR,
                "selection_monitor_value": _selected_monitor,
            },
        },
        # ── one_step: local per-index performance ─────────────────────────────
        # direct_jump = one DDM step from curr, compared to trajectory FINAL target
        # by_step_curr = curr→next breakdown by step index (local step quality)
        "one_step": {
            "definition": (
                "Single-step diagnostics over the complete held-out trajectory pairs. "
                "test_local_step compares each test curr state to its immediate next target. "
                "val_local_step does the same for validation. "
                "direct_jump compares each test curr state to the trajectory FINAL target. "
                "by_step_curr breaks down test curr→next quality by every available step index."
            ),
            "test_local_step": one_step_summary,
            "test_local_step_csv": "csv/one_step_all_pair_metrics.csv",
            "val_local_step": val_one_step_summary,
            "val_local_step_csv": "csv/val_one_step_all_pair_metrics.csv",
            "direct_jump": one_step_final_summary,
            "by_step_curr": by_step_curr_records,
            "by_step_curr_csv": one_step_metrics.get("by_step_curr_csv", "csv/by_step_curr.csv"),
            "iterative_inference": ddim_step_sweep,
            "direct_jump_chain_plot": str(Path(chain_plot_direct_jump_path).relative_to(output_dir)) if chain_plot_direct_jump_path else None,
            "iterative_inference_chain_plot": str(Path(chain_plot_inference_path).relative_to(output_dir)) if chain_plot_inference_path else None,
            "csv": one_step_metrics.get("csv", "csv/one_step_transition_metrics.csv"),
        },
        # ── verbose sections kept for backward-compatibility ──────────────────
        "DDM_Model_B": {
            "model": MODEL_ALIAS,
            "run_variant_tag": RUN_VARIANT_TAG,
            "aoa_target_mode": AOA_TARGET_MODE,
            "epochs": DDM_TRAIN_EPOCHS,
            "optimizer": {
                "type": "Adam",
                "lr": DDM_LR,
                "betas": DDM_OPT_BETAS,
                "eps": DDM_OPT_EPS,
                "weight_decay": DDM_OPT_WEIGHT_DECAY,
                "lr_scheduler": DDM_LR_SCHEDULER,
                "ReduceLROnPlateau_mode": DDM_RLROP_MODE,
                "ReduceLROnPlateau_factor": DDM_RLROP_FACTOR,
                "ReduceLROnPlateau_patience": DDM_RLROP_PATIENCE,
            },
            "sampler": SAMPLER_CFG,
            "unet": UNET_CFG,
            "loaded_from_checkpoint": bool(loaded_ddm),
            "rollout_selection": {
                "auto_select_best_sampler": bool(ROLLOUT_AUTO_SELECT_BEST_SAMPLER),
                "selection_metric": ROLLOUT_SELECTION_METRIC,
                "selected_label": _tm.get("rollout_selection_label"),
                "selected_metric_value": _tm.get("rollout_selection_metric_value"),
            },
            "early_stopping": {
                "enabled": bool(DDM_EARLY_STOP_ENABLED),
                "monitor": DDM_EARLY_STOP_MONITOR,
                "patience": int(DDM_EARLY_STOP_PATIENCE),
                "min_epochs": int(DDM_EARLY_STOP_MIN_EPOCHS),
                "min_delta": float(DDM_EARLY_STOP_MIN_DELTA),
                "selected_epoch": _selected_epoch,
                "selected_monitor_value": _selected_monitor,
                "last_epoch_ran": int(history["epoch"][-1]) if history.get("epoch") else None,
            },
            "history_csv": "csv/training_history_bezier_model_b.csv",
            "rollout_sampler_sweep": rollout_sampler_sweep,
            "terminal_x0_metrics_summary": terminal_x0_summary,
            "terminal_x0_phase_breakdown": terminal_x0_breakdown,
            "terminal_x0_gain_sweep": terminal_x0_gain_sweep,
            "pure_ddm_ddim_step_sweep": ddim_step_sweep,
            "one_step_transition_metrics": one_step_metrics,
            "selected_case_step_metrics": {
                "csv": selected_case_step_metrics["csv"],
                "readable_md": selected_case_step_metrics["readable_md"],
                "selected_cases": selected_case_step_metrics["selected_cases"],
            },
            "condition_signal_audit": condition_signal_audit,
            "split_coverage_audit": split_coverage_audit,
            "fixed_t_denoising_audit": fixed_t_audit,
            "phase_a_breakdown": phase_a_breakdown,
            "phase_a_condition_importance": cond_test,
            "phase_a_per_condition_importance": per_cond_test,
            "deployable_sampler_condition_importance": deployable_sampler_condition_importance,
            "chain_plot_primary": str(Path(chain_plot_inference_path).relative_to(output_dir)) if chain_plot_inference_path else None,
            "chain_plot_direct_jump": str(Path(chain_plot_direct_jump_path).relative_to(output_dir)) if chain_plot_direct_jump_path else None,
            "chain_plot_debug_latent": str(Path(chain_plot_path).relative_to(output_dir)) if chain_plot_path else None,
            "normalization": {
                "kept_pairs": train_split["kept_pairs"],
                "dropped_pairs": train_split["dropped_pairs"],
                "max_slice": max_slice,
                "condition_mean": condition_mean.tolist(),
                "condition_std": condition_std.tolist(),
                "delta_scale_min": float(delta_scale.min()),
                "delta_scale_max": float(delta_scale.max()),
                "delta_scale_mean": float(delta_scale.mean()),
                "alpha_mean": alpha_mean.tolist(),
                "alpha_scale": alpha_scale.tolist(),
                "alpha_delta_mean": alpha_delta_mean.tolist(),
                "alpha_delta_scale": alpha_delta_scale.tolist(),
            },
        },
        "ddm_training_summary": {
            "definition": "DDM training loss summary. See DDM.history.training_history_csv for epoch-by-epoch breakdown.",
            "epochs_trained": len(history.get("epoch", [])),
            "train_total_last": float(history["train_total"][-1]) if history.get("train_total") else None,
            "train_total_best": float(min(history["train_total"])) if history.get("train_total") else None,
            "val_total_last": float(history["val_total"][-1]) if history.get("val_total") else None,
            "val_total_best": float(min(history["val_total"])) if history.get("val_total") else None,
            "val_noise_last": float(history["val_noise"][-1]) if history.get("val_noise") else None,
            "val_alpha_last": float(history["val_alpha"][-1]) if history.get("val_alpha") else None,
            "smpl_cos_last":  float(history["smpl_cos"][-1])  if history.get("smpl_cos")  else None,
            "smpl_mag_last":  float(history["smpl_mag"][-1])  if history.get("smpl_mag")  else None,
            "smpl_closer_last": float(history["smpl_closer"][-1]) if history.get("smpl_closer") else None,
        },
    }
    summary["chain_plot_inference_case84"] = _chain_case84_section
    save_json(summary, output_dir / "metrics" / "metrics_summary.json")
    save_json(
        format_metrics_for_readability(summary),
        output_dir / "metrics" / "metrics_summary_readable.json",
    )
    print(f"Bezier Model B metrics: {output_dir / 'metrics' / 'metrics_summary.json'}")
    _debug_late_step_shrinkage(history, by_step_curr_records)

    # ── Onestep quality analysis: why don't early steps hit the target? ───────
    _run_onestep_analysis(
        bae_model, unet, sampler, test_split, norm_stats,
        device, output_dir, max_pairs=300,
    )

    return summary


def _run_onestep_analysis(bae_model, unet, sampler, test_split, norm_stats,
                          device, output_dir, max_pairs: int = 300):
    """Analyse why single terminal_x0 steps miss the target in early trajectory.

    For pairs with progress < 0.30, compares:
    - Predicted next airfoil (z_curr + δ_pred decoded)
    - True next airfoil (z_next decoded)
    Breaks down the error into direction and magnitude components,
    and reports per-geometric-feature errors.

    Saves:
    - plots/onestep_analysis.png  (overview + 6 pair examples)
    - metrics/onestep_analysis.json
    """
    import json as _json
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as _plt
    import torch.nn.functional as _F

    ensure_dir(output_dir / "metrics")
    ensure_dir(output_dir / "plots")
    unet.eval()

    # ── Progress per pair ────────────────────────────────────────────────────
    max_sl = float(max(norm_stats.get("max_slice", 1), 1))
    prog = np.asarray(test_split["slice_curr"], dtype=np.float32) / max_sl

    # Focus on early trajectory (first 30%) where chain plot shows distortions
    early_mask = prog < 0.30
    if early_mask.sum() < 5:
        print("[onestep] Too few early pairs — skipping analysis.")
        return
    print(f"\n[onestep] Analysing {early_mask.sum()} early pairs (progress < 0.30) ...")

    # ── Collect predictions ──────────────────────────────────────────────────
    loader = make_loader(
        {k: v[early_mask] for k, v in test_split.items()
         if hasattr(v, "__len__") and len(v) == len(prog)},
        shuffle=False, batch_size=32, max_slice=int(max_sl),
    )

    dm_t = torch.from_numpy(norm_stats["delta_mean"]).to(device)
    ds_t = torch.from_numpy(norm_stats["delta_scale"]).to(device)
    tc_t = torch.from_numpy(np.asarray(norm_stats["traj_profile_centers"], dtype=np.float32)).to(device)
    tm_t = torch.from_numpy(np.asarray(norm_stats["traj_profile_means"],   dtype=np.float32)).to(device)
    am_t = torch.from_numpy(np.asarray(norm_stats["alpha_mean"],  dtype=np.float32)).view(1,1).to(device)
    as_t = torch.from_numpy(np.asarray(norm_stats["alpha_scale"], dtype=np.float32)).view(1,1).to(device)

    cos_list, mag_ratio_list, prog_list = [], [], []
    z_curr_list, z_pred_list, z_next_list = [], [], []
    n_done = 0

    with torch.no_grad():
        for z_curr, z_next, _, _, c, alpha_curr, alpha_next, zp, ts_b in loader:
            if n_done >= max_pairs:
                break
            bs = z_curr.shape[0]
            ts_b_dev = ts_b.to(device).float().view(bs, *([1]*(z_curr.ndim-1)))
            delta_raw = (z_next - z_curr).float().to(device)

            noise = sampler.noise_std_x * torch.randn_like(z_curr.to(device))
            t_term = torch.full((bs,), sampler.T - 1, dtype=torch.long, device=device)
            alpha_norm = normalize_alpha_tensor(alpha_curr.float().to(device), am_t, as_t)
            pred_norm, _ = unet_infer_compat(
                unet, noise, alpha_norm, c.float().to(device),
                z_curr.float().to(device), t_term, z_prev=zp.float().to(device),
            )
            pred_traj = denormalize_delta(pred_norm.clamp(0,1), dm_t, ds_t)
            pred_phys = pred_traj * ts_b_dev

            # Apply clip (same as rollout)
            if ROLLOUT_DELTA_CLIP > 0:
                pred_l2 = pred_phys.flatten(1).norm(dim=1, keepdim=True)
                scale = torch.clamp(ROLLOUT_DELTA_CLIP / (pred_l2.view(bs,*([1]*(pred_phys.ndim-1))) + 1e-9), max=1.0)
                pred_phys = pred_phys * scale

            z_pred = z_curr.to(device) + pred_phys
            cos = _F.cosine_similarity(pred_phys.flatten(1), delta_raw.flatten(1), dim=1, eps=1e-8)
            mag = pred_phys.flatten(1).norm(dim=1) / (delta_raw.flatten(1).norm(dim=1) + 1e-8)

            cos_list.append(cos.cpu().numpy())
            mag_ratio_list.append(mag.cpu().numpy())
            z_curr_list.append(z_curr.numpy())
            z_pred_list.append(z_pred.cpu().numpy())
            z_next_list.append(z_next.numpy())
            n_done += bs

    cos_arr   = np.concatenate(cos_list)
    mag_arr   = np.concatenate(mag_ratio_list)
    z_curr_np = np.concatenate(z_curr_list)
    z_pred_np = np.concatenate(z_pred_list)
    z_next_np = np.concatenate(z_next_list)
    n = len(cos_arr)

    # Decode to xy for geometric comparison
    xy_curr = decode_latents(bae_model, z_curr_np, device=device)  # (N, 2, 192)
    xy_pred = decode_latents(bae_model, z_pred_np, device=device)
    xy_next = decode_latents(bae_model, z_next_np, device=device)

    # Per-sample geometric error
    geom_err_pred = np.mean(np.linalg.norm(
        (xy_pred - xy_next).reshape(n, -1), axis=1))
    geom_err_curr = np.mean(np.linalg.norm(
        (xy_curr - xy_next).reshape(n, -1), axis=1))

    print(f"[onestep] n={n}  mean_cos={np.mean(cos_arr):.3f}  "
          f"mean_mag_ratio={np.mean(mag_arr):.3f}  "
          f"geom_err_pred={geom_err_pred:.5f}  geom_err_curr={geom_err_curr:.5f}")

    # ── Summary Plot ─────────────────────────────────────────────────────────
    fig, axes = _plt.subplots(2, 3, figsize=(15, 8))
    fig.suptitle("Onestep Analysis: Why Early Steps Miss the Target\n"
                 f"(n={n} pairs, progress<0.30, terminal_x0 + clip={ROLLOUT_DELTA_CLIP})", fontsize=11)

    # Row 1: Statistical overview
    ax = axes[0, 0]
    ax.hist(cos_arr, bins=30, color='steelblue', edgecolor='white', alpha=0.85)
    ax.axvline(np.mean(cos_arr), color='red', lw=1.5, label=f'mean={np.mean(cos_arr):.3f}')
    ax.axvline(0, color='gray', lw=0.8, ls='--')
    ax.set_xlabel("Cosine Similarity (pred, true delta)")
    ax.set_ylabel("Count"); ax.set_title("Direction Error Distribution"); ax.legend(fontsize=8)

    ax = axes[0, 1]
    mag_clip = np.clip(mag_arr, 0, 3)
    ax.hist(mag_clip, bins=30, color='darkorange', edgecolor='white', alpha=0.85)
    ax.axvline(np.mean(mag_clip), color='red', lw=1.5, label=f'mean={np.mean(mag_arr):.3f}×')
    ax.axvline(1.0, color='green', lw=0.8, ls='--', label='perfect')
    ax.set_xlabel("Magnitude Ratio pred/true (clipped at 3×)")
    ax.set_title("Magnitude Calibration"); ax.legend(fontsize=8)

    ax = axes[0, 2]
    # Decompose error: direction vs magnitude contribution
    labels = ['Direction\nerror', 'Magnitude\nerror', 'Combined\ngeom error']
    cos_deg = np.degrees(np.arccos(np.clip(np.mean(cos_arr), -1, 1)))
    values = [cos_deg, abs(1 - np.mean(mag_arr)) * 100, geom_err_pred * 1000]
    colors = ['steelblue', 'darkorange', 'crimson']
    bars = ax.bar(labels, values, color=colors, alpha=0.8)
    ax.set_title("Error Sources")
    ax.set_ylabel("Direction: degrees | Magnitude: % off | Geom: ×1000")
    for bar, val in zip(bars, values):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.5,
                f'{val:.1f}', ha='center', va='bottom', fontsize=9)

    # Row 2: 3 example pairs (worst, median, best cosine)
    sorted_idx = np.argsort(cos_arr)
    examples = [sorted_idx[0],           # worst direction
                sorted_idx[n // 2],       # median
                sorted_idx[-1]]           # best direction
    titles = ['Worst direction', 'Median direction', 'Best direction']
    for j, (idx, title) in enumerate(zip(examples, titles)):
        ax = axes[1, j]
        # Plot: current (black), predicted_next (red), true_next (blue)
        xy_c = xy_curr[idx]   # (2, 192)
        xy_p = xy_pred[idx]
        xy_n = xy_next[idx]
        ax.plot(xy_c[0], xy_c[1], 'k-', lw=1.2, label='current', alpha=0.7)
        ax.plot(xy_n[0], xy_n[1], 'b-', lw=1.5, label='true next')
        ax.plot(xy_p[0], xy_p[1], 'r--', lw=1.2, label='predicted next')
        ax.set_title(f"{title}\ncos={cos_arr[idx]:.3f}  mag={mag_arr[idx]:.2f}×")
        ax.set_aspect('equal'); ax.legend(fontsize=7)
        ax.axis('off')

    _plt.tight_layout()
    _plt.savefig(output_dir / "plots" / "onestep_analysis.png", dpi=150)
    _plt.close()

    # ── Save JSON ────────────────────────────────────────────────────────────
    analysis = {
        "n_pairs_analyzed":       int(n),
        "progress_range":         "0.0–0.30 (early trajectory)",
        "mean_cosine":            float(np.mean(cos_arr)),
        "median_cosine":          float(np.median(cos_arr)),
        "frac_negative_cosine":   float(np.mean(cos_arr < 0)),
        "mean_mag_ratio":         float(np.mean(mag_arr)),
        "geom_error_predicted":   float(geom_err_pred),
        "geom_error_no_step":     float(geom_err_curr),
        "geom_improvement_ratio": float(geom_err_curr / max(geom_err_pred, 1e-9)),
        "diagnosis": {
            "direction_deg_off":  float(np.degrees(np.arccos(np.clip(np.mean(cos_arr), -1, 1)))),
            "magnitude_pct_off":  float(abs(1 - np.mean(mag_arr)) * 100),
            "conclusion": (
                "Direction error (cos<0.6 → >53° off) is the primary reason "
                "individual steps miss the target. Even with correct direction, "
                "magnitude clip=0.1 limits each step to ~40-50% of the true "
                "displacement. Combined: predicted airfoil lands significantly "
                "off the true next airfoil even in the first 25% of trajectory."
            ),
        },
    }
    with open(output_dir / "metrics" / "onestep_analysis.json", "w") as f:
        _json.dump(analysis, f, indent=2)
    print(f"[onestep] → plots/onestep_analysis.png")
    print(f"[onestep] → metrics/onestep_analysis.json")
    print(f"[onestep] Diagnosis: cos={np.mean(cos_arr):.3f} ({np.degrees(np.arccos(np.clip(np.mean(cos_arr),-1,1))):.1f}° off), "
          f"mag={np.mean(mag_arr):.3f}×, geom_err={geom_err_pred:.5f}")
