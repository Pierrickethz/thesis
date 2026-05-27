from __future__ import annotations

import hashlib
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
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler

# Put this folder on sys.path so plain imports of sibling modules work
# whether this file is run directly, imported as a package, or loaded via spec.
sys.path.insert(0, str(Path(__file__).resolve().parent))

from bezier_ae import BAE
from ddm.samplers import BaselineSampler_AoA, get_index_from_list
from ddm.unets import UNET
from metrics import airfoil_statistics, renorm_airfoil, shape_distance


DATA_DIR = None
OUTPUT_DIR = None
DEVICE = "auto"

LOADING_AE = True
LOADING_DDM = False
TRAIN_FRACTION = 100.0
SEED = 42
BATCH_SIZE = 32
RUN_VARIANT_TAG = os.environ.get("MODEL_B_RUN_VARIANT_TAG", "dynamicarea_zprev_wide")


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
# NOTE: USE_INITIAL_CONDITIONS_ONLY (below, default True) is the active flag.
# This older name is kept only for backward-compatible metrics output.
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
# step_compression is always 5 (MULTI_STEP_COMPRESSIONS=[5] only), std=0 → zero information.
# Set to False to drop it from the condition vector and reduce c_dim by 1.
APPEND_STEP_COMPRESSION = False
USE_PROGRESS_CONDITION = False  # progress is selected through the preset, not appended a second time
CONDITION_NORM_MEAN = None
CONDITION_NORM_STD = None
MAX_INFERENCE_STEPS = 80
ALPHA_NEXT_LOSS_WEIGHT = 0.1
DELTA_CLEAN_LOSS_WEIGHT = 0.0  # unused in x0 mode; kept at 0 to avoid misleading summaries
# Prediction mode: "eps" = predict noise (original), "x0" = predict clean delta directly.
PRED_MODE = "x0"
# AoA mode: delta_x0 learns the state transition alpha_next - alpha_curr and
# rolls it forward additively. absolute_eps retains legacy checkpoint behavior.
AOA_TARGET_MODE = os.environ.get("MODEL_B_AOA_TARGET_MODE", "delta_x0").strip().lower()
if AOA_TARGET_MODE not in {"absolute_eps", "delta_x0"}:
    raise ValueError(
        "MODEL_B_AOA_TARGET_MODE must be one of absolute_eps, delta_x0; "
        f"got '{AOA_TARGET_MODE}'."
    )
# Plain x0-MSE for the next controlled run. Earlier min-SNR weighting set high-noise
# timesteps (where real sampling starts) to 0.2, while the x0 sprint favored x0 directly.
SNR_GAMMA = 5.0        # standard min-SNR-γ (Hang et al. 2023); emphasises low-noise (refinement) steps
SNR_MIN_WEIGHT = 0.05  # down-weights high-noise steps so the chain learns to refine, not just denoise noise
MIN_TRAIN_STEP_NORM = 0.0
RAW_CLOSER_LOSS_WEIGHT = 0.0
RAW_CLOSER_MARGIN = 0.05
RAW_CLOSER_MIN_TRUE_L2 = 0.1
DIRECTION_LOSS_WEIGHT = _env_float("MODEL_B_DIRECTION_LOSS_WEIGHT", 1.0)
LOG_MAG_LOSS_WEIGHT = _env_float("MODEL_B_LOG_MAG_LOSS_WEIGHT", 0.0)

CHAIN_CASE_SPECS = [
    {"case_num": 84, "step_indices": (0, 5, 10, 15)},
    {"case_num": 333, "step_indices": (0, 5, 10, 15)},
    {"case_num": 110, "step_indices": (0, 5, 10, 15)},
]

DDM_TRAIN_EPOCHS = 500
DDM_LR = 3e-4
DDM_LOSS_TYPE = "huber"
DDM_HUBER_DELTA = 0.5
DDM_GRAD_CLIP = 1.0
DDM_BATCH_TRAIN = 64
DDM_BATCH_TEST = 64
DDM_CHECKPOINT_INTERVAL = int(os.environ.get("MODEL_B_DDM_CHECKPOINT_INTERVAL", "50"))
if DDM_CHECKPOINT_INTERVAL < 1:
    raise ValueError(
        f"MODEL_B_DDM_CHECKPOINT_INTERVAL must be positive, got {DDM_CHECKPOINT_INTERVAL}."
    )

# With T=1000 reverse, each diagnostic sample = 1000 forward passes. Sample every 50 epochs
# to keep training time reasonable.
DDM_DIAG_SAMPLE_EVERY = 50
DDM_DIAG_SAMPLE_BATCH = 32
DDIM_AUDIT_STEPS = (1, 5, 10, 25, 50)
DDIM_ALPHA_PROBE_STEPS = (5, 50)
DDIM_ALPHA_PROBE_MODES = ("propagate", "freeze_terminal", "zero_after_start")
DDIM_INTERMEDIATE_START_TIMES = (10, 25, 50, 100, 250, 500)
DDIM_INTERMEDIATE_REVERSE_STEPS = (1, 5)
TERMINAL_X0_GAIN_AUDIT_VALUES = _env_float_tuple(
    "MODEL_B_TERMINAL_X0_GAIN_AUDIT_VALUES", (1.0, 1.15, 1.30, 1.45)
)
ROLLOUT_TERMINAL_X0_CANDIDATE_GAIN = _env_float("MODEL_B_ROLLOUT_TERMINAL_X0_CANDIDATE_GAIN", 1.30)
ROLLOUT_DDIM_CANDIDATE_STEPS = int(os.environ.get("MODEL_B_ROLLOUT_DDIM_CANDIDATE_STEPS", "5"))
ROLLOUT_GEOMETRY_SAMPLING_MODE = os.environ.get(
    "MODEL_B_ROLLOUT_GEOMETRY_SAMPLING_MODE",
    "terminal_x0",
).strip().lower()
ROLLOUT_GEOMETRY_DELTA_GAIN = _env_float("MODEL_B_ROLLOUT_GEOMETRY_DELTA_GAIN", 1.30)
ROLLOUT_GEOMETRY_DDIM_STEPS = int(os.environ.get("MODEL_B_ROLLOUT_GEOMETRY_DDIM_STEPS", "10"))
# Bootstrap-DDIM: rough estimate via terminal_x0, then forward-noise to start_t, then DDIM chain.
# start_t controls how much we trust the rough estimate: higher = more DDIM refinement.
BOOTSTRAP_DDIM_START_T = int(os.environ.get("MODEL_B_BOOTSTRAP_DDIM_START_T", "200"))
ROLLOUT_AOA_SAMPLING_MODE = os.environ.get("MODEL_B_ROLLOUT_AOA_SAMPLING_MODE", "same").strip().lower()
DEPLOYABLE_CONDITION_AUDIT_SAMPLES = int(os.environ.get("MODEL_B_DEPLOYABLE_CONDITION_AUDIT_SAMPLES", "256"))
DEPLOYABLE_PER_CONDITION_AUDIT_SAMPLES = int(
    os.environ.get("MODEL_B_DEPLOYABLE_PER_CONDITION_AUDIT_SAMPLES", "256")
)
DEPLOYABLE_CONDITION_DDIM_STEPS = _env_int_tuple(
    "MODEL_B_DEPLOYABLE_CONDITION_DDIM_STEPS", (2, 3, 5, 10)
)
if DEPLOYABLE_CONDITION_AUDIT_SAMPLES < 1 or DEPLOYABLE_PER_CONDITION_AUDIT_SAMPLES < 1:
    raise ValueError("Deployable condition audit sample counts must be positive.")
if any(gain <= 0.0 for gain in TERMINAL_X0_GAIN_AUDIT_VALUES):
    raise ValueError("MODEL_B_TERMINAL_X0_GAIN_AUDIT_VALUES entries must be positive.")
if ROLLOUT_TERMINAL_X0_CANDIDATE_GAIN <= 0.0 or ROLLOUT_DDIM_CANDIDATE_STEPS < 1:
    raise ValueError("Rollout sampler candidate gain and DDIM step count must be positive.")
if ROLLOUT_GEOMETRY_SAMPLING_MODE not in {"reverse_chain", "terminal_x0", "ddim_x0", "bootstrap_ddim_x0"}:
    raise ValueError(
        "MODEL_B_ROLLOUT_GEOMETRY_SAMPLING_MODE must be one of "
        f"reverse_chain, terminal_x0, ddim_x0, bootstrap_ddim_x0; got '{ROLLOUT_GEOMETRY_SAMPLING_MODE}'."
    )
if ROLLOUT_GEOMETRY_DELTA_GAIN <= 0.0 or ROLLOUT_GEOMETRY_DDIM_STEPS < 1:
    raise ValueError("Selected rollout geometry gain and DDIM step count must be positive.")
if ROLLOUT_AOA_SAMPLING_MODE not in {"same", "reverse_chain"}:
    raise ValueError(
        "MODEL_B_ROLLOUT_AOA_SAMPLING_MODE must be one of same, reverse_chain; "
        f"got '{ROLLOUT_AOA_SAMPLING_MODE}'."
    )
if AOA_TARGET_MODE == "delta_x0" and ROLLOUT_AOA_SAMPLING_MODE != "same":
    raise ValueError(
        "MODEL_B_ROLLOUT_AOA_SAMPLING_MODE must be same in delta_x0 mode: "
        "the model predicts a deployable AoA increment at each transition."
    )
if any(step < 1 for step in DEPLOYABLE_CONDITION_DDIM_STEPS):
    raise ValueError("MODEL_B_DEPLOYABLE_CONDITION_DDIM_STEPS entries must be positive.")

SAMPLER_CFG = {
    "T": 1000,
    "start_x": 1e-4,
    "end_x": 2.0e-2,          # standard DDPM-strength terminal noise: alpha_bar(T-1) near 0.
    "start_alpha": 1e-5,
    "end_alpha": 2.3e-4,
    "noise_std_x": 1.0,       # standard DDPM unit-Gaussian prior; chain operates at full scale.
    "noise_std_alpha": 0.01,
}

# Diffusion target: always predict the latent delta z_next - z_curr.

# Static design/task fields are read from the initial row. The deployable
# `area_margin` condition is recomputed from the current geometry; oracle
# current-aerodynamic fields exist only for labelled one-step ablations.
USE_INITIAL_CONDITIONS_ONLY = True

# Deterministic sampling: drop per-step Gaussian noise injection in the reverse chain.
# With T=30 steps, the cumulative jitter from 30 random vectors is the model's noise floor.
# Filtering it out gives sharper outputs but loses sample diversity (one output per (z_curr, c)).
DETERMINISTIC_SAMPLING = True

# Step compression(s) used to generate (z_curr, z_next) pairs. Supervisor spec: 5-step only,
# no multi-step augmentation. The constant step_compression condition is disabled because it
# carries no information when every pair is exactly +5.
MULTI_STEP_COMPRESSIONS = [5]
INFERENCE_AVERAGE_STEPS = False

# Apaza-style input noise augmentation (BA Model B spec): during training, add Gaussian noise
# to z_curr with expected vector magnitude NOISE_AUG_SIGMA_FACTOR * ||z_next - z_curr||.
# The target delta is then re-computed as z_next - z_curr_aug so the model learns a correction
# from a slightly perturbed current state. Disabled if NOISE_AUG_SIGMA_FACTOR <= 0.
DEFAULT_NOISE_AUG_SIGMA_FACTOR = 1.0 / 3.0
NOISE_AUG_SIGMA_FACTOR = _env_float(
    "MODEL_B_NOISE_AUG_SIGMA_FACTOR", DEFAULT_NOISE_AUG_SIGMA_FACTOR
)
if NOISE_AUG_SIGMA_FACTOR < 0.0:
    raise ValueError(
        f"MODEL_B_NOISE_AUG_SIGMA_FACTOR must be non-negative, got {NOISE_AUG_SIGMA_FACTOR}."
    )
# Fraction of training samples deliberately presented at the exact deployable
# random-prior terminal state. This isolates the q(delta_true, T-1) leakage
# hypothesis while leaving the ordinary validation distribution unchanged.
PURE_TERMINAL_FRACTION = _env_float("MODEL_B_PURE_TERMINAL_FRACTION", 0.3)
if not 0.0 <= PURE_TERMINAL_FRACTION <= 1.0:
    raise ValueError(
        f"MODEL_B_PURE_TERMINAL_FRACTION must be in [0, 1], got {PURE_TERMINAL_FRACTION}."
    )
if PURE_TERMINAL_FRACTION > 0.0 and PRED_MODE != "x0":
    raise ValueError(
        "MODEL_B_PURE_TERMINAL_FRACTION is defined only for PRED_MODE='x0'; "
        "a replaced random prior has no supervised epsilon target."
    )
# Oversample sparse trajectory phases in the training loader only. Validation
# and evaluation retain the observed trajectory distribution.
PHASE_BALANCED_TRAINING = _env_bool("MODEL_B_PHASE_BALANCED_TRAINING", False)
# Optional off-policy auxiliary for the deployable short reverse-chain issue:
# generate a terminal x0 seed from the model, lightly noise that seed, then
# supervise a refinement call back to the recorded clean delta target.
ROLLOUT_CONSISTENCY_WEIGHT = _env_float("MODEL_B_ROLLOUT_CONSISTENCY_WEIGHT", 0.0)
ROLLOUT_CONSISTENCY_FRACTION = _env_float("MODEL_B_ROLLOUT_CONSISTENCY_FRACTION", 0.25)
ROLLOUT_CONSISTENCY_START_TIMES = _env_int_tuple(
    "MODEL_B_ROLLOUT_CONSISTENCY_START_TIMES", (10, 25, 50, 100)
)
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

# Add the latent from the previous trajectory step as an additional spatial UNet input.
# Gives the model momentum information: z_prev - z_curr encodes the last step direction.
# First step of each trajectory: z_prev = z_curr (no-momentum / stationary prior).
USE_Z_PREV_COND = _env_bool("MODEL_B_USE_Z_PREV_COND", True)

# UNET defaults — previously inherited from model_a.model.UNET_CFG. Inlined here so this
# folder is fully self-contained. The overrides below are model_b_onestep-specific.
UNET_CFG = {
    "N_dim": AE_N_CONTROL_POINTS - 2,
    "latent_channels": 4,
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
        "latent_channels": 4,
        "N_dim": AE_N_CONTROL_POINTS if (AE_UNRESTRICTED or AE_TIP_STRATEGY == "hard") else AE_N_CONTROL_POINTS - AE_RESTRICTED_FREE_CP,
        "down_channels": [64, 128],
        "middle_channel": 128,
        "up_channels": [128, 64],
        # z_prev_channels: same shape as z_curr (latent_channels - 1 = 3 weight+cp channels).
        # Set to 0 when USE_Z_PREV_COND is disabled to preserve the original architecture.
        "z_prev_channels": (4 - 1) if USE_Z_PREV_COND else 0,
    }
)

LOCAL_ROOT = Path(__file__).resolve().parent
MODEL_ALIAS = "model_b_onestep"
SHARED_AE_SOURCE_ALIAS = "model_b_onestep"
AE_CHECKPOINT_DIR = LOCAL_ROOT / "checkpoint_ae"
AE_STATE_PATH = AE_CHECKPOINT_DIR / "ae_state_dict.pt"
AE_STATS_PATH = AE_CHECKPOINT_DIR / "ae_stats.pt"
# Legacy fallback: if the local AE checkpoint is missing, optionally seed from a sibling
# model_a_newAE folder (this is the only remaining model_a reference, and only used the
# first time the local checkpoint is empty).
_LEGACY_AE_FALLBACK_DIR = LOCAL_ROOT.parent / "model_a_newAE" / "checkpoint_ae"
MODEL_A_AE_STATE_PATH = _LEGACY_AE_FALLBACK_DIR / "ae_state_dict.pt"
MODEL_A_AE_STATS_PATH = _LEGACY_AE_FALLBACK_DIR / "ae_stats.pt"
DDM_CHECKPOINT_DIR = LOCAL_ROOT / "checkpoint_ddm"
DDM_STATE_PATH = None
DDM_STATS_PATH = None
DDM_CHECKPOINT_FILENAME_MAX = 240


def _condition_names_for_preset(preset: str):
    if preset not in CONDITION_PRESETS:
        raise ValueError(f"Unknown CONDITION_PRESET '{preset}'. Available: {sorted(CONDITION_PRESETS)}")
    return list(CONDITION_PRESETS[preset])


ACTIVE_CONDITION_NAMES = _condition_names_for_preset(CONDITION_PRESET)
ACTIVE_CONDITION_INDICES = [CONDITION_COLUMN_NAMES_FULL.index(name) for name in ACTIVE_CONDITION_NAMES]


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
    aoa_tag = "_aoadeltax0" if AOA_TARGET_MODE == "delta_x0" else ""
    return f"{CONDITION_PRESET}_{scope_tag}_{CONDITION_INPUT_MODE}_{progress_tag}_{step_tag}_{snr_tag}_{cond_mode_tag}_{closer_tag}_{RUN_VARIANT_TAG}{terminal_tag}{noise_aug_tag}{phase_balanced_tag}{rollout_consistency_tag}{rollout_condition_tag}{aoa_tag}"


def _checkpoint_variant_for_filename(variant: str) -> str:
    state_prefix = "ddm_model_b_onestep_"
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
    variant = _checkpoint_variant_for_filename(build_variant_tag())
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


class BezierStepLatentDataset(Dataset):
    def __init__(self, z_curr, z_next, x_curr, x_next, c_input, alpha_curr, alpha_next, z_prev=None):
        self.z_curr = np.asarray(z_curr, dtype=np.float32)
        self.z_next = np.asarray(z_next, dtype=np.float32)
        self.x_curr = np.asarray(x_curr, dtype=np.float32)
        self.x_next = np.asarray(x_next, dtype=np.float32)
        self.c_input = np.asarray(c_input, dtype=np.float32)
        self.alpha_curr = np.asarray(alpha_curr, dtype=np.float32).reshape(-1, 1)
        self.alpha_next = np.asarray(alpha_next, dtype=np.float32).reshape(-1, 1)
        # z_prev: latent of the step preceding z_curr in the same trajectory.
        # For the first step of each trajectory z_prev == z_curr (no prior momentum).
        if z_prev is None:
            self.z_prev = self.z_curr.copy()
        else:
            self.z_prev = np.asarray(z_prev, dtype=np.float32)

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


def build_condition_inputs(c_curr_np: np.ndarray, c_next_np: np.ndarray, slice_curr_np, slice_next_np, max_slice: int, step_compressions_np=None) -> np.ndarray:
    c_curr_norm = normalize_conditions(c_curr_np)
    parts = [c_curr_norm]
    if USE_PROGRESS_CONDITION:
        progress_curr = normalize_progress(slice_curr_np, max_slice)
        parts.append(progress_curr)

    if APPEND_STEP_COMPRESSION:
        # Per-pair step compression, normalized to [0, 1] using the max training compression as denom.
        # When not provided (e.g. legacy callers), fall back to the canonical STEP_COMPRESSION so the
        # network still receives a value in the expected range.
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

    return np.concatenate(parts, axis=1).astype(np.float32)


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
    """Recompute geometry-only conditions from the generated current airfoil at rollout time."""
    updated = np.asarray(raw_conditions, dtype=np.float32).copy()
    if "area_margin" not in ACTIVE_CONDITION_NAMES:
        return updated
    area_idx = CONDITION_COLUMN_NAMES_FULL.index("area_margin")
    area_min_idx = CONDITION_COLUMN_NAMES_FULL.index("area_min")
    if torch.is_tensor(z_curr):
        z_curr_np = z_curr.detach().cpu().numpy().astype(np.float32)
    else:
        z_curr_np = np.asarray(z_curr, dtype=np.float32)
    decoded_xy = decode_latents(bae_model, z_curr_np, device=device)
    area_current = _polygon_area_batch(decoded_xy)
    area_min = updated[:, area_min_idx]
    updated[:, area_idx] = (area_current - area_min) / np.maximum(np.abs(area_min), 1e-8)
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
    scale = np.maximum(np.abs(delta - mean.reshape(1, *mean.shape)).max(axis=0), 1e-6).astype(np.float32)
    return mean, scale

def true_delta_from_z(z_curr_t, z_next_t):
    return z_next_t - z_curr_t


def predicted_delta_to_z_next(pred_norm, z_curr_t, delta_mean_t, delta_scale_t):
    delta_raw = denormalize_delta(torch.clamp(pred_norm, 0.0, 1.0), delta_mean_t, delta_scale_t)
    return z_curr_t + delta_raw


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
        print(f"Seeding local Bezier AE checkpoint from legacy location: {MODEL_A_AE_STATE_PATH}")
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


def build_latent_split(bae_model, trajectory, device: str, batch_size: int = 512, filter_small_steps: bool = False):
    z_curr = encode_airfoils(bae_model, trajectory["pair_curr_airfoils_np"], device=device, batch_size=batch_size)
    z_next = encode_airfoils(bae_model, trajectory["pair_next_airfoils_np"], device=device, batch_size=batch_size)
    c_curr = np.asarray(trajectory["pair_conditions_np"], dtype=np.float32).copy()
    c_next = np.asarray(trajectory["pair_next_conditions_np"], dtype=np.float32).copy()
    if "area_margin" in ACTIVE_CONDITION_NAMES:
        # Use the same AE-visible geometry at training/evaluation time that is
        # available after a generated rollout step.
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

    # Build z_prev: latent from the preceding trajectory step (same case, slice_curr - step_compression).
    # First step of each trajectory has no predecessor → z_prev = z_curr (stationary prior / no momentum).
    pair_case_nums_full = np.asarray(
        trajectory.get("pair_case_nums_np", np.arange(len(z_curr), dtype=np.int64)), dtype=np.int64
    )
    pair_slice_curr_full = np.asarray(trajectory["pair_slice_curr_np"], dtype=np.int64)
    step_compressions_full = np.asarray(step_compressions, dtype=np.int64)
    # Build an O(n) lookup: (case_num, slice_curr) → index into the *full* (pre-keep) z_curr array
    _zprev_lookup: dict[tuple[int, int], int] = {}
    for _i in range(len(z_curr)):
        _key = (int(pair_case_nums_full[_i]), int(pair_slice_curr_full[_i]))
        _zprev_lookup[_key] = _i
    z_prev = z_curr.copy()  # default: z_prev = z_curr (first-step fallback)
    for _i in range(len(z_curr)):
        _prev_slice = int(pair_slice_curr_full[_i]) - int(step_compressions_full[_i])
        _prev_key = (int(pair_case_nums_full[_i]), _prev_slice)
        if _prev_key in _zprev_lookup:
            z_prev[_i] = z_curr[_zprev_lookup[_prev_key]]

    return {
        "z_curr": z_curr[keep],
        "z_next": z_next[keep],
        "z_prev": z_prev[keep],
        "x_curr": np.asarray(trajectory["pair_curr_airfoils_np"][keep], dtype=np.float32),
        "x_next": np.asarray(trajectory["pair_next_airfoils_np"][keep], dtype=np.float32),
        "c_curr": c_curr[keep],
        "c_next": c_next[keep],
        "slice_curr": np.asarray(trajectory["pair_slice_curr_np"][keep], dtype=np.int64),
        "slice_next": np.asarray(trajectory["pair_slice_next_np"][keep], dtype=np.int64),
        "step_compressions": np.asarray(step_compressions, dtype=np.int64)[keep],
        "alpha_curr": trajectory["pair_alpha_np"][keep],
        "alpha_next": trajectory["pair_next_alpha_np"][keep],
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
        build_condition_inputs(split["c_curr"], split["c_next"], split["slice_curr"], split["slice_next"], max_slice, step_compressions_np=split.get("step_compressions")),
        split["alpha_curr"],
        split["alpha_next"],
        z_prev=split.get("z_prev"),  # None → dataset falls back to z_curr (first-step behaviour)
    )
    sampler = None
    if phase_balanced:
        phase_bins = _trajectory_phase_bins(split["c_curr"])
        counts = np.bincount(phase_bins, minlength=4).astype(np.int64)
        weights = np.asarray([1.0 / max(int(counts[b]), 1) for b in phase_bins], dtype=np.float64)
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
        for z_curr, z_next, x_curr_true, x_next_true, c_input, alpha_curr, alpha_next, z_prev_batch in val_loader:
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
                c = c[:take]
                alpha_curr = alpha_curr[:take]
                x_next_true = x_next_true[:take]
                bs = take

            noise_delta = _build_initial_noise(sampler, z_curr, delta_mean, delta_scale, device)
            if AOA_TARGET_MODE == "delta_x0":
                alpha_input = normalize_alpha_tensor(alpha_curr, alpha_mean, alpha_scale)
                terminal_t = torch.full((bs,), sampler.T - 1, device=device, dtype=torch.long)
                delta_norm, _ = unet.infer(noise_delta, alpha_input, c, z_curr, terminal_t, z_prev=z_prev_batch)
            else:
                alpha_input = sampler.noise_std_alpha * torch.randn((bs, 1), device=device)
                delta_norm, _ = _sample_reverse(unet, sampler, noise_delta, alpha_input, c, z_curr, T=sampler.T)
            z_pred_next = predicted_delta_to_z_next(delta_norm, z_curr, delta_mean, delta_scale)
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
            for z_curr, z_next, _, _, c_input, alpha_curr, alpha_next, z_prev_batch in loader:
                if n_done >= max_samples:
                    break
                take = min(int(z_curr.shape[0]), max_samples - n_done)
                z_curr = z_curr[:take].to(device).float()
                z_next = z_next[:take].to(device).float()
                z_prev_batch = z_prev_batch[:take].to(device).float()
                c = c_input[:take].to(device).float()
                alpha_curr = alpha_curr[:take].to(device).float()
                alpha_next = alpha_next[:take].to(device).float()
                delta_raw = z_next - z_curr
                delta_norm = normalize_delta(delta_raw, delta_mean, delta_scale)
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
                model_out, _ = unet(delta_noisy, alpha_model_input.view(take, 1), c, z_curr, t, z_prev=z_prev_batch)
                pred_norm = model_out if PRED_MODE == "x0" else reconstruct_clean_delta(delta_noisy, model_out, t, sampler.schedule_x)
                shuffled_c = c[torch.randperm(take, device=device)] if take > 1 else c
                shuffled_out, _ = unet(delta_noisy, alpha_model_input.view(take, 1), shuffled_c, z_curr, t, z_prev=z_prev_batch)
                shuffled_norm = (
                    shuffled_out
                    if PRED_MODE == "x0"
                    else reconstruct_clean_delta(delta_noisy, shuffled_out, t, sampler.schedule_x)
                )

                z_pred = predicted_delta_to_z_next(pred_norm, z_curr, delta_mean, delta_scale)
                z_shuf = predicted_delta_to_z_next(shuffled_norm, z_curr, delta_mean, delta_scale)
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


def _save_ddm_checkpoint(unet, history, completed_epochs: int) -> None:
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
        },
        stats_tmp,
    )
    state_tmp.replace(DDM_STATE_PATH)
    stats_tmp.replace(DDM_STATS_PATH)


def train_or_load_ddm(bae_model, unet, sampler, train_loader, val_loader, norm_stats, device: str, csv_dir: Path):
    ensure_dir(DDM_CHECKPOINT_DIR)

    #Load if existing checkpoint and set to True
    if LOADING_DDM and DDM_STATE_PATH.exists() and DDM_STATS_PATH.exists():
        print(f"Loading Bezier Model B One-Step DDM checkpoint: {DDM_STATE_PATH}")
        unet.load_state_dict(torch.load(DDM_STATE_PATH, map_location=device))
        stats = torch.load(DDM_STATS_PATH, map_location=device)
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
        f"APPEND_STEP_COMPRESSION={APPEND_STEP_COMPRESSION}, "
        f"AOA_TARGET_MODE={AOA_TARGET_MODE}, "
        f"RAW_CLOSER_LOSS_WEIGHT={RAW_CLOSER_LOSS_WEIGHT}, "
        f"DIRECTION_LOSS_WEIGHT={DIRECTION_LOSS_WEIGHT}, "
        f"LOG_MAG_LOSS_WEIGHT={LOG_MAG_LOSS_WEIGHT}, "
        f"T={sampler.T}, "
        f"beta=[{SAMPLER_CFG['start_x']:.0e}, {SAMPLER_CFG['end_x']:.0e}], "
        f"noise_std_x={SAMPLER_CFG['noise_std_x']}, c_dim={UNET_CFG['c_dim']}, "
        f"conditioning_mode={UNET_CFG.get('conditioning_mode', 'add')}, "
        f"deployable_conditions={active_conditions_are_deployable()}."
    )

    #adam optimizer
    opt = torch.optim.Adam(unet.parameters(), lr=DDM_LR)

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
        "val_pure_terminal_total": [],
        "val_pure_terminal_noise": [],
        "val_pure_terminal_alpha": [],
        "val_pure_terminal_delta_clean": [],
        "val_pure_terminal_closer_loss": [],
        "val_pure_terminal_mag_ratio": [],
        "val_pure_terminal_closer_frac": [],
        "val_pure_terminal_clamp_frac": [],
        "smpl_cos": [],
        "smpl_mag": [],
        "smpl_closer": [],
        "smpl_z_ratio": [],
        "smpl_xy_rmse": [],
        "smpl_decoded_thick": [],
        "smpl_decoded_camber": [],
    }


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
        totals = np.zeros(12, dtype=np.float64)
        n_items = 0
        context = torch.enable_grad() if training else torch.no_grad()
        with context:
            for z_curr, z_next, x_curr_true, x_next_true, c_input, alpha_curr, alpha_next, z_prev_batch in loader:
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
                delta = normalize_delta(delta_raw, delta_mean, delta_scale)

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
                model_out, alpha_model_out = unet(delta_noisy, alpha_model_input.view(bs, 1), c, z_curr, t, z_prev=z_prev_batch)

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
                loss_direction = (1.0 - F.cosine_similarity(delta_pred.flatten(1), delta.flatten(1))).mean()
                total = total + DIRECTION_LOSS_WEIGHT * loss_direction
                _pred_l2 = delta_pred.flatten(1).norm(dim=1)
                _true_l2 = delta.detach().flatten(1).norm(dim=1)
                loss_log_mag = (torch.log((_pred_l2 + 1e-6) / (_true_l2 + 1e-6)).clamp(-5.0, 5.0) ** 2).mean()
                total = total + LOG_MAG_LOSS_WEIGHT * loss_log_mag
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
                        rollout_seed, _ = unet(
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
                            rollout_seed_shuf, _ = unet(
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
                    rollout_pred, _ = unet(
                        rollout_noisy,
                        terminal_alpha_input,
                        rollout_c,
                        rollout_z_curr,
                        rollout_t,
                    )
                    loss_rollout_consistency = F.mse_loss(rollout_pred, delta[rollout_idx])
                    total = total + ROLLOUT_CONSISTENCY_WEIGHT * loss_rollout_consistency
                    if ROLLOUT_CONDITION_PRESERVE_WEIGHT > 0.0 and n_rollout > 1:
                        rollout_pred_shuf, _ = unet(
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
        pure_terminal_val_vals = (
            run_epoch(val_loader, training=False, pure_terminal_fraction=1.0)
            if PURE_TERMINAL_FRACTION > 0.0
            else np.full(12, float("nan"), dtype=np.float64)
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
        for key, value in zip(
            ("val_total", "val_noise", "val_alpha", "val_delta_clean", "val_closer_loss", "val_mag_ratio", "val_closer_frac", "val_clamp_frac"),
            val_vals,
        ):
            history[key].append(float(value))
        history["val_direction_loss"].append(float(val_vals[10]))
        history["val_log_mag_loss"].append(float(val_vals[11]))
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

        smpl = _val_sampling_diagnostic(
            bae_model, unet, sampler, val_loader, delta_mean, delta_scale, alpha_mean, alpha_scale, device,
            max_samples=DDM_DIAG_SAMPLE_BATCH,
            every_epoch=epoch % DDM_DIAG_SAMPLE_EVERY == 0 or epoch == 1 or epoch == DDM_TRAIN_EPOCHS,
        )
        for key in ("smpl_cos", "smpl_mag", "smpl_closer", "smpl_z_ratio", "smpl_xy_rmse", "smpl_decoded_thick", "smpl_decoded_camber"):
            history[key].append(float(smpl.get(key, float("nan"))))
        print(
            f"DDM[{epoch}] train={train_vals[0]:.2e}, val={val_vals[0]:.2e}, "
            f"noise={val_vals[1]:.2e}, alpha={val_vals[2]:.2e}, "
            f"delta={val_vals[3]:.2e}, closs={val_vals[4]:.2e}, mag={val_vals[5]:.2f}, "
            f"closer={val_vals[6]:.3f}, clamp={val_vals[7]:.3f}, dir={val_vals[10]:.3f}, logmag={val_vals[11]:.3f}"
        )
        if PURE_TERMINAL_FRACTION > 0.0:
            print(
                f"  PURE_TERMINAL[{epoch}] loss={pure_terminal_val_vals[0]:.2e}, "
                f"delta={pure_terminal_val_vals[3]:.2e}, mag={pure_terminal_val_vals[5]:.2f}, "
                f"closer={pure_terminal_val_vals[6]:.3f}, clamp={pure_terminal_val_vals[7]:.3f}"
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

    pd.DataFrame(history).to_csv(csv_dir / "training_history_bezier_model_b_onestep.csv", index=False)
    return unet, history, False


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
    if aoa_sampling_mode not in {"same", "reverse_chain"}:
        raise ValueError(f"Unknown rollout aoa_sampling_mode '{aoa_sampling_mode}'.")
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
    max_slice = int(norm_stats.get("max_slice", 1))

    delta_mean = torch.from_numpy(norm_stats["delta_mean"]).to(device)
    delta_scale = torch.from_numpy(norm_stats["delta_scale"]).to(device)
    alpha_mean = norm_stats["alpha_mean"]
    alpha_scale = norm_stats["alpha_scale"]
    alpha_mean_t = torch.from_numpy(np.asarray(alpha_mean, dtype=np.float32)).to(device).view(1, 1)
    alpha_scale_t = torch.from_numpy(np.asarray(alpha_scale, dtype=np.float32)).to(device).view(1, 1)
    alpha_delta_mean_t = torch.from_numpy(np.asarray(norm_stats["alpha_delta_mean"], dtype=np.float32)).to(device).view(1, 1)
    alpha_delta_scale_t = torch.from_numpy(np.asarray(norm_stats["alpha_delta_scale"], dtype=np.float32)).to(device).view(1, 1)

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
            z_prev_active = z_prev_state.index_select(0, active_tensor_idx)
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
                )
            elif geometry_sampling_mode == "bootstrap_ddim_x0":
                # Phase 1: rough estimate via single forward pass at t=T-1
                terminal_t = torch.full((len(active_idx),), sampler.T - 1, device=device, dtype=torch.long)
                seed_delta_norm, geometry_alpha_pred = unet.infer(noise_delta, alpha_input, c, z_active, terminal_t, z_prev=z_prev_active)
                # Phase 2: re-noise to ddim_start_t, then refine with DDIM chain
                start_t_tensor = torch.full((len(active_idx),), int(ddim_start_t), device=device, dtype=torch.long)
                bootstrap_noisy, _ = sampler.schedule_x.forward_diffusion_sample(
                    seed_delta_norm, start_t_tensor, device=device, noise_std=sampler.noise_std_x,
                )
                delta_norm, geometry_alpha_pred = _sample_ddim_x0(
                    unet, sampler, bootstrap_noisy, alpha_input, c, z_active,
                    num_steps=int(ddim_steps), start_t=int(ddim_start_t),
                )
            else:
                terminal_t = torch.full((len(active_idx),), sampler.T - 1, device=device, dtype=torch.long)
                delta_norm, geometry_alpha_pred = unet.infer(noise_delta, alpha_input, c, z_active, terminal_t, z_prev=z_prev_active)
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
            z_next_base = predicted_delta_to_z_next(delta_norm, z_active, delta_mean, delta_scale)
            z_next_active = z_active + float(geometry_delta_gain) * (z_next_base - z_active)
            # Update z_prev_state to current z_active *before* the move (trajectory momentum)
            z_prev_state[active_tensor_idx] = z_active
            z[active_tensor_idx] = z_next_active
            if AOA_TARGET_MODE == "delta_x0":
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
    if plot_dir is not None:
        plot_true_vs_generated(init_xy_r, target_xy_r, gen_xy_r, alpha_true, gen_alpha_valid, plot_dir)
    return metrics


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
        sampler_specs = (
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
    print("  sampler                   xy_rmse  close_xy  latent_mse  close_z  thick_gen  camber_gen  AoA_MAE")
    print("  ------------------------------------------------------------------------------------------------")
    for label, metrics in audit.get("rows_by_sampler", {}).items():
        stats = metrics.get("airfoil_statistics_generated_vs_true", {})
        aoa_label = f"{metrics['aoa_mae']:.4f}" if metrics.get("aoa_available", False) else "n/a"
        print(
            f"  {label:<24} {metrics['xy_rmse']:>8.4f}  {metrics['xy_closer_frac_raw_data']:>8.2f}  "
            f"{metrics['latent_mse']:>10.4e}  {metrics['latent_closer_frac']:>7.2f}  "
            f"{stats.get('max_thickness_generated', float('nan')):>9.4f}  "
            f"{stats.get('max_camber_abs_generated', float('nan')):>10.4f}  {aoa_label:>7}"
        )
    if AOA_TARGET_MODE == "delta_x0":
        print("  AoA_MAE measures accumulated predicted delta_alpha; DDIM keeps observed alpha_curr as context.")
    else:
        print("  Select geometry from geometry metrics; use the hybrid row only to assess whether reverse-chain AoA is usable.")
    print("=== end generated multi-step rollout sampler sweep ===\n")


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
    sc_array = trajectory.get("pair_step_compressions_np")
    sc_for_pairs = None if sc_array is None else np.asarray(sc_array)[pair_indices]
    c_np = build_condition_inputs(
        trajectory["pair_conditions_np"][pair_indices],
        trajectory["pair_next_conditions_np"][pair_indices],
        trajectory["pair_slice_curr_np"][pair_indices],
        trajectory["pair_slice_next_np"][pair_indices],
        max_slice=max_slice,
        step_compressions_np=sc_for_pairs,
    )

    with torch.no_grad():
        z_curr = torch.from_numpy(z_curr_np).to(device).float()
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
            delta_norm, alpha_model_out = unet.infer(noise_delta, alpha_input, c, z_curr, terminal_t)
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
            )
        elif sampling_mode == "bootstrap_ddim_x0":
            if PRED_MODE != "x0":
                raise ValueError("bootstrap_ddim_x0 sampling is only defined for PRED_MODE='x0'.")
            if ddim_steps is None or ddim_start_t is None:
                raise ValueError("ddim_steps and ddim_start_t are required for sampling_mode='bootstrap_ddim_x0'.")
            terminal_t = torch.full((len(pair_indices),), sampler.T - 1, device=device, dtype=torch.long)
            seed_delta_norm, _ = unet.infer(noise_delta, alpha_input, c, z_curr, terminal_t)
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
            )
        elif sampling_mode == "teacher_forced_ddim_x0":
            if PRED_MODE != "x0":
                raise ValueError("teacher_forced_ddim_x0 sampling is only defined for PRED_MODE='x0'.")
            if ddim_steps is None or ddim_start_t is None:
                raise ValueError("ddim_steps and ddim_start_t are required for sampling_mode='teacher_forced_ddim_x0'.")
            z_next = torch.from_numpy(z_next_np).to(device).float()
            true_delta_norm = normalize_delta(z_next - z_curr, delta_mean, delta_scale)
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
            )
        else:
            raise ValueError(f"Unknown sampling_mode '{sampling_mode}'.")
        z_gen_base = predicted_delta_to_z_next(delta_norm, z_curr, delta_mean, delta_scale)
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
        "delta_norm_l2_ratio_per": delta_norm_l2_ratio_per,
        "delta_raw_l2_ratio_per": delta_raw_l2_ratio_per,
        "delta_cosine_per": delta_cosine_raw_per,
        "delta_cosine_raw_per": delta_cosine_raw_per,
        "delta_cosine_norm_per": delta_cosine_norm_per,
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
    sampling_modes = sorted(set(df["sampling_mode"].astype(str))) if "sampling_mode" in df else ["reverse_chain"]
    sampling_mode = sampling_modes[0] if len(sampling_modes) == 1 else ",".join(sampling_modes)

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
        return unet.infer(noise, alpha_noise, c_tensor, z_curr, terminal_t)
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
    condition_names = list(ACTIVE_CONDITION_NAMES)
    if APPEND_STEP_COMPRESSION:
        condition_names.append("step_compression")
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


def run_condition_signal_audit(train_split, test_split, norm_stats, max_slice: int):
    """Measure whether conditions contain predictive signal beyond z_curr for delta_z."""

    def _target_delta_norm(split):
        delta_raw = np.asarray(split["z_next"], dtype=np.float32) - np.asarray(split["z_curr"], dtype=np.float32)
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
        )

    def _raw_condition_input(split):
        raw_curr = np.asarray(split["c_curr"], dtype=np.float32)[:, np.asarray(ACTIVE_CONDITION_INDICES, dtype=np.int64)]
        if not APPEND_STEP_COMPRESSION:
            return raw_curr.astype(np.float32)
        n_rows = raw_curr.shape[0]
        if split.get("step_compressions") is None:
            sc_values = np.full((n_rows, 1), float(STEP_COMPRESSION), dtype=np.float32)
        else:
            sc_values = np.asarray(split["step_compressions"], dtype=np.float32).reshape(-1, 1)
            if sc_values.shape[0] != n_rows:
                sc_values = np.full((n_rows, 1), float(STEP_COMPRESSION), dtype=np.float32)
        return np.concatenate([raw_curr, sc_values], axis=1).astype(np.float32)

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
    condition_names = list(ACTIVE_CONDITION_NAMES)
    if APPEND_STEP_COMPRESSION:
        condition_names.append("step_compression")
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


def _airfoil_rmse(xy_a, xy_b) -> float:
    a = renorm_airfoil(np.asarray(xy_a, dtype=np.float32))
    b = renorm_airfoil(np.asarray(xy_b, dtype=np.float32))
    if a is None or b is None or a.shape != b.shape:
        return float("nan")
    return float(np.sqrt(np.mean((a - b) ** 2)))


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


def _sample_reverse(model, sampler, noise_x, noise_alpha, c, z_curr, T=None):
    """Wraps sampler.sample_airfoil to optionally drop the per-step noise injection.

    When DETERMINISTIC_SAMPLING is True we pass t_mask=0.0 to every sample_timestep call,
    which zeros out the `sqrt(posterior_variance) * noise_std * randn` term at every step
    of the reverse chain. This filters out the cumulative mini-noise (30 random vectors
    over T=30 steps) that becomes the model's noise floor at inference.
    """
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
):
    """Deterministic DDIM geometry sample from the supplied delta state.

    The network remains an x0-predicting DDM. With the default start_t this
    is the pure terminal-prior audit; other start times support deployable
    intermediate-state probes without introducing a direct/residual model.

    If return_snapshots=True, also returns a dict {timestep: x_tensor} capturing
    the noisy state x at the start, middle, and later positions of the DDIM chain.
    """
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
            x0_pred, alpha_eps = model.infer(x, alpha_input, c, z_curr, t)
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
    if return_snapshots:
        return x0_pred, torch.full_like(alpha, float("nan")), snapshots
    return x0_pred, torch.full_like(alpha, float("nan"))


def _build_initial_noise(sampler, z_curr_t, target_mean_t, target_scale_t, device, generator: torch.Generator | None = None):
    """Build the starting state for the reverse diffusion chain over normalized deltas."""
    shape = z_curr_t.shape
    if generator is None:
        eps = torch.randn(shape, device=device)
    else:
        eps = torch.randn(shape, generator=generator, device=device)
    return sampler.noise_std_x * eps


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


def plot_step_chain(
    bae_model,
    unet,
    sampler,
    trajectory,
    norm_stats,
    device: str,
    plot_dir: Path,
    case_num: int | None = None,
    step_indices=(0, 5, 10),
    forward_steps=None,
    reverse_steps=None,
    filename: str = "chainplot_training.png",
):
    """Latent debug chain: AE current | forward t=... | reverse t=... | AE generated | AE target.

    One row per optimizer step in `step_indices` (default first 3). Default forward/reverse
    timestep lists are auto-scaled to sampler.T. The reverse chain starts from a noised true
    delta and is therefore a denoising diagnostic, not real inference.
    """
    ensure_dir(plot_dir)
    if len(trajectory["pair_curr_airfoils_np"]) == 0:
        return None

    step_indices = tuple(step_indices)[:3]
    if not step_indices:
        return None

    T = int(sampler.T)
    if forward_steps is None:
        forward_steps = (0, T // 3, 2 * T // 3, T - 1)
    if reverse_steps is None:
        reverse_steps = (T - 1, 2 * T // 3, T // 3)
    fwd_list = _resolve_chain_step_list(forward_steps, T)
    rev_list = _resolve_chain_step_list(reverse_steps, T)

    delta_mean_t = torch.from_numpy(norm_stats["delta_mean"]).to(device)
    delta_scale_t = torch.from_numpy(norm_stats["delta_scale"]).to(device)
    max_slice = int(np.max(trajectory.get("pair_slice_next_np", trajectory.get("pair_slice_curr_np", np.asarray([1], dtype=np.int64)))))

    n_cols = 1 + len(fwd_list) + len(rev_list) + 2
    n_rows = len(step_indices)
    fig, ax = plt.subplots(n_rows, n_cols, figsize=(2.4 * n_cols, 2.6 * n_rows))
    if n_rows == 1:
        ax = np.asarray(ax).reshape(1, n_cols)

    unet.eval()
    bae_model.eval()
    chain_index_rows = []
    old_auto_batch = getattr(bae_model, "auto_batch", False)
    if hasattr(bae_model, "change_auto_batch"):
        bae_model.change_auto_batch(True)
    try:
        for row_idx, step_idx in enumerate(step_indices):
            pair_idx = _find_pair_index_for_step(trajectory, step_idx, case_num=case_num)
            curr_xy_np = np.asarray(trajectory["pair_curr_airfoils_np"][pair_idx:pair_idx + 1], dtype=np.float32)
            next_xy_np = np.asarray(trajectory["pair_next_airfoils_np"][pair_idx:pair_idx + 1], dtype=np.float32)
            sc_arr_cp = trajectory.get("pair_step_compressions_np")
            sc_cp = None if sc_arr_cp is None else np.asarray(sc_arr_cp)[pair_idx:pair_idx + 1]
            c_np = build_condition_inputs(
                trajectory["pair_conditions_np"][pair_idx:pair_idx + 1],
                trajectory["pair_next_conditions_np"][pair_idx:pair_idx + 1],
                trajectory["pair_slice_curr_np"][pair_idx:pair_idx + 1],
                trajectory["pair_slice_next_np"][pair_idx:pair_idx + 1],
                max_slice=max_slice,
                step_compressions_np=sc_cp,
            )
            c = torch.from_numpy(c_np).to(device).float()
            slice_curr_actual = int(np.asarray(trajectory["pair_slice_curr_np"])[pair_idx])
            slice_next_actual = int(np.asarray(trajectory["pair_slice_next_np"])[pair_idx])

            with torch.no_grad():
                z_curr_np = encode_airfoils(bae_model, curr_xy_np, device=device)
                z_next_np = encode_airfoils(bae_model, next_xy_np, device=device)
                z_curr = torch.from_numpy(z_curr_np).to(device).float()
                z_next = torch.from_numpy(z_next_np).to(device).float()
                reference_xys = decode_latents(
                    bae_model, np.concatenate([z_curr_np, z_next_np], axis=0), device=device
                )
                curr_ae_xy = reference_xys[0]
                target_ae_xy = reference_xys[1]
                target_true_norm = normalize_delta(true_delta_from_z(z_curr, z_next), delta_mean_t, delta_scale_t)

                fwd_xys = {}
                fwd_noisy_targets = {}
                for t_value in fwd_list:
                    if int(t_value) == 0:
                        noisy_target = target_true_norm.detach().clone()
                    else:
                        t = torch.tensor([t_value], device=device, dtype=torch.long)
                        noisy_target, _ = sampler.schedule_x.forward_diffusion_sample(
                            target_true_norm, t, device=device, noise_std=sampler.noise_std_x,
                        )
                    fwd_noisy_targets[int(t_value)] = noisy_target.detach().clone()
                    z_noisy = predicted_delta_to_z_next(noisy_target, z_curr, delta_mean_t, delta_scale_t)
                    fwd_xys[t_value] = decode_latents(bae_model, z_noisy.detach().cpu().numpy(), device=device)[0]

                # Chain-plot debug mode: start reverse from q(delta_T | true_delta_0), so
                # fwd t=T-1 and rev t=T-1 show the same noise level and the plot visualizes
                # denoising of delta_z. Real inference cannot use this true-delta start.
                start_t = T - 1
                if start_t not in fwd_noisy_targets:
                    t = torch.tensor([start_t], device=device, dtype=torch.long)
                    fwd_noisy_targets[start_t], _ = sampler.schedule_x.forward_diffusion_sample(
                        target_true_norm, t, device=device, noise_std=sampler.noise_std_x,
                    )
                inference_init = fwd_noisy_targets[start_t]
                pred_norm, _, snapshots = _sample_chain_snapshots(
                    unet=unet, sampler=sampler, c=c, z_curr=z_curr,
                    requested_steps=rev_list, device=device,
                    start_from=inference_init, init_noise_std=0.0,
                )
                z_gen = predicted_delta_to_z_next(pred_norm, z_curr, delta_mean_t, delta_scale_t)
                gen_xy = decode_latents(bae_model, z_gen.detach().cpu().numpy(), device=device)
                delta_true_raw = z_next - z_curr
                delta_pred_raw = z_gen - z_curr
                latent_mse = torch.mean((z_gen - z_next) ** 2).item()
                deltazmse = torch.mean((delta_pred_raw - delta_true_raw) ** 2).item()
                real_start = _build_initial_noise(sampler, z_curr, delta_mean_t, delta_scale_t, device)
                real_alpha_start = sampler.noise_std_alpha * torch.randn((1, 1), device=device)
                real_pred_norm, _ = _sample_reverse(
                    unet, sampler, real_start, real_alpha_start, c, z_curr, T=sampler.T
                )
                real_z_gen = predicted_delta_to_z_next(real_pred_norm, z_curr, delta_mean_t, delta_scale_t)
                real_delta_pred_raw = real_z_gen - z_curr
                real_latent_mse = torch.mean((real_z_gen - z_next) ** 2).item()
                real_deltazmse = torch.mean((real_delta_pred_raw - delta_true_raw) ** 2).item()
                target_delta_clamp_frac = (
                    ((target_true_norm <= 0.0) | (target_true_norm >= 1.0)).float().mean().item()
                )
                chain_index_rows.append(
                    {
                        "row_index": int(row_idx),
                        "case_num": None if case_num is None else int(case_num),
                        "pair_index": int(pair_idx),
                        "step_curr": int(slice_curr_actual),
                        "step_next": int(slice_next_actual),
                        "current_plot_source": "AE decode(encode(pair_curr_airfoils_np[pair_index]))",
                        "generated_plot_source": "AE decode(z_curr + predicted_delta)",
                        "target_plot_source": "AE decode(encode(pair_next_airfoils_np[pair_index]))",
                        "generated_label": f"AE generated x_{slice_next_actual}",
                        "target_label": f"AE target x_{slice_next_actual}",
                        "raw_current_to_ae_current_rmse": _airfoil_rmse(curr_xy_np[0], curr_ae_xy),
                        "raw_target_to_ae_target_rmse": _airfoil_rmse(next_xy_np[0], target_ae_xy),
                        "fwd_t0_to_ae_target_rmse": (
                            _airfoil_rmse(fwd_xys[0], target_ae_xy) if 0 in fwd_xys else float("nan")
                        ),
                        "target_delta_norm_clamp_frac": float(target_delta_clamp_frac),
                        "visible_chain_start_mode": "debug_forward_noised_true_delta",
                        "latent_mse": float(latent_mse),
                        "deltazmse": float(deltazmse),
                        "real_inference_start_mode": "random_delta_noise",
                        "real_inference_latent_mse": float(real_latent_mse),
                        "real_inference_deltazmse": float(real_deltazmse),
                    }
                )

                rev_xys = {}
                for t_value in rev_list:
                    snap = snapshots.get(int(t_value))
                    if snap is None:
                        rev_xys[t_value] = None
                        continue
                    z_snap = predicted_delta_to_z_next(snap["delta"], z_curr, delta_mean_t, delta_scale_t)
                    rev_xys[t_value] = decode_latents(bae_model, z_snap.detach().cpu().numpy(), device=device)[0]

            columns = [(f"AE current x_{slice_curr_actual}", renorm_airfoil(curr_ae_xy), "black")]
            for t_value in fwd_list:
                fwd_label = "model target t=0" if int(t_value) == 0 else f"fwd t={t_value}"
                columns.append((fwd_label, renorm_airfoil(fwd_xys[t_value]), "#9467bd"))
            for t_value in rev_list:
                xy = rev_xys[t_value]
                rev_label = f"rev start t={t_value}" if int(t_value) == sampler.T - 1 else f"rev t={t_value}"
                columns.append((rev_label, renorm_airfoil(xy) if xy is not None else None, "#9467bd"))
            columns.append((f"AE generated x_{slice_next_actual}", renorm_airfoil(gen_xy[0]), "#9467bd"))
            columns.append((f"AE target x_{slice_next_actual}", renorm_airfoil(target_ae_xy), "black"))

            for col_idx, (title, xy, color) in enumerate(columns):
                axis = ax[row_idx, col_idx]
                if xy is not None:
                    axis.plot(xy[0], xy[1], color=color, linewidth=1.4)
                axis.set_title(title, fontsize=9)
                axis.set_aspect("equal", adjustable="box")
                axis.axis("off")
    finally:
        if hasattr(bae_model, "change_auto_batch"):
            bae_model.change_auto_batch(old_auto_batch)

    fig.suptitle(
        f"Latent debug chain from q(true delta), not inference | {RUN_VARIANT_TAG} | case {case_num}",
        fontsize=10,
    )
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.95))
    out_path = plot_dir / filename
    plt.savefig(out_path, dpi=200)
    plt.close(fig)
    chain_index_path = plot_dir / "chainplot_index_training.json"
    save_json(
        {
            "metric_definition": (
                "Per visible chain-plot row. latent_mse and deltazmse measure the plotted debug "
                "denoising chain, which starts from q(true_delta_z, T-1). real_inference_* uses "
                "the actual random-delta-noise start used by normal one-step evaluation."
            ),
            "run_variant_tag": RUN_VARIANT_TAG,
            "visible_airfoil_space": (
                "AE-decoded latent geometry. Current, intermediate, generated, and target panels "
                "are all decoded from latent values; raw-data reconstruction RMSE is recorded per row."
            ),
            "plot": str(out_path.name),
            "rows": chain_index_rows,
        },
        chain_index_path,
    )
    return out_path


def plot_step_chain_inference(
    bae_model,
    unet,
    sampler,
    trajectory,
    norm_stats,
    device: str,
    plot_dir: Path,
    case_num: int | None = None,
    step_indices=(0, 5, 10),
    reverse_steps=None,
    forward_steps=None,
    ddim_steps=None,
    filename: str = "chainplot_inference.png",
):
    """Real inference chain in AE-decoded latent geometry: random prior -> generated next."""
    ensure_dir(plot_dir)
    if len(trajectory["pair_curr_airfoils_np"]) == 0:
        return None

    step_indices = tuple(step_indices)[:3]
    if not step_indices:
        return None

    T = int(sampler.T)
    if forward_steps is None:
        forward_steps = (0, T // 4, T // 2, T - 1)
    fwd_list = _resolve_chain_step_list(forward_steps, T)

    delta_mean_t = torch.from_numpy(norm_stats["delta_mean"]).to(device)
    delta_scale_t = torch.from_numpy(norm_stats["delta_scale"]).to(device)
    max_slice = int(np.max(trajectory.get("pair_slice_next_np", trajectory.get("pair_slice_curr_np", np.asarray([1], dtype=np.int64)))))

    if AOA_TARGET_MODE == "delta_x0":
        # DDIM iterative chain: initial | fwd... | noise_start | [empty×2] | generated_ddim | target
        if ddim_steps is None:
            ddim_steps = ROLLOUT_DDIM_CANDIDATE_STEPS
        ddim_steps = int(ddim_steps)
        alpha_mean_t = torch.from_numpy(np.asarray(norm_stats["alpha_mean"], dtype=np.float32)).to(device).view(1, 1)
        alpha_scale_t = torch.from_numpy(np.asarray(norm_stats["alpha_scale"], dtype=np.float32)).to(device).view(1, 1)
        # Layout mirrors plot_step_chain:
        # initial | fwd×4 | rev_start | rev_mid | rev_later | generated | target  (10 cols)
        n_rev = 3
        n_cols_d = 1 + len(fwd_list) + n_rev + 2
        n_rows = len(step_indices)
        fig, ax = plt.subplots(n_rows, n_cols_d, figsize=(2.4 * n_cols_d, 2.6 * n_rows))
        if n_rows == 1:
            ax = np.asarray(ax).reshape(1, n_cols_d)
        inference_index_rows = []
        unet.eval()
        bae_model.eval()
        old_auto_batch = getattr(bae_model, "auto_batch", False)
        if hasattr(bae_model, "change_auto_batch"):
            bae_model.change_auto_batch(True)
        try:
            for row_idx, step_idx in enumerate(step_indices):
                pair_idx = _find_pair_index_for_step(trajectory, step_idx, case_num=case_num)
                curr_xy_np = np.asarray(trajectory["pair_curr_airfoils_np"][pair_idx:pair_idx + 1], dtype=np.float32)
                next_xy_np = np.asarray(trajectory["pair_next_airfoils_np"][pair_idx:pair_idx + 1], dtype=np.float32)
                sc_arr_cp = trajectory.get("pair_step_compressions_np")
                sc_cp = None if sc_arr_cp is None else np.asarray(sc_arr_cp)[pair_idx:pair_idx + 1]
                c_np = build_condition_inputs(
                    trajectory["pair_conditions_np"][pair_idx:pair_idx + 1],
                    trajectory["pair_next_conditions_np"][pair_idx:pair_idx + 1],
                    trajectory["pair_slice_curr_np"][pair_idx:pair_idx + 1],
                    trajectory["pair_slice_next_np"][pair_idx:pair_idx + 1],
                    max_slice=max_slice,
                    step_compressions_np=sc_cp,
                )
                c = torch.from_numpy(c_np).to(device).float()
                slice_curr_actual = int(np.asarray(trajectory["pair_slice_curr_np"])[pair_idx])
                slice_next_actual = int(np.asarray(trajectory["pair_slice_next_np"])[pair_idx])
                alpha_curr_raw = torch.from_numpy(
                    np.asarray(trajectory["pair_alpha_np"][pair_idx:pair_idx + 1], dtype=np.float32).reshape(1, 1)
                ).to(device)
                alpha_input_d = normalize_alpha_tensor(alpha_curr_raw, alpha_mean_t, alpha_scale_t)
                with torch.no_grad():
                    z_curr_np = encode_airfoils(bae_model, curr_xy_np, device=device)
                    z_next_np = encode_airfoils(bae_model, next_xy_np, device=device)
                    z_curr = torch.from_numpy(z_curr_np).to(device).float()
                    z_next = torch.from_numpy(z_next_np).to(device).float()
                    reference_xys = decode_latents(bae_model, np.concatenate([z_curr_np, z_next_np], axis=0), device=device)
                    curr_ae_xy = reference_xys[0]
                    target_ae_xy = reference_xys[1]
                    delta_true_norm = normalize_delta(true_delta_from_z(z_curr, z_next), delta_mean_t, delta_scale_t)
                    fwd_xys = {}
                    for t_value in fwd_list:
                        if int(t_value) == 0:
                            noisy_delta = delta_true_norm.detach().clone()
                        else:
                            t_ten = torch.tensor([t_value], device=device, dtype=torch.long)
                            noisy_delta, _ = sampler.schedule_x.forward_diffusion_sample(
                                delta_true_norm, t_ten, device=device, noise_std=sampler.noise_std_x,
                            )
                        z_noisy = predicted_delta_to_z_next(noisy_delta, z_curr, delta_mean_t, delta_scale_t)
                        fwd_xys[t_value] = decode_latents(bae_model, z_noisy.detach().cpu().numpy(), device=device)[0]
                    noise_delta = _build_initial_noise(sampler, z_curr, delta_mean_t, delta_scale_t, device)
                    # Run DDIM and capture intermediate x snapshots (start, 1/3, 2/3 of chain)
                    ddim_pred_norm, _, ddim_snapshots = _sample_ddim_x0(
                        unet, sampler, noise_delta, alpha_input_d, c, z_curr,
                        num_steps=ddim_steps, return_snapshots=True,
                    )
                    # Decode snapshots: noisy delta state at those timesteps
                    rev_t_list = sorted(ddim_snapshots.keys(), reverse=True)  # high t → low t
                    rev_xys = {}
                    for t_val in rev_t_list:
                        snap_x = ddim_snapshots[t_val]
                        z_snap = predicted_delta_to_z_next(snap_x, z_curr, delta_mean_t, delta_scale_t)
                        rev_xys[t_val] = decode_latents(bae_model, z_snap.detach().cpu().numpy(), device=device)[0]
                    z_gen = predicted_delta_to_z_next(ddim_pred_norm, z_curr, delta_mean_t, delta_scale_t)
                    gen_xy = decode_latents(bae_model, z_gen.detach().cpu().numpy(), device=device)
                    delta_true_raw = z_next - z_curr
                    delta_pred_raw = z_gen - z_curr
                    latent_mse = torch.mean((z_gen - z_next) ** 2).item()
                    deltazmse = torch.mean((delta_pred_raw - delta_true_raw) ** 2).item()
                    pred_delta_l2 = torch.linalg.vector_norm(delta_pred_raw.flatten(1), dim=1)
                    true_delta_l2 = torch.linalg.vector_norm(delta_true_raw.flatten(1), dim=1)
                    delta_cosine = torch.sum(
                        delta_pred_raw.flatten(1) * delta_true_raw.flatten(1), dim=1
                    ) / torch.clamp(pred_delta_l2 * true_delta_l2, min=1e-12)
                    pred_clamp_frac = ((ddim_pred_norm < 0.0) | (ddim_pred_norm > 1.0)).float().mean().item()
                    inference_index_rows.append({
                        "row_index": int(row_idx),
                        "case_num": None if case_num is None else int(case_num),
                        "pair_index": int(pair_idx),
                        "step_curr": int(slice_curr_actual),
                        "step_next": int(slice_next_actual),
                        "inference_mode": f"ddim_x0_{ddim_steps}steps",
                        "rev_snapshot_timesteps": rev_t_list,
                        "latent_mse": float(latent_mse),
                        "deltazmse": float(deltazmse),
                        "true_delta_raw_l2": float(true_delta_l2.item()),
                        "pred_delta_raw_l2": float(pred_delta_l2.item()),
                        "delta_raw_l2_ratio": float((pred_delta_l2 / torch.clamp(true_delta_l2, min=1e-12)).item()),
                        "delta_cosine": float(delta_cosine.item()),
                        "pred_norm_clamp_frac": float(pred_clamp_frac),
                    })
                columns = [(f"AE current x_{slice_curr_actual}", renorm_airfoil(curr_ae_xy), "black")]
                for t_value in fwd_list:
                    fwd_label = "delta t=0" if int(t_value) == 0 else f"fwd t={t_value}"
                    columns.append((fwd_label, renorm_airfoil(fwd_xys[t_value]), "#2ca02c"))
                for t_val in rev_t_list:
                    rev_label = f"rev start t={t_val}" if t_val == max(rev_t_list) else f"rev t={t_val}"
                    columns.append((rev_label, renorm_airfoil(rev_xys[t_val]), "#9467bd"))
                columns.append((f"ddim_{ddim_steps}s x_{slice_next_actual}", renorm_airfoil(gen_xy[0]), "#9467bd"))
                columns.append((f"target x_{slice_next_actual}", renorm_airfoil(target_ae_xy), "black"))
                for col_idx, (title, xy, color) in enumerate(columns):
                    axis = ax[row_idx, col_idx]
                    if xy is not None:
                        axis.plot(xy[0], xy[1], color=color, linewidth=1.4)
                    axis.set_title(title, fontsize=9)
                    axis.set_aspect("equal", adjustable="box")
                    axis.axis("off")
        finally:
            if hasattr(bae_model, "change_auto_batch"):
                bae_model.change_auto_batch(old_auto_batch)
        fig.suptitle(f"DDIM reverse diffusion ({ddim_steps} steps) | {RUN_VARIANT_TAG} | case {case_num}", fontsize=10)
        fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.95))
        out_path = plot_dir / filename
        plt.savefig(out_path, dpi=200)
        plt.close(fig)
        save_json(
            {
                "metric_definition": f"DDIM iterative chain ({ddim_steps} steps). Green=fwd diffusion of true delta; red=DDIM noise start; purple=generated.",
                "run_variant_tag": RUN_VARIANT_TAG,
                "ddim_steps": ddim_steps,
                "plot": str(out_path.name),
                "rows": inference_index_rows,
            },
            plot_dir / "chainplot_inference_index.json",
        )
        return out_path

    if reverse_steps is None:
        reverse_steps = (T - 1, 2 * T // 3, T // 3)
    rev_list = _resolve_chain_step_list(reverse_steps, T)

    n_cols = 1 + len(rev_list) + 2
    n_rows = len(step_indices)
    fig, ax = plt.subplots(n_rows, n_cols, figsize=(2.4 * n_cols, 2.6 * n_rows))
    if n_rows == 1:
        ax = np.asarray(ax).reshape(1, n_cols)

    inference_index_rows = []
    unet.eval()
    bae_model.eval()
    old_auto_batch = getattr(bae_model, "auto_batch", False)
    if hasattr(bae_model, "change_auto_batch"):
        bae_model.change_auto_batch(True)
    try:
        for row_idx, step_idx in enumerate(step_indices):
            pair_idx = _find_pair_index_for_step(trajectory, step_idx, case_num=case_num)
            curr_xy_np = np.asarray(trajectory["pair_curr_airfoils_np"][pair_idx:pair_idx + 1], dtype=np.float32)
            next_xy_np = np.asarray(trajectory["pair_next_airfoils_np"][pair_idx:pair_idx + 1], dtype=np.float32)
            sc_arr_cp = trajectory.get("pair_step_compressions_np")
            sc_cp = None if sc_arr_cp is None else np.asarray(sc_arr_cp)[pair_idx:pair_idx + 1]
            c_np = build_condition_inputs(
                trajectory["pair_conditions_np"][pair_idx:pair_idx + 1],
                trajectory["pair_next_conditions_np"][pair_idx:pair_idx + 1],
                trajectory["pair_slice_curr_np"][pair_idx:pair_idx + 1],
                trajectory["pair_slice_next_np"][pair_idx:pair_idx + 1],
                max_slice=max_slice,
                step_compressions_np=sc_cp,
            )
            c = torch.from_numpy(c_np).to(device).float()
            slice_curr_actual = int(np.asarray(trajectory["pair_slice_curr_np"])[pair_idx])
            slice_next_actual = int(np.asarray(trajectory["pair_slice_next_np"])[pair_idx])

            with torch.no_grad():
                z_curr_np = encode_airfoils(bae_model, curr_xy_np, device=device)
                z_next_np = encode_airfoils(bae_model, next_xy_np, device=device)
                z_curr = torch.from_numpy(z_curr_np).to(device).float()
                z_next = torch.from_numpy(z_next_np).to(device).float()
                reference_xys = decode_latents(
                    bae_model, np.concatenate([z_curr_np, z_next_np], axis=0), device=device
                )
                curr_ae_xy = reference_xys[0]
                target_ae_xy = reference_xys[1]
                start_delta = _build_initial_noise(sampler, z_curr, delta_mean_t, delta_scale_t, device)
                pred_norm, _, snapshots = _sample_chain_snapshots(
                    unet=unet,
                    sampler=sampler,
                    c=c,
                    z_curr=z_curr,
                    requested_steps=rev_list,
                    device=device,
                    start_from=start_delta,
                    init_noise_std=0.0,
                )
                z_gen = predicted_delta_to_z_next(pred_norm, z_curr, delta_mean_t, delta_scale_t)
                gen_xy = decode_latents(bae_model, z_gen.detach().cpu().numpy(), device=device)
                delta_true_raw = z_next - z_curr
                delta_pred_raw = z_gen - z_curr
                true_delta_l2 = torch.linalg.vector_norm(delta_true_raw.flatten(1), dim=1)
                pred_delta_l2 = torch.linalg.vector_norm(delta_pred_raw.flatten(1), dim=1)
                delta_raw_l2_ratio = pred_delta_l2 / torch.clamp(true_delta_l2, min=1e-12)
                delta_cosine = torch.sum(
                    delta_pred_raw.flatten(1) * delta_true_raw.flatten(1), dim=1
                ) / torch.clamp(pred_delta_l2 * true_delta_l2, min=1e-12)
                latent_mse = torch.mean((z_gen - z_next) ** 2).item()
                deltazmse = torch.mean((delta_pred_raw - delta_true_raw) ** 2).item()
                pred_clamp_frac = ((pred_norm < 0.0) | (pred_norm > 1.0)).float().mean().item()

                rev_xys = {}
                for t_value in rev_list:
                    snap = snapshots.get(int(t_value))
                    if snap is None:
                        rev_xys[t_value] = None
                        continue
                    z_snap = predicted_delta_to_z_next(snap["delta"], z_curr, delta_mean_t, delta_scale_t)
                    rev_xys[t_value] = decode_latents(bae_model, z_snap.detach().cpu().numpy(), device=device)[0]

                inference_index_rows.append(
                    {
                        "row_index": int(row_idx),
                        "case_num": None if case_num is None else int(case_num),
                        "pair_index": int(pair_idx),
                        "step_curr": int(slice_curr_actual),
                        "step_next": int(slice_next_actual),
                        "current_plot_source": "AE decode(encode(pair_curr_airfoils_np[pair_index]))",
                        "generated_plot_source": "AE decode(z_curr + predicted_delta)",
                        "target_plot_source": "AE decode(encode(pair_next_airfoils_np[pair_index]))",
                        "raw_current_to_ae_current_rmse": _airfoil_rmse(curr_xy_np[0], curr_ae_xy),
                        "raw_target_to_ae_target_rmse": _airfoil_rmse(next_xy_np[0], target_ae_xy),
                        "start_mode": f"{sampler.noise_std_x} * N(0,1)",
                        "latent_mse": float(latent_mse),
                        "deltazmse": float(deltazmse),
                        "true_delta_raw_l2": float(true_delta_l2.item()),
                        "pred_delta_raw_l2": float(pred_delta_l2.item()),
                        "delta_raw_l2_ratio": float(delta_raw_l2_ratio.item()),
                        "delta_cosine": float(delta_cosine.item()),
                        "pred_norm_clamp_frac": float(pred_clamp_frac),
                    }
                )

            columns = [(f"AE current x_{slice_curr_actual}", renorm_airfoil(curr_ae_xy), "black")]
            for t_value in rev_list:
                xy = rev_xys[t_value]
                rev_label = f"rev start t={t_value}" if int(t_value) == sampler.T - 1 else f"rev t={t_value}"
                columns.append((rev_label, renorm_airfoil(xy) if xy is not None else None, "#9467bd"))
            columns.append((f"AE generated x_{slice_next_actual}", renorm_airfoil(gen_xy[0]), "#9467bd"))
            columns.append((f"AE target x_{slice_next_actual}", renorm_airfoil(target_ae_xy), "black"))

            for col_idx, (title, xy, color) in enumerate(columns):
                axis = ax[row_idx, col_idx]
                if xy is not None:
                    axis.plot(xy[0], xy[1], color=color, linewidth=1.4)
                axis.set_title(title, fontsize=9)
                axis.set_aspect("equal", adjustable="box")
                axis.axis("off")
    finally:
        if hasattr(bae_model, "change_auto_batch"):
            bae_model.change_auto_batch(old_auto_batch)

    fig.suptitle(f"Real inference chain | {RUN_VARIANT_TAG} | case {case_num}", fontsize=10)
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.95))
    out_path = plot_dir / filename
    plt.savefig(out_path, dpi=200)
    plt.close(fig)
    save_json(
        {
            "metric_definition": "Real inference chain plot: reverse starts from random delta prior, not noised true delta.",
            "run_variant_tag": RUN_VARIANT_TAG,
            "visible_airfoil_space": (
                "AE-decoded latent geometry. Current, generated, and target panels are decoded "
                "from latent values; raw-data reconstruction RMSE is recorded per row."
            ),
            "plot": str(out_path.name),
            "rows": inference_index_rows,
        },
        plot_dir / "chainplot_inference_index.json",
    )
    return out_path


def plot_step_chain_direct_jump(
    bae_model,
    unet,
    sampler,
    trajectory,
    norm_stats,
    device: str,
    plot_dir: Path,
    case_num: int | None = None,
    step_indices=(0, 5, 10),
    forward_steps=None,
    filename: str = "chainplot_direct_jump.png",
):
    """Direct-jump inference: initial | fwd... | [empty×3] | generated | target.

    Single terminal x0 call (no reverse diffusion). Only defined for delta_x0 mode.
    """
    if AOA_TARGET_MODE != "delta_x0":
        return None
    ensure_dir(plot_dir)
    if len(trajectory["pair_curr_airfoils_np"]) == 0:
        return None
    step_indices = tuple(step_indices)[:3]
    if not step_indices:
        return None

    T = int(sampler.T)
    if forward_steps is None:
        forward_steps = (0, T // 4, T // 2, T - 1)
    fwd_list = _resolve_chain_step_list(forward_steps, T)

    delta_mean_t = torch.from_numpy(norm_stats["delta_mean"]).to(device)
    delta_scale_t = torch.from_numpy(norm_stats["delta_scale"]).to(device)
    alpha_mean_t = torch.from_numpy(np.asarray(norm_stats["alpha_mean"], dtype=np.float32)).to(device).view(1, 1)
    alpha_scale_t = torch.from_numpy(np.asarray(norm_stats["alpha_scale"], dtype=np.float32)).to(device).view(1, 1)
    max_slice = int(np.max(trajectory.get("pair_slice_next_np", trajectory.get("pair_slice_curr_np", np.asarray([1], dtype=np.int64)))))

    n_empty = 3
    n_cols = 1 + len(fwd_list) + n_empty + 2
    n_rows = len(step_indices)
    fig, ax = plt.subplots(n_rows, n_cols, figsize=(2.4 * n_cols, 2.6 * n_rows))
    if n_rows == 1:
        ax = np.asarray(ax).reshape(1, n_cols)

    index_rows = []
    unet.eval()
    bae_model.eval()
    old_auto_batch = getattr(bae_model, "auto_batch", False)
    if hasattr(bae_model, "change_auto_batch"):
        bae_model.change_auto_batch(True)
    try:
        for row_idx, step_idx in enumerate(step_indices):
            pair_idx = _find_pair_index_for_step(trajectory, step_idx, case_num=case_num)
            curr_xy_np = np.asarray(trajectory["pair_curr_airfoils_np"][pair_idx:pair_idx + 1], dtype=np.float32)
            next_xy_np = np.asarray(trajectory["pair_next_airfoils_np"][pair_idx:pair_idx + 1], dtype=np.float32)
            sc_arr_cp = trajectory.get("pair_step_compressions_np")
            sc_cp = None if sc_arr_cp is None else np.asarray(sc_arr_cp)[pair_idx:pair_idx + 1]
            c_np = build_condition_inputs(
                trajectory["pair_conditions_np"][pair_idx:pair_idx + 1],
                trajectory["pair_next_conditions_np"][pair_idx:pair_idx + 1],
                trajectory["pair_slice_curr_np"][pair_idx:pair_idx + 1],
                trajectory["pair_slice_next_np"][pair_idx:pair_idx + 1],
                max_slice=max_slice,
                step_compressions_np=sc_cp,
            )
            c = torch.from_numpy(c_np).to(device).float()
            slice_curr_actual = int(np.asarray(trajectory["pair_slice_curr_np"])[pair_idx])
            slice_next_actual = int(np.asarray(trajectory["pair_slice_next_np"])[pair_idx])
            alpha_curr_raw = torch.from_numpy(
                np.asarray(trajectory["pair_alpha_np"][pair_idx:pair_idx + 1], dtype=np.float32).reshape(1, 1)
            ).to(device)
            alpha_input = normalize_alpha_tensor(alpha_curr_raw, alpha_mean_t, alpha_scale_t)
            with torch.no_grad():
                z_curr_np = encode_airfoils(bae_model, curr_xy_np, device=device)
                z_next_np = encode_airfoils(bae_model, next_xy_np, device=device)
                z_curr = torch.from_numpy(z_curr_np).to(device).float()
                z_next = torch.from_numpy(z_next_np).to(device).float()
                reference_xys = decode_latents(bae_model, np.concatenate([z_curr_np, z_next_np], axis=0), device=device)
                curr_ae_xy = reference_xys[0]
                target_ae_xy = reference_xys[1]
                delta_true_norm = normalize_delta(true_delta_from_z(z_curr, z_next), delta_mean_t, delta_scale_t)
                fwd_xys = {}
                for t_value in fwd_list:
                    if int(t_value) == 0:
                        noisy_delta = delta_true_norm.detach().clone()
                    else:
                        t_ten = torch.tensor([t_value], device=device, dtype=torch.long)
                        noisy_delta, _ = sampler.schedule_x.forward_diffusion_sample(
                            delta_true_norm, t_ten, device=device, noise_std=sampler.noise_std_x,
                        )
                    z_noisy = predicted_delta_to_z_next(noisy_delta, z_curr, delta_mean_t, delta_scale_t)
                    fwd_xys[t_value] = decode_latents(bae_model, z_noisy.detach().cpu().numpy(), device=device)[0]
                noise_delta = _build_initial_noise(sampler, z_curr, delta_mean_t, delta_scale_t, device)
                terminal_t = torch.full((1,), sampler.T - 1, device=device, dtype=torch.long)
                pred_norm, _ = unet.infer(noise_delta, alpha_input, c, z_curr, terminal_t)
                z_gen = predicted_delta_to_z_next(pred_norm, z_curr, delta_mean_t, delta_scale_t)
                gen_xy = decode_latents(bae_model, z_gen.detach().cpu().numpy(), device=device)
                delta_true_raw = z_next - z_curr
                delta_pred_raw = z_gen - z_curr
                latent_mse = torch.mean((z_gen - z_next) ** 2).item()
                deltazmse = torch.mean((delta_pred_raw - delta_true_raw) ** 2).item()
                pred_delta_l2 = torch.linalg.vector_norm(delta_pred_raw.flatten(1), dim=1)
                true_delta_l2 = torch.linalg.vector_norm(delta_true_raw.flatten(1), dim=1)
                delta_cosine = torch.sum(
                    delta_pred_raw.flatten(1) * delta_true_raw.flatten(1), dim=1
                ) / torch.clamp(pred_delta_l2 * true_delta_l2, min=1e-12)
                pred_clamp_frac = ((pred_norm < 0.0) | (pred_norm > 1.0)).float().mean().item()
                index_rows.append({
                    "row_index": int(row_idx),
                    "case_num": None if case_num is None else int(case_num),
                    "pair_index": int(pair_idx),
                    "step_curr": int(slice_curr_actual),
                    "step_next": int(slice_next_actual),
                    "inference_mode": "terminal_x0_direct_jump",
                    "latent_mse": float(latent_mse),
                    "deltazmse": float(deltazmse),
                    "true_delta_raw_l2": float(true_delta_l2.item()),
                    "pred_delta_raw_l2": float(pred_delta_l2.item()),
                    "delta_raw_l2_ratio": float((pred_delta_l2 / torch.clamp(true_delta_l2, min=1e-12)).item()),
                    "delta_cosine": float(delta_cosine.item()),
                    "pred_norm_clamp_frac": float(pred_clamp_frac),
                })
            columns = [(f"AE current x_{slice_curr_actual}", renorm_airfoil(curr_ae_xy), "black")]
            for t_value in fwd_list:
                fwd_label = "delta t=0" if int(t_value) == 0 else f"fwd t={t_value}"
                columns.append((fwd_label, renorm_airfoil(fwd_xys[t_value]), "#2ca02c"))
            for _ in range(n_empty):
                columns.append(("", None, "black"))
            columns.append((f"direct x_{slice_next_actual}", renorm_airfoil(gen_xy[0]), "#9467bd"))
            columns.append((f"target x_{slice_next_actual}", renorm_airfoil(target_ae_xy), "black"))
            for col_idx, (title, xy, color) in enumerate(columns):
                axis = ax[row_idx, col_idx]
                if xy is not None:
                    axis.plot(xy[0], xy[1], color=color, linewidth=1.4)
                axis.set_title(title, fontsize=9)
                axis.set_aspect("equal", adjustable="box")
                axis.axis("off")
    finally:
        if hasattr(bae_model, "change_auto_batch"):
            bae_model.change_auto_batch(old_auto_batch)

    fig.suptitle(f"Direct-jump inference (terminal x0) | {RUN_VARIANT_TAG} | case {case_num}", fontsize=10)
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.95))
    out_path = plot_dir / filename
    plt.savefig(out_path, dpi=200)
    plt.close(fig)
    save_json(
        {
            "metric_definition": "Terminal x0 direct-jump. Green=fwd diffusion of true delta; empty=no reverse chain; purple=generated (single pass at t=T-1).",
            "run_variant_tag": RUN_VARIANT_TAG,
            "plot": str(out_path.name),
            "rows": index_rows,
        },
        plot_dir / "chainplot_direct_jump_index.json",
    )
    return out_path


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
                (init_xy[idx], "initial data", "black"),
                (target_xy[idx], "target data final", "black"),
                (gen_xy[idx], "generated final (AE)", "#9467bd"),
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
            (
                f"alpha true={float(alpha_true[idx]):.3f}\n"
                f"alpha gen={float(alpha_pred[idx]):.3f}"
                if np.isfinite(alpha_pred[idx]).all()
                else f"alpha true={float(alpha_true[idx]):.3f}\nalpha gen=n/a"
            ),
            transform=ax[row, 2].transAxes,
            ha="left",
            va="top",
            fontsize=8,
        )
    fig.suptitle(f"Full rollout against raw data target | {RUN_VARIANT_TAG}", fontsize=10)
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.95))
    plt.savefig(plot_dir / "true_vs_generated_bezier_model_b.png", dpi=200)
    plt.close(fig)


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
    val_airfoils = np.asarray(prepared["airfoils_val_np"], dtype=np.float32)

    #bae
    bae_model = build_ae(device)
    bae_model, ae_stats, ae_loaded_from_checkpoint = train_or_load_ae(bae_model, train_airfoils, val_airfoils, device)

    n_train = max(1, int(len(train_traj["pair_curr_airfoils_np"]) * float(TRAIN_FRACTION) / 100.0))
    for key in list(train_traj.keys()):
        if key.startswith("pair_") and hasattr(train_traj[key], "__len__") and len(train_traj[key]) == len(train_traj["pair_curr_airfoils_np"]):
            train_traj[key] = train_traj[key][:n_train]

    #everything in latent space from here on out
    train_split = build_latent_split(bae_model, train_traj, device, filter_small_steps=True)
    val_split = build_latent_split(bae_model, val_traj, device, filter_small_steps=False)
    test_split = build_latent_split(bae_model, test_traj, device, filter_small_steps=False)
    max_slice = int(max(np.max(train_traj.get("pair_slice_next_np", np.asarray([1], dtype=np.int64))),np.max(val_traj.get("pair_slice_next_np", np.asarray([1], dtype=np.int64))),np.max(test_traj.get("pair_slice_next_np", np.asarray([1], dtype=np.int64))),))

    #condition normalization
    condition_mean, condition_std = compute_condition_normalization(train_split["c_curr"], train_split["c_next"])
    set_condition_norm_stats(condition_mean, condition_std)

    #delta normalization
    delta_mean, delta_scale = compute_delta_normalization(train_split["z_curr"], train_split["z_next"])
    alpha_mean, alpha_scale = compute_alpha_normalization(train_split["alpha_curr"], train_split["alpha_next"])
    alpha_delta_mean, alpha_delta_scale = compute_alpha_delta_normalization(
        train_split["alpha_curr"], train_split["alpha_next"]
    )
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
    }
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
    train_loader = make_loader(
        train_split,
        shuffle=True,
        batch_size=batch_train,
        max_slice=max_slice,
        phase_balanced=PHASE_BALANCED_TRAINING,
    )
    val_loader = make_loader(val_split, shuffle=False, batch_size=batch_val, max_slice=max_slice)
    test_loader = make_loader(test_split, shuffle=False, batch_size=batch_test, max_slice=max_slice)

    #get unet and sampler
    unet = UNET(**UNET_CFG).to(device)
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

    # A full free rollout cannot legitimately consume current solver values
    # unless a solver/surrogate is actually called after every generated step.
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
            plot_dir,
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

    # Chain plots use the same selected one-step pairs. The inference plot is the
    # primary result; the training-named plot is retained as a teacher-forced
    # latent denoising diagnostic for backward-compatible output paths.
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

    #summary for metrics summary readable
    summary = {
        "AE": {
            "model": MODEL_ALIAS,
            "shared_from": SHARED_AE_SOURCE_ALIAS,
            "shared_model_a_ae": False,
            "n_control_points": AE_N_CONTROL_POINTS,
            "checkpoint": str(AE_STATE_PATH),
            "source_checkpoint": None,
            "loaded_from_checkpoint": bool(ae_loaded_from_checkpoint),
            "epochs_trained": int(ae_stats.get("epoch", 0)) if ae_stats else None,
            "val_loss_last": float(ae_stats.get("cur_loss", float("nan"))) if ae_stats else None,
            "val_loss_best": float(np.min(ae_stats["test_loss"])) if ae_stats and ae_stats.get("test_loss") is not None else None,
            "train_loss_last": float(ae_stats["train_loss"][-1]) if ae_stats and ae_stats.get("train_loss") is not None else None,
            "train_loss_best": float(np.min(ae_stats["train_loss"])) if ae_stats and ae_stats.get("train_loss") is not None else None,
            "history_csv": "csv/training_history_bezier_model_b_onestep.csv",
        },
        "DDM_Model_B_Onestep": {
            "model": MODEL_ALIAS,
            "run_variant_tag": RUN_VARIANT_TAG,
            "use_initial_conditions_only": bool(USE_INITIAL_CONDITIONS_ONLY),
            "deterministic_sampling": bool(DETERMINISTIC_SAMPLING),
            "multi_step_compressions": list(MULTI_STEP_COMPRESSIONS),
            "inference_average_steps": bool(INFERENCE_AVERAGE_STEPS),
            "step_compression": STEP_COMPRESSION,
            "trajectory_pair_mode": TRAJECTORY_PAIR_MODE,
            "condition_preset": CONDITION_PRESET,
            "condition_input_mode": CONDITION_INPUT_MODE,
            "active_condition_names": list(ACTIVE_CONDITION_NAMES),
            "active_conditions_are_deployable": bool(active_conditions_are_deployable()),
            "oracle_only_condition_names": sorted(ORACLE_ONLY_CONDITION_NAMES.intersection(ACTIVE_CONDITION_NAMES)),
            "append_step_compression": bool(APPEND_STEP_COMPRESSION),
            "use_progress_condition": bool(USE_PROGRESS_CONDITION),
            "use_initial_case_conditions_only_legacy": bool(USE_INITIAL_CASE_CONDITIONS_ONLY),
            "epochs": DDM_TRAIN_EPOCHS,
            "loss_definition": (
                "x0-mode predicts clean normalized delta_z. Optional raw latent closer hinge is "
                "controlled by RAW_CLOSER_LOSS_WEIGHT. If pure_terminal_fraction is positive, "
                "that fraction is trained from the exact Gaussian inference start. If "
                "rollout_consistency_weight is positive, an additional off-policy refinement "
                "loss trains on lightly noised terminal model samples. If "
                "rollout_condition_preserve_weight is positive, a relative response-distillation "
                "loss preserves terminal condition sensitivity during refinement. In delta_x0 "
                "AoA mode, the AoA head predicts normalized alpha_next - alpha_curr from the "
                "observed alpha_curr state and rollout accumulates that increment additively."
            ),
            "aoa_target_mode": AOA_TARGET_MODE,
            "alpha_next_loss_weight": ALPHA_NEXT_LOSS_WEIGHT,
            "delta_clean_loss_weight": DELTA_CLEAN_LOSS_WEIGHT,
            "raw_closer_loss_weight": RAW_CLOSER_LOSS_WEIGHT,
            "raw_closer_margin": RAW_CLOSER_MARGIN,
            "raw_closer_min_true_l2": RAW_CLOSER_MIN_TRUE_L2,
            "noise_aug_sigma_factor": NOISE_AUG_SIGMA_FACTOR,
            "pure_terminal_fraction": PURE_TERMINAL_FRACTION,
            "phase_balanced_training": bool(PHASE_BALANCED_TRAINING),
            "rollout_consistency_weight": ROLLOUT_CONSISTENCY_WEIGHT,
            "rollout_consistency_fraction": ROLLOUT_CONSISTENCY_FRACTION,
            "rollout_consistency_start_times": list(ROLLOUT_CONSISTENCY_START_TIMES),
            "rollout_consistency_warmup_epochs": ROLLOUT_CONSISTENCY_WARMUP_EPOCHS,
            "rollout_condition_preserve_weight": ROLLOUT_CONDITION_PRESERVE_WEIGHT,
            "terminal_x0_gain_audit_values": list(TERMINAL_X0_GAIN_AUDIT_VALUES),
            "rollout_terminal_x0_candidate_gain": ROLLOUT_TERMINAL_X0_CANDIDATE_GAIN,
            "rollout_ddim_candidate_steps": ROLLOUT_DDIM_CANDIDATE_STEPS,
            "rollout_geometry_sampling_mode": ROLLOUT_GEOMETRY_SAMPLING_MODE,
            "rollout_geometry_delta_gain": ROLLOUT_GEOMETRY_DELTA_GAIN,
            "rollout_geometry_ddim_steps": ROLLOUT_GEOMETRY_DDIM_STEPS,
            "rollout_aoa_sampling_mode": ROLLOUT_AOA_SAMPLING_MODE,
            "deployable_condition_audit_samples": DEPLOYABLE_CONDITION_AUDIT_SAMPLES,
            "deployable_per_condition_audit_samples": DEPLOYABLE_PER_CONDITION_AUDIT_SAMPLES,
            "deployable_condition_ddim_steps": list(dict.fromkeys((*DEPLOYABLE_CONDITION_DDIM_STEPS, 5))),
            "checkpoint": str(DDM_STATE_PATH),
            "checkpoint_variant_full": build_variant_tag(),
            "checkpoint_interval": DDM_CHECKPOINT_INTERVAL,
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
            "pure_terminal_validation_history_keys": [
                "val_pure_terminal_total",
                "val_pure_terminal_delta_clean",
                "val_pure_terminal_mag_ratio",
                "val_pure_terminal_closer_frac",
                "val_pure_terminal_clamp_frac",
            ],
            "sampler": SAMPLER_CFG,
            "unet": UNET_CFG,
            "loaded_from_checkpoint": bool(loaded_ddm),
            "history_csv": "csv/training_history_bezier_model_b_onestep.csv",
            "generation_metrics": test_metrics,
            "rollout_sampler_sweep": rollout_sampler_sweep,
            "one_step_metrics_summary": one_step_summary,
            "one_step_all_pair_metrics_csv": "csv/one_step_all_pair_metrics.csv",
            "terminal_x0_metrics_summary": terminal_x0_summary,
            "terminal_x0_phase_breakdown": terminal_x0_breakdown,
            "terminal_x0_all_pair_metrics_csv": "csv/terminal_x0_all_pair_metrics.csv" if PRED_MODE == "x0" else None,
            "terminal_x0_gain_sweep": terminal_x0_gain_sweep,
            "pure_ddm_ddim_step_sweep": ddim_step_sweep,
            "ddim_alpha_context_probe": ddim_alpha_context_probe,
            "ddim_bootstrap_start_probe": ddim_bootstrap_start_probe,
            "ddim_teacher_forced_start_probe": ddim_teacher_forced_start_probe,
            "one_step_transition_metrics": one_step_metrics,
            "selected_case_step_metrics": {
                "csv": selected_case_step_metrics["csv"],
                "readable_md": selected_case_step_metrics["readable_md"],
                "selected_cases": selected_case_step_metrics["selected_cases"],
            },
            "selected_case_debug_plots": selected_case_debug_plots,
            "chain_plot_primary": str(Path(chain_plot_inference_path).relative_to(output_dir)) if chain_plot_inference_path else None,
            "chain_plot_direct_jump": str(Path(chain_plot_direct_jump_path).relative_to(output_dir)) if chain_plot_direct_jump_path else None,
            "chain_plot_debug_latent": str(Path(chain_plot_path).relative_to(output_dir)) if chain_plot_path else None,
            "chain_plot_training": str(Path(chain_plot_path).relative_to(output_dir)) if chain_plot_path else None,
            "chain_plot_inference": str(Path(chain_plot_inference_path).relative_to(output_dir)) if chain_plot_inference_path else None,
            "chain_plot_definition": (
                "delta_x0: chain_plot_inference is DDIM iterative; chain_plot_direct_jump is terminal x0 single step."
                if AOA_TARGET_MODE == "delta_x0"
                else
                "chain_plot_inference is the primary random-prior inference plot. "
                "chain_plot_training is a backward-compatible filename for an AE-latent debug plot "
                "whose reverse process starts from q(true_delta_z, T-1), not deployable inference."
            ),
            "condition_signal_audit": condition_signal_audit,
            "fixed_t_denoising_audit": fixed_t_audit,
            "phase_a_breakdown": phase_a_breakdown,
            "phase_a_condition_importance": cond_test,
            "phase_a_per_condition_importance": per_cond_test,
            "deployable_sampler_condition_importance": deployable_sampler_condition_importance,
        },
        "ddm": {
            "definition": "DDM training loss summary. Use history_csv in DDM_Model_B_Onestep for epoch-by-epoch breakdown.",
            "epochs_trained": len(history.get("epoch", [])),
            "train_total_last": float(history["train_total"][-1]) if history.get("train_total") else None,
            "train_total_best": float(min(history["train_total"])) if history.get("train_total") else None,
            "val_total_last": float(history["val_total"][-1]) if history.get("val_total") else None,
            "val_total_best": float(min(history["val_total"])) if history.get("val_total") else None,
            "val_noise_last": float(history["val_noise"][-1]) if history.get("val_noise") else None,
            "val_alpha_last": float(history["val_alpha"][-1]) if history.get("val_alpha") else None,
            "val_delta_clean_last": float(history["val_delta_clean"][-1]) if history.get("val_delta_clean") else None,
            "val_delta_clean_best": float(min(history["val_delta_clean"])) if history.get("val_delta_clean") else None,
            "val_mag_ratio_last": float(history["val_mag_ratio"][-1]) if history.get("val_mag_ratio") else None,
            "val_closer_frac_last": float(history["val_closer_frac"][-1]) if history.get("val_closer_frac") else None,
            "val_clamp_frac_last": float(history["val_clamp_frac"][-1]) if history.get("val_clamp_frac") else None,
            "val_pure_terminal_total_last": float(history["val_pure_terminal_total"][-1]) if history.get("val_pure_terminal_total") else None,
            "val_pure_terminal_delta_clean_last": float(history["val_pure_terminal_delta_clean"][-1]) if history.get("val_pure_terminal_delta_clean") else None,
            "val_pure_terminal_mag_ratio_last": float(history["val_pure_terminal_mag_ratio"][-1]) if history.get("val_pure_terminal_mag_ratio") else None,
            "val_pure_terminal_closer_frac_last": float(history["val_pure_terminal_closer_frac"][-1]) if history.get("val_pure_terminal_closer_frac") else None,
            "smpl_cos_last": float(history["smpl_cos"][-1]) if history.get("smpl_cos") else None,
            "smpl_mag_last": float(history["smpl_mag"][-1]) if history.get("smpl_mag") else None,
            "smpl_closer_last": float(history["smpl_closer"][-1]) if history.get("smpl_closer") else None,
        },
        "one_step": {
            "definition": (
                "Comparison of direct-jump (terminal x0, single forward pass) vs "
                "iterative DDIM reverse diffusion. Both use the same random delta prior."
            ),
            "direct_jump": one_step_summary if AOA_TARGET_MODE == "delta_x0" else terminal_x0_summary,
            "iterative_inference": ddim_step_sweep,
            "direct_jump_chain_plot": str(Path(chain_plot_direct_jump_path).relative_to(output_dir)) if chain_plot_direct_jump_path else None,
            "iterative_inference_chain_plot": str(Path(chain_plot_inference_path).relative_to(output_dir)) if chain_plot_inference_path else None,
        },
    }
    save_json(summary, output_dir / "metrics" / "metrics_summary.json")
    print(f"Bezier Model B metrics: {output_dir / 'metrics' / 'metrics_summary.json'}")
    return summary
