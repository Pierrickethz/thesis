from __future__ import annotations
import json
import importlib
import platform
import random
import socket
import sys
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

try:
    if __package__:
        from .bezier_ae import BAE
        from .ddm.ddms import DDM
        from .ddm.samplers import BaselineSampler_AoA
        from .ddm.unets import UNET
        from .metrics import airfoil_statistics, canonicalize_airfoil_loop, mean_stat, renorm_airfoil, shape_distance, test_evaluation_latent_new
        from .plotting.plotting_a import (
            plot_bezier_autoencoder_reconstructions,
            plot_bezier_control_points_only,
            plot_bezier_target_control_points,
            plot_bezier_chain_comparison_a_new,
            plot_bezier_test_samples,
            smooth_train_test_loss_plot,
            train_loss_plot,
            train_test_loss_plot,
            plot_true_vs_generated_airfoils_a_new,
            plot_tip_diagnostic_airfoils_a_new,
        )
    else:
        raise ImportError
except Exception:
    _THIS_DIR = Path(__file__).resolve().parent
    if str(_THIS_DIR) not in sys.path:
        sys.path.insert(0, str(_THIS_DIR))
    _PARENT = _THIS_DIR.parent
    if str(_PARENT) not in sys.path:
        sys.path.insert(0, str(_PARENT))
    from model_multi_step.bezier_ae import BAE
    from model_multi_step.ddm.ddms import DDM
    from model_multi_step.ddm.samplers import BaselineSampler_AoA
    from model_multi_step.ddm.unets import UNET
    from model_multi_step.metrics import airfoil_statistics, canonicalize_airfoil_loop, mean_stat, renorm_airfoil, shape_distance, test_evaluation_latent_new
    from model_multi_step.plotting.plotting_a import (
        plot_bezier_autoencoder_reconstructions,
        plot_bezier_control_points_only,
        plot_bezier_target_control_points,
        plot_bezier_chain_comparison_a_new,
        plot_bezier_test_samples,
        smooth_train_test_loss_plot,
        train_loss_plot,
        train_test_loss_plot,
        plot_true_vs_generated_airfoils_a_new,
        plot_tip_diagnostic_airfoils_a_new,
    )


DATA_DIR = None
OUTPUT_DIR = None
CHECKPOINT_DIR = None
DEVICE = "auto"
LOADING_AE = False
LOADING_DDM = False
USE_SHARED_MODEL_B_AE = False

TRAIN_FRACTION = 100.0
SEED = 123
GENERATION_METRIC_SEED = 42
BATCH_SIZE = 32
FORWARD_PLOT_IDX = 222
SAVE_DIFFUSION_PLOTS = True
PAIR_MODE = "multi_horizon"
MULTI_HORIZON_FRACTIONS = (0.5, 0.25, 0.125)
MULTI_HORIZON_RANDOM_ONE_PER_START = True
DDM_METRIC_SNAPSHOT_INTERVAL = 500
ROLLOUT_STRATEGIES = ("medium_st", "short_st", "long_st", "adapt_st")
ROLLOUT_MAX_STEPS = 12
DDM_EARLY_STOP_MIN_EPOCHS = 500
DDM_EARLY_STOP_PATIENCE = 150

#AE hyperparameters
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
AE_HARD_TIP_FREE_SHOULDERS = False
AE_HARD_TIP_DUPLICATE_TIP = True
AE_HARD_TIP_USE_NEIGHBOR_GUIDES = False
AE_HARD_TIP_NOSE_CAP = False
AE_HARD_TIP_FIXED_NOSE_ARC = False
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
    "tip_duplicate_point": AE_HARD_TIP_DUPLICATE_TIP,
    "tip_weight_target": 1.6,
    "tip_weight_targets_hard": None,
    "middle_weight_boost_weight": 0.0,
    "middle_weight_target": 2.2,
    "middle_weight_x_start": 0.2,
    "middle_weight_x_end": 0.8,
}
AE_X_SCALER = [0.25, 1.0]
AE_Y_SCALER = [0.0, 5.0]

#DDM hyperparameters
DDM_NAME = "ddm_baseline"
DDM_WEIGHTS = (1.0, 0.20)
DDM_APPLY_REG = False
DDM_REG_FACTOR = 10.0
DDM_REG_EXP = 20
DDM_PUNISH_TAIL_CROSSING = False
DDM_GEOM_REG_WEIGHT = 0.0
DDM_LOWER_SURFACE_WEIGHT = 1.0
DDM_LOSS_TYPE = "huber"
DDM_HUBER_DELTA = 0.5
DDM_OPT_LR = 1e-3
DDM_OPT_BETAS = (0.9, 0.99)
DDM_OPT_EPS = 1e-8
DDM_LR_SCHEDULER = "ReduceLROnPlateau"
DDM_RLROP_MODE = "min"
DDM_RLROP_FACTOR = 0.5
DDM_RLROP_PATIENCE = 600
DDM_TRAIN_EPOCHS = 4500
DDM_STATS_INTERVAL = 1
DDM_BATCH_TRAIN = 64
DDM_BATCH_TEST = 64
DDM_USE_THICKNESS_SAMPLE_WEIGHTING = True
DDM_THICKNESS_WEIGHT_POWER = 2.2
DDM_THICKNESS_WEIGHT_MIN = 1.0
DDM_THICKNESS_WEIGHT_MAX = 6.0
DDM_XMAX_WEIGHT_BLEND = 0.25
DDM_XMAX_WEIGHT_POWER = 1.0
DDM_DECODED_THICKNESS_WEIGHT = 0.08
DDM_DECODED_THICKNESS_LE_WEIGHT = 2.2
DDM_DECODED_THICKNESS_LE_X = 0.35
DDM_DECODED_UPPER_CURVATURE_WEIGHT = 0.20
DDM_DECODED_UPPER_CURVATURE_X = 0.75
DDM_DECODED_FRONT_CONTOUR_WEIGHT = 0.08
DDM_DECODED_FRONT_CONTOUR_X = 0.30
DDM_DECODED_FRONT_CONTOUR_LOWER_WEIGHT = 1.2

#UNET hyperparameters
UNET_CFG = {
    "N_dim": AE_N_CONTROL_POINTS if (AE_UNRESTRICTED or AE_TIP_STRATEGY == "hard") else AE_N_CONTROL_POINTS - AE_RESTRICTED_FREE_CP,
    "latent_channels": 4,
    "down_channels": [32, 64],
    "middle_channel": 64,
    "up_channels": [64, 32],
    "time_emb_dim": 64,
    "upsampling_factor": 2,
    "kernel_size": 3,
    "c_dim": 14,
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
}

#Sampler hyperparameters
SAMPLER_CFG = {
    "T": 1000,
    "start_x": 1e-4,
    "end_x": 0.02,
    "start_alpha": 1e-4,
    "end_alpha": 0.26,
}

PARAMS_MEAN_STD = (
    np.array([5.77706996e-01, 5.57857561e06, 8.45231447e-01, 6.74824893e-02], dtype=np.float32),
    np.array([1.08413269e-01, 2.58187212e06, 2.02201674e-01, 2.32871706e-02], dtype=np.float32),
)
AOAS_MEAN_STD = (
    float(2.4129385890973016),
    float(1.479307173256286),
)
GEOM_CONTEXT_KEYS = (
    "current_max_thickness",
    "current_x_max_thickness",
    "current_max_camber_abs",
    "current_x_max_camber_abs",
    "current_le_thickness_mean",
    "current_area",
)

LOCAL_ROOT = Path(__file__).resolve().parent
AE_CHECKPOINT_DIR = LOCAL_ROOT / "checkpoint_ae"
DDM_CHECKPOINT_DIR = LOCAL_ROOT / "checkpoint_ddm"
AE_STATE_PATH = AE_CHECKPOINT_DIR / "ae_state_dict.pt"
AE_STATS_PATH = AE_CHECKPOINT_DIR / "ae_stats.pt"
DDM_STATE_PATH = DDM_CHECKPOINT_DIR / "ddm_unet_state_dict.pt"
DDM_STATS_PATH = DDM_CHECKPOINT_DIR / "ddm_stats.pt"
MODEL_B_ROOT = LOCAL_ROOT.parent / "model_b"
MODEL_B_AE_TEST_STATE_PATH = MODEL_B_ROOT / "AE_test" / "checkpoint_ae" / "ae_state_dict.pt"
MODEL_B_AE_TEST_STATS_PATH = MODEL_B_ROOT / "AE_test" / "checkpoint_ae" / "ae_stats.json"
MODEL_B_AE_STATE_PATH = MODEL_B_ROOT / "checkpoint_ae" / "ae_state_dict.pt"
MODEL_B_AE_STATS_PATH = MODEL_B_ROOT / "checkpoint_ae" / "ae_stats.pt"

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


def build_trajectory_condition_features(
    start_slices: np.ndarray | None,
    target_slices: np.ndarray | None,
    final_slices: np.ndarray | None,
):
    if start_slices is None or target_slices is None or final_slices is None:
        return None
    start_arr = np.asarray(start_slices, dtype=np.float32).reshape(-1)
    target_arr = np.asarray(target_slices, dtype=np.float32).reshape(-1)
    final_arr = np.asarray(final_slices, dtype=np.float32).reshape(-1)
    if not (len(start_arr) == len(target_arr) == len(final_arr)):
        raise ValueError("Trajectory conditioning arrays must have equal length.")
    denom = np.maximum(final_arr, 1.0)
    start_progress = start_arr / denom
    target_progress = target_arr / denom
    delta_progress = (target_arr - start_arr) / denom
    remaining_progress = np.clip((final_arr - target_arr) / denom, 0.0, 1.0)
    return np.stack(
        [
            start_progress,
            target_progress,
            delta_progress,
            remaining_progress,
        ],
        axis=1,
    ).astype(np.float32)


def geometry_context_mean_std(geom_np: np.ndarray):
    geom_arr = np.asarray(geom_np, dtype=np.float32)
    if geom_arr.ndim != 2:
        raise ValueError("Geometry context array must be 2D.")
    mean = np.nanmean(geom_arr, axis=0).astype(np.float32)
    std = np.nanstd(geom_arr, axis=0).astype(np.float32)
    mean = np.where(np.isfinite(mean), mean, 0.0).astype(np.float32)
    std = np.where(np.isfinite(std) & (std > 1e-8), std, 1.0).astype(np.float32)
    return mean, std


def normalize_geometry_context(geom_np: np.ndarray, mean_std):
    mean, std = mean_std
    geom_arr = np.asarray(geom_np, dtype=np.float32)
    geom_arr = np.where(np.isfinite(geom_arr), geom_arr, np.asarray(mean, dtype=np.float32))
    return ((geom_arr - np.asarray(mean, dtype=np.float32)) / np.asarray(std, dtype=np.float32)).astype(np.float32)


def build_condition_input(
    c_np: np.ndarray,
    start_slices: np.ndarray | None = None,
    target_slices: np.ndarray | None = None,
    final_slices: np.ndarray | None = None,
    geom_context_np: np.ndarray | None = None,
    geom_context_mean_std=None,
):
    c_arr = np.asarray(c_np, dtype=np.float32)
    base_scaled = normalize_with_stats(c_arr, PARAMS_MEAN_STD)
    traj_features = build_trajectory_condition_features(start_slices, target_slices, final_slices)
    if traj_features is None:
        zeros = np.zeros((len(base_scaled), 4), dtype=np.float32)
        traj_features = zeros
    if len(traj_features) != len(base_scaled):
        raise ValueError("Condition features and trajectory features must have equal batch length.")
    if geom_context_np is None:
        geom_scaled = np.zeros((len(base_scaled), len(GEOM_CONTEXT_KEYS)), dtype=np.float32)
    else:
        if geom_context_mean_std is None:
            raise ValueError("geom_context_mean_std is required when geom_context_np is provided.")
        geom_scaled = normalize_geometry_context(geom_context_np, geom_context_mean_std)
    if len(geom_scaled) != len(base_scaled):
        raise ValueError("Condition features and geometry features must have equal batch length.")
    return np.concatenate([base_scaled, traj_features, geom_scaled], axis=1).astype(np.float32)

def normalize_with_stats(x, mean_std) -> np.ndarray:
    mean, std = mean_std
    arr = np.asarray(x, dtype=np.float32)
    return ((arr - np.asarray(mean, dtype=np.float32)) / np.asarray(std, dtype=np.float32)).astype(np.float32)


def denormalize_tensor_with_stats(x: torch.Tensor, mean_std) -> torch.Tensor:
    mean, std = mean_std
    mean_t = torch.as_tensor(mean, dtype=torch.float32, device=x.device)
    std_t = torch.as_tensor(std, dtype=torch.float32, device=x.device)
    return x * std_t + mean_t


def _prepared_get(prepared: dict, *keys):
    for key in keys:
        if key in prepared:
            return prepared[key]
    available = ", ".join(sorted(prepared.keys()))
    raise KeyError(f"None of the keys {keys} found in prepared data. Available keys: {available}")


def _build_alpha_pairs_from_df(df_split: pd.DataFrame) -> np.ndarray:
    df_split = df_split.reset_index(drop=True).copy()
    df_split["_row_idx"] = np.arange(len(df_split), dtype=np.int64)
    init_rows = (
        df_split.loc[df_split["initial"] == 1]
        .sort_values(["case_num", "slice_num"])
        .drop_duplicates(subset=["case_num"], keep="first")
    )
    final_rows = (
        df_split.loc[df_split["final"] == 1]
        .sort_values(["case_num", "slice_num"])
        .drop_duplicates(subset=["case_num"], keep="first")
    )
    pair_rows = init_rows[["case_num", "_row_idx"]].merge(
        final_rows[["case_num", "_row_idx"]],
        on="case_num",
        how="inner",
        suffixes=("_init", "_final"),
    ).sort_values("case_num")
    final_idx = pair_rows["_row_idx_final"].to_numpy(dtype=np.int64)
    return df_split.loc[final_idx, ["alpha"]].to_numpy(dtype=np.float32)


def _recover_alpha_arrays_from_data_dir():
    if DATA_DIR is None:
        raise KeyError("alpha_* arrays are missing and DATA_DIR is not set, so AoA values cannot be recovered.")
    data_dir = Path(DATA_DIR)
    df_train, df_test, df_val = pd.read_pickle(data_dir / "train_test_val.pkl")
    return {
        "alpha_train_np": _build_alpha_pairs_from_df(df_train),
        "alpha_val_np": _build_alpha_pairs_from_df(df_val),
        "alpha_test_np": _build_alpha_pairs_from_df(df_test),
    }


def _load_ae_stats_file(path: Path):
    if not path.exists():
        return {}
    try:
        return torch.load(path, map_location="cpu", weights_only=False)
    except Exception:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)


def get_model_b_test_case_nums():
    parent_dir = LOCAL_ROOT.parent
    if str(parent_dir) not in sys.path:
        sys.path.insert(0, str(parent_dir))
    pipeline_b = importlib.import_module("model_b.pipeline")
    prepared_b = pipeline_b.prepare_data_b()
    return np.asarray(prepared_b["test_trajectory"]["case_nums_np"], dtype=np.int64)


def common_model_a_b_test_indices(case_nums_test_np):
    case_nums_a = np.asarray(case_nums_test_np, dtype=np.int64)
    case_nums_b = get_model_b_test_case_nums()
    common_cases = np.asarray(sorted(set(case_nums_a.tolist()).intersection(set(case_nums_b.tolist()))), dtype=np.int64)
    if len(common_cases) == 0:
        raise RuntimeError("No common test case_num values found between model_a and model_b.")
    indices = np.asarray([int(np.where(case_nums_a == case_num)[0][0]) for case_num in common_cases], dtype=np.int64)
    return indices, common_cases


def calc_polygon_area(points_xy: np.ndarray) -> float:
    pts = np.asarray(points_xy, dtype=np.float32)
    x = pts[0]
    y = pts[1]
    return float(0.5 * abs(np.sum(x[:-1] * y[1:]) + x[-1] * y[0] - np.sum(y[:-1] * x[1:]) - y[-1] * x[0]))


def geometry_context_from_airfoils(xy_batch: np.ndarray) -> np.ndarray:
    rows = []
    for xy in np.asarray(xy_batch, dtype=np.float32):
        xy_r = renorm_airfoil(xy)
        stats = airfoil_statistics(xy_r) if xy_r is not None else None
        if stats is None:
            rows.append([np.nan] * len(GEOM_CONTEXT_KEYS))
            continue
        rows.append(
            [
                float(stats.get("max_thickness", np.nan)),
                float(stats.get("x_max_thickness", np.nan)),
                float(stats.get("max_camber_abs", np.nan)),
                float(stats.get("x_max_camber_abs", np.nan)),
                float(stats.get("le_thickness_mean", np.nan)),
                calc_polygon_area(np.asarray(xy_r, dtype=np.float32)),
            ]
        )
    geom = np.asarray(rows, dtype=np.float32)
    if geom.size == 0:
        return geom.reshape(0, len(GEOM_CONTEXT_KEYS))
    col_means = np.nanmean(geom, axis=0)
    col_means = np.where(np.isfinite(col_means), col_means, 0.0).astype(np.float32)
    nan_mask = ~np.isfinite(geom)
    if np.any(nan_mask):
        geom[nan_mask] = np.take(col_means, np.where(nan_mask)[1])
    return geom.astype(np.float32)


def summarize_generated_vs_target(
    gen_xy_np,
    gen_latent_np,
    target_xy_np,
    target_latent_np,
    alpha_pred_np,
    alpha_true_np,
    case_nums_np=None,
    metric_definition="model a",
    extra_columns: dict[str, np.ndarray] | None = None,
):
    gen_xy_np = np.asarray(gen_xy_np, dtype=np.float32)
    gen_latent_np = np.asarray(gen_latent_np, dtype=np.float32)
    target_xy_np_arr = np.asarray(target_xy_np, dtype=np.float32)
    target_latent_np = np.asarray(target_latent_np, dtype=np.float32)
    alpha_pred_np = np.asarray(alpha_pred_np, dtype=np.float32).reshape(-1, 1)
    alpha_true_arr = np.asarray(alpha_true_np, dtype=np.float32).reshape(-1, 1)

    gen_xy_r_list = []
    target_xy_r_list = []
    kept_indices = []
    dropped_indices = []
    for i, (gen_xy_i, target_xy_i) in enumerate(zip(gen_xy_np, target_xy_np_arr)):
        gen_xy_ri = renorm_airfoil(gen_xy_i)
        target_xy_ri = renorm_airfoil(target_xy_i)
        if (
            gen_xy_ri is None
            or target_xy_ri is None
            or np.asarray(gen_xy_ri).ndim != 2
            or np.asarray(target_xy_ri).ndim != 2
            or np.asarray(gen_xy_ri).shape != np.asarray(target_xy_ri).shape
            or not np.all(np.isfinite(gen_xy_ri))
            or not np.all(np.isfinite(target_xy_ri))
        ):
            dropped_indices.append(int(i))
            continue
        gen_xy_r_list.append(np.asarray(gen_xy_ri, dtype=np.float32))
        target_xy_r_list.append(np.asarray(target_xy_ri, dtype=np.float32))
        kept_indices.append(int(i))

    if not kept_indices:
        raise RuntimeError(
            "No valid generated airfoils after renorm in summary. "
            f"generated_shape={gen_xy_np.shape}, "
            f"generated_has_nan={bool(np.isnan(gen_xy_np).any())}, "
            f"generated_has_inf={bool(np.isinf(gen_xy_np).any())}"
        )

    gen_xy_r = np.stack(gen_xy_r_list, axis=0).astype(np.float32)
    target_xy_r = np.stack(target_xy_r_list, axis=0).astype(np.float32)
    diff = gen_xy_r - target_xy_r
    sample_xy_mse = np.mean(diff ** 2, axis=(1, 2))
    sample_xy_mae = np.mean(np.abs(diff), axis=(1, 2))
    tip_l2_vals = []
    tip_upper_1_l2_vals = []
    tip_lower_1_l2_vals = []

    def _nearest_side_point_error(gen_xy_i: np.ndarray, target_xy_i: np.ndarray, side: str) -> float:
        tip_idx_i = int(np.argmin(target_xy_i[0]))
        tip_x_i = float(target_xy_i[0, tip_idx_i])
        tip_y_i = float(target_xy_i[1, tip_idx_i])
        front_mask = target_xy_i[0] <= (tip_x_i + 0.12)
        if side == "upper":
            side_mask = front_mask & (target_xy_i[1] >= tip_y_i)
        else:
            side_mask = front_mask & (target_xy_i[1] <= tip_y_i)
        candidate_idx = np.where(side_mask)[0]
        if candidate_idx.size == 0:
            return float("nan")
        candidate_idx = candidate_idx[np.argsort(target_xy_i[0, candidate_idx])]
        shoulder_idx = int(candidate_idx[min(1, len(candidate_idx) - 1)])
        target_point = target_xy_i[:, shoulder_idx]
        gen_points = np.transpose(gen_xy_i, (1, 0))
        return float(np.min(np.linalg.norm(gen_points - target_point[None, :], axis=1)))

    for gen_xy_i, target_xy_i in zip(gen_xy_r, target_xy_r):
        tip_idx_i = int(np.argmin(target_xy_i[0]))
        tip_l2_vals.append(float(np.linalg.norm(gen_xy_i[:, tip_idx_i] - target_xy_i[:, tip_idx_i])))
        tip_upper_1_l2_vals.append(_nearest_side_point_error(gen_xy_i, target_xy_i, side="upper"))
        tip_lower_1_l2_vals.append(_nearest_side_point_error(gen_xy_i, target_xy_i, side="lower"))

    geom_gen_list = []
    geom_true_list = []
    rows = []
    shape_mse_sum = 0.0
    shape_mae_sum = 0.0
    shape_pair_count = 0
    contour_ok = 0
    case_nums_arr = None if case_nums_np is None else np.asarray(case_nums_np)
    case_nums_valid = None if case_nums_arr is None else case_nums_arr[kept_indices]
    alpha_true_valid = alpha_true_arr[kept_indices]
    alpha_pred_valid = alpha_pred_np[kept_indices]
    gen_latent_valid = gen_latent_np[kept_indices]
    target_latent_valid = target_latent_np[kept_indices]
    extra_valid = {}
    if extra_columns:
        for key, values in extra_columns.items():
            extra_valid[key] = np.asarray(values)[kept_indices]

    for i in range(len(gen_xy_r)):
        stats_gen = airfoil_statistics(gen_xy_r[i])
        stats_true = airfoil_statistics(target_xy_r[i])
        if stats_gen is not None:
            contour_ok += 1
            geom_gen_list.append(stats_gen)
        if stats_true is not None:
            geom_true_list.append(stats_true)
        shape_dist = shape_distance(gen_xy_r[i], target_xy_r[i])
        if shape_dist is not None:
            shape_mse_sum += shape_dist["mse"] * shape_dist["numel"]
            shape_mae_sum += shape_dist["mae"] * shape_dist["numel"]
            shape_pair_count += shape_dist["numel"]

        row = {
            "sample_index": int(kept_indices[i]),
            "case_num": int(case_nums_valid[i]) if case_nums_valid is not None and i < len(case_nums_valid) else None,
            "xy_mse": float(sample_xy_mse[i]),
            "xy_mae": float(sample_xy_mae[i]),
            "aoa_true": float(alpha_true_valid[i, 0]),
            "aoa_pred": float(alpha_pred_valid[i, 0]),
            "latent_l2": float(np.mean((gen_latent_valid[i] - target_latent_valid[i]) ** 2)),
            "geom_gen_ok": stats_gen is not None,
            "geom_true_ok": stats_true is not None,
            "contour_extraction_ok": stats_gen is not None,
        }
        for key, values in extra_valid.items():
            value = values[i]
            if np.isscalar(value):
                row[key] = value.item() if hasattr(value, "item") else value
            else:
                row[key] = value.tolist()
        if stats_gen is not None:
            row.update({f"gen_{k}": float(v) for k, v in stats_gen.items()})
        if stats_true is not None:
            row.update({f"true_{k}": float(v) for k, v in stats_true.items()})
        rows.append(row)

    worst_xy_idx = int(np.nanargmax(sample_xy_mse)) if len(sample_xy_mse) else None
    alpha_err = alpha_pred_valid - alpha_true_valid
    metrics = {
        "metric_definition": metric_definition,
        "generated_samples": int(len(gen_xy_r)),
        "dropped_invalid_samples": int(len(dropped_indices)),
        "xy_mse": float(np.mean(diff ** 2)),
        "xy_mae": float(np.mean(np.abs(diff))),
        "xy_rmse": float(np.sqrt(np.mean(diff ** 2))),
        "xy_mse_sample_mean": float(np.nanmean(sample_xy_mse)),
        "xy_mse_sample_median": float(np.nanmedian(sample_xy_mse)),
        "xy_mse_sample_p90": float(np.nanpercentile(sample_xy_mse, 90)),
        "xy_mse_sample_p95": float(np.nanpercentile(sample_xy_mse, 95)),
        "xy_mse_sample_max": float(np.nanmax(sample_xy_mse)),
        "xy_mae_sample_mean": float(np.nanmean(sample_xy_mae)),
        "xy_mae_sample_median": float(np.nanmedian(sample_xy_mae)),
        "xy_worst_sample_index": worst_xy_idx,
        "xy_worst_case_num": int(case_nums_valid[worst_xy_idx]) if case_nums_valid is not None and worst_xy_idx is not None else None,
        "shape_mse": float(shape_mse_sum / shape_pair_count) if shape_pair_count > 0 else float("nan"),
        "shape_mae": float(shape_mae_sum / shape_pair_count) if shape_pair_count > 0 else float("nan"),
        "tip_error_l2": float(np.nanmean(np.asarray(tip_l2_vals, dtype=np.float32))) if tip_l2_vals else float("nan"),
        "tip_upper_1_error_l2": float(np.nanmean(np.asarray(tip_upper_1_l2_vals, dtype=np.float32))) if tip_upper_1_l2_vals else float("nan"),
        "tip_lower_1_error_l2": float(np.nanmean(np.asarray(tip_lower_1_l2_vals, dtype=np.float32))) if tip_lower_1_l2_vals else float("nan"),
        "latent_mse": float(np.mean((gen_latent_valid - target_latent_valid) ** 2)),
        "aoa_mae": float(np.mean(np.abs(alpha_err))),
        "aoa_rmse": float(np.sqrt(np.mean(alpha_err ** 2))),
        "aoa_true_mean": float(np.mean(alpha_true_valid)),
        "aoa_true_std": float(np.std(alpha_true_valid)),
        "aoa_pred_mean": float(np.mean(alpha_pred_valid)),
        "aoa_pred_std": float(np.std(alpha_pred_valid)),
        "aoa_bias": float(np.mean(alpha_err)),
        "aoa_corr": float(np.corrcoef(alpha_true_valid.reshape(-1), alpha_pred_valid.reshape(-1))[0, 1]) if len(alpha_true_valid) > 1 else float("nan"),
        "contour_extraction_success_rate": float(contour_ok / len(gen_xy_r)) if len(gen_xy_r) else float("nan"),
        "airfoil_statistics_generated_vs_true": {
            "max_thickness_generated": mean_stat(geom_gen_list, "max_thickness"),
            "max_thickness_true": mean_stat(geom_true_list, "max_thickness"),
            "mean_thickness_generated": mean_stat(geom_gen_list, "mean_thickness"),
            "mean_thickness_true": mean_stat(geom_true_list, "mean_thickness"),
            "x_max_thickness_generated": mean_stat(geom_gen_list, "x_max_thickness"),
            "x_max_thickness_true": mean_stat(geom_true_list, "x_max_thickness"),
            "max_camber_abs_generated": mean_stat(geom_gen_list, "max_camber_abs"),
            "max_camber_abs_true": mean_stat(geom_true_list, "max_camber_abs"),
            "mean_camber_generated": mean_stat(geom_gen_list, "mean_camber"),
            "mean_camber_true": mean_stat(geom_true_list, "mean_camber"),
            "x_max_camber_abs_generated": mean_stat(geom_gen_list, "x_max_camber_abs"),
            "x_max_camber_abs_true": mean_stat(geom_true_list, "x_max_camber_abs"),
            "le_thickness_mean_generated": mean_stat(geom_gen_list, "le_thickness_mean"),
            "le_thickness_mean_true": mean_stat(geom_true_list, "le_thickness_mean"),
            "le_thickness_max_generated": mean_stat(geom_gen_list, "le_thickness_max"),
            "le_thickness_max_true": mean_stat(geom_true_list, "le_thickness_max"),
            "le_camber_mean_generated": mean_stat(geom_gen_list, "le_camber_mean"),
            "le_camber_mean_true": mean_stat(geom_true_list, "le_camber_mean"),
        },
    }
    if dropped_indices:
        print(
            "summary dropped invalid samples after renorm:",
            dropped_indices[:20],
            "(truncated)" if len(dropped_indices) > 20 else "",
        )
    return metrics, pd.DataFrame(rows), np.asarray(kept_indices, dtype=np.int64), gen_xy_r, target_xy_r


def _choose_rollout_target_pos(strategy: str, current_pos: int, final_pos: int, step_idx: int) -> int:
    remaining = final_pos - current_pos
    if remaining <= 0:
        return final_pos
    if step_idx >= (ROLLOUT_MAX_STEPS - 1):
        return final_pos
    if strategy == "long_st":
        frac = 0.5
        offset = max(1, int(round(remaining * frac)))
    elif strategy == "medium_st":
        frac = 0.25
        offset = max(1, int(round(remaining * frac)))
    elif strategy == "short_st":
        frac = 0.125
        offset = max(1, int(round(remaining * frac)))
    elif strategy == "adapt_st":
        if remaining > 24:
            offset = max(1, int(round(remaining * 0.5)))
        elif remaining > 8:
            offset = max(1, int(round(remaining * 0.25)))
        elif remaining > 3:
            offset = max(1, int(round(remaining * 0.125)))
        else:
            offset = 1
    else:
        raise ValueError(f"Unknown rollout strategy: {strategy}")
    return min(final_pos, current_pos + offset)


def load_rollout_test_cases():
    if DATA_DIR is None:
        raise RuntimeError("DATA_DIR must be set to build rollout cases.")
    data_dir = Path(DATA_DIR)
    df_train, df_test, df_val = pd.read_pickle(data_dir / "train_test_val.pkl")
    del df_train, df_val
    _, airfoils_test, _ = pd.read_pickle(data_dir / "train_test_val_airfoils.pkl")
    df_test = df_test.reset_index(drop=True).copy()
    df_test["_row_idx"] = np.arange(len(df_test), dtype=np.int64)
    airfoils_test = np.asarray(airfoils_test, dtype=np.float32)
    cases = []
    for case_num, case_df in df_test.groupby("case_num", sort=True):
        case_df = case_df.sort_values("slice_num").reset_index(drop=True)
        init_candidates = case_df.index[case_df["initial"] == 1].tolist()
        final_candidates = case_df.index[case_df["final"] == 1].tolist()
        if not final_candidates:
            continue
        init_pos = int(init_candidates[0]) if init_candidates else 0
        final_pos = int(final_candidates[-1])
        if final_pos <= init_pos:
            continue
        row_indices = case_df["_row_idx"].to_numpy(dtype=np.int64)
        case_airfoils = airfoils_test[row_indices]
        cases.append(
            {
                "case_num": int(case_num),
                "slices": case_df["slice_num"].to_numpy(dtype=np.int64),
                "airfoils": np.asarray(case_airfoils, dtype=np.float32),
                "mach": case_df["mach"].to_numpy(dtype=np.float32),
                "reynolds": case_df["reynolds"].to_numpy(dtype=np.float32),
                "cl_target": case_df["cl_target"].to_numpy(dtype=np.float32),
                "area_target": case_df["area_target"].to_numpy(dtype=np.float32),
                "alpha": case_df["alpha"].to_numpy(dtype=np.float32),
                "init_pos": int(init_pos),
                "final_pos": int(final_pos),
            }
        )
    return cases


def plot_rollout_true_vs_generated(init_xy, target_xy, gen_xy, alpha_true, alpha_pred, plot_dir: Path, selected_indices=None):
    ensure_dir(plot_dir)
    if selected_indices is None:
        selected_indices = list(range(min(5, len(target_xy))))
    fig, ax = plt.subplots(len(selected_indices), 3, figsize=(12, 2.5 * len(selected_indices)))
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


def plot_rollout_step_chain(rollout_records, plot_dir: Path, selected_indices=None):
    ensure_dir(plot_dir)
    if not rollout_records:
        return
    if selected_indices is None:
        selected_indices = list(range(min(4, len(rollout_records))))
    n_rows = len(selected_indices)
    n_chain_cols = 5
    fig, ax = plt.subplots(n_rows, n_chain_cols + 1, figsize=(2.8 * (n_chain_cols + 1), 2.4 * n_rows))
    if n_rows == 1:
        ax = np.asarray([ax])
    for row, idx in enumerate(selected_indices):
        record = rollout_records[idx]
        chain_xy = record["chain_xy"]
        chain_slices = record["chain_slices"]
        chain_show_idx = np.linspace(0, len(chain_xy) - 1, num=min(n_chain_cols, len(chain_xy)), dtype=int)
        titles = [f"s{int(chain_slices[j])}" for j in chain_show_idx]
        xys = [chain_xy[j] for j in chain_show_idx]
        while len(xys) < n_chain_cols:
            xys.append(chain_xy[-1])
            titles.append(f"s{int(chain_slices[-1])}")
        for col in range(n_chain_cols):
            axis = ax[row, col]
            xy = xys[col]
            axis.plot(xy[0], xy[1], color="#9467bd" if col > 0 else "black", linewidth=1.2)
            axis.set_title(titles[col])
            axis.set_aspect("equal", adjustable="box")
            axis.axis("off")
        final_axis = ax[row, n_chain_cols]
        final_axis.plot(record["target_final_xy"][0], record["target_final_xy"][1], color="black", linewidth=1.2)
        final_axis.set_title(f"target s{int(record['target_final_slice'])}")
        final_axis.set_aspect("equal", adjustable="box")
        final_axis.axis("off")
        ax[row, 0].text(
            0.0,
            1.18,
            f"case {int(record['case_num'])} | steps={int(record['n_steps'])}",
            transform=ax[row, 0].transAxes,
            ha="left",
            va="bottom",
            fontsize=8,
        )
    plt.tight_layout()
    plt.savefig(plot_dir / "bezier_model_b_step_chain.png", dpi=200)
    plt.close(fig)


def evaluate_rollout_strategy(
    bae_model,
    unet,
    sampler,
    rollout_cases,
    strategy: str,
    geom_context_mean_std,
    device: str,
):
    old_auto_batch = getattr(bae_model, "auto_batch", False)
    if hasattr(bae_model, "change_auto_batch"):
        bae_model.change_auto_batch(True)
    records = []
    final_generated_xy = []
    final_target_xy = []
    final_init_xy = []
    final_generated_alpha = []
    final_target_alpha = []
    final_case_nums = []
    final_generated_latents = []
    final_target_latents = []
    step_counts = []

    try:
        with torch.no_grad():
            for case in rollout_cases:
                case_num = int(case["case_num"])
                slices = np.asarray(case["slices"], dtype=np.int64)
                airfoils = np.asarray(case["airfoils"], dtype=np.float32)
                init_pos = int(case["init_pos"])
                final_pos = int(case["final_pos"])
                current_pos = init_pos
                current_xy = np.asarray(airfoils[current_pos], dtype=np.float32)
                current_xy_r = renorm_airfoil(current_xy)
                if current_xy_r is not None:
                    current_xy = np.asarray(current_xy_r, dtype=np.float32)
                chain_xy = [current_xy.copy()]
                chain_slices = [int(slices[current_pos])]
                alpha_pred_last = float(case["alpha"][current_pos])

                for step_idx in range(ROLLOUT_MAX_STEPS):
                    if current_pos >= final_pos:
                        break
                    target_pos = _choose_rollout_target_pos(strategy, current_pos, final_pos, step_idx)
                    target_xy = np.asarray(airfoils[target_pos], dtype=np.float32)
                    current_area = calc_polygon_area(current_xy)
                    min_area = float(case["area_target"][target_pos]) * float(current_area)
                    c_np = np.asarray(
                        [[
                            float(case["mach"][target_pos]),
                            float(case["reynolds"][target_pos]),
                            float(case["cl_target"][target_pos]),
                            float(min_area),
                        ]],
                        dtype=np.float32,
                    )
                    geom_context_np = geometry_context_from_airfoils(current_xy[None, ...])
                    c_scaled = build_condition_input(
                        c_np,
                        start_slices=np.asarray([slices[current_pos]], dtype=np.int64),
                        target_slices=np.asarray([slices[target_pos]], dtype=np.int64),
                        final_slices=np.asarray([slices[final_pos]], dtype=np.int64),
                        geom_context_np=geom_context_np,
                        geom_context_mean_std=geom_context_mean_std,
                    )
                    init_t = torch.from_numpy(current_xy[None, ...].astype(np.float32)).to(device)
                    init_latent = bae_model.encode(init_t, z_ae_mode=True, scale_input=True)
                    noise_x = torch.randn_like(init_latent)
                    noise_alpha = torch.randn((1, 1), device=device)
                    c_t = torch.from_numpy(c_scaled).to(device).float()
                    gen_latent, alpha_scaled = sampler.sample_airfoil(unet, noise_x, noise_alpha, c_t, init_latent, T=sampler.T)
                    gen_xy_t, _, _ = bae_model.decode_z(gen_latent, z_ae_mode=True, denormalize_output=True, normalized_data=False)
                    alpha_pred = denormalize_tensor_with_stats(alpha_scaled, AOAS_MEAN_STD).detach().cpu().numpy().astype(np.float32)
                    current_xy = gen_xy_t.detach().cpu().numpy().astype(np.float32)[0]
                    current_xy_r = renorm_airfoil(current_xy)
                    if current_xy_r is not None:
                        current_xy = np.asarray(current_xy_r, dtype=np.float32)
                    alpha_pred_last = float(alpha_pred.reshape(-1)[0])
                    current_pos = int(target_pos)
                    chain_xy.append(current_xy.copy())
                    chain_slices.append(int(slices[current_pos]))

                final_generated_xy.append(current_xy.copy())
                final_target_xy.append(np.asarray(airfoils[final_pos], dtype=np.float32))
                final_init_xy.append(np.asarray(airfoils[init_pos], dtype=np.float32))
                final_generated_alpha.append(alpha_pred_last)
                final_target_alpha.append(float(case["alpha"][final_pos]))
                final_case_nums.append(case_num)
                final_generated_latents.append(encode_airfoils(bae_model, current_xy[None, ...], device=device)[0])
                final_target_latents.append(encode_airfoils(bae_model, airfoils[final_pos:final_pos + 1], device=device)[0])
                step_counts.append(len(chain_xy) - 1)
                records.append(
                    {
                        "case_num": case_num,
                        "chain_xy": [np.asarray(xy, dtype=np.float32) for xy in chain_xy],
                        "chain_slices": [int(v) for v in chain_slices],
                        "n_steps": int(len(chain_xy) - 1),
                        "target_final_slice": int(slices[final_pos]),
                        "target_final_xy": np.asarray(airfoils[final_pos], dtype=np.float32),
                    }
                )
    finally:
        if hasattr(bae_model, "change_auto_batch"):
            bae_model.change_auto_batch(old_auto_batch)

    metrics, per_case_df, kept_idx, gen_xy_r, target_xy_r = summarize_generated_vs_target(
        np.asarray(final_generated_xy, dtype=np.float32),
        np.asarray(final_generated_latents, dtype=np.float32),
        np.asarray(final_target_xy, dtype=np.float32),
        np.asarray(final_target_latents, dtype=np.float32),
        np.asarray(final_generated_alpha, dtype=np.float32).reshape(-1, 1),
        np.asarray(final_target_alpha, dtype=np.float32).reshape(-1, 1),
        case_nums_np=np.asarray(final_case_nums, dtype=np.int64),
        metric_definition=f"multi-step rollout final vs target final ({strategy})",
        extra_columns={"rollout_steps": np.asarray(step_counts, dtype=np.int64)},
    )
    metrics["strategy"] = str(strategy)
    metrics["rollout_cases"] = int(len(rollout_cases))
    metrics["rollout_steps_mean"] = float(np.mean(step_counts)) if step_counts else float("nan")
    metrics["rollout_steps_median"] = float(np.median(step_counts)) if step_counts else float("nan")
    metrics["rollout_steps_max"] = int(np.max(step_counts)) if step_counts else 0

    return metrics, per_case_df, records, kept_idx, gen_xy_r, target_xy_r, np.asarray(final_init_xy, dtype=np.float32), np.asarray(final_target_alpha, dtype=np.float32).reshape(-1, 1), np.asarray(final_generated_alpha, dtype=np.float32).reshape(-1, 1)


def evaluate_generation(
    bae_model,
    unet,
    sampler,
    init_xy_np,
    target_xy_np,
    c_np,
    alpha_true_np,
    device: str,
    case_nums_np=None,
    start_slices_np=None,
    target_slices_np=None,
    final_slices_np=None,
    geom_context_np=None,
    geom_context_mean_std=None,
):
    c_scaled = build_condition_input(
        c_np,
        start_slices=start_slices_np,
        target_slices=target_slices_np,
        final_slices=final_slices_np,
        geom_context_np=geom_context_np,
        geom_context_mean_std=geom_context_mean_std,
    )

    unet.eval()
    bae_model.eval()
    with torch.no_grad():
        old_auto_batch = getattr(bae_model, "auto_batch", False)
        bae_model.change_auto_batch(True)
        init_t = torch.from_numpy(np.asarray(init_xy_np, dtype=np.float32)).to(device)
        target_t = torch.from_numpy(np.asarray(target_xy_np, dtype=np.float32)).to(device)
        c_t = torch.from_numpy(c_scaled).to(device)
        alpha_t = torch.from_numpy(np.asarray(alpha_true_np, dtype=np.float32).reshape(-1, 1)).to(device)
        init_latent = bae_model.encode(init_t, z_ae_mode=True, scale_input=True)
        target_latent = bae_model.encode(target_t, z_ae_mode=True, scale_input=True)
        noise_x = torch.randn_like(target_latent)
        noise_alpha = torch.randn_like(alpha_t)
        gen_latent, alpha_scaled = sampler.sample_airfoil(unet, noise_x, noise_alpha, c_t, init_latent, T=sampler.T)
        gen_xy, _, _ = bae_model.decode_z(gen_latent, z_ae_mode=True, denormalize_output=True, normalized_data=False)
        bae_model.change_auto_batch(old_auto_batch)
        alpha_pred = denormalize_tensor_with_stats(alpha_scaled, AOAS_MEAN_STD)

    gen_xy_np = gen_xy.detach().cpu().numpy().astype(np.float32)
    gen_latent_np = gen_latent.detach().cpu().numpy().astype(np.float32)
    target_latent_np = target_latent.detach().cpu().numpy().astype(np.float32)
    alpha_pred_np = alpha_pred.detach().cpu().numpy().astype(np.float32).reshape(-1, 1)
    alpha_true_arr = np.asarray(alpha_true_np, dtype=np.float32).reshape(-1, 1)

    gen_xy_r_list = []
    target_xy_r_list = []
    kept_indices = []
    dropped_indices = []
    target_xy_np_arr = np.asarray(target_xy_np, dtype=np.float32)
    for i, (gen_xy_i, target_xy_i) in enumerate(zip(gen_xy_np, target_xy_np_arr)):
        gen_xy_ri = renorm_airfoil(gen_xy_i)
        target_xy_ri = renorm_airfoil(target_xy_i)
        if (
            gen_xy_ri is None
            or target_xy_ri is None
            or np.asarray(gen_xy_ri).ndim != 2
            or np.asarray(target_xy_ri).ndim != 2
            or np.asarray(gen_xy_ri).shape != np.asarray(target_xy_ri).shape
            or not np.all(np.isfinite(gen_xy_ri))
            or not np.all(np.isfinite(target_xy_ri))
        ):
            dropped_indices.append(int(i))
            continue
        gen_xy_r_list.append(np.asarray(gen_xy_ri, dtype=np.float32))
        target_xy_r_list.append(np.asarray(target_xy_ri, dtype=np.float32))
        kept_indices.append(int(i))

    if not kept_indices:
        raise RuntimeError(
            "No valid generated airfoils after renorm in evaluate_generation. "
            f"generated_shape={gen_xy_np.shape}, "
            f"generated_has_nan={bool(np.isnan(gen_xy_np).any())}, "
            f"generated_has_inf={bool(np.isinf(gen_xy_np).any())}"
        )

    gen_xy_r = np.stack(gen_xy_r_list, axis=0).astype(np.float32)
    target_xy_r = np.stack(target_xy_r_list, axis=0).astype(np.float32)
    diff = gen_xy_r - target_xy_r
    sample_xy_mse = np.mean(diff ** 2, axis=(1, 2))
    sample_xy_mae = np.mean(np.abs(diff), axis=(1, 2))
    tip_l2_vals = []
    tip_upper_1_l2_vals = []
    tip_lower_1_l2_vals = []

    def _nearest_side_point_error(gen_xy_i: np.ndarray, target_xy_i: np.ndarray, side: str) -> float:
        tip_idx_i = int(np.argmin(target_xy_i[0]))
        tip_x_i = float(target_xy_i[0, tip_idx_i])
        tip_y_i = float(target_xy_i[1, tip_idx_i])
        front_mask = target_xy_i[0] <= (tip_x_i + 0.12)
        if side == "upper":
            side_mask = front_mask & (target_xy_i[1] >= tip_y_i)
        else:
            side_mask = front_mask & (target_xy_i[1] <= tip_y_i)
        candidate_idx = np.where(side_mask)[0]
        if candidate_idx.size == 0:
            return float("nan")
        candidate_idx = candidate_idx[np.argsort(target_xy_i[0, candidate_idx])]
        shoulder_idx = int(candidate_idx[min(1, len(candidate_idx) - 1)])
        target_point = target_xy_i[:, shoulder_idx]
        gen_points = np.transpose(gen_xy_i, (1, 0))
        return float(np.min(np.linalg.norm(gen_points - target_point[None, :], axis=1)))

    for gen_xy_i, target_xy_i in zip(gen_xy_r, target_xy_r):
        tip_idx_i = int(np.argmin(target_xy_i[0]))
        tip_l2_vals.append(float(np.linalg.norm(gen_xy_i[:, tip_idx_i] - target_xy_i[:, tip_idx_i])))
        tip_upper_1_l2_vals.append(_nearest_side_point_error(gen_xy_i, target_xy_i, side="upper"))
        tip_lower_1_l2_vals.append(_nearest_side_point_error(gen_xy_i, target_xy_i, side="lower"))

    geom_gen_list = []
    geom_true_list = []
    rows = []
    shape_mse_sum = 0.0
    shape_mae_sum = 0.0
    shape_pair_count = 0
    contour_ok = 0
    case_nums_arr = None if case_nums_np is None else np.asarray(case_nums_np)
    case_nums_valid = None if case_nums_arr is None else case_nums_arr[kept_indices]
    alpha_true_valid = alpha_true_arr[kept_indices]
    alpha_pred_valid = alpha_pred_np[kept_indices]
    gen_latent_valid = gen_latent_np[kept_indices]
    target_latent_valid = target_latent_np[kept_indices]
    for i in range(len(gen_xy_r)):
        stats_gen = airfoil_statistics(gen_xy_r[i])
        stats_true = airfoil_statistics(target_xy_r[i])
        if stats_gen is not None:
            contour_ok += 1
            geom_gen_list.append(stats_gen)
        if stats_true is not None:
            geom_true_list.append(stats_true)
        shape_dist = shape_distance(gen_xy_r[i], target_xy_r[i])
        if shape_dist is not None:
            shape_mse_sum += shape_dist["mse"] * shape_dist["numel"]
            shape_mae_sum += shape_dist["mae"] * shape_dist["numel"]
            shape_pair_count += shape_dist["numel"]

        row = {
            "sample_index": int(kept_indices[i]),
            "case_num": int(case_nums_valid[i]) if case_nums_valid is not None and i < len(case_nums_valid) else None,
            "xy_mse": float(sample_xy_mse[i]),
            "xy_mae": float(sample_xy_mae[i]),
            "aoa_true": float(alpha_true_valid[i, 0]),
            "aoa_pred": float(alpha_pred_valid[i, 0]),
            "latent_l2": float(np.mean((gen_latent_valid[i] - target_latent_valid[i]) ** 2)),
            "geom_gen_ok": stats_gen is not None,
            "geom_true_ok": stats_true is not None,
            "contour_extraction_ok": stats_gen is not None,
        }
        if stats_gen is not None:
            row.update({f"gen_{k}": float(v) for k, v in stats_gen.items()})
        if stats_true is not None:
            row.update({f"true_{k}": float(v) for k, v in stats_true.items()})
        rows.append(row)

    worst_xy_idx = int(np.nanargmax(sample_xy_mse)) if len(sample_xy_mse) else None
    alpha_err = alpha_pred_valid - alpha_true_valid
    metrics = {
        "metric_definition": "model a",
        "generated_samples": int(len(gen_xy_r)),
        "dropped_invalid_samples": int(len(dropped_indices)),
        "xy_mse": float(np.mean(diff ** 2)),
        "xy_mae": float(np.mean(np.abs(diff))),
        "xy_rmse": float(np.sqrt(np.mean(diff ** 2))),
        "xy_mse_sample_mean": float(np.nanmean(sample_xy_mse)),
        "xy_mse_sample_median": float(np.nanmedian(sample_xy_mse)),
        "xy_mse_sample_p90": float(np.nanpercentile(sample_xy_mse, 90)),
        "xy_mse_sample_p95": float(np.nanpercentile(sample_xy_mse, 95)),
        "xy_mse_sample_max": float(np.nanmax(sample_xy_mse)),
        "xy_mae_sample_mean": float(np.nanmean(sample_xy_mae)),
        "xy_mae_sample_median": float(np.nanmedian(sample_xy_mae)),
        "xy_worst_sample_index": worst_xy_idx,
        "xy_worst_case_num": int(case_nums_valid[worst_xy_idx]) if case_nums_valid is not None and worst_xy_idx is not None else None,
        "shape_mse": float(shape_mse_sum / shape_pair_count) if shape_pair_count > 0 else float("nan"),
        "shape_mae": float(shape_mae_sum / shape_pair_count) if shape_pair_count > 0 else float("nan"),
        "tip_error_l2": float(np.nanmean(np.asarray(tip_l2_vals, dtype=np.float32))) if tip_l2_vals else float("nan"),
        "tip_upper_1_error_l2": float(np.nanmean(np.asarray(tip_upper_1_l2_vals, dtype=np.float32))) if tip_upper_1_l2_vals else float("nan"),
        "tip_lower_1_error_l2": float(np.nanmean(np.asarray(tip_lower_1_l2_vals, dtype=np.float32))) if tip_lower_1_l2_vals else float("nan"),
        "latent_mse": float(np.mean((gen_latent_valid - target_latent_valid) ** 2)),
        "aoa_mae": float(np.mean(np.abs(alpha_err))),
        "aoa_rmse": float(np.sqrt(np.mean(alpha_err ** 2))),
        "aoa_true_mean": float(np.mean(alpha_true_valid)),
        "aoa_true_std": float(np.std(alpha_true_valid)),
        "aoa_pred_mean": float(np.mean(alpha_pred_valid)),
        "aoa_pred_std": float(np.std(alpha_pred_valid)),
        "aoa_bias": float(np.mean(alpha_err)),
        "aoa_corr": float(np.corrcoef(alpha_true_valid.reshape(-1), alpha_pred_valid.reshape(-1))[0, 1]) if len(alpha_true_valid) > 1 else float("nan"),
        "contour_extraction_success_rate": float(contour_ok / len(gen_xy_r)) if len(gen_xy_r) else float("nan"),
        "airfoil_statistics_generated_vs_true": {
            "max_thickness_generated": mean_stat(geom_gen_list, "max_thickness"),
            "max_thickness_true": mean_stat(geom_true_list, "max_thickness"),
            "mean_thickness_generated": mean_stat(geom_gen_list, "mean_thickness"),
            "mean_thickness_true": mean_stat(geom_true_list, "mean_thickness"),
            "x_max_thickness_generated": mean_stat(geom_gen_list, "x_max_thickness"),
            "x_max_thickness_true": mean_stat(geom_true_list, "x_max_thickness"),
            "max_camber_abs_generated": mean_stat(geom_gen_list, "max_camber_abs"),
            "max_camber_abs_true": mean_stat(geom_true_list, "max_camber_abs"),
            "mean_camber_generated": mean_stat(geom_gen_list, "mean_camber"),
            "mean_camber_true": mean_stat(geom_true_list, "mean_camber"),
            "x_max_camber_abs_generated": mean_stat(geom_gen_list, "x_max_camber_abs"),
            "x_max_camber_abs_true": mean_stat(geom_true_list, "x_max_camber_abs"),
            "le_thickness_mean_generated": mean_stat(geom_gen_list, "le_thickness_mean"),
            "le_thickness_mean_true": mean_stat(geom_true_list, "le_thickness_mean"),
            "le_thickness_max_generated": mean_stat(geom_gen_list, "le_thickness_max"),
            "le_thickness_max_true": mean_stat(geom_true_list, "le_thickness_max"),
            "le_camber_mean_generated": mean_stat(geom_gen_list, "le_camber_mean"),
            "le_camber_mean_true": mean_stat(geom_true_list, "le_camber_mean"),
        },
    }
    if dropped_indices:
        print(
            "evaluate_generation dropped invalid samples after renorm:",
            dropped_indices[:20],
            "(truncated)" if len(dropped_indices) > 20 else "",
        )
    return metrics, pd.DataFrame(rows)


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
    def _default(value):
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
        json.dump(obj, f, indent=2, default=_default)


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


def compute_thickness_sample_weights(target_xy_np: np.ndarray) -> np.ndarray:
    thicknesses = []
    x_max_thicknesses = []
    for xy in np.asarray(target_xy_np, dtype=np.float32):
        stats = airfoil_statistics(renorm_airfoil(xy))
        if stats is None or not np.isfinite(stats.get("max_thickness", np.nan)):
            thicknesses.append(np.nan)
            x_max_thicknesses.append(np.nan)
        else:
            thicknesses.append(float(stats["max_thickness"]))
            x_max_thicknesses.append(float(stats.get("x_max_thickness", np.nan)))
    thicknesses = np.asarray(thicknesses, dtype=np.float32)
    x_max_thicknesses = np.asarray(x_max_thicknesses, dtype=np.float32)
    finite_mask = np.isfinite(thicknesses) & np.isfinite(x_max_thicknesses)
    if not np.any(finite_mask):
        return np.ones(len(thicknesses), dtype=np.float32)

    finite_t = thicknesses[finite_mask]
    t_min = float(np.min(finite_t))
    t_max = float(np.max(finite_t))
    denom = max(t_max - t_min, 1e-8)
    normalized = np.ones_like(thicknesses, dtype=np.float32)
    normalized[finite_mask] = (thicknesses[finite_mask] - t_min) / denom
    thickness_focus = np.power(1.0 - normalized, DDM_THICKNESS_WEIGHT_POWER)

    finite_x = x_max_thicknesses[finite_mask]
    x_min = float(np.min(finite_x))
    x_max = float(np.max(finite_x))
    x_denom = max(x_max - x_min, 1e-8)
    x_normalized = np.ones_like(x_max_thicknesses, dtype=np.float32)
    x_normalized[finite_mask] = (x_max_thicknesses[finite_mask] - x_min) / x_denom
    x_focus = np.power(1.0 - x_normalized, DDM_XMAX_WEIGHT_POWER)

    combined_focus = thickness_focus
    combined_focus[finite_mask] = (
        (1.0 - DDM_XMAX_WEIGHT_BLEND) * thickness_focus[finite_mask]
        + DDM_XMAX_WEIGHT_BLEND * x_focus[finite_mask]
    )
    weights = DDM_THICKNESS_WEIGHT_MIN + (DDM_THICKNESS_WEIGHT_MAX - DDM_THICKNESS_WEIGHT_MIN) * combined_focus
    weights = np.where(finite_mask, weights, 1.0).astype(np.float32)
    return weights


def save_loss_csv(path: Path, epochs, losses) -> None:
    pd.DataFrame({
        "epoch": list(epochs),
        "loss": list(losses),
    }).to_csv(path, index=False)


def as_list(values):
    if isinstance(values, np.ndarray):
        return values.tolist()
    return list(values)


def moving_average(values, window: int):
    vals = np.asarray(values, dtype=np.float64)
    if vals.size == 0:
        return vals
    series = pd.Series(vals)
    return series.rolling(window=int(window), min_periods=1).mean().to_numpy()


def plateau_summary(epochs, losses, smooth_window=200, future_window=200, thresholds=(0.01, 0.005)):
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

    smooth = moving_average(losses_arr, smooth_window)
    best_idx = int(np.argmin(smooth))
    summary = {
        "smooth_window": int(smooth_window),
        "future_window": int(future_window),
        "best_epoch_smooth": int(epochs_arr[best_idx]),
        "best_loss_smooth": float(smooth[best_idx]),
    }

    threshold_map = {
        0.01: "plateau_epoch_rel_1pct",
        0.005: "plateau_epoch_rel_0p5pct",
    }
    for thr in thresholds:
        found_epoch = None
        for i in range(max(0, len(smooth) - int(future_window))):
            current = float(smooth[i])
            future_min = float(np.min(smooth[i:i + int(future_window)]))
            rel_improvement = 0.0 if current <= 1e-12 else (current - future_min) / current
            if rel_improvement <= float(thr):
                found_epoch = int(epochs_arr[i])
                break
        summary[threshold_map.get(float(thr), f"plateau_epoch_rel_{thr}")] = found_epoch
    return summary


def _flatten_metrics(section: str, data, prefix=""):
    rows = []
    if isinstance(data, dict):
        for key, value in data.items():
            next_prefix = f"{prefix}.{key}" if prefix else str(key)
            rows.extend(_flatten_metrics(section, value, next_prefix))
    elif isinstance(data, (list, tuple)):
        for idx, value in enumerate(data):
            next_prefix = f"{prefix}[{idx}]"
            rows.extend(_flatten_metrics(section, value, next_prefix))
    else:
        rows.append({
            "section": section,
            "metric": prefix,
            "value": data,
        })
    return rows


def save_metrics_summary_csv(path: Path, ae_metrics: dict, ddm_metrics: dict) -> None:
    rows = []
    rows.extend(_flatten_metrics("AE", ae_metrics))
    rows.extend(_flatten_metrics("DDM", ddm_metrics))
    df = pd.DataFrame(rows)
    if "value" in df.columns:
        df["value"] = df["value"].apply(
            lambda v: _format_metric_float(float(v)) if isinstance(v, (float, np.floating)) else v
        )
    df.to_csv(path, index=False)


def build_repro_metadata(device: str) -> dict:
    meta = {
        "torch_version": torch.__version__,
        "numpy_version": np.__version__,
        "pandas_version": pd.__version__,
        "device": device,
        "seed": SEED,
        "python_version": sys.version,
        "python_executable": sys.executable,
        "platform": platform.platform(),
        "hostname": socket.gethostname(),
        "ae_config": {
            "n_control_points": AE_N_CONTROL_POINTS,
            "n_data_points": AE_N_DATA_POINTS,
            "cp_layers": AE_CP_LAYERS,
            "w_layers": AE_W_LAYERS,
            "batch_size": AE_BATCH_SIZE,
            "epochs": AE_EPOCHS,
            "reg_fac": AE_REG_FAC,
            "lr_init": AE_LR_INIT,
            "T_max": AE_SCHED_T_MAX,
            "x_scaler": AE_X_SCALER,
            "y_scaler": AE_Y_SCALER,
            "loading_ae": LOADING_AE,
        },
        "ddm_config": {
        "weights": DDM_WEIGHTS,
        "loss_type": DDM_LOSS_TYPE,
        "huber_delta": DDM_HUBER_DELTA,
        "train_epochs": DDM_TRAIN_EPOCHS,
            "sampler_cfg": SAMPLER_CFG,
            "unet_cfg": UNET_CFG,
            "params_mean_std": [PARAMS_MEAN_STD[0].tolist(), PARAMS_MEAN_STD[1].tolist()],
            "aoas_mean_std": list(AOAS_MEAN_STD),
            "loading_ddm": LOADING_DDM,
        },
    }
    if device == "cuda" and torch.cuda.is_available():
        meta["cuda_device_name"] = torch.cuda.get_device_name(0)
        meta["cuda_version"] = torch.version.cuda
    return meta

#returns only the fraction of the training data
def subset_fraction(*arrays):
    if TRAIN_FRACTION >= 100.0:
        return arrays
    n_total = len(arrays[0])
    n_keep = max(1, int(round(n_total * (TRAIN_FRACTION / 100.0))))
    return tuple(arr[:n_keep] for arr in arrays)


def build_ae() -> BAE:
    return BAE(
        n_control_points=AE_N_CONTROL_POINTS,
        n_data_points=AE_N_DATA_POINTS,
        cp_layers=AE_CP_LAYERS,
        w_layers=AE_W_LAYERS,
        batch_size=AE_BATCH_SIZE,
        auto_batch=True,
        w_multiplier=AE_W_MULTIPLIER,
        free_w_multiplier=AE_FREE_W_MULTIPLIER,
        w_min=AE_W_MIN,
        unrestricted=AE_UNRESTRICTED,
        tip_structure=AE_TIP_STRATEGY,
        decoder_mode=AE_DECODER_MODE,
        x_scaler=AE_X_SCALER,
        y_scaler=AE_Y_SCALER,
    )


def build_unet() -> UNET:
    return UNET(**UNET_CFG)


def build_sampler() -> BaselineSampler_AoA:
    return BaselineSampler_AoA(**SAMPLER_CFG)


def normalize_xy(x_np: np.ndarray) -> np.ndarray:
    x = np.asarray(x_np, dtype=np.float32).copy()
    x[:, 0, :] = (x[:, 0, :] - AE_X_SCALER[0]) * AE_X_SCALER[1]
    x[:, 1, :] = (x[:, 1, :] - AE_Y_SCALER[0]) * AE_Y_SCALER[1]
    return x

#xy -> latent
def encode_airfoils(bae_model: BAE, x_np: np.ndarray, device: str, batch_size: int = 512) -> np.ndarray:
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

#train the AE when not loading.
def train_ae(bae_model: BAE, train_np: np.ndarray, test_np: np.ndarray, device: str) -> None:
    ensure_dir(Path("model_data") / "model_checkpoints")
    bezier_train = torch.tensor(normalize_xy(train_np), dtype=torch.float32)
    bezier_test = torch.tensor(normalize_xy(test_np), dtype=torch.float32)
    bae_model.train_bae(
        bezier_train,
        bezier_test,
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
        bezier_save_name="main_bezier_autoencoder",
        bae_stats_save_name="main_bezier_autoencoder_stats",
        use_fourier_features=False,
        loss_config=AE_LOSS_CONFIG,
    )
    bae_model.eval()

#train / load AE 
def train_or_load_ae(bae_model: BAE, train_np: np.ndarray, test_np: np.ndarray, device: str):
    ensure_dir(AE_CHECKPOINT_DIR)
    if LOADING_AE and USE_SHARED_MODEL_B_AE:
        source_state_path = None
        source_stats_path = None
        if MODEL_B_AE_TEST_STATE_PATH.exists():
            source_state_path = MODEL_B_AE_TEST_STATE_PATH
            source_stats_path = MODEL_B_AE_TEST_STATS_PATH if MODEL_B_AE_TEST_STATS_PATH.exists() else None
        elif MODEL_B_AE_STATE_PATH.exists():
            source_state_path = MODEL_B_AE_STATE_PATH
            source_stats_path = MODEL_B_AE_STATS_PATH if MODEL_B_AE_STATS_PATH.exists() else None
        if source_state_path is not None:
            print(f"Copying shared AE checkpoint from model_b: {source_state_path}")
            import shutil
            shutil.copy2(source_state_path, AE_STATE_PATH)
            if source_stats_path is not None:
                shutil.copy2(source_stats_path, AE_STATS_PATH)
    if LOADING_AE and AE_STATE_PATH.exists() and not AE_STATS_PATH.exists():
        print("AE state exists but stats are missing; proceeding with checkpoint load and empty stats.")
    #take checkpoint if exist
    if LOADING_AE and AE_STATE_PATH.exists():
        print(f"Loading AE checkpoint: {AE_STATE_PATH}")
        bae_model.load_state_dict(torch.load(AE_STATE_PATH, map_location=device, weights_only=False))
        bae_model.to(device)
        bae_model.eval()
        ae_stats = _load_ae_stats_file(AE_STATS_PATH)
        return bae_model, ae_stats, True
    
    #or train fresh
    print("Training AE from scratch.")
    train_ae(bae_model, train_np, test_np, device=device)
    torch.save(bae_model.state_dict(), AE_STATE_PATH)
    internal_stats_path = Path("model_data") / "model_checkpoints" / "main_bezier_autoencoder_stats"
    if internal_stats_path.exists():
        ae_stats = _load_ae_stats_file(internal_stats_path)
    else:
        ae_stats = {"train_loss": [], "test_loss": [], "test_loss_mse": []}
    torch.save(ae_stats, AE_STATS_PATH)
    return bae_model, ae_stats, False

# train when not loading 
def train_ddm(
    bae_model: BAE,
    init_train_np: np.ndarray,
    target_train_np: np.ndarray,
    c_train_np: np.ndarray,
    alpha_train_np: np.ndarray,
    geom_context_train_np: np.ndarray | None,
    pair_start_slice_train_np: np.ndarray | None,
    pair_target_slice_train_np: np.ndarray | None,
    pair_final_slice_train_np: np.ndarray | None,
    init_test_np: np.ndarray,
    target_test_np: np.ndarray,
    c_test_np: np.ndarray,
    alpha_test_np: np.ndarray,
    geom_context_test_np: np.ndarray | None,
    pair_start_slice_test_np: np.ndarray | None,
    pair_target_slice_test_np: np.ndarray | None,
    pair_final_slice_test_np: np.ndarray | None,
    device: str,
    case_nums_test_np: np.ndarray | None = None,
    pair_stage_test_np: np.ndarray | None = None,
    metrics_dir: Path | None = None,
    csv_dir: Path | None = None,
):
    latent_train = encode_airfoils(bae_model, target_train_np, device=device)
    latent_init_train = encode_airfoils(bae_model, init_train_np, device=device)
    latent_test = encode_airfoils(bae_model, target_test_np, device=device)
    latent_init_test = encode_airfoils(bae_model, init_test_np, device=device)
    train_sample_weights_np = compute_thickness_sample_weights(target_train_np) if DDM_USE_THICKNESS_SAMPLE_WEIGHTING else np.ones(len(target_train_np), dtype=np.float32)
    geom_context_train_stats = geometry_context_mean_std(geom_context_train_np) if geom_context_train_np is not None else None

    if DDM_USE_THICKNESS_SAMPLE_WEIGHTING:
        finite_weights = train_sample_weights_np[np.isfinite(train_sample_weights_np)]
        if finite_weights.size > 0:
            print(
                "DDM thickness sample weighting active:",
                f"min={float(np.min(finite_weights)):.3f},",
                f"mean={float(np.mean(finite_weights)):.3f},",
                f"max={float(np.max(finite_weights)):.3f}",
            )

    dataset_train = TensorDataset(
        torch.from_numpy(latent_train.astype(np.float32)),
        torch.from_numpy(normalize_with_stats(np.asarray(alpha_train_np, dtype=np.float32).reshape(-1, 1), AOAS_MEAN_STD)),
        torch.from_numpy(
            build_condition_input(
                np.asarray(c_train_np, dtype=np.float32),
                start_slices=pair_start_slice_train_np,
                target_slices=pair_target_slice_train_np,
                final_slices=pair_final_slice_train_np,
                geom_context_np=geom_context_train_np,
                geom_context_mean_std=geom_context_train_stats,
            )
        ),
        torch.from_numpy(latent_init_train.astype(np.float32)),
        torch.from_numpy(train_sample_weights_np.astype(np.float32)),
    )
    dataset_test = TensorDataset(
        torch.from_numpy(latent_test.astype(np.float32)),
        torch.from_numpy(normalize_with_stats(np.asarray(alpha_test_np, dtype=np.float32).reshape(-1, 1), AOAS_MEAN_STD)),
        torch.from_numpy(
            build_condition_input(
                np.asarray(c_test_np, dtype=np.float32),
                start_slices=pair_start_slice_test_np,
                target_slices=pair_target_slice_test_np,
                final_slices=pair_final_slice_test_np,
                geom_context_np=geom_context_test_np,
                geom_context_mean_std=geom_context_train_stats,
            )
        ),
        torch.from_numpy(latent_init_test.astype(np.float32)),
    )

    unet = build_unet().to(device)
    sampler = build_sampler()
    ddm = DDM(
        unet=unet,
        sampler=sampler,
        bae_model=bae_model,
        params_mean_std=PARAMS_MEAN_STD,
        aoas_mean_std=AOAS_MEAN_STD,
        name=DDM_NAME,
        weights=DDM_WEIGHTS,
        apply_reg=DDM_APPLY_REG,
        reg_factor=DDM_REG_FACTOR,
        reg_exp=DDM_REG_EXP,
        punish_tail_crossing=DDM_PUNISH_TAIL_CROSSING,
        geom_reg_weight=DDM_GEOM_REG_WEIGHT,
        lower_surface_weight=DDM_LOWER_SURFACE_WEIGHT,
        decoded_thickness_weight=DDM_DECODED_THICKNESS_WEIGHT,
        decoded_thickness_le_weight=DDM_DECODED_THICKNESS_LE_WEIGHT,
        decoded_thickness_le_x=DDM_DECODED_THICKNESS_LE_X,
        decoded_upper_curvature_weight=DDM_DECODED_UPPER_CURVATURE_WEIGHT,
        decoded_upper_curvature_x=DDM_DECODED_UPPER_CURVATURE_X,
        decoded_front_contour_weight=DDM_DECODED_FRONT_CONTOUR_WEIGHT,
        decoded_front_contour_x=DDM_DECODED_FRONT_CONTOUR_X,
        decoded_front_contour_lower_weight=DDM_DECODED_FRONT_CONTOUR_LOWER_WEIGHT,
        loss_type=DDM_LOSS_TYPE,
        huber_delta=DDM_HUBER_DELTA,
        opt_lr=DDM_OPT_LR,
        opt_betas=DDM_OPT_BETAS,
        opt_eps=DDM_OPT_EPS,
        lr_scheduler=DDM_LR_SCHEDULER,
        ReduceLROnPlateau_mode=DDM_RLROP_MODE,
        ReduceLROnPlateau_factor=DDM_RLROP_FACTOR,
        ReduceLROnPlateau_patience=DDM_RLROP_PATIENCE,
        checkpoint=None,
        train_mode=True,
    )

    dataset_test_eval = TensorDataset(
        torch.from_numpy(np.asarray(init_test_np, dtype=np.float32)),
        torch.from_numpy(np.asarray(target_test_np, dtype=np.float32)),
        torch.from_numpy(
            build_condition_input(
                np.asarray(c_test_np, dtype=np.float32),
                start_slices=pair_start_slice_test_np,
                target_slices=pair_target_slice_test_np,
                final_slices=pair_final_slice_test_np,
                geom_context_np=geom_context_test_np,
                geom_context_mean_std=geom_context_train_stats,
            )
        ),
        torch.from_numpy(normalize_with_stats(np.asarray(alpha_test_np, dtype=np.float32).reshape(-1, 1), AOAS_MEAN_STD)),
        torch.from_numpy(np.asarray(alpha_test_np, dtype=np.float32).reshape(-1, 1)),
    )
    test_loader_eval = DataLoader(dataset_test_eval, batch_size=DDM_BATCH_TEST, shuffle=False, drop_last=False)
    snapshot_rows = []
    pair_stage_test_arr = np.asarray(pair_stage_test_np, dtype=object) if pair_stage_test_np is not None else None

    def _subset_test_loader(indices_np: np.ndarray):
        return DataLoader(
            TensorDataset(
                torch.from_numpy(np.asarray(init_test_np[indices_np], dtype=np.float32)),
                torch.from_numpy(np.asarray(target_test_np[indices_np], dtype=np.float32)),
                torch.from_numpy(
                    build_condition_input(
                        np.asarray(c_test_np[indices_np], dtype=np.float32),
                        start_slices=None if pair_start_slice_test_np is None else np.asarray(pair_start_slice_test_np, dtype=np.int64)[indices_np],
                        target_slices=None if pair_target_slice_test_np is None else np.asarray(pair_target_slice_test_np, dtype=np.int64)[indices_np],
                        final_slices=None if pair_final_slice_test_np is None else np.asarray(pair_final_slice_test_np, dtype=np.int64)[indices_np],
                        geom_context_np=None if geom_context_test_np is None else np.asarray(geom_context_test_np, dtype=np.float32)[indices_np],
                        geom_context_mean_std=geom_context_train_stats,
                    )
                ),
                torch.from_numpy(normalize_with_stats(np.asarray(alpha_test_np[indices_np], dtype=np.float32).reshape(-1, 1), AOAS_MEAN_STD)),
                torch.from_numpy(np.asarray(alpha_test_np[indices_np], dtype=np.float32).reshape(-1, 1)),
            ),
            batch_size=DDM_BATCH_TEST,
            shuffle=False,
            drop_last=False,
        )

    def snapshot_callback(epoch: int, ddm_obj):
        set_seed(GENERATION_METRIC_SEED)
        eval_case_indices = np.arange(len(init_test_np), dtype=np.int64)
        eval_case_nums = np.asarray(case_nums_test_np, dtype=np.int64) if case_nums_test_np is not None else None
        sample_source = "full model_multi_step test set"
        if eval_case_nums is not None and len(np.unique(eval_case_nums)) == len(eval_case_nums):
            try:
                eval_case_indices, eval_case_nums = common_model_a_b_test_indices(eval_case_nums)
                sample_source = "common case_num intersection with model_b test_trajectory"
            except Exception:
                eval_case_indices = np.arange(len(init_test_np), dtype=np.int64)
                eval_case_nums = np.asarray(case_nums_test_np, dtype=np.int64)

        noise_metrics = test_evaluation_latent_new(
            unet=ddm_obj.unet,
            sampler=ddm_obj.sampler,
            bae_model=bae_model,
            test_loader=test_loader_eval,
            device=device,
            weights=DDM_WEIGHTS,
            apply_reg=DDM_APPLY_REG,
            reg_factor=DDM_REG_FACTOR,
            reg_exp=DDM_REG_EXP,
            punish_tail_crossing=DDM_PUNISH_TAIL_CROSSING,
            loss_type=DDM_LOSS_TYPE,
            huber_delta=DDM_HUBER_DELTA,
        )
        generation_metrics, _ = evaluate_generation(
            bae_model=bae_model,
            unet=ddm_obj.unet,
            sampler=ddm_obj.sampler,
            init_xy_np=init_test_np[eval_case_indices],
            target_xy_np=target_test_np[eval_case_indices],
            c_np=c_test_np[eval_case_indices],
            alpha_true_np=alpha_test_np[eval_case_indices],
            device=device,
            case_nums_np=eval_case_nums,
            start_slices_np=None if pair_start_slice_test_np is None else np.asarray(pair_start_slice_test_np, dtype=np.int64)[eval_case_indices],
            target_slices_np=None if pair_target_slice_test_np is None else np.asarray(pair_target_slice_test_np, dtype=np.int64)[eval_case_indices],
            final_slices_np=None if pair_final_slice_test_np is None else np.asarray(pair_final_slice_test_np, dtype=np.int64)[eval_case_indices],
            geom_context_np=None if geom_context_test_np is None else np.asarray(geom_context_test_np, dtype=np.float32)[eval_case_indices],
            geom_context_mean_std=geom_context_train_stats,
        )
        row = {
            "epoch": int(epoch),
            "pair_mode": str(PAIR_MODE),
            "sample_source": sample_source,
            "train_loss": float(ddm_obj.stats["train_loss"][-1]) if len(ddm_obj.stats["train_loss"]) else float("nan"),
            "val_loss": float(ddm_obj.stats["test_loss"][-1]) if len(ddm_obj.stats["test_loss"]) else float("nan"),
            "val_loss_x": float(ddm_obj.stats["test_loss_x"][-1]) if len(ddm_obj.stats["test_loss_x"]) else float("nan"),
            "val_loss_aoa": float(ddm_obj.stats["test_loss_AoA"][-1]) if len(ddm_obj.stats["test_loss_AoA"]) else float("nan"),
            "noise_test_total_loss": float(noise_metrics["test_total_loss"]),
            "noise_test_latent_loss": float(noise_metrics["test_latent_noise_loss"]),
            "noise_test_aoa_loss": float(noise_metrics["test_aoa_noise_loss"]),
            "gen_xy_mse": float(generation_metrics["xy_mse"]),
            "gen_xy_mae": float(generation_metrics["xy_mae"]),
            "gen_shape_mse": float(generation_metrics["shape_mse"]),
            "gen_shape_mae": float(generation_metrics["shape_mae"]),
            "gen_latent_mse": float(generation_metrics["latent_mse"]),
            "gen_aoa_mae": float(generation_metrics["aoa_mae"]),
            "gen_tip_error_l2": float(generation_metrics["tip_error_l2"]),
            "gen_tip_upper_1_error_l2": float(generation_metrics["tip_upper_1_error_l2"]),
            "gen_tip_lower_1_error_l2": float(generation_metrics["tip_lower_1_error_l2"]),
            "gen_xy_mse_sample_p95": float(generation_metrics["xy_mse_sample_p95"]),
            "gen_xy_mse_sample_max": float(generation_metrics["xy_mse_sample_max"]),
            "gen_contour_success_rate": float(generation_metrics["contour_extraction_success_rate"]),
        }
        if pair_stage_test_arr is not None and len(pair_stage_test_arr) == len(init_test_np):
            for stage_name in sorted(np.unique(pair_stage_test_arr).tolist()):
                stage_mask = (pair_stage_test_arr == stage_name)
                if not np.any(stage_mask):
                    continue
                stage_indices = np.where(stage_mask)[0].astype(np.int64)
                stage_noise = test_evaluation_latent_new(
                    unet=ddm_obj.unet,
                    sampler=ddm_obj.sampler,
                    bae_model=bae_model,
                    test_loader=_subset_test_loader(stage_indices),
                    device=device,
                    weights=DDM_WEIGHTS,
                    apply_reg=DDM_APPLY_REG,
                    reg_factor=DDM_REG_FACTOR,
                    reg_exp=DDM_REG_EXP,
                    punish_tail_crossing=DDM_PUNISH_TAIL_CROSSING,
                    loss_type=DDM_LOSS_TYPE,
                    huber_delta=DDM_HUBER_DELTA,
                )
                stage_generation, _ = evaluate_generation(
                    bae_model=bae_model,
                    unet=ddm_obj.unet,
                    sampler=ddm_obj.sampler,
                    init_xy_np=init_test_np[stage_indices],
                    target_xy_np=target_test_np[stage_indices],
                    c_np=c_test_np[stage_indices],
                    alpha_true_np=alpha_test_np[stage_indices],
                    device=device,
                    case_nums_np=None,
                    start_slices_np=None if pair_start_slice_test_np is None else np.asarray(pair_start_slice_test_np, dtype=np.int64)[stage_indices],
                    target_slices_np=None if pair_target_slice_test_np is None else np.asarray(pair_target_slice_test_np, dtype=np.int64)[stage_indices],
                    final_slices_np=None if pair_final_slice_test_np is None else np.asarray(pair_final_slice_test_np, dtype=np.int64)[stage_indices],
                    geom_context_np=None if geom_context_test_np is None else np.asarray(geom_context_test_np, dtype=np.float32)[stage_indices],
                    geom_context_mean_std=geom_context_train_stats,
                )
                stage_key = str(stage_name)
                row[f"{stage_key}_n"] = int(len(stage_indices))
                row[f"{stage_key}_noise_total_loss"] = float(stage_noise["test_total_loss"])
                row[f"{stage_key}_noise_latent_loss"] = float(stage_noise["test_latent_noise_loss"])
                row[f"{stage_key}_noise_aoa_loss"] = float(stage_noise["test_aoa_noise_loss"])
                row[f"{stage_key}_gen_xy_mse"] = float(stage_generation["xy_mse"])
                row[f"{stage_key}_gen_shape_mse"] = float(stage_generation["shape_mse"])
                row[f"{stage_key}_gen_latent_mse"] = float(stage_generation["latent_mse"])
                row[f"{stage_key}_gen_aoa_mae"] = float(stage_generation["aoa_mae"])
                row[f"{stage_key}_gen_tip_error_l2"] = float(stage_generation["tip_error_l2"])
        snapshot_rows.append(row)
        if csv_dir is not None:
            pd.DataFrame(snapshot_rows).to_csv(csv_dir / "ddm_metric_snapshots.csv", index=False)
        if metrics_dir is not None:
            save_json(snapshot_rows, metrics_dir / "ddm_metric_snapshots.json")
        print(
            f"DDM snapshot[{epoch}] xy_mse={row['gen_xy_mse']:.6e} | "
            f"latent_mse={row['gen_latent_mse']:.6e} | aoa_mae={row['gen_aoa_mae']:.6f}"
        )
        return row

    ddm.train(
        dataset_train=dataset_train,
        dataset_test=dataset_test,
        device=device,
        epochs=DDM_TRAIN_EPOCHS,
        save=False,
        save_intvl=1000,
        save_dir=["model_data", "model_checkpoints"],
        save_plots=False,
        plot_intvl=500,
        stats_intvl=DDM_STATS_INTERVAL,
        batch_train=DDM_BATCH_TRAIN,
        batch_test=DDM_BATCH_TEST,
        plot_images=3,
        plot_seed=0,
        epoch_callback=snapshot_callback,
        epoch_callback_intvl=DDM_METRIC_SNAPSHOT_INTERVAL,
        early_stop_min_epochs=DDM_EARLY_STOP_MIN_EPOCHS,
        early_stop_patience=DDM_EARLY_STOP_PATIENCE,
    )
    ddm.unet.eval()
    return ddm.unet, ddm.sampler, ddm.stats

#Train / Load DDM 
def train_or_load_ddm(
    bae_model: BAE,
    init_train_np: np.ndarray,
    target_train_np: np.ndarray,
    c_train_np: np.ndarray,
    alpha_train_np: np.ndarray,
    geom_context_train_np: np.ndarray | None,
    pair_start_slice_train_np: np.ndarray | None,
    pair_target_slice_train_np: np.ndarray | None,
    pair_final_slice_train_np: np.ndarray | None,
    init_test_np: np.ndarray,
    target_test_np: np.ndarray,
    c_test_np: np.ndarray,
    alpha_test_np: np.ndarray,
    geom_context_test_np: np.ndarray | None,
    pair_start_slice_test_np: np.ndarray | None,
    pair_target_slice_test_np: np.ndarray | None,
    pair_final_slice_test_np: np.ndarray | None,
    device: str,
    ae_loaded_from_checkpoint: bool,
    case_nums_test_np: np.ndarray | None = None,
    pair_stage_test_np: np.ndarray | None = None,
    metrics_dir: Path | None = None,
    csv_dir: Path | None = None,
):
    ensure_dir(DDM_CHECKPOINT_DIR)
    #load form checkpoint
    if LOADING_DDM and ae_loaded_from_checkpoint and DDM_STATE_PATH.exists() and DDM_STATS_PATH.exists():
        print(f"Loading DDM checkpoint: {DDM_STATE_PATH}")
        unet = build_unet().to(device)
        unet.load_state_dict(torch.load(DDM_STATE_PATH, map_location=device, weights_only=False))
        unet.eval()
        sampler = build_sampler()
        ddm_stats = torch.load(DDM_STATS_PATH, map_location="cpu", weights_only=False)
        return unet, sampler, ddm_stats, True
    #no checkpoint available or not loading #train fresh 
    if LOADING_DDM and not ae_loaded_from_checkpoint:
        print("Skipping DDM checkpoint load because AE was freshly trained and the latent space changed.")
    else:
        print("Training DDM from scratch.")
    #fresh training    
    unet, sampler, ddm_stats = train_ddm(
        bae_model=bae_model,
        init_train_np=init_train_np,
        target_train_np=target_train_np,
        c_train_np=c_train_np,
        alpha_train_np=alpha_train_np,
        geom_context_train_np=geom_context_train_np,
        pair_start_slice_train_np=pair_start_slice_train_np,
        pair_target_slice_train_np=pair_target_slice_train_np,
        pair_final_slice_train_np=pair_final_slice_train_np,
        init_test_np=init_test_np,
        target_test_np=target_test_np,
        c_test_np=c_test_np,
        alpha_test_np=alpha_test_np,
        geom_context_test_np=geom_context_test_np,
        pair_start_slice_test_np=pair_start_slice_test_np,
        pair_target_slice_test_np=pair_target_slice_test_np,
        pair_final_slice_test_np=pair_final_slice_test_np,
        device=device,
        case_nums_test_np=case_nums_test_np,
        pair_stage_test_np=pair_stage_test_np,
        metrics_dir=metrics_dir,
        csv_dir=csv_dir,
    )
    torch.save(unet.state_dict(), DDM_STATE_PATH)
    torch.save(ddm_stats, DDM_STATS_PATH)
    return unet, sampler, ddm_stats, False

#evaluation of the AE 
def evaluate_bezier_autoencoder(bae_model, x_np, device: str, batch_size: int = 128):
    bae_model.eval()
    xy_mse_sum = 0.0
    xy_mae_sum = 0.0
    shape_mse_sum = 0.0
    shape_mae_sum = 0.0
    point_l2_sum = 0.0
    n_items = 0
    xy_numel = 0
    shape_pairs = 0
    point_count = 0
    all_point_errors = []
    middle_point_l2_sum = 0.0
    middle_point_count = 0
    middle_point_errors = []
    middle_slope_l2_sum = 0.0
    middle_slope_count = 0
    middle_curvature_l2_sum = 0.0
    middle_curvature_count = 0
    tip_error_sum = 0.0
    tip_upper_1_error_sum = 0.0
    tip_lower_1_error_sum = 0.0
    tip_eval_count = 0
    tip_side_eval_count = 0

    def _gather_np_points(contour: np.ndarray, idx: np.ndarray) -> np.ndarray:
        batch_idx = np.arange(contour.shape[0])
        return contour[batch_idx, :, idx]

    with torch.no_grad():
        try:
            bae_model.change_auto_batch(True)
        except Exception:
            pass
        for start in range(0, len(x_np), batch_size):
            end = min(start + batch_size, len(x_np))
            x_batch_raw = np.asarray(x_np[start:end], dtype=np.float32).copy()
            x_batch_norm = torch.from_numpy(normalize_xy(x_batch_raw)).to(device)
            recon_xy_norm, _, _, _, _ = bae_model.forward(x_batch_norm)

            xy_mse_sum += F.mse_loss(recon_xy_norm, x_batch_norm, reduction="sum").item()
            xy_mae_sum += F.l1_loss(recon_xy_norm, x_batch_norm, reduction="sum").item()
            xy_numel += int(np.prod(x_batch_norm.shape))

            recon_xy = recon_xy_norm.detach().cpu().numpy().astype(np.float32)
            true_xy = x_batch_norm.detach().cpu().numpy().astype(np.float32)
            recon_xy[:, 0, :] = recon_xy[:, 0, :] / AE_X_SCALER[1] + AE_X_SCALER[0]
            recon_xy[:, 1, :] = recon_xy[:, 1, :] / AE_Y_SCALER[1] + AE_Y_SCALER[0]
            true_xy[:, 0, :] = true_xy[:, 0, :] / AE_X_SCALER[1] + AE_X_SCALER[0]
            true_xy[:, 1, :] = true_xy[:, 1, :] / AE_Y_SCALER[1] + AE_Y_SCALER[0]

            point_errors = np.linalg.norm(recon_xy - true_xy, axis=1)
            point_l2_sum += float(point_errors.sum())
            point_count += int(point_errors.size)
            all_point_errors.append(point_errors.reshape(-1))

            x_min = true_xy[:, 0, :].min(axis=1, keepdims=True)
            x_max = true_xy[:, 0, :].max(axis=1, keepdims=True)
            chord = np.maximum(x_max - x_min, 1e-8)
            x_norm = (true_xy[:, 0, :] - x_min) / chord
            middle_mask = (x_norm >= 0.2) & (x_norm <= 0.8)
            if np.any(middle_mask):
                middle_vals = point_errors[middle_mask]
                middle_point_l2_sum += float(middle_vals.sum())
                middle_point_count += int(middle_vals.size)
                middle_point_errors.append(middle_vals.reshape(-1))

            true_slope = np.diff(true_xy, axis=2)
            recon_slope = np.diff(recon_xy, axis=2)
            slope_errors = np.linalg.norm(recon_slope - true_slope, axis=1)
            slope_x_norm = 0.5 * (x_norm[:, 1:] + x_norm[:, :-1])
            middle_slope_mask = (slope_x_norm >= 0.2) & (slope_x_norm <= 0.8)
            if np.any(middle_slope_mask):
                middle_slope_vals = slope_errors[middle_slope_mask]
                middle_slope_l2_sum += float(middle_slope_vals.sum())
                middle_slope_count += int(middle_slope_vals.size)

            true_curvature = true_xy[:, :, 2:] - 2.0 * true_xy[:, :, 1:-1] + true_xy[:, :, :-2]
            recon_curvature = recon_xy[:, :, 2:] - 2.0 * recon_xy[:, :, 1:-1] + recon_xy[:, :, :-2]
            curvature_errors = np.linalg.norm(recon_curvature - true_curvature, axis=1)
            curvature_x_norm = x_norm[:, 1:-1]
            middle_curvature_mask = (curvature_x_norm >= 0.2) & (curvature_x_norm <= 0.8)
            if np.any(middle_curvature_mask):
                middle_curvature_vals = curvature_errors[middle_curvature_mask]
                middle_curvature_l2_sum += float(middle_curvature_vals.sum())
                middle_curvature_count += int(middle_curvature_vals.size)

            tip_idx = np.argmin(true_xy[:, 0, :], axis=1)
            recon_tip = _gather_np_points(recon_xy, tip_idx)
            true_tip = _gather_np_points(true_xy, tip_idx)
            tip_error_sum += float(np.linalg.norm(recon_tip - true_tip, axis=1).sum())
            tip_eval_count += int(true_xy.shape[0])

            if hasattr(bae_model, "_build_hard_contour_landmarks"):
                true_xy_t = torch.from_numpy(true_xy).to(device)
                landmarks = bae_model._build_hard_contour_landmarks(true_xy_t)
                upper_true = landmarks["upper_point_1"].detach().cpu().numpy().astype(np.float32)[:, :, 0]
                lower_true = landmarks["lower_point_1"].detach().cpu().numpy().astype(np.float32)[:, :, 0]
                recon_points = np.transpose(recon_xy, (0, 2, 1))
                upper_dist = np.linalg.norm(recon_points - upper_true[:, None, :], axis=2)
                lower_dist = np.linalg.norm(recon_points - lower_true[:, None, :], axis=2)
                tip_upper_1_error_sum += float(upper_dist.min(axis=1).sum())
                tip_lower_1_error_sum += float(lower_dist.min(axis=1).sum())
                tip_side_eval_count += int(true_xy.shape[0])

            recon_np_raw = recon_xy.astype(np.float32)
            true_np_raw = true_xy.astype(np.float32)
            recon_np = []
            true_np = []
            for i in range(recon_np_raw.shape[0]):
                recon_loop = canonicalize_airfoil_loop(recon_np_raw[i])
                true_loop = canonicalize_airfoil_loop(true_np_raw[i])
                recon_candidate = recon_loop if recon_loop is not None else recon_np_raw[i]
                true_candidate = true_loop if true_loop is not None else true_np_raw[i]
                if recon_candidate.shape != true_candidate.shape:
                    recon_candidate = recon_np_raw[i]
                    true_candidate = true_np_raw[i]
                recon_renorm = renorm_airfoil(recon_candidate)
                true_renorm = renorm_airfoil(true_candidate)
                recon_np.append(recon_renorm if recon_renorm is not None else recon_candidate)
                true_np.append(true_renorm if true_renorm is not None else true_candidate)
            if recon_np:
                recon_np = np.stack(recon_np, axis=0).astype(np.float32)
                true_np = np.stack(true_np, axis=0).astype(np.float32)
                for j in range(recon_np.shape[0]):
                    shape_dist = shape_distance(recon_np[j], true_np[j])
                    if shape_dist is not None:
                        shape_mse_sum += shape_dist["mse"] * shape_dist["numel"]
                        shape_mae_sum += shape_dist["mae"] * shape_dist["numel"]
                        shape_pairs += shape_dist["numel"]
            n_items += int(x_batch_norm.shape[0])
        try:
            bae_model.change_auto_batch(False)
        except Exception:
            pass

    all_point_errors_flat = np.concatenate(all_point_errors, axis=0) if all_point_errors else np.empty((0,), dtype=np.float32)
    middle_point_errors_flat = np.concatenate(middle_point_errors, axis=0) if middle_point_errors else np.empty((0,), dtype=np.float32)

    return {
        "xy_recon_mse": float(xy_mse_sum / xy_numel) if xy_numel > 0 else float("nan"),
        "xy_recon_mae": float(xy_mae_sum / xy_numel) if xy_numel > 0 else float("nan"),
        "shape_recon_mse": float(shape_mse_sum / shape_pairs) if shape_pairs > 0 else float("nan"),
        "shape_recon_mae": float(shape_mae_sum / shape_pairs) if shape_pairs > 0 else float("nan"),
        "point_error_mean_l2": float(point_l2_sum / point_count) if point_count > 0 else float("nan"),
        "point_error_p95_l2": float(np.percentile(all_point_errors_flat, 95)) if all_point_errors_flat.size > 0 else float("nan"),
        "point_error_max_l2": float(all_point_errors_flat.max()) if all_point_errors_flat.size > 0 else float("nan"),
        "middle_band_point_error_mean_l2": float(middle_point_l2_sum / middle_point_count) if middle_point_count > 0 else float("nan"),
        "middle_band_point_error_p95_l2": float(np.percentile(middle_point_errors_flat, 95)) if middle_point_errors_flat.size > 0 else float("nan"),
        "middle_band_point_error_max_l2": float(middle_point_errors_flat.max()) if middle_point_errors_flat.size > 0 else float("nan"),
        "middle_band_slope_error_mean_l2": float(middle_slope_l2_sum / middle_slope_count) if middle_slope_count > 0 else float("nan"),
        "middle_band_curvature_error_mean_l2": float(middle_curvature_l2_sum / middle_curvature_count) if middle_curvature_count > 0 else float("nan"),
        "tip_error_l2": float(tip_error_sum / tip_eval_count) if tip_eval_count > 0 else float("nan"),
        "tip_upper_1_error_l2": float(tip_upper_1_error_sum / tip_side_eval_count) if tip_side_eval_count > 0 else float("nan"),
        "tip_lower_1_error_l2": float(tip_lower_1_error_sum / tip_side_eval_count) if tip_side_eval_count > 0 else float("nan"),
        "n_test": int(n_items),
    }


def main(prepared):

    #directory
    script_path = Path(__file__).resolve()
    local_root = script_path.parent
    output_dir = ensure_dir(Path(OUTPUT_DIR) if OUTPUT_DIR else local_root / "outputs" / "frac100")
    plot_dir = ensure_dir(output_dir / "plots")
    bezier_test_plot_dir = ensure_dir(plot_dir / "bezier_test")
    metrics_dir = ensure_dir(output_dir / "metrics")
    csv_dir = ensure_dir(metrics_dir / "csv")
    #logging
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
                raise RuntimeError("Requested cuda for model_a, but CUDA is not available.")
            device = "cuda"
        else:
            device = "cuda" if torch.cuda.is_available() else "cpu"

        recovered_alpha = None
        if "alpha_train_np" not in prepared and "aoa_train_np" not in prepared:
            recovered_alpha = _recover_alpha_arrays_from_data_dir()

        #only train with the fraction (100, 75, 50, 25)%
        (
            init_airfoils_train_np,
            target_airfoils_train_np,
            c_train_np,
            alpha_train_np,
            geom_context_train_np,
            pair_start_slice_train_np,
            pair_target_slice_train_np,
            pair_final_slice_train_np,
        ) = subset_fraction(
            _prepared_get(prepared, "init_airfoils_train_np"),
            _prepared_get(prepared, "target_airfoils_train_np"),
            _prepared_get(prepared, "c_train_np"),
            _prepared_get(recovered_alpha or prepared, "alpha_train_np", "aoa_train_np"),
            _prepared_get(prepared, "geom_context_train_np"),
            _prepared_get(prepared, "pair_start_slice_train_np"),
            _prepared_get(prepared, "pair_target_slice_train_np"),
            _prepared_get(prepared, "pair_final_slice_train_np"),
        )
        all_airfoils_train_np = _prepared_get(prepared, "all_airfoils_train_np")
        all_airfoils_test_np = _prepared_get(prepared, "all_airfoils_test_np")

        #use the full test set for evaluation
        init_airfoils_test_np = _prepared_get(prepared, "init_airfoils_test_np")
        target_airfoils_test_np = _prepared_get(prepared, "target_airfoils_test_np")
        c_test_np = _prepared_get(prepared, "c_test_np")
        alpha_test_np = _prepared_get(recovered_alpha or prepared, "alpha_test_np", "aoa_test_np")

        #autoencoder gets trained or loaded
        bae_model = build_ae()
        bae_model, ae_stats, ae_loaded_from_checkpoint = train_or_load_ae(
            bae_model,
            all_airfoils_train_np,
            all_airfoils_test_np,
            device=device,
        )

        #ddm gets trained or loaded
        unet, sampler, ddm_stats, ddm_loaded_from_checkpoint = train_or_load_ddm(
            bae_model=bae_model,
            init_train_np=init_airfoils_train_np,
            target_train_np=target_airfoils_train_np,
            c_train_np=c_train_np,
            alpha_train_np=alpha_train_np,
            geom_context_train_np=geom_context_train_np,
            pair_start_slice_train_np=pair_start_slice_train_np,
            pair_target_slice_train_np=pair_target_slice_train_np,
            pair_final_slice_train_np=pair_final_slice_train_np,
            init_test_np=init_airfoils_test_np,
            target_test_np=target_airfoils_test_np,
            c_test_np=c_test_np,
            alpha_test_np=alpha_test_np,
            geom_context_test_np=prepared.get("geom_context_test_np"),
            pair_start_slice_test_np=prepared.get("pair_start_slice_test_np"),
            pair_target_slice_test_np=prepared.get("pair_target_slice_test_np"),
            pair_final_slice_test_np=prepared.get("pair_final_slice_test_np"),
            device=device,
            ae_loaded_from_checkpoint=ae_loaded_from_checkpoint,
            case_nums_test_np=_prepared_get(prepared, "case_nums_test_np"),
            pair_stage_test_np=prepared.get("pair_stage_test_np"),
            metrics_dir=metrics_dir,
            csv_dir=csv_dir,
        )

        #scale the conditions for the test set
        c_test_scaled_np = build_condition_input(
            np.asarray(c_test_np, dtype=np.float32),
            start_slices=prepared.get("pair_start_slice_test_np"),
            target_slices=prepared.get("pair_target_slice_test_np"),
            final_slices=prepared.get("pair_final_slice_test_np"),
            geom_context_np=prepared.get("geom_context_test_np"),
            geom_context_mean_std=geometry_context_mean_std(geom_context_train_np),
        )
        alpha_test_scaled_np = normalize_with_stats(np.asarray(alpha_test_np, dtype=np.float32), AOAS_MEAN_STD)
        alpha_test_true_np = np.asarray(alpha_test_np, dtype=np.float32)

        #test the AE reconstructions and save metrics and plots
        ae_test_metrics = evaluate_bezier_autoencoder(bae_model, all_airfoils_test_np, device=device)
        ae_train_loss = as_list(ae_stats.get("train_loss", []))
        ae_test_loss = as_list(ae_stats.get("test_loss", []))
        ae_test_epochs = list(range(len(ae_test_loss)))
        ae_train_epochs = list(range(len(ae_train_loss)))
        save_loss_csv(csv_dir / "train_loss_ae.csv", ae_train_epochs, ae_train_loss)
        save_loss_csv(csv_dir / "test_loss_ae.csv", ae_test_epochs, ae_test_loss)

        train_test_loss_plot(
            csv_dir / "train_loss_ae.csv",
            csv_dir / "test_loss_ae.csv",
            metrics_dir / "train_test_loss_plot_ae.png",
            title="AE Train vs Test Loss",
            y_max=0.01,
        )
        smooth_train_test_loss_plot(
            csv_dir / "train_loss_ae.csv",
            csv_dir / "test_loss_ae.csv",
            metrics_dir / "train_test_loss_plot_ae_smooth.png",
            title="AE Smoothed Train vs Test Loss",
            y_max=0.01,
            window=200,
        )

        ae_plateau = plateau_summary(ae_train_epochs, ae_train_loss, smooth_window=200, future_window=200)

        ae_history_meta = {
            "trained_from_scratch": not ae_loaded_from_checkpoint,
            "ae_epochs": AE_EPOCHS,
            "ae_batch_size": AE_BATCH_SIZE,
            "cp_layers": AE_CP_LAYERS,
            "w_layers": AE_W_LAYERS,
            "loaded_from_checkpoint": ae_loaded_from_checkpoint,
            "train_loss_csv": "csv/train_loss_ae.csv",
            "test_loss_csv": "csv/test_loss_ae.csv",
        }

        #test the DDM and save metrics and plots
        test_dataset = TensorDataset(
            torch.from_numpy(np.asarray(init_airfoils_test_np, dtype=np.float32)),
            torch.from_numpy(np.asarray(target_airfoils_test_np, dtype=np.float32)),
            torch.from_numpy(np.asarray(c_test_scaled_np, dtype=np.float32)),
            torch.from_numpy(np.asarray(alpha_test_scaled_np, dtype=np.float32).reshape(-1, 1)),
            torch.from_numpy(np.asarray(alpha_test_true_np, dtype=np.float32).reshape(-1, 1)),
        )
        test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False, drop_last=False)

        case_nums_test_np = prepared.get("case_nums_test_np")
        generation_case_indices = np.arange(len(test_dataset), dtype=np.int64) #which cases
        generation_case_nums = None #amount of cases
        generation_sample_source = "full model_a test set"
        #only take the one model b will as well to compare fairly. 
        if case_nums_test_np is not None and len(np.unique(case_nums_test_np)) == len(case_nums_test_np):
            generation_case_indices, generation_case_nums = common_model_a_b_test_indices(case_nums_test_np)
            generation_sample_source = "common case_num intersection with model_b test_trajectory"
            print(
                f"Generation metrics use {len(generation_case_indices)} common Model-B test cases "
                f"out of {len(test_dataset)} Model-A test cases."
            )
        elif case_nums_test_np is not None:
            generation_sample_source = "full model_multi_step test set (duplicate case_num values due to curriculum pairs)"

        ae_generation_subset_metrics = evaluate_bezier_autoencoder(
            bae_model,
            target_airfoils_test_np[generation_case_indices],
            device=device,
        )
        ae_generation_subset_metrics["sample_source"] = generation_sample_source
        ae_generation_subset_metrics["evaluated_samples"] = int(len(generation_case_indices))

        #Evaluation metrics and plotting for DDM ----------------------------------------------------------------------------------------------    
        history = {
            "train_loss": ddm_stats["train_loss"].tolist() if isinstance(ddm_stats["train_loss"], np.ndarray) else list(ddm_stats["train_loss"]),
            "test_loss": ddm_stats["test_loss"].tolist() if isinstance(ddm_stats["test_loss"], np.ndarray) else list(ddm_stats["test_loss"]),
            "train_loss_epoch": ddm_stats["train_loss_epoch"].tolist() if isinstance(ddm_stats["train_loss_epoch"], np.ndarray) else list(ddm_stats["train_loss_epoch"]),
            "test_loss_epoch": ddm_stats["test_loss_epoch"].tolist() if isinstance(ddm_stats["test_loss_epoch"], np.ndarray) else list(ddm_stats["test_loss_epoch"]),
        }
        save_loss_csv(csv_dir / "train_loss_ddm.csv", history["train_loss_epoch"], history["train_loss"])
        save_loss_csv(csv_dir / "test_loss_ddm.csv", history["test_loss_epoch"], history["test_loss"])
        train_test_loss_plot(
            csv_dir / "train_loss_ddm.csv",
            csv_dir / "test_loss_ddm.csv",
            metrics_dir / "train_test_loss_plot_ddm.png",
            title="DDM Train vs Test Loss",
        )
        train_loss_plot(
            csv_dir / "train_loss_ddm.csv",
            metrics_dir / "train_loss_plot_ddm.png",
            title="DDM Train Loss",
            y_max=0.1,
        )
        smooth_train_test_loss_plot(
            csv_dir / "train_loss_ddm.csv",
            csv_dir / "test_loss_ddm.csv",
            metrics_dir / "train_test_loss_plot_ddm_smooth.png",
            title="DDM Smoothed Train vs Test Loss",
            y_max=0.1,
            window=200,
        )
        ddm_plateau = plateau_summary(history["train_loss_epoch"], history["train_loss"], smooth_window=200, future_window=200)
        pd.DataFrame(history).to_csv(csv_dir / "training_history_a_new.csv", index=False)
        snapshot_history = ddm_stats.get("metric_snapshots", []) if isinstance(ddm_stats, dict) else []

        test_metrics = test_evaluation_latent_new(
            unet=unet,
            sampler=sampler,
            bae_model=bae_model,
            test_loader=test_loader,
            device=device,
            weights=DDM_WEIGHTS,
            apply_reg=DDM_APPLY_REG,
            reg_factor=DDM_REG_FACTOR,
            reg_exp=DDM_REG_EXP,
            punish_tail_crossing=DDM_PUNISH_TAIL_CROSSING,
            loss_type=DDM_LOSS_TYPE,
            huber_delta=DDM_HUBER_DELTA,
        )
        pair_stage_test_np = prepared.get("pair_stage_test_np")
        stage_noise_metrics = {}
        stage_generation_metrics = {}
        if pair_stage_test_np is not None and len(pair_stage_test_np) == len(init_airfoils_test_np):
            pair_stage_test_arr = np.asarray(pair_stage_test_np, dtype=object)
            for stage_name in sorted(np.unique(pair_stage_test_arr).tolist()):
                stage_mask = (pair_stage_test_arr == stage_name)
                if not np.any(stage_mask):
                    continue
                stage_indices = np.where(stage_mask)[0].astype(np.int64)
                stage_dataset = TensorDataset(
                    torch.from_numpy(np.asarray(init_airfoils_test_np[stage_indices], dtype=np.float32)),
                    torch.from_numpy(np.asarray(target_airfoils_test_np[stage_indices], dtype=np.float32)),
                    torch.from_numpy(np.asarray(c_test_scaled_np[stage_indices], dtype=np.float32)),
                    torch.from_numpy(np.asarray(alpha_test_scaled_np[stage_indices], dtype=np.float32).reshape(-1, 1)),
                    torch.from_numpy(np.asarray(alpha_test_true_np[stage_indices], dtype=np.float32).reshape(-1, 1)),
                )
                stage_loader = DataLoader(stage_dataset, batch_size=BATCH_SIZE, shuffle=False, drop_last=False)
                stage_noise = test_evaluation_latent_new(
                    unet=unet,
                    sampler=sampler,
                    bae_model=bae_model,
                    test_loader=stage_loader,
                    device=device,
                    weights=DDM_WEIGHTS,
                    apply_reg=DDM_APPLY_REG,
                    reg_factor=DDM_REG_FACTOR,
                    reg_exp=DDM_REG_EXP,
                    punish_tail_crossing=DDM_PUNISH_TAIL_CROSSING,
                    loss_type=DDM_LOSS_TYPE,
                    huber_delta=DDM_HUBER_DELTA,
                )
                stage_gen, _ = evaluate_generation(
                    bae_model=bae_model,
                    unet=unet,
                    sampler=sampler,
                    init_xy_np=init_airfoils_test_np[stage_indices],
                    target_xy_np=target_airfoils_test_np[stage_indices],
                    c_np=c_test_np[stage_indices],
                    alpha_true_np=alpha_test_np[stage_indices],
                    device=device,
                    case_nums_np=None,
                    start_slices_np=np.asarray(prepared.get("pair_start_slice_test_np"), dtype=np.int64)[stage_indices],
                    target_slices_np=np.asarray(prepared.get("pair_target_slice_test_np"), dtype=np.int64)[stage_indices],
                    final_slices_np=np.asarray(prepared.get("pair_final_slice_test_np"), dtype=np.int64)[stage_indices],
                    geom_context_np=np.asarray(prepared.get("geom_context_test_np"), dtype=np.float32)[stage_indices],
                    geom_context_mean_std=geometry_context_mean_std(geom_context_train_np),
                )
                stage_noise_metrics[str(stage_name)] = {
                    "n_test": int(len(stage_indices)),
                    "test_total_loss": float(stage_noise["test_total_loss"]),
                    "test_latent_noise_loss": float(stage_noise["test_latent_noise_loss"]),
                    "test_aoa_noise_loss": float(stage_noise["test_aoa_noise_loss"]),
                }
                stage_generation_metrics[str(stage_name)] = {
                    "generated_samples": int(stage_gen.get("generated_samples", len(stage_indices))),
                    "xy_mse": float(stage_gen["xy_mse"]),
                    "xy_mae": float(stage_gen["xy_mae"]),
                    "shape_mse": float(stage_gen["shape_mse"]),
                    "shape_mae": float(stage_gen["shape_mae"]),
                    "latent_mse": float(stage_gen["latent_mse"]),
                    "aoa_mae": float(stage_gen["aoa_mae"]),
                    "tip_error_l2": float(stage_gen["tip_error_l2"]),
                    "tip_upper_1_error_l2": float(stage_gen["tip_upper_1_error_l2"]),
                    "tip_lower_1_error_l2": float(stage_gen["tip_lower_1_error_l2"]),
                    "xy_mse_sample_p95": float(stage_gen["xy_mse_sample_p95"]),
                    "xy_mse_sample_max": float(stage_gen["xy_mse_sample_max"]),
                    "contour_extraction_success_rate": float(stage_gen["contour_extraction_success_rate"]),
                }
        test_metrics["latent_and_aoa_mse_loss"] = float(test_metrics["test_total_loss"])
        test_metrics["latent_mse_loss"] = float(test_metrics["test_latent_noise_loss"])
        test_metrics["aoa_mse_loss"] = float(test_metrics["test_aoa_noise_loss"])
        set_seed(GENERATION_METRIC_SEED)
        block_a_metrics, airfoil_stats_df = evaluate_generation(
            bae_model=bae_model,
            unet=unet,
            sampler=sampler,
            init_xy_np=init_airfoils_test_np[generation_case_indices],
            target_xy_np=target_airfoils_test_np[generation_case_indices],
            c_np=c_test_np[generation_case_indices],
            alpha_true_np=alpha_test_np[generation_case_indices],
            device=device,
            case_nums_np=generation_case_nums,
            start_slices_np=None if prepared.get("pair_start_slice_test_np") is None else np.asarray(prepared.get("pair_start_slice_test_np"), dtype=np.int64)[generation_case_indices],
            target_slices_np=None if prepared.get("pair_target_slice_test_np") is None else np.asarray(prepared.get("pair_target_slice_test_np"), dtype=np.int64)[generation_case_indices],
            final_slices_np=None if prepared.get("pair_final_slice_test_np") is None else np.asarray(prepared.get("pair_final_slice_test_np"), dtype=np.int64)[generation_case_indices],
            geom_context_np=None if prepared.get("geom_context_test_np") is None else np.asarray(prepared.get("geom_context_test_np"), dtype=np.float32)[generation_case_indices],
            geom_context_mean_std=geometry_context_mean_std(geom_context_train_np),
        )
        block_a_metrics["sample_source"] = generation_sample_source
        block_a_metrics["generation_metric_seed"] = int(GENERATION_METRIC_SEED)
        block_a_metrics["model_a_total_test_cases"] = int(len(test_dataset))
        block_a_metrics["model_b_common_test_cases"] = (
            int(len(generation_case_indices)) if generation_case_nums is not None else None
        )
        airfoil_stats_df.to_csv(csv_dir / "block_a_airfoil_statistics_per_sample_a_new.csv", index=False)
        airfoil_stats_df.sort_values("xy_mse", ascending=False).to_csv(
            csv_dir / "block_a_xy_mse_outliers_a_new.csv",
            index=False,
        )

        rollout_summary = {}
        rollout_cases = load_rollout_test_cases()
        geom_context_train_stats = geometry_context_mean_std(geom_context_train_np)
        rollout_root = ensure_dir(output_dir / "rollout")
        for strategy in ROLLOUT_STRATEGIES:
            set_seed(GENERATION_METRIC_SEED)
            strategy_dir = ensure_dir(rollout_root / strategy)
            strategy_metrics_dir = ensure_dir(strategy_dir / "metrics")
            strategy_plots_dir = ensure_dir(strategy_dir / "plots")
            (
                rollout_metrics,
                rollout_per_case_df,
                rollout_records,
                rollout_kept_idx,
                rollout_gen_xy_r,
                rollout_target_xy_r,
                rollout_init_xy,
                rollout_target_alpha,
                rollout_pred_alpha,
            ) = evaluate_rollout_strategy(
                bae_model=bae_model,
                unet=unet,
                sampler=sampler,
                rollout_cases=rollout_cases,
                strategy=strategy,
                geom_context_mean_std=geom_context_train_stats,
                device=device,
            )
            rollout_per_case_df.to_csv(strategy_metrics_dir / "rollout_per_case_metrics.csv", index=False)
            save_json(rollout_metrics, strategy_metrics_dir / "metrics_summary.json")
            save_json(
                format_metrics_for_readability(rollout_metrics),
                strategy_metrics_dir / "metrics_summary_readable.json",
            )
            plot_rollout_true_vs_generated(
                rollout_init_xy[rollout_kept_idx],
                rollout_target_xy_r,
                rollout_gen_xy_r,
                rollout_target_alpha[rollout_kept_idx],
                rollout_pred_alpha[rollout_kept_idx],
                strategy_plots_dir,
            )
            kept_case_nums = set(int(v) for v in rollout_per_case_df["case_num"].dropna().tolist())
            plot_records = [record for record in rollout_records if int(record["case_num"]) in kept_case_nums]
            plot_rollout_step_chain(plot_records, strategy_plots_dir)
            rollout_summary[strategy] = {
                "metrics": rollout_metrics,
                "history": {
                    "metrics_summary_json": "metrics/metrics_summary.json",
                    "metrics_summary_readable_json": "metrics/metrics_summary_readable.json",
                    "rollout_per_case_metrics_csv": "metrics/rollout_per_case_metrics.csv",
                    "true_vs_generated_plot": "plots/true_vs_generated_bezier_model_b.png",
                    "step_chain_plot": "plots/bezier_model_b_step_chain.png",
                },
            }

        ae_summary = {
            "xy_recon_mse": ae_test_metrics["xy_recon_mse"],
            "xy_recon_mae": ae_test_metrics["xy_recon_mae"],
            "shape_recon_mse": ae_test_metrics["shape_recon_mse"],
            "shape_recon_mae": ae_test_metrics["shape_recon_mae"],
            "n_test": ae_test_metrics["n_test"],
            "plateau": plateau_summary(ae_train_epochs, ae_train_loss, smooth_window=200, future_window=200),
        }
        ddm_summary = {
            "target_xy_vs_recon_xy": {
                "metric_definition": "direct renorm_airfoil(generated_raw) vs renorm_airfoil(target_raw), same point order",
                "xy_mse": block_a_metrics["xy_mse"],
                "xy_mae": block_a_metrics["xy_mae"],
                "xy_rmse": block_a_metrics["xy_rmse"],
            },
            "latent_mse": {
                "latent_and_aoa_mse_loss": test_metrics["latent_and_aoa_mse_loss"],
                "latent_mse_loss": test_metrics["latent_mse_loss"],
                "aoa_mse_loss": test_metrics["aoa_mse_loss"],
            },
            "aoa": {
                "aoa_mae": block_a_metrics["aoa_mae"],
                "aoa_rmse": block_a_metrics["aoa_rmse"],
                "aoa_true_mean": block_a_metrics["aoa_true_mean"],
                "aoa_true_std": block_a_metrics["aoa_true_std"],
                "aoa_pred_mean": block_a_metrics["aoa_pred_mean"],
                "aoa_pred_std": block_a_metrics["aoa_pred_std"],
                "aoa_bias": block_a_metrics["aoa_bias"],
                "aoa_corr": block_a_metrics["aoa_corr"],
            },
            "geometry": {
                "contour_extraction_success_rate": block_a_metrics["contour_extraction_success_rate"],
                "airfoil_statistics_generated_vs_true": block_a_metrics["airfoil_statistics_generated_vs_true"],
            },
            "plateau": ddm_plateau,
        }
        save_metrics_summary_csv(csv_dir / "metrics_summary.csv", ae_summary, ddm_summary)
        metrics_summary = {
            "AE": {
                "test_metrics": ae_test_metrics,
                "generation_subset_roundtrip_metrics": ae_generation_subset_metrics,
                "plateau": ae_plateau,
                "history": ae_history_meta,
            },
            "DDM": {
                "test_noise_metrics": test_metrics,
                "test_noise_metrics_by_stage": stage_noise_metrics,
                "generation_metrics": block_a_metrics,
                "generation_metrics_by_stage": stage_generation_metrics,
                "rollout_metrics": rollout_summary,
                "plateau": ddm_plateau,
                "history": {
                    "train_loss_csv": "csv/train_loss_ddm.csv",
                    "test_loss_csv": "csv/test_loss_ddm.csv",
                    "training_history_csv": "csv/training_history_a_new.csv",
                    "airfoil_statistics_per_sample_csv": "csv/block_a_airfoil_statistics_per_sample_a_new.csv",
                    "metric_snapshots_csv": "csv/ddm_metric_snapshots.csv" if snapshot_history else None,
                    "metric_snapshots_json": "ddm_metric_snapshots.json" if snapshot_history else None,
                    "rollout_root": "rollout",
                },
            },
        }
        save_json(metrics_summary, metrics_dir / "metrics_summary.json")
        save_json(
            format_metrics_for_readability(metrics_summary),
            metrics_dir / "metrics_summary_readable.json",
        )

        save_json(build_repro_metadata(device), output_dir / "reproducibility.json")
        save_json(
            {
                "trained_from_scratch": not (ae_loaded_from_checkpoint and ddm_loaded_from_checkpoint),
                "ae_loaded_from_checkpoint": ae_loaded_from_checkpoint,
                "ddm_loaded_from_checkpoint": ddm_loaded_from_checkpoint,
                "data_root": str(DATA_DIR) if DATA_DIR else None,
                "conditioning_columns": ["mach", "reynolds", "cl_target", "min_area"],
                "min_area_definition": "area_target * area_initial",
                "aoa_target_column": "alpha",
                "pair_mode": PAIR_MODE,
                "ae_match_source": "checkpoint architecture + supervisor settings",
                "ddm_match_source": "checkpoint normalization values + ddm_baseline config",
            },
            output_dir / "run_summary.json",
        )

        if SAVE_DIFFUSION_PLOTS:
            plot_bezier_autoencoder_reconstructions(
                x_batch=target_airfoils_test_np,
                bae_model=bae_model,
                plot_dir=bezier_test_plot_dir,
                device=device,
                filename="bezier_ae_reconstructions_a_new.png",
                seed=SEED,
            )
            plot_bezier_autoencoder_reconstructions(
                x_batch=target_airfoils_test_np[generation_case_indices],
                bae_model=bae_model,
                plot_dir=bezier_test_plot_dir,
                device=device,
                filename="bezier_ae_reconstructions_generation_subset_a_new.png",
                seed=SEED,
            )
            plot_bezier_test_samples(
                x_batch=target_airfoils_test_np,
                plot_dir=bezier_test_plot_dir,
                n_samples=5,
                seed=SEED,
                prefix="target_bezier_test_a_new",
            )
            plot_bezier_control_points_only(
                x_batch=target_airfoils_test_np,
                bae_model=bae_model,
                plot_dir=bezier_test_plot_dir,
                device=device,
                filename="target_xy_control_points_only_a_new.png",
                seed=SEED,
                selected_indices=[108, 67, 119, 42, 12],
            )
            plot_bezier_target_control_points(
                x_batch=target_airfoils_test_np,
                bae_model=bae_model,
                plot_dir=bezier_test_plot_dir,
                device=device,
                filename="target_xy_with_learned_control_points_a_new.png",
                seed=SEED,
                selected_indices=[108, 67, 119, 42, 12],
            )
            plot_true_vs_generated_airfoils_a_new(
                init_airfoils_xy=init_airfoils_test_np,
                target_airfoils_xy=target_airfoils_test_np,
                c_scaled_test=c_test_scaled_np,
                alpha_true_test=alpha_test_true_np.reshape(-1),
                bae_model=bae_model,
                sampler=sampler,
                unet=unet,
                alpha_stats=AOAS_MEAN_STD,
                plot_dir=bezier_test_plot_dir,
                device=device,
                filename="true_vs_generated_bezier_airfoils_a_new.png",
                seed=SEED,
                selected_indices=[108, 67, 139, 119, 42],
            )
            plot_tip_diagnostic_airfoils_a_new(
                init_airfoils_xy=init_airfoils_test_np,
                target_airfoils_xy=target_airfoils_test_np,
                c_scaled_test=c_test_scaled_np,
                alpha_true_test=alpha_test_true_np.reshape(-1),
                bae_model=bae_model,
                sampler=sampler,
                unet=unet,
                alpha_stats=AOAS_MEAN_STD,
                plot_dir=bezier_test_plot_dir,
                device=device,
                filename="tip_diagnostic_bezier_airfoils_a_new.png",
                seed=SEED,
                selected_indices=[108, 67, 139, 119, 42],
            )
            plot_bezier_chain_comparison_a_new(
                init_airfoils_xy=init_airfoils_test_np,
                target_airfoils_xy=target_airfoils_test_np,
                c_scaled_test=c_test_scaled_np,
                bae_model=bae_model,
                sampler=sampler,
                unet=unet,
                plot_dir=bezier_test_plot_dir,
                device=device,
                filename="bezier_latent_chain_a_new.png",
                idx=min(108, len(init_airfoils_test_np) - 1),
            )
    finally:
        sys.stdout = old_stdout
        sys.stderr = old_stderr
        log_file.close()
