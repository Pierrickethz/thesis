from __future__ import annotations
import json
import importlib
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
from torch.utils.data import DataLoader, Dataset

try:
    if __package__:
        from .bezier_ae import BezierAutoencoder
        from .data.airfoil_dataset import AirfoilDatasetInit, ShapeDataset
        from .data.utils import scaler
        from .ddm.ddms import DDM_AoAInit
        from .ddm.samplers import BaselineSampler_AoA
        from .ddm.unets import Unet_AoAInit
        from .metrics import airfoil_statistics, canonicalize_airfoil_loop, mean_stat, renorm_airfoil, shape_distance, test_evaluation_latent_new
        from .plotting.plotting_a import (
            plot_bezier_autoencoder_reconstructions,
            plot_bezier_chain_comparison_a_new,
            plot_bezier_test_samples,
            smooth_train_test_loss_plot,
            train_loss_plot,
            train_test_loss_plot,
            plot_true_vs_generated_airfoils_a_new,
        )
    else:
        raise ImportError
except Exception:
    _THIS_DIR = Path(__file__).resolve().parent
    if str(_THIS_DIR) not in sys.path:
        sys.path.insert(0, str(_THIS_DIR))
    from bezier_ae import BezierAutoencoder
    from data.airfoil_dataset import AirfoilDatasetInit, ShapeDataset
    from data.utils import scaler
    from ddm.ddms import DDM_AoAInit
    from ddm.samplers import BaselineSampler_AoA
    from ddm.unets import Unet_AoAInit
    from metrics import airfoil_statistics, canonicalize_airfoil_loop, mean_stat, renorm_airfoil, shape_distance, test_evaluation_latent_new
    from plotting.plotting_a import (
        plot_bezier_autoencoder_reconstructions,
        plot_bezier_chain_comparison_a_new,
        plot_bezier_test_samples,
        smooth_train_test_loss_plot,
        train_loss_plot,
        train_test_loss_plot,
        plot_true_vs_generated_airfoils_a_new,
    )


DATA_DIR = None
OUTPUT_DIR = None
CHECKPOINT_DIR = None
DEVICE = "auto"
LOADING_AE = False
LOADING_DDM = False

TRAIN_FRACTION = 100.0
SEED = 123
GENERATION_METRIC_SEED = 42
BATCH_SIZE = 32
FORWARD_PLOT_IDX = 222
SAVE_DIFFUSION_PLOTS = True

#AE hyperparameters
AE_N_CONTROL_POINTS = 36 #amount of controlpoints in bezier latent
AE_N_DATA_POINTS = 192 #amount points in airfoils (true data)
AE_CP_LAYERS = [384, 384, 384]
AE_W_LAYERS = [384, 384, 384]
AE_BATCH_SIZE = 8192
AE_EPOCHS = 1000 #training epoches 
AE_REG_FAC = 0.0015 #regularization on 
AE_LR_INIT = 1e-3 #initial learning rate for AE training
AE_USE_SCHEDULER = True
AE_SCHED_T_MAX = 1000
AE_STAT_INTERVAL = 1
AE_MODEL_SAVE_INTERVAL = 100
AE_W_MIN = 0.10 #minimum weight
AE_W_MULTIPLIER = 2.0 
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
DDM_COS_T_MAX = 10
DDM_COSWR_T_0 = 2500
DDM_COSWR_T_MULT = 1
DDM_TRAIN_EPOCHS = 4500
DDM_STATS_INTERVAL = 1
DDM_BATCH_TRAIN = "full"
DDM_BATCH_TEST = "full"

#UNET hyperparameters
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

LOCAL_ROOT = Path(__file__).resolve().parent
AE_CHECKPOINT_DIR = LOCAL_ROOT / "checkpoint_ae"
DDM_CHECKPOINT_DIR = LOCAL_ROOT / "checkpoint_ddm"
AE_STATE_PATH = AE_CHECKPOINT_DIR / "ae_state_dict.pt"
AE_STATS_PATH = AE_CHECKPOINT_DIR / "ae_stats.pt"
DDM_STATE_PATH = DDM_CHECKPOINT_DIR / "ddm_unet_state_dict.pt"
DDM_STATS_PATH = DDM_CHECKPOINT_DIR / "ddm_stats.pt"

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

class AirfoilBezierEvalDataset(Dataset):
    def __init__(
        self,
        init_airfoils_np: np.ndarray,
        target_airfoils_np: np.ndarray,
        conditions_scaled_np: np.ndarray,
        alpha_scaled_np: np.ndarray,
        alpha_true_np: np.ndarray,
    ):
        self.init_airfoils_np = np.asarray(init_airfoils_np, dtype=np.float32)
        self.target_airfoils_np = np.asarray(target_airfoils_np, dtype=np.float32)
        self.conditions_scaled_np = np.asarray(conditions_scaled_np, dtype=np.float32)
        self.alpha_scaled_np = np.asarray(alpha_scaled_np, dtype=np.float32).reshape(-1, 1)
        self.alpha_true_np = np.asarray(alpha_true_np, dtype=np.float32).reshape(-1, 1)

    def __len__(self):
        return int(self.conditions_scaled_np.shape[0])

    def __getitem__(self, idx: int):
        return (
            torch.from_numpy(self.init_airfoils_np[idx].copy()),
            torch.from_numpy(self.target_airfoils_np[idx].copy()),
            torch.from_numpy(self.conditions_scaled_np[idx].copy()),
            torch.from_numpy(self.alpha_scaled_np[idx].copy()),
            torch.from_numpy(self.alpha_true_np[idx].copy()),
        )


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


def evaluate_generation(bae_model,unet,sampler,init_xy_np,target_xy_np,c_np,alpha_true_np,device: str,case_nums_np=None,):
    param_scaler = scaler(PARAMS_MEAN_STD)
    alpha_scaler = scaler(AOAS_MEAN_STD)
    c_scaled = param_scaler.transform(np.asarray(c_np, dtype=np.float32)).astype(np.float32)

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
        alpha_pred = alpha_scaler.inverse_transform(alpha_scaled)

    gen_xy_np = gen_xy.detach().cpu().numpy().astype(np.float32)
    gen_latent_np = gen_latent.detach().cpu().numpy().astype(np.float32)
    target_latent_np = target_latent.detach().cpu().numpy().astype(np.float32)
    alpha_pred_np = alpha_pred.detach().cpu().numpy().astype(np.float32).reshape(-1, 1)
    alpha_true_arr = np.asarray(alpha_true_np, dtype=np.float32).reshape(-1, 1)

    gen_xy_r = np.asarray([renorm_airfoil(x) for x in gen_xy_np], dtype=np.float32)
    target_xy_r = np.asarray([renorm_airfoil(x) for x in np.asarray(target_xy_np, dtype=np.float32)], dtype=np.float32)
    diff = gen_xy_r - target_xy_r
    sample_xy_mse = np.mean(diff ** 2, axis=(1, 2))
    sample_xy_mae = np.mean(np.abs(diff), axis=(1, 2))

    geom_gen_list = []
    geom_true_list = []
    rows = []
    shape_mse_sum = 0.0
    shape_mae_sum = 0.0
    shape_pair_count = 0
    contour_ok = 0
    case_nums_arr = None if case_nums_np is None else np.asarray(case_nums_np)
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
            "sample_index": int(i),
            "case_num": int(case_nums_arr[i]) if case_nums_arr is not None and i < len(case_nums_arr) else None,
            "xy_mse": float(sample_xy_mse[i]),
            "xy_mae": float(sample_xy_mae[i]),
            "aoa_true": float(alpha_true_arr[i, 0]),
            "aoa_pred": float(alpha_pred_np[i, 0]),
            "latent_l2": float(np.mean((gen_latent_np[i] - target_latent_np[i]) ** 2)),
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
    alpha_err = alpha_pred_np - alpha_true_arr
    metrics = {
        "metric_definition": "model a",
        "generated_samples": int(len(gen_xy_r)),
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
        "xy_worst_case_num": int(case_nums_arr[worst_xy_idx]) if case_nums_arr is not None and worst_xy_idx is not None else None,
        "shape_mse": float(shape_mse_sum / shape_pair_count) if shape_pair_count > 0 else float("nan"),
        "shape_mae": float(shape_mae_sum / shape_pair_count) if shape_pair_count > 0 else float("nan"),
        "latent_mse": float(np.mean((gen_latent_np - target_latent_np) ** 2)),
        "aoa_mae": float(np.mean(np.abs(alpha_err))),
        "aoa_rmse": float(np.sqrt(np.mean(alpha_err ** 2))),
        "aoa_true_mean": float(np.mean(alpha_true_arr)),
        "aoa_true_std": float(np.std(alpha_true_arr)),
        "aoa_pred_mean": float(np.mean(alpha_pred_np)),
        "aoa_pred_std": float(np.std(alpha_pred_np)),
        "aoa_bias": float(np.mean(alpha_err)),
        "aoa_corr": float(np.corrcoef(alpha_true_arr.reshape(-1), alpha_pred_np.reshape(-1))[0, 1]) if len(alpha_true_arr) > 1 else float("nan"),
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
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2)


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


def build_ae() -> BezierAutoencoder:
    return BezierAutoencoder(
        n_control_points=AE_N_CONTROL_POINTS,
        n_data_points=AE_N_DATA_POINTS,
        cp_layers=AE_CP_LAYERS,
        w_layers=AE_W_LAYERS,
        batch_size=1,
        auto_batch=False,
        w_multiplier=AE_W_MULTIPLIER,
        w_min=AE_W_MIN,
        unrestricted=False,
        activation=nn.GELU(),
        activation_cp=nn.GELU(),
        activation_w=nn.GELU(),
        learn_weights=True,
        n_channels=2,
        no_activ=False,
        x_scaler=AE_X_SCALER,
        y_scaler=AE_Y_SCALER,
    )


def build_unet() -> Unet_AoAInit:
    return Unet_AoAInit(**UNET_CFG)


def build_sampler() -> BaselineSampler_AoA:
    return BaselineSampler_AoA(**SAMPLER_CFG)


def normalize_xy(x_np: np.ndarray) -> np.ndarray:
    x = np.asarray(x_np, dtype=np.float32).copy()
    x[:, 0, :] = (x[:, 0, :] - AE_X_SCALER[0]) * AE_X_SCALER[1]
    x[:, 1, :] = (x[:, 1, :] - AE_Y_SCALER[0]) * AE_Y_SCALER[1]
    return x

#xy -> latent
def encode_airfoils(bae_model: BezierAutoencoder, x_np: np.ndarray, device: str, batch_size: int = 512) -> np.ndarray:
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
def train_ae(bae_model: BezierAutoencoder, train_np: np.ndarray, test_np: np.ndarray, device: str) -> None:
    ensure_dir(Path("model_data") / "model_checkpoints")
    bezier_train = ShapeDataset(normalize_xy(train_np), device="cpu")
    bezier_test = ShapeDataset(normalize_xy(test_np), device="cpu")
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
    )
    bae_model.eval()

#train / load AE 
def train_or_load_ae(bae_model: BezierAutoencoder, train_np: np.ndarray, test_np: np.ndarray, device: str):
    ensure_dir(AE_CHECKPOINT_DIR)
    #take checkpoint if exist
    if LOADING_AE and AE_STATE_PATH.exists() and AE_STATS_PATH.exists():
        print(f"Loading AE checkpoint: {AE_STATE_PATH}")
        bae_model.load_state_dict(torch.load(AE_STATE_PATH, map_location=device, weights_only=False))
        bae_model.to(device)
        bae_model.eval()
        ae_stats = torch.load(AE_STATS_PATH, map_location="cpu", weights_only=False)
        return bae_model, ae_stats, True
    
    #or train fresh
    print("Training AE from scratch.")
    train_ae(bae_model, train_np, test_np, device=device)
    torch.save(bae_model.state_dict(), AE_STATE_PATH)
    internal_stats_path = Path("model_data") / "model_checkpoints" / "main_bezier_autoencoder_stats"
    if internal_stats_path.exists():
        ae_stats = torch.load(internal_stats_path, map_location="cpu", weights_only=False)
    else:
        ae_stats = {"train_loss": [], "test_loss": [], "test_loss_mse": []}
    torch.save(ae_stats, AE_STATS_PATH)
    return bae_model, ae_stats, False

# train when not loading 
def train_ddm(
    bae_model: BezierAutoencoder,
    init_train_np: np.ndarray,
    target_train_np: np.ndarray,
    c_train_np: np.ndarray,
    alpha_train_np: np.ndarray,
    init_test_np: np.ndarray,
    target_test_np: np.ndarray,
    c_test_np: np.ndarray,
    alpha_test_np: np.ndarray,
    device: str,
):
    latent_train = encode_airfoils(bae_model, target_train_np, device=device)
    latent_init_train = encode_airfoils(bae_model, init_train_np, device=device)
    latent_test = encode_airfoils(bae_model, target_test_np, device=device)
    latent_init_test = encode_airfoils(bae_model, init_test_np, device=device)

    dataset_train = AirfoilDatasetInit(
        latent_train,
        np.asarray(alpha_train_np, dtype=np.float32).reshape(-1),
        np.asarray(c_train_np, dtype=np.float32),
        latent_init_train,
        inp_paras_mean_std=PARAMS_MEAN_STD,
        aoas_opt_mean_std=AOAS_MEAN_STD,
        device="cpu",
        output_mode="conditional",
    )
    dataset_test = AirfoilDatasetInit(
        latent_test,
        np.asarray(alpha_test_np, dtype=np.float32).reshape(-1),
        np.asarray(c_test_np, dtype=np.float32),
        latent_init_test,
        inp_paras_mean_std=PARAMS_MEAN_STD,
        aoas_opt_mean_std=AOAS_MEAN_STD,
        device="cpu",
        output_mode="conditional",
    )

    unet = build_unet().to(device)
    sampler = build_sampler()
    ddm = DDM_AoAInit(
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
        loss_type=DDM_LOSS_TYPE,
        huber_delta=DDM_HUBER_DELTA,
        opt_lr=DDM_OPT_LR,
        opt_betas=DDM_OPT_BETAS,
        opt_eps=DDM_OPT_EPS,
        lr_scheduler=DDM_LR_SCHEDULER,
        ReduceLROnPlateau_mode=DDM_RLROP_MODE,
        ReduceLROnPlateau_factor=DDM_RLROP_FACTOR,
        ReduceLROnPlateau_patience=DDM_RLROP_PATIENCE,
        CosineAnnealingLR_T_max=DDM_COS_T_MAX,
        CosineAnnealingWarmRestarts_T_0=DDM_COSWR_T_0,
        CosineAnnealingWarmRestarts_T_mult=DDM_COSWR_T_MULT,
        checkpoint=None,
        train_mode=True,
    )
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
    )
    ddm.unet.eval()
    return ddm.unet, ddm.sampler, ddm.stats

#Train / Load DDM 
def train_or_load_ddm(
    bae_model: BezierAutoencoder,
    init_train_np: np.ndarray,
    target_train_np: np.ndarray,
    c_train_np: np.ndarray,
    alpha_train_np: np.ndarray,
    init_test_np: np.ndarray,
    target_test_np: np.ndarray,
    c_test_np: np.ndarray,
    alpha_test_np: np.ndarray,
    device: str,
    ae_loaded_from_checkpoint: bool,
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
        init_test_np=init_test_np,
        target_test_np=target_test_np,
        c_test_np=c_test_np,
        alpha_test_np=alpha_test_np,
        device=device,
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
    n_items = 0
    xy_numel = 0
    shape_pairs = 0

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

    return {
        "xy_recon_mse": float(xy_mse_sum / xy_numel) if xy_numel > 0 else float("nan"),
        "xy_recon_mae": float(xy_mae_sum / xy_numel) if xy_numel > 0 else float("nan"),
        "shape_recon_mse": float(shape_mse_sum / shape_pairs) if shape_pairs > 0 else float("nan"),
        "shape_recon_mae": float(shape_mae_sum / shape_pairs) if shape_pairs > 0 else float("nan"),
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

        #only train with the fraction (100, 75, 50, 25)%
        init_airfoils_train_np, target_airfoils_train_np, c_train_np, alpha_train_np = subset_fraction(
            prepared["init_airfoils_train_np"],
            prepared["target_airfoils_train_np"],
            prepared["c_train_np"],
            prepared["alpha_train_np"],
        )

        #use the full test set for evaluation
        init_airfoils_test_np = prepared["init_airfoils_test_np"]
        target_airfoils_test_np = prepared["target_airfoils_test_np"]
        c_test_np = prepared["c_test_np"]
        alpha_test_np = prepared["alpha_test_np"]

        #autoencoder gets trained or loaded
        bae_model = build_ae()
        bae_model, ae_stats, ae_loaded_from_checkpoint = train_or_load_ae(
            bae_model,
            target_airfoils_train_np,
            target_airfoils_test_np,
            device=device,
        )

        #ddm gets trained or loaded
        unet, sampler, ddm_stats, ddm_loaded_from_checkpoint = train_or_load_ddm(
            bae_model=bae_model,
            init_train_np=init_airfoils_train_np,
            target_train_np=target_airfoils_train_np,
            c_train_np=c_train_np,
            alpha_train_np=alpha_train_np,
            init_test_np=init_airfoils_test_np,
            target_test_np=target_airfoils_test_np,
            c_test_np=c_test_np,
            alpha_test_np=alpha_test_np,
            device=device,
            ae_loaded_from_checkpoint=ae_loaded_from_checkpoint,
        )

        #scale the conditions for the test set
        param_scaler = scaler(PARAMS_MEAN_STD)
        alpha_scaler = scaler(AOAS_MEAN_STD)
        c_test_scaled_np = param_scaler.transform(np.asarray(c_test_np, dtype=np.float32)).astype(np.float32)
        alpha_test_scaled_np = alpha_scaler.transform(np.asarray(alpha_test_np, dtype=np.float32)).astype(np.float32)
        alpha_test_true_np = np.asarray(alpha_test_np, dtype=np.float32)

        #test the AE reconstructions and save metrics and plots
        ae_test_metrics = evaluate_bezier_autoencoder(bae_model, target_airfoils_test_np, device=device)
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
        test_dataset = AirfoilBezierEvalDataset(
            init_airfoils_np=init_airfoils_test_np,
            target_airfoils_np=target_airfoils_test_np,
            conditions_scaled_np=c_test_scaled_np,
            alpha_scaled_np=alpha_test_scaled_np,
            alpha_true_np=alpha_test_true_np,
        )
        test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False, drop_last=False)

        case_nums_test_np = prepared.get("case_nums_test_np")
        generation_case_indices = np.arange(len(test_dataset), dtype=np.int64) #which cases
        generation_case_nums = None #amount of cases
        generation_sample_source = "full model_a test set"
        #only take the one model b will as well to compare fairly. 
        if case_nums_test_np is not None:
            generation_case_indices, generation_case_nums = common_model_a_b_test_indices(case_nums_test_np)
            generation_sample_source = "common case_num intersection with model_b test_trajectory"
            print(
                f"Generation metrics use {len(generation_case_indices)} common Model-B test cases "
                f"out of {len(test_dataset)} Model-A test cases."
            )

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
                "plateau": ae_plateau,
                "history": ae_history_meta,
            },
            "DDM": {
                "test_noise_metrics": test_metrics,
                "generation_metrics": block_a_metrics,
                "plateau": ddm_plateau,
                "history": {
                    "train_loss_csv": "csv/train_loss_ddm.csv",
                    "test_loss_csv": "csv/test_loss_ddm.csv",
                    "training_history_csv": "csv/training_history_a_new.csv",
                    "airfoil_statistics_per_sample_csv": "csv/block_a_airfoil_statistics_per_sample_a_new.csv",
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
                "ae_match_source": "checkpoint architecture + supervisor settings",
                "ddm_match_source": "checkpoint scaler values + ddm_baseline config",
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
            plot_bezier_test_samples(
                x_batch=target_airfoils_test_np,
                plot_dir=bezier_test_plot_dir,
                n_samples=5,
                seed=SEED,
                prefix="target_bezier_test_a_new",
            )
            plot_true_vs_generated_airfoils_a_new(
                init_airfoils_xy=init_airfoils_test_np,
                target_airfoils_xy=target_airfoils_test_np,
                c_scaled_test=c_test_scaled_np,
                alpha_true_test=alpha_test_true_np.reshape(-1),
                bae_model=bae_model,
                sampler=sampler,
                unet=unet,
                alpha_scaler=alpha_scaler,
                plot_dir=bezier_test_plot_dir,
                device=device,
                filename="true_vs_generated_bezier_airfoils_a_new.png",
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
