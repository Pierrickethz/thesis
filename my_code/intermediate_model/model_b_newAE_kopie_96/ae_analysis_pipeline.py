"""Standalone AE-comparison analysis script.

NOT part of the training pipeline. This script reads model_a checkpoints
and compares them to the local AE. Run separately if you need the cross-folder AE comparison.

The main training pipeline (model.py, pipeline.py, run_pipeline.py) is fully self-contained
and does NOT depend on model_a.
"""
from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

try:
    if __package__:
        from . import model
        from . import pipeline as data_pipeline
        from ..model_a.model import (
            as_list,
            evaluate_bezier_autoencoder,
            plateau_summary,
            save_loss_csv,
        )
        from ..model_a.plotting.plotting_a import (
            plot_bezier_autoencoder_reconstructions,
            plot_bezier_target_control_points,
            plot_bezier_test_samples,
            smooth_train_test_loss_plot,
            train_test_loss_plot,
        )
    else:
        raise ImportError
except Exception:
    _THIS_DIR = Path(__file__).resolve().parent
    _PARENT = _THIS_DIR.parent
    if str(_PARENT) not in sys.path:
        sys.path.insert(0, str(_PARENT))

    model_spec = importlib.util.spec_from_file_location("model_b_model", _THIS_DIR / "model.py")
    model = importlib.util.module_from_spec(model_spec)
    assert model_spec.loader is not None
    model_spec.loader.exec_module(model)

    pipeline_spec = importlib.util.spec_from_file_location("model_b_pipeline", _THIS_DIR / "pipeline.py")
    data_pipeline = importlib.util.module_from_spec(pipeline_spec)
    assert pipeline_spec.loader is not None
    pipeline_spec.loader.exec_module(data_pipeline)

    from model_a.model import (
        as_list,
        evaluate_bezier_autoencoder,
        plateau_summary,
        save_loss_csv,
    )
    from model_a.plotting.plotting_a import (
        plot_bezier_autoencoder_reconstructions,
        plot_bezier_target_control_points,
        plot_bezier_test_samples,
        smooth_train_test_loss_plot,
        train_test_loss_plot,
    )


FRACTION = 100
AE_TEST_DIRNAME = "AE_test"
CASE_SLICE_PLOT_SPECS = [
    {"split_name": "train", "case_num": 52, "slices": None, "n_slices": 3},
]


def ensure_dir(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    return path


def save_json(obj, path: Path) -> None:
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2)


def _case_plot_prefix(split_name: str, case_num: int) -> str:
    return f"bezier_model_b_onestep_ae_{split_name}_case{int(case_num):03d}"


def _serialize_stats(stats):
    if isinstance(stats, dict):
        return {k: _serialize_stats(v) for k, v in stats.items()}
    if isinstance(stats, np.ndarray):
        return stats.tolist()
    if isinstance(stats, (np.floating,)):
        return float(stats)
    if isinstance(stats, (np.integer,)):
        return int(stats)
    return stats


def _summarize_loss_series(values, tail_window: int = 50):
    vals = [float(v) for v in as_list(values)]
    if not vals:
        return {
            "count": 0,
            "last": None,
            "best": None,
            "mean_last_window": None,
            "window_size": tail_window,
        }
    window_vals = vals[-min(tail_window, len(vals)) :]
    return {
        "count": int(len(vals)),
        "last": float(vals[-1]),
        "best": float(min(vals)),
        "mean_last_window": float(np.mean(window_vals)),
        "window_size": int(len(window_vals)),
    }


def _compact_history(stats: dict) -> dict:
    stats_s = _serialize_stats(stats)
    compact = {}
    for key, value in stats_s.items():
        if key in {"train_loss", "test_loss", "test_loss_mse"}:
            compact[key] = _summarize_loss_series(value)
        else:
            compact[key] = value
    return compact


def _default_selected_indices(n_items: int) -> list[int]:
    preferred = [108, 67, 119, 42, 12]
    chosen = [idx for idx in preferred if idx < n_items]
    if chosen:
        return chosen
    return list(range(min(5, n_items)))


def _plot_airfoil(ax, xy, color="black", linewidth=1.4):
    pts = np.asarray(xy, dtype=np.float32)
    if pts.ndim == 2 and pts.shape[1] == 2:
        pts = pts.T
    if pts.ndim != 2 or pts.shape[0] != 2:
        ax.text(0.5, 0.5, "none", transform=ax.transAxes, ha="center", va="center")
    else:
        ax.plot(pts[0], pts[1], color=color, linewidth=linewidth)
    ax.set_xlim(-0.02, 1.02)
    ax.set_ylim(-0.18, 0.18)
    ax.set_aspect("equal")
    ax.axis("off")


def _select_middle_slices(case_df: pd.DataFrame, n_slices: int) -> list[int]:
    candidates = case_df.loc[(case_df["initial"] != 1) & (case_df["final"] != 1)]
    if candidates.empty:
        candidates = case_df
    slices = candidates["slice_num"].astype(int).to_numpy()
    if len(slices) <= int(n_slices):
        return [int(s) for s in slices]
    pick_positions = np.linspace(0, len(slices) - 1, int(n_slices), dtype=int)
    return [int(slices[pos]) for pos in pick_positions]


def _decode_reconstruction(bae_model, x_np: np.ndarray, device: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    x_tensor = torch.from_numpy(np.asarray(x_np, dtype=np.float32).copy()).to(device)
    x_tensor[:, 0, :] = (x_tensor[:, 0, :] - float(bae_model.x_scaler[0])) * float(bae_model.x_scaler[1])
    x_tensor[:, 1, :] = (x_tensor[:, 1, :] - float(bae_model.y_scaler[0])) * float(bae_model.y_scaler[1])
    with torch.no_grad():
        old_auto_batch = getattr(bae_model, "auto_batch", False)
        try:
            bae_model.change_auto_batch(True)
        except Exception:
            pass
        recon_xy, _, _, cp, w = bae_model.forward(x_tensor)
        try:
            bae_model.change_auto_batch(old_auto_batch)
        except Exception:
            pass

    recon_np = recon_xy.detach().cpu().numpy().astype(np.float32)
    cp_np = cp.detach().cpu().numpy().astype(np.float32)
    recon_np[:, 0, :] = recon_np[:, 0, :] / float(bae_model.x_scaler[1]) + float(bae_model.x_scaler[0])
    recon_np[:, 1, :] = recon_np[:, 1, :] / float(bae_model.y_scaler[1]) + float(bae_model.y_scaler[0])
    cp_np[:, 0, :] = cp_np[:, 0, :] / float(bae_model.x_scaler[1]) + float(bae_model.x_scaler[0])
    cp_np[:, 1, :] = cp_np[:, 1, :] / float(bae_model.y_scaler[1]) + float(bae_model.y_scaler[0])
    return recon_np, cp_np, w.detach().cpu().numpy().astype(np.float32)


def _safe_float(value) -> float:
    value = float(value)
    return value if np.isfinite(value) else float("nan")


def evaluate_case_slice_reconstructions(
    x_np: np.ndarray,
    slices: list[int],
    case_num: int,
    bae_model,
    device: str,
) -> tuple[list[dict], dict]:
    recon_np, _, _ = _decode_reconstruction(bae_model, x_np, device)
    records = []
    for idx, slice_num in enumerate(slices):
        true_xy = np.asarray(x_np[idx], dtype=np.float32)
        recon_xy = np.asarray(recon_np[idx], dtype=np.float32)
        diff = recon_xy - true_xy
        point_l2 = np.linalg.norm(diff, axis=0)
        x_ref = true_xy[0]
        x_min = float(np.min(x_ref))
        x_max = float(np.max(x_ref))
        x_chord = (x_ref - x_min) / max(x_max - x_min, 1e-8)
        middle_mask = (x_chord >= 0.15) & (x_chord <= 0.85)
        le_mask = x_chord <= 0.20
        te_mask = x_chord >= 0.85

        true_slope = np.diff(true_xy, axis=1)
        recon_slope = np.diff(recon_xy, axis=1)
        slope_l2 = np.linalg.norm(recon_slope - true_slope, axis=0)
        slope_x = 0.5 * (x_chord[1:] + x_chord[:-1])
        mid_slope = slope_l2[(slope_x >= 0.15) & (slope_x <= 0.85)]

        true_curv = true_xy[:, 2:] - 2.0 * true_xy[:, 1:-1] + true_xy[:, :-2]
        recon_curv = recon_xy[:, 2:] - 2.0 * recon_xy[:, 1:-1] + recon_xy[:, :-2]
        curv_l2 = np.linalg.norm(recon_curv - true_curv, axis=0)
        curv_x = x_chord[1:-1]
        mid_curv = curv_l2[(curv_x >= 0.15) & (curv_x <= 0.85)]

        true_y_waviness = np.abs(np.diff(true_xy[1], n=2))
        recon_y_waviness = np.abs(np.diff(recon_xy[1], n=2))
        waviness_abs_error = np.abs(recon_y_waviness - true_y_waviness)
        mid_waviness = waviness_abs_error[(curv_x >= 0.15) & (curv_x <= 0.85)]

        tip_idx = int(np.argmin(x_ref))
        worst_idx = int(np.argmax(point_l2))
        record = {
            "case_num": int(case_num),
            "slice_num": int(slice_num),
            "xy_recon_mse": _safe_float(np.mean(diff**2)),
            "xy_recon_mae": _safe_float(np.mean(np.abs(diff))),
            "xy_recon_rmse": _safe_float(np.sqrt(np.mean(diff**2))),
            "point_error_mean_l2": _safe_float(np.mean(point_l2)),
            "point_error_p95_l2": _safe_float(np.percentile(point_l2, 95)),
            "point_error_max_l2": _safe_float(np.max(point_l2)),
            "worst_point_index": worst_idx,
            "worst_point_x": _safe_float(true_xy[0, worst_idx]),
            "worst_point_y": _safe_float(true_xy[1, worst_idx]),
            "middle_band_point_error_mean_l2": _safe_float(np.mean(point_l2[middle_mask])) if np.any(middle_mask) else float("nan"),
            "middle_band_point_error_p95_l2": _safe_float(np.percentile(point_l2[middle_mask], 95)) if np.any(middle_mask) else float("nan"),
            "leading_edge_point_error_mean_l2": _safe_float(np.mean(point_l2[le_mask])) if np.any(le_mask) else float("nan"),
            "trailing_edge_point_error_mean_l2": _safe_float(np.mean(point_l2[te_mask])) if np.any(te_mask) else float("nan"),
            "tip_error_l2": _safe_float(point_l2[tip_idx]),
            "tip_index": tip_idx,
            "middle_band_slope_error_mean_l2": _safe_float(np.mean(mid_slope)) if mid_slope.size else float("nan"),
            "middle_band_curvature_error_mean_l2": _safe_float(np.mean(mid_curv)) if mid_curv.size else float("nan"),
            "y_waviness_true_mean_abs_second_diff": _safe_float(np.mean(true_y_waviness)),
            "y_waviness_recon_mean_abs_second_diff": _safe_float(np.mean(recon_y_waviness)),
            "y_waviness_abs_error_mean": _safe_float(np.mean(waviness_abs_error)),
            "middle_band_y_waviness_abs_error_mean": _safe_float(np.mean(mid_waviness)) if mid_waviness.size else float("nan"),
        }
        records.append(record)

    def _mean(key: str) -> float:
        vals = np.asarray([row[key] for row in records], dtype=np.float64)
        vals = vals[np.isfinite(vals)]
        return _safe_float(np.mean(vals)) if vals.size else float("nan")

    summary = {
        "case_num": int(case_num),
        "slices": [int(s) for s in slices],
        "n_slices": int(len(records)),
        "xy_recon_mse_mean": _mean("xy_recon_mse"),
        "xy_recon_rmse_mean": _mean("xy_recon_rmse"),
        "point_error_mean_l2_mean": _mean("point_error_mean_l2"),
        "point_error_p95_l2_mean": _mean("point_error_p95_l2"),
        "point_error_max_l2_max": _safe_float(np.max([row["point_error_max_l2"] for row in records])) if records else float("nan"),
        "middle_band_point_error_mean_l2_mean": _mean("middle_band_point_error_mean_l2"),
        "middle_band_curvature_error_mean_l2_mean": _mean("middle_band_curvature_error_mean_l2"),
        "middle_band_y_waviness_abs_error_mean": _mean("middle_band_y_waviness_abs_error_mean"),
        "tip_error_l2_mean": _mean("tip_error_l2"),
    }
    return records, summary


def load_case_slice_airfoils(
    split_name: str,
    slices: list[int] | None,
    case_num: int | None = None,
    case_index: int | None = None,
    n_slices: int = 3,
) -> tuple[np.ndarray, list[int], int]:
    df_train, df_test, df_val = pd.read_pickle(data_pipeline.data_dir_b / "train_test_val.pkl")
    airfoils_train, airfoils_test, airfoils_val = pd.read_pickle(data_pipeline.data_dir_b / "train_test_val_airfoils.pkl")
    split_map = {
        "train": (df_train, airfoils_train),
        "val": (df_val, airfoils_val),
        "test": (df_test, airfoils_test),
    }
    if split_name not in split_map:
        raise ValueError(f"Unknown split_name={split_name}")
    df_split, airfoils_split = split_map[split_name]

    df_split = df_split.reset_index(drop=True).copy()
    df_split["_row_idx"] = np.arange(len(df_split), dtype=np.int64)
    case_nums_sorted = sorted(df_split["case_num"].unique().tolist())
    if case_num is None:
        if case_index is None:
            raise ValueError("Either case_num or case_index must be provided.")
        if case_index < 0 or case_index >= len(case_nums_sorted):
            raise IndexError(f"case_index={case_index} out of range for split '{split_name}' with {len(case_nums_sorted)} cases")
        case_num = int(case_nums_sorted[case_index])
    elif int(case_num) not in case_nums_sorted:
        raise ValueError(f"case_num={case_num} not found in split '{split_name}'")
    case_num = int(case_num)

    case_df = df_split.loc[df_split["case_num"] == case_num].sort_values("slice_num")
    if slices is None:
        slices = _select_middle_slices(case_df, n_slices=n_slices)
    selected_rows = case_df.loc[case_df["slice_num"].isin([int(s) for s in slices])]
    available_slices = selected_rows["slice_num"].astype(int).tolist()
    if selected_rows.empty:
        raise RuntimeError(f"No requested slices {slices} found for case_num={case_num} in split '{split_name}'")

    row_indices = selected_rows["_row_idx"].to_numpy(dtype=np.int64)
    return np.asarray(airfoils_split, dtype=np.float32)[row_indices], available_slices, case_num


def plot_case_slice_reconstructions(
    x_np: np.ndarray,
    slices: list[int],
    case_num: int,
    bae_model,
    device: str,
    plot_dir: Path,
    filename: str,
) -> None:
    if len(x_np) == 0:
        return

    x_tensor = torch.from_numpy(np.asarray(x_np, dtype=np.float32)).to(device)
    with torch.no_grad():
        old_auto_batch = getattr(bae_model, "auto_batch", False)
        try:
            bae_model.change_auto_batch(True)
        except Exception:
            pass
        z = bae_model.encode(x_tensor, return_z=True, scale_input=True)
        recon_xy, _, _ = bae_model.decode_z(z, z_ae_mode=False, denormalize_output=True, normalized_data=False)
        try:
            bae_model.change_auto_batch(old_auto_batch)
        except Exception:
            pass
    recon_np = recon_xy.detach().cpu().numpy().astype(np.float32)

    fig, ax = plt.subplots(len(x_np), 2, figsize=(8.5, 2.6 * len(x_np)))
    if len(x_np) == 1:
        ax = np.asarray([ax])

    for row, slice_num in enumerate(slices):
        _plot_airfoil(ax[row, 0], x_np[row], color="black")
        ax[row, 0].set_title(f"case {case_num} slice {int(slice_num)}")
        _plot_airfoil(ax[row, 1], recon_np[row], color="#9467bd")
        ax[row, 1].set_title("xy -> AE -> xy")

    plt.tight_layout()
    plt.savefig(plot_dir / filename, dpi=220)
    plt.close(fig)


def plot_case_slice_triptych(
    x_np: np.ndarray,
    slices: list[int],
    case_num: int,
    bae_model,
    device: str,
    plot_dir: Path,
    filename: str,
) -> None:
    if len(x_np) == 0:
        return

    recon_np, cp_np, w_np = _decode_reconstruction(bae_model, x_np, device)

    fig, ax = plt.subplots(len(x_np), 3, figsize=(12.8, 2.75 * len(x_np)))
    if len(x_np) == 1:
        ax = np.asarray([ax])

    w_min = float(np.min(w_np))
    w_max = float(np.max(w_np))
    if abs(w_max - w_min) < 1e-8:
        w_max = w_min + 1e-8
    point_scatter = None

    for row, slice_num in enumerate(slices):
        true_xy = np.asarray(x_np[row], dtype=np.float32)
        recon_xy_row = recon_np[row]
        cp_row = cp_np[row]
        w_row = w_np[row, 0]

        _plot_airfoil(ax[row, 0], true_xy, color="black")
        ax[row, 0].set_title(f"xy Airfoil\ncase {case_num}, slice {int(slice_num)}")

        ax[row, 1].plot(recon_xy_row[0], recon_xy_row[1], color="#9467bd", linewidth=1.4)
        ax[row, 1].plot(cp_row[0], cp_row[1], color="#ff7f0e", linewidth=0.9, alpha=0.8)
        point_scatter = ax[row, 1].scatter(
            cp_row[0],
            cp_row[1],
            c=w_row,
            cmap="YlOrRd",
            vmin=w_min,
            vmax=w_max,
            s=18,
            edgecolors="none",
            zorder=3,
        )
        ax[row, 1].set_xlim(-0.02, 1.02)
        ax[row, 1].set_ylim(-0.18, 0.18)
        ax[row, 1].set_aspect("equal")
        ax[row, 1].axis("off")
        ax[row, 1].set_title("bezier airfoil")

        ax[row, 2].plot(true_xy[0], true_xy[1], color="black", linewidth=1.2, label="xy")
        ax[row, 2].plot(recon_xy_row[0], recon_xy_row[1], color="#9467bd", linewidth=1.2, label="reconstruction")
        ax[row, 2].set_xlim(-0.02, 1.02)
        ax[row, 2].set_ylim(-0.18, 0.18)
        ax[row, 2].set_aspect("equal")
        ax[row, 2].axis("off")
        ax[row, 2].set_title("xy reconstructions")
        if row == 0:
            ax[row, 2].legend(loc="lower left", fontsize=8, frameon=True)

    if point_scatter is not None:
        cbar = fig.colorbar(point_scatter, ax=ax[:, 1], fraction=0.035, pad=0.015)
        cbar.set_label("Bezier weight", fontsize=8)
        cbar.ax.tick_params(labelsize=8)

    plt.tight_layout()
    plt.savefig(plot_dir / filename, dpi=220)
    plt.close(fig)


def plot_case_slice_control_points_only(
    x_np: np.ndarray,
    slices: list[int],
    case_num: int,
    bae_model,
    device: str,
    plot_dir: Path,
    filename: str,
) -> None:
    if len(x_np) == 0:
        return

    x_tensor = torch.from_numpy(np.asarray(x_np, dtype=np.float32).copy()).to(device)
    x_tensor[:, 0, :] = (x_tensor[:, 0, :] - float(bae_model.x_scaler[0])) * float(bae_model.x_scaler[1])
    x_tensor[:, 1, :] = (x_tensor[:, 1, :] - float(bae_model.y_scaler[0])) * float(bae_model.y_scaler[1])

    with torch.no_grad():
        old_auto_batch = getattr(bae_model, "auto_batch", False)
        try:
            bae_model.change_auto_batch(True)
        except Exception:
            pass
        _, _, _, cp, _ = bae_model.forward(x_tensor)
        try:
            bae_model.change_auto_batch(old_auto_batch)
        except Exception:
            pass

    cp_np = cp.detach().cpu().numpy().astype(np.float32)
    cp_np[:, 0, :] = cp_np[:, 0, :] / float(bae_model.x_scaler[1]) + float(bae_model.x_scaler[0])
    cp_np[:, 1, :] = cp_np[:, 1, :] / float(bae_model.y_scaler[1]) + float(bae_model.y_scaler[0])

    fig, ax = plt.subplots(len(x_np), 2, figsize=(8.5, 2.6 * len(x_np)))
    if len(x_np) == 1:
        ax = np.asarray([ax])

    cp_colors = np.linspace(0.0, 1.0, cp_np.shape[-1], dtype=np.float32)
    cmap = plt.get_cmap("viridis")

    for row, slice_num in enumerate(slices):
        _plot_airfoil(ax[row, 0], x_np[row], color="black")
        ax[row, 0].set_title(f"case {case_num} slice {int(slice_num)}")

        ax[row, 1].scatter(
            cp_np[row, 0, :],
            cp_np[row, 1, :],
            c=cp_colors,
            cmap=cmap,
            s=20,
        )
        ax[row, 1].set_xlim(-0.02, 1.02)
        ax[row, 1].set_ylim(-0.18, 0.18)
        ax[row, 1].set_aspect("equal")
        ax[row, 1].axis("off")
        ax[row, 1].set_title("AE control points only")

    plt.tight_layout()
    plt.savefig(plot_dir / filename, dpi=220)
    plt.close(fig)


def plot_case_slice_control_point_overlay(
    x_np: np.ndarray,
    slices: list[int],
    case_num: int,
    bae_model,
    device: str,
    plot_dir: Path,
    filename: str,
) -> None:
    if len(x_np) == 0:
        return

    x_tensor = torch.from_numpy(np.asarray(x_np, dtype=np.float32).copy()).to(device)
    x_tensor[:, 0, :] = (x_tensor[:, 0, :] - float(bae_model.x_scaler[0])) * float(bae_model.x_scaler[1])
    x_tensor[:, 1, :] = (x_tensor[:, 1, :] - float(bae_model.y_scaler[0])) * float(bae_model.y_scaler[1])

    with torch.no_grad():
        old_auto_batch = getattr(bae_model, "auto_batch", False)
        try:
            bae_model.change_auto_batch(True)
        except Exception:
            pass
        _, _, _, cp, w = bae_model.forward(x_tensor)
        recon_xy, _, _ = bae_model.decode(cp, w)
        try:
            bae_model.change_auto_batch(old_auto_batch)
        except Exception:
            pass

    cp_np = cp.detach().cpu().numpy().astype(np.float32)
    w_np = w.detach().cpu().numpy().astype(np.float32)
    recon_np = recon_xy.detach().cpu().numpy().astype(np.float32)
    cp_np[:, 0, :] = cp_np[:, 0, :] / float(bae_model.x_scaler[1]) + float(bae_model.x_scaler[0])
    cp_np[:, 1, :] = cp_np[:, 1, :] / float(bae_model.y_scaler[1]) + float(bae_model.y_scaler[0])
    recon_np[:, 0, :] = recon_np[:, 0, :] / float(bae_model.x_scaler[1]) + float(bae_model.x_scaler[0])
    recon_np[:, 1, :] = recon_np[:, 1, :] / float(bae_model.y_scaler[1]) + float(bae_model.y_scaler[0])

    w_min = float(np.min(w_np))
    w_max = float(np.max(w_np))
    if abs(w_max - w_min) < 1e-8:
        w_max = w_min + 1e-8

    fig, ax = plt.subplots(len(x_np), 1, figsize=(8.4, 2.9 * len(x_np)))
    if len(x_np) == 1:
        ax = np.asarray([ax])

    point_scatter = None
    for row, slice_num in enumerate(slices):
        true_xy = np.asarray(x_np[row], dtype=np.float32)
        learned_cp = cp_np[row]
        learned_w = w_np[row, 0]
        recon_xy_row = recon_np[row]

        ax[row].plot(true_xy[0], true_xy[1], color="black", linewidth=1.5, label="true contour")
        ax[row].plot(recon_xy_row[0], recon_xy_row[1], color="#9467bd", linewidth=1.2, label="AE reconstruction")
        ax[row].plot(
            learned_cp[0],
            learned_cp[1],
            color="#ff7f0e",
            linewidth=1.0,
            alpha=0.9,
            label="control polygon",
        )
        point_scatter = ax[row].scatter(
            learned_cp[0],
            learned_cp[1],
            c=learned_w,
            cmap="YlOrRd",
            vmin=w_min,
            vmax=w_max,
            s=22,
            edgecolors="none",
            zorder=3,
            label="control points (weight-colored)",
        )
        ax[row].set_xlim(-0.02, 1.02)
        ax[row].set_ylim(-0.18, 0.18)
        ax[row].set_aspect("equal")
        ax[row].axis("off")
        ax[row].set_title(f"case {case_num} slice {int(slice_num)}: true + AE recon + control polygon")
        if row == 0:
            handles, labels = ax[row].get_legend_handles_labels()
            unique = dict(zip(labels, handles))
            ax[row].legend(
                unique.values(),
                unique.keys(),
                loc="lower left",
                frameon=True,
                fontsize=8,
            )

    if point_scatter is not None:
        cbar = fig.colorbar(point_scatter, ax=ax, fraction=0.025, pad=0.02)
        cbar.set_label("control point weight", fontsize=8)
        cbar.ax.tick_params(labelsize=8)

    plt.tight_layout()
    plt.savefig(plot_dir / filename, dpi=220)
    plt.close(fig)


def build_ae_analysis_splits(prepared: dict) -> dict:
    return {
        "train_np": np.asarray(prepared["airfoils_train_np"], dtype=np.float32),
        "val_np": np.asarray(prepared["airfoils_val_np"], dtype=np.float32),
        "test_np": np.asarray(prepared["airfoils_test_np"], dtype=np.float32),
    }


def summarize_train_slice_coverage() -> dict:
    df_train, _, _ = pd.read_pickle(data_pipeline.data_dir_b / "train_test_val.pkl")
    df_train = df_train.reset_index(drop=True).copy()
    df_train["_row_idx"] = np.arange(len(df_train), dtype=np.int64)

    used_row_indices = []
    used_slice_curr = []
    used_slice_next = []
    per_case_total = {}
    per_case_used = {}

    for case_num, case_df in df_train.groupby("case_num", sort=True):
        case_df = case_df.sort_values("slice_num")
        slice_to_row = {int(row["slice_num"]): int(row["_row_idx"]) for _, row in case_df.iterrows()}
        slices = sorted(slice_to_row.keys())
        per_case_total[int(case_num)] = len(slices)

        used_slices_case = set()
        for slice_curr in slices:
            slice_next = slice_curr + model.STEP_COMPRESSION
            if slice_next in slice_to_row:
                used_row_indices.extend([slice_to_row[slice_curr], slice_to_row[slice_next]])
                used_slice_curr.append(int(slice_curr))
                used_slice_next.append(int(slice_next))
                used_slices_case.add(int(slice_curr))
                used_slices_case.add(int(slice_next))
        per_case_used[int(case_num)] = len(used_slices_case)

    used_row_indices_np = np.asarray(sorted(set(used_row_indices)), dtype=np.int64)
    used_rows = df_train.loc[used_row_indices_np] if len(used_row_indices_np) else df_train.iloc[0:0]
    all_slices = sorted(df_train["slice_num"].astype(int).unique().tolist())
    used_slices = sorted(set(used_slice_curr).union(set(used_slice_next)))

    pair_coverage_ratio = float(len(used_row_indices_np) / max(1, len(df_train)))
    case_coverages = [
        float(per_case_used[case_num] / max(1, per_case_total[case_num]))
        for case_num in sorted(per_case_total.keys())
    ]

    return {
        "step_compression": int(model.STEP_COMPRESSION),
        "train_total_rows": int(len(df_train)),
        "ae_training_rows_used": int(len(df_train)),
        "ae_training_row_coverage_ratio": 1.0,
        "pair_transition_rows_used": int(len(used_row_indices_np)),
        "pair_transition_row_coverage_ratio": pair_coverage_ratio,
        "train_unique_case_count": int(df_train["case_num"].nunique()),
        "ae_training_used_unique_case_count": int(df_train["case_num"].nunique()),
        "pair_transition_used_unique_case_count": int(used_rows["case_num"].nunique()) if len(used_rows) else 0,
        "all_unique_slices": [int(s) for s in all_slices],
        "ae_training_used_unique_slices": [int(s) for s in all_slices],
        "pair_transition_used_unique_slices": [int(s) for s in used_slices],
        "num_all_unique_slices": int(len(all_slices)),
        "num_ae_training_used_unique_slices": int(len(all_slices)),
        "num_pair_transition_used_unique_slices": int(len(used_slices)),
        "pair_transition_per_case_slice_coverage_mean": float(np.mean(case_coverages)) if case_coverages else 0.0,
        "pair_transition_per_case_slice_coverage_min": float(np.min(case_coverages)) if case_coverages else 0.0,
        "pair_transition_per_case_slice_coverage_max": float(np.max(case_coverages)) if case_coverages else 0.0,
        "note": "AE training now uses the full train split; pair-transition coverage is reported separately for the DDM trajectory construction.",
    }


def train_or_load_ae_for_analysis(bae_model, prepared: dict, device: str, output_dir: Path):
    ae_test_checkpoint = ensure_dir(output_dir / "checkpoint_ae")
    ae_test_state_path = ae_test_checkpoint / "ae_state_dict.pt"
    ae_test_stats_path = ae_test_checkpoint / "ae_stats.json"

    if model.LOADING_AE and model.AE_STATE_PATH.exists():
        print(f"Loading shared newAE checkpoint for analysis from: {model.AE_STATE_PATH}")
        checkpoint = torch.load(model.AE_STATE_PATH, map_location=device, weights_only=False)
        state_dict = checkpoint.get("model_state_dict", checkpoint) if isinstance(checkpoint, dict) else checkpoint
        bae_model.load_state_dict(state_dict)
        ae_stats = {}
        if model.AE_STATS_PATH.exists():
            try:
                ae_stats = torch.load(model.AE_STATS_PATH, map_location="cpu", weights_only=False)
            except Exception:
                ae_stats = {}
        for param in bae_model.parameters():
            param.requires_grad_(False)
        bae_model.eval()
        return bae_model, ae_stats, True, model.AE_STATE_PATH

    if model.LOADING_AE and ae_test_state_path.exists():
        print(f"Loading Bezier Model B AE analysis checkpoint from: {ae_test_state_path}")
        try:
            bae_model.load_state_dict(torch.load(ae_test_state_path, map_location=device, weights_only=False))
            ae_stats = {}
            if ae_test_stats_path.exists():
                try:
                    ae_stats = json.loads(ae_test_stats_path.read_text(encoding="utf-8"))
                except Exception:
                    ae_stats = {}
            for param in bae_model.parameters():
                param.requires_grad_(False)
            bae_model.eval()
            return bae_model, ae_stats, True, ae_test_state_path
        except RuntimeError as exc:
            print("AE_test checkpoint is incompatible with the current AE architecture.")
            print(f"Reason: {exc}")
            print("Retraining a fresh Model B Onestep AE for analysis and overwriting the stale AE_test checkpoint.")
    elif ae_test_state_path.exists():
        print(f"Ignoring existing AE_test checkpoint because LOADING_AE=False: {ae_test_state_path}")

    print("No AE_test checkpoint found. Training a fresh Model B Onestep AE for analysis.")
    ae_stats = model.train_ae(
        bae_model,
        np.asarray(prepared["airfoils_train_np"], dtype=np.float32),
        np.asarray(prepared["airfoils_val_np"], dtype=np.float32),
        device=device,
    )
    if ae_stats is None:
        internal_stats_path = Path("model_data") / "model_checkpoints" / "model_b_bezier_autoencoder_stats"
        if internal_stats_path.exists():
            ae_stats = torch.load(internal_stats_path, map_location="cpu", weights_only=False)
        else:
            ae_stats = {}
    torch.save(bae_model.state_dict(), ae_test_state_path)
    save_json(_serialize_stats(ae_stats), ae_test_stats_path)
    for param in bae_model.parameters():
        param.requires_grad_(False)
    bae_model.eval()
    return bae_model, ae_stats, False, ae_test_state_path


def run_ae_analysis(prepared: dict, fraction: int = FRACTION) -> Path:
    model.set_seed(data_pipeline.seed)
    device = model.resolve_device()

    output_dir = ensure_dir(Path(model.OUTPUT_DIR) if model.OUTPUT_DIR else (data_pipeline.local_root / AE_TEST_DIRNAME))
    plot_dir = ensure_dir(output_dir / "plots")
    metrics_dir = ensure_dir(output_dir / "metrics")
    csv_dir = ensure_dir(metrics_dir / "csv")

    splits = build_ae_analysis_splits(prepared)
    bae_model = model.build_ae(device)
    bae_model, ae_stats, ae_loaded_from_checkpoint, ae_checkpoint_path = train_or_load_ae_for_analysis(
        bae_model,
        prepared,
        device,
        output_dir,
    )

    train_metrics = evaluate_bezier_autoencoder(bae_model, splits["train_np"], device=device)
    val_metrics = evaluate_bezier_autoencoder(bae_model, splits["val_np"], device=device)
    test_metrics = evaluate_bezier_autoencoder(bae_model, splits["test_np"], device=device)
    train_slice_coverage = summarize_train_slice_coverage()
    ae_train_loss = as_list(ae_stats.get("train_loss", []))
    ae_test_loss = as_list(ae_stats.get("test_loss", []))
    ae_train_epochs = [int(i * model.AE_STAT_INTERVAL) for i in range(len(ae_train_loss))]
    ae_test_epochs = [int(i * model.AE_STAT_INTERVAL) for i in range(len(ae_test_loss))]

    if ae_train_loss:
        save_loss_csv(csv_dir / "train_loss_ae.csv", ae_train_epochs, ae_train_loss)
    if ae_test_loss:
        save_loss_csv(csv_dir / "test_loss_ae.csv", ae_test_epochs, ae_test_loss)

    if ae_train_loss and ae_test_loss:
        max_loss = max(max(ae_train_loss), max(ae_test_loss))
        y_max = float(max(0.002, min(0.02, max_loss * 1.1)))
        train_test_loss_plot(
            csv_dir / "train_loss_ae.csv",
            csv_dir / "test_loss_ae.csv",
            metrics_dir / "train_test_loss_plot_ae.png",
            title="Model B Onestep AE Train vs Val Loss",
            y_max=y_max,
        )
        smooth_train_test_loss_plot(
            csv_dir / "train_loss_ae.csv",
            csv_dir / "test_loss_ae.csv",
            metrics_dir / "train_test_loss_plot_ae_smooth.png",
            title="Model B Onestep AE Smoothed Train vs Val Loss",
            y_max=y_max,
            window=200,
        )

    ae_plateau = plateau_summary(
        ae_train_epochs,
        ae_train_loss,
        smooth_window=200,
        future_window=200,
    )

    selected_indices = _default_selected_indices(len(splits["test_np"]))
    plot_bezier_autoencoder_reconstructions(
        x_batch=splits["test_np"],
        bae_model=bae_model,
        plot_dir=plot_dir,
        device=device,
        filename="bezier_model_b_onestep_ae_reconstructions.png",
        seed=model.SEED,
    )
    plot_bezier_test_samples(
        x_batch=splits["test_np"],
        plot_dir=plot_dir,
        n_samples=5,
        seed=model.SEED,
        prefix="bezier_model_b_onestep_test_samples",
    )
    plot_bezier_target_control_points(
        x_batch=splits["test_np"],
        bae_model=bae_model,
        plot_dir=plot_dir,
        device=device,
        filename="bezier_model_b_onestep_target_control_points.png",
        seed=model.SEED,
        selected_indices=selected_indices,
    )
    case_slice_plot_entries = []
    for spec in CASE_SLICE_PLOT_SPECS:
        split_name = str(spec["split_name"])
        case_index = int(spec["case_index"]) if "case_index" in spec else None
        case_num_spec = int(spec["case_num"]) if "case_num" in spec else None
        requested_slices = None if spec.get("slices") is None else [int(s) for s in spec["slices"]]
        n_slices = int(spec.get("n_slices", 3))
        case_xy_np, case_slices, case_num = load_case_slice_airfoils(
            split_name=split_name,
            slices=requested_slices,
            case_num=case_num_spec,
            case_index=case_index,
            n_slices=n_slices,
        )
        prefix = _case_plot_prefix(split_name, case_num)
        plot_case_slice_triptych(
            x_np=case_xy_np,
            slices=case_slices,
            case_num=case_num,
            bae_model=bae_model,
            device=device,
            plot_dir=plot_dir,
            filename=f"{prefix}_intermediate_slice_triptych.png",
        )
        plot_case_slice_reconstructions(
            x_np=case_xy_np,
            slices=case_slices,
            case_num=case_num,
            bae_model=bae_model,
            device=device,
            plot_dir=plot_dir,
            filename=f"{prefix}_selected_slices.png",
        )
        plot_case_slice_control_points_only(
            x_np=case_xy_np,
            slices=case_slices,
            case_num=case_num,
            bae_model=bae_model,
            device=device,
            plot_dir=plot_dir,
            filename=f"{prefix}_control_points_only.png",
        )
        plot_case_slice_control_point_overlay(
            x_np=case_xy_np,
            slices=case_slices,
            case_num=case_num,
            bae_model=bae_model,
            device=device,
            plot_dir=plot_dir,
            filename=f"{prefix}_control_point_overlay.png",
        )
        case_slice_plot_entries.append(
            {
                "split_name": split_name,
                "case_index": case_index,
                "case_num": int(case_num),
                "requested_slices": requested_slices,
                "available_slices": [int(s) for s in case_slices],
                "intermediate_slice_triptych_plot_file": f"plots/{prefix}_intermediate_slice_triptych.png",
                "selected_slices_plot_file": f"plots/{prefix}_selected_slices.png",
                "control_point_plot_file": f"plots/{prefix}_control_points_only.png",
                "control_point_overlay_plot_file": f"plots/{prefix}_control_point_overlay.png",
            }
        )

    summary = {
        "AE": {
            "model": model.MODEL_ALIAS,
            "shared_from": model.SHARED_AE_SOURCE_ALIAS,
            "shared_model_a_ae": False,
            "checkpoint": str(ae_checkpoint_path),
            "ae_test_dir": str(output_dir),
            "loaded_from_checkpoint": bool(ae_loaded_from_checkpoint),
            "history": _compact_history(ae_stats),
            "plateau": ae_plateau,
            "train_metrics": train_metrics,
            "val_metrics": val_metrics,
            "test_metrics": test_metrics,
            "metric_note": "Extended reconstruction metrics now include global pointwise error and local tip/upper1/lower1 errors. Use these values as the main guide for further AE refinement.",
            "train_slice_coverage": train_slice_coverage,
            "loss_history_files": {
                "train_loss_csv": "metrics/csv/train_loss_ae.csv",
                "test_loss_csv": "metrics/csv/test_loss_ae.csv",
                "train_vs_val_loss_plot": "metrics/train_test_loss_plot_ae.png",
                "smooth_train_vs_val_loss_plot": "metrics/train_test_loss_plot_ae_smooth.png",
            },
            "case_slice_plots": case_slice_plot_entries,
            "n_train": int(len(splits["train_np"])),
            "n_val": int(len(splits["val_np"])),
            "n_test": int(len(splits["test_np"])),
        }
    }

    save_json(summary, metrics_dir / "metrics_summary.json")
    print(f"Model B Onestep AE analysis: {metrics_dir / 'metrics_summary.json'}")
    return output_dir


def run_intermediate_slice_plot_only(
    split_name: str = "train",
    case_num: int = 52,
    n_slices: int = 3,
) -> Path:
    model.set_seed(data_pipeline.seed)
    device = model.resolve_device()
    output_dir = ensure_dir(Path(model.OUTPUT_DIR) if model.OUTPUT_DIR else (data_pipeline.local_root / AE_TEST_DIRNAME))
    plot_dir = ensure_dir(output_dir / "plots")
    metrics_dir = ensure_dir(output_dir / "metrics")

    bae_model = model.build_ae(device)
    if model.AE_STATE_PATH.exists():
        checkpoint = torch.load(model.AE_STATE_PATH, map_location=device, weights_only=False)
        state_dict = checkpoint.get("model_state_dict", checkpoint) if isinstance(checkpoint, dict) else checkpoint
        bae_model.load_state_dict(state_dict)
    bae_model.eval()

    case_xy_np, case_slices, resolved_case_num = load_case_slice_airfoils(
        split_name=split_name,
        slices=None,
        case_num=case_num,
        n_slices=n_slices,
    )
    prefix = _case_plot_prefix(split_name, resolved_case_num)
    filename = f"{prefix}_intermediate_slice_triptych.png"
    plot_case_slice_triptych(
        x_np=case_xy_np,
        slices=case_slices,
        case_num=resolved_case_num,
        bae_model=bae_model,
        device=device,
        plot_dir=plot_dir,
        filename=filename,
    )
    slice_metric_records, slice_metric_summary = evaluate_case_slice_reconstructions(
        x_np=case_xy_np,
        slices=case_slices,
        case_num=resolved_case_num,
        bae_model=bae_model,
        device=device,
    )
    metrics_csv_path = metrics_dir / "intermediate_slice_reconstruction_metrics.csv"
    pd.DataFrame(slice_metric_records).to_csv(metrics_csv_path, index=False)
    summary = {
        "split_name": split_name,
        "case_num": int(resolved_case_num),
        "selected_slices": [int(s) for s in case_slices],
        "selection_rule": "exclude initial=1 and final=1, then pick evenly over remaining slices",
        "plot_file": f"plots/{filename}",
        "checkpoint": str(model.AE_STATE_PATH),
        "metrics_csv": f"metrics/{metrics_csv_path.name}",
        "slice_metric_summary": slice_metric_summary,
        "slice_metrics": slice_metric_records,
    }
    save_json(summary, metrics_dir / "intermediate_slice_triptych_summary.json")
    print(f"Intermediate slice triptych: {plot_dir / filename}")
    print(f"Intermediate slice summary: {metrics_dir / 'intermediate_slice_triptych_summary.json'}")
    return plot_dir / filename


def main(fraction: int = FRACTION) -> None:
    model.DATA_DIR = str(data_pipeline.data_dir_b)
    model.TRAIN_FRACTION = fraction
    model.OUTPUT_DIR = str(data_pipeline.local_root / AE_TEST_DIRNAME)
    model.SEED = data_pipeline.seed
    model.BATCH_SIZE = data_pipeline.batch_size
    model.LOADING_AE = True
    if "--full" in sys.argv:
        prepared_b = data_pipeline.prepare_data_b()
        output_dir = run_ae_analysis(prepared_b, fraction=fraction)
        print(f"model_b_onestep ae_analysis output: {output_dir}")
    else:
        run_intermediate_slice_plot_only(split_name="train", case_num=52, n_slices=3)


if __name__ == "__main__":
    main()
