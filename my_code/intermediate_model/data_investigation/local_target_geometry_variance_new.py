"""Local target-geometry variance for Model A vs stepwise Model B.

For each test-split anchor, find K nearest samples with similar input context
(condition vector + current/initial geometry + current/initial AoA), then measure
how variable the target descriptors are inside that local neighborhood.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import tempfile
from pathlib import Path

tmp_cache = Path(tempfile.gettempdir())
os.environ.setdefault("MPLCONFIGDIR", str(tmp_cache / "matplotlib-cache"))
os.environ.setdefault("XDG_CACHE_HOME", str(tmp_cache))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

THIS_DIR = Path(__file__).resolve().parent
STEP5_REPO = Path(
    os.environ.get(
        "DATA_INVESTIGATION_GRADIENT_REPO",
        str(THIS_DIR.parent / "gradient_diffusion_model_step5"),
    )
)
if str(STEP5_REPO) not in sys.path:
    sys.path.insert(0, str(STEP5_REPO))

from gradient_diffusion_model.dataset import build_trajectory_pairs, load_raw_splits

from upper_surface_smoothness import _as_xy, _normalize_chord, smoothness_metrics


def calc_polygon_area(points_xy: np.ndarray) -> float:
    pts = _as_xy(points_xy)
    x = pts[0]
    y = pts[1]
    return float(0.5 * abs(np.sum(x[:-1] * y[1:]) + x[-1] * y[0] - np.sum(y[:-1] * x[1:]) - y[-1] * x[0]))


def build_model_a_pairs(df_split: pd.DataFrame, airfoils_split: np.ndarray) -> dict:
    df = df_split.reset_index(drop=True).copy()
    airfoils = np.asarray(airfoils_split, dtype=np.float32)
    df["_row_idx"] = np.arange(len(df), dtype=np.int64)
    init_rows = (
        df.loc[df["initial"] == 1]
        .sort_values(["case_num", "slice_num"])
        .drop_duplicates(subset=["case_num"], keep="first")
    )
    final_rows = (
        df.loc[df["final"] == 1]
        .sort_values(["case_num", "slice_num"])
        .drop_duplicates(subset=["case_num"], keep="first")
    )
    pair_rows = init_rows[["case_num", "_row_idx"]].merge(
        final_rows[["case_num", "_row_idx"]],
        on="case_num",
        how="inner",
        suffixes=("_init", "_final"),
    ).sort_values("case_num")
    if pair_rows.empty:
        raise RuntimeError("No Model A initial/final pairs found.")

    init_idx = pair_rows["_row_idx_init"].to_numpy(dtype=np.int64)
    final_idx = pair_rows["_row_idx_final"].to_numpy(dtype=np.int64)
    init_airfoils = airfoils[init_idx]
    target_airfoils = airfoils[final_idx]
    area_initial = np.asarray([calc_polygon_area(xy) for xy in init_airfoils], dtype=np.float32)
    min_area = df.loc[final_idx, "area_target"].to_numpy(dtype=np.float32) * area_initial
    conditions = np.column_stack(
        [
            df.loc[init_idx, "mach"].to_numpy(dtype=np.float32),
            df.loc[init_idx, "reynolds"].to_numpy(dtype=np.float32),
            df.loc[init_idx, "cl_target"].to_numpy(dtype=np.float32),
            min_area.astype(np.float32),
        ]
    ).astype(np.float32)
    alpha_initial = (
        df.loc[init_idx, ["alpha"]].to_numpy(dtype=np.float32)
        if "alpha" in df.columns
        else np.zeros((len(pair_rows), 1), dtype=np.float32)
    )
    alpha_target = (
        df.loc[final_idx, ["alpha"]].to_numpy(dtype=np.float32)
        if "alpha" in df.columns
        else np.zeros((len(pair_rows), 1), dtype=np.float32)
    )
    return {
        "model": "model_a_initial_to_final",
        "current_airfoils_np": init_airfoils.astype(np.float32),
        "target_airfoils_np": target_airfoils.astype(np.float32),
        "conditions_np": conditions,
        "alpha_current_np": alpha_initial,
        "alpha_target_np": alpha_target,
        "case_nums_np": pair_rows["case_num"].to_numpy(dtype=np.int64),
        "slice_curr_np": np.zeros(len(pair_rows), dtype=np.int64),
        "slice_target_np": np.ones(len(pair_rows), dtype=np.int64),
        "progress_np": np.zeros(len(pair_rows), dtype=np.float32),
    }


def _thickness_profile(points: np.ndarray, n_grid: int = 160) -> tuple[np.ndarray, np.ndarray]:
    xy = _normalize_chord(points)
    order = np.argsort(xy[0])
    x = xy[0, order]
    y = xy[1, order]
    bins = np.linspace(0.0, 1.0, n_grid + 1)
    centers = 0.5 * (bins[:-1] + bins[1:])
    upper = np.full(n_grid, np.nan, dtype=np.float64)
    lower = np.full(n_grid, np.nan, dtype=np.float64)
    for i in range(n_grid):
        mask = (x >= bins[i]) & (x <= bins[i + 1])
        if int(mask.sum()) >= 1:
            vals = y[mask]
            upper[i] = float(np.max(vals))
            lower[i] = float(np.min(vals))
    valid = np.isfinite(upper) & np.isfinite(lower)
    if int(valid.sum()) < 4:
        return centers, np.zeros_like(centers)
    upper = np.interp(centers, centers[valid], upper[valid])
    lower = np.interp(centers, centers[valid], lower[valid])
    return centers, upper - lower


def geometry_descriptors(points: np.ndarray, x_lo: float, x_hi: float, n_resample: int) -> dict:
    curv = smoothness_metrics(points, x_lo=x_lo, x_hi=x_hi, n_resample=n_resample)["d2y_dx2_l2_rms"]
    x, th = _thickness_profile(points)
    tip = th[x <= 0.10]
    tail = th[x >= 0.90]
    return {
        "curvature": float(curv),
        "tip_thickness": float(np.mean(tip)) if tip.size else float("nan"),
        "tail_thickness": float(np.mean(tail)) if tail.size else float("nan"),
        "max_thickness": float(np.max(th)),
        "mean_thickness": float(np.mean(th)),
    }


def delta_descriptors(current: np.ndarray, target: np.ndarray) -> dict:
    c = _normalize_chord(current)
    t = _normalize_chord(target)
    if c.shape != t.shape:
        raise ValueError(f"Expected matched airfoil shapes, got {c.shape} and {t.shape}")
    d = (t - c).astype(np.float64)
    flat = d.reshape(-1)
    magnitude = float(np.linalg.norm(flat) / np.sqrt(flat.size))
    norm = float(np.linalg.norm(flat))
    if norm <= 1e-12:
        direction_x = 0.0
        direction_y = 0.0
    else:
        direction_x = float(np.sum(d[0]) / norm)
        direction_y = float(np.sum(d[1]) / norm)
    return {
        "delta_magnitude": magnitude,
        "direction_x_component": direction_x,
        "direction_y_component": direction_y,
        "direction_angle_rad": float(np.arctan2(direction_y, direction_x)),
    }


def attach_descriptors(pairs: dict, x_lo: float, x_hi: float, n_resample: int) -> dict:
    cur = np.asarray(pairs["current_airfoils_np"], dtype=np.float32)
    tgt = np.asarray(pairs["target_airfoils_np"], dtype=np.float32)
    rows = []
    current_rows = []
    for i in range(len(tgt)):
        target_g = geometry_descriptors(tgt[i], x_lo=x_lo, x_hi=x_hi, n_resample=n_resample)
        current_g = geometry_descriptors(cur[i], x_lo=x_lo, x_hi=x_hi, n_resample=n_resample)
        delta_g = delta_descriptors(cur[i], tgt[i])
        rows.append({**target_g, **delta_g, "aoa": float(np.asarray(pairs["alpha_target_np"])[i, 0])})
        current_rows.append({**current_g, "aoa_current": float(np.asarray(pairs["alpha_current_np"])[i, 0])})
    pairs["target_desc"] = rows
    pairs["current_desc"] = current_rows
    return pairs


def build_model_b_pairs(df_split: pd.DataFrame, airfoils_split: np.ndarray, step: int) -> dict:
    pairs = build_trajectory_pairs(df_split, airfoils_split, step=step)
    return {
        "model": f"model_b_step{step}_current_to_next",
        "current_airfoils_np": pairs["current_airfoils_np"],
        "target_airfoils_np": pairs["next_airfoils_np"],
        "conditions_np": pairs["conditions_np"],
        "alpha_current_np": pairs["alpha_current_np"],
        "alpha_target_np": pairs["alpha_np"],
        "case_nums_np": pairs["case_nums_np"],
        "slice_curr_np": pairs["slice_curr_np"],
        "slice_target_np": pairs["slice_next_np"],
        "progress_np": pairs["progress_np"],
    }


def context_matrix(
    pairs: dict,
    target_scale_reference: np.ndarray | None = None,
    include_progress: bool = False,
) -> tuple[np.ndarray, list[str]]:
    current = pairs["current_desc"]
    cond = np.asarray(pairs["conditions_np"], dtype=np.float64)
    alpha_current = np.asarray(pairs["alpha_current_np"], dtype=np.float64).reshape(len(cond), 1)
    geom = np.asarray(
        [
            [
                r["curvature"],
                r["tip_thickness"],
                r["tail_thickness"],
                r["max_thickness"],
                r["mean_thickness"],
            ]
            for r in current
        ],
        dtype=np.float64,
    )
    parts = [cond, alpha_current]
    names = [
        "mach",
        "reynolds",
        "cl_target",
        "min_area",
        "aoa_current",
    ]
    if include_progress:
        progress = np.asarray(pairs["progress_np"], dtype=np.float64).reshape(len(cond), 1)
        parts.append(progress)
        names.append("progress")
    parts.append(geom)
    x = np.hstack(parts)
    names.extend([
        "current_curvature",
        "current_tip_thickness",
        "current_tail_thickness",
        "current_max_thickness",
        "current_mean_thickness",
    ])
    return x, names


def standardize_for_neighbors(x: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    mu = np.nanmean(x, axis=0, keepdims=True)
    sd = np.nanstd(x, axis=0, keepdims=True)
    sd = np.where(sd < 1e-12, 1.0, sd)
    return (x - mu) / sd, mu.reshape(-1), sd.reshape(-1)


def circular_stats(values: np.ndarray) -> tuple[float, float]:
    vals = np.asarray(values, dtype=np.float64)
    s = float(np.mean(np.sin(vals)))
    c = float(np.mean(np.cos(vals)))
    mean = float(np.arctan2(s, c))
    r = min(1.0, max(0.0, float(np.sqrt(s * s + c * c))))
    circ_std = float(np.sqrt(max(0.0, -2.0 * np.log(max(r, 1e-12)))))
    return mean, circ_std


def circular_absdiff(a: float, b: float) -> float:
    return float(abs(np.arctan2(np.sin(a - b), np.cos(a - b))))


def local_stats(
    pairs: dict,
    k: int,
    max_anchors: int | None = None,
    include_progress: bool = False,
) -> tuple[list[dict], list[dict]]:
    x, names = context_matrix(pairs, include_progress=include_progress)
    z, mu, sd = standardize_for_neighbors(x)
    n = len(z)
    if max_anchors is not None and n > max_anchors:
        anchors = np.linspace(0, n - 1, max_anchors, dtype=np.int64)
    else:
        anchors = np.arange(n, dtype=np.int64)
    desc_keys = [
        "curvature",
        "delta_magnitude",
        "direction_angle_rad",
        "tip_thickness",
        "tail_thickness",
        "max_thickness",
        "mean_thickness",
        "aoa",
    ]
    stat_rows: list[dict] = []
    neighbor_rows: list[dict] = []
    all_target = {key: np.asarray([r[key] for r in pairs["target_desc"]], dtype=np.float64) for key in desc_keys}
    for anchor in anchors:
        dist = np.linalg.norm(z - z[int(anchor)], axis=1)
        order = np.argsort(dist, kind="mergesort")[: min(k, n)]
        base = {
            "model": pairs["model"],
            "anchor_index": int(anchor),
            "case_num": int(pairs["case_nums_np"][anchor]),
            "slice_curr": int(pairs["slice_curr_np"][anchor]),
            "slice_target": int(pairs["slice_target_np"][anchor]),
            "progress": float(pairs["progress_np"][anchor]),
            "k": int(len(order)),
            "neighbor_distance_mean_std_units": float(np.mean(dist[order])),
            "neighbor_distance_max_std_units": float(np.max(dist[order])),
        }
        for j, name in enumerate(names):
            base[f"anchor_{name}"] = float(x[int(anchor), j])
            base[f"neighbor_absdiff_mean_{name}"] = float(np.mean(np.abs(x[order, j] - x[int(anchor), j])))
            base[f"neighbor_absdiff_max_{name}"] = float(np.max(np.abs(x[order, j] - x[int(anchor), j])))
        for key in desc_keys:
            vals = all_target[key][order]
            if key == "direction_angle_rad":
                mean, std = circular_stats(vals)
            else:
                mean = float(np.nanmean(vals))
                std = float(np.nanstd(vals))
            base[f"target_{key}_mean"] = mean
            base[f"target_{key}_std"] = std
            base[f"target_{key}_range"] = float(np.nanmax(vals) - np.nanmin(vals))
        stat_rows.append(base)
        for rank, idx in enumerate(order):
            row = {
                "model": pairs["model"],
                "anchor_index": int(anchor),
                "neighbor_rank": int(rank),
                "neighbor_index": int(idx),
                "distance_std_units": float(dist[idx]),
                "case_num": int(pairs["case_nums_np"][idx]),
                "slice_curr": int(pairs["slice_curr_np"][idx]),
                "slice_target": int(pairs["slice_target_np"][idx]),
                "progress": float(pairs["progress_np"][idx]),
            }
            for key in desc_keys:
                anchor_val = float(all_target[key][anchor])
                neighbor_val = float(all_target[key][idx])
                row[f"anchor_target_{key}"] = anchor_val
                row[f"target_{key}"] = neighbor_val
                if key == "direction_angle_rad":
                    row[f"target_{key}_absdiff"] = circular_absdiff(neighbor_val, anchor_val)
                else:
                    row[f"target_{key}_absdiff"] = float(abs(neighbor_val - anchor_val))
            neighbor_rows.append(row)
    scale_rows = [
        {"feature": name, "mean": float(mu[i]), "std": float(sd[i])}
        for i, name in enumerate(names)
    ]
    pairs["context_scale_rows"] = scale_rows
    return stat_rows, neighbor_rows


def write_csv(rows: list[dict], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        return
    keys = list(rows[0].keys())
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)


def plot_std_comparison(rows: list[dict], out: Path) -> None:
    metrics = [
        ("target_curvature_std", "curvature"),
        ("target_delta_magnitude_std", "delta magnitude"),
        ("target_direction_angle_rad_std", "delta direction"),
        ("target_tip_thickness_std", "tip thickness"),
        ("target_tail_thickness_std", "tail thickness"),
        ("target_max_thickness_std", "max thickness"),
        ("target_aoa_std", "AoA"),
    ]
    models = sorted({r["model"] for r in rows})
    fig, axes = plt.subplots(2, 4, figsize=(17, 8), constrained_layout=True)
    axes = axes.ravel()
    colors = {"model_a_initial_to_final": "#1f77b4"}
    for ax, (key, title) in zip(axes, metrics):
        data = []
        labels = []
        for model in models:
            vals = np.asarray([r[key] for r in rows if r["model"] == model], dtype=np.float64)
            data.append(vals[np.isfinite(vals)])
            labels.append("Model A" if model.startswith("model_a") else "Model B step5")
        ax.boxplot(data, labels=labels, showfliers=False, patch_artist=True)
        for i, vals in enumerate(data, start=1):
            if vals.size:
                jitter = np.linspace(-0.14, 0.14, min(vals.size, 180))
                shown = vals[np.linspace(0, vals.size - 1, min(vals.size, 180), dtype=int)]
                ax.scatter(np.full_like(shown, i, dtype=float) + jitter, shown, s=6, alpha=0.22, color=colors.get(models[i - 1], "#9467bd"))
        ax.set_title(title)
        ax.set_ylabel("local target std among 25 neighbors")
        ax.grid(axis="y", alpha=0.25)
    axes[-1].axis("off")
    fig.suptitle("Local target ambiguity: 25 nearest similar input states in test data", fontsize=14)
    fig.savefig(out, dpi=180)
    plt.close(fig)


def plot_mean_std_scatter(rows: list[dict], out: Path) -> None:
    metrics = [
        ("target_curvature_mean", "target_curvature_std", "curvature"),
        ("target_delta_magnitude_mean", "target_delta_magnitude_std", "delta magnitude"),
        ("target_direction_angle_rad_mean", "target_direction_angle_rad_std", "delta direction"),
        ("target_tip_thickness_mean", "target_tip_thickness_std", "tip thickness"),
        ("target_tail_thickness_mean", "target_tail_thickness_std", "tail thickness"),
        ("target_aoa_mean", "target_aoa_std", "AoA"),
    ]
    fig, axes = plt.subplots(2, 3, figsize=(15, 8), constrained_layout=True)
    axes = axes.ravel()
    for ax, (mean_key, std_key, title) in zip(axes, metrics):
        for model, color, label in [
            ("model_a_initial_to_final", "#1f77b4", "Model A"),
            ("model_b_step5_current_to_next", "#9467bd", "Model B step5"),
        ]:
            xs = np.asarray([r[mean_key] for r in rows if r["model"] == model], dtype=np.float64)
            ys = np.asarray([r[std_key] for r in rows if r["model"] == model], dtype=np.float64)
            ax.scatter(xs, ys, s=12, alpha=0.42, color=color, label=label)
        ax.set_title(title)
        ax.set_xlabel("local target mean")
        ax.set_ylabel("local target std")
        ax.grid(alpha=0.25)
    axes[0].legend(loc="best")
    fig.suptitle("Mean vs spread of targets among 25 similar input states", fontsize=14)
    fig.savefig(out, dpi=180)
    plt.close(fig)


def plot_requested_comparison(rows: list[dict], out: Path) -> None:
    metrics = [
        ("target_curvature_std", "curvature", True),
        ("target_delta_magnitude_std", "delta magnitude |target-current|", False),
        ("target_direction_angle_rad_std", "delta direction", False),
        ("target_tip_thickness_std", "tip thickness", True),
        ("target_tail_thickness_std", "tail thickness", True),
        ("target_max_thickness_std", "max thickness", True),
        ("target_aoa_std", "AoA", True),
    ]
    fig, axes = plt.subplots(2, 4, figsize=(17, 8), constrained_layout=True)
    axes = axes.ravel()
    for ax, (key, title, include_model_a) in zip(axes, metrics):
        specs = [("model_b_step5_current_to_next", "#9467bd", "Model B step5")]
        if include_model_a:
            specs.insert(0, ("model_a_initial_to_final", "#1f77b4", "Model A"))
        data = []
        labels = []
        colors = []
        for model, color, label in specs:
            vals = np.asarray([r[key] for r in rows if r["model"] == model], dtype=np.float64)
            vals = vals[np.isfinite(vals)]
            data.append(vals)
            labels.append(label)
            colors.append(color)
        bp = ax.boxplot(data, labels=labels, showfliers=False, patch_artist=True)
        for patch, color in zip(bp["boxes"], colors):
            patch.set_facecolor(color)
            patch.set_alpha(0.25)
        for i, (vals, color) in enumerate(zip(data, colors), start=1):
            if vals.size:
                shown = vals[np.linspace(0, vals.size - 1, min(vals.size, 180), dtype=int)]
                jitter = np.linspace(-0.14, 0.14, len(shown))
                ax.scatter(np.full_like(shown, i, dtype=float) + jitter, shown, s=6, alpha=0.22, color=color)
        ax.set_title(title)
        ax.set_ylabel("local target std among 25 neighbors")
        ax.grid(axis="y", alpha=0.25)
        if not include_model_a:
            ax.text(
                0.02,
                0.96,
                "A omitted: global final-initial delta\nis not the same local task",
                transform=ax.transAxes,
                va="top",
                fontsize=8,
                color="0.35",
            )
    axes[-1].axis("off")
    fig.suptitle("Requested comparison: delta only for Model B, geometry/AoA for A vs B", fontsize=14)
    fig.savefig(out, dpi=180)
    plt.close(fig)


def plot_requested_with_ambiguity(rows: list[dict], neighbor_rows: list[dict], out: Path) -> None:
    model_a_color = "#f28e2b"
    model_b_color = "#9467bd"
    model_a_size = 8.25
    model_b_size = 7.0
    std_metrics = [
        ("target_curvature_std", "curvature", True),
        ("target_delta_magnitude_std", "delta magnitude |target-current|", False),
        ("target_direction_angle_rad_std", "delta direction", False),
        ("target_tip_thickness_std", "tip thickness", True),
        ("target_max_thickness_std", "max thickness", True),
    ]
    amb_metrics = [
        ("target_curvature_absdiff", "curvature target distance", True),
        ("target_delta_magnitude_absdiff", "delta magnitude target distance", False),
        ("target_direction_angle_rad_absdiff", "delta direction target distance", False),
        ("target_tip_thickness_absdiff", "tip thickness target distance", True),
        ("target_max_thickness_absdiff", "max thickness target distance", True),
    ]
    fig, axes = plt.subplots(2, 5, figsize=(21, 8), constrained_layout=True)

    for ax, (key, title, include_model_a) in zip(axes[0], std_metrics):
        specs = [("model_b_step5_current_to_next", model_b_color, "Model B step5")]
        if include_model_a:
            specs.insert(0, ("model_a_initial_to_final", model_a_color, "Model A"))
        data = []
        labels = []
        colors = []
        for model, color, label in specs:
            vals = np.asarray([r[key] for r in rows if r["model"] == model], dtype=np.float64)
            data.append(vals[np.isfinite(vals)])
            labels.append(label)
            colors.append(color)
        bp = ax.boxplot(data, labels=labels, showfliers=False, patch_artist=True)
        for patch, color in zip(bp["boxes"], colors):
            patch.set_facecolor(color)
            patch.set_alpha(0.25)
        for i, (vals, color) in enumerate(zip(data, colors), start=1):
            if vals.size:
                shown = vals[np.linspace(0, vals.size - 1, min(vals.size, 180), dtype=int)]
                jitter = np.linspace(-0.14, 0.14, len(shown))
                if labels[i - 1] == "Model A":
                    ax.scatter(
                        np.full_like(shown, i, dtype=float) + jitter,
                        shown,
                        s=model_a_size,
                        alpha=0.74,
                        color=color,
                        edgecolors="black",
                        linewidths=0.35,
                        zorder=3,
                    )
                else:
                    ax.scatter(np.full_like(shown, i, dtype=float) + jitter, shown, s=model_b_size, alpha=0.22, color=color)
        if key == "target_curvature_std":
            ax.axvspan(1.55, 2.45, color="red", alpha=0.10, zorder=0)
        ax.set_title(title)
        ax.set_ylabel("local target std")
        ax.grid(axis="y", alpha=0.25)
        if not include_model_a:
            ax.text(
                0.02,
                0.96,
                "A omitted: global delta\nis not the same local task",
                transform=ax.transAxes,
                va="top",
                fontsize=8,
                color="0.35",
            )

    for ax, (key, title, include_model_a) in zip(axes[1], amb_metrics):
        specs = [("model_b_step5_current_to_next", model_b_color, "Model B step5")]
        if include_model_a:
            specs.insert(0, ("model_a_initial_to_final", model_a_color, "Model A"))
        for model, color, label in specs:
            sub = [
                r
                for r in neighbor_rows
                if r["model"] == model
                and int(r["neighbor_rank"]) > 0
                and float(r["distance_std_units"]) <= 1.0
            ]
            x = np.asarray([r["distance_std_units"] for r in sub], dtype=np.float64)
            y = np.asarray([r[key] for r in sub], dtype=np.float64)
            if x.size > 1200:
                idx = np.linspace(0, x.size - 1, 1200, dtype=int)
                x = x[idx]
                y = y[idx]
            if label == "Model A":
                ax.scatter(
                    x,
                    y,
                    s=model_a_size,
                    alpha=0.74,
                    color=color,
                    edgecolors="black",
                    linewidths=0.35,
                    label=label,
                    zorder=3,
                )
            else:
                ax.scatter(x, y, s=model_b_size, alpha=0.22, color=color, label=label)
        if key == "target_curvature_absdiff":
            ax.axvspan(0.0, 0.40, color="red", alpha=0.10, zorder=0)
        elif key == "target_direction_angle_rad_absdiff":
            ax.axvspan(0.0, 0.20, color="red", alpha=0.10, zorder=0)
        if key == "target_curvature_absdiff":
            ax.axvspan(0.58, 1.0, ymin=0.0, ymax=0.14, color="green", alpha=0.12, zorder=0)
        ax.set_title(f"{title}\nclose neighbors only")
        ax.set_xlabel("input distance [std units]")
        ax.set_ylabel("|target(anchor)-target(neighbor)|")
        ax.grid(alpha=0.25)
        if not include_model_a:
            ax.text(
                0.02,
                0.96,
                "B local task only",
                transform=ax.transAxes,
                va="top",
                fontsize=8,
                color="0.35",
            )
    axes[1, 0].legend(loc="best")
    fig.suptitle("Local ambiguity: similar inputs can map to different targets", fontsize=15)
    fig.savefig(out, dpi=180)
    plt.close(fig)


def _target_global_scales(neighbor_rows: list[dict], metrics: list[str]) -> dict[tuple[str, str], float]:
    scales: dict[tuple[str, str], float] = {}
    models = sorted({r["model"] for r in neighbor_rows})
    for model in models:
        sub = [r for r in neighbor_rows if r["model"] == model]
        for metric in metrics:
            vals = np.asarray([r[f"target_{metric}"] for r in sub], dtype=np.float64)
            vals = vals[np.isfinite(vals)]
            scale = float(np.nanstd(vals)) if vals.size else 1.0
            scales[(model, metric)] = scale if scale > 1e-12 else 1.0
    return scales


def plot_diagonal_ambiguity(neighbor_rows: list[dict], out: Path) -> None:
    metrics = [
        ("curvature", "curvature", True),
        ("delta_magnitude", "delta magnitude", False),
        ("direction_angle_rad", "delta direction", False),
        ("tip_thickness", "tip thickness", True),
    ]
    scales = _target_global_scales(neighbor_rows, [m[0] for m in metrics])
    fig, axes = plt.subplots(1, 4, figsize=(18, 4.5), constrained_layout=True)
    for ax, (metric, title, include_model_a) in zip(axes, metrics):
        specs = [("model_b_step5_current_to_next", "#9467bd", "Model B step5")]
        if include_model_a:
            specs.insert(0, ("model_a_initial_to_final", "#1f77b4", "Model A"))
        max_seen = 1.0
        for model, color, label in specs:
            sub = [
                r
                for r in neighbor_rows
                if r["model"] == model
                and int(r["neighbor_rank"]) > 0
                and float(r["distance_std_units"]) <= 3.0
            ]
            x = np.asarray([r["distance_std_units"] for r in sub], dtype=np.float64)
            y_raw = np.asarray([r[f"target_{metric}_absdiff"] for r in sub], dtype=np.float64)
            y = y_raw / scales[(model, metric)]
            finite = np.isfinite(x) & np.isfinite(y)
            x = x[finite]
            y = y[finite]
            if x.size > 1800:
                idx = np.linspace(0, x.size - 1, 1800, dtype=int)
                x = x[idx]
                y = y[idx]
            if x.size:
                max_seen = max(max_seen, float(np.nanmax(x)), float(np.nanmax(y)))
            ax.scatter(x, y, s=8, alpha=0.24, color=color, label=label)
        lim = min(max_seen * 1.05, 5.0)
        ax.plot([0.0, lim], [0.0, lim], color="black", linestyle="--", linewidth=1.0, alpha=0.55, label="y=x")
        ax.set_xlim(0.0, lim)
        ax.set_ylim(0.0, lim)
        ax.set_title(title)
        ax.set_xlabel("input distance [std units]")
        ax.set_ylabel("target distance [target std units]")
        ax.grid(alpha=0.25)
        if not include_model_a:
            ax.text(
                0.02,
                0.96,
                "B local task only",
                transform=ax.transAxes,
                va="top",
                fontsize=8,
                color="0.35",
            )
    axes[0].legend(loc="best")
    fig.suptitle("Neighbor ambiguity with diagonal reference: target distance should stay near/below input distance", fontsize=14)
    fig.savefig(out, dpi=180)
    plt.close(fig)


def summarize(rows: list[dict], out: Path) -> dict:
    metrics = [
        "target_curvature_std",
        "target_delta_magnitude_std",
        "target_direction_angle_rad_std",
        "target_tip_thickness_std",
        "target_tail_thickness_std",
        "target_max_thickness_std",
        "target_aoa_std",
        "neighbor_distance_mean_std_units",
        "neighbor_distance_max_std_units",
    ]
    summary = {}
    for model in sorted({r["model"] for r in rows}):
        sub = [r for r in rows if r["model"] == model]
        summary[model] = {"n_anchors": len(sub)}
        for key in metrics:
            vals = np.asarray([r[key] for r in sub], dtype=np.float64)
            vals = vals[np.isfinite(vals)]
            summary[model][f"{key}_median"] = float(np.median(vals)) if vals.size else None
            summary[model][f"{key}_p90"] = float(np.percentile(vals, 90)) if vals.size else None
            summary[model][f"{key}_mean"] = float(np.mean(vals)) if vals.size else None
    out.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, default=Path("/Users/pierrickdeboer/Desktop/Bachelor Thesis/OptimizingDiffusionSciTech2024-main/data/biased_data"))
    parser.add_argument("--split", choices=["train", "val", "test"], default="test")
    parser.add_argument("--step", type=int, default=5)
    parser.add_argument("--k", type=int, default=25)
    parser.add_argument("--max-anchors", type=int, default=500)
    parser.add_argument("--x-lo", type=float, default=0.35)
    parser.add_argument("--x-hi", type=float, default=0.75)
    parser.add_argument("--n-resample", type=int, default=80)
    parser.add_argument(
        "--include-progress-in-context",
        action="store_true",
        help="Include trajectory progress as an additional standardized nearest-neighbor context feature.",
    )
    parser.add_argument("--out", type=Path, default=THIS_DIR / "outputs" / "local_target_geometry_variance")
    args = parser.parse_args()

    (df_train, af_train), (df_val, af_val), (df_test, af_test) = load_raw_splits(args.data_dir)
    split_map = {
        "train": (df_train, af_train),
        "val": (df_val, af_val),
        "test": (df_test, af_test),
    }
    df, airfoils = split_map[args.split]
    model_a = attach_descriptors(build_model_a_pairs(df, airfoils), args.x_lo, args.x_hi, args.n_resample)
    model_b = attach_descriptors(build_model_b_pairs(df, airfoils, step=args.step), args.x_lo, args.x_hi, args.n_resample)

    rows_a, neighbors_a = local_stats(
        model_a,
        k=args.k,
        max_anchors=args.max_anchors,
        include_progress=args.include_progress_in_context,
    )
    rows_b, neighbors_b = local_stats(
        model_b,
        k=args.k,
        max_anchors=args.max_anchors,
        include_progress=args.include_progress_in_context,
    )
    rows = rows_a + rows_b
    neighbors = neighbors_a + neighbors_b

    args.out.mkdir(parents=True, exist_ok=True)
    write_csv(rows, args.out / f"{args.split}_local_25_neighbor_target_stats.csv")
    write_csv(neighbors, args.out / f"{args.split}_local_25_neighbor_members.csv")
    write_csv(model_a["context_scale_rows"], args.out / f"{args.split}_model_a_context_feature_scale.csv")
    write_csv(model_b["context_scale_rows"], args.out / f"{args.split}_model_b_context_feature_scale.csv")
    plot_std_comparison(rows, args.out / f"{args.split}_local_target_std_model_a_vs_b.png")
    plot_mean_std_scatter(rows, args.out / f"{args.split}_local_target_mean_vs_std_model_a_vs_b.png")
    plot_requested_comparison(rows, args.out / f"{args.split}_requested_local_target_std.png")
    plot_requested_with_ambiguity(rows, neighbors, args.out / f"{args.split}_requested_local_target_std_with_ambiguity.png")
    plot_diagonal_ambiguity(neighbors, args.out / f"{args.split}_neighbor_ambiguity_diagonal.png")
    summary = summarize(rows, args.out / f"{args.split}_local_target_geometry_variance_summary.json")
    print(json.dumps(summary, indent=2))
    print(f"[done] wrote {args.out}")


if __name__ == "__main__":
    main()
