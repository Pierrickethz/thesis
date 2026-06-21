"""Analyze true Step5 training-delta magnitudes over trajectory progress.

This is a data-only diagnostic: it does not run the diffusion sampler. It loads
the same AE and train split used by the Step5 gradient model, encodes the
current/next airfoils, and measures the true latent delta z_{i+5} - z_i.

Cluster example:
    cd /cluster/home/pdeboer/thesis/my_code/intermediate_model/gradient_diffusion_model_step5
    python -u analyze_train_delta_magnitudes.py --device auto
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
import torch


THIS_DIR = Path(__file__).resolve().parent
INTERMEDIATE_DIR = THIS_DIR.parent
DATA_INVESTIGATION_DIR = INTERMEDIATE_DIR / "data_investigation"
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))
if str(DATA_INVESTIGATION_DIR) not in sys.path:
    sys.path.insert(0, str(DATA_INVESTIGATION_DIR))

from gradient_diffusion_model.dataset import load_raw_splits
from gradient_diffusion_model.train import prepare_split
from gradient_diffusion_model.utils import pick_device
from upper_surface_smoothness import load_gradient_checkpoint


RUN_NAME = "gradient_ddpm_cp128_x0_progress_logmag_bwd2grad_wavy_dir150_early075_n748"


def default_checkpoint() -> Path:
    for root in (INTERMEDIATE_DIR / "dataefficiency" / "outputs_new", INTERMEDIATE_DIR / "dataefficiency" / "outputs"):
        p = root / RUN_NAME / "best.pt"
        if p.exists():
            return p
    return INTERMEDIATE_DIR / "dataefficiency" / "outputs" / RUN_NAME / "best.pt"


def default_data_dir() -> Path:
    cluster = Path("/cluster/home/pdeboer/thesis/external/OptimizingDiffusionSciTech2024-main/data/biased_data")
    if cluster.exists():
        return cluster
    local = Path("/Users/pierrickdeboer/Desktop/Bachelor Thesis/OptimizingDiffusionSciTech2024-main/data/biased_data")
    if local.exists():
        return local
    return cluster


def default_ae_checkpoint() -> Path:
    return INTERMEDIATE_DIR / "wavy_ae" / "outputs" / "wavy_ae_cp128" / "wavy_ae_best.pt"


def _write_csv(rows: list[dict], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def _stats(x: np.ndarray) -> dict:
    arr = np.asarray(x, dtype=np.float64)
    return {
        "n": int(arr.size),
        "min": float(np.min(arr)),
        "p01": float(np.percentile(arr, 1)),
        "p05": float(np.percentile(arr, 5)),
        "p10": float(np.percentile(arr, 10)),
        "p25": float(np.percentile(arr, 25)),
        "median": float(np.median(arr)),
        "mean": float(np.mean(arr)),
        "p75": float(np.percentile(arr, 75)),
        "p90": float(np.percentile(arr, 90)),
        "p95": float(np.percentile(arr, 95)),
        "p99": float(np.percentile(arr, 99)),
        "max": float(np.max(arr)),
        "std": float(np.std(arr)),
    }


def _density_curve(values: np.ndarray, grid: np.ndarray) -> np.ndarray:
    """Small Gaussian KDE fallback without scipy."""
    x = np.asarray(values, dtype=np.float64)
    if x.size < 2:
        return np.zeros_like(grid, dtype=np.float64)
    std = float(np.std(x))
    iqr = float(np.percentile(x, 75) - np.percentile(x, 25))
    sigma = min(std, iqr / 1.349) if iqr > 0 else std
    bw = 0.9 * sigma * (x.size ** (-1.0 / 5.0)) if sigma > 0 else max(float(np.mean(x)), 1e-8) * 0.05
    bw = max(float(bw), 1e-10)
    out = np.zeros_like(grid, dtype=np.float64)
    chunk = 2048
    norm = 1.0 / (np.sqrt(2.0 * np.pi) * bw * x.size)
    for start in range(0, x.size, chunk):
        diff = (grid[:, None] - x[start : start + chunk][None, :]) / bw
        out += np.exp(-0.5 * diff * diff).sum(axis=1)
    return out * norm


def _progress_bin_rows(progress: np.ndarray, delta_l2: np.ndarray, bins: int) -> list[dict]:
    edges = np.linspace(0.0, 1.0, int(bins) + 1, dtype=np.float64)
    bin_idx = np.clip(np.searchsorted(edges, progress, side="right") - 1, 0, int(bins) - 1)
    total_delta = float(np.sum(delta_l2))
    rows = []
    for b in range(int(bins)):
        vals = delta_l2[bin_idx == b]
        lo = float(edges[b])
        hi = float(edges[b + 1])
        if vals.size:
            rows.append(
                {
                    "bin": int(b),
                    "progress_lo": lo,
                    "progress_hi": hi,
                    "progress_mid": float(0.5 * (lo + hi)),
                    "progress_mid_percent": float(100.0 * 0.5 * (lo + hi)),
                    "n_pairs": int(vals.size),
                    "delta_l2_mean": float(np.mean(vals)),
                    "delta_l2_median": float(np.median(vals)),
                    "delta_l2_min": float(np.min(vals)),
                    "delta_l2_max": float(np.max(vals)),
                    "delta_l2_p10": float(np.percentile(vals, 10)),
                    "delta_l2_p90": float(np.percentile(vals, 90)),
                    "total_delta_l2": float(np.sum(vals)),
                    "share_of_total_delta_l2": float(np.sum(vals) / max(total_delta, 1e-12)),
                }
            )
        else:
            rows.append(
                {
                    "bin": int(b),
                    "progress_lo": lo,
                    "progress_hi": hi,
                    "progress_mid": float(0.5 * (lo + hi)),
                    "progress_mid_percent": float(100.0 * 0.5 * (lo + hi)),
                    "n_pairs": 0,
                    "delta_l2_mean": float("nan"),
                    "delta_l2_median": float("nan"),
                    "delta_l2_min": float("nan"),
                    "delta_l2_max": float("nan"),
                    "delta_l2_p10": float("nan"),
                    "delta_l2_p90": float("nan"),
                    "total_delta_l2": 0.0,
                    "share_of_total_delta_l2": 0.0,
                }
            )
    return rows


def _magnitude_bin_rows(delta_l2: np.ndarray) -> list[dict]:
    values = np.asarray(delta_l2, dtype=np.float64)
    bins = [
        (0.0, 1e-6, "0 to 1e-6"),
        (1e-6, 1e-4, "1e-6 to 1e-4"),
        (1e-4, 1e-3, "1e-4 to 1e-3"),
        (1e-3, 1e-2, "1e-3 to 1e-2"),
        (1e-2, 5e-2, "1e-2 to 5e-2"),
        (5e-2, 1e-1, "5e-2 to 1e-1"),
        (1e-1, 2.5e-1, "1e-1 to 2.5e-1"),
        (2.5e-1, 5e-1, "2.5e-1 to 5e-1"),
        (5e-1, 7.5e-1, "5e-1 to 7.5e-1"),
        (7.5e-1, 1.0, "7.5e-1 to 1.0"),
        (1.0, float("inf"), ">= 1.0"),
    ]
    total = int(values.size)
    rows = []
    for lo, hi, label in bins:
        if np.isinf(hi):
            mask = values >= lo
        else:
            mask = (values >= lo) & (values < hi)
        vals = values[mask]
        rows.append(
            {
                "range": label,
                "delta_l2_lo": float(lo),
                "delta_l2_hi": float(hi),
                "n_pairs": int(vals.size),
                "fraction": float(vals.size / max(total, 1)),
                "percent": float(100.0 * vals.size / max(total, 1)),
                "median_in_bin": float(np.median(vals)) if vals.size else float("nan"),
            }
        )
    return rows


def _boxplot_region_rows(delta_l2: np.ndarray) -> list[dict]:
    values = np.asarray(delta_l2, dtype=np.float64)
    q1 = float(np.percentile(values, 25))
    median = float(np.percentile(values, 50))
    q3 = float(np.percentile(values, 75))
    iqr = q3 - q1
    lower_fence = q1 - 1.5 * iqr
    upper_fence = q3 + 1.5 * iqr
    lower_whisker = float(np.min(values[values >= lower_fence]))
    upper_whisker = float(np.max(values[values <= upper_fence]))
    total = int(values.size)
    regions = [
        (
            "lower_whisker_to_q1",
            "smallest non-outlier deltas up to Q1; lowest 25% of magnitudes",
            lower_whisker,
            q1,
            (values >= lower_whisker) & (values <= q1),
        ),
        (
            "q1_to_median",
            "lower half of the box; 25% of deltas below the median",
            q1,
            median,
            (values > q1) & (values <= median),
        ),
        (
            "median_to_q3",
            "upper half of the box; 25% of deltas above the median",
            median,
            q3,
            (values > median) & (values <= q3),
        ),
        (
            "q3_to_upper_whisker",
            "large but still non-outlier deltas",
            q3,
            upper_whisker,
            (values > q3) & (values <= upper_whisker),
        ),
        (
            "upper_outliers",
            "very large deltas above Q3 + 1.5*IQR",
            upper_whisker,
            float(np.max(values)),
            values > upper_whisker,
        ),
    ]
    rows = []
    for name, meaning, lo, hi, mask in regions:
        n = int(np.sum(mask))
        rows.append(
            {
                "region": name,
                "meaning": meaning,
                "delta_l2_lo": float(lo),
                "delta_l2_hi": float(hi),
                "n_pairs": n,
                "fraction": float(n / max(total, 1)),
                "percent": float(100.0 * n / max(total, 1)),
            }
        )
    return rows


def plot_progress_bars(rows: list[dict], out_png: Path) -> None:
    mids = np.asarray([r["progress_mid_percent"] for r in rows], dtype=np.float64)
    widths = np.asarray([(r["progress_hi"] - r["progress_lo"]) * 100.0 for r in rows], dtype=np.float64) * 0.82
    means = np.asarray([r["delta_l2_mean"] for r in rows], dtype=np.float64)
    medians = np.asarray([r["delta_l2_median"] for r in rows], dtype=np.float64)
    shares = 100.0 * np.asarray([r["share_of_total_delta_l2"] for r in rows], dtype=np.float64)

    fig, (ax0, ax1) = plt.subplots(2, 1, figsize=(12.5, 8.0), sharex=True, gridspec_kw={"height_ratios": [1.7, 1.0]})
    ax0.axvspan(0, 25, color="#f58518", alpha=0.12, label="first 25% trajectory")
    ax0.bar(mids, means, width=widths, color="#6f3fb3", alpha=0.72, label="mean latent delta L2")
    ax0.plot(mids, medians, color="#ff7f0e", marker="o", linewidth=2.0, label="median latent delta L2")
    ax0.set_ylabel("true latent delta magnitude ||z_next - z_current||_2")
    ax0.set_title("Training Step5 true-delta magnitude over normalized trajectory progress")
    ax0.grid(alpha=0.22)
    ax0.legend(loc="best")

    ax1.axvspan(0, 25, color="#f58518", alpha=0.12)
    ax1.bar(mids, shares, width=widths, color="#6f3fb3", alpha=0.76)
    ax1.set_xlabel("trajectory progress (%)")
    ax1.set_ylabel("share of total delta magnitude (%)")
    ax1.set_xlim(0, 100)
    ax1.grid(alpha=0.22)

    fig.tight_layout()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=180)
    plt.close(fig)


def plot_single_delta_violin(delta_l2: np.ndarray, out_png: Path) -> None:
    values = np.asarray(delta_l2, dtype=np.float64)
    s = _stats(values)
    q1 = s["p25"]
    median = s["median"]
    q3 = s["p75"]
    box_regions = _boxplot_region_rows(values)
    upper_whisker = box_regions[3]["delta_l2_hi"]
    max_value = float(np.max(values))

    fig, ax = plt.subplots(figsize=(6.8, 8.2))
    region_colors = {
        "lower_whisker_to_q1": "#f58518",
        "q1_to_median": "#ffbe7d",
        "median_to_q3": "#c9a0ff",
        "q3_to_upper_whisker": "#6f3fb3",
        "upper_outliers": "#d62728",
    }
    region_labels = {
        "lower_whisker_to_q1": "lower 25%",
        "q1_to_median": "Q1-median",
        "median_to_q3": "median-Q3",
        "q3_to_upper_whisker": "upper non-outlier",
        "upper_outliers": "outliers",
    }
    for region in box_regions:
        lo = float(region["delta_l2_lo"])
        hi = float(region["delta_l2_hi"])
        if region["region"] == "upper_outliers":
            hi = max_value
        ax.axhspan(
            lo,
            hi,
            color=region_colors[region["region"]],
            alpha=0.08,
            label=region_labels[region["region"]],
            zorder=0,
        )

    parts = ax.violinplot(
        [values],
        positions=[0.0],
        widths=0.92,
        showmeans=False,
        showmedians=False,
        showextrema=False,
    )
    for body in parts["bodies"]:
        body.set_facecolor("#6f3fb3")
        body.set_edgecolor("#3d2370")
        body.set_alpha(0.62)
        body.set_linewidth(1.0)

    bp = ax.boxplot(
        [values],
        positions=[0.0],
        widths=0.16,
        patch_artist=True,
        showfliers=False,
        manage_ticks=False,
        medianprops={"color": "#ff7f0e", "linewidth": 2.2},
        boxprops={"facecolor": "white", "edgecolor": "#333333", "linewidth": 1.0, "alpha": 0.78},
        whiskerprops={"color": "#333333", "linewidth": 1.0},
        capprops={"color": "#333333", "linewidth": 1.0},
    )
    for patch in bp["boxes"]:
        patch.set_alpha(0.78)

    ax.scatter([0.0], [s["median"]], color="#ff7f0e", s=55, zorder=3, label=f"median={s['median']:.3f}")
    ax.scatter([0.0], [s["mean"]], color="#6f3fb3", edgecolor="#222222", s=55, zorder=3, label=f"mean={s['mean']:.3f}")
    ax.axhline(s["p25"], color="#ff7f0e", linewidth=1.1, linestyle=":", alpha=0.9, label=f"p25={s['p25']:.3f}")
    ax.axhline(s["p75"], color="#ff7f0e", linewidth=1.1, linestyle="--", alpha=0.9, label=f"p75={s['p75']:.3f}")

    ax.set_xlabel("all training deltas centered at x=0")
    ax.set_ylabel("true latent delta magnitude ||z_next - z_current||_2")
    ax.set_title("Density of Step5 training-delta magnitudes")
    ax.set_xlim(-0.75, 0.75)
    ax.set_xticks([0.0])
    ax.set_xticklabels(["train"])
    ax.grid(alpha=0.22)
    ax.legend(loc="best")
    fig.tight_layout()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=180)
    plt.close(fig)


def plot_density(delta_l2: np.ndarray, out_png: Path, bins: int) -> None:
    values = np.asarray(delta_l2, dtype=np.float64)
    s = _stats(values)
    upper = float(np.percentile(values, 99.5))
    if upper <= 0:
        upper = float(np.max(values))
    grid = np.linspace(0.0, max(upper, float(np.max(values)) * 0.15, 1e-8), 500, dtype=np.float64)
    kde = _density_curve(values, grid)

    fig, ax = plt.subplots(figsize=(11.5, 6.4))
    ax.hist(values, bins=int(bins), density=True, color="#4c78a8", alpha=0.58, label="all train deltas")
    ax.plot(grid, kde, color="#f58518", linewidth=2.2, label="smooth density")
    for key, color in (("min", "#777777"), ("median", "#d62728"), ("max", "#222222")):
        ax.axvline(s[key], color=color, linewidth=1.8, linestyle="--", label=f"{key}={s[key]:.3e}")
    ax.set_xlabel("true latent delta magnitude ||z_next - z_current||_2")
    ax.set_ylabel("density")
    ax.set_title("Density of all Step5 training-delta magnitudes")
    ax.grid(alpha=0.22)
    ax.legend(loc="best")
    fig.tight_layout()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=180)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, default=default_checkpoint())
    parser.add_argument("--data-dir", type=Path, default=default_data_dir())
    parser.add_argument("--ae-checkpoint", type=Path, default=default_ae_checkpoint())
    parser.add_argument("--device", default="auto")
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--progress-bins", type=int, default=20)
    parser.add_argument("--density-bins", type=int, default=70)
    parser.add_argument("--max-cases", type=int, default=0, help="debug only; 0 = all train cases")
    parser.add_argument("--out", type=Path, default=THIS_DIR / "outputs" / "train_delta_magnitude_analysis")
    args = parser.parse_args()

    device_arg = "cuda" if args.device == "auto" and torch.cuda.is_available() else ("cpu" if args.device == "auto" else args.device)
    device = pick_device(device_arg)
    print(f"[device] {device}")
    print(f"[checkpoint] {args.checkpoint}")
    print(f"[data] {args.data_dir}")

    cfg, ae, _net, _ddpm, _stats_payload = load_gradient_checkpoint(
        args.checkpoint, device, str(args.data_dir), str(args.ae_checkpoint)
    )
    cfg.batch_size = int(args.batch_size)
    (df_train, af_train), _val, _test = load_raw_splits(cfg.data_dir)
    if args.max_cases and args.max_cases > 0:
        keep_cases = np.sort(df_train["case_num"].unique())[: int(args.max_cases)]
        mask = df_train["case_num"].isin(set(keep_cases.tolist())).to_numpy()
        df_train = df_train[mask].reset_index(drop=True)
        af_train = np.asarray(af_train)[mask]
        print(f"[debug] max_cases={args.max_cases} rows={len(df_train)}")

    train_cases = int(df_train["case_num"].nunique())
    print(f"[prepare] train cases={train_cases} rows={len(df_train)} step={cfg.step}")
    pairs = prepare_split(df_train, af_train, ae, cfg, device)
    delta = (pairs["z_next"] - pairs["z_current"]).astype(np.float32)
    delta_l2 = np.linalg.norm(delta.reshape(delta.shape[0], -1), axis=1).astype(np.float64)
    progress = np.asarray(pairs["progress_np"], dtype=np.float64).reshape(-1)

    rows = []
    for i in range(len(delta_l2)):
        rows.append(
            {
                "pair_index": int(i),
                "case_num": int(pairs["case_nums_np"][i]),
                "slice_curr": int(pairs["slice_curr_np"][i]),
                "slice_next": int(pairs["slice_next_np"][i]),
                "progress": float(progress[i]),
                "progress_percent": float(100.0 * progress[i]),
                "delta_l2": float(delta_l2[i]),
                "delta_l2_log10": float(np.log10(max(delta_l2[i], 1e-12))),
            }
        )

    bin_rows = _progress_bin_rows(progress, delta_l2, args.progress_bins)
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    _write_csv(rows, out / "train_delta_magnitudes_per_pair.csv")
    _write_csv(bin_rows, out / "train_delta_magnitudes_by_progress_bin.csv")
    magnitude_bin_rows = _magnitude_bin_rows(delta_l2)
    boxplot_region_rows = _boxplot_region_rows(delta_l2)
    _write_csv(magnitude_bin_rows, out / "train_delta_magnitude_range_counts.csv")
    _write_csv(boxplot_region_rows, out / "train_delta_magnitude_boxplot_regions.csv")
    plot_progress_bars(bin_rows, out / "train_delta_magnitude_by_progress.png")
    plot_single_delta_violin(delta_l2, out / "train_delta_magnitude_single_violin.png")
    plot_density(delta_l2, out / "train_delta_magnitude_density.png", args.density_bins)

    first25 = progress <= 0.25
    after25 = progress > 0.25
    summary = {
        "analysis": "true Step5 training latent delta magnitudes",
        "delta_definition": "delta = z_next - z_current, magnitude = L2 norm over raw AE latent tensor",
        "checkpoint": str(args.checkpoint),
        "data_dir": str(args.data_dir),
        "ae_checkpoint": str(args.ae_checkpoint),
        "step": int(cfg.step),
        "train_cases": train_cases,
        "train_pairs": int(len(delta_l2)),
        "progress_bins": int(args.progress_bins),
        "delta_l2": _stats(delta_l2),
        "delta_l2_range_counts": magnitude_bin_rows,
        "delta_l2_boxplot_regions": boxplot_region_rows,
        "first_25_percent": {
            "n_pairs": int(np.sum(first25)),
            "share_pairs": float(np.mean(first25)),
            "share_total_delta_l2": float(np.sum(delta_l2[first25]) / max(np.sum(delta_l2), 1e-12)),
            "stats": _stats(delta_l2[first25]) if np.any(first25) else {},
        },
        "after_25_percent": {
            "n_pairs": int(np.sum(after25)),
            "share_pairs": float(np.mean(after25)),
            "share_total_delta_l2": float(np.sum(delta_l2[after25]) / max(np.sum(delta_l2), 1e-12)),
            "stats": _stats(delta_l2[after25]) if np.any(after25) else {},
        },
        "outputs": {
            "per_pair_csv": str(out / "train_delta_magnitudes_per_pair.csv"),
            "progress_bin_csv": str(out / "train_delta_magnitudes_by_progress_bin.csv"),
            "magnitude_range_counts_csv": str(out / "train_delta_magnitude_range_counts.csv"),
            "boxplot_regions_csv": str(out / "train_delta_magnitude_boxplot_regions.csv"),
            "progress_plot": str(out / "train_delta_magnitude_by_progress.png"),
            "single_violin_plot": str(out / "train_delta_magnitude_single_violin.png"),
            "density_plot": str(out / "train_delta_magnitude_density.png"),
        },
    }
    with (out / "train_delta_magnitude_summary.json").open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print("[summary]")
    print(json.dumps(summary, indent=2))
    print(f"[done] wrote {out}")


if __name__ == "__main__":
    main()
