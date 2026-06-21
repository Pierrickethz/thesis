"""Evaluate Model A generated final airfoils against the minimum-area constraint.

The script uses the saved full-test diagnostic predictions
``diag_predictions_a.npz`` and compares each generated final airfoil area to
the case-specific minimum area:

    min_area = area_target * area(initial_airfoil)

Constraint convention:
    satisfied: generated_area >= min_area
    violated : generated_area <  min_area

Cluster example:
    cd /cluster/home/pdeboer/thesis/my_code/intermediate_model
    python -u evaluate_model_a_area_constraint.py
"""
from __future__ import annotations

import argparse
import csv
import json
import os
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
DEFAULT_RUN_DIR = THIS_DIR / "dataefficiency" / "outputs" / "model_a_newAE_kopie_new_n748"
FEATURE_SPECS = [
    ("curvature", "curvature"),
    ("tip_thickness", "tip thickness"),
    ("max_thickness", "max thickness"),
    ("area", "area"),
]


def default_data_dir() -> Path:
    cluster = Path("/cluster/home/pdeboer/thesis/external/OptimizingDiffusionSciTech2024-main/data/biased_data")
    if cluster.exists():
        return cluster
    local = Path("/Users/pierrickdeboer/Desktop/Bachelor Thesis/OptimizingDiffusionSciTech2024-main/data/biased_data")
    if local.exists():
        return local
    return cluster


def _as_xy(points: np.ndarray) -> np.ndarray:
    arr = np.asarray(points, dtype=np.float64)
    if arr.ndim != 2:
        raise ValueError(f"Expected one airfoil with shape (2,N) or (N,2), got {arr.shape}")
    if arr.shape[0] == 2:
        return arr
    if arr.shape[1] == 2:
        return arr.T
    raise ValueError(f"Expected one airfoil with shape (2,N) or (N,2), got {arr.shape}")


def polygon_area(points: np.ndarray) -> float:
    xy = _as_xy(points)
    x = xy[0]
    y = xy[1]
    return float(0.5 * abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))))


def _thickness_profile(points: np.ndarray, n_grid: int = 160) -> tuple[np.ndarray, np.ndarray]:
    xy = renorm_airfoil(points)
    order = np.argsort(xy[0])
    x = xy[0, order]
    y = xy[1, order]
    bins = np.linspace(0.0, 1.0, int(n_grid) + 1)
    centers = 0.5 * (bins[:-1] + bins[1:])
    upper = np.full(int(n_grid), np.nan, dtype=np.float64)
    lower = np.full(int(n_grid), np.nan, dtype=np.float64)
    for i in range(int(n_grid)):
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


def curvature_metric(points: np.ndarray, x_lo: float = 0.35, x_hi: float = 0.75, n_grid: int = 160) -> float:
    xy = renorm_airfoil(points)
    order = np.argsort(xy[0])
    x = xy[0, order]
    y = xy[1, order]
    mask = (x >= float(x_lo)) & (x <= float(x_hi))
    x = x[mask]
    y = y[mask]
    if len(x) < 6:
        return float("nan")
    keep = np.concatenate([[True], np.diff(x) > 1e-6])
    x = x[keep]
    y = y[keep]
    if len(x) < 6:
        return float("nan")
    grid = np.linspace(float(x.min()), float(x.max()), int(n_grid))
    y_grid = np.interp(grid, x, y)
    dy_dx = np.gradient(y_grid, grid)
    d2y_dx2 = np.gradient(dy_dx, grid)
    return float(np.sqrt(np.mean(d2y_dx2**2)))


def feature_descriptors(points: np.ndarray, area: float, min_area: float) -> dict:
    x, thickness = _thickness_profile(points)
    tip = thickness[x <= 0.10]
    return {
        "curvature": curvature_metric(points),
        "tip_thickness": float(np.mean(tip)) if tip.size else float("nan"),
        "max_thickness": float(np.max(thickness)),
        "area": float(area),
        "area_over_min_area": float(area / max(float(min_area), 1e-12)),
    }


def rbf_mmd(x: np.ndarray, y: np.ndarray) -> float:
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    x = x[np.isfinite(x)].reshape(-1, 1)
    y = y[np.isfinite(y)].reshape(-1, 1)
    if len(x) == 0 or len(y) == 0:
        return float("nan")
    vals = np.vstack([x, y])
    dists = np.abs(vals - vals.T)
    positive = dists[dists > 0]
    bandwidth = float(np.median(positive)) if positive.size else 1.0
    bandwidth = max(bandwidth, 1e-12)

    def kernel(a: np.ndarray, b: np.ndarray) -> np.ndarray:
        sqdist = (a - b.T) ** 2
        return np.exp(-0.5 * sqdist / (bandwidth**2))

    mmd2 = float(kernel(x, x).mean() + kernel(y, y).mean() - 2.0 * kernel(x, y).mean())
    return float(np.sqrt(max(mmd2, 0.0)))


def renorm_airfoil(points: np.ndarray) -> np.ndarray:
    xy = _as_xy(points).copy()
    x = xy[0]
    y = xy[1]
    x = x - np.min(x)
    chord = max(float(np.max(x)), 1e-8)
    xy[0] = x / chord
    xy[1] = (y / chord) - 0.5 * (y[0] / chord + y[-1] / chord)
    return xy


def load_test_min_area_by_case(data_dir: Path) -> dict[int, dict]:
    df_train, df_test, df_val = pd.read_pickle(data_dir / "train_test_val.pkl")
    airfoils_train, airfoils_test, airfoils_val = pd.read_pickle(data_dir / "train_test_val_airfoils.pkl")
    df = df_test.reset_index(drop=True).copy()
    airfoils = np.asarray(airfoils_test, dtype=np.float64)
    out: dict[int, dict] = {}
    for case_num, group in df.sort_values(["case_num", "slice_num"]).groupby("case_num"):
        init_row = group.loc[group["initial"] == 1]
        final_row = group.loc[group["final"] == 1]
        if init_row.empty:
            init = group.iloc[0]
        else:
            init = init_row.iloc[0]
        if final_row.empty:
            final = group.iloc[-1]
        else:
            final = final_row.iloc[-1]
        init_idx = int(init.name)
        init_area = polygon_area(airfoils[init_idx])
        area_target = float(final["area_target"])
        out[int(case_num)] = {
            "init_area": float(init_area),
            "area_target": area_target,
            "min_area": float(area_target * init_area),
            "final_slice": int(final["slice_num"]),
        }
    return out


def write_csv(rows: list[dict], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def plot_table(summary: dict, out_png: Path) -> None:
    table_data = [
        ["satisfied: area >= min_area", f"{summary['satisfied_n']} / {summary['n_test']}", f"{summary['satisfied_frac'] * 100:.1f}%"],
        ["violated: area < min_area", f"{summary['violated_n']} / {summary['n_test']}", f"{summary['violated_frac'] * 100:.1f}%"],
    ]
    fig, ax = plt.subplots(figsize=(7.2, 2.55))
    ax.axis("off")
    tbl = ax.table(
        cellText=table_data,
        colLabels=["Constraint status", "count", "percent"],
        cellLoc="center",
        colLoc="center",
        loc="center",
        colWidths=[0.52, 0.24, 0.24],
    )
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(10.5)
    tbl.scale(1.0, 1.42)
    for (row, col), cell in tbl.get_celld().items():
        cell.set_edgecolor("#444444")
        if row == 0:
            cell.set_facecolor("#eeeeee")
            cell.set_text_props(weight="bold")
        elif row == 1:
            cell.set_facecolor("#efe7fb")
        elif row == 2:
            cell.set_facecolor("#fde8e8")
    ax.set_title("Model A n748 test area-constraint check", fontsize=12, pad=12)
    fig.tight_layout()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=180)
    plt.close(fig)


def plot_area_scatter(rows: list[dict], out_png: Path) -> None:
    x = np.asarray([r["min_area"] for r in rows], dtype=np.float64)
    y = np.asarray([r["generated_area"] for r in rows], dtype=np.float64)
    violated = np.asarray([bool(r["violated"]) for r in rows])
    lo = 0.0
    hi = 0.150
    pad = 0.0
    fig, ax = plt.subplots(figsize=(6.4, 5.6))
    ax.scatter(x[~violated], y[~violated], color="#6f3fb3", alpha=0.78, s=28, label="satisfied")
    ax.scatter(x[violated], y[violated], color="#d62728", alpha=0.9, s=34, label="violated")
    ax.plot([lo - pad, hi + pad], [lo - pad, hi + pad], color="black", linestyle="--", linewidth=1.2, label="area = min_area")
    ax.set_xlim(lo, hi)
    ax.set_ylim(lo, hi)
    ax.set_xlabel("minimum required area")
    ax.set_ylabel("generated final airfoil area")
    ax.set_title("Model A n748 generated area vs minimum area")
    n_total = len(rows)
    n_violated = int(np.sum(violated))
    n_satisfied = int(n_total - n_violated)
    ax.text(
        0.965,
        0.105,
        f"satisfied: {n_satisfied}/{n_total} ({100.0 * n_satisfied / max(n_total, 1):.1f}%)",
        transform=ax.transAxes,
        ha="right",
        va="bottom",
        color="#3d2370",
        fontsize=10,
        bbox={"boxstyle": "round,pad=0.35", "facecolor": "#efe7fb", "edgecolor": "#6f3fb3", "alpha": 0.92},
    )
    ax.text(
        0.965,
        0.035,
        f"violated: {n_violated}/{n_total} ({100.0 * n_violated / max(n_total, 1):.1f}%)",
        transform=ax.transAxes,
        ha="right",
        va="bottom",
        color="#8c1d1d",
        fontsize=10,
        bbox={"boxstyle": "round,pad=0.35", "facecolor": "#fde8e8", "edgecolor": "#d62728", "alpha": 0.92},
    )
    ax.grid(alpha=0.24)
    ax.legend(loc="best")
    fig.tight_layout()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=180)
    plt.close(fig)


def summarize_features(feature_rows: list[dict]) -> list[dict]:
    mmd_by_key: dict[str, float] = {}
    for key, _ in FEATURE_SPECS:
        true_vals = np.asarray([r[f"true_{key}"] for r in feature_rows], dtype=np.float64)
        gen_vals = np.asarray([r[f"generated_{key}"] for r in feature_rows], dtype=np.float64)
        mmd_by_key[key] = rbf_mmd(true_vals, gen_vals)
    finite_mmds = np.asarray([v for v in mmd_by_key.values() if np.isfinite(v)], dtype=np.float64)
    mmd_scale = float(np.max(finite_mmds)) if finite_mmds.size else 1.0
    mmd_scale = max(mmd_scale, 1e-12)
    rows = []
    for key, label in FEATURE_SPECS:
        true_vals = np.asarray([r[f"true_{key}"] for r in feature_rows], dtype=np.float64)
        gen_vals = np.asarray([r[f"generated_{key}"] for r in feature_rows], dtype=np.float64)
        true_vals = true_vals[np.isfinite(true_vals)]
        gen_vals = gen_vals[np.isfinite(gen_vals)]
        true_mean = float(np.mean(true_vals)) if true_vals.size else float("nan")
        gen_mean = float(np.mean(gen_vals)) if gen_vals.size else float("nan")
        mean_diff = float(gen_mean - true_mean) if np.isfinite(true_mean) and np.isfinite(gen_mean) else float("nan")
        mean_diff_pct = float(100.0 * mean_diff / max(abs(true_mean), 1e-12)) if np.isfinite(mean_diff) else float("nan")
        mmd = mmd_by_key[key]
        rows.append(
            {
                "feature": label,
                "true_mean": true_mean,
                "generated_mean": gen_mean,
                "mean_diff_generated_minus_true": mean_diff,
                "mean_diff_percent": mean_diff_pct,
                "mmd": float(mmd),
                "mmd_norm_0_good_1_bad": float(mmd / mmd_scale) if np.isfinite(mmd) else float("nan"),
            }
        )
    return rows


def plot_feature_summary_table(summary_rows: list[dict], out_png: Path) -> None:
    table_data = []
    for row in summary_rows:
        table_data.append(
            [
                row["feature"],
                f"{row['true_mean']:.4g}",
                f"{row['generated_mean']:.4g}",
                f"{row['mean_diff_percent']:+.1f}%",
                f"{row['mmd_norm_0_good_1_bad']:.2f}",
            ]
        )
    fig, ax = plt.subplots(figsize=(8.4, 2.75))
    ax.axis("off")
    tbl = ax.table(
        cellText=table_data,
        colLabels=["feature", "true mean", "generated mean", "mean diff", "MMD norm"],
        cellLoc="center",
        colLoc="center",
        loc="center",
        colWidths=[0.26, 0.18, 0.20, 0.18, 0.18],
    )
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(9.7)
    tbl.scale(1.0, 1.35)
    for (row, col), cell in tbl.get_celld().items():
        cell.set_edgecolor("#444444")
        if row == 0:
            cell.set_facecolor("#eeeeee")
            cell.set_text_props(weight="bold")
        elif col == 1:
            cell.set_facecolor("#eeeeee")
        elif col == 2:
            cell.set_facecolor("#fff0df")
    ax.set_title("Model A n748 feature mean differences", fontsize=12, pad=12)
    fig.tight_layout()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=180)
    plt.close(fig)


def plot_feature_mmd(summary_rows: list[dict], out_png: Path) -> None:
    labels = [str(r["feature"]) for r in summary_rows]
    mmd_norm = np.asarray([float(r["mmd_norm_0_good_1_bad"]) for r in summary_rows], dtype=np.float64)
    mean_diff = np.asarray([float(r["mean_diff_percent"]) for r in summary_rows], dtype=np.float64)
    x = np.arange(len(labels))
    fig, ax = plt.subplots(figsize=(8.2, 4.6))
    bars = ax.bar(x, mmd_norm, color="#ff7f0e", alpha=0.78, edgecolor="#9a4b00", linewidth=1.0)
    ax.set_ylim(0.0, 1.08)
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel("normalized MMD (0 = good, 1 = largest shift)")
    ax.set_title("Model A n748 feature-distribution shift")
    ax.grid(axis="y", alpha=0.25)
    for bar, mmd, diff in zip(bars, mmd_norm, mean_diff):
        ax.text(
            bar.get_x() + bar.get_width() / 2.0,
            min(float(mmd) + 0.035, 1.055),
            f"{mmd:.2f}\nmean {diff:+.1f}%",
            ha="center",
            va="bottom",
            fontsize=9,
        )
    fig.tight_layout()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=180)
    plt.close(fig)


def plot_feature_distributions(feature_rows: list[dict], out_png: Path, feature_summary: list[dict]) -> None:
    summary_by_key = {
        key: next(row for row in feature_summary if row["feature"] == label)
        for key, label in FEATURE_SPECS
    }
    fig, axes = plt.subplots(2, 2, figsize=(11.5, 7.6), constrained_layout=True)
    axes = axes.ravel()
    for ax, (key, title) in zip(axes, FEATURE_SPECS):
        true_vals = np.asarray([r[f"true_{key}"] for r in feature_rows], dtype=np.float64)
        gen_vals = np.asarray([r[f"generated_{key}"] for r in feature_rows], dtype=np.float64)
        true_vals = true_vals[np.isfinite(true_vals)]
        gen_vals = gen_vals[np.isfinite(gen_vals)]
        vals = np.concatenate([true_vals, gen_vals])
        if vals.size == 0:
            ax.set_title(title)
            ax.text(0.5, 0.5, "no finite values", ha="center", va="center", transform=ax.transAxes)
            continue
        lo = float(np.percentile(vals, 1))
        hi = float(np.percentile(vals, 99))
        if not np.isfinite(lo) or not np.isfinite(hi) or hi <= lo:
            lo, hi = float(np.min(vals)), float(np.max(vals))
        pad = 0.06 * max(hi - lo, 1e-8)
        bins = np.linspace(lo - pad, hi + pad, 34)
        ax.hist(true_vals, bins=bins, density=True, color="#7f7f7f", alpha=0.38, label="true")
        ax.hist(gen_vals, bins=bins, density=True, color="#ff7f0e", alpha=0.48, label="generated")
        ax.axvline(float(np.median(true_vals)), color="#4a4a4a", linewidth=1.6, linestyle="--", label="true median")
        ax.axvline(float(np.median(gen_vals)), color="#ff7f0e", linewidth=1.8, linestyle="-", label="generated median")
        feature_stats = summary_by_key[key]
        normalized_mmd = feature_stats["mmd_norm_0_good_1_bad"]
        mean_diff_pct = feature_stats["mean_diff_percent"]
        ax.text(
            0.98,
            0.06,
            f"MMD norm={normalized_mmd:.2f}\nmean diff={mean_diff_pct:+.1f}%",
            transform=ax.transAxes,
            ha="right",
            va="bottom",
            fontsize=9,
            bbox={"boxstyle": "round,pad=0.25", "facecolor": "white", "edgecolor": "#bbbbbb", "alpha": 0.86},
        )
        ax.set_title(title)
        ax.set_ylabel("density")
        ax.grid(alpha=0.22)
    axes[0].legend(loc="best", fontsize=8)
    fig.suptitle("Model A n748 feature distributions: true vs generated", fontsize=13)
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=180)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", type=Path, default=DEFAULT_RUN_DIR)
    parser.add_argument("--pred-npz", type=Path, default=None)
    parser.add_argument("--data-dir", type=Path, default=default_data_dir())
    parser.add_argument("--area-space", choices=["raw", "renorm"], default="raw")
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()

    pred_npz = args.pred_npz or (args.run_dir / "diag_predictions_a.npz")
    out = args.out or (args.run_dir / "area_constraint_eval")
    d = np.load(pred_npz)
    case_nums = np.asarray(d["case_nums"], dtype=np.int64)
    pred_xy = np.asarray(d["xy_pred_final"], dtype=np.float64)
    true_xy = np.asarray(d["xy_true_final"], dtype=np.float64)
    min_area_by_case = load_test_min_area_by_case(args.data_dir)

    rows = []
    feature_rows = []
    for i, case_num in enumerate(case_nums):
        meta = min_area_by_case[int(case_num)]
        pred = renorm_airfoil(pred_xy[i]) if args.area_space == "renorm" else _as_xy(pred_xy[i])
        true = renorm_airfoil(true_xy[i]) if args.area_space == "renorm" else _as_xy(true_xy[i])
        generated_area = polygon_area(pred)
        true_area = polygon_area(true)
        min_area = float(meta["min_area"])
        violation_margin = generated_area - min_area
        true_features = feature_descriptors(true, true_area, min_area)
        generated_features = feature_descriptors(pred, generated_area, min_area)
        rows.append(
            {
                "sample_index": int(i),
                "case_num": int(case_num),
                "final_slice": int(meta["final_slice"]),
                "area_space": args.area_space,
                "init_area": float(meta["init_area"]),
                "area_target_fraction": float(meta["area_target"]),
                "min_area": min_area,
                "generated_area": float(generated_area),
                "true_final_area": float(true_area),
                "generated_minus_min_area": float(violation_margin),
                "true_minus_min_area": float(true_area - min_area),
                "satisfied": bool(generated_area >= min_area),
                "violated": bool(generated_area < min_area),
                "area_constraint_mse": float(max(0.0, min_area - generated_area) ** 2),
            }
        )
        feature_rows.append(
            {
                "sample_index": int(i),
                "case_num": int(case_num),
                **{f"true_{k}": float(v) for k, v in true_features.items()},
                **{f"generated_{k}": float(v) for k, v in generated_features.items()},
            }
        )

    n = len(rows)
    violated_n = int(sum(r["violated"] for r in rows))
    satisfied_n = int(n - violated_n)
    area_mse = float(np.mean([r["area_constraint_mse"] for r in rows]))
    margins = np.asarray([r["generated_minus_min_area"] for r in rows], dtype=np.float64)
    feature_summary = summarize_features(feature_rows)
    summary = {
        "model": "model_a_newAE_kopie_new_n748",
        "definition": "satisfied if generated_area >= min_area; violated if generated_area < min_area",
        "pred_npz": str(pred_npz),
        "data_dir": str(args.data_dir),
        "area_space": args.area_space,
        "n_test": int(n),
        "satisfied_n": satisfied_n,
        "satisfied_frac": float(satisfied_n / max(n, 1)),
        "violated_n": violated_n,
        "violated_frac": float(violated_n / max(n, 1)),
        "area_constraint_mse": area_mse,
        "generated_minus_min_area_mean": float(np.mean(margins)),
        "generated_minus_min_area_median": float(np.median(margins)),
        "generated_minus_min_area_min": float(np.min(margins)),
        "generated_minus_min_area_p10": float(np.percentile(margins, 10)),
        "generated_minus_min_area_p90": float(np.percentile(margins, 90)),
        "outputs": {
            "per_case_csv": str(out / "model_a_area_constraint_per_case.csv"),
            "summary_json": str(out / "model_a_area_constraint_summary.json"),
            "table_png": str(out / "model_a_area_constraint_2x2_table.png"),
            "scatter_png": str(out / "model_a_generated_area_vs_min_area.png"),
            "feature_distribution_png": str(out / "model_a_feature_distributions_true_vs_generated.png"),
            "feature_distribution_csv": str(out / "model_a_feature_distributions_per_case.csv"),
            "feature_summary_png": str(out / "model_a_feature_summary_table.png"),
            "feature_summary_csv": str(out / "model_a_feature_summary_table.csv"),
            "feature_mmd_png": str(out / "model_a_feature_mmd_plot.png"),
        },
    }

    out.mkdir(parents=True, exist_ok=True)
    write_csv(rows, out / "model_a_area_constraint_per_case.csv")
    write_csv(feature_rows, out / "model_a_feature_distributions_per_case.csv")
    write_csv(feature_summary, out / "model_a_feature_summary_table.csv")
    (out / "model_a_area_constraint_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    plot_table(summary, out / "model_a_area_constraint_2x2_table.png")
    plot_area_scatter(rows, out / "model_a_generated_area_vs_min_area.png")
    plot_feature_summary_table(feature_summary, out / "model_a_feature_summary_table.png")
    plot_feature_mmd(feature_summary, out / "model_a_feature_mmd_plot.png")
    plot_feature_distributions(feature_rows, out / "model_a_feature_distributions_true_vs_generated.png", feature_summary)
    print(json.dumps(summary, indent=2))
    print(f"[done] wrote {out}")


if __name__ == "__main__":
    main()
