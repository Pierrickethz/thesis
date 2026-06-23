"""Analyze non-smoothness of the true Step5 target trajectory.

The diagnostic measures how much consecutive true Step5 latent deltas change
direction within each training trajectory. A smooth local trajectory would keep
consecutive deltas nearly parallel, i.e. cosine(delta_i, delta_{i+1}) close to 1.

This is useful as a presentation figure: the Model A path is one direct final
target, while the SLSQP path contains many local updates whose directions can
change substantially along the optimization trajectory.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import tempfile
from pathlib import Path
from typing import Any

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
PURPLE = "#6f3fb3"
ORANGE = "#ff7f0e"
PINK = "#e377c2"
GRAY = "#555555"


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


def write_csv(rows: list[dict[str, Any]], path: Path) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def save_json(obj: Any, path: Path) -> None:
    def default(value: Any) -> Any:
        if isinstance(value, np.ndarray):
            return value.tolist()
        if isinstance(value, (np.integer,)):
            return int(value)
        if isinstance(value, (np.floating,)):
            return float(value)
        if isinstance(value, Path):
            return str(value)
        return str(value)

    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, default=default)


def stats(values: np.ndarray) -> dict[str, float | int]:
    x = np.asarray(values, dtype=np.float64)
    return {
        "n": int(x.size),
        "mean": float(np.mean(x)),
        "std": float(np.std(x)),
        "p10": float(np.percentile(x, 10)),
        "p25": float(np.percentile(x, 25)),
        "median": float(np.median(x)),
        "p75": float(np.percentile(x, 75)),
        "p90": float(np.percentile(x, 90)),
        "min": float(np.min(x)),
        "max": float(np.max(x)),
    }


def compute_turn_rows(pairs: dict[str, np.ndarray]) -> list[dict[str, Any]]:
    delta = (pairs["z_next"] - pairs["z_current"]).astype(np.float32)
    flat = delta.reshape(delta.shape[0], -1).astype(np.float64)
    norms = np.linalg.norm(flat, axis=1)
    case_nums = np.asarray(pairs["case_nums_np"], dtype=np.int64)
    slice_curr = np.asarray(pairs["slice_curr_np"], dtype=np.int64)
    slice_next = np.asarray(pairs["slice_next_np"], dtype=np.int64)
    progress = np.asarray(pairs["progress_np"], dtype=np.float64).reshape(-1)

    rows: list[dict[str, Any]] = []
    for case_num in np.unique(case_nums):
        idx = np.where(case_nums == case_num)[0]
        idx = idx[np.argsort(slice_curr[idx])]
        if idx.size < 2:
            continue
        for a, b in zip(idx[:-1], idx[1:]):
            na = float(norms[a])
            nb = float(norms[b])
            if na <= 1e-12 or nb <= 1e-12:
                continue
            cos = float(np.dot(flat[a], flat[b]) / (na * nb))
            cos = float(np.clip(cos, -1.0, 1.0))
            angle_deg = float(np.degrees(np.arccos(cos)))
            unit_turn_l2 = float(np.linalg.norm(flat[b] / nb - flat[a] / na))
            rows.append(
                {
                    "case_num": int(case_num),
                    "slice_a_curr": int(slice_curr[a]),
                    "slice_a_next": int(slice_next[a]),
                    "slice_b_curr": int(slice_curr[b]),
                    "slice_b_next": int(slice_next[b]),
                    "progress_mid": float(0.5 * (progress[a] + progress[b])),
                    "progress_mid_percent": float(50.0 * (progress[a] + progress[b])),
                    "delta_a_l2": na,
                    "delta_b_l2": nb,
                    "cos_consecutive_delta": cos,
                    "angle_deg": angle_deg,
                    "unit_direction_change_l2": unit_turn_l2,
                }
            )
    return rows


def progress_bin_rows(rows: list[dict[str, Any]], bins: int) -> list[dict[str, Any]]:
    x = np.asarray([r["progress_mid"] for r in rows], dtype=np.float64)
    angles = np.asarray([r["angle_deg"] for r in rows], dtype=np.float64)
    cos = np.asarray([r["cos_consecutive_delta"] for r in rows], dtype=np.float64)
    edges = np.linspace(0.0, 1.0, int(bins) + 1, dtype=np.float64)
    out = []
    for i in range(int(bins)):
        mask = (x >= edges[i]) & (x < edges[i + 1] if i < bins - 1 else x <= edges[i + 1])
        vals_a = angles[mask]
        vals_c = cos[mask]
        out.append(
            {
                "bin": int(i),
                "progress_lo": float(edges[i]),
                "progress_hi": float(edges[i + 1]),
                "progress_mid_percent": float(100.0 * 0.5 * (edges[i] + edges[i + 1])),
                "n": int(vals_a.size),
                "angle_deg_mean": float(np.mean(vals_a)) if vals_a.size else float("nan"),
                "angle_deg_median": float(np.median(vals_a)) if vals_a.size else float("nan"),
                "angle_deg_p90": float(np.percentile(vals_a, 90)) if vals_a.size else float("nan"),
                "cos_mean": float(np.mean(vals_c)) if vals_c.size else float("nan"),
                "cos_median": float(np.median(vals_c)) if vals_c.size else float("nan"),
                "frac_cos_lt_0": float(np.mean(vals_c < 0.0)) if vals_c.size else float("nan"),
                "frac_cos_lt_0_5": float(np.mean(vals_c < 0.5)) if vals_c.size else float("nan"),
            }
        )
    return out


def cosine_grid_rows(rows: list[dict[str, Any]], n_grid: int = 101) -> tuple[list[dict[str, Any]], dict[int, tuple[np.ndarray, np.ndarray]]]:
    grid = np.linspace(0.0, 1.0, int(n_grid), dtype=np.float64)
    by_case: dict[int, list[dict[str, Any]]] = {}
    for row in rows:
        by_case.setdefault(int(row["case_num"]), []).append(row)

    curves = []
    case_curves: dict[int, tuple[np.ndarray, np.ndarray]] = {}
    for case_num, case_rows in by_case.items():
        case_rows = sorted(case_rows, key=lambda r: float(r["progress_mid"]))
        x = np.asarray([float(r["progress_mid"]) for r in case_rows], dtype=np.float64)
        y = np.asarray([float(r["cos_consecutive_delta"]) for r in case_rows], dtype=np.float64)
        keep = np.isfinite(x) & np.isfinite(y)
        x = x[keep]
        y = y[keep]
        if x.size < 2:
            continue
        span = float(np.max(x) - np.min(x))
        if span > 1e-12:
            x_norm = (x - float(np.min(x))) / span
        else:
            x_norm = np.linspace(0.0, 1.0, x.size, dtype=np.float64)
        case_curves[int(case_num)] = (x_norm, y)
        curves.append(np.interp(grid, x_norm, y))

    if not curves:
        return [], case_curves
    arr = np.vstack(curves)
    out = []
    for i, progress in enumerate(grid):
        vals = arr[:, i]
        out.append(
            {
                "progress": float(progress),
                "progress_percent": float(100.0 * progress),
                "cos_mean": float(np.mean(vals)),
                "cos_median": float(np.median(vals)),
                "cos_std": float(np.std(vals)),
                "cos_p10": float(np.percentile(vals, 10)),
                "cos_p90": float(np.percentile(vals, 90)),
                "frac_cos_lt_0": float(np.mean(vals < 0.0)),
                "n_cases": int(vals.size),
            }
        )
    return out, case_curves


def select_highlight_cases(
    case_curves: dict[int, tuple[np.ndarray, np.ndarray]],
    exclude_cases: set[int] | None = None,
) -> list[dict[str, Any]]:
    exclude_cases = exclude_cases or set()
    scored = []
    for case_num, (x, y) in case_curves.items():
        if int(case_num) in exclude_cases:
            continue
        if y.size < 2:
            continue
        signs = np.sign(y)
        signs[np.abs(y) < 1e-8] = 0.0
        nonzero = signs[signs != 0.0]
        sign_changes = int(np.sum(nonzero[1:] != nonzero[:-1])) if nonzero.size >= 2 else 0
        scored.append(
            {
                "case_num": int(case_num),
                "mean_cos": float(np.mean(y)),
                "median_cos": float(np.median(y)),
                "min_cos": float(np.min(y)),
                "frac_cos_lt_0": float(np.mean(y < 0.0)),
                "sign_changes": sign_changes,
                "n_turns": int(y.size),
            }
        )
    if not scored:
        return []
    smooth = max(scored, key=lambda r: (r["mean_cos"], r["median_cos"]))
    many_turns = max(scored, key=lambda r: (r["sign_changes"], r["frac_cos_lt_0"], -r["mean_cos"]))
    if smooth["case_num"] == many_turns["case_num"]:
        return [smooth]
    return [smooth, many_turns]


def plot_cosine_over_trajectory(
    case_curves: dict[int, tuple[np.ndarray, np.ndarray]],
    grid_rows: list[dict[str, Any]],
    summary: dict[str, Any],
    highlight_cases: list[dict[str, Any]],
    out_png: Path,
) -> None:
    fig, ax = plt.subplots(figsize=(11.4, 5.8))

    for x, y in case_curves.values():
        ax.plot(x, y, color=PURPLE, alpha=0.035, linewidth=0.75)

    xg = np.asarray([r["progress"] for r in grid_rows], dtype=np.float64)
    mean = np.asarray([r["cos_mean"] for r in grid_rows], dtype=np.float64)
    median = np.asarray([r["cos_median"] for r in grid_rows], dtype=np.float64)
    std = np.asarray([r["cos_std"] for r in grid_rows], dtype=np.float64)

    ax.fill_between(
        xg,
        np.clip(mean - std, -1.0, 1.0),
        np.clip(mean + std, -1.0, 1.0),
        color=PURPLE,
        alpha=0.16,
        label="SLSQP path mean +/- std",
    )
    ax.plot(xg, mean, color=PURPLE, linewidth=2.4, label="SLSQP path mean")
    ax.plot(xg, median, color=PURPLE, linewidth=2.0, linestyle="--", label="SLSQP path median")

    highlight_styles = [
        ("#111111", "high-cosine case"),
        (PINK, "many-turn case"),
    ]
    for row, (color, label) in zip(highlight_cases, highlight_styles):
        case_num = int(row["case_num"])
        if case_num not in case_curves:
            continue
        x, y = case_curves[case_num]
        ax.plot(
            x,
            y,
            color=color,
            linewidth=2.6,
            alpha=0.95,
            label=f"{label} {case_num} (turns={row['sign_changes']})",
        )

    ax.axhline(1.0, color=ORANGE, linewidth=2.6, label="Model A path direct target (cos=1)")
    ax.axhline(0.0, color=GRAY, linewidth=1.1, linestyle=":", label="orthogonal (cos=0)")
    ax.axhspan(-1.0, 0.0, color=PINK, alpha=0.055)
    ax.axvspan(0.0, 0.25, color=ORANGE, alpha=0.08, label="first 25% trajectory")

    txt = (
        f"SLSQP turns: {summary['n_turns']:,}\n"
        f"median cos: {summary['cos_consecutive_delta']['median']:.2f}\n"
        f"cos < 0: {100.0 * summary['fraction_cos_lt_0']:.1f}%\n"
        f"cos < 0.5: {100.0 * summary['fraction_cos_lt_0_5']:.1f}%"
    )
    ax.text(
        0.018,
        0.04,
        txt,
        transform=ax.transAxes,
        ha="left",
        va="bottom",
        fontsize=10.0,
        bbox={"facecolor": "white", "edgecolor": "#cccccc", "alpha": 0.88},
    )

    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(-1.05, 1.05)
    ax.set_xlabel("normalized trajectory progress")
    ax.set_ylabel(r"cosine between consecutive true Step5 deltas")
    ax.set_title("SLSQP target direction changes along the trajectory; Model A path has one direct target")
    ax.grid(alpha=0.22)
    ax.legend(loc="upper right", fontsize=8.6)
    fig.tight_layout()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=180)
    plt.close(fig)


def plot_nonsmoothness(rows: list[dict[str, Any]], bin_rows: list[dict[str, Any]], summary: dict[str, Any], out_png: Path) -> None:
    cos = np.asarray([r["cos_consecutive_delta"] for r in rows], dtype=np.float64)
    angle = np.asarray([r["angle_deg"] for r in rows], dtype=np.float64)
    model_a_cos = np.ones(int(summary["n_train_cases"]), dtype=np.float64)
    model_a_angle = np.zeros(int(summary["n_train_cases"]), dtype=np.float64)
    mids = np.asarray([r["progress_mid_percent"] for r in bin_rows], dtype=np.float64)
    angle_mean = np.asarray([r["angle_deg_mean"] for r in bin_rows], dtype=np.float64)
    angle_p90 = np.asarray([r["angle_deg_p90"] for r in bin_rows], dtype=np.float64)
    frac_flip = 100.0 * np.asarray([r["frac_cos_lt_0"] for r in bin_rows], dtype=np.float64)

    fig = plt.figure(figsize=(13.4, 7.4))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.1, 1.0], width_ratios=[1.25, 1.0])
    ax0 = fig.add_subplot(gs[:, 0])
    ax1 = fig.add_subplot(gs[0, 1])
    ax2 = fig.add_subplot(gs[1, 1])

    ax0.hist(cos, bins=70, range=(-1.0, 1.0), density=True, color=PURPLE, alpha=0.62, label="SLSQP path: consecutive Step5 targets")
    ax0.hist(
        model_a_cos,
        bins=np.linspace(-1.0, 1.0, 71),
        density=True,
        histtype="step",
        color=ORANGE,
        linewidth=2.8,
        label="Model A path: direct endpoint target",
    )
    ax0.axvline(1.0, color=ORANGE, linewidth=2.4, linestyle="--")
    ax0.axvline(0.0, color=GRAY, linewidth=1.2, linestyle=":", label="orthogonal")
    ax0.axvline(summary["cos_consecutive_delta"]["median"], color=PINK, linewidth=2.0, label=f"median={summary['cos_consecutive_delta']['median']:.2f}")
    txt = (
        f"SLSQP turns = {summary['n_turns']:,}\n"
        f"B cos < 0: {100.0 * summary['fraction_cos_lt_0']:.1f}%\n"
        f"B cos < 0.5: {100.0 * summary['fraction_cos_lt_0_5']:.1f}%\n"
        f"B median angle: {summary['angle_deg']['median']:.1f} deg\n"
        f"Model A angle: 0 deg"
    )
    ax0.text(
        0.04,
        0.96,
        txt,
        transform=ax0.transAxes,
        ha="left",
        va="top",
        fontsize=10.5,
        bbox={"facecolor": "white", "edgecolor": "#cccccc", "alpha": 0.9},
    )
    ax0.set_xlabel("cosine between consecutive true Step5 deltas")
    ax0.set_ylabel("density")
    ax0.set_title("Target-direction smoothness: Model A path vs. SLSQP path")
    ax0.grid(alpha=0.22)
    ax0.legend(loc="lower right", fontsize=9)

    ax1.hist(angle, bins=70, range=(0.0, 180.0), color=PURPLE, alpha=0.68, label="SLSQP path Step5")
    ax1.hist(
        model_a_angle,
        bins=np.linspace(0.0, 180.0, 71),
        histtype="step",
        color=ORANGE,
        linewidth=2.8,
        label="Model A path",
    )
    ax1.axvline(summary["angle_deg"]["median"], color=PINK, linewidth=2.0, label=f"B median={summary['angle_deg']['median']:.1f} deg")
    ax1.axvline(0.0, color=ORANGE, linewidth=2.0, linestyle="--")
    ax1.set_xlabel("target-direction change angle (deg)")
    ax1.set_ylabel("count")
    ax1.set_title("Model A path has no local turns; SLSQP path turns sharply")
    ax1.grid(alpha=0.22)
    ax1.legend(loc="best", fontsize=9)

    ax2.axvspan(0, 25, color=ORANGE, alpha=0.10, label="first 25% trajectory")
    ax2.plot(mids, angle_mean, color=PURPLE, marker="o", linewidth=2.0, label="mean angle")
    ax2.plot(mids, angle_p90, color=PINK, marker="s", linewidth=1.8, label="p90 angle")
    ax2_t = ax2.twinx()
    ax2_t.bar(mids, frac_flip, width=4.0, color="#999999", alpha=0.20, label="cos<0 share")
    ax2.set_xlabel("trajectory progress (%)")
    ax2.set_ylabel("angle (deg)")
    ax2_t.set_ylabel("opposite-direction turns (%)")
    ax2.set_title("Non-smoothness along the optimization path")
    ax2.set_xlim(0, 100)
    ax2.grid(alpha=0.22)
    lines, labels = ax2.get_legend_handles_labels()
    lines2, labels2 = ax2_t.get_legend_handles_labels()
    ax2.legend(lines + lines2, labels + labels2, loc="best", fontsize=9)

    fig.suptitle("Why local path learning is harder: direct Model A path vs. non-smooth SLSQP path", fontsize=14)
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=180)
    plt.close(fig)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Plot true Step5 target trajectory non-smoothness.")
    p.add_argument("--checkpoint", type=Path, default=default_checkpoint())
    p.add_argument("--data-dir", type=Path, default=default_data_dir())
    p.add_argument("--ae-checkpoint", type=Path, default=default_ae_checkpoint())
    p.add_argument("--device", default="auto")
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--progress-bins", type=int, default=20)
    p.add_argument("--max-cases", type=int, default=0, help="debug only; 0 = all train cases")
    p.add_argument("--exclude-highlight-cases", type=int, nargs="*", default=[1246])
    p.add_argument("--out", type=Path, default=THIS_DIR / "outputs" / "step5_trajectory_nonsmoothness")
    return p.parse_args()


def main() -> None:
    args = parse_args()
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

    print(f"[prepare] train cases={df_train['case_num'].nunique()} rows={len(df_train)} step={cfg.step}")
    pairs = prepare_split(df_train, af_train, ae, cfg, device)
    rows = compute_turn_rows(pairs)
    if not rows:
        raise RuntimeError("no consecutive Step5 turns found")

    cos = np.asarray([r["cos_consecutive_delta"] for r in rows], dtype=np.float64)
    angle = np.asarray([r["angle_deg"] for r in rows], dtype=np.float64)
    turn_l2 = np.asarray([r["unit_direction_change_l2"] for r in rows], dtype=np.float64)
    bin_rows = progress_bin_rows(rows, args.progress_bins)
    cosine_grid, cosine_case_curves = cosine_grid_rows(rows)
    exclude_highlight_cases = {int(c) for c in args.exclude_highlight_cases}
    highlight_cases = select_highlight_cases(cosine_case_curves, exclude_cases=exclude_highlight_cases)
    summary = {
        "analysis": "true SLSQP Step5 target trajectory non-smoothness",
        "definition": "cosine and angle between consecutive true latent deltas within each training trajectory",
        "model_a_reference": "Model A path is a direct initial-to-final target and therefore has no sequence of local direction turns.",
        "checkpoint": str(args.checkpoint),
        "data_dir": str(args.data_dir),
        "ae_checkpoint": str(args.ae_checkpoint),
        "step": int(cfg.step),
        "n_train_cases": int(df_train["case_num"].nunique()),
        "n_step5_pairs": int(len(pairs["case_nums_np"])),
        "n_turns": int(len(rows)),
        "cos_consecutive_delta": stats(cos),
        "angle_deg": stats(angle),
        "unit_direction_change_l2": stats(turn_l2),
        "fraction_cos_lt_0": float(np.mean(cos < 0.0)),
        "fraction_cos_lt_0_5": float(np.mean(cos < 0.5)),
        "fraction_angle_gt_60": float(np.mean(angle > 60.0)),
        "fraction_angle_gt_90": float(np.mean(angle > 90.0)),
        "exclude_highlight_cases": sorted(exclude_highlight_cases),
        "outputs": {
            "turns_csv": str(args.out / "train_step5_consecutive_delta_turns.csv"),
            "progress_csv": str(args.out / "train_step5_consecutive_delta_turns_by_progress.csv"),
            "cosine_progress_csv": str(args.out / "train_step5_cosine_over_trajectory.csv"),
            "plot": str(args.out / "train_step5_trajectory_nonsmoothness.png"),
            "cosine_trajectory_plot": str(args.out / "train_step5_cosine_over_trajectory.png"),
            "highlight_cases_csv": str(args.out / "train_step5_cosine_highlight_cases.csv"),
        },
    }

    args.out.mkdir(parents=True, exist_ok=True)
    write_csv(rows, args.out / "train_step5_consecutive_delta_turns.csv")
    write_csv(bin_rows, args.out / "train_step5_consecutive_delta_turns_by_progress.csv")
    write_csv(cosine_grid, args.out / "train_step5_cosine_over_trajectory.csv")
    write_csv(highlight_cases, args.out / "train_step5_cosine_highlight_cases.csv")
    save_json(summary, args.out / "train_step5_trajectory_nonsmoothness_summary.json")
    plot_nonsmoothness(rows, bin_rows, summary, args.out / "train_step5_trajectory_nonsmoothness.png")
    plot_cosine_over_trajectory(
        cosine_case_curves,
        cosine_grid,
        summary,
        highlight_cases,
        args.out / "train_step5_cosine_over_trajectory.png",
    )
    print(json.dumps(summary, indent=2))
    print(f"[done] wrote {args.out / 'train_step5_trajectory_nonsmoothness.png'}")


if __name__ == "__main__":
    main()
