"""Progress-binned delta distribution and regularization targeting.

This diagnostic answers two questions:
1. How are true latent deltas distributed as a function of trajectory progress?
2. Where should direction/magnitude regularization be concentrated?
"""
from __future__ import annotations

import csv
import os
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from diag_common import prepare_loaded_context, progress_for_pairs, sample_indices, save_json
import model as m


OUT = Path(__file__).resolve().parent / "outputs" / "diag_progress_delta"
OUT.mkdir(parents=True, exist_ok=True)

MAX_PAIRS = int(os.environ.get("MODEL_B_DIAG_MAX_PAIRS", "2500"))
BIN_EDGES = np.asarray(
    [0.00, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.45, 0.60, 0.80, 1.01],
    dtype=np.float64,
)
MIN_BIN_N = int(os.environ.get("MODEL_B_DIAG_PROGRESS_MIN_BIN_N", "20"))


def _finite(values: np.ndarray) -> np.ndarray:
    values = np.asarray(values, dtype=np.float64)
    return values[np.isfinite(values)]


def _q(values: np.ndarray, pct: float) -> float:
    values = _finite(values)
    return float(np.percentile(values, pct)) if values.size else float("nan")


def _mean(values: np.ndarray) -> float:
    values = _finite(values)
    return float(np.mean(values)) if values.size else float("nan")


def _median(values: np.ndarray) -> float:
    values = _finite(values)
    return float(np.median(values)) if values.size else float("nan")


def _bin_ids(progress: np.ndarray) -> np.ndarray:
    return np.clip(np.digitize(progress, BIN_EDGES, right=False) - 1, 0, len(BIN_EDGES) - 2)


def _true_delta_l2(ctx, traj) -> np.ndarray:
    z_curr = m.encode_airfoils(ctx["bae"], traj["pair_curr_airfoils_np"], device=ctx["device"])
    z_next = m.encode_airfoils(ctx["bae"], traj["pair_next_airfoils_np"], device=ctx["device"])
    return np.linalg.norm((z_next - z_curr).reshape(len(z_curr), -1), axis=1).astype(np.float64)


def _evaluate_predictions(ctx, traj, split_name: str, progress: np.ndarray) -> tuple[list[dict], dict[int, dict]]:
    indices = sample_indices(np.arange(len(progress), dtype=np.int64), MAX_PAIRS, seed=42)
    rows, _ = m.evaluate_pair_indices(
        ctx["bae"],
        ctx["unet"],
        ctx["sampler"],
        traj,
        ctx["norm_stats"],
        ctx["device"],
        indices,
        sampling_mode="terminal_x0",
    )
    pred_by_pair = {int(row["pair_index"]): row for row in rows}
    print(f"[{split_name}] evaluated terminal_x0 rows: {len(rows)}/{len(indices)} sampled pairs")
    return rows, pred_by_pair


def _split_summary(ctx, split_name: str, traj) -> dict:
    progress = progress_for_pairs(traj).astype(np.float64)
    true_l2 = _true_delta_l2(ctx, traj)
    rows, pred_by_pair = _evaluate_predictions(ctx, traj, split_name, progress)
    bin_ids = _bin_ids(progress)

    bin_rows = []
    for bin_idx in range(len(BIN_EDGES) - 1):
        lo = float(BIN_EDGES[bin_idx])
        hi = float(BIN_EDGES[bin_idx + 1])
        mask = bin_ids == bin_idx
        pair_idx = np.flatnonzero(mask)
        pred_rows = [pred_by_pair[int(i)] for i in pair_idx if int(i) in pred_by_pair]
        pred_true = np.asarray([row["true_delta_raw_l2"] for row in pred_rows], dtype=np.float64)
        pred_l2 = np.asarray([row["pred_delta_raw_l2"] for row in pred_rows], dtype=np.float64)
        ratio = np.asarray([row["delta_raw_l2_ratio"] for row in pred_rows], dtype=np.float64)
        cos = np.asarray([row["delta_cosine"] for row in pred_rows], dtype=np.float64)
        xy_mse = np.asarray([row["xy_mse"] for row in pred_rows], dtype=np.float64)
        aoa_abs = np.asarray([row["aoa_abs_error"] for row in pred_rows], dtype=np.float64)

        true_vals = true_l2[mask]
        tiny_floor = max(_q(true_l2, 10), 0.025)
        tiny_frac = float(np.mean(true_vals < tiny_floor)) if len(true_vals) else float("nan")
        median_true = _median(true_vals)
        median_ratio = _median(ratio)
        mean_cos = _mean(cos)
        mean_xy_mse = _mean(xy_mse)
        mean_aoa_abs = _mean(aoa_abs)

        cos_deficit = max(0.0, 0.65 - mean_cos) if np.isfinite(mean_cos) else 0.0
        mag_log_err = abs(np.log(max(median_ratio, 1e-6))) if np.isfinite(median_ratio) else 0.0
        xy_scaled = min(1.0, mean_xy_mse / 1e-4) if np.isfinite(mean_xy_mse) else 0.0
        n_factor = min(1.0, len(pred_rows) / max(MIN_BIN_N, 1))
        target_factor = min(1.0, max(median_true, 0.0) / 0.20) if np.isfinite(median_true) else 0.0

        direction_weight = n_factor * target_factor * min(4.0, 1.0 + 4.0 * cos_deficit)
        magnitude_weight = n_factor * min(4.0, 1.0 + 2.5 * mag_log_err)
        tiny_target_weight = n_factor * min(3.0, 1.0 + 3.0 * (tiny_frac if np.isfinite(tiny_frac) else 0.0))
        problem_score = n_factor * (2.0 * cos_deficit + 0.7 * mag_log_err + 0.8 * xy_scaled)

        bin_rows.append({
            "bin": bin_idx,
            "progress_lo": lo,
            "progress_hi": hi,
            "progress_mid": 0.5 * (lo + hi),
            "n_pairs": int(len(pair_idx)),
            "n_pred": int(len(pred_rows)),
            "true_l2_p10": _q(true_vals, 10),
            "true_l2_median": median_true,
            "true_l2_p90": _q(true_vals, 90),
            "true_l2_mean": _mean(true_vals),
            "pred_l2_median": _median(pred_l2),
            "pred_true_ratio_median": median_ratio,
            "pred_true_ratio_p90": _q(ratio, 90),
            "cosine_mean": mean_cos,
            "cosine_median": _median(cos),
            "xy_mse_mean": mean_xy_mse,
            "aoa_abs_mean": mean_aoa_abs,
            "tiny_target_floor": tiny_floor,
            "tiny_target_frac": tiny_frac,
            "direction_weight_suggested": float(direction_weight),
            "magnitude_weight_suggested": float(magnitude_weight),
            "tiny_target_weight_suggested": float(tiny_target_weight),
            "problem_score": float(problem_score),
        })

    valid_scores = [row for row in bin_rows if row["n_pred"] >= MIN_BIN_N]
    top_bins = sorted(valid_scores, key=lambda row: row["problem_score"], reverse=True)[:4]
    return {
        "split": split_name,
        "n_pairs": int(len(progress)),
        "n_pred_total": int(len(rows)),
        "progress_min": float(np.min(progress)),
        "progress_max": float(np.max(progress)),
        "global_true_l2": {
            "p10": _q(true_l2, 10),
            "median": _median(true_l2),
            "p90": _q(true_l2, 90),
            "mean": _mean(true_l2),
        },
        "bins": bin_rows,
        "top_problem_bins": top_bins,
    }


def _write_csv(summary: dict) -> None:
    path = OUT / "progress_bin_metrics.csv"
    rows = []
    for split_name in ("train", "test"):
        for row in summary[split_name]["bins"]:
            out = dict(row)
            out["split"] = split_name
            rows.append(out)
    if not rows:
        return
    fieldnames = ["split"] + [key for key in rows[0].keys() if key != "split"]
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _plot_delta_distribution(summary: dict) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8), sharey=True)
    for ax, split_name in zip(axes, ("train", "test")):
        rows = summary[split_name]["bins"]
        mids = np.asarray([r["progress_mid"] for r in rows], dtype=np.float64)
        p10 = np.asarray([r["true_l2_p10"] for r in rows], dtype=np.float64)
        med = np.asarray([r["true_l2_median"] for r in rows], dtype=np.float64)
        p90 = np.asarray([r["true_l2_p90"] for r in rows], dtype=np.float64)
        counts = np.asarray([r["n_pairs"] for r in rows], dtype=np.float64)
        valid = np.isfinite(med) & (counts > 0)
        ax.fill_between(mids[valid], p10[valid], p90[valid], alpha=0.25, label="p10-p90")
        ax.plot(mids[valid], med[valid], marker="o", lw=1.5, label="median")
        ax2 = ax.twinx()
        ax2.bar(mids[valid], counts[valid], width=0.035, alpha=0.12, color="gray", label="n")
        ax2.set_ylabel("n pairs")
        ax.set_title(f"{split_name}: true delta distribution")
        ax.set_xlabel("progress")
        ax.set_ylabel("true ||delta_raw||")
        ax.grid(alpha=0.2)
        ax.legend(loc="upper right")
    fig.tight_layout()
    fig.savefig(OUT / "plot_true_delta_distribution_by_progress.png", dpi=150)
    plt.close(fig)


def _plot_quality(summary: dict) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
    for split_name, color in (("train", "tab:blue"), ("test", "tab:orange")):
        rows = summary[split_name]["bins"]
        mids = np.asarray([r["progress_mid"] for r in rows], dtype=np.float64)
        n = np.asarray([r["n_pred"] for r in rows], dtype=np.float64)
        valid = n >= MIN_BIN_N
        cos = np.asarray([r["cosine_mean"] for r in rows], dtype=np.float64)
        ratio = np.asarray([r["pred_true_ratio_median"] for r in rows], dtype=np.float64)
        axes[0].plot(mids[valid], cos[valid], marker="o", color=color, label=split_name)
        axes[1].plot(mids[valid], ratio[valid], marker="o", color=color, label=split_name)
    axes[0].axhline(0.65, color="black", lw=1, ls="--", alpha=0.6, label="cos target")
    axes[0].set_title("direction quality by progress")
    axes[0].set_xlabel("progress")
    axes[0].set_ylabel("mean cosine")
    axes[1].axhline(1.0, color="black", lw=1, ls="--", alpha=0.6)
    axes[1].set_title("magnitude calibration by progress")
    axes[1].set_xlabel("progress")
    axes[1].set_ylabel("median pred/true")
    axes[1].set_yscale("log")
    for ax in axes:
        ax.grid(alpha=0.2)
        ax.legend()
    fig.tight_layout()
    fig.savefig(OUT / "plot_prediction_quality_by_progress.png", dpi=150)
    plt.close(fig)


def _plot_regularization(summary: dict) -> None:
    rows = summary["regularization_recommendation"]["bin_weights"]
    mids = np.asarray([r["progress_mid"] for r in rows], dtype=np.float64)
    direction = np.asarray([r["direction_weight"] for r in rows], dtype=np.float64)
    magnitude = np.asarray([r["magnitude_weight"] for r in rows], dtype=np.float64)
    tiny = np.asarray([r["tiny_target_weight"] for r in rows], dtype=np.float64)
    score = np.asarray([r["problem_score"] for r in rows], dtype=np.float64)
    width = 0.012
    fig, ax = plt.subplots(figsize=(10, 4.8))
    ax.bar(mids - width, direction, width=width, label="direction")
    ax.bar(mids, magnitude, width=width, label="magnitude")
    ax.bar(mids + width, tiny, width=width, label="tiny-target")
    ax2 = ax.twinx()
    ax2.plot(mids, score, color="black", marker="o", lw=1.2, label="problem score")
    ax.set_xlabel("progress")
    ax.set_ylabel("suggested relative weight")
    ax2.set_ylabel("problem score")
    ax.set_title("regularization schedule recommendation")
    ax.grid(alpha=0.2)
    ax.legend(loc="upper left")
    ax2.legend(loc="upper right")
    fig.tight_layout()
    fig.savefig(OUT / "plot_regularization_schedule_recommendation.png", dpi=150)
    plt.close(fig)


def _combine_recommendation(train: dict, test: dict) -> dict:
    combined = []
    for train_row, test_row in zip(train["bins"], test["bins"]):
        n_pred = train_row["n_pred"] + test_row["n_pred"]
        if n_pred <= 0:
            weight = 0.0
        train_frac = train_row["n_pred"] / max(n_pred, 1)
        test_frac = test_row["n_pred"] / max(n_pred, 1)
        direction_weight = train_frac * train_row["direction_weight_suggested"] + test_frac * test_row["direction_weight_suggested"]
        magnitude_weight = train_frac * train_row["magnitude_weight_suggested"] + test_frac * test_row["magnitude_weight_suggested"]
        tiny_weight = train_frac * train_row["tiny_target_weight_suggested"] + test_frac * test_row["tiny_target_weight_suggested"]
        problem_score = train_frac * train_row["problem_score"] + test_frac * test_row["problem_score"]
        combined.append({
            "progress_lo": train_row["progress_lo"],
            "progress_hi": train_row["progress_hi"],
            "progress_mid": train_row["progress_mid"],
            "n_pred_train": train_row["n_pred"],
            "n_pred_test": test_row["n_pred"],
            "problem_score": float(problem_score),
            "direction_weight": float(direction_weight),
            "magnitude_weight": float(magnitude_weight),
            "tiny_target_weight": float(tiny_weight),
            "train_cosine_mean": train_row["cosine_mean"],
            "test_cosine_mean": test_row["cosine_mean"],
            "train_ratio_median": train_row["pred_true_ratio_median"],
            "test_ratio_median": test_row["pred_true_ratio_median"],
            "train_true_l2_median": train_row["true_l2_median"],
            "test_true_l2_median": test_row["true_l2_median"],
        })
    valid = [r for r in combined if (r["n_pred_train"] + r["n_pred_test"]) >= MIN_BIN_N]
    top = sorted(valid, key=lambda r: r["problem_score"], reverse=True)[:4]
    focus = {
        "progress_windows": [
            [r["progress_lo"], r["progress_hi"]]
            for r in top
            if r["problem_score"] > 0.0
        ],
        "primary_window": [top[0]["progress_lo"], top[0]["progress_hi"]] if top else None,
        "notes": [
            "Use robust magnitude losses in bins with tiny_target_weight > 1.5; avoid raw pred/true mean ratios there.",
            "Increase direction loss only where true_delta median is not tiny and cosine is below target.",
            "Keep train/test agreement: prefer bins that are problematic in both splits over train-only spikes.",
        ],
    }
    return {
        "bin_weights": combined,
        "top_problem_bins": top,
        "focus": focus,
        "formula": {
            "direction_weight": "gated by n, true_delta median, and cosine deficit below 0.65",
            "magnitude_weight": "gated by n and abs(log median pred/true ratio)",
            "tiny_target_weight": "gated by fraction below max(global p10 true_delta, 0.025)",
            "problem_score": "2*cos_deficit + 0.7*abs(log median ratio) + 0.8*scaled xy_mse",
        },
    }


def main() -> None:
    ctx = prepare_loaded_context("cpu")
    prepared = ctx["prepared"]
    train = _split_summary(ctx, "train", prepared["train_trajectory"])
    test = _split_summary(ctx, "test", prepared["test_trajectory"])
    summary = {
        "definition": "Progress-binned true delta distribution plus terminal_x0 prediction quality.",
        "max_pairs_per_split": MAX_PAIRS,
        "min_bin_n": MIN_BIN_N,
        "bin_edges": BIN_EDGES.tolist(),
        "train": train,
        "test": test,
    }
    summary["regularization_recommendation"] = _combine_recommendation(train, test)
    save_json(summary, OUT / "progress_delta_regularization.json")
    _write_csv(summary)
    _plot_delta_distribution(summary)
    _plot_quality(summary)
    _plot_regularization(summary)
    print(f"Progress delta regularization diagnostics: {OUT / 'progress_delta_regularization.json'}")


if __name__ == "__main__":
    main()
