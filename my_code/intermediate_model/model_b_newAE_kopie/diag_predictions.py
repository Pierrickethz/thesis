"""Prediction magnitude/direction diagnostics for model_b_newAE_kopie."""
from __future__ import annotations

import os
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from diag_common import finite_mean, finite_median, prepare_loaded_context, progress_for_pairs, sample_indices, save_json
import model as m

OUT = Path(__file__).resolve().parent / "outputs" / "diag_predictions"
OUT.mkdir(parents=True, exist_ok=True)
MAX_PAIRS = int(os.environ.get("MODEL_B_DIAG_MAX_PAIRS", "2500"))


def evaluate_split(ctx, split_name, traj):
    progress = progress_for_pairs(traj)
    indices = sample_indices(np.arange(len(progress), dtype=np.int64), MAX_PAIRS, seed=42)
    rows, _ = m.evaluate_pair_indices(
        ctx["bae"], ctx["unet"], ctx["sampler"], traj, ctx["norm_stats"], ctx["device"],
        indices, sampling_mode="terminal_x0",
    )
    pred = np.asarray([r["pred_delta_raw_l2"] for r in rows], dtype=np.float64)
    true = np.asarray([r["true_delta_raw_l2"] for r in rows], dtype=np.float64)
    ratio = np.asarray([r["delta_raw_l2_ratio"] for r in rows], dtype=np.float64)
    cos = np.asarray([r["delta_cosine"] for r in rows], dtype=np.float64)
    prog_rows = progress[np.asarray([r["pair_index"] for r in rows], dtype=np.int64)] if rows else np.asarray([])

    fig, ax = plt.subplots(figsize=(5, 5))
    ax.scatter(true, pred, s=8, alpha=0.35)
    lim = max(np.nanmax(true) if true.size else 1.0, np.nanmax(pred) if pred.size else 1.0)
    ax.plot([0, lim], [0, lim], color="black", lw=1)
    ax.set_xlabel("true ||delta_raw||")
    ax.set_ylabel("pred ||delta_raw||")
    ax.set_title(f"{split_name}: pred vs true magnitude")
    ax.grid(alpha=0.2)
    fig.tight_layout()
    fig.savefig(OUT / f"plot1_pred_vs_true_magnitude_{split_name}.png", dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(6, 4))
    ax.scatter(true, ratio, s=8, alpha=0.35)
    ax.axhline(1.0, color="black", lw=1)
    ax.set_xlabel("true ||delta_raw||")
    ax.set_ylabel("pred/true raw L2")
    ax.set_yscale("log")
    ax.set_title(f"{split_name}: ratio vs true lengthscale")
    ax.grid(alpha=0.2)
    fig.tight_layout()
    fig.savefig(OUT / f"plot3_ratio_vs_lengthscale_{split_name}.png", dpi=150)
    plt.close(fig)

    return {
        "split": split_name,
        "n_pairs_eval": len(rows),
        "physical_ratio_global": finite_mean(ratio),
        "ratio_median": finite_median(ratio),
        "mean_cosine": finite_mean(cos),
        "mean_true_l2": finite_mean(true),
        "mean_pred_l2": finite_mean(pred),
        "progress_min": float(np.nanmin(prog_rows)) if prog_rows.size else float("nan"),
        "progress_max": float(np.nanmax(prog_rows)) if prog_rows.size else float("nan"),
    }


def main():
    ctx = prepare_loaded_context("cpu")
    prepared = ctx["prepared"]
    train = evaluate_split(ctx, "train", prepared["train_trajectory"])
    test = evaluate_split(ctx, "test", prepared["test_trajectory"])
    summary = {
        "definition": "terminal_x0 one-step predictions over sampled trajectory pairs",
        "max_pairs_per_split": MAX_PAIRS,
        "train": train,
        "test": test,
    }
    save_json(summary, OUT / "rollout_accumulation.json")
    print(f"Prediction diagnostics: {OUT / 'rollout_accumulation.json'}")


if __name__ == "__main__":
    main()
