"""Compare terminal_x0 and DDIM-5 one-step behavior for model_b_newAE_kopie_96."""
from __future__ import annotations

import os
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from diag_common import finite_mean, finite_median, prepare_loaded_context, sample_indices, save_json
import model as m

OUT = Path(__file__).resolve().parent / "outputs" / "diag_predictions"
OUT.mkdir(parents=True, exist_ok=True)
MAX_PAIRS = int(os.environ.get("MODEL_B_DIAG_MAX_PAIRS", "2500"))


def eval_mode(ctx, traj, mode: str):
    idx = sample_indices(np.arange(len(traj["pair_curr_airfoils_np"]), dtype=np.int64), MAX_PAIRS, seed=123)
    kwargs = {"sampling_mode": mode}
    if mode == "ddim_x0":
        kwargs["ddim_steps"] = 5
    rows, _ = m.evaluate_pair_indices(
        ctx["bae"], ctx["unet"], ctx["sampler"], traj, ctx["norm_stats"], ctx["device"], idx, **kwargs
    )
    ratios = np.asarray([r["delta_raw_l2_ratio"] for r in rows], dtype=np.float64)
    cos = np.asarray([r["delta_cosine"] for r in rows], dtype=np.float64)
    true_l2 = np.asarray([r["true_delta_raw_l2"] for r in rows], dtype=np.float64)
    return {
        "rows": rows,
        "summary": {
            "n_pairs": len(rows),
            "mean_cosine": finite_mean(cos),
            "median_cosine": finite_median(cos),
            "ratio_excl_nearzero": finite_mean(ratios[true_l2 > np.nanpercentile(true_l2, 10)] if true_l2.size else ratios),
            "ratio_median": finite_median(ratios),
            "mean_true_l2": finite_mean(true_l2),
        },
    }


def main():
    ctx = prepare_loaded_context("cpu")
    traj = ctx["prepared"]["test_trajectory"]
    terminal = eval_mode(ctx, traj, "terminal_x0")
    ddim = eval_mode(ctx, traj, "ddim_x0")

    term_cos = np.asarray([r["delta_cosine"] for r in terminal["rows"]], dtype=np.float64)
    ddim_cos = np.asarray([r["delta_cosine"] for r in ddim["rows"]], dtype=np.float64)
    term_ratio = np.asarray([r["delta_raw_l2_ratio"] for r in terminal["rows"]], dtype=np.float64)
    ddim_ratio = np.asarray([r["delta_raw_l2_ratio"] for r in ddim["rows"]], dtype=np.float64)

    fig, ax = plt.subplots(figsize=(5, 4))
    ax.boxplot([term_cos[np.isfinite(term_cos)], ddim_cos[np.isfinite(ddim_cos)]], labels=["terminal", "ddim5"])
    ax.set_ylabel("delta cosine")
    ax.set_title("Direction: terminal_x0 vs DDIM-5")
    ax.grid(alpha=0.2)
    fig.tight_layout()
    fig.savefig(OUT / "plot_ddim5_vs_terminal_direction.png", dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(5, 4))
    ax.boxplot([term_ratio[np.isfinite(term_ratio)], ddim_ratio[np.isfinite(ddim_ratio)]], labels=["terminal", "ddim5"])
    ax.set_yscale("log")
    ax.set_ylabel("pred/true raw L2")
    ax.set_title("Magnitude: terminal_x0 vs DDIM-5")
    ax.grid(alpha=0.2)
    fig.tight_layout()
    fig.savefig(OUT / "plot_ddim5_vs_terminal_magnitude.png", dpi=150)
    plt.close(fig)

    summary = {
        "terminal_x0": terminal["summary"],
        "ddim_5": ddim["summary"],
        "definition": "One-step held-out pair comparison, sampled if MODEL_B_DIAG_MAX_PAIRS limits the set.",
    }
    save_json(summary, OUT / "ddim5_vs_terminal_summary.json")
    print(f"DDIM comparison: {OUT / 'ddim5_vs_terminal_summary.json'}")


if __name__ == "__main__":
    main()
