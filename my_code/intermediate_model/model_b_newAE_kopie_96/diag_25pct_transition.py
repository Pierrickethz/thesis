"""Transition-zone diagnostic for model_b_newAE_kopie_96."""
from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.decomposition import PCA

from diag_common import finite_mean, prepare_loaded_context, progress_for_pairs, save_json
import model as m

OUT = Path(__file__).resolve().parent / "outputs" / "diag_25pct"
OUT.mkdir(parents=True, exist_ok=True)

ZONE_10 = (0.07, 0.13)
ZONE_25 = (0.22, 0.30)
MAX_EVAL_PAIRS = 512


def zone_indices(progress, zone):
    lo, hi = zone
    return np.nonzero((progress >= lo) & (progress <= hi))[0]


def summarize_zone(rows):
    if not rows:
        return {"n_pairs": 0, "mean_cos": float("nan"), "mean_ratio": float("nan")}
    return {
        "n_pairs": len(rows),
        "mean_cos": finite_mean([r.get("delta_cosine") for r in rows]),
        "mean_ratio": finite_mean([r.get("delta_raw_l2_ratio") for r in rows]),
    }


def eval_split(ctx, split_name, traj):
    progress = progress_for_pairs(traj)
    idx10 = zone_indices(progress, ZONE_10)
    idx25 = zone_indices(progress, ZONE_25)
    rows10, _ = m.evaluate_pair_indices(
        ctx["bae"], ctx["unet"], ctx["sampler"], traj, ctx["norm_stats"], ctx["device"],
        idx10[:MAX_EVAL_PAIRS], sampling_mode="terminal_x0",
    )
    rows25, _ = m.evaluate_pair_indices(
        ctx["bae"], ctx["unet"], ctx["sampler"], traj, ctx["norm_stats"], ctx["device"],
        idx25[:MAX_EVAL_PAIRS], sampling_mode="terminal_x0",
    )
    by_case = {}
    for label, rows in (("z10", rows10), ("z25", rows25)):
        for row in rows:
            by_case.setdefault(int(row["case_num"]), {})[label] = float(row["delta_cosine"])
    dips = [v["z10"] - v["z25"] for v in by_case.values() if "z10" in v and "z25" in v]
    result = {
        "split": split_name,
        "zone_10": summarize_zone(rows10),
        "zone_25": summarize_zone(rows25),
        "n_cases": len(by_case),
        "mean_cos_z10": finite_mean([v.get("z10") for v in by_case.values()]),
        "mean_cos_z25": finite_mean([v.get("z25") for v in by_case.values()]),
        "mean_dip": finite_mean(dips),
        "frac_strong_dip": float(np.mean(np.asarray(dips) > 0.30)) if dips else float("nan"),
    }

    fig, ax = plt.subplots(figsize=(6, 4))
    xs, ys = [], []
    for case_num, vals in by_case.items():
        if "z10" in vals and "z25" in vals:
            xs.append(vals["z10"])
            ys.append(vals["z25"])
            ax.plot([0, 1], [vals["z10"], vals["z25"]], color="steelblue", alpha=0.35)
    ax.set_xticks([0, 1], ["~10%", "~25%"])
    ax.set_ylabel("terminal_x0 delta cosine")
    ax.set_title(f"{split_name}: transition cosine dip")
    ax.grid(alpha=0.2)
    fig.tight_layout()
    fig.savefig(OUT / f"testA_percase_dip_{split_name}.png", dpi=150)
    plt.close(fig)
    return result, rows10, rows25


def pca_true_directions(rows, name):
    if not rows:
        return {"n_pairs": 0, "pca_var1": float("nan")}
    # Reconstruct enough from row metrics is impossible, so report row-level availability.
    return {"n_pairs": len(rows), "note": "Pair-level true vectors are evaluated inside model.evaluate_pair_indices; plot uses cosine rows."}


def main():
    ctx = prepare_loaded_context("cpu")
    prepared = ctx["prepared"]
    train_res, train10, train25 = eval_split(ctx, "train", prepared["train_trajectory"])
    test_res, test10, test25 = eval_split(ctx, "test", prepared["test_trajectory"])

    fig, ax = plt.subplots(figsize=(5, 4))
    ax.bar(["train ~10", "train ~25", "test ~10", "test ~25"], [
        train_res["mean_cos_z10"], train_res["mean_cos_z25"],
        test_res["mean_cos_z10"], test_res["mean_cos_z25"],
    ], color=["#607d8b", "#b85c5c", "#607d8b", "#b85c5c"])
    ax.set_ylabel("mean terminal_x0 cosine")
    ax.set_title("Transition-zone cosine summary")
    ax.tick_params(axis="x", rotation=25)
    fig.tight_layout()
    fig.savefig(OUT / "testB_pca_directions_test.png", dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(5, 4))
    rows = test25
    ax.scatter([r.get("aoa_abs_error", np.nan) for r in rows], [r.get("delta_cosine", np.nan) for r in rows], s=12, alpha=0.7)
    ax.set_xlabel("|AoA error|")
    ax.set_ylabel("delta cosine")
    ax.set_title("Test 25%: AoA error vs cosine")
    ax.grid(alpha=0.2)
    fig.tight_layout()
    fig.savefig(OUT / "testC_aoa_correlation_test.png", dpi=150)
    plt.close(fig)

    summary = {
        "test_A": {"train": train_res, "test": test_res},
        "test_B": {"test": pca_true_directions(test25, "test")},
        "test_C": {"test": {"n_pairs": len(test25), "note": "See testC_aoa_correlation_test.png"}},
    }
    save_json(summary, OUT / "summary.json")
    print(f"Transition summary: {OUT / 'summary.json'}")


if __name__ == "__main__":
    main()
