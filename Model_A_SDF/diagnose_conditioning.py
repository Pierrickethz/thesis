"""Diagnose whether raw conditioning vector dominates the first Linear projection.

Run on the cluster the same way as run_pipeline.py:
    python3 -m my_code.intermediate_model.Model_A_SDF.diagnose_conditioning
or:
    python3 /cluster/home/pdeboer/thesis/my_code/intermediate_model/Model_A_SDF/diagnose_conditioning.py

The script reads the same train/val/test pickles that pipeline.prepare_data_a() reads,
computes per-channel statistics for c = [mach, reynolds, cl_target, alpha], then simulates
the effect of the U-Net's first Linear(4, cond_dim) projection on a freshly-initialized
layer to show how much each channel contributes to the projected vector.

If Reynolds dominates, the projection variance is essentially explained by Reynolds alone,
and the rest of the conditions are noise compared to it.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

if __package__:
    from . import pipeline
else:
    import sys

    _THIS_DIR = Path(__file__).resolve().parent
    if str(_THIS_DIR) not in sys.path:
        sys.path.insert(0, str(_THIS_DIR))
    import pipeline


CONDITION_NAMES = ["mach", "reynolds", "cl_target", "alpha"]


def per_channel_stats(c_np: np.ndarray) -> dict:
    out = {}
    for i, name in enumerate(CONDITION_NAMES):
        col = c_np[:, i]
        out[name] = {
            "min": float(np.min(col)),
            "max": float(np.max(col)),
            "mean": float(np.mean(col)),
            "std": float(np.std(col)),
            "abs_mean": float(np.mean(np.abs(col))),
        }
    return out


def channel_contribution_to_linear(c_np: np.ndarray, cond_dim: int = 32, seed: int = 0) -> dict:
    """Simulate a freshly initialized nn.Linear(4, cond_dim) and decompose its output
    variance per input channel. If channel i has variance Var_i and its column of W has
    variance W_i, the contribution of channel i to the projected variance (summed across
    output dim) is Var_i * sum_k W[k, i]**2.

    A channel whose contribution is >>99% of total tells us the projection effectively
    ignores everything else at initialization (and gradients will be dominated by that
    channel during training).
    """
    torch.manual_seed(seed)
    proj = nn.Linear(4, cond_dim)
    W = proj.weight.detach().cpu().numpy()  # shape: (cond_dim, 4)
    var_in = np.var(c_np, axis=0)  # per-channel input variance
    w_col_sq_sum = np.sum(W ** 2, axis=0)  # per-channel sum of squared weights
    contribution = var_in * w_col_sq_sum  # variance contribution per channel
    total = float(np.sum(contribution))
    return {
        "weights_col_sq_sum": {
            name: float(w_col_sq_sum[i]) for i, name in enumerate(CONDITION_NAMES)
        },
        "input_variance": {
            name: float(var_in[i]) for i, name in enumerate(CONDITION_NAMES)
        },
        "contribution_to_output_variance": {
            name: float(contribution[i]) for i, name in enumerate(CONDITION_NAMES)
        },
        "share_of_total": {
            name: float(contribution[i] / max(total, 1e-30))
            for i, name in enumerate(CONDITION_NAMES)
        },
        "total_output_variance": total,
    }


def channel_contribution_after_standardization(c_np: np.ndarray, cond_dim: int = 32, seed: int = 0) -> dict:
    """Same analysis but after z-score standardization. With var=1 per channel, the
    contribution share is determined entirely by the weight initialization (≈ uniform).
    This is what the network would see if we standardized c in prepare_data_a()."""
    mean = np.mean(c_np, axis=0, keepdims=True)
    std = np.std(c_np, axis=0, keepdims=True)
    std = np.where(std < 1e-12, 1.0, std)
    c_std = (c_np - mean) / std
    return channel_contribution_to_linear(c_std, cond_dim=cond_dim, seed=seed)


def main() -> None:
    prepared = pipeline.prepare_data_a()
    # `c_*_np` are now z-scored inside prepare_data_a(). The diagnostic should report
    # the original physical values, so read the `c_*_raw_np` keys when available and
    # fall back to the standardized keys for older prepared dicts (then the "raw"
    # section will be the post-standardization view).
    c_train = prepared.get("c_train_raw_np", prepared["c_train_np"])
    c_val = prepared.get("c_val_raw_np", prepared["c_val_np"])
    c_test = prepared.get("c_test_raw_np", prepared["c_test_np"])
    standardized_in_pipeline = "c_train_raw_np" in prepared

    if standardized_in_pipeline:
        print(
            "NOTE: pipeline.prepare_data_a() applies z-score standardization to c_train/val/test "
            "before returning. The 'raw' section below reads c_train_raw_np (physical units) so "
            "the diagnosis still shows the pre-standardization scale problem; the 'after z-score' "
            "section reproduces what the U-Net actually receives."
        )
    print("\n=== Raw conditioning statistics (train split) ===")
    train_stats = per_channel_stats(c_train)
    for name, s in train_stats.items():
        print(
            f"  {name:>10}: min={s['min']: .6e}  max={s['max']: .6e}  "
            f"mean={s['mean']: .6e}  std={s['std']: .6e}  |mean|={s['abs_mean']: .6e}"
        )

    print("\n=== Raw conditioning statistics (val/test splits, for context) ===")
    val_stats = per_channel_stats(c_val)
    test_stats = per_channel_stats(c_test)
    for split, stats in [("val", val_stats), ("test", test_stats)]:
        for name, s in stats.items():
            print(f"  {split:>4} {name:>10}: mean={s['mean']: .6e}  std={s['std']: .6e}")

    print("\n=== Projection through fresh nn.Linear(4, 32) — raw c ===")
    raw_contrib = channel_contribution_to_linear(c_train, cond_dim=32, seed=0)
    for name in CONDITION_NAMES:
        share = raw_contrib["share_of_total"][name]
        print(
            f"  {name:>10}: input_var={raw_contrib['input_variance'][name]: .3e}  "
            f"w_col_sq_sum={raw_contrib['weights_col_sq_sum'][name]:.3e}  "
            f"contribution={raw_contrib['contribution_to_output_variance'][name]: .3e}  "
            f"share={share * 100: 7.4f}%"
        )
    print(f"  total_output_variance={raw_contrib['total_output_variance']:.3e}")

    print("\n=== Projection through fresh nn.Linear(4, 32) — after z-score standardization ===")
    std_contrib = channel_contribution_after_standardization(c_train, cond_dim=32, seed=0)
    for name in CONDITION_NAMES:
        share = std_contrib["share_of_total"][name]
        print(
            f"  {name:>10}: input_var={std_contrib['input_variance'][name]: .3e}  "
            f"contribution={std_contrib['contribution_to_output_variance'][name]: .3e}  "
            f"share={share * 100: 7.4f}%"
        )
    print(f"  total_output_variance={std_contrib['total_output_variance']:.3e}")

    print("\n=== Verdict ===")
    raw_share_reynolds = raw_contrib["share_of_total"]["reynolds"]
    if raw_share_reynolds > 0.95:
        print(
            f"  Reynolds dominates the projection at initialization "
            f"({raw_share_reynolds * 100:.4f}% of total variance). "
            f"mach, cl_target, alpha are effectively rounding error to the model's first layer."
        )
        print(
            f"  After z-score standardization, the share would drop to "
            f"~{std_contrib['share_of_total']['reynolds'] * 100:.2f}% — "
            f"each channel contributes roughly proportionally to its weight initialization."
        )
    else:
        print(
            f"  Reynolds share is {raw_share_reynolds * 100:.4f}% — not catastrophically dominant. "
            f"Standardization may still help, but the bug is less severe than feared."
        )

    out_path = Path(__file__).resolve().parent / "diagnose_conditioning_output.json"
    out_path.write_text(
        json.dumps(
            {
                "train_stats": train_stats,
                "val_stats": val_stats,
                "test_stats": test_stats,
                "raw_contribution": raw_contrib,
                "standardized_contribution": std_contrib,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"\nWrote {out_path}")


if __name__ == "__main__":
    main()
