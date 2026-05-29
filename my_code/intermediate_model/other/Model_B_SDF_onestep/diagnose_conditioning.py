"""Diagnose the conditioning vector for Model_B_SDF_onestep.

Run on the cluster:
    python3 /cluster/home/pdeboer/thesis/my_code/intermediate_model/Model_B_SDF_onestep/diagnose_conditioning.py

Reports four blocks:
  1) Raw per-channel statistics per split (physical units, post-pair-build).
  2) Effect of a freshly-initialized nn.Linear(4, cond_dim) on raw vs z-scored c.
  3) Post-standardization sanity check (mean ≈ 0, std ≈ 1, no NaN/Inf).
  4) Conditioning *diversity*: how many unique c rows are in each split, and how
     pairs are distributed across cases (key for Model B where all pairs of a case
     share the same initial-condition vector).

Why block 4 matters: Model B onestep emits ~20 pairs per case, all carrying the same
`initial_condition`. A naive variance over the per-pair conditioning vector
double-counts cases with longer trajectories, and the conditioning-response
diagnostic can silently degenerate to a single-case test (see ModelABC §18.117).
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


def _unique_rows(c_np: np.ndarray, round_digits: int = 6) -> np.ndarray:
    """Return the (rounded) unique rows of `c_np` so we can count condition diversity
    without floating-point near-duplicates."""
    rounded = np.round(c_np.astype(np.float64), round_digits)
    return np.unique(rounded, axis=0)


def _pair_count_distribution(case_nums: np.ndarray) -> dict:
    """Distribution of pairs-per-case (each case contributes ~trajectory_length-step_size pairs)."""
    if case_nums is None or len(case_nums) == 0:
        return {"n_cases": 0, "min": 0, "max": 0, "mean": 0.0, "median": 0.0}
    _, counts = np.unique(case_nums, return_counts=True)
    return {
        "n_cases": int(len(counts)),
        "n_pairs_total": int(int(counts.sum())),
        "pairs_per_case_min": int(counts.min()),
        "pairs_per_case_max": int(counts.max()),
        "pairs_per_case_mean": float(counts.mean()),
        "pairs_per_case_median": float(np.median(counts)),
        "pairs_per_case_p10": float(np.percentile(counts, 10)),
        "pairs_per_case_p90": float(np.percentile(counts, 90)),
    }


def _check_post_standardization(c_train_zscored: np.ndarray, c_val_zscored: np.ndarray, c_test_zscored: np.ndarray) -> dict:
    """Verify that prepare_data_b_onestep() actually z-scored the conditioning vector.

    Asserts:
    - Train mean ≈ 0 per non-constant channel (constant channels stay at original value
      because their std is replaced with 1).
    - Train std ≈ 1 per non-constant channel.
    - No NaN / Inf anywhere.
    """
    issues = []
    for name, arr in [("train", c_train_zscored), ("val", c_val_zscored), ("test", c_test_zscored)]:
        if not np.all(np.isfinite(arr)):
            issues.append(f"{name}: contains NaN or Inf")
    train_mean = c_train_zscored.mean(axis=0)
    train_std = c_train_zscored.std(axis=0)
    return {
        "train_mean": train_mean.tolist(),
        "train_std": train_std.tolist(),
        "val_mean": c_val_zscored.mean(axis=0).tolist(),
        "val_std": c_val_zscored.std(axis=0).tolist(),
        "test_mean": c_test_zscored.mean(axis=0).tolist(),
        "test_std": c_test_zscored.std(axis=0).tolist(),
        "issues": issues,
    }


def main() -> None:
    prepared = pipeline.prepare_data_a()
    # `c_*_np` are now z-scored inside prepare_data_a(). The diagnostic should report
    # the original physical values, so read the `c_*_raw_np` keys when available and
    # fall back to the standardized keys for older prepared dicts (then the "raw"
    # section will be the post-standardization view).
    c_train = prepared.get("c_train_raw_np", prepared["c_train_np"])
    c_val = prepared.get("c_val_raw_np", prepared["c_val_np"])
    c_test = prepared.get("c_test_raw_np", prepared["c_test_np"])
    c_train_zscored = prepared["c_train_np"]
    c_val_zscored = prepared["c_val_np"]
    c_test_zscored = prepared["c_test_np"]
    standardized_in_pipeline = "c_train_raw_np" in prepared

    # Model B onestep also exposes pair_case_nums; pull them so we can report case-level
    # conditioning diversity. For Model A this key is absent (one pair per case) and we
    # fall back to per-pair counts.
    case_nums_train = prepared.get("pair_case_nums_train")
    case_nums_val = prepared.get("pair_case_nums_val")
    case_nums_test = prepared.get("pair_case_nums_test")
    step_size = prepared.get("step_size")
    pair_counts = prepared.get("pair_counts", {})

    if standardized_in_pipeline:
        print(
            "NOTE: pipeline.prepare_data_a() applies z-score standardization to c_train/val/test "
            "before returning. The 'raw' section below reads c_train_raw_np (physical units) so "
            "the diagnosis still shows the pre-standardization scale problem; the 'after z-score' "
            "section reproduces what the U-Net actually receives."
        )
    if step_size is not None:
        print(f"NOTE: Model B onestep detected (step_size={step_size}).")
    print(f"NOTE: pair counts -> {pair_counts}")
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

    # ---- Block 3: post-standardization sanity ------------------------------------
    print("\n=== Post-standardization sanity (what the U-Net actually receives) ===")
    post_std = _check_post_standardization(c_train_zscored, c_val_zscored, c_test_zscored)
    for split_name, arr in [("train", c_train_zscored), ("val", c_val_zscored), ("test", c_test_zscored)]:
        m = arr.mean(axis=0)
        s = arr.std(axis=0)
        print(f"  {split_name:>5}: mean per channel = {[f'{v: .3e}' for v in m]}")
        print(f"  {split_name:>5}: std  per channel = {[f'{v: .3e}' for v in s]}")
    if post_std["issues"]:
        for issue in post_std["issues"]:
            print(f"  !! {issue}")
    else:
        print("  no NaN / Inf detected.")
    # train mean should be ~0 and std ~1 for non-constant channels.
    train_mean = np.asarray(post_std["train_mean"])
    train_std = np.asarray(post_std["train_std"])
    for i, name in enumerate(CONDITION_NAMES):
        if abs(train_mean[i]) > 1e-3:
            print(f"  ⚠ train mean for {name} = {train_mean[i]:.4e} — expected ~0 (channel may not have been z-scored).")
        if train_std[i] > 1.5 or (train_std[i] < 0.5 and train_std[i] > 1e-6):
            print(f"  ⚠ train std for {name} = {train_std[i]:.4e} — expected ~1 for non-constant channels.")

    # ---- Block 4: conditioning diversity & pairs-per-case distribution -----------
    print("\n=== Conditioning diversity (unique c rows per split) ===")
    diversity = {}
    for split_name, c_raw, c_z, case_nums in [
        ("train", c_train, c_train_zscored, case_nums_train),
        ("val", c_val, c_val_zscored, case_nums_val),
        ("test", c_test, c_test_zscored, case_nums_test),
    ]:
        n_total = int(c_raw.shape[0])
        u_raw = _unique_rows(c_raw)
        u_z = _unique_rows(c_z)
        n_unique_cases = int(np.unique(case_nums).size) if case_nums is not None else None
        dist = _pair_count_distribution(case_nums) if case_nums is not None else None
        diversity[split_name] = {
            "n_pair_rows": n_total,
            "n_unique_raw_c_rows": int(u_raw.shape[0]),
            "n_unique_zscored_c_rows": int(u_z.shape[0]),
            "n_unique_cases": n_unique_cases,
            "pair_count_distribution": dist,
        }
        print(
            f"  {split_name:>5}: n_pair_rows={n_total}, "
            f"n_unique(raw c)={u_raw.shape[0]}, "
            f"n_unique(zscored c)={u_z.shape[0]}"
            + (f", n_unique_cases={n_unique_cases}" if n_unique_cases is not None else "")
        )
        if dist is not None:
            print(
                f"          pairs/case: min={dist['pairs_per_case_min']}, "
                f"max={dist['pairs_per_case_max']}, "
                f"mean={dist['pairs_per_case_mean']:.2f}, "
                f"median={dist['pairs_per_case_median']:.1f}, "
                f"p10={dist['pairs_per_case_p10']:.1f}, "
                f"p90={dist['pairs_per_case_p90']:.1f}"
            )
        if u_raw.shape[0] != u_z.shape[0]:
            print(
                f"  ⚠ unique count differs between raw and z-scored — rounding collapse during "
                "standardization? Investigate before trusting diagnostics."
            )
    # If train has very few unique rows relative to pairs, the model has very few effective
    # conditioning regions to learn — important context for the conditioning-response result.
    if diversity["train"]["n_unique_raw_c_rows"] < 50:
        print(
            f"  ⚠ Only {diversity['train']['n_unique_raw_c_rows']} unique conditioning rows in train. "
            "Conditioning has very limited resolution; any conditioning-response diagnostic that "
            "samples fewer than this number of distinct rows will under-test the model."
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
                "post_standardization": post_std,
                "diversity": diversity,
                "step_size": step_size,
                "pair_counts": pair_counts,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"\nWrote {out_path}")


if __name__ == "__main__":
    main()
