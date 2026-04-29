from __future__ import annotations

import argparse
import sys
from pathlib import Path

try:
    if __package__:
        from .common import (
            MODEL_A_BEFORE_WEIGHTING,
            MODEL_A_NEWAE_BEST,
            MODEL_A_WITH_WEIGHTING,
            OUTPUT_ROOT,
            plot_comparison_profile_bars,
            run_model_a_variant,
            save_variant_profile_outputs,
        )
    else:
        raise ImportError
except Exception:
    _THIS_DIR = Path(__file__).resolve().parent
    if str(_THIS_DIR) not in sys.path:
        sys.path.insert(0, str(_THIS_DIR))
    from common import (
        MODEL_A_BEFORE_WEIGHTING,
        MODEL_A_NEWAE_BEST,
        MODEL_A_WITH_WEIGHTING,
        OUTPUT_ROOT,
        plot_comparison_profile_bars,
        run_model_a_variant,
        save_variant_profile_outputs,
    )

import pandas as pd


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run both Model A AE-only analyses sequentially and create the comparison plot."
    )
    parser.add_argument(
        "--load-existing",
        action="store_true",
        help="Load existing AE checkpoints for both variants instead of retraining.",
    )
    args = parser.parse_args()

    print("Running Model A AE-only analysis: before sample weighting")
    run_model_a_variant(MODEL_A_BEFORE_WEIGHTING, load_existing=args.load_existing)
    before_csv = save_variant_profile_outputs(MODEL_A_BEFORE_WEIGHTING)

    print("Running Model A AE-only analysis: with sample weighting")
    run_model_a_variant(MODEL_A_WITH_WEIGHTING, load_existing=args.load_existing)
    weighted_csv = save_variant_profile_outputs(MODEL_A_WITH_WEIGHTING)
    print("Loading/evaluating Model A NewAE best")
    newae_csv = save_variant_profile_outputs(MODEL_A_NEWAE_BEST)

    before_df = pd.read_csv(before_csv)
    weighted_df = pd.read_csv(weighted_csv)
    newae_df = pd.read_csv(newae_csv)

    comparison_dir = OUTPUT_ROOT / "comparison_model_a_weighting"
    comparison_dir.mkdir(parents=True, exist_ok=True)
    plot_path = comparison_dir / "model_a_weighting_x_profile_comparison.png"
    comparison_csv = comparison_dir / "model_a_weighting_x_profile_comparison.csv"

    merged = before_df.merge(weighted_df, on="x", suffixes=("_before", "_weighted"))
    merged = merged.merge(newae_df, on="x", suffixes=("", "_newae"))
    merged.to_csv(comparison_csv, index=False)
    plot_comparison_profile_bars(before_df, weighted_df, newae_df, plot_path)

    print(f"Saved comparison plot to {plot_path}")
    print(f"Saved merged comparison CSV to {comparison_csv}")


if __name__ == "__main__":
    main()
