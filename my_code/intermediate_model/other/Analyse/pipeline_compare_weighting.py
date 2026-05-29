from __future__ import annotations

from pathlib import Path
import sys

import pandas as pd

try:
    if __package__:
        from .common import (
            MODEL_A_BEFORE_WEIGHTING,
            MODEL_A_NEWAE_BEST,
            MODEL_A_WITH_WEIGHTING,
            OUTPUT_ROOT,
            plot_comparison_profile_bars,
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
        save_variant_profile_outputs,
    )


def _load_or_create_profile_csv(variant) -> Path:
    profile_csv = OUTPUT_ROOT / variant.name / "profile_analysis" / "x_profile_metrics.csv"
    if profile_csv.exists():
        return profile_csv
    try:
        return save_variant_profile_outputs(variant)
    except FileNotFoundError as exc:
        raise FileNotFoundError(
            f"Missing analysis checkpoint/output for '{variant.name}'. "
            f"Run the matching pipeline first, e.g. "
            f"`python3 /cluster/home/pdeboer/thesis/my_code/intermediate_model/Analyse/"
            f"{'pipeline_model_a_with_weighting.py' if variant.name == 'model_a_with_weighting' else ('pipeline_model_a_before_weighting.py' if variant.name == 'model_a_before_weighting' else 'model_a_newAE/run_pipeline.py')}`"
        ) from exc


def main() -> None:
    before_csv = _load_or_create_profile_csv(MODEL_A_BEFORE_WEIGHTING)
    weighted_csv = _load_or_create_profile_csv(MODEL_A_WITH_WEIGHTING)
    newae_csv = _load_or_create_profile_csv(MODEL_A_NEWAE_BEST)

    before_df = pd.read_csv(before_csv)
    weighted_df = pd.read_csv(weighted_csv)
    newae_df = pd.read_csv(newae_csv)

    comparison_dir = OUTPUT_ROOT / "comparison_model_a_weighting"
    plot_path = comparison_dir / "model_a_weighting_x_profile_comparison.png"
    comparison_csv = comparison_dir / "model_a_weighting_x_profile_comparison.csv"
    comparison_dir.mkdir(parents=True, exist_ok=True)

    merged = before_df.merge(weighted_df, on="x", suffixes=("_before", "_weighted"))
    merged = merged.merge(newae_df, on="x", suffixes=("", "_newae"))
    merged.to_csv(comparison_csv, index=False)
    plot_comparison_profile_bars(before_df, weighted_df, newae_df, plot_path)
    print(f"Saved comparison plot to {plot_path}")
    print(f"Saved merged comparison CSV to {comparison_csv}")


if __name__ == "__main__":
    main()
