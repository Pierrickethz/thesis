from __future__ import annotations

import argparse

from common import MODEL_A_BEFORE_WEIGHTING, run_model_a_variant, save_variant_profile_outputs


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Model A baseline without sample weighting and create x-profile plots.")
    parser.add_argument("--load-existing", action="store_true", help="Load existing checkpoints instead of training from scratch.")
    args = parser.parse_args()

    run_model_a_variant(MODEL_A_BEFORE_WEIGHTING, load_existing=args.load_existing)
    profile_csv = save_variant_profile_outputs(MODEL_A_BEFORE_WEIGHTING)
    print(f"Saved x-profile analysis to {profile_csv}")


if __name__ == "__main__":
    main()

