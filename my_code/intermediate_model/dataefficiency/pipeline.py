from __future__ import annotations

import argparse
import sys
from pathlib import Path


FRACTIONS = [100, 75, 50, 25, 10]
SCRIPT_DIR = Path(__file__).resolve().parent
INTERMEDIATE_MODEL_DIR = SCRIPT_DIR.parent

if str(INTERMEDIATE_MODEL_DIR) not in sys.path:
    sys.path.insert(0, str(INTERMEDIATE_MODEL_DIR))


def run_model_a(fractions: list[int]) -> None:
    from model_a import pipeline as model_a_pipeline
    from model_a import model as model_a

    model_a.LOADING_DDM = False
    for fraction in fractions:
        load_ae = model_a.AE_STATE_PATH.exists()
        if load_ae:
            print(f"[dataefficiency] model_a AE: loading checkpoint {model_a.AE_STATE_PATH}")
        else:
            print(f"[dataefficiency] model_a AE: checkpoint missing, training once at frac{fraction}")
        model_a_pipeline.main(fraction=fraction, load_ae=load_ae)
        if not model_a.AE_STATE_PATH.exists():
            raise FileNotFoundError(f"model_a AE checkpoint was not created: {model_a.AE_STATE_PATH}")
        model_a.LOADING_AE = True


def run_model_b(fractions: list[int]) -> None:
    from model_b import pipeline as model_b_pipeline
    from model_b import model as model_b

    model_b.LOADING_DDM = False
    for fraction in fractions:
        load_ae = model_b.AE_STATE_PATH.exists()
        if load_ae:
            print(f"[dataefficiency] model_b AE: loading checkpoint {model_b.AE_STATE_PATH}")
        else:
            print(f"[dataefficiency] model_b AE: checkpoint missing, training once at frac{fraction}")
        model_b_pipeline.main(fraction=fraction, load_ae=load_ae)
        if not model_b.AE_STATE_PATH.exists():
            raise FileNotFoundError(f"model_b AE checkpoint was not created: {model_b.AE_STATE_PATH}")
        model_b.LOADING_AE = True


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Model A/B data-efficiency fractions and plot MSE trends.")
    parser.add_argument("--fractions", type=int, nargs="*", default=FRACTIONS)
    parser.add_argument("--models", choices=["a", "b", "both"], default="both")
    parser.add_argument("--skip-runs", action="store_true", help="Only regenerate the data-efficiency plot.")
    parser.add_argument("--skip-plot", action="store_true", help="Run models but do not regenerate the plot.")
    args = parser.parse_args()

    fractions = list(args.fractions)
    if not fractions:
        raise ValueError("At least one fraction is required.")

    if not args.skip_runs:
        if args.models in {"a", "both"}:
            run_model_a(fractions)
        if args.models in {"b", "both"}:
            run_model_b(fractions)

    if not args.skip_plot:
        from dataefficiency.plot_data_efficiency import main as plot_data_efficiency

        old_argv = sys.argv[:]
        try:
            sys.argv = [str(SCRIPT_DIR / "plot_data_efficiency.py"), "--fractions", *[str(f) for f in fractions]]
            plot_data_efficiency()
        finally:
            sys.argv = old_argv


if __name__ == "__main__":
    main()
