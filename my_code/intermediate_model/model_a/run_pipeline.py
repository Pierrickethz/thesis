import argparse
import sys
from pathlib import Path

_THIS_DIR = Path(__file__).resolve().parent
_PARENT = _THIS_DIR.parent
if str(_PARENT) not in sys.path:
    sys.path.insert(0, str(_PARENT))


def _default_fractions() -> list[int]:
    try:
        from dataefficiency.pipeline import FRACTIONS
    except Exception:
        return [100]
    return list(FRACTIONS)


def main():
    parser = argparse.ArgumentParser(description="Run model_a for one training fraction.")
    parser.add_argument("--fraction", type=int, default=100)
    parser.add_argument("--all", action="store_true", help="Run fractions from dataefficiency.pipeline.")
    args = parser.parse_args()

    from model_a import pipeline

    fractions = _default_fractions() if args.all else [args.fraction]
    for fraction in fractions:
        pipeline.main(fraction=fraction)
        output_dir = pipeline.output_root_a / f"frac{fraction}"
        bezier_plot_dir = output_dir / "plots" / "bezier_test"
        print(f"model_a output: {output_dir}")
        print(f"model_a bezier plots: {bezier_plot_dir}")
        print(
            "model_a key plots:\n"
            f"  - {bezier_plot_dir / 'bezier_ae_reconstructions_a_new.png'}\n"
            f"  - {bezier_plot_dir / 'bezier_latent_chain_a_new.png'}\n"
            f"  - {bezier_plot_dir / 'target_xy_with_learned_control_points_a_new.png'}\n"
            f"  - {bezier_plot_dir / 'true_vs_generated_bezier_airfoils_a_new.png'}\n"
            f"  - {bezier_plot_dir / 'tip_diagnostic_bezier_airfoils_a_new.png'}"
        )


if __name__ == "__main__":
    main()
