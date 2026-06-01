from pathlib import Path
import os

if __package__:
    from . import model, pipeline
else:
    import sys

    _THIS_DIR = Path(__file__).resolve().parent
    if str(_THIS_DIR) not in sys.path:
        sys.path.insert(0, str(_THIS_DIR))
    import model
    import pipeline


fractions = [100]
LOCAL_ROOT = Path(__file__).resolve().parent
AE_CHECKPOINT_PATH = LOCAL_ROOT / "checkpoint_ae" / "ae_state_dict.pt"


def _env_flag(name: str, default: bool) -> bool:
    value = os.environ.get(name)
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "y", "on"}


def main():
    if not AE_CHECKPOINT_PATH.exists():
        raise FileNotFoundError(
            "Anna AE checkpoint missing. Put Anna's AE checkpoint here before running:\n"
            f"  {AE_CHECKPOINT_PATH}\n"
            "Then run this pipeline again. The AE is loaded fixed; only the DDM is trained."
        )
    prepared_a = pipeline.prepare_data_a()
    local_output_root = LOCAL_ROOT / "outputs"
    for fraction in fractions:
        print(f"\nRunning Anna fraction {fraction}%")
        model.DATA_DIR = str(pipeline.data_dir_a)
        model.DEVICE = "auto"
        model.TRAIN_FRACTION = fraction
        model.OUTPUT_DIR = str(local_output_root / f"frac{fraction}")
        model.LOADING_AE = True
        model.LOADING_DDM = _env_flag("ANNA_LOAD_DDM", False)
        model.SEED = pipeline.seed
        model.BATCH_SIZE = pipeline.batch_size
        model.main(prepared_a)
        output_dir = Path(model.OUTPUT_DIR)
        bezier_plot_dir = output_dir / "plots" / "bezier_test"
        print(f"Anna output: {output_dir}")
        print(f"Anna bezier plots: {bezier_plot_dir}")
        print(
            "Anna key plots:\n"
            f"  - {bezier_plot_dir / 'bezier_ae_reconstructions_a_new.png'}\n"
            f"  - {bezier_plot_dir / 'bezier_latent_chain_a_new.png'}\n"
            f"  - {bezier_plot_dir / 'target_xy_with_learned_control_points_a_new.png'}\n"
            f"  - {bezier_plot_dir / 'true_vs_generated_bezier_airfoils_a_new.png'}\n"
            f"  - {bezier_plot_dir / 'tip_diagnostic_bezier_airfoils_a_new.png'}"
        )


if __name__ == "__main__":
    main()
