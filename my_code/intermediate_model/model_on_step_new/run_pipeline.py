from pathlib import Path

if __package__:
    from . import model, pipeline
else:
    import sys

    _THIS_DIR = Path(__file__).resolve().parent
    _PARENT = _THIS_DIR.parent
    if str(_PARENT) not in sys.path:
        sys.path.insert(0, str(_PARENT))
    from model_on_step_new import model, pipeline


fractions = [100]


def main():
    prepared_a = pipeline.prepare_data_a()
    local_output_root = Path(__file__).resolve().parent / "outputs"
    for fraction in fractions:
        print(f"\nRunning model_on_step_new fraction {fraction}%")
        model.DATA_DIR = str(pipeline.data_dir_a)
        model.DEVICE = "auto"
        model.TRAIN_FRACTION = fraction
        model.OUTPUT_DIR = str(local_output_root / f"frac{fraction}")
        model.LOADING_AE = True
        model.LOADING_DDM = False
        model.SEED = pipeline.seed
        model.BATCH_SIZE = pipeline.batch_size
        model.main(prepared_a)
        output_dir = Path(model.OUTPUT_DIR)
        bezier_plot_dir = output_dir / "plots" / "bezier_test"
        print(f"model_on_step_new output: {output_dir}")
        print(f"model_on_step_new bezier plots: {bezier_plot_dir}")
        print(
            "model_on_step_new key plots:\n"
            f"  - {bezier_plot_dir / 'bezier_ae_reconstructions_a_new.png'}\n"
            f"  - {bezier_plot_dir / 'bezier_latent_chain_a_new.png'}\n"
            f"  - {bezier_plot_dir / 'target_xy_with_learned_control_points_a_new.png'}\n"
            f"  - {bezier_plot_dir / 'true_vs_generated_bezier_airfoils_a_new.png'}\n"
            f"  - {bezier_plot_dir / 'tip_diagnostic_bezier_airfoils_a_new.png'}"
        )


if __name__ == "__main__":
    main()
