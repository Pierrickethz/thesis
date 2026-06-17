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


# data-ablation regimes (thesis O3) = absolute number of training optimization RUNS (cases).
# Override via env, e.g. MODEL_A_NCASES="50,100,200,300,500,700,748" (full=748; test: "50").
n_cases_list = [int(x) for x in os.environ.get("MODEL_A_NCASES", "").replace(" ", "").split(",") if x]
# legacy %-fractions fallback (used only when MODEL_A_NCASES is empty).
fractions = [int(x) for x in os.environ.get("MODEL_A_FRACTIONS", "100").replace(" ", "").split(",") if x]


def _env_flag(name: str, default: bool) -> bool:
    value = os.environ.get(name)
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "y", "on"}


def main():
    prepared_a = pipeline.prepare_data_a()
    # data-efficiency outputs go to the shared sibling folder intermediate_model/dataefficiency/
    # outputs/ (where the model_a runs were moved). Override with MODEL_A_OUTPUT_ROOT if needed.
    _default_out_root = Path(__file__).resolve().parent.parent / "dataefficiency" / "outputs"
    local_output_root = Path(os.environ.get("MODEL_A_OUTPUT_ROOT", str(_default_out_root)))
    local_output_root.mkdir(parents=True, exist_ok=True)
    # smoke-test escape hatch: shrink DDM training (AE is loaded, not retrained) for a fast A->B check
    _ddm_ep = os.environ.get("MODEL_A_DDM_EPOCHS")
    if _ddm_ep:
        model.DDM_TRAIN_EPOCHS = int(_ddm_ep)
        print(f"[test] MODEL_A_DDM_EPOCHS override -> DDM_TRAIN_EPOCHS={model.DDM_TRAIN_EPOCHS}")
    _seed = int(os.environ.get("MODEL_A_SEED", str(pipeline.seed)))
    seed_tag = "" if _seed == pipeline.seed else f"_s{_seed}"   # tag non-default seeds (n>=3 runs)

    # prefer absolute case-count regimes (thesis O3 = # optimization runs); else legacy %-fractions
    regimes = [("n", n) for n in n_cases_list] if n_cases_list else [("frac", f) for f in fractions]
    print(f"[run_pipeline] regimes = {regimes}  seed = {_seed}")
    for kind, val in regimes:
        if kind == "n":
            model.TRAIN_N_CASES = val
            model.TRAIN_FRACTION = 100.0
            tag = f"n{val}"
            print(f"\nRunning model_a_newAE_kopie_new_96 with {val} training cases (runs), seed {_seed}")
        else:
            model.TRAIN_N_CASES = None
            model.TRAIN_FRACTION = val
            tag = f"frac{val}"
            print(f"\nRunning model_a_newAE_kopie_new_96 fraction {val}%, seed {_seed}")
        model.DATA_DIR = str(pipeline.data_dir_a)
        model.DEVICE = "auto"
        model.OUTPUT_DIR = str(local_output_root / f"model_a_newAE_kopie_new_96_{tag}{seed_tag}")
        model.LOADING_AE = _env_flag("MODEL_A_LOAD_AE", True)
        model.LOADING_DDM = _env_flag("MODEL_A_LOAD_DDM", False)
        model.SEED = _seed
        model.BATCH_SIZE = pipeline.batch_size
        model.main(prepared_a)
        output_dir = Path(model.OUTPUT_DIR)
        bezier_plot_dir = output_dir / "plots" / "bezier_test"
        print(f"model_a_newAE_kopie_new_96 output: {output_dir}")
        print(f"model_a_newAE_kopie_new_96 bezier plots: {bezier_plot_dir}")
        print(
            "model_a_newAE key plots:\n"
            f"  - {bezier_plot_dir / 'bezier_ae_reconstructions_a_new.png'}\n"
            f"  - {bezier_plot_dir / 'bezier_latent_chain_a_new.png'}\n"
            f"  - {bezier_plot_dir / 'target_xy_with_learned_control_points_a_new.png'}\n"
            f"  - {bezier_plot_dir / 'true_vs_generated_bezier_airfoils_a_new.png'}\n"
            f"  - {bezier_plot_dir / 'tip_diagnostic_bezier_airfoils_a_new.png'}"
        )


if __name__ == "__main__":
    main()
