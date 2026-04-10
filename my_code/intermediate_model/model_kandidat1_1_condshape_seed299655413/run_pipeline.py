from pathlib import Path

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


def main():
    prepared_a = pipeline.prepare_data_a()

    for fraction in fractions:
        print(f"\nRunning isolated Kandidat 1 condshape seed299655413 fraction {fraction}%")
        model.DATA_DIR = str(pipeline.data_dir_a)
        model.CACHE_DIR = str(pipeline.cache_dir_a)
        model.DEVICE = "cpu"
        model.TRAIN_FRACTION = fraction
        model.OUTPUT_DIR = str(pipeline.output_root_a / f"frac{fraction}")
        model.CHECKPOINT_DIR = str(Path(pipeline.repo_root) / "my_code" / "checkpoints" / "model_kandidat1_1_condshape_seed299655413")
        model.SEED = pipeline.seed
        model.BATCH_SIZE = pipeline.batch_size
        model.H = pipeline.H
        model.W = pipeline.W
        model.EPOCHS = 200
        model.LR = 5e-4
        model.T = 150
        model.CLAMP = pipeline.clamp
        model.PAD_X_FRAC = pipeline.pad_x_frac
        model.PAD_Y_FRAC = pipeline.pad_y_frac
        model.FORCE_TRAIN = True
        model.SAVE_TRAINING_PLOTS = False
        model.SAVE_DIFFUSION_PLOTS = True
        model.SAVE_AE_CHECKPOINT = True
        model.SAVE_DIFFUSION_CHECKPOINT = True
        model.main(prepared_a)
        print(f"Isolated Kandidat 1 condshape seed299655413 output: {Path(model.OUTPUT_DIR)}")


if __name__ == "__main__":
    main()
