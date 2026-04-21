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
        print(f"\nRunning isolated Kandidat 1 CST fraction {fraction}%")
        model.DATA_DIR = str(pipeline.data_dir_a)
        model.CACHE_DIR = str(pipeline.cache_dir_a)
        model.DEVICE = "auto"
        model.TRAIN_FRACTION = fraction
        model.OUTPUT_DIR = str(pipeline.output_root_a / f"frac{fraction}")
        model.CHECKPOINT_DIR = str(Path(pipeline.local_root) / "checkpoints")
        model.SEED = pipeline.seed
        model.BATCH_SIZE = pipeline.batch_size
        model.EPOCHS = pipeline.epochs_a
        model.LR = pipeline.lr
        model.T = pipeline.t_a
        model.FORCE_TRAIN = True
        model.SAVE_TRAINING_PLOTS = False
        model.SAVE_DIFFUSION_PLOTS = True
        model.SAVE_AE_CHECKPOINT = True
        model.SAVE_DIFFUSION_CHECKPOINT = True
        model.main(prepared_a)
        print(f"Isolated Kandidat 1 CST output: {Path(model.OUTPUT_DIR)}")


if __name__ == "__main__":
    main()
