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
        print(f"\nRunning model_a_newAE fraction {fraction}%")
        model.DATA_DIR = str(pipeline.data_dir_a)
        model.DEVICE = "auto"
        model.TRAIN_FRACTION = fraction
        model.OUTPUT_DIR = str(pipeline.output_root_a / f"frac{fraction}")
        model.LOADING_AE = False
        model.LOADING_DDM = False
        model.SEED = pipeline.seed
        model.BATCH_SIZE = pipeline.batch_size
        model.main(prepared_a)
        print(f"model_a_newAE output: {Path(model.OUTPUT_DIR)}")


if __name__ == "__main__":
    main()
