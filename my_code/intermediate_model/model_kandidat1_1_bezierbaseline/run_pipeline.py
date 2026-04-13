from pathlib import Path

if __package__:
    from . import model, pipeline
else:
    import importlib
    import sys

    _THIS_DIR = Path(__file__).resolve().parent
    _PARENT_DIR = _THIS_DIR.parent
    if str(_PARENT_DIR) not in sys.path:
        sys.path.insert(0, str(_PARENT_DIR))
    _PKG = _THIS_DIR.name
    model = importlib.import_module(f"{_PKG}.model")
    pipeline = importlib.import_module(f"{_PKG}.pipeline")


fractions = [100]


def main():
    prepared_a = pipeline.prepare_data_a()
    for fraction in fractions:
        print(f"\nRunning isolated Kandidat 1 Bezier baseline fraction {fraction}%")
        model.DATA_DIR = str(pipeline.data_dir_a)
        model.CACHE_DIR = str(pipeline.cache_dir_a)
        model.DEVICE = "auto"
        model.TRAIN_FRACTION = fraction
        model.OUTPUT_DIR = str(pipeline.output_root_a / f"frac{fraction}")
        model.SEED = pipeline.seed
        model.BATCH_SIZE = pipeline.batch_size
        model.main(prepared_a)
        print(f"Isolated Kandidat 1 Bezier baseline output: {Path(model.OUTPUT_DIR)}")


if __name__ == "__main__":
    main()
