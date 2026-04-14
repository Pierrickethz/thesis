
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
        print(f"\nRunning strip-sdf isolated Kandidat 1 fraction {fraction}%")
        model.DATA_DIR = str(pipeline.data_dir_a)
        model.CACHE_DIR = str(pipeline.cache_dir_a)
        model.DEVICE = "cpu"
        model.TRAIN_FRACTION = fraction
        model.OUTPUT_DIR = str(pipeline.output_root_a / f"frac{fraction}")
        model.CHECKPOINT_DIR = str(Path(pipeline.repo_root) / "my_code" / "checkpoints" / "model_kandidat1_1_strip_sdf")
        model.SEED = pipeline.seed
        model.BATCH_SIZE = pipeline.batch_size
        model.N_STRIPS = pipeline.N_STRIPS
        model.EPOCHS = pipeline.epochs
        model.LR = pipeline.lr
        model.T = pipeline.t_a
        model.main(prepared_a)
        print(f"Strip-SDF isolated output: {Path(model.OUTPUT_DIR)}")

if __name__ == "__main__":
    main()
