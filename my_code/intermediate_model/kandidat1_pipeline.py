from pathlib import Path

import pipeline as base
from models import model_a_kandidat1 as model_a


fractions = [100]


def main():
    prepared_a = base.prepare_data_a()

    for fraction in fractions:
        print(f"\nRunning Kandidat 1 fraction {fraction}%")
        model_a.DATA_DIR = str(base.data_dir_a)
        model_a.CACHE_DIR = str(base.cache_dir_a)
        model_a.TRAIN_FRACTION = fraction
        model_a.OUTPUT_DIR = str(base.repo_root / "outputs" / "kandidat1_pipeline" / f"frac{fraction}")
        model_a.CHECKPOINT_DIR = str(base.repo_root / "checkpoints" / "kandidat1_pipeline")
        model_a.SEED = base.seed
        model_a.BATCH_SIZE = base.batch_size
        model_a.EPOCHS = base.epochs_a
        model_a.LR = base.lr
        model_a.H = base.H
        model_a.W = base.W
        model_a.T = base.t_a
        model_a.CLAMP = base.clamp
        model_a.PAD_X_FRAC = base.pad_x_frac
        model_a.PAD_Y_FRAC = base.pad_y_frac
        model_a.SDF_CACHE_CHUNK_SIZE = base.sdf_cache_chunk_size
        model_a.FORCE_TRAIN = base.force_train
        model_a.SAVE_TRAINING_PLOTS = False
        model_a.SAVE_DIFFUSION_PLOTS = True
        model_a.SAVE_AE_CHECKPOINT = False
        model_a.SAVE_DIFFUSION_CHECKPOINT = False
        print(
            f"Kandidat 1 config: epochs={model_a.EPOCHS}, T={model_a.T}, H={model_a.H}, W={model_a.W}, "
            f"checkpoint_dir={model_a.CHECKPOINT_DIR}, force_train={model_a.FORCE_TRAIN}"
        )
        model_a.main(prepared_a)
        print(f"Kandidat 1 plots saved to: {Path(model_a.OUTPUT_DIR) / 'plots'}")


if __name__ == "__main__":
    main()
