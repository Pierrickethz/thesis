from pathlib import Path

from models import model_a
import pipeline as base


fractions = [100]


def main():
    # Match the rare-frost-183 configuration end-to-end for Model A.
    base.batch_size = 128
    base.epochs_a = 160
    base.lr = 1.60807995560274e-3
    base.H = 32
    base.W = 32
    base.clamp = 0.10
    base.pad_x_frac = 0.02
    base.pad_y_frac = 0.05
    prepared_a = base.prepare_data_a()

    for fraction in fractions:
        print(f"\nRunning Model A fraction {fraction}%")
        model_a.DATA_DIR = str(base.data_dir_a)
        model_a.CACHE_DIR = str(base.cache_dir_a)
        model_a.TRAIN_FRACTION = fraction
        model_a.OUTPUT_DIR = str(base.output_root_a / f"frac{fraction}")
        model_a.CHECKPOINT_DIR = None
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
        model_a.SDF_AE_LATENT_H = 8
        model_a.SDF_AE_LATENT_W = 8
        model_a.SDF_AE_LATENT_CHANNELS = 8
        model_a.SDF_AE_CHANNELS = (64, 128, 256)
        model_a.SDF_AE_EPOCHS = 160
        model_a.SDF_AE_BATCH_SIZE = 128
        model_a.SDF_AE_LR = 1.60807995560274e-3
        model_a.SDF_AE_NEAR_ZERO_THRESHOLD = 0.001
        model_a.SDF_AE_NEAR_ZERO_WEIGHT = 8.0
        print(
            f"Model A config: epochs={model_a.EPOCHS}, T={model_a.T}, H={model_a.H}, W={model_a.W}, "
            f"clamp={model_a.CLAMP}, checkpoint_dir={model_a.CHECKPOINT_DIR}, force_train={model_a.FORCE_TRAIN}"
        )
        model_a.main(prepared_a)
        print(f"Model A plots saved to: {Path(model_a.OUTPUT_DIR) / 'plots'}")


if __name__ == "__main__":
    main()
