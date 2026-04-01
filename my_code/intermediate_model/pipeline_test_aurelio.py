from pathlib import Path

from models import model_aurelio as model_a
import pipeline_aurelio as base


fractions = [100]

AE_SWEEP_CONFIG = {
    "train_fraction": 100.0,
    "epochs": 269,
    "batch_size": 83,
    "lr": 0.00013927497644459897,
    "resolution": 64,
    "data_h": 64,
    "data_w": 64,
    "model_h": 64,
    "model_w": 64,
    "clamp": 0.04354117523088964,
    "pad_x_frac": 0.10084155936713508,
    "pad_y_frac": 0.0672240776363547,
    "near_zero_threshold": 0.014203394844385538,
    "near_zero_weight": 5.341493053925484,
    "latent_channels": 14,
    "latent_h": 8,
    "latent_w": 8,
    "channels": (15, 117, 241),
    "grad_clip": 4.650259781302238,
    "verbose_every": 10,
    "seed": 47457,
    "checkpoint_tag": "ae_data64x64_model64x64_lat8x8x14_ch15-117-241_lr1_39e-04_bs83_nz5_341_5sa55gvf",
}


def main():
    base.seed = AE_SWEEP_CONFIG["seed"]
    base.H = AE_SWEEP_CONFIG["data_h"]
    base.W = AE_SWEEP_CONFIG["data_w"]
    base.clamp = AE_SWEEP_CONFIG["clamp"]
    base.pad_x_frac = AE_SWEEP_CONFIG["pad_x_frac"]
    base.pad_y_frac = AE_SWEEP_CONFIG["pad_y_frac"]

    prepared_a = base.prepare_data_a()

    for fraction in fractions:
        print(f"\nRunning Model Aurelio fraction {fraction}%")
        model_a.DATA_DIR = str(base.data_dir_a)
        model_a.CACHE_DIR = str(base.cache_dir_a)
        model_a.TRAIN_FRACTION = AE_SWEEP_CONFIG["train_fraction"]
        model_a.OUTPUT_DIR = str(base.output_root_a / f"frac{fraction}")
        model_a.CHECKPOINT_DIR = None
        model_a.SEED = AE_SWEEP_CONFIG["seed"]
        model_a.BATCH_SIZE = base.batch_size
        model_a.EPOCHS = base.epochs_a
        model_a.LR = base.lr
        model_a.H = AE_SWEEP_CONFIG["model_h"]
        model_a.W = AE_SWEEP_CONFIG["model_w"]
        model_a.T = base.t_a
        model_a.CLAMP = AE_SWEEP_CONFIG["clamp"]
        model_a.PAD_X_FRAC = AE_SWEEP_CONFIG["pad_x_frac"]
        model_a.PAD_Y_FRAC = AE_SWEEP_CONFIG["pad_y_frac"]
        model_a.SDF_CACHE_CHUNK_SIZE = base.sdf_cache_chunk_size
        model_a.FORCE_TRAIN = base.force_train
        model_a.SAVE_TRAINING_PLOTS = False
        model_a.SAVE_DIFFUSION_PLOTS = True
        model_a.SAVE_AE_CHECKPOINT = False
        model_a.SAVE_DIFFUSION_CHECKPOINT = False
        model_a.SDF_AE_EPOCHS = AE_SWEEP_CONFIG["epochs"]
        model_a.SDF_AE_BATCH_SIZE = AE_SWEEP_CONFIG["batch_size"]
        model_a.SDF_AE_LR = AE_SWEEP_CONFIG["lr"]
        model_a.SDF_AE_NEAR_ZERO_THRESHOLD = AE_SWEEP_CONFIG["near_zero_threshold"]
        model_a.SDF_AE_NEAR_ZERO_WEIGHT = AE_SWEEP_CONFIG["near_zero_weight"]
        model_a.SDF_AE_LATENT_CHANNELS = AE_SWEEP_CONFIG["latent_channels"]
        model_a.SDF_AE_LATENT_H = AE_SWEEP_CONFIG["latent_h"]
        model_a.SDF_AE_LATENT_W = AE_SWEEP_CONFIG["latent_w"]
        model_a.SDF_AE_CHANNELS = AE_SWEEP_CONFIG["channels"]
        model_a.SDF_AE_GRAD_CLIP = AE_SWEEP_CONFIG["grad_clip"]
        model_a.SDF_AE_VERBOSE_EVERY = AE_SWEEP_CONFIG["verbose_every"]
        model_a.SDF_AE_CHECKPOINT_TAG = AE_SWEEP_CONFIG["checkpoint_tag"]
        print(
            f"Model Aurelio config: epochs={model_a.EPOCHS}, T={model_a.T}, H={model_a.H}, W={model_a.W}, "
            f"clamp={model_a.CLAMP}, checkpoint_dir={model_a.CHECKPOINT_DIR}, force_train={model_a.FORCE_TRAIN}"
        )
        print(
            "AE config: "
            f"epochs={model_a.SDF_AE_EPOCHS}, batch_size={model_a.SDF_AE_BATCH_SIZE}, lr={model_a.SDF_AE_LR}, "
            f"latent={model_a.SDF_AE_LATENT_H}x{model_a.SDF_AE_LATENT_W}x{model_a.SDF_AE_LATENT_CHANNELS}, "
            f"channels={model_a.SDF_AE_CHANNELS}, near_zero_weight={model_a.SDF_AE_NEAR_ZERO_WEIGHT}"
        )
        model_a.main(prepared_a)
        print(f"Model A plots saved to: {Path(model_a.OUTPUT_DIR) / 'plots'}")


if __name__ == "__main__":
    main()
