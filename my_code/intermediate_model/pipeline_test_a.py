from pathlib import Path

from models import model_a_new
from pipeline import cache_dir_a, data_dir_a, prepare_data_a, repo_root, seed


def main():
    prepared_a = prepare_data_a()

    fraction = 100
    output_root = Path(repo_root) / "outputs" / "model_a_new"
    checkpoint_root = Path(repo_root) / "checkpoints" / "model_a_new"

    print(f"\nRunning Model A New fraction {fraction}%")
    model_a_new.DATA_DIR = str(data_dir_a)
    model_a_new.CACHE_DIR = str(cache_dir_a)
    model_a_new.TRAIN_FRACTION = fraction
    model_a_new.OUTPUT_DIR = str(output_root / f"frac{fraction}")
    model_a_new.CHECKPOINT_DIR = str(checkpoint_root / f"frac{fraction}")
    model_a_new.SEED = seed
    model_a_new.FORCE_TRAIN = True
    model_a_new.SAVE_AE_CHECKPOINT = False
    model_a_new.SAVE_DIFFUSION_CHECKPOINT = False
    model_a_new.SAVE_TRAINING_PLOTS = True
    model_a_new.SAVE_DIFFUSION_PLOTS = True

    print(
        "Model A New config: "
        f"epochs={model_a_new.EPOCHS}, "
        f"T={model_a_new.T}, "
        f"latent_bottleneck={model_a_new.SDF_AE_BOTTLENECK_DIM}, "
        f"latent_img_dim={model_a_new.SDF_AE_LATENT_IMG_DIM}"
    )
    model_a_new.main(prepared_a)


if __name__ == "__main__":
    main()
