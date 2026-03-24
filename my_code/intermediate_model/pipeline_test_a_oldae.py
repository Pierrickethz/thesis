from pathlib import Path

from models import model_a_oldae
from pipeline import cache_dir_a, data_dir_a, prepare_data_a, repo_root, seed


def main():
    prepared_a = prepare_data_a()

    fraction = 100
    output_root = Path(repo_root) / "outputs" / "model_a_oldae"
    checkpoint_root = Path(repo_root) / "checkpoints" / "model_a_oldae"

    print(f"\nRunning Model A OldAE fraction {fraction}%")
    model_a_oldae.DATA_DIR = str(data_dir_a)
    model_a_oldae.CACHE_DIR = str(cache_dir_a)
    model_a_oldae.TRAIN_FRACTION = fraction
    model_a_oldae.OUTPUT_DIR = str(output_root / f"frac{fraction}")
    model_a_oldae.CHECKPOINT_DIR = str(checkpoint_root / f"frac{fraction}")
    model_a_oldae.SEED = seed
    model_a_oldae.FORCE_TRAIN = True
    model_a_oldae.SAVE_AE_CHECKPOINT = False
    model_a_oldae.SAVE_DIFFUSION_CHECKPOINT = False
    model_a_oldae.SAVE_TRAINING_PLOTS = True
    model_a_oldae.SAVE_DIFFUSION_PLOTS = True

    print(
        "Model A OldAE config: "
        f"epochs={model_a_oldae.EPOCHS}, "
        f"T={model_a_oldae.T}, "
        f"bottleneck={model_a_oldae.SDF_AE_BOTTLENECK_DIM}, "
        f"N_dim={model_a_oldae.N_DIM}"
    )
    model_a_oldae.main(prepared_a)


if __name__ == "__main__":
    main()
