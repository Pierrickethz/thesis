import json
from pathlib import Path

from models import model_a
import pipeline as base


fractions = [100]


def load_json(path: Path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def save_json(obj, path: Path) -> None:
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2)


def flatten_dict(data, prefix: str = ""):
    flat = {}
    for key, value in data.items():
        flat_key = f"{prefix}{key}" if prefix else str(key)
        if isinstance(value, dict):
            flat.update(flatten_dict(value, prefix=f"{flat_key}_"))
        else:
            flat[flat_key] = value
    return flat


def build_model_a_compare_summary(output_dir: Path) -> dict:
    metrics_dir = output_dir / "metrics"
    test_noise = load_json(metrics_dir / "test_noise_metrics_a_new.json")
    generation = load_json(metrics_dir / "generation_metrics_a_new.json")
    ae_test = load_json(metrics_dir / "sdf_ae_test_metrics_a_new.json")

    summary = {
        "source": "model_a_copy_pipeline_test_a",
        "output_dir": str(output_dir),
        "metrics_dir": str(metrics_dir),
        **test_noise,
        **{f"ae_{k}": v for k, v in ae_test.items()},
        "test_sdf_mse": generation.get("sdf_mse"),
        "test_sdf_mae": generation.get("sdf_mae"),
        "test_latent_mse": generation.get("latent_mse"),
        "test_aoa_mae": generation.get("aoa_mae"),
        "test_aoa_rmse": generation.get("aoa_rmse"),
        "test_contour_extraction_success_rate": generation.get("contour_extraction_success_rate"),
        "test_generated_samples": generation.get("generated_samples"),
    }
    summary.update(flatten_dict(generation, prefix="test_block_"))
    return summary


def main():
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
        print(
            f"Model A config: epochs={model_a.EPOCHS}, T={model_a.T}, H={model_a.H}, W={model_a.W}, "
            f"clamp={model_a.CLAMP}, checkpoint_dir={model_a.CHECKPOINT_DIR}, force_train={model_a.FORCE_TRAIN}"
        )
        model_a.main(prepared_a)
        compare_summary = build_model_a_compare_summary(Path(model_a.OUTPUT_DIR))
        compare_summary_path = Path(model_a.OUTPUT_DIR) / "metrics" / "model_a_compare_summary.json"
        save_json(compare_summary, compare_summary_path)
        print(f"Model A compare summary saved to: {compare_summary_path}")
        print(f"Model A plots saved to: {Path(model_a.OUTPUT_DIR) / 'plots'}")


if __name__ == "__main__":
    main()
