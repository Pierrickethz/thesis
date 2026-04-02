import json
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
    "clamp": 0.1,
    "pad_x_frac": 0.05,
    "pad_y_frac": 0.10,
    "near_zero_threshold": 0.014203394844385538,
    "near_zero_weight": 5.341493053925484,
    "latent_channels": 14,
    "latent_h": 8,
    "latent_w": 8,
    "channels": (15, 117, 241),
    "grad_clip": 4.650259781302238,
    "verbose_every": 10,
    "seed": 47457,
    "checkpoint_tag": "ae_data64x64_model64x64_copyspec_lat8x8x14_ch15-117-241_lr1_39e-04_bs83_nz5_341_keep3",
}

COPY_REFERENCE_PATH = Path("/cluster/home/pdeboer/thesis/outputs/model_a/frac100/metrics/model_a_compare_summary.json")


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
        "source": "model_aurelio_pipeline_test_aurelio",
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


def build_reference_comparison(compare_summary: dict, reference_path: Path) -> dict:
    metrics = [
        "test_total_loss",
        "test_latent_noise_loss",
        "test_aoa_noise_loss",
        "ae_recon_mse",
        "ae_recon_mae",
        "test_sdf_mse",
        "test_sdf_mae",
        "test_latent_mse",
        "test_aoa_mae",
        "test_aoa_rmse",
        "test_contour_extraction_success_rate",
    ]
    if not reference_path.exists():
        return {
            "reference_path": str(reference_path),
            "reference_found": False,
            "metrics": {},
        }

    reference = load_json(reference_path)
    comparison = {
        "reference_path": str(reference_path),
        "reference_found": True,
        "metrics": {},
    }
    for metric in metrics:
        current = compare_summary.get(metric)
        reference_value = reference.get(metric)
        if current is None or reference_value is None:
            continue
        if metric.endswith("success_rate"):
            better = float(current) >= float(reference_value)
            delta = float(current) - float(reference_value)
        else:
            better = float(current) <= float(reference_value)
            delta = float(current) - float(reference_value)
        comparison["metrics"][metric] = {
            "current": current,
            "reference": reference_value,
            "delta": delta,
            "better_or_equal_than_copy": better,
        }
    return comparison


def build_diagnosis(compare_summary: dict) -> dict:
    findings = []

    test_total_loss = float(compare_summary.get("test_total_loss", float("nan")))
    test_latent_noise_loss = float(compare_summary.get("test_latent_noise_loss", float("nan")))
    test_aoa_noise_loss = float(compare_summary.get("test_aoa_noise_loss", float("nan")))
    test_latent_mse = float(compare_summary.get("test_latent_mse", float("nan")))
    test_sdf_mse = float(compare_summary.get("test_sdf_mse", float("nan")))
    test_aoa_corr = float(compare_summary.get("test_block_aoa_corr", float("nan")))
    test_aoa_bias = float(compare_summary.get("test_block_aoa_bias", float("nan")))
    contour_rate = float(compare_summary.get("test_contour_extraction_success_rate", float("nan")))
    thickness_x_gen = float(compare_summary.get("test_block_airfoil_statistics_generated_vs_true_x_max_thickness_generated", float("nan")))
    thickness_x_true = float(compare_summary.get("test_block_airfoil_statistics_generated_vs_true_x_max_thickness_true", float("nan")))
    mean_camber_gen = float(compare_summary.get("test_block_airfoil_statistics_generated_vs_true_mean_camber_generated", float("nan")))
    mean_camber_true = float(compare_summary.get("test_block_airfoil_statistics_generated_vs_true_mean_camber_true", float("nan")))

    if test_latent_noise_loss > 0.5 and test_latent_mse > 100.0:
        findings.append(
            "Latent diffusion is failing: latent noise loss stays high and generated latents are far from target latents."
        )
    if test_aoa_noise_loss > test_latent_noise_loss * 10.0:
        findings.append("AoA term dominates the diffusion loss; weight_alpha or alpha schedule may be too aggressive.")
    if abs(test_aoa_bias) > 1.0 and abs(test_aoa_corr) < 0.2:
        findings.append("AoA prediction is biased and weakly correlated; the model is not learning angle information reliably.")
    if contour_rate >= 0.95 and test_sdf_mse > 1e-2:
        findings.append("Contours are still extracted, but the generated SDFs are geometrically wrong rather than invalid.")
    if abs(thickness_x_gen - thickness_x_true) > 0.15:
        findings.append("Thickness peak is shifted strongly along x; the model likely preserves a contour but not the correct shape evolution.")
    if abs(mean_camber_gen - mean_camber_true) > 0.05:
        findings.append("Mean camber is far from the target; generated airfoils are biased in overall shape.")
    if not findings:
        findings.append("No obvious failure pattern detected from summary metrics alone.")

    suggestions = []
    if test_latent_mse > 100.0:
        suggestions.append("Reduce difficulty of latent diffusion first: try smaller T and/or gentler x-noise schedule.")
    if test_aoa_noise_loss > test_latent_noise_loss * 10.0 or abs(test_aoa_bias) > 1.0:
        suggestions.append("Lower weight_alpha or make alpha noise schedule milder before sweeping more broadly.")
    if test_sdf_mse > 1e-1 and contour_rate >= 0.95:
        suggestions.append("Inspect forward/reverse latent chains first; this looks more like poor denoising than contour extraction failure.")
    if abs(thickness_x_gen - thickness_x_true) > 0.15 or abs(mean_camber_gen - mean_camber_true) > 0.05:
        suggestions.append("Prioritize shape metrics over AoA and keep only runs with reasonable airfoil statistics.")
    if not suggestions:
        suggestions.append("Baseline looks usable; compare directly against copy and then decide what to sweep next.")

    return {
        "findings": findings,
        "suggestions": suggestions,
        "snapshot": {
            "test_total_loss": test_total_loss,
            "test_latent_noise_loss": test_latent_noise_loss,
            "test_aoa_noise_loss": test_aoa_noise_loss,
            "test_latent_mse": test_latent_mse,
            "test_sdf_mse": test_sdf_mse,
            "test_aoa_corr": test_aoa_corr,
            "test_aoa_bias": test_aoa_bias,
            "test_contour_extraction_success_rate": contour_rate,
        },
    }


def print_diagnosis(diagnosis: dict) -> None:
    print("Aurelio diagnosis:")
    for finding in diagnosis["findings"]:
        print(f"- finding: {finding}")
    for suggestion in diagnosis["suggestions"]:
        print(f"- next: {suggestion}")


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
        model_a.CHECKPOINT_DIR = str(base.checkpoint_root_a)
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
            f"clamp={model_a.CLAMP}, pad_x={model_a.PAD_X_FRAC}, pad_y={model_a.PAD_Y_FRAC}, "
            f"checkpoint_dir={model_a.CHECKPOINT_DIR}, force_train={model_a.FORCE_TRAIN}"
        )
        print(
            "AE config: "
            f"epochs={model_a.SDF_AE_EPOCHS}, batch_size={model_a.SDF_AE_BATCH_SIZE}, lr={model_a.SDF_AE_LR}, "
            f"latent={model_a.SDF_AE_LATENT_H}x{model_a.SDF_AE_LATENT_W}x{model_a.SDF_AE_LATENT_CHANNELS}, "
            f"channels={model_a.SDF_AE_CHANNELS}, near_zero_weight={model_a.SDF_AE_NEAR_ZERO_WEIGHT}, "
            f"checkpoint_tag={model_a.SDF_AE_CHECKPOINT_TAG}"
        )
        model_a.main(prepared_a)

        output_dir = Path(model_a.OUTPUT_DIR)
        metrics_dir = output_dir / "metrics"
        compare_summary = build_model_a_compare_summary(output_dir)
        reference_comparison = build_reference_comparison(compare_summary, COPY_REFERENCE_PATH)
        diagnosis = build_diagnosis(compare_summary)

        compare_summary_path = metrics_dir / "model_aurelio_compare_summary.json"
        reference_path = metrics_dir / "model_aurelio_vs_copy.json"
        diagnosis_path = metrics_dir / "model_aurelio_diagnosis.json"

        save_json(compare_summary, compare_summary_path)
        save_json(reference_comparison, reference_path)
        save_json(diagnosis, diagnosis_path)

        print(f"Model Aurelio compare summary saved to: {compare_summary_path}")
        print(f"Model Aurelio vs copy saved to: {reference_path}")
        print(f"Model Aurelio diagnosis saved to: {diagnosis_path}")
        print_diagnosis(diagnosis)
        print(f"Model Aurelio plots saved to: {output_dir / 'plots'}")


if __name__ == "__main__":
    main()
