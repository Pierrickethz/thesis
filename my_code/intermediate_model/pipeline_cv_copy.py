import itertools
import json
from pathlib import Path

import pandas as pd

import pipeline_new_copy as base
from models import model_a_new_copy


repo_root = Path(__file__).resolve().parent.parent.parent
output_root_cv = repo_root / "outputs" / "model_a_copy_cv"
checkpoint_root_cv = repo_root / "checkpoints" / "model_a_copy_cv"

# Keep these aligned with the working copy pipeline by default.
fractions = [100]
seed = base.seed
batch_size = base.batch_size
H = base.H
W = base.W
clamp = base.clamp
pad_x_frac = base.pad_x_frac
pad_y_frac = base.pad_y_frac
cache_dir_a = base.cache_dir_a
data_dir_a = base.data_dir_a

# Edit these lists to expand or shrink the search space.
LR_VALUES = [3e-4, 1e-4]
END_X_VALUES = [1e-2, 8e-3]
T_VALUES = [120, 150, 250, 500]
EPOCH_VALUES = [160]

SAVE_DIFFUSION_PLOTS = True
SAVE_TRAINING_PLOTS = False
SAVE_AE_CHECKPOINT = False
SAVE_DIFFUSION_CHECKPOINT = False
FORCE_TRAIN = True


def _format_float_tag(value: float) -> str:
    return f"{value:.0e}".replace("-", "m").replace("+", "")


def build_run_name(fraction: int, lr: float, end_x: float, T: int, epochs: int) -> str:
    return (
        f"frac{fraction}_"
        f"t{T}_"
        f"e{epochs}_"
        f"lr{_format_float_tag(lr)}_"
        f"end{_format_float_tag(end_x)}"
    )


def load_json(path: Path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def main():
    output_root_cv.mkdir(parents=True, exist_ok=True)
    checkpoint_root_cv.mkdir(parents=True, exist_ok=True)

    prepared_a = base.prepare_data_a_new()

    results = []
    combos = list(itertools.product(fractions, LR_VALUES, END_X_VALUES, T_VALUES, EPOCH_VALUES))
    print(f"Running {len(combos)} Model A Copy combinations")

    for run_idx, (fraction, lr, end_x, T, epochs) in enumerate(combos, start=1):
        run_name = build_run_name(fraction, lr, end_x, T, epochs)
        run_output_dir = output_root_cv / run_name
        run_checkpoint_dir = checkpoint_root_cv / run_name

        print(
            f"\n[{run_idx}/{len(combos)}] "
            f"fraction={fraction} lr={lr} end_x={end_x} T={T} epochs={epochs}"
        )

        model_a_new_copy.DATA_DIR = str(data_dir_a)
        model_a_new_copy.CACHE_DIR = str(cache_dir_a)
        model_a_new_copy.TRAIN_FRACTION = fraction
        model_a_new_copy.OUTPUT_DIR = str(run_output_dir)
        model_a_new_copy.CHECKPOINT_DIR = str(run_checkpoint_dir)
        model_a_new_copy.SEED = seed
        model_a_new_copy.BATCH_SIZE = batch_size
        model_a_new_copy.EPOCHS = epochs
        model_a_new_copy.LR = lr
        model_a_new_copy.H = H
        model_a_new_copy.W = W
        model_a_new_copy.T = T
        model_a_new_copy.CLAMP = clamp
        model_a_new_copy.PAD_X_FRAC = pad_x_frac
        model_a_new_copy.PAD_Y_FRAC = pad_y_frac
        model_a_new_copy.FORCE_TRAIN = FORCE_TRAIN
        model_a_new_copy.SAVE_TRAINING_PLOTS = SAVE_TRAINING_PLOTS
        model_a_new_copy.SAVE_DIFFUSION_PLOTS = SAVE_DIFFUSION_PLOTS
        model_a_new_copy.SAVE_AE_CHECKPOINT = SAVE_AE_CHECKPOINT
        model_a_new_copy.SAVE_DIFFUSION_CHECKPOINT = SAVE_DIFFUSION_CHECKPOINT
        model_a_new_copy.MODEL_A_NEW_CHECKPOINT_TAG = (
            f"spatial16x16x4_t{T}_e{epochs}_lr{_format_float_tag(lr)}_end{_format_float_tag(end_x)}_cv"
        )
        model_a_new_copy.A_NEW_END_X = end_x

        try:
            model_a_new_copy.main(prepared_a)

            metrics_dir = run_output_dir / "metrics"
            generation_metrics = load_json(metrics_dir / "generation_metrics_a_new.json")
            test_metrics = load_json(metrics_dir / "test_noise_metrics_a_new.json")
            ae_metrics = load_json(metrics_dir / "sdf_ae_test_metrics_a_new.json")

            row = {
                "run_name": run_name,
                "fraction": fraction,
                "lr": lr,
                "end_x": end_x,
                "T": T,
                "epochs": epochs,
                "sdf_mse": generation_metrics.get("sdf_mse"),
                "sdf_mae": generation_metrics.get("sdf_mae"),
                "latent_mse": generation_metrics.get("latent_mse"),
                "aoa_rmse": generation_metrics.get("aoa_rmse"),
                "contour_extraction_success_rate": generation_metrics.get("contour_extraction_success_rate"),
                "test_total_loss": test_metrics.get("test_total_loss"),
                "ae_recon_mse": ae_metrics.get("recon_mse"),
                "output_dir": str(run_output_dir),
            }
            results.append(row)
            print(f"Completed {run_name} | sdf_mse={row['sdf_mse']}")
        except Exception as exc:
            row = {
                "run_name": run_name,
                "fraction": fraction,
                "lr": lr,
                "end_x": end_x,
                "T": T,
                "epochs": epochs,
                "error": str(exc),
                "output_dir": str(run_output_dir),
            }
            results.append(row)
            print(f"Failed {run_name}: {exc}")

    results_df = pd.DataFrame(results)
    results_df.to_csv(output_root_cv / "cv_results_model_a_copy.csv", index=False)
    with open(output_root_cv / "cv_results_model_a_copy.json", "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    valid_df = results_df.dropna(subset=["sdf_mse"]).sort_values("sdf_mse", ascending=True)
    if not valid_df.empty:
        best_row = valid_df.iloc[0].to_dict()
        with open(output_root_cv / "best_config_model_a_copy.json", "w", encoding="utf-8") as f:
            json.dump(best_row, f, indent=2)

        print("\nBest combination:")
        print(
            f"run={best_row['run_name']} | sdf_mse={best_row['sdf_mse']} | "
            f"lr={best_row['lr']} | end_x={best_row['end_x']} | T={best_row['T']} | epochs={best_row['epochs']}"
        )
        print(f"Best output directory: {best_row['output_dir']}")
    else:
        print("\nNo successful runs with sdf_mse were found.")


if __name__ == "__main__":
    main()
