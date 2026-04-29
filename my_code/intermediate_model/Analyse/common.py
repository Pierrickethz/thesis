from __future__ import annotations

import importlib
import sys
from dataclasses import dataclass
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch


INTERMEDIATE_ROOT = Path(__file__).resolve().parents[1]
THESIS_ROOT = Path(__file__).resolve().parents[3]
ANALYSE_ROOT = Path(__file__).resolve().parent
OUTPUT_ROOT = ANALYSE_ROOT / "outputs"
CHECKPOINT_ROOT = ANALYSE_ROOT / "checkpoints"
X_GRID_SIZE = 48
LE_X_THRESHOLD = 0.15


@dataclass(frozen=True)
class VariantSpec:
    name: str
    use_weighting: bool
    title: str


MODEL_A_BEFORE_WEIGHTING = VariantSpec(
    name="model_a_before_weighting",
    use_weighting=False,
    title="Model A Before Sample Weighting",
)
MODEL_A_WITH_WEIGHTING = VariantSpec(
    name="model_a_with_weighting",
    use_weighting=True,
    title="Model A With Sample Weighting",
)


def ensure_dir(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    return path


def _ensure_import_path() -> None:
    intermediate_root_str = str(INTERMEDIATE_ROOT)
    if intermediate_root_str not in sys.path:
        sys.path.insert(0, intermediate_root_str)


def import_model_a_modules():
    _ensure_import_path()
    pipeline_mod = importlib.import_module("model_a.pipeline")
    model_mod = importlib.import_module("model_a.model")
    metrics_mod = importlib.import_module("model_a.metrics")
    return pipeline_mod, model_mod, metrics_mod


def configure_model_a_variant(model_mod, variant: VariantSpec, load_existing: bool) -> dict:
    variant_output_dir = ensure_dir(OUTPUT_ROOT / variant.name)
    variant_checkpoint_root = ensure_dir(CHECKPOINT_ROOT / variant.name)
    ae_checkpoint_dir = ensure_dir(variant_checkpoint_root / "checkpoint_ae")

    model_mod.OUTPUT_DIR = str(variant_output_dir / "ae_analysis")
    model_mod.LOADING_AE = bool(load_existing)
    model_mod.LOADING_DDM = False
    model_mod.AE_EPOCHS = 2000
    model_mod.DDM_USE_THICKNESS_SAMPLE_WEIGHTING = bool(variant.use_weighting)
    model_mod.AE_CHECKPOINT_DIR = ae_checkpoint_dir
    model_mod.AE_STATE_PATH = ae_checkpoint_dir / "ae_state_dict.pt"
    model_mod.AE_STATS_PATH = ae_checkpoint_dir / "ae_stats.pt"

    return {
        "variant_output_dir": variant_output_dir,
        "variant_checkpoint_root": variant_checkpoint_root,
        "ae_checkpoint_dir": ae_checkpoint_dir,
        "ddm_checkpoint_dir": None,
    }


def get_device() -> str:
    return "cuda" if torch.cuda.is_available() else "cpu"


def load_prepared_model_a_data():
    pipeline_mod, model_mod, _ = import_model_a_modules()
    prepared = pipeline_mod.prepare_data_a()
    return pipeline_mod, model_mod, prepared


def run_model_a_variant(variant: VariantSpec, load_existing: bool = False):
    pipeline_mod, model_mod, prepared = load_prepared_model_a_data()
    paths = configure_model_a_variant(model_mod, variant, load_existing=load_existing)
    model_mod.DATA_DIR = str(pipeline_mod.data_dir_a)
    model_mod.TRAIN_FRACTION = 100
    model_mod.SEED = pipeline_mod.seed
    model_mod.BATCH_SIZE = pipeline_mod.batch_size
    run_ae_analysis_variant(model_mod, prepared, load_existing=load_existing)
    return prepared, paths


def load_trained_model_a_components(variant: VariantSpec):
    pipeline_mod, model_mod, prepared = load_prepared_model_a_data()
    paths = configure_model_a_variant(model_mod, variant, load_existing=True)
    device = get_device()
    model_mod.set_seed(pipeline_mod.seed)

    bae_model = model_mod.build_ae().to(device)

    if not model_mod.AE_STATE_PATH.exists():
        raise FileNotFoundError(f"AE checkpoint not found for {variant.name}: {model_mod.AE_STATE_PATH}")

    bae_model.load_state_dict(torch.load(model_mod.AE_STATE_PATH, map_location=device, weights_only=False))
    bae_model.eval()
    return pipeline_mod, model_mod, prepared, paths, device, bae_model


def train_or_load_ae_for_analysis(model_mod, bae_model, prepared: dict, device: str):
    if model_mod.LOADING_AE and model_mod.AE_STATE_PATH.exists() and model_mod.AE_STATS_PATH.exists():
        bae_model.load_state_dict(torch.load(model_mod.AE_STATE_PATH, map_location=device, weights_only=False))
        bae_model.eval()
        ae_stats = torch.load(model_mod.AE_STATS_PATH, map_location="cpu", weights_only=False)
        return bae_model, ae_stats, True

    ae_stats = model_mod.train_or_load_ae(
        bae_model,
        np.asarray(prepared["target_airfoils_train_np"], dtype=np.float32),
        np.asarray(prepared["target_airfoils_val_np"], dtype=np.float32),
        device=device,
    )[1]
    return bae_model, ae_stats, False


def run_ae_analysis_variant(model_mod, prepared: dict, load_existing: bool = False):
    device = get_device()
    model_mod.set_seed(int(getattr(model_mod, "SEED", 42)))
    bae_model = model_mod.build_ae().to(device)
    bae_model, ae_stats, _ = train_or_load_ae_for_analysis(model_mod, bae_model, prepared, device)

    output_dir = ensure_dir(Path(model_mod.OUTPUT_DIR))
    metrics_dir = ensure_dir(output_dir / "metrics")
    csv_dir = ensure_dir(metrics_dir / "csv")

    train_metrics = model_mod.evaluate_bezier_autoencoder(bae_model, np.asarray(prepared["target_airfoils_train_np"], dtype=np.float32), device=device)
    val_metrics = model_mod.evaluate_bezier_autoencoder(bae_model, np.asarray(prepared["target_airfoils_val_np"], dtype=np.float32), device=device)
    test_metrics = model_mod.evaluate_bezier_autoencoder(bae_model, np.asarray(prepared["target_airfoils_test_np"], dtype=np.float32), device=device)

    ae_train_loss = list(model_mod.as_list(ae_stats.get("train_loss", [])))
    ae_test_loss = list(model_mod.as_list(ae_stats.get("test_loss", [])))
    ae_train_epochs = [int(i * model_mod.AE_STAT_INTERVAL) for i in range(len(ae_train_loss))]
    ae_test_epochs = [int(i * model_mod.AE_STAT_INTERVAL) for i in range(len(ae_test_loss))]

    if ae_train_loss:
        model_mod.save_loss_csv(csv_dir / "train_loss_ae.csv", ae_train_epochs, ae_train_loss)
    if ae_test_loss:
        model_mod.save_loss_csv(csv_dir / "test_loss_ae.csv", ae_test_epochs, ae_test_loss)

    summary = {
        "AE": {
            "test_metrics": test_metrics,
            "val_metrics": val_metrics,
            "train_metrics": train_metrics,
            "history": {
                "trained_from_scratch": not load_existing,
                "ae_epochs": int(model_mod.AE_EPOCHS),
                "ae_batch_size": int(model_mod.AE_BATCH_SIZE),
                "cp_layers": list(model_mod.AE_CP_LAYERS),
                "w_layers": list(model_mod.AE_W_LAYERS),
                "loaded_from_checkpoint": bool(load_existing),
                "train_loss_csv": "csv/train_loss_ae.csv",
                "test_loss_csv": "csv/test_loss_ae.csv",
            },
        }
    }
    with open(metrics_dir / "metrics_summary.json", "w", encoding="utf-8") as f:
        import json
        json.dump(summary, f, indent=2)
    return summary


def generate_all_test_airfoils(variant: VariantSpec):
    _, model_mod, prepared, paths, device, bae_model = load_trained_model_a_components(variant)
    with torch.no_grad():
        old_auto_batch = getattr(bae_model, "auto_batch", False)
        bae_model.change_auto_batch(True)
        target_t = torch.from_numpy(np.asarray(prepared["target_airfoils_test_np"], dtype=np.float32)).to(device)
        target_norm = torch.from_numpy(model_mod.normalize_xy(np.asarray(prepared["target_airfoils_test_np"], dtype=np.float32))).to(device)
        recon_xy_norm, _, _, _, _ = bae_model.forward(target_norm)
        bae_model.change_auto_batch(old_auto_batch)

    recon_xy_np = recon_xy_norm.detach().cpu().numpy().astype(np.float32)
    recon_xy_np[:, 0, :] = recon_xy_np[:, 0, :] / float(model_mod.AE_X_SCALER[1]) + float(model_mod.AE_X_SCALER[0])
    recon_xy_np[:, 1, :] = recon_xy_np[:, 1, :] / float(model_mod.AE_Y_SCALER[1]) + float(model_mod.AE_Y_SCALER[0])
    target_xy_np = np.asarray(prepared["target_airfoils_test_np"], dtype=np.float32)

    renorm_gen = []
    renorm_target = []
    valid_case_nums = []
    for idx, (gen_i, target_i) in enumerate(zip(recon_xy_np, target_xy_np)):
        gen_r = model_mod.renorm_airfoil(gen_i)
        target_r = model_mod.renorm_airfoil(target_i)
        if gen_r is None or target_r is None:
            continue
        if np.asarray(gen_r).shape != np.asarray(target_r).shape:
            continue
        if not np.all(np.isfinite(gen_r)) or not np.all(np.isfinite(target_r)):
            continue
        renorm_gen.append(np.asarray(gen_r, dtype=np.float32))
        renorm_target.append(np.asarray(target_r, dtype=np.float32))
        valid_case_nums.append(int(prepared["case_nums_test_np"][idx]))

    if not renorm_gen:
        raise RuntimeError(f"No valid generated test airfoils for {variant.name}.")

    return {
        "variant": variant,
        "paths": paths,
        "gen_xy": np.stack(renorm_gen, axis=0).astype(np.float32),
        "target_xy": np.stack(renorm_target, axis=0).astype(np.float32),
        "case_nums": np.asarray(valid_case_nums, dtype=np.int64),
    }


def compute_x_profile_statistics(gen_xy_batch: np.ndarray, target_xy_batch: np.ndarray, metrics_mod):
    x_grid = np.linspace(0.0, 1.0, X_GRID_SIZE, dtype=np.float32)
    target_thickness_curves = []
    gen_thickness_curves = []
    thickness_error_curves = []
    leading_edge_error_curves = []
    xy_mse_curves = []

    for gen_xy, target_xy in zip(gen_xy_batch, target_xy_batch):
        split_gen = metrics_mod.split_upper_lower(gen_xy, x_min=0.0, x_max=1.0, n_grid=200)
        split_target = metrics_mod.split_upper_lower(target_xy, x_min=0.0, x_max=1.0, n_grid=200)
        if split_gen is None or split_target is None:
            continue

        xg, yug, ylg = split_gen
        xt, yut, ylt = split_target
        gen_upper = np.interp(x_grid, xg, yug).astype(np.float32)
        gen_lower = np.interp(x_grid, xg, ylg).astype(np.float32)
        target_upper = np.interp(x_grid, xt, yut).astype(np.float32)
        target_lower = np.interp(x_grid, xt, ylt).astype(np.float32)

        target_thickness = target_upper - target_lower
        gen_thickness = gen_upper - gen_lower
        thickness_error = np.abs(gen_thickness - target_thickness)
        contour_abs_error = 0.5 * (np.abs(gen_upper - target_upper) + np.abs(gen_lower - target_lower))
        xy_mse_x = 0.5 * ((gen_upper - target_upper) ** 2 + (gen_lower - target_lower) ** 2)
        le_error = np.where(x_grid <= LE_X_THRESHOLD, contour_abs_error, np.nan).astype(np.float32)

        target_thickness_curves.append(target_thickness)
        gen_thickness_curves.append(gen_thickness)
        thickness_error_curves.append(thickness_error)
        leading_edge_error_curves.append(le_error)
        xy_mse_curves.append(xy_mse_x)

    if not target_thickness_curves:
        raise RuntimeError("No valid x-profile curves could be computed.")

    def _stack_mean(curves):
        arr = np.stack(curves, axis=0).astype(np.float32)
        valid_counts = np.sum(np.isfinite(arr), axis=0)
        sums = np.nansum(arr, axis=0)
        out = np.full(arr.shape[1], np.nan, dtype=np.float32)
        mask = valid_counts > 0
        out[mask] = (sums[mask] / valid_counts[mask]).astype(np.float32)
        return out

    return pd.DataFrame(
        {
            "x": x_grid,
            "target_thickness_mean": _stack_mean(target_thickness_curves),
            "generated_thickness_mean": _stack_mean(gen_thickness_curves),
            "thickness_error_mean": _stack_mean(thickness_error_curves),
            "leading_edge_error_mean": _stack_mean(leading_edge_error_curves),
            "xy_mse_x_mean": _stack_mean(xy_mse_curves),
        }
    )


def _bar_width(x_vals: np.ndarray, n_series: int) -> float:
    if len(x_vals) < 2:
        return 0.02
    dx = float(np.min(np.diff(x_vals)))
    return 0.8 * dx / max(n_series, 1)


def plot_variant_profile_bars(profile_df: pd.DataFrame, title: str, output_path: Path) -> None:
    x = profile_df["x"].to_numpy(dtype=np.float32)
    width_3 = _bar_width(x, 3)
    width_2 = _bar_width(x, 2)

    fig, axes = plt.subplots(2, 2, figsize=(18, 10), constrained_layout=True)
    fig.suptitle(title)

    axes[0, 0].bar(x - width_3, profile_df["target_thickness_mean"], width=width_3, label="target mean", alpha=0.9)
    axes[0, 0].bar(x, profile_df["generated_thickness_mean"], width=width_3, label="generated mean", alpha=0.85)
    axes[0, 0].set_title("Thickness(x) Mean")
    axes[0, 0].set_xlabel("x")
    axes[0, 0].set_ylabel("thickness")
    axes[0, 0].legend()

    axes[0, 1].bar(x, profile_df["thickness_error_mean"], width=width_2, color="#d95f02", alpha=0.85)
    axes[0, 1].set_title("Thickness Error(x) Mean")
    axes[0, 1].set_xlabel("x")
    axes[0, 1].set_ylabel("abs thickness error")

    axes[1, 0].bar(x, np.nan_to_num(profile_df["leading_edge_error_mean"], nan=0.0), width=width_2, color="#7570b3", alpha=0.85)
    axes[1, 0].axvline(LE_X_THRESHOLD, color="black", linestyle="--", linewidth=1.0, label=f"LE threshold={LE_X_THRESHOLD:.2f}")
    axes[1, 0].set_title("Leading-Edge Error(x) Mean")
    axes[1, 0].set_xlabel("x")
    axes[1, 0].set_ylabel("mean |Δy|")
    axes[1, 0].legend()

    axes[1, 1].bar(x, profile_df["xy_mse_x_mean"], width=width_2, color="#1b9e77", alpha=0.85)
    axes[1, 1].set_title("XY MSE(x) Mean")
    axes[1, 1].set_xlabel("x")
    axes[1, 1].set_ylabel("mse")

    for ax in axes.flat:
        ax.set_xlim(0.0, 1.0)
        ax.grid(axis="y", alpha=0.2)

    ensure_dir(output_path.parent)
    fig.savefig(output_path, dpi=200)
    plt.close(fig)


def plot_comparison_profile_bars(before_df: pd.DataFrame, weighted_df: pd.DataFrame, output_path: Path) -> None:
    x = before_df["x"].to_numpy(dtype=np.float32)
    width_3 = _bar_width(x, 3)
    width_2 = _bar_width(x, 2)

    fig, axes = plt.subplots(2, 2, figsize=(18, 10), constrained_layout=True)
    fig.suptitle("Model A Sample-Weighting Comparison")

    axes[0, 0].bar(x - width_3, before_df["target_thickness_mean"], width=width_3, label="target mean", alpha=0.85)
    axes[0, 0].bar(x, before_df["generated_thickness_mean"], width=width_3, label="before weighting", alpha=0.8)
    axes[0, 0].bar(x + width_3, weighted_df["generated_thickness_mean"], width=width_3, label="with weighting", alpha=0.8)
    axes[0, 0].set_title("Thickness(x) Mean")
    axes[0, 0].set_xlabel("x")
    axes[0, 0].set_ylabel("thickness")
    axes[0, 0].legend()

    axes[0, 1].bar(x - width_2 / 2.0, before_df["thickness_error_mean"], width=width_2, label="before weighting", alpha=0.8)
    axes[0, 1].bar(x + width_2 / 2.0, weighted_df["thickness_error_mean"], width=width_2, label="with weighting", alpha=0.8)
    axes[0, 1].set_title("Thickness Error(x) Mean")
    axes[0, 1].set_xlabel("x")
    axes[0, 1].set_ylabel("abs thickness error")
    axes[0, 1].legend()

    axes[1, 0].bar(x - width_2 / 2.0, np.nan_to_num(before_df["leading_edge_error_mean"], nan=0.0), width=width_2, label="before weighting", alpha=0.8)
    axes[1, 0].bar(x + width_2 / 2.0, np.nan_to_num(weighted_df["leading_edge_error_mean"], nan=0.0), width=width_2, label="with weighting", alpha=0.8)
    axes[1, 0].axvline(LE_X_THRESHOLD, color="black", linestyle="--", linewidth=1.0, label=f"LE threshold={LE_X_THRESHOLD:.2f}")
    axes[1, 0].set_title("Leading-Edge Error(x) Mean")
    axes[1, 0].set_xlabel("x")
    axes[1, 0].set_ylabel("mean |Δy|")
    axes[1, 0].legend()

    axes[1, 1].bar(x - width_2 / 2.0, before_df["xy_mse_x_mean"], width=width_2, label="before weighting", alpha=0.8)
    axes[1, 1].bar(x + width_2 / 2.0, weighted_df["xy_mse_x_mean"], width=width_2, label="with weighting", alpha=0.8)
    axes[1, 1].set_title("XY MSE(x) Mean")
    axes[1, 1].set_xlabel("x")
    axes[1, 1].set_ylabel("mse")
    axes[1, 1].legend()

    for ax in axes.flat:
        ax.set_xlim(0.0, 1.0)
        ax.grid(axis="y", alpha=0.2)

    ensure_dir(output_path.parent)
    fig.savefig(output_path, dpi=200)
    plt.close(fig)


def save_variant_profile_outputs(variant: VariantSpec) -> Path:
    _, _, metrics_mod = import_model_a_modules()
    generated = generate_all_test_airfoils(variant)
    profile_df = compute_x_profile_statistics(generated["gen_xy"], generated["target_xy"], metrics_mod)
    variant_output_dir = ensure_dir(OUTPUT_ROOT / variant.name / "profile_analysis")
    profile_csv = variant_output_dir / "x_profile_metrics.csv"
    profile_df.to_csv(profile_csv, index=False)
    plot_variant_profile_bars(profile_df, variant.title, variant_output_dir / "x_profile_bars.png")
    return profile_csv
