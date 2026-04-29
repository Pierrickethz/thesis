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
    ddm_checkpoint_dir = ensure_dir(variant_checkpoint_root / "checkpoint_ddm")

    model_mod.OUTPUT_DIR = str(variant_output_dir / "model_run")
    model_mod.LOADING_AE = bool(load_existing)
    model_mod.LOADING_DDM = bool(load_existing)
    model_mod.DDM_USE_THICKNESS_SAMPLE_WEIGHTING = bool(variant.use_weighting)
    latent_n_dim = _infer_model_a_latent_n_dim(model_mod)
    model_mod.UNET_CFG = dict(model_mod.UNET_CFG)
    model_mod.UNET_CFG["N_dim"] = int(latent_n_dim)
    if int(latent_n_dim) % 2 == 1:
        model_mod.UNET_CFG["down_channels"] = [32, 64]
        model_mod.UNET_CFG["middle_channel"] = 64
        model_mod.UNET_CFG["up_channels"] = [64, 32]
    model_mod.AE_CHECKPOINT_DIR = ae_checkpoint_dir
    model_mod.DDM_CHECKPOINT_DIR = ddm_checkpoint_dir
    model_mod.AE_STATE_PATH = ae_checkpoint_dir / "ae_state_dict.pt"
    model_mod.AE_STATS_PATH = ae_checkpoint_dir / "ae_stats.pt"
    model_mod.DDM_STATE_PATH = ddm_checkpoint_dir / "ddm_unet_state_dict.pt"
    model_mod.DDM_STATS_PATH = ddm_checkpoint_dir / "ddm_stats.pt"

    return {
        "variant_output_dir": variant_output_dir,
        "variant_checkpoint_root": variant_checkpoint_root,
        "ae_checkpoint_dir": ae_checkpoint_dir,
        "ddm_checkpoint_dir": ddm_checkpoint_dir,
        "latent_n_dim": int(latent_n_dim),
    }


def _infer_model_a_latent_n_dim(model_mod) -> int:
    if bool(getattr(model_mod, "AE_UNRESTRICTED", False)):
        return int(model_mod.AE_N_CONTROL_POINTS)

    tip_strategy = getattr(model_mod, "AE_TIP_STRATEGY", "soft")
    if tip_strategy == "hard":
        restricted_free_cp = 6
    else:
        restricted_free_cp = 3
    return int(model_mod.AE_N_CONTROL_POINTS - restricted_free_cp)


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
    model_mod.main(prepared)
    return prepared, paths


def load_trained_model_a_components(variant: VariantSpec):
    pipeline_mod, model_mod, prepared = load_prepared_model_a_data()
    paths = configure_model_a_variant(model_mod, variant, load_existing=True)
    device = get_device()
    model_mod.set_seed(pipeline_mod.seed)

    bae_model = model_mod.build_ae().to(device)
    unet = model_mod.build_unet().to(device)
    sampler = model_mod.build_sampler()

    if not model_mod.AE_STATE_PATH.exists():
        raise FileNotFoundError(f"AE checkpoint not found for {variant.name}: {model_mod.AE_STATE_PATH}")
    if not model_mod.DDM_STATE_PATH.exists():
        raise FileNotFoundError(f"DDM checkpoint not found for {variant.name}: {model_mod.DDM_STATE_PATH}")

    bae_model.load_state_dict(torch.load(model_mod.AE_STATE_PATH, map_location=device, weights_only=False))
    unet.load_state_dict(torch.load(model_mod.DDM_STATE_PATH, map_location=device, weights_only=False))
    bae_model.eval()
    unet.eval()
    return pipeline_mod, model_mod, prepared, paths, device, bae_model, unet, sampler


def generate_all_test_airfoils(variant: VariantSpec):
    _, model_mod, prepared, paths, device, bae_model, unet, sampler = load_trained_model_a_components(variant)
    c_scaled = model_mod.normalize_with_stats(prepared["c_test_np"], model_mod.PARAMS_MEAN_STD)

    with torch.no_grad():
        old_auto_batch = getattr(bae_model, "auto_batch", False)
        bae_model.change_auto_batch(True)
        init_t = torch.from_numpy(np.asarray(prepared["init_airfoils_test_np"], dtype=np.float32)).to(device)
        target_t = torch.from_numpy(np.asarray(prepared["target_airfoils_test_np"], dtype=np.float32)).to(device)
        c_t = torch.from_numpy(c_scaled).to(device)
        alpha_t = torch.from_numpy(np.asarray(prepared["alpha_test_np"], dtype=np.float32).reshape(-1, 1)).to(device)
        init_latent = bae_model.encode(init_t, z_ae_mode=True, scale_input=True)
        noise_x = torch.randn((target_t.shape[0],) + tuple(init_latent.shape[1:]), device=device, dtype=init_latent.dtype)
        noise_alpha = torch.randn_like(alpha_t)
        gen_latent, alpha_scaled = sampler.sample_airfoil(unet, noise_x, noise_alpha, c_t, init_latent, T=sampler.T)
        gen_xy, _, _ = bae_model.decode_z(gen_latent, z_ae_mode=True, denormalize_output=True, normalized_data=False)
        bae_model.change_auto_batch(old_auto_batch)
        alpha_pred = model_mod.denormalize_tensor_with_stats(alpha_scaled, model_mod.AOAS_MEAN_STD)

    gen_xy_np = gen_xy.detach().cpu().numpy().astype(np.float32)
    target_xy_np = np.asarray(prepared["target_airfoils_test_np"], dtype=np.float32)

    renorm_gen = []
    renorm_target = []
    valid_case_nums = []
    valid_alpha_true = []
    valid_alpha_pred = []
    for idx, (gen_i, target_i) in enumerate(zip(gen_xy_np, target_xy_np)):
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
        valid_alpha_true.append(float(prepared["alpha_test_np"][idx, 0]))
        valid_alpha_pred.append(float(alpha_pred[idx, 0].detach().cpu().item()))

    if not renorm_gen:
        raise RuntimeError(f"No valid generated test airfoils for {variant.name}.")

    return {
        "variant": variant,
        "paths": paths,
        "gen_xy": np.stack(renorm_gen, axis=0).astype(np.float32),
        "target_xy": np.stack(renorm_target, axis=0).astype(np.float32),
        "case_nums": np.asarray(valid_case_nums, dtype=np.int64),
        "alpha_true": np.asarray(valid_alpha_true, dtype=np.float32),
        "alpha_pred": np.asarray(valid_alpha_pred, dtype=np.float32),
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
        return np.nanmean(arr, axis=0)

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
