from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch


THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

from main_bezier import model as model_a
from main_bezier import pipeline as pipeline_a
from main_bezier.metrics import renorm_airfoil
from main_bezier_model_b import model as model_b
from main_bezier_model_b import pipeline as pipeline_b


OUTPUT_DIR = THIS_DIR / "main_bezier_model_comparison" / "outputs"


def resolve_device() -> str:
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"


def direct_xy_metrics(gen_xy, target_xy):
    gen_r = renorm_airfoil(gen_xy)
    target_r = renorm_airfoil(target_xy)
    if gen_r is None or target_r is None or gen_r.shape != target_r.shape:
        return float("nan"), float("nan"), float("nan")
    diff = gen_r - target_r
    mse = float(np.mean(diff**2))
    mae = float(np.mean(np.abs(diff)))
    rmse = float(np.sqrt(mse))
    return mse, mae, rmse


def subset_by_indices(arr, indices):
    return np.asarray(arr)[np.asarray(indices, dtype=np.int64)]


def subset_b_trajectory(trajectory, indices):
    indices = np.asarray(indices, dtype=np.int64)
    out = {}
    n_cases = len(trajectory["case_nums_np"])
    for key, value in trajectory.items():
        if isinstance(value, list) and key.startswith("case_"):
            out[key] = [value[int(i)] for i in indices]
        elif hasattr(value, "__len__") and len(value) == n_cases and key.startswith("case_"):
            out[key] = np.asarray(value)[indices]
        else:
            out[key] = value
    return out


def load_model_a(prepared_a, device):
    model_a.LOADING_AE = True
    model_a.LOADING_DDM = True
    model_a.TRAIN_FRACTION = 100
    model_a.SEED = 42
    model_a.set_seed(model_a.SEED)

    bae = model_a.build_ae()
    bae, _, ae_loaded = model_a.train_or_load_ae(
        bae,
        prepared_a["target_airfoils_train_np"],
        prepared_a["target_airfoils_test_np"],
        device=device,
    )
    unet, sampler, _, loaded = model_a.train_or_load_ddm(
        bae_model=bae,
        init_train_np=prepared_a["init_airfoils_train_np"],
        target_train_np=prepared_a["target_airfoils_train_np"],
        c_train_np=prepared_a["c_train_np"],
        alpha_train_np=prepared_a["alpha_train_np"],
        init_test_np=prepared_a["init_airfoils_test_np"],
        target_test_np=prepared_a["target_airfoils_test_np"],
        c_test_np=prepared_a["c_test_np"],
        alpha_test_np=prepared_a["alpha_test_np"],
        device=device,
        ae_loaded_from_checkpoint=ae_loaded,
    )
    if not loaded:
        raise RuntimeError("Model A DDM was not loaded from checkpoint. Stop to avoid accidental retraining.")
    return bae, unet, sampler


def generate_model_a(bae, unet, sampler, init_xy, target_xy, c_np, alpha_true_np, device):
    param_scaler = model_a.scaler(model_a.PARAMS_MEAN_STD)
    alpha_scaler = model_a.scaler(model_a.AOAS_MEAN_STD)
    c_scaled = param_scaler.transform(np.asarray(c_np, dtype=np.float32)).astype(np.float32)

    with torch.no_grad():
        old_auto_batch = getattr(bae, "auto_batch", False)
        bae.change_auto_batch(True)
        init_t = torch.from_numpy(np.asarray(init_xy, dtype=np.float32)).to(device)
        target_t = torch.from_numpy(np.asarray(target_xy, dtype=np.float32)).to(device)
        c_t = torch.from_numpy(c_scaled).to(device)
        alpha_t = torch.from_numpy(np.asarray(alpha_true_np, dtype=np.float32).reshape(-1, 1)).to(device)
        init_latent = bae.encode(init_t, z_ae_mode=True, scale_input=True)
        target_latent = bae.encode(target_t, z_ae_mode=True, scale_input=True)
        noise_x = torch.randn_like(target_latent)
        noise_alpha = torch.randn_like(alpha_t)
        gen_latent, alpha_scaled = sampler.sample_airfoil(unet, noise_x, noise_alpha, c_t, init_latent, T=sampler.T)
        gen_xy, _, _ = bae.decode_z(gen_latent, z_ae_mode=True, denormalize_output=True, normalized_data=False)
        bae.change_auto_batch(old_auto_batch)
        alpha_pred = alpha_scaler.inverse_transform(alpha_scaled)

    return (
        gen_xy.detach().cpu().numpy().astype(np.float32),
        gen_latent.detach().cpu().numpy().astype(np.float32),
        target_latent.detach().cpu().numpy().astype(np.float32),
        alpha_pred.detach().cpu().numpy().astype(np.float32).reshape(-1, 1),
    )


def load_model_b(bae, prepared_b, device):
    model_b.LOADING_DDM = True
    train_split = model_b.build_latent_split(bae, prepared_b["train_trajectory"], device, filter_small_steps=True)
    delta_mean, delta_scale = model_b.compute_delta_normalization(train_split["z_curr"], train_split["z_next"])
    alpha_mean, alpha_scale = model_b.compute_alpha_normalization(train_split["alpha_curr"], train_split["alpha_next"])
    norm_stats = {
        "delta_mean": delta_mean,
        "delta_scale": delta_scale,
        "alpha_mean": alpha_mean,
        "alpha_scale": alpha_scale,
    }
    unet = model_b.Unet_AoAInit(**model_b.UNET_CFG).to(device)
    if not model_b.DDM_STATE_PATH.exists():
        raise FileNotFoundError(f"Model B DDM checkpoint missing: {model_b.DDM_STATE_PATH}")
    print(f"Loading Model B DDM checkpoint: {model_b.DDM_STATE_PATH}")
    unet.load_state_dict(torch.load(model_b.DDM_STATE_PATH, map_location=device, weights_only=False))
    unet.eval()
    sampler = model_b.BaselineSampler_AoA(**model_b.SAMPLER_CFG)
    return unet, sampler, norm_stats


def main():
    device = resolve_device()
    model_a.set_seed(42)
    model_b.set_seed(42)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    prepared_a = pipeline_a.prepare_data_a()
    prepared_b = pipeline_b.prepare_data_b()

    case_a = np.asarray(prepared_a["case_nums_test_np"], dtype=np.int64)
    case_b = np.asarray(prepared_b["test_trajectory"]["case_nums_np"], dtype=np.int64)
    common_cases = np.asarray(sorted(set(case_a.tolist()).intersection(set(case_b.tolist()))), dtype=np.int64)
    if len(common_cases) == 0:
        raise RuntimeError("No common test case_num values found between Model A and Model B.")

    idx_a = [int(np.where(case_a == case_num)[0][0]) for case_num in common_cases]
    idx_b = [int(np.where(case_b == case_num)[0][0]) for case_num in common_cases]
    print(f"Comparing {len(common_cases)} common test cases.")

    bae, unet_a, sampler_a = load_model_a(prepared_a, device)
    unet_b, sampler_b, norm_stats_b = load_model_b(bae, prepared_b, device)

    init_a = subset_by_indices(prepared_a["init_airfoils_test_np"], idx_a)
    target_a = subset_by_indices(prepared_a["target_airfoils_test_np"], idx_a)
    c_a = subset_by_indices(prepared_a["c_test_np"], idx_a)
    alpha_a = subset_by_indices(prepared_a["alpha_test_np"], idx_a)
    model_a.set_seed(model_a.GENERATION_METRIC_SEED)
    gen_a_xy, gen_a_latent, target_a_latent, alpha_a_pred = generate_model_a(
        bae, unet_a, sampler_a, init_a, target_a, c_a, alpha_a, device
    )

    traj_b = subset_b_trajectory(prepared_b["test_trajectory"], idx_b)
    gen_b_xy, gen_b_latent, alpha_b_pred = model_b.rollout_cases(
        bae, unet_b, sampler_b, traj_b, norm_stats_b, device=device, seed=42
    )
    target_b = np.asarray(traj_b["case_final_airfoils_np"], dtype=np.float32)
    target_b_latent = model_b.encode_airfoils(bae, target_b, device=device)
    alpha_b_true = np.asarray(traj_b["case_final_alpha_np"], dtype=np.float32).reshape(-1, 1)

    rows = []
    for row_idx, case_num in enumerate(common_cases):
        a_mse, a_mae, a_rmse = direct_xy_metrics(gen_a_xy[row_idx], target_a[row_idx])
        b_mse, b_mae, b_rmse = direct_xy_metrics(gen_b_xy[row_idx], target_b[row_idx])
        rows.append(
            {
                "case_num": int(case_num),
                "model_a_xy_mse": a_mse,
                "model_a_xy_mae": a_mae,
                "model_a_xy_rmse": a_rmse,
                "model_a_latent_mse": float(np.mean((gen_a_latent[row_idx] - target_a_latent[row_idx]) ** 2)),
                "model_a_aoa_true": float(np.asarray(alpha_a[row_idx]).reshape(-1)[0]),
                "model_a_aoa_pred": float(alpha_a_pred[row_idx, 0]),
                "model_a_aoa_abs_err": float(abs(alpha_a_pred[row_idx, 0] - np.asarray(alpha_a[row_idx]).reshape(-1)[0])),
                "model_b_xy_mse": b_mse,
                "model_b_xy_mae": b_mae,
                "model_b_xy_rmse": b_rmse,
                "model_b_latent_mse": float(np.mean((gen_b_latent[row_idx] - target_b_latent[row_idx]) ** 2)),
                "model_b_aoa_true": float(alpha_b_true[row_idx, 0]),
                "model_b_aoa_pred": float(alpha_b_pred[row_idx, 0]),
                "model_b_aoa_abs_err": float(abs(alpha_b_pred[row_idx, 0] - alpha_b_true[row_idx, 0])),
            }
        )

    df = pd.DataFrame(rows)
    csv_path = OUTPUT_DIR / "common_case_model_a_vs_model_b.csv"
    df.to_csv(csv_path, index=False)
    summary = {
        "n_common_cases": int(len(df)),
        "model_a_xy_mse_mean": float(df["model_a_xy_mse"].mean()),
        "model_b_xy_mse_mean": float(df["model_b_xy_mse"].mean()),
        "model_a_xy_mae_mean": float(df["model_a_xy_mae"].mean()),
        "model_b_xy_mae_mean": float(df["model_b_xy_mae"].mean()),
        "model_a_aoa_abs_err_mean": float(df["model_a_aoa_abs_err"].mean()),
        "model_b_aoa_abs_err_mean": float(df["model_b_aoa_abs_err"].mean()),
        "csv": str(csv_path),
    }
    with open(OUTPUT_DIR / "common_case_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
