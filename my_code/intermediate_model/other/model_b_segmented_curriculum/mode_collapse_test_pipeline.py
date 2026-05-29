from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import torch

try:
    if __package__:
        from . import model
        from . import pipeline
    else:
        raise ImportError
except Exception:
    import importlib.util
    import sys

    _THIS_DIR = Path(__file__).resolve().parent
    _PARENT = _THIS_DIR.parent
    if str(_PARENT) not in sys.path:
        sys.path.insert(0, str(_PARENT))

    model_spec = importlib.util.spec_from_file_location("model_b_segmented_curriculum_model", _THIS_DIR / "model.py")
    model = importlib.util.module_from_spec(model_spec)
    model_spec.loader.exec_module(model)

    pipeline_spec = importlib.util.spec_from_file_location("model_b_segmented_curriculum_pipeline", _THIS_DIR / "pipeline.py")
    pipeline = importlib.util.module_from_spec(pipeline_spec)
    pipeline_spec.loader.exec_module(pipeline)


FRACTION = 100
OUTPUT_SUBDIR = "condition_collapse_test"
TEST_BATCH_SIZE = 64
MAX_BATCHES = None
SEED = 42


def _mse_per_sample(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    diff = (a - b).reshape(a.shape[0], -1)
    return torch.mean(diff * diff, dim=1)


def _roll_rows(x: torch.Tensor) -> torch.Tensor:
    if x.shape[0] <= 1:
        return x.clone()
    return torch.roll(x, shifts=1, dims=0)


def _variant_tensors(c_true: torch.Tensor):
    global_dim = 4
    local_dim = c_true.shape[1] - global_dim
    zeros_all = torch.zeros_like(c_true)
    zeros_global = c_true.clone()
    zeros_global[:, :global_dim] = 0.0
    zeros_local = c_true.clone()
    if local_dim > 0:
        zeros_local[:, global_dim:] = 0.0

    shuffled_global = c_true.clone()
    shuffled_global[:, :global_dim] = _roll_rows(shuffled_global[:, :global_dim])

    shuffled_local = c_true.clone()
    if local_dim > 0:
        shuffled_local[:, global_dim:] = _roll_rows(shuffled_local[:, global_dim:])

    return {
        "zero_all": zeros_all,
        "zero_global": zeros_global,
        "zero_local": zeros_local,
        "shuffle_global": shuffled_global,
        "shuffle_local": shuffled_local,
    }


def _qualitative_label(ratio_value: float) -> str:
    if not np.isfinite(ratio_value):
        return "undefined"
    if ratio_value < 0.01:
        return "very_likely_condition_collapse"
    if ratio_value < 0.1:
        return "weak_condition_usage"
    return "meaningful_condition_usage"


def _collect_metrics(unet, sampler, split, norm_stats, device: str):
    delta_mean = torch.from_numpy(norm_stats["delta_mean"]).to(device)
    delta_scale = torch.from_numpy(norm_stats["delta_scale"]).to(device)
    alpha_mean = torch.from_numpy(norm_stats["alpha_mean"]).to(device).view(1, 1)
    alpha_scale = torch.from_numpy(norm_stats["alpha_scale"]).to(device).view(1, 1)
    local_mean = np.asarray(norm_stats["local_mean"], dtype=np.float32)
    local_std = np.asarray(norm_stats["local_std"], dtype=np.float32)

    c_true_np = model.build_condition_vector(split["c_curr"], split["local_curr"], local_mean, local_std)
    dataset = model.BezierStepLatentDataset(
        split["z_curr"],
        split["z_next"],
        c_true_np,
        np.zeros((len(split["z_curr"]), 0), dtype=np.float32),
        split["alpha_curr"],
        split["alpha_next"],
    )
    loader = torch.utils.data.DataLoader(dataset, batch_size=TEST_BATCH_SIZE, shuffle=False, drop_last=False)

    variant_stats = {}
    for name in ["zero_all", "zero_global", "zero_local", "shuffle_global", "shuffle_local"]:
        variant_stats[name] = {
            "condition_effect": [],
            "prediction_error": [],
            "ratio_vs_prediction": [],
            "noise_sensitivity": [],
            "ratio_vs_noise": [],
            "alpha_condition_effect": [],
            "alpha_prediction_error": [],
            "alpha_ratio_vs_prediction": [],
            "alpha_noise_sensitivity": [],
            "alpha_ratio_vs_noise": [],
        }

    unet.eval()
    batch_counter = 0
    with torch.no_grad():
        for z_curr, z_next, c_true, _, alpha_curr, alpha_next in loader:
            if MAX_BATCHES is not None and batch_counter >= int(MAX_BATCHES):
                break
            batch_counter += 1

            z_curr = z_curr.to(device).float()
            z_next = z_next.to(device).float()
            c_true = c_true.to(device).float()
            alpha_next = alpha_next.to(device).float()

            delta_true = model.normalize_delta(z_next - z_curr, delta_mean, delta_scale)
            alpha_next_norm = torch.clamp((alpha_next - alpha_mean) / alpha_scale, -1.0, 1.0)

            bs = z_curr.shape[0]
            t = torch.randint(0, sampler.T, (bs,), device=device).long()
            delta_noisy, delta_noise = sampler.schedule_x.forward_diffusion_sample(delta_true, t, device=device)
            alpha_noisy, alpha_noise = sampler.schedule_AoA.forward_diffusion_sample(alpha_next_norm, t, device=device)

            pred_true, alpha_pred_true = unet(delta_noisy, alpha_noisy.view(bs, 1), c_true, z_curr, t)
            prediction_error = _mse_per_sample(pred_true, delta_noise)
            alpha_prediction_error = _mse_per_sample(alpha_pred_true, alpha_noise.view(bs, 1))

            delta_noisy_alt, _ = sampler.schedule_x.forward_diffusion_sample(delta_true, t, device=device)
            alpha_noisy_alt, _ = sampler.schedule_AoA.forward_diffusion_sample(alpha_next_norm, t, device=device)
            pred_alt, alpha_pred_alt = unet(delta_noisy_alt, alpha_noisy_alt.view(bs, 1), c_true, z_curr, t)
            noise_sensitivity = _mse_per_sample(pred_true, pred_alt)
            alpha_noise_sensitivity = _mse_per_sample(alpha_pred_true, alpha_pred_alt)

            for variant_name, c_variant in _variant_tensors(c_true).items():
                pred_variant, alpha_pred_variant = unet(delta_noisy, alpha_noisy.view(bs, 1), c_variant, z_curr, t)
                condition_effect = _mse_per_sample(pred_true, pred_variant)
                alpha_condition_effect = _mse_per_sample(alpha_pred_true, alpha_pred_variant)

                ratio_vs_prediction = condition_effect / torch.clamp(prediction_error, min=1e-12)
                ratio_vs_noise = condition_effect / torch.clamp(noise_sensitivity, min=1e-12)
                alpha_ratio_vs_prediction = alpha_condition_effect / torch.clamp(alpha_prediction_error, min=1e-12)
                alpha_ratio_vs_noise = alpha_condition_effect / torch.clamp(alpha_noise_sensitivity, min=1e-12)

                stats = variant_stats[variant_name]
                stats["condition_effect"].append(condition_effect.detach().cpu().numpy())
                stats["prediction_error"].append(prediction_error.detach().cpu().numpy())
                stats["ratio_vs_prediction"].append(ratio_vs_prediction.detach().cpu().numpy())
                stats["noise_sensitivity"].append(noise_sensitivity.detach().cpu().numpy())
                stats["ratio_vs_noise"].append(ratio_vs_noise.detach().cpu().numpy())
                stats["alpha_condition_effect"].append(alpha_condition_effect.detach().cpu().numpy())
                stats["alpha_prediction_error"].append(alpha_prediction_error.detach().cpu().numpy())
                stats["alpha_ratio_vs_prediction"].append(alpha_ratio_vs_prediction.detach().cpu().numpy())
                stats["alpha_noise_sensitivity"].append(alpha_noise_sensitivity.detach().cpu().numpy())
                stats["alpha_ratio_vs_noise"].append(alpha_ratio_vs_noise.detach().cpu().numpy())

    summary = {
        "n_samples": int(len(split["z_curr"])),
        "evaluated_batches": int(batch_counter),
        "variants": {},
    }
    rows = []
    for variant_name, stats in variant_stats.items():
        variant_summary = {}
        for key, values in stats.items():
            if not values:
                arr = np.asarray([], dtype=np.float32)
            else:
                arr = np.concatenate([np.asarray(v, dtype=np.float32).reshape(-1) for v in values], axis=0)
            variant_summary[f"{key}_mean"] = float(np.mean(arr)) if arr.size else float("nan")
            variant_summary[f"{key}_median"] = float(np.median(arr)) if arr.size else float("nan")
        variant_summary["delta_condition_label"] = _qualitative_label(variant_summary["ratio_vs_prediction_mean"])
        variant_summary["alpha_condition_label"] = _qualitative_label(variant_summary["alpha_ratio_vs_prediction_mean"])
        summary["variants"][variant_name] = variant_summary
        rows.append({"variant": variant_name, **variant_summary})

    return summary, pd.DataFrame(rows)


def main():
    prepared = pipeline.prepare_data_b()
    model.DATA_DIR = str(pipeline.data_dir_b)
    model.TRAIN_FRACTION = FRACTION
    model.SEED = SEED
    model.set_seed(SEED)
    device = model.resolve_device()

    output_dir = model.ensure_dir(model.LOCAL_ROOT / "outputs" / f"frac{FRACTION}" / OUTPUT_SUBDIR)
    csv_dir = model.ensure_dir(output_dir / "csv")

    bae_model = model.build_ae(device)
    bae_model, ae_stats, ae_loaded_from_checkpoint = model.train_or_load_ae(
        bae_model,
        np.asarray(prepared["airfoils_train_np"], dtype=np.float32),
        np.asarray(prepared["airfoils_val_np"], dtype=np.float32),
        device,
    )

    train_split = model.build_latent_split(bae_model, prepared["train_trajectory"], device, filter_small_steps=True)
    test_split = model.build_latent_split(bae_model, prepared["test_trajectory"], device, filter_small_steps=False)

    delta_mean, delta_scale = model.compute_delta_normalization(train_split["z_curr"], train_split["z_next"])
    alpha_mean, alpha_scale = model.compute_alpha_normalization(train_split["alpha_curr"], train_split["alpha_next"])
    local_mean, local_std = model.compute_local_feature_normalization(train_split["local_curr"])
    norm_stats = {
        "delta_mean": delta_mean,
        "delta_scale": delta_scale,
        "alpha_mean": alpha_mean,
        "alpha_scale": alpha_scale,
        "local_mean": local_mean,
        "local_std": local_std,
    }

    unet = model.UNET(**model.UNET_CFG).to(device)
    sampler = model.BaselineSampler_AoA(**model.SAMPLER_CFG)
    if not model.DDM_STATE_PATH.exists():
        raise FileNotFoundError(f"DDM checkpoint missing: {model.DDM_STATE_PATH}")
    unet.load_state_dict(torch.load(model.DDM_STATE_PATH, map_location=device))
    unet.eval()

    summary, summary_df = _collect_metrics(unet, sampler, test_split, norm_stats, device)
    summary.update(
        {
            "model": model.MODEL_ALIAS,
            "test_kind": "condition_sensitivity",
            "ddm_checkpoint": str(model.DDM_STATE_PATH),
            "ae_checkpoint": str(model.AE_STATE_PATH),
            "loaded_ae_from_checkpoint": bool(ae_loaded_from_checkpoint),
            "local_segment_feature_names": list(model.LOCAL_SEGMENT_FEATURE_NAMES),
            "local_segment_feature_scales": model.LOCAL_SEGMENT_FEATURE_SCALES.tolist(),
            "condition_layout": {
                "global_dims": ["mach_curr", "reynolds_curr", "cl_target_curr", "min_area_curr"],
                "local_dims": list(model.LOCAL_SEGMENT_FEATURE_NAMES),
            },
        }
    )

    summary_df.to_csv(csv_dir / "condition_sensitivity_summary.csv", index=False)
    model.save_json(summary, output_dir / "condition_sensitivity_summary.json")
    model.save_json(model.format_metrics_for_readability(summary), output_dir / "condition_sensitivity_summary_readable.json")

    print(f"Condition sensitivity summary: {output_dir / 'condition_sensitivity_summary.json'}")
    print(summary_df.to_string(index=False))


if __name__ == "__main__":
    main()
