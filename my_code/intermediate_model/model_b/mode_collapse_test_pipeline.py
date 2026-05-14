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

    model_spec = importlib.util.spec_from_file_location("model_b_model", _THIS_DIR / "model.py")
    model = importlib.util.module_from_spec(model_spec)
    model_spec.loader.exec_module(model)

    pipeline_spec = importlib.util.spec_from_file_location("model_b_pipeline", _THIS_DIR / "pipeline.py")
    pipeline = importlib.util.module_from_spec(pipeline_spec)
    pipeline_spec.loader.exec_module(pipeline)


FRACTION = 100
OUTPUT_SUBDIR = "condition_collapse_test"
TEST_BATCH_SIZE = 64
MAX_BATCHES = None
SEED = 42
CONDITION_PRESET = "full"

model.set_condition_preset(CONDITION_PRESET)
CURR_CONDITION_NAMES = [f"{name}_curr" for name in model.ACTIVE_CONDITION_NAMES]
NEXT_CONDITION_NAMES = [f"{name}_next" for name in model.ACTIVE_CONDITION_NAMES]


def _mse_per_sample(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    diff = (a - b).reshape(a.shape[0], -1)
    return torch.mean(diff * diff, dim=1)


def _roll_rows(x: torch.Tensor) -> torch.Tensor:
    if x.shape[0] <= 1:
        return x.clone()
    return torch.roll(x, shifts=1, dims=0)


def _variant_tensors(c_true: torch.Tensor):
    curr_dim = len(CURR_CONDITION_NAMES)
    next_dim = c_true.shape[1] - curr_dim
    zeros_all = torch.zeros_like(c_true)

    zeros_curr = c_true.clone()
    zeros_curr[:, :curr_dim] = 0.0

    zeros_next = c_true.clone()
    if next_dim > 0:
        zeros_next[:, curr_dim:] = 0.0

    shuffled_curr = c_true.clone()
    shuffled_curr[:, :curr_dim] = _roll_rows(shuffled_curr[:, :curr_dim])

    shuffled_next = c_true.clone()
    if next_dim > 0:
        shuffled_next[:, curr_dim:] = _roll_rows(shuffled_next[:, curr_dim:])

    variants = {
        "zero_all": zeros_all,
        "zero_curr": zeros_curr,
        "zero_next": zeros_next,
        "shuffle_curr": shuffled_curr,
        "shuffle_next": shuffled_next,
    }

    for dim_idx, dim_name in enumerate(CURR_CONDITION_NAMES):
        zero_one = c_true.clone()
        zero_one[:, dim_idx] = 0.0
        shuffle_one = c_true.clone()
        shuffle_one[:, dim_idx] = _roll_rows(shuffle_one[:, dim_idx : dim_idx + 1]).reshape(-1)
        variants[f"zero_{dim_name}"] = zero_one
        variants[f"shuffle_{dim_name}"] = shuffle_one

    for offset, dim_name in enumerate(NEXT_CONDITION_NAMES):
        dim_idx = curr_dim + offset
        if dim_idx >= c_true.shape[1]:
            break
        zero_one = c_true.clone()
        zero_one[:, dim_idx] = 0.0
        shuffle_one = c_true.clone()
        shuffle_one[:, dim_idx] = _roll_rows(shuffle_one[:, dim_idx : dim_idx + 1]).reshape(-1)
        variants[f"zero_{dim_name}"] = zero_one
        variants[f"shuffle_{dim_name}"] = shuffle_one

    return variants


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

    dataset = model.BezierStepLatentDataset(
        split["z_curr"],
        split["z_next"],
        model.normalize_conditions(split["c_curr"]),
        model.normalize_conditions(split["c_next"]),
        split["alpha_curr"],
        split["alpha_next"],
    )
    loader = torch.utils.data.DataLoader(dataset, batch_size=TEST_BATCH_SIZE, shuffle=False, drop_last=False)

    variant_names = [
        "zero_all",
        "zero_curr",
        "zero_next",
        "shuffle_curr",
        "shuffle_next",
    ]
    variant_names.extend([f"zero_{name}" for name in CURR_CONDITION_NAMES + NEXT_CONDITION_NAMES])
    variant_names.extend([f"shuffle_{name}" for name in CURR_CONDITION_NAMES + NEXT_CONDITION_NAMES])

    variant_stats = {}
    for name in variant_names:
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
        for z_curr, z_next, c_curr, c_next, alpha_curr, alpha_next in loader:
            if MAX_BATCHES is not None and batch_counter >= int(MAX_BATCHES):
                break
            batch_counter += 1

            z_curr = z_curr.to(device).float()
            z_next = z_next.to(device).float()
            c_true = torch.cat([c_curr.to(device).float(), c_next.to(device).float()], dim=1)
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
    model.set_condition_preset(CONDITION_PRESET)
    prepared = pipeline.prepare_data_b()
    model.DATA_DIR = str(pipeline.data_dir_b)
    model.TRAIN_FRACTION = FRACTION
    model.SEED = SEED
    model.set_seed(SEED)
    device = model.resolve_device()

    output_dir = model.ensure_dir(model.LOCAL_ROOT / "outputs" / f"frac{FRACTION}_{model.condition_output_tag()}" / OUTPUT_SUBDIR)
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
    norm_stats = {
        "delta_mean": delta_mean,
        "delta_scale": delta_scale,
        "alpha_mean": alpha_mean,
        "alpha_scale": alpha_scale,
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
            "condition_layout": {
                "curr_dims": list(CURR_CONDITION_NAMES),
                "next_dims": list(NEXT_CONDITION_NAMES),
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
