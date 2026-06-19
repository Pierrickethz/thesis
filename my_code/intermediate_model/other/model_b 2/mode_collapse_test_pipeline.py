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
CONDITION_PRESET = "auto"


def _curr_condition_names():
    return [f"{name}_curr" for name in model.ACTIVE_CONDITION_NAMES]


def _next_condition_names():
    return [f"{name}_next" for name in model.ACTIVE_CONDITION_NAMES]


def _delta_condition_names():
    return [f"delta_{name}" for name in model.ACTIVE_CONDITION_NAMES]


def _infer_preset_from_checkpoint() -> str:
    checkpoint_path = model.DDM_STATE_PATH
    if checkpoint_path is None or not checkpoint_path.exists():
        candidates = sorted(
            model.DDM_CHECKPOINT_DIR.glob("ddm_model_b_*_unet_state_dict.pt"),
            key=lambda p: p.stat().st_mtime,
            reverse=True,
        )
        if not candidates:
            return "full"
        checkpoint_path = candidates[0]
        stem = checkpoint_path.name.removeprefix("ddm_model_b_").removesuffix("_unet_state_dict.pt")
        for preset_name in sorted(model.CONDITION_PRESETS.keys(), key=len, reverse=True):
            if stem.startswith(f"{preset_name}_") or stem == preset_name:
                return preset_name
        return "full"

    stem = checkpoint_path.name.removeprefix("ddm_model_b_").removesuffix("_unet_state_dict.pt")
    for preset_name in sorted(model.CONDITION_PRESETS.keys(), key=len, reverse=True):
        if stem.startswith(f"{preset_name}_") or stem == preset_name:
            return preset_name

    state_dict = torch.load(checkpoint_path, map_location="cpu")
    c_dim = int(state_dict["null_c_emb"].shape[0])
    if c_dim in (8, 12):
        return "full"
    if c_dim in (6, 9):
        return "mach_cl_min_area"
    if c_dim == 4:
        return "mach_cl"
    raise RuntimeError(f"Could not infer CONDITION_PRESET from checkpoint c_dim={c_dim}")


def _resolve_condition_preset() -> str:
    if CONDITION_PRESET != "auto":
        return CONDITION_PRESET
    return _infer_preset_from_checkpoint()


def _mse_per_sample(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    diff = (a - b).reshape(a.shape[0], -1)
    return torch.mean(diff * diff, dim=1)


def _mean_abs_per_sample(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    diff = torch.abs(a - b).reshape(a.shape[0], -1)
    return torch.mean(diff, dim=1)


def _roll_rows(x: torch.Tensor) -> torch.Tensor:
    if x.shape[0] <= 1:
        return x.clone()
    return torch.roll(x, shifts=1, dims=0)


def _condition_variants(curr_true: torch.Tensor, next_true: torch.Tensor, curr_true_raw: torch.Tensor, next_true_raw: torch.Tensor):
    curr_dim = curr_true.shape[1]
    variants = {}

    def _pack(curr_variant: torch.Tensor, next_variant: torch.Tensor, curr_variant_raw: torch.Tensor, next_variant_raw: torch.Tensor):
        curr_np = curr_variant.detach().cpu().numpy()
        next_np = next_variant.detach().cpu().numpy()
        combined = torch.from_numpy(model.build_condition_tensor(curr_np, next_np)).to(curr_true.device).float()
        curr_raw_np = curr_variant_raw.detach().cpu().numpy()
        next_raw_np = next_variant_raw.detach().cpu().numpy()
        raw_combined = torch.from_numpy(model.build_condition_tensor(curr_raw_np, next_raw_np)).to(curr_true.device).float()
        return combined, raw_combined

    zeros_curr = torch.zeros_like(curr_true)
    zeros_next = torch.zeros_like(next_true)
    zeros_curr_raw = torch.zeros_like(curr_true_raw)
    zeros_next_raw = torch.zeros_like(next_true_raw)
    variants["zero_all"] = _pack(zeros_curr, zeros_next, zeros_curr_raw, zeros_next_raw)
    variants["zero_curr"] = _pack(zeros_curr, next_true.clone(), zeros_curr_raw, next_true_raw.clone())
    variants["zero_next"] = _pack(curr_true.clone(), zeros_next, curr_true_raw.clone(), zeros_next_raw)
    variants["shuffle_curr"] = _pack(_roll_rows(curr_true), next_true.clone(), _roll_rows(curr_true_raw), next_true_raw.clone())
    variants["shuffle_next"] = _pack(curr_true.clone(), _roll_rows(next_true), curr_true_raw.clone(), _roll_rows(next_true_raw))

    for dim_idx, dim_name in enumerate(_curr_condition_names()):
        zero_curr = curr_true.clone()
        zero_curr[:, dim_idx] = 0.0
        zero_curr_raw = curr_true_raw.clone()
        zero_curr_raw[:, dim_idx] = 0.0
        variants[f"zero_{dim_name}"] = _pack(zero_curr, next_true.clone(), zero_curr_raw, next_true_raw.clone())

        shuffle_curr = curr_true.clone()
        shuffle_curr[:, dim_idx] = _roll_rows(shuffle_curr[:, dim_idx : dim_idx + 1]).reshape(-1)
        shuffle_curr_raw = curr_true_raw.clone()
        shuffle_curr_raw[:, dim_idx] = _roll_rows(shuffle_curr_raw[:, dim_idx : dim_idx + 1]).reshape(-1)
        variants[f"shuffle_{dim_name}"] = _pack(shuffle_curr, next_true.clone(), shuffle_curr_raw, next_true_raw.clone())

    for dim_idx, dim_name in enumerate(_next_condition_names()):
        zero_next = next_true.clone()
        zero_next[:, dim_idx] = 0.0
        zero_next_raw = next_true_raw.clone()
        zero_next_raw[:, dim_idx] = 0.0
        variants[f"zero_{dim_name}"] = _pack(curr_true.clone(), zero_next, curr_true_raw.clone(), zero_next_raw)

        shuffle_next = next_true.clone()
        shuffle_next[:, dim_idx] = _roll_rows(shuffle_next[:, dim_idx : dim_idx + 1]).reshape(-1)
        shuffle_next_raw = next_true_raw.clone()
        shuffle_next_raw[:, dim_idx] = _roll_rows(shuffle_next_raw[:, dim_idx : dim_idx + 1]).reshape(-1)
        variants[f"shuffle_{dim_name}"] = _pack(curr_true.clone(), shuffle_next, curr_true_raw.clone(), shuffle_next_raw)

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
    c_true_raw_np = np.concatenate(
        [
            np.asarray(split["c_curr"], dtype=np.float32)[:, np.asarray(model.ACTIVE_CONDITION_INDICES, dtype=np.int64)],
            np.asarray(split["c_next"], dtype=np.float32)[:, np.asarray(model.ACTIVE_CONDITION_INDICES, dtype=np.int64)],
        ],
        axis=1,
    ).astype(np.float32)

    variant_names = [
        "zero_all",
        "zero_curr",
        "zero_next",
        "shuffle_curr",
        "shuffle_next",
    ]
    variant_names.extend([f"zero_{name}" for name in _curr_condition_names() + _next_condition_names()])
    variant_names.extend([f"shuffle_{name}" for name in _curr_condition_names() + _next_condition_names()])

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
            "condition_input_abs_change_norm": [],
            "condition_input_abs_change_raw": [],
        }

    unet.eval()
    batch_counter = 0
    with torch.no_grad():
        row_start = 0
        for z_curr, z_next, c_curr, c_next, alpha_curr, alpha_next in loader:
            if MAX_BATCHES is not None and batch_counter >= int(MAX_BATCHES):
                break
            batch_counter += 1

            z_curr = z_curr.to(device).float()
            z_next = z_next.to(device).float()
            c_curr = c_curr.to(device).float()
            c_next = c_next.to(device).float()
            c_true = torch.from_numpy(
                model.build_condition_tensor(
                    c_curr.detach().cpu().numpy(),
                    c_next.detach().cpu().numpy(),
                )
            ).to(device).float()
            bs = z_curr.shape[0]
            c_true_raw_base = torch.from_numpy(c_true_raw_np[row_start : row_start + bs]).to(device).float()
            c_true_raw = torch.from_numpy(
                model.build_condition_tensor(
                    c_true_raw_base[:, : len(model.ACTIVE_CONDITION_NAMES)].detach().cpu().numpy(),
                    c_true_raw_base[:, len(model.ACTIVE_CONDITION_NAMES) :].detach().cpu().numpy(),
                )
            ).to(device).float()
            row_start += bs
            alpha_next = alpha_next.to(device).float()

            delta_true = model.normalize_delta(z_next - z_curr, delta_mean, delta_scale)
            alpha_next_norm = torch.clamp((alpha_next - alpha_mean) / alpha_scale, -1.0, 1.0)

            t = torch.randint(0, sampler.T, (bs,), device=device).long()
            delta_noisy, delta_noise = sampler.schedule_x.forward_diffusion_sample(
                delta_true,
                t,
                device=device,
                noise_std=sampler.noise_std_x,
            )
            alpha_noisy, alpha_noise = sampler.schedule_AoA.forward_diffusion_sample(
                alpha_next_norm,
                t,
                device=device,
                noise_std=sampler.noise_std_alpha,
            )

            pred_true, alpha_pred_true = unet(delta_noisy, alpha_noisy.view(bs, 1), c_true, z_curr, t)
            prediction_error = _mse_per_sample(pred_true, delta_noise)
            alpha_prediction_error = _mse_per_sample(alpha_pred_true, alpha_noise.view(bs, 1))

            delta_noisy_alt, _ = sampler.schedule_x.forward_diffusion_sample(
                delta_true,
                t,
                device=device,
                noise_std=sampler.noise_std_x,
            )
            alpha_noisy_alt, _ = sampler.schedule_AoA.forward_diffusion_sample(
                alpha_next_norm,
                t,
                device=device,
                noise_std=sampler.noise_std_alpha,
            )
            pred_alt, alpha_pred_alt = unet(delta_noisy_alt, alpha_noisy_alt.view(bs, 1), c_true, z_curr, t)
            noise_sensitivity = _mse_per_sample(pred_true, pred_alt)
            alpha_noise_sensitivity = _mse_per_sample(alpha_pred_true, alpha_pred_alt)

            raw_and_norm_variants = _condition_variants(
                c_curr,
                c_next,
                c_true_raw_base[:, : len(model.ACTIVE_CONDITION_NAMES)],
                c_true_raw_base[:, len(model.ACTIVE_CONDITION_NAMES) :],
            )
            for variant_name, (c_variant, raw_variant) in raw_and_norm_variants.items():
                pred_variant, alpha_pred_variant = unet(delta_noisy, alpha_noisy.view(bs, 1), c_variant, z_curr, t)
                condition_effect = _mse_per_sample(pred_true, pred_variant)
                alpha_condition_effect = _mse_per_sample(alpha_pred_true, alpha_pred_variant)
                input_abs_change_norm = _mean_abs_per_sample(c_true, c_variant)
                input_abs_change_raw = _mean_abs_per_sample(c_true_raw, raw_variant)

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
                stats["condition_input_abs_change_norm"].append(input_abs_change_norm.detach().cpu().numpy())
                stats["condition_input_abs_change_raw"].append(input_abs_change_raw.detach().cpu().numpy())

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
    resolved_preset = _resolve_condition_preset()
    model.set_condition_preset(resolved_preset)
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

    condition_mean, condition_std = model.compute_condition_normalization(train_split["c_curr"], train_split["c_next"])
    model.set_condition_norm_stats(condition_mean, condition_std)
    delta_mean, delta_scale = model.compute_delta_normalization(train_split["z_curr"], train_split["z_next"])
    alpha_mean, alpha_scale = model.compute_alpha_normalization(train_split["alpha_curr"], train_split["alpha_next"])
    norm_stats = {
        "condition_mean": condition_mean,
        "condition_std": condition_std,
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
                "curr_dims": list(_curr_condition_names()),
                "next_dims": list(_next_condition_names()),
                "delta_dims": list(_delta_condition_names()),
                "resolved_condition_preset": resolved_preset,
                "use_condition_deltas": bool(model.USE_CONDITION_DELTAS),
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
