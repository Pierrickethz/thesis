"""Shared helpers for model_b_newAE_kopie_96 diagnostics."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch

LOCAL = Path(__file__).resolve().parent
if str(LOCAL) not in sys.path:
    sys.path.insert(0, str(LOCAL))

import model as m
import pipeline as pipe


def save_json(obj, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2))


def finite_mean(values) -> float:
    arr = np.asarray(values, dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    return float(np.mean(arr)) if arr.size else float("nan")


def finite_median(values) -> float:
    arr = np.asarray(values, dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    return float(np.median(arr)) if arr.size else float("nan")


def prepare_loaded_context(device: str = "cpu"):
    """Load data, AE, normalization stats, sampler and DDM checkpoint."""
    m.set_seed(m.SEED)
    prepared = pipe.prepare_data_b(step=5)
    bae = m.build_ae(device)

    train_split = m.build_latent_split(bae, prepared["train_trajectory"], device, filter_small_steps=True)
    val_split = m.build_latent_split(bae, prepared["val_trajectory"], device, filter_small_steps=False)
    test_split = m.build_latent_split(bae, prepared["test_trajectory"], device, filter_small_steps=False)

    max_slice = int(max(
        prepared["train_trajectory"].get("pair_slice_next_np", np.asarray([1])).max(),
        prepared["val_trajectory"].get("pair_slice_next_np", np.asarray([1])).max(),
        prepared["test_trajectory"].get("pair_slice_next_np", np.asarray([1])).max(),
    ))
    condition_mean, condition_std = m.compute_condition_normalization(train_split["c_curr"], train_split["c_next"])
    m.set_condition_norm_stats(condition_mean, condition_std)
    delta_mean, delta_scale = m.compute_delta_normalization(train_split["z_curr"], train_split["z_next"])
    alpha_mean, alpha_scale = m.compute_alpha_normalization(train_split["alpha_curr"], train_split["alpha_next"])
    alpha_delta_mean, alpha_delta_scale = m.compute_alpha_delta_normalization(train_split["alpha_curr"], train_split["alpha_next"])
    norm_stats = {
        "condition_mean": condition_mean,
        "condition_std": condition_std,
        "delta_mean": delta_mean,
        "delta_scale": delta_scale,
        "alpha_mean": alpha_mean,
        "alpha_scale": alpha_scale,
        "alpha_delta_mean": alpha_delta_mean,
        "alpha_delta_scale": alpha_delta_scale,
        "max_slice": max_slice,
    }

    unet = m.build_unet_from_cfg(device)
    m.refresh_checkpoint_paths()
    if not m.DDM_STATE_PATH.exists():
        raise FileNotFoundError(f"DDM checkpoint missing: {m.DDM_STATE_PATH}")
    unet.load_state_dict(torch.load(m.DDM_STATE_PATH, map_location=device))
    unet.eval()
    sampler = m.BaselineSampler_AoA(**m.SAMPLER_CFG)

    return {
        "prepared": prepared,
        "bae": bae,
        "unet": unet,
        "sampler": sampler,
        "norm_stats": norm_stats,
        "train_split": train_split,
        "val_split": val_split,
        "test_split": test_split,
        "max_slice": max_slice,
        "device": device,
    }


def progress_for_pairs(traj) -> np.ndarray:
    case_nums = np.asarray(traj["pair_case_nums_np"], dtype=np.int64)
    slice_curr = np.asarray(traj["pair_slice_curr_np"], dtype=np.int64)
    max_slice_by_case = {}
    for i, case_num in enumerate(np.asarray(traj["case_nums_np"], dtype=np.int64)):
        max_slice_by_case[int(case_num)] = int(np.max(traj["case_rollout_slices_list"][i]))
    return np.asarray(
        [slice_curr[i] / max(max_slice_by_case.get(int(case_nums[i]), 1), 1) for i in range(len(case_nums))],
        dtype=np.float32,
    )


def sample_indices(indices: np.ndarray, max_pairs: int, seed: int = 42) -> np.ndarray:
    indices = np.asarray(indices, dtype=np.int64)
    if max_pairs <= 0 or len(indices) <= max_pairs:
        return indices
    rng = np.random.default_rng(seed)
    return np.sort(rng.choice(indices, size=max_pairs, replace=False))
