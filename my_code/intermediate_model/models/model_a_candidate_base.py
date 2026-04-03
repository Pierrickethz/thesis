from __future__ import annotations

import json
from pathlib import Path

import torch

from . import model_a as base_model


SYNC_ATTRS = [
    "DATA_DIR",
    "OUTPUT_DIR",
    "CHECKPOINT_DIR",
    "CACHE_DIR",
    "TRAIN_FRACTION",
    "SEED",
    "BATCH_SIZE",
    "EPOCHS",
    "LR",
    "H",
    "W",
    "T",
    "CLAMP",
    "PAD_X_FRAC",
    "PAD_Y_FRAC",
    "FORWARD_PLOT_IDX",
    "FORCE_TRAIN",
    "SAVE_TRAINING_PLOTS",
    "SAVE_DIFFUSION_PLOTS",
    "SAVE_AE_CHECKPOINT",
    "SAVE_DIFFUSION_CHECKPOINT",
    "MODEL_A_NEW_CHECKPOINT_TAG",
    "A_NEW_START_X",
    "A_NEW_END_X",
    "A_NEW_START_ALPHA",
    "A_NEW_END_ALPHA",
    "SDF_AE_LATENT_H",
    "SDF_AE_LATENT_W",
    "SDF_AE_LATENT_CHANNELS",
    "SDF_AE_CHANNELS",
    "SDF_AE_EPOCHS",
    "SDF_AE_BATCH_SIZE",
    "SDF_AE_LR",
    "SDF_AE_CHECKPOINT_TAG",
    "SDF_AE_NEAR_ZERO_THRESHOLD",
    "SDF_AE_NEAR_ZERO_WEIGHT",
]


def load_candidate_history(history_path: Path) -> dict:
    if not history_path.exists():
        return {"train": [], "val": []}
    with open(history_path, "r", encoding="utf-8") as f:
        return json.load(f)


def build_candidate_loader(candidate_checkpoint_path: Path, candidate_history_path: Path):
    def _load_pretrained_candidate(
        sdf_model,
        train_sdf_np,
        val_sdf_np,
        checkpoint_path: Path,
        history_path: Path,
        device: str,
        save_checkpoint: bool = True,
    ):
        if not candidate_checkpoint_path.exists():
            raise FileNotFoundError(f"Candidate AE checkpoint not found: {candidate_checkpoint_path}")
        print(f"Loading candidate AE checkpoint: {candidate_checkpoint_path}")
        state_dict = torch.load(candidate_checkpoint_path, map_location=device)
        sdf_model.load_state_dict(state_dict)
        return sdf_model, load_candidate_history(candidate_history_path)

    return _load_pretrained_candidate


def run_with_candidate(module_globals: dict, prepared) -> None:
    thesis_root = Path(__file__).resolve().parents[3]
    candidate_roots = [
        Path("/cluster/home/pdeboer/thesis"),
        thesis_root,
    ]

    checkpoint_path = None
    history_path = None
    for root in candidate_roots:
        checkpoint_candidate = root / "outputs" / "model_a_copy" / "ae_sweeps" / module_globals["AE_SOURCE_SWEEP_NAME"] / module_globals["AE_SOURCE_RUN_TAG"] / "checkpoints" / f"sdf_ae_{module_globals['AE_SOURCE_CHECKPOINT_TAG']}.pt"
        history_candidate = root / "outputs" / "model_a_copy" / "ae_sweeps" / module_globals["AE_SOURCE_SWEEP_NAME"] / module_globals["AE_SOURCE_RUN_TAG"] / "metrics" / "ae_sweep_history.json"
        if checkpoint_candidate.exists():
            checkpoint_path = checkpoint_candidate
            history_path = history_candidate
            break

    if checkpoint_path is None:
        checkpoint_path = candidate_roots[0] / "outputs" / "model_a_copy" / "ae_sweeps" / module_globals["AE_SOURCE_SWEEP_NAME"] / module_globals["AE_SOURCE_RUN_TAG"] / "checkpoints" / f"sdf_ae_{module_globals['AE_SOURCE_CHECKPOINT_TAG']}.pt"
        history_path = candidate_roots[0] / "outputs" / "model_a_copy" / "ae_sweeps" / module_globals["AE_SOURCE_SWEEP_NAME"] / module_globals["AE_SOURCE_RUN_TAG"] / "metrics" / "ae_sweep_history.json"

    for attr in SYNC_ATTRS:
        setattr(base_model, attr, module_globals[attr])

    original_loader = base_model.train_or_load_sdf_autoencoder
    if checkpoint_path.exists():
        base_model.train_or_load_sdf_autoencoder = build_candidate_loader(checkpoint_path, history_path)
    else:
        print(f"Candidate AE checkpoint not found, training candidate AE from config instead: {checkpoint_path}")
    try:
        base_model.main(prepared)
    finally:
        base_model.train_or_load_sdf_autoencoder = original_loader
