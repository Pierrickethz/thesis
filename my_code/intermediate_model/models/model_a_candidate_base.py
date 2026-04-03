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


def resolve_candidate_paths(module_globals: dict) -> tuple[Path | None, Path | None, Path, Path]:
    thesis_root = Path(__file__).resolve().parents[3]
    candidate_roots = [
        Path("/cluster/home/pdeboer/thesis"),
        thesis_root,
    ]

    source_checkpoint_path = None
    source_history_path = None
    for root in candidate_roots:
        checkpoint_candidate = root / "outputs" / "model_a_copy" / "ae_sweeps" / module_globals["AE_SOURCE_SWEEP_NAME"] / module_globals["AE_SOURCE_RUN_TAG"] / "checkpoints" / f"sdf_ae_{module_globals['AE_SOURCE_CHECKPOINT_TAG']}.pt"
        history_candidate = root / "outputs" / "model_a_copy" / "ae_sweeps" / module_globals["AE_SOURCE_SWEEP_NAME"] / module_globals["AE_SOURCE_RUN_TAG"] / "metrics" / "ae_sweep_history.json"
        if checkpoint_candidate.exists():
            source_checkpoint_path = checkpoint_candidate
            source_history_path = history_candidate
            break

    cache_root = candidate_roots[0] / "my_code" / "checkpoints" / "model_a_candidates"
    cache_root.mkdir(parents=True, exist_ok=True)
    cached_checkpoint_path = cache_root / f"sdf_ae_{module_globals['SDF_AE_CHECKPOINT_TAG']}.pt"
    cached_history_path = cache_root / f"sdf_ae_history_{module_globals['SDF_AE_CHECKPOINT_TAG']}.json"
    return source_checkpoint_path, source_history_path, cached_checkpoint_path, cached_history_path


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


def prime_candidate_ae(module_globals: dict, prepared) -> Path:
    for attr in SYNC_ATTRS:
        setattr(base_model, attr, module_globals[attr])

    checkpoint_path, history_path, cached_checkpoint_path, cached_history_path = resolve_candidate_paths(module_globals)
    if checkpoint_path is not None and checkpoint_path.exists():
        print(f"Loading source AE checkpoint: {checkpoint_path}")
        return checkpoint_path

    if cached_checkpoint_path.exists():
        print(f"AE ist bereits trainiert: {cached_checkpoint_path}")
        return cached_checkpoint_path

    print(f"Training candidate AE: {cached_checkpoint_path}")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    sdf_model = base_model.SDF.SpatialSDFAutoencoder(
        H=module_globals["H"],
        W=module_globals["W"],
        latent_channels=module_globals["SDF_AE_LATENT_CHANNELS"],
        latent_h=module_globals["SDF_AE_LATENT_H"],
        latent_w=module_globals["SDF_AE_LATENT_W"],
        channels=module_globals["SDF_AE_CHANNELS"],
    ).to(device)
    target_sdf_train_np = base_model.np.load(prepared["cache_target_train"], mmap_mode="r")
    target_sdf_val_np = base_model.np.load(prepared["cache_target_val"], mmap_mode="r")
    sdf_model, ae_history = base_model.train_or_load_sdf_autoencoder(
        sdf_model=sdf_model,
        train_sdf_np=target_sdf_train_np,
        val_sdf_np=target_sdf_val_np,
        checkpoint_path=cached_checkpoint_path,
        history_path=cached_history_path,
        device=device,
        save_checkpoint=True,
    )
    torch.save(sdf_model.state_dict(), cached_checkpoint_path)
    with open(cached_history_path, "w", encoding="utf-8") as f:
        json.dump(ae_history, f, indent=2)
    print(f"Saved trained candidate AE: {cached_checkpoint_path}")
    return cached_checkpoint_path


def run_with_candidate(module_globals: dict, prepared) -> None:
    for attr in SYNC_ATTRS:
        setattr(base_model, attr, module_globals[attr])

    source_checkpoint_path, source_history_path, cached_checkpoint_path, cached_history_path = resolve_candidate_paths(module_globals)
    original_loader = base_model.train_or_load_sdf_autoencoder

    def _load_or_train_candidate(
        sdf_model,
        train_sdf_np,
        val_sdf_np,
        checkpoint_path: Path,
        history_path: Path,
        device: str,
        save_checkpoint: bool = True,
    ):
        if source_checkpoint_path is not None and source_checkpoint_path.exists():
            print(f"Loading source AE checkpoint: {source_checkpoint_path}")
            state_dict = torch.load(source_checkpoint_path, map_location=device)
            sdf_model.load_state_dict(state_dict)
            return sdf_model, load_candidate_history(source_history_path)

        if cached_checkpoint_path.exists():
            print(f"AE ist bereits trainiert: {cached_checkpoint_path}")
            state_dict = torch.load(cached_checkpoint_path, map_location=device)
            sdf_model.load_state_dict(state_dict)
            return sdf_model, load_candidate_history(cached_history_path)

        print(f"Training candidate AE: {cached_checkpoint_path}")
        sdf_model, ae_history = original_loader(
            sdf_model=sdf_model,
            train_sdf_np=train_sdf_np,
            val_sdf_np=val_sdf_np,
            checkpoint_path=cached_checkpoint_path,
            history_path=cached_history_path,
            device=device,
            save_checkpoint=True,
        )
        torch.save(sdf_model.state_dict(), cached_checkpoint_path)
        with open(cached_history_path, "w", encoding="utf-8") as f:
            json.dump(ae_history, f, indent=2)
        print(f"Saved trained candidate AE: {cached_checkpoint_path}")
        return sdf_model, ae_history

    base_model.train_or_load_sdf_autoencoder = _load_or_train_candidate
    try:
        base_model.main(prepared)
    finally:
        base_model.train_or_load_sdf_autoencoder = original_loader
