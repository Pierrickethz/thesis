from __future__ import annotations

from pathlib import Path

from models import model_a_new as _impl


DATA_DIR = _impl.DATA_DIR
OUTPUT_DIR = _impl.OUTPUT_DIR
CHECKPOINT_DIR = _impl.CHECKPOINT_DIR
CACHE_DIR = _impl.CACHE_DIR

TRAIN_FRACTION = _impl.TRAIN_FRACTION
SEED = _impl.SEED
BATCH_SIZE = _impl.BATCH_SIZE
EPOCHS = _impl.EPOCHS
LR = _impl.LR
H = _impl.H
W = _impl.W
T = _impl.T
CLAMP = _impl.CLAMP
PAD_X_FRAC = _impl.PAD_X_FRAC
PAD_Y_FRAC = _impl.PAD_Y_FRAC
SDF_CACHE_CHUNK_SIZE = 512
FORWARD_PLOT_IDX = _impl.FORWARD_PLOT_IDX
FORCE_TRAIN = _impl.FORCE_TRAIN
SAVE_TRAINING_PLOTS = _impl.SAVE_TRAINING_PLOTS
SAVE_DIFFUSION_PLOTS = _impl.SAVE_DIFFUSION_PLOTS
SAVE_AE_CHECKPOINT = _impl.SAVE_AE_CHECKPOINT
SAVE_DIFFUSION_CHECKPOINT = _impl.SAVE_DIFFUSION_CHECKPOINT
MODEL_A_CHECKPOINT_TAG = _impl.MODEL_A_NEW_CHECKPOINT_TAG
A_START_X = _impl.A_NEW_START_X
A_END_X = _impl.A_NEW_END_X
A_START_ALPHA = _impl.A_NEW_START_ALPHA
A_END_ALPHA = _impl.A_NEW_END_ALPHA
CHAIN_PLOT_IDXS = _impl.CHAIN_PLOT_IDXS

SDF_AE_LATENT_H = _impl.SDF_AE_LATENT_H
SDF_AE_LATENT_W = _impl.SDF_AE_LATENT_W
SDF_AE_LATENT_CHANNELS = _impl.SDF_AE_LATENT_CHANNELS
SDF_AE_CHANNELS = _impl.SDF_AE_CHANNELS
SDF_AE_EPOCHS = _impl.SDF_AE_EPOCHS
SDF_AE_BATCH_SIZE = _impl.SDF_AE_BATCH_SIZE
SDF_AE_LR = _impl.SDF_AE_LR
SDF_AE_CHECKPOINT_TAG = _impl.SDF_AE_CHECKPOINT_TAG
SDF_AE_NEAR_ZERO_THRESHOLD = _impl.SDF_AE_NEAR_ZERO_THRESHOLD
SDF_AE_NEAR_ZERO_WEIGHT = _impl.SDF_AE_NEAR_ZERO_WEIGHT

AirfoilPairConditionSDFDataset = _impl.AirfoilPairConditionSDFDataset
Tee = _impl.Tee
set_seed = _impl.set_seed
ensure_dir = _impl.ensure_dir
save_json = _impl.save_json
resolve_data_dir = _impl.resolve_data_dir
resolve_path_arg = _impl.resolve_path_arg
train_or_load_sdf_autoencoder = _impl.train_or_load_sdf_autoencoder
evaluate_sdf_autoencoder = _impl.evaluate_sdf_autoencoder


def _sync_impl() -> None:
    _impl.DATA_DIR = DATA_DIR
    _impl.OUTPUT_DIR = OUTPUT_DIR
    _impl.CHECKPOINT_DIR = CHECKPOINT_DIR
    _impl.CACHE_DIR = CACHE_DIR
    _impl.TRAIN_FRACTION = TRAIN_FRACTION
    _impl.SEED = SEED
    _impl.BATCH_SIZE = BATCH_SIZE
    _impl.EPOCHS = EPOCHS
    _impl.LR = LR
    _impl.H = H
    _impl.W = W
    _impl.T = T
    _impl.CLAMP = CLAMP
    _impl.PAD_X_FRAC = PAD_X_FRAC
    _impl.PAD_Y_FRAC = PAD_Y_FRAC
    _impl.FORWARD_PLOT_IDX = FORWARD_PLOT_IDX
    _impl.FORCE_TRAIN = FORCE_TRAIN
    _impl.SAVE_TRAINING_PLOTS = SAVE_TRAINING_PLOTS
    _impl.SAVE_DIFFUSION_PLOTS = SAVE_DIFFUSION_PLOTS
    _impl.SAVE_AE_CHECKPOINT = SAVE_AE_CHECKPOINT
    _impl.SAVE_DIFFUSION_CHECKPOINT = SAVE_DIFFUSION_CHECKPOINT
    _impl.MODEL_A_NEW_CHECKPOINT_TAG = MODEL_A_CHECKPOINT_TAG
    _impl.A_NEW_START_X = A_START_X
    _impl.A_NEW_END_X = A_END_X
    _impl.A_NEW_START_ALPHA = A_START_ALPHA
    _impl.A_NEW_END_ALPHA = A_END_ALPHA
    _impl.CHAIN_PLOT_IDXS = CHAIN_PLOT_IDXS
    _impl.SDF_AE_LATENT_H = SDF_AE_LATENT_H
    _impl.SDF_AE_LATENT_W = SDF_AE_LATENT_W
    _impl.SDF_AE_LATENT_CHANNELS = SDF_AE_LATENT_CHANNELS
    _impl.SDF_AE_CHANNELS = SDF_AE_CHANNELS
    _impl.SDF_AE_EPOCHS = SDF_AE_EPOCHS
    _impl.SDF_AE_BATCH_SIZE = SDF_AE_BATCH_SIZE
    _impl.SDF_AE_LR = SDF_AE_LR
    _impl.SDF_AE_CHECKPOINT_TAG = SDF_AE_CHECKPOINT_TAG
    _impl.SDF_AE_NEAR_ZERO_THRESHOLD = SDF_AE_NEAR_ZERO_THRESHOLD
    _impl.SDF_AE_NEAR_ZERO_WEIGHT = SDF_AE_NEAR_ZERO_WEIGHT


def main(prepared):
    _sync_impl()
    return _impl.main(prepared)
