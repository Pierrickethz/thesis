from __future__ import annotations

from . import model_a as base_model
from .model_a_candidate_base import prime_candidate_ae, run_with_candidate


DATA_DIR = base_model.DATA_DIR
OUTPUT_DIR = base_model.OUTPUT_DIR
CHECKPOINT_DIR = base_model.CHECKPOINT_DIR
CACHE_DIR = base_model.CACHE_DIR

TRAIN_FRACTION = base_model.TRAIN_FRACTION
SEED = base_model.SEED
BATCH_SIZE = base_model.BATCH_SIZE
EPOCHS = base_model.EPOCHS
LR = base_model.LR
H = base_model.H
W = base_model.W
T = base_model.T
CLAMP = base_model.CLAMP
PAD_X_FRAC = base_model.PAD_X_FRAC
PAD_Y_FRAC = base_model.PAD_Y_FRAC
FORWARD_PLOT_IDX = base_model.FORWARD_PLOT_IDX
FORCE_TRAIN = base_model.FORCE_TRAIN
SAVE_TRAINING_PLOTS = base_model.SAVE_TRAINING_PLOTS
SAVE_DIFFUSION_PLOTS = base_model.SAVE_DIFFUSION_PLOTS
SAVE_AE_CHECKPOINT = False
SAVE_DIFFUSION_CHECKPOINT = base_model.SAVE_DIFFUSION_CHECKPOINT

MODEL_A_NEW_CHECKPOINT_TAG = "spatial16x16x4_t150_e160_end8e3_AE_kandidat2"
A_NEW_START_X = base_model.A_NEW_START_X
A_NEW_END_X = base_model.A_NEW_END_X
A_NEW_START_ALPHA = base_model.A_NEW_START_ALPHA
A_NEW_END_ALPHA = base_model.A_NEW_END_ALPHA

SDF_AE_LATENT_H = base_model.SDF_AE_LATENT_H
SDF_AE_LATENT_W = base_model.SDF_AE_LATENT_W
SDF_AE_LATENT_CHANNELS = base_model.SDF_AE_LATENT_CHANNELS
SDF_AE_CHANNELS = (16, 24, 32)
SDF_AE_EPOCHS = 210
SDF_AE_BATCH_SIZE = 16
SDF_AE_LR = 2e-3
SDF_AE_CHECKPOINT_TAG = "AE_kandidat2"
SDF_AE_NEAR_ZERO_THRESHOLD = 0.001
SDF_AE_NEAR_ZERO_WEIGHT = 0.15

AE_SOURCE_SWEEP_NAME = "ae_only_model_a_copy_overnight_1000"
AE_SOURCE_RUN_TAG = "ch16-24-32_lr2e-3_bs16_nzt0p001_nzw0p15_ep210_gc0p125_wd0e0_lossmse_l1_nzlossmse_l1_schplateau_actgelu_normnone_do0p0_upnearest"
AE_SOURCE_CHECKPOINT_TAG = f"64x64_spatial16x16x4_copy_{AE_SOURCE_RUN_TAG}"

set_seed = base_model.set_seed


def main(prepared) -> None:
    run_with_candidate(globals(), prepared)


def prime_ae(prepared):
    return prime_candidate_ae(globals(), prepared)
