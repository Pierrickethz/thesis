#!/usr/bin/env bash

set -euo pipefail

REPO_ROOT="/cluster/home/pdeboer/thesis"
SCRIPT_DIR="${REPO_ROOT}/my_code/intermediate_model"
AE_CHECKPOINT_PATH="/cluster/home/pdeboer/thesis/checkpoints/ae_sweeping/sdf_ae_ae_data64x64_model64x64_lat8x8x14_ch15-117-241_lr1_39e-04_bs83_nz5_341_5sa55gvf.pt"

cd "${REPO_ROOT}"

python3 "${SCRIPT_DIR}/aurelio_sweep.py" \
  --mode random-search \
  --count 2 \
  --objective val_xy_mse \
  --project aurelio-ddm-sweep \
  --group aurelio_test_2runs \
  --output-name aurelio_sweep_test \
  --ae-checkpoint-path "${AE_CHECKPOINT_PATH}"
