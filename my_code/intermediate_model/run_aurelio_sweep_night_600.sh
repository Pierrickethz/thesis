#!/usr/bin/env bash

set -euo pipefail

REPO_ROOT="/cluster/home/pdeboer/thesis"
SCRIPT_DIR="${REPO_ROOT}/my_code/intermediate_model"
AE_CHECKPOINT_DIR="${REPO_ROOT}/my_code/checkpoints"
AE_CHECKPOINT_PATH="${AE_CHECKPOINT_DIR}/sdf_ae_ae_data64x64_model64x64_copyspec_lat8x8x14_ch15-117-241_lr1_39e-04_bs83_nz5_341_keep3.pt"
AE_BOOTSTRAP_OUTPUT="ae_playground_aurelio_bootstrap"
AE_BOOTSTRAP_SUMMARY="${REPO_ROOT}/outputs/${AE_BOOTSTRAP_OUTPUT}/metrics/ae_playground_summary_metrics.json"

cd "${REPO_ROOT}"

mkdir -p "${AE_CHECKPOINT_DIR}"

if [[ ! -f "${AE_CHECKPOINT_PATH}" ]]; then
  echo "Aurelio AE checkpoint not found. Training it once now:"
  echo "${AE_CHECKPOINT_PATH}"
  python3 "${SCRIPT_DIR}/ae_playground_aurelio.py" \
    --output-name "${AE_BOOTSTRAP_OUTPUT}" \
    --save-checkpoint \
    --checkpoint-path "${AE_CHECKPOINT_PATH}"
  echo "Aurelio AE training finished. Summary metrics:"
  cat "${AE_BOOTSTRAP_SUMMARY}"
else
  echo "Reusing existing Aurelio AE checkpoint:"
  echo "${AE_CHECKPOINT_PATH}"
fi

python3 "${SCRIPT_DIR}/aurelio_sweep.py" \
  --mode random-search \
  --count 3000 \
  --objective val_xy_mse \
  --project aurelio-ddm-sweep \
  --group aurelio_night_3000 \
  --output-name aurelio_sweep_night_3000 \
  --ae-checkpoint-path "${AE_CHECKPOINT_PATH}"
