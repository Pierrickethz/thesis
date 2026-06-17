#!/usr/bin/env bash
set -euo pipefail

ROOT="${ROOT:-/cluster/home/pdeboer/thesis/my_code/intermediate_model/AoA_Path}"
PYTHON_BIN="${PYTHON_BIN:-python}"
DEVICE="${DEVICE:-cuda}"
SEED="${SEED:-42}"
EPOCHS="${EPOCHS:-3000}"
N_CASES="${N_CASES:-50}"
DATA_DIR="${DATA_DIR:-/cluster/home/pdeboer/thesis/external/OptimizingDiffusionSciTech2024-main/data/biased_data}"
AE_CHECKPOINT="${AE_CHECKPOINT:-/cluster/home/pdeboer/thesis/my_code/intermediate_model/wavy_ae/outputs/wavy_ae_cp128/wavy_ae_best.pt}"
export MPLCONFIGDIR="${MPLCONFIGDIR:-/tmp/matplotlib}"

cd "${ROOT}"
"${PYTHON_BIN}" run_aoa_path.py \
  --model b \
  --n_cases "${N_CASES}" \
  --seed "${SEED}" \
  --epochs "${EPOCHS}" \
  --device "${DEVICE}" \
  --data_dir "${DATA_DIR}" \
  --ae_checkpoint "${AE_CHECKPOINT}"
