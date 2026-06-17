#!/usr/bin/env bash
set -euo pipefail

ROOT="${ROOT:-/cluster/home/pdeboer/thesis/my_code/intermediate_model/AoA_Path}"
PYTHON_BIN="${PYTHON_BIN:-python}"
DEVICE="${DEVICE:-cuda}"
SEED="${SEED:-42}"
EPOCHS="${EPOCHS:-3000}"
N_CASES="${N_CASES:-50}"
export MPLCONFIGDIR="${MPLCONFIGDIR:-/tmp/matplotlib}"

cd "${ROOT}"
"${PYTHON_BIN}" run_aoa_path.py \
  --model a \
  --n_cases "${N_CASES}" \
  --seed "${SEED}" \
  --epochs "${EPOCHS}" \
  --device "${DEVICE}"
