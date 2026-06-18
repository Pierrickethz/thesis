#!/usr/bin/env bash
set -euo pipefail

PYTHON_BIN="${PYTHON_BIN:-python3}"
DEVICE="${DEVICE:-cuda}"
EPOCHS="${EPOCHS:-4500}"
N_CASES="${N_CASES:-748}"
SEED="${SEED:-42}"
ARM="${ARM:-x0_progress_logmag_bwd2grad_wavy_dir150_early075}"

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
OUTPUT_ROOT="${OUTPUT_ROOT:-${ROOT}/outputs_oldunet_jointaoa}"

cd "${ROOT}"

echo "[oldunet-jointaoa] root=${ROOT}"
echo "[oldunet-jointaoa] output_root=${OUTPUT_ROOT}"
echo "[oldunet-jointaoa] arm=${ARM} n_cases=${N_CASES} seed=${SEED} epochs=${EPOCHS} device=${DEVICE}"

"${PYTHON_BIN}" run_arm.py "${ARM}" \
  --epochs "${EPOCHS}" \
  --seed "${SEED}" \
  --device "${DEVICE}" \
  --n_cases "${N_CASES}" \
  --output_root "${OUTPUT_ROOT}"
