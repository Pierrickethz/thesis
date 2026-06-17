#!/usr/bin/env bash
set -euo pipefail

ROOT="${ROOT:-/cluster/home/pdeboer/thesis/my_code/intermediate_model/gradient_diffusion_model_step5}"
PYTHON_BIN="${PYTHON_BIN:-python3}"
EPOCHS="${EPOCHS:-4500}"
SEED="${SEED:-42}"
DEVICE="${DEVICE:-cuda}"
N_CASES="${N_CASES:-100}"
ARM="${ARM:-x0_progress_logmag_bwd2grad_wavy_dir150_early075}"

cd "${ROOT}"
source ~/myenv/bin/activate
"${PYTHON_BIN}" run_arm.py "${ARM}" \
  --epochs "${EPOCHS}" \
  --seed "${SEED}" \
  --device "${DEVICE}" \
  --n_cases "${N_CASES}"
