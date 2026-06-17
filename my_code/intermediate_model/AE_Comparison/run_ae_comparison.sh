#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")"

N_TRAIN_CASES="${N_TRAIN_CASES:-200}"
N_VAL_CASES="${N_VAL_CASES:-50}"
EPOCHS="${EPOCHS:-500}"
SEED="${SEED:-42}"
DEVICE="${DEVICE:-auto}"
EXTRA_ARGS=()

if [[ "${FORCE_RETRAIN_SDF:-0}" == "1" ]]; then
  EXTRA_ARGS+=(--force-retrain-sdf)
fi

python run_comparison.py \
  --n-train-cases "${N_TRAIN_CASES}" \
  --n-val-cases "${N_VAL_CASES}" \
  --epochs "${EPOCHS}" \
  --seed "${SEED}" \
  --device "${DEVICE}" \
  "${EXTRA_ARGS[@]}"
