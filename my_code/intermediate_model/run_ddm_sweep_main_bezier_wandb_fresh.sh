#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

WANDB_PROJECT="${WANDB_PROJECT:-main_bezier_ddm_sweep}"
WANDB_GROUP="${WANDB_GROUP:-ddm_main_bezier_wandb_fresh}"
SWEEP_NAME="${SWEEP_NAME:-ddm_main_bezier_wandb_fresh}"
COUNT="${COUNT:-500}"
SEED="${SEED:-314}"
EPOCHS="${EPOCHS:-4500}"
TRAIN_FRACTION="${TRAIN_FRACTION:-100}"

CMD=(
  python3 -u "${SCRIPT_DIR}/ddm_sweep_main_bezier_overnight.py"
  --count "${COUNT}"
  --seed "${SEED}"
  --device auto
  --epochs "${EPOCHS}"
  --train-fraction "${TRAIN_FRACTION}"
  --sweep-name "${SWEEP_NAME}"
  --wandb-project "${WANDB_PROJECT}"
  --wandb-group "${WANDB_GROUP}"
)

if [[ -n "${WANDB_ENTITY:-}" ]]; then
  CMD+=(--wandb-entity "${WANDB_ENTITY}")
fi

echo "Starting fresh W&B sweep '${SWEEP_NAME}' in project '${WANDB_PROJECT}' with count=${COUNT}, seed=${SEED}, epochs=${EPOCHS}"
"${CMD[@]}"
