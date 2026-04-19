#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

python3 ddm_sweep_main_bezier_mini.py \
  --device "${DEVICE:-auto}" \
  --epochs "${EPOCHS:-4500}" \
  --train-fraction "${TRAIN_FRACTION:-100}" \
  --sweep-name "${SWEEP_NAME:-ddm_main_bezier_mini}" \
  --wandb-project "${WANDB_PROJECT:-main_bezier_ddm_sweep}" \
  --wandb-group "${WANDB_GROUP:-ddm_main_bezier_mini}" \
  ${WANDB_ENTITY:+--wandb-entity "$WANDB_ENTITY"}
