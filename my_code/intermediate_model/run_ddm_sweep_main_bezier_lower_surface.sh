#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

python3 ddm_sweep_main_bezier_lower_surface.py \
  --device "${DEVICE:-auto}" \
  --epochs "${EPOCHS:-4500}" \
  --train-fraction "${TRAIN_FRACTION:-100}" \
  --sweep-name "${SWEEP_NAME:-ddm_main_bezier_lower_surface}" \
  --wandb-project "${WANDB_PROJECT:-main_bezier_lower_surface_mini}" \
  --wandb-group "${WANDB_GROUP:-ddm_main_bezier_lower_surface}" \
  ${WANDB_ENTITY:+--wandb-entity "$WANDB_ENTITY"}
