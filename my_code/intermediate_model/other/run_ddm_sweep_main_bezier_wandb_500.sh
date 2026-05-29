#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

WANDB_PROJECT="${WANDB_PROJECT:-main_bezier_ddm_sweep}"
WANDB_GROUP="${WANDB_GROUP:-ddm_main_bezier_wandb_500}"
CMD=(
  python3 -u "${SCRIPT_DIR}/ddm_sweep_main_bezier_overnight.py"
  --count 500
  --seed 42
  --device auto
  --epochs 4500
  --train-fraction 100
  --sweep-name ddm_main_bezier_wandb_500
  --wandb-project "${WANDB_PROJECT}"
  --wandb-group "${WANDB_GROUP}"
)

if [[ -n "${WANDB_ENTITY:-}" ]]; then
  CMD+=(--wandb-entity "${WANDB_ENTITY}")
fi

"${CMD[@]}"
