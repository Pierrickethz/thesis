#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

python3 -u "${SCRIPT_DIR}/ddm_sweep_model_a_refine_unet.py" \
  --count 96 \
  --seed 42 \
  --device cpu \
  --warmstart-from-best \
  --sweep-name ddm_model_a_refine_unet_night \
  --wandb-project model_a_ddm_refine_unet \
  --wandb-group model_a_ddm_refine_unet_night
