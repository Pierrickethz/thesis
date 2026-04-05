#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

python3 -u "${SCRIPT_DIR}/ddm_sweep_model_a_refine_best.py" \
  --count 300 \
  --seed 42 \
  --device cpu \
  --sweep-name ddm_model_a_refine_best_night \
  --wandb-project model_a_ddm_refine_best \
  --wandb-group model_a_ddm_refine_best_night \
  --open-conditioning \
  --open-alpha-loss
