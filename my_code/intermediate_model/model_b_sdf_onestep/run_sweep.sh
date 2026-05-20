#!/bin/bash
set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

source ~/thesis/myenv/bin/activate

python3 -u "${SCRIPT_DIR}/wandb_sweep_pipeline.py" \
  --sweep-name "model_b_onestep_conditions_losses" \
  --wandb-project "model_b_onestep_sweeps" \
  --count 300 \
  "$@"
