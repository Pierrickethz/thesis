#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

python3 -u "${SCRIPT_DIR}/wandb_sweep_pipeline.py" \
  --sweep-name "model_b_onestep_conditions_losses_300" \
  --wandb-project "model_b_onestep_sweeps" \
  --count 300 \
  "$@"
