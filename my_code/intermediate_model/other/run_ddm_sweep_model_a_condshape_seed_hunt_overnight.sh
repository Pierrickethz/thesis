#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

python3 -u "${SCRIPT_DIR}/ddm_sweep_model_a_condshape_seed_hunt.py" \
  --count 100 \
  --seed 42 \
  --device cpu \
  --sweep-name ddm_model_a_condshape_seed_hunt_overnight \
  --wandb-project model_a_ddm_condshape_seed_hunt \
  --wandb-group model_a_ddm_condshape_seed_hunt_overnight
