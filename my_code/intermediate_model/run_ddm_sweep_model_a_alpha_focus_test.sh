#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

python3 -u "${SCRIPT_DIR}/ddm_sweep_model_a_alpha_focus.py" \
  --count 5 \
  --seed 42 \
  --device cuda \
  --sweep-name ddm_model_a_alpha_focus_test \
  --wandb-project model_a_ddm_alpha_focus \
  --wandb-group model_a_ddm_alpha_focus_test
