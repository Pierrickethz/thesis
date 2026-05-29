#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

python3 -u "${SCRIPT_DIR}/ddm_sweep_model_a_alpha_study.py" \
  --count 200 \
  --seed 42 \
  --sweep-name ddm_model_a_alpha_study_200 \
  --wandb-project model_a_ddm_alpha_study \
  --wandb-group model_a_ddm_alpha_study_200
