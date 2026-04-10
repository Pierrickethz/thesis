#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

python3 -u "${SCRIPT_DIR}/ddm_sweep_model_kandidat1_1_heavy.py" \
  --count 96 \
  --seed 42 \
  --device auto \
  --warmstart-from-baseline \
  --sweep-name ddm_model_kandidat1_1_heavy_overnight \
  --wandb-project model_kandidat1_1_ddm_heavy \
  --wandb-group model_kandidat1_1_ddm_heavy_overnight
