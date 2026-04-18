#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

# Optional: set WANDB_PROJECT / WANDB_ENTITY in your environment before launching
# if you later wire explicit wandb logging into the sweep itself.

python3 -u "${SCRIPT_DIR}/ddm_sweep_main_bezier_overnight.py" \
  --count 500 \
  --seed 42 \
  --device auto \
  --epochs 4500 \
  --train-fraction 100 \
  --sweep-name ddm_main_bezier_wandb_500
