#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

python3 -u "${SCRIPT_DIR}/ddm_sweep_main_bezier_overnight.py" \
  --count 24 \
  --seed 42 \
  --device auto \
  --epochs 4500 \
  --train-fraction 100 \
  --sweep-name ddm_main_bezier_overnight_16h
