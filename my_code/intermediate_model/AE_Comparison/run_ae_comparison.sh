#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")"

N_PLOT="${N_PLOT:-3}"
SEED="${SEED:-42}"
DEVICE="${DEVICE:-auto}"
export MPLCONFIGDIR="${MPLCONFIGDIR:-/tmp/matplotlib}"

source ~/myenv/bin/activate

python3 run_comparison.py \
  --n-plot    "${N_PLOT}" \
  --seed      "${SEED}" \
  --device    "${DEVICE}"
