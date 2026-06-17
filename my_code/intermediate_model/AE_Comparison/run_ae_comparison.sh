#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")"

N_PLOT="${N_PLOT:-5}"
SEED="${SEED:-42}"
DEVICE="${DEVICE:-auto}"
export MPLCONFIGDIR="${MPLCONFIGDIR:-/tmp/matplotlib}"

python run_comparison.py \
  --n-plot    "${N_PLOT}" \
  --seed      "${SEED}" \
  --device    "${DEVICE}"
