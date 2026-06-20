#!/usr/bin/env bash
# Add per-case MSE to the 'generated final' title in all model A dataefficiency
# true_vs_generated plots.  Reads MSE from the existing per-sample CSV — no
# model reload needed.
#
# Usage:
#   cd model_a_newAE_kopie_new
#   ./replot_mse_model_a.sh          # dry-run (shows what would be done)
#   OVERWRITE=1 ./replot_mse_model_a.sh
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
OVERWRITE="${OVERWRITE:-0}"
export MPLCONFIGDIR="${MPLCONFIGDIR:-/tmp/matplotlib}"

DATAEFF_OUTPUTS="${DATAEFF_OUTPUTS:-${ROOT}/../dataefficiency/outputs}"

echo "[mse-replot] root=${ROOT}"
echo "[mse-replot] dataeff_outputs=${DATAEFF_OUTPUTS}"
echo "[mse-replot] overwrite=${OVERWRITE}"

source ~/myenv/bin/activate

cd "${ROOT}"

OVERWRITE="${OVERWRITE}" \
DATAEFF_OUTPUTS="${DATAEFF_OUTPUTS}" \
  python3 replot_mse_model_a.py

echo "[mse-replot] finished"
