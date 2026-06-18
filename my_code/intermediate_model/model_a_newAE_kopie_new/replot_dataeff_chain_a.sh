#!/usr/bin/env bash
# Remove the artificial green forward-diffusion columns from all finished
# Model-A dataefficiency chain plots.
#
# Usage:
#   cd model_a_newAE_kopie_new
#   ./replot_dataeff_chain_a.sh
#   OVERWRITE=1 ./replot_dataeff_chain_a.sh
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
OVERWRITE="${OVERWRITE:-0}"
BACKUP="${BACKUP:-1}"
PATTERN="${PATTERN:-model_a_newAE_kopie_new_n*}"

if [[ -d "/cluster/home/pdeboer/thesis/my_code/intermediate_model/dataefficiency/outputs" ]]; then
  DATAEFF_OUTPUTS="${DATAEFF_OUTPUTS:-/cluster/home/pdeboer/thesis/my_code/intermediate_model/dataefficiency/outputs}"
else
  DATAEFF_OUTPUTS="${DATAEFF_OUTPUTS:-${ROOT}/../dataefficiency/outputs}"
fi

if [[ -z "${PYTHON_BIN:-}" && -x "${HOME}/.cache/codex-runtimes/codex-primary-runtime/dependencies/python/bin/python3" ]]; then
  PYTHON_BIN="${HOME}/.cache/codex-runtimes/codex-primary-runtime/dependencies/python/bin/python3"
else
  PYTHON_BIN="${PYTHON_BIN:-python3}"
fi

echo "[chain-a-replot] root=${ROOT}"
echo "[chain-a-replot] outputs=${DATAEFF_OUTPUTS}"
echo "[chain-a-replot] pattern=${PATTERN}"
echo "[chain-a-replot] overwrite=${OVERWRITE} backup=${BACKUP}"

if [[ -f "${HOME}/myenv/bin/activate" ]]; then
  # shellcheck disable=SC1091
  source "${HOME}/myenv/bin/activate"
fi

cd "${ROOT}"
OVERWRITE="${OVERWRITE}" \
BACKUP="${BACKUP}" \
DATAEFF_OUTPUTS="${DATAEFF_OUTPUTS}" \
PATTERN="${PATTERN}" \
  "${PYTHON_BIN}" replot_dataeff_chain_a.py

echo "[chain-a-replot] finished"
