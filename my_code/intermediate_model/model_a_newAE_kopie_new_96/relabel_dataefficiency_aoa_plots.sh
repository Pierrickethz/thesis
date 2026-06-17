#!/usr/bin/env bash
set -euo pipefail

PYTHON_BIN="${PYTHON_BIN:-python3}"
DEVICE="${DEVICE:-cuda}"

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
OUTPUTS_ROOT="${OUTPUTS_ROOT:-$(cd "${ROOT}/.." && pwd)/dataefficiency/outputs}"
PATTERN="${PATTERN:-model_a_newAE_kopie_new_96_*}"
OVERWRITE="${OVERWRITE:-0}"

cd "${ROOT}"

echo "[aoa-relabel] root=${ROOT}"
echo "[aoa-relabel] outputs_root=${OUTPUTS_ROOT}"
echo "[aoa-relabel] pattern=${PATTERN}"
echo "[aoa-relabel] device=${DEVICE}"
echo "[aoa-relabel] overwrite=${OVERWRITE}"

args=(
  "--outputs_root" "${OUTPUTS_ROOT}"
  "--pattern" "${PATTERN}"
  "--device" "${DEVICE}"
)

if [[ "${OVERWRITE}" == "1" || "${OVERWRITE}" == "true" ]]; then
  args+=("--overwrite")
fi

"${PYTHON_BIN}" relabel_dataefficiency_aoa_plots.py "${args[@]}"
