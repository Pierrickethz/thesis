#!/usr/bin/env bash
set -euo pipefail

PYTHON_BIN="${PYTHON_BIN:-python}"
DEVICE="${DEVICE:-cuda}"
MAX_SAMPLES="${MAX_SAMPLES:-1024}"
CHECKPOINT="${CHECKPOINT:-outputs/gradient_ddpm_cp128_x0_progress_frac100/best.pt}"
OUT="${OUT:-}"

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "${ROOT}"

cmd=(
  "${PYTHON_BIN}" -m gradient_diffusion_model.plot_first25_direction_magnitude
  --checkpoint "${CHECKPOINT}"
  --device "${DEVICE}"
  --max_samples "${MAX_SAMPLES}"
)

if [[ -n "${OUT}" ]]; then
  cmd+=(--out "${OUT}")
fi

echo "[plot-first25-dir-mag] ${cmd[*]}"
"${cmd[@]}"
