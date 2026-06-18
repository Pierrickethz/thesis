#!/usr/bin/env bash
set -euo pipefail

PYTHON_BIN="${PYTHON_BIN:-python}"
DEVICE="${DEVICE:-cuda}"
CHECKPOINT="${CHECKPOINT:-outputs/gradient_ddpm_cp128_x0_progress_frac100/best.pt}"
AOA_HEAD="${AOA_HEAD:-}"
OUT="${OUT:-}"

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "${ROOT}"

cmd=(
  "${PYTHON_BIN}" -m gradient_diffusion_model.diag_aoa_information
  --checkpoint "${CHECKPOINT}"
  --device "${DEVICE}"
)

if [[ -n "${AOA_HEAD}" ]]; then
  cmd+=(--aoa_head "${AOA_HEAD}")
fi
if [[ -n "${OUT}" ]]; then
  cmd+=(--out "${OUT}")
fi

echo "[diag-aoa-info] ${cmd[*]}"
"${cmd[@]}"
