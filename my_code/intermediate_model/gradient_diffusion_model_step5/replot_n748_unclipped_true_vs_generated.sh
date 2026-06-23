#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PYTHON_BIN="${PYTHON_BIN:-python3}"
DEVICE="${DEVICE:-cuda}"
export MPLCONFIGDIR="${MPLCONFIGDIR:-${TMPDIR:-/tmp}/mpl}"

cd "${ROOT}"

python -m py_compile replot_dataeff_gradient_ddpm.py

OVERWRITE=1 \
DEVICE="${DEVICE}" \
DATAEFF_OUTPUTS="${ROOT}/../dataefficiency/outputs_new" \
PATTERN="gradient_ddpm_cp128_x0_progress_logmag_bwd2grad_wavy_dir150_early075_n748" \
DELTA_CLIP=0.0 \
PLOT_FILENAME="true_vs_generated_bezier_airfoils_gradient_ddpm_unclipped.png" \
"${PYTHON_BIN}" replot_dataeff_gradient_ddpm.py

echo
echo "[unclipped] wrote:"
echo "${ROOT}/../dataefficiency/outputs_new/gradient_ddpm_cp128_x0_progress_logmag_bwd2grad_wavy_dir150_early075_n748/plots/bezier_test/true_vs_generated_bezier_airfoils_gradient_ddpm_unclipped.png"
