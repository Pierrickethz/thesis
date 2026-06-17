#!/usr/bin/env bash
# Regenerate true_vs_generated plots (5 rows, cases 108/67/52/119/42) for all
# gradient_ddpm dataefficiency runs, then re-run AoA labels.
#
# Usage:
#   cd gradient_diffusion_model_step5
#   ./replot_dataeff_gradient_ddpm.sh          # dry-run
#   OVERWRITE=1 ./replot_dataeff_gradient_ddpm.sh
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PYTHON_BIN="${PYTHON_BIN:-python3}"
DEVICE="${DEVICE:-cuda}"
OVERWRITE="${OVERWRITE:-0}"
export MPLCONFIGDIR="${MPLCONFIGDIR:-/tmp/matplotlib}"

DATAEFF_OUTPUTS="${DATAEFF_OUTPUTS:-${ROOT}/../dataefficiency/outputs}"

echo "[replot] root=${ROOT}"
echo "[replot] dataeff_outputs=${DATAEFF_OUTPUTS}"
echo "[replot] device=${DEVICE}  overwrite=${OVERWRITE}"

source ~/myenv/bin/activate

cd "${ROOT}"

OVERWRITE="${OVERWRITE}" DEVICE="${DEVICE}" DATAEFF_OUTPUTS="${DATAEFF_OUTPUTS}" \
  "${PYTHON_BIN}" replot_dataeff_gradient_ddpm.py

if [[ "${OVERWRITE}" == "1" ]]; then
  echo ""
  echo "[replot] plots done — now re-running AoA labels …"
  AOA_ROOT="${ROOT}/../AoA_Path"
  DATA_DIR="${DATA_DIR:-/cluster/home/pdeboer/thesis/external/OptimizingDiffusionSciTech2024-main/data/biased_data}"
  AE_CHECKPOINT="${AE_CHECKPOINT:-/cluster/home/pdeboer/thesis/my_code/intermediate_model/wavy_ae/outputs/wavy_ae_cp128/wavy_ae_best.pt}"
  EPOCHS="${EPOCHS:-3000}"
  N_CASES_LIST="${N_CASES_LIST:-50 100 200 300 500 700 748}"
  SEEDS="${SEEDS:-42 43 44}"

  cd "${AOA_ROOT}"
  for n_cases in ${N_CASES_LIST}; do
    for seed in ${SEEDS}; do
      echo "[aoa-path] model B n=${n_cases} seed=${seed}"
      "${PYTHON_BIN}" run_aoa_path.py \
        --model b \
        --n_cases "${n_cases}" \
        --seed "${seed}" \
        --epochs "${EPOCHS}" \
        --device "${DEVICE}" \
        --data_dir "${DATA_DIR}" \
        --ae_checkpoint "${AE_CHECKPOINT}"
    done
  done

  echo ""
  echo "[replot] applying AoA labels …"
  OVERWRITE=1 "${PYTHON_BIN}" relabel_dataefficiency_aoa_plots.py
fi

echo "[replot] finished"
