#!/usr/bin/env bash
# Build the CP128 wavy AE tip/tail zoom + statistic-error histogram figure.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PYTHON_BIN="${PYTHON_BIN:-python}"
DEVICE="${DEVICE:-cuda}"
SPLIT="${SPLIT:-test}"
MAX_SAMPLES="${MAX_SAMPLES:-0}"
INDICES="${INDICES:-1243,1404}"
DATA_DIR="${DATA_DIR:-/cluster/home/pdeboer/thesis/external/OptimizingDiffusionSciTech2024-main/data/biased_data}"
CHECKPOINT="${CHECKPOINT:-${ROOT}/outputs/wavy_ae_cp128/wavy_ae_best.pt}"
OUT="${OUT:-${ROOT}/outputs/wavy_ae_cp128/ae_tip_tail_stat_diagnosis.png}"
CSV="${CSV:-${ROOT}/outputs/wavy_ae_cp128/ae_tip_tail_stat_errors.csv}"
JSON_OUT="${JSON_OUT:-${ROOT}/outputs/wavy_ae_cp128/ae_tip_tail_stat_summary.json}"

export MPLCONFIGDIR="${MPLCONFIGDIR:-/tmp/matplotlib}"
mkdir -p "${MPLCONFIGDIR}"

if [[ -f "${HOME}/myenv/bin/activate" ]]; then
  # shellcheck source=/dev/null
  source "${HOME}/myenv/bin/activate"
fi

cd "${ROOT}"
echo "[ae-tip-tail] root=${ROOT}"
echo "[ae-tip-tail] checkpoint=${CHECKPOINT}"
echo "[ae-tip-tail] data_dir=${DATA_DIR}"
echo "[ae-tip-tail] split=${SPLIT} device=${DEVICE} max_samples=${MAX_SAMPLES} indices=${INDICES}"

"${PYTHON_BIN}" ae_tip_tail_stat_diagnosis.py \
  --data_dir "${DATA_DIR}" \
  --checkpoint "${CHECKPOINT}" \
  --out "${OUT}" \
  --csv "${CSV}" \
  --json "${JSON_OUT}" \
  --split "${SPLIT}" \
  --max_samples "${MAX_SAMPLES}" \
  --indices "${INDICES}" \
  --device "${DEVICE}"

echo "[ae-tip-tail] done"
