#!/usr/bin/env bash
set -euo pipefail

PYTHON_BIN="${PYTHON_BIN:-python3}"
MODEL_A_NCASES="${MODEL_A_NCASES:-50}"
MODEL_A_LOAD_AE="${MODEL_A_LOAD_AE:-true}"
MODEL_A_LOAD_DDM="${MODEL_A_LOAD_DDM:-false}"

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
OUTPUT_ROOT="${MODEL_A_OUTPUT_ROOT:-$(cd "${ROOT}/.." && pwd)/dataefficiency/outputs}"

cd "${ROOT}"

echo "[model-a-n50] root=${ROOT}"
echo "[model-a-n50] output_root=${OUTPUT_ROOT}"
echo "[model-a-n50] n_cases=${MODEL_A_NCASES} load_ae=${MODEL_A_LOAD_AE} load_ddm=${MODEL_A_LOAD_DDM}"

MODEL_A_NCASES="${MODEL_A_NCASES}" \
MODEL_A_OUTPUT_ROOT="${OUTPUT_ROOT}" \
MODEL_A_LOAD_AE="${MODEL_A_LOAD_AE}" \
MODEL_A_LOAD_DDM="${MODEL_A_LOAD_DDM}" \
"${PYTHON_BIN}" run_pipeline.py
