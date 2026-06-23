#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON_BIN="${PYTHON_BIN:-python3}"
DEVICE="${DEVICE:-cuda}"
export MPLCONFIGDIR="${MPLCONFIGDIR:-${TMPDIR:-/tmp}/mpl}"

MODEL_A_ROOT="${ROOT}/model_a_newAE_kopie_new"
CSV="${MODEL_A_ROOT}/outputs/reverse_chain_test_eval/checkpoint_ddm/test_reverse_chain_latent_mse_progress.csv"
OUT="${ROOT}/dataefficiency/outputs/model_a_newAE_kopie_new_n748/plots/model_a_inference_mse_progress_only.png"

python -m py_compile \
  "${ROOT}/plot_model_a_inference_mse_only.py" \
  "${MODEL_A_ROOT}/eval_all_reverse_chain_progress_a.py"

if [ ! -f "${CSV}" ]; then
  echo "[model-a-only] missing reverse-chain CSV, generating it first:"
  echo "  ${CSV}"
  cd "${MODEL_A_ROOT}"
  "${PYTHON_BIN}" -u eval_all_reverse_chain_progress_a.py \
    --root "${MODEL_A_ROOT}" \
    --checkpoint-glob "checkpoint_ddm" \
    --out "${MODEL_A_ROOT}/outputs/reverse_chain_test_eval" \
    --device "${DEVICE}" \
    --batch-size 32
fi

cd "${ROOT}"
"${PYTHON_BIN}" plot_model_a_inference_mse_only.py \
  --model-a-csv "${CSV}" \
  --out "${OUT}"

echo "[model-a-only] wrote ${OUT}"
