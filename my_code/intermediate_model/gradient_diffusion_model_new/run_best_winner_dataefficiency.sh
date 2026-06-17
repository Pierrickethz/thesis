#!/usr/bin/env bash
set -euo pipefail

PYTHON_BIN="${PYTHON_BIN:-python3}"
DEVICE="${DEVICE:-cuda}"
EPOCHS="${EPOCHS:-4500}"
SEEDS="${SEEDS:-42 43 44}"
N_CASES_LIST="${N_CASES_LIST:-50 100 200 300 500 700 748}"
MAX_PARALLEL="${MAX_PARALLEL:-1}"
SKIP_DONE="${SKIP_DONE:-1}"
ARM="${ARM:-x0_progress_logmag_bwd2grad_wavy_dir150_early075}"
RUNS="${RUNS:-}"

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
OUTPUT_ROOT="${OUTPUT_ROOT:-${ROOT}/outputs}"
cd "${ROOT}"

echo "[winner-dataeff] root=${ROOT}"
echo "[winner-dataeff] output_root=${OUTPUT_ROOT}"
echo "[winner-dataeff] arm=${ARM} epochs=${EPOCHS} device=${DEVICE}"
echo "[winner-dataeff] seeds=${SEEDS}"
echo "[winner-dataeff] n_cases=${N_CASES_LIST}"
if [[ -n "${RUNS}" ]]; then
  echo "[winner-dataeff] explicit runs=${RUNS}"
fi
echo "[winner-dataeff] max_parallel=${MAX_PARALLEL} skip_done=${SKIP_DONE}"

wait_for_slot() {
  while (( $(jobs -rp | wc -l | tr -d ' ') >= MAX_PARALLEL )); do
    sleep 30
  done
}

run_one() {
  local n_cases="$1"
  local seed="$2"
  local seed_tag=""
  local out_dir
  local ckpt

  if [[ "${seed}" != "42" ]]; then
    seed_tag="_s${seed}"
  fi
  out_dir="${OUTPUT_ROOT}/gradient_ddpm_cp128_${ARM}_n${n_cases}${seed_tag}"
  ckpt="${out_dir}/best.pt"

  if [[ "${SKIP_DONE}" == "1" && -f "${ckpt}" ]]; then
    echo "[winner-dataeff] skip existing n=${n_cases} seed=${seed}: ${ckpt}"
    return 0
  fi

  wait_for_slot
  echo "[winner-dataeff] start n=${n_cases} seed=${seed} -> ${out_dir}"
  "${PYTHON_BIN}" run_arm.py "${ARM}" \
    --epochs "${EPOCHS}" \
    --seed "${seed}" \
    --device "${DEVICE}" \
    --n_cases "${n_cases}" \
    --output_root "${OUTPUT_ROOT}" &
}

if [[ -n "${RUNS}" ]]; then
  for pair in ${RUNS}; do
    n_cases="${pair%%:*}"
    seed="${pair##*:}"
    run_one "${n_cases}" "${seed}"
  done
else
  for n_cases in ${N_CASES_LIST}; do
    for seed in ${SEEDS}; do
      run_one "${n_cases}" "${seed}"
    done
  done
fi

wait

echo "[winner-dataeff] all requested jobs finished"
