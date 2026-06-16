#!/usr/bin/env bash
set -euo pipefail

PYTHON_BIN="${PYTHON_BIN:-python3}"
DEVICE="${DEVICE:-cuda}"
EPOCHS="${EPOCHS:-4500}"
SEEDS="${SEEDS:-42 43 44}"
N_CASES_LIST="${N_CASES_LIST:-25 100 200 300 500 700 748}"
MAX_PARALLEL="${MAX_PARALLEL:-1}"
SKIP_DONE="${SKIP_DONE:-1}"
ARM="${ARM:-x0_progress_logmag}"

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "${ROOT}"

echo "[logmag-dataeff] root=${ROOT}"
echo "[logmag-dataeff] arm=${ARM} epochs=${EPOCHS} device=${DEVICE}"
echo "[logmag-dataeff] seeds=${SEEDS}"
echo "[logmag-dataeff] n_cases=${N_CASES_LIST}"
echo "[logmag-dataeff] max_parallel=${MAX_PARALLEL} skip_done=${SKIP_DONE}"

wait_for_slot() {
  while (( $(jobs -rp | wc -l | tr -d ' ') >= MAX_PARALLEL )); do
    sleep 30
  done
}

for n_cases in ${N_CASES_LIST}; do
  for seed in ${SEEDS}; do
    seed_tag=""
    if [[ "${seed}" != "42" ]]; then
      seed_tag="_s${seed}"
    fi
    out_dir="${ROOT}/outputs/gradient_ddpm_cp128_${ARM}_n${n_cases}${seed_tag}"
    ckpt="${out_dir}/best.pt"

    if [[ "${SKIP_DONE}" == "1" && -f "${ckpt}" ]]; then
      echo "[logmag-dataeff] skip existing n=${n_cases} seed=${seed}: ${ckpt}"
      continue
    fi

    wait_for_slot
    echo "[logmag-dataeff] start n=${n_cases} seed=${seed} -> ${out_dir}"
    "${PYTHON_BIN}" run_arm.py "${ARM}" \
      --epochs "${EPOCHS}" \
      --seed "${seed}" \
      --device "${DEVICE}" \
      --n_cases "${n_cases}" &
  done
done

wait

echo "[logmag-dataeff] all requested jobs finished"
