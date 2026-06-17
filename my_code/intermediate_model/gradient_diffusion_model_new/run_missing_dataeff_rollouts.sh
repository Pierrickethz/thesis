#!/usr/bin/env bash
set -euo pipefail

PYTHON_BIN="${PYTHON_BIN:-python}"
DEVICE="${DEVICE:-cuda}"
DDIM_STEPS="${DDIM_STEPS:-5}"
DELTA_CLIP="${DELTA_CLIP:-0.075}"
MAX_PARALLEL="${MAX_PARALLEL:-1}"
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
DATAEFF_OUTPUTS="${DATAEFF_OUTPUTS:-${ROOT}/../dataefficiency/outputs}"
PATTERN="${PATTERN:-gradient_ddpm_cp128_x0_progress_logmag_bwd2grad_wavy_dir150_early075_n*}"

cd "${ROOT}"

echo "[missing-rollouts] root=${ROOT}"
echo "[missing-rollouts] outputs=${DATAEFF_OUTPUTS}"
echo "[missing-rollouts] pattern=${PATTERN}"
echo "[missing-rollouts] clip=${DELTA_CLIP} ddim_steps=${DDIM_STEPS} device=${DEVICE}"
echo "[missing-rollouts] max_parallel=${MAX_PARALLEL}"

wait_for_slot() {
  while (( $(jobs -rp | wc -l | tr -d ' ') >= MAX_PARALLEL )); do
    sleep 10
  done
}

run_one() {
  local run_dir="$1"
  local ckpt="${run_dir}/best.pt"
  local out_dir="${run_dir}/diag_pipeline/rollout"
  local rollout_json="${out_dir}/rollout_eval_clip${DELTA_CLIP}.json"

  if [[ ! -f "${ckpt}" ]]; then
    echo "[missing-rollouts] skip missing checkpoint: ${run_dir}"
    return 0
  fi
  if [[ -f "${rollout_json}" ]]; then
    echo "[missing-rollouts] skip existing rollout: ${rollout_json}"
    return 0
  fi

  mkdir -p "${out_dir}"
  wait_for_slot
  echo "[missing-rollouts] start: ${run_dir}"
  "${PYTHON_BIN}" -m gradient_diffusion_model.rollout \
    --checkpoint "${ckpt}" \
    --out "${out_dir}" \
    --rollout_eval \
    --delta_clip "${DELTA_CLIP}" \
    --ddim_steps "${DDIM_STEPS}" \
    --device "${DEVICE}" &
}

shopt -s nullglob
run_dirs=("${DATAEFF_OUTPUTS}"/${PATTERN})
if (( ${#run_dirs[@]} == 0 )); then
  echo "[missing-rollouts] no run dirs matched"
  exit 0
fi

for run_dir in "${run_dirs[@]}"; do
  [[ -d "${run_dir}" ]] || continue
  run_one "${run_dir}"
done

wait

echo "[missing-rollouts] finished"
