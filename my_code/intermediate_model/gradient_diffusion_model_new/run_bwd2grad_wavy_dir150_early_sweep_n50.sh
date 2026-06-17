#!/usr/bin/env bash
set -euo pipefail

ROOT="${ROOT:-/cluster/home/pdeboer/thesis/my_code/intermediate_model/gradient_diffusion_model_step5}"
PYTHON_BIN="${PYTHON_BIN:-python3}"
EPOCHS="${EPOCHS:-4500}"
SEED="${SEED:-42}"
DEVICE="${DEVICE:-cuda}"
N_CASES="${N_CASES:-50}"
START_TERMINAL="${START_TERMINAL:-61}"

ARMS=(
  x0_progress_logmag_bwd2grad_wavy_dir150_early0125
  x0_progress_logmag_bwd2grad_wavy_dir150_early025
  x0_progress_logmag_bwd2grad_wavy_dir150_early0375
  x0_progress_logmag_bwd2grad_wavy_dir150_early050
  x0_progress_logmag_bwd2grad_wavy_dir150_early0625
  x0_progress_logmag_bwd2grad_wavy_dir150_early075
)

print_commands() {
  local i="${START_TERMINAL}"
  for arm in "${ARMS[@]}"; do
    echo "# Terminal ${i}"
    echo "cd ${ROOT} && source ~/myenv/bin/activate && ${PYTHON_BIN} run_arm.py ${arm} --epochs ${EPOCHS} --seed ${SEED} --device ${DEVICE} --n_cases ${N_CASES}"
    i=$((i + 1))
  done
}

if [[ "${1:-}" == "" || "${1:-}" == "--print" ]]; then
  print_commands
  exit 0
fi

idx="$1"
if ! [[ "${idx}" =~ ^[0-9]+$ ]] || (( idx < 1 || idx > ${#ARMS[@]} )); then
  echo "Usage: $0 [1-${#ARMS[@]}|--print]" >&2
  exit 2
fi

cd "${ROOT}"
source ~/myenv/bin/activate
"${PYTHON_BIN}" run_arm.py "${ARMS[$((idx - 1))]}" \
  --epochs "${EPOCHS}" \
  --seed "${SEED}" \
  --device "${DEVICE}" \
  --n_cases "${N_CASES}"
