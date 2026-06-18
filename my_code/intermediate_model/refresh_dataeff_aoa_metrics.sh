#!/usr/bin/env bash
set -euo pipefail

ROOT="${ROOT:-/cluster/home/pdeboer/thesis/my_code/intermediate_model}"
OUTPUTS_ROOT="${OUTPUTS_ROOT:-${ROOT}/dataefficiency/outputs}"
MODEL="${MODEL:-both}"  # a | step5 | both
N_CASES_LIST="${N_CASES_LIST:-50 100 200 300 500 700 748}"
SEEDS="${SEEDS:-42 43 44}"
DEVICE="${DEVICE:-cuda}"
EPOCHS="${EPOCHS:-3000}"
BACKUP="${BACKUP:-1}"
SAVE_HEAD="${SAVE_HEAD:-1}"
RELABEL_PLOTS="${RELABEL_PLOTS:-1}"

echo "[aoa-refresh] root=${ROOT}"
echo "[aoa-refresh] outputs=${OUTPUTS_ROOT}"
echo "[aoa-refresh] model=${MODEL} n_cases=${N_CASES_LIST} seeds=${SEEDS} device=${DEVICE} epochs=${EPOCHS} relabel_plots=${RELABEL_PLOTS}"

build_pattern() {
  local prefix="$1"
  local n="$2"
  local seed="$3"
  if [[ "${seed}" == "42" ]]; then
    printf "%s_n%s" "${prefix}" "${n}"
  else
    printf "%s_n%s_s%s" "${prefix}" "${n}" "${seed}"
  fi
}

run_a() {
  cd "${ROOT}/model_a_newAE_kopie_new"
  for n in ${N_CASES_LIST}; do
    for seed in ${SEEDS}; do
      pattern="$(build_pattern "model_a_newAE_kopie_new" "${n}" "${seed}")"
      echo
      echo "[aoa-refresh:model-a] pattern=${pattern}"
      cmd=(python refresh_dataeff_aoa_metrics_a.py
        --outputs_root "${OUTPUTS_ROOT}"
        --pattern "${pattern}"
        --device "${DEVICE}"
        --epochs "${EPOCHS}")
      [[ "${BACKUP}" == "1" ]] && cmd+=(--backup)
      [[ "${SAVE_HEAD}" == "1" ]] && cmd+=(--save_head)
      [[ "${RELABEL_PLOTS}" == "1" ]] && cmd+=(--relabel_plot)
      "${cmd[@]}"
    done
  done
}

run_step5() {
  cd "${ROOT}/gradient_diffusion_model_step5"
  local prefix="gradient_ddpm_cp128_x0_progress_logmag_bwd2grad_wavy_dir150_early075"
  for n in ${N_CASES_LIST}; do
    for seed in ${SEEDS}; do
      pattern="$(build_pattern "${prefix}" "${n}" "${seed}")"
      echo
      echo "[aoa-refresh:step5] pattern=${pattern}"
      cmd=(python refresh_dataeff_aoa_metrics_step5.py
        --outputs_root "${OUTPUTS_ROOT}"
        --pattern "${pattern}"
        --device "${DEVICE}"
        --epochs "${EPOCHS}")
      [[ "${BACKUP}" == "1" ]] && cmd+=(--backup)
      [[ "${SAVE_HEAD}" == "1" ]] && cmd+=(--save_head)
      "${cmd[@]}"
    done
  done
}

case "${MODEL}" in
  a) run_a ;;
  step5) run_step5 ;;
  both)
    run_a
    run_step5
    ;;
  *)
    echo "[aoa-refresh] unknown MODEL='${MODEL}' (use a, step5, both)" >&2
    exit 2
    ;;
esac

echo "[aoa-refresh] done"
