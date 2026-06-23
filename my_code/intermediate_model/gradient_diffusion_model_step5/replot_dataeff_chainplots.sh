#!/usr/bin/env bash
# Overwrite the renamed explanatory chain plots for all finished dataefficiency
# runs of the best early075 arm, across n50..n748 and seeds 42/43/44.
#
# Cluster usage:
#   cd /cluster/home/pdeboer/thesis/my_code/intermediate_model/gradient_diffusion_model_step5
#   ./replot_dataeff_chainplots.sh
#
# Useful overrides:
#   DEVICE=cpu ./replot_dataeff_chainplots.sh
#   N_CASES_LIST="50 748" SEEDS="42 43 44" ./replot_dataeff_chainplots.sh
#   OVERWRITE=0 ./replot_dataeff_chainplots.sh
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PYTHON_BIN="${PYTHON_BIN:-python}"
DEVICE="${DEVICE:-cuda}"
OVERWRITE="${OVERWRITE:-1}"
BACKUP="${BACKUP:-1}"
N_STEPS="${N_STEPS:-3}"
PLOT="${PLOT:-both}"
IDX="${IDX:-108}"
DDIM_CASE_NUM="${DDIM_CASE_NUM:-1081}"
DDIM_SLICE_CURR="${DDIM_SLICE_CURR:-}"
N_CASES_LIST="${N_CASES_LIST:-50 100 200 300 500 700 748}"
SEEDS="${SEEDS:-42 43 44}"
ARM="${ARM:-x0_progress_logmag_bwd2grad_wavy_dir150_early075}"
PREFIX="${PREFIX:-gradient_ddpm_cp128_${ARM}}"
export MPLCONFIGDIR="${MPLCONFIGDIR:-/tmp/matplotlib}"
export XDG_CACHE_HOME="${XDG_CACHE_HOME:-/tmp/xdg-cache-${USER:-pdeboer}}"
mkdir -p "${MPLCONFIGDIR}" "${XDG_CACHE_HOME}"

if [[ -d "/cluster/home/pdeboer/thesis/my_code/intermediate_model/dataefficiency/outputs" ]]; then
  DATAEFF_OUTPUTS="${DATAEFF_OUTPUTS:-/cluster/home/pdeboer/thesis/my_code/intermediate_model/dataefficiency/outputs}"
else
  DATAEFF_OUTPUTS="${DATAEFF_OUTPUTS:-${ROOT}/../dataefficiency/outputs}"
fi

DATA_DIR="${DATA_DIR:-}"
if [[ -z "${DATA_DIR}" && -d "/cluster/home/pdeboer/thesis/external/OptimizingDiffusionSciTech2024-main/data/biased_data" ]]; then
  DATA_DIR="/cluster/home/pdeboer/thesis/external/OptimizingDiffusionSciTech2024-main/data/biased_data"
fi

echo "[chainplot-replot] root=${ROOT}"
echo "[chainplot-replot] outputs=${DATAEFF_OUTPUTS}"
echo "[chainplot-replot] arm=${ARM}"
echo "[chainplot-replot] n_cases=${N_CASES_LIST}"
echo "[chainplot-replot] seeds=${SEEDS}"
echo "[chainplot-replot] device=${DEVICE} overwrite=${OVERWRITE} backup=${BACKUP} plot=${PLOT} idx=${IDX} ddim_case=${DDIM_CASE_NUM} ddim_slice=${DDIM_SLICE_CURR:-middle}"

if [[ -f "${HOME}/myenv/bin/activate" ]]; then
  # shellcheck source=/dev/null
  source "${HOME}/myenv/bin/activate"
fi

cd "${ROOT}"

ok=0
skipped=0
for n_cases in ${N_CASES_LIST}; do
  for seed in ${SEEDS}; do
    suffixes=()
    if [[ "${seed}" == "42" ]]; then
      suffixes+=("")
      suffixes+=("_s42")
    else
      suffixes+=("_s${seed}")
    fi

    found=0
    for seed_suffix in "${suffixes[@]}"; do
      run_dir="${DATAEFF_OUTPUTS}/${PREFIX}_n${n_cases}${seed_suffix}"
      if [[ ! -d "${run_dir}" ]]; then
        continue
      fi
      found=1
      echo ""
      echo "======================================================================"
      echo "[chainplot-replot] n=${n_cases} seed=${seed} run=${run_dir}"

      args=(replot_dataeff_chainplots.py
        --run_dir "${run_dir}"
        --device "${DEVICE}"
        --plot "${PLOT}"
        --n_steps "${N_STEPS}"
        --idx "${IDX}")
      if [[ -n "${DDIM_CASE_NUM}" ]]; then
        args+=(--ddim_case_num "${DDIM_CASE_NUM}")
      fi
      if [[ -n "${DDIM_SLICE_CURR}" ]]; then
        args+=(--ddim_slice_curr "${DDIM_SLICE_CURR}")
      fi
      if [[ -n "${DATA_DIR}" ]]; then
        args+=(--data_dir "${DATA_DIR}")
      fi
      if [[ "${OVERWRITE}" == "1" ]]; then
        args+=(--overwrite)
      fi
      if [[ "${BACKUP}" == "1" ]]; then
        args+=(--backup)
      fi

      "${PYTHON_BIN}" "${args[@]}"
      ok=$((ok + 1))
    done

    if [[ "${found}" == "0" ]]; then
      echo "[chainplot-replot] skip missing n=${n_cases} seed=${seed}"
      skipped=$((skipped + 1))
    fi
  done
done

echo ""
echo "[chainplot-replot] finished: processed=${ok} missing=${skipped}"
