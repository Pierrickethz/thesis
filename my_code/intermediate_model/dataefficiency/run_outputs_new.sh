#!/usr/bin/env bash
set -euo pipefail

ROOT="${ROOT:-/cluster/home/pdeboer/thesis/my_code/intermediate_model}"
OUTPUT_ROOT="${OUTPUT_ROOT:-${ROOT}/dataefficiency/outputs_new}"
N_CASES_LIST="${N_CASES_LIST:-50 100 200 300 500 700 748}"
SEEDS="${SEEDS:-42 43 44}"
MODELS="${MODELS:-a step5}"
DEVICE="${DEVICE:-cuda}"
ARM="${ARM:-x0_progress_logmag_bwd2grad_wavy_dir150_early075}"
TRAIN_WAVINESS_FILTERS="${TRAIN_WAVINESS_FILTERS:-all}"

echo "[dataeff-new] root=${ROOT}"
echo "[dataeff-new] output_root=${OUTPUT_ROOT}"
echo "[dataeff-new] n_cases=${N_CASES_LIST}"
echo "[dataeff-new] seeds=${SEEDS}"
echo "[dataeff-new] models=${MODELS}"
echo "[dataeff-new] train_waviness_filters=${TRAIN_WAVINESS_FILTERS}"
mkdir -p "${OUTPUT_ROOT}"

run_model_a() {
  local n="$1"
  local seed="$2"
  echo
  echo "[dataeff-new:model-a] n=${n} seed=${seed}"
  cd "${ROOT}/model_a_newAE_kopie_new"
  MODEL_A_OUTPUT_ROOT="${OUTPUT_ROOT}" \
  MODEL_A_NCASES="${n}" \
  MODEL_A_SEED="${seed}" \
  MODEL_A_LOAD_AE=1 \
  MODEL_A_LOAD_DDM=0 \
  python run_pipeline.py
}

run_step5() {
  local n="$1"
  local seed="$2"
  for wav_filter in ${TRAIN_WAVINESS_FILTERS}; do
    echo
    echo "[dataeff-new:step5] n=${n} seed=${seed} arm=${ARM} train_waviness_filter=${wav_filter}"
    cd "${ROOT}/gradient_diffusion_model_step5"
    python run_arm.py "${ARM}" \
      --n_cases "${n}" \
      --seed "${seed}" \
      --device "${DEVICE}" \
      --output_root "${OUTPUT_ROOT}" \
      --train_waviness_filter "${wav_filter}"
  done
}

for n in ${N_CASES_LIST}; do
  for seed in ${SEEDS}; do
    for model_name in ${MODELS}; do
      case "${model_name}" in
        a|model_a) run_model_a "${n}" "${seed}" ;;
        step5|gradient) run_step5 "${n}" "${seed}" ;;
        *) echo "[dataeff-new] unknown model '${model_name}'" >&2; exit 2 ;;
      esac
    done
  done
done

echo "[dataeff-new] done"
