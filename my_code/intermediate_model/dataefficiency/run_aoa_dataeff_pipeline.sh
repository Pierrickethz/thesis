#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
INTERMEDIATE_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
REPO_ROOT="$(cd "$INTERMEDIATE_DIR/../../.." && pwd)"

OUTROOT="${OUTROOT:-$SCRIPT_DIR/outputs}"
DATA_DIR="${DATA_DIR:-$REPO_ROOT/external/OptimizingDiffusionSciTech2024-main/data/biased_data}"
DEVICE="${DEVICE:-cuda}"
EPOCHS="${EPOCHS:-3000}"
NS_CSV="${NS:-50,100,200,300,500,700,748}"
SEEDS_CSV="${SEEDS:-42,43,44}"
GRADIENT_PATTERN="${GRADIENT_PATTERN:-gradient_ddpm_cp128_x0_progress_logmag_bwd2grad_wavy_dir150_early075_n*}"

find_ae_checkpoint() {
  local candidates=(
    "${AE_CKPT:-}"
    "$INTERMEDIATE_DIR/wavy_ae/outputs/wavy_ae_cp128/wavy_ae_best.pt"
    "$REPO_ROOT/wavy_ae/outputs/wavy_ae_cp128/wavy_ae_best.pt"
  )
  for candidate in "${candidates[@]}"; do
    if [[ -n "$candidate" && -f "$candidate" ]]; then
      printf '%s\n' "$candidate"
      return 0
    fi
  done
  return 1
}

AE_CKPT_RESOLVED="$(find_ae_checkpoint)" || {
  echo "[aoa-pipeline] could not find wavy_ae_best.pt."
  echo "[aoa-pipeline] set AE_CKPT=/path/to/wavy_ae_best.pt and rerun."
  exit 1
}

IFS=',' read -r -a NS_ARRAY <<< "$NS_CSV"
IFS=',' read -r -a SEEDS_ARRAY <<< "$SEEDS_CSV"

echo "[aoa-pipeline] INTERMEDIATE_DIR=$INTERMEDIATE_DIR"
echo "[aoa-pipeline] OUTROOT=$OUTROOT"
echo "[aoa-pipeline] DATA_DIR=$DATA_DIR"
echo "[aoa-pipeline] AE_CKPT=$AE_CKPT_RESOLVED"
echo "[aoa-pipeline] DEVICE=$DEVICE EPOCHS=$EPOCHS"
echo "[aoa-pipeline] NS=$NS_CSV SEEDS=$SEEDS_CSV"

test -d "$OUTROOT"
test -d "$DATA_DIR"
test -f "$AE_CKPT_RESOLVED"

if [[ "${SKIP_MODEL_A:-0}" != "1" ]]; then
  echo "[aoa-pipeline] 1/4 refresh Model A direct final-AoA heads"
  cd "$INTERMEDIATE_DIR/model_a_newAE_kopie_new"
  python refresh_dataeff_aoa_metrics_a.py \
    --outputs_root "$OUTROOT" \
    --pattern "model_a_newAE_kopie_new_n*" \
    --device "$DEVICE" \
    --epochs "$EPOCHS" \
    --backup \
    --save_head
else
  echo "[aoa-pipeline] 1/4 skip Model A refresh"
fi

if [[ "${SKIP_STEP5_DELTA:-0}" != "1" ]]; then
  echo "[aoa-pipeline] 2/4 refresh Gradient Diffusion Step5 delta-AoA heads"
  cd "$INTERMEDIATE_DIR/gradient_diffusion_model_step5"
  python refresh_dataeff_aoa_metrics_step5.py \
    --outputs_root "$OUTROOT" \
    --pattern "$GRADIENT_PATTERN" \
    --device "$DEVICE" \
    --epochs "$EPOCHS" \
    --data_dir "$DATA_DIR" \
    --ae_checkpoint "$AE_CKPT_RESOLVED" \
    --backup \
    --save_head
else
  echo "[aoa-pipeline] 2/4 skip Step5 delta-AoA refresh"
fi

if [[ "${SKIP_AOA_PATH:-0}" != "1" ]]; then
  echo "[aoa-pipeline] 3/4 train direct alpha_next AoA-Path heads for Gradient Diffusion Step5"
  cd "$INTERMEDIATE_DIR/AoA_Path"
  for n in "${NS_ARRAY[@]}"; do
    n="$(echo "$n" | xargs)"
    for seed in "${SEEDS_ARRAY[@]}"; do
      seed="$(echo "$seed" | xargs)"
      suffix=""
      if [[ "$seed" != "42" ]]; then
        suffix="_s${seed}"
      fi
      run_dir="$OUTROOT/gradient_ddpm_cp128_x0_progress_logmag_bwd2grad_wavy_dir150_early075_n${n}${suffix}"
      if [[ ! -d "$run_dir" ]]; then
        echo "[aoa-pipeline] skip missing run dir: $run_dir"
        continue
      fi
      echo "[aoa-pipeline] AoA-Path Gradient Step5 n=$n seed=$seed"
      python run_aoa_path.py \
        --model b \
        --n_cases "$n" \
        --seed "$seed" \
        --epochs "$EPOCHS" \
        --device "$DEVICE" \
        --data_dir "$DATA_DIR" \
        --ae_checkpoint "$AE_CKPT_RESOLVED" \
        --attach_run_dir "$run_dir"
    done
  done
else
  echo "[aoa-pipeline] 3/4 skip AoA-Path refresh"
fi

echo "[aoa-pipeline] 4/4 plot AoA 3-curve data efficiency"
cd "$SCRIPT_DIR"
python plot_aoa_dataeff_3curves.py \
  --outputs_root "$OUTROOT" \
  --ns "$NS_CSV" \
  --seeds "$SEEDS_CSV"

echo "[aoa-pipeline] done"
echo "[aoa-pipeline] plot: $OUTROOT/data_efficiency_aoa_mae_3curves.png"
