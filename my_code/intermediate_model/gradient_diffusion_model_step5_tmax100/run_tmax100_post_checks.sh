#!/usr/bin/env bash
set -euo pipefail

ROOT="${ROOT:-/cluster/home/pdeboer/thesis}"
DEVICE="${DEVICE:-cuda}"
BATCH_SIZE="${BATCH_SIZE:-128}"
QUICK_MAX_PAIRS="${QUICK_MAX_PAIRS:-512}"

CKPT="${CKPT:-$ROOT/my_code/intermediate_model/dataefficiency/outputs_new/gradient_ddpm_cp128_x0_progress_logmag_bwd2grad_wavy_dir150_early075_tmax100_n748/best.pt}"
DATA_DIR="${DATA_DIR:-$ROOT/external/OptimizingDiffusionSciTech2024-main/data/biased_data}"

MODEL_DIR="my_code/intermediate_model/gradient_diffusion_model_step5_tmax100"

ONE_SHOT_OUT="$MODEL_DIR/outputs/one_shot_prediction_multi_t"
TEACHER_OUT="$MODEL_DIR/outputs/one_step_mse_by_noise_t"
REVERSE_QUICK_OUT="$MODEL_DIR/outputs/teacher_vs_free_reverse_quick"

cd "$ROOT"

echo "[tmax100 checks] checkpoint: $CKPT"
echo "[tmax100 checks] data_dir  : $DATA_DIR"
echo "[tmax100 checks] device    : $DEVICE"

echo
echo "[1/4] Geometry checks at t=30 and t=100"
python "$MODEL_DIR/pipeline_test_one_shot_prediction.py" \
  --checkpoint "$CKPT" \
  --data-dir "$DATA_DIR" \
  --device "$DEVICE" \
  --batch-size "$BATCH_SIZE" \
  --skip-mse \
  --pair-indices 0 400 1200 \
  --denoise-timesteps 30 100 \
  --out "$ONE_SHOT_OUT"

echo
echo "[2/4] Plot geometry MSE vs noise t"
python "$MODEL_DIR/plot_multi_t_geometry_mse.py" \
  "$ONE_SHOT_OUT/single_step_geometry"

echo
echo "[3/4] Teacher-forced MSE over all test pairs"
python "$MODEL_DIR/pipeline_test_one_shot_prediction.py" \
  --checkpoint "$CKPT" \
  --data-dir "$DATA_DIR" \
  --device "$DEVICE" \
  --batch-size "$BATCH_SIZE" \
  --mse-mode teacher_forced \
  --skip-geometry \
  --out "$TEACHER_OUT"

echo
echo "[4/4] Free reverse-chain quick MSE from pure noise"
python "$MODEL_DIR/pipeline_test_one_shot_prediction.py" \
  --checkpoint "$CKPT" \
  --data-dir "$DATA_DIR" \
  --device "$DEVICE" \
  --batch-size "$BATCH_SIZE" \
  --max-pairs "$QUICK_MAX_PAIRS" \
  --mse-mode reverse \
  --skip-geometry \
  --out "$REVERSE_QUICK_OUT"

echo
echo "[tmax100 checks] done"
echo "Geometry MSE vs t:"
echo "  $ROOT/$ONE_SHOT_OUT/single_step_geometry/single_step_geometry_mse_vs_noise_t.png"
echo "Geometry t=30:"
echo "  $ROOT/$ONE_SHOT_OUT/single_step_geometry/test_single_step_geometry_t0030.png"
echo "Geometry t=100:"
echo "  $ROOT/$ONE_SHOT_OUT/single_step_geometry/test_single_step_geometry_t0100.png"
echo "Teacher-forced raw MSE:"
echo "  $ROOT/$TEACHER_OUT/mse_progress/test_teacher_forced_raw_delta_mse_progress.png"
echo "Reverse-chain raw MSE quick:"
echo "  $ROOT/$REVERSE_QUICK_OUT/mse_progress/test_reverse_chain_raw_delta_mse_progress.png"
