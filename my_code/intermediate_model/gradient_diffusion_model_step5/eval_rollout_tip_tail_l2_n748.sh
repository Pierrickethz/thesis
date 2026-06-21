#!/usr/bin/env bash
set -euo pipefail

cd /cluster/home/pdeboer/thesis/my_code/intermediate_model/gradient_diffusion_model_step5

RUN_DIR="/cluster/home/pdeboer/thesis/my_code/intermediate_model/dataefficiency/outputs/gradient_ddpm_cp128_x0_progress_logmag_bwd2grad_wavy_dir150_early075_n748"
OUT_DIR="${RUN_DIR}/diag_pipeline/rollout_tip_tail_l2"

python -u eval_rollout_tip_tail_l2.py \
  --run-dir "${RUN_DIR}" \
  --checkpoint "${RUN_DIR}/best.pt" \
  --out "${OUT_DIR}" \
  --device auto \
  --ddim-steps 5 \
  --clips 0.075 0.0
