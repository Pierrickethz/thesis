#!/usr/bin/env bash
set -euo pipefail

cd /cluster/home/pdeboer/thesis/my_code/intermediate_model/gradient_diffusion_model_step5

RUN_DIR="/cluster/home/pdeboer/thesis/my_code/intermediate_model/dataefficiency/outputs/gradient_ddpm_cp128_x0_progress_logmag_bwd2grad_wavy_dir150_early075_n748"
OUT_DIR="${RUN_DIR}/diag_pipeline/trajectory_nonsmoothness"

python -u analyze_step5_trajectory_nonsmoothness.py \
  --checkpoint "${RUN_DIR}/best.pt" \
  --device auto \
  --batch-size 256 \
  --out "${OUT_DIR}"
