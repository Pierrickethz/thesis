#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")"
source ~/myenv/bin/activate
python3 diag_pipeline.py \
  --checkpoint outputs/gradient_ddpm_cp128_x0_progress_logmag_n50/best.pt \
  --device cuda \
  --max_samples 512
