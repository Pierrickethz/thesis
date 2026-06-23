#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")"

python -m py_compile refresh_dataeff_rollout_metrics_step5.py

MPLCONFIGDIR="${TMPDIR:-/tmp}/mpl" python refresh_dataeff_rollout_metrics_step5.py \
  --outputs_root ../dataefficiency/outputs_new \
  --outputs_root ../dataefficiency/outputs \
  --pattern 'gradient_ddpm_cp128_x0_progress_logmag_bwd2grad_wavy_dir150_early075_n*' \
  --clip 0.0 \
  --backup

echo
echo "[check] n748 outputs_new rollout clip=0.0 fields:"
jq '.DDM.generation_metrics | {
  rollout_clip_0_0_xy_mse,
  rollout_clip_0_0_xy_mse_median,
  rollout_clip_0_0_n_cases,
  rollout_clip_0_0_source
}' ../dataefficiency/outputs_new/gradient_ddpm_cp128_x0_progress_logmag_bwd2grad_wavy_dir150_early075_n748/metrics/metrics_summary_readable.json
