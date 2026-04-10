#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

python3 -u "${SCRIPT_DIR}/ddm_sweep_model_kandidat1_1_refine_from_results.py" \
  --count 36 \
  --seed 42 \
  --device auto \
  --source-sweep-name ddm_model_kandidat1_1_stage1 \
  --sweep-name ddm_model_kandidat1_1_bayes_refine \
  --wandb-project model_kandidat1_1_ddm_refine \
  --wandb-group model_kandidat1_1_ddm_refine \
  --objective combined \
  --top-k 8 \
  --warmstart-from-baseline
