#!/usr/bin/env bash
set -euo pipefail

python3 -u /Users/pierrickdeboer/Desktop/thesis/my_code/intermediate_model/ddm_sweep_model_a_alpha_study.py \
  --count 200 \
  --seed 42 \
  --sweep-name ddm_model_a_alpha_study_200 \
  --wandb-project model_a_ddm_alpha_study \
  --wandb-group model_a_ddm_alpha_study_200
