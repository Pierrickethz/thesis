#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

python3 -u "${SCRIPT_DIR}/eval_x0_latent_loss_best_val.py" \
  --sweep-name ddm_model_a_x0_latent_loss_overnight \
  --seed 42 \
  --device cpu
