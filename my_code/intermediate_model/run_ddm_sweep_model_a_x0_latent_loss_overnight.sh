#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

python3 -u "${SCRIPT_DIR}/ddm_sweep_model_a_x0_latent_loss.py" \
  --count 30 \
  --seed 42 \
  --device cpu \
  --sweep-name ddm_model_a_x0_latent_loss_overnight \
  --wandb-project model_a_ddm_x0_latent_loss \
  --wandb-group model_a_ddm_x0_latent_loss_overnight
