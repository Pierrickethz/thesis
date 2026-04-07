#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

python3 -u "${SCRIPT_DIR}/ddm_sweep_model_a_arch_variants.py" \
  --count 21 \
  --seed 42 \
  --device cpu \
  --warmstart-from-best \
  --sweep-name ddm_model_a_arch_variants_overnight \
  --wandb-project model_a_ddm_arch_variants \
  --wandb-group model_a_ddm_arch_variants_overnight
