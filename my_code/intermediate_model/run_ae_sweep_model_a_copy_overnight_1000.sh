#!/usr/bin/env bash

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"

cd "${REPO_ROOT}"

python3 "${REPO_ROOT}/my_code/intermediate_model/ae_sweep_model_a_copy.py" \
  --count 1000 \
  --seed 42 \
  --sweep-name "ae_only_model_a_copy_overnight_1000" \
  --wandb-project "model_a_copy_ae_sweep" \
  --wandb-group "model_a_copy_ae_sweep" \
  --batch-size-configs 50 \
  --batch-index 0
