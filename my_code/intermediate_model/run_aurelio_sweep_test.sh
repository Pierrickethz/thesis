#!/usr/bin/env bash

set -euo pipefail

REPO_ROOT="/cluster/home/pdeboer/thesis"
SCRIPT_DIR="${REPO_ROOT}/my_code/intermediate_model"

cd "${REPO_ROOT}"

python3 "${SCRIPT_DIR}/aurelio_sweep.py" \
  --mode random-search \
  --count 2 \
  --objective val_xy_mse \
  --project aurelio-ddm-sweep \
  --group aurelio_test_2runs \
  --output-name aurelio_sweep_test
