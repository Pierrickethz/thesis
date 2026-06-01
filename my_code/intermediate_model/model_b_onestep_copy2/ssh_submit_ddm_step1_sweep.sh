#!/usr/bin/env bash

set -euo pipefail

CLUSTER_HOST="${CLUSTER_HOST:-pdeboer@euler.ethz.ch}"
REMOTE_ROOT="${REMOTE_ROOT:-/cluster/home/pdeboer/thesis}"
LOCAL_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
REL_MODEL_DIR="my_code/intermediate_model/model_b_onestep_copy2"
REMOTE_MODEL_DIR="${REMOTE_ROOT}/${REL_MODEL_DIR}"

echo "Syncing step-1 sweep files to ${CLUSTER_HOST}:${REMOTE_MODEL_DIR}"
rsync -av \
  "${LOCAL_ROOT}/${REL_MODEL_DIR}/model.py" \
  "${LOCAL_ROOT}/${REL_MODEL_DIR}/run_pipeline.py" \
  "${LOCAL_ROOT}/${REL_MODEL_DIR}/run_ddm_overnight_sweep.py" \
  "${LOCAL_ROOT}/${REL_MODEL_DIR}/cancel_ddm_sweep_jobs.sh" \
  "${LOCAL_ROOT}/${REL_MODEL_DIR}/submit_ddm_step1_sweep_slurm.sh" \
  "${CLUSTER_HOST}:${REMOTE_MODEL_DIR}/"

ssh "${CLUSTER_HOST}" "
set -euo pipefail
cd '${REMOTE_ROOT}'
chmod +x '${REMOTE_MODEL_DIR}/cancel_ddm_sweep_jobs.sh' '${REMOTE_MODEL_DIR}/submit_ddm_step1_sweep_slurm.sh'
'${REMOTE_MODEL_DIR}/cancel_ddm_sweep_jobs.sh' --yes
python3 '${REMOTE_MODEL_DIR}/run_ddm_overnight_sweep.py' --preset step1 --sweep-name ddm_step1_sweep --generate-only --count 180 --epochs \"\${MODEL_B_STEP1_EPOCHS:-300}\"
mkdir -p '${REMOTE_MODEL_DIR}/outputs/frac100/metrics/ddm_step1_sweep/slurm'
export WANDB_PROJECT=\"\${WANDB_PROJECT:-model-b-ddm-step1-onestep-rollout}\"
export WANDB_ENTITY=\"\${WANDB_ENTITY:-pdeboer-eth-z-rich}\"
sbatch '${REMOTE_MODEL_DIR}/submit_ddm_step1_sweep_slurm.sh'
"
