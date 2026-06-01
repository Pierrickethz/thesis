#!/usr/bin/env bash
#SBATCH --job-name=ddm_focus
#SBATCH --array=0-179%8
#SBATCH --time=24:00:00
#SBATCH --gpus=1
#SBATCH --cpus-per-task=4
#SBATCH --mem-per-cpu=4G
#SBATCH --output=/cluster/home/pdeboer/thesis/my_code/intermediate_model/model_b_onestep_copy2/outputs/frac100/metrics/ddm_focused_sweep/slurm/%A_%a.out
#SBATCH --error=/cluster/home/pdeboer/thesis/my_code/intermediate_model/model_b_onestep_copy2/outputs/frac100/metrics/ddm_focused_sweep/slurm/%A_%a.err

set -euo pipefail

ROOT="/cluster/home/pdeboer/thesis"
MODEL_DIR="${ROOT}/my_code/intermediate_model/model_b_onestep_copy2"
SWEEP_NAME="ddm_focused_sweep"
SWEEP_DIR="${MODEL_DIR}/outputs/frac100/metrics/${SWEEP_NAME}"

mkdir -p "${SWEEP_DIR}/slurm"
cd "${ROOT}"

if [ -f "${HOME}/myenv/bin/activate" ]; then
  # shellcheck disable=SC1091
  source "${HOME}/myenv/bin/activate"
elif [ -f "/cluster/home/pdeboer/myenv/bin/activate" ]; then
  # shellcheck disable=SC1091
  source "/cluster/home/pdeboer/myenv/bin/activate"
fi

export WANDB_PROJECT="${WANDB_PROJECT:-model-b-ddm-focused-lowend-sweep}"
export WANDB_ENTITY="${WANDB_ENTITY:-pdeboer-eth-z-rich}"
export WANDB_GROUP="${WANDB_GROUP:-ddm_focused_180}"
export WANDB_ACCOUNT_EMAIL="${WANDB_ACCOUNT_EMAIL:-pdeboer@ethz.ch}"
export MODEL_B_SWEEP_NAME="${SWEEP_NAME}"

python3 "${MODEL_DIR}/run_ddm_overnight_sweep.py" \
  --preset focused \
  --sweep-name "${SWEEP_NAME}" \
  --job-index "${SLURM_ARRAY_TASK_ID}" \
  --count 180 \
  --epochs "${MODEL_B_FOCUSED_EPOCHS:-300}" \
  --wandb \
  --wandb-project "${WANDB_PROJECT}" \
  --wandb-entity "${WANDB_ENTITY}" \
  --wandb-account-email "${WANDB_ACCOUNT_EMAIL}"
