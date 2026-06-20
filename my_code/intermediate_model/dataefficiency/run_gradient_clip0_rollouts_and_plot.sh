#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
DATAEFF="${ROOT}/dataefficiency"
STEP5="${ROOT}/gradient_diffusion_model_step5"
OUTPUT_ROOT="${OUTPUT_ROOT:-${DATAEFF}/outputs_new}"
PATTERN="${PATTERN:-gradient_ddpm_cp128_x0_progress_logmag_bwd2grad_wavy_dir150_early075_n*}"
DEVICE="${DEVICE:-cuda}"
MPLCONFIGDIR="${MPLCONFIGDIR:-${TMPDIR:-/tmp}/mpl}"
export MPLCONFIGDIR

echo "[clip0] output_root=${OUTPUT_ROOT}"
echo "[clip0] pattern=${PATTERN}"
echo "[clip0] device=${DEVICE}"

python -m py_compile "${STEP5}/gradient_diffusion_model/rollout.py" "${DATAEFF}/plot_data_efficiency.py"

shopt -s nullglob
runs=("${OUTPUT_ROOT}"/${PATTERN})
if [ "${#runs[@]}" -eq 0 ]; then
  echo "[clip0] no runs matched" >&2
  exit 1
fi

for run_dir in "${runs[@]}"; do
  [ -d "${run_dir}" ] || continue
  ckpt="${run_dir}/best.pt"
  if [ ! -f "${ckpt}" ]; then
    echo "[clip0] skip missing checkpoint: ${ckpt}"
    continue
  fi
  out_dir="${run_dir}/plots"
  out_json="${out_dir}/rollout_eval_clip0.0.json"
  if [ -f "${out_json}" ]; then
    echo "[clip0] exists: ${out_json}"
    continue
  fi
  echo "[clip0] running: ${run_dir}"
  PYTHONPATH="${STEP5}:${PYTHONPATH:-}" python -m gradient_diffusion_model.rollout \
    --checkpoint "${ckpt}" \
    --out "${out_dir}" \
    --device "${DEVICE}" \
    --rollout_eval \
    --delta_clip 0.0
done

cd "${DATAEFF}"
python plot_data_efficiency.py --output-dir "${OUTPUT_ROOT}" --verbose

echo
echo "[clip0] check gradient rows:"
grep gradient_diffusion_model "${OUTPUT_ROOT}/data_efficiency_seed_metrics.csv" | head -5 || true
