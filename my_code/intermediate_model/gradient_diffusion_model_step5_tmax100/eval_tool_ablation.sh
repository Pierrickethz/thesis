#!/usr/bin/env bash
set -euo pipefail

PYTHON_BIN="${PYTHON_BIN:-python}"
DEVICE="${DEVICE:-cuda}"
MAX_SAMPLES="${MAX_SAMPLES:-512}"
WAIT="${WAIT:-0}"
SLEEP_SECONDS="${SLEEP_SECONDS:-300}"
N_CASES="${N_CASES:-}"
ONLY_FINISHED="${ONLY_FINISHED:-0}"
VALIDATE_DIAG="${VALIDATE_DIAG:-1}"

SUITE="${SUITE:-current}"
if [[ "${SUITE}" == "next" ]]; then
  ARMS=(
    x0_progress_isw4
    x0_progress_bigstepw
    x0_progress_early_bigstepw
    x0_progress_wavy_bigstepw
  )
elif [[ "${SUITE}" == "logmag_next" ]]; then
  ARMS=(
    x0_progress_logmag_bigstepw
    x0_progress_logmag_early_bigstepw
    x0_progress_logmag_wavy_bigstepw
  )
elif [[ "${SUITE}" == "beta_sweep" ]]; then
  ARMS=(
    x0_progress_logmag_beta005
    x0_progress_logmag_beta002
    x0_progress_logmag_beta001
  )
elif [[ "${SUITE}" == "logmag_n50_sweep" ]]; then
  ARMS=(
    x0_progress_logmag001
    x0_progress_logmag002
    x0_progress_logmag010
    x0_progress_logmag_dir005
    x0_progress_logmag_early_dir005
    x0_progress_logmag_wavy_dir005
    x0_progress_logmag_wavw05
    x0_progress_logmag_early_bigstep_soft
    x0_progress_logmag_wavy_bigstep_soft
    x0_progress_logmag_lr5e5
    x0_progress_logmag_lr2e4
    x0_progress_logmag_wide96
  )
elif [[ "${SUITE}" == "logmag_strength_n50" ]]; then
  ARMS=(
    x0_progress_logmag0005
    x0_progress_logmag001
    x0_progress_logmag002
    x0_progress_logmag0035
    x0_progress_logmag
    x0_progress_logmag0075
    x0_progress_logmag010
    x0_progress_logmag015
  )
elif [[ "${SUITE}" == "logmag_step_n50" ]]; then
  ARMS=(
    x0_progress_logmag_bwd2grad
    x0_progress_logmag_step2
    x0_progress_logmag_step3
    x0_progress_logmag_step5
  )
elif [[ "${SUITE}" == "step5_second_try_n50" ]]; then
  ARMS=(
    x0_progress_logmag0035
    x0_progress_logmag_beta002
    x0_progress_logmag_beta001
    x0_progress_logmag0035_beta002
    x0_progress_logmag0035_beta001
    x0_progress_logmag_bwd2grad
    x0_progress_logmag0035_bwd2grad
    x0_progress_logmag0035_dir002
    x0_progress_logmag0035_wavy_dir002
  )
elif [[ "${SUITE}" == "logmag_refine_n50" ]]; then
  ARMS=(
    x0_progress_logmag_lr5e5_dir002
    x0_progress_logmag_lr5e5_early_dir002
    x0_progress_logmag_lr5e5_early_dir005
    x0_progress_logmag_lr5e5_wavy_dir002
    x0_progress_logmag_lr5e5_wavw025
    x0_progress_logmag_lr5e5_wavw05
  )
elif [[ "${SUITE}" == "logmag_state_n50" ]]; then
  ARMS=(
    x0_progress_logmag_stateaug025
    x0_progress_logmag_stateaug050
    x0_progress_logmag_stateaug_all025
    x0_progress_logmag_lr5e5_stateaug025
    x0_progress_logmag_lr5e5_stateaug050
    x0_progress_logmag_lr5e5_stateaug025_dir002
  )
elif [[ "${SUITE}" == "logmag_nextgen_n50" ]]; then
  ARMS=(
    x0_progress_logmag_selfcond
    x0_progress_logmag_selfcond_lr5e5
    x0_progress_logmag_selfcond_stateaug025
    x0_progress_logmag_selfcond_lr5e5_stateaug025
    x0_progress_logmag_dirvec005
    x0_progress_logmag_early_dirvec005
    x0_progress_logmag_lr5e5_early_dirvec005
    x0_progress_logmag_early_specialist
    x0_progress_logmag_lr5e5_early_specialist
  )
elif [[ "${SUITE}" == "logmag_history_n50" ]]; then
  ARMS=(
    x0_progress_logmag_hist_init
    x0_progress_logmag_hist_delta
    x0_progress_logmag_hist_both
  )
elif [[ "${SUITE}" == "bwd2grad_wavy_dir_n50" ]]; then
  ARMS=(
    x0_progress_logmag_bwd2grad
    x0_progress_logmag_bwd2grad_wavy_dir005
    x0_progress_logmag_bwd2grad_wavy_dir010
    x0_progress_logmag_bwd2grad_wavy_dir020
    x0_progress_logmag_bwd2grad_wavy_dir050
    x0_progress_logmag_bwd2grad_wavy_dir100
  )
elif [[ "${SUITE}" == "bwd2grad_wavy_dir_high_n50" ]]; then
  ARMS=(
    x0_progress_logmag_bwd2grad_wavy_dir100
    x0_progress_logmag_bwd2grad_wavy_dir125
    x0_progress_logmag_bwd2grad_wavy_dir150
    x0_progress_logmag_bwd2grad_wavy_dir200
    x0_progress_logmag_bwd2grad_wavy_dir300
    x0_progress_logmag_bwd2grad_wavy_dir400
    x0_progress_logmag_bwd2grad_wavy_dir500
  )
elif [[ "${SUITE}" == "bwd2grad_wavy_dir150_logmag_n50" ]]; then
  ARMS=(
    x0_progress_logmag_bwd2grad_wavy_dir150
    x0_progress_logmag0005_bwd2grad_wavy_dir150
    x0_progress_logmag001_bwd2grad_wavy_dir150
    x0_progress_logmag002_bwd2grad_wavy_dir150
    x0_progress_logmag0035_bwd2grad_wavy_dir150
    x0_progress_logmag0075_bwd2grad_wavy_dir150
    x0_progress_logmag010_bwd2grad_wavy_dir150
  )
elif [[ "${SUITE}" == "bwd2grad_wavy_dir150_early_n50" ]]; then
  ARMS=(
    x0_progress_logmag_bwd2grad_wavy_dir150
    x0_progress_logmag_bwd2grad_wavy_dir150_early0125
    x0_progress_logmag_bwd2grad_wavy_dir150_early025
    x0_progress_logmag_bwd2grad_wavy_dir150_early0375
    x0_progress_logmag_bwd2grad_wavy_dir150_early050
    x0_progress_logmag_bwd2grad_wavy_dir150_early0625
    x0_progress_logmag_bwd2grad_wavy_dir150_early075
  )
elif [[ "${SUITE}" == "best_early075" ]]; then
  ARMS=(
    x0_progress_logmag_bwd2grad_wavy_dir150_early075
  )
elif [[ "${SUITE}" == "all" ]]; then
  ARMS=(
    x0_progress_logmag
    x0_progress_wavw
    x0_progress_early_dir
    x0_progress_wavy_dir
    x0_progress_early_wavy_dir
    x0_progress_isw4
    x0_progress_bigstepw
    x0_progress_early_bigstepw
    x0_progress_wavy_bigstepw
    x0_progress_logmag_bigstepw
    x0_progress_logmag_early_bigstepw
    x0_progress_logmag_wavy_bigstepw
    x0_progress_logmag_beta005
    x0_progress_logmag_beta002
    x0_progress_logmag_beta001
    x0_progress_logmag_bwd2grad
    x0_progress_logmag_step2
    x0_progress_logmag_step3
    x0_progress_logmag_step5
    x0_progress_logmag0005
    x0_progress_logmag001
    x0_progress_logmag002
    x0_progress_logmag0035
    x0_progress_logmag0075
    x0_progress_logmag010
    x0_progress_logmag015
    x0_progress_logmag_dir005
    x0_progress_logmag_early_dir005
    x0_progress_logmag_wavy_dir005
    x0_progress_logmag_wavw05
    x0_progress_logmag_early_bigstep_soft
    x0_progress_logmag_wavy_bigstep_soft
    x0_progress_logmag_lr5e5
    x0_progress_logmag_lr2e4
    x0_progress_logmag_wide96
    x0_progress_logmag_lr5e5_dir002
    x0_progress_logmag_lr5e5_early_dir002
    x0_progress_logmag_lr5e5_early_dir005
    x0_progress_logmag_lr5e5_wavy_dir002
    x0_progress_logmag_lr5e5_wavw025
    x0_progress_logmag_lr5e5_wavw05
    x0_progress_logmag_stateaug025
    x0_progress_logmag_stateaug050
    x0_progress_logmag_stateaug_all025
    x0_progress_logmag_lr5e5_stateaug025
    x0_progress_logmag_lr5e5_stateaug050
    x0_progress_logmag_lr5e5_stateaug025_dir002
    x0_progress_logmag_selfcond
    x0_progress_logmag_selfcond_lr5e5
    x0_progress_logmag_selfcond_stateaug025
    x0_progress_logmag_selfcond_lr5e5_stateaug025
    x0_progress_logmag_dirvec005
    x0_progress_logmag_early_dirvec005
    x0_progress_logmag_lr5e5_early_dirvec005
    x0_progress_logmag_early_specialist
    x0_progress_logmag_lr5e5_early_specialist
    x0_progress_logmag_hist_init
    x0_progress_logmag_hist_delta
    x0_progress_logmag_hist_both
    x0_progress_logmag_bwd2grad_wavy_dir005
    x0_progress_logmag_bwd2grad_wavy_dir010
    x0_progress_logmag_bwd2grad_wavy_dir020
    x0_progress_logmag_bwd2grad_wavy_dir050
    x0_progress_logmag_bwd2grad_wavy_dir100
    x0_progress_logmag_bwd2grad_wavy_dir125
    x0_progress_logmag_bwd2grad_wavy_dir150
    x0_progress_logmag_bwd2grad_wavy_dir200
    x0_progress_logmag_bwd2grad_wavy_dir300
    x0_progress_logmag_bwd2grad_wavy_dir400
    x0_progress_logmag_bwd2grad_wavy_dir500
    x0_progress_logmag0005_bwd2grad_wavy_dir150
    x0_progress_logmag001_bwd2grad_wavy_dir150
    x0_progress_logmag002_bwd2grad_wavy_dir150
    x0_progress_logmag0035_bwd2grad_wavy_dir150
    x0_progress_logmag0075_bwd2grad_wavy_dir150
    x0_progress_logmag010_bwd2grad_wavy_dir150
    x0_progress_logmag_bwd2grad_wavy_dir150_early0125
    x0_progress_logmag_bwd2grad_wavy_dir150_early025
    x0_progress_logmag_bwd2grad_wavy_dir150_early0375
    x0_progress_logmag_bwd2grad_wavy_dir150_early050
    x0_progress_logmag_bwd2grad_wavy_dir150_early0625
    x0_progress_logmag_bwd2grad_wavy_dir150_early075
  )
else
  ARMS=(
    x0_progress_logmag
    x0_progress_wavw
    x0_progress_early_dir
    x0_progress_wavy_dir
    x0_progress_early_wavy_dir
  )
fi

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
OUT_DIR="${ROOT}/outputs/tool_ablation_eval"
mkdir -p "${OUT_DIR}"
SUMMARY_TXT="${OUT_DIR}/tool_ablation_summary.txt"
SUMMARY_JSONL="${OUT_DIR}/tool_ablation_summaries.jsonl"
SKIPPED_TXT="${OUT_DIR}/tool_ablation_skipped.txt"
: > "${SUMMARY_JSONL}"
: > "${SKIPPED_TXT}"

cd "${ROOT}"

echo "[eval-tool-ablation] root=${ROOT}"
if [[ "${ONLY_FINISHED}" == "1" ]]; then
  WAIT=0
fi

echo "[eval-tool-ablation] python=${PYTHON_BIN} device=${DEVICE} max_samples=${MAX_SAMPLES} wait=${WAIT} only_finished=${ONLY_FINISHED} validate_diag=${VALIDATE_DIAG} suite=${SUITE} n_cases=${N_CASES:-all}"
echo "[eval-tool-ablation] output=${OUT_DIR}"

for arm in "${ARMS[@]}"; do
  if [[ -n "${N_CASES}" ]]; then
    ckpt="${ROOT}/outputs/gradient_ddpm_cp128_${arm}_n${N_CASES}/best.pt"
  else
    ckpt="${ROOT}/outputs/gradient_ddpm_cp128_${arm}_frac100/best.pt"
  fi
  echo
  echo "======================================================================"
  echo "[eval-tool-ablation] arm=${arm}"
  echo "[eval-tool-ablation] checkpoint=${ckpt}"

  if [[ "${WAIT}" == "1" ]]; then
    while [[ ! -f "${ckpt}" ]]; do
      echo "[eval-tool-ablation] missing checkpoint; waiting ${SLEEP_SECONDS}s ..."
      sleep "${SLEEP_SECONDS}"
    done
  fi

  if [[ ! -f "${ckpt}" ]]; then
    echo "[eval-tool-ablation] SKIP ${arm}: checkpoint missing"
    echo "${arm} ${ckpt}" >> "${SKIPPED_TXT}"
    continue
  fi

  "${PYTHON_BIN}" diag_pipeline.py \
    --checkpoint "${ckpt}" \
    --only first25 oracle_magnitude rollout \
    --device "${DEVICE}" \
    --max_samples "${MAX_SAMPLES}"

  arm_summary="${OUT_DIR}/${arm}_gradient_bottleneck_summary.json"
  cp "${ROOT}/outputs/diag_pipeline/gradient_bottleneck_summary.json" "${arm_summary}"
  if [[ "${VALIDATE_DIAG}" == "1" ]]; then
    if ! "${PYTHON_BIN}" - "${arm}" "${arm_summary}" >> "${SKIPPED_TXT}" <<'PY'
import json
import sys

arm = sys.argv[1]
path = sys.argv[2]
required = {"rollout", "oracle_magnitude", "first25"}
obj = json.load(open(path, "r", encoding="utf-8"))
failed = [
    row
    for row in obj.get("diagnostics", [])
    if row.get("key") in required and row.get("returncode") not in (0, None)
]
if failed:
    details = ",".join(f"{row.get('key')}:{row.get('returncode')}" for row in failed)
    print(f"{arm} diagnostics_failed {details} {path}")
    sys.exit(1)
PY
    then
      echo "[eval-tool-ablation] SKIP ${arm}: diagnostics failed"
      continue
    fi
  fi
  "${PYTHON_BIN}" - "${arm}" "${arm_summary}" >> "${SUMMARY_JSONL}" <<'PY'
import json
import sys

arm = sys.argv[1]
path = sys.argv[2]
obj = json.load(open(path, "r", encoding="utf-8"))
obj["arm"] = arm
obj["summary_path"] = path
print(json.dumps(obj, default=str))
PY
done

"${PYTHON_BIN}" - "${SUMMARY_JSONL}" "${SUMMARY_TXT}" "${SKIPPED_TXT}" <<'PY'
import json
import math
import sys
from pathlib import Path

jsonl = Path(sys.argv[1])
out = Path(sys.argv[2])
skipped_path = Path(sys.argv[3])

def dig(obj, *keys):
    cur = obj
    for key in keys:
        if not isinstance(cur, dict):
            return None
        cur = cur.get(key)
    return cur

def f(value):
    try:
        value = float(value)
    except (TypeError, ValueError):
        return None
    return value if math.isfinite(value) else None

def fmt(value, sci=True):
    value = f(value)
    if value is None:
        return "NA"
    return f"{value:.3e}" if sci else f"{value:.3f}"

def rollout_variant(rows, name):
    if not isinstance(rows, list):
        return None
    for row in rows:
        if isinstance(row, dict) and row.get("variant") == name:
            return row
    return None

rows = []
if jsonl.exists():
    for line in jsonl.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line:
            rows.append(json.loads(line))

lines = []
lines.append("TOOL ABLATION SUMMARY")
lines.append("=" * 120)
lines.append(
    "arm".ljust(31)
    + " one_step_xy".rjust(14)
    + " rollout_xy".rjust(14)
    + " first25_base".rjust(15)
    + " first25_teacher".rjust(17)
    + " teacher_gain".rjust(14)
    + " oracle_actual".rjust(15)
    + " true_dir".rjust(13)
    + " true_mag".rjust(13)
)
lines.append("-" * 120)

for obj in rows:
    arm = obj.get("arm", "unknown")
    key = obj.get("key_metrics", {})
    extra = obj.get("extra", {})
    variants = extra.get("rollout_variants")
    if not variants:
        variants = []
        for source_key, variant_name in (
            ("first25_baseline_rollout", "baseline"),
            ("first25_best_early_scale_rollout", "early_scale"),
            ("first25_teacher_force_rollout", "teacher_force_first25"),
        ):
            row = key.get(source_key)
            if isinstance(row, dict):
                row = dict(row)
                row.setdefault("variant", variant_name)
                variants.append(row)
    base = rollout_variant(variants, "baseline")
    teacher = rollout_variant(variants, "teacher_force_first25")
    base_xy = f(dig(base or {}, "final_xy_mse_mean"))
    teacher_xy = f(dig(teacher or {}, "final_xy_mse_mean"))
    gain = None
    if base_xy is not None and teacher_xy is not None and base_xy > 0:
        gain = (base_xy - teacher_xy) / base_xy
    oracle = extra.get("oracle_smooth_to_wavy") or key.get("oracle_smooth_to_wavy") or {}
    lines.append(
        arm.ljust(31)
        + fmt(key.get("one_step_xy_mse")).rjust(14)
        + fmt(key.get("rollout_clip_0_075_xy_mse")).rjust(14)
        + fmt(base_xy).rjust(15)
        + fmt(teacher_xy).rjust(17)
        + (fmt(gain, sci=False) if gain is not None else "NA").rjust(14)
        + fmt(oracle.get("actual_xy_mse_median")).rjust(15)
        + fmt(oracle.get("true_direction_model_magnitude_xy_mse_median")).rjust(13)
        + fmt(oracle.get("model_direction_true_magnitude_xy_mse_median")).rjust(13)
    )

lines.append("=" * 120)
lines.append("")
lines.append("Interpretation quick guide:")
lines.append("- rollout_xy is the main final number for each arm.")
lines.append("- first25_teacher much lower than first25_base means early state/direction remains the causal bottleneck.")
lines.append("- In oracle columns, if true_dir < true_mag, direction is the stronger bottleneck; if true_mag < true_dir, magnitude is stronger.")
lines.append("- Send this whole file plus any failed arm logs.")
lines.append("")
lines.append("Per-arm summary JSON files:")
for obj in rows:
    lines.append(f"- {obj.get('arm')}: {obj.get('summary_path')}")

skipped = []
if skipped_path.exists():
    skipped = [line.strip() for line in skipped_path.read_text(encoding="utf-8").splitlines() if line.strip()]
if skipped:
    lines.append("")
    lines.append("Skipped arms:")
    for line in skipped:
        lines.append(f"- {line}")

text = "\n".join(lines)
out.write_text(text + "\n", encoding="utf-8")
print(text)
print(f"\n[eval-tool-ablation] wrote {out}")
PY
