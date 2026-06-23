#!/usr/bin/env bash
set -euo pipefail

OUTPUT_ROOT="${OUTPUT_ROOT:-/cluster/home/pdeboer/thesis/my_code/intermediate_model/dataefficiency/outputs_new}"
PATTERN="${PATTERN:-gradient_ddpm_cp128_x0_progress_logmag_bwd2grad_wavy_dir150_early075_n*}"
ROLL_OUT_RELS="${ROLL_OUT_RELS:-diag_pipeline/rollout/rollout_eval_clip0.0.json plots/rollout_eval_clip0.0.json}"
SUMMARY_FILES="${SUMMARY_FILES:-metrics_summary_readable.json metrics_summary.json}"

echo "[clip0-metrics] output_root=${OUTPUT_ROOT}"
echo "[clip0-metrics] pattern=${PATTERN}"
echo "[clip0-metrics] rollouts=${ROLL_OUT_RELS}"
echo "[clip0-metrics] summaries=${SUMMARY_FILES}"

python - "$OUTPUT_ROOT" "$PATTERN" "$ROLL_OUT_RELS" "$SUMMARY_FILES" <<'PY'
from __future__ import annotations

import glob
import json
import sys
from pathlib import Path
from typing import Any

output_root = Path(sys.argv[1])
pattern = sys.argv[2]
rollout_rels = [Path(p) for p in sys.argv[3].split()]
summary_files = sys.argv[4].split()


def load_json(path: Path) -> Any | None:
    if not path.exists():
        return None
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def save_json(obj: Any, path: Path) -> None:
    with path.open("w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2)
        f.write("\n")


def readabilify(value: Any) -> Any:
    if isinstance(value, float):
        if value != value or value == 0.0:
            return value
        return f"{value:.6e}" if abs(value) < 1e-3 else value
    return value


def additions_from_rollout(rollout: dict[str, Any], source: str, readable: bool) -> dict[str, Any]:
    values = {
        "rollout_clip_0_0_xy_mse": rollout.get("rollout_final_xy_mse_mean"),
        "rollout_clip_0_0_xy_mse_median": rollout.get("rollout_final_xy_mse_median"),
        "rollout_clip_0_0_n_cases": rollout.get("n_cases"),
        "rollout_clip_0_0_source": source,
    }
    if readable:
        values = {k: readabilify(v) for k, v in values.items()}
    return values


def insert_after_key(mapping: dict[str, Any], after_key: str, additions: dict[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    inserted = False
    for key, value in mapping.items():
        if key not in additions:
            out[key] = value
        if key == after_key:
            out.update(additions)
            inserted = True
    if not inserted:
        out.update(additions)
    return out


run_dirs = sorted(Path(p) for p in glob.glob(str(output_root / pattern)) if Path(p).is_dir())
if not run_dirs:
    print(f"[clip0-metrics] no run dirs matched: {output_root / pattern}", file=sys.stderr)
    sys.exit(1)

updated = 0
skipped_missing_rollout = 0
skipped_missing_summary = 0

for run_dir in run_dirs:
    rollout_path = None
    rollout = None
    for rollout_rel in rollout_rels:
        candidate = run_dir / rollout_rel
        rollout = load_json(candidate)
        if rollout is not None:
            rollout_path = candidate
            break
    if rollout is None:
        tried = ", ".join(str(run_dir / rel) for rel in rollout_rels)
        print(f"[skip rollout-missing] {run_dir.name}: tried {tried}")
        skipped_missing_rollout += 1
        continue

    any_summary = False
    for summary_name in summary_files:
        summary_path = run_dir / "metrics" / summary_name
        summary = load_json(summary_path)
        if summary is None:
            continue
        any_summary = True

        ddm = summary.setdefault("DDM", {})
        if not isinstance(ddm, dict):
            print(f"[skip invalid-DDM] {summary_path}")
            continue
        gen = ddm.setdefault("generation_metrics", {})
        if not isinstance(gen, dict):
            print(f"[skip invalid-generation_metrics] {summary_path}")
            continue

        readable = summary_name.endswith("_readable.json")
        source = str(rollout_path.relative_to(run_dir))
        additions = additions_from_rollout(rollout, source, readable)
        ddm["generation_metrics"] = insert_after_key(gen, "xy_mse", additions)
        save_json(summary, summary_path)
        print(f"[updated] {summary_path}")
        updated += 1

    if not any_summary:
        print(f"[skip summary-missing] {run_dir.name}: metrics/{{{','.join(summary_files)}}}")
        skipped_missing_summary += 1

print(
    "[clip0-metrics] done "
    f"run_dirs={len(run_dirs)} updated_files={updated} "
    f"missing_rollout={skipped_missing_rollout} missing_summary={skipped_missing_summary}"
)
PY
