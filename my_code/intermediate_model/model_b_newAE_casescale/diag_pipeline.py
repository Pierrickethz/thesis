"""
Run all Model-B case-scale diagnostic scripts from one entry point.

The individual diag_*.py files were written as standalone scripts with
top-level execution.  This runner keeps them isolated in subprocesses,
captures a log for each diagnostic, and writes a compact index/summary to
outputs/diag_pipeline/.

Usage:
  python3 diag_pipeline.py
  python3 diag_pipeline.py --only lengthscale transition
  python3 diag_pipeline.py --skip rollout_trajectory
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any


LOCAL = Path(__file__).resolve().parent
OUT = LOCAL / "outputs" / "diag_pipeline"
LOG_DIR = OUT / "logs"


@dataclass(frozen=True)
class Diagnostic:
    key: str
    script: str
    output_dir: str
    purpose: str
    expected_json: tuple[str, ...] = ()


DIAGNOSTICS: tuple[Diagnostic, ...] = (
    Diagnostic(
        key="lengthscale",
        script="diag_lengthscale.py",
        output_dir="outputs/diag_lengthscale",
        purpose="Delta length-scale by case and trajectory progress.",
        expected_json=("lengthscale_summary_train.json", "lengthscale_summary_test.json"),
    ),
    Diagnostic(
        key="transition",
        script="diag_25pct_transition.py",
        output_dir="outputs/diag_25pct",
        purpose="25 percent transition-zone cosine dip, PCA coherence, and AoA correlation.",
        expected_json=("summary.json",),
    ),
    Diagnostic(
        key="predictions",
        script="diag_predictions.py",
        output_dir="outputs/diag_predictions",
        purpose="Prediction magnitude/direction and rollout accumulation diagnostics.",
        expected_json=("rollout_accumulation.json",),
    ),
    Diagnostic(
        key="predictions_ddim5",
        script="diag_predictions_ddim5.py",
        output_dir="outputs/diag_predictions",
        purpose="Compare terminal-x0 against DDIM-5 prediction behavior.",
        expected_json=("ddim5_vs_terminal_summary.json",),
    ),
    Diagnostic(
        key="rollout_trajectory",
        script="diag_rollout_trajectory_plot.py",
        output_dir="outputs/diag_rollout_trajectory",
        purpose="Visualize rollout trajectories for representative cases.",
    ),
    Diagnostic(
        key="delta_l2",
        script="diag_delta_l2.py",
        output_dir="outputs",
        purpose="Quick raw delta-L2 sanity check.",
    ),
    Diagnostic(
        key="ae_floor",
        script="diag_ae_floor_comparison.py",
        output_dir="outputs",
        purpose="Compare DDM generation error to the AE reconstruction floor.",
    ),
    Diagnostic(
        key="old_ae_floor",
        script="diag_old_ae_floor.py",
        output_dir="outputs",
        purpose="Compare against the old AE floor for regression context.",
    ),
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run model_b_newAE_casescale diagnostics.")
    parser.add_argument(
        "--only",
        nargs="+",
        choices=[diag.key for diag in DIAGNOSTICS],
        help="Run only these diagnostics.",
    )
    parser.add_argument(
        "--skip",
        nargs="+",
        default=[],
        choices=[diag.key for diag in DIAGNOSTICS],
        help="Skip these diagnostics.",
    )
    parser.add_argument(
        "--fail-fast",
        action="store_true",
        help="Stop after the first diagnostic failure.",
    )
    parser.add_argument(
        "--timeout",
        type=int,
        default=0,
        help="Per-diagnostic timeout in seconds. 0 means no timeout.",
    )
    parser.add_argument(
        "--list",
        action="store_true",
        help="List diagnostics and exit.",
    )
    parser.add_argument(
        "--summarize-only",
        action="store_true",
        help="Do not run diagnostics; rebuild summary/report from existing diag outputs and logs.",
    )
    return parser.parse_args()


def selected_diagnostics(args: argparse.Namespace) -> list[Diagnostic]:
    allowed = set(args.only) if args.only else {diag.key for diag in DIAGNOSTICS}
    skipped = set(args.skip or [])
    return [diag for diag in DIAGNOSTICS if diag.key in allowed and diag.key not in skipped]


def load_json(path: Path) -> Any | None:
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text())
    except Exception as exc:
        return {"_error": f"Could not parse JSON: {exc}"}


def safe_float(value: Any) -> float | None:
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def dig(obj: Any, *keys: str) -> Any:
    cur = obj
    for key in keys:
        if not isinstance(cur, dict):
            return None
        cur = cur.get(key)
    return cur


def parse_prediction_log(log_path: Path) -> dict[str, Any]:
    if not log_path.exists():
        return {"available": False}
    text = log_path.read_text(errors="replace")
    result: dict[str, Any] = {"available": True}

    profile = re.search(r"Traj profile:\s*([0-9.eE+-]+)\s*→\s*([0-9.eE+-]+)\s*\(ratio\s*([0-9.eE+-]+)×\)", text)
    if profile:
        result["traj_profile_min"] = safe_float(profile.group(1))
        result["traj_profile_max"] = safe_float(profile.group(2))
        result["traj_profile_ratio"] = safe_float(profile.group(3))

    split: str | None = None
    for line in text.splitlines():
        split_match = re.search(r"Prediziere\s+(train|test|val)", line)
        if split_match:
            split = split_match.group(1)
            result.setdefault(split, {})
            continue
        if split is None:
            continue
        phys_match = re.search(r"Physical ratio global:\s*([0-9.eE+-]+)×", line)
        if phys_match:
            result[split]["physical_ratio_global"] = safe_float(phys_match.group(1))
        traj_match = re.search(r"Traj-norm pred mean:\s*([0-9.eE+-]+)", line)
        if traj_match:
            result[split]["traj_norm_pred_mean"] = safe_float(traj_match.group(1))

    result["failed_svd"] = "SVD did not converge" in text
    result["mean_empty_slice"] = "Mean of empty slice" in text
    return result


def classify_level(ok: bool, warn: bool = False) -> str:
    if ok:
        return "ok"
    if warn:
        return "warn"
    return "bad"


def build_p0_scale_audit(summary: dict[str, Any]) -> dict[str, Any]:
    metrics = load_json(LOCAL / "outputs" / "train748_seed42" / "metrics" / "metrics_summary.json")
    if metrics is None:
        metrics = load_json(LOCAL / "outputs" / "frac100" / "metrics" / "metrics_summary.json")

    diagnostics = {item.get("key"): item for item in summary.get("diagnostics", []) if isinstance(item, dict)}
    length_data = dig(diagnostics.get("lengthscale"), "outputs", "expected_json") or {}
    train_len = length_data.get("lengthscale_summary_train.json")
    test_len = length_data.get("lengthscale_summary_test.json")
    pred_comp = dig(diagnostics.get("predictions_ddim5"), "outputs", "expected_json", "ddim5_vs_terminal_summary.json")
    transition = dig(diagnostics.get("transition"), "outputs", "expected_json", "summary.json")
    pred_log = parse_prediction_log(LOG_DIR / "predictions.log")

    ae_floor_rmse = safe_float(dig(metrics, "AE_floor", "ae_floor_final_xy_recon_rmse"))
    ddm_rmse = safe_float(dig(metrics, "DDM", "generation_metrics", "xy_rmse_rollout"))
    ddm_index = safe_float(dig(metrics, "AE_floor", "ddm_index"))
    aoa_mae = safe_float(dig(metrics, "DDM", "generation_metrics", "aoa_mae"))
    rollout_label = dig(metrics, "DDM", "generation_metrics", "rollout_selection_label")

    train_case = dig(train_len, "per_case_mean_scale") or {}
    test_case = dig(test_len, "per_case_mean_scale") or {}
    train_case_ratio_raw = safe_float(train_case.get("ratio_max_min"))
    train_case_ratio_filtered = safe_float(train_case.get("ratio_p95_p5"))
    test_case_ratio_filtered = safe_float(test_case.get("ratio_p95_p5"))
    train_near_zero_cases = train_case.get("n_near_zero_cases")

    train_early_late = safe_float(dig(train_len, "ratio_early_to_late"))
    test_early_late = safe_float(dig(test_len, "ratio_early_to_late"))

    train_phys_ratio = safe_float(dig(pred_log, "train", "physical_ratio_global"))
    test_phys_ratio = safe_float(dig(pred_log, "test", "physical_ratio_global"))
    train_traj_pred = safe_float(dig(pred_log, "train", "traj_norm_pred_mean"))
    test_traj_pred = safe_float(dig(pred_log, "test", "traj_norm_pred_mean"))
    traj_profile_ratio = safe_float(pred_log.get("traj_profile_ratio"))

    train_dip = safe_float(dig(transition, "test_A", "train", "frac_strong_dip"))
    test_dip = safe_float(dig(transition, "test_A", "test", "frac_strong_dip"))
    train_mean_dip = safe_float(dig(transition, "test_A", "train", "mean_dip"))
    test_mean_dip = safe_float(dig(transition, "test_A", "test", "mean_dip"))

    terminal_cos = safe_float(dig(pred_comp, "terminal_x0", "mean_cosine"))
    terminal_ratio = safe_float(dig(pred_comp, "terminal_x0", "ratio_excl_nearzero"))
    ddim_cos = safe_float(dig(pred_comp, "ddim_5", "mean_cosine"))
    ddim_ratio = safe_float(dig(pred_comp, "ddim_5", "ratio_excl_nearzero"))

    findings: list[dict[str, Any]] = []

    if ddm_index is not None:
        findings.append({
            "priority": "P0",
            "name": "DDM remains far above AE floor",
            "level": classify_level(ddm_index <= 2.0, warn=ddm_index <= 3.5),
            "evidence": {
                "ae_floor_rmse": ae_floor_rmse,
                "ddm_rollout_rmse": ddm_rmse,
                "ddm_index": ddm_index,
                "rollout_label": rollout_label,
            },
            "interpretation": "Generation error is still model/sampling limited, not AE limited.",
        })

    if train_phys_ratio is not None or test_phys_ratio is not None:
        normalized_ok = all(
            value is not None and 0.75 <= value <= 1.25
            for value in (train_traj_pred, test_traj_pred)
        )
        physical_bad = any(
            value is not None and value > 20.0
            for value in (train_phys_ratio, test_phys_ratio)
        )
        findings.append({
            "priority": "P0",
            "name": "Physical delta ratio explodes while traj-normalized magnitude looks near target",
            "level": classify_level(not physical_bad, warn=physical_bad and not normalized_ok),
            "evidence": {
                "train_physical_ratio_global": train_phys_ratio,
                "test_physical_ratio_global": test_phys_ratio,
                "train_traj_norm_pred_mean": train_traj_pred,
                "test_traj_norm_pred_mean": test_traj_pred,
                "prediction_log_failed_svd": bool(pred_log.get("failed_svd")),
            },
            "interpretation": (
                "The model can look acceptable in normalized delta space, but the physical "
                "back-transform is dominated by tiny true deltas / case-scale outliers."
                if normalized_ok
                else "Both normalized and physical magnitudes are suspect."
            ),
        })

    if train_case_ratio_raw is not None:
        findings.append({
            "priority": "P0",
            "name": "Train split contains near-zero case scale outlier",
            "level": classify_level(train_case_ratio_raw < 100.0, warn=train_case_ratio_raw < 1000.0),
            "evidence": {
                "train_case_scale_ratio_max_min": train_case_ratio_raw,
                "train_case_scale_ratio_p95_p5": train_case_ratio_filtered,
                "test_case_scale_ratio_p95_p5": test_case_ratio_filtered,
                "train_near_zero_cases": train_near_zero_cases,
            },
            "interpretation": (
                "One or more train cases have almost-zero mean delta scale. Raw ratio metrics "
                "and polyfit diagnostics become unstable unless these cases are filtered or floored."
            ),
        })

    if traj_profile_ratio is not None or train_early_late is not None:
        findings.append({
            "priority": "P1",
            "name": "Trajectory scale changes strongly with progress",
            "level": classify_level(
                (traj_profile_ratio or 0.0) < 10.0 and (train_early_late or 0.0) < 2.0,
                warn=(traj_profile_ratio or 0.0) < 30.0,
            ),
            "evidence": {
                "traj_profile_ratio": traj_profile_ratio,
                "train_early_to_late_delta_ratio": train_early_late,
                "test_early_to_late_delta_ratio": test_early_late,
            },
            "interpretation": "Progress-dependent scaling is a first-order part of the target distribution.",
        })

    if train_dip is not None:
        findings.append({
            "priority": "P1",
            "name": "Transition-zone direction dip around 25 percent progress",
            "level": classify_level(train_dip < 0.30, warn=train_dip < 0.55),
            "evidence": {
                "train_strong_dip_fraction": train_dip,
                "train_mean_dip": train_mean_dip,
                "test_strong_dip_fraction": test_dip,
                "test_mean_dip": test_mean_dip,
            },
            "interpretation": "Direction quality collapses near the transition zone, especially in train cases.",
        })

    if terminal_cos is not None and ddim_cos is not None:
        findings.append({
            "priority": "P1",
            "name": "DDIM-5 degrades direction relative to terminal_x0",
            "level": classify_level(ddim_cos >= terminal_cos - 0.02, warn=ddim_cos >= terminal_cos - 0.08),
            "evidence": {
                "terminal_x0_mean_cosine": terminal_cos,
                "terminal_x0_ratio_excl_nearzero": terminal_ratio,
                "ddim5_mean_cosine": ddim_cos,
                "ddim5_ratio_excl_nearzero": ddim_ratio,
            },
            "interpretation": "Use terminal_x0 as the reference path until the denoising chain is repaired.",
        })

    if aoa_mae is not None:
        findings.append({
            "priority": "P1",
            "name": "AoA error is large enough to contaminate rollout geometry",
            "level": classify_level(aoa_mae < 0.5, warn=aoa_mae < 1.0),
            "evidence": {"rollout_aoa_mae": aoa_mae},
            "interpretation": "AoA is not the root cause of the scale explosion, but it is a material rollout error.",
        })

    recommendations = [
        "Add robust ratio metrics: report median/p90 and filtered means; never optimize/debug from raw mean pred/true with tiny true deltas.",
        "Floor or filter train cases with near-zero case mean delta before case-scale fitting and plotting.",
        "Audit the physical back-transform: traj_scale lookup, delta_scale, and clamp order should be logged per progress bucket.",
        "For next model changes, keep terminal_x0 as the primary sampler and disable DDIM-based conclusions.",
        "Run a targeted transition-zone batch audit around progress 0.20-0.35 with true/pred cosine, physical delta, traj-scale, and case id.",
    ]

    return {
        "summary": {
            "verdict": "P0 is primarily a scale/back-transform and tiny-target robustness problem, with a secondary transition-zone direction dip.",
            "metrics_source": "outputs/train748_seed42/metrics/metrics_summary.json",
            "prediction_log_source": "outputs/diag_pipeline/logs/predictions.log",
        },
        "findings": findings,
        "recommendations": recommendations,
    }


def collect_outputs(diag: Diagnostic) -> dict[str, Any]:
    out_dir = LOCAL / diag.output_dir
    json_outputs: dict[str, Any] = {}
    for name in diag.expected_json:
        path = out_dir / name
        json_outputs[name] = load_json(path)

    files = []
    if out_dir.exists():
        for path in sorted(out_dir.rglob("*")):
            if path.is_file() and path.suffix.lower() in {".json", ".png", ".csv"}:
                files.append(str(path.relative_to(LOCAL)))

    return {
        "output_dir": str(out_dir.relative_to(LOCAL)),
        "expected_json": json_outputs,
        "files": files,
    }


def extract_problem_hints(summary: dict[str, Any]) -> list[str]:
    hints: list[str] = []

    metrics = load_json(LOCAL / "outputs" / "train748_seed42" / "metrics" / "metrics_summary.json")
    if metrics is None:
        metrics = load_json(LOCAL / "outputs" / "frac100" / "metrics" / "metrics_summary.json")
    if isinstance(metrics, dict):
        ddm = metrics.get("DDM", {})
        gen = ddm.get("generation_metrics", {}) if isinstance(ddm, dict) else {}
        ae_floor = metrics.get("AE_floor", {})
        if isinstance(gen, dict):
            xy = gen.get("xy_rmse_rollout", gen.get("xy_rmse"))
            aoa = gen.get("aoa_mae")
            thick = (gen.get("airfoil_statistics_generated_vs_true") or {}).get("max_thickness_error")
            if xy is not None:
                hints.append(f"Rollout xy_rmse={float(xy):.5f}.")
            if aoa is not None:
                hints.append(f"AoA_MAE={float(aoa):.3f}.")
            if thick is not None:
                hints.append(f"max_thickness_error={float(thick):+.4f}.")
        if isinstance(ae_floor, dict) and ae_floor.get("ddm_index") is not None:
            hints.append(f"DDM/AE-floor index={float(ae_floor['ddm_index']):.2f}.")

    for result in summary.get("diagnostics", []):
        key = result.get("key")
        data = result.get("outputs", {}).get("expected_json", {})
        if key == "lengthscale":
            test = data.get("lengthscale_summary_test.json")
            train = data.get("lengthscale_summary_train.json")
            for split, obj in (("train", train), ("test", test)):
                if isinstance(obj, dict):
                    ratio = obj.get("ratio_early_to_late")
                    case_scale = obj.get("per_case_mean_scale") or {}
                    case_ratio = case_scale.get("ratio_p95_p5", case_scale.get("ratio_max_min"))
                    if ratio is not None:
                        hints.append(f"{split} early/late delta ratio={float(ratio):.2f}x.")
                    if case_ratio is not None:
                        hints.append(f"{split} filtered case-scale ratio={float(case_ratio):.2f}x.")
        elif key == "transition":
            obj = data.get("summary.json")
            if isinstance(obj, dict):
                for split_name in ("test", "train"):
                    split = obj.get("test_A", {}).get(split_name)
                    if isinstance(split, dict):
                        dip = split.get("frac_strong_dip")
                        if dip is not None:
                            hints.append(f"{split_name} transition strong-dip fraction={100.0 * float(dip):.1f}%.")

    return hints


def run_diagnostic(diag: Diagnostic, timeout: int) -> dict[str, Any]:
    script_path = LOCAL / diag.script
    log_path = LOG_DIR / f"{diag.key}.log"
    start = time.time()

    if not script_path.exists():
        return {
            "key": diag.key,
            "script": diag.script,
            "status": "missing",
            "returncode": None,
            "seconds": 0.0,
            "log": str(log_path.relative_to(LOCAL)),
            "purpose": diag.purpose,
            "outputs": collect_outputs(diag),
        }

    env = os.environ.copy()
    env.setdefault("MPLBACKEND", "Agg")
    proc = subprocess.run(
        [sys.executable, str(script_path)],
        cwd=str(LOCAL),
        env=env,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        timeout=timeout if timeout > 0 else None,
    )
    elapsed = time.time() - start
    log_path.write_text(proc.stdout)
    return {
        "key": diag.key,
        "script": diag.script,
        "status": "ok" if proc.returncode == 0 else "failed",
        "returncode": int(proc.returncode),
        "seconds": elapsed,
        "log": str(log_path.relative_to(LOCAL)),
        "purpose": diag.purpose,
        "outputs": collect_outputs(diag),
    }


def write_markdown(summary: dict[str, Any]) -> None:
    lines = [
        "# Model B Case-Scale Diagnostics",
        "",
        f"Generated: {summary['generated_at']}",
        "",
        "## Runs",
        "",
    ]
    for result in summary["diagnostics"]:
        status = result["status"]
        lines.append(f"- `{result['key']}`: {status}, {result['seconds']:.1f}s, log `{result['log']}`")
    lines.extend(["", "## Problem Hints", ""])
    hints = summary.get("problem_hints") or []
    if hints:
        lines.extend(f"- {hint}" for hint in hints)
    else:
        lines.append("- No structured hints were extracted. Check logs and generated plots.")

    p0 = summary.get("p0_scale_audit") or {}
    findings = p0.get("findings") or []
    if findings:
        lines.extend(["", "## P0 Scale Audit", ""])
        verdict = dig(p0, "summary", "verdict")
        if verdict:
            lines.append(f"Verdict: {verdict}")
            lines.append("")
        for item in findings:
            priority = item.get("priority", "?")
            level = item.get("level", "?")
            name = item.get("name", "unnamed finding")
            lines.append(f"- `{priority}` `{level}` {name}")
            interpretation = item.get("interpretation")
            if interpretation:
                lines.append(f"  {interpretation}")
            evidence = item.get("evidence")
            if isinstance(evidence, dict) and evidence:
                compact = ", ".join(f"{key}={value}" for key, value in evidence.items())
                lines.append(f"  Evidence: {compact}")

    recommendations = p0.get("recommendations") or []
    if recommendations:
        lines.extend(["", "## Recommended Next Checks", ""])
        lines.extend(f"- {item}" for item in recommendations)
    lines.append("")
    (OUT / "report.md").write_text("\n".join(lines))


def main() -> int:
    args = parse_args()
    if args.list:
        for diag in DIAGNOSTICS:
            print(f"{diag.key:20s} {diag.script:34s} {diag.purpose}")
        return 0

    OUT.mkdir(parents=True, exist_ok=True)
    LOG_DIR.mkdir(parents=True, exist_ok=True)

    if args.summarize_only:
        previous = load_json(OUT / "summary.json")
        results = previous.get("diagnostics", []) if isinstance(previous, dict) else []
        summary = {
            "generated_at": time.strftime("%Y-%m-%d %H:%M:%S %z"),
            "model_dir": str(LOCAL),
            "diagnostics": results,
        }
        summary["problem_hints"] = extract_problem_hints(summary)
        summary["p0_scale_audit"] = build_p0_scale_audit(summary)
        (OUT / "summary.json").write_text(json.dumps(summary, indent=2))
        write_markdown(summary)
        print(f"Summary: {OUT / 'summary.json'}")
        print(f"Report:  {OUT / 'report.md'}")
        return 0

    results: list[dict[str, Any]] = []
    for diag in selected_diagnostics(args):
        print(f"\n=== DIAG {diag.key}: {diag.script} ===")
        try:
            result = run_diagnostic(diag, timeout=args.timeout)
        except subprocess.TimeoutExpired as exc:
            log_path = LOG_DIR / f"{diag.key}.log"
            log_path.write_text((exc.stdout or "") + f"\n[TIMEOUT after {args.timeout}s]\n")
            result = {
                "key": diag.key,
                "script": diag.script,
                "status": "timeout",
                "returncode": None,
                "seconds": float(args.timeout),
                "log": str(log_path.relative_to(LOCAL)),
                "purpose": diag.purpose,
                "outputs": collect_outputs(diag),
            }
        results.append(result)
        print(f"status={result['status']} seconds={result['seconds']:.1f} log={result['log']}")
        if args.fail_fast and result["status"] not in {"ok"}:
            break

    summary = {
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S %z"),
        "model_dir": str(LOCAL),
        "diagnostics": results,
    }
    summary["problem_hints"] = extract_problem_hints(summary)
    summary["p0_scale_audit"] = build_p0_scale_audit(summary)
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2))
    write_markdown(summary)

    print(f"\nSummary: {OUT / 'summary.json'}")
    print(f"Report:  {OUT / 'report.md'}")
    failed = [r for r in results if r["status"] not in {"ok"}]
    return 1 if failed and args.fail_fast else 0


if __name__ == "__main__":
    raise SystemExit(main())
