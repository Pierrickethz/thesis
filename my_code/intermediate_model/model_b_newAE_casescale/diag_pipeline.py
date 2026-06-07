"""
Run all Model-B case-scale diagnostic scripts from one entry point.

The individual diag_*.py files were written as standalone scripts with
top-level execution.  This runner keeps them isolated in subprocesses,
captures a log for each diagnostic, and writes a compact index/summary to
outputs/diag_pipeline/.

Usage:
  python3 diag_pipeline.py
  python3 diag_pipeline.py --only lengthscale transition
  python3 diag_pipeline.py --skip nan_debug nan_zprev
"""

from __future__ import annotations

import argparse
import json
import os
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
        key="nan_debug",
        script="diag_nan_debug.py",
        output_dir="outputs/diag_nan",
        purpose="Trace NaN/invalid rollout behavior with detailed plots.",
        expected_json=("nan_debug.json",),
    ),
    Diagnostic(
        key="nan_area",
        script="diag_nan_area.py",
        output_dir="outputs/diag_nan",
        purpose="Analyze whether invalid samples are tied to area constraints.",
        expected_json=("nan_area_analysis.json",),
    ),
    Diagnostic(
        key="nan_zprev",
        script="diag_nan_zprev.py",
        output_dir="outputs/diag_nan_zprev",
        purpose="Check z_prev/previous-state effects in NaN rollout failures.",
        expected_json=("diag_nan_zprev.json",),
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
                    ratio = obj.get("early_late_ratio")
                    case_ratio = obj.get("case_scale_ratio_filtered", obj.get("case_scale_ratio"))
                    if ratio is not None:
                        hints.append(f"{split} early/late delta ratio={float(ratio):.2f}x.")
                    if case_ratio is not None:
                        hints.append(f"{split} filtered case-scale ratio={float(case_ratio):.2f}x.")
        elif key == "transition":
            obj = data.get("summary.json")
            if isinstance(obj, dict):
                for split_name in ("test", "train"):
                    split = obj.get(split_name)
                    if isinstance(split, dict):
                        dip = split.get("testA", {}).get("frac_strong_dip")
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
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2))
    write_markdown(summary)

    print(f"\nSummary: {OUT / 'summary.json'}")
    print(f"Report:  {OUT / 'report.md'}")
    failed = [r for r in results if r["status"] not in {"ok"}]
    return 1 if failed and args.fail_fast else 0


if __name__ == "__main__":
    raise SystemExit(main())
