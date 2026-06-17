"""
Run all Model-B newAE-kopie diagnostic scripts from one entry point.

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
import csv
import json
import math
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
        key="progress_delta",
        script="diag_progress_delta_regularization.py",
        output_dir="outputs/diag_progress_delta",
        purpose="Progress-binned target delta distribution and regularization weights.",
        expected_json=("progress_delta_regularization.json",),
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
    parser = argparse.ArgumentParser(description="Run model_b_newAE_kopie_96 diagnostics.")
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


def finite_float(value: Any) -> float | None:
    value = safe_float(value)
    if value is None or not math.isfinite(value):
        return None
    return value


def dig(obj: Any, *keys: str) -> Any:
    cur = obj
    for key in keys:
        if not isinstance(cur, dict):
            return None
        cur = cur.get(key)
    return cur


def find_sampler_row(rows: dict[str, Any] | None, *needles: str) -> tuple[str, dict[str, Any]] | None:
    """Find the first sampler-sweep row whose label contains every needle (case-insensitive).

    Sampler labels carry tunable suffixes that can change between runs (e.g.
    "terminal_x0_deltaAoA_g1.00", "ddim_5_deltaAoA"), so callers that need "the
    terminal_x0 row" or "the auto-selected row" should match on a stable substring
    -- such as the `rollout_selection.selected_label` itself, or "terminal_x0" --
    rather than depending on an exact key that a gain sweep or step-count change
    could silently rewrite.
    """
    if not isinstance(rows, dict):
        return None
    for label, row in rows.items():
        if not isinstance(row, dict):
            continue
        lowered = label.lower()
        if all(needle.lower() in lowered for needle in needles):
            return label, row
    return None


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
    pred_acc = dig(diagnostics.get("predictions"), "outputs", "expected_json", "rollout_accumulation.json")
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
    train_case_ratio_raw = finite_float(train_case.get("ratio_max_min"))
    train_case_ratio_filtered = finite_float(train_case.get("ratio_p95_p5"))
    test_case_ratio_filtered = finite_float(test_case.get("ratio_p95_p5"))
    train_near_zero_cases = train_case.get("n_near_zero_cases")

    train_early_late = finite_float(dig(train_len, "ratio_early_to_late"))
    test_early_late = finite_float(dig(test_len, "ratio_early_to_late"))

    train_phys_ratio = (
        finite_float(dig(pred_acc, "train", "physical_ratio_global"))
        or finite_float(dig(pred_log, "train", "physical_ratio_global"))
    )
    test_phys_ratio = (
        finite_float(dig(pred_acc, "test", "physical_ratio_global"))
        or finite_float(dig(pred_log, "test", "physical_ratio_global"))
    )
    train_ratio_median = finite_float(dig(pred_acc, "train", "ratio_median"))
    test_ratio_median = finite_float(dig(pred_acc, "test", "ratio_median"))
    train_traj_pred = finite_float(dig(pred_log, "train", "traj_norm_pred_mean")) or train_ratio_median
    test_traj_pred = finite_float(dig(pred_log, "test", "traj_norm_pred_mean")) or test_ratio_median
    traj_profile_ratio = finite_float(pred_log.get("traj_profile_ratio"))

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
            "name": "Physical delta ratio explodes while normalized magnitude looks near target",
            "level": classify_level(not physical_bad, warn=physical_bad and not normalized_ok),
            "evidence": {
                "train_physical_ratio_global": train_phys_ratio,
                "test_physical_ratio_global": test_phys_ratio,
                "train_median_pred_true_ratio": train_ratio_median,
                "test_median_pred_true_ratio": test_ratio_median,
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
        "Audit the physical back-transform: delta normalization, raw latent reconstruction, and clamp order should be logged per progress bucket.",
        "For next model changes, keep terminal_x0 as the primary sampler and disable DDIM-based conclusions.",
        "Run a targeted transition-zone batch audit around progress 0.20-0.35 with true/pred cosine, physical delta, raw latent delta, and case id.",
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


def existing_plot(path: str, description: str, priority: str = "P1") -> dict[str, str] | None:
    full_path = LOCAL / path
    if not full_path.exists():
        return None
    return {
        "priority": priority,
        "path": str(full_path),
        "relative_path": path,
        "description": description,
    }


# Direction-extra-weight config used by the reverted "Meaningful-Direction-Gate" experiment
# (see modelABC.md, checkpoint tag `_preg0.15-0.25d1.0de3e-01df0.05rlm2e-02tl25e-02`). That
# run pushed DDIM-5 xy_rmse from ~0.00735 to ~0.00823 and AoA MAE from 1.44 to 2.43 -- both
# worse -- and was reverted (extra weight set back to 0.0). `model.py` still defaults
# MODEL_B_PROGRESS_REG_DIRECTION_EXTRA_WEIGHT to 0.35 (the same value, and nothing else
# overrides that env var), so any run that does not explicitly zero it out silently
# re-enables the rejected lever. If such a run also regresses, part of that regression may
# be this reverted config reasserting itself rather than whatever the run is meant to test.
REJECTED_DIRECTION_GATE_CONFIG = {
    "direction_extra_weight": 0.35,
    "direction_min_true_l2": 0.05,
    "direction_ramp_l2": 0.10,
}
REJECTED_DIRECTION_GATE_CHECKPOINT_TAG = "_preg0.15-0.25d1.0de3e-01df0.05rlm2e-02tl25e-02"


def _direction_gate_risk_finding(progress_cfg: dict[str, Any], tol: float = 1e-6) -> dict[str, Any] | None:
    """Flag an active run whose direction-gate weight matches the reverted experiment.

    `model.py` defaults `MODEL_B_PROGRESS_REG_DIRECTION_EXTRA_WEIGHT` to the exact value
    (`0.35`) used by the "Meaningful-Direction-Gate" run that was reverted for making both
    DDIM-5 geometry and AoA worse, and nothing else in the codebase overrides that env var --
    so it is easy to silently re-run the rejected configuration and then misattribute its
    effect to whatever change is actually under test.

    The extra direction-loss term only fires when
    `PROGRESS_REG_ENABLED and PROGRESS_REG_DIRECTION_EXTRA_WEIGHT > 0.0` (model.py); the
    `direction_min_true_l2`/`direction_ramp_l2` ramp parameters are only read inside that
    same branch, so whenever the gate is off they are inert defaults and a coincidental
    match on them alone means nothing. Anchor the alarm on the gate weight itself actually
    being live with the rejected value; report the ramp parameters only as corroboration.
    """
    if not progress_cfg.get("enabled"):
        return None
    active_extra_weight = finite_float(progress_cfg.get("direction_extra_weight"))
    if active_extra_weight is None or active_extra_weight <= 0.0:
        return None
    rejected_extra_weight = REJECTED_DIRECTION_GATE_CONFIG["direction_extra_weight"]
    if abs(active_extra_weight - rejected_extra_weight) > tol:
        return None

    matched_keys = [
        key
        for key, rejected in REJECTED_DIRECTION_GATE_CONFIG.items()
        if (active := finite_float(progress_cfg.get(key))) is not None and abs(active - rejected) <= tol
    ]
    return {
        "priority": "P1",
        "name": "Active run reuses the reverted Meaningful-Direction-Gate weight",
        "level": "warn",
        "evidence": {
            "matched_keys": matched_keys,
            "active_direction_extra_weight": progress_cfg.get("direction_extra_weight"),
            "active_direction_min_true_l2": progress_cfg.get("direction_min_true_l2"),
            "active_direction_ramp_l2": progress_cfg.get("direction_ramp_l2"),
            "rejected_reference_config": REJECTED_DIRECTION_GATE_CONFIG,
            "rejected_checkpoint_tag": REJECTED_DIRECTION_GATE_CHECKPOINT_TAG,
        },
        "interpretation": (
            "MODEL_B_PROGRESS_REG_DIRECTION_EXTRA_WEIGHT defaults to 0.35 in model.py -- the exact "
            "value used by the reverted Meaningful-Direction-Gate run, which made DDIM-5 xy_rmse go "
            "from ~0.00735 to ~0.00823 and AoA MAE go from 1.44 to 2.43 (both worse) before it was "
            "rolled back. This run has progress_regularization enabled with that exact extra weight "
            f"live (matches the rejected reference on: {', '.join(matched_keys)}), so the extra "
            "direction-loss term in model.py (`PROGRESS_REG_ENABLED and "
            "PROGRESS_REG_DIRECTION_EXTRA_WEIGHT > 0.0`) is actually firing with the already-rejected "
            "weight. Before crediting or blaming whatever this run is meant to test, confirm whether "
            "that was deliberate -- otherwise its known-bad effect is confounded with your result."
        ),
    }


def build_progress_regularization_audit(summary: dict[str, Any]) -> dict[str, Any]:
    diagnostics = {item.get("key"): item for item in summary.get("diagnostics", []) if isinstance(item, dict)}
    progress_diag = dig(
        diagnostics.get("progress_delta"),
        "outputs",
        "expected_json",
        "progress_delta_regularization.json",
    )

    # Cross-check the *active* training config against known-rejected levers regardless of
    # whether the progress_delta sub-diagnostic ran -- this is cheap, reads the same
    # metrics_summary.json every other audit here reads, and is exactly the kind of
    # "did we silently re-run a reverted experiment" question that is easy to miss by hand
    # when iterating quickly on a cluster.
    metrics = load_json(LOCAL / "outputs" / "train748_seed42" / "metrics" / "metrics_summary.json")
    if metrics is None:
        metrics = load_json(LOCAL / "outputs" / "frac100" / "metrics" / "metrics_summary.json")
    metrics = metrics if isinstance(metrics, dict) else {}
    active_progress_cfg = dig(metrics, "DDM_Model_B", "progress_regularization") or {}
    gate_risk_finding = _direction_gate_risk_finding(active_progress_cfg)

    if not isinstance(progress_diag, dict):
        return {
            "summary": {"verdict": "Progress-delta regularization diagnostic is not available yet."},
            "findings": [gate_risk_finding] if gate_risk_finding else [],
            "top_bins": [],
            "plots": [],
            "recommendations": ["Run `python3 diag_pipeline.py --only progress_delta` after a trained checkpoint is available."],
        }

    recommendation = progress_diag.get("regularization_recommendation") or {}
    focus = recommendation.get("focus") or {}
    top_bins = recommendation.get("top_problem_bins") or []
    primary_window = focus.get("primary_window")

    findings: list[dict[str, Any]] = []
    if gate_risk_finding:
        findings.append(gate_risk_finding)
    if top_bins:
        top = top_bins[0]
        findings.append({
            "priority": "P1",
            "name": "Progress-targeted regularization window",
            "level": "action",
            "evidence": {
                "primary_window": primary_window,
                "top_problem_score": top.get("problem_score"),
                "train_cosine_mean": top.get("train_cosine_mean"),
                "test_cosine_mean": top.get("test_cosine_mean"),
                "train_ratio_median": top.get("train_ratio_median"),
                "test_ratio_median": top.get("test_ratio_median"),
                "direction_weight": top.get("direction_weight"),
                "magnitude_weight": top.get("magnitude_weight"),
                "tiny_target_weight": top.get("tiny_target_weight"),
            },
            "interpretation": (
                "This bin has the strongest combined train/test evidence for extra regularization. "
                "Use it as the first narrow progress window rather than phase-balancing the whole dataset."
            ),
        })

    plots = [
        item for spec in [
            ("outputs/diag_progress_delta/plot_true_delta_distribution_by_progress.png", "True delta p10/median/p90 over progress for train and test."),
            ("outputs/diag_progress_delta/plot_prediction_quality_by_progress.png", "Cosine and median pred/true ratio over progress."),
            ("outputs/diag_progress_delta/plot_regularization_schedule_recommendation.png", "Suggested direction, magnitude, and tiny-target weights by progress."),
        ]
        if (item := existing_plot(*spec)) is not None
    ]

    recommendations = [
        "Use the primary_window as the first candidate for a narrow direction-loss multiplier.",
        "Use magnitude_weight only with median/log-ratio or Huber-style losses; do not optimize raw mean pred/true ratios.",
        "Where tiny_target_weight is high, prefer absolute delta error or clipped log-ratio over ratio loss.",
        "Compare train and test columns before changing training: reject a bin if it is train-only and absent in test.",
    ]
    return {
        "summary": {
            "verdict": "Regularization should be progress-binned and robust to tiny true deltas.",
            "primary_window": primary_window,
            "source": "outputs/diag_progress_delta/progress_delta_regularization.json",
        },
        "findings": findings,
        "top_bins": top_bins,
        "plots": plots,
        "recommendations": recommendations,
    }


def build_dir_mag_separation_audit(summary: dict[str, Any]) -> dict[str, Any]:
    metrics = load_json(LOCAL / "outputs" / "train748_seed42" / "metrics" / "metrics_summary.json")
    if metrics is None:
        metrics = load_json(LOCAL / "outputs" / "frac100" / "metrics" / "metrics_summary.json")
    diagnostics = {item.get("key"): item for item in summary.get("diagnostics", []) if isinstance(item, dict)}
    pred_acc = dig(
        diagnostics.get("predictions"),
        "outputs",
        "expected_json",
        "rollout_accumulation.json",
    )
    sep_cfg = dig(metrics, "DDM_Model_B", "direction_magnitude_separation") or {}

    if not isinstance(pred_acc, dict):
        return {
            "summary": {
                "verdict": "Direction/magnitude oracle-swap diagnostic is not available yet.",
                "separate_head_enabled": sep_cfg.get("enabled"),
            },
            "findings": [],
            "plots": [],
            "recommendations": ["Run `python3 diag_pipeline.py --only predictions` to create oracle-swap metrics."],
        }

    findings: list[dict[str, Any]] = []
    findings.append({
        "priority": "P1",
        "name": "Separate direction/magnitude head configuration",
        "level": "ok" if sep_cfg.get("enabled") else "warn",
        "evidence": {
            "enabled": sep_cfg.get("enabled"),
            "log_scale_clip": sep_cfg.get("log_scale_clip"),
            "definition": sep_cfg.get("definition"),
        },
        "interpretation": (
            "If enabled, the model composes delta from a unit direction field and a scalar "
            "log-magnitude correction. If disabled, oracle-swap still diagnoses whether "
            "direction or magnitude is the bottleneck."
        ),
    })

    split_summaries: dict[str, dict[str, Any]] = {}
    for split in ("train", "test"):
        oracle = dig(pred_acc, split, "oracle_swap")
        if not isinstance(oracle, dict):
            continue
        actual_rmse = safe_float(dig(oracle, "actual_prediction", "xy_rmse"))
        pred_dir_true_mag = safe_float(dig(oracle, "pred_direction_true_magnitude", "xy_rmse"))
        true_dir_pred_mag = safe_float(dig(oracle, "true_direction_pred_magnitude", "xy_rmse"))
        direction_penalty = None
        magnitude_penalty = None
        bottleneck_gap = None
        if actual_rmse is not None and pred_dir_true_mag is not None:
            direction_penalty = pred_dir_true_mag - actual_rmse
        if actual_rmse is not None and true_dir_pred_mag is not None:
            magnitude_penalty = true_dir_pred_mag - actual_rmse
        if pred_dir_true_mag is not None and true_dir_pred_mag is not None:
            bottleneck_gap = pred_dir_true_mag - true_dir_pred_mag
        dominant = None
        if bottleneck_gap is not None:
            if bottleneck_gap < -0.0005:
                dominant = "magnitude"
            elif bottleneck_gap > 0.0005:
                dominant = "direction"
            else:
                dominant = "mixed"
        split_summaries[split] = {
            "actual_xy_rmse": actual_rmse,
            "pred_direction_true_magnitude_xy_rmse": pred_dir_true_mag,
            "true_direction_pred_magnitude_xy_rmse": true_dir_pred_mag,
            "direction_minus_magnitude_oracle_gap": bottleneck_gap,
            "dominant_bottleneck": dominant,
            "direction_penalty_vs_actual": direction_penalty,
            "magnitude_penalty_vs_actual": magnitude_penalty,
            "mean_cosine": safe_float(oracle.get("mean_cosine")),
            "mag_ratio_median": safe_float(oracle.get("mag_ratio_median")),
        }

    test_summary = split_summaries.get("test") or {}
    bottleneck_gap = test_summary.get("direction_minus_magnitude_oracle_gap")
    if test_summary:
        findings.append({
            "priority": "P1",
            "name": "Oracle swap separates direction from magnitude",
            "level": classify_level(
                bottleneck_gap is not None and abs(bottleneck_gap) < 0.0005,
                warn=bottleneck_gap is not None and abs(bottleneck_gap) < 0.0015,
            ),
            "evidence": test_summary,
            "interpretation": (
                "pred_direction_true_magnitude keeps the model direction but gives it the true "
                "step length. true_direction_pred_magnitude keeps the model length but gives it "
                "the true direction. The lower oracle RMSE identifies the replacement that helped "
                "more: lower pred_direction_true_magnitude means magnitude is the larger bottleneck; "
                "lower true_direction_pred_magnitude means direction is the larger bottleneck."
            ),
        })

    plots = [
        item for spec in [
            ("outputs/diag_predictions/plot1_pred_vs_true_magnitude_test.png", "Magnitude calibration used alongside the oracle-swap table."),
            ("outputs/diag_predictions/plot_ddim5_vs_terminal_direction.png", "Sampler-induced direction loss after the separated-head run."),
            ("outputs/diag_predictions/plot_ddim5_vs_terminal_magnitude.png", "Sampler-induced magnitude shift after the separated-head run."),
            ("outputs/diag_progress_delta/plot_prediction_quality_by_progress.png", "Progress-binned direction/magnitude quality after the separated-head run."),
        ]
        if (item := existing_plot(*spec)) is not None
    ]

    recommendations = [
        "Use the test oracle-swap gap as the main decision rule: lower pred_direction_true_magnitude means fix magnitude; lower true_direction_pred_magnitude means fix direction.",
        "If replacing model magnitude with true magnitude helps much more than replacing direction, disable architecture changes that over-amplify magnitude before adding more direction losses.",
        "If both oracle rows are poor, the latent direction and magnitude are entangled with geometry/AoA and the sampler path must be isolated next.",
        "For separated-head runs, compare oracle-swap metrics before and after training; rollout xy_rmse alone can hide a direction/magnitude trade-off.",
    ]

    return {
        "summary": {
            "verdict": "Use oracle-swap metrics to decide whether direction or magnitude is the current bottleneck.",
            "separate_head_enabled": sep_cfg.get("enabled"),
            "source": "outputs/diag_predictions/rollout_accumulation.json",
        },
        "split_summaries": split_summaries,
        "findings": findings,
        "plots": plots,
        "recommendations": recommendations,
    }


def build_p1_rollout_audit(summary: dict[str, Any]) -> dict[str, Any]:
    metrics = load_json(LOCAL / "outputs" / "train748_seed42" / "metrics" / "metrics_summary.json")
    if metrics is None:
        metrics = load_json(LOCAL / "outputs" / "frac100" / "metrics" / "metrics_summary.json")

    diagnostics = {item.get("key"): item for item in summary.get("diagnostics", []) if isinstance(item, dict)}
    pred_comp = dig(diagnostics.get("predictions_ddim5"), "outputs", "expected_json", "ddim5_vs_terminal_summary.json")
    transition = dig(diagnostics.get("transition"), "outputs", "expected_json", "summary.json")

    gen = dig(metrics, "DDM", "generation_metrics") or {}
    one_step = dig(metrics, "one_step", "test_local_step") or {}
    airfoil_stats = gen.get("airfoil_statistics_generated_vs_true") or {}
    sampler_sweep_rows = (
        dig(metrics, "DDM_Model_B", "rollout_sampler_sweep", "rows_by_sampler")
        or dig(metrics, "diagnostics", "rollout_sampler_sweep", "rows_by_sampler")
        or {}
    )
    rollout_selection = (
        dig(metrics, "DDM_Model_B", "rollout_selection")
        or dig(metrics, "diagnostics", "rollout_selection")
        or {}
    )
    selected_label = rollout_selection.get("selected_label")
    terminal_sampler = find_sampler_row(sampler_sweep_rows, "terminal_x0")
    selected_sampler = (
        find_sampler_row(sampler_sweep_rows, selected_label) if selected_label else None
    ) or find_sampler_row(sampler_sweep_rows, "ddim")
    terminal_row = terminal_sampler[1] if terminal_sampler else {}
    selected_row = selected_sampler[1] if selected_sampler else {}
    terminal_rollout_xy_rmse = safe_float(terminal_row.get("xy_rmse"))
    selected_rollout_xy_rmse = safe_float(selected_row.get("xy_rmse"))
    rollout_xy_rmse_gain_frac = None
    if (
        terminal_rollout_xy_rmse is not None
        and selected_rollout_xy_rmse is not None
        and terminal_rollout_xy_rmse > 0
    ):
        rollout_xy_rmse_gain_frac = (
            (terminal_rollout_xy_rmse - selected_rollout_xy_rmse) / terminal_rollout_xy_rmse
        )

    rollout_rmse = safe_float(gen.get("xy_rmse_rollout"))
    rollout_label = gen.get("rollout_selection_label")
    rollout_latent_mse = safe_float(gen.get("latent_mse"))
    one_step_rmse = safe_float(one_step.get("xy_rmse"))
    one_step_latent_closer = safe_float(one_step.get("latent_closer_frac"))
    one_step_ae_closer = safe_float(one_step.get("xy_closer_frac_ae_space"))
    aoa_mae = safe_float(gen.get("aoa_mae"))
    aoa_rmse = safe_float(gen.get("aoa_rmse"))
    aoa_bias = safe_float(gen.get("aoa_bias"))
    max_thickness_error = safe_float(airfoil_stats.get("max_thickness_error"))
    mean_thickness_error = safe_float(airfoil_stats.get("mean_thickness_error"))
    max_camber_abs_error = safe_float(airfoil_stats.get("max_camber_abs_error"))
    mean_camber_error = safe_float(airfoil_stats.get("mean_camber_error"))

    terminal_cos = safe_float(dig(pred_comp, "terminal_x0", "mean_cosine"))
    ddim_cos = safe_float(dig(pred_comp, "ddim_5", "mean_cosine"))
    terminal_ratio = safe_float(dig(pred_comp, "terminal_x0", "ratio_excl_nearzero"))
    ddim_ratio = safe_float(dig(pred_comp, "ddim_5", "ratio_excl_nearzero"))

    train_dip = safe_float(dig(transition, "test_A", "train", "frac_strong_dip"))
    test_dip = safe_float(dig(transition, "test_A", "test", "frac_strong_dip"))
    train_cos_10 = safe_float(dig(transition, "test_A", "train", "mean_cos_z10"))
    train_cos_25 = safe_float(dig(transition, "test_A", "train", "mean_cos_z25"))
    test_cos_10 = safe_float(dig(transition, "test_A", "test", "mean_cos_z10"))
    test_cos_25 = safe_float(dig(transition, "test_A", "test", "mean_cos_z25"))

    accumulation_gap = None
    if rollout_rmse is not None and one_step_rmse is not None:
        accumulation_gap = rollout_rmse - one_step_rmse

    findings: list[dict[str, Any]] = []

    if one_step_rmse is not None or rollout_rmse is not None:
        findings.append({
            "priority": "P1",
            "name": "Rollout error exceeds local one-step error",
            "level": classify_level(
                accumulation_gap is not None and accumulation_gap <= 0.001,
                warn=accumulation_gap is not None and accumulation_gap <= 0.0025,
            ),
            "evidence": {
                "one_step_xy_rmse": one_step_rmse,
                "rollout_xy_rmse": rollout_rmse,
                "rollout_minus_one_step": accumulation_gap,
                "rollout_label": rollout_label,
                "one_step_latent_closer_frac": one_step_latent_closer,
                "one_step_xy_closer_frac_ae_space": one_step_ae_closer,
            },
            "interpretation": (
                "The model is better locally than after rollout, so P1 should separate local "
                "prediction quality from rollout accumulation/sampler effects."
            ),
        })

    if terminal_cos is not None and ddim_cos is not None:
        sampler_evidence = {
            "terminal_x0_mean_cosine": terminal_cos,
            "ddim5_mean_cosine": ddim_cos,
            "terminal_x0_ratio_excl_nearzero": terminal_ratio,
            "ddim5_ratio_excl_nearzero": ddim_ratio,
        }
        interpretation_extra = ""
        # auto_select_best_sampler (introduced 600522cf, 2026-06-07) picks whichever
        # sampler wins full-rollout xy_rmse -- a *different* metric than the
        # teacher-forced per-step cosine compared above. Surface both side by side so
        # the apparent contradiction ("DDIM has worse direction, but is auto-selected
        # as best") reads as two correct measurements of different things, not a bug.
        if rollout_selection.get("auto_select_best_sampler") and (
            terminal_rollout_xy_rmse is not None or selected_rollout_xy_rmse is not None
        ):
            sampler_evidence["rollout_selection_metric"] = rollout_selection.get("selection_metric")
            sampler_evidence["rollout_selected_label"] = selected_label
            sampler_evidence["terminal_x0_rollout_xy_rmse"] = terminal_rollout_xy_rmse
            sampler_evidence["selected_sampler_rollout_xy_rmse"] = selected_rollout_xy_rmse
            gain_txt = (
                f"{rollout_xy_rmse_gain_frac:.0%}" if rollout_xy_rmse_gain_frac is not None else "an unknown amount"
            )
            sel_xy_txt = f"{selected_rollout_xy_rmse:.5f}" if selected_rollout_xy_rmse is not None else "n/a"
            term_xy_txt = f"{terminal_rollout_xy_rmse:.5f}" if terminal_rollout_xy_rmse is not None else "n/a"
            interpretation_extra = (
                f" Note this is not a contradiction with rollout_selection picking "
                f"'{selected_label}': that auto-selector optimizes full-rollout "
                f"{rollout_selection.get('selection_metric', 'xy_rmse')} (where the selected "
                f"sampler currently beats terminal_x0 by {gain_txt}, "
                f"{sel_xy_txt} vs {term_xy_txt}), which is the right "
                "thing to optimize for deployment. Teacher-forced per-step cosine (this finding) "
                "measures a different property -- whether each individual step points the right "
                "way before errors compound -- so it is the right signal for judging "
                "direction-loss engineering changes specifically. Use rollout xy_rmse to pick the "
                "deployed sampler, and terminal_x0 cosine to judge direction-quality changes; "
                "don't let one substitute for the other."
            )
        findings.append({
            "priority": "P1",
            "name": "Sampler path changes direction quality",
            "level": classify_level(ddim_cos >= terminal_cos - 0.02, warn=ddim_cos >= terminal_cos - 0.08),
            "evidence": sampler_evidence,
            "interpretation": (
                "DDIM should not be used as the primary success signal while it rotates or "
                "amplifies the terminal-x0 direction." + interpretation_extra
            ),
        })

    if aoa_mae is not None:
        findings.append({
            "priority": "P1",
            "name": "AoA rollout error is material",
            "level": classify_level(aoa_mae < 0.5 and abs(aoa_bias or 0.0) < 0.25, warn=aoa_mae < 1.0),
            "evidence": {
                "aoa_mae": aoa_mae,
                "aoa_rmse": aoa_rmse,
                "aoa_bias": aoa_bias,
            },
            "interpretation": (
                "AoA is not the whole P0 failure, but a biased accumulated AoA signal can "
                "move the final geometry enough to hide improvements in latent direction."
            ),
        })

    if max_thickness_error is not None or max_camber_abs_error is not None:
        findings.append({
            "priority": "P1",
            "name": "Generated airfoils still show systematic shape drift",
            "level": classify_level(
                (abs(max_thickness_error or 0.0) < 0.010) and (abs(max_camber_abs_error or 0.0) < 0.004),
                warn=(abs(max_thickness_error or 0.0) < 0.020) and (abs(max_camber_abs_error or 0.0) < 0.008),
            ),
            "evidence": {
                "max_thickness_error": max_thickness_error,
                "mean_thickness_error": mean_thickness_error,
                "max_camber_abs_error": max_camber_abs_error,
                "mean_camber_error": mean_camber_error,
                "rollout_latent_mse": rollout_latent_mse,
            },
            "interpretation": (
                "P1 should check whether remaining error is mostly a latent direction problem, "
                "AoA coupling, or a specific geometry statistic such as thickness/camber."
            ),
        })

    if train_dip is not None or test_dip is not None:
        findings.append({
            "priority": "P1",
            "name": "Transition-zone direction remains the main local weak point",
            "level": classify_level((train_dip or 1.0) < 0.30 and (test_dip or 1.0) < 0.30, warn=(train_dip or 1.0) < 0.55),
            "evidence": {
                "train_strong_dip_fraction": train_dip,
                "test_strong_dip_fraction": test_dip,
                "train_cos_at_0p10": train_cos_10,
                "train_cos_at_0p25": train_cos_25,
                "test_cos_at_0p10": test_cos_10,
                "test_cos_at_0p25": test_cos_25,
            },
            "interpretation": (
                "The 25 percent zone should be audited separately from global rollout because "
                "its true directions are coherent enough to learn, but the model still dips there."
            ),
        })

    if isinstance(sampler_sweep_rows, dict) and sampler_sweep_rows:
        deployable_rows = {
            label: row
            for label, row in sampler_sweep_rows.items()
            if isinstance(row, dict) and row.get("deployable_sampler", True)
        }
        oracle_rows = {
            label: row
            for label, row in sampler_sweep_rows.items()
            if isinstance(row, dict) and row.get("oracle_aoa_audit", False)
        }
        best_deployable = None
        best_oracle = None
        if deployable_rows:
            best_deployable = min(
                deployable_rows.items(),
                key=lambda item: safe_float(item[1].get("xy_rmse")) if safe_float(item[1].get("xy_rmse")) is not None else float("inf"),
            )
        if oracle_rows:
            best_oracle = min(
                oracle_rows.items(),
                key=lambda item: safe_float(item[1].get("xy_rmse")) if safe_float(item[1].get("xy_rmse")) is not None else float("inf"),
            )
        if best_deployable is not None and best_oracle is not None:
            deployable_rmse = safe_float(best_deployable[1].get("xy_rmse"))
            oracle_rmse = safe_float(best_oracle[1].get("xy_rmse"))
            gain = None
            if deployable_rmse is not None and oracle_rmse is not None:
                gain = deployable_rmse - oracle_rmse
            findings.append({
                "priority": "P1",
                "name": "Oracle-AoA control quantifies AoA-limited rollout error",
                "level": classify_level(gain is not None and gain < 0.0005, warn=gain is not None and gain < 0.0015),
                "evidence": {
                    "best_deployable_sampler": best_deployable[0],
                    "best_deployable_xy_rmse": deployable_rmse,
                    "best_oracle_aoa_sampler": best_oracle[0],
                    "best_oracle_aoa_xy_rmse": oracle_rmse,
                    "xy_rmse_improvement_if_oracle_aoa": gain,
                },
                "interpretation": (
                    "If the oracle-AoA row is much better, AoA accumulation/bias is a primary "
                    "P1 blocker. If it is similar, the remaining error is mostly geometry/sampler."
                ),
            })

    plot_specs = [
        ("outputs/diag_25pct/testA_percase_dip_train.png", "Train cases: cosine around 10 percent vs 25 percent progress. Look for systematic dips."),
        ("outputs/diag_25pct/testA_percase_dip_test.png", "Test cases: same transition dip check on held-out trajectories."),
        ("outputs/diag_25pct/testB_pca_directions_test.png", "PCA of true transition directions. Coherent PCA means the target is learnable, not pure multimodal noise."),
        ("outputs/diag_25pct/testC_aoa_correlation_test.png", "AoA correlation at the transition zone; checks whether AoA explains the dip."),
        ("outputs/diag_predictions/plot1_pred_vs_true_magnitude_train.png", "Train predicted-vs-true magnitude; separates under/over-amplitude from direction issues."),
        ("outputs/diag_predictions/plot1_pred_vs_true_magnitude_test.png", "Test predicted-vs-true magnitude; compare against train for generalization."),
        ("outputs/diag_predictions/plot_ddim5_vs_terminal_direction.png", "Terminal-x0 vs DDIM-5 direction quality; shows sampler-induced direction loss."),
        ("outputs/diag_predictions/plot_ddim5_vs_terminal_magnitude.png", "Terminal-x0 vs DDIM-5 magnitude behavior; shows sampler-induced gain/attenuation."),
        ("outputs/diag_predictions/plot3_ratio_vs_lengthscale_test.png", "Ratio vs true length scale; reveals tiny-target denominator artifacts."),
        ("outputs/diag_progress_delta/plot_true_delta_distribution_by_progress.png", "True delta distribution by progress; use it to place regularization only where the target distribution supports it."),
        ("outputs/diag_progress_delta/plot_prediction_quality_by_progress.png", "Prediction quality by progress; shows which progress bins need direction or magnitude help."),
        ("outputs/diag_progress_delta/plot_regularization_schedule_recommendation.png", "Suggested progress-binned regularization weights."),
        ("outputs/diag_lengthscale/plot2_lengthscale_trajectory_train.png", "Train true delta scale over progress; shows early-large / late-small target distribution."),
        ("outputs/diag_lengthscale/plot2_lengthscale_trajectory_test.png", "Test true delta scale over progress; compare train/test scale profile."),
        ("outputs/diag_rollout_trajectory/rollout_overview_all_cases.png", "Visual rollout overview across representative cases."),
    ]
    plots = [item for spec in plot_specs if (item := existing_plot(*spec)) is not None]

    recommendations = [
        "After the next training run, execute `python3 diag_pipeline.py --summarize-only` first to compare P1 metrics without rerunning every plot.",
        "If AoA_MAE stays above 0.75 or AoA bias is large, split the AoA head diagnostic before changing geometry loss.",
        "Use the oracleAoA rows in the sampler sweep as a leak-control: large improvement means fix AoA before geometry.",
        "If terminal_x0 remains better than DDIM-5, keep terminal_x0 as the P1 reference sampler and treat DDIM as a separate sampler bug.",
        "If transition dip persists while PCA remains coherent, add a targeted 0.20-0.35 progress audit/loss rather than global phase balancing.",
        "Use the listed plots as fixed visual checkpoints: transition dip, true-direction PCA, DDIM-vs-terminal, magnitude-vs-true, and rollout overview.",
    ]

    return {
        "summary": {
            "verdict": "P1 should isolate rollout accumulation, AoA coupling, sampler degradation, and transition-zone direction before new global regularization.",
            "metrics_source": "outputs/train748_seed42/metrics/metrics_summary.json",
        },
        "findings": findings,
        "plots": plots,
        "recommendations": recommendations,
    }


def _aoa_stats(rows: list[dict[str, float]]) -> dict[str, Any]:
    if not rows:
        return {"n": 0}
    errors = [row["error"] for row in rows]
    abs_errors = [abs(value) for value in errors]
    trues = [row["true"] for row in rows]
    preds = sorted(row["pred"] for row in rows)

    def quantile(sorted_values: list[float], q: float) -> float:
        if not sorted_values:
            return float("nan")
        idx = int(round((len(sorted_values) - 1) * q))
        return float(sorted_values[max(0, min(idx, len(sorted_values) - 1))])

    return {
        "n": len(rows),
        "true_mean": float(sum(trues) / len(trues)),
        "true_abs_mean": float(sum(abs(value) for value in trues) / len(trues)),
        "pred_mean": float(sum(preds) / len(preds)),
        "pred_p10": quantile(preds, 0.10),
        "pred_median": quantile(preds, 0.50),
        "pred_p90": quantile(preds, 0.90),
        "bias": float(sum(errors) / len(errors)),
        "mae": float(sum(abs_errors) / len(abs_errors)),
    }


def build_aoa_bias_audit(summary: dict[str, Any]) -> dict[str, Any]:
    del summary
    metrics = load_json(LOCAL / "outputs" / "train748_seed42" / "metrics" / "metrics_summary.json")
    if metrics is None:
        metrics = load_json(LOCAL / "outputs" / "frac100" / "metrics" / "metrics_summary.json")
    metrics = metrics if isinstance(metrics, dict) else {}
    csv_path = LOCAL / "outputs" / "train748_seed42" / "metrics" / "csv" / "one_step_all_pair_metrics.csv"

    cfg = dig(metrics, "DDM_Model_B", "aoa_regularization") or {}
    gen = dig(metrics, "DDM", "generation_metrics") or {}
    local = dig(metrics, "one_step", "test_local_step") or {}

    rows: list[dict[str, float]] = []
    if csv_path.exists():
        with csv_path.open(newline="") as handle:
            reader = csv.DictReader(handle)
            for raw in reader:
                try:
                    true = float(raw["aoa_true"])
                    pred = float(raw["aoa_pred"])
                    progress = float(raw.get("progress_raw") or float("nan"))
                except (KeyError, TypeError, ValueError):
                    continue
                rows.append(
                    {
                        "true": true,
                        "pred": pred,
                        "error": pred - true,
                        "progress": progress,
                    }
                )

    threshold = finite_float(cfg.get("zero_true_abs_threshold")) or 0.25
    near_zero = [row for row in rows if abs(row["true"]) <= threshold]
    true_abs_bins = [
        ("0.00-0.25", 0.0, 0.25),
        ("0.25-1.00", 0.25, 1.0),
        ("1.00-2.00", 1.0, 2.0),
        ("2.00-3.00", 2.0, 3.0),
        ("3.00-4.00", 3.0, 4.0),
        ("4.00+", 4.0, float("inf")),
    ]
    bin_stats = []
    for label, lo, hi in true_abs_bins:
        subset = [row for row in rows if lo <= abs(row["true"]) < hi]
        if subset:
            stat = _aoa_stats(subset)
            stat["true_abs_bin"] = label
            bin_stats.append(stat)

    overall_stats = _aoa_stats(rows)
    near_zero_stats = _aoa_stats(near_zero)
    local_mae = safe_float(local.get("aoa_mae"))
    local_bias = safe_float(local.get("aoa_bias"))
    rollout_mae = safe_float(gen.get("aoa_mae"))
    rollout_bias = safe_float(gen.get("aoa_bias"))

    findings: list[dict[str, Any]] = []
    findings.append({
        "priority": "P1",
        "name": "AoA regularization configuration",
        "level": "ok" if cfg.get("zero_reg_weight", 0.0) or cfg.get("zero_bias_loss_weight", 0.0) else "warn",
        "evidence": {
            "alpha_next_loss_weight": cfg.get("alpha_next_loss_weight"),
            "zero_reg_weight": cfg.get("zero_reg_weight"),
            "zero_bias_loss_weight": cfg.get("zero_bias_loss_weight"),
            "zero_true_abs_threshold": cfg.get("zero_true_abs_threshold"),
            "zero_huber_beta": cfg.get("zero_huber_beta"),
        },
        "interpretation": "This should be non-zero for the AoA near-zero bias experiment.",
    })
    if near_zero_stats.get("n", 0):
        near_bias = finite_float(near_zero_stats.get("bias"))
        near_mae = finite_float(near_zero_stats.get("mae"))
        near_median = finite_float(near_zero_stats.get("pred_median"))
        bias_eps = 1e-9
        # Derive the direction word from the *current* evidence every run -- do not hardcode
        # it. This used to read "overpredicted ... drifting into a positive 1-4 degree band"
        # as a fixed string; a later AoA-zero regularization run flipped the sign (near-zero
        # bias went from +1.33 to negative, and the global rollout bias overshot to -2.585),
        # which made that fixed string actively contradict the evidence sitting right next
        # to it. A dynamically derived sentence cannot go stale like that again.
        if near_bias is not None and near_bias > bias_eps:
            near_direction, near_drift = "overpredicted", "drifting into a positive band"
        elif near_bias is not None and near_bias < -bias_eps:
            near_direction, near_drift = "underpredicted", "drifting into a negative band"
        else:
            near_direction, near_drift = "well-centered", "staying close to zero"
        if near_bias is not None and near_mae is not None and near_median is not None:
            near_interpretation = (
                f"This isolates the regime the rollout visibly fails: target AoA near zero "
                f"but predicted AoA is {near_drift} "
                f"(bias={near_bias:+.3f} deg, median={near_median:+.3f} deg, mae={near_mae:.3f} deg). "
                "This direction is read from `evidence` above, not assumed -- the sign has "
                "already flipped once after a regularization change, so re-check it on every run."
            )
        else:
            near_interpretation = "This isolates the regime the rollout visibly fails: target AoA near zero."
        findings.append({
            "priority": "P1",
            "name": f"Near-zero true AoA is {near_direction}",
            "level": classify_level(
                near_bias is not None and abs(near_bias) < 0.25 and near_mae is not None and near_mae < 0.5,
                warn=near_bias is not None and abs(near_bias) < 0.75 and near_mae is not None and near_mae < 1.0,
            ),
            "evidence": near_zero_stats,
            "interpretation": near_interpretation,
        })
    if rollout_mae is not None or local_mae is not None:
        findings.append({
            "priority": "P1",
            "name": "AoA bias accumulates from local pair error to rollout error",
            "level": classify_level(
                rollout_mae is not None and rollout_mae < 0.75 and abs(rollout_bias or 0.0) < 0.5,
                warn=rollout_mae is not None and rollout_mae < 1.25,
            ),
            "evidence": {
                "local_aoa_mae": local_mae,
                "local_aoa_bias": local_bias,
                "rollout_aoa_mae": rollout_mae,
                "rollout_aoa_bias": rollout_bias,
            },
            "interpretation": (
                "In delta_x0 mode the predicted AoA increment is added over the trajectory, "
                "so even modest positive local bias can become a large rollout bias."
            ),
        })

    recommendations = [
        "Track near_zero.bias and near_zero.pred_median after the next run; these should move toward zero before trusting rollout AoA.",
        "Reject the AoA regularizer if near-zero bias improves but DDIM-5 geometry degrades beyond the Progress-Reg v1 baseline.",
        "If near-zero improves but high-AoA bins worsen, split the AoA head/loss by true-AoA regime rather than increasing the global alpha loss.",
    ]

    # Build the verdict from this run's overall/near-zero bias instead of hardcoding a
    # direction: the previous fixed wording ("... is systematically overpredicted") was
    # written when overall/near-zero bias were positive, then a later AoA-zero run flipped
    # both negative (overall rollout bias overshot to -2.585, near-zero bias to -0.119) --
    # at which point the fixed text started asserting the opposite of the evidence next to
    # it. Recomputing it keeps the headline in sync with whatever the data says this time.
    overall_bias = finite_float(overall_stats.get("bias"))
    near_bias_for_verdict = finite_float(near_zero_stats.get("bias")) if near_zero_stats.get("n", 0) else None
    if overall_bias is None:
        verdict = "AoA should be diagnosed separately from geometry."
    else:
        if overall_bias > 0.25:
            overall_direction = "systematically overpredicted"
        elif overall_bias < -0.25:
            overall_direction = "systematically underpredicted"
        else:
            overall_direction = "roughly centered (within +/-0.25 deg)"
        verdict = (
            "AoA should be diagnosed separately from geometry: across all pairs, AoA is currently "
            f"{overall_direction} (overall bias={overall_bias:+.3f} deg"
            + (f", near-zero bias={near_bias_for_verdict:+.3f} deg" if near_bias_for_verdict is not None else "")
            + "). This direction is recomputed from `overall`/`near_zero` each run -- it has already "
            "flipped sign once after a regularization change, so do not let a stale headline override it."
        )

    return {
        "summary": {
            "verdict": verdict,
            "source_csv": str(csv_path.relative_to(LOCAL)),
            "near_zero_threshold": threshold,
        },
        "overall": overall_stats,
        "near_zero": near_zero_stats,
        "true_abs_bins": bin_stats,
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
                    ratio = finite_float(obj.get("ratio_early_to_late"))
                    case_scale = obj.get("per_case_mean_scale") or {}
                    case_ratio = finite_float(case_scale.get("ratio_p95_p5", case_scale.get("ratio_max_min")))
                    if ratio is not None:
                        hints.append(f"{split} early/late delta ratio={ratio:.2f}x.")
                    if case_ratio is not None:
                        hints.append(f"{split} filtered case-scale ratio={case_ratio:.2f}x.")
        elif key == "transition":
            obj = data.get("summary.json")
            if isinstance(obj, dict):
                for split_name in ("test", "train"):
                    split = obj.get("test_A", {}).get(split_name)
                    if isinstance(split, dict):
                        dip = split.get("frac_strong_dip")
                        if dip is not None:
                            hints.append(f"{split_name} transition strong-dip fraction={100.0 * float(dip):.1f}%.")
        elif key == "progress_delta":
            obj = data.get("progress_delta_regularization.json")
            primary = dig(obj, "regularization_recommendation", "focus", "primary_window")
            if isinstance(primary, list) and len(primary) == 2:
                hints.append(f"regularization primary progress window={primary[0]:.2f}-{primary[1]:.2f}.")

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
        "# Model B newAE kopie Diagnostics",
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

    p1 = summary.get("p1_rollout_audit") or {}
    p1_findings = p1.get("findings") or []
    if p1_findings:
        lines.extend(["", "## P1 Rollout/Shape Audit", ""])
        verdict = dig(p1, "summary", "verdict")
        if verdict:
            lines.append(f"Verdict: {verdict}")
            lines.append("")
        for item in p1_findings:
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

    aoa = summary.get("aoa_bias_audit") or {}
    aoa_findings = aoa.get("findings") or []
    if aoa_findings:
        lines.extend(["", "## AoA Bias Audit", ""])
        verdict = dig(aoa, "summary", "verdict")
        if verdict:
            lines.append(f"Verdict: {verdict}")
            lines.append("")
        for item in aoa_findings:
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
        bins = aoa.get("true_abs_bins") or []
        if bins:
            lines.extend(["", "## AoA True-Abs Bins", ""])
            for row in bins:
                lines.append(
                    "- "
                    f"{row.get('true_abs_bin')}: n={row.get('n')}, "
                    f"true_mean={row.get('true_mean'):.3f}, "
                    f"pred_median={row.get('pred_median'):.3f}, "
                    f"bias={row.get('bias'):.3f}, mae={row.get('mae'):.3f}"
                )

    aoa_recommendations = aoa.get("recommendations") or []
    if aoa_recommendations:
        lines.extend(["", "## AoA Recommendations", ""])
        lines.extend(f"- {item}" for item in aoa_recommendations)

    prog = summary.get("progress_regularization_audit") or {}
    prog_findings = prog.get("findings") or []
    if prog_findings:
        lines.extend(["", "## Progress Regularization Audit", ""])
        verdict = dig(prog, "summary", "verdict")
        primary_window = dig(prog, "summary", "primary_window")
        if verdict:
            lines.append(f"Verdict: {verdict}")
        if primary_window:
            lines.append(f"Primary window: {primary_window}")
        lines.append("")
        for item in prog_findings:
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

    top_bins = prog.get("top_bins") or []
    if top_bins:
        lines.extend(["", "## Progress Top Bins", ""])
        for row in top_bins[:5]:
            lines.append(
                "- "
                f"{row.get('progress_lo'):.2f}-{row.get('progress_hi'):.2f}: "
                f"score={row.get('problem_score'):.3f}, "
                f"dir_w={row.get('direction_weight'):.2f}, "
                f"mag_w={row.get('magnitude_weight'):.2f}, "
                f"tiny_w={row.get('tiny_target_weight'):.2f}, "
                f"train_cos={row.get('train_cosine_mean'):.3f}, "
                f"test_cos={row.get('test_cosine_mean'):.3f}"
            )

    prog_recommendations = prog.get("recommendations") or []
    if prog_recommendations:
        lines.extend(["", "## Progress Regularization Recommendations", ""])
        lines.extend(f"- {item}" for item in prog_recommendations)

    sep = summary.get("dir_mag_separation_audit") or {}
    sep_findings = sep.get("findings") or []
    if sep_findings:
        lines.extend(["", "## Direction/Magnitude Separation Audit", ""])
        verdict = dig(sep, "summary", "verdict")
        enabled = dig(sep, "summary", "separate_head_enabled")
        if verdict:
            lines.append(f"Verdict: {verdict}")
        lines.append(f"Separate head enabled: {enabled}")
        lines.append("")
        for item in sep_findings:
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

    sep_recommendations = sep.get("recommendations") or []
    if sep_recommendations:
        lines.extend(["", "## Direction/Magnitude Recommendations", ""])
        lines.extend(f"- {item}" for item in sep_recommendations)

    plots = p1.get("plots") or []
    prog_plots = prog.get("plots") or []
    sep_plots = sep.get("plots") or []
    if prog_plots:
        plots = prog_plots + plots
    if sep_plots:
        plots = sep_plots + plots
    deduped_plots = []
    seen_plot_paths = set()
    for item in plots:
        path = item.get("path")
        if path in seen_plot_paths:
            continue
        seen_plot_paths.add(path)
        deduped_plots.append(item)
    plots = deduped_plots
    if plots:
        lines.extend(["", "## P1 Plots To Inspect", ""])
        for item in plots:
            lines.append(f"- `{item.get('path')}`")
            lines.append(f"  {item.get('description')}")

    p1_recommendations = p1.get("recommendations") or []
    if p1_recommendations:
        lines.extend(["", "## P1 Recommended Next Checks", ""])
        lines.extend(f"- {item}" for item in p1_recommendations)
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
        previous_items = previous.get("diagnostics", []) if isinstance(previous, dict) else []
        previous_by_key = {
            item.get("key"): item
            for item in previous_items
            if isinstance(item, dict) and item.get("key")
        }
        results = []
        for diag in DIAGNOSTICS:
            old = previous_by_key.get(diag.key, {})
            results.append({
                "key": diag.key,
                "script": diag.script,
                "status": old.get("status", "not_run"),
                "returncode": old.get("returncode"),
                "seconds": old.get("seconds", 0.0),
                "log": old.get("log", str((LOG_DIR / f"{diag.key}.log").relative_to(LOCAL))),
                "purpose": diag.purpose,
                "outputs": collect_outputs(diag),
            })
        summary = {
            "generated_at": time.strftime("%Y-%m-%d %H:%M:%S %z"),
            "model_dir": str(LOCAL),
            "diagnostics": results,
        }
        summary["problem_hints"] = extract_problem_hints(summary)
        summary["p0_scale_audit"] = build_p0_scale_audit(summary)
        summary["p1_rollout_audit"] = build_p1_rollout_audit(summary)
        summary["aoa_bias_audit"] = build_aoa_bias_audit(summary)
        summary["progress_regularization_audit"] = build_progress_regularization_audit(summary)
        summary["dir_mag_separation_audit"] = build_dir_mag_separation_audit(summary)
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
    summary["p1_rollout_audit"] = build_p1_rollout_audit(summary)
    summary["aoa_bias_audit"] = build_aoa_bias_audit(summary)
    summary["progress_regularization_audit"] = build_progress_regularization_audit(summary)
    summary["dir_mag_separation_audit"] = build_dir_mag_separation_audit(summary)
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2))
    write_markdown(summary)

    print(f"\nSummary: {OUT / 'summary.json'}")
    print(f"Report:  {OUT / 'report.md'}")
    failed = [r for r in results if r["status"] not in {"ok"}]
    return 1 if failed and args.fail_fast else 0


if __name__ == "__main__":
    raise SystemExit(main())
