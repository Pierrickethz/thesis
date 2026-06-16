"""Compare two diag_pipeline summaries and highlight the candidate's problems.

Example:
    python3 compare_diag_pair.py \
      --baseline outputs/gradient_ddpm_cp128_x0_progress_logmag_beta001_n50/diag_pipeline \
      --candidate outputs/gradient_ddpm_cp128_x0_progress_logmag_bwd2grad_n50/diag_pipeline \
      --baseline-name beta001 \
      --candidate-name bwd2grad
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any


SUMMARY_NAME = "gradient_bottleneck_summary.json"


METRICS = (
    ("one_step_xy_mse", "lower"),
    ("rollout_clip_0_075_xy_mse", "lower"),
    ("rollout_unclipped_xy_mse", "lower"),
    ("smooth_to_wavy_xy_mse_median", "lower"),
    ("wavy_to_smooth_xy_mse_median", "lower"),
    ("smooth_to_wavy_model_residual_median", "lower"),
    ("smooth_to_wavy_model_residual_ratio", "lower"),
    ("smooth_to_wavy_magnitude_ratio_median", "near1"),
    ("global_magnitude_ratio_median", "near1"),
    ("global_cos_norm_median", "higher"),
    ("frac_delta_below_noise_floor", "lower"),
    ("aoa_best_alpha_next_probe_mae", "lower"),
    ("aoa_best_final_from_delta_probe_mae", "lower"),
    ("aoa_trained_head_final_mae", "lower"),
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Compare two diag_pipeline bottleneck summaries.")
    parser.add_argument("--baseline", required=True, help="Baseline summary JSON or diag_pipeline/run directory.")
    parser.add_argument("--candidate", required=True, help="Candidate summary JSON or diag_pipeline/run directory.")
    parser.add_argument("--baseline-name", default="baseline")
    parser.add_argument("--candidate-name", default="candidate")
    parser.add_argument("--out", default=None, help="Optional output markdown/text path.")
    return parser.parse_args()


def summary_path(path: str) -> Path:
    p = Path(path)
    if p.is_file():
        return p
    if (p / SUMMARY_NAME).exists():
        return p / SUMMARY_NAME
    if (p / "diag_pipeline" / SUMMARY_NAME).exists():
        return p / "diag_pipeline" / SUMMARY_NAME
    raise SystemExit(f"summary not found below: {p}")


def load(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def f(value: Any) -> float | None:
    try:
        out = float(value)
    except (TypeError, ValueError):
        return None
    return out if math.isfinite(out) else None


def fmt(value: Any) -> str:
    value = f(value)
    if value is None:
        return "NA"
    return f"{value:.3e}"


def metric_score(value: float | None, mode: str) -> float | None:
    if value is None:
        return None
    if mode == "lower":
        return -value
    if mode == "higher":
        return value
    if mode == "near1":
        return -abs(value - 1.0)
    raise ValueError(mode)


def rel_change(base: float | None, cand: float | None, mode: str) -> float | None:
    if base is None or cand is None:
        return None
    if mode == "near1":
        base_err = abs(base - 1.0)
        cand_err = abs(cand - 1.0)
        return (base_err - cand_err) / max(base_err, 1e-12)
    if mode == "lower":
        return (base - cand) / max(abs(base), 1e-12)
    if mode == "higher":
        return (cand - base) / max(abs(base), 1e-12)
    return None


def first25_gain(summary: dict[str, Any]) -> float | None:
    km = summary.get("key_metrics", {})
    base = f((km.get("first25_baseline_rollout") or {}).get("final_xy_mse_mean"))
    teacher = f((km.get("first25_teacher_force_rollout") or {}).get("final_xy_mse_mean"))
    if base is None or teacher is None:
        return None
    return (base - teacher) / max(base, 1e-12)


def oracle_metrics(summary: dict[str, Any]) -> dict[str, float | None]:
    oracle = summary.get("key_metrics", {}).get("oracle_smooth_to_wavy") or {}
    return {
        "oracle_actual": f(oracle.get("actual_xy_mse_median")),
        "oracle_true_dir": f(oracle.get("true_direction_model_magnitude_xy_mse_median")),
        "oracle_true_mag": f(oracle.get("model_direction_true_magnitude_xy_mse_median")),
        "oracle_cosine": f(oracle.get("cosine_median")),
        "oracle_magnitude_ratio": f(oracle.get("magnitude_ratio_median")),
    }


def failed_diagnostics(summary: dict[str, Any]) -> list[str]:
    out = []
    for row in summary.get("diagnostics", []):
        if row.get("returncode") not in (0, None):
            out.append(f"{row.get('key')}:{row.get('returncode')} ({row.get('log')})")
    return out


def main() -> None:
    args = parse_args()
    base_path = summary_path(args.baseline)
    cand_path = summary_path(args.candidate)
    base = load(base_path)
    cand = load(cand_path)
    base_km = base.get("key_metrics", {})
    cand_km = cand.get("key_metrics", {})

    lines: list[str] = []
    lines.append(f"# diag_pipeline comparison: {args.candidate_name} vs {args.baseline_name}")
    lines.append("")
    lines.append(f"- baseline: `{base_path}`")
    lines.append(f"- candidate: `{cand_path}`")
    lines.append("")

    failed = failed_diagnostics(cand)
    if failed:
        lines.append("## P0 candidate diagnostics failed")
        for item in failed:
            lines.append(f"- {item}")
        lines.append("")

    lines.append("## Metric deltas")
    lines.append("")
    lines.append("| metric | baseline | candidate | useful change |")
    lines.append("|---|---:|---:|---:|")
    rows = []
    for key, mode in METRICS:
        b = f(base_km.get(key))
        c = f(cand_km.get(key))
        change = rel_change(b, c, mode)
        rows.append((key, mode, b, c, change))
        change_txt = "NA" if change is None else f"{100.0 * change:+.1f}%"
        lines.append(f"| `{key}` | {fmt(b)} | {fmt(c)} | {change_txt} |")

    base_gain = first25_gain(base)
    cand_gain = first25_gain(cand)
    gain_change = rel_change(base_gain, cand_gain, "lower")
    lines.append(f"| `first25_teacher_gain` | {fmt(base_gain)} | {fmt(cand_gain)} | {'NA' if gain_change is None else f'{100.0 * gain_change:+.1f}%'} |")

    base_oracle = oracle_metrics(base)
    cand_oracle = oracle_metrics(cand)
    for key in base_oracle:
        mode = "higher" if key == "oracle_cosine" else "lower"
        if key == "oracle_magnitude_ratio":
            mode = "near1"
        change = rel_change(base_oracle[key], cand_oracle[key], mode)
        lines.append(f"| `{key}` | {fmt(base_oracle[key])} | {fmt(cand_oracle[key])} | {'NA' if change is None else f'{100.0 * change:+.1f}%'} |")

    problems: list[str] = []
    regressions: list[str] = []
    for key, mode, b, c, change in rows:
        if change is not None and change < -0.05:
            regressions.append(f"`{key}` regressed by {abs(100.0 * change):.1f}% ({fmt(b)} -> {fmt(c)})")
    if cand_gain is not None and cand_gain > 0.10:
        problems.append(f"early rollout still depends on teacher-forcing: first25 gain {cand_gain:.3f}")
    sw_ratio = f(cand_km.get("smooth_to_wavy_model_residual_ratio"))
    if sw_ratio is not None and sw_ratio > 1.5:
        problems.append(f"smooth-to-wavy residual remains high vs wavy-to-smooth: ratio {sw_ratio:.2f}")
    sw_mag = f(cand_km.get("smooth_to_wavy_magnitude_ratio_median"))
    if sw_mag is not None and sw_mag < 0.7:
        problems.append(f"smooth-to-wavy magnitude is still under-shot: median ratio {sw_mag:.3f}")
    frac_noise = f(cand_km.get("frac_delta_below_noise_floor"))
    if frac_noise is not None and frac_noise > 0.5:
        problems.append(f"many deltas remain below terminal noise floor: fraction {frac_noise:.3f}")
    cand_oracle_true_dir = cand_oracle["oracle_true_dir"]
    cand_oracle_true_mag = cand_oracle["oracle_true_mag"]
    if cand_oracle_true_dir is not None and cand_oracle_true_mag is not None:
        bottleneck = "direction" if cand_oracle_true_dir < cand_oracle_true_mag else "magnitude"
        problems.append(f"oracle split still points to {bottleneck} as smooth-to-wavy bottleneck")

    lines.append("")
    lines.append("## Candidate problems")
    if problems:
        for item in problems:
            lines.append(f"- {item}")
    else:
        lines.append("- no obvious absolute bottleneck flags from the summary thresholds")

    lines.append("")
    lines.append("## Regressions vs baseline")
    if regressions:
        for item in regressions:
            lines.append(f"- {item}")
    else:
        lines.append("- no >5% regressions on tracked metrics")

    lines.append("")
    lines.append("## Candidate findings")
    for finding in cand.get("findings", []):
        lines.append(f"- {finding.get('priority', 'P?')} {finding.get('name')}: {finding.get('interpretation')}")

    text = "\n".join(lines) + "\n"
    print(text)
    if args.out:
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(text, encoding="utf-8")
        print(f"wrote {out}")


if __name__ == "__main__":
    main()
