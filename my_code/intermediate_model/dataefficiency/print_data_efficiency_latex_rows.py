from __future__ import annotations

import argparse
import json
import math
import re
from pathlib import Path
from statistics import mean
from typing import Any


DEFAULT_NS = (50, 100, 200, 300, 500, 700, 748)
DEFAULT_SEEDS = (42, 43, 44)
DEFAULT_VARIANT = "x0_progress_logmag_bwd2grad_wavy_dir150_early075"


def _as_float(value: Any) -> float | None:
    try:
        out = float(value)
    except (TypeError, ValueError):
        return None
    return out if math.isfinite(out) else None


def _get_nested(data: dict[str, Any], path: tuple[str, ...]) -> Any:
    cur: Any = data
    for key in path:
        if not isinstance(cur, dict) or key not in cur:
            return None
        cur = cur[key]
    return cur


def _read_json(path: Path) -> dict[str, Any] | None:
    if not path.exists():
        return None
    try:
        with path.open("r", encoding="utf-8") as f:
            data = json.load(f)
    except Exception:
        return None
    return data if isinstance(data, dict) else None


def _run_dir(root: Path, prefix: str, n: int, seed: int) -> Path:
    suffix = "" if seed == 42 else f"_s{seed}"
    return root / f"{prefix}_n{n}{suffix}"


def _metric(summary: dict[str, Any], paths: tuple[tuple[str, ...], ...]) -> float | None:
    for path in paths:
        value = _as_float(_get_nested(summary, path))
        if value is not None:
            return value
    return None


def _summary_metric(run_dir: Path, paths: tuple[tuple[str, ...], ...]) -> float | None:
    for filename in ("metrics_summary.json", "metrics_summary_readable.json"):
        summary = _read_json(run_dir / "metrics" / filename)
        if summary is None:
            continue
        value = _metric(summary, paths)
        if value is not None:
            return value
    return None


def _rollout_xy_mse(run_dir: Path, clip: float) -> float | None:
    clip_str = str(float(clip))
    candidates = (
        run_dir / "diag_pipeline" / "rollout" / f"rollout_eval_clip{clip_str}.json",
        run_dir / "plots" / f"rollout_eval_clip{clip_str}.json",
    )
    for path in candidates:
        data = _read_json(path)
        if data is None:
            continue
        for key in (
            "rollout_final_xy_mse_mean",
            "xy_mse_rollout",
            "rollout_xy_mse",
            "xy_mse",
        ):
            value = _as_float(data.get(key))
            if value is not None:
                return value
    return None


def _collect(values: list[float | None]) -> tuple[float | None, int]:
    finite = [v for v in values if v is not None]
    if not finite:
        return None, 0
    return mean(finite), len(finite)


def _fmt_sci(value: float | None) -> str:
    if value is None:
        return "--"
    if value == 0:
        return "$0$"
    exponent = math.floor(math.log10(abs(value)))
    mantissa = value / (10**exponent)
    return rf"${mantissa:.2f}\times 10^{{{exponent}}}$"


def _fmt_deg(value: float | None) -> str:
    return "--" if value is None else rf"${value:.2f}^\circ$"


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Print LaTeX rows for the data-efficiency table."
    )
    parser.add_argument("--outputs-root", type=Path, default=Path("outputs_new"))
    parser.add_argument("--variant", default=DEFAULT_VARIANT)
    parser.add_argument("--n", type=int, nargs="*", default=list(DEFAULT_NS))
    parser.add_argument("--seeds", type=int, nargs="*", default=list(DEFAULT_SEEDS))
    args = parser.parse_args()

    root = args.outputs_root
    model_a_prefix = "model_a_newAE_kopie_new"
    model_b_prefix = f"gradient_ddpm_cp128_{args.variant}"

    warnings: list[str] = []
    for n in args.n:
        a_xy_values: list[float | None] = []
        a_aoa_values: list[float | None] = []
        b_unclipped_values: list[float | None] = []
        b_clipped_values: list[float | None] = []
        b_aoa_values: list[float | None] = []

        for seed in args.seeds:
            a_dir = _run_dir(root, model_a_prefix, n, seed)
            b_dir = _run_dir(root, model_b_prefix, n, seed)

            a_xy_values.append(
                _summary_metric(a_dir, (("DDM", "generation_metrics", "xy_mse"),))
            )
            a_aoa_values.append(
                _summary_metric(a_dir, (("DDM", "generation_metrics", "aoa_mae"),))
            )
            b_unclipped_values.append(_rollout_xy_mse(b_dir, clip=0.0))
            b_clipped_values.append(_rollout_xy_mse(b_dir, clip=0.075))
            b_aoa_values.append(
                _summary_metric(
                    b_dir,
                    (
                        ("DDM", "generation_metrics", "aoa_mae"),
                        ("DDM", "aoa", "aoa_mae"),
                    ),
                )
            )

        a_xy, a_xy_count = _collect(a_xy_values)
        a_aoa, a_aoa_count = _collect(a_aoa_values)
        b_unclipped, b_unclipped_count = _collect(b_unclipped_values)
        b_clipped, b_clipped_count = _collect(b_clipped_values)
        b_aoa, b_aoa_count = _collect(b_aoa_values)

        counts = {
            "A xy": a_xy_count,
            "A aoa": a_aoa_count,
            "B xy tau=0": b_unclipped_count,
            "B xy tau=0.075": b_clipped_count,
            "B aoa": b_aoa_count,
        }
        for label, count in counts.items():
            if count != len(args.seeds):
                warnings.append(f"n={n}: {label} used {count}/{len(args.seeds)} seeds")

        print(
            f"{n:<3} & {_fmt_sci(a_xy)} & {_fmt_deg(a_aoa)} & "
            f"{_fmt_sci(b_unclipped)} & {_fmt_sci(b_clipped)} & {_fmt_deg(b_aoa)} \\\\"
        )

    if warnings:
        print("\n% Warnings:")
        for warning in warnings:
            print(f"% {warning}")


if __name__ == "__main__":
    main()
