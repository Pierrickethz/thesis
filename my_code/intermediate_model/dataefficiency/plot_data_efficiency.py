from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
from typing import Any


MODELS = {
    "Model A": Path("../model_a/outputs"),
    "Model B": Path("../model_b/outputs"),
}


def default_fractions() -> list[int]:
    try:
        from dataefficiency.pipeline import FRACTIONS
    except Exception:
        return [100, 75, 50, 25, 10]
    return list(FRACTIONS)


def _as_float(value: Any) -> float | None:
    if value is None:
        return None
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


def extract_mse(summary: dict[str, Any]) -> tuple[float | None, str | None]:
    candidates = [
        ("DDM.generation_metrics.xy_mse", ("DDM", "generation_metrics", "xy_mse")),
        ("DDM.generation_metrics.xy_mse_rollout", ("DDM", "generation_metrics", "xy_mse_rollout")),
        ("DDM.generation_metrics.rollout_xy_mse", ("DDM", "generation_metrics", "rollout_xy_mse")),
        ("one_step.test_local_step.xy_mse", ("one_step", "test_local_step", "xy_mse")),
        ("one_step.direct_jump.xy_mse", ("one_step", "direct_jump", "xy_mse")),
    ]
    for label, path in candidates:
        value = _as_float(_get_nested(summary, path))
        if value is not None:
            return value, label
    return None, None


def collect_rows(base_dir: Path, fractions: list[int]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    script_dir = Path(__file__).resolve().parent
    for model_name, rel_output_dir in MODELS.items():
        output_dir = (script_dir / rel_output_dir).resolve()
        for fraction in fractions:
            summary_path = output_dir / f"frac{fraction}" / "metrics" / "metrics_summary.json"
            if not summary_path.exists():
                print(f"[warn] missing {model_name} frac{fraction}: {summary_path}")
                rows.append(
                    {
                        "model": model_name,
                        "fraction": fraction,
                        "mse": "",
                        "metric_path": "",
                        "summary_path": str(summary_path),
                    }
                )
                continue
            with summary_path.open("r", encoding="utf-8") as f:
                summary = json.load(f)
            mse, metric_path = extract_mse(summary)
            if mse is None:
                print(f"[warn] no MSE metric found in {summary_path}")
            rows.append(
                {
                    "model": model_name,
                    "fraction": fraction,
                    "mse": "" if mse is None else mse,
                    "metric_path": "" if metric_path is None else metric_path,
                    "summary_path": str(summary_path),
                }
            )
    return rows


def write_csv(rows: list[dict[str, Any]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["model", "fraction", "mse", "metric_path", "summary_path"])
        writer.writeheader()
        writer.writerows(rows)


def plot_rows(rows: list[dict[str, Any]], path: Path) -> None:
    import matplotlib.pyplot as plt

    path.parent.mkdir(parents=True, exist_ok=True)
    plt.figure(figsize=(8.5, 5.2))

    plotted = False
    for model_name in MODELS:
        model_rows = [r for r in rows if r["model"] == model_name and r["mse"] != ""]
        if not model_rows:
            continue
        model_rows.sort(key=lambda r: int(r["fraction"]))
        x = [int(r["fraction"]) for r in model_rows]
        y = [float(r["mse"]) for r in model_rows]
        plt.plot(x, y, marker="o", linewidth=2.0, label=model_name)
        plotted = True

    if not plotted:
        raise RuntimeError("No plottable MSE values found. Run model_a/model_b fractions first.")

    plt.yscale("log")
    plt.gca().invert_xaxis()
    fractions = sorted({int(r["fraction"]) for r in rows}, reverse=True)
    plt.xticks(fractions)
    plt.xlabel("Training fraction (%)")
    plt.ylabel("Generated final-airfoil MSE")
    plt.title("Model A vs. Model B Data Efficiency")
    plt.grid(True, which="both", alpha=0.25)
    plt.legend()
    plt.tight_layout()
    plt.savefig(path, dpi=300)
    plt.close()


def main() -> None:
    parser = argparse.ArgumentParser(description="Plot Model A/B data efficiency from fraction outputs.")
    parser.add_argument("--output-dir", type=Path, default=Path(__file__).resolve().parent / "outputs")
    parser.add_argument("--fractions", type=int, nargs="*", default=default_fractions())
    args = parser.parse_args()

    rows = collect_rows(args.output_dir, args.fractions)
    csv_path = args.output_dir / "data_efficiency_mse.csv"
    plot_path = args.output_dir / "data_efficiency_mse.png"
    write_csv(rows, csv_path)
    plot_rows(rows, plot_path)
    print(f"wrote {csv_path}")
    print(f"wrote {plot_path}")


if __name__ == "__main__":
    main()
