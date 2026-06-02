from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
from typing import Any


SCRIPT_DIR = Path(__file__).resolve().parent
DEFAULT_OUTPUT_DIR = SCRIPT_DIR / "outputs"
MODEL_LABELS = {
    "model_a": "Model A",
    "model_b": "Model B",
}
MODEL_STYLES = {
    "model_a": {"color": "tab:orange", "marker": "o"},
    "model_b": {"color": "tab:blue", "marker": "s"},
}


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


def _regime_sort_key(path: Path) -> tuple[int, int]:
    stem = path.stem.replace("metric_summary_", "")
    if stem == "full":
        return (1, 10**9)
    return (0, int(stem))


def collect_seed_rows(output_dir: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for summary_path in sorted(output_dir.glob("metric_summary_*.json"), key=_regime_sort_key):
        if summary_path.name == "metric_summary_index.json":
            continue
        with summary_path.open("r", encoding="utf-8") as f:
            regime_summary = json.load(f)
        regime = str(regime_summary["regime"])
        n_train = int(regime_summary["n_train_case_nums_requested"])
        for seed_key, seed_payload in regime_summary.get("seeds", {}).items():
            seed = int(seed_payload.get("seed", seed_key.replace("seed_", "")))
            for model_key, model_summary in seed_payload.get("models", {}).items():
                mse, metric_path = extract_mse(model_summary)
                rows.append(
                    {
                        "regime": regime,
                        "n_train_case_nums": n_train,
                        "seed": seed,
                        "model": model_key,
                        "model_label": MODEL_LABELS.get(model_key, model_key),
                        "mse": "" if mse is None else mse,
                        "metric_path": "" if metric_path is None else metric_path,
                        "summary_path": str(summary_path),
                    }
                )
    return rows


def aggregate_rows(seed_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    import numpy as np

    grouped: dict[tuple[str, int, str], list[float]] = {}
    labels: dict[tuple[str, int, str], str] = {}
    for row in seed_rows:
        if row["mse"] == "":
            continue
        key = (str(row["regime"]), int(row["n_train_case_nums"]), str(row["model"]))
        grouped.setdefault(key, []).append(float(row["mse"]))
        labels[key] = str(row["model_label"])

    aggregate: list[dict[str, Any]] = []
    for (regime, n_train, model), values in sorted(grouped.items(), key=lambda item: (item[0][1], item[0][2])):
        arr = np.asarray(values, dtype=np.float64)
        aggregate.append(
            {
                "regime": regime,
                "n_train_case_nums": n_train,
                "model": model,
                "model_label": labels[(regime, n_train, model)],
                "n_seeds": int(len(arr)),
                "mse_mean": float(np.mean(arr)),
                "mse_std": float(np.std(arr, ddof=1)) if len(arr) > 1 else 0.0,
                "mse_min": float(np.min(arr)),
                "mse_max": float(np.max(arr)),
            }
        )
    return aggregate


def write_csv(rows: list[dict[str, Any]], path: Path, fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def plot_aggregate(rows: list[dict[str, Any]], path: Path) -> None:
    import numpy as np
    import matplotlib.pyplot as plt

    if not rows:
        raise RuntimeError("No plottable aggregate rows found. Run dataefficiency/pipeline.py first.")

    path.parent.mkdir(parents=True, exist_ok=True)
    plt.figure(figsize=(8.8, 5.4))

    for model in sorted({str(r["model"]) for r in rows}):
        model_rows = [r for r in rows if r["model"] == model]
        model_rows.sort(key=lambda r: int(r["n_train_case_nums"]))
        x = np.asarray([int(r["n_train_case_nums"]) for r in model_rows], dtype=np.float64)
        y = np.asarray([float(r["mse_mean"]) for r in model_rows], dtype=np.float64)
        yerr = np.asarray([float(r["mse_std"]) for r in model_rows], dtype=np.float64)
        style = MODEL_STYLES.get(model, {})
        plt.errorbar(
            x,
            y,
            yerr=yerr,
            marker=style.get("marker", "o"),
            color=style.get("color", None),
            linewidth=2.0,
            capsize=4,
            label=MODEL_LABELS.get(model, model),
        )

    xticks = sorted({int(r["n_train_case_nums"]) for r in rows})
    plt.xticks(xticks)
    plt.yscale("log")
    plt.xlabel("Training optimization runs (unique case_num)")
    plt.ylabel("Generated final-airfoil MSE")
    plt.title("Model A vs. Model B Data Efficiency")
    plt.grid(True, which="both", alpha=0.25)
    plt.legend()
    plt.tight_layout()
    plt.savefig(path, dpi=300)
    plt.close()


def main() -> None:
    parser = argparse.ArgumentParser(description="Plot Model A/B data-efficiency curves from metric_summary_*.json.")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    args = parser.parse_args()

    seed_rows = collect_seed_rows(args.output_dir)
    aggregate = aggregate_rows(seed_rows)

    write_csv(
        seed_rows,
        args.output_dir / "data_efficiency_seed_metrics.csv",
        ["regime", "n_train_case_nums", "seed", "model", "model_label", "mse", "metric_path", "summary_path"],
    )
    write_csv(
        aggregate,
        args.output_dir / "data_efficiency_mse.csv",
        ["regime", "n_train_case_nums", "model", "model_label", "n_seeds", "mse_mean", "mse_std", "mse_min", "mse_max"],
    )
    plot_path = args.output_dir / "data_efficiency_mse.png"
    plot_aggregate(aggregate, plot_path)
    print(f"wrote {args.output_dir / 'data_efficiency_seed_metrics.csv'}")
    print(f"wrote {args.output_dir / 'data_efficiency_mse.csv'}")
    print(f"wrote {plot_path}")


if __name__ == "__main__":
    main()
