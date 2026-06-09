from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
from typing import Any


SCRIPT_DIR = Path(__file__).resolve().parent
DEFAULT_OUTPUT_DIR = SCRIPT_DIR / "outputs"

# ── Model display configuration ────────────────────────────────────────────────
# Model A = direct inverse design (analogous to "Vanilla Diffusion" in Gabe's paper)
# Model B = trajectory / step-based design (analogous to "Gradient Diffusion")
MODEL_LABELS = {
    "model_a": "Model A (Direct)",
    "model_b": "Model B (Trajectory)",
}
MODEL_STYLES = {
    "model_a": {"color": "#ff7f0e", "marker": "o"},   # orange / circle  (= Vanilla Diffusion)
    "model_b": {"color": "#1f77b4", "marker": "s"},   # blue   / square  (= Gradient Diffusion)
}


# ── Metric helpers ──────────────────────────────────────────────────────────────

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


def extract_xy_mse(summary: dict[str, Any]) -> tuple[float | None, str | None]:
    """Primary metric: generated airfoil XY-MSE vs target airfoil.

    Model B stores the full-rollout metric under xy_mse_rollout; model A
    stores it under xy_mse.  We try rollout first so model_b gets the right
    end-to-end number (not the single-step diagnostic).
    """
    candidates = [
        ("DDM.generation_metrics.xy_mse_rollout", ("DDM", "generation_metrics", "xy_mse_rollout")),
        ("DDM.generation_metrics.xy_mse",         ("DDM", "generation_metrics", "xy_mse")),
        ("DDM.generation_metrics.rollout_xy_mse", ("DDM", "generation_metrics", "rollout_xy_mse")),
        ("one_step.test_local_step.xy_mse",        ("one_step", "test_local_step", "xy_mse")),
        ("one_step.direct_jump.xy_mse",            ("one_step", "direct_jump", "xy_mse")),
    ]
    for label, path in candidates:
        value = _as_float(_get_nested(summary, path))
        if value is not None:
            return value, label
    return None, None


def extract_aoa_mae(summary: dict[str, Any]) -> tuple[float | None, str | None]:
    """Secondary metric: angle-of-attack MAE (constraint-satisfaction proxy,
    analogous to Volume Fraction Error in Gabe's paper Fig. 6)."""
    candidates = [
        ("DDM.generation_metrics.aoa_mae", ("DDM", "generation_metrics", "aoa_mae")),
        ("DDM.aoa.aoa_mae",                ("DDM", "aoa", "aoa_mae")),
    ]
    for label, path in candidates:
        value = _as_float(_get_nested(summary, path))
        if value is not None:
            return value, label
    return None, None


# ── Data collection ─────────────────────────────────────────────────────────────

def _regime_sort_key(path: Path) -> tuple[int, int]:
    stem = path.stem.replace("metric_summary_", "")
    if stem == "full":
        return (1, 10 ** 9)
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
                xy_mse, xy_path = extract_xy_mse(model_summary)
                aoa_mae, aoa_path = extract_aoa_mae(model_summary)
                rows.append(
                    {
                        "regime": regime,
                        "n_train_case_nums": n_train,
                        "seed": seed,
                        "model": model_key,
                        "model_label": MODEL_LABELS.get(model_key, model_key),
                        "xy_mse": "" if xy_mse is None else xy_mse,
                        "xy_mse_path": "" if xy_path is None else xy_path,
                        "aoa_mae": "" if aoa_mae is None else aoa_mae,
                        "aoa_mae_path": "" if aoa_path is None else aoa_path,
                        "summary_path": str(summary_path),
                    }
                )
    return rows


def aggregate_rows(seed_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    import numpy as np

    metrics = ["xy_mse", "aoa_mae"]
    grouped: dict[tuple[str, int, str], dict[str, list[float]]] = {}
    labels: dict[tuple[str, int, str], str] = {}

    for row in seed_rows:
        key = (str(row["regime"]), int(row["n_train_case_nums"]), str(row["model"]))
        if key not in grouped:
            grouped[key] = {m: [] for m in metrics}
        for m in metrics:
            if row[m] != "":
                grouped[key][m].append(float(row[m]))
        labels[key] = str(row["model_label"])

    aggregate: list[dict[str, Any]] = []
    for (regime, n_train, model), metric_lists in sorted(
        grouped.items(), key=lambda item: (item[0][1], item[0][2])
    ):
        entry: dict[str, Any] = {
            "regime": regime,
            "n_train_case_nums": n_train,
            "model": model,
            "model_label": labels[(regime, n_train, model)],
        }
        for m in metrics:
            vals = metric_lists[m]
            arr = np.asarray(vals, dtype=np.float64) if vals else np.array([], dtype=np.float64)
            entry[f"{m}_n_seeds"] = int(len(arr))
            entry[f"{m}_mean"] = float(np.mean(arr)) if len(arr) else float("nan")
            entry[f"{m}_std"] = float(np.std(arr, ddof=1)) if len(arr) > 1 else 0.0
            entry[f"{m}_min"] = float(np.min(arr)) if len(arr) else float("nan")
            entry[f"{m}_max"] = float(np.max(arr)) if len(arr) else float("nan")
        aggregate.append(entry)
    return aggregate


# ── CSV output ──────────────────────────────────────────────────────────────────

def write_csv(rows: list[dict[str, Any]], path: Path, fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


# ── Plotting ────────────────────────────────────────────────────────────────────

def _apply_paper_style() -> None:
    """Replicate the visual style of Gabe's paper figures (Figs. 5 & 6)."""
    import matplotlib.pyplot as plt

    plt.rcParams.update(
        {
            "figure.facecolor": "white",
            "axes.facecolor": "#e8e8e8",
            "axes.grid": True,
            "grid.color": "white",
            "grid.linewidth": 1.2,
            "grid.alpha": 1.0,
            "axes.axisbelow": True,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.spines.left": True,
            "axes.spines.bottom": True,
            "font.size": 11,
            "axes.labelsize": 12,
            "axes.titlesize": 12,
            "legend.fontsize": 10,
            "xtick.labelsize": 10,
            "ytick.labelsize": 10,
        }
    )


def plot_metric_curve(
    aggregate: list[dict[str, Any]],
    path: Path,
    metric_key: str,
    ylabel: str,
    title: str,
    log_scale: bool = True,
) -> None:
    """Plot one data-efficiency curve per model in Gabe's paper style."""
    import numpy as np
    import matplotlib.pyplot as plt

    if not aggregate:
        raise RuntimeError("No aggregate rows to plot. Run pipeline.py first.")

    _apply_paper_style()

    models_present = sorted({str(r["model"]) for r in aggregate if not math.isnan(r.get(f"{metric_key}_mean", float("nan")))})
    if not models_present:
        print(f"[plot] No finite values found for metric '{metric_key}', skipping plot.")
        return

    path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(8.0, 5.2))

    for model in models_present:
        model_rows = [r for r in aggregate if r["model"] == model]
        model_rows.sort(key=lambda r: int(r["n_train_case_nums"]))

        x    = np.asarray([int(r["n_train_case_nums"]) for r in model_rows], dtype=np.float64)
        y    = np.asarray([float(r[f"{metric_key}_mean"]) for r in model_rows], dtype=np.float64)
        yerr = np.asarray([float(r[f"{metric_key}_std"])  for r in model_rows], dtype=np.float64)

        style = MODEL_STYLES.get(model, {})
        ax.errorbar(
            x,
            y,
            yerr=yerr,
            marker=style.get("marker", "o"),
            color=style.get("color", None),
            linewidth=2.0,
            markersize=7,
            capsize=4,
            capthick=1.5,
            elinewidth=1.2,
            label=MODEL_LABELS.get(model, model),
        )

    xticks = sorted({int(r["n_train_case_nums"]) for r in aggregate})
    ax.set_xticks(xticks)
    ax.set_xticklabels([str(t) for t in xticks], rotation=0)

    if log_scale:
        ax.set_yscale("log")
        ax.yaxis.set_minor_locator(plt.LogLocator(base=10.0, subs="auto", numticks=10))
        ax.yaxis.set_minor_formatter(plt.NullFormatter())
        ax.grid(True, which="minor", color="white", linewidth=0.6, alpha=0.7)

    ax.set_xlabel("Dataset Size (training optimization runs)", labelpad=6)
    ax.set_ylabel(ylabel, labelpad=6)
    ax.set_title(title)
    ax.legend(loc="upper right", framealpha=0.9)

    fig.tight_layout()
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_all(aggregate: list[dict[str, Any]], output_dir: Path) -> list[Path]:
    """Generate all plots (primary + secondary metric) and return paths."""
    paths: list[Path] = []

    # Fig. 5 analog: XY MSE vs Dataset Size (log scale)
    p1 = output_dir / "data_efficiency_xy_mse.png"
    plot_metric_curve(
        aggregate,
        p1,
        metric_key="xy_mse",
        ylabel="Generated Airfoil XY MSE",
        title="Airfoil XY MSE vs. Dataset Size",
        log_scale=True,
    )
    paths.append(p1)
    print(f"wrote {p1}")

    # Fig. 6 analog: AoA MAE vs Dataset Size (linear scale)
    if any(not math.isnan(r.get("aoa_mae_mean", float("nan"))) for r in aggregate):
        p2 = output_dir / "data_efficiency_aoa_mae.png"
        plot_metric_curve(
            aggregate,
            p2,
            metric_key="aoa_mae",
            ylabel="Angle-of-Attack MAE (°)",
            title="AoA MAE vs. Dataset Size",
            log_scale=False,
        )
        paths.append(p2)
        print(f"wrote {p2}")

    return paths


# ── CLI entry point ─────────────────────────────────────────────────────────────

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Plot Model A/B data-efficiency curves from metric_summary_*.json."
    )
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    args = parser.parse_args()

    seed_rows = collect_seed_rows(args.output_dir)
    if not seed_rows:
        raise RuntimeError(
            f"No metric_summary_*.json files found in {args.output_dir}. "
            "Run pipeline.py first."
        )
    aggregate = aggregate_rows(seed_rows)

    # Write CSVs
    seed_csv = args.output_dir / "data_efficiency_seed_metrics.csv"
    agg_csv  = args.output_dir / "data_efficiency_aggregate.csv"

    seed_fieldnames = [
        "regime", "n_train_case_nums", "seed", "model", "model_label",
        "xy_mse", "xy_mse_path", "aoa_mae", "aoa_mae_path", "summary_path",
    ]
    agg_fieldnames = [
        "regime", "n_train_case_nums", "model", "model_label",
        "xy_mse_n_seeds", "xy_mse_mean", "xy_mse_std", "xy_mse_min", "xy_mse_max",
        "aoa_mae_n_seeds", "aoa_mae_mean", "aoa_mae_std", "aoa_mae_min", "aoa_mae_max",
    ]
    write_csv(seed_rows, seed_csv, seed_fieldnames)
    write_csv(aggregate, agg_csv,  agg_fieldnames)
    print(f"wrote {seed_csv}")
    print(f"wrote {agg_csv}")

    # Generate plots
    plot_all(aggregate, args.output_dir)


if __name__ == "__main__":
    main()
