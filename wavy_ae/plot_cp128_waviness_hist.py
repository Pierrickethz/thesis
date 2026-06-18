"""Plot CP128 wavy_ae reconstruction metrics by waviness group.

Reads outputs/wavy_ae_cp128/wavy_ae_metrics.json and plots only:
- smooth_third
- middle_third
- wavy_third
- waviest_10pct

The current legacy saved metrics store these values as a flat new_ae block;
those values are shape_mse. If a newer nested xy_mse/shape_mse format exists,
use --metric to choose it.

Run:
    python3 plot_cp128_waviness_hist.py
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
GROUPS = ["smooth_third", "middle_third", "wavy_third", "waviest_10pct"]
GROUP_LABELS = {
    "smooth_third": "smooth third",
    "middle_third": "middle third",
    "wavy_third": "wavy third",
    "waviest_10pct": "waviest 10%",
}


def candidate_metric_paths() -> list[Path]:
    return [
        HERE / "outputs" / "wavy_ae_cp128" / "wavy_ae_metrics.json",
        HERE.parents[2] / "wavy_ae" / "outputs" / "wavy_ae_cp128" / "wavy_ae_metrics.json",
    ]


def resolve_metrics_path(path_arg: Path | None) -> Path:
    if path_arg is not None:
        return path_arg
    for path in candidate_metric_paths():
        if path.exists():
            return path
    searched = "\n".join(str(p) for p in candidate_metric_paths())
    raise FileNotFoundError(f"Could not find CP128 metrics. Searched:\n{searched}")


def load_values(path: Path, metric: str) -> tuple[dict[str, float], str]:
    obj = json.loads(path.read_text())
    new_ae = obj.get("new_ae", {})

    # New format: {"new_ae": {"xy_mse": {...}, "shape_mse": {...}}}
    if isinstance(new_ae.get(metric), dict):
        return {group: float(new_ae[metric][group]) for group in GROUPS}, metric

    # Legacy format currently used by saved local CP128 metrics.
    if all(group in new_ae for group in GROUPS):
        return {group: float(new_ae[group]) for group in GROUPS}, "shape_mse_legacy_flat_new_ae"

    raise KeyError(f"Could not find {metric!r} or legacy waviness groups in {path}")


def write_csv(values: dict[str, float], metric_source: str, out_csv: Path) -> None:
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    with out_csv.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["cp", "group", "value", "metric_source"])
        writer.writeheader()
        for group in GROUPS:
            writer.writerow({"cp": 128, "group": group, "value": values[group], "metric_source": metric_source})


def plot(values: dict[str, float], metric_source: str, out_png: Path) -> None:
    labels = [GROUP_LABELS[group] for group in GROUPS]
    y = [values[group] for group in GROUPS]
    x = np.arange(len(GROUPS))
    colors = [plt.get_cmap("magma")(v) for v in np.linspace(0.22, 0.86, len(GROUPS))]

    fig, ax = plt.subplots(figsize=(8.0, 4.8))
    bars = ax.bar(x, y, color=colors, width=0.62)
    for bar, val in zip(bars, y):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height(),
            f"{val:.2e}",
            ha="center",
            va="bottom",
            fontsize=10,
        )

    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel(metric_source.replace("_", " "))
    ax.set_title("CP128 wavy AE reconstruction by waviness group")
    ax.grid(axis="y", alpha=0.25)
    ax.margins(y=0.18)
    fig.tight_layout()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=220)
    plt.close(fig)
    print(f"[plot] {out_png}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Plot CP128 wavy_ae waviness-group metrics.")
    parser.add_argument("--metrics", type=Path, default=None, help="Path to outputs/wavy_ae_cp128/wavy_ae_metrics.json")
    parser.add_argument("--metric", default="xy_mse", choices=["xy_mse", "shape_mse"])
    parser.add_argument("--out", type=Path, default=HERE / "outputs" / "cp128_waviness_magma_hist.png")
    parser.add_argument("--csv", type=Path, default=HERE / "outputs" / "cp128_waviness_values.csv")
    args = parser.parse_args()

    metrics_path = resolve_metrics_path(args.metrics)
    values, metric_source = load_values(metrics_path, args.metric)
    write_csv(values, metric_source, args.csv)
    plot(values, metric_source, args.out)
    print(f"[metrics] {metrics_path}")
    print(f"[csv]     {args.csv}")
    print(f"[source]  {metric_source}")
    if metric_source == "shape_mse_legacy_flat_new_ae":
        print("[note] Legacy flat new_ae values are shape_mse. They are not stratified xy_mse.")


if __name__ == "__main__":
    main()
