"""Plot CP-sweep AE reconstruction metrics with a magma color scale.

Default behavior:
- reads the trained wavy_ae runs for CP 32/64/96/128
- excludes the aggregate "all" group
- plots smooth/middle/wavy/waviest groups as bars
- prefers new-format metrics: new_ae.xy_mse
- falls back to legacy flat new_ae metrics, which are shape_mse in the current saved files

Run:
    cd /cluster/home/pdeboer/thesis/my_code/intermediate_model/wavy_ae
    python3 plot_cp_sweep_hist.py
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
RUNS = {
    32: HERE / "outputs" / "wavy_ae" / "wavy_ae_metrics.json",
    64: HERE / "outputs" / "wavy_ae_cp64_wide" / "wavy_ae_metrics.json",
    96: HERE / "outputs" / "wavy_ae_cp96" / "wavy_ae_metrics.json",
    128: HERE / "outputs" / "wavy_ae_cp128" / "wavy_ae_metrics.json",
}


def _load_metric_block(path: Path, metric: str) -> tuple[dict[str, float], str]:
    obj = json.loads(path.read_text())
    new_ae = obj.get("new_ae", {})

    # New format from updated wavy_ae.train: {"new_ae": {"xy_mse": {...}, "shape_mse": {...}}}
    if isinstance(new_ae.get(metric), dict):
        return new_ae[metric], metric

    # Helpful fallback if --metric auto and only shape_mse exists in nested format.
    if metric == "xy_mse" and isinstance(new_ae.get("shape_mse"), dict):
        return new_ae["shape_mse"], "shape_mse"

    # Legacy local files: {"new_ae": {"all": ..., "smooth_third": ...}}
    # These were shape_mse in the historic saved JSONs.
    if all(k in new_ae for k in GROUPS):
        return new_ae, "shape_mse_legacy_flat_new_ae"

    raise KeyError(f"Could not find metric {metric!r} in {path}")


def collect(metric: str) -> tuple[list[dict[str, object]], str]:
    rows: list[dict[str, object]] = []
    metric_sources = set()
    for cp, path in RUNS.items():
        if not path.exists():
            raise FileNotFoundError(path)
        block, source = _load_metric_block(path, metric)
        metric_sources.add(source)
        for group in GROUPS:
            rows.append({"cp": cp, "group": group, "value": float(block[group]), "source": source})
    label = ", ".join(sorted(metric_sources))
    return rows, label


def write_csv(rows: list[dict[str, object]], out_csv: Path) -> None:
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    with out_csv.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["cp", "group", "value", "source"])
        writer.writeheader()
        writer.writerows(rows)


def plot(rows: list[dict[str, object]], metric_label: str, out_png: Path) -> None:
    cps = [32, 64, 96, 128]
    x = np.arange(len(cps), dtype=float)
    width = 0.18
    cmap = plt.get_cmap("magma")
    colors = [cmap(v) for v in np.linspace(0.22, 0.86, len(GROUPS))]

    fig, ax = plt.subplots(figsize=(10.5, 5.8))
    for i, (group, color) in enumerate(zip(GROUPS, colors)):
        vals = []
        for cp in cps:
            match = [r for r in rows if int(r["cp"]) == cp and r["group"] == group]
            vals.append(float(match[0]["value"]))
        xpos = x + (i - (len(GROUPS) - 1) / 2.0) * width
        bars = ax.bar(xpos, vals, width=width, label=group.replace("_", " "), color=color)
        for bar, val in zip(bars, vals):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height(),
                f"{val:.2e}",
                ha="center",
                va="bottom",
                fontsize=8,
                rotation=90,
            )

    ax.set_xticks(x)
    ax.set_xticklabels([f"{cp} CP" for cp in cps])
    ax.set_ylabel(metric_label.replace("_", " "))
    ax.set_title("Wavy AE CP sweep by waviness group")
    ax.grid(axis="y", alpha=0.25)
    ax.legend(frameon=False, ncols=2)
    ax.margins(y=0.18)
    fig.tight_layout()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=220)
    plt.close(fig)
    print(f"[plot] {out_png}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Plot wavy_ae CP-sweep metrics with magma colors.")
    parser.add_argument("--metric", default="xy_mse", choices=["xy_mse", "shape_mse"])
    parser.add_argument("--out", type=Path, default=HERE / "outputs" / "cp_sweep_waviness_magma.png")
    parser.add_argument("--csv", type=Path, default=HERE / "outputs" / "cp_sweep_waviness_values.csv")
    args = parser.parse_args()

    rows, source_label = collect(args.metric)
    write_csv(rows, args.csv)
    plot(rows, source_label, args.out)
    print(f"[csv]  {args.csv}")
    print(f"[metric source] {source_label}")
    if source_label == "shape_mse_legacy_flat_new_ae":
        print("[note] Current saved JSONs are legacy flat new_ae blocks; those values are shape_mse, not xy_mse.")
        print("       Re-run/evaluate with the newer nested metrics to get stratified xy_mse for these same groups.")


if __name__ == "__main__":
    main()
