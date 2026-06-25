from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
from typing import Any


DEFAULT_NS = (50, 100, 200, 300, 500, 700, 748)
DEFAULT_SEEDS = (42, 43, 44)
GRADIENT_VARIANT = "x0_progress_logmag_bwd2grad_wavy_dir150_early075"


def seed_suffix(seed: int) -> str:
    return "" if int(seed) == 42 else f"_s{int(seed)}"


def read_json(path: Path) -> dict[str, Any] | None:
    if not path.exists():
        return None
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def read_summary(run_dir: Path) -> tuple[dict[str, Any] | None, Path | None]:
    for path in (
        run_dir / "metrics" / "metrics_summary.json",
        run_dir / "metrics_summary.json",
        run_dir / "metrics" / "metrics_summary_readable.json",
        run_dir / "metrics_summary_readable.json",
    ):
        payload = read_json(path)
        if payload is not None:
            return payload, path
    return None, None


def get_float(payload: dict[str, Any], path: tuple[str, ...]) -> float | None:
    current: Any = payload
    for key in path:
        if not isinstance(current, dict) or key not in current:
            return None
        current = current[key]
    try:
        value = float(current)
    except (TypeError, ValueError):
        return None
    return value if math.isfinite(value) else None


def add_value(rows: list[dict[str, Any]], values: dict[str, dict[int, list[float]]],
              model: str, n: int, seed: int, value: float | None, source: Path | None) -> None:
    if value is None:
        return
    values.setdefault(model, {}).setdefault(int(n), []).append(float(value))
    rows.append({
        "model": model,
        "n_train_cases": int(n),
        "seed": int(seed),
        "aoa_mae": float(value),
        "source": "" if source is None else str(source),
    })


def collect(outputs_root: Path, ns: list[int], seeds: list[int]) -> tuple[list[dict[str, Any]], dict[str, dict[int, list[float]]]]:
    rows: list[dict[str, Any]] = []
    values: dict[str, dict[int, list[float]]] = {}

    for n in ns:
        for seed in seeds:
            suffix = seed_suffix(seed)

            gradient_dir = outputs_root / f"gradient_ddpm_cp128_{GRADIENT_VARIANT}_n{n}{suffix}"
            gradient, gradient_source = read_summary(gradient_dir)
            if gradient is not None:
                add_value(
                    rows,
                    values,
                    "Gradient Diffusion (delta-AoA)",
                    n,
                    seed,
                    get_float(gradient, ("DDM", "generation_metrics", "aoa_mae")),
                    gradient_source,
                )
                add_value(
                    rows,
                    values,
                    "Gradient Diffusion (direct alpha_next)",
                    n,
                    seed,
                    get_float(gradient, ("AoA_Path", "metrics", "final_aoa_mae")),
                    gradient_source,
                )

            model_a_dir = outputs_root / f"model_a_newAE_kopie_new_n{n}{suffix}"
            model_a, model_a_source = read_summary(model_a_dir)
            if model_a is not None:
                add_value(
                    rows,
                    values,
                    "Model A (direct final AoA)",
                    n,
                    seed,
                    get_float(model_a, ("DDM", "generation_metrics", "aoa_mae")),
                    model_a_source,
                )

    return rows, values


def write_seed_csv(rows: list[dict[str, Any]], out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["model", "n_train_cases", "seed", "aoa_mae", "source"])
        writer.writeheader()
        writer.writerows(rows)


def aggregate(values: dict[str, dict[int, list[float]]]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for model, by_n in values.items():
        for n, raw in sorted(by_n.items()):
            vals = [float(v) for v in raw if math.isfinite(float(v))]
            if not vals:
                continue
            mean = sum(vals) / len(vals)
            if len(vals) > 1:
                var = sum((v - mean) ** 2 for v in vals) / (len(vals) - 1)
                std = math.sqrt(var)
            else:
                std = 0.0
            rows.append({
                "model": model,
                "n_train_cases": int(n),
                "n_seeds": int(len(vals)),
                "aoa_mae_mean": float(mean),
                "aoa_mae_std": float(std),
                "aoa_mae_min": float(min(vals)),
                "aoa_mae_max": float(max(vals)),
            })
    return rows


def write_aggregate_csv(rows: list[dict[str, Any]], out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "model", "n_train_cases", "n_seeds",
                "aoa_mae_mean", "aoa_mae_std", "aoa_mae_min", "aoa_mae_max",
            ],
        )
        writer.writeheader()
        writer.writerows(rows)


def plot(aggregate_rows: list[dict[str, Any]], out_path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    styles = {
        "Gradient Diffusion (delta-AoA)": {"color": "#9467bd", "marker": "s"},
        "Model A (direct final AoA)": {"color": "#ff7f0e", "marker": "o"},
        "Gradient Diffusion (direct alpha_next)": {"color": "#2ca02c", "marker": "^"},
    }

    fig, ax = plt.subplots(figsize=(8.2, 5.0))
    ax.set_facecolor("#e8e8e8")
    ax.grid(True, color="white", linewidth=1.2)
    ax.set_axisbelow(True)

    for model, style in styles.items():
        rows = sorted(
            [r for r in aggregate_rows if r["model"] == model],
            key=lambda r: int(r["n_train_cases"]),
        )
        if not rows:
            print(f"[plot-aoa-3] no rows for {model}")
            continue
        x = np.asarray([r["n_train_cases"] for r in rows], dtype=np.float64)
        y = np.asarray([r["aoa_mae_mean"] for r in rows], dtype=np.float64)
        yerr = np.asarray([r["aoa_mae_std"] for r in rows], dtype=np.float64)
        ax.plot(
            x,
            y,
            color=style["color"],
            marker=style["marker"],
            linewidth=2.2,
            markersize=7,
            label=model,
        )
        ax.fill_between(x, np.maximum(0.0, y - yerr), y + yerr, color=style["color"], alpha=0.18)

    xticks = sorted({int(r["n_train_cases"]) for r in aggregate_rows})
    ax.set_xticks(xticks)
    ax.set_xticklabels([str(x) for x in xticks])
    ax.set_title("AoA MAE vs. Dataset Size")
    ax.set_xlabel("Dataset Size (training optimization runs)")
    ax.set_ylabel("Angle-of-Attack MAE (deg)")
    ax.legend(loc="upper right", framealpha=0.9)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"[plot-aoa-3] wrote {out_path}")


def parse_ints(text: str) -> list[int]:
    return [int(part.strip()) for part in text.split(",") if part.strip()]


def main() -> None:
    parser = argparse.ArgumentParser(description="Plot AoA data-efficiency with delta-AoA, Model A, and direct alpha_next curves.")
    parser.add_argument("--outputs_root", type=Path, default=Path(__file__).resolve().parent / "outputs")
    parser.add_argument("--ns", default=",".join(str(x) for x in DEFAULT_NS))
    parser.add_argument("--seeds", default=",".join(str(x) for x in DEFAULT_SEEDS))
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()

    ns = parse_ints(args.ns)
    seeds = parse_ints(args.seeds)
    out_png = args.out if args.out is not None else args.outputs_root / "data_efficiency_aoa_mae_3curves.png"

    seed_rows, values = collect(args.outputs_root, ns, seeds)
    aggregate_rows = aggregate(values)
    write_seed_csv(seed_rows, args.outputs_root / "data_efficiency_aoa_3curves_seed_metrics.csv")
    write_aggregate_csv(aggregate_rows, args.outputs_root / "data_efficiency_aoa_3curves_aggregate.csv")
    plot(aggregate_rows, out_png)


if __name__ == "__main__":
    main()
