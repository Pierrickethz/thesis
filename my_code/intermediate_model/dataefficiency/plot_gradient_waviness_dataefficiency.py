from __future__ import annotations

import argparse
import csv
import json
import math
import re
import sys
from pathlib import Path
from typing import Any

import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
INTERMEDIATE_DIR = SCRIPT_DIR.parent
STEP5_DIR = INTERMEDIATE_DIR / "gradient_diffusion_model_step5"
if str(STEP5_DIR) not in sys.path:
    sys.path.insert(0, str(STEP5_DIR))

from gradient_diffusion_model.dataset import waviness_scores
from gradient_diffusion_model.diag_analyse import load_from_checkpoint


PREFERRED_ARM = "x0_progress_logmag_bwd2grad_wavy_dir150_early075"
DEFAULT_PATTERN = f"gradient_ddpm_cp128_{PREFERRED_ARM}*_n*"
BIN_NAMES = ("smooth third", "middle third", "wavy third")
TRAIN_FILTERS = ("all", "smooth", "middle", "wavy")


def infer_n_seed(run_name: str) -> tuple[int | None, int]:
    m = re.search(r"_n(?P<n>\d+)(?:_s(?P<seed>\d+))?$", run_name)
    if not m:
        return None, 42
    return int(m.group("n")), int(m.group("seed") or 42)


def infer_train_filter(run_name: str) -> str:
    m = re.search(r"_trainwav(?P<mode>smooth|middle|wavy)_", run_name)
    return m.group("mode") if m else "all"


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def write_csv(path: Path, rows: list[dict[str, Any]], fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def save_json(obj: Any, path: Path) -> None:
    def default(value: Any) -> Any:
        if isinstance(value, np.ndarray):
            return value.tolist()
        if isinstance(value, (np.integer,)):
            return int(value)
        if isinstance(value, (np.floating,)):
            return float(value)
        if isinstance(value, Path):
            return str(value)
        return str(value)

    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, default=default)


def finite_float(value: Any) -> float | None:
    try:
        out = float(value)
    except (TypeError, ValueError):
        return None
    return out if math.isfinite(out) else None


def tercile_labels(values: np.ndarray) -> np.ndarray:
    order = np.argsort(values)
    labels = np.empty(len(values), dtype=object)
    for label, idx in zip(BIN_NAMES, np.array_split(order, 3)):
        labels[idx] = label
    return labels


def summarize(values: list[float]) -> dict[str, float | int]:
    arr = np.asarray(values, dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    if arr.size == 0:
        return {"n": 0, "mean": float("nan"), "median": float("nan"), "std": float("nan")}
    return {
        "n": int(arr.size),
        "mean": float(np.mean(arr)),
        "median": float(np.median(arr)),
        "std": float(np.std(arr, ddof=1)) if arr.size > 1 else 0.0,
    }


def analyze_run(run_dir: Path, device: str) -> list[dict[str, Any]]:
    n_cases, seed = infer_n_seed(run_dir.name)
    train_filter = infer_train_filter(run_dir.name)
    checkpoint = run_dir / "best.pt"
    stats_csv = run_dir / "csv" / "gradient_ddpm_airfoil_statistics_per_sample.csv"
    if not checkpoint.exists() or not stats_csv.exists():
        print(f"[waviness-dataeff] skip missing checkpoint/csv: {run_dir.name}")
        return []

    _cfg, _ae, _net, _ddpm, _stats, _test_ds, test_pairs = load_from_checkpoint(str(checkpoint), device)
    rows = read_csv(stats_csv)
    n = min(len(rows), len(test_pairs["next_airfoils_np"]))
    if n == 0:
        return []

    target_waviness = waviness_scores(test_pairs["next_airfoils_np"][:n])
    labels = tercile_labels(target_waviness)
    grouped = {name: [] for name in BIN_NAMES}
    wav_grouped = {name: [] for name in BIN_NAMES}

    for i, row in enumerate(rows[:n]):
        xy_mse = finite_float(row.get("xy_mse"))
        if xy_mse is None:
            continue
        label = str(labels[i])
        grouped[label].append(xy_mse)
        wav_grouped[label].append(float(target_waviness[i]))

    out = []
    for label in BIN_NAMES:
        err = summarize(grouped[label])
        wav = summarize(wav_grouped[label])
        out.append({
            "run_name": run_dir.name,
            "n_train_cases": n_cases,
            "seed": seed,
            "train_waviness_filter": train_filter,
            "waviness_bin": label,
            "sample_count": err["n"],
            "xy_mse_mean": err["mean"],
            "xy_mse_median": err["median"],
            "xy_mse_std": err["std"],
            "target_waviness_mean": wav["mean"],
            "target_waviness_median": wav["median"],
            "run_dir": str(run_dir),
        })
    return out


def aggregate(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    grouped: dict[tuple[str, int, str], list[dict[str, Any]]] = {}
    for row in rows:
        if row.get("n_train_cases") is None:
            continue
        grouped.setdefault((
            str(row.get("train_waviness_filter", "all")),
            int(row["n_train_cases"]),
            str(row["waviness_bin"]),
        ), []).append(row)

    out = []
    for (train_filter, n_cases, bin_name), items in sorted(grouped.items()):
        seed_means = [finite_float(r.get("xy_mse_mean")) for r in items]
        seed_means = [v for v in seed_means if v is not None]
        seed_medians = [finite_float(r.get("xy_mse_median")) for r in items]
        seed_medians = [v for v in seed_medians if v is not None]
        mean_summary = summarize(seed_means)
        median_summary = summarize(seed_medians)
        out.append({
            "train_waviness_filter": train_filter,
            "n_train_cases": n_cases,
            "waviness_bin": bin_name,
            "n_seeds": mean_summary["n"],
            "xy_mse_mean_over_seeds": mean_summary["mean"],
            "xy_mse_std_over_seeds": mean_summary["std"],
            "xy_mse_median_over_seeds": median_summary["mean"],
            "sample_count_total": int(sum(int(r.get("sample_count", 0)) for r in items)),
        })
    return out


def overall_summary(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    out = []
    filters = sorted({str(r.get("train_waviness_filter", "all")) for r in rows}, key=lambda x: TRAIN_FILTERS.index(x) if x in TRAIN_FILTERS else 99)
    for train_filter in filters:
        for bin_name in BIN_NAMES:
            items = [
                r for r in rows
                if r.get("waviness_bin") == bin_name
                and str(r.get("train_waviness_filter", "all")) == train_filter
            ]
            seed_run_means = [finite_float(r.get("xy_mse_mean")) for r in items]
            seed_run_means = [v for v in seed_run_means if v is not None]
            all_sample_weighted = []
            for r in items:
                mean = finite_float(r.get("xy_mse_mean"))
                count = int(r.get("sample_count", 0) or 0)
                if mean is not None and count > 0:
                    all_sample_weighted.extend([mean] * count)
            run_summary = summarize(seed_run_means)
            sample_summary = summarize(all_sample_weighted)
            out.append({
                "train_waviness_filter": train_filter,
                "waviness_bin": bin_name,
                "n_run_bins": run_summary["n"],
                "average_mse_over_runs": run_summary["mean"],
                "std_mse_over_runs": run_summary["std"],
                "sample_weighted_average_mse": sample_summary["mean"],
                "sample_count_total": sample_summary["n"],
            })
    return out


def plot_aggregate(rows: list[dict[str, Any]], overall_rows: list[dict[str, Any]], out_png: Path, train_filter: str) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    colors = {
        "smooth third": "#9467bd",
        "middle third": "#ff7f0e",
        "wavy third": "#d62728",
    }
    fig, ax = plt.subplots(figsize=(8.0, 5.2))
    rows = [r for r in rows if str(r.get("train_waviness_filter", "all")) == train_filter]
    overall_by_bin = {
        r["waviness_bin"]: finite_float(r.get("sample_weighted_average_mse"))
        for r in overall_rows
        if str(r.get("train_waviness_filter", "all")) == train_filter
    }
    for bin_name in BIN_NAMES:
        items = sorted([r for r in rows if r["waviness_bin"] == bin_name], key=lambda r: int(r["n_train_cases"]))
        if not items:
            continue
        x = np.asarray([int(r["n_train_cases"]) for r in items], dtype=np.float64)
        y = np.asarray([float(r["xy_mse_mean_over_seeds"]) for r in items], dtype=np.float64)
        yerr = np.asarray([float(r["xy_mse_std_over_seeds"]) for r in items], dtype=np.float64)
        good = np.isfinite(x) & np.isfinite(y) & np.isfinite(yerr)
        x, y, yerr = x[good], y[good], yerr[good]
        if not len(x):
            continue
        ax.plot(x, y, marker="o", linewidth=2.0, markersize=6, color=colors[bin_name], label=bin_name)
        ax.fill_between(x, np.maximum(y - yerr, np.finfo(float).tiny), y + yerr,
                        color=colors[bin_name], alpha=0.16, linewidth=0)
        avg = overall_by_bin.get(bin_name)
        if avg is not None and math.isfinite(avg):
            ax.axhline(avg, color=colors[bin_name], linestyle="--", linewidth=1.3, alpha=0.8)
            ax.text(
                0.01,
                avg,
                f"{avg:.1e}",
                color=colors[bin_name],
                fontsize=9,
                va="center",
                ha="left",
                transform=ax.get_yaxis_transform(),
                bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.65, "pad": 1.5},
            )

    ax.set_yscale("log")
    ax.set_xlabel("Dataset Size (training optimization runs)")
    ax.set_ylabel("Average MSE")
    ax.set_title(f"Model B Average Single-Step MSE by Target Waviness ({train_filter} training)")
    ax.set_facecolor("#e8e8e8")
    ax.grid(True, which="both", color="white", linewidth=1.0)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    if ax.has_data():
        ax.legend(loc="best")
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out_png, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"[waviness-dataeff] wrote {out_png}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Aggregate Step5 single-step XY-MSE by smooth/mid/wavy target thirds over data-efficiency runs."
    )
    parser.add_argument("--outputs_root", type=Path, default=SCRIPT_DIR / "outputs")
    parser.add_argument("--pattern", default=DEFAULT_PATTERN)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--out_dir", type=Path, default=None)
    args = parser.parse_args()

    out_dir = args.out_dir or args.outputs_root
    run_dirs = sorted(p for p in args.outputs_root.glob(args.pattern) if p.is_dir())
    print(f"[waviness-dataeff] found {len(run_dirs)} runs under {args.outputs_root}")
    if not run_dirs:
        raise RuntimeError(
            f"No runs matched pattern {args.pattern!r} under {args.outputs_root}. "
            "Use --outputs_root .../outputs for the existing saved runs."
        )

    per_run: list[dict[str, Any]] = []
    for run_dir in run_dirs:
        print(f"[waviness-dataeff] {run_dir.name}")
        per_run.extend(analyze_run(run_dir, args.device))

    aggregate_rows = aggregate(per_run)
    overall_rows = overall_summary(per_run)
    result = {
        "description": "Gradient Diffusion Step5 single-step XY-MSE split into target-waviness thirds.",
        "outputs_root": str(args.outputs_root),
        "pattern": args.pattern,
        "n_runs_found": len(run_dirs),
        "waviness_bins": list(BIN_NAMES),
        "colors": {
            "smooth third": "violet #9467bd",
            "middle third": "orange #ff7f0e",
            "wavy third": "red #d62728",
        },
        "metric": "average xy_mse from csv/gradient_ddpm_airfoil_statistics_per_sample.csv",
        "x_axis": "n_train_cases / dataset size",
        "per_run": per_run,
        "aggregate": aggregate_rows,
        "overall_average_n50_to_n748": overall_rows,
    }
    write_csv(
        out_dir / "data_efficiency_gradient_waviness_per_run.csv",
        per_run,
        [
            "run_name", "n_train_cases", "seed", "train_waviness_filter", "waviness_bin", "sample_count",
            "xy_mse_mean", "xy_mse_median", "xy_mse_std",
            "target_waviness_mean", "target_waviness_median", "run_dir",
        ],
    )
    write_csv(
        out_dir / "data_efficiency_gradient_waviness_aggregate.csv",
        aggregate_rows,
        [
            "train_waviness_filter", "n_train_cases", "waviness_bin", "n_seeds",
            "xy_mse_mean_over_seeds", "xy_mse_std_over_seeds",
            "xy_mse_median_over_seeds", "sample_count_total",
        ],
    )
    write_csv(
        out_dir / "data_efficiency_gradient_waviness_overall.csv",
        overall_rows,
        [
            "train_waviness_filter", "waviness_bin", "n_run_bins", "average_mse_over_runs", "std_mse_over_runs",
            "sample_weighted_average_mse", "sample_count_total",
        ],
    )
    save_json(result, out_dir / "data_efficiency_gradient_waviness_summary.json")
    filters = sorted({str(r.get("train_waviness_filter", "all")) for r in per_run}, key=lambda x: TRAIN_FILTERS.index(x) if x in TRAIN_FILTERS else 99)
    for train_filter in filters:
        suffix = "" if train_filter == "all" else f"_{train_filter}_trained"
        plot_aggregate(
            aggregate_rows,
            overall_rows,
            out_dir / f"data_efficiency_gradient_waviness_single_step{suffix}.png",
            train_filter=train_filter,
        )
    print("\n[waviness-dataeff] overall average across n50..n748 and all seeds")
    for row in overall_rows:
        print(
            f"  train={row['train_waviness_filter']} eval={row['waviness_bin']}: "
            f"average_mse_over_runs={row['average_mse_over_runs']:.6e} "
            f"sample_weighted_average_mse={row['sample_weighted_average_mse']:.6e} "
            f"n_run_bins={row['n_run_bins']} samples={row['sample_count_total']}"
        )


if __name__ == "__main__":
    main()
