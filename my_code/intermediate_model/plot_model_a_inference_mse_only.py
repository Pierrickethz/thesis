"""Plot Model A test inference MSE progress only.

This is the Model-A-only version of plot_model_a_b_inference_mse_overlay.py.
It reads the Model-A reverse-chain progress CSV, normalizes mean/std/median by
the initial mean, and writes a single orange curve without any Model-B legend.
"""
from __future__ import annotations

import argparse
import csv
import os
import tempfile
from pathlib import Path

tmp_cache = Path(tempfile.gettempdir())
os.environ.setdefault("MPLCONFIGDIR", str(tmp_cache / "matplotlib-cache"))
os.environ.setdefault("XDG_CACHE_HOME", str(tmp_cache))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


THIS_DIR = Path(__file__).resolve().parent


def default_model_a_csv() -> Path:
    return (
        THIS_DIR
        / "model_a_newAE_kopie_new"
        / "outputs"
        / "reverse_chain_test_eval"
        / "checkpoint_ddm"
        / "test_reverse_chain_latent_mse_progress.csv"
    )


def default_out() -> Path:
    return (
        THIS_DIR
        / "dataefficiency"
        / "outputs"
        / "model_a_newAE_kopie_new_n748"
        / "plots"
        / "model_a_inference_mse_progress_only.png"
    )


def read_progress_csv(path: Path, metric: str) -> dict[str, np.ndarray]:
    if not path.exists():
        raise FileNotFoundError(f"Missing CSV: {path}")
    rows = []
    with path.open(newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if row.get("metric") == metric:
                rows.append(row)
    if not rows:
        raise RuntimeError(f"No rows with metric={metric!r} in {path}")
    rows.sort(key=lambda r: float(r["inference_progress"]))
    return {
        "progress": np.asarray([float(r["inference_progress"]) for r in rows], dtype=np.float64),
        "mean": np.asarray([float(r["mean"]) for r in rows], dtype=np.float64),
        "std": np.asarray([float(r["std"]) for r in rows], dtype=np.float64),
        "p50": np.asarray([float(r.get("p50", r.get("median", "nan"))) for r in rows], dtype=np.float64),
    }


def normalize(data: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    scale = max(float(data["mean"][0]), 1e-12)
    return {
        "progress": data["progress"],
        "mean": data["mean"] / scale,
        "std": data["std"] / scale,
        "p50": data["p50"] / scale,
    }


def plot_model_a_only(data: dict[str, np.ndarray], out: Path) -> None:
    d = normalize(data)
    x = d["progress"]
    mean = d["mean"]
    std = d["std"]
    p50 = d["p50"]

    fig, ax = plt.subplots(figsize=(11.5, 5.8))
    color = "#ff7f0e"
    ax.fill_between(
        x,
        np.maximum(mean - std, 0.0),
        mean + std,
        color=color,
        alpha=0.16,
        label="Model A mean +/- std",
    )
    ax.plot(x, mean, color=color, linewidth=2.2, label="Model A mean")
    ax.plot(x, p50, color=color, linewidth=1.2, linestyle="--", alpha=0.85, label="Model A median")
    ax.axhline(1.0, color="0.35", linestyle=":", linewidth=1.0, alpha=0.8, label="start mean = 1")
    ax.axhline(0.0, color="black", linestyle="--", linewidth=1.0, alpha=0.7)
    ax.set_xlabel("DDPM inference progress (0 = pure noise, 1 = final x0 estimate)")
    ax.set_ylabel("MSE normalized by Model A start mean")
    ax.set_title("Model A test inference MSE progress normalized to initial error")
    ax.grid(alpha=0.23)
    ax.legend(loc="best", fontsize=9)
    fig.tight_layout()
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=180)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-a-csv", type=Path, default=default_model_a_csv())
    parser.add_argument("--metric", default="raw_latent_mse")
    parser.add_argument("--out", type=Path, default=default_out())
    args = parser.parse_args()

    data = read_progress_csv(args.model_a_csv, args.metric)
    plot_model_a_only(data, args.out)
    print(f"[done] wrote {args.out}")


if __name__ == "__main__":
    main()
