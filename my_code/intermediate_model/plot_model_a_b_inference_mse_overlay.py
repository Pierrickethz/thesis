"""Overlay Model A and Model B test inference MSE progress curves.

The two diagnostics use different target spaces:
  - Model A: raw latent final-target MSE
  - Model B Step5: raw latent-delta MSE

Therefore this script writes two comparison plots:
  1. native scale with two y-axes
  2. normalized scale, where each mean curve is divided by its first value

Cluster example:
    cd /cluster/home/pdeboer/thesis/my_code/intermediate_model
    python -u plot_model_a_b_inference_mse_overlay.py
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


def _first_existing(candidates: list[Path]) -> Path:
    for p in candidates:
        if p.exists():
            return p
    return candidates[0]


def default_model_a_csv() -> Path:
    candidates = [
        THIS_DIR
        / "model_a_newAE_kopie_new"
        / "outputs"
        / "reverse_chain_test_eval"
        / "checkpoint_ddm"
        / "test_reverse_chain_latent_mse_progress.csv",
        THIS_DIR
        / "model_a_newAE_kopie_new"
        / "outputs"
        / "reverse_chain_test_eval"
        / "test_reverse_chain_latent_mse_progress.csv",
    ]
    candidates.extend(sorted((THIS_DIR / "model_a_newAE_kopie_new" / "outputs").glob("**/test_reverse_chain_latent_mse_progress.csv")))
    return _first_existing(candidates)


def default_model_b_csv() -> Path:
    candidates = [
        THIS_DIR
        / "gradient_diffusion_model_step5"
        / "outputs"
        / "teacher_vs_free_reverse_quick"
        / "mse_progress"
        / "test_reverse_chain_delta_mse_progress.csv",
        THIS_DIR
        / "gradient_diffusion_model_step5"
        / "outputs"
        / "teacher_vs_free_reverse_quick"
        / "mse_progress"
        / "test_reverse_chain_raw_delta_mse_progress.csv",
    ]
    candidates.extend(
        sorted((THIS_DIR / "gradient_diffusion_model_step5" / "outputs").glob("**/test_reverse_chain_delta_mse_progress.csv"))
    )
    candidates.extend(
        sorted((THIS_DIR / "gradient_diffusion_model_step5" / "outputs").glob("**/test_*reverse_chain*_delta_mse_progress.csv"))
    )
    return _first_existing(candidates)


def read_progress_csv(path: Path, metric: str) -> dict[str, np.ndarray]:
    if not path.exists():
        raise FileNotFoundError(f"Missing CSV: {path}")
    rows = []
    with path.open(newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if not metric or row.get("metric") == metric:
                rows.append(row)
    if not rows:
        raise RuntimeError(f"No rows with metric={metric!r} in {path}")
    rows.sort(key=lambda r: float(r["inference_progress"]))
    out = {
        "progress": np.asarray([float(r["inference_progress"]) for r in rows], dtype=np.float64),
        "mean": np.asarray([float(r["mean"]) for r in rows], dtype=np.float64),
        "std": np.asarray([float(r["std"]) for r in rows], dtype=np.float64),
        "p10": np.asarray([float(r["p10"]) for r in rows], dtype=np.float64),
        "p50": np.asarray([float(r.get("p50", r.get("median", "nan"))) for r in rows], dtype=np.float64),
        "p90": np.asarray([float(r["p90"]) for r in rows], dtype=np.float64),
        "n": np.asarray([int(float(r["n"])) for r in rows], dtype=np.int64),
    }
    return out


def _plot_one_native(ax, data: dict[str, np.ndarray], color: str, label: str, alpha: float) -> None:
    x = data["progress"]
    mean = data["mean"]
    std = data["std"]
    p50 = data["p50"]
    ax.fill_between(x, np.maximum(mean - std, 0.0), mean + std, color=color, alpha=alpha, label=f"{label} mean +/- std")
    ax.plot(x, mean, color=color, linewidth=2.2, label=f"{label} mean")
    ax.plot(x, p50, color=color, linewidth=1.2, linestyle="--", alpha=0.82, label=f"{label} median")


def plot_native(model_a: dict[str, np.ndarray], model_b: dict[str, np.ndarray], out_png: Path, log_y: bool = False) -> None:
    fig, ax_b = plt.subplots(figsize=(10.2, 5.2))
    ax_a = ax_b.twinx()
    _plot_one_native(ax_b, model_b, "#6f3fb3", "Model B Step5", 0.18)
    _plot_one_native(ax_a, model_a, "#ff7f0e", "Model A", 0.16)
    if log_y:
        ax_b.set_yscale("log")
        ax_a.set_yscale("log")
    else:
        ax_b.axhline(0.0, color="black", linestyle="--", linewidth=1.0, alpha=0.7)
    ax_b.set_xlabel("DDPM inference progress (0 = pure noise, 1 = final estimate)")
    ax_b.set_ylabel("Model B raw latent-delta MSE", color="#6f3fb3")
    ax_a.set_ylabel("Model A raw final-latent MSE", color="#ff7f0e")
    ax_b.tick_params(axis="y", labelcolor="#6f3fb3")
    ax_a.tick_params(axis="y", labelcolor="#ff7f0e")
    ax_b.grid(alpha=0.23)
    ax_b.set_title("Test inference MSE progress: Model B with Model A overlay")
    handles_b, labels_b = ax_b.get_legend_handles_labels()
    handles_a, labels_a = ax_a.get_legend_handles_labels()
    ax_b.legend(handles_b + handles_a, labels_b + labels_a, loc="best", fontsize=9)
    fig.tight_layout()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=180)
    plt.close(fig)


def _normalized(data: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    scale = max(float(data["mean"][0]), 1e-12)
    return {
        "progress": data["progress"],
        "mean": data["mean"] / scale,
        "std": data["std"] / scale,
        "p10": data["p10"] / scale,
        "p50": data["p50"] / scale,
        "p90": data["p90"] / scale,
        "n": data["n"],
    }


def plot_normalized(model_a: dict[str, np.ndarray], model_b: dict[str, np.ndarray], out_png: Path) -> None:
    a = _normalized(model_a)
    b = _normalized(model_b)
    fig, ax = plt.subplots(figsize=(11.5, 5.8))
    _plot_one_native(ax, b, "#6f3fb3", "Model B Step5", 0.16)
    _plot_one_native(ax, a, "#ff7f0e", "Model A", 0.16)
    ax.axhline(1.0, color="0.35", linestyle=":", linewidth=1.0, alpha=0.8, label="start mean = 1")
    ax.axhline(0.0, color="black", linestyle="--", linewidth=1.0, alpha=0.7)
    ax.set_xlabel("DDPM inference progress (0 = pure noise, 1 = final x0 estimate)")
    ax.set_ylabel("MSE normalized by each model's start mean")
    ax.set_title("Test inference MSE progress normalized to initial error")
    ax.grid(alpha=0.23)
    ax.legend(loc="best", fontsize=9)
    fig.tight_layout()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=180)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-a-csv", type=Path, default=default_model_a_csv())
    parser.add_argument("--model-b-csv", type=Path, default=default_model_b_csv())
    parser.add_argument("--model-a-metric", default="raw_latent_mse")
    parser.add_argument("--model-b-metric", default="raw_delta_mse")
    parser.add_argument("--out", type=Path, default=THIS_DIR / "outputs" / "model_a_b_inference_mse_overlay")
    parser.add_argument("--log-y", action="store_true")
    args = parser.parse_args()

    print(f"[model_a_csv] {args.model_a_csv}")
    print(f"[model_b_csv] {args.model_b_csv}")
    model_a = read_progress_csv(args.model_a_csv, args.model_a_metric)
    model_b = read_progress_csv(args.model_b_csv, args.model_b_metric)
    args.out.mkdir(parents=True, exist_ok=True)
    plot_native(model_a, model_b, args.out / "test_model_b_with_model_a_overlay_native_axes.png", log_y=args.log_y)
    plot_normalized(model_a, model_b, args.out / "test_model_a_b_inference_mse_overlay_normalized.png")
    print(f"[done] wrote {args.out}")


if __name__ == "__main__":
    main()
