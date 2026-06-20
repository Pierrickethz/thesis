"""Compare baseline Step5 diagnostics against the tmax100 variant.

The script overlays the matching CSV outputs from:
  - gradient_diffusion_model_step5/outputs/...
  - gradient_diffusion_model_step5_tmax100/outputs/...

It is intended to answer whether truncating the active diffusion range from
t=999 to t=100 helped teacher-forced denoising, free reverse-chain inference,
or selected geometry checks.
"""
from __future__ import annotations

import argparse
import os
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

tmp_cache = Path(tempfile.gettempdir())
os.environ.setdefault("MPLCONFIGDIR", str(tmp_cache / "matplotlib-cache"))
os.environ.setdefault("XDG_CACHE_HOME", str(tmp_cache))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def _read_csv(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(path)
    return pd.read_csv(path)


def _plot_progress(
    baseline_csv: Path,
    tmax_csv: Path,
    out_png: Path,
    metric: str,
    title: str,
    xlabel: str,
) -> None:
    base = _read_csv(baseline_csv)
    tmax = _read_csv(tmax_csv)
    base = base[base["metric"] == metric].copy()
    tmax = tmax[tmax["metric"] == metric].copy()

    fig, ax = plt.subplots(figsize=(10.5, 5.4))
    for df, label, color in (
        (base, "baseline tmax=999", "#1f77b4"),
        (tmax, "truncated tmax=100", "#d62728"),
    ):
        x = df["inference_progress"].to_numpy(dtype=float)
        mean = df["mean"].to_numpy(dtype=float)
        p10 = df["p10"].to_numpy(dtype=float)
        p90 = df["p90"].to_numpy(dtype=float)
        ax.fill_between(x, p10, p90, color=color, alpha=0.12)
        ax.plot(x, mean, color=color, linewidth=2.0, label=f"{label} mean")

    ax.axhline(0.0, color="black", linestyle="--", linewidth=1.0, alpha=0.65)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(metric)
    ax.set_title(title)
    ax.grid(alpha=0.25)
    ax.legend(loc="best")
    fig.tight_layout()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=180)
    plt.close(fig)


def _plot_geometry(
    baseline_csv: Path,
    tmax_csv: Path,
    out_png: Path,
) -> None:
    base = _read_csv(baseline_csv)
    tmax = _read_csv(tmax_csv)

    fig, ax = plt.subplots(figsize=(8.8, 5.2))
    series = [
        ("mean_xy_mse_pred_original", "XY-MSE vs original", "#6f3fb3"),
        ("mean_xy_mse_pred_true_decoded", "XY-MSE vs AE true", "#2f2f2f"),
        ("mean_mse_raw", "raw latent-delta MSE", "#d62728"),
    ]
    for col, label, color in series:
        ax.plot(
            base["denoise_t"].to_numpy(dtype=float),
            base[col].to_numpy(dtype=float),
            marker="o",
            linestyle="-",
            color=color,
            alpha=0.55,
            label=f"baseline {label}",
        )
        ax.plot(
            tmax["denoise_t"].to_numpy(dtype=float),
            tmax[col].to_numpy(dtype=float),
            marker="s",
            linestyle="--",
            color=color,
            linewidth=2.0,
            label=f"tmax100 {label}",
        )

    ax.set_xlabel("DDPM noise level t")
    ax.set_ylabel("MSE")
    ax.set_title("Selected geometry one-step checks: baseline vs tmax100")
    ax.grid(alpha=0.25)
    ax.legend(loc="best", fontsize=8)
    fig.tight_layout()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=180)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--baseline-root",
        type=Path,
        default=Path("my_code/intermediate_model/gradient_diffusion_model_step5/outputs"),
    )
    parser.add_argument(
        "--tmax100-root",
        type=Path,
        default=Path("my_code/intermediate_model/gradient_diffusion_model_step5_tmax100/outputs"),
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("my_code/intermediate_model/gradient_diffusion_model_step5/outputs/tmax100_comparison"),
    )
    args = parser.parse_args()

    _plot_geometry(
        args.baseline_root / "one_shot_prediction_multi_t" / "single_step_geometry" / "single_step_geometry_mse_vs_noise_t.csv",
        args.tmax100_root / "one_shot_prediction_multi_t" / "single_step_geometry" / "single_step_geometry_mse_vs_noise_t.csv",
        args.out / "geometry_mse_vs_noise_t_baseline_vs_tmax100.png",
    )
    _plot_progress(
        args.baseline_root / "one_step_mse_by_noise_t" / "mse_progress" / "test_teacher_forced_delta_mse_progress.csv",
        args.tmax100_root / "one_step_mse_by_noise_t" / "mse_progress" / "test_teacher_forced_delta_mse_progress.csv",
        args.out / "teacher_forced_raw_delta_mse_baseline_vs_tmax100.png",
        "raw_delta_mse",
        "Teacher-forced denoising: baseline vs tmax100",
        "DDPM inference progress (0 = max active noise, 1 = clean delta)",
    )
    _plot_progress(
        args.baseline_root / "teacher_vs_free_reverse_quick" / "mse_progress" / "test_reverse_chain_delta_mse_progress.csv",
        args.tmax100_root / "teacher_vs_free_reverse_quick" / "mse_progress" / "test_reverse_chain_delta_mse_progress.csv",
        args.out / "reverse_chain_raw_delta_mse_baseline_vs_tmax100.png",
        "raw_delta_mse",
        "Free reverse-chain inference: baseline vs tmax100",
        "DDPM inference progress (0 = max active noise, 1 = final delta)",
    )
    print(f"[compare] wrote {args.out}")


if __name__ == "__main__":
    main()
