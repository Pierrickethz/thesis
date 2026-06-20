"""Sweep DDIM step compression for Step5 rollout evaluation.

This tests whether rollout quality improves when the reverse diffusion path
uses more intermediate DDIM steps, e.g. 999 -> ... -> 0 with 5, 20, 50 steps.

Example cluster run:

python my_code/intermediate_model/gradient_diffusion_model_step5/sweep_ddim_step_compression.py \
  --checkpoint /cluster/home/pdeboer/thesis/my_code/intermediate_model/dataefficiency/outputs_new/gradient_ddpm_cp128_x0_progress_logmag_bwd2grad_wavy_dir150_early075_n748/best.pt \
  --data-dir /cluster/home/pdeboer/thesis/external/OptimizingDiffusionSciTech2024-main/data/biased_data \
  --device cuda \
  --ddim-steps 1 2 3 4 5 10 20 50 100 \
  --delta-clip 0.075 \
  --out my_code/intermediate_model/gradient_diffusion_model_step5/outputs/ddim_step_compression_sweep_n748
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import tempfile
from pathlib import Path
from typing import Any

import numpy as np
import torch

tmp_cache = Path(tempfile.gettempdir())
os.environ.setdefault("MPLCONFIGDIR", str(tmp_cache / "matplotlib-cache"))
os.environ.setdefault("XDG_CACHE_HOME", str(tmp_cache))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

from gradient_diffusion_model.diag_analyse import load_from_checkpoint
from gradient_diffusion_model.rollout import rollout_eval
from gradient_diffusion_model.utils import pick_device


RUN_NAME = "gradient_ddpm_cp128_x0_progress_logmag_bwd2grad_wavy_dir150_early075_n748"


def default_checkpoint() -> Path:
    intermediate = THIS_DIR.parent
    outputs_new = intermediate / "dataefficiency" / "outputs_new" / RUN_NAME / "best.pt"
    if outputs_new.exists():
        return outputs_new
    return intermediate / "dataefficiency" / "outputs" / RUN_NAME / "best.pt"


def default_data_dir() -> Path:
    cluster = Path("/cluster/home/pdeboer/thesis/external/OptimizingDiffusionSciTech2024-main/data/biased_data")
    if cluster.exists():
        return cluster
    return Path("/Users/pierrickdeboer/Desktop/Bachelor Thesis/OptimizingDiffusionSciTech2024-main/data/biased_data")


def default_ae_checkpoint() -> Path:
    return THIS_DIR.parent / "wavy_ae" / "outputs" / "wavy_ae_cp128" / "wavy_ae_best.pt"


def save_json(obj: Any, path: Path) -> None:
    def default(value: Any) -> Any:
        if isinstance(value, Path):
            return str(value)
        if isinstance(value, np.ndarray):
            return value.tolist()
        if isinstance(value, np.integer):
            return int(value)
        if isinstance(value, np.floating):
            return float(value)
        return str(value)

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, default=default), encoding="utf-8")


def write_csv(rows: list[dict[str, Any]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "ddim_steps",
        "seed",
        "n_cases",
        "delta_clip",
        "rollout_final_xy_mse_mean",
        "rollout_final_xy_mse_median",
        "rollout_final_xy_rmse",
        "rollout_final_xy_mse_p90",
        "rollout_final_xy_mse_max",
    ]
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def plot_sweep(rows: list[dict[str, Any]], out_png: Path) -> None:
    grouped: dict[int, list[dict[str, Any]]] = {}
    for row in rows:
        grouped.setdefault(int(row["ddim_steps"]), []).append(row)

    steps = np.asarray(sorted(grouped), dtype=np.float64)
    mean = np.asarray(
        [np.mean([float(r["rollout_final_xy_mse_mean"]) for r in grouped[int(s)]]) for s in steps],
        dtype=np.float64,
    )
    median = np.asarray(
        [np.mean([float(r["rollout_final_xy_mse_median"]) for r in grouped[int(s)]]) for s in steps],
        dtype=np.float64,
    )
    p90 = np.asarray(
        [np.mean([float(r["rollout_final_xy_mse_p90"]) for r in grouped[int(s)]]) for s in steps],
        dtype=np.float64,
    )
    std = np.asarray(
        [np.std([float(r["rollout_final_xy_mse_mean"]) for r in grouped[int(s)]]) for s in steps],
        dtype=np.float64,
    )

    fig, ax = plt.subplots(figsize=(8.8, 5.2))
    ax.plot(steps, mean, marker="o", linewidth=2.0, color="#6f3fb3", label="mean final XY-MSE")
    ax.plot(steps, median, marker="s", linewidth=1.6, color="#2f2f2f", label="median final XY-MSE")
    ax.plot(steps, p90, marker="^", linewidth=1.4, color="#d62728", label="p90 final XY-MSE")
    if np.any(std > 0):
        ax.fill_between(steps, np.maximum(mean - std, 0.0), mean + std, color="#9467bd", alpha=0.16, label="seed std")
    ax.set_xscale("log")
    ax.set_xlabel("DDIM reverse steps per rollout step")
    ax.set_ylabel("rollout final XY-MSE")
    ax.set_title("Step5 rollout vs DDIM step compression")
    ax.grid(alpha=0.25, which="both")
    ax.legend(loc="best")
    fig.tight_layout()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=180)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, default=default_checkpoint())
    parser.add_argument("--data-dir", type=Path, default=default_data_dir())
    parser.add_argument("--ae-checkpoint", type=Path, default=default_ae_checkpoint())
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--ddim-steps", type=int, nargs="+", default=[1, 2, 3, 4, 5, 10, 20, 50, 100])
    parser.add_argument("--delta-clip", type=float, default=0.075)
    parser.add_argument("--seeds", type=int, nargs="+", default=[123])
    parser.add_argument("--out", type=Path, default=THIS_DIR / "outputs" / "ddim_step_compression_sweep")
    args = parser.parse_args()

    device = pick_device(args.device)
    print(f"[sweep] checkpoint={args.checkpoint}")
    print(f"[sweep] data_dir={args.data_dir}")
    print(f"[sweep] ae_checkpoint={args.ae_checkpoint}")
    print(f"[sweep] device={device}")
    print(f"[sweep] ddim_steps={args.ddim_steps}")
    print(f"[sweep] seeds={args.seeds}")
    print(f"[sweep] delta_clip={args.delta_clip}")

    cfg, ae, net, ddpm, stats, test_ds, test_pairs = load_from_checkpoint(
        args.checkpoint,
        device,
        str(args.data_dir),
        str(args.ae_checkpoint) if args.ae_checkpoint else None,
    )

    rows: list[dict[str, Any]] = []
    for steps in args.ddim_steps:
        for seed in args.seeds:
            torch.manual_seed(int(seed))
            if device.type == "cuda":
                torch.cuda.manual_seed_all(int(seed))
            print(f"[sweep] running ddim_steps={steps} seed={seed}", flush=True)
            ev = rollout_eval(
                ae,
                net,
                ddpm,
                test_ds,
                test_pairs,
                stats,
                cfg,
                device,
                ddim_steps=int(steps),
                delta_clip=float(args.delta_clip),
            )
            ev["ddim_steps"] = int(steps)
            ev["seed"] = int(seed)
            rows.append(ev)
            print(
                "[sweep] "
                f"steps={steps:>3} seed={seed} "
                f"mean={ev['rollout_final_xy_mse_mean']:.6e} "
                f"median={ev['rollout_final_xy_mse_median']:.6e} "
                f"p90={ev['rollout_final_xy_mse_p90']:.6e}",
                flush=True,
            )

    args.out.mkdir(parents=True, exist_ok=True)
    write_csv(rows, args.out / "ddim_step_compression_sweep.csv")
    save_json(
        {
            "checkpoint": str(args.checkpoint),
            "data_dir": str(args.data_dir),
            "ae_checkpoint": str(args.ae_checkpoint),
            "device": str(device),
            "ddim_steps": [int(s) for s in args.ddim_steps],
            "seeds": [int(s) for s in args.seeds],
            "delta_clip": float(args.delta_clip),
            "rows": rows,
        },
        args.out / "ddim_step_compression_sweep.json",
    )
    plot_sweep(rows, args.out / "ddim_step_compression_sweep.png")
    print(f"[sweep] wrote {args.out}")


if __name__ == "__main__":
    main()
