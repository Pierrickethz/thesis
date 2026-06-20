"""Sweep DDIM step compression for single-step free inference.

This isolates the inner diffusion inference quality without rollout feedback:

    true test current state/condition -> DDIM sample delta -> compare to true delta

No predicted state is fed into the next step. Each test pair is evaluated from
its original SLSQP current state, so the result measures one-step free sampling
quality rather than rollout accumulation.

Example cluster run:

python my_code/intermediate_model/gradient_diffusion_model_step5/sweep_single_step_inference_compression.py \
  --checkpoint /cluster/home/pdeboer/thesis/my_code/intermediate_model/dataefficiency/outputs_new/gradient_ddpm_cp128_x0_progress_logmag_bwd2grad_wavy_dir150_early075_n748/best.pt \
  --data-dir /cluster/home/pdeboer/thesis/external/OptimizingDiffusionSciTech2024-main/data/biased_data \
  --device cuda \
  --batch-size 128 \
  --ddim-steps 1 2 3 4 5 10 20 50 100 \
  --n-avg 1 \
  --out my_code/intermediate_model/gradient_diffusion_model_step5/outputs/single_step_inference_compression_sweep_n748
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
from gradient_diffusion_model.metrics import renorm_airfoil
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
        "n_pairs",
        "n_avg",
        "normalized_delta_mse_mean",
        "normalized_delta_mse_median",
        "normalized_delta_mse_p90",
        "raw_delta_mse_mean",
        "raw_delta_mse_median",
        "raw_delta_mse_p90",
        "latent_next_mse_mean",
        "latent_next_mse_median",
        "latent_next_mse_p90",
        "xy_mse_mean",
        "xy_mse_median",
        "xy_mse_p90",
    ]
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def _percentiles(values: list[float]) -> tuple[float, float, float]:
    arr = np.asarray(values, dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    if arr.size == 0:
        return float("nan"), float("nan"), float("nan")
    return float(np.mean(arr)), float(np.median(arr)), float(np.percentile(arr, 90))


def _batch_from_dataset(ds, indices: np.ndarray, device: torch.device) -> dict[str, torch.Tensor]:
    keys = ["delta", "grad", "z_current", "c", "alpha", "z_initial", "z_from_initial"]
    items = [ds[int(i)] for i in indices]
    return {k: torch.stack([it[k] for it in items]).to(device) for k in keys}


def _decode_xy_batch(ae, z: torch.Tensor, cfg) -> np.ndarray:
    try:
        ae.change_auto_batch(True)
    except Exception:
        pass
    decoded = ae.decode_z(
        z,
        z_ae_mode=cfg.z_ae_mode,
        normalized_data=cfg.normalize_z,
        denormalize_output=True,
    )[0].detach().cpu().numpy()
    try:
        ae.change_auto_batch(False)
    except Exception:
        pass
    return decoded


@torch.no_grad()
def evaluate_single_step(
    ae,
    net,
    ddpm,
    ds,
    pairs,
    stats,
    cfg,
    device: torch.device,
    ddim_steps: int,
    seed: int,
    batch_size: int,
    n_avg: int,
    max_pairs: int,
    skip_xy: bool,
) -> dict[str, Any]:
    torch.manual_seed(int(seed))
    if device.type == "cuda":
        torch.cuda.manual_seed_all(int(seed))
    net.eval()
    ae.eval()

    d_mean = torch.as_tensor(stats["d_mean"], dtype=torch.float32, device=device)
    d_std = torch.as_tensor(stats["d_std"], dtype=torch.float32, device=device)

    n_total = len(ds) if max_pairs <= 0 else min(int(max_pairs), len(ds))
    indices = np.arange(n_total, dtype=np.int64)

    norm_mse_values: list[float] = []
    raw_mse_values: list[float] = []
    latent_next_mse_values: list[float] = []
    xy_mse_values: list[float] = []

    z_channels = int(ds.delta_norm.shape[1])
    n_points = int(ds.delta_norm.shape[2])

    for start in range(0, n_total, int(batch_size)):
        batch_idx = indices[start : start + int(batch_size)]
        batch = _batch_from_dataset(ds, batch_idx, device)
        b = int(batch["delta"].shape[0])

        samples = []
        for avg_i in range(max(1, int(n_avg))):
            torch.manual_seed(int(seed) + start * 1009 + avg_i)
            if device.type == "cuda":
                torch.cuda.manual_seed_all(int(seed) + start * 1009 + avg_i)
            pred_norm = ddpm.ddim_sample(
                net,
                (b, z_channels, n_points),
                batch["grad"],
                batch["z_current"],
                batch["c"],
                batch["alpha"],
                num_steps=int(ddim_steps),
                z_initial=batch["z_initial"],
                z_from_initial=batch["z_from_initial"],
            )
            samples.append(pred_norm)
        pred_norm = torch.stack(samples, dim=0).mean(dim=0)

        true_norm = batch["delta"]
        pred_raw = pred_norm * d_std + d_mean
        true_raw = true_norm * d_std + d_mean
        z_pred_next = batch["z_current"] + pred_raw
        z_true_next = torch.as_tensor(pairs["z_next"][batch_idx], dtype=torch.float32, device=device)

        norm_mse = ((pred_norm - true_norm) ** 2).flatten(1).mean(dim=1)
        raw_mse = ((pred_raw - true_raw) ** 2).flatten(1).mean(dim=1)
        latent_next_mse = ((z_pred_next - z_true_next) ** 2).flatten(1).mean(dim=1)
        norm_mse_values.extend(float(v) for v in norm_mse.detach().cpu().numpy())
        raw_mse_values.extend(float(v) for v in raw_mse.detach().cpu().numpy())
        latent_next_mse_values.extend(float(v) for v in latent_next_mse.detach().cpu().numpy())

        if not skip_xy:
            pred_xy = _decode_xy_batch(ae, z_pred_next, cfg)
            true_xy = pairs["next_airfoils_np"][batch_idx]
            for pred, true in zip(pred_xy, true_xy):
                pred_normed = renorm_airfoil(pred)
                true_normed = renorm_airfoil(true)
                if pred_normed is not None and true_normed is not None and pred_normed.shape == true_normed.shape:
                    xy_mse_values.append(float(np.mean((pred_normed - true_normed) ** 2)))

        print(f"[single-step] steps={ddim_steps:>3} seed={seed} batch={min(start + b, n_total):>5}/{n_total}", flush=True)

    norm_mean, norm_median, norm_p90 = _percentiles(norm_mse_values)
    raw_mean, raw_median, raw_p90 = _percentiles(raw_mse_values)
    next_mean, next_median, next_p90 = _percentiles(latent_next_mse_values)
    xy_mean, xy_median, xy_p90 = _percentiles(xy_mse_values)
    return {
        "ddim_steps": int(ddim_steps),
        "seed": int(seed),
        "n_pairs": int(n_total),
        "n_avg": int(n_avg),
        "normalized_delta_mse_mean": norm_mean,
        "normalized_delta_mse_median": norm_median,
        "normalized_delta_mse_p90": norm_p90,
        "raw_delta_mse_mean": raw_mean,
        "raw_delta_mse_median": raw_median,
        "raw_delta_mse_p90": raw_p90,
        "latent_next_mse_mean": next_mean,
        "latent_next_mse_median": next_median,
        "latent_next_mse_p90": next_p90,
        "xy_mse_mean": xy_mean,
        "xy_mse_median": xy_median,
        "xy_mse_p90": xy_p90,
    }


def plot_sweep(rows: list[dict[str, Any]], out_png: Path, metric: str) -> None:
    grouped: dict[int, list[dict[str, Any]]] = {}
    for row in rows:
        grouped.setdefault(int(row["ddim_steps"]), []).append(row)
    steps = np.asarray(sorted(grouped), dtype=np.float64)

    mean_key = f"{metric}_mean"
    median_key = f"{metric}_median"
    p90_key = f"{metric}_p90"
    mean = np.asarray([np.mean([float(r[mean_key]) for r in grouped[int(s)]]) for s in steps], dtype=np.float64)
    median = np.asarray([np.mean([float(r[median_key]) for r in grouped[int(s)]]) for s in steps], dtype=np.float64)
    p90 = np.asarray([np.mean([float(r[p90_key]) for r in grouped[int(s)]]) for s in steps], dtype=np.float64)
    seed_std = np.asarray([np.std([float(r[mean_key]) for r in grouped[int(s)]]) for s in steps], dtype=np.float64)

    fig, ax = plt.subplots(figsize=(8.8, 5.2))
    ax.plot(steps, mean, marker="o", linewidth=2.0, color="#6f3fb3", label="mean")
    ax.plot(steps, median, marker="s", linewidth=1.6, color="#2f2f2f", label="median")
    ax.plot(steps, p90, marker="^", linewidth=1.4, color="#d62728", label="p90")
    if np.any(seed_std > 0):
        ax.fill_between(steps, np.maximum(mean - seed_std, 0.0), mean + seed_std, color="#9467bd", alpha=0.16, label="seed std")
    ax.set_xscale("log")
    ax.set_xlabel("DDIM reverse steps for one free delta inference")
    ax.set_ylabel(metric)
    ax.set_title(f"Single-step free inference vs DDIM step compression: {metric}")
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
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--max-pairs", type=int, default=0, help="0 = all test pairs")
    parser.add_argument("--ddim-steps", type=int, nargs="+", default=[1, 2, 3, 4, 5, 10, 20, 50, 100])
    parser.add_argument("--seeds", type=int, nargs="+", default=[123])
    parser.add_argument("--n-avg", type=int, default=1)
    parser.add_argument("--skip-xy", action="store_true")
    parser.add_argument("--out", type=Path, default=THIS_DIR / "outputs" / "single_step_inference_compression_sweep")
    args = parser.parse_args()

    device = pick_device(args.device)
    print(f"[single-step] checkpoint={args.checkpoint}")
    print(f"[single-step] data_dir={args.data_dir}")
    print(f"[single-step] ae_checkpoint={args.ae_checkpoint}")
    print(f"[single-step] device={device}")
    print(f"[single-step] ddim_steps={args.ddim_steps}")
    print(f"[single-step] seeds={args.seeds}")
    print(f"[single-step] n_avg={args.n_avg}")

    cfg, ae, net, ddpm, stats, test_ds, test_pairs = load_from_checkpoint(
        args.checkpoint,
        device,
        str(args.data_dir),
        str(args.ae_checkpoint) if args.ae_checkpoint else None,
    )

    rows: list[dict[str, Any]] = []
    for steps in args.ddim_steps:
        for seed in args.seeds:
            row = evaluate_single_step(
                ae,
                net,
                ddpm,
                test_ds,
                test_pairs,
                stats,
                cfg,
                device,
                ddim_steps=int(steps),
                seed=int(seed),
                batch_size=int(args.batch_size),
                n_avg=int(args.n_avg),
                max_pairs=int(args.max_pairs),
                skip_xy=bool(args.skip_xy),
            )
            rows.append(row)
            print(
                "[single-step] "
                f"steps={steps:>3} seed={seed} "
                f"raw_mse={row['raw_delta_mse_mean']:.6e} "
                f"next_mse={row['latent_next_mse_mean']:.6e} "
                f"xy_mse={row['xy_mse_mean']:.6e}",
                flush=True,
            )

    args.out.mkdir(parents=True, exist_ok=True)
    write_csv(rows, args.out / "single_step_inference_compression_sweep.csv")
    save_json(
        {
            "checkpoint": str(args.checkpoint),
            "data_dir": str(args.data_dir),
            "ae_checkpoint": str(args.ae_checkpoint),
            "device": str(device),
            "ddim_steps": [int(s) for s in args.ddim_steps],
            "seeds": [int(s) for s in args.seeds],
            "n_avg": int(args.n_avg),
            "max_pairs": int(args.max_pairs),
            "skip_xy": bool(args.skip_xy),
            "rows": rows,
        },
        args.out / "single_step_inference_compression_sweep.json",
    )
    for metric in ("normalized_delta_mse", "raw_delta_mse", "latent_next_mse"):
        plot_sweep(rows, args.out / f"{metric}_vs_ddim_steps.png", metric)
    if not args.skip_xy:
        plot_sweep(rows, args.out / "xy_mse_vs_ddim_steps.png", "xy_mse")
    print(f"[single-step] wrote {args.out}")


if __name__ == "__main__":
    main()
