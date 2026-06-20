"""Plot DDPM inference convergence on the test split.

For every test pair, this records the clean delta estimate x0_pred at each
reverse diffusion step and compares it to the true normalized delta. The main
plot shows mean MSE over the test set with a +/- std band.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import tempfile
from pathlib import Path

tmp_cache = Path(tempfile.gettempdir())
os.environ.setdefault("MPLCONFIGDIR", str(tmp_cache / "matplotlib-cache"))
os.environ.setdefault("XDG_CACHE_HOME", str(tmp_cache))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

THIS_DIR = Path(__file__).resolve().parent
INTERMEDIATE_DIR = THIS_DIR.parent
DATA_INVESTIGATION_DIR = INTERMEDIATE_DIR / "data_investigation"
STEP5_REPO = Path(
    os.environ.get(
        "DATA_INVESTIGATION_GRADIENT_REPO",
        str(INTERMEDIATE_DIR / "gradient_diffusion_model_step5"),
    )
)
if str(STEP5_REPO) not in sys.path:
    sys.path.insert(0, str(STEP5_REPO))
for path in (THIS_DIR, DATA_INVESTIGATION_DIR):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from gradient_diffusion_model.dataset import GradientTrajectoryDataset, load_raw_splits
from gradient_diffusion_model.train import prepare_split
from gradient_diffusion_model.utils import pick_device
from upper_surface_smoothness import load_gradient_checkpoint


DEFAULT_DATA_DIR = Path("/Users/pierrickdeboer/Desktop/Bachelor Thesis/OptimizingDiffusionSciTech2024-main/data/biased_data")
DEFAULT_RUN_NAME = "gradient_ddpm_cp128_x0_progress_logmag_bwd2grad_wavy_dir150_early075_n748"
DEFAULT_CHECKPOINT = (
    INTERMEDIATE_DIR / "dataefficiency" / "outputs_new" / DEFAULT_RUN_NAME / "best.pt"
    if (INTERMEDIATE_DIR / "dataefficiency" / "outputs_new" / DEFAULT_RUN_NAME / "best.pt").exists()
    else INTERMEDIATE_DIR / "dataefficiency" / "outputs" / DEFAULT_RUN_NAME / "best.pt"
)
DEFAULT_AE_CHECKPOINT = INTERMEDIATE_DIR / "wavy_ae" / "outputs" / "wavy_ae_cp128" / "wavy_ae_best.pt"


def _batch_from_dataset(ds: GradientTrajectoryDataset, indices: np.ndarray, device: torch.device) -> dict:
    items = [ds[int(i)] for i in indices]
    keys = items[0].keys()
    return {k: torch.stack([it[k] for it in items]).to(device) for k in keys}


@torch.no_grad()
def batch_inference_mse(
    net,
    ddpm,
    batch: dict,
    device: torch.device,
    seed: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return per-step per-sample normalized/raw delta MSE for one batch."""
    b = int(batch["delta"].shape[0])
    torch.manual_seed(int(seed))

    x = torch.randn_like(batch["delta"], device=device)
    true_norm = batch["delta"]
    true_raw = true_norm * ddpm.delta_std + ddpm.delta_mean
    true_norm_mag = true_norm.flatten(1).norm(dim=1).detach().cpu().numpy().astype(np.float32)
    true_raw_mag = true_raw.flatten(1).norm(dim=1).detach().cpu().numpy().astype(np.float32)
    z_current = batch["z_current"]
    z_initial = batch.get("z_initial")
    z_from_initial = batch.get("z_from_initial")
    grad = batch["grad"]
    c = batch["c"]
    alpha = batch["alpha"]

    timesteps = int(ddpm.timesteps)
    mse_norm = np.empty((timesteps, b), dtype=np.float32)
    mse_raw = np.empty((timesteps, b), dtype=np.float32)
    pred_norm_mag = np.empty((timesteps, b), dtype=np.float32)
    pred_raw_mag = np.empty((timesteps, b), dtype=np.float32)
    denoise_t = np.empty(timesteps, dtype=np.int64)

    for out_i, i in enumerate(reversed(range(timesteps))):
        t = torch.full((b,), i, device=device, dtype=torch.long)
        self_cond = ddpm._self_condition_input(
            net,
            x,
            grad,
            z_current,
            c,
            alpha,
            t,
            z_initial=z_initial,
            z_from_initial=z_from_initial,
        )
        out = ddpm._model(
            net,
            x,
            grad,
            z_current,
            c,
            alpha,
            t,
            self_cond=self_cond,
            z_initial=z_initial,
            z_from_initial=z_from_initial,
        )
        alpha_bar = ddpm.alpha_bars[i]
        x0_pred = ddpm._x0_from_out(out, x, alpha_bar)
        pred_raw = x0_pred * ddpm.delta_std + ddpm.delta_mean

        mse_norm[out_i] = ((x0_pred - true_norm) ** 2).flatten(1).mean(dim=1).detach().cpu().numpy()
        mse_raw[out_i] = ((pred_raw - true_raw) ** 2).flatten(1).mean(dim=1).detach().cpu().numpy()
        pred_norm_mag[out_i] = x0_pred.flatten(1).norm(dim=1).detach().cpu().numpy()
        pred_raw_mag[out_i] = pred_raw.flatten(1).norm(dim=1).detach().cpu().numpy()
        denoise_t[out_i] = int(i)

        beta = ddpm.betas[i]
        alpha_i = ddpm.alphas[i]
        eps = ddpm._eps_from_out(out, x, alpha_bar)
        x = (1.0 / torch.sqrt(alpha_i)) * (x - (beta / torch.sqrt(1.0 - alpha_bar)) * eps)
        if i > 0:
            x = x + torch.sqrt(beta) * torch.randn_like(x)

    progress = np.linspace(0.0, 1.0, timesteps, dtype=np.float32)
    return denoise_t, progress, mse_norm, mse_raw, pred_norm_mag, pred_raw_mag, true_norm_mag, true_raw_mag


@torch.no_grad()
def batch_teacher_forced_mse(
    net,
    ddpm,
    batch: dict,
    device: torch.device,
    seed: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """One-step denoising eval at every t: q_sample(true_delta, t) -> x0_pred."""
    b = int(batch["delta"].shape[0])
    torch.manual_seed(int(seed))

    true_norm = batch["delta"]
    true_raw = true_norm * ddpm.delta_std + ddpm.delta_mean
    true_norm_mag = true_norm.flatten(1).norm(dim=1).detach().cpu().numpy().astype(np.float32)
    true_raw_mag = true_raw.flatten(1).norm(dim=1).detach().cpu().numpy().astype(np.float32)
    z_current = batch["z_current"]
    z_initial = batch.get("z_initial")
    z_from_initial = batch.get("z_from_initial")
    grad = batch["grad"]
    c = batch["c"]
    alpha = batch["alpha"]

    timesteps = int(ddpm.timesteps)
    mse_norm = np.empty((timesteps, b), dtype=np.float32)
    mse_raw = np.empty((timesteps, b), dtype=np.float32)
    pred_norm_mag = np.empty((timesteps, b), dtype=np.float32)
    pred_raw_mag = np.empty((timesteps, b), dtype=np.float32)
    denoise_t = np.empty(timesteps, dtype=np.int64)

    for out_i, i in enumerate(reversed(range(timesteps))):
        t = torch.full((b,), i, device=device, dtype=torch.long)
        x_t, _ = ddpm.q_sample(true_norm, t)
        self_cond = ddpm._self_condition_input(
            net,
            x_t,
            grad,
            z_current,
            c,
            alpha,
            t,
            z_initial=z_initial,
            z_from_initial=z_from_initial,
        )
        out = ddpm._model(
            net,
            x_t,
            grad,
            z_current,
            c,
            alpha,
            t,
            self_cond=self_cond,
            z_initial=z_initial,
            z_from_initial=z_from_initial,
        )
        alpha_bar = ddpm.alpha_bars[i]
        x0_pred = ddpm._x0_from_out(out, x_t, alpha_bar)
        pred_raw = x0_pred * ddpm.delta_std + ddpm.delta_mean

        mse_norm[out_i] = ((x0_pred - true_norm) ** 2).flatten(1).mean(dim=1).detach().cpu().numpy()
        mse_raw[out_i] = ((pred_raw - true_raw) ** 2).flatten(1).mean(dim=1).detach().cpu().numpy()
        pred_norm_mag[out_i] = x0_pred.flatten(1).norm(dim=1).detach().cpu().numpy()
        pred_raw_mag[out_i] = pred_raw.flatten(1).norm(dim=1).detach().cpu().numpy()
        denoise_t[out_i] = int(i)

    progress = np.linspace(0.0, 1.0, timesteps, dtype=np.float32)
    return denoise_t, progress, mse_norm, mse_raw, pred_norm_mag, pred_raw_mag, true_norm_mag, true_raw_mag


def summarize_mse(denoise_t: np.ndarray, progress: np.ndarray, mse: np.ndarray, label: str) -> list[dict]:
    rows = []
    for i in range(mse.shape[0]):
        vals = mse[i]
        rows.append(
            {
                "metric": label,
                "inference_index": int(i),
                "denoise_t": int(denoise_t[i]),
                "inference_progress": float(progress[i]),
                "mean": float(np.mean(vals)),
                "std": float(np.std(vals)),
                "p10": float(np.percentile(vals, 10)),
                "p50": float(np.percentile(vals, 50)),
                "p90": float(np.percentile(vals, 90)),
                "n": int(vals.size),
            }
        )
    return rows


def write_csv(rows: list[dict], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def plot_mse(rows: list[dict], out: Path, metric: str, title: str, log_y: bool) -> None:
    sub = [r for r in rows if r["metric"] == metric]
    x = np.asarray([r["inference_progress"] for r in sub], dtype=np.float64)
    mean = np.asarray([r["mean"] for r in sub], dtype=np.float64)
    std = np.asarray([r["std"] for r in sub], dtype=np.float64)
    p10 = np.asarray([r["p10"] for r in sub], dtype=np.float64)
    p90 = np.asarray([r["p90"] for r in sub], dtype=np.float64)

    fig, ax = plt.subplots(figsize=(10.5, 5.4))
    lower = np.maximum(mean - std, 0.0)
    upper = mean + std
    ax.fill_between(x, lower, upper, color="#9467bd", alpha=0.22, label="mean +/- std")
    ax.fill_between(x, p10, p90, color="#9467bd", alpha=0.10, label="p10-p90")
    ax.plot(x, mean, color="#6f3fb3", linewidth=2.0, label="mean")
    ax.plot(x, p50 := np.asarray([r["p50"] for r in sub], dtype=np.float64), color="#2f2f2f", linewidth=1.0, alpha=0.75, label="median")
    ax.axhline(0.0, color="black", linestyle="--", linewidth=1.2, alpha=0.75, label="true delta target (MSE=0)")
    ax.set_xlabel("DDPM inference progress (0 = pure noise, 1 = final delta)")
    ax.set_ylabel(metric)
    ax.set_title(title)
    ax.grid(alpha=0.25)
    if log_y:
        ax.set_yscale("log")
    ax.legend(loc="best")
    fig.tight_layout()
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=180)
    plt.close(fig)


def plot_mse_by_noise_t(rows: list[dict], out: Path, metric: str, title: str, log_y: bool) -> None:
    sub = [r for r in rows if r["metric"] == metric]
    sub = sorted(sub, key=lambda r: r["denoise_t"])
    x = np.asarray([r["denoise_t"] for r in sub], dtype=np.float64)
    mean = np.asarray([r["mean"] for r in sub], dtype=np.float64)
    std = np.asarray([r["std"] for r in sub], dtype=np.float64)
    p10 = np.asarray([r["p10"] for r in sub], dtype=np.float64)
    p50 = np.asarray([r["p50"] for r in sub], dtype=np.float64)
    p90 = np.asarray([r["p90"] for r in sub], dtype=np.float64)

    fig, ax = plt.subplots(figsize=(10.5, 5.4))
    ax.fill_between(x, np.maximum(mean - std, 0.0), mean + std, color="#9467bd", alpha=0.22, label="mean +/- std")
    ax.fill_between(x, p10, p90, color="#9467bd", alpha=0.10, label="p10-p90")
    ax.plot(x, mean, color="#6f3fb3", linewidth=2.0, label="mean")
    ax.plot(x, p50, color="#2f2f2f", linewidth=1.0, alpha=0.75, label="median")
    ax.axhline(0.0, color="black", linestyle="--", linewidth=1.2, alpha=0.75, label="true delta target (MSE=0)")
    ax.set_xlabel("DDPM noise level t (0 = almost clean, T-1 = most noisy)")
    ax.set_ylabel(metric)
    ax.set_title(title)
    ax.grid(alpha=0.25)
    if log_y:
        ax.set_yscale("log")
    ax.legend(loc="best")
    fig.tight_layout()
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=180)
    plt.close(fig)


def summarize_magnitude(
    denoise_t: np.ndarray,
    progress: np.ndarray,
    pred_mag: np.ndarray,
    true_mag: np.ndarray,
    label: str,
) -> list[dict]:
    rows = []
    true_mean = float(np.mean(true_mag))
    true_std = float(np.std(true_mag))
    true_p10 = float(np.percentile(true_mag, 10))
    true_p90 = float(np.percentile(true_mag, 90))
    for i in range(pred_mag.shape[0]):
        vals = pred_mag[i]
        rows.append(
            {
                "metric": label,
                "inference_index": int(i),
                "denoise_t": int(denoise_t[i]),
                "inference_progress": float(progress[i]),
                "pred_mean": float(np.mean(vals)),
                "pred_std": float(np.std(vals)),
                "pred_p10": float(np.percentile(vals, 10)),
                "pred_p50": float(np.percentile(vals, 50)),
                "pred_p90": float(np.percentile(vals, 90)),
                "true_mean": true_mean,
                "true_std": true_std,
                "true_p10": true_p10,
                "true_p90": true_p90,
                "n": int(vals.size),
            }
        )
    return rows


def plot_magnitude(rows: list[dict], out: Path, metric: str, title: str, log_y: bool) -> None:
    sub = [r for r in rows if r["metric"] == metric]
    x = np.asarray([r["inference_progress"] for r in sub], dtype=np.float64)
    pred_mean = np.asarray([r["pred_mean"] for r in sub], dtype=np.float64)
    pred_std = np.asarray([r["pred_std"] for r in sub], dtype=np.float64)
    pred_p10 = np.asarray([r["pred_p10"] for r in sub], dtype=np.float64)
    pred_p90 = np.asarray([r["pred_p90"] for r in sub], dtype=np.float64)
    pred_p50 = np.asarray([r["pred_p50"] for r in sub], dtype=np.float64)
    true_mean = float(sub[0]["true_mean"])
    true_std = float(sub[0]["true_std"])
    true_p10 = float(sub[0]["true_p10"])
    true_p90 = float(sub[0]["true_p90"])

    fig, ax = plt.subplots(figsize=(10.5, 5.4))
    ax.fill_between(x, np.maximum(pred_mean - pred_std, 0.0), pred_mean + pred_std, color="#9467bd", alpha=0.22, label="pred mean +/- std")
    ax.fill_between(x, pred_p10, pred_p90, color="#9467bd", alpha=0.10, label="pred p10-p90")
    ax.plot(x, pred_mean, color="#6f3fb3", linewidth=2.0, label="pred mean")
    ax.plot(x, pred_p50, color="#2f2f2f", linewidth=1.0, alpha=0.75, label="pred median")
    ax.axhline(true_mean, color="#d62728", linewidth=1.8, label="true delta magnitude mean")
    ax.axhspan(max(true_mean - true_std, 0.0), true_mean + true_std, color="#d62728", alpha=0.10, label="true mean +/- std")
    ax.axhspan(true_p10, true_p90, color="#d62728", alpha=0.06, label="true p10-p90")
    ax.set_xlabel("DDPM inference progress (0 = pure noise, 1 = final delta)")
    ax.set_ylabel(metric)
    ax.set_title(title)
    ax.grid(alpha=0.25)
    if log_y:
        ax.set_yscale("log")
    ax.legend(loc="best")
    fig.tight_layout()
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=180)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--ae-checkpoint", type=Path, default=DEFAULT_AE_CHECKPOINT)
    parser.add_argument("--split", choices=["train", "val", "test"], default="test")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--max-pairs", type=int, default=0, help="0 = all pairs")
    parser.add_argument("--seed", type=int, default=123)
    parser.add_argument("--log-y", action="store_true")
    parser.add_argument("--mode", choices=["reverse", "teacher_forced", "both"], default="both")
    parser.add_argument("--out", type=Path, default=THIS_DIR / "outputs" / "test_inference_delta_mse_progress")
    args = parser.parse_args()

    device = pick_device(args.device)
    cfg, ae, net, ddpm, stats = load_gradient_checkpoint(args.checkpoint, device, str(args.data_dir), str(args.ae_checkpoint))
    splits = load_raw_splits(cfg.data_dir)
    split_map = {"train": splits[0], "val": splits[1], "test": splits[2]}
    df, airfoils = split_map[args.split]
    pairs = prepare_split(df, airfoils, ae, cfg, device)
    ds = GradientTrajectoryDataset(pairs, stats=stats, use_progress_condition=getattr(cfg, "use_progress_condition", False))

    indices = np.arange(len(ds), dtype=np.int64)
    if args.max_pairs and args.max_pairs > 0:
        indices = indices[: min(int(args.max_pairs), len(indices))]
    print(f"[data] split={args.split} pairs={len(indices)}/{len(ds)} timesteps={ddpm.timesteps} device={device}")

    args.out.mkdir(parents=True, exist_ok=True)
    summary = {
        "split": args.split,
        "n_pairs": int(len(indices)),
        "timesteps": int(ddpm.timesteps),
        "checkpoint": str(args.checkpoint),
    }

    def run_mode(mode_name: str, fn) -> None:
        mse_norm_parts = []
        mse_raw_parts = []
        pred_norm_mag_parts = []
        pred_raw_mag_parts = []
        true_norm_mag_parts = []
        true_raw_mag_parts = []
        denoise_t = None
        progress = None
        for batch_start in range(0, len(indices), int(args.batch_size)):
            batch_idx = indices[batch_start : batch_start + int(args.batch_size)]
            batch = _batch_from_dataset(ds, batch_idx, device)
            batch_seed = int(args.seed) + int(batch_start)
            (
                denoise_t,
                progress,
                mse_norm,
                mse_raw,
                pred_norm_mag,
                pred_raw_mag,
                true_norm_mag,
                true_raw_mag,
            ) = fn(net, ddpm, batch, device, batch_seed)
            mse_norm_parts.append(mse_norm)
            mse_raw_parts.append(mse_raw)
            pred_norm_mag_parts.append(pred_norm_mag)
            pred_raw_mag_parts.append(pred_raw_mag)
            true_norm_mag_parts.append(true_norm_mag)
            true_raw_mag_parts.append(true_raw_mag)
            print(f"[{mode_name} batch] {batch_start + len(batch_idx):>5}/{len(indices)}")

        assert denoise_t is not None and progress is not None
        mse_norm_all = np.concatenate(mse_norm_parts, axis=1)
        mse_raw_all = np.concatenate(mse_raw_parts, axis=1)
        pred_norm_mag_all = np.concatenate(pred_norm_mag_parts, axis=1)
        pred_raw_mag_all = np.concatenate(pred_raw_mag_parts, axis=1)
        true_norm_mag_all = np.concatenate(true_norm_mag_parts, axis=0)
        true_raw_mag_all = np.concatenate(true_raw_mag_parts, axis=0)

        rows = summarize_mse(denoise_t, progress, mse_norm_all, "normalized_delta_mse")
        rows.extend(summarize_mse(denoise_t, progress, mse_raw_all, "raw_delta_mse"))
        mag_rows = summarize_magnitude(
            denoise_t,
            progress,
            pred_norm_mag_all,
            true_norm_mag_all,
            "normalized_delta_l2_magnitude",
        )
        mag_rows.extend(
            summarize_magnitude(
                denoise_t,
                progress,
                pred_raw_mag_all,
                true_raw_mag_all,
                "raw_delta_l2_magnitude",
            )
        )

        write_csv(rows, args.out / f"{args.split}_{mode_name}_delta_mse_progress.csv")
        write_csv(mag_rows, args.out / f"{args.split}_{mode_name}_delta_magnitude_progress.csv")
        plot_mse(
            rows,
            args.out / f"{args.split}_{mode_name}_normalized_delta_mse_progress.png",
            "normalized_delta_mse",
            f"{args.split} split: {mode_name} x0/delta MSE",
            args.log_y,
        )
        plot_mse_by_noise_t(
            rows,
            args.out / f"{args.split}_{mode_name}_normalized_delta_mse_by_noise_t.png",
            "normalized_delta_mse",
            f"{args.split} split: {mode_name} one-step MSE vs noise level t",
            args.log_y,
        )
        plot_mse(
            rows,
            args.out / f"{args.split}_{mode_name}_raw_delta_mse_progress.png",
            "raw_delta_mse",
            f"{args.split} split: {mode_name} raw latent-delta MSE",
            args.log_y,
        )
        plot_mse_by_noise_t(
            rows,
            args.out / f"{args.split}_{mode_name}_raw_delta_mse_by_noise_t.png",
            "raw_delta_mse",
            f"{args.split} split: {mode_name} raw one-step MSE vs noise level t",
            args.log_y,
        )
        plot_magnitude(
            mag_rows,
            args.out / f"{args.split}_{mode_name}_normalized_delta_magnitude_progress.png",
            "normalized_delta_l2_magnitude",
            f"{args.split} split: {mode_name} predicted delta magnitude vs true target",
            args.log_y,
        )
        plot_magnitude(
            mag_rows,
            args.out / f"{args.split}_{mode_name}_raw_delta_magnitude_progress.png",
            "raw_delta_l2_magnitude",
            f"{args.split} split: {mode_name} predicted raw delta magnitude vs true target",
            args.log_y,
        )
        offset = int(ddpm.timesteps)
        summary[mode_name] = {
            "normalized_delta_mse_start_mean": rows[0]["mean"],
            "normalized_delta_mse_final_mean": rows[offset - 1]["mean"],
            "raw_delta_mse_start_mean": rows[offset]["mean"],
            "raw_delta_mse_final_mean": rows[-1]["mean"],
            "normalized_true_delta_magnitude_mean": mag_rows[0]["true_mean"],
            "normalized_pred_delta_magnitude_final_mean": mag_rows[offset - 1]["pred_mean"],
            "raw_true_delta_magnitude_mean": mag_rows[offset]["true_mean"],
            "raw_pred_delta_magnitude_final_mean": mag_rows[-1]["pred_mean"],
        }

    if args.mode in {"reverse", "both"}:
        run_mode("reverse_chain", batch_inference_mse)
    if args.mode in {"teacher_forced", "both"}:
        run_mode("teacher_forced", batch_teacher_forced_mse)

    (args.out / f"{args.split}_inference_delta_mse_progress_summary.json").write_text(
        json.dumps(summary, indent=2),
        encoding="utf-8",
    )
    print(json.dumps(summary, indent=2))
    print(f"[done] wrote {args.out}")


if __name__ == "__main__":
    main()
