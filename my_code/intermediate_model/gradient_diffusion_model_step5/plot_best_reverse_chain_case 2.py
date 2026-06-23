"""Plot a diagnostic free reverse-chain test case with geometry snapshots.

This diagnostic complements:
    outputs/teacher_vs_free_reverse_quick/mse_progress/test_reverse_chain_raw_delta_mse_progress.png

It recomputes free reverse-chain inference on the test split, ranks pairs either
by final raw latent-delta MSE or by inference improvement, and plots:
  - the selected pair's raw-delta MSE over inference progress
  - decoded geometry at DDPM t=999, t=500, t=5, and t=0

Cluster example:
    cd /cluster/home/pdeboer/thesis/my_code/intermediate_model/gradient_diffusion_model_step5
    python -u plot_best_reverse_chain_case.py --device auto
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
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))
if str(DATA_INVESTIGATION_DIR) not in sys.path:
    sys.path.insert(0, str(DATA_INVESTIGATION_DIR))

from gradient_diffusion_model.dataset import GradientTrajectoryDataset, load_raw_splits
from gradient_diffusion_model.metrics import renorm_airfoil
from gradient_diffusion_model.plotting import _decode_z
from gradient_diffusion_model.train import prepare_split
from gradient_diffusion_model.utils import pick_device
from upper_surface_smoothness import load_gradient_checkpoint


RUN_NAME = "gradient_ddpm_cp128_x0_progress_logmag_bwd2grad_wavy_dir150_early075_n748"


def default_checkpoint() -> Path:
    for root in (INTERMEDIATE_DIR / "dataefficiency" / "outputs_new", INTERMEDIATE_DIR / "dataefficiency" / "outputs"):
        p = root / RUN_NAME / "best.pt"
        if p.exists():
            return p
    return INTERMEDIATE_DIR / "dataefficiency" / "outputs" / RUN_NAME / "best.pt"


def default_data_dir() -> Path:
    cluster = Path("/cluster/home/pdeboer/thesis/external/OptimizingDiffusionSciTech2024-main/data/biased_data")
    if cluster.exists():
        return cluster
    local = Path("/Users/pierrickdeboer/Desktop/Bachelor Thesis/OptimizingDiffusionSciTech2024-main/data/biased_data")
    if local.exists():
        return local
    return cluster


def default_ae_checkpoint() -> Path:
    return INTERMEDIATE_DIR / "wavy_ae" / "outputs" / "wavy_ae_cp128" / "wavy_ae_best.pt"


def _batch_from_dataset(ds: GradientTrajectoryDataset, indices: np.ndarray, device: torch.device) -> dict:
    items = [ds[int(i)] for i in indices]
    keys = items[0].keys()
    return {k: torch.stack([it[k] for it in items]).to(device) for k in keys}


def _to_xy(xy: np.ndarray) -> np.ndarray:
    arr = np.asarray(xy, dtype=np.float32)
    if arr.ndim != 2:
        raise ValueError(f"expected one xy array, got {arr.shape}")
    if arr.shape[0] == 2:
        return arr
    if arr.shape[1] == 2:
        return arr.T
    raise ValueError(f"expected shape (2,N) or (N,2), got {arr.shape}")


def _decode_one(ae, z: torch.Tensor, cfg) -> np.ndarray:
    xy = _decode_z(ae, z.detach(), cfg)[0]
    normed = renorm_airfoil(xy)
    return _to_xy(normed if normed is not None else xy)


@torch.no_grad()
def _reverse_chain_batch(net, ddpm, batch: dict, device: torch.device, seed: int):
    b = int(batch["delta"].shape[0])
    torch.manual_seed(int(seed))
    x = torch.randn_like(batch["delta"], device=device)
    true_norm = batch["delta"]
    true_raw = true_norm * ddpm.delta_std + ddpm.delta_mean
    z_current = batch["z_current"]
    z_initial = batch.get("z_initial")
    z_from_initial = batch.get("z_from_initial")
    grad = batch["grad"]
    c = batch["c"]
    alpha = batch["alpha"]

    timesteps = int(ddpm.timesteps)
    mse_raw = np.empty((timesteps, b), dtype=np.float32)
    pred_raw_by_t: dict[int, torch.Tensor] = {}
    capture_t = {timesteps - 1, min(500, timesteps - 1), min(5, timesteps - 1), 0}

    for out_i, i in enumerate(reversed(range(timesteps))):
        t = torch.full((b,), i, device=device, dtype=torch.long)
        self_cond = ddpm._self_condition_input(
            net, x, grad, z_current, c, alpha, t, z_initial=z_initial, z_from_initial=z_from_initial
        )
        out = ddpm._model(
            net, x, grad, z_current, c, alpha, t,
            self_cond=self_cond, z_initial=z_initial, z_from_initial=z_from_initial
        )
        alpha_bar = ddpm.alpha_bars[i]
        x0_pred = ddpm._x0_from_out(out, x, alpha_bar)
        pred_raw = x0_pred * ddpm.delta_std + ddpm.delta_mean
        mse_raw[out_i] = ((pred_raw - true_raw) ** 2).flatten(1).mean(dim=1).detach().cpu().numpy()
        if int(i) in capture_t:
            pred_raw_by_t[int(i)] = pred_raw.detach().clone()

        beta = ddpm.betas[i]
        alpha_i = ddpm.alphas[i]
        eps = ddpm._eps_from_out(out, x, alpha_bar)
        x = (1.0 / torch.sqrt(alpha_i)) * (x - (beta / torch.sqrt(1.0 - alpha_bar)) * eps)
        if i > 0:
            x = x + torch.sqrt(beta) * torch.randn_like(x)

    denoise_t = np.arange(timesteps - 1, -1, -1, dtype=np.int64)
    progress = np.linspace(0.0, 1.0, timesteps, dtype=np.float32)
    return denoise_t, progress, mse_raw, pred_raw_by_t


@torch.no_grad()
def _ddim_chain_batch(net, ddpm, batch: dict, device: torch.device, seed: int, num_steps: int):
    b = int(batch["delta"].shape[0])
    torch.manual_seed(int(seed))
    x = torch.randn_like(batch["delta"], device=device)
    true_norm = batch["delta"]
    true_raw = true_norm * ddpm.delta_std + ddpm.delta_mean
    z_current = batch["z_current"]
    z_initial = batch.get("z_initial")
    z_from_initial = batch.get("z_from_initial")
    grad = batch["grad"]
    c = batch["c"]
    alpha = batch["alpha"]

    seq = torch.linspace(ddpm.timesteps - 1, 0, int(num_steps) + 1).round().long().to(device)
    denoise_t = seq.detach().cpu().numpy().astype(np.int64)
    progress = np.linspace(0.0, 1.0, len(denoise_t), dtype=np.float32)
    mse_raw = np.empty((len(denoise_t), b), dtype=np.float32)
    pred_raw_by_t: dict[int, torch.Tensor] = {}

    for out_i in range(int(num_steps)):
        t_i = int(seq[out_i].item())
        t_prev = int(seq[out_i + 1].item())
        t = torch.full((b,), t_i, device=device, dtype=torch.long)
        self_cond = ddpm._self_condition_input(
            net, x, grad, z_current, c, alpha, t, z_initial=z_initial, z_from_initial=z_from_initial
        )
        out = ddpm._model(
            net, x, grad, z_current, c, alpha, t,
            self_cond=self_cond, z_initial=z_initial, z_from_initial=z_from_initial
        )
        a_bar = ddpm.alpha_bars[t_i]
        a_bar_prev = ddpm.alpha_bars[t_prev]
        x0_pred = ddpm._x0_from_out(out, x, a_bar)
        eps = ddpm._eps_from_out(out, x, a_bar)
        pred_raw = x0_pred * ddpm.delta_std + ddpm.delta_mean
        mse_raw[out_i] = ((pred_raw - true_raw) ** 2).flatten(1).mean(dim=1).detach().cpu().numpy()
        pred_raw_by_t[t_i] = pred_raw.detach().clone()
        x = torch.sqrt(a_bar_prev) * x0_pred + torch.sqrt(torch.clamp(1.0 - a_bar_prev, min=0.0)) * eps

    final_raw = x * ddpm.delta_std + ddpm.delta_mean
    mse_raw[-1] = ((final_raw - true_raw) ** 2).flatten(1).mean(dim=1).detach().cpu().numpy()
    pred_raw_by_t[0] = final_raw.detach().clone()
    return denoise_t, progress, mse_raw, pred_raw_by_t


def _run_sampler_batch(net, ddpm, batch: dict, device: torch.device, seed: int, sampler: str, ddim_steps: int):
    if sampler == "ddim":
        return _ddim_chain_batch(net, ddpm, batch, device, seed=seed, num_steps=ddim_steps)
    return _reverse_chain_batch(net, ddpm, batch, device, seed=seed)


def _write_csv(rows: list[dict], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def _plot_airfoil(ax, xy, *, color, label, lw=1.7, alpha=1.0):
    pts = _to_xy(xy)
    ax.plot(pts[0], pts[1], color=color, linewidth=lw, alpha=alpha, label=label)


def plot_selected_case(
    *,
    out_png: Path,
    denoise_t: np.ndarray,
    progress: np.ndarray,
    mse_raw: np.ndarray,
    geometries: dict[int, np.ndarray],
    current_xy: np.ndarray,
    target_xy: np.ndarray,
    target_decoded_xy: np.ndarray,
    meta: dict,
) -> None:
    preferred = [int(meta["timesteps"]) - 1, min(500, int(meta["timesteps"]) - 1), min(5, int(meta["timesteps"]) - 1), 0]
    available = sorted([int(k) for k in geometries], reverse=True)
    snapshot_order = [t for t in preferred if t in geometries]
    if len(snapshot_order) < 4:
        for t in available:
            if t not in snapshot_order:
                snapshot_order.append(t)
            if len(snapshot_order) >= 4:
                break
    fig = plt.figure(figsize=(15.5, 7.8))
    gs = fig.add_gridspec(2, 4, height_ratios=[1.05, 1.0], hspace=0.34, wspace=0.28)

    ax_mse = fig.add_subplot(gs[0, :])
    ax_mse.plot(progress, mse_raw, color="#6f3fb3", linewidth=2.1, label="selected pair raw-delta MSE")
    for t in snapshot_order:
        idx = int(np.where(denoise_t == int(t))[0][0])
        ax_mse.scatter([progress[idx]], [mse_raw[idx]], color="#ff7f0e", s=50, zorder=3)
        ax_mse.annotate(f"t={t}", (progress[idx], mse_raw[idx]), xytext=(6, 8), textcoords="offset points", fontsize=9)
    ax_mse.set_xlabel("DDPM inference progress (0 = pure noise, 1 = final delta)")
    ax_mse.set_ylabel("raw latent-delta MSE")
    title_mode = "Best-improvement" if meta.get("select_mode") == "best_improvement" else "Low-MSE"
    ax_mse.set_title(
        f"{title_mode} {meta['sampler']} reverse-chain test pair | case {meta['case_num']} "
        f"slice {meta['slice_curr']}->{meta['slice_next']} | final raw MSE={meta['final_raw_mse']:.3e} "
        f"| improvement={meta['raw_mse_improvement']:.3e}"
    )
    ax_mse.grid(alpha=0.25)
    ax_mse.legend(loc="best")

    for col, t in enumerate(snapshot_order):
        ax = fig.add_subplot(gs[1, col])
        _plot_airfoil(ax, current_xy, color="0.70", label="current", lw=1.1, alpha=0.9)
        _plot_airfoil(ax, target_xy, color="black", label="true next", lw=1.8)
        _plot_airfoil(ax, target_decoded_xy, color="#1f77b4", label="AE true next", lw=1.2, alpha=0.75)
        _plot_airfoil(ax, geometries[t], color="#9467bd", label=f"pred x0 @ t={t}", lw=1.8)
        idx = int(np.where(denoise_t == int(t))[0][0])
        ax.set_title(f"t={t} | raw MSE={mse_raw[idx]:.2e}")
        ax.set_xlim(-0.02, 1.02)
        ax.set_ylim(-0.18, 0.18)
        ax.set_aspect("equal", adjustable="box")
        ax.grid(alpha=0.18)
        if col == 0:
            ax.legend(loc="best", fontsize=8)

    fig.tight_layout()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=180)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, default=default_checkpoint())
    parser.add_argument("--data-dir", type=Path, default=default_data_dir())
    parser.add_argument("--ae-checkpoint", type=Path, default=default_ae_checkpoint())
    parser.add_argument("--split", choices=["train", "val", "test"], default="test")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--max-pairs", type=int, default=0, help="0 = all test pairs")
    parser.add_argument("--seed", type=int, default=123)
    parser.add_argument("--rank", type=int, default=0, help="0 = best row for the selected ranking, 1 = second best, ...")
    parser.add_argument("--select-mode", choices=["best_final", "best_improvement"], default="best_final")
    parser.add_argument("--sampler", choices=["ddpm", "ddim"], default="ddpm")
    parser.add_argument("--ddim-steps", type=int, default=5)
    parser.add_argument(
        "--improvement-eps",
        type=float,
        default=1e-2,
        help="Tolerance for counting improvement: start_mse-final_mse > eps improves, < -eps worsens, otherwise stable.",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=THIS_DIR / "outputs" / "teacher_vs_free_reverse_quick" / "best_low_mse_case",
    )
    args = parser.parse_args()

    device_arg = "cuda" if args.device == "auto" and torch.cuda.is_available() else ("cpu" if args.device == "auto" else args.device)
    device = pick_device(device_arg)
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

    final_rows = []
    final_mse_parts = []
    for start in range(0, len(indices), int(args.batch_size)):
        batch_idx = indices[start : start + int(args.batch_size)]
        batch = _batch_from_dataset(ds, batch_idx, device)
        batch_seed = int(args.seed) + int(start)
        _, _, mse_raw, _ = _run_sampler_batch(
            net, ddpm, batch, device, seed=batch_seed, sampler=args.sampler, ddim_steps=args.ddim_steps
        )
        final_mse = mse_raw[-1]
        start_mse = mse_raw[0]
        improvement = start_mse - final_mse
        final_mse_parts.append(final_mse)
        for local_i, pair_idx in enumerate(batch_idx):
            final_rows.append(
                {
                    "pair_index": int(pair_idx),
                    "batch_start": int(start),
                    "seed": int(batch_seed),
                    "case_num": int(pairs["case_nums_np"][int(pair_idx)]),
                    "slice_curr": int(pairs["slice_curr_np"][int(pair_idx)]),
                    "slice_next": int(pairs["slice_next_np"][int(pair_idx)]),
                    "start_raw_delta_mse": float(start_mse[local_i]),
                    "final_raw_delta_mse": float(final_mse[local_i]),
                    "raw_mse_improvement": float(improvement[local_i]),
                }
            )
        print(f"[rank] {start + len(batch_idx):>5}/{len(indices)}")

    improvements = np.asarray([r["raw_mse_improvement"] for r in final_rows], dtype=np.float64)
    start_vals = np.asarray([r["start_raw_delta_mse"] for r in final_rows], dtype=np.float64)
    final_vals = np.asarray([r["final_raw_delta_mse"] for r in final_rows], dtype=np.float64)
    eps = float(args.improvement_eps)
    n_total = int(len(final_rows))
    n_improved = int(np.sum(improvements > eps))
    n_worse = int(np.sum(improvements < -eps))
    n_stable = int(np.sum(np.abs(improvements) <= eps))
    n_positive_any = int(np.sum(improvements > 0.0))
    n_negative_any = int(np.sum(improvements < 0.0))
    improvement_summary = {
        "split": args.split,
        "sampler": args.sampler,
        "ddim_steps": int(args.ddim_steps),
        "n_pairs": n_total,
        "improvement_definition": "raw_mse_improvement = start_raw_delta_mse - final_raw_delta_mse",
        "improvement_eps": eps,
        "improved_gt_eps_n": n_improved,
        "improved_gt_eps_frac": float(n_improved / max(n_total, 1)),
        "worse_lt_minus_eps_n": n_worse,
        "worse_lt_minus_eps_frac": float(n_worse / max(n_total, 1)),
        "stable_abs_le_eps_n": n_stable,
        "stable_abs_le_eps_frac": float(n_stable / max(n_total, 1)),
        "positive_improvement_any_n": n_positive_any,
        "positive_improvement_any_frac": float(n_positive_any / max(n_total, 1)),
        "negative_improvement_any_n": n_negative_any,
        "negative_improvement_any_frac": float(n_negative_any / max(n_total, 1)),
        "start_raw_mse_mean": float(np.mean(start_vals)),
        "start_raw_mse_median": float(np.median(start_vals)),
        "final_raw_mse_mean": float(np.mean(final_vals)),
        "final_raw_mse_median": float(np.median(final_vals)),
        "improvement_mean": float(np.mean(improvements)),
        "improvement_median": float(np.median(improvements)),
        "improvement_p10": float(np.percentile(improvements, 10)),
        "improvement_p90": float(np.percentile(improvements, 90)),
        "improvement_max": float(np.max(improvements)),
        "improvement_min": float(np.min(improvements)),
    }
    args.out.mkdir(parents=True, exist_ok=True)
    _write_csv(final_rows, args.out / f"{args.split}_{args.sampler}_all_pair_improvements.csv")
    (args.out / f"{args.split}_{args.sampler}_improvement_summary.json").write_text(
        json.dumps(improvement_summary, indent=2),
        encoding="utf-8",
    )
    print("[improvement-summary]", json.dumps(improvement_summary, indent=2))

    if args.select_mode == "best_improvement":
        final_rows_sorted = sorted(final_rows, key=lambda r: r["raw_mse_improvement"], reverse=True)
    else:
        final_rows_sorted = sorted(final_rows, key=lambda r: r["final_raw_delta_mse"])
    selected = final_rows_sorted[int(np.clip(args.rank, 0, len(final_rows_sorted) - 1))]
    selected_idx = int(selected["pair_index"])
    print(
        f"[select] mode={args.select_mode} sampler={args.sampler} rank={args.rank} "
        f"pair={selected_idx} case={selected['case_num']} start={selected['start_raw_delta_mse']:.6e} "
        f"final={selected['final_raw_delta_mse']:.6e} improvement={selected['raw_mse_improvement']:.6e}"
    )

    selected_batch_start = int(selected["batch_start"])
    selected_batch_idx = indices[selected_batch_start : selected_batch_start + int(args.batch_size)]
    local_pos_arr = np.where(selected_batch_idx == selected_idx)[0]
    if local_pos_arr.size == 0:
        raise RuntimeError(f"selected pair {selected_idx} not found in reproduced batch starting at {selected_batch_start}")
    selected_local = int(local_pos_arr[0])
    batch = _batch_from_dataset(ds, selected_batch_idx, device)
    denoise_t, progress, mse_raw_2d, pred_raw_by_t = _run_sampler_batch(
        net,
        ddpm,
        batch,
        device,
        seed=int(selected["seed"]),
        sampler=args.sampler,
        ddim_steps=args.ddim_steps,
    )
    mse_raw = mse_raw_2d[:, selected_local]

    z_current = batch["z_current"][selected_local : selected_local + 1]
    true_raw = batch["delta"][selected_local : selected_local + 1] * ddpm.delta_std + ddpm.delta_mean
    target_decoded_xy = _decode_one(ae, z_current + true_raw, cfg)
    current_xy = _to_xy(renorm_airfoil(pairs["current_airfoils_np"][selected_idx]))
    target_xy = _to_xy(renorm_airfoil(pairs["next_airfoils_np"][selected_idx]))
    geometries = {}
    for t, pred_raw in pred_raw_by_t.items():
        geometries[int(t)] = _decode_one(ae, z_current + pred_raw[selected_local : selected_local + 1], cfg)

    ranking_name = "best_improvement" if args.select_mode == "best_improvement" else "lowest_final_raw_mse"
    _write_csv(final_rows_sorted[:100], args.out / f"{args.split}_{args.sampler}_{ranking_name}_top100.csv")
    curve_rows = [
        {
            "inference_index": int(i),
            "denoise_t": int(denoise_t[i]),
            "inference_progress": float(progress[i]),
            "raw_delta_mse": float(mse_raw[i]),
        }
        for i in range(len(denoise_t))
    ]
    _write_csv(curve_rows, args.out / f"{args.split}_selected_pair_mse_curve.csv")

    meta = {
        **selected,
        "rank": int(args.rank),
        "select_mode": args.select_mode,
        "sampler": args.sampler,
        "ddim_steps": int(args.ddim_steps),
        "timesteps": int(ddpm.timesteps),
        "checkpoint": str(args.checkpoint),
        "data_dir": str(args.data_dir),
        "seed": int(args.seed),
        "selected_seed": int(selected["seed"]),
        "selected_batch_start": int(selected_batch_start),
        "selected_local_index_in_batch": int(selected_local),
        "start_raw_mse": float(mse_raw[0]),
        "final_raw_mse": float(mse_raw[-1]),
        "raw_mse_improvement": float(mse_raw[0] - mse_raw[-1]),
    }
    png = args.out / f"{args.split}_{args.sampler}_{args.select_mode}_reverse_chain_case_rank{int(args.rank)}.png"
    plot_selected_case(
        out_png=png,
        denoise_t=denoise_t,
        progress=progress,
        mse_raw=mse_raw,
        geometries=geometries,
        current_xy=current_xy,
        target_xy=target_xy,
        target_decoded_xy=target_decoded_xy,
        meta=meta,
    )
    meta["png"] = str(png)
    meta["curve_csv"] = str(args.out / f"{args.split}_selected_pair_mse_curve.csv")
    meta["top100_csv"] = str(args.out / f"{args.split}_{args.sampler}_{ranking_name}_top100.csv")
    (args.out / f"{args.split}_{args.sampler}_{args.select_mode}_reverse_chain_case_summary.json").write_text(
        json.dumps(meta, indent=2),
        encoding="utf-8",
    )
    print(json.dumps(meta, indent=2))
    print(f"[done] wrote {png}")


if __name__ == "__main__":
    main()
