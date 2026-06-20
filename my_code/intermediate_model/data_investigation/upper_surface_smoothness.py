"""Compare upper-surface smoothness over a training trajectory.

This diagnostic tests the suspicion that the vanilla gradient diffusion rollout
smooths away upper-surface waviness in the second half of a trajectory.

Example:
    python upper_surface_smoothness.py \
        --checkpoint ../other/gradient_diffusion_model/outputs/gradient_ddpm_frac100/best.pt \
        --data-dir /path/to/biased_data \
        --split train \
        --case-index 0 \
        --out outputs/vanilla_train_case0
"""
from __future__ import annotations

import argparse
import dataclasses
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
GRADIENT_REPO = Path(
    os.environ.get(
        "DATA_INVESTIGATION_GRADIENT_REPO",
        str(THIS_DIR.parent / "other" / "gradient_diffusion_model"),
    )
)
if str(GRADIENT_REPO) not in sys.path:
    sys.path.insert(0, str(GRADIENT_REPO))

from gradient_diffusion_model.config import Config
from gradient_diffusion_model.dataset import GradientTrajectoryDataset, load_raw_splits
from gradient_diffusion_model.diffusion import DDPM
from gradient_diffusion_model.metrics import renorm_airfoil
from gradient_diffusion_model.plotting import _decode_z
from gradient_diffusion_model.rollout import _case_order, rollout_case
from gradient_diffusion_model.train import load_ae, prepare_split
from gradient_diffusion_model.unet import SimpleGradientUNet1D
from gradient_diffusion_model.utils import pick_device


def _as_xy(points: np.ndarray) -> np.ndarray:
    arr = np.asarray(points, dtype=np.float32)
    if arr.ndim != 2:
        raise ValueError(f"Expected one airfoil with shape (2,N) or (N,2), got {arr.shape}")
    if arr.shape[0] == 2:
        return arr
    if arr.shape[1] == 2:
        return arr.T
    raise ValueError(f"Expected one airfoil with shape (2,N) or (N,2), got {arr.shape}")


def _normalize_chord(xy: np.ndarray) -> np.ndarray:
    xy = _as_xy(xy).astype(np.float32, copy=True)
    xmin = float(np.min(xy[0]))
    chord = float(np.max(xy[0]) - xmin)
    if chord <= 1e-8:
        return xy
    xy[0] = (xy[0] - xmin) / chord
    xy[1] = xy[1] / chord
    return xy


def upper_surface_segment(points: np.ndarray, x_lo: float, x_hi: float) -> np.ndarray:
    """Return the upper contour segment in normalized x range [x_lo, x_hi].

    The stored loops are usually ordered around the airfoil. To stay robust, split
    the loop at leading/trailing edge extrema and keep the side with larger mean y
    in the requested x-window.
    """
    xy = _normalize_chord(points)
    n = xy.shape[1]
    le = int(np.argmin(xy[0]))
    te = int(np.argmax(xy[0]))

    if le <= te:
        side_a = xy[:, le : te + 1]
        side_b = np.concatenate([xy[:, te:], xy[:, : le + 1]], axis=1)
    else:
        side_a = xy[:, te : le + 1]
        side_b = np.concatenate([xy[:, le:], xy[:, : te + 1]], axis=1)

    candidates = []
    for side in (side_a, side_b):
        mask = (side[0] >= x_lo) & (side[0] <= x_hi)
        if int(mask.sum()) >= 4:
            candidates.append(side[:, mask])
    if not candidates:
        mask = (xy[0] >= x_lo) & (xy[0] <= x_hi)
        if int(mask.sum()) < 4:
            raise ValueError(f"Too few points in x range [{x_lo}, {x_hi}]")
        return xy[:, mask]

    candidates.sort(key=lambda seg: float(np.mean(seg[1])), reverse=True)
    return candidates[0]


def resample_segment_by_x(segment: np.ndarray, n: int = 80) -> np.ndarray:
    seg = _as_xy(segment)
    order = np.argsort(seg[0])
    x = seg[0, order]
    y = seg[1, order]
    keep = np.concatenate([[True], np.diff(x) > 1e-6])
    x = x[keep]
    y = y[keep]
    if len(x) < 4:
        raise ValueError("Too few unique x points to resample upper surface")
    grid = np.linspace(float(x.min()), float(x.max()), int(n), dtype=np.float32)
    y_grid = np.interp(grid, x, y).astype(np.float32)
    return np.vstack([grid, y_grid]).astype(np.float32)


def smoothness_metrics(points: np.ndarray, x_lo: float, x_hi: float, n_resample: int) -> dict:
    segment = upper_surface_segment(points, x_lo=x_lo, x_hi=x_hi)
    resampled = resample_segment_by_x(segment, n=n_resample)
    d2_xy = resampled[:, 2:] - 2.0 * resampled[:, 1:-1] + resampled[:, :-2]
    d2_xy_norm = np.linalg.norm(d2_xy, axis=0)
    dy_dx = np.gradient(resampled[1], resampled[0])
    d2y_dx2 = np.gradient(dy_dx, resampled[0])
    return {
        "second_diff_l2_mean": float(np.mean(d2_xy_norm)),
        "second_diff_l2_rms": float(np.sqrt(np.mean(d2_xy_norm**2))),
        "d2y_dx2_l2_rms": float(np.sqrt(np.mean(d2y_dx2**2))),
        "segment_points": int(segment.shape[1]),
    }


def _decode_latents(ae, latents: list[torch.Tensor], cfg: Config) -> np.ndarray:
    curves = []
    for z in latents:
        xy = renorm_airfoil(_decode_z(ae, z, cfg)[0])
        if xy is None:
            raise RuntimeError("Decoded rollout airfoil could not be renormalized")
        curves.append(xy.astype(np.float32))
    return np.asarray(curves, dtype=np.float32)


def _decode_latent_tensor(ae, z_tensor: torch.Tensor, cfg: Config, batch_size: int = 64) -> np.ndarray:
    curves = []
    for i in range(0, int(z_tensor.shape[0]), int(batch_size)):
        decoded = _decode_z(ae, z_tensor[i : i + batch_size], cfg)
        for xy in decoded:
            normed = renorm_airfoil(xy)
            if normed is None:
                normed = _as_xy(xy)
            curves.append(normed.astype(np.float32))
    return np.asarray(curves, dtype=np.float32)


def _trajectory_xy(pairs: dict, idx_seq: np.ndarray) -> np.ndarray:
    by_slice = {}
    for pair_idx in idx_seq:
        i = int(pair_idx)
        by_slice[int(pairs["slice_curr_np"][i])] = pairs["current_airfoils_np"][i]
        by_slice[int(pairs["slice_next_np"][i])] = pairs["next_airfoils_np"][i]
    curves = [by_slice[k] for k in sorted(by_slice)]
    out = []
    for xy in curves:
        normalized = renorm_airfoil(xy)
        out.append(_as_xy(normalized if normalized is not None else xy))
    return np.asarray(out, dtype=np.float32)


def _series(curves: np.ndarray, label: str, x_lo: float, x_hi: float, n_resample: int) -> list[dict]:
    rows = []
    denom = max(len(curves) - 1, 1)
    for i, xy in enumerate(curves):
        metrics = smoothness_metrics(xy, x_lo=x_lo, x_hi=x_hi, n_resample=n_resample)
        rows.append(
            {
                "source": label,
                "step": int(i),
                "progress": float(i / denom),
                **metrics,
            }
        )
    return rows


def _pick_case(order: dict[int, np.ndarray], case_num: int | None, case_index: int) -> tuple[int, np.ndarray]:
    cases = sorted(order)
    if not cases:
        raise RuntimeError("No cases available in selected split")
    if case_num is None:
        case_num = cases[int(np.clip(case_index, 0, len(cases) - 1))]
    if int(case_num) not in order:
        raise ValueError(f"case {case_num} not found; available range includes {cases[:5]} ... {cases[-5:]}")
    return int(case_num), order[int(case_num)]


def _save_csv(rows: list[dict], path: Path) -> None:
    import csv

    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(rows[0].keys())
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _state_dict_from_checkpoint(path: str | Path) -> dict:
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    if isinstance(ckpt, dict) and "model_state_dict" in ckpt:
        return ckpt["model_state_dict"]
    if isinstance(ckpt, dict) and "state_dict" in ckpt:
        return ckpt["state_dict"]
    if isinstance(ckpt, dict):
        return ckpt
    raise ValueError(f"Cannot infer AE state_dict from {path}")


def _infer_mlp_layers(state: dict, prefix: str, final_out: int) -> tuple[int, ...] | None:
    layers = []
    idx = 0
    while f"{prefix}.{idx}.weight" in state:
        out_features = int(state[f"{prefix}.{idx}.weight"].shape[0])
        if out_features == final_out:
            return tuple(layers)
        layers.append(out_features)
        idx += 2
    return None


def apply_ae_architecture_hints(cfg: Config, ae_checkpoint: str | None) -> None:
    if not ae_checkpoint:
        return
    state = _state_dict_from_checkpoint(ae_checkpoint)
    n_cp = int(getattr(cfg, "n_control_points", 32))
    cp_layers = _infer_mlp_layers(state, "cp_encoder", 2 * n_cp - 4)
    w_layers = _infer_mlp_layers(state, "w_encoder", n_cp - 2)
    if cp_layers:
        cfg.cp_layers = cp_layers
    if w_layers:
        cfg.w_layers = w_layers


def load_gradient_checkpoint(checkpoint: str | Path, device, data_dir: str | None, ae_checkpoint: str | None):
    ckpt = torch.load(checkpoint, map_location=device, weights_only=False)
    default_cfg = Config()
    cfg_payload = {**default_cfg.__dict__, **ckpt.get("config", {})}
    if dataclasses.is_dataclass(default_cfg):
        valid = {field.name for field in dataclasses.fields(default_cfg)}
        cfg_payload = {k: v for k, v in cfg_payload.items() if k in valid}
    cfg = Config(**cfg_payload)
    if data_dir:
        cfg.data_dir = data_dir
    if ae_checkpoint:
        cfg.ae_checkpoint = ae_checkpoint
    cfg.device = str(device)
    apply_ae_architecture_hints(cfg, cfg.ae_checkpoint)

    ae = load_ae(cfg, device)
    z_channels, n_points = ckpt["z_shape"]
    net = SimpleGradientUNet1D(
        z_channels,
        n_points,
        cfg.cond_dim,
        cfg.alpha_dim,
        cfg.base_channels,
        cfg.time_dim,
        self_condition=getattr(cfg, "self_condition", False),
        use_z_initial_condition=getattr(cfg, "use_z_initial_condition", False),
        use_z_from_initial_condition=getattr(cfg, "use_z_from_initial_condition", False),
    ).to(device)
    net.load_state_dict(ckpt["model_state_dict"])
    net.eval()
    stats = ckpt["stats"]
    ddpm = DDPM(
        cfg.timesteps,
        cfg.beta_start,
        cfg.beta_end,
        device=device,
        prediction_type=getattr(cfg, "prediction_type", "epsilon"),
        delta_mean=stats["d_mean"],
        delta_std=stats["d_std"],
        grad_mean=stats.get("g_mean"),
        grad_std=stats.get("g_std"),
        direction_loss_weight=getattr(cfg, "direction_loss_weight", 0.0),
        direction_loss_progress_max=getattr(cfg, "direction_loss_progress_max", None),
        direction_loss_delta_waviness_positive_only=getattr(cfg, "direction_loss_delta_waviness_positive_only", False),
        direction_vector_loss_weight=getattr(cfg, "direction_vector_loss_weight", 0.0),
        direction_vector_loss_progress_max=getattr(cfg, "direction_vector_loss_progress_max", None),
        self_condition=getattr(cfg, "self_condition", False),
        self_condition_prob=getattr(cfg, "self_condition_prob", 0.5),
        log_mag_loss_weight=getattr(cfg, "log_mag_loss_weight", 0.0),
        delta_l2_weight_power=getattr(cfg, "delta_l2_weight_power", 0.0),
        delta_l2_weight_progress_max=getattr(cfg, "delta_l2_weight_progress_max", None),
        delta_l2_weight_clip=getattr(cfg, "delta_l2_weight_clip", (1.0, 6.0)),
        state_aug_prob=getattr(cfg, "state_aug_prob", 0.0),
        state_aug_std=getattr(cfg, "state_aug_std", 0.0),
        state_aug_progress_max=getattr(cfg, "state_aug_progress_max", None),
    )
    return cfg, ae, net, ddpm, stats


@torch.no_grad()
def dense_ddpm_x0_chain(
    net,
    ddpm,
    ds,
    pair_idx: int,
    stats: dict,
    device,
    seed: int,
) -> tuple[torch.Tensor, np.ndarray]:
    """Record the clean next-state estimate at every ancestral DDPM step."""
    torch.manual_seed(int(seed))
    item = ds[int(pair_idx)]
    z_current = item["z_current"].to(device).unsqueeze(0)
    z_initial = item["z_initial"].to(device).unsqueeze(0)
    z_from_initial = item["z_from_initial"].to(device).unsqueeze(0)
    grad = item["grad"].to(device).unsqueeze(0)
    c = item["c"].to(device).unsqueeze(0)
    alpha = item["alpha"].to(device).unsqueeze(0)

    d_mean = torch.as_tensor(stats["d_mean"], dtype=torch.float32, device=device)
    d_std = torch.as_tensor(stats["d_std"], dtype=torch.float32, device=device)
    shape = tuple(z_current.shape)
    x = torch.randn(shape, device=device)

    z_estimates = []
    denoise_steps = []
    for i in reversed(range(ddpm.timesteps)):
        t = torch.full((shape[0],), i, device=device, dtype=torch.long)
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
        x0_norm = ddpm._x0_from_out(out, x, alpha_bar)
        delta = x0_norm * d_std + d_mean
        z_estimates.append((z_current + delta).detach().cpu()[0])
        denoise_steps.append(i)

        beta = ddpm.betas[i]
        alpha_i = ddpm.alphas[i]
        eps = ddpm._eps_from_out(out, x, alpha_bar)
        x = (1.0 / torch.sqrt(alpha_i)) * (x - (beta / torch.sqrt(1.0 - alpha_bar)) * eps)
        if i > 0:
            x = x + torch.sqrt(beta) * torch.randn_like(x)

    return torch.stack(z_estimates, dim=0), np.asarray(denoise_steps, dtype=np.int64)


def _dense_series(
    curves: np.ndarray,
    denoise_steps: np.ndarray,
    label: str,
    x_lo: float,
    x_hi: float,
    n_resample: int,
) -> list[dict]:
    rows = []
    denom = max(len(curves) - 1, 1)
    max_step = max(int(np.max(denoise_steps)), 1) if len(denoise_steps) else 1
    for i, xy in enumerate(curves):
        metrics = smoothness_metrics(xy, x_lo=x_lo, x_hi=x_hi, n_resample=n_resample)
        t = int(denoise_steps[i])
        rows.append(
            {
                "source": label,
                "inference_index": int(i),
                "denoise_t": t,
                "inference_progress": float(i / denom),
                "noise_remaining": float(t / max_step),
                **metrics,
            }
        )
    return rows


def plot_dense_metric(
    dense_rows: list[dict],
    training_rows: list[dict],
    out_png: Path,
    metric: str,
    transition_progress: float,
) -> None:
    fig, ax = plt.subplots(figsize=(10, 4.8))
    x_dense = [r["inference_progress"] for r in dense_rows]
    y_dense = [r[metric] for r in dense_rows]
    ax.plot(x_dense, y_dense, color="tab:purple", linewidth=1.2, label="1000 DDPM inference steps")

    x_train = [r["progress"] for r in training_rows]
    y_train = [r[metric] for r in training_rows]
    ax.scatter(x_train, y_train, color="black", s=28, label="all SLSQP training states", zorder=3)
    ax.plot(x_train, y_train, color="black", linewidth=0.9, alpha=0.35)
    ax.axvline(transition_progress, color="tab:purple", linestyle="--", linewidth=1.0, alpha=0.65)
    ax.set_xlabel("DDPM inference progress / SLSQP trajectory progress")
    ax.set_ylabel(metric)
    ax.set_title("Dense DDPM denoising chain vs full training trajectory")
    ax.grid(alpha=0.25)
    ax.legend()
    fig.tight_layout()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=180)
    plt.close(fig)


def plot_dense_metric_same_plot(
    dense_rows: list[dict],
    training_rows: list[dict],
    out_png: Path,
    metric: str,
    case_num: int,
    transition_progress: float,
) -> None:
    fig, ax = plt.subplots(figsize=(10, 4.8))
    x_dense = [r["inference_progress"] for r in dense_rows]
    y_dense = [r[metric] for r in dense_rows]
    ax.plot(
        x_dense,
        y_dense,
        color="tab:purple",
        linewidth=1.25,
        alpha=0.88,
        label="DDPM: 1000 inference steps",
    )

    x_train = [r["progress"] for r in training_rows]
    y_train = [r[metric] for r in training_rows]
    ax.plot(
        x_train,
        y_train,
        color="black",
        linewidth=1.0,
        alpha=0.55,
        label="SLSQP: all stored training states",
    )
    ax.scatter(
        x_train,
        y_train,
        color="black",
        s=28,
        zorder=4,
    )
    ax.axvline(0.5, color="0.55", linestyle="--", linewidth=1.0, label="50% trajectory")
    ax.axvline(transition_progress, color="tab:purple", linestyle=":", linewidth=1.2, label="dense transition")
    ax.set_xlabel("progress: DDPM inference chain / SLSQP trajectory")
    ax.set_ylabel(metric)
    ax.set_title(f"Case {case_num}: dense DDPM chain and SLSQP training data")
    ax.grid(alpha=0.25)
    ax.legend()
    fig.tight_layout()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=180)
    plt.close(fig)


def plot_dense_airfoils(
    dense_curves: np.ndarray,
    true_curves: np.ndarray,
    out_png: Path,
    x_lo: float,
    x_hi: float,
    n_snapshots: int,
) -> None:
    idxs = np.unique(np.linspace(0, len(dense_curves) - 1, min(n_snapshots, len(dense_curves))).round().astype(int))
    ncols = len(idxs)
    fig, axes = plt.subplots(1, ncols, figsize=(2.5 * ncols, 2.4), squeeze=False)
    for ax, idx in zip(axes.ravel(), idxs):
        pred = _normalize_chord(dense_curves[int(idx)])
        ax.plot(pred[0], pred[1], color="tab:purple", linewidth=1.3, label="DDPM x0 estimate")
        for j in np.linspace(0, len(true_curves) - 1, min(6, len(true_curves))).round().astype(int):
            tru = _normalize_chord(true_curves[int(j)])
            ax.plot(tru[0], tru[1], color="black", linewidth=0.8, alpha=0.25)
        ax.axvspan(x_lo, x_hi, color="gold", alpha=0.16, linewidth=0)
        ax.set_aspect("equal", adjustable="box")
        ax.set_xlim(-0.03, 1.03)
        ax.set_ylim(-0.18, 0.20)
        ax.set_title(f"{idx / max(len(dense_curves) - 1, 1):.0%}")
        ax.axis("off")
    axes.ravel()[0].legend(fontsize=8, loc="upper left")
    fig.tight_layout()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=180)
    plt.close(fig)


def plot_metric(rows: list[dict], out_png: Path, metric: str) -> None:
    fig, ax = plt.subplots(figsize=(8, 4.5))
    for label, color in (("vanilla_ddpm_rollout", "tab:purple"), ("slsqp_training_data", "black")):
        subset = [r for r in rows if r["source"] == label]
        x = [r["progress"] for r in subset]
        y = [r[metric] for r in subset]
        ax.plot(x, y, marker="o", linewidth=1.8, markersize=3.5, label=label, color=color)
    ax.axvline(0.5, color="0.55", linestyle="--", linewidth=1.0)
    ax.set_xlabel("trajectory progress")
    ax.set_ylabel(metric)
    ax.set_title("Upper-middle surface second derivative norm over rollout")
    ax.grid(alpha=0.25)
    ax.legend()
    fig.tight_layout()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=180)
    plt.close(fig)


def plot_airfoils(
    true_curves: np.ndarray,
    pred_curves: np.ndarray,
    out_png: Path,
    x_lo: float,
    x_hi: float,
    n_snapshots: int,
) -> None:
    ncols = min(int(n_snapshots), max(len(true_curves), len(pred_curves)))
    progress_values = np.linspace(0.0, 1.0, ncols)
    fig, axes = plt.subplots(1, ncols, figsize=(2.5 * ncols, 2.4), squeeze=False)
    for ax, progress in zip(axes.ravel(), progress_values):
        true_idx = int(round(progress * max(len(true_curves) - 1, 0)))
        pred_idx = int(round(progress * max(len(pred_curves) - 1, 0)))
        tru = _normalize_chord(true_curves[true_idx])
        pred = _normalize_chord(pred_curves[pred_idx])
        ax.plot(tru[0], tru[1], color="black", linewidth=1.5, label="SLSQP")
        ax.plot(pred[0], pred[1], color="tab:purple", linewidth=1.3, label="DDPM")
        ax.axvspan(x_lo, x_hi, color="gold", alpha=0.16, linewidth=0)
        ax.set_aspect("equal", adjustable="box")
        ax.set_xlim(-0.03, 1.03)
        ax.set_ylim(-0.18, 0.20)
        ax.set_title(f"{progress:.0%}")
        ax.axis("off")
    axes.ravel()[0].legend(fontsize=8, loc="upper left")
    fig.tight_layout()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=180)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True, help="Vanilla gradient DDPM checkpoint, e.g. outputs/gradient_ddpm_frac100/best.pt")
    parser.add_argument("--data-dir", default=None, help="Directory containing train_test_val.pkl and train_test_val_airfoils.pkl")
    parser.add_argument("--ae-checkpoint", default=None, help="Override AE checkpoint if the DDM checkpoint contains a stale cluster path")
    parser.add_argument("--split", choices=["train", "val", "test"], default="train")
    parser.add_argument("--case-num", type=int, default=None)
    parser.add_argument("--case-index", type=int, default=0)
    parser.add_argument("--x-lo", type=float, default=0.35)
    parser.add_argument("--x-hi", type=float, default=0.75)
    parser.add_argument("--n-resample", type=int, default=80)
    parser.add_argument("--ddim-steps", type=int, default=5)
    parser.add_argument("--delta-clip", type=float, default=0.0, help="0.0 = pure/vanilla rollout; use 0.075 to match clipped diagnostics")
    parser.add_argument("--dense-ddpm", action="store_true", help="Also record all ancestral DDPM inference steps for one selected trajectory transition")
    parser.add_argument("--dense-transition-index", type=int, default=-1, help="-1 = last transition, 0 = first transition, etc.")
    parser.add_argument("--dense-seed", type=int, default=123)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--out", default=str(THIS_DIR / "outputs" / "upper_surface_smoothness"))
    parser.add_argument("--n-snapshots", type=int, default=6)
    args = parser.parse_args()

    device = pick_device(args.device)
    cfg, ae, net, ddpm, stats = load_gradient_checkpoint(args.checkpoint, device, args.data_dir, args.ae_checkpoint)
    splits = load_raw_splits(cfg.data_dir)
    split_map = {"train": splits[0], "val": splits[1], "test": splits[2]}
    df, airfoils = split_map[args.split]
    pairs = prepare_split(df, airfoils, ae, cfg, device)
    ds = GradientTrajectoryDataset(pairs, stats=stats, use_progress_condition=getattr(cfg, "use_progress_condition", False))
    order = _case_order(pairs)
    case_num, idx_seq = _pick_case(order, args.case_num, args.case_index)

    latents, _ = rollout_case(
        ae,
        net,
        ddpm,
        idx_seq,
        pairs,
        ds,
        stats,
        cfg,
        device,
        ddim_steps=args.ddim_steps,
        delta_clip=args.delta_clip,
    )
    pred_curves = _decode_latents(ae, latents, cfg)
    true_curves = _trajectory_xy(pairs, idx_seq)

    rows = []
    rows.extend(_series(pred_curves, "vanilla_ddpm_rollout", args.x_lo, args.x_hi, args.n_resample))
    rows.extend(_series(true_curves, "slsqp_training_data", args.x_lo, args.x_hi, args.n_resample))

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    _save_csv(rows, out / "upper_surface_smoothness.csv")
    plot_metric(rows, out / "second_diff_l2_rms_over_progress.png", "second_diff_l2_rms")
    plot_metric(rows, out / "d2y_dx2_l2_rms_over_progress.png", "d2y_dx2_l2_rms")
    plot_airfoils(true_curves, pred_curves, out / "airfoil_snapshots_upper_region.png", args.x_lo, args.x_hi, args.n_snapshots)

    dense_summary = None
    if args.dense_ddpm:
        transition_pos = int(args.dense_transition_index)
        if transition_pos < 0:
            transition_pos = len(idx_seq) + transition_pos
        transition_pos = int(np.clip(transition_pos, 0, len(idx_seq) - 1))
        pair_idx = int(idx_seq[transition_pos])
        z_chain, denoise_steps = dense_ddpm_x0_chain(
            net,
            ddpm,
            ds,
            pair_idx=pair_idx,
            stats=stats,
            device=device,
            seed=args.dense_seed,
        )
        dense_curves = _decode_latent_tensor(ae, z_chain, cfg, batch_size=64)
        dense_rows = _dense_series(
            dense_curves,
            denoise_steps,
            "vanilla_ddpm_1000_inference_steps",
            args.x_lo,
            args.x_hi,
            args.n_resample,
        )
        _save_csv(dense_rows, out / "dense_ddpm_inference_steps.csv")
        training_rows = [r for r in rows if r["source"] == "slsqp_training_data"]
        transition_progress = float(transition_pos / max(len(idx_seq), 1))
        plot_dense_metric(
            dense_rows,
            training_rows,
            out / "dense_ddpm_d2y_dx2_l2_rms_vs_training.png",
            "d2y_dx2_l2_rms",
            transition_progress,
        )
        plot_dense_metric_same_plot(
            dense_rows,
            training_rows,
            out / "same_plot_dense_ddpm_and_slsqp_d2y_dx2_l2_rms.png",
            "d2y_dx2_l2_rms",
            case_num,
            transition_progress,
        )
        plot_dense_metric(
            dense_rows,
            training_rows,
            out / "dense_ddpm_second_diff_l2_rms_vs_training.png",
            "second_diff_l2_rms",
            transition_progress,
        )
        plot_dense_metric_same_plot(
            dense_rows,
            training_rows,
            out / "same_plot_dense_ddpm_and_slsqp_second_diff_l2_rms.png",
            "second_diff_l2_rms",
            case_num,
            transition_progress,
        )
        plot_dense_airfoils(
            dense_curves,
            true_curves,
            out / "dense_ddpm_airfoil_snapshots.png",
            args.x_lo,
            args.x_hi,
            args.n_snapshots,
        )
        dense_summary = {
            "transition_index": int(transition_pos),
            "pair_idx": int(pair_idx),
            "pair_slice_curr": int(pairs["slice_curr_np"][pair_idx]),
            "pair_slice_next": int(pairs["slice_next_np"][pair_idx]),
            "n_inference_steps": int(len(dense_rows)),
            "seed": int(args.dense_seed),
            "outputs": {
                "csv": "dense_ddpm_inference_steps.csv",
                "d2y_plot": "dense_ddpm_d2y_dx2_l2_rms_vs_training.png",
                "same_plot_d2y": "same_plot_dense_ddpm_and_slsqp_d2y_dx2_l2_rms.png",
                "second_diff_plot": "dense_ddpm_second_diff_l2_rms_vs_training.png",
                "same_plot_second_diff": "same_plot_dense_ddpm_and_slsqp_second_diff_l2_rms.png",
                "snapshots": "dense_ddpm_airfoil_snapshots.png",
            },
        }

    summary = {
        "checkpoint": str(Path(args.checkpoint).resolve()),
        "ae_checkpoint": str(Path(cfg.ae_checkpoint).resolve()) if cfg.ae_checkpoint else None,
        "data_dir": str(Path(cfg.data_dir).resolve()),
        "split": args.split,
        "case_num": int(case_num),
        "n_steps": int(len(idx_seq)),
        "x_range": [float(args.x_lo), float(args.x_hi)],
        "ddim_steps": int(args.ddim_steps),
        "delta_clip": float(args.delta_clip),
        "outputs": {
            "csv": "upper_surface_smoothness.csv",
            "second_diff_plot": "second_diff_l2_rms_over_progress.png",
            "d2y_plot": "d2y_dx2_l2_rms_over_progress.png",
            "snapshots": "airfoil_snapshots_upper_region.png",
        },
        "dense_ddpm": dense_summary,
    }
    with (out / "summary.json").open("w") as f:
        json.dump(summary, f, indent=2)
    print(f"Saved upper-surface smoothness diagnosis to {out}")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
