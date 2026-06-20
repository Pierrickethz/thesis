"""Visualize Model-B one-step geometry predictions for selected test pairs.

For each selected pair this plots:
    current airfoil | decoded(z_current + predicted_delta) | original SLSQP next

The prediction is teacher-forced at a chosen diffusion inference progress:
the true normalized delta is noised with q_sample at timestep t, then the model
predicts x0/clean-delta from that noisy input.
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
from gradient_diffusion_model.metrics import renorm_airfoil
from gradient_diffusion_model.plotting import _decode_z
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


def _xy(points: np.ndarray) -> np.ndarray:
    arr = np.asarray(points, dtype=np.float32)
    if arr.ndim != 2:
        raise ValueError(f"Expected one airfoil, got {arr.shape}")
    if arr.shape[0] == 2:
        return arr
    if arr.shape[1] == 2:
        return arr.T
    raise ValueError(f"Expected shape (2,N) or (N,2), got {arr.shape}")


def decode_one(ae, z: torch.Tensor, cfg) -> np.ndarray:
    decoded = _decode_z(ae, z.unsqueeze(0) if z.ndim == 2 else z, cfg)[0]
    normed = renorm_airfoil(decoded)
    return _xy(normed if normed is not None else decoded)


def progress_to_t(ddpm, progress: float) -> int:
    # progress=0 means very noisy t=T-1, progress=1 means clean-ish t=0.
    t_int = int(round((1.0 - float(progress)) * (ddpm.timesteps - 1)))
    return int(np.clip(t_int, 0, ddpm.timesteps - 1))


def requested_t_to_actual(ddpm, denoise_t: int) -> int:
    return int(np.clip(int(denoise_t), 0, ddpm.timesteps - 1))


@torch.no_grad()
def predict_teacher_forced_delta(
    net,
    ddpm,
    item: dict,
    device: torch.device,
    progress: float,
    seed: int,
    denoise_t: int | None = None,
):
    torch.manual_seed(int(seed))
    true_norm = item["delta"].to(device).unsqueeze(0)
    z_current = item["z_current"].to(device).unsqueeze(0)
    z_initial = item["z_initial"].to(device).unsqueeze(0)
    z_from_initial = item["z_from_initial"].to(device).unsqueeze(0)
    grad = item["grad"].to(device).unsqueeze(0)
    c = item["c"].to(device).unsqueeze(0)
    alpha = item["alpha"].to(device).unsqueeze(0)

    t_int = requested_t_to_actual(ddpm, denoise_t) if denoise_t is not None else progress_to_t(ddpm, progress)
    t = torch.full((1,), t_int, device=device, dtype=torch.long)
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
    alpha_bar = ddpm.alpha_bars[t_int]
    pred_norm = ddpm._x0_from_out(out, x_t, alpha_bar)
    pred_raw = pred_norm * ddpm.delta_std + ddpm.delta_mean
    true_raw = true_norm * ddpm.delta_std + ddpm.delta_mean
    mse_norm = float(((pred_norm - true_norm) ** 2).mean().detach().cpu().item())
    mse_raw = float(((pred_raw - true_raw) ** 2).mean().detach().cpu().item())
    return pred_raw[0].detach(), true_raw[0].detach(), t_int, mse_norm, mse_raw


def plot_cases(case_rows: list[dict], out_png: Path) -> None:
    fig, axes = plt.subplots(len(case_rows), 3, figsize=(14, 3.8 * len(case_rows)), squeeze=False)
    titles = ["current", "current + predicted delta", "original true next"]
    for row_idx, row in enumerate(case_rows):
        curves = [row["current_xy"], row["pred_xy"], row["true_original_xy"]]
        for col, (ax, curve, title) in enumerate(zip(axes[row_idx], curves, titles)):
            ax.plot(curve[0], curve[1], color=["black", "#9467bd", "#2ca02c"][col], linewidth=1.8)
            if col == 1:
                ax.plot(
                    row["true_original_xy"][0],
                    row["true_original_xy"][1],
                    color="#2ca02c",
                    linewidth=1.0,
                    alpha=0.55,
                    linestyle="--",
                    label="original true",
                )
                ax.plot(
                    row["true_decoded_xy"][0],
                    row["true_decoded_xy"][1],
                    color="#111111",
                    linewidth=0.9,
                    alpha=0.45,
                    linestyle=":",
                    label="AE true",
                )
            ax.set_aspect("equal", adjustable="box")
            ax.grid(alpha=0.22)
            ax.set_title(title)
            ax.set_xticks([])
            ax.set_yticks([])
            if col == 0:
                ax.set_ylabel(
                    f"pair {row['pair_index']} | case {row['case_num']}\n"
                    f"slice {row['slice_curr']} -> {row['slice_next']}\n"
                    f"MSE norm={row['mse_norm']:.2e} raw={row['mse_raw']:.2e}",
                    fontsize=9,
                )
        axes[row_idx, 1].text(
            0.02,
            2.90,
            f"|dz| pred={row['pred_delta_l2']:.3f}\n"
            f"|dz| true={row['true_delta_l2']:.3f}\n"
            f"ratio={row['delta_l2_ratio']:.2f}\n"
            f"XY-MSE={row['xy_mse_pred_original']:.2e}\n"
            f"AE floor={row['xy_mse_ae_floor']:.2e}",
            transform=axes[row_idx, 1].transAxes,
            fontsize=7.5,
            va="top",
            clip_on=False,
            bbox={"facecolor": "white", "edgecolor": "0.75", "alpha": 0.84, "pad": 3},
        )
    fig.suptitle("Teacher-forced one-step geometry: predicted next vs original SLSQP next", fontsize=14)
    fig.tight_layout()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=180)
    plt.close(fig)


def write_csv(rows: list[dict], out_csv: Path) -> None:
    serializable = []
    for row in rows:
        serializable.append({k: v for k, v in row.items() if not k.endswith("_xy")})
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    with out_csv.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(serializable[0].keys()))
        writer.writeheader()
        writer.writerows(serializable)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--ae-checkpoint", type=Path, default=DEFAULT_AE_CHECKPOINT)
    parser.add_argument("--split", choices=["train", "val", "test"], default="test")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--pair-indices", type=int, nargs="*", default=[0, 400, 1200])
    parser.add_argument("--inference-progress", type=float, default=1.0)
    parser.add_argument(
        "--denoise-timesteps",
        type=int,
        nargs="*",
        default=None,
        help="Optional concrete DDPM t values to plot, e.g. 30 500 1000. Values are clipped to [0, T-1].",
    )
    parser.add_argument("--seed", type=int, default=123)
    parser.add_argument("--out", type=Path, default=THIS_DIR / "outputs" / "single_step_geometry")
    args = parser.parse_args()

    device = pick_device(args.device)
    cfg, ae, net, ddpm, stats = load_gradient_checkpoint(args.checkpoint, device, str(args.data_dir), str(args.ae_checkpoint))
    splits = load_raw_splits(cfg.data_dir)
    split_map = {"train": splits[0], "val": splits[1], "test": splits[2]}
    df, airfoils = split_map[args.split]
    pairs = prepare_split(df, airfoils, ae, cfg, device)
    ds = GradientTrajectoryDataset(pairs, stats=stats, use_progress_condition=getattr(cfg, "use_progress_condition", False))

    requested_timesteps = args.denoise_timesteps if args.denoise_timesteps else [None]
    written_summaries = []
    for requested_t in requested_timesteps:
        rows = []
        actual_t_for_plot = None
        progress_for_plot = float(args.inference_progress)
        if requested_t is not None:
            actual_t_for_plot = requested_t_to_actual(ddpm, requested_t)
            progress_for_plot = 1.0 - (actual_t_for_plot / max(float(ddpm.timesteps - 1), 1.0))

        for idx in args.pair_indices:
            pair_idx = int(np.clip(idx, 0, len(ds) - 1))
            item = ds[pair_idx]
            pred_raw, true_raw, denoise_t, mse_norm, mse_raw = predict_teacher_forced_delta(
                net,
                ddpm,
                item,
                device,
                progress=progress_for_plot,
                seed=args.seed + pair_idx + (0 if requested_t is None else int(requested_t)),
                denoise_t=requested_t,
            )
            z_current = item["z_current"].to(device)
            pred_xy = decode_one(ae, z_current + pred_raw, cfg)
            true_decoded_xy = decode_one(ae, z_current + true_raw, cfg)
            current_xy = _xy(renorm_airfoil(pairs["current_airfoils_np"][pair_idx]))
            true_original_xy = _xy(renorm_airfoil(pairs["next_airfoils_np"][pair_idx]))
            pred_delta_l2 = float(pred_raw.flatten().norm().detach().cpu().item())
            true_delta_l2 = float(true_raw.flatten().norm().detach().cpu().item())
            delta_l2_ratio = pred_delta_l2 / max(true_delta_l2, 1e-12)
            xy_mse_decoded = float(np.mean((pred_xy - true_decoded_xy) ** 2))
            xy_mse_original = float(np.mean((pred_xy - true_original_xy) ** 2))
            xy_mse_ae_floor = float(np.mean((true_decoded_xy - true_original_xy) ** 2))
            rows.append(
                {
                    "pair_index": pair_idx,
                    "case_num": int(pairs["case_nums_np"][pair_idx]),
                    "slice_curr": int(pairs["slice_curr_np"][pair_idx]),
                    "slice_next": int(pairs["slice_next_np"][pair_idx]),
                    "requested_denoise_t": None if requested_t is None else int(requested_t),
                    "inference_progress": float(progress_for_plot),
                    "denoise_t": int(denoise_t),
                    "mse_norm": mse_norm,
                    "mse_raw": mse_raw,
                    "pred_delta_l2": pred_delta_l2,
                    "true_delta_l2": true_delta_l2,
                    "delta_l2_ratio": delta_l2_ratio,
                    "xy_mse_pred_true_decoded": xy_mse_decoded,
                    "xy_mse_pred_original": xy_mse_original,
                    "xy_mse_ae_floor": xy_mse_ae_floor,
                    "xy_mse_model_residual": xy_mse_original - xy_mse_ae_floor,
                    "current_xy": current_xy,
                    "pred_xy": pred_xy,
                    "true_decoded_xy": true_decoded_xy,
                    "true_original_xy": true_original_xy,
                }
            )

        args.out.mkdir(parents=True, exist_ok=True)
        if requested_t is None:
            stem = f"{args.split}_single_step_geometry_progress{args.inference_progress:.2f}"
        else:
            stem = f"{args.split}_single_step_geometry_t{int(actual_t_for_plot):04d}"
            if int(requested_t) != int(actual_t_for_plot):
                stem += f"_requested{int(requested_t):04d}"
        plot_cases(rows, args.out / f"{stem}.png")
        write_csv(rows, args.out / f"{stem}.csv")
        summary = {
            "split": args.split,
            "pair_indices": [int(r["pair_index"]) for r in rows],
            "case_nums": [int(r["case_num"]) for r in rows],
            "requested_denoise_t": None if requested_t is None else int(requested_t),
            "inference_progress": float(progress_for_plot),
            "denoise_t": int(rows[0]["denoise_t"]) if rows else None,
            "mean_mse_norm": float(np.mean([r["mse_norm"] for r in rows])),
            "mean_mse_raw": float(np.mean([r["mse_raw"] for r in rows])),
            "mean_pred_delta_l2": float(np.mean([r["pred_delta_l2"] for r in rows])),
            "mean_true_delta_l2": float(np.mean([r["true_delta_l2"] for r in rows])),
            "mean_delta_l2_ratio": float(np.mean([r["delta_l2_ratio"] for r in rows])),
            "mean_xy_mse_pred_true_decoded": float(np.mean([r["xy_mse_pred_true_decoded"] for r in rows])),
            "mean_xy_mse_pred_original": float(np.mean([r["xy_mse_pred_original"] for r in rows])),
            "mean_xy_mse_ae_floor": float(np.mean([r["xy_mse_ae_floor"] for r in rows])),
            "mean_xy_mse_model_residual": float(np.mean([r["xy_mse_model_residual"] for r in rows])),
            "out": str(args.out),
            "png": str(args.out / f"{stem}.png"),
            "csv": str(args.out / f"{stem}.csv"),
        }
        summary_path = args.out / f"{stem}_summary.json"
        summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        written_summaries.append(summary)
        print(json.dumps(summary, indent=2))

    if len(written_summaries) > 1:
        (args.out / f"{args.split}_single_step_geometry_multi_t_summary.json").write_text(
            json.dumps(written_summaries, indent=2),
            encoding="utf-8",
        )


if __name__ == "__main__":
    main()
