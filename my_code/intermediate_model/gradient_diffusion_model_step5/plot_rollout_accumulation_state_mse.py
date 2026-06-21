"""Plot current-to-final Model-B rollout latent MSE over the full test set.

For every test case this rolls autoregressively

    z_initial -> z_initial + delta_1 -> ... -> z_final

and compares each accumulated latent state to the true final latent state. This
shows how far the current rollout state is from the final target; for a perfect
rollout the curve ends at MSE=0 when progress reaches 1.

Example:
    cd /cluster/home/pdeboer/thesis/my_code/intermediate_model/gradient_diffusion_model_step5
    python -u plot_rollout_accumulation_state_mse.py --device cuda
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

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent))

from gradient_diffusion_model.diag_analyse import load_from_checkpoint
from gradient_diffusion_model.rollout import _case_order, _raw_grad, _step_rollout_order
from gradient_diffusion_model.utils import pick_device


THIS_DIR = Path(__file__).resolve().parent
DEFAULT_RUN_DIR = (
    THIS_DIR.parent
    / "dataefficiency"
    / "outputs"
    / "gradient_ddpm_cp128_x0_progress_logmag_bwd2grad_wavy_dir150_early075_n748"
)
LOCAL_AE_CHECKPOINT = THIS_DIR.parent / "wavy_ae" / "outputs" / "wavy_ae_cp128" / "wavy_ae_best.pt"
GRID = np.linspace(0.0, 1.0, 101, dtype=np.float64)
COLORS = {
    0.075: "#6f3fb3",
    0.0: "#e377c2",
}


def default_data_dir() -> str | None:
    local = Path("/Users/pierrickdeboer/Desktop/Bachelor Thesis/OptimizingDiffusionSciTech2024-main/data/biased_data")
    if local.exists():
        return str(local)
    return None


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


def write_csv(path: Path, rows: list[dict[str, Any]], fieldnames: list[str] | None = None) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    keys = fieldnames or list(rows[0].keys())
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=keys, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def resolve_device(name: str) -> torch.device:
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return pick_device(name)


def clip_label(value: float) -> str:
    return f"clip={value:g}"


def clip_color(value: float) -> str:
    for key, color in COLORS.items():
        if abs(float(value) - key) < 1e-12:
            return color
    return "#6f3fb3" if value > 0 else "#e377c2"


@torch.no_grad()
def rollout_state_rows(
    checkpoint: Path,
    device: torch.device,
    ddim_steps: int,
    delta_clip: float,
    data_dir: str | None = None,
    ae_checkpoint: str | None = None,
    max_cases: int | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    cfg, _ae, net, ddpm, stats, ds, pairs = load_from_checkpoint(
        str(checkpoint),
        device,
        data_dir=data_dir,
        ae_checkpoint=ae_checkpoint,
    )
    g_mean = torch.as_tensor(stats["g_mean"], dtype=torch.float32, device=device)
    g_std = torch.as_tensor(stats["g_std"], dtype=torch.float32, device=device)
    d_mean = torch.as_tensor(stats["d_mean"], dtype=torch.float32, device=device)
    d_std = torch.as_tensor(stats["d_std"], dtype=torch.float32, device=device)

    case_order = _case_order(pairs)
    case_nums = list(case_order)
    if max_cases is not None and int(max_cases) > 0:
        case_nums = case_nums[: int(max_cases)]

    slice_curr = np.asarray(pairs["slice_curr_np"], dtype=np.int64)
    slice_next = np.asarray(pairs["slice_next_np"], dtype=np.int64)
    rows: list[dict[str, Any]] = []

    for case_num in case_nums:
        idx_seq = _step_rollout_order(case_order[case_num], pairs, cfg)
        if len(idx_seq) == 0:
            continue

        first = int(idx_seq[0])
        z = torch.as_tensor(pairs["z_current"][first], dtype=torch.float32, device=device).unsqueeze(0)
        z_initial = z.clone()
        grad0_raw = torch.as_tensor(pairs["grad_z"][first], dtype=torch.float32, device=device).unsqueeze(0)
        z_prev = z - grad0_raw
        z_prev2 = z_prev.clone()
        zc, n_points = z.shape[1], z.shape[2]
        n_steps = int(len(idx_seq))
        last = int(idx_seq[-1])
        z_true_final = torch.as_tensor(pairs["z_next"][last], dtype=torch.float32, device=device).unsqueeze(0)
        initial_diff = z - z_true_final

        rows.append(
            {
                "case_num": int(case_num),
                "step_index": 0,
                "progress": 0.0,
                "slice_curr": int(slice_curr[first]),
                "slice_next": int(slice_curr[first]),
                "delta_clip": float(delta_clip),
                "current_to_final_mse": float(torch.mean(initial_diff**2).detach().cpu().item()),
                "current_to_final_l2": float(initial_diff.flatten(1).norm(dim=1).detach().cpu().item()),
            }
        )

        for pos, pair_idx in enumerate(idx_seq, start=1):
            pair_idx = int(pair_idx)
            item = ds[pair_idx]
            c = item["c"].to(device).unsqueeze(0)
            alpha = item["alpha"].to(device).unsqueeze(0)
            grad_norm = (_raw_grad(z, z_prev, z_prev2, cfg) - g_mean) / g_std
            delta_norm = ddpm.ddim_sample(
                net,
                (1, zc, n_points),
                grad_norm,
                z,
                c,
                alpha,
                num_steps=int(ddim_steps),
                z_initial=z_initial,
                z_from_initial=z - z_initial,
            )
            delta_pred = delta_norm * d_std + d_mean
            if delta_clip and delta_clip > 0.0:
                step_l2 = delta_pred.flatten(1).norm(dim=1)
                scale = torch.clamp(delta_clip / (step_l2 + 1e-9), max=1.0).view(-1, *([1] * (delta_pred.ndim - 1)))
                delta_pred = delta_pred * scale

            z_old = z
            z = z + delta_pred
            diff = z - z_true_final
            rows.append(
                {
                    "case_num": int(case_num),
                    "step_index": int(pos),
                    "progress": float(pos / max(n_steps, 1)),
                    "slice_curr": int(slice_curr[pair_idx]),
                    "slice_next": int(slice_next[pair_idx]),
                    "delta_clip": float(delta_clip),
                    "current_to_final_mse": float(torch.mean(diff**2).detach().cpu().item()),
                    "current_to_final_l2": float(diff.flatten(1).norm(dim=1).detach().cpu().item()),
                }
            )

            z_prev2 = z_prev
            z_prev = z_old

    meta = {
        "checkpoint": str(checkpoint),
        "n_cases": int(len(case_nums)),
        "n_rows": int(len(rows)),
        "ddim_steps": int(ddim_steps),
        "delta_clip": float(delta_clip),
        "metric": "current_to_final_mse = mean((z_rollout_accumulated_current - z_true_final)^2)",
    }
    return rows, meta


def aggregate_rows(rows: list[dict[str, Any]], clip: float) -> list[dict[str, Any]]:
    by_case: dict[int, list[dict[str, Any]]] = {}
    for row in rows:
        by_case.setdefault(int(row["case_num"]), []).append(row)
    curves = []
    for case_rows in by_case.values():
        case_rows = sorted(case_rows, key=lambda r: float(r["progress"]))
        x = np.asarray([float(r["progress"]) for r in case_rows], dtype=np.float64)
        y = np.asarray([float(r["current_to_final_mse"]) for r in case_rows], dtype=np.float64)
        keep = np.isfinite(x) & np.isfinite(y)
        x = x[keep]
        y = y[keep]
        if len(x) < 2:
            continue
        curves.append(np.interp(GRID, x, y))
    if not curves:
        return []
    arr = np.vstack(curves)
    out = []
    for i, progress in enumerate(GRID):
        vals = arr[:, i]
        out.append(
            {
                "delta_clip": float(clip),
                "progress": float(progress),
                "mean": float(np.mean(vals)),
                "std": float(np.std(vals)),
                "median": float(np.median(vals)),
                "p10": float(np.percentile(vals, 10)),
                "p90": float(np.percentile(vals, 90)),
                "n": int(vals.size),
            }
        )
    return out


def plot_accumulation(all_rows: list[dict[str, Any]], agg_rows: list[dict[str, Any]], out_png: Path) -> None:
    fig, ax = plt.subplots(figsize=(10.6, 5.8))
    clips = sorted({float(r["delta_clip"]) for r in all_rows}, reverse=True)
    for clip in clips:
        color = clip_color(clip)
        label = clip_label(clip)
        case_rows = [r for r in all_rows if abs(float(r["delta_clip"]) - clip) < 1e-12]
        by_case: dict[int, list[dict[str, Any]]] = {}
        for row in case_rows:
            by_case.setdefault(int(row["case_num"]), []).append(row)
        for rows in by_case.values():
            rows = sorted(rows, key=lambda r: float(r["progress"]))
            ax.plot(
                [float(r["progress"]) for r in rows],
                [float(r["current_to_final_mse"]) for r in rows],
                color=color,
                alpha=0.09,
                linewidth=0.8,
            )

        sub = [r for r in agg_rows if abs(float(r["delta_clip"]) - clip) < 1e-12]
        x = np.asarray([float(r["progress"]) for r in sub], dtype=np.float64)
        mean = np.asarray([float(r["mean"]) for r in sub], dtype=np.float64)
        std = np.asarray([float(r["std"]) for r in sub], dtype=np.float64)
        median = np.asarray([float(r["median"]) for r in sub], dtype=np.float64)
        ax.fill_between(x, np.maximum(mean - std, 0.0), mean + std, color=color, alpha=0.16, label=f"{label} mean +/- std")
        ax.plot(x, mean, color=color, linewidth=2.3, label=f"{label} mean")
        ax.plot(x, median, color=color, linewidth=1.4, linestyle="--", label=f"{label} median")

    ax.axhline(0.0, color="black", linewidth=1.0, linestyle="--", alpha=0.75, label="true final target (MSE=0)")
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 0.005)
    ax.set_xlabel("rollout trajectory progress (0 = z_initial, 1 = current final state)")
    ax.set_ylabel("MSE(current rollout latent, true final latent)")
    ax.set_title("Model B Step5: current-to-final rollout MSE over all test cases")
    ax.grid(alpha=0.24)
    ax.legend(loc="best", fontsize=8)
    fig.tight_layout()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=180)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", type=Path, default=DEFAULT_RUN_DIR)
    parser.add_argument("--checkpoint", type=Path, default=None)
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--ddim-steps", type=int, default=5)
    parser.add_argument("--clips", type=float, nargs="+", default=[0.075, 0.0])
    parser.add_argument("--max-cases", type=int, default=None)
    parser.add_argument("--data-dir", default=default_data_dir())
    parser.add_argument("--ae-checkpoint", default=str(LOCAL_AE_CHECKPOINT) if LOCAL_AE_CHECKPOINT.exists() else None)
    args = parser.parse_args()

    checkpoint = args.checkpoint or (args.run_dir / "best.pt")
    out = args.out or (args.run_dir / "diag_pipeline" / "rollout_accumulation")
    device = resolve_device(args.device)

    all_rows: list[dict[str, Any]] = []
    all_agg: list[dict[str, Any]] = []
    meta = {
        "checkpoint": str(checkpoint),
        "ddim_steps": int(args.ddim_steps),
        "clips": [float(v) for v in args.clips],
        "device": str(device),
        "data_dir": args.data_dir,
        "ae_checkpoint": args.ae_checkpoint,
        "definition": "Autoregressive latent rollout z_initial + predicted deltas; MSE at each progress is against the true final latent state.",
        "clip_note": "Use --clips 0.75 0.0 if the intended cap is 0.75; default uses the existing project rollout clip 0.075.",
    }
    for clip in args.clips:
        print(f"[rollout-accum] clip={clip:g} checkpoint={checkpoint}")
        rows, clip_meta = rollout_state_rows(
            checkpoint,
            device,
            args.ddim_steps,
            float(clip),
            data_dir=args.data_dir,
            ae_checkpoint=args.ae_checkpoint,
            max_cases=args.max_cases,
        )
        all_rows.extend(rows)
        agg = aggregate_rows(rows, float(clip))
        all_agg.extend(agg)
        meta[f"clip_{clip:g}"] = clip_meta

    out.mkdir(parents=True, exist_ok=True)
    write_csv(out / "test_rollout_current_to_final_mse_per_case_step.csv", all_rows)
    write_csv(out / "test_rollout_current_to_final_mse_progress.csv", all_agg)
    save_json(meta, out / "test_rollout_current_to_final_mse_summary.json")
    plot_accumulation(all_rows, all_agg, out / "test_rollout_current_to_final_mse_progress.png")
    print(f"[done] wrote {out}")


if __name__ == "__main__":
    main()
