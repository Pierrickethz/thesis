"""Plot current-to-final Model-B rollout decoded XY MSE over the full test set.

For every test case this rolls autoregressively

    z_initial -> z_initial + delta_1 -> ... -> z_final

decodes each accumulated latent state, and compares the current generated
airfoil to the true final airfoil. This shows how far the current rollout state
is from the final target in the same decoded XY space used by the data-ablation
metrics; for a perfect rollout the curve ends at MSE=0 when progress reaches 1.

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
from gradient_diffusion_model.metrics import renorm_airfoil
from gradient_diffusion_model.plotting import _decode_z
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


def decoded_xy_mse_to_final(ae, z: torch.Tensor, true_final_xy: np.ndarray, cfg) -> float:
    gen = renorm_airfoil(_decode_z(ae, z, cfg)[0])
    tru = renorm_airfoil(true_final_xy)
    if gen is None or tru is None or gen.shape != tru.shape:
        return float("nan")
    return float(np.mean((gen - tru) ** 2))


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
    cfg, ae, net, ddpm, stats, ds, pairs = load_from_checkpoint(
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
        true_final_xy = np.asarray(pairs["next_airfoils_np"][last], dtype=np.float32)
        initial_xy_mse = decoded_xy_mse_to_final(ae, z, true_final_xy, cfg)

        rows.append(
            {
                "case_num": int(case_num),
                "step_index": 0,
                "progress": 0.0,
                "slice_curr": int(slice_curr[first]),
                "slice_next": int(slice_curr[first]),
                "delta_clip": float(delta_clip),
                "current_to_final_xy_mse": float(initial_xy_mse),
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
            xy_mse = decoded_xy_mse_to_final(ae, z, true_final_xy, cfg)
            rows.append(
                {
                    "case_num": int(case_num),
                    "step_index": int(pos),
                    "progress": float(pos / max(n_steps, 1)),
                    "slice_curr": int(slice_curr[pair_idx]),
                    "slice_next": int(slice_next[pair_idx]),
                    "delta_clip": float(delta_clip),
                    "current_to_final_xy_mse": float(xy_mse),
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
        "metric": "current_to_final_xy_mse = mean((decode(z_rollout_accumulated_current) - true_final_airfoil)^2)",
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
        y = np.asarray([float(r["current_to_final_xy_mse"]) for r in case_rows], dtype=np.float64)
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
                "p10": float(np.percentile(vals, 10)),
                "p90": float(np.percentile(vals, 90)),
                "n": int(vals.size),
            }
        )
    return out


def compute_drop_summary(agg_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    out = []
    clips = sorted({float(r["delta_clip"]) for r in agg_rows}, reverse=True)
    for clip in clips:
        sub = sorted(
            [r for r in agg_rows if abs(float(r["delta_clip"]) - clip) < 1e-12],
            key=lambda r: float(r["progress"]),
        )
        if not sub:
            continue
        start = float(sub[0]["mean"])
        final = float(sub[-1]["mean"])
        drop = start - final
        out.append(
            {
                "delta_clip": float(clip),
                "start_progress": float(sub[0]["progress"]),
                "final_progress": float(sub[-1]["progress"]),
                "mean_mse_start": start,
                "mean_mse_final": final,
                "mean_mse_drop": drop,
                "mean_mse_drop_percent": float(100.0 * drop / max(abs(start), 1e-12)),
                "mean_mse_final_over_start": float(final / max(abs(start), 1e-12)),
            }
        )
    return out


def plot_drop_table(drop_rows: list[dict[str, Any]], out_png: Path) -> None:
    table_data = []
    for row in drop_rows:
        table_data.append(
            [
                clip_label(float(row["delta_clip"])),
                f"{row['mean_mse_start']:.3e}",
                f"{row['mean_mse_final']:.3e}",
                f"{row['mean_mse_drop']:.3e}",
                f"{row['mean_mse_drop_percent']:.1f}%",
            ]
        )
    fig, ax = plt.subplots(figsize=(7.8, 2.25))
    ax.axis("off")
    tbl = ax.table(
        cellText=table_data,
        colLabels=["rollout", "mean start", "mean final", "drop", "drop %"],
        cellLoc="center",
        colLoc="center",
        loc="center",
        colWidths=[0.18, 0.20, 0.20, 0.20, 0.16],
    )
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(9.6)
    tbl.scale(1.0, 1.35)
    for (row, col), cell in tbl.get_celld().items():
        cell.set_edgecolor("#444444")
        if row == 0:
            cell.set_facecolor("#eeeeee")
            cell.set_text_props(weight="bold")
        elif row == 1:
            cell.set_facecolor("#efe7fb")
        elif row == 2:
            cell.set_facecolor("#fde8f7")
    ax.set_title("Current-to-final decoded XY mean MSE drop from the plotted curves", fontsize=12, pad=10)
    fig.tight_layout()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=180)
    plt.close(fig)


def plot_accumulation(
    all_rows: list[dict[str, Any]],
    agg_rows: list[dict[str, Any]],
    drop_rows: list[dict[str, Any]],
    out_png: Path,
    show_cases: bool = False,
) -> None:
    fig, ax = plt.subplots(figsize=(10.6, 5.8))
    clips = sorted({float(r["delta_clip"]) for r in all_rows}, reverse=True)
    for clip in clips:
        color = clip_color(clip)
        label = clip_label(clip)
        if show_cases:
            case_rows = [r for r in all_rows if abs(float(r["delta_clip"]) - clip) < 1e-12]
            by_case: dict[int, list[dict[str, Any]]] = {}
            for row in case_rows:
                by_case.setdefault(int(row["case_num"]), []).append(row)
            for rows in by_case.values():
                rows = sorted(rows, key=lambda r: float(r["progress"]))
                ax.plot(
                    [float(r["progress"]) for r in rows],
                    [float(r["current_to_final_xy_mse"]) for r in rows],
                    color=color,
                    alpha=0.055,
                    linewidth=0.65,
                )

        sub = [r for r in agg_rows if abs(float(r["delta_clip"]) - clip) < 1e-12]
        x = np.asarray([float(r["progress"]) for r in sub], dtype=np.float64)
        mean = np.asarray([float(r["mean"]) for r in sub], dtype=np.float64)
        std = np.asarray([float(r["std"]) for r in sub], dtype=np.float64)
        ax.fill_between(x, np.maximum(mean - std, 0.0), mean + std, color=color, alpha=0.16, label=f"{label} mean +/- std")
        ax.plot(x, mean, color=color, linewidth=2.3, label=f"{label} mean")

    ax.axhline(0.0, color="black", linewidth=1.0, linestyle="--", alpha=0.75, label="true final target (MSE=0)")
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 0.00025)
    ax.set_xlabel("rollout trajectory progress (0 = initial airfoil, 1 = current final airfoil)")
    ax.set_ylabel("decoded XY MSE(current rollout airfoil, true final airfoil)")
    ax.set_title("Model B Step5: current-to-final decoded XY MSE over all test cases")
    ax.grid(alpha=0.24)
    ax.legend(loc="best", fontsize=8)
    drop_text = []
    for row in sorted(drop_rows, key=lambda r: float(r["delta_clip"]), reverse=True):
        drop_text.append(
            f"{clip_label(float(row['delta_clip']))}: "
            f"{row['mean_mse_start']:.2e} -> {row['mean_mse_final']:.2e} "
            f"({row['mean_mse_drop_percent']:.1f}% drop)"
        )
    if drop_text:
        ax.text(
            0.02,
            0.04,
            "\n".join(drop_text),
            transform=ax.transAxes,
            ha="left",
            va="bottom",
            fontsize=9,
            bbox={"boxstyle": "round,pad=0.35", "facecolor": "white", "edgecolor": "#bbbbbb", "alpha": 0.88},
        )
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
    parser.add_argument("--show-cases", action="store_true")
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
        "definition": "Autoregressive latent rollout z_initial + predicted deltas; each current latent is decoded and compared to the true final airfoil in XY space.",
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
    drop_summary = compute_drop_summary(all_agg)
    meta["mean_mse_drop_summary"] = drop_summary

    out.mkdir(parents=True, exist_ok=True)
    write_csv(out / "test_rollout_current_to_final_xy_mse_per_case_step.csv", all_rows)
    write_csv(out / "test_rollout_current_to_final_xy_mse_progress.csv", all_agg)
    write_csv(out / "test_rollout_current_to_final_xy_mse_drop_summary.csv", drop_summary)
    save_json(meta, out / "test_rollout_current_to_final_xy_mse_summary.json")
    plot_drop_table(drop_summary, out / "test_rollout_current_to_final_xy_mse_drop_summary.png")
    plot_accumulation(
        all_rows,
        all_agg,
        drop_summary,
        out / "test_rollout_current_to_final_xy_mse_progress.png",
        show_cases=args.show_cases,
    )
    for row in drop_summary:
        print(
            f"[drop] clip={row['delta_clip']:g} "
            f"start={row['mean_mse_start']:.6e} final={row['mean_mse_final']:.6e} "
            f"drop={row['mean_mse_drop']:.6e} ({row['mean_mse_drop_percent']:.1f}%)"
        )
    print(f"[done] wrote {out}")


if __name__ == "__main__":
    main()
