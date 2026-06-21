"""Evaluate Model-B Step5 rollout tip/tail L2 error over trajectory progress.

This mirrors the Model-A tip/tail definition:
  - tip  = contour point at min(true_x)
  - tail = contour point at max(true_x)

For each test case, the script rolls the Step5 model autoregressively from the
initial latent state, decodes every accumulated rollout state, and compares it
to the true final airfoil of the same case.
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


def default_data_dir() -> str | None:
    local = Path("/Users/pierrickdeboer/Desktop/Bachelor Thesis/OptimizingDiffusionSciTech2024-main/data/biased_data")
    if local.exists():
        return str(local)
    return None


def resolve_device(name: str) -> torch.device:
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return pick_device(name)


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


def contour_extreme_x_error_l2(pred_xy: np.ndarray, true_xy: np.ndarray, extreme: str) -> float:
    """Same definition as model_a_newAE_kopie_new/model.py."""
    if extreme == "tip":
        idx = int(np.argmin(true_xy[0]))
    elif extreme == "tail":
        idx = int(np.argmax(true_xy[0]))
    else:
        raise ValueError(f"unknown contour extreme: {extreme}")
    return float(np.linalg.norm(pred_xy[:, idx] - true_xy[:, idx]))


def decoded_tip_tail_to_target(ae, z: torch.Tensor, target_xy: np.ndarray, cfg) -> dict[str, float]:
    gen = renorm_airfoil(_decode_z(ae, z, cfg)[0])
    tru = renorm_airfoil(target_xy)
    if gen is None or tru is None or gen.shape != tru.shape:
        return {
            "xy_mse": float("nan"),
            "tip_error_l2": float("nan"),
            "tail_error_l2": float("nan"),
        }
    return {
        "xy_mse": float(np.mean((gen - tru) ** 2)),
        "tip_error_l2": contour_extreme_x_error_l2(gen, tru, "tip"),
        "tail_error_l2": contour_extreme_x_error_l2(gen, tru, "tail"),
    }


@torch.no_grad()
def rollout_tip_tail_rows(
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

    for case_i, case_num in enumerate(case_nums, start=1):
        idx_seq = _step_rollout_order(case_order[case_num], pairs, cfg)
        if len(idx_seq) == 0:
            continue

        first = int(idx_seq[0])
        last = int(idx_seq[-1])
        z = torch.as_tensor(pairs["z_current"][first], dtype=torch.float32, device=device).unsqueeze(0)
        z_initial = z.clone()
        grad0_raw = torch.as_tensor(pairs["grad_z"][first], dtype=torch.float32, device=device).unsqueeze(0)
        z_prev = z - grad0_raw
        z_prev2 = z_prev.clone()
        zc, n_points = z.shape[1], z.shape[2]
        n_steps = int(len(idx_seq))
        target_final_xy = np.asarray(pairs["next_airfoils_np"][last], dtype=np.float32)

        metrics = decoded_tip_tail_to_target(ae, z, target_final_xy, cfg)
        rows.append(
            {
                "case_num": int(case_num),
                "step_index": 0,
                "progress": 0.0,
                "slice_curr": int(slice_curr[first]),
                "slice_next": int(slice_curr[first]),
                "delta_clip": float(delta_clip),
                **metrics,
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
                scale = torch.clamp(delta_clip / (step_l2 + 1e-9), max=1.0).view(
                    -1, *([1] * (delta_pred.ndim - 1))
                )
                delta_pred = delta_pred * scale

            z_old = z
            z = z + delta_pred
            metrics = decoded_tip_tail_to_target(ae, z, target_final_xy, cfg)
            rows.append(
                {
                    "case_num": int(case_num),
                    "step_index": int(pos),
                    "progress": float(pos / max(n_steps, 1)),
                    "slice_curr": int(slice_curr[pair_idx]),
                    "slice_next": int(slice_next[pair_idx]),
                    "delta_clip": float(delta_clip),
                    **metrics,
                }
            )
            z_prev2 = z_prev
            z_prev = z_old

        if case_i % 20 == 0 or case_i == len(case_nums):
            print(f"[tip-tail] clip={delta_clip:g} cases {case_i}/{len(case_nums)}", flush=True)

    meta = {
        "checkpoint": str(checkpoint),
        "n_cases_requested": int(len(case_nums)),
        "n_rows": int(len(rows)),
        "ddim_steps": int(ddim_steps),
        "delta_clip": float(delta_clip),
        "target": "true final airfoil per test case",
        "tip_tail_definition": "same as Model A: tip=min(true_x), tail=max(true_x), L2 in renormalized XY",
    }
    return rows, meta


def aggregate_rows(rows: list[dict[str, Any]], clip: float) -> list[dict[str, Any]]:
    by_case: dict[int, list[dict[str, Any]]] = {}
    for row in rows:
        by_case.setdefault(int(row["case_num"]), []).append(row)

    curves: dict[str, list[np.ndarray]] = {"xy_mse": [], "tip_error_l2": [], "tail_error_l2": []}
    for case_rows in by_case.values():
        case_rows = sorted(case_rows, key=lambda r: float(r["progress"]))
        x = np.asarray([float(r["progress"]) for r in case_rows], dtype=np.float64)
        if len(x) < 2:
            continue
        for metric in curves:
            y = np.asarray([float(r[metric]) for r in case_rows], dtype=np.float64)
            keep = np.isfinite(x) & np.isfinite(y)
            if int(np.sum(keep)) < 2:
                continue
            curves[metric].append(np.interp(GRID, x[keep], y[keep]))

    out = []
    for i, progress in enumerate(GRID):
        row: dict[str, Any] = {"delta_clip": float(clip), "progress": float(progress)}
        n_vals = []
        for metric, metric_curves in curves.items():
            if metric_curves:
                arr = np.vstack(metric_curves)
                vals = arr[:, i]
                row[f"{metric}_mean"] = float(np.mean(vals))
                row[f"{metric}_median"] = float(np.median(vals))
                row[f"{metric}_std"] = float(np.std(vals))
                row[f"{metric}_p90"] = float(np.percentile(vals, 90))
                n_vals.append(vals.size)
            else:
                row[f"{metric}_mean"] = float("nan")
                row[f"{metric}_median"] = float("nan")
                row[f"{metric}_std"] = float("nan")
                row[f"{metric}_p90"] = float("nan")
        row["n"] = int(min(n_vals)) if n_vals else 0
        out.append(row)
    return out


def final_summary(agg_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    out = []
    clips = sorted({float(r["delta_clip"]) for r in agg_rows}, reverse=True)
    for clip in clips:
        sub = sorted(
            [r for r in agg_rows if abs(float(r["delta_clip"]) - clip) < 1e-12],
            key=lambda r: float(r["progress"]),
        )
        if not sub:
            continue
        first = sub[0]
        final = sub[-1]
        out.append(
            {
                "delta_clip": float(clip),
                "n": int(final.get("n", 0)),
                "tip_error_l2_start_mean": float(first["tip_error_l2_mean"]),
                "tip_error_l2_final_mean": float(final["tip_error_l2_mean"]),
                "tail_error_l2_start_mean": float(first["tail_error_l2_mean"]),
                "tail_error_l2_final_mean": float(final["tail_error_l2_mean"]),
                "xy_mse_start_mean": float(first["xy_mse_mean"]),
                "xy_mse_final_mean": float(final["xy_mse_mean"]),
                "tip_error_l2_final_median": float(final["tip_error_l2_median"]),
                "tail_error_l2_final_median": float(final["tail_error_l2_median"]),
                "tip_error_l2_final_p90": float(final["tip_error_l2_p90"]),
                "tail_error_l2_final_p90": float(final["tail_error_l2_p90"]),
            }
        )
    return out


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Evaluate Step5 rollout tip/tail L2 over test trajectories.")
    p.add_argument("--run-dir", type=Path, default=DEFAULT_RUN_DIR)
    p.add_argument("--checkpoint", type=Path, default=None)
    p.add_argument("--out", type=Path, default=None)
    p.add_argument("--device", default="auto")
    p.add_argument("--ddim-steps", type=int, default=5)
    p.add_argument("--clips", type=float, nargs="+", default=[0.075, 0.0])
    p.add_argument("--data-dir", default=default_data_dir())
    p.add_argument("--ae-checkpoint", default=str(LOCAL_AE_CHECKPOINT) if LOCAL_AE_CHECKPOINT.exists() else None)
    p.add_argument("--max-cases", type=int, default=None)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    device = resolve_device(args.device)
    checkpoint = args.checkpoint or (args.run_dir / "best.pt")
    out_dir = args.out or (args.run_dir / "diag_pipeline" / "rollout_tip_tail_l2")
    if not checkpoint.exists():
        raise FileNotFoundError(f"checkpoint not found: {checkpoint}")

    print(f"[tip-tail] device={device}")
    print(f"[tip-tail] checkpoint={checkpoint}")
    print(f"[tip-tail] out={out_dir}")

    all_rows: list[dict[str, Any]] = []
    all_agg: list[dict[str, Any]] = []
    metas: list[dict[str, Any]] = []
    for clip in args.clips:
        rows, meta = rollout_tip_tail_rows(
            checkpoint=checkpoint,
            device=device,
            ddim_steps=args.ddim_steps,
            delta_clip=float(clip),
            data_dir=args.data_dir,
            ae_checkpoint=args.ae_checkpoint,
            max_cases=args.max_cases,
        )
        all_rows.extend(rows)
        all_agg.extend(aggregate_rows(rows, float(clip)))
        metas.append(meta)

    summary_rows = final_summary(all_agg)
    write_csv(
        out_dir / "test_rollout_tip_tail_l2_per_case_step.csv",
        all_rows,
        [
            "case_num",
            "step_index",
            "progress",
            "slice_curr",
            "slice_next",
            "delta_clip",
            "xy_mse",
            "tip_error_l2",
            "tail_error_l2",
        ],
    )
    write_csv(out_dir / "test_rollout_tip_tail_l2_progress.csv", all_agg)
    write_csv(out_dir / "test_rollout_tip_tail_l2_summary.csv", summary_rows)
    save_json(
        {
            "meta": metas,
            "summary": summary_rows,
            "outputs": {
                "per_case_step_csv": str(out_dir / "test_rollout_tip_tail_l2_per_case_step.csv"),
                "progress_csv": str(out_dir / "test_rollout_tip_tail_l2_progress.csv"),
                "summary_csv": str(out_dir / "test_rollout_tip_tail_l2_summary.csv"),
            },
        },
        out_dir / "test_rollout_tip_tail_l2_summary.json",
    )
    print(json.dumps({"summary": summary_rows}, indent=2))
    print(f"[tip-tail] wrote {out_dir}")


if __name__ == "__main__":
    main()
