from __future__ import annotations

import argparse
import csv
import json
import re
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent))

from gradient_diffusion_model.diag_analyse import load_from_checkpoint
from gradient_diffusion_model.rollout import _case_order, _raw_grad, _step_rollout_order
from gradient_diffusion_model.utils import pick_device


DEFAULT_ARM = "x0_progress_logmag_bwd2grad_wavy_dir150_early075"
DEFAULT_PATTERN = f"gradient_ddpm_cp128_{DEFAULT_ARM}_n748*"
GRID = np.linspace(0.0, 1.0, 101, dtype=np.float64)


def infer_seed(run_name: str) -> int:
    match = re.search(r"_s(\d+)$", run_name)
    return int(match.group(1)) if match else 42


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


def write_csv(path: Path, rows: list[dict[str, Any]], fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


@torch.no_grad()
def rollout_delta_rows(
    checkpoint: Path,
    device: torch.device,
    ddim_steps: int,
    delta_clip: float,
    case_num_filter: int | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    cfg, _ae, net, ddpm, stats, ds, pairs = load_from_checkpoint(str(checkpoint), device)
    g_mean = torch.as_tensor(stats["g_mean"], dtype=torch.float32, device=device)
    g_std = torch.as_tensor(stats["g_std"], dtype=torch.float32, device=device)
    d_mean = torch.as_tensor(stats["d_mean"], dtype=torch.float32, device=device)
    d_std = torch.as_tensor(stats["d_std"], dtype=torch.float32, device=device)

    case_order = _case_order(pairs)
    slice_curr = np.asarray(pairs["slice_curr_np"], dtype=np.int64)
    slice_next = np.asarray(pairs["slice_next_np"], dtype=np.int64)
    rows: list[dict[str, Any]] = []

    for case_num, idx_seq_raw in case_order.items():
        if case_num_filter is not None and int(case_num) != int(case_num_filter):
            continue
        idx_seq = _step_rollout_order(idx_seq_raw, pairs, cfg)
        if len(idx_seq) == 0:
            continue

        first = int(idx_seq[0])
        z = torch.as_tensor(pairs["z_current"][first], dtype=torch.float32, device=device).unsqueeze(0)
        z_initial = z.clone()
        grad0_raw = torch.as_tensor(pairs["grad_z"][first], dtype=torch.float32, device=device).unsqueeze(0)
        z_prev = z - grad0_raw
        z_prev2 = z_prev.clone()
        zc, n_points = z.shape[1], z.shape[2]

        denom = max(1, len(idx_seq) - 1)
        for pos, pair_idx in enumerate(idx_seq):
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

            z_true_current = torch.as_tensor(pairs["z_current"][pair_idx], dtype=torch.float32, device=device).unsqueeze(0)
            z_true_next = torch.as_tensor(pairs["z_next"][pair_idx], dtype=torch.float32, device=device).unsqueeze(0)
            delta_true = z_true_next - z_true_current
            diff = delta_pred - delta_true

            rows.append({
                "case_num": int(case_num),
                "step_index": int(pos),
                "progress": float(pos / denom),
                "slice_curr": int(slice_curr[pair_idx]),
                "slice_next": int(slice_next[pair_idx]),
                "delta_mse": float(torch.mean(diff ** 2).detach().cpu().item()),
                "delta_l2": float(diff.flatten(1).norm(dim=1).detach().cpu().item()),
                "delta_pred_l2": float(delta_pred.flatten(1).norm(dim=1).detach().cpu().item()),
                "delta_true_l2": float(delta_true.flatten(1).norm(dim=1).detach().cpu().item()),
            })

            z_prev2 = z_prev
            z_prev = z
            z = z + delta_pred

    meta = {
        "checkpoint": str(checkpoint),
        "n_cases": int(len(case_order)),
        "case_num_filter": None if case_num_filter is None else int(case_num_filter),
        "n_steps": int(len(rows)),
        "ddim_steps": int(ddim_steps),
        "delta_clip": float(delta_clip),
        "metric": "delta_mse = mean((delta_z_pred - delta_z_true)^2)",
    }
    return rows, meta


def _curve_stats(curves: list[np.ndarray]) -> dict[str, np.ndarray]:
    arr = np.vstack(curves)
    return {
        "mean": np.nanmean(arr, axis=0),
        "std": np.nanstd(arr, axis=0, ddof=1) if arr.shape[0] > 1 else np.zeros(arr.shape[1], dtype=np.float64),
        "median": np.nanmedian(arr, axis=0),
        "p25": np.nanpercentile(arr, 25, axis=0),
        "p75": np.nanpercentile(arr, 75, axis=0),
        "p10": np.nanpercentile(arr, 10, axis=0),
        "p90": np.nanpercentile(arr, 90, axis=0),
    }


def aggregate_to_grid(rows: list[dict[str, Any]], seed: int, metric: str, plot_value: str) -> list[dict[str, Any]]:
    by_case: dict[int, list[dict[str, Any]]] = {}
    for row in rows:
        by_case.setdefault(int(row["case_num"]), []).append(row)

    pred_curves = []
    true_curves = []
    for case_rows in by_case.values():
        case_rows = sorted(case_rows, key=lambda r: float(r["progress"]))
        x = np.asarray([float(r["progress"]) for r in case_rows], dtype=np.float64)
        y_key = "delta_pred_l2" if plot_value == "delta_norm" else metric
        y = np.asarray([float(r[y_key]) for r in case_rows], dtype=np.float64)
        y_true = np.asarray([float(r["delta_true_l2"]) for r in case_rows], dtype=np.float64)
        good = np.isfinite(x) & np.isfinite(y) & np.isfinite(y_true)
        x, y, y_true = x[good], y[good], y_true[good]
        if len(x) < 1:
            continue
        if len(x) == 1:
            pred_curves.append(np.full_like(GRID, y[0], dtype=np.float64))
            true_curves.append(np.full_like(GRID, y_true[0], dtype=np.float64))
            continue
        uniq, uniq_idx = np.unique(x, return_index=True)
        pred_curves.append(np.interp(GRID, uniq, y[uniq_idx]))
        true_curves.append(np.interp(GRID, uniq, y_true[uniq_idx]))

    if not pred_curves:
        return []
    pred = _curve_stats(pred_curves)
    true = _curve_stats(true_curves)
    key = "delta_pred_l2" if plot_value == "delta_norm" else metric
    return [
        {
            "seed": int(seed),
            "progress": float(x),
            f"{key}_mean": float(pred["mean"][i]),
            f"{key}_std": float(pred["std"][i]),
            f"{key}_median": float(pred["median"][i]),
            f"{key}_p25": float(pred["p25"][i]),
            f"{key}_p75": float(pred["p75"][i]),
            f"{key}_p10": float(pred["p10"][i]),
            f"{key}_p90": float(pred["p90"][i]),
            "delta_true_l2_mean": float(true["mean"][i]),
            "delta_true_l2_std": float(true["std"][i]),
            "delta_true_l2_median": float(true["median"][i]),
            "delta_true_l2_p25": float(true["p25"][i]),
            "delta_true_l2_p75": float(true["p75"][i]),
            "delta_true_l2_p10": float(true["p10"][i]),
            "delta_true_l2_p90": float(true["p90"][i]),
            "n_cases": int(len(pred_curves)),
        }
        for i, x in enumerate(GRID)
    ]


def plot_aggregate(aggregate_rows: list[dict[str, Any]], out_png: Path, metric: str, yscale: str, plot_value: str) -> None:
    fig, ax = plt.subplots(figsize=(8.4, 5.0))
    violet = {
        42: "#c7a6e8",
        43: "#9467bd",
        44: "#5e3c99",
    }
    key = "delta_pred_l2" if plot_value == "delta_norm" else metric
    if plot_value == "delta_norm":
        first_seed = sorted({int(r["seed"]) for r in aggregate_rows})[0]
        rows = sorted([r for r in aggregate_rows if int(r["seed"]) == first_seed], key=lambda r: float(r["progress"]))
        x = np.asarray([float(r["progress"]) for r in rows], dtype=np.float64)
        y = np.asarray([float(r["delta_true_l2_median"]) for r in rows], dtype=np.float64)
        lo = np.asarray([float(r["delta_true_l2_p25"]) for r in rows], dtype=np.float64)
        hi = np.asarray([float(r["delta_true_l2_p75"]) for r in rows], dtype=np.float64)
        ax.plot(x, y, color="black", linestyle="--", linewidth=2.4, label=r"true median $\|\Delta z\|_2$")
        ax.fill_between(x, lo, hi, color="black", alpha=0.10, linewidth=0)

    for seed in sorted({int(r["seed"]) for r in aggregate_rows}):
        rows = sorted([r for r in aggregate_rows if int(r["seed"]) == seed], key=lambda r: float(r["progress"]))
        x = np.asarray([float(r["progress"]) for r in rows], dtype=np.float64)
        y = np.asarray([float(r[f"{key}_median"]) for r in rows], dtype=np.float64)
        lo = np.asarray([float(r[f"{key}_p25"]) for r in rows], dtype=np.float64)
        hi = np.asarray([float(r[f"{key}_p75"]) for r in rows], dtype=np.float64)
        color = violet.get(seed, "#9467bd")
        ax.plot(x, y, color=color, linewidth=2.2, label=f"Model B n748 seed {seed}")
        if yscale == "log":
            positive = np.asarray([v for v in np.r_[y, lo, hi] if np.isfinite(v) and v > 0.0], dtype=np.float64)
            floor = float(np.min(positive) * 0.5) if positive.size else np.finfo(float).tiny
            lo = np.maximum(lo, floor)
            y = np.maximum(y, floor)
        ax.fill_between(x, lo, hi, color=color, alpha=0.16, linewidth=0)

    if plot_value == "error":
        ax.axhline(0.0, color="black", linewidth=1.2, linestyle="--", label="perfect delta match")
    if yscale == "log":
        ax.set_yscale("log")
    ax.set_xlim(0.0, 1.0)
    ax.set_xlabel("Normalized optimization progress")
    if plot_value == "delta_norm":
        ax.set_ylabel(r"Median step size over test trajectories: $\|\Delta z\|_2$")
    elif metric == "delta_l2":
        ax.set_ylabel(r"Median rollout step error: $\|\Delta z_{pred} - \Delta z_{true}\|_2$")
    else:
        ax.set_ylabel(r"Median rollout step error: mean$(\Delta z_{pred} - \Delta z_{true})^2$")
    title_kind = "Step Magnitude" if plot_value == "delta_norm" else "Delta-Z Error"
    ax.set_title(f"Model B Rollout {title_kind} Along SLSQP Trajectories")
    ax.grid(True, which="both", color="white", linewidth=1.0)
    ax.set_facecolor("#e8e8e8")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(loc="best")
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out_png, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"[delta-rollout] wrote {out_png}")


def plot_single_case(
    step_rows: list[dict[str, Any]],
    out_png: Path,
    metric: str,
    yscale: str,
    case_num: int,
    plot_value: str,
) -> None:
    fig, ax = plt.subplots(figsize=(8.4, 5.0))
    violet = {
        42: "#c7a6e8",
        43: "#9467bd",
        44: "#5e3c99",
    }
    case_all = sorted(
        [r for r in step_rows if int(r["case_num"]) == int(case_num)],
        key=lambda r: (float(r["progress"]), int(r["seed"])),
    )
    if plot_value == "delta_norm" and case_all:
        # True delta is identical across seeds for a given case; take the first row per progress.
        true_by_progress = {}
        for row in case_all:
            true_by_progress.setdefault(float(row["progress"]), float(row["delta_true_l2"]))
        x_true = np.asarray(sorted(true_by_progress), dtype=np.float64)
        y_true = np.asarray([true_by_progress[x] for x in x_true], dtype=np.float64)
        ax.plot(
            x_true,
            y_true,
            color="black",
            linestyle="--",
            linewidth=2.0,
            marker="o",
            markersize=3.5,
            label=r"true $\|\Delta z\|_2$",
        )

    for seed in sorted({int(r["seed"]) for r in step_rows}):
        rows = sorted(
            [r for r in step_rows if int(r["seed"]) == seed and int(r["case_num"]) == int(case_num)],
            key=lambda r: float(r["progress"]),
        )
        if not rows:
            continue
        x = np.asarray([float(r["progress"]) for r in rows], dtype=np.float64)
        if plot_value == "delta_norm":
            y = np.asarray([float(r["delta_pred_l2"]) for r in rows], dtype=np.float64)
        else:
            y = np.asarray([float(r[metric]) for r in rows], dtype=np.float64)
        color = violet.get(seed, "#9467bd")
        if yscale == "log":
            positive = y[np.isfinite(y) & (y > 0.0)]
            floor = float(np.min(positive) * 0.5) if positive.size else np.finfo(float).tiny
            y = np.maximum(y, floor)
        label = f"pred seed {seed}" if plot_value == "delta_norm" else f"seed {seed}"
        ax.plot(x, y, marker="o", markersize=4.0, color=color, linewidth=2.2, label=label)

    if plot_value == "error":
        ax.axhline(0.0, color="black", linewidth=1.2, linestyle="--", label="perfect delta match")
    if yscale == "log":
        ax.set_yscale("log")
    ax.set_xlim(0.0, 1.0)
    ax.set_xlabel("Normalized optimization progress")
    if plot_value == "delta_norm":
        ax.set_ylabel(r"Step size: $\|\Delta z\|_2$")
    elif metric == "delta_l2":
        ax.set_ylabel(r"Rollout step error: $\|\Delta z_{pred} - \Delta z_{true}\|_2$")
    else:
        ax.set_ylabel(r"Rollout step error: mean$(\Delta z_{pred} - \Delta z_{true})^2$")
    title_kind = "Delta-Z Step Size" if plot_value == "delta_norm" else "Delta-Z Rollout Error"
    ax.set_title(f"Model B {title_kind} for Case {case_num}")
    ax.grid(True, which="both", color="white", linewidth=1.0)
    ax.set_facecolor("#e8e8e8")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(loc="best")
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out_png, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"[delta-rollout] wrote {out_png}")


def print_single_case_table(step_rows: list[dict[str, Any]], case_num: int) -> None:
    rows = [r for r in step_rows if int(r["case_num"]) == int(case_num)]
    if not rows:
        return
    seeds = sorted({int(r["seed"]) for r in rows})
    by_progress: dict[float, dict[int, dict[str, Any]]] = {}
    for row in rows:
        by_progress.setdefault(float(row["progress"]), {})[int(row["seed"])] = row

    header = ["progress", "slice", "true_l2"] + [f"pred_l2_s{seed}" for seed in seeds] + [f"err_l2_s{seed}" for seed in seeds]
    print("\n[delta-rollout] single-case delta table")
    print("  " + "  ".join(f"{h:>12}" for h in header))
    for progress in sorted(by_progress):
        seed_rows = by_progress[progress]
        first = next(iter(seed_rows.values()))
        true_l2 = float(first["delta_true_l2"])
        values = [
            f"{progress:12.3f}",
            f"{int(first['slice_curr']):>5}->{int(first['slice_next']):<5}",
            f"{true_l2:12.6f}",
        ]
        for seed in seeds:
            row = seed_rows.get(seed)
            values.append(f"{float(row['delta_pred_l2']):12.6f}" if row else f"{'nan':>12}")
        for seed in seeds:
            row = seed_rows.get(seed)
            values.append(f"{float(row['delta_l2']):12.6f}" if row else f"{'nan':>12}")
        print("  " + "  ".join(values))


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Plot autoregressive Model-B rollout error against true Step5 SLSQP delta_z."
    )
    parser.add_argument("--outputs_root", type=Path, default=Path(__file__).resolve().parent.parent / "dataefficiency" / "outputs_new")
    parser.add_argument("--pattern", default=DEFAULT_PATTERN)
    parser.add_argument("--out_dir", type=Path, default=None)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--ddim_steps", type=int, default=5)
    parser.add_argument("--delta_clip", type=float, default=0.075)
    parser.add_argument("--metric", choices=["delta_l2", "delta_mse"], default="delta_l2")
    parser.add_argument("--yscale", choices=["linear", "log"], default="linear")
    parser.add_argument("--plot_value", choices=["error", "delta_norm"], default="error")
    parser.add_argument("--case_num", type=int, default=None, help="If set, plot only this test case instead of aggregate over all cases.")
    args = parser.parse_args()

    device = pick_device(args.device)
    run_dirs = sorted(p for p in args.outputs_root.glob(args.pattern) if p.is_dir())
    if not run_dirs:
        raise RuntimeError(f"No run dirs matched {args.pattern!r} under {args.outputs_root}")

    out_dir = args.out_dir or args.outputs_root
    all_step_rows: list[dict[str, Any]] = []
    all_aggregate_rows: list[dict[str, Any]] = []
    summary = {
        "outputs_root": str(args.outputs_root),
        "pattern": args.pattern,
        "ddim_steps": int(args.ddim_steps),
        "delta_clip": float(args.delta_clip),
        "metric": args.metric,
        "yscale": args.yscale,
        "plot_value": args.plot_value,
        "case_num": args.case_num,
        "runs": [],
    }

    for run_dir in run_dirs:
        checkpoint = run_dir / "best.pt"
        if not checkpoint.exists():
            print(f"[delta-rollout] skip missing checkpoint: {run_dir}")
            continue
        seed = infer_seed(run_dir.name)
        print(f"[delta-rollout] run={run_dir.name} seed={seed}")
        rows, meta = rollout_delta_rows(
            checkpoint,
            device,
            args.ddim_steps,
            args.delta_clip,
            case_num_filter=args.case_num,
        )
        for row in rows:
            row["run_name"] = run_dir.name
            row["seed"] = int(seed)
        agg = [] if args.case_num is not None else aggregate_to_grid(
            rows,
            seed=seed,
            metric=args.metric,
            plot_value=args.plot_value,
        )
        all_step_rows.extend(rows)
        all_aggregate_rows.extend(agg)
        meta["run_name"] = run_dir.name
        meta["seed"] = int(seed)
        summary["runs"].append(meta)

    if args.case_num is None and not all_aggregate_rows:
        raise RuntimeError("No aggregate rows were produced.")
    if args.case_num is not None and not all_step_rows:
        raise RuntimeError(f"No rows were produced for case_num={args.case_num}. Check that this case is in the test split.")

    write_csv(
        out_dir / "rollout_delta_z_error_per_step.csv",
        all_step_rows,
        [
            "run_name", "seed", "case_num", "step_index", "progress", "slice_curr", "slice_next",
            "delta_mse", "delta_l2", "delta_pred_l2", "delta_true_l2",
        ],
    )
    save_json(summary, out_dir / "rollout_delta_z_error_summary.json")
    if args.case_num is None:
        agg_key = "delta_pred_l2" if args.plot_value == "delta_norm" else args.metric
        write_csv(
            out_dir / "rollout_delta_z_error_aggregate.csv",
            all_aggregate_rows,
            [
                "seed", "progress",
                f"{agg_key}_mean", f"{agg_key}_std", f"{agg_key}_median",
                f"{agg_key}_p25", f"{agg_key}_p75", f"{agg_key}_p10", f"{agg_key}_p90",
                "delta_true_l2_mean", "delta_true_l2_std", "delta_true_l2_median",
                "delta_true_l2_p25", "delta_true_l2_p75", "delta_true_l2_p10", "delta_true_l2_p90",
                "n_cases",
            ],
        )
        plot_name = "rollout_delta_z_delta_norm_aggregate.png" if args.plot_value == "delta_norm" else "rollout_delta_z_error.png"
        plot_aggregate(
            all_aggregate_rows,
            out_dir / plot_name,
            metric=args.metric,
            yscale=args.yscale,
            plot_value=args.plot_value,
        )
        print(f"[delta-rollout] wrote {out_dir / 'rollout_delta_z_error_aggregate.csv'}")
    else:
        print_single_case_table(all_step_rows, int(args.case_num))
        plot_single_case(
            all_step_rows,
            out_dir / f"rollout_delta_z_{args.plot_value}_case{int(args.case_num)}.png",
            metric=args.metric,
            yscale=args.yscale,
            case_num=int(args.case_num),
            plot_value=args.plot_value,
        )
    print(f"[delta-rollout] wrote {out_dir / 'rollout_delta_z_error_per_step.csv'}")


if __name__ == "__main__":
    main()
