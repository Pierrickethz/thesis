from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.ndimage import zoom

from model_kandidat1_1_condshape import pipeline as condshape_pipeline
from model_kandidat1_1_condshape.components import SDF


@dataclass(frozen=True)
class ContourVariant:
    name: str
    upsample_factor: int
    upsample_order: int
    min_points: int = 10
    return_all_contours: bool = False
    contour_mode: str = "largest"


DEFAULT_VARIANTS = [
    ContourVariant("baseline_cubic_x8", upsample_factor=8, upsample_order=3),
    ContourVariant("linear_x8", upsample_factor=8, upsample_order=1),
    ContourVariant("nearest_x8", upsample_factor=8, upsample_order=0),
    ContourVariant("cubic_x4", upsample_factor=4, upsample_order=3),
    ContourVariant("cubic_x16", upsample_factor=16, upsample_order=3),
    ContourVariant("raw_no_upsample", upsample_factor=1, upsample_order=3),
    ContourVariant("concat_all_cubic_x8", upsample_factor=8, upsample_order=3, return_all_contours=True, contour_mode="concat"),
]


def parse_args():
    parser = argparse.ArgumentParser(description="Playground for testing g(sdf): SDF -> x,y contour extraction quality.")
    parser.add_argument("--split", choices=["train", "val", "test"], default="test", help="Dataset split to evaluate.")
    parser.add_argument("--limit", type=int, default=140, help="Maximum number of samples to evaluate.")
    parser.add_argument("--resample-points", type=int, default=256, help="Number of contour points for xy metrics.")
    parser.add_argument("--near-zero-sigma", type=float, default=0.01, help="Sigma for near-zero weighted SDF metrics.")
    parser.add_argument("--log-every", type=int, default=25, help="Print progress every N samples per variant.")
    parser.add_argument("--plot-samples", type=int, default=6, help="Number of representative samples to plot.")
    parser.add_argument("--plot-top-k-variants", type=int, default=4, help="How many top variants to include in plots.")
    parser.add_argument(
        "--output-dir",
        default=None,
        help="Output directory. Defaults to outputs/sdf_to_xy_playground/<split>.",
    )
    return parser.parse_args()


def ensure_dir(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    return path


def save_json(obj, path: Path) -> None:
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2)


def resample_curve_xy(points_xy: np.ndarray, n_points: int = 256) -> np.ndarray | None:
    points_xy = np.asarray(points_xy, dtype=np.float32)
    if points_xy.ndim != 2 or points_xy.shape[0] != 2 or points_xy.shape[1] < 2:
        return None

    diffs = np.diff(points_xy, axis=1)
    seg_lengths = np.sqrt((diffs ** 2).sum(axis=0))
    arc = np.concatenate([[0.0], np.cumsum(seg_lengths)])
    total = float(arc[-1])
    if total <= 1e-12:
        return None

    target_arc = np.linspace(0.0, total, n_points, dtype=np.float32)
    x_resampled = np.interp(target_arc, arc, points_xy[0])
    y_resampled = np.interp(target_arc, arc, points_xy[1])
    return np.stack([x_resampled, y_resampled], axis=0).astype(np.float32)


def xy_roundtrip_metrics(original_xy: np.ndarray, recon_xy: np.ndarray | None, n_points: int = 256) -> dict | None:
    if recon_xy is None:
        return None

    orig_resampled = resample_curve_xy(original_xy, n_points=n_points)
    recon_resampled = resample_curve_xy(recon_xy, n_points=n_points)
    if orig_resampled is None or recon_resampled is None:
        return None

    diff = recon_resampled - orig_resampled
    sq = diff ** 2
    return {
        "xy_mse": float(np.mean(sq)),
        "x_mse": float(np.mean(sq[0])),
        "y_mse": float(np.mean(sq[1])),
        "xy_rmse": float(np.sqrt(np.mean(sq))),
        "mean_point_l2": float(np.mean(np.sqrt(np.sum(sq, axis=0)))),
        "resample_points": int(n_points),
    }


def chamfer_distance_xy(original_xy: np.ndarray, recon_xy: np.ndarray | None, n_points: int = 256) -> dict | None:
    if recon_xy is None:
        return None

    orig_resampled = resample_curve_xy(original_xy, n_points=n_points)
    recon_resampled = resample_curve_xy(recon_xy, n_points=n_points)
    if orig_resampled is None or recon_resampled is None:
        return None

    orig_pts = orig_resampled.T
    recon_pts = recon_resampled.T
    pairwise_sq = np.sum((orig_pts[:, None, :] - recon_pts[None, :, :]) ** 2, axis=2)
    orig_to_recon_sq = np.min(pairwise_sq, axis=1)
    recon_to_orig_sq = np.min(pairwise_sq, axis=0)
    chamfer_sq = 0.5 * (orig_to_recon_sq.mean() + recon_to_orig_sq.mean())

    return {
        "chamfer_l2_sq": float(chamfer_sq),
        "chamfer_l2": float(np.sqrt(chamfer_sq)),
        "orig_to_recon_mean_l2": float(np.mean(np.sqrt(orig_to_recon_sq))),
        "recon_to_orig_mean_l2": float(np.mean(np.sqrt(recon_to_orig_sq))),
        "resample_points": int(n_points),
    }


def contour_weighted_sdf_metrics(
    sdf_true: np.ndarray,
    recon_xy: np.ndarray | None,
    spec: SDF.SDFGridSpec,
    near_zero_sigma: float = 0.01,
) -> dict | None:
    if recon_xy is None:
        return None

    sdf_true = np.asarray(sdf_true, dtype=np.float32)
    sdf_recon = SDF.airfoil_to_sdf(np.asarray(recon_xy, dtype=np.float32), spec=spec)
    diff = sdf_recon - sdf_true

    abs_true = np.abs(sdf_true)
    weights = np.exp(-abs_true / max(near_zero_sigma, 1e-8)).astype(np.float32)
    weights = weights / max(float(weights.mean()), 1e-8)
    near_mask = abs_true < near_zero_sigma

    return {
        "roundtrip_sdf_mse": float(np.mean(diff ** 2)),
        "roundtrip_sdf_mae": float(np.mean(np.abs(diff))),
        "roundtrip_weighted_sdf_mse": float(np.mean(weights * (diff ** 2))),
        "roundtrip_weighted_sdf_mae": float(np.mean(weights * np.abs(diff))),
        "roundtrip_near_zero_sdf_mse": float(np.mean(diff[near_mask] ** 2)) if np.any(near_mask) else float("nan"),
        "roundtrip_near_zero_sdf_mae": float(np.mean(np.abs(diff[near_mask]))) if np.any(near_mask) else float("nan"),
        "near_zero_sigma": float(near_zero_sigma),
    }


def extract_xy_variant(
    sdf: np.ndarray,
    spec: SDF.SDFGridSpec,
    variant: ContourVariant,
    level: float = 0.0,
) -> np.ndarray | None:
    sdf = np.asarray(sdf, dtype=np.float32)
    if sdf.ndim == 3:
        sdf = sdf[0]
    if sdf.ndim != 2:
        raise ValueError(f"Expected 2D sdf or [1,H,W], got {sdf.shape}")

    if variant.upsample_factor > 1:
        sdf_hi = zoom(sdf, zoom=variant.upsample_factor, order=variant.upsample_order)
    else:
        sdf_hi = sdf

    if SDF._skimage_find_contours is not None:
        contours = SDF._skimage_find_contours(sdf_hi, level=level)
    else:
        contours = SDF._near_zero_contour_fallback(sdf_hi, level=level, min_points=variant.min_points)
    contours = [c for c in contours if len(c) >= variant.min_points]
    if not contours:
        return None

    if variant.return_all_contours or variant.contour_mode == "concat":
        pts = np.concatenate(contours, axis=0)
    elif variant.contour_mode == "largest":
        pts = max(contours, key=len)
    else:
        raise ValueError(f"Unsupported contour_mode: {variant.contour_mode}")

    h_hi, w_hi = sdf_hi.shape
    rows = pts[:, 0]
    cols = pts[:, 1]
    xs = spec.x_min + (cols / max(1, w_hi - 1)) * (spec.x_max - spec.x_min)
    ys = spec.y_min + (rows / max(1, h_hi - 1)) * (spec.y_max - spec.y_min)
    return np.stack([xs, ys], axis=0).astype(np.float32)


def get_split_data(prepared: dict, split: str) -> tuple[np.ndarray, np.ndarray]:
    target_airfoils = np.asarray(prepared[f"target_airfoils_{split}_np"], dtype=np.float32)
    target_sdf = np.asarray(np.load(prepared[f"cache_target_{split}"], mmap_mode="r"), dtype=np.float32)
    return target_airfoils, target_sdf


def choose_plot_sample_indices(all_rows: list[dict], max_samples: int) -> list[int]:
    baseline_rows = [row for row in all_rows if row.get("variant") == "baseline_cubic_x8" and row.get("success")]
    if not baseline_rows or max_samples <= 0:
        return []
    baseline_rows = sorted(baseline_rows, key=lambda row: row.get("xy_mse", float("inf")))
    n = min(max_samples, len(baseline_rows))
    if n <= 3:
        return [int(row["sample_index"]) for row in baseline_rows[:n]]

    buckets = [
        baseline_rows[: max(1, n // 3)],
        baseline_rows[max(0, len(baseline_rows) // 2 - max(1, n // 6)): max(0, len(baseline_rows) // 2 - max(1, n // 6)) + max(1, n // 3)],
        baseline_rows[-max(1, n - 2 * max(1, n // 3)):],
    ]
    picked = []
    seen = set()
    for bucket in buckets:
        for row in bucket:
            idx = int(row["sample_index"])
            if idx not in seen:
                seen.add(idx)
                picked.append(idx)
            if len(picked) >= n:
                return picked
    return picked[:n]


def plot_variant_comparisons(
    output_dir: Path,
    top_variants: list[dict],
    target_airfoils: np.ndarray,
    target_sdf: np.ndarray,
    spec: SDF.SDFGridSpec,
    sample_indices: list[int],
) -> None:
    if not top_variants or not sample_indices:
        return

    plots_dir = ensure_dir(output_dir / "plots")
    colors = ["#d62728", "#1f77b4", "#2ca02c", "#ff7f0e", "#8c564b", "#17becf"]

    for sample_idx in sample_indices:
        sdf_true = np.asarray(target_sdf[sample_idx], dtype=np.float32)
        xy_true = np.asarray(target_airfoils[sample_idx], dtype=np.float32)
        fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))

        im = axes[0].imshow(
            sdf_true[0] if sdf_true.ndim == 3 else sdf_true,
            origin="lower",
            extent=[spec.x_min, spec.x_max, spec.y_min, spec.y_max],
            cmap="coolwarm",
        )
        axes[0].plot(xy_true[0], xy_true[1], color="black", linewidth=2.0, label="true xy")
        for color, variant in zip(colors, top_variants):
            variant_obj = ContourVariant(**variant["config"])
            xy_pred = extract_xy_variant(sdf_true, spec=spec, variant=variant_obj)
            if xy_pred is not None:
                axes[0].plot(xy_pred[0], xy_pred[1], color=color, linewidth=1.2, alpha=0.9, label=variant["variant"])
        axes[0].set_title(f"Sample {sample_idx}: contours on SDF")
        axes[0].set_aspect("equal")
        axes[0].legend(fontsize=7, loc="best")
        plt.colorbar(im, ax=axes[0], fraction=0.046, pad=0.04)

        axes[1].plot(xy_true[0], xy_true[1], color="black", linewidth=2.0, label="true xy")
        for color, variant in zip(colors, top_variants):
            variant_obj = ContourVariant(**variant["config"])
            xy_pred = extract_xy_variant(sdf_true, spec=spec, variant=variant_obj)
            if xy_pred is not None:
                axes[1].plot(xy_pred[0], xy_pred[1], color=color, linewidth=1.2, alpha=0.9, label=variant["variant"])
        axes[1].set_title(f"Sample {sample_idx}: xy overlays")
        axes[1].set_aspect("equal")
        axes[1].set_xlim(spec.x_min, spec.x_max)
        axes[1].set_ylim(spec.y_min, spec.y_max)
        axes[1].legend(fontsize=7, loc="best")

        fig.tight_layout()
        fig.savefig(plots_dir / f"sample_{sample_idx:03d}_variant_compare.png", dpi=180, bbox_inches="tight")
        plt.close(fig)


def evaluate_variant(
    variant: ContourVariant,
    target_airfoils: np.ndarray,
    target_sdf: np.ndarray,
    spec: SDF.SDFGridSpec,
    resample_points: int,
    near_zero_sigma: float,
    log_every: int,
) -> tuple[dict, list[dict]]:
    xy_mse_vals = []
    x_mse_vals = []
    y_mse_vals = []
    xy_rmse_vals = []
    point_l2_vals = []
    chamfer_vals = []
    sdf_mse_vals = []
    sdf_mae_vals = []
    weighted_sdf_mse_vals = []
    weighted_sdf_mae_vals = []
    near_zero_sdf_mse_vals = []
    near_zero_sdf_mae_vals = []
    rows = []
    success_count = 0

    total = len(target_airfoils)
    print(
        f"[g(sdf)] variant={variant.name} start "
        f"n_samples={total} upsample_factor={variant.upsample_factor} "
        f"upsample_order={variant.upsample_order} contour_mode={variant.contour_mode}",
        flush=True,
    )

    for idx in range(len(target_airfoils)):
        original_xy = np.asarray(target_airfoils[idx], dtype=np.float32)
        sdf_true = np.asarray(target_sdf[idx], dtype=np.float32)
        recon_xy = extract_xy_variant(sdf_true, spec=spec, variant=variant)

        xy_metrics = xy_roundtrip_metrics(original_xy, recon_xy, n_points=resample_points)
        chamfer_metrics = chamfer_distance_xy(original_xy, recon_xy, n_points=resample_points)
        sdf_metrics = contour_weighted_sdf_metrics(sdf_true, recon_xy, spec=spec, near_zero_sigma=near_zero_sigma)

        row = {
            "sample_index": int(idx),
            "variant": variant.name,
            "success": xy_metrics is not None and sdf_metrics is not None,
            "n_original_points": int(original_xy.shape[1]),
            "n_recon_points": int(recon_xy.shape[1]) if recon_xy is not None else 0,
        }
        if xy_metrics is not None and chamfer_metrics is not None and sdf_metrics is not None:
            success_count += 1
            xy_mse_vals.append(xy_metrics["xy_mse"])
            x_mse_vals.append(xy_metrics["x_mse"])
            y_mse_vals.append(xy_metrics["y_mse"])
            xy_rmse_vals.append(xy_metrics["xy_rmse"])
            point_l2_vals.append(xy_metrics["mean_point_l2"])
            chamfer_vals.append(chamfer_metrics["chamfer_l2"])
            sdf_mse_vals.append(sdf_metrics["roundtrip_sdf_mse"])
            sdf_mae_vals.append(sdf_metrics["roundtrip_sdf_mae"])
            weighted_sdf_mse_vals.append(sdf_metrics["roundtrip_weighted_sdf_mse"])
            weighted_sdf_mae_vals.append(sdf_metrics["roundtrip_weighted_sdf_mae"])
            if np.isfinite(sdf_metrics["roundtrip_near_zero_sdf_mse"]):
                near_zero_sdf_mse_vals.append(sdf_metrics["roundtrip_near_zero_sdf_mse"])
            if np.isfinite(sdf_metrics["roundtrip_near_zero_sdf_mae"]):
                near_zero_sdf_mae_vals.append(sdf_metrics["roundtrip_near_zero_sdf_mae"])
            row.update(xy_metrics)
            row.update(chamfer_metrics)
            row.update(sdf_metrics)
            print(
                f"[g(sdf)] variant={variant.name} sample={idx} "
                f"xy_mse={xy_metrics['xy_mse']:.8f} "
                f"x_mse={xy_metrics['x_mse']:.8f} "
                f"y_mse={xy_metrics['y_mse']:.8f} "
                f"xy_rmse={xy_metrics['xy_rmse']:.8f} "
                f"chamfer_l2={chamfer_metrics['chamfer_l2']:.8f} "
                f"roundtrip_sdf_mse={sdf_metrics['roundtrip_sdf_mse']:.8f} "
                f"roundtrip_weighted_sdf_mse={sdf_metrics['roundtrip_weighted_sdf_mse']:.8f}",
                flush=True,
            )
        else:
            print(
                f"[g(sdf)] variant={variant.name} sample={idx} failed "
                f"n_recon_points={row['n_recon_points']}",
                flush=True,
            )
        rows.append(row)

        if log_every > 0 and ((idx + 1) % log_every == 0 or (idx + 1) == total):
            print(
                f"[g(sdf)] variant={variant.name} progress "
                f"{idx + 1}/{total} success={success_count} failed={(idx + 1) - success_count}",
                flush=True,
            )

    n_items = len(target_airfoils)
    failed = n_items - success_count
    summary = {
        "variant": variant.name,
        "config": asdict(variant),
        "n_samples": int(n_items),
        "success_count": int(success_count),
        "failed_count": int(failed),
        "success_rate": float(success_count / max(1, n_items)),
        "xy_mse": float(np.mean(xy_mse_vals)) if xy_mse_vals else float("nan"),
        "x_mse": float(np.mean(x_mse_vals)) if x_mse_vals else float("nan"),
        "y_mse": float(np.mean(y_mse_vals)) if y_mse_vals else float("nan"),
        "xy_rmse": float(np.mean(xy_rmse_vals)) if xy_rmse_vals else float("nan"),
        "xy_mean_point_l2": float(np.mean(point_l2_vals)) if point_l2_vals else float("nan"),
        "xy_chamfer_l2": float(np.mean(chamfer_vals)) if chamfer_vals else float("nan"),
        "roundtrip_sdf_mse": float(np.mean(sdf_mse_vals)) if sdf_mse_vals else float("nan"),
        "roundtrip_sdf_mae": float(np.mean(sdf_mae_vals)) if sdf_mae_vals else float("nan"),
        "roundtrip_weighted_sdf_mse": float(np.mean(weighted_sdf_mse_vals)) if weighted_sdf_mse_vals else float("nan"),
        "roundtrip_weighted_sdf_mae": float(np.mean(weighted_sdf_mae_vals)) if weighted_sdf_mae_vals else float("nan"),
        "roundtrip_near_zero_sdf_mse": float(np.mean(near_zero_sdf_mse_vals)) if near_zero_sdf_mse_vals else float("nan"),
        "roundtrip_near_zero_sdf_mae": float(np.mean(near_zero_sdf_mae_vals)) if near_zero_sdf_mae_vals else float("nan"),
    }
    print(
        f"[g(sdf)] variant={variant.name} done "
        f"success_rate={summary['success_rate']:.4f} "
        f"xy_mse={summary['xy_mse']:.8f} "
        f"xy_chamfer_l2={summary['xy_chamfer_l2']:.8f} "
        f"roundtrip_weighted_sdf_mse={summary['roundtrip_weighted_sdf_mse']:.8f}",
        flush=True,
    )
    return summary, rows


def main():
    args = parse_args()
    print(
        f"[g(sdf)] prepare_data_a split={args.split} limit={args.limit} "
        f"resample_points={args.resample_points} near_zero_sigma={args.near_zero_sigma}",
        flush=True,
    )
    prepared = condshape_pipeline.prepare_data_a()
    target_airfoils, target_sdf = get_split_data(prepared, args.split)
    if args.limit is not None and args.limit > 0:
        target_airfoils = target_airfoils[: args.limit]
        target_sdf = target_sdf[: args.limit]

    output_dir = Path(args.output_dir) if args.output_dir else (
        Path(condshape_pipeline.repo_root) / "outputs" / "sdf_to_xy_playground" / args.split
    )
    ensure_dir(output_dir)
    print(f"[g(sdf)] output_dir={output_dir}", flush=True)
    print(f"[g(sdf)] evaluating {len(DEFAULT_VARIANTS)} contour variants on {len(target_airfoils)} samples", flush=True)

    summaries = []
    all_rows = []
    for variant in DEFAULT_VARIANTS:
        summary, rows = evaluate_variant(
            variant=variant,
            target_airfoils=target_airfoils,
            target_sdf=target_sdf,
            spec=prepared["spec"],
            resample_points=args.resample_points,
            near_zero_sigma=args.near_zero_sigma,
            log_every=args.log_every,
        )
        summaries.append(summary)
        all_rows.extend(rows)

    summaries = sorted(
        summaries,
        key=lambda row: (
            -row["success_rate"],
            row["xy_mse"] if np.isfinite(row["xy_mse"]) else float("inf"),
            row["xy_chamfer_l2"] if np.isfinite(row["xy_chamfer_l2"]) else float("inf"),
            row["roundtrip_weighted_sdf_mse"] if np.isfinite(row["roundtrip_weighted_sdf_mse"]) else float("inf"),
        ),
    )

    sample_indices = choose_plot_sample_indices(all_rows, args.plot_samples)
    top_variants = summaries[: max(0, args.plot_top_k_variants)]
    print(f"[g(sdf)] plotting {len(sample_indices)} samples for top {len(top_variants)} variants", flush=True)
    plot_variant_comparisons(
        output_dir=output_dir,
        top_variants=top_variants,
        target_airfoils=target_airfoils,
        target_sdf=target_sdf,
        spec=prepared["spec"],
        sample_indices=sample_indices,
    )

    save_json(
        {
            "split": args.split,
            "limit": int(len(target_airfoils)),
            "resample_points": args.resample_points,
            "near_zero_sigma": args.near_zero_sigma,
            "log_every": args.log_every,
            "plot_samples": args.plot_samples,
            "plot_top_k_variants": args.plot_top_k_variants,
            "plot_sample_indices": sample_indices,
            "variants": summaries,
        },
        output_dir / "summary.json",
    )

    try:
        import pandas as pd

        pd.DataFrame(summaries).to_csv(output_dir / "summary.csv", index=False)
        pd.DataFrame(all_rows).to_csv(output_dir / "per_sample.csv", index=False)
    except Exception:
        save_json(all_rows, output_dir / "per_sample.json")

    print(f"[g(sdf)] saved playground results to: {output_dir}", flush=True)
    if summaries:
        print("[g(sdf)] top variants by success_rate -> xy_mse -> xy_chamfer_l2 -> weighted_sdf_mse:", flush=True)
        for rank, row in enumerate(summaries[:5], start=1):
            print(
                f"{rank}. {row['variant']} "
                f"success_rate={row['success_rate']:.4f} "
                f"xy_mse={row['xy_mse']:.8f} "
                f"xy_chamfer_l2={row['xy_chamfer_l2']:.8f} "
                f"roundtrip_weighted_sdf_mse={row['roundtrip_weighted_sdf_mse']:.8f}",
                flush=True,
            )


if __name__ == "__main__":
    main()
