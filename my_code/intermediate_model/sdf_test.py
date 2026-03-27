from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from components import SDF


DEFAULT_H = 64
DEFAULT_W = 64
DEFAULT_CLAMP = 0.05
DEFAULT_PAD_X_FRAC = 0.05
DEFAULT_PAD_Y_FRAC = 0.10


def resolve_airfoil_pickle_path(path: Path) -> Path:
    path = Path(path).expanduser()
    if path.exists():
        return path

    script_dir = Path(__file__).resolve().parent
    repo_root = script_dir.parent.parent
    fallback_paths = [
        repo_root / "external" / "OptimizingDiffusionSciTech2024-main" / "data" / "biased_data" / "train_test_val_airfoils.pkl",
        repo_root / "data" / "biased_data" / "train_test_val_airfoils.pkl",
        Path("/cluster/home/pdeboer/thesis/external/OptimizingDiffusionSciTech2024-main/data/biased_data/train_test_val_airfoils.pkl"),
        Path("/cluster/home/pdeboer/thesis/data/biased_data/train_test_val_airfoils.pkl"),
    ]
    for candidate in fallback_paths:
        if candidate.exists():
            return candidate
    return path


def sdf_stats(sdf: np.ndarray) -> dict:
    return {
        "min": float(np.min(sdf)),
        "max": float(np.max(sdf)),
        "mean": float(np.mean(sdf)),
        "neg_frac": float(np.mean(sdf < 0.0)),
        "near_zero_frac": float(np.mean(np.abs(sdf) < 0.01)),
    }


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

    weighted_mse = float(np.mean(weights * (diff ** 2)))
    weighted_mae = float(np.mean(weights * np.abs(diff)))

    near_mask = abs_true < near_zero_sigma
    near_zero_mse = float(np.mean((diff[near_mask] ** 2))) if np.any(near_mask) else np.nan
    near_zero_mae = float(np.mean(np.abs(diff[near_mask]))) if np.any(near_mask) else np.nan

    return {
        "weighted_sdf_mse": weighted_mse,
        "weighted_sdf_mae": weighted_mae,
        "near_zero_sigma": float(near_zero_sigma),
        "near_zero_frac": float(np.mean(near_mask)),
        "near_zero_sdf_mse": near_zero_mse,
        "near_zero_sdf_mae": near_zero_mae,
    }


def parse_compare_preset(text: str) -> dict:
    parts = text.split(",")
    if len(parts) != 4:
        raise ValueError(
            f"Invalid preset '{text}'. Expected format HxW,clamp,pad_x,pad_y like 64x64,0.05,0.08,0.15"
        )
    hw, clamp, pad_x, pad_y = parts
    h_str, w_str = hw.lower().split("x")
    return {
        "h": int(h_str),
        "w": int(w_str),
        "clamp": float(clamp),
        "pad_x_frac": float(pad_x),
        "pad_y_frac": float(pad_y),
    }


def build_sdf_spec_from_airfoil(
    airfoil_xy: np.ndarray,
    h: int,
    w: int,
    clamp: float,
    pad_x_frac: float,
    pad_y_frac: float,
) -> SDF.SDFGridSpec:
    airfoil_xy = np.asarray(airfoil_xy, dtype=np.float32)
    xmin = float(airfoil_xy[0].min())
    xmax = float(airfoil_xy[0].max())
    ymin = float(airfoil_xy[1].min())
    ymax = float(airfoil_xy[1].max())

    px = pad_x_frac * (xmax - xmin + 1e-9)
    py = pad_y_frac * (ymax - ymin + 1e-9)

    return SDF.SDFGridSpec(
        H=h,
        W=w,
        x_min=xmin - px,
        x_max=xmax + px,
        y_min=ymin - py,
        y_max=ymax + py,
        clamp=clamp,
    )


def load_airfoil_from_pickle(airfoil_pkl: Path, split: str, index: int) -> np.ndarray:
    split_to_idx = {"train": 0, "test": 1, "val": 2}
    if split not in split_to_idx:
        raise ValueError(f"Unknown split '{split}'. Use train, test, or val.")

    airfoil_pkl = resolve_airfoil_pickle_path(airfoil_pkl)
    data = pd.read_pickle(airfoil_pkl)
    if not isinstance(data, (list, tuple)) or len(data) < 3:
        raise ValueError(f"Expected pickle with 3 splits, got {type(data)}")

    airfoils = np.asarray(data[split_to_idx[split]], dtype=np.float32)
    if airfoils.ndim != 3 or airfoils.shape[1] != 2:
        raise ValueError(f"Expected airfoils with shape [N,2,P], got {airfoils.shape}")

    index = max(0, min(index, len(airfoils) - 1))
    return airfoils[index]


def plot_roundtrip(
    airfoil_xy: np.ndarray,
    sdf: np.ndarray,
    recon_xy: np.ndarray | None,
    spec: SDF.SDFGridSpec,
    save_path: Path,
    title: str,
) -> None:
    fig, ax = plt.subplots(1, 3, figsize=(18, 6.5))

    ax[0].plot(airfoil_xy[0], airfoil_xy[1], color="black", linewidth=2.0)
    ax[0].set_title("input x,y")
    ax[0].set_aspect("equal")
    ax[0].set_xlim(spec.x_min, spec.x_max)
    ax[0].set_ylim(spec.y_min, spec.y_max)
    ax[0].grid(alpha=0.2)

    im = ax[1].imshow(
        sdf[0],
        origin="lower",
        extent=[spec.x_min, spec.x_max, spec.y_min, spec.y_max],
        cmap="plasma",
        aspect="equal",
    )
    ax[1].set_title("SDF")
    fig.colorbar(im, ax=ax[1], fraction=0.046, pad=0.04)

    ax[2].set_title("reconstructed x,y")
    ax[2].set_aspect("equal")
    ax[2].set_xlim(spec.x_min, spec.x_max)
    ax[2].set_ylim(spec.y_min, spec.y_max)
    ax[2].grid(alpha=0.2)
    if recon_xy is not None:
        ax[2].plot(recon_xy[0], recon_xy[1], color="#9467bd", linewidth=2.0)
    else:
        ax[2].text(0.5, 0.5, "no contour found", transform=ax[2].transAxes, ha="center", va="center")

    fig.suptitle(title)
    plt.tight_layout()
    plt.savefig(save_path, dpi=220)
    plt.close(fig)


def plot_roundtrip_comparison(
    airfoil_xy: np.ndarray,
    results: list[dict],
    save_path: Path,
    title: str,
) -> None:
    n = len(results)
    fig, ax = plt.subplots(n, 3, figsize=(18, 6.0 * n))
    if n == 1:
        ax = np.asarray([ax])

    for row, result in enumerate(results):
        spec = result["spec"]
        sdf = result["sdf"]
        recon_xy = result["recon_xy"]
        label = result["label"]

        ax[row, 0].plot(airfoil_xy[0], airfoil_xy[1], color="black", linewidth=2.0)
        ax[row, 0].set_title(f"input x,y\n{label}")
        ax[row, 0].set_aspect("equal")
        ax[row, 0].set_xlim(spec.x_min, spec.x_max)
        ax[row, 0].set_ylim(spec.y_min, spec.y_max)
        ax[row, 0].grid(alpha=0.2)

        im = ax[row, 1].imshow(
            sdf[0],
            origin="lower",
            extent=[spec.x_min, spec.x_max, spec.y_min, spec.y_max],
            cmap="plasma",
            aspect="equal",
        )
        ax[row, 1].set_title("SDF")
        fig.colorbar(im, ax=ax[row, 1], fraction=0.046, pad=0.04)

        ax[row, 2].set_title("reconstructed x,y")
        ax[row, 2].set_aspect("equal")
        ax[row, 2].set_xlim(spec.x_min, spec.x_max)
        ax[row, 2].set_ylim(spec.y_min, spec.y_max)
        ax[row, 2].grid(alpha=0.2)
        if recon_xy is not None:
            ax[row, 2].plot(recon_xy[0], recon_xy[1], color="#9467bd", linewidth=2.0)
        else:
            ax[row, 2].text(0.5, 0.5, "no contour found", transform=ax[row, 2].transAxes, ha="center", va="center")

    fig.suptitle(title)
    plt.tight_layout()
    plt.savefig(save_path, dpi=220)
    plt.close(fig)


def main() -> None:
    script_dir = Path(__file__).resolve().parent
    repo_root = script_dir.parent.parent

    default_airfoil_pkl = resolve_airfoil_pickle_path(
        repo_root / "data" / "biased_data" / "train_test_val_airfoils.pkl"
    )
    default_output = repo_root / "outputs" / "sdf_test"

    parser = argparse.ArgumentParser(description="Test xy -> sdf -> xy roundtrip for one airfoil.")
    parser.add_argument("--airfoil-pkl", type=Path, default=default_airfoil_pkl, help="Pickle with [train, test, val] airfoil arrays.")
    parser.add_argument("--split", type=str, default="train", choices=["train", "test", "val"])
    parser.add_argument("--index", type=int, default=0, help="Sample index inside the selected split.")
    parser.add_argument("--h", type=int, default=DEFAULT_H)
    parser.add_argument("--w", type=int, default=DEFAULT_W)
    parser.add_argument("--clamp", type=float, default=DEFAULT_CLAMP)
    parser.add_argument("--pad-x-frac", type=float, default=DEFAULT_PAD_X_FRAC)
    parser.add_argument("--pad-y-frac", type=float, default=DEFAULT_PAD_Y_FRAC)
    parser.add_argument("--upsample-factor", type=int, default=8)
    parser.add_argument("--level", type=float, default=0.0)
    parser.add_argument("--min-points", type=int, default=10)
    parser.add_argument("--output-dir", type=Path, default=default_output)
    parser.add_argument(
        "--compare-presets",
        type=str,
        nargs="*",
        default=[],
        help="Optional comparison presets like '32x32,0.05,0.08,0.15' '64x64,0.05,0.08,0.15'",
    )
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    args.airfoil_pkl = resolve_airfoil_pickle_path(args.airfoil_pkl)

    airfoil_xy = load_airfoil_from_pickle(args.airfoil_pkl, args.split, args.index)
    if args.compare_presets:
        results = []
        for preset_text in args.compare_presets:
            preset = parse_compare_preset(preset_text)
            spec = build_sdf_spec_from_airfoil(
                airfoil_xy,
                h=preset["h"],
                w=preset["w"],
                clamp=preset["clamp"],
                pad_x_frac=preset["pad_x_frac"],
                pad_y_frac=preset["pad_y_frac"],
            )
            sdf = SDF.airfoil_to_sdf(airfoil_xy, spec=spec)
            recon_xy = SDF.sdf_to_airfoil_points_xy(
                sdf,
                spec=spec,
                level=args.level,
                min_points=args.min_points,
                upsample_factor=args.upsample_factor,
                return_all_contours=False,
            )
            label = (
                f"HxW={preset['h']}x{preset['w']} | "
                f"clamp={preset['clamp']:.3f} | "
                f"pad=({preset['pad_x_frac']:.3f},{preset['pad_y_frac']:.3f})"
            )
            results.append({
                "spec": spec,
                "sdf": sdf,
                "recon_xy": recon_xy,
                "label": label,
                "stats": sdf_stats(sdf),
                "weighted_sdf_metrics": contour_weighted_sdf_metrics(sdf, recon_xy, spec),
                "xy_metrics": xy_roundtrip_metrics(airfoil_xy, recon_xy),
                "chamfer_metrics": chamfer_distance_xy(airfoil_xy, recon_xy),
            })

        save_path = args.output_dir / f"sdf_roundtrip_compare_{args.split}_{args.index}.png"
        title = f"{args.split}[{args.index}] comparison"
        plot_roundtrip_comparison(airfoil_xy, results, save_path, title)
        print("Saved:", save_path)
        for result in results:
            print(result["label"])
            print("SDF stats:", result["stats"])
            if result["recon_xy"] is None:
                print("Reconstruction: no contour found")
            else:
                print("Reconstruction shape:", result["recon_xy"].shape)
                print("Contour-weighted SDF metrics:", result["weighted_sdf_metrics"])
                print("XY roundtrip metrics:", result["xy_metrics"])
                print("Chamfer metrics:", result["chamfer_metrics"])
    else:
        spec = build_sdf_spec_from_airfoil(
            airfoil_xy,
            h=args.h,
            w=args.w,
            clamp=args.clamp,
            pad_x_frac=args.pad_x_frac,
            pad_y_frac=args.pad_y_frac,
        )
        sdf = SDF.airfoil_to_sdf(airfoil_xy, spec=spec)
        recon_xy = SDF.sdf_to_airfoil_points_xy(
            sdf,
            spec=spec,
            level=args.level,
            min_points=args.min_points,
            upsample_factor=args.upsample_factor,
            return_all_contours=False,
        )

        save_path = args.output_dir / f"sdf_roundtrip_{args.split}_{args.index}.png"
        title = (
            f"{args.split}[{args.index}] | "
            f"HxW={args.h}x{args.w} | clamp={args.clamp:.3f} | "
            f"pad=({args.pad_x_frac:.3f},{args.pad_y_frac:.3f})"
        )
        plot_roundtrip(airfoil_xy, sdf, recon_xy, spec, save_path, title)

        print("Saved:", save_path)
        print(
            "Spec:",
            {
                "H": spec.H,
                "W": spec.W,
                "x_min": spec.x_min,
                "x_max": spec.x_max,
                "y_min": spec.y_min,
                "y_max": spec.y_max,
                "clamp": spec.clamp,
            },
        )
        print("SDF stats:", sdf_stats(sdf))
        if recon_xy is None:
            print("Reconstruction: no contour found")
        else:
            print("Reconstruction shape:", recon_xy.shape)
            print("Contour-weighted SDF metrics:", contour_weighted_sdf_metrics(sdf, recon_xy, spec))
            print("XY roundtrip metrics:", xy_roundtrip_metrics(airfoil_xy, recon_xy))
            print("Chamfer metrics:", chamfer_distance_xy(airfoil_xy, recon_xy))


if __name__ == "__main__":
    main()
