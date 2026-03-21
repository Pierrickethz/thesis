from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from components import SDF


DEFAULT_H = 32
DEFAULT_W = 32
DEFAULT_CLAMP = 0.10
DEFAULT_PAD_X_FRAC = 0.05
DEFAULT_PAD_Y_FRAC = 0.10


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
    fig, ax = plt.subplots(1, 3, figsize=(14, 4.5))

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
        aspect="auto",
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


def main() -> None:
    script_dir = Path(__file__).resolve().parent
    repo_root = script_dir.parent.parent

    default_airfoil_pkl = repo_root / "data" / "biased_data" / "train_test_val_airfoils.pkl"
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
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)

    airfoil_xy = load_airfoil_from_pickle(args.airfoil_pkl, args.split, args.index)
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
    print(
        "SDF stats:",
        {
            "min": float(np.min(sdf)),
            "max": float(np.max(sdf)),
            "mean": float(np.mean(sdf)),
            "neg_frac": float(np.mean(sdf < 0.0)),
            "near_zero_frac": float(np.mean(np.abs(sdf) < 0.01)),
        },
    )
    if recon_xy is None:
        print("Reconstruction: no contour found")
    else:
        print("Reconstruction shape:", recon_xy.shape)


if __name__ == "__main__":
    main()
