"""
Regenerate chainplot_inference.png for one finished gradient-DDPM dataefficiency run.

This only rewrites:
    <run_dir>/plots/bezier_test/chainplot_inference.png

It loads <run_dir>/best.pt, rebuilds the checkpoint state, and calls
plot_chainplot_inference with the checkpoint seed and existing sample selection.
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import torch

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

from gradient_diffusion_model.diag_analyse import load_from_checkpoint
from gradient_diffusion_model.plotting import plot_chainplot_inference
from gradient_diffusion_model.utils import pick_device


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Overwrite chainplot_inference.png for one dataefficiency run."
    )
    parser.add_argument("--run_dir", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--data_dir", default=None)
    parser.add_argument("--n_steps", type=int, default=3)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--backup", action="store_true")
    args = parser.parse_args()

    os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")

    run_dir = args.run_dir.resolve()
    ckpt = run_dir / "best.pt"
    plot_path = run_dir / "plots" / "bezier_test" / "chainplot_inference.png"

    if not ckpt.exists():
        print(f"[skip] missing checkpoint: {ckpt}")
        return
    if plot_path.exists() and not args.overwrite:
        print(f"[skip] exists, use --overwrite: {plot_path}")
        return

    device = pick_device(args.device if (args.device != "cuda" or torch.cuda.is_available()) else "cpu")
    print(f"[chainplot] loading {ckpt}")
    cfg, ae, net, ddpm, stats, test_ds, test_pairs = load_from_checkpoint(
        str(ckpt), device, args.data_dir
    )

    plot_path.parent.mkdir(parents=True, exist_ok=True)
    if args.backup and plot_path.exists():
        backup = plot_path.with_suffix(plot_path.suffix + ".bak_before_chainplot_replot")
        if not backup.exists():
            backup.write_bytes(plot_path.read_bytes())
            print(f"[chainplot] backup -> {backup}")

    plot_chainplot_inference(
        ae, net, ddpm, test_ds, test_pairs, stats, cfg, device,
        plot_path, n_steps=args.n_steps, seed=cfg.seed,
    )
    print(f"[chainplot] wrote {plot_path}")


if __name__ == "__main__":
    main()
