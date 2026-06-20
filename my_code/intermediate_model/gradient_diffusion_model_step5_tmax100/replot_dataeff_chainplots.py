"""
Regenerate renamed chain plots for one finished gradient-DDPM dataefficiency run.

This rewrites:
    <run_dir>/plots/bezier_test/train_with_q_sample.png
    <run_dir>/plots/bezier_test/generating_delta_sampler_ddim.png

It loads <run_dir>/best.pt and rebuilds the checkpoint state without retraining.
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
from gradient_diffusion_model.plotting import (
    plot_chainplot_inference,
    plot_ddim_delta_sampler_chain,
)
from gradient_diffusion_model.utils import pick_device


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Overwrite chainplot_inference.png for one dataefficiency run."
    )
    parser.add_argument("--run_dir", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--data_dir", default=None)
    parser.add_argument("--n_steps", type=int, default=3)
    parser.add_argument("--idx", type=int, default=108)
    parser.add_argument("--ddim_case_num", type=int, default=None)
    parser.add_argument("--ddim_slice_curr", type=int, default=None)
    parser.add_argument("--plot", choices=("both", "train", "ddim"), default="both")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--backup", action="store_true")
    args = parser.parse_args()

    os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")

    run_dir = args.run_dir.resolve()
    ckpt = run_dir / "best.pt"
    plot_dir = run_dir / "plots" / "bezier_test"
    train_plot = plot_dir / "train_with_q_sample.png"
    ddim_plot = plot_dir / "generating_delta_sampler_ddim.png"
    if args.plot == "train":
        plot_paths = [train_plot]
    elif args.plot == "ddim":
        plot_paths = [ddim_plot]
    else:
        plot_paths = [train_plot, ddim_plot]

    if not ckpt.exists():
        print(f"[skip] missing checkpoint: {ckpt}")
        return
    if not args.overwrite:
        print("[dry-run] would write:")
        for path in plot_paths:
            status = "overwrite" if path.exists() else "create"
            print(f"  [{status}] {path}")
        return

    device = pick_device(args.device if (args.device != "cuda" or torch.cuda.is_available()) else "cpu")
    print(f"[chainplot] loading {ckpt}")
    cfg, ae, net, ddpm, stats, test_ds, test_pairs = load_from_checkpoint(
        str(ckpt), device, args.data_dir
    )

    plot_dir.mkdir(parents=True, exist_ok=True)
    if args.backup:
        for plot_path in plot_paths:
            if plot_path.exists():
                backup = plot_path.with_suffix(plot_path.suffix + ".bak_before_chainplot_replot")
                if not backup.exists():
                    backup.write_bytes(plot_path.read_bytes())
                    print(f"[chainplot] backup -> {backup}")

    if args.plot in ("both", "train"):
        plot_chainplot_inference(
            ae, net, ddpm, test_ds, test_pairs, stats, cfg, device,
            train_plot, n_steps=args.n_steps, seed=cfg.seed,
        )
        print(f"[chainplot] wrote {train_plot}")
    if args.plot in ("both", "ddim"):
        plot_ddim_delta_sampler_chain(
            ae, net, ddpm, test_ds, test_pairs, stats, cfg, device,
            ddim_plot,
            idx=min(int(args.idx), len(test_ds) - 1),
            case_num=args.ddim_case_num,
            slice_curr_value=args.ddim_slice_curr,
            seed=cfg.seed,
        )
        print(f"[chainplot] wrote {ddim_plot}")


if __name__ == "__main__":
    main()
