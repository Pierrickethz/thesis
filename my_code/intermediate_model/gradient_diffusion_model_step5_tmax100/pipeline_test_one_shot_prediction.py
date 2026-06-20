"""Teacher-forced one-shot prediction diagnostics for the Step5 Gradient-DDPM.

This pipeline evaluates the question:
    given a noisy version of the true delta at each diffusion timestep, can the
    model reconstruct the clean delta?

It writes:
    - MSE-over-timestep plots for normalized/raw delta
    - predicted-vs-true delta magnitude plots
    - a small geometry plot for selected test pairs

Run on cluster, for example:

python my_code/intermediate_model/gradient_diffusion_model_step5/pipeline_test_one_shot_prediction.py \
  --checkpoint /cluster/home/pdeboer/thesis/my_code/intermediate_model/dataefficiency/outputs_new/gradient_ddpm_cp128_x0_progress_logmag_bwd2grad_wavy_dir150_early075_n748/best.pt \
  --data-dir /cluster/home/pdeboer/thesis/external/OptimizingDiffusionSciTech2024-main/data/biased_data \
  --device cuda \
  --batch-size 128
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path


THIS_DIR = Path(__file__).resolve().parent
INTERMEDIATE_DIR = THIS_DIR.parent
ONE_SHOT_DIR = INTERMEDIATE_DIR / "test_inference_delta_mse_progress"
RUN_NAME = "gradient_ddpm_cp128_x0_progress_logmag_bwd2grad_wavy_dir150_early075_tmax100_n748"


def default_checkpoint() -> Path:
    outputs_new = INTERMEDIATE_DIR / "dataefficiency" / "outputs_new" / RUN_NAME / "best.pt"
    if outputs_new.exists():
        return outputs_new
    return INTERMEDIATE_DIR / "dataefficiency" / "outputs" / RUN_NAME / "best.pt"


def default_data_dir() -> Path:
    cluster = Path("/cluster/home/pdeboer/thesis/external/OptimizingDiffusionSciTech2024-main/data/biased_data")
    if cluster.exists():
        return cluster
    return Path("/Users/pierrickdeboer/Desktop/Bachelor Thesis/OptimizingDiffusionSciTech2024-main/data/biased_data")


def run(cmd: list[str]) -> None:
    print("\n[pipeline]", " ".join(cmd), flush=True)
    env = os.environ.copy()
    env["DATA_INVESTIGATION_GRADIENT_REPO"] = str(THIS_DIR)
    subprocess.run(cmd, check=True, env=env)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, default=default_checkpoint())
    parser.add_argument("--data-dir", type=Path, default=default_data_dir())
    parser.add_argument("--split", choices=["train", "val", "test"], default="test")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--max-pairs", type=int, default=0, help="0 = all pairs")
    parser.add_argument("--pair-indices", type=int, nargs="*", default=[0, 400, 1200])
    parser.add_argument("--inference-progress", type=float, default=1.0)
    parser.add_argument(
        "--denoise-timesteps",
        type=int,
        nargs="*",
        default=None,
        help="Optional concrete DDPM t values for geometry plots, e.g. 30 500 1000.",
    )
    parser.add_argument("--seed", type=int, default=123)
    parser.add_argument("--out", type=Path, default=THIS_DIR / "outputs" / "one_shot_prediction")
    parser.add_argument(
        "--mse-mode",
        choices=["teacher_forced", "reverse", "both"],
        default="teacher_forced",
        help="MSE diagnostic mode: teacher-forced q_sample, free reverse chain from pure noise, or both.",
    )
    parser.add_argument("--skip-mse", action="store_true")
    parser.add_argument("--skip-geometry", action="store_true")
    args = parser.parse_args()

    mse_script = ONE_SHOT_DIR / "test_inference_delta_mse_progress.py"
    geom_script = ONE_SHOT_DIR / "plot_single_step_geometry.py"
    if not mse_script.exists() or not geom_script.exists():
        raise FileNotFoundError(
            "Expected one-shot helper scripts in "
            f"{ONE_SHOT_DIR}. Did you pull the latest intermediate_model files?"
        )

    print(f"[pipeline] checkpoint={args.checkpoint}")
    print(f"[pipeline] data_dir={args.data_dir}")
    print(f"[pipeline] out={args.out}")

    if not args.skip_mse:
        cmd = [
            sys.executable,
            str(mse_script),
            "--checkpoint",
            str(args.checkpoint),
            "--data-dir",
            str(args.data_dir),
            "--split",
            args.split,
            "--batch-size",
            str(args.batch_size),
            "--device",
            args.device,
            "--mode",
            args.mse_mode,
            "--seed",
            str(args.seed),
            "--out",
            str(args.out / "mse_progress"),
        ]
        if args.max_pairs > 0:
            cmd.extend(["--max-pairs", str(args.max_pairs)])
        run(cmd)

    if not args.skip_geometry:
        cmd = [
            sys.executable,
            str(geom_script),
            "--checkpoint",
            str(args.checkpoint),
            "--data-dir",
            str(args.data_dir),
            "--split",
            args.split,
            "--device",
            args.device,
            "--inference-progress",
            str(args.inference_progress),
            "--seed",
            str(args.seed),
            "--out",
            str(args.out / "single_step_geometry"),
        ]
        if args.pair_indices:
            cmd.append("--pair-indices")
            cmd.extend(str(i) for i in args.pair_indices)
        if args.denoise_timesteps:
            cmd.append("--denoise-timesteps")
            cmd.extend(str(t) for t in args.denoise_timesteps)
        run(cmd)

    print(f"\n[pipeline] done. Outputs written to: {args.out}")


if __name__ == "__main__":
    main()
