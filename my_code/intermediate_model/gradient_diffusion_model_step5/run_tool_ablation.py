from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path


LOCAL = Path(__file__).resolve().parent

TRAIN_ARMS = (
    "x0_progress_logmag",
    "x0_progress_wavw",
    "x0_progress_early_dir",
    "x0_progress_wavy_dir",
    "x0_progress_early_wavy_dir",
)

NEXT_ARMS = (
    "x0_progress_isw4",
    "x0_progress_bigstepw",
    "x0_progress_early_bigstepw",
    "x0_progress_wavy_bigstepw",
)

LOGMAG_NEXT_ARMS = (
    "x0_progress_logmag_bigstepw",
    "x0_progress_logmag_early_bigstepw",
    "x0_progress_logmag_wavy_bigstepw",
)

BETA_SWEEP_ARMS = (
    "x0_progress_logmag_beta005",
    "x0_progress_logmag_beta002",
    "x0_progress_logmag_beta001",
)

LOGMAG_N50_SWEEP_ARMS = (
    "x0_progress_logmag001",
    "x0_progress_logmag002",
    "x0_progress_logmag010",
    "x0_progress_logmag_dir005",
    "x0_progress_logmag_early_dir005",
    "x0_progress_logmag_wavy_dir005",
    "x0_progress_logmag_wavw05",
    "x0_progress_logmag_early_bigstep_soft",
    "x0_progress_logmag_wavy_bigstep_soft",
    "x0_progress_logmag_lr5e5",
    "x0_progress_logmag_lr2e4",
    "x0_progress_logmag_wide96",
)

LOGMAG_REFINE_N50_ARMS = (
    "x0_progress_logmag_lr5e5_dir002",
    "x0_progress_logmag_lr5e5_early_dir002",
    "x0_progress_logmag_lr5e5_early_dir005",
    "x0_progress_logmag_lr5e5_wavy_dir002",
    "x0_progress_logmag_lr5e5_wavw025",
    "x0_progress_logmag_lr5e5_wavw05",
)

LOGMAG_STATE_N50_ARMS = (
    "x0_progress_logmag_stateaug025",
    "x0_progress_logmag_stateaug050",
    "x0_progress_logmag_stateaug_all025",
    "x0_progress_logmag_lr5e5_stateaug025",
    "x0_progress_logmag_lr5e5_stateaug050",
    "x0_progress_logmag_lr5e5_stateaug025_dir002",
)

LOGMAG_NEXTGEN_N50_ARMS = (
    "x0_progress_logmag_selfcond",
    "x0_progress_logmag_selfcond_lr5e5",
    "x0_progress_logmag_selfcond_stateaug025",
    "x0_progress_logmag_selfcond_lr5e5_stateaug025",
    "x0_progress_logmag_dirvec005",
    "x0_progress_logmag_early_dirvec005",
    "x0_progress_logmag_lr5e5_early_dirvec005",
    "x0_progress_logmag_early_specialist",
    "x0_progress_logmag_lr5e5_early_specialist",
)

LOGMAG_HISTORY_N50_ARMS = (
    "x0_progress_logmag_hist_init",
    "x0_progress_logmag_hist_delta",
    "x0_progress_logmag_hist_both",
)

BWD2GRAD_WAVY_DIR_N50_ARMS = (
    "x0_progress_logmag_bwd2grad",
    "x0_progress_logmag_bwd2grad_wavy_dir005",
    "x0_progress_logmag_bwd2grad_wavy_dir010",
    "x0_progress_logmag_bwd2grad_wavy_dir020",
    "x0_progress_logmag_bwd2grad_wavy_dir050",
    "x0_progress_logmag_bwd2grad_wavy_dir100",
)

BWD2GRAD_WAVY_DIR_HIGH_N50_ARMS = (
    "x0_progress_logmag_bwd2grad_wavy_dir100",
    "x0_progress_logmag_bwd2grad_wavy_dir125",
    "x0_progress_logmag_bwd2grad_wavy_dir150",
    "x0_progress_logmag_bwd2grad_wavy_dir200",
    "x0_progress_logmag_bwd2grad_wavy_dir300",
    "x0_progress_logmag_bwd2grad_wavy_dir400",
    "x0_progress_logmag_bwd2grad_wavy_dir500",
)

BWD2GRAD_WAVY_DIR150_LOGMAG_N50_ARMS = (
    "x0_progress_logmag_bwd2grad_wavy_dir150",
    "x0_progress_logmag0005_bwd2grad_wavy_dir150",
    "x0_progress_logmag001_bwd2grad_wavy_dir150",
    "x0_progress_logmag002_bwd2grad_wavy_dir150",
    "x0_progress_logmag0035_bwd2grad_wavy_dir150",
    "x0_progress_logmag0075_bwd2grad_wavy_dir150",
    "x0_progress_logmag010_bwd2grad_wavy_dir150",
)

BWD2GRAD_WAVY_DIR150_EARLY_N50_ARMS = (
    "x0_progress_logmag_bwd2grad_wavy_dir150",
    "x0_progress_logmag_bwd2grad_wavy_dir150_early0125",
    "x0_progress_logmag_bwd2grad_wavy_dir150_early025",
    "x0_progress_logmag_bwd2grad_wavy_dir150_early0375",
    "x0_progress_logmag_bwd2grad_wavy_dir150_early050",
    "x0_progress_logmag_bwd2grad_wavy_dir150_early0625",
    "x0_progress_logmag_bwd2grad_wavy_dir150_early075",
)

BEST_EARLY075_ARMS = (
    "x0_progress_logmag_bwd2grad_wavy_dir150_early075",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Prepare or run isolated gradient-model tool ablations.")
    parser.add_argument("--suite", choices=["current", "next", "logmag_next", "beta_sweep", "logmag_n50_sweep", "logmag_refine_n50", "logmag_state_n50", "logmag_nextgen_n50", "logmag_history_n50", "bwd2grad_wavy_dir_n50", "bwd2grad_wavy_dir_high_n50", "bwd2grad_wavy_dir150_logmag_n50", "bwd2grad_wavy_dir150_early_n50", "best_early075", "all"], default="current")
    parser.add_argument("--epochs", type=int, default=4500)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--n_cases", type=int, default=None)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--run", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


def command_for_arm(arm: str, args: argparse.Namespace) -> list[str]:
    cmd = [sys.executable, "run_arm.py", arm, "--epochs", str(args.epochs), "--seed", str(args.seed), "--device", args.device]
    if args.n_cases is not None:
        cmd.extend(["--n_cases", str(args.n_cases)])
    return cmd


def checkpoint_for_arm(arm: str, args: argparse.Namespace) -> Path:
    seed_tag = "" if args.seed == 42 else f"_s{args.seed}"
    if args.n_cases is not None:
        abl_tag = f"n{args.n_cases}"
    else:
        abl_tag = "frac100"
    return LOCAL / "outputs" / f"gradient_ddpm_cp128_{arm}_{abl_tag}{seed_tag}" / "best.pt"


def diag_command_for_arm(arm: str, args: argparse.Namespace) -> list[str]:
    return [
        sys.executable,
        "diag_pipeline.py",
        "--checkpoint",
        str(checkpoint_for_arm(arm, args)),
        "--only",
        "first25",
        "oracle_magnitude",
        "rollout",
        "--device",
        args.device,
    ]


def main() -> None:
    args = parse_args()
    if args.suite == "current":
        arms = TRAIN_ARMS
    elif args.suite == "next":
        arms = NEXT_ARMS
    elif args.suite == "logmag_next":
        arms = LOGMAG_NEXT_ARMS
    elif args.suite == "beta_sweep":
        arms = BETA_SWEEP_ARMS
    elif args.suite == "logmag_n50_sweep":
        arms = LOGMAG_N50_SWEEP_ARMS
    elif args.suite == "logmag_refine_n50":
        arms = LOGMAG_REFINE_N50_ARMS
    elif args.suite == "logmag_state_n50":
        arms = LOGMAG_STATE_N50_ARMS
    elif args.suite == "logmag_nextgen_n50":
        arms = LOGMAG_NEXTGEN_N50_ARMS
    elif args.suite == "logmag_history_n50":
        arms = LOGMAG_HISTORY_N50_ARMS
    elif args.suite == "bwd2grad_wavy_dir_n50":
        arms = BWD2GRAD_WAVY_DIR_N50_ARMS
    elif args.suite == "bwd2grad_wavy_dir_high_n50":
        arms = BWD2GRAD_WAVY_DIR_HIGH_N50_ARMS
    elif args.suite == "bwd2grad_wavy_dir150_logmag_n50":
        arms = BWD2GRAD_WAVY_DIR150_LOGMAG_N50_ARMS
    elif args.suite == "bwd2grad_wavy_dir150_early_n50":
        arms = BWD2GRAD_WAVY_DIR150_EARLY_N50_ARMS
    elif args.suite == "best_early075":
        arms = BEST_EARLY075_ARMS
    else:
        arms = TRAIN_ARMS + NEXT_ARMS + LOGMAG_NEXT_ARMS + BETA_SWEEP_ARMS + LOGMAG_N50_SWEEP_ARMS + LOGMAG_REFINE_N50_ARMS + LOGMAG_STATE_N50_ARMS + LOGMAG_NEXTGEN_N50_ARMS + LOGMAG_HISTORY_N50_ARMS + BWD2GRAD_WAVY_DIR_N50_ARMS + BWD2GRAD_WAVY_DIR_HIGH_N50_ARMS + BWD2GRAD_WAVY_DIR150_LOGMAG_N50_ARMS + BWD2GRAD_WAVY_DIR150_EARLY_N50_ARMS + BEST_EARLY075_ARMS
    commands = [command_for_arm(arm, args) for arm in arms]
    diag_commands = [diag_command_for_arm(arm, args) for arm in arms]
    print("Isolated train arms:")
    for arm, cmd in zip(arms, commands):
        print(f"{arm}:")
        print("  " + " ".join(cmd))
    print("\nPost-training diagnostics:")
    for arm, cmd in zip(arms, diag_commands):
        print(f"{arm}:")
        print("  " + " ".join(cmd))
    if args.dry_run or not args.run:
        print("\nLaunch these in separate GPU jobs to test each tool alone.")
        return
    for arm, cmd in zip(arms, commands):
        log_dir = LOCAL / "outputs" / "tool_ablation_logs"
        log_dir.mkdir(parents=True, exist_ok=True)
        log_path = log_dir / f"{arm}_seed{args.seed}.log"
        with log_path.open("w", encoding="utf-8") as log:
            subprocess.Popen(cmd, cwd=str(LOCAL), stdout=log, stderr=subprocess.STDOUT)
        print(f"started {arm}, log={log_path}")


if __name__ == "__main__":
    main()
