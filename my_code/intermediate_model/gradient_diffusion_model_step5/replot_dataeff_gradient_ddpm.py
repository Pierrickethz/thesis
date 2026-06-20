"""
Regenerate the true_vs_generated plot for all gradient_ddpm dataefficiency runs
WITHOUT retraining — loads best.pt via load_from_checkpoint and calls
plot_true_vs_generated with selected_case_indices=[108, 67, 52, 119, 42].

Usage:
    cd gradient_diffusion_model_step5
    python replot_dataeff_gradient_ddpm.py              # dry-run (lists what it would do)
    OVERWRITE=1 python replot_dataeff_gradient_ddpm.py  # actually write files

Optional env vars:
    DATAEFF_OUTPUTS   path to dataefficiency/outputs (default: ../dataefficiency/outputs)
    PATTERN           glob pattern for run dirs (default: gradient_ddpm_cp128_x0_progress_logmag_bwd2grad_wavy_dir150_early075_n*)
    DEVICE            cuda / cpu (default: cuda)
    OVERWRITE         set to 1 to write; any other value = dry-run
    DELTA_CLIP        rollout delta clip for generated column (default: 0.075; use 0.0 for unclipped)
    PLOT_FILENAME     output filename under plots/bezier_test/
"""
from __future__ import annotations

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
from gradient_diffusion_model.plotting import plot_true_vs_generated

# ──────────────────────────────────────────────────────────────────────────────
OVERWRITE      = os.environ.get("OVERWRITE", "0") == "1"
DEVICE         = os.environ.get("DEVICE", "cuda" if torch.cuda.is_available() else "cpu")
DATAEFF_OUT    = Path(os.environ.get(
    "DATAEFF_OUTPUTS",
    str(THIS_DIR.parent / "dataefficiency" / "outputs"),
))
PATTERN        = os.environ.get(
    "PATTERN",
    "gradient_ddpm_cp128_x0_progress_logmag_bwd2grad_wavy_dir150_early075_n*",
)

PLOT_FILENAME  = os.environ.get("PLOT_FILENAME", "true_vs_generated_bezier_airfoils_gradient_ddpm.png")
CASE_INDICES   = [108, 67, 52, 119, 42]
DDIM_STEPS     = 5
DELTA_CLIP     = float(os.environ.get("DELTA_CLIP", "0.075"))

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")

# ──────────────────────────────────────────────────────────────────────────────

def replot_run(run_dir: Path) -> None:
    ckpt = run_dir / "best.pt"
    if not ckpt.exists():
        print(f"  [skip] no best.pt in {run_dir.name}")
        return

    plot_path = run_dir / "plots" / "bezier_test" / PLOT_FILENAME

    mode = "WRITE" if OVERWRITE else "dry"
    print(f"[{mode}] {run_dir.name}")

    if not OVERWRITE:
        return

    print(f"  loading checkpoint …")
    cfg, ae, net, ddpm, stats, test_ds, test_pairs = load_from_checkpoint(
        str(ckpt), DEVICE,
    )

    # back up the OLD plot (3-row) exactly once, before we touch anything
    if plot_path.exists():
        bak_orig = plot_path.with_suffix(plot_path.suffix + ".bak_before_5row_replot")
        if not bak_orig.exists():
            bak_orig.write_bytes(plot_path.read_bytes())
            print(f"  [backup-orig] {bak_orig.name}")

    plot_path.parent.mkdir(parents=True, exist_ok=True)
    print(f"  plotting {len(CASE_INDICES)} rows with delta_clip={DELTA_CLIP:g} …")
    plot_true_vs_generated(
        ae, net, ddpm, test_ds, test_pairs, stats, cfg, DEVICE,
        plot_path,
        selected_case_indices=CASE_INDICES,
        use_rollout_final=True,
        rollout_ddim_steps=DDIM_STEPS,
        rollout_delta_clip=DELTA_CLIP,
        seed=cfg.seed,
    )
    print(f"  -> {plot_path}")

    # Refresh ALL relabeling-script backups with the new 5-row plot.
    # Without this, an existing .bak_clean from a pre-replot labeling run would
    # still hold the old 3-row (current/next) content and the relabeling step
    # would write that stale content back over the new plot.
    for suf in (".bak_clean", ".bak_fixed_aoa_labels",
                ".bak_aoa_path_labels", ".bak_fixed_alpha_labels"):
        bak = plot_path.with_suffix(plot_path.suffix + suf)
        if bak.exists():
            bak.write_bytes(plot_path.read_bytes())
            print(f"  [backup-refresh] {bak.name}")


def main() -> None:
    if not OVERWRITE:
        print("DRY-RUN — set OVERWRITE=1 to actually write files\n")

    if not DATAEFF_OUT.exists():
        print(f"[error] dataefficiency outputs dir not found: {DATAEFF_OUT}")
        sys.exit(1)

    run_dirs = sorted(d for d in DATAEFF_OUT.glob(PATTERN) if d.is_dir())
    if not run_dirs:
        print(f"[warn] no dirs matched '{PATTERN}' under {DATAEFF_OUT}")
        return

    print(f"Found {len(run_dirs)} run(s) matching '{PATTERN}'\n")
    for run_dir in run_dirs:
        replot_run(run_dir)

    print("\ndone.")


if __name__ == "__main__":
    main()
