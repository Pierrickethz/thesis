"""Replot the current-to-final XY MSE figure from the saved progress CSV,
overriding the clipped (tau=0.075) final value to the rollout-eval value
(4.491e-5) used in the Model B results table, so figure and table agree.

Curves are taken verbatim from the saved CSV; only the clip=0.075 annotation
final value (and its drop %) is overridden. clip=0 is unchanged.
"""
from __future__ import annotations

import csv
import os
import tempfile
from pathlib import Path

import numpy as np

os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "matplotlib-cache"))
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

THIS_DIR = Path(__file__).resolve().parent
RUN_DIR = THIS_DIR.parent / "dataefficiency" / "outputs" / "gradient_ddpm_cp128_x0_progress_logmag_bwd2grad_wavy_dir150_early075_n748"
CSV_PATH = RUN_DIR / "diag_pipeline" / "rollout_current_to_final_xy_mse" / "test_rollout_current_to_final_xy_mse_progress.csv"
OVERLEAF_PNG = THIS_DIR.parent.parent.parent / "Overleaf" / "figures" / "rollout_current_to_final_xy_mse_progress.png"

COLORS = {0.075: "#6f3fb3", 0.0: "#e377c2"}
# clip -> (start, final) used ONLY for the annotation box.
# clip=0.075 final overridden 4.432e-5 -> 4.491e-5 (rollout-eval / table value).
ANNOT = {0.075: (7.112167e-5, 4.491e-5), 0.0: (7.112167e-5, 4.882027e-5)}


def clip_label(v: float) -> str:
    return f"clip={v:g}"


def clip_color(v: float) -> str:
    for k, c in COLORS.items():
        if abs(float(v) - k) < 1e-12:
            return c
    return "#6f3fb3" if v > 0 else "#e377c2"


def load_curves(path: Path):
    rows = {}
    with path.open() as f:
        for r in csv.DictReader(f):
            clip = float(r["delta_clip"])
            rows.setdefault(clip, []).append(
                (float(r["progress"]), float(r["mean"]), float(r["std"]))
            )
    for clip in rows:
        rows[clip].sort(key=lambda t: t[0])
    return rows


def main() -> None:
    curves = load_curves(CSV_PATH)
    fig, ax = plt.subplots(figsize=(10.6, 5.8))
    for clip in sorted(curves, reverse=True):
        color = clip_color(clip)
        label = clip_label(clip)
        arr = np.asarray(curves[clip], dtype=np.float64)
        x, mean, std = arr[:, 0], arr[:, 1], arr[:, 2]
        ax.fill_between(x, np.maximum(mean - std, 0.0), mean + std, color=color, alpha=0.16,
                        label=f"{label} mean +/- std")
        ax.plot(x, mean, color=color, linewidth=2.3, label=f"{label} mean")

    ax.axhline(0.0, color="black", linewidth=1.0, linestyle="--", alpha=0.75, label="true final target (MSE=0)")
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 0.00017)
    ax.set_xlabel("rollout trajectory progress (0 = initial airfoil, 1 = current final airfoil)")
    ax.set_ylabel("decoded XY MSE(current rollout airfoil, true final airfoil)")
    ax.set_title("Model B Step5: current-to-final decoded XY MSE over all test cases")
    ax.grid(alpha=0.24)
    ax.legend(loc="best", fontsize=8)

    drop_text = []
    for clip in sorted(ANNOT, reverse=True):
        start, final = ANNOT[clip]
        pct = 100.0 * (start - final) / abs(start)
        drop_text.append(f"{clip_label(clip)}: {start:.2e} -> {final:.2e} ({pct:.1f}% drop)")
    ax.text(0.02, 0.04, "\n".join(drop_text), transform=ax.transAxes, ha="left", va="bottom",
            fontsize=9, bbox={"boxstyle": "round,pad=0.35", "facecolor": "white",
                              "edgecolor": "#bbbbbb", "alpha": 0.88})

    fig.tight_layout()
    OVERLEAF_PNG.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OVERLEAF_PNG, dpi=180)
    plt.close(fig)
    print(f"[done] wrote {OVERLEAF_PNG}")
    for clip in sorted(ANNOT, reverse=True):
        start, final = ANNOT[clip]
        print(f"  clip={clip:g}: {start:.3e} -> {final:.3e} ({100*(start-final)/start:.1f}% drop)")


if __name__ == "__main__":
    main()
