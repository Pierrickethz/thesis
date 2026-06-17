"""
Relabel alpha labels in all dataefficiency true_vs_generated plots.

Reads AoA_Path.metrics from metrics_summary_readable.json and overwrites
the existing "alpha true / alpha gen" text boxes with the mean values.
Positions are fixed for 2400x2500 plots (5 rows, matplotlib dpi=200).

Usage:
    python relabel_dataefficiency_aoa_plots.py          # dry-run
    OVERWRITE=1 python relabel_dataefficiency_aoa_plots.py
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

# ──────────────────────────────────────────────────────────────────────────────
# Config
# ──────────────────────────────────────────────────────────────────────────────

OVERWRITE = os.environ.get("OVERWRITE", "0") == "1"

THIS_DIR      = Path(__file__).resolve().parent
INTERMEDIATE  = THIS_DIR.parent
DATAEFF_OUT   = INTERMEDIATE / "dataefficiency" / "outputs"

# Expected image size produced by the training plotting code (dpi=200, 5 rows)
EXPECTED_W, EXPECTED_H = 2400, 2500
N_ROWS = 5

# Pixel coordinates of the alpha-label text in each row (detected from reference).
# Format: (x_left, y_top) for 2400x2500 images.
# White erase box extends: x [x_left-8 .. x_left+220], y [y_top-5 .. y_top+50]
LABEL_POSITIONS = [
    (1627, 183),
    (1627, 657),
    (1627, 1132),
    (1627, 1606),
    (1627, 2080),
]
ERASE_W = 230   # px wide enough to cover "alpha true=-2.256"
ERASE_H =  52   # px tall enough for 2 lines + leading

# Font size that matches matplotlib fontsize=8 @ dpi=200 (≈21 px per line)
FONT_SIZE = 18

# Plot filenames per model type
PLOT_FILE = {
    "model_a": "true_vs_generated_bezier_airfoils_a_new.png",
    "model_b": "true_vs_generated_bezier_airfoils_gradient_ddpm.png",
}

# Backup suffix (use existing clean backup if present)
BACKUP_SUFFIXES = [
    ".bak_fixed_aoa_labels",
    ".bak_aoa_path_labels",
    ".bak_fixed_alpha_labels",
    ".bak_clean",
]

# ──────────────────────────────────────────────────────────────────────────────
# Helpers
# ──────────────────────────────────────────────────────────────────────────────

def _load_font() -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    for path in (
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/System/Library/Fonts/Supplemental/Arial.ttf",
        "/System/Library/Fonts/Helvetica.ttc",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
    ):
        try:
            return ImageFont.truetype(path, FONT_SIZE)
        except Exception:
            pass
    return ImageFont.load_default()


def _clean_source(plot_path: Path) -> Path:
    """Return the original (pre-relabeling) backup, or create one."""
    for suf in BACKUP_SUFFIXES:
        bak = plot_path.with_suffix(plot_path.suffix + suf)
        if bak.exists():
            return bak
    # No backup yet — create one now from the current (possibly dirty) file.
    bak = plot_path.with_suffix(plot_path.suffix + ".bak_clean")
    bak.write_bytes(plot_path.read_bytes())
    print(f"  [backup] created {bak.name}")
    return bak


def _classify_run(name: str) -> str | None:
    """Return 'model_a' or 'model_b' based on folder name prefix."""
    if name.startswith("model_a_newAE_kopie_new_n"):
        return "model_a"
    if name.startswith("gradient_ddpm_"):
        return "model_b"
    return None


def _read_aoa_metrics(json_path: Path) -> tuple[float, float] | tuple[None, None]:
    """
    Read (true_mean, pred_mean) from metrics_summary_readable.json.
    Model A stores them as direct_aoa_true_mean / direct_aoa_pred_mean.
    Model B stores them as final_aoa_true_mean  / final_aoa_pred_mean.
    """
    try:
        data = json.loads(json_path.read_text(encoding="utf-8"))
    except Exception as e:
        print(f"  [warn] could not read {json_path}: {e}")
        return None, None

    metrics = data.get("AoA_Path", {}).get("metrics", {})
    if not metrics:
        return None, None

    for prefix in ("direct_aoa", "final_aoa"):
        t = metrics.get(f"{prefix}_true_mean")
        p = metrics.get(f"{prefix}_pred_mean")
        if t is not None and p is not None:
            return float(t), float(p)

    return None, None


def relabel_plot(plot_path: Path, true_mean: float, pred_mean: float) -> None:
    src = _clean_source(plot_path)
    im  = Image.open(src).convert("RGB")
    w, h = im.size

    if (w, h) != (EXPECTED_W, EXPECTED_H):
        # Scale positions proportionally for non-standard image sizes.
        sx, sy = w / EXPECTED_W, h / EXPECTED_H
        positions = [(int(x * sx), int(y * sy)) for x, y in LABEL_POSITIONS]
        ew = int(ERASE_W * sx)
        eh = int(ERASE_H * sy)
    else:
        positions = LABEL_POSITIONS
        ew, eh = ERASE_W, ERASE_H

    draw = ImageDraw.Draw(im)
    font = _load_font()
    text = f"alpha true={true_mean:.3f}\nalpha gen={pred_mean:.3f}"

    for (x, y) in positions:
        # Erase existing label with a white rectangle.
        draw.rectangle([x - 4, y - 3, x + ew, y + eh], fill="white")
        # Draw new label.
        draw.text((x, y), text, fill="black", font=font)

    im.save(plot_path)


# ──────────────────────────────────────────────────────────────────────────────
# Main
# ──────────────────────────────────────────────────────────────────────────────

def process_run(run_dir: Path) -> None:
    model_type = _classify_run(run_dir.name)
    if model_type is None:
        return

    json_path = run_dir / "metrics" / "metrics_summary_readable.json"
    if not json_path.exists():
        return

    true_mean, pred_mean = _read_aoa_metrics(json_path)
    if true_mean is None:
        print(f"[skip] no AoA_Path metrics  {run_dir.name}")
        return

    plot_path = run_dir / "plots" / "bezier_test" / PLOT_FILE[model_type]
    if not plot_path.exists():
        print(f"[skip] plot not found        {run_dir.name}")
        return

    print(f"[{'WRITE' if OVERWRITE else 'dry'}] {run_dir.name}")
    print(f"       true={true_mean:.3f}  pred={pred_mean:.3f}  ({model_type})")

    if OVERWRITE:
        relabel_plot(plot_path, true_mean, pred_mean)
        print(f"       -> {plot_path.name}")


def main() -> None:
    if not OVERWRITE:
        print("DRY-RUN — set OVERWRITE=1 to actually write files\n")

    if not DATAEFF_OUT.exists():
        print(f"[error] outputs dir not found: {DATAEFF_OUT}")
        sys.exit(1)

    runs = sorted(d for d in DATAEFF_OUT.iterdir() if d.is_dir())
    for run_dir in runs:
        process_run(run_dir)

    print("\ndone.")


if __name__ == "__main__":
    main()
