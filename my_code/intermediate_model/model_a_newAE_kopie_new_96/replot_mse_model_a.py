"""
Post-process model A dataefficiency true_vs_generated plots to add per-case MSE
in the 'generated final' title.

Reads MSE from the existing per-sample CSV — no model reload needed.

Usage:
    cd model_a_newAE_kopie_new
    python replot_mse_model_a.py              # dry-run
    OVERWRITE=1 python replot_mse_model_a.py  # write files

Optional env vars:
    DATAEFF_OUTPUTS   path to dataefficiency/outputs (default: ../dataefficiency/outputs)
    PATTERN           glob pattern (default: model_a_newAE_kopie_new_96_n*)
    OVERWRITE         1 to write; anything else = dry-run
"""
from __future__ import annotations

import csv
import os
import sys
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont
import matplotlib.font_manager as _fm

THIS_DIR = Path(__file__).resolve().parent

OVERWRITE = os.environ.get("OVERWRITE", "0") == "1"
DATAEFF_OUT = Path(os.environ.get(
    "DATAEFF_OUTPUTS",
    str(THIS_DIR.parent / "dataefficiency" / "outputs"),
))
PATTERN = os.environ.get("PATTERN", "model_a_newAE_kopie_new_96_n*")

PLOT_FILENAME = "true_vs_generated_bezier_airfoils_a_new.png"
CSV_FILENAME  = "block_a_airfoil_statistics_per_sample_a_new.csv"
CASE_INDICES  = [108, 67, 52, 119, 42]

# --- Image layout (2400x2500 px, 5 rows x 3 cols, dpi=200) ---
IMG_W, IMG_H = 2400, 2500
PANEL_W = IMG_W // 3   # 800
PANEL_H = IMG_H // 5   # 500
COL2_X  = 2 * PANEL_W  # 1600 — left edge of col 2

# y pixel where 'generated final' title text starts for each of the 5 rows.
# Measured empirically from the rendered PNG.
TITLE_Y_STARTS = [127, 601, 1076, 1550, 2025]

# Clearance zone within col-2 panel (absolute x).
# Stays right of x=1820 to avoid the 'alpha true' annotation on the left.
CLEAR_X1 = 1820
CLEAR_X2 = 2220

# Font — resolve via matplotlib's font_manager so it works on any cluster.
# Falls back to static paths if font_manager is unavailable.
_TITLE_FONT_SIZE = 32   # px — matches matplotlib axes.titlesize='large' at 200 dpi


def _load_font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    # Primary: let matplotlib find DejaVuSans (works in any venv with matplotlib)
    try:
        path = _fm.findfont(_fm.FontProperties(family="DejaVu Sans"))
        if path and Path(path).exists():
            return ImageFont.truetype(path, size)
    except Exception:
        pass
    # Fallbacks
    for path in [
        "/System/Library/Fonts/Supplemental/Arial.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/usr/share/fonts/dejavu/DejaVuSans.ttf",
    ]:
        if Path(path).exists():
            return ImageFont.truetype(path, size)
    print("[font] WARNING: no TrueType font found — falling back to PIL bitmap font (will look small)")
    return ImageFont.load_default()


TITLE_FONT = _load_font(_TITLE_FONT_SIZE)
LINE_H = TITLE_FONT.getbbox("Ag")[3] + 4  # height of one line + small gap


def read_mse_from_csv(csv_path: Path) -> dict[int, float]:
    """Return {sample_index: xy_mse} for the 5 case indices."""
    mse = {}
    try:
        with csv_path.open(encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for row in reader:
                idx = int(row["sample_index"])
                if idx in CASE_INDICES:
                    mse[idx] = float(row["xy_mse"])
    except Exception as e:
        print(f"  [warn] could not read CSV {csv_path}: {e}")
    return mse


def add_mse_to_image(src: Path, mse_by_idx: dict[int, float]) -> Image.Image:
    """Open src PNG, paint MSE into each row's 'generated final' title, return Image."""
    img = Image.open(src).convert("RGB")
    w, h = img.size
    if (w, h) != (IMG_W, IMG_H):
        print(f"  [warn] unexpected image size {w}x{h} (expected {IMG_W}x{IMG_H}); using relative positions")

    draw = ImageDraw.Draw(img)

    for row_i, case_idx in enumerate(CASE_INDICES):
        title_y = TITLE_Y_STARTS[row_i]
        mse_val = mse_by_idx.get(case_idx)
        if mse_val is None:
            print(f"  [warn] no MSE for case_idx={case_idx} in CSV — skipping row {row_i}")
            continue

        mse_str = f"mse={mse_val:.1e}"

        # Clear the title area (white rectangle).
        clear_y1 = title_y - 14
        clear_y2 = title_y + LINE_H * 2 + 8
        draw.rectangle([CLEAR_X1, clear_y1, CLEAR_X2, clear_y2], fill=(255, 255, 255))

        # Draw line 1: "generated final" (centered in col-2 panel)
        col2_center = COL2_X + PANEL_W // 2
        draw.text(
            (col2_center, title_y),
            "generated final",
            fill=(0, 0, 0),
            font=TITLE_FONT,
            anchor="mt",  # middle-top
        )

        # Draw line 2: "mse=X.Xe-XX"
        draw.text(
            (col2_center, title_y + LINE_H),
            mse_str,
            fill=(0, 0, 0),
            font=TITLE_FONT,
            anchor="mt",
        )

    return img


def process_run(run_dir: Path) -> None:
    plot_path = run_dir / "plots" / "bezier_test" / PLOT_FILENAME
    csv_path  = run_dir / "metrics"  / "csv" / CSV_FILENAME

    if not plot_path.exists():
        print(f"  [skip] plot not found: {plot_path}")
        return
    if not csv_path.exists():
        print(f"  [skip] CSV not found: {csv_path}")
        return

    mse_by_idx = read_mse_from_csv(csv_path)
    if not mse_by_idx:
        print(f"  [skip] no MSE values read from CSV: {csv_path}")
        return

    found_indices = sorted(mse_by_idx.keys())
    missing = [i for i in CASE_INDICES if i not in mse_by_idx]
    if missing:
        print(f"  [warn] missing MSE for indices {missing}")

    mode = "WRITE" if OVERWRITE else "dry"
    print(f"[{mode}] {run_dir.name}  indices={found_indices}")

    if not OVERWRITE:
        return

    # --- Backup current PNG (once, never overwrite) ---
    bak_orig = plot_path.with_suffix(plot_path.suffix + ".bak_before_mse_replot")
    if not bak_orig.exists():
        bak_orig.write_bytes(plot_path.read_bytes())
        print(f"  [backup-orig] {bak_orig.name}")

    # --- Add MSE to current PNG (which may already have AoA labels) ---
    img = add_mse_to_image(plot_path, mse_by_idx)
    img.save(plot_path, format="PNG")
    print(f"  -> {plot_path.name}")

    # --- Also update the clean-source backup so re-running relabeling preserves MSE ---
    for bak_suffix in (
        ".bak_fixed_aoa_labels",
        ".bak_fixed_alpha_labels",
        ".bak_aoa_path_labels",
        ".bak_clean",
    ):
        bak_path = plot_path.with_suffix(plot_path.suffix + bak_suffix)
        if bak_path.exists():
            # back up the backup before we modify it
            bak_bak = bak_path.with_suffix(bak_path.suffix + ".bak_before_mse_replot")
            if not bak_bak.exists():
                bak_bak.write_bytes(bak_path.read_bytes())
                print(f"  [backup-bak] {bak_bak.name}")
            # add MSE to the backup (clean version, no AoA labels)
            bak_img = add_mse_to_image(bak_path, mse_by_idx)
            bak_img.save(bak_path, format="PNG")
            print(f"  [backup-mse] {bak_path.name}")


def main() -> None:
    if not OVERWRITE:
        print("DRY-RUN — set OVERWRITE=1 to write files\n")

    if not DATAEFF_OUT.exists():
        print(f"[error] dataefficiency outputs dir not found: {DATAEFF_OUT}")
        sys.exit(1)

    run_dirs = sorted(d for d in DATAEFF_OUT.glob(PATTERN) if d.is_dir())
    if not run_dirs:
        print(f"[warn] no dirs matched '{PATTERN}' under {DATAEFF_OUT}")
        return

    print(f"Found {len(run_dirs)} run(s)\n")
    for run_dir in run_dirs:
        process_run(run_dir)

    print("\ndone.")


if __name__ == "__main__":
    main()
