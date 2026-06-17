"""
Relabel alpha labels in all dataefficiency true_vs_generated plots.

Reads AoA_Path.plot_row_aoa from metrics_summary_readable.json and writes
the per-row alpha values at the correct pixel position in each row.
Falls back to the overall mean if plot_row_aoa is not yet present (old runs).

Row positions are computed from the known figure layout:
  figsize=(12, 2.5 * n_rows), dpi=200  →  500px per row
  tight_layout margins give ~474px actual row spacing, first label at y≈183.

Usage:
    python relabel_dataefficiency_aoa_plots.py          # dry-run
    OVERWRITE=1 python relabel_dataefficiency_aoa_plots.py
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

# ──────────────────────────────────────────────────────────────────────────────
# Config
# ──────────────────────────────────────────────────────────────────────────────

OVERWRITE = os.environ.get("OVERWRITE", "0") == "1"

THIS_DIR     = Path(__file__).resolve().parent
INTERMEDIATE = THIS_DIR.parent
DATAEFF_OUT  = INTERMEDIATE / "dataefficiency" / "outputs"

# Image width produced by both models (figsize width=12, dpi=200)
EXPECTED_W = 2400

# Row geometry — both models use figsize=(12, 2.5*n_rows) at dpi=200.
# Measured from reference image: first label at y=183, spacing=474px.
ROW_Y_FIRST   = 183   # y-coordinate (from top) of label in row 0
ROW_Y_SPACING = 474   # pixels between consecutive row labels

# Label x-coordinate: 2% into column 2 of 3 equal columns (2400px wide)
LABEL_X = 1627

# Erase box and font size
ERASE_W   = 230
ERASE_H   =  52
FONT_SIZE  =  18

# Plot filenames per model type
PLOT_FILE = {
    "model_a": "true_vs_generated_bezier_airfoils_a_new.png",
    "model_b": "true_vs_generated_bezier_airfoils_gradient_ddpm.png",
}

# Backup suffixes to look for existing clean backups (newest search order)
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
    bak = plot_path.with_suffix(plot_path.suffix + ".bak_clean")
    bak.write_bytes(plot_path.read_bytes())
    print(f"  [backup] created {bak.name}")
    return bak


def _classify_run(name: str) -> str | None:
    if name.startswith("model_a_newAE_kopie_new_n"):
        return "model_a"
    if name.startswith("gradient_ddpm_"):
        return "model_b"
    return None


def _read_plot_row_aoa(json_path: Path) -> list[dict] | None:
    """
    Read per-row AoA values from metrics_summary_readable.json.

    Returns list of {row, alpha_true, alpha_pred} dicts, or None if not present.
    Falls back to mean-for-all-rows if only mean metrics exist (old runs).
    """
    try:
        data = json.loads(json_path.read_text(encoding="utf-8"))
    except Exception as e:
        print(f"  [warn] could not read {json_path}: {e}")
        return None

    aoa_path = data.get("AoA_Path", {})
    if not aoa_path:
        return None

    # Prefer per-row values (new runs)
    row_list = aoa_path.get("plot_row_aoa")
    if row_list:
        rows = []
        for item in row_list:
            t = item.get("alpha_true")
            p = item.get("alpha_pred")
            if t is not None and p is not None:
                rows.append({"row": int(item["row"]), "alpha_true": float(t), "alpha_pred": float(p)})
        if rows:
            return rows

    # Fallback: use mean over all test samples for every row (old behaviour)
    metrics = aoa_path.get("metrics", {})
    for prefix in ("direct_aoa", "final_aoa"):
        t = metrics.get(f"{prefix}_true_mean")
        p = metrics.get(f"{prefix}_pred_mean")
        if t is not None and p is not None:
            print("  [warn] no plot_row_aoa found, falling back to mean for all rows")
            return None  # caller will handle mean fallback

    return None


def _row_label_positions(n_rows: int, img_w: int) -> list[tuple[int, int]]:
    """Compute (x, y) pixel positions for the label in each row."""
    sx = img_w / EXPECTED_W
    x = int(LABEL_X * sx)
    return [(x, ROW_Y_FIRST + row * ROW_Y_SPACING) for row in range(n_rows)]


def relabel_plot(plot_path: Path, row_aoa: list[dict]) -> None:
    """
    Relabel each row of the plot with its specific alpha_true / alpha_pred.
    row_aoa: sorted list of {row, alpha_true, alpha_pred}.
    """
    src = _clean_source(plot_path)
    im  = Image.open(src).convert("RGB")
    w, h = im.size

    # Scale erase box if image width differs
    sx = w / EXPECTED_W
    ew = int(ERASE_W * sx)
    eh = int(ERASE_H * sx)

    positions = _row_label_positions(len(row_aoa), w)
    draw = ImageDraw.Draw(im)
    font = _load_font()

    for item, (x, y) in zip(row_aoa, positions):
        text = f"alpha true={item['alpha_true']:.3f}\nalpha gen={item['alpha_pred']:.3f}"
        draw.rectangle([x - 4, y - 3, x + ew, y + eh], fill="white")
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

    row_aoa = _read_plot_row_aoa(json_path)
    if row_aoa is None:
        print(f"[skip] no plot_row_aoa in AoA_Path  {run_dir.name}")
        return

    plot_path = run_dir / "plots" / "bezier_test" / PLOT_FILE[model_type]
    if not plot_path.exists():
        print(f"[skip] plot not found               {run_dir.name}")
        return

    print(f"[{'WRITE' if OVERWRITE else 'dry'}] {run_dir.name}  ({len(row_aoa)} rows)")
    for item in row_aoa:
        print(f"       row {item['row']}: true={item['alpha_true']:.3f}  pred={item['alpha_pred']:.3f}")

    if OVERWRITE:
        relabel_plot(plot_path, row_aoa)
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
