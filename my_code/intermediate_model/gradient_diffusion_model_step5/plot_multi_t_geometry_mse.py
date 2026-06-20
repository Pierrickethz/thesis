"""Plot teacher-forced geometry MSE versus explicit DDPM noise level t.

This reads the per-timestep summary files produced by
plot_single_step_geometry.py with --denoise-timesteps, for example:

    test_single_step_geometry_t0030_summary.json
    test_single_step_geometry_t0500_summary.json
    test_single_step_geometry_t0999_requested1000_summary.json

and writes a compact MSE-vs-t plot into the same directory by default.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import tempfile
from pathlib import Path
from typing import Any

import numpy as np

tmp_cache = Path(tempfile.gettempdir())
os.environ.setdefault("MPLCONFIGDIR", str(tmp_cache / "matplotlib-cache"))
os.environ.setdefault("XDG_CACHE_HOME", str(tmp_cache))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def load_rows(input_dir: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for path in sorted(input_dir.glob("*_single_step_geometry_t*_summary.json")):
        data = json.loads(path.read_text(encoding="utf-8"))
        denoise_t = data.get("denoise_t")
        if denoise_t is None:
            match = re.search(r"_t(\d+)", path.name)
            denoise_t = int(match.group(1)) if match else None
        if denoise_t is None:
            continue
        rows.append(
            {
                "path": str(path),
                "denoise_t": int(denoise_t),
                "requested_denoise_t": data.get("requested_denoise_t"),
                "mean_mse_norm": float(data.get("mean_mse_norm", np.nan)),
                "mean_mse_raw": float(data.get("mean_mse_raw", np.nan)),
                "mean_xy_mse_pred_original": float(data.get("mean_xy_mse_pred_original", np.nan)),
                "mean_xy_mse_pred_true_decoded": float(data.get("mean_xy_mse_pred_true_decoded", np.nan)),
                "mean_xy_mse_ae_floor": float(data.get("mean_xy_mse_ae_floor", np.nan)),
                "mean_delta_l2_ratio": float(data.get("mean_delta_l2_ratio", np.nan)),
            }
        )
    rows.sort(key=lambda row: row["denoise_t"])
    if not rows:
        raise FileNotFoundError(f"No *_single_step_geometry_t*_summary.json files found in {input_dir}")
    return rows


def plot_rows(rows: list[dict[str, Any]], out_png: Path) -> None:
    t = np.asarray([r["denoise_t"] for r in rows], dtype=np.float64)
    xy_original = np.asarray([r["mean_xy_mse_pred_original"] for r in rows], dtype=np.float64)
    xy_decoded = np.asarray([r["mean_xy_mse_pred_true_decoded"] for r in rows], dtype=np.float64)
    ae_floor = np.asarray([r["mean_xy_mse_ae_floor"] for r in rows], dtype=np.float64)
    raw = np.asarray([r["mean_mse_raw"] for r in rows], dtype=np.float64)

    fig, ax1 = plt.subplots(figsize=(8.8, 5.2))
    ax1.plot(t, xy_original, marker="o", linewidth=2.0, color="#6f3fb3", label="XY-MSE pred vs original SLSQP next")
    ax1.plot(t, xy_decoded, marker="s", linewidth=1.7, color="#2f2f2f", label="XY-MSE pred vs AE true next")
    ax1.plot(t, ae_floor, marker=".", linewidth=1.3, color="#2ca02c", label="AE floor")
    ax1.set_xlabel("DDPM noise level t (0 = almost clean, T-1 = most noisy)")
    ax1.set_ylabel("airfoil XY-MSE")
    ax1.grid(alpha=0.25)

    ax2 = ax1.twinx()
    ax2.plot(t, raw, marker="^", linewidth=1.5, color="#d62728", alpha=0.78, label="raw latent-delta MSE")
    ax2.set_ylabel("raw latent-delta MSE")

    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, loc="best")
    ax1.set_title("Teacher-forced one-step geometry error vs noise level")
    fig.tight_layout()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=180)
    plt.close(fig)


def write_csv(rows: list[dict[str, Any]], out_csv: Path) -> None:
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    keys = [k for k in rows[0].keys() if k != "path"] + ["path"]
    with out_csv.open("w", encoding="utf-8") as f:
        f.write(",".join(keys) + "\n")
        for row in rows:
            f.write(",".join(str(row.get(k, "")) for k in keys) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("input_dir", type=Path, help="Directory containing *_single_step_geometry_t*_summary.json")
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()

    rows = load_rows(args.input_dir)
    out_png = args.out or args.input_dir / "single_step_geometry_mse_vs_noise_t.png"
    plot_rows(rows, out_png)
    write_csv(rows, out_png.with_suffix(".csv"))
    print(f"[multi-t-mse] wrote {out_png}")
    print(f"[multi-t-mse] wrote {out_png.with_suffix('.csv')}")


if __name__ == "__main__":
    main()
