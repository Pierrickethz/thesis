"""Replot Model-A worst tip-error cases from saved diagnostic predictions.

This is a lightweight plotting helper: it does not rerun inference. It reads
``diag_predictions_a.npz``, selects the largest leading-edge tip errors, and
writes both the full-airfoil view and a zoomed tip view.

Example:
    cd /cluster/home/pdeboer/thesis/my_code/intermediate_model
    python -u replot_model_a_worst_tip_zoom.py
"""
from __future__ import annotations

import argparse
import csv
import os
import sys
import tempfile
from pathlib import Path

tmp_cache = Path(tempfile.gettempdir())
os.environ.setdefault("MPLCONFIGDIR", str(tmp_cache / "matplotlib-cache"))
os.environ.setdefault("XDG_CACHE_HOME", str(tmp_cache))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


THIS_DIR = Path(__file__).resolve().parent
MODEL_A_DIR = THIS_DIR / "model_a_newAE_kopie_new"
DEFAULT_RUN_DIR = THIS_DIR / "dataefficiency" / "outputs" / "model_a_newAE_kopie_new_n748"

sys.path.insert(0, str(MODEL_A_DIR))
import metrics as model_a_metrics  # noqa: E402
import model as model_a  # noqa: E402


def write_csv(rows: list[dict], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def tip_error_l2(pred_xy: np.ndarray, true_xy: np.ndarray) -> float:
    pred_r = model_a_metrics.renorm_airfoil(pred_xy)
    true_r = model_a_metrics.renorm_airfoil(true_xy)
    if pred_r is None or true_r is None:
        return float("nan")
    if pred_r.shape != true_r.shape or not np.all(np.isfinite(pred_r)) or not np.all(np.isfinite(true_r)):
        return float("nan")
    return model_a.contour_extreme_x_error_l2(pred_r, true_r, "tip")


def set_tip_zoom(ax, pred_r: np.ndarray | None, true_r: np.ndarray | None, tip_xmax: float) -> None:
    ys = []
    for pts in (true_r, pred_r):
        if pts is None:
            continue
        mask = pts[0] <= float(tip_xmax)
        if np.any(mask):
            ys.append(pts[1, mask])
    if ys:
        y = np.concatenate(ys)
        lo = float(np.min(y))
        hi = float(np.max(y))
        pad = max(0.012, 0.18 * (hi - lo))
        ax.set_ylim(lo - pad, hi + pad)
    ax.set_xlim(-0.005, float(tip_xmax))


def plot_cases(rows: list[dict], pred_xy: np.ndarray, true_xy: np.ndarray, out: Path, tip_zoom: bool, tip_xmax: float) -> None:
    n = len(rows)
    fig, axes = plt.subplots(n, 1, figsize=(6.8, 3.0 * n), squeeze=False)
    for ax, row in zip(axes[:, 0], rows):
        i = int(row["sample_index"])
        pred_r = model_a_metrics.renorm_airfoil(pred_xy[i])
        true_r = model_a_metrics.renorm_airfoil(true_xy[i])
        if true_r is not None:
            ax.plot(true_r[0], true_r[1], color="black", linewidth=1.8, label="true final")
        if pred_r is not None:
            ax.plot(pred_r[0], pred_r[1], color="#9467bd", linewidth=1.8, label="pred final")
        if tip_zoom:
            set_tip_zoom(ax, pred_r, true_r, tip_xmax)
        ax.set_aspect("equal", adjustable="box")
        ax.grid(alpha=0.2)
        suffix = " | tip zoom" if tip_zoom else ""
        ax.set_title(f"case {row['case_num']} | tip_error_l2={row['tip_error_l2']:.6g}{suffix}")
        ax.legend(loc="best")
    fig.tight_layout()
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=180)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", type=Path, default=DEFAULT_RUN_DIR)
    parser.add_argument("--pred-npz", type=Path, default=None)
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--top-k", type=int, default=3)
    parser.add_argument("--tip-xmax", type=float, default=0.18)
    args = parser.parse_args()

    pred_npz = args.pred_npz or (args.run_dir / "diag_predictions_a.npz")
    out_dir = args.out or (args.run_dir / "tip_error_zoom_eval")
    d = np.load(pred_npz)
    pred_xy = np.asarray(d["xy_pred_final"], dtype=np.float32)
    true_xy = np.asarray(d["xy_true_final"], dtype=np.float32)
    case_nums = np.asarray(d["case_nums"], dtype=np.int64)

    rows = []
    for i, case_num in enumerate(case_nums):
        rows.append(
            {
                "sample_index": int(i),
                "case_num": int(case_num),
                "tip_error_l2": float(tip_error_l2(pred_xy[i], true_xy[i])),
            }
        )
    worst_rows = sorted([r for r in rows if np.isfinite(r["tip_error_l2"])], key=lambda r: r["tip_error_l2"], reverse=True)[
        : int(args.top_k)
    ]

    out_dir.mkdir(parents=True, exist_ok=True)
    write_csv(worst_rows, out_dir / f"worst_tip_error_top{int(args.top_k)}.csv")
    plot_cases(worst_rows, pred_xy, true_xy, out_dir / f"worst_tip_error_top{int(args.top_k)}.png", False, args.tip_xmax)
    plot_cases(
        worst_rows,
        pred_xy,
        true_xy,
        out_dir / f"worst_tip_error_top{int(args.top_k)}_tip_zoom.png",
        True,
        args.tip_xmax,
    )
    print(f"[done] wrote {out_dir}")
    for row in worst_rows:
        print(f"case={row['case_num']} tip_error_l2={row['tip_error_l2']:.8f}")


if __name__ == "__main__":
    main()
