"""Diagnose where the CP128 wavy Bezier AE struggles.

Creates one combined figure:
  - top rows: tip and tail zooms for the worst AE reconstructions
  - bottom rows: histograms of absolute errors for the same airfoil statistics
    used in the Model-A/DDM metrics summary.

Run on the cluster:
    cd /cluster/home/pdeboer/thesis/my_code/intermediate_model/wavy_ae
    python ae_tip_tail_stat_diagnosis.py
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from compare_aes import load_ae
from wavy_ae.data import load_raw_splits, renorm_batch
from wavy_ae.metrics import ae_roundtrip, renorm_airfoil, split_upper_lower


HERE = Path(__file__).resolve().parent
DEFAULT_DATA_DIR = Path("/cluster/home/pdeboer/thesis/external/OptimizingDiffusionSciTech2024-main/data/biased_data")
DEFAULT_CKPT = HERE / "outputs" / "wavy_ae_cp128" / "wavy_ae_best.pt"
STAT_KEYS = [
    "max_thickness",
    "mean_thickness",
    "x_max_thickness",
    "max_camber_abs",
    "mean_camber",
    "x_max_camber_abs",
    "le_thickness_mean",
    "le_thickness_max",
    "le_camber_mean",
]
STAT_LABELS = {
    "max_thickness": "max thickness",
    "mean_thickness": "mean thickness",
    "x_max_thickness": "x @ max thickness",
    "max_camber_abs": "max |camber|",
    "mean_camber": "mean camber",
    "x_max_camber_abs": "x @ max |camber|",
    "le_thickness_mean": "LE mean thickness",
    "le_thickness_max": "LE max thickness",
    "le_camber_mean": "LE mean camber",
}


def airfoil_statistics(points_xy, le_x_threshold=0.10):
    """Same statistic definitions as model_a_newAE_kopie_new.metrics."""
    split = split_upper_lower(points_xy)
    if split is None:
        return None
    x, yu, yl = split
    thickness = yu - yl
    camber = 0.5 * (yu + yl)
    le_mask = x <= le_x_threshold
    return {
        "max_thickness": float(np.max(thickness)),
        "mean_thickness": float(np.mean(thickness)),
        "x_max_thickness": float(x[np.argmax(thickness)]),
        "max_camber_abs": float(np.max(np.abs(camber))),
        "mean_camber": float(np.mean(camber)),
        "x_max_camber_abs": float(x[np.argmax(np.abs(camber))]),
        "le_thickness_mean": float(np.mean(thickness[le_mask])) if np.sum(le_mask) >= 3 else float("nan"),
        "le_thickness_max": float(np.max(thickness[le_mask])) if np.sum(le_mask) >= 3 else float("nan"),
        "le_camber_mean": float(np.mean(camber[le_mask])) if np.sum(le_mask) >= 3 else float("nan"),
    }


def _region_mse(target, recon, x_lo, x_hi):
    rt = renorm_airfoil(target)
    rr = renorm_airfoil(recon)
    if rt is None or rr is None or rt.shape != rr.shape:
        return float("nan")
    mask = (rt[0] >= x_lo) & (rt[0] <= x_hi)
    if np.sum(mask) < 3:
        return float("nan")
    return float(np.mean((rt[:, mask] - rr[:, mask]) ** 2))


def compute_rows(targets, recons):
    rows = []
    errors = {k: [] for k in STAT_KEYS}
    signed = {k: [] for k in STAT_KEYS}
    valid_stats = 0
    for i, (target, recon) in enumerate(zip(targets, recons)):
        target_r = renorm_airfoil(target)
        recon_r = renorm_airfoil(recon)
        if target_r is None or recon_r is None:
            continue
        if target_r.shape == recon_r.shape:
            xy_mse = float(np.mean((target_r - recon_r) ** 2))
        else:
            xy_mse = float("nan")
        row = {
            "sample_index": int(i),
            "xy_mse": xy_mse,
            "tip_mse_x0_0p1": _region_mse(target_r, recon_r, 0.0, 0.1),
            "tail_mse_x0p9_1": _region_mse(target_r, recon_r, 0.9, 1.0),
        }
        st_true = airfoil_statistics(target_r)
        st_rec = airfoil_statistics(recon_r)
        if st_true is not None and st_rec is not None:
            valid_stats += 1
            for key in STAT_KEYS:
                tv = float(st_true.get(key, float("nan")))
                rv = float(st_rec.get(key, float("nan")))
                err = rv - tv
                row[f"{key}_true"] = tv
                row[f"{key}_reconstructed"] = rv
                row[f"{key}_error"] = err
                row[f"{key}_abs_error"] = abs(err)
                if np.isfinite(err):
                    signed[key].append(err)
                    errors[key].append(abs(err))
        rows.append(row)
    return rows, errors, signed, valid_stats


def save_csv(rows, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = sorted({k for row in rows for k in row.keys()})
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def write_summary(rows, errors, signed, valid_stats, out_json: Path, ckpt: Path, data_dir: Path):
    out = {
        "checkpoint": str(ckpt),
        "data_dir": str(data_dir),
        "n_samples": int(len(rows)),
        "n_valid_airfoil_statistics": int(valid_stats),
        "xy_mse_mean": float(np.nanmean([r.get("xy_mse", np.nan) for r in rows])),
        "tip_mse_x0_0p1_mean": float(np.nanmean([r.get("tip_mse_x0_0p1", np.nan) for r in rows])),
        "tail_mse_x0p9_1_mean": float(np.nanmean([r.get("tail_mse_x0p9_1", np.nan) for r in rows])),
        "airfoil_statistics_reconstructed_vs_true": {},
        "airfoil_statistics_abs_error": {},
    }
    for key in STAT_KEYS:
        vals_abs = np.asarray(errors[key], dtype=np.float32)
        vals_signed = np.asarray(signed[key], dtype=np.float32)
        out["airfoil_statistics_abs_error"][key] = {
            "mean": float(np.nanmean(vals_abs)) if vals_abs.size else float("nan"),
            "median": float(np.nanmedian(vals_abs)) if vals_abs.size else float("nan"),
            "p90": float(np.nanpercentile(vals_abs, 90)) if vals_abs.size else float("nan"),
            "max": float(np.nanmax(vals_abs)) if vals_abs.size else float("nan"),
        }
        out["airfoil_statistics_reconstructed_vs_true"][key] = {
            "bias_reconstructed_minus_true": float(np.nanmean(vals_signed)) if vals_signed.size else float("nan"),
        }
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(out, indent=2), encoding="utf-8")


def _plot_zoom(ax, target, recon, title, xlim):
    target_r = renorm_airfoil(target)
    recon_r = renorm_airfoil(recon)
    ax.plot(target_r[0], target_r[1], color="black", lw=1.4, label="target")
    ax.plot(recon_r[0], recon_r[1], color="#9467bd", lw=1.25, label="AE recon")
    ax.set_xlim(*xlim)
    mask = (target_r[0] >= xlim[0]) & (target_r[0] <= xlim[1])
    ys = [target_r[1, mask], recon_r[1, mask]]
    ycat = np.concatenate([y for y in ys if y.size])
    if ycat.size:
        pad = max(0.004, 0.15 * float(np.ptp(ycat)))
        ax.set_ylim(float(np.min(ycat)) - pad, float(np.max(ycat)) + pad)
    ax.set_title(title, fontsize=9)
    ax.grid(alpha=0.25)


def make_plot(targets, recons, rows, errors, out_png: Path, n_examples: int):
    order = np.argsort([
        -max(
            float(r.get("tip_mse_x0_0p1", np.nan)) if np.isfinite(r.get("tip_mse_x0_0p1", np.nan)) else -1.0,
            float(r.get("tail_mse_x0p9_1", np.nan)) if np.isfinite(r.get("tail_mse_x0p9_1", np.nan)) else -1.0,
        )
        for r in rows
    ])
    selected = [int(rows[i]["sample_index"]) for i in order[:n_examples]]

    fig = plt.figure(figsize=(17, 12))
    gs = fig.add_gridspec(5, 6, height_ratios=[1.05, 1.05, 1.0, 1.0, 1.0])

    for col, idx in enumerate(selected[:3]):
        row = next(r for r in rows if int(r["sample_index"]) == idx)
        ax_tip = fig.add_subplot(gs[0, col * 2])
        ax_tail = fig.add_subplot(gs[0, col * 2 + 1])
        _plot_zoom(ax_tip, targets[idx], recons[idx], f"idx {idx} tip | mse={row['tip_mse_x0_0p1']:.1e}", (-0.005, 0.10))
        _plot_zoom(ax_tail, targets[idx], recons[idx], f"idx {idx} tail | mse={row['tail_mse_x0p9_1']:.1e}", (0.90, 1.005))
        if col == 0:
            ax_tip.legend(fontsize=8, loc="best")

    for col, idx in enumerate(selected[3:6]):
        row = next(r for r in rows if int(r["sample_index"]) == idx)
        ax_tip = fig.add_subplot(gs[1, col * 2])
        ax_tail = fig.add_subplot(gs[1, col * 2 + 1])
        _plot_zoom(ax_tip, targets[idx], recons[idx], f"idx {idx} tip | mse={row['tip_mse_x0_0p1']:.1e}", (-0.005, 0.10))
        _plot_zoom(ax_tail, targets[idx], recons[idx], f"idx {idx} tail | mse={row['tail_mse_x0p9_1']:.1e}", (0.90, 1.005))

    for j, key in enumerate(STAT_KEYS):
        ax = fig.add_subplot(gs[2 + j // 3, (j % 3) * 2:(j % 3) * 2 + 2])
        vals = np.asarray(errors[key], dtype=np.float32)
        vals = vals[np.isfinite(vals)]
        if vals.size:
            ax.hist(vals, bins=40, color="#9467bd", alpha=0.82)
            ax.axvline(float(np.mean(vals)), color="black", lw=1.1, label=f"mean {np.mean(vals):.2e}")
            ax.axvline(float(np.percentile(vals, 90)), color="#d62728", lw=1.1, ls="--", label=f"p90 {np.percentile(vals, 90):.2e}")
        ax.set_title(STAT_LABELS[key], fontsize=9)
        ax.set_xlabel("|AE recon - true|")
        ax.set_ylabel("count")
        ax.grid(axis="y", alpha=0.25)
        ax.legend(fontsize=7)

    fig.suptitle("CP128 wavy AE: tip/tail zooms and airfoil-statistic reconstruction errors", fontsize=13)
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.97))
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=220)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CKPT)
    parser.add_argument("--out", type=Path, default=HERE / "outputs" / "wavy_ae_cp128" / "ae_tip_tail_stat_diagnosis.png")
    parser.add_argument("--csv", type=Path, default=HERE / "outputs" / "wavy_ae_cp128" / "ae_tip_tail_stat_errors.csv")
    parser.add_argument("--json", type=Path, default=HERE / "outputs" / "wavy_ae_cp128" / "ae_tip_tail_stat_summary.json")
    parser.add_argument("--split", choices=["train", "val", "test", "all"], default="test")
    parser.add_argument("--max_samples", type=int, default=0, help="0 = all samples from selected split")
    parser.add_argument("--n_examples", type=int, default=6)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()

    device = torch.device(args.device if (args.device != "cuda" or torch.cuda.is_available()) else "cpu")
    af_train, af_val, af_test = load_raw_splits(args.data_dir)
    split_map = {"train": af_train, "val": af_val, "test": af_test}
    if args.split == "all":
        airfoils = np.concatenate([af_train, af_val, af_test], axis=0)
    else:
        airfoils = split_map[args.split]
    targets = renorm_batch(np.asarray(airfoils, dtype=np.float32))
    if args.max_samples and args.max_samples > 0:
        targets = targets[: int(args.max_samples)]

    ae, ncp = load_ae(args.checkpoint, device, n_control_points=128)
    recons_raw = ae_roundtrip(ae, targets, device)
    recons = []
    keep = []
    for i, rec in enumerate(recons_raw):
        rec_r = renorm_airfoil(rec)
        if rec_r is None:
            continue
        recons.append(rec_r)
        keep.append(i)
    targets = targets[np.asarray(keep, dtype=np.int64)]
    recons = np.asarray(recons, dtype=np.float32)

    rows, errors, signed, valid_stats = compute_rows(targets, recons)
    save_csv(rows, args.csv)
    write_summary(rows, errors, signed, valid_stats, args.json, args.checkpoint, args.data_dir)
    make_plot(targets, recons, rows, errors, args.out, n_examples=max(1, int(args.n_examples)))

    print(f"[ae] checkpoint={args.checkpoint} ({ncp} CP)")
    print(f"[data] split={args.split} n={len(targets)} valid_stats={valid_stats}")
    print(f"[plot] {args.out}")
    print(f"[csv]  {args.csv}")
    print(f"[json] {args.json}")


if __name__ == "__main__":
    main()
