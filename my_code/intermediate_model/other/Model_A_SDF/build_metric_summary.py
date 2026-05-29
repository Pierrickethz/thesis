"""Aggregate the JSON / CSV outputs of a Model_A_SDF run into one readable summary.

Mirrors the structure of the reference `metrics_summary_readable.json` used for the
bezier-latent AE+DDM comparison. The AE block is replaced by an `SDF` block describing
the direct-SDF representation (grid spec, delta normalization, conditioning normalization).
The `DDM` block matches field-for-field where possible.

Run on the cluster after a training run:

    python3 /cluster/home/pdeboer/thesis/my_code/intermediate_model/Model_A_SDF/build_metric_summary.py \
        --output-dir /cluster/home/pdeboer/thesis/outputs/Model_A_SDF/frac100

Without --output-dir the script defaults to `<repo_root>/outputs/Model_A_SDF/frac100`.

The script also runs automatically at the end of `model.main()`.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd


def _load_json(path: Path) -> dict | None:
    if not path.exists():
        return None
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def compute_plateau(loss_series: np.ndarray, smooth_window: int = 200, future_window: int = 200) -> dict:
    """Replicate the plateau metrics from the reference summary.

    - Smooths the loss with a centered rolling mean of width `smooth_window`.
    - `best_epoch_smooth` / `best_loss_smooth` come from the global minimum of the smoothed loss.
    - `plateau_epoch_rel_Xpct` is the smallest epoch e such that, over the next `future_window`
      epochs, the smoothed loss is within X% of the future minimum at every step. In other words,
      the earliest epoch from which the smoothed loss is already "essentially converged" up to
      a tolerance, looking `future_window` epochs ahead.
    """
    loss = np.asarray(loss_series, dtype=np.float64)
    n = int(loss.size)
    if n < 2:
        return {
            "smooth_window": smooth_window,
            "future_window": future_window,
            "best_epoch_smooth": int(np.argmin(loss)) if n else 0,
            "best_loss_smooth": float(np.min(loss)) if n else float("nan"),
            "plateau_epoch_rel_1pct": 0,
            "plateau_epoch_rel_0p5pct": 0,
            "note": "loss series too short for plateau analysis",
        }

    w = max(1, min(smooth_window, n))
    kernel = np.ones(w) / w
    pad_left = w // 2
    pad_right = w - 1 - pad_left
    padded = np.concatenate([np.full(pad_left, loss[0]), loss, np.full(pad_right, loss[-1])])
    smooth = np.convolve(padded, kernel, mode="valid")
    smooth = smooth[: n]

    best_idx = int(np.argmin(smooth))
    best_loss = float(smooth[best_idx])

    fw = max(1, min(future_window, n))

    def first_plateau(rel_tol: float) -> int:
        for e in range(n):
            window_end = min(n, e + fw)
            window = smooth[e:window_end]
            if window.size == 0:
                continue
            future_min = float(np.min(window))
            if float(smooth[e]) <= (1.0 + rel_tol) * future_min:
                return int(e)
        return int(best_idx)

    return {
        "smooth_window": int(w),
        "future_window": int(fw),
        "best_epoch_smooth": best_idx,
        "best_loss_smooth": best_loss,
        "plateau_epoch_rel_1pct": first_plateau(0.01),
        "plateau_epoch_rel_0p5pct": first_plateau(0.005),
    }


def build_summary(output_dir: Path) -> dict:
    metrics_dir = output_dir / "metrics"
    csv_dir = metrics_dir  # this pipeline keeps CSV and JSON in the same dir

    sdf_spec = _load_json(metrics_dir / "sdf_spec_direct_sdf.json")
    delta_norm_stats = _load_json(metrics_dir / "delta_norm_stats_direct_sdf.json")
    condition_norm_stats = _load_json(metrics_dir / "condition_norm_stats_direct_sdf.json")
    test_noise_metrics = _load_json(metrics_dir / "test_noise_metrics_direct_sdf.json")
    generation_metrics = _load_json(metrics_dir / "generation_metrics_direct_sdf.json")
    history_json = _load_json(metrics_dir / "training_history_direct_sdf.json")
    run_metadata = _load_json(output_dir / "run_metadata.json")
    ddm_run_config = _load_json(output_dir / "ddm_run_config.json")
    conditioning_response = _load_json(metrics_dir / "conditioning_response_diagnostic.json")

    history_csv = csv_dir / "training_history_direct_sdf.csv"
    per_sample_csv = csv_dir / "block_a_airfoil_statistics_per_sample_direct_sdf.csv"

    ddm_plateau: dict
    if history_json is not None and "val_total" in history_json and len(history_json["val_total"]) > 0:
        ddm_plateau = compute_plateau(
            np.asarray(history_json["val_total"], dtype=np.float64),
            smooth_window=min(200, len(history_json["val_total"])),
            future_window=min(200, len(history_json["val_total"])),
        )
    elif history_csv.exists():
        df = pd.read_csv(history_csv)
        if "val_total" in df.columns:
            ddm_plateau = compute_plateau(
                df["val_total"].to_numpy(dtype=np.float64),
                smooth_window=min(200, len(df)),
                future_window=min(200, len(df)),
            )
        else:
            ddm_plateau = {"note": "training_history_direct_sdf.csv has no val_total column"}
    else:
        ddm_plateau = {"note": "no training history available"}

    sdf_block = {
        "representation": "direct sdf 64x64",
        "spec": sdf_spec,
        "delta_norm_stats": delta_norm_stats,
        "condition_norm_stats": condition_norm_stats,
    }

    ddm_history = {
        "training_history_csv": str(history_csv.relative_to(output_dir)) if history_csv.exists() else None,
        "airfoil_statistics_per_sample_csv": str(per_sample_csv.relative_to(output_dir)) if per_sample_csv.exists() else None,
        "n_epochs_recorded": (
            int(len(history_json["val_total"]))
            if history_json is not None and "val_total" in history_json
            else None
        ),
    }
    if ddm_run_config is not None:
        ddm_history["ddm_run_config"] = ddm_run_config

    ddm_block = {
        "test_noise_metrics": test_noise_metrics,
        "generation_metrics": generation_metrics,
        "plateau": ddm_plateau,
        "history": ddm_history,
        "conditioning_response": conditioning_response,
    }

    summary = {
        "SDF": sdf_block,
        "DDM": ddm_block,
    }
    if run_metadata is not None:
        summary["run_metadata"] = run_metadata
    return summary


def write_summary(output_dir: Path) -> Path:
    summary = build_summary(output_dir)
    out_path = output_dir / "metrics_summary_readable.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, default=str)
    return out_path


def main():
    parser = argparse.ArgumentParser(description="Build a readable metric summary for Model_A_SDF.")
    parser.add_argument(
        "--output-dir",
        type=str,
        default=None,
        help="Path to a Model_A_SDF run output directory (the parent of metrics/). "
        "Defaults to <repo_root>/outputs/Model_A_SDF/frac100.",
    )
    args = parser.parse_args()

    if args.output_dir is None:
        repo_root = Path(__file__).resolve().parents[3]
        output_dir = repo_root / "outputs" / "Model_A_SDF" / "frac100"
    else:
        output_dir = Path(args.output_dir).expanduser().resolve()

    if not output_dir.exists():
        raise SystemExit(f"output dir does not exist: {output_dir}")

    out_path = write_summary(output_dir)
    print(f"Wrote {out_path}")


if __name__ == "__main__":
    main()
