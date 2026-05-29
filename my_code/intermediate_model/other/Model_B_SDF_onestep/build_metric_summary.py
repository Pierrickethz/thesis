"""Build one readable metrics summary for a `model_b_sdf_onestep` run.

The goal is to collect the most important outputs of the run into one
`metrics_summary_readable.json` so results can be inspected without opening
many separate JSON/CSV files.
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
    smooth = np.convolve(padded, kernel, mode="valid")[:n]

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


def _safe_float(x):
    try:
        return float(x)
    except Exception:
        return None


def summarize_history(history_json: dict | None, history_csv: Path) -> dict:
    if history_json is not None and "val_total" in history_json and len(history_json["val_total"]) > 0:
        plateau = compute_plateau(
            np.asarray(history_json["val_total"], dtype=np.float64),
            smooth_window=min(200, len(history_json["val_total"])),
            future_window=min(200, len(history_json["val_total"])),
        )
        return {
            "n_epochs_recorded": int(len(history_json["val_total"])),
            "final": {
                "train_total": _safe_float(history_json["train_total"][-1]) if history_json.get("train_total") else None,
                "val_total": _safe_float(history_json["val_total"][-1]) if history_json.get("val_total") else None,
                "train_latent": _safe_float(history_json["train_latent"][-1]) if history_json.get("train_latent") else None,
                "val_latent": _safe_float(history_json["val_latent"][-1]) if history_json.get("val_latent") else None,
                "train_delta_recon": _safe_float(history_json["train_delta_recon"][-1]) if history_json.get("train_delta_recon") else None,
                "val_delta_recon": _safe_float(history_json["val_delta_recon"][-1]) if history_json.get("val_delta_recon") else None,
                "train_direction": _safe_float(history_json["train_direction"][-1]) if history_json.get("train_direction") else None,
                "val_direction": _safe_float(history_json["val_direction"][-1]) if history_json.get("val_direction") else None,
            },
            "best": {
                "best_val_total": _safe_float(np.min(history_json["val_total"])) if history_json.get("val_total") else None,
                "best_val_epoch": int(np.argmin(history_json["val_total"])) if history_json.get("val_total") else None,
            },
            "plateau": plateau,
            "training_history_csv": str(history_csv),
        }

    if history_csv.exists():
        df = pd.read_csv(history_csv)
        out = {"training_history_csv": str(history_csv), "n_epochs_recorded": int(len(df))}
        if "val_total" in df.columns and len(df) > 0:
            out["plateau"] = compute_plateau(
                df["val_total"].to_numpy(dtype=np.float64),
                smooth_window=min(200, len(df)),
                future_window=min(200, len(df)),
            )
        return out

    return {"note": "no training history available"}


def summarize_per_sample_csv(per_sample_csv: Path) -> dict | None:
    if not per_sample_csv.exists():
        return None

    df = pd.read_csv(per_sample_csv)
    if len(df) == 0:
        return {"n_rows": 0}

    priority_cols = [
        "xy_mse",
        "xy_mae",
        "sdf_mse",
        "sdf_mae",
        "delta_mse",
        "delta_cosine",
        "delta_pred_norm",
        "delta_true_norm",
        "delta_pred_vs_init",
        "delta_true_vs_init",
        "sdf_dist_to_init",
        "sdf_dist_to_target",
        "closer_to_init",
        "case_num",
        "step_curr",
        "step_next",
    ]
    available = [c for c in priority_cols if c in df.columns]

    summary: dict[str, object] = {
        "n_rows": int(len(df)),
        "columns_used": available,
    }

    numeric_summary = {}
    for col in available:
        if pd.api.types.is_numeric_dtype(df[col]):
            series = df[col].dropna()
            if len(series) == 0:
                continue
            numeric_summary[col] = {
                "mean": _safe_float(series.mean()),
                "median": _safe_float(series.median()),
                "std": _safe_float(series.std()),
                "min": _safe_float(series.min()),
                "max": _safe_float(series.max()),
            }
    summary["numeric"] = numeric_summary

    if "closer_to_init" in df.columns:
        closer = pd.to_numeric(df["closer_to_init"], errors="coerce").dropna()
        if len(closer) > 0:
            summary["closeness"] = {
                "frac_closer_to_current": _safe_float(closer.mean()),
                "frac_closer_to_target": _safe_float(1.0 - closer.mean()),
            }

    return summary


def build_summary(output_dir: Path) -> dict:
    metrics_dir = output_dir / "metrics"

    sdf_spec = _load_json(metrics_dir / "sdf_spec_direct_sdf.json")
    delta_norm_stats = _load_json(metrics_dir / "delta_norm_stats_direct_sdf.json")
    condition_norm_stats = _load_json(metrics_dir / "condition_norm_stats_direct_sdf.json")
    test_noise_metrics = _load_json(metrics_dir / "test_noise_metrics_direct_sdf.json")
    generation_metrics = _load_json(metrics_dir / "generation_metrics_direct_sdf.json")
    history_json = _load_json(metrics_dir / "training_history_direct_sdf.json")
    run_metadata = _load_json(output_dir / "run_metadata.json")
    ddm_run_config = _load_json(output_dir / "ddm_run_config.json")
    conditioning_response = _load_json(metrics_dir / "conditioning_response_diagnostic.json")

    history_csv = metrics_dir / "training_history_direct_sdf.csv"
    per_sample_csv = metrics_dir / "block_a_airfoil_statistics_per_sample_direct_sdf.csv"

    summary = {
        "model": "model_b_sdf_onestep",
        "representation": {
            "type": "direct_sdf_64x64",
            "grid_spec": sdf_spec,
            "delta_normalization": delta_norm_stats,
            "condition_normalization": condition_norm_stats,
        },
        "training": summarize_history(history_json, history_csv),
        "test_noise": test_noise_metrics,
        "one_step_generation": generation_metrics,
        "per_sample_summary": summarize_per_sample_csv(per_sample_csv),
        "conditioning_response": conditioning_response,
        "ddm_run_config": ddm_run_config,
        "run_metadata": run_metadata,
        "files": {
            "training_history_json": str(metrics_dir / "training_history_direct_sdf.json"),
            "training_history_csv": str(history_csv),
            "test_noise_metrics_json": str(metrics_dir / "test_noise_metrics_direct_sdf.json"),
            "generation_metrics_json": str(metrics_dir / "generation_metrics_direct_sdf.json"),
            "per_sample_csv": str(per_sample_csv),
            "run_metadata_json": str(output_dir / "run_metadata.json"),
            "ddm_run_config_json": str(output_dir / "ddm_run_config.json"),
            "conditioning_response_json": str(metrics_dir / "conditioning_response_diagnostic.json"),
        },
    }
    return summary


def write_summary(output_dir: Path) -> Path:
    summary = build_summary(output_dir)
    out_path = output_dir / "metrics_summary_readable.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, default=str)
    return out_path


def main():
    parser = argparse.ArgumentParser(description="Build a readable metric summary for model_b_sdf_onestep.")
    parser.add_argument(
        "--output-dir",
        type=str,
        default=None,
        help="Path to a model_b_sdf_onestep run output directory. Defaults to <repo_root>/outputs/Model_B_SDF_onestep/frac100.",
    )
    args = parser.parse_args()

    if args.output_dir is None:
        repo_root = Path(__file__).resolve().parents[3]
        output_dir = repo_root / "outputs" / "Model_B_SDF_onestep" / "frac100"
    else:
        output_dir = Path(args.output_dir).expanduser().resolve()

    if not output_dir.exists():
        raise SystemExit(f"output dir does not exist: {output_dir}")

    out_path = write_summary(output_dir)
    print(f"Wrote {out_path}")


if __name__ == "__main__":
    main()
