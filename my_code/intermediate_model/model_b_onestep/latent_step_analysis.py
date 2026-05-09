from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

try:
    if __package__:
        from . import model, pipeline
    else:
        raise ImportError
except Exception:
    import importlib.util

    _THIS_DIR = Path(__file__).resolve().parent
    _PARENT = _THIS_DIR.parent
    if str(_PARENT) not in sys.path:
        sys.path.insert(0, str(_PARENT))

    _model_spec = importlib.util.spec_from_file_location("model_b_onestep_model", _THIS_DIR / "model.py")
    model = importlib.util.module_from_spec(_model_spec)
    _model_spec.loader.exec_module(model)

    _pipeline_spec = importlib.util.spec_from_file_location("model_b_onestep_pipeline", _THIS_DIR / "pipeline.py")
    pipeline = importlib.util.module_from_spec(_pipeline_spec)
    _pipeline_spec.loader.exec_module(pipeline)


def ensure_dir(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    return path


def _safe_mean(series: pd.Series) -> float:
    arr = pd.to_numeric(series, errors="coerce").to_numpy(dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    return float(np.mean(arr)) if arr.size else float("nan")


def _safe_median(series: pd.Series) -> float:
    arr = pd.to_numeric(series, errors="coerce").to_numpy(dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    return float(np.median(arr)) if arr.size else float("nan")


def _safe_p90(series: pd.Series) -> float:
    arr = pd.to_numeric(series, errors="coerce").to_numpy(dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    return float(np.percentile(arr, 90)) if arr.size else float("nan")


def _bucket_series(values: pd.Series, labels: list[str]) -> pd.Series:
    numeric = pd.to_numeric(values, errors="coerce")
    finite_mask = np.isfinite(numeric.to_numpy(dtype=np.float64))
    out = pd.Series(["nan"] * len(values), index=values.index, dtype="object")
    finite_vals = numeric[finite_mask]
    if finite_vals.empty:
        return out
    try:
        if finite_vals.nunique() < len(labels):
            ranks = finite_vals.rank(method="average", pct=True)
            bins = np.linspace(0.0, 1.0, len(labels) + 1)
            bucketed = pd.cut(ranks, bins=bins, labels=labels, include_lowest=True)
        else:
            bucketed = pd.qcut(finite_vals, q=len(labels), labels=labels, duplicates="drop")
    except Exception:
        ranks = finite_vals.rank(method="average", pct=True)
        bins = np.linspace(0.0, 1.0, len(labels) + 1)
        bucketed = pd.cut(ranks, bins=bins, labels=labels, include_lowest=True)
    out.loc[finite_vals.index] = bucketed.astype(str)
    return out


def summarize_group(df: pd.DataFrame, group_col: str) -> pd.DataFrame:
    if group_col not in df.columns:
        return pd.DataFrame()
    metrics = []
    for group_value, group_df in df.groupby(group_col, dropna=False):
        metrics.append(
            {
                group_col: group_value,
                "n": int(len(group_df)),
                "latent_mse_mean": _safe_mean(group_df["latent_mse"]),
                "latent_mse_median": _safe_median(group_df["latent_mse"]),
                "delta_cosine_mean": _safe_mean(group_df["delta_cosine"]),
                "delta_cosine_p10": float(np.percentile(pd.to_numeric(group_df["delta_cosine"], errors="coerce").dropna(), 10))
                if pd.to_numeric(group_df["delta_cosine"], errors="coerce").dropna().size
                else float("nan"),
                "delta_norm_l2_ratio_mean": _safe_mean(group_df["delta_norm_l2_ratio"]),
                "delta_raw_l2_ratio_mean": _safe_mean(group_df["delta_raw_l2_ratio"]),
                "xy_mse_mean": _safe_mean(group_df["xy_mse"]),
                "shape_mse_mean": _safe_mean(group_df["shape_mse"]),
                "aoa_abs_error_mean": _safe_mean(group_df["aoa_abs_error"]),
                "true_max_thickness_mean": _safe_mean(group_df["true_max_thickness"]),
                "true_x_max_thickness_mean": _safe_mean(group_df["true_x_max_thickness"]),
                "true_max_camber_abs_mean": _safe_mean(group_df["true_max_camber_abs"]),
            }
        )
    return pd.DataFrame(metrics)


def build_norm_stats(bae_model, prepared, device: str):
    train_traj = prepared["train_trajectory"]
    n_train = max(1, int(len(train_traj["pair_curr_airfoils_np"]) * float(model.TRAIN_FRACTION) / 100.0))
    train_traj_local = {}
    for key, value in train_traj.items():
        if key.startswith("pair_") and hasattr(value, "__len__") and len(value) == len(train_traj["pair_curr_airfoils_np"]):
            train_traj_local[key] = value[:n_train]
        else:
            train_traj_local[key] = value
    train_split = model.build_latent_split(bae_model, train_traj_local, device, filter_small_steps=True)
    delta_mean, delta_scale = model.compute_delta_normalization(train_split["z_curr"], train_split["z_next"])
    alpha_mean, alpha_scale = model.compute_alpha_normalization(train_split["alpha_curr"], train_split["alpha_next"])
    return {
        "delta_mean": delta_mean,
        "delta_scale": delta_scale,
        "alpha_mean": alpha_mean,
        "alpha_scale": alpha_scale,
    }


def run_analysis():
    prepared = pipeline.prepare_data_b()
    model.DATA_DIR = str(pipeline.data_dir_b)
    model.OUTPUT_DIR = str(pipeline.output_root_b / "frac100")
    model.LOADING_AE = True
    model.LOADING_DDM = True
    model.set_seed(model.SEED)
    device = model.resolve_device()

    output_dir = ensure_dir(Path(model.OUTPUT_DIR))
    csv_dir = ensure_dir(output_dir / "metrics" / "csv")

    bae_model = model.build_ae(device)
    bae_model, _, _ = model.train_or_load_ae(
        bae_model,
        np.asarray(prepared["airfoils_train_np"], dtype=np.float32),
        np.asarray(prepared["airfoils_val_np"], dtype=np.float32),
        device,
    )
    norm_stats = build_norm_stats(bae_model, prepared, device)
    unet = model.UNET(**model.UNET_CFG).to(device)
    sampler = model.BaselineSampler_AoA(**model.SAMPLER_CFG)
    unet, _, _ = model.train_or_load_ddm(bae_model, unet, sampler, None, None, norm_stats, device, csv_dir)

    test_traj = prepared["test_trajectory"]
    pair_indices = np.arange(len(test_traj["pair_curr_airfoils_np"]), dtype=np.int64)
    rows, _ = model.evaluate_pair_indices(bae_model, unet, sampler, test_traj, norm_stats, device, pair_indices)
    df = pd.DataFrame(rows)
    if df.empty:
        raise RuntimeError("No valid one-step test pairs available for latent-step analysis.")

    df["delta_size_bucket"] = _bucket_series(df["true_delta_raw_l2"], ["small", "medium", "large"])
    df["thickness_bucket"] = _bucket_series(df["true_max_thickness"], ["thin", "medium", "thick"])
    df["x_tmax_bucket"] = _bucket_series(df["true_x_max_thickness"], ["front", "mid", "rear"])
    df["camber_bucket"] = _bucket_series(df["true_max_camber_abs"], ["low", "medium", "high"])
    df["direction_quality"] = pd.cut(
        pd.to_numeric(df["delta_cosine"], errors="coerce"),
        bins=[-np.inf, 0.0, 0.5, 0.8, np.inf],
        labels=["wrong", "weak", "okay", "strong"],
    ).astype(str)

    pair_csv = csv_dir / "latent_step_pair_metrics_enriched.csv"
    df.to_csv(pair_csv, index=False)

    summaries = {
        "by_step_curr": summarize_group(df, "step_curr"),
        "by_delta_size_bucket": summarize_group(df, "delta_size_bucket"),
        "by_thickness_bucket": summarize_group(df, "thickness_bucket"),
        "by_x_tmax_bucket": summarize_group(df, "x_tmax_bucket"),
        "by_camber_bucket": summarize_group(df, "camber_bucket"),
        "by_direction_quality": summarize_group(df, "direction_quality"),
    }
    worst_latent = df.sort_values("latent_mse", ascending=False).head(20)
    worst_direction = df.sort_values("delta_cosine", ascending=True).head(20)
    worst_norm = (df.assign(delta_norm_deviation=np.abs(pd.to_numeric(df["delta_norm_l2_ratio"], errors="coerce") - 1.0))
                    .sort_values("delta_norm_deviation", ascending=False)
                    .head(20))
    worst_xy = df.sort_values("xy_mse", ascending=False).head(20)

    worst_latent.to_csv(csv_dir / "worst_latent_mse_pairs.csv", index=False)
    worst_direction.to_csv(csv_dir / "worst_direction_pairs.csv", index=False)
    worst_norm.to_csv(csv_dir / "worst_delta_norm_pairs.csv", index=False)
    worst_xy.to_csv(csv_dir / "worst_xy_pairs.csv", index=False)

    readable_path = csv_dir / "latent_step_analysis_readable.md"
    with open(readable_path, "w", encoding="utf-8") as f:
        f.write("# Latent Step Analysis\n\n")
        f.write("## Overall\n")
        f.write(f"- eval_delta_scaling_enable: {bool(model.EVAL_DELTA_SCALING_ENABLE)}\n")
        f.write(f"- eval_delta_scaling_mode: {model.EVAL_DELTA_SCALING_MODE}\n")
        f.write(
            f"- eval_delta_scaling_factors: "
            f"small={float(model.EVAL_DELTA_SCALING_SMALL_FACTOR):.2f}, "
            f"medium={float(model.EVAL_DELTA_SCALING_MEDIUM_FACTOR):.2f}, "
            f"large={float(model.EVAL_DELTA_SCALING_LARGE_FACTOR):.2f}\n"
        )
        f.write(f"- n_pairs: {len(df)}\n")
        f.write(f"- mean latent_mse: {_safe_mean(df['latent_mse']):.2e}\n")
        f.write(f"- mean delta_cosine: {_safe_mean(df['delta_cosine']):.3f}\n")
        f.write(f"- median delta_cosine: {_safe_median(df['delta_cosine']):.3f}\n")
        f.write(f"- p90 latent_mse: {_safe_p90(df['latent_mse']):.2e}\n")
        f.write(f"- mean delta_norm_l2_ratio: {_safe_mean(df['delta_norm_l2_ratio']):.3f}\n")
        f.write(f"- mean delta_raw_l2_ratio: {_safe_mean(df['delta_raw_l2_ratio']):.3f}\n")
        f.write(f"- mean xy_mse: {_safe_mean(df['xy_mse']):.2e}\n")
        f.write(f"- mean shape_mse: {_safe_mean(df['shape_mse']):.2e}\n\n")

        for title, key in [
            ("By step_curr", "by_step_curr"),
            ("By true delta size", "by_delta_size_bucket"),
            ("By thickness", "by_thickness_bucket"),
            ("By x(max thickness)", "by_x_tmax_bucket"),
            ("By max camber abs", "by_camber_bucket"),
            ("By direction quality", "by_direction_quality"),
        ]:
            f.write(f"## {title}\n")
            sdf = summaries[key]
            if sdf.empty:
                f.write("- none\n\n")
                continue
            for _, row in sdf.iterrows():
                bucket_name = str(row[sdf.columns[0]])
                f.write(
                    f"- {bucket_name}: n={int(row['n'])}, "
                    f"latent_mse_mean={row['latent_mse_mean']:.2e}, "
                    f"delta_cosine_mean={row['delta_cosine_mean']:.3f}, "
                    f"delta_norm_ratio_mean={row['delta_norm_l2_ratio_mean']:.3f}, "
                    f"delta_raw_ratio_mean={row['delta_raw_l2_ratio_mean']:.3f}, "
                    f"xy_mse_mean={row['xy_mse_mean']:.2e}, "
                    f"shape_mse_mean={row['shape_mse_mean']:.2e}\n"
                )
            f.write("\n")

        def _write_top_block(title: str, frame: pd.DataFrame, sort_key: str):
            f.write(f"## {title}\n")
            for _, row in frame.iterrows():
                f.write(
                    f"- case {int(row['case_num'])}, slice {int(row['step_curr'])}->{int(row['step_next'])}: "
                    f"{sort_key}={float(row[sort_key]):.3e}, "
                    f"latent_mse={float(row['latent_mse']):.2e}, "
                    f"delta_cosine={float(row['delta_cosine']):.3f}, "
                    f"delta_norm_ratio={float(row['delta_norm_l2_ratio']):.3f}, "
                    f"xy_mse={float(row['xy_mse']):.2e}, "
                    f"shape_mse={float(row['shape_mse']):.2e}, "
                    f"tmax_true={float(row['true_max_thickness']):.4f}, "
                    f"x_tmax_true={float(row['true_x_max_thickness']):.4f}\n"
                )
            f.write("\n")

        _write_top_block("Worst latent MSE pairs", worst_latent, "latent_mse")
        _write_top_block("Worst direction (lowest delta cosine)", worst_direction, "delta_cosine")
        _write_top_block("Worst XY pairs", worst_xy, "xy_mse")

    summary = {
        "pair_csv": f"csv/{pair_csv.name}",
        "readable_md": f"csv/{readable_path.name}",
        "bucket_columns_in_pair_csv": [
            "delta_size_bucket",
            "thickness_bucket",
            "x_tmax_bucket",
            "camber_bucket",
            "direction_quality",
        ],
        "top_lists": {
            "worst_latent_mse": "csv/worst_latent_mse_pairs.csv",
            "worst_direction": "csv/worst_direction_pairs.csv",
            "worst_delta_norm": "csv/worst_delta_norm_pairs.csv",
            "worst_xy": "csv/worst_xy_pairs.csv",
        },
        "conditioning_note": {
            "model_b_onestep_c_dim": int(model.UNET_CFG["c_dim"]),
            "explanation": "model_b_onestep concatenates current and next normalized conditions plus current/next progress scalars, so c_dim=10.",
            "direction_loss_definition": "mean(1 - cosine(delta_pred, delta_true)) on flattened normalized latent deltas",
        },
        "eval_delta_scaling": {
            "enabled": bool(model.EVAL_DELTA_SCALING_ENABLE),
            "mode": model.EVAL_DELTA_SCALING_MODE,
            "small_factor": float(model.EVAL_DELTA_SCALING_SMALL_FACTOR),
            "medium_factor": float(model.EVAL_DELTA_SCALING_MEDIUM_FACTOR),
            "large_factor": float(model.EVAL_DELTA_SCALING_LARGE_FACTOR),
            "small_rel_threshold": float(model.EVAL_DELTA_SCALING_SMALL_REL_THRESHOLD),
            "large_rel_threshold": float(model.EVAL_DELTA_SCALING_LARGE_REL_THRESHOLD),
        },
    }
    summary_path = output_dir / "metrics" / "latent_step_analysis_summary.json"
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print(f"Latent step analysis pair CSV: {pair_csv}")
    print(f"Latent step analysis readable: {readable_path}")
    print(f"Latent step analysis summary: {summary_path}")


def main():
    run_analysis()


if __name__ == "__main__":
    main()
