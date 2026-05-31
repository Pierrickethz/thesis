from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import model
import pipeline


OUT_DIR = Path(__file__).resolve().parent / "outputs" / "frac100"
CSV_DIR = OUT_DIR / "metrics" / "csv"
ANALYSIS_DIR = OUT_DIR / "metrics" / "overlapping_step_analysis"


def ensure_dir(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    return path


def _finite_mean(values) -> float:
    arr = np.asarray(values, dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    return float(arr.mean()) if arr.size else float("nan")


def _finite_median(values) -> float:
    arr = np.asarray(values, dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    return float(np.median(arr)) if arr.size else float("nan")


def _safe_cos(a: np.ndarray, b: np.ndarray) -> float:
    a = np.asarray(a, dtype=np.float64).reshape(-1)
    b = np.asarray(b, dtype=np.float64).reshape(-1)
    denom = np.linalg.norm(a) * np.linalg.norm(b)
    if not np.isfinite(denom) or denom <= 1e-12:
        return float("nan")
    return float(np.dot(a, b) / denom)


def _airfoil_waviness(xy: np.ndarray) -> dict:
    """Simple shape roughness proxies from point-order derivatives."""
    arr = np.asarray(xy, dtype=np.float64)
    if arr.shape[0] != 2:
        arr = arr.T
    y = arr[1]
    dy = np.diff(y)
    ddy = np.diff(y, n=2)
    return {
        "slope_tv": float(np.sum(np.abs(np.diff(dy)))) if len(dy) > 1 else float("nan"),
        "curvature_l2": float(np.sqrt(np.mean(ddy**2))) if len(ddy) else float("nan"),
        "curvature_l1": float(np.mean(np.abs(ddy))) if len(ddy) else float("nan"),
    }


def _phase_label(progress: float) -> str:
    if progress < 0.25:
        return "0-25%"
    if progress < 0.50:
        return "25-50%"
    if progress < 0.75:
        return "50-75%"
    return "75-100%"


def summarize_predictions(pair_metrics: pd.DataFrame) -> dict:
    df = pair_metrics.copy()
    df["parity"] = np.where(df["step_curr"].astype(int) % 2 == 0, "even", "odd")
    df["phase"] = df["progress_raw"].astype(float).map(_phase_label) if "progress_raw" in df else "unknown"
    df["first_step"] = np.where(df["step_curr"].astype(int) == 0, "x0->x5", "other")

    def group_summary(group_cols):
        rows = []
        for key, sub in df.groupby(group_cols, dropna=False, sort=True):
            if not isinstance(key, tuple):
                key = (key,)
            row = {col: value for col, value in zip(group_cols, key)}
            row.update(
                {
                    "n": int(len(sub)),
                    "delta_cosine_mean": _finite_mean(sub["delta_cosine"]),
                    "delta_cosine_median": _finite_median(sub["delta_cosine"]),
                    "wrong_direction_frac": float((pd.to_numeric(sub["delta_cosine"], errors="coerce") < 0.0).mean()),
                    "weak_direction_frac": float((pd.to_numeric(sub["delta_cosine"], errors="coerce") < 0.3).mean()),
                    "delta_raw_l2_ratio_median": _finite_median(sub["delta_raw_l2_ratio"]),
                    "latent_mse_mean": _finite_mean(sub["latent_mse"]),
                    "latent_closer_frac": float((pd.to_numeric(sub["latent_improvement"], errors="coerce") > 0.0).mean()),
                    "xy_mse_mean": _finite_mean(sub["xy_mse"]),
                    "xy_closer_frac_raw_data": float((pd.to_numeric(sub["xy_improvement"], errors="coerce") > 0.0).mean()),
                }
            )
            rows.append(row)
        return pd.DataFrame(rows)

    out = {
        "by_parity": group_summary(["parity"]),
        "by_phase_parity": group_summary(["phase", "parity"]),
        "by_first_step": group_summary(["first_step"]),
    }
    return out


def build_true_transition_analysis(device: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    prepared = pipeline.prepare_data_b(step=model.STEP_COMPRESSION, pair_stride=model.TRAJECTORY_PAIR_STRIDE)
    test_traj = prepared["test_trajectory"]

    bae_model = model.build_ae(device)
    bae_model, _, _ = model.train_or_load_ae(
        bae_model,
        np.asarray(prepared["airfoils_train_np"], dtype=np.float32),
        np.asarray(prepared["airfoils_val_np"], dtype=np.float32),
        device,
    )

    curr_xy = np.asarray(test_traj["pair_curr_airfoils_np"], dtype=np.float32)
    next_xy = np.asarray(test_traj["pair_next_airfoils_np"], dtype=np.float32)
    z_curr = model.encode_airfoils(bae_model, curr_xy, device=device)
    z_next = model.encode_airfoils(bae_model, next_xy, device=device)
    delta = z_next - z_curr

    pair_rows = []
    for i in range(len(delta)):
        wav_curr = _airfoil_waviness(curr_xy[i])
        wav_next = _airfoil_waviness(next_xy[i])
        pair_rows.append(
            {
                "pair_index": int(i),
                "case_num": int(test_traj["pair_case_nums_np"][i]),
                "step_curr": int(test_traj["pair_slice_curr_np"][i]),
                "step_next": int(test_traj["pair_slice_next_np"][i]),
                "parity": "even" if int(test_traj["pair_slice_curr_np"][i]) % 2 == 0 else "odd",
                "true_delta_raw_l2": float(np.linalg.norm(delta[i].reshape(-1))),
                "curr_slope_tv": wav_curr["slope_tv"],
                "next_slope_tv": wav_next["slope_tv"],
                "curr_curvature_l2": wav_curr["curvature_l2"],
                "next_curvature_l2": wav_next["curvature_l2"],
                "waviness_change_curvature_l2": wav_next["curvature_l2"] - wav_curr["curvature_l2"],
            }
        )

    pair_df = pd.DataFrame(pair_rows)

    consecutive_rows = []
    lookup = {
        (int(test_traj["pair_case_nums_np"][i]), int(test_traj["pair_slice_curr_np"][i])): i
        for i in range(len(delta))
    }
    for i in range(len(delta)):
        case_num = int(test_traj["pair_case_nums_np"][i])
        step_curr = int(test_traj["pair_slice_curr_np"][i])
        next_i = lookup.get((case_num, step_curr + 1))
        if next_i is None:
            continue
        consecutive_rows.append(
            {
                "case_num": case_num,
                "step_curr": step_curr,
                "next_step_curr": step_curr + 1,
                "parity": "even_to_odd" if step_curr % 2 == 0 else "odd_to_even",
                "true_delta_cosine_consecutive": _safe_cos(delta[i], delta[next_i]),
                "delta_l2": float(np.linalg.norm(delta[i].reshape(-1))),
                "next_delta_l2": float(np.linalg.norm(delta[next_i].reshape(-1))),
            }
        )

    return pair_df, pd.DataFrame(consecutive_rows)


def write_markdown(pred_summaries: dict, true_pair_df: pd.DataFrame, consecutive_df: pd.DataFrame, path: Path) -> None:
    lines = [
        "# Overlapping Step Analysis",
        "",
        f"- step_compression: {model.STEP_COMPRESSION}",
        f"- pair_stride: {model.TRAJECTORY_PAIR_STRIDE}",
        "",
        "## Prediction Quality By Parity",
    ]

    def _fmt(value):
        if isinstance(value, (float, np.floating)):
            if not np.isfinite(value):
                return "nan"
            return f"{float(value):.4g}"
        return str(value)

    def add_table(df: pd.DataFrame, columns: list[str]):
        if df.empty:
            lines.append("- none")
            lines.append("")
            return
        lines.append("| " + " | ".join(columns) + " |")
        lines.append("| " + " | ".join(["---"] * len(columns)) + " |")
        for _, row in df[columns].iterrows():
            lines.append("| " + " | ".join(_fmt(row[col]) for col in columns) + " |")
        lines.append("")

    add_table(
        pred_summaries["by_parity"],
        ["parity", "n", "delta_cosine_mean", "wrong_direction_frac", "weak_direction_frac", "delta_raw_l2_ratio_median", "latent_closer_frac", "xy_closer_frac_raw_data"],
    )

    lines.append("## Prediction Quality By Phase And Parity")
    add_table(
        pred_summaries["by_phase_parity"],
        ["phase", "parity", "n", "delta_cosine_mean", "wrong_direction_frac", "weak_direction_frac", "delta_raw_l2_ratio_median", "latent_closer_frac", "xy_closer_frac_raw_data"],
    )

    lines.append("## First Step")
    add_table(
        pred_summaries["by_first_step"],
        ["first_step", "n", "delta_cosine_mean", "wrong_direction_frac", "weak_direction_frac", "delta_raw_l2_ratio_median", "latent_closer_frac", "xy_closer_frac_raw_data"],
    )

    lines.append("## True Geometry Waviness By Parity")
    wav_summary = (
        true_pair_df.groupby("parity", sort=True)
        .agg(
            n=("pair_index", "count"),
            true_delta_raw_l2_mean=("true_delta_raw_l2", "mean"),
            curr_curvature_l2_mean=("curr_curvature_l2", "mean"),
            next_curvature_l2_mean=("next_curvature_l2", "mean"),
            waviness_change_curvature_l2_mean=("waviness_change_curvature_l2", "mean"),
            curr_slope_tv_mean=("curr_slope_tv", "mean"),
            next_slope_tv_mean=("next_slope_tv", "mean"),
        )
        .reset_index()
    )
    add_table(
        wav_summary,
        ["parity", "n", "true_delta_raw_l2_mean", "curr_curvature_l2_mean", "next_curvature_l2_mean", "waviness_change_curvature_l2_mean", "curr_slope_tv_mean", "next_slope_tv_mean"],
    )

    lines.append("## True Consecutive Delta Direction")
    if consecutive_df.empty:
        lines.append("- No consecutive pairs found.")
        lines.append("")
    else:
        cons_summary = (
            consecutive_df.groupby("parity", sort=True)
            .agg(
                n=("true_delta_cosine_consecutive", "count"),
                true_delta_cosine_mean=("true_delta_cosine_consecutive", "mean"),
                true_delta_cosine_median=("true_delta_cosine_consecutive", "median"),
                reversal_frac=("true_delta_cosine_consecutive", lambda x: float((x < 0.0).mean())),
                weak_consistency_frac=("true_delta_cosine_consecutive", lambda x: float((x < 0.3).mean())),
            )
            .reset_index()
        )
        add_table(
            cons_summary,
            ["parity", "n", "true_delta_cosine_mean", "true_delta_cosine_median", "reversal_frac", "weak_consistency_frac"],
        )

    lines.append("## Interpretation Hints")
    lines.extend(
        [
            "- If even and odd rows differ strongly in prediction quality, add explicit step/parity conditioning before changing broad losses.",
            "- If `even_to_odd` or `odd_to_even` true consecutive cosine is negative, the recorded optimizer path is alternating direction in latent space.",
            "- If waviness jumps on one parity, the model is learning two geometry regimes: smooth-to-wavy and wavy-to-smooth.",
            "- If only `x0->x5` is weak, treat the first step separately because it has no real `z_prev` momentum.",
            "",
        ]
    )
    path.write_text("\n".join(lines), encoding="utf-8")


def main():
    ensure_dir(ANALYSIS_DIR)
    pair_metrics_path = CSV_DIR / "overlapping_one_step_all_pair_metrics.csv"
    if not pair_metrics_path.exists():
        raise FileNotFoundError(
            f"Missing {pair_metrics_path}. Run run_pipeline.py first so overlapping metrics exist."
        )

    model.LOADING_AE = True
    model.LOADING_DDM = True
    model.set_seed(model.SEED)
    device = model.resolve_device()

    pair_metrics = pd.read_csv(pair_metrics_path)
    pred_summaries = summarize_predictions(pair_metrics)
    for name, df in pred_summaries.items():
        df.to_csv(ANALYSIS_DIR / f"{name}.csv", index=False)

    true_pair_df, consecutive_df = build_true_transition_analysis(device)
    true_pair_df.to_csv(ANALYSIS_DIR / "true_pair_waviness.csv", index=False)
    consecutive_df.to_csv(ANALYSIS_DIR / "true_consecutive_delta_cosine.csv", index=False)

    summary_path = ANALYSIS_DIR / "overlapping_step_analysis.md"
    write_markdown(pred_summaries, true_pair_df, consecutive_df, summary_path)

    summary = {
        "summary_md": str(summary_path),
        "prediction_tables": {name: str(ANALYSIS_DIR / f"{name}.csv") for name in pred_summaries},
        "true_pair_waviness_csv": str(ANALYSIS_DIR / "true_pair_waviness.csv"),
        "true_consecutive_delta_cosine_csv": str(ANALYSIS_DIR / "true_consecutive_delta_cosine.csv"),
    }
    (ANALYSIS_DIR / "overlapping_step_analysis.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    print(f"Wrote overlapping step analysis: {summary_path}")


if __name__ == "__main__":
    main()
