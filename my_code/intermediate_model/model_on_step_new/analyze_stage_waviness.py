from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

try:
    if __package__:
        from . import model
        from . import pipeline
        from .metrics import split_upper_lower, renorm_airfoil
    else:
        raise ImportError
except Exception:
    import sys

    _THIS_DIR = Path(__file__).resolve().parent
    if str(_THIS_DIR) not in sys.path:
        sys.path.insert(0, str(_THIS_DIR))
    _PARENT = _THIS_DIR.parent
    if str(_PARENT) not in sys.path:
        sys.path.insert(0, str(_PARENT))
    import model
    import pipeline
    from model_on_step_new.metrics import split_upper_lower, renorm_airfoil


DEFAULT_FRACTION = 100


def ensure_dir(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    return path


def save_json(obj, path: Path) -> None:
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2)


def resolve_device() -> str:
    if model.DEVICE == "cpu":
        return "cpu"
    if model.DEVICE == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("Requested cuda, but CUDA is not available.")
        return "cuda"
    return "cuda" if torch.cuda.is_available() else "cpu"


def resolve_output_dir(fraction: int, output_dir: Path | None) -> Path:
    if output_dir is not None:
        return ensure_dir(output_dir)
    return ensure_dir(pipeline.output_root_a / f"frac{fraction}" / "waviness_analysis")


def recover_alpha_arrays() -> dict[str, np.ndarray]:
    data_dir = Path(pipeline.data_dir_a)
    df_train, df_test, df_val = pd.read_pickle(data_dir / "train_test_val.pkl")

    def _build_alpha_pairs_from_df(df_split: pd.DataFrame) -> np.ndarray:
        df_split = df_split.reset_index(drop=True).copy()
        df_split["_row_idx"] = np.arange(len(df_split), dtype=np.int64)
        pair_stage = getattr(model, "PAIR_MODE", "init_to_final")
        alpha_vals = []
        for _, case_df in df_split.groupby("case_num", sort=True):
            case_df = case_df.sort_values("slice_num").reset_index(drop=True)
            if case_df.empty:
                continue
            init_candidates = case_df.index[case_df["initial"] == 1].tolist()
            final_candidates = case_df.index[case_df["final"] == 1].tolist()
            init_pos = int(init_candidates[0]) if init_candidates else 0
            final_pos = int(final_candidates[-1]) if final_candidates else int(len(case_df) - 1)
            if final_pos <= init_pos:
                continue
            if pair_stage == "init_half_half_final":
                half_pos = int((init_pos + final_pos) // 2)
                if half_pos <= init_pos or half_pos >= final_pos:
                    target_positions = [final_pos]
                else:
                    target_positions = [half_pos, final_pos]
            else:
                target_positions = [final_pos]
            for target_pos in target_positions:
                alpha_vals.append(float(case_df.iloc[target_pos]["alpha"]))
        return np.asarray(alpha_vals, dtype=np.float32).reshape(-1, 1)

    return {
        "alpha_train_np": _build_alpha_pairs_from_df(df_train),
        "alpha_val_np": _build_alpha_pairs_from_df(df_val),
        "alpha_test_np": _build_alpha_pairs_from_df(df_test),
    }


def rebuild_test_pairs_from_raw() -> dict[str, np.ndarray]:
    data_dir = Path(pipeline.data_dir_a)
    _, df_test, _ = pd.read_pickle(data_dir / "train_test_val.pkl")
    _, airfoils_test, _ = pd.read_pickle(data_dir / "train_test_val_airfoils.pkl")

    df_test = df_test.reset_index(drop=True).copy()
    airfoils_test = np.asarray(airfoils_test, dtype=np.float32)
    df_test["_row_idx"] = np.arange(len(df_test), dtype=np.int64)

    pair_mode = getattr(model, "PAIR_MODE", "init_to_final")
    init_list = []
    target_list = []
    c_list = []
    alpha_list = []
    case_num_list = []
    stage_list = []
    start_slice_list = []
    target_slice_list = []
    final_slice_list = []

    def _polygon_area(points_xy: np.ndarray) -> float:
        pts = np.asarray(points_xy, dtype=np.float32)
        x = pts[0]
        y = pts[1]
        return float(
            0.5
            * abs(
                np.sum(x[:-1] * y[1:]) + x[-1] * y[0]
                - np.sum(y[:-1] * x[1:]) - y[-1] * x[0]
            )
        )

    for case_num, case_df in df_test.groupby("case_num", sort=True):
        case_df = case_df.sort_values("slice_num").reset_index(drop=True)
        if case_df.empty:
            continue
        init_candidates = case_df.index[case_df["initial"] == 1].tolist()
        final_candidates = case_df.index[case_df["final"] == 1].tolist()
        init_pos = int(init_candidates[0]) if init_candidates else 0
        final_pos = int(final_candidates[-1]) if final_candidates else int(len(case_df) - 1)
        if final_pos <= init_pos:
            continue

        if pair_mode == "init_half_half_final":
            half_pos = int((init_pos + final_pos) // 2)
            if half_pos <= init_pos or half_pos >= final_pos:
                stages = [(init_pos, final_pos, "init_to_final_fallback")]
            else:
                stages = [
                    (init_pos, half_pos, "init_to_half"),
                    (half_pos, final_pos, "half_to_final"),
                ]
        else:
            stages = [(init_pos, final_pos, "init_to_final")]

        for start_pos, end_pos, stage_name in stages:
            start_row = case_df.iloc[start_pos]
            end_row = case_df.iloc[end_pos]
            init_xy = airfoils_test[int(start_row["_row_idx"])]
            target_xy = airfoils_test[int(end_row["_row_idx"])]
            area_initial = _polygon_area(init_xy)
            min_area = float(end_row["area_target"]) * area_initial

            init_list.append(init_xy.astype(np.float32))
            target_list.append(target_xy.astype(np.float32))
            c_list.append(
                np.asarray(
                    [
                        float(end_row["mach"]),
                        float(end_row["reynolds"]),
                        float(end_row["cl_target"]),
                        min_area,
                    ],
                    dtype=np.float32,
                )
            )
            alpha_list.append(float(end_row["alpha"]))
            case_num_list.append(int(case_num))
            stage_list.append(str(stage_name))
            start_slice_list.append(int(start_row["slice_num"]))
            target_slice_list.append(int(end_row["slice_num"]))
            final_slice_list.append(int(case_df.iloc[final_pos]["slice_num"]))

    if not init_list:
        raise RuntimeError("No test pairs could be rebuilt from raw test data.")

    return {
        "init_airfoils_test_np": np.asarray(init_list, dtype=np.float32),
        "target_airfoils_test_np": np.asarray(target_list, dtype=np.float32),
        "c_test_np": np.asarray(c_list, dtype=np.float32),
        "alpha_test_np": np.asarray(alpha_list, dtype=np.float32).reshape(-1, 1),
        "case_nums_test_np": np.asarray(case_num_list, dtype=np.int64),
        "pair_stage_test_np": np.asarray(stage_list, dtype=object),
        "pair_start_slice_test_np": np.asarray(start_slice_list, dtype=np.int64),
        "pair_target_slice_test_np": np.asarray(target_slice_list, dtype=np.int64),
        "pair_final_slice_test_np": np.asarray(final_slice_list, dtype=np.int64),
    }


def _normalized_xy(points_xy: np.ndarray) -> np.ndarray | None:
    pts = renorm_airfoil(points_xy)
    if pts is None:
        return None
    return np.asarray(pts, dtype=np.float32)


def _waviness_metrics(points_xy: np.ndarray) -> dict[str, float] | None:
    pts = _normalized_xy(points_xy)
    if pts is None:
        return None
    split = split_upper_lower(pts, n_grid=240)
    if split is None:
        return None

    x, y_upper, y_lower = split
    dx = float(np.mean(np.diff(x)))
    if not np.isfinite(dx) or dx <= 1e-8:
        return None

    def _side_metrics(y: np.ndarray, label: str) -> dict[str, float]:
        slope = np.gradient(y, x)
        curvature = np.gradient(slope, x)
        smooth_short = np.convolve(y, np.ones(9, dtype=np.float32) / 9.0, mode="same")
        smooth_long = np.convolve(y, np.ones(21, dtype=np.float32) / 21.0, mode="same")
        residual = y - smooth_short
        local_residual = y - smooth_long
        sign_changes = int(np.sum(np.diff(np.signbit(curvature)) != 0))
        return {
            f"{label}_slope_tv": float(np.sum(np.abs(np.diff(slope)))),
            f"{label}_curvature_abs_mean": float(np.mean(np.abs(curvature))),
            f"{label}_curvature_abs_p95": float(np.percentile(np.abs(curvature), 95)),
            f"{label}_curvature_sign_changes": sign_changes,
            f"{label}_smooth_residual_rms": float(np.sqrt(np.mean(residual ** 2))),
            f"{label}_local_residual_rms": float(np.sqrt(np.mean(local_residual ** 2))),
            f"{label}_local_residual_p95": float(np.percentile(np.abs(local_residual), 95)),
            f"{label}_highfreq_energy": float(np.mean(np.diff(y, n=2) ** 2)),
        }

    out = {}
    out.update(_side_metrics(y_upper, "upper"))
    out.update(_side_metrics(y_lower, "lower"))
    out["thickness_std"] = float(np.std(y_upper - y_lower))
    out["camber_std"] = float(np.std(0.5 * (y_upper + y_lower)))
    out["global_waviness_score"] = float(
        0.5 * (out["upper_curvature_abs_mean"] + out["lower_curvature_abs_mean"])
        + 2.0 * (out["upper_smooth_residual_rms"] + out["lower_smooth_residual_rms"])
    )
    out["local_wiggle_score"] = float(
        500.0 * (out["upper_local_residual_rms"] + out["lower_local_residual_rms"])
        + 50.0 * (out["upper_highfreq_energy"] + out["lower_highfreq_energy"])
    )
    return out


def _device_batch_generate(
    bae_model,
    unet,
    sampler,
    init_xy_np: np.ndarray,
    c_np: np.ndarray,
    alpha_true_np: np.ndarray,
    start_slices_np: np.ndarray | None,
    target_slices_np: np.ndarray | None,
    final_slices_np: np.ndarray | None,
    device: str,
) -> np.ndarray:
    c_scaled = model.build_condition_input(
        c_np,
        start_slices=start_slices_np,
        target_slices=target_slices_np,
        final_slices=final_slices_np,
    )
    with torch.no_grad():
        old_auto_batch = getattr(bae_model, "auto_batch", False)
        try:
            bae_model.change_auto_batch(True)
        except Exception:
            pass
        init_t = torch.from_numpy(np.asarray(init_xy_np, dtype=np.float32)).to(device)
        c_t = torch.from_numpy(np.asarray(c_scaled, dtype=np.float32)).to(device)
        alpha_t = torch.from_numpy(np.asarray(alpha_true_np, dtype=np.float32).reshape(-1, 1)).to(device)
        init_latent = bae_model.encode(init_t, z_ae_mode=True, scale_input=True)
        noise_x = torch.randn_like(init_latent)
        noise_alpha = torch.randn_like(alpha_t)
        gen_latent, _ = sampler.sample_airfoil(unet, noise_x, noise_alpha, c_t, init_latent, T=sampler.T)
        gen_xy, _, _ = bae_model.decode_z(gen_latent, z_ae_mode=True, denormalize_output=True, normalized_data=False)
        try:
            bae_model.change_auto_batch(old_auto_batch)
        except Exception:
            pass
    return gen_xy.detach().cpu().numpy().astype(np.float32)


def load_models(device: str):
    bae_model = model.build_ae().to(device)
    if not model.AE_STATE_PATH.exists():
        raise FileNotFoundError(f"AE checkpoint not found: {model.AE_STATE_PATH}")
    bae_model.load_state_dict(torch.load(model.AE_STATE_PATH, map_location=device, weights_only=False))
    bae_model.eval()

    unet = model.build_unet().to(device)
    if not model.DDM_STATE_PATH.exists():
        raise FileNotFoundError(f"DDM checkpoint not found: {model.DDM_STATE_PATH}")
    unet.load_state_dict(torch.load(model.DDM_STATE_PATH, map_location=device, weights_only=False))
    unet.eval()

    sampler = model.build_sampler()
    return bae_model, unet, sampler


def build_stage_dataframe(prepared: dict, stage_key: str, generated_xy_np: np.ndarray | None = None) -> pd.DataFrame:
    pair_stage = np.asarray(prepared["pair_stage_test_np"], dtype=object)
    mask = (pair_stage == stage_key)
    indices = np.where(mask)[0].astype(np.int64)
    if len(indices) == 0:
        return pd.DataFrame()

    rows = []
    target_xy = np.asarray(prepared["target_airfoils_test_np"], dtype=np.float32)[indices]
    init_xy = np.asarray(prepared["init_airfoils_test_np"], dtype=np.float32)[indices]
    case_nums = np.asarray(prepared["case_nums_test_np"], dtype=np.int64)[indices]
    start_slices = np.asarray(prepared["pair_start_slice_test_np"], dtype=np.int64)[indices]
    target_slices = np.asarray(prepared["pair_target_slice_test_np"], dtype=np.int64)[indices]

    for local_i, global_i in enumerate(indices):
        target_metrics = _waviness_metrics(target_xy[local_i])
        init_metrics = _waviness_metrics(init_xy[local_i])
        if target_metrics is None or init_metrics is None:
            continue
        row = {
            "pair_stage": str(stage_key),
            "pair_index": int(global_i),
            "case_num": int(case_nums[local_i]),
            "start_slice": int(start_slices[local_i]),
            "target_slice": int(target_slices[local_i]),
        }
        row.update({f"target_{k}": v for k, v in target_metrics.items()})
        row.update({f"init_{k}": v for k, v in init_metrics.items()})
        row["target_minus_init_global_waviness"] = float(
            target_metrics["global_waviness_score"] - init_metrics["global_waviness_score"]
        )
        if generated_xy_np is not None:
            gen_metrics = _waviness_metrics(generated_xy_np[global_i])
            if gen_metrics is not None:
                row.update({f"generated_{k}": v for k, v in gen_metrics.items()})
                row["generated_minus_target_global_waviness"] = float(
                    gen_metrics["global_waviness_score"] - target_metrics["global_waviness_score"]
                )
        rows.append(row)
    return pd.DataFrame(rows)


def summarize_stage(df: pd.DataFrame, prefix: str) -> dict[str, float]:
    cols = [c for c in df.columns if c.startswith(prefix)]
    out = {"n": int(len(df))}
    for col in cols:
        series = pd.to_numeric(df[col], errors="coerce")
        out[f"{col}_mean"] = float(series.mean())
        out[f"{col}_median"] = float(series.median())
    return out


def plot_stage_hist(df: pd.DataFrame, out_path: Path) -> None:
    metric = "target_local_wiggle_score"
    if metric not in df.columns or df.empty:
        return
    stages = [s for s in df["pair_stage"].drop_duplicates().tolist() if s]
    fig, ax = plt.subplots(figsize=(8, 5))
    for stage in stages:
        vals = pd.to_numeric(df.loc[df["pair_stage"] == stage, metric], errors="coerce").dropna().to_numpy()
        if len(vals) == 0:
            continue
        ax.hist(vals, bins=20, alpha=0.5, label=stage)
    ax.set_title("Target local wiggle score by stage")
    ax.set_xlabel("local_wiggle_score")
    ax.set_ylabel("count")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_path, dpi=220)
    plt.close(fig)


def _plot_airfoil(ax, xy: np.ndarray | None, color: str, title: str) -> None:
    if xy is None:
        ax.text(0.5, 0.5, "none", transform=ax.transAxes, ha="center", va="center")
    else:
        pts = np.asarray(xy, dtype=np.float32)
        if pts.ndim == 2 and pts.shape[0] != 2 and pts.shape[1] == 2:
            pts = pts.T
        if pts.ndim == 2 and pts.shape[0] == 2:
            ax.plot(pts[0], pts[1], color=color, linewidth=1.4)
        else:
            ax.text(0.5, 0.5, "invalid", transform=ax.transAxes, ha="center", va="center")
    ax.set_xlim(-0.02, 1.02)
    ax.set_ylim(-0.18, 0.18)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.set_title(title, fontsize=10)


def plot_half_stage_examples(
    prepared: dict,
    generated_xy_np: np.ndarray | None,
    stage_tables: dict[str, pd.DataFrame],
    out_path: Path,
    n_examples: int = 4,
) -> None:
    stage_name = "init_to_half"
    if stage_name not in stage_tables:
        return
    df_stage = stage_tables[stage_name]
    if df_stage is None or df_stage.empty:
        return
    rank_col = "target_local_wiggle_score" if "target_local_wiggle_score" in df_stage.columns else "target_global_waviness_score"
    ranked = df_stage.sort_values(rank_col, ascending=False).head(n_examples)
    if ranked.empty:
        return
    nrows = len(ranked)
    ncols = 3 if generated_xy_np is not None else 2
    fig, axes = plt.subplots(nrows, ncols, figsize=(4.8 * ncols, 2.4 * nrows), squeeze=False)

    init_all = np.asarray(prepared["init_airfoils_test_np"], dtype=np.float32)
    target_all = np.asarray(prepared["target_airfoils_test_np"], dtype=np.float32)

    for row_idx, (_, row) in enumerate(ranked.iterrows()):
        pair_idx = int(row["pair_index"])
        case_num = int(row["case_num"])
        start_slice = int(row["start_slice"])
        target_slice = int(row["target_slice"])

        init_xy = _normalized_xy(init_all[pair_idx])
        target_xy = _normalized_xy(target_all[pair_idx])
        gen_xy = _normalized_xy(generated_xy_np[pair_idx]) if generated_xy_np is not None else None

        _plot_airfoil(
            axes[row_idx, 0],
            init_xy,
            color="black",
            title=f"case {case_num} init s{start_slice}",
        )
        _plot_airfoil(
            axes[row_idx, 1],
            target_xy,
            color="#1f77b4",
            title=f"true half s{target_slice}",
        )
        if generated_xy_np is not None:
            _plot_airfoil(
                axes[row_idx, 2],
                gen_xy,
                color="#9467bd",
                title="generated half",
            )

    fig.suptitle("Init-to-half examples: initial vs true half vs generated half", fontsize=13)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    fig.savefig(out_path, dpi=220)
    plt.close(fig)


def write_report(out_path: Path, summaries: dict[str, dict], stage_tables: dict[str, pd.DataFrame]) -> None:
    def _table_to_markdown_fallback(table: pd.DataFrame) -> str:
        cols = [str(c) for c in table.columns]
        header = "| " + " | ".join(cols) + " |"
        sep = "| " + " | ".join(["---"] * len(cols)) + " |"
        rows = []
        for _, row in table.iterrows():
            vals = []
            for col in table.columns:
                val = row[col]
                if pd.isna(val):
                    vals.append("")
                elif isinstance(val, (float, np.floating)):
                    vals.append(f"{float(val):.6g}")
                else:
                    vals.append(str(val))
            rows.append("| " + " | ".join(vals) + " |")
        return "\n".join([header, sep] + rows)

    lines = ["# Stage Waviness Analysis", ""]
    for stage_name, summary in summaries.items():
        lines.append(f"## {stage_name}")
        lines.append("")
        for key, value in summary.items():
            lines.append(f"- {key}: {value}")
        lines.append("")
        table = stage_tables.get(stage_name)
        if table is not None and not table.empty:
            cols = [c for c in [
                "case_num",
                "start_slice",
                "target_slice",
                "target_global_waviness_score",
                "init_global_waviness_score",
                "target_minus_init_global_waviness",
                "generated_global_waviness_score",
                "generated_minus_target_global_waviness",
            ] if c in table.columns]
            if cols:
                top = table.sort_values("target_global_waviness_score", ascending=False).head(10)[cols]
                try:
                    lines.append(top.to_markdown(index=False))
                except Exception:
                    lines.append(_table_to_markdown_fallback(top))
                lines.append("")
    out_path.write_text("\n".join(lines), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description="Checkpoint-based stage waviness analysis for model_on_step_new.")
    parser.add_argument("--fraction", type=int, default=DEFAULT_FRACTION)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--skip-generation", action="store_true", help="Only analyze target/init waviness, skip DDM generation.")
    args = parser.parse_args()

    model.set_seed(model.SEED)
    device = resolve_device()
    output_dir = resolve_output_dir(args.fraction, args.output_dir)
    prepared = pipeline.prepare_data_a()
    prepared.update(rebuild_test_pairs_from_raw())
    if "alpha_test_np" not in prepared:
        prepared.update(recover_alpha_arrays())

    lengths = {
        "init_airfoils_test_np": len(prepared["init_airfoils_test_np"]),
        "target_airfoils_test_np": len(prepared["target_airfoils_test_np"]),
        "c_test_np": len(prepared["c_test_np"]),
        "alpha_test_np": len(prepared["alpha_test_np"]),
        "case_nums_test_np": len(prepared["case_nums_test_np"]),
        "pair_stage_test_np": len(prepared["pair_stage_test_np"]),
    }
    if len(set(lengths.values())) != 1:
        raise RuntimeError(f"Inconsistent rebuilt test pair lengths: {lengths}")

    generated_xy_np = None
    if not args.skip_generation:
        bae_model, unet, sampler = load_models(device)
        generated_xy_np = _device_batch_generate(
            bae_model=bae_model,
            unet=unet,
            sampler=sampler,
            init_xy_np=np.asarray(prepared["init_airfoils_test_np"], dtype=np.float32),
            c_np=np.asarray(prepared["c_test_np"], dtype=np.float32),
            alpha_true_np=np.asarray(prepared["alpha_test_np"], dtype=np.float32),
            start_slices_np=np.asarray(prepared["pair_start_slice_test_np"], dtype=np.int64),
            target_slices_np=np.asarray(prepared["pair_target_slice_test_np"], dtype=np.int64),
            final_slices_np=np.asarray(prepared["pair_final_slice_test_np"], dtype=np.int64),
            device=device,
        )

    stage_names = sorted(np.unique(np.asarray(prepared["pair_stage_test_np"], dtype=object)).tolist())
    stage_tables = {}
    summaries = {}
    all_rows = []
    for stage_name in stage_names:
        df_stage = build_stage_dataframe(prepared, stage_name, generated_xy_np=generated_xy_np)
        stage_tables[stage_name] = df_stage
        summary = summarize_stage(df_stage, "target_")
        if any(c.startswith("generated_") for c in df_stage.columns):
            summary.update(summarize_stage(df_stage, "generated_"))
        summaries[stage_name] = summary
        if not df_stage.empty:
            all_rows.append(df_stage)
            df_stage.to_csv(output_dir / f"waviness_{stage_name}.csv", index=False)

    all_df = pd.concat(all_rows, ignore_index=True) if all_rows else pd.DataFrame()
    if not all_df.empty:
        all_df.to_csv(output_dir / "waviness_all_stages.csv", index=False)
        plot_stage_hist(all_df, output_dir / "waviness_target_hist_by_stage.png")
    plot_half_stage_examples(
        prepared=prepared,
        generated_xy_np=generated_xy_np,
        stage_tables=stage_tables,
        out_path=output_dir / "init_to_half_examples.png",
        n_examples=4,
    )

    save_json({"stage_summaries": summaries}, output_dir / "waviness_summary.json")
    write_report(output_dir / "waviness_report.md", summaries, stage_tables)
    print(f"Waviness analysis written to: {output_dir}")


if __name__ == "__main__":
    main()
