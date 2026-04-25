from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

try:
    if __package__:
        from . import pipeline
    else:
        raise ImportError
except Exception:
    import sys

    _THIS_DIR = Path(__file__).resolve().parent
    if str(_THIS_DIR) not in sys.path:
        sys.path.insert(0, str(_THIS_DIR))
    import pipeline


DEFAULT_FRACTION = 100
DEFAULT_TOP_K = 25


def default_metrics_csv(fraction: int) -> Path:
    return pipeline.output_root_a / f"frac{fraction}" / "metrics" / "csv" / "block_a_airfoil_statistics_per_sample_a_new.csv"


def load_case_context() -> pd.DataFrame:
    prepared = pipeline.prepare_data_a()
    return pd.DataFrame(
        {
            "case_num": np.asarray(prepared["case_nums_test_np"], dtype=np.int64),
            "mach": np.asarray(prepared["c_test_np"], dtype=np.float32)[:, 0],
            "reynolds": np.asarray(prepared["c_test_np"], dtype=np.float32)[:, 1],
            "cl_target": np.asarray(prepared["c_test_np"], dtype=np.float32)[:, 2],
            "min_area": np.asarray(prepared["c_test_np"], dtype=np.float32)[:, 3],
            "alpha_true_context": np.asarray(prepared["alpha_test_np"], dtype=np.float32).reshape(-1),
            "area_initial": np.asarray(prepared["area_initial_test_np"], dtype=np.float32),
        }
    )


def add_error_columns(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    metric_pairs = [
        ("max_thickness", "abs"),
        ("mean_thickness", "abs"),
        ("x_max_thickness", "abs"),
        ("le_thickness_mean", "abs"),
        ("le_thickness_max", "abs"),
        ("max_camber_abs", "abs"),
        ("mean_camber", "signed"),
        ("x_max_camber_abs", "abs"),
        ("le_camber_mean", "signed"),
    ]
    for metric_name, mode in metric_pairs:
        gen_col = f"gen_{metric_name}"
        true_col = f"true_{metric_name}"
        if gen_col not in out.columns or true_col not in out.columns:
            continue
        diff = out[gen_col] - out[true_col]
        out[f"err_{metric_name}"] = diff
        out[f"abs_err_{metric_name}"] = diff.abs() if mode == "abs" else diff.abs()

    if "xy_mse" in out.columns:
        out["rmse_xy"] = np.sqrt(np.maximum(out["xy_mse"].astype(np.float64), 0.0))
    if "aoa_true" in out.columns and "aoa_pred" in out.columns:
        out["err_aoa"] = out["aoa_pred"] - out["aoa_true"]
        out["abs_err_aoa"] = out["err_aoa"].abs()
    return out


def build_cluster_summary(df: pd.DataFrame, by_col: str, value_cols: list[str], q: int = 4) -> pd.DataFrame:
    valid = df[[by_col] + value_cols].copy()
    valid = valid.replace([np.inf, -np.inf], np.nan).dropna(subset=[by_col])
    if valid.empty:
        return pd.DataFrame()
    try:
        valid["_bin"] = pd.qcut(valid[by_col], q=min(q, valid[by_col].nunique()), duplicates="drop")
    except ValueError:
        return pd.DataFrame()
    summary = valid.groupby("_bin", observed=True).agg(
        n=(" _bin".strip(), "size"),
        **{col: (col, "mean") for col in value_cols},
    )
    summary = summary.reset_index().rename(columns={"_bin": f"{by_col}_bin"})
    return summary


def write_markdown_report(
    out_path: Path,
    df: pd.DataFrame,
    worst_tables: dict[str, pd.DataFrame],
    cluster_tables: dict[str, pd.DataFrame],
) -> None:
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

    lines: list[str] = []
    lines.append("# Model A Error Analysis")
    lines.append("")
    lines.append(f"- evaluated samples: {len(df)}")
    if "geom_gen_ok" in df.columns:
        lines.append(f"- valid generated geometry rows: {int(df['geom_gen_ok'].fillna(False).sum())}")
    if "xy_mse" in df.columns:
        lines.append(f"- mean xy_mse: {df['xy_mse'].mean():.6e}")
    if "abs_err_max_thickness" in df.columns:
        lines.append(f"- mean abs thickness error: {df['abs_err_max_thickness'].mean():.6e}")
    if "abs_err_le_thickness_max" in df.columns:
        lines.append(f"- mean abs leading-edge thickness error: {df['abs_err_le_thickness_max'].mean():.6e}")
    lines.append("")

    for title, table in worst_tables.items():
        lines.append(f"## {title}")
        lines.append("")
        if table.empty:
            lines.append("No rows available.")
        else:
            try:
                lines.append(table.to_markdown(index=False))
            except ImportError:
                lines.append(_table_to_markdown_fallback(table))
        lines.append("")

    for title, table in cluster_tables.items():
        lines.append(f"## {title}")
        lines.append("")
        if table.empty:
            lines.append("No summary available.")
        else:
            try:
                lines.append(table.to_markdown(index=False))
            except ImportError:
                lines.append(_table_to_markdown_fallback(table))
        lines.append("")

    out_path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Analyze Model A generation errors for thickness and leading-edge issues.")
    parser.add_argument("--metrics-csv", type=Path, default=None, help="Path to block_a_airfoil_statistics_per_sample_a_new.csv")
    parser.add_argument("--fraction", type=int, default=DEFAULT_FRACTION, help="Output fraction folder used when metrics csv is omitted.")
    parser.add_argument("--top-k", type=int, default=DEFAULT_TOP_K, help="Number of worst samples to keep per ranking.")
    args = parser.parse_args()

    metrics_csv = args.metrics_csv or default_metrics_csv(args.fraction)
    if not metrics_csv.exists():
        raise FileNotFoundError(f"Metrics CSV not found: {metrics_csv}")

    output_dir = metrics_csv.parent / "analysis"
    output_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(metrics_csv)
    context_df = load_case_context()
    if "case_num" in df.columns:
        df = df.merge(context_df, on="case_num", how="left", suffixes=("", "_ctx"))

    df = add_error_columns(df)
    df.to_csv(output_dir / "generation_errors_enriched.csv", index=False)

    keep_cols = [
        col
        for col in [
            "sample_index",
            "case_num",
            "xy_mse",
            "xy_mae",
            "aoa_true",
            "aoa_pred",
            "abs_err_max_thickness",
            "err_max_thickness",
            "true_max_thickness",
            "gen_max_thickness",
            "abs_err_le_thickness_max",
            "err_le_thickness_max",
            "true_le_thickness_max",
            "gen_le_thickness_max",
            "abs_err_x_max_thickness",
            "err_x_max_thickness",
            "true_x_max_thickness",
            "gen_x_max_thickness",
            "mach",
            "reynolds",
            "cl_target",
            "min_area",
            "alpha_true_context",
        ]
        if col in df.columns
    ]

    worst_tables = {
        "Worst Thickness Cases": df.sort_values("abs_err_max_thickness", ascending=False)[keep_cols].head(args.top_k)
        if "abs_err_max_thickness" in df.columns else pd.DataFrame(),
        "Worst Leading-Edge Cases": df.sort_values("abs_err_le_thickness_max", ascending=False)[keep_cols].head(args.top_k)
        if "abs_err_le_thickness_max" in df.columns else pd.DataFrame(),
        "Worst Thickness-Location Cases": df.sort_values("abs_err_x_max_thickness", ascending=False)[keep_cols].head(args.top_k)
        if "abs_err_x_max_thickness" in df.columns else pd.DataFrame(),
        "Worst XY MSE Cases": df.sort_values("xy_mse", ascending=False)[keep_cols].head(args.top_k)
        if "xy_mse" in df.columns else pd.DataFrame(),
    }

    for name, table in worst_tables.items():
        if not table.empty:
            slug = name.lower().replace(" ", "_")
            table.to_csv(output_dir / f"{slug}.csv", index=False)

    cluster_value_cols = [col for col in ["xy_mse", "abs_err_max_thickness", "abs_err_le_thickness_max", "abs_err_x_max_thickness", "abs_err_aoa"] if col in df.columns]
    cluster_tables = {
        "Cluster By Target Max Thickness": build_cluster_summary(df, "true_max_thickness", cluster_value_cols) if "true_max_thickness" in df.columns else pd.DataFrame(),
        "Cluster By AoA": build_cluster_summary(df, "aoa_true", cluster_value_cols) if "aoa_true" in df.columns else pd.DataFrame(),
        "Cluster By Mach": build_cluster_summary(df, "mach", cluster_value_cols) if "mach" in df.columns else pd.DataFrame(),
        "Cluster By Reynolds": build_cluster_summary(df, "reynolds", cluster_value_cols) if "reynolds" in df.columns else pd.DataFrame(),
        "Cluster By Min Area": build_cluster_summary(df, "min_area", cluster_value_cols) if "min_area" in df.columns else pd.DataFrame(),
    }

    for name, table in cluster_tables.items():
        if not table.empty:
            slug = name.lower().replace(" ", "_")
            table.to_csv(output_dir / f"{slug}.csv", index=False)

    write_markdown_report(output_dir / "model_a_error_analysis.md", df, worst_tables, cluster_tables)
    print(f"Analysis written to: {output_dir}")
    print(f"Markdown report: {output_dir / 'model_a_error_analysis.md'}")


if __name__ == "__main__":
    main()
