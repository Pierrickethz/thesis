from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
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
DEFAULT_CLUSTER_Q = 4

ATTRIBUTE_LABELS = {
    "true_max_thickness": "t_max",
    "true_le_thickness_max": "le_t_max",
    "true_x_max_thickness": "x_t_max",
    "aoa_true": "aoa",
    "mach": "mach",
    "reynolds": "re",
    "cl_target": "cl",
    "min_area": "min_area",
}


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


def build_cluster_summary_long(df: pd.DataFrame, by_cols: list[str], value_cols: list[str], q: int = DEFAULT_CLUSTER_Q) -> pd.DataFrame:
    rows: list[pd.DataFrame] = []
    for by_col in by_cols:
        if by_col not in df.columns:
            continue
        summary = build_cluster_summary(df, by_col, value_cols, q=q)
        if summary.empty:
            continue
        bin_col = f"{by_col}_bin"
        summary = summary.rename(columns={bin_col: "bin"})
        summary.insert(0, "attribute", by_col)
        rows.append(summary)
    if not rows:
        return pd.DataFrame()
    return pd.concat(rows, ignore_index=True)


def plot_cluster_heatmaps(summary_long: pd.DataFrame, save_path: Path) -> None:
    if summary_long.empty:
        return

    metric_titles = {
        "abs_err_max_thickness": "Thickness Error",
        "abs_err_le_thickness_max": "Leading-Edge Error",
        "abs_err_x_max_thickness": "Thickness-X Error",
        "xy_mse": "XY MSE",
    }
    metrics = [m for m in metric_titles if m in summary_long.columns]
    if not metrics:
        return

    attributes = summary_long["attribute"].drop_duplicates().tolist()
    bin_labels = []
    for attr in attributes:
        sub = summary_long[summary_long["attribute"] == attr]
        labels = sub["bin"].astype(str).tolist()
        if len(labels) > len(bin_labels):
            bin_labels = labels

    nrows = 2
    ncols = int(np.ceil(len(metrics) / nrows))
    fig, axes = plt.subplots(nrows, ncols, figsize=(6.2 * ncols, 4.6 * nrows), squeeze=False)

    for idx, metric in enumerate(metrics):
        ax = axes[idx // ncols][idx % ncols]
        heat = np.full((len(bin_labels), len(attributes)), np.nan, dtype=np.float64)
        count_heat = np.zeros((len(bin_labels), len(attributes)), dtype=np.int64)
        for col_idx, attr in enumerate(attributes):
            sub = summary_long[summary_long["attribute"] == attr].reset_index(drop=True)
            for row_idx in range(min(len(bin_labels), len(sub))):
                heat[row_idx, col_idx] = float(sub.loc[row_idx, metric])
                count_heat[row_idx, col_idx] = int(sub.loc[row_idx, "n"])

        finite = np.isfinite(heat)
        vmin = float(np.nanmin(heat)) if np.any(finite) else 0.0
        vmax = float(np.nanmax(heat)) if np.any(finite) else 1.0
        if abs(vmax - vmin) < 1e-12:
            vmax = vmin + 1.0

        im = ax.imshow(heat, aspect="auto", cmap="YlOrRd", vmin=vmin, vmax=vmax)
        ax.set_title(metric_titles[metric])
        ax.set_xticks(np.arange(len(attributes)))
        ax.set_xticklabels([ATTRIBUTE_LABELS.get(a, a) for a in attributes], fontsize=10, rotation=25, ha="right")
        ax.set_yticks(np.arange(len(bin_labels)))
        ax.set_yticklabels([f"Q{i + 1}" for i in range(len(bin_labels))], fontsize=10)
        ax.set_xlabel("Attribute")
        ax.set_ylabel("Quantile Bin")

        for row_idx in range(heat.shape[0]):
            for col_idx in range(heat.shape[1]):
                if np.isfinite(heat[row_idx, col_idx]):
                    ax.text(
                        col_idx,
                        row_idx,
                        f"{heat[row_idx, col_idx]:.3g}",
                        ha="center",
                        va="center",
                        fontsize=9,
                        color="black",
                    )
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    for idx in range(len(metrics), nrows * ncols):
        axes[idx // ncols][idx % ncols].axis("off")

    fig.suptitle("Model A Weak Regions by Attribute Quantile", fontsize=13)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(save_path, dpi=220)
    plt.close(fig)


def plot_cluster_rankings(summary_long: pd.DataFrame, output_dir: Path) -> None:
    if summary_long.empty:
        return

    metric_titles = {
        "abs_err_max_thickness": "Thickness Error",
        "abs_err_le_thickness_max": "Leading-Edge Error",
        "abs_err_x_max_thickness": "Thickness-X Error",
        "xy_mse": "XY MSE",
    }
    metrics = [m for m in metric_titles if m in summary_long.columns]
    if not metrics:
        return

    for metric in metrics:
        sub = summary_long[["attribute", "bin", "n", metric]].dropna().copy()
        if sub.empty:
            continue
        sub["label"] = sub["attribute"].map(lambda a: ATTRIBUTE_LABELS.get(a, a)) + " | " + sub["bin"].map(str)
        sub = sub.sort_values(metric, ascending=False).head(12)
        sub = sub.iloc[::-1]

        fig, ax = plt.subplots(figsize=(10.5, 6.8))
        bars = ax.barh(sub["label"], sub[metric], color="#d95f02", alpha=0.88)
        ax.set_title(f"Worst Attribute Clusters: {metric_titles[metric]}")
        ax.set_xlabel(metric_titles[metric])
        ax.set_ylabel("Attribute | Quantile bin")
        ax.grid(axis="x", alpha=0.25)

        for bar, val, n in zip(bars, sub[metric], sub["n"]):
            ax.text(
                float(val),
                bar.get_y() + bar.get_height() / 2.0,
                f"  {float(val):.3g} (n={int(n)})",
                va="center",
                ha="left",
                fontsize=9,
            )

        fig.tight_layout()
        fig.savefig(output_dir / f"cluster_ranking_{metric}.png", dpi=220)
        plt.close(fig)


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
    parser.add_argument("--cluster-q", type=int, default=DEFAULT_CLUSTER_Q, help="Number of quantile bins used for cluster summaries and plots.")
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
        "Cluster By Target Max Thickness": build_cluster_summary(df, "true_max_thickness", cluster_value_cols, q=args.cluster_q) if "true_max_thickness" in df.columns else pd.DataFrame(),
        "Cluster By AoA": build_cluster_summary(df, "aoa_true", cluster_value_cols, q=args.cluster_q) if "aoa_true" in df.columns else pd.DataFrame(),
        "Cluster By Mach": build_cluster_summary(df, "mach", cluster_value_cols, q=args.cluster_q) if "mach" in df.columns else pd.DataFrame(),
        "Cluster By Reynolds": build_cluster_summary(df, "reynolds", cluster_value_cols, q=args.cluster_q) if "reynolds" in df.columns else pd.DataFrame(),
        "Cluster By Min Area": build_cluster_summary(df, "min_area", cluster_value_cols, q=args.cluster_q) if "min_area" in df.columns else pd.DataFrame(),
    }

    for name, table in cluster_tables.items():
        if not table.empty:
            slug = name.lower().replace(" ", "_")
            table.to_csv(output_dir / f"{slug}.csv", index=False)

    cluster_attr_cols = [
        col
        for col in [
            "true_max_thickness",
            "true_le_thickness_max",
            "true_x_max_thickness",
            "aoa_true",
            "mach",
            "reynolds",
            "cl_target",
            "min_area",
        ]
        if col in df.columns
    ]
    cluster_summary_long = build_cluster_summary_long(df, cluster_attr_cols, cluster_value_cols, q=args.cluster_q)
    if not cluster_summary_long.empty:
        cluster_summary_long.to_csv(output_dir / "cluster_attribute_summary_long.csv", index=False)
        plot_cluster_heatmaps(cluster_summary_long, output_dir / "cluster_attribute_heatmaps.png")
        plot_cluster_rankings(cluster_summary_long, output_dir)

    write_markdown_report(output_dir / "model_a_error_analysis.md", df, worst_tables, cluster_tables)
    print(f"Analysis written to: {output_dir}")
    print(f"Markdown report: {output_dir / 'model_a_error_analysis.md'}")


if __name__ == "__main__":
    main()
