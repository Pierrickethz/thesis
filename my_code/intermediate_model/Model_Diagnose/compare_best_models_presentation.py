"""Presentation comparison for the selected best Model A and best Model B.

Creates:
- outputs/best_models/presentation_table.png
- outputs/best_models/geometry_bar_chart.png
- outputs/best_models/model_component_table.png
- outputs/best_models/average_values.csv
- outputs/best_models/geometry_values.csv
- outputs/best_models/summary.json

Uses saved metrics only; no model loading/training.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
INTERMEDIATE = HERE.parent

MODEL_A_REL = Path("dataefficiency/outputs/model_a_newAE_kopie_new_n748")
MODEL_B_REL = Path("dataefficiency/outputs/gradient_ddpm_cp128_x0_progress_logmag_bwd2grad_wavy_dir150_early075_n748_s43")

GEOM_KEYS = [
    "max_thickness",
    "mean_thickness",
    "x_max_thickness",
    "max_camber_abs",
    "mean_camber",
    "x_max_camber_abs",
]

TABLE_SPECS = [
    ("xy_mse", "XY MSE", "lower"),
    ("xy_mse_median", "XY MSE median", "lower"),
    ("xy_mse_p90", "XY MSE p90", "lower"),
    ("xy_rmse", "XY RMSE", "lower"),
    ("direct_aoa_rmse", "direct_aoa_RMSE", "lower"),
    ("aoa_mae", "AoA MAE", "lower"),
    ("aoa_bias_abs", "|AoA bias|", "lower"),
]


def existing_default(rel: Path) -> Path:
    candidates = [
        Path("/cluster/home/pdeboer/thesis/my_code/intermediate_model") / rel,
        INTERMEDIATE / rel,
    ]
    for c in candidates:
        if c.exists():
            return c
    return candidates[0]


def read_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def metric_json(run_dir: Path) -> dict[str, Any]:
    p = run_dir / "metrics" / "metrics_summary.json"
    if not p.exists():
        p = run_dir / "metrics_summary.json"
    if not p.exists():
        raise FileNotFoundError(f"metrics_summary.json not found under {run_dir}")
    return read_json(p)


def rollout_json(run_dir: Path) -> dict[str, Any]:
    for rel in [
        Path("diag_pipeline/rollout/rollout_eval_clip0.075.json"),
        Path("plots/rollout_eval_clip0.075.json"),
    ]:
        p = run_dir / rel
        if p.exists():
            return read_json(p)
    return {}


def fnum(v: Any) -> float | None:
    try:
        x = float(v)
    except (TypeError, ValueError):
        return None
    return x if math.isfinite(x) else None


def first(*vals: Any) -> float | None:
    for v in vals:
        x = fnum(v)
        if x is not None:
            return x
    return None


def dig(d: dict[str, Any], *keys: str) -> Any:
    cur: Any = d
    for k in keys:
        if not isinstance(cur, dict):
            return None
        cur = cur.get(k)
    return cur


def fmt(v: Any) -> str:
    x = fnum(v)
    if x is None:
        return "-"
    if abs(x) < 1e-3 or abs(x) >= 1e4:
        return f"{x:.3e}"
    return f"{x:.3f}"


def geom_errors(gen: dict[str, Any]) -> tuple[dict[str, dict[str, float | None]], float | None]:
    stats = gen.get("airfoil_statistics_generated_vs_true") or {}
    rows: dict[str, dict[str, float | None]] = {}
    rels: list[float] = []
    for key in GEOM_KEYS:
        g = fnum(stats.get(f"{key}_generated"))
        t = fnum(stats.get(f"{key}_true"))
        abs_err = abs(g - t) if g is not None and t is not None else None
        rel_err = abs_err / abs(t) if abs_err is not None and t not in (None, 0.0) else None
        if rel_err is not None:
            rels.append(rel_err)
        rows[key] = {"generated": g, "true": t, "abs_error": abs_err, "rel_error": rel_err}
    mean_rel = float(np.mean(rels)) if rels else None
    return rows, mean_rel


def extract_model_a(run_dir: Path) -> dict[str, Any]:
    m = metric_json(run_dir)
    gen = dig(m, "DDM", "generation_metrics") or {}
    geom, geom_mean = geom_errors(gen)
    aoa_bias = first(gen.get("aoa_bias"))
    return {
        "name": "Model A",
        "run_dir": str(run_dir),
        "xy_mse": first(gen.get("xy_mse"), gen.get("xy_mse_sample_mean")),
        "xy_mse_median": first(gen.get("xy_mse_sample_median")),
        "xy_mse_p90": first(gen.get("xy_mse_sample_p90")),
        "xy_rmse": first(gen.get("xy_rmse")),
        "direct_aoa_rmse": first(gen.get("direct_aoa_rmse"), gen.get("final_aoa_rmse"), gen.get("aoa_rmse")),
        "aoa_mae": first(gen.get("aoa_mae")),
        "aoa_bias_abs": abs(aoa_bias) if aoa_bias is not None else None,
        "aoa_corr": first(gen.get("aoa_corr")),
        "shape_mse": first(gen.get("shape_mse")),
        "shape_mae": first(gen.get("shape_mae")),
        "contour_success": first(gen.get("contour_extraction_success_rate")),
        "geometry_rel_error_mean": geom_mean,
        "geometry": geom,
        "source_note": "direct generation metrics",
    }


def extract_model_b(run_dir: Path) -> dict[str, Any]:
    m = metric_json(run_dir)
    roll = rollout_json(run_dir)
    gen = dig(m, "DDM", "generation_metrics") or {}
    geom, geom_mean = geom_errors(gen)
    aoa_bias = first(gen.get("aoa_bias"))
    return {
        "name": "Model B",
        "run_dir": str(run_dir),
        "xy_mse": first(roll.get("rollout_final_xy_mse_mean"), gen.get("rollout_clip_0_075_xy_mse")),
        "xy_mse_median": first(roll.get("rollout_final_xy_mse_median"), gen.get("rollout_clip_0_075_xy_mse_median")),
        "xy_mse_p90": first(roll.get("rollout_final_xy_mse_p90")),
        "xy_rmse": first(roll.get("rollout_final_xy_rmse")),
        "direct_aoa_rmse": first(gen.get("direct_aoa_rmse"), gen.get("final_aoa_rmse"), gen.get("aoa_rmse")),
        "aoa_mae": first(gen.get("aoa_mae")),
        "aoa_bias_abs": abs(aoa_bias) if aoa_bias is not None else None,
        "aoa_corr": first(gen.get("aoa_corr")),
        "shape_mse": first(gen.get("shape_mse")),
        "shape_mae": first(gen.get("shape_mae")),
        "contour_success": first(gen.get("contour_extraction_success_rate")),
        "geometry_rel_error_mean": geom_mean,
        "geometry": geom,
        "one_step_xy_mse": first(gen.get("xy_mse")),
        "source_note": "Model B uses clipped rollout metrics for XY; generation metrics for AoA/shape/geometry",
    }


def winner(av: Any, bv: Any, direction: str) -> str:
    a, b = fnum(av), fnum(bv)
    if a is None or b is None:
        return ""
    if direction == "higher":
        return "A" if a > b else "B" if b > a else "tie"
    return "A" if a < b else "B" if b < a else "tie"


def table_rows(a: dict[str, Any], b: dict[str, Any]) -> list[dict[str, Any]]:
    out = []
    for key, label, direction in TABLE_SPECS:
        out.append({
            "key": key,
            "metric": label,
            "model_a": a.get(key),
            "model_b": b.get(key),
            "winner": winner(a.get(key), b.get(key), direction),
        })
    return out


def write_csv(rows: list[dict[str, Any]], path: Path) -> None:
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["metric", "model_a", "model_b"])
        w.writeheader()
        for r in rows:
            w.writerow({"metric": r["metric"], "model_a": fmt(r["model_a"]), "model_b": fmt(r["model_b"])})


def write_geom_csv(a: dict[str, Any], b: dict[str, Any], path: Path) -> None:
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["metric", "model", "generated", "true", "rel_error"])
        w.writeheader()
        for model_name, rec in [("Model A", a), ("Model B", b)]:
            for key in GEOM_KEYS:
                g = rec["geometry"].get(key, {})
                w.writerow({"metric": key, "model": model_name, "generated": fmt(g.get("generated")), "true": fmt(g.get("true")), "rel_error": fmt(g.get("rel_error"))})


def plot_table(rows: list[dict[str, Any]], out_png: Path) -> None:
    cell_text = [[r["metric"], fmt(r["model_a"]), fmt(r["model_b"])] for r in rows]
    fig_h = max(4.5, 0.42 * len(cell_text) + 1.4)
    fig, ax = plt.subplots(figsize=(11, fig_h))
    ax.axis("off")
    ax.set_title("Best Model A vs Best Model B", fontsize=16, fontweight="bold", pad=14)
    table = ax.table(
        cellText=cell_text,
        colLabels=["Metric", "Model A", "Model B"],
        cellLoc="center",
        colLoc="center",
        loc="center",
        colWidths=[1/3, 1/3, 1/3],
    )
    table.auto_set_font_size(False)
    table.set_fontsize(10)
    table.scale(1, 1.35)
    for (row, col), cell in table.get_celld().items():
        cell.set_edgecolor("#d7d7d7")
        if row == 0:
            cell.set_facecolor("#3b0764")
            cell.get_text().set_color("white")
            cell.get_text().set_fontweight("bold")
        else:
            cell.set_facecolor("white")
            cell.get_text().set_color("#222222")
        cell.get_text().set_ha("center")
    fig.tight_layout()
    fig.savefig(out_png, dpi=220, bbox_inches="tight")
    plt.close(fig)


def plot_geometry(a: dict[str, Any], b: dict[str, Any], out_png: Path) -> None:
    labels = [k.replace("_", " ") for k in GEOM_KEYS]
    a_vals = [a["geometry"].get(k, {}).get("rel_error") or 0.0 for k in GEOM_KEYS]
    b_vals = [b["geometry"].get(k, {}).get("rel_error") or 0.0 for k in GEOM_KEYS]
    x = np.arange(len(GEOM_KEYS))
    width = 0.36
    fig, ax = plt.subplots(figsize=(11, 5.6))
    ax.bar(x - width / 2, a_vals, width, label="Model A", color="#2563eb")
    ax.bar(x + width / 2, b_vals, width, label="Model B", color="#f59e0b")
    ax.set_ylabel("relative error |generated - true| / |true|")
    ax.set_title("Geometry Descriptor Errors")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=25, ha="right")
    ax.grid(axis="y", alpha=0.25)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(out_png, dpi=220)
    plt.close(fig)


def plot_component_table(out_png: Path) -> None:
    rows = [
        ["Data", r"$\{z_{initial}, z_{final}\}$", r"$\{z_i, z_{i+5}\}$"],
        ["Training Data", "1 pair per optimization case", "2221"],
        ["Prediction Target", "Final airfoil geometry", r"$\Delta z = z_{i+5} - z_i$"],
        ["AE Architecture", "Shared Bezier Autoencoder", ""],
        ["Latent Space", "cp-layers=(384,384,256), w-layers=(384,256), latent_channels=3", ""],
        ["Conditioning", "Mach, Reynolds, $C_L$ target, minimum\narea, AoA", "Mach, Reynolds, $C_L$ target, minimum\narea, AoA, progress"],
        ["Diffusion Target", r"Noise prediction ($\epsilon$)", r"Delta prediction ($x_0$ parameterization)"],
        ["Diffusion Schedule", r"1000 diffusion steps, linear $\beta$: $10^{-4} \rightarrow 0.02$", ""],
        ["Additional Losses", "Geometry MSE", "Direction loss (w = 0.15), log-\nmagnitude loss (w = 0.005)"],
        ["Rollout", "Not required", r"Autoregressive rollout with $\Delta$ clipping\n(0.075)"],
        ["Optimizer", "Adam, batch size 32, max. 4500 epochs with early stopping", ""],
    ]

    fig, ax = plt.subplots(figsize=(12.8, 5.1))
    ax.axis("off")
    table = ax.table(
        cellText=rows,
        colLabels=["Component", "Model A", "Model B"],
        cellLoc="left",
        colLoc="left",
        loc="center",
        colWidths=[0.24, 0.37, 0.39],
    )
    table.auto_set_font_size(False)
    table.set_fontsize(13)
    table.scale(1.0, 1.5)

    nrows = len(rows) + 1
    ncols = 3
    for (row, col), cell in table.get_celld().items():
        cell.set_facecolor("white")
        cell.set_edgecolor("black")
        cell.set_linewidth(0.0)
        cell.visible_edges = ""
        cell.PAD = 0.05
        txt = cell.get_text()
        txt.set_fontfamily("serif")
        txt.set_va("center")
        if row == 0:
            txt.set_fontweight("bold")
            txt.set_color("white")
            cell.set_facecolor("#d97706")
            cell.visible_edges = "TB"
            cell.set_linewidth(1.1)
        elif row == nrows - 1:
            cell.visible_edges = "B"
            cell.set_linewidth(1.1)
        txt.set_ha("center")

    # Visually merge Model A/B columns for shared components.
    merged_rows = [4, 5, 8, 11]  # table row indices incl. header
    for r in merged_rows:
        left = table[(r, 1)]
        right = table[(r, 2)]
        left.set_width(left.get_width() + right.get_width())
        right.set_width(0.0)
        right.get_text().set_text("")
        left.get_text().set_ha("center")

    # Give wrapped rows a little more vertical room, matching the paper-style layout.
    for r in [6, 9, 10]:
        for c in range(ncols):
            table[(r, c)].set_height(table[(r, c)].get_height() * 1.35)

    fig.tight_layout(pad=0.35)
    fig.savefig(out_png, dpi=240, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-a", type=Path, default=existing_default(MODEL_A_REL))
    ap.add_argument("--model-b", type=Path, default=existing_default(MODEL_B_REL))
    ap.add_argument("--out", type=Path, default=HERE / "outputs" / "best_models")
    args = ap.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    a = extract_model_a(args.model_a)
    b = extract_model_b(args.model_b)
    rows = table_rows(a, b)

    summary = {"model_a": a, "model_b": b, "average_values": rows}
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=True), encoding="utf-8")
    write_csv(rows, args.out / "average_values.csv")
    write_geom_csv(a, b, args.out / "geometry_values.csv")
    plot_table(rows, args.out / "presentation_table.png")
    plot_geometry(a, b, args.out / "geometry_bar_chart.png")
    plot_component_table(args.out / "model_component_table.png")

    print(f"[table] {args.out / 'presentation_table.png'}")
    print(f"[component] {args.out / 'model_component_table.png'}")
    print(f"[geometry] {args.out / 'geometry_bar_chart.png'}")
    print(f"[csv] {args.out / 'average_values.csv'}")
    print(f"[json] {args.out / 'summary.json'}")
    for r in rows[:6]:
        print(f"{r['metric']}: A={fmt(r['model_a'])} B={fmt(r['model_b'])}")


if __name__ == "__main__":
    main()
