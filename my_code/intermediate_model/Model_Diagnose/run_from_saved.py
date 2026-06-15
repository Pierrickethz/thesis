"""Rebuild Model_Diagnose plots and JSON from locally stored metrics_summary files.

Keeps Plot 3 (stepdelta) unchanged. Regenerates:
  1_geometry_vs_floor.png   — correct per-model AE floors
  2_accumulation_vs_progress.png — updated final-point labels
  5_aoa_metrics.png         — correct AoA numbers (no per-case scatter locally)
  comparison_summary_from_saved.json
  report_from_saved.md

Sources:
  MODEL_A_SUMMARY  : model_a_newAE_kopie_new/outputs/.../metrics/metrics_summary.json
  GRADIENT_SUMMARY : gradient_diffusion_model/outputs/.../eval/metrics_summary.json
  GRADIENT_ROLLOUT : gradient_diffusion_model/outputs/.../plots/rollout_eval_clip0.075.json
  EXISTING_SUMMARY : Model_Diagnose/outputs/comparison_summary.json  (for per-case arrays like violin, cosine, accumulation curve)
"""
from __future__ import annotations
import argparse
import json
import copy
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# ── Paths ─────────────────────────────────────────────────────────────────────
_BASE = Path(__file__).resolve().parent

MODEL_A_SUMMARY  = _BASE.parent / "model_a_newAE_kopie_new/outputs/model_a_newAE_kopie_new_frac100/metrics/metrics_summary.json"
GRADIENT_SUMMARY = _BASE.parent / "gradient_diffusion_model/outputs/gradient_ddpm_cp128_x0_progress_frac100/eval/metrics_summary.json"
GRADIENT_ROLLOUT = _BASE.parent / "gradient_diffusion_model/outputs/gradient_ddpm_cp128_x0_progress_frac100/plots/rollout_eval_clip0.075.json"
EXISTING_SUMMARY = _BASE / "outputs/comparison_summary.json"

CA, CB = "tab:orange", "tab:blue"
LA, LB = "model_a (one-shot)", "gradient (stepwise)"


def _load(path):
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Required file not found: {p}")
    return json.loads(p.read_text())


def _g(d, *keys):
    for k in keys:
        if not isinstance(d, dict):
            return float("nan")
        d = d.get(k)
        if d is None:
            return float("nan")
    return d if isinstance(d, (int, float)) else float("nan")


def _save(fig, path):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, dpi=170)
    plt.close(fig)


# ── Extract numbers ────────────────────────────────────────────────────────────
def extract(ma_sum, gr_sum, gr_roll):
    a = {}
    b = {}

    # model_a
    gen = ma_sum["DDM"]["generation_metrics"]
    fl  = ma_sum["AE_floor"]
    a["xy_mse"]         = float(gen["xy_mse"])
    a["xy_rmse"]        = float(gen["xy_rmse"])
    a["shape_mse"]      = float(gen["shape_mse"])
    a["n_generated"]    = int(gen["generated_samples"])
    a["aoa_mae"]        = float(gen["aoa_mae"])
    a["aoa_rmse"]       = float(gen["aoa_rmse"])
    a["aoa_bias"]       = float(gen["aoa_bias"])
    a["aoa_corr"]       = float(gen["aoa_corr"])
    a["ae_floor_mse"]   = float(fl["ae_floor_target_xy_recon_mse"])
    a["ae_floor_n"]     = int(fl["ae_floor_target_n"])
    a["ae_floor_rmse"]  = float(fl["ae_floor_target_xy_recon_rmse"])
    st = gen.get("airfoil_statistics_generated_vs_true", {})
    a["stats"] = {
        "max_thickness_gen":    float(st.get("max_thickness_generated", float("nan"))),
        "max_thickness_true":   float(st.get("max_thickness_true", float("nan"))),
        "x_max_thickness_gen":  float(st.get("x_max_thickness_generated", float("nan"))),
        "x_max_thickness_true": float(st.get("x_max_thickness_true", float("nan"))),
        "max_camber_gen":       float(st.get("max_camber_abs_generated", float("nan"))),
        "max_camber_true":      float(st.get("max_camber_abs_true", float("nan"))),
        "x_max_camber_gen":     float(st.get("x_max_camber_abs_generated", float("nan"))),
        "x_max_camber_true":    float(st.get("x_max_camber_abs_true", float("nan"))),
    }

    # gradient rollout (fair 140-case comparison)
    b["xy_mse"]         = float(gr_roll["rollout_final_xy_mse_mean"])
    b["xy_mse_median"]  = float(gr_roll["rollout_final_xy_mse_median"])
    b["xy_rmse"]        = float(gr_roll["rollout_final_xy_rmse"])
    b["n_cases"]        = int(gr_roll["n_cases"])
    b["delta_clip"]     = float(gr_roll["delta_clip"])
    # gradient AE floor and AoA from eval/metrics_summary
    fl_b = gr_sum["AE_floor"]["target"]
    b["ae_floor_mse"]   = float(fl_b["ae_floor_xy_recon_mse"])
    b["ae_floor_n"]     = int(fl_b["ae_floor_n"])
    b["ae_floor_rmse"]  = float(fl_b["ae_floor_xy_recon_rmse"])
    gen_b = gr_sum["DDM"]["generation_metrics"]
    b["aoa_mae"]        = float(gen_b["aoa_mae"])
    b["aoa_rmse"]       = float(gen_b["aoa_rmse"])
    b["aoa_bias"]       = float(gen_b["aoa_bias"])
    b["aoa_corr"]       = float(gen_b["aoa_corr"])
    b["onestep_xy_mse"] = float(gen_b["xy_mse"])   # one-step (3224 pairs, for reference)
    b["onestep_n"]      = int(gen_b["generated_samples"])
    b["shape_mse"]      = float(gen_b["shape_mse"])
    st_b = gen_b.get("airfoil_statistics_generated_vs_true", {})
    b["stats"] = {
        "max_thickness_gen":    float(st_b.get("max_thickness_generated", float("nan"))),
        "max_thickness_true":   float(st_b.get("max_thickness_true", float("nan"))),
        "x_max_thickness_gen":  float(st_b.get("x_max_thickness_generated", float("nan"))),
        "x_max_thickness_true": float(st_b.get("x_max_thickness_true", float("nan"))),
        "max_camber_gen":       float(st_b.get("max_camber_abs_generated", float("nan"))),
        "max_camber_true":      float(st_b.get("max_camber_abs_true", float("nan"))),
        "x_max_camber_gen":     float(st_b.get("x_max_camber_abs_generated", float("nan"))),
        "x_max_camber_true":    float(st_b.get("x_max_camber_abs_true", float("nan"))),
    }

    # ratios
    a["floor_ratio"] = a["xy_mse"] / a["ae_floor_mse"]
    b["floor_ratio"] = b["xy_mse"] / b["ae_floor_mse"]

    return a, b


# ── Plot 1: geometry vs AE floor ───────────────────────────────────────────────
def plot_geometry_floor(a, b, path):
    """Two grouped bars: model_a and gradient, showing coord MSE vs their respective AE floors."""
    fig, ax = plt.subplots(figsize=(8, 5.5))
    x = np.array([0.0, 1.0])
    w = 0.32

    vals_a = [a["xy_mse"], a["ae_floor_mse"]]
    vals_b = [b["xy_mse"], b["ae_floor_mse"]]
    labels_x = ["coord MSE (final)", "AE floor (coord MSE)"]

    bars_a = ax.bar(x - w / 2, vals_a, w, color=CA, label=LA, zorder=3)
    bars_b = ax.bar(x + w / 2, vals_b, w, color=CB, label=LB, zorder=3)

    # annotate ratio above the model bar
    ratio_a = a["floor_ratio"]
    ratio_b = b["floor_ratio"]
    ax.annotate(f"×{ratio_a:.1f}\nabove floor",
                xy=(x[0] - w / 2, vals_a[0]), xytext=(x[0] - w / 2 - 0.05, vals_a[0] * 3.5),
                fontsize=9, color=CA, ha="center",
                arrowprops=dict(arrowstyle="->", color=CA, lw=1.2))
    ax.annotate(f"×{ratio_b:.2f}\nabove floor",
                xy=(x[0] + w / 2, vals_b[0]), xytext=(x[0] + w / 2 + 0.05, vals_b[0] * 1.5),
                fontsize=9, color=CB, ha="center",
                arrowprops=dict(arrowstyle="->", color=CB, lw=1.2))

    ax.set_yscale("log")
    ax.set_xticks(x)
    ax.set_xticklabels(labels_x, fontsize=11)
    ax.set_ylabel("xy coord MSE (log scale)")
    ax.set_title(
        "Plot 1 — Geometry accuracy vs AE reconstruction floor\n"
        f"model_a: {a['xy_mse']:.2e} / floor {a['ae_floor_mse']:.2e} (n={a['ae_floor_n']}) = ×{ratio_a:.1f}\n"
        f"gradient rollout: {b['xy_mse']:.2e} / floor {b['ae_floor_mse']:.2e} (n={b['ae_floor_n']}) = ×{ratio_b:.2f}",
        fontsize=10)
    ax.legend(fontsize=9)
    ax.set_xlim(-0.6, 1.6)
    ax.grid(axis="y", alpha=0.3, zorder=0)

    note = ("Note: AE floors differ because model_a (z_ae_mode=False) and gradient (z_ae_mode=True) use\n"
            "different AE decode paths, giving different reconstruction floors for the same AE weights.")
    ax.text(0.5, -0.18, note, transform=ax.transAxes, ha="center", fontsize=8, color="0.4",
            style="italic")
    _save(fig, path)
    print(f"[saved] Plot 1 -> {path}")


# ── Plot 2: accumulation — re-draw with correct final values ──────────────────
def plot_accumulation(existing, a, b, path):
    """Redraw accumulation plot using per-step curve from existing summary (if available)
    and updated final values from saved metrics."""
    fig, ax = plt.subplots(figsize=(7, 5))

    # gradient rollout curve from existing comparison_summary (scalar stats only, no per-case arrays)
    t3b = (existing or {}).get("gradient", {}).get("theme3", {})
    # We don't have _curve_mean/_curve_std (stripped), so draw just the final points + note
    if t3b.get("growth_slope") is not None:
        # curve was available in the session but stripped; add note
        ax.text(0.5, 0.95,
                "Note: rollout curve from checkpoint run (see existing plot 2).\n"
                "Final values updated from locally stored metrics.",
                transform=ax.transAxes, ha="center", va="top", fontsize=8, color="0.5",
                bbox=dict(boxstyle="round,pad=0.3", fc="lightyellow", ec="0.7", alpha=0.8))

    # Final MSE points (corrected)
    ax.scatter([1.0], [a["xy_mse"]], color=CA, s=120, zorder=5,
               label=f"{LA}\nfinal coord MSE = {a['xy_mse']:.2e}  (n={a['n_generated']})")
    ax.scatter([1.0], [b["xy_mse"]], color=CB, marker="D", s=100, zorder=5,
               label=f"{LB} rollout final\ncoord MSE = {b['xy_mse']:.2e}  (n={b['n_cases']})")

    # AE floors as horizontal dashed lines
    ax.axhline(a["ae_floor_mse"], color=CA, ls="--", lw=1.2, alpha=0.7,
               label=f"model_a AE floor = {a['ae_floor_mse']:.2e}")
    ax.axhline(b["ae_floor_mse"], color=CB, ls="--", lw=1.2, alpha=0.7,
               label=f"gradient AE floor = {b['ae_floor_mse']:.2e}")

    ax.set_xlabel("normalized optimization progress")
    ax.set_ylabel("decoded-shape coord MSE")
    ax.set_title("Plot 2 — Final geometry error vs AE reconstruction floor\n"
                 "(Per-step rollout curve: see existing plot 2 from checkpoint run)")
    ax.legend(fontsize=8, loc="upper left")
    ax.set_xlim(0.8, 1.2)
    ax.set_yscale("log")
    _save(fig, path)
    print(f"[saved] Plot 2 -> {path}")


# ── Plot 5: AoA metrics comparison ────────────────────────────────────────────
def plot_aoa_metrics(a, b, path):
    """Bar comparison of AoA metrics. Per-case scatter is not available locally;
    metrics sourced from model_a's own evaluation (n=140) and gradient's own eval (n=3224 pairs)."""
    metrics   = ["MAE [deg]", "RMSE [deg]", "|bias| [deg]", "correlation (↑)"]
    vals_a    = [a["aoa_mae"], a["aoa_rmse"], abs(a["aoa_bias"]), a["aoa_corr"]]
    vals_b    = [b["aoa_mae"], b["aoa_rmse"], abs(b["aoa_bias"]), b["aoa_corr"]]
    x = np.arange(len(metrics)); w = 0.32

    fig, ax = plt.subplots(figsize=(8, 5))
    bars_a = ax.bar(x - w / 2, vals_a, w, color=CA, label=LA)
    bars_b = ax.bar(x + w / 2, vals_b, w, color=CB, label=LB)

    for bars in (bars_a, bars_b):
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 0.01, f"{h:.3f}",
                    ha="center", va="bottom", fontsize=8)

    ax.axhline(1.0, color="k", lw=0.8, ls=":", alpha=0.4)
    ax.set_xticks(x); ax.set_xticklabels(metrics, fontsize=10)
    ax.set_ylabel("value"); ax.set_ylim(0, max(max(vals_a), max(vals_b)) * 1.25)
    ax.set_title(
        "Plot 5 — AoA prediction: decoupled head (both models use separate AoA head)\n"
        f"model_a: MAE={a['aoa_mae']:.3f}°, corr={a['aoa_corr']:.3f}, bias={a['aoa_bias']:+.3f}° "
        f"(n={a['n_generated']} finals)\n"
        f"gradient: MAE={b['aoa_mae']:.3f}°, corr={b['aoa_corr']:.3f}, bias={b['aoa_bias']:+.3f}° "
        f"(n={b['onestep_n']} one-step pairs)",
        fontsize=9)
    ax.legend(fontsize=9)
    ax.grid(axis="y", alpha=0.3)
    _save(fig, path)
    print(f"[saved] Plot 5 -> {path}")


# ── Build corrected comparison_summary ─────────────────────────────────────────
def build_summary(a, b, existing):
    """Start from the existing summary (keeping violin/cosine data intact in scalars),
    and override with correct numbers from the saved metrics files."""
    s = copy.deepcopy(existing) if existing else {}

    s["_source"] = {
        "note": "Numbers from locally stored metrics_summary files (model output files, not recomputed).",
        "model_a_source": str(MODEL_A_SUMMARY),
        "gradient_source": str(GRADIENT_SUMMARY),
        "gradient_rollout_source": str(GRADIENT_ROLLOUT),
    }

    # AE floors (per-model — they DIFFER due to z_ae_mode)
    s["ae_floor_model_a"] = {
        "coord_mse": a["ae_floor_mse"],
        "coord_rmse": a["ae_floor_rmse"],
        "n": a["ae_floor_n"],
        "note": "model_a decode path: z_ae_mode=False (no normalization before decode)",
    }
    s["ae_floor_gradient"] = {
        "coord_mse": b["ae_floor_mse"],
        "coord_rmse": b["ae_floor_rmse"],
        "n": b["ae_floor_n"],
        "note": "gradient decode path: z_ae_mode=True (normalized latent before decode); higher floor",
    }
    # Keep old ae_floor key but mark it deprecated
    s["ae_floor"] = {
        "coord_mse_mean": float("nan"),
        "note": "DEPRECATED — floors differ per model. See ae_floor_model_a and ae_floor_gradient.",
    }

    # model_a theme3: final error from its own eval
    if "model_a" not in s:
        s["model_a"] = {}
    if "theme3" not in s["model_a"]:
        s["model_a"]["theme3"] = {}
    s["model_a"]["theme3"]["final_error_mean"]   = a["xy_mse"]
    s["model_a"]["theme3"]["source"]             = "model_a metrics_summary (n=140, one-shot finals)"

    # model_a theme4: AoA from saved eval (separate head)
    if "theme4" not in s["model_a"]:
        s["model_a"]["theme4"] = {}
    s["model_a"]["theme4"].update({
        "available": True,
        "n": a["n_generated"],
        "aoa_mae":  a["aoa_mae"],
        "aoa_rmse": a["aoa_rmse"],
        "aoa_bias": a["aoa_bias"],
        "aoa_corr": a["aoa_corr"],
        "source":   "model_a metrics_summary (separate AoA head, n=140)",
    })

    # model_a theme5: coord_mse from saved eval
    if "theme5" not in s["model_a"]:
        s["model_a"]["theme5"] = {}
    s["model_a"]["theme5"]["coord_mse_mean"]       = a["xy_mse"]
    s["model_a"]["theme5"]["coord_mse_floor_ratio"] = a["floor_ratio"]
    s["model_a"]["theme5"]["ae_floor_mse"]          = a["ae_floor_mse"]
    s["model_a"]["theme5"]["shape_mse"]             = a["shape_mse"]
    s["model_a"]["theme5"]["source"] = "model_a metrics_summary"

    # model_a airfoil stats
    s["model_a"]["airfoil_stats"] = a["stats"]

    # gradient theme3: rollout final from rollout_eval (n=140)
    if "gradient" not in s:
        s["gradient"] = {}
    if "theme3" not in s["gradient"]:
        s["gradient"]["theme3"] = {}
    s["gradient"]["theme3"]["final_error_mean"]        = b["xy_mse"]
    s["gradient"]["theme3"]["final_error_median"]       = b["xy_mse_median"]
    s["gradient"]["theme3"]["source"]                   = "gradient rollout_eval_clip0.075 (n=140 cases)"

    # gradient theme4: AoA from saved eval (separate head, per-step pairs)
    if "theme4" not in s["gradient"]:
        s["gradient"]["theme4"] = {}
    s["gradient"]["theme4"].update({
        "available": True,
        "n": b["onestep_n"],
        "aoa_mae":  b["aoa_mae"],
        "aoa_rmse": b["aoa_rmse"],
        "aoa_bias": b["aoa_bias"],
        "aoa_corr": b["aoa_corr"],
        "source":   "gradient eval/metrics_summary (decoupled AoA head, n=3224 one-step pairs)",
    })

    # gradient theme5: rollout coord_mse
    if "theme5" not in s["gradient"]:
        s["gradient"]["theme5"] = {}
    s["gradient"]["theme5"]["coord_mse_mean"]        = b["xy_mse"]
    s["gradient"]["theme5"]["coord_mse_floor_ratio"]  = b["floor_ratio"]
    s["gradient"]["theme5"]["ae_floor_mse"]           = b["ae_floor_mse"]
    s["gradient"]["theme5"]["shape_mse"]              = b["shape_mse"]
    s["gradient"]["theme5"]["onestep_xy_mse"]         = b["onestep_xy_mse"]
    s["gradient"]["theme5"]["source"] = "gradient rollout_eval_clip0.075 (n=140) + eval/metrics_summary"

    # gradient airfoil stats
    s["gradient"]["airfoil_stats"] = b["stats"]

    return s


# ── Report ─────────────────────────────────────────────────────────────────────
def write_report(a, b, existing, path):
    L = ["# Model_Diagnose — Saved-Metrics Report", "",
         "Numbers sourced directly from each model's own locally stored `metrics_summary` files.",
         "No recomputation from checkpoints.", ""]

    L += ["## 1. Geometry accuracy (coord MSE vs AE floor)",
          "",
          f"| metric | model_a (one-shot) | gradient (stepwise rollout) |",
          f"|---|---|---|",
          f"| coord MSE (final) | {a['xy_mse']:.3e} | {b['xy_mse']:.3e} |",
          f"| coord RMSE | {a['xy_rmse']:.3e} | {b['xy_rmse']:.3e} |",
          f"| shape MSE | {a['shape_mse']:.3e} | {b['shape_mse']:.3e} |",
          f"| AE floor (coord MSE) | {a['ae_floor_mse']:.3e} (n={a['ae_floor_n']}) | {b['ae_floor_mse']:.3e} (n={b['ae_floor_n']}) |",
          f"| error / AE floor | **{a['floor_ratio']:.1f}×** | **{b['floor_ratio']:.2f}×** |",
          f"| n_generated | {a['n_generated']} finals | {b['n_cases']} rollout finals |",
          "",
          f"> **Key insight:** model_a is **{a['floor_ratio']:.0f}×** above its AE floor — well within model improvement headroom.",
          f"> gradient is **{b['floor_ratio']:.2f}×** above its AE floor — near AE-limited (stepwise accumulation + clipping).",
          "",
          "> ⚠️ The AE floors differ because `z_ae_mode=False` (model_a) vs `z_ae_mode=True` (gradient)",
          "> use different decode paths through the same AE weights.",
          ""]

    L += ["## 4. AoA prediction (decoupled head)",
          "",
          f"| metric | model_a | gradient |",
          f"|---|---|---|",
          f"| MAE [deg] | {a['aoa_mae']:.3f} | {b['aoa_mae']:.3f} |",
          f"| RMSE [deg] | {a['aoa_rmse']:.3f} | {b['aoa_rmse']:.3f} |",
          f"| bias [deg] | {a['aoa_bias']:+.3f} | {b['aoa_bias']:+.3f} |",
          f"| correlation | {a['aoa_corr']:.3f} | {b['aoa_corr']:.3f} |",
          f"| n_eval | {a['n_generated']} finals | {b['onestep_n']} one-step pairs |",
          "",
          "> model_a AoA source: `model_a/metrics_summary` — separate scalar diffusion head (alpha_final - alpha_init).",
          "> gradient AoA source: `gradient/eval/metrics_summary` — decoupled MLP head on per-step pairs.",
          ""]

    L += ["## Airfoil shape statistics", "",
          "| descriptor | model_a gen | model_a true | gradient gen | gradient true |",
          "|---|---|---|---|---|"]
    keys = [("max_thickness", "max_thickness"), ("x_max_thickness", "x_max_thickness"),
            ("max_camber", "max_camber"), ("x_max_camber", "x_max_camber")]
    for label, key in keys:
        ag = a["stats"].get(f"{key}_gen", float("nan"))
        at = a["stats"].get(f"{key}_true", float("nan"))
        bg = b["stats"].get(f"{key}_gen", float("nan"))
        bt = b["stats"].get(f"{key}_true", float("nan"))
        L.append(f"| {label} | {ag:.4f} | {at:.4f} | {bg:.4f} | {bt:.4f} |")
    L.append("")

    # Distribution metrics from existing summary if available
    t6 = (existing or {}).get("theme6", {})
    if t6:
        def gv(mod, *ks):
            d = t6.get(mod, {})
            for k in ks:
                d = (d or {}).get(k) if isinstance(d, dict) else None
            return d if isinstance(d, (int, float)) else float("nan")

        L += ["## 6. Distribution / coverage (from checkpoint run)",
              "",
              "| metric | model_a | gradient |",
              "|---|---|---|",
              f"| Sliced-W1 (↓) | {gv('model_a','sliced_w1'):.3f} | {gv('gradient','sliced_w1'):.3f} |",
              f"| Coverage (↑) | {gv('model_a','density_coverage','coverage'):.3f} | {gv('gradient','density_coverage','coverage'):.3f} |",
              f"| Density | {gv('model_a','density_coverage','density'):.3f} | {gv('gradient','density_coverage','density'):.3f} |",
              f"| MMD² p-value | {gv('model_a','mmd','p_value'):.3f} | {gv('gradient','mmd','p_value'):.3f} |",
              ""]

    L.append("*Generated by `run_from_saved.py` — sourced from locally stored model outputs.*")
    Path(path).write_text("\n".join(L))
    print(f"[saved] Report -> {path}")


# ── Main ───────────────────────────────────────────────────────────────────────
def main():
    ap = argparse.ArgumentParser(description="Rebuild Model_Diagnose plots from saved metrics files.")
    ap.add_argument("--out", default="outputs", help="output directory")
    args = ap.parse_args()
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    plots = out / "plots"; plots.mkdir(parents=True, exist_ok=True)

    print(f"[run_from_saved] Loading metrics files ...")
    ma_sum = _load(MODEL_A_SUMMARY)
    gr_sum = _load(GRADIENT_SUMMARY)
    gr_roll = _load(GRADIENT_ROLLOUT)
    existing = None
    if EXISTING_SUMMARY.exists():
        existing = json.loads(EXISTING_SUMMARY.read_text())
        print(f"[run_from_saved] Loaded existing comparison_summary for scalar data")

    a, b = extract(ma_sum, gr_sum, gr_roll)

    print(f"\n[run_from_saved] KEY NUMBERS:")
    print(f"  model_a   xy_mse = {a['xy_mse']:.3e}  |  AE floor = {a['ae_floor_mse']:.3e}  |  ratio = {a['floor_ratio']:.1f}×")
    print(f"  gradient  xy_mse = {b['xy_mse']:.3e}  |  AE floor = {b['ae_floor_mse']:.3e}  |  ratio = {b['floor_ratio']:.2f}×")
    print(f"  model_a   AoA MAE = {a['aoa_mae']:.3f}°  corr = {a['aoa_corr']:.3f}")
    print(f"  gradient  AoA MAE = {b['aoa_mae']:.3f}°  corr = {b['aoa_corr']:.3f}")
    print()

    plot_geometry_floor(a, b, plots / "1_geometry_vs_floor.png")
    plot_accumulation(existing, a, b, plots / "2_accumulation_vs_progress.png")
    plot_aoa_metrics(a, b, plots / "5_aoa_metrics.png")

    # Write corrected summary
    s = build_summary(a, b, existing)
    (out / "comparison_summary_from_saved.json").write_text(json.dumps(s, indent=2, default=str))
    print(f"[saved] Summary -> {out / 'comparison_summary_from_saved.json'}")

    write_report(a, b, existing, out / "report_from_saved.md")

    print(f"\n[run_from_saved] DONE. Plots 1, 2, 5 regenerated. Plots 3, 4, 6 unchanged (see existing PNGs).")
    print(f"  Output dir: {out.resolve()}")


if __name__ == "__main__":
    main()
