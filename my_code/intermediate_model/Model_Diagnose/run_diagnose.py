"""Unified one-shot (model_a) vs stepwise (gradient) diffusion comparison at full training.

    python -u run_diagnose.py \
      --gradient_ckpt ../gradient_diffusion_model/outputs/gradient_ddpm_cp128_x0_progress_n748/best.pt \
      --model_a_dir   ../dataefficiency/outputs/model_a_newAE_kopie_new_n748 \
      --out outputs --device cuda --k_samples 10

Writes outputs/comparison_summary.json (+ readable report.md) and outputs/plots/*.png.
Both models are evaluated on the SAME cases with the SAME metric code and the SAME frozen AE.
"""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import numpy as np

import adapters
import compare as CMP
import common as C
import plots as P


def _strip(obj):
    """Drop underscore-prefixed bulk arrays + make json-safe (for the summary file)."""
    if isinstance(obj, dict):
        return {k: _strip(v) for k, v in obj.items() if not (isinstance(k, str) and k.startswith("_"))}
    if isinstance(obj, (list, tuple)):
        return [_strip(v) for v in obj]
    if isinstance(obj, (np.floating, np.integer)):
        return float(obj)
    return obj


def _load_summary(*cands):
    for c in cands:
        if not c:
            continue
        p = Path(c)
        hits = [p] if p.is_file() else list(p.glob("**/metrics_summary.json"))
        for h in hits:
            try:
                return json.loads(h.read_text())
            except Exception:
                continue
    return {}


def _align(rec_a, rec_b):
    """Restrict both models to the common case_nums (same cases, same order)."""
    if not rec_a:
        return [], rec_b
    if not rec_b:
        return rec_a, []
    ma = {r["case_num"]: r for r in rec_a}; mb = {r["case_num"]: r for r in rec_b}
    common = sorted(set(ma) & set(mb))
    if not common:
        print("[run] WARNING: no common case_nums between model_a and gradient; using each as-is.")
        return rec_a, rec_b
    return [ma[c] for c in common], [mb[c] for c in common]


def _floor_metrics(floor_xy, true_xy):
    coord = [C.coord_mse(f, t) for f, t in zip(floor_xy, true_xy)]
    cham = [C.chamfer(f, t) for f, t in zip(floor_xy, true_xy)]
    desc = {k: [] for k in C.DESCRIPTOR_KEYS}
    for f, t in zip(floor_xy, true_xy):
        e = C.descriptor_errors(f, t)
        for k in C.DESCRIPTOR_KEYS:
            desc[k].append(e[k])
    return {"coord_mse_mean": float(np.nanmean(coord)), "chamfer_mean": float(np.nanmean(cham)),
            "descriptor_mae": {k: float(np.nanmean(desc[k])) for k in C.DESCRIPTOR_KEYS}}


def _ae_floor(records, recon_direct, ae_floor_override=None):
    """True shared AE floor via ae.forward() (bypasses z_ae_mode / cp_transform).

    ae_floor_override: if provided (float), use this as the coord_mse floor directly
    (e.g. pass 7.506e-7 from model_a's own metrics_summary). Useful when recon_direct
    is unavailable.  Otherwise computes from recon_direct(true_finals).
    """
    true_xy = [r["xy_true_final"] for r in records]
    try:
        if ae_floor_override is not None:
            out = {"coord_mse_mean": float(ae_floor_override),
                   "method": f"manual_override({ae_floor_override:.3e})"}
            # still compute descriptor floor via recon_direct for Plot 1
            try:
                rd = _floor_metrics(recon_direct(true_xy), true_xy)
                out["chamfer_mean"] = rd["chamfer_mean"]
                out["descriptor_mae"] = rd["descriptor_mae"]
            except Exception:
                out["chamfer_mean"] = float("nan")
                out["descriptor_mae"] = {k: float("nan") for k in C.DESCRIPTOR_KEYS}
        else:
            out = _floor_metrics(recon_direct(true_xy), true_xy)
            out["method"] = "ae_forward()"  # ae.forward() = true AE floor, same as model_a eval
        print(f"[run] AE floor coord_mse={out['coord_mse_mean']:.3e} (method={out['method']})")
        return out
    except Exception as e:
        print(f"[run] AE floor failed ({type(e).__name__}: {e}); ratios will be NaN.")
        return {"coord_mse_mean": float("nan"), "chamfer_mean": float("nan"),
                "descriptor_mae": {k: float("nan") for k in C.DESCRIPTOR_KEYS}}


def _themes(records, ctx, whiten_std=None):
    enc = ctx["encode_raw"]
    t2, wstd = CMP.theme2_direction(records, enc, whiten_std)
    return {
        "theme1": CMP.theme1_magnitude(records, enc),
        "theme2": t2,
        "theme3": CMP.theme3_accumulation(records),
        "theme4": CMP.theme4_aoa(records),
        "theme5": CMP.theme5_geometry(records),
    }, wstd


def _report(summary, floor, path):
    L = ["# Model_Diagnose — one-shot (model_a) vs stepwise (gradient), full training\n"]
    a = summary["model_a"]; b = summary["gradient"]; t6 = summary["theme6"]

    def row(name, va, vb, fmt="{:.3e}"):
        sa = fmt.format(va) if isinstance(va, (int, float)) and np.isfinite(va) else "—"
        sb = fmt.format(vb) if isinstance(vb, (int, float)) and np.isfinite(vb) else "—"
        return f"| {name} | {sa} | {sb} |"

    def g(d, *ks):
        for k in ks:
            d = (d or {}).get(k) if isinstance(d, dict) else None
        return d if isinstance(d, (int, float)) else float("nan")

    L += ["## Theme 5 — geometry (relative to AE floor; 1.0 = AE-limited)",
          "| metric | model_a | gradient |", "|---|---|---|"]
    fc = floor.get("coord_mse_mean", float("nan"))
    L.append(row("coord MSE / floor", g(a, "theme5", "coord_mse_mean") / fc, g(b, "theme5", "coord_mse_mean") / fc, "{:.2f}"))
    L.append(row("coord MSE (abs)", g(a, "theme5", "coord_mse_mean"), g(b, "theme5", "coord_mse_mean")))
    L.append(row("Chamfer (abs)", g(a, "theme5", "chamfer_mean"), g(b, "theme5", "chamfer_mean")))

    L += ["\n## Theme 1 — Δ-magnitude", "| metric | model_a | gradient |", "|---|---|---|",
          row("magnitude ratio (median)", g(a, "theme1", "magnitude_ratio_median"), g(b, "theme1", "magnitude_ratio_median"), "{:.3f}"),
          row("output-variance ratio", g(a, "theme1", "output_variance_ratio"), g(b, "theme1", "output_variance_ratio"), "{:.3f}")]

    L += ["\n## Theme 2 — direction (cosine)", "| metric | model_a | gradient |", "|---|---|---|",
          row("cosine raw (median)", g(a, "theme2", "cosine_raw_median"), g(b, "theme2", "cosine_raw_median"), "{:.3f}"),
          row("cosine whitened (median)", g(a, "theme2", "cosine_whitened_median"), g(b, "theme2", "cosine_whitened_median"), "{:.3f}")]

    L += ["\n## Theme 3 — accumulation", "| metric | model_a | gradient |", "|---|---|---|",
          row("final-shape error (mean)", g(a, "theme3", "final_error_mean"), g(b, "theme3", "final_error_mean")),
          row("rollout growth slope", g(a, "theme3", "growth_slope"), g(b, "theme3", "growth_slope"), "{:.3e}")]

    L += ["\n## Theme 4 — AoA", "| metric | model_a | gradient |", "|---|---|---|",
          row("AoA MAE [deg]", g(a, "theme4", "aoa_mae"), g(b, "theme4", "aoa_mae"), "{:.3f}"),
          row("AoA bias [deg]", g(a, "theme4", "aoa_bias"), g(b, "theme4", "aoa_bias"), "{:+.3f}"),
          row("AoA R²-to-y=x", g(a, "theme4", "aoa_r2_to_identity"), g(b, "theme4", "aoa_r2_to_identity"), "{:.3f}")]

    L += ["\n## Theme 6 — distribution / coverage (descriptor space)", "| metric | model_a | gradient |", "|---|---|---|",
          row("Sliced-W1 (↓)", g(t6, "model_a", "sliced_w1"), g(t6, "gradient", "sliced_w1"), "{:.3f}"),
          row("Coverage (↑)", g(t6, "model_a", "density_coverage", "coverage"), g(t6, "gradient", "density_coverage", "coverage"), "{:.3f}"),
          row("Density", g(t6, "model_a", "density_coverage", "density"), g(t6, "gradient", "density_coverage", "density"), "{:.3f}"),
          row("MMD² p-value", g(t6, "model_a", "mmd", "p_value"), g(t6, "gradient", "mmd", "p_value"), "{:.3f}")]
    L.append("\n*Plots in `plots/`. Lower-is-better for errors/distances; higher for coverage/R².*")
    Path(path).write_text("\n".join(L))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gradient_ckpt", required=True)
    ap.add_argument("--model_a_dir", required=True, help="model_a n748 output dir (with diag_predictions_a.npz)")
    ap.add_argument("--gradient_summary", default=None)
    ap.add_argument("--model_a_summary", default=None)
    ap.add_argument("--out", default="outputs")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--k_samples", type=int, default=0, help="K stochastic gradient finals per case (diversity)")
    ap.add_argument("--delta_clip", type=float, default=0.075)
    ap.add_argument("--ae_floor", type=float, default=None,
                    help="Override AE floor coord_mse (e.g. 7.506e-7 from model_a metrics_summary). "
                         "If omitted, computed via ae.forward() (recon_direct).")
    args = ap.parse_args()

    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    rec_b, ctx = adapters.gradient_records(args.gradient_ckpt, args.device, args.k_samples, args.delta_clip)
    rec_a, _ = adapters.model_a_records(args.model_a_dir)
    rec_a, rec_b = _align(rec_a, rec_b)
    print(f"[run] aligned cases: model_a={len(rec_a)}  gradient={len(rec_b)}")
    if not rec_b:
        raise SystemExit("[run] no gradient records — check the checkpoint path.")

    # DATA-CONSISTENCY check: are model_a's and gradient's per-case true-final / init airfoils the
    # SAME design? (If not, model_a's error vs the gradient-based floor is not 1:1 comparable.)
    consistency = None
    if rec_a and rec_b:
        tf = [C.coord_mse(a["xy_true_final"], b["xy_true_final"]) for a, b in zip(rec_a, rec_b)]
        ii = [C.coord_mse(a["xy_init"], b["xy_init"]) for a, b in zip(rec_a, rec_b)]
        consistency = {"true_final_coord_mse_mean": float(np.nanmean(tf)),
                       "true_final_coord_mse_max": float(np.nanmax(tf)),
                       "init_coord_mse_mean": float(np.nanmean(ii)),
                       "init_coord_mse_max": float(np.nanmax(ii)),
                       "note": "~0 => model_a & gradient use the SAME per-case airfoils (fair); "
                               "large => different targets/inits (floor + cross-model errors not 1:1)."}
        print(f"[run] consistency A-vs-B: true_final coord_mse mean={consistency['true_final_coord_mse_mean']:.2e} "
              f"max={consistency['true_final_coord_mse_max']:.2e} | init mean={consistency['init_coord_mse_mean']:.2e}")

    floor = _ae_floor(rec_b, ctx["recon_direct"], ae_floor_override=args.ae_floor)
    res_b, wstd = _themes(rec_b, ctx)                       # gradient sets the whitening std
    res_a, _ = _themes(rec_a, ctx, whiten_std=wstd) if rec_a else ({}, None)
    theme6 = CMP.theme6_distribution(rec_a, rec_b)

    # honest per-step magnitude ratio (native delta space, no re-encode artifact)
    sd = ctx.get("stepdelta")
    if sd and isinstance(res_b.get("theme1"), dict):
        mt = float(np.mean(sd["mag_true"])); mp = float(np.mean(sd["mag_pred"]))
        res_b["theme1"]["stepdelta_ratio_mean"] = (mp / mt) if mt > 0 else float("nan")

    gsum = _load_summary(args.gradient_summary, str(Path(args.gradient_ckpt).resolve().parent))
    asum = _load_summary(args.model_a_summary, args.model_a_dir)

    summary = {
        "config": {"gradient_ckpt": args.gradient_ckpt, "model_a_dir": args.model_a_dir,
                   "n_cases": len(rec_b), "k_samples": args.k_samples, "delta_clip": args.delta_clip},
        "ae_floor": floor,
        "consistency_A_vs_B": consistency,
        "model_a": res_a, "gradient": res_b, "theme6": theme6,
        "saved_summaries": {"gradient_xy_mse": (gsum.get("DDM", {}).get("generation_metrics", {}) or {}).get("xy_mse"),
                            "model_a_present": bool(asum)},
    }
    (out / "comparison_summary.json").write_text(json.dumps(_strip(summary), indent=2))
    _report(_strip(summary), floor, out / "report.md")
    plot_dir = P.make_all(res_a, res_b, theme6, floor, out, stepdelta=ctx.get("stepdelta"))
    print(f"[run] DONE -> {out/'comparison_summary.json'}  |  {out/'report.md'}  |  plots: {plot_dir}")


if __name__ == "__main__":
    main()
