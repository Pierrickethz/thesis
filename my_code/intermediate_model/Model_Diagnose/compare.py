"""The 6-theme comparison suite, computed identically for both models from their per-case
records (adapters.py) + the SHARED AE encoder (so latent themes live in one space).

Returns, per theme, a dict of scalar summaries + per-case arrays that plots.py renders.
AE-floor ratios and AoA headline numbers are applied in run_diagnose.py from the saved
metrics_summary.json files (already computed + aligned) -- kept out of here on purpose.
"""
from __future__ import annotations
import numpy as np

import common as C
import dist_metrics as DM


def _encode_all(records, encode_raw):
    """Re-encode xy_init / xy_pred_final / xy_true_final for every case -> raw AE latents
    (N, C, P), flattened to (N, D). One shared encoder => fair cross-model latent space."""
    init = encode_raw([r["xy_init"] for r in records])
    pred = encode_raw([r["xy_pred_final"] for r in records])
    true = encode_raw([r["xy_true_final"] for r in records])
    f = lambda a: np.asarray(a, np.float64).reshape(len(records), -1)
    return f(init), f(pred), f(true)


# ----------------------------------------------------------------------------- Theme 1
def theme1_magnitude(records, encode_raw):
    zi, zp, zt = _encode_all(records, encode_raw)
    dp = zp - zi                       # predicted total displacement
    dt = zt - zi                       # true total displacement
    mp = np.linalg.norm(dp, axis=1); mt = np.linalg.norm(dt, axis=1)
    ok = mt > 1e-9                     # exclude already-optimal cases (||Δtrue||~0)
    ratio = mp[ok] / mt[ok]
    signed = mp[ok] - mt[ok]
    var_ratio = float(np.mean(np.var(dp, axis=0)) / (np.mean(np.var(dt, axis=0)) + 1e-12))
    return {
        "magnitude_ratio_median": float(np.median(ratio)) if ratio.size else float("nan"),
        "magnitude_ratio_iqr": float(np.percentile(ratio, 75) - np.percentile(ratio, 25)) if ratio.size else float("nan"),
        "magnitude_ratio_mean": float(np.mean(ratio)) if ratio.size else float("nan"),
        "signed_magnitude_bias": float(np.mean(signed)) if signed.size else float("nan"),
        "signed_magnitude_mae": float(np.mean(np.abs(signed))) if signed.size else float("nan"),
        "output_variance_ratio": var_ratio,  # <<1 with ratio<1 = regression-to-the-mean fingerprint
        "_mag_pred": mp.tolist(), "_mag_true": mt.tolist(),
    }


# ----------------------------------------------------------------------------- Theme 2
def theme2_direction(records, encode_raw, whiten_std=None):
    zi, zp, zt = _encode_all(records, encode_raw)
    dp = zp - zi; dt = zt - zi
    if whiten_std is None:
        whiten_std = np.std(dt, axis=0)
    s = np.where(np.asarray(whiten_std) < 1e-8, 1.0, whiten_std)

    def _cos(a, b):
        na = np.linalg.norm(a, axis=1); nb = np.linalg.norm(b, axis=1)
        ok = (na > 1e-9) & (nb > 1e-9)
        out = np.full(len(a), np.nan)
        out[ok] = np.sum(a[ok] * b[ok], axis=1) / (na[ok] * nb[ok])
        return out

    cos_raw = _cos(dp, dt)
    cos_wht = _cos(dp / s, dt / s)
    g = lambda v: v[np.isfinite(v)]
    return {
        "cosine_raw_mean": float(np.mean(g(cos_raw))) if g(cos_raw).size else float("nan"),
        "cosine_raw_median": float(np.median(g(cos_raw))) if g(cos_raw).size else float("nan"),
        "cosine_whitened_mean": float(np.mean(g(cos_wht))) if g(cos_wht).size else float("nan"),
        "cosine_whitened_median": float(np.median(g(cos_wht))) if g(cos_wht).size else float("nan"),
        "_cos_raw": cos_raw.tolist(), "_cos_whitened": cos_wht.tolist(),
    }, np.asarray(whiten_std)


# ----------------------------------------------------------------------------- Theme 3
def theme3_accumulation(records, n_grid=11):
    """Decoded-shape error vs normalized progress. gradient: free-running rollout curve
    (mean ± std on a common 0..1 grid). model_a: single final point. Plus do-nothing baseline."""
    grid = np.linspace(0.0, 1.0, n_grid)
    curves = []
    finals = []
    do_nothing = []
    for r in records:
        finals.append(C.coord_mse(r["xy_pred_final"], r["xy_true_final"]))
        do_nothing.append(C.coord_mse(r["xy_init"], r["xy_true_final"]))
        if r["step_xy"] is not None and r["progress"] is not None:
            p = np.asarray(r["progress"], float)
            e = np.array([C.coord_mse(sx, tx) for sx, tx in zip(r["step_xy"], r["step_true_xy"])])
            ok = np.isfinite(p) & np.isfinite(e)
            if ok.sum() >= 2:
                order = np.argsort(p[ok])
                curves.append(np.interp(grid, p[ok][order], e[ok][order]))
    finals = np.asarray(finals, float); do_nothing = np.asarray(do_nothing, float)
    out = {
        "final_error_mean": float(np.nanmean(finals)),
        "final_error_median": float(np.nanmedian(finals)),
        "do_nothing_error_mean": float(np.nanmean(do_nothing)),
        "_finals": finals.tolist(), "_grid": grid.tolist(),
    }
    if curves:
        curves = np.vstack(curves)
        mean_c = np.nanmean(curves, axis=0); std_c = np.nanstd(curves, axis=0)
        # error-growth slope (linear fit of mean curve over progress)
        slope = float(np.polyfit(grid, mean_c, 1)[0])
        out.update({"_curve_mean": mean_c.tolist(), "_curve_std": std_c.tolist(),
                    "growth_slope": slope, "n_curves": int(len(curves))})
    else:
        out.update({"_curve_mean": None, "_curve_std": None, "growth_slope": None, "n_curves": 0})
    return out


# ----------------------------------------------------------------------------- Theme 4
def theme4_aoa(records):
    ap = np.array([r["aoa_pred"] for r in records], float)
    at = np.array([r["aoa_true"] for r in records], float)
    ok = np.isfinite(ap) & np.isfinite(at)
    ap, at = ap[ok], at[ok]
    if ap.size < 2:
        return {"available": False, "n": int(ap.size), "_aoa_pred": ap.tolist(), "_aoa_true": at.tolist()}
    err = ap - at
    ss_res = float(np.sum(err ** 2)); ss_tot = float(np.sum((at - at.mean()) ** 2) + 1e-12)
    return {
        "available": True, "n": int(ap.size),
        "aoa_mae": float(np.mean(np.abs(err))), "aoa_rmse": float(np.sqrt(np.mean(err ** 2))),
        "aoa_bias": float(np.mean(err)),
        "aoa_corr": float(np.corrcoef(ap, at)[0, 1]) if ap.std() > 1e-9 else float("nan"),
        "aoa_r2_to_identity": float(1.0 - ss_res / ss_tot),
        "_aoa_pred": ap.tolist(), "_aoa_true": at.tolist(),
    }


# ----------------------------------------------------------------------------- Theme 5
def theme5_geometry(records):
    """Raw (not yet floor-normalized) decoded-shape accuracy. run_diagnose divides by the
    AE floor read from the summaries."""
    coord = np.array([C.coord_mse(r["xy_pred_final"], r["xy_true_final"]) for r in records])
    cham = np.array([C.chamfer(r["xy_pred_final"], r["xy_true_final"]) for r in records])
    haus = np.array([C.hausdorff(r["xy_pred_final"], r["xy_true_final"]) for r in records])
    desc = {k: [] for k in C.DESCRIPTOR_KEYS}
    for r in records:
        e = C.descriptor_errors(r["xy_pred_final"], r["xy_true_final"])
        for k in C.DESCRIPTOR_KEYS:
            desc[k].append(e[k])
    f = lambda a: float(np.nanmean(a))
    p95 = lambda a: float(np.nanpercentile(a, 95))
    return {
        "coord_mse_mean": f(coord), "coord_mse_p95": p95(coord),
        "chamfer_mean": f(cham), "chamfer_p95": p95(cham),
        "hausdorff_mean": f(haus),
        "descriptor_mae": {k: f(desc[k]) for k in C.DESCRIPTOR_KEYS},
        "_coord": coord.tolist(), "_chamfer": cham.tolist(),
    }


# ----------------------------------------------------------------------------- Theme 6
def theme6_distribution(records_a, records_b, k=5):
    """Descriptor-space distribution match + coverage/diversity. 'real' = true final designs
    (from whichever model set is available; identical true set by construction)."""
    true_src = records_b or records_a
    real = C.descriptor_matrix([r["xy_true_final"] for r in true_src])
    out = {}
    for name, recs in (("model_a", records_a), ("gradient", records_b)):
        if not recs:
            out[name] = {"available": False}
            continue
        fake = C.descriptor_matrix([r["xy_pred_final"] for r in recs])
        rstd, fstd = DM.standardize(real, fake)
        per_desc_w1 = {C.DESCRIPTOR_KEYS[i]: DM.wasserstein1_1d(real[:, i], fake[:, i])
                       for i in range(len(C.DESCRIPTOR_KEYS))}
        # per-condition diversity needs K samples per case (gradient only)
        div = {"available": False}
        if any(r.get("xy_samples") for r in recs):
            samples = [C.descriptor_matrix(r["xy_samples"]) for r in recs if r.get("xy_samples")]
            samples = [DM.standardize(real, s)[1] for s in samples]
            div = DM.per_condition_diversity(samples)
        out[name] = {
            "available": True,
            "sliced_w1": DM.sliced_wasserstein1(rstd, fstd),
            "energy_distance": DM.energy_distance(rstd, fstd),
            "mmd": DM.mmd2(rstd, fstd),
            "density_coverage": DM.density_coverage(rstd, fstd, k=k),
            "precision_recall": DM.precision_recall(rstd, fstd, k=k),
            "per_descriptor_w1": per_desc_w1,
            "per_condition_diversity": div,
            "_fake_descriptors": fake.tolist(),
        }
    # per-descriptor stats table (the numbers behind the violin plot -> for the comparison table)
    def _cs(M, i):
        v = np.asarray(M)[:, i]; v = v[np.isfinite(v)]
        if not v.size:
            return {}
        return {"mean": float(np.mean(v)), "std": float(np.std(v)), "median": float(np.median(v)),
                "p10": float(np.percentile(v, 10)), "p90": float(np.percentile(v, 90)), "n": int(v.size)}
    pds = {}
    for i, kk in enumerate(C.DESCRIPTOR_KEYS):
        row = {"real": _cs(real, i)}
        for name in ("model_a", "gradient"):
            fd = out.get(name, {}).get("_fake_descriptors")
            if fd is not None:
                row[name] = _cs(fd, i)
        pds[kk] = row
    out["per_descriptor_stats"] = pds

    out["_real_descriptors"] = real.tolist()
    out["_descriptor_keys"] = list(C.DESCRIPTOR_KEYS)
    return out
