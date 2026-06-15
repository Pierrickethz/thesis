"""The 6 priority comparison plots (methodology review). All save to out_dir/plots/.

Colors: model_a = orange (one-shot), gradient = blue (stepwise), true/real = gray.
Every plot tolerates a missing/empty model (e.g. model_a npz absent) and just draws what it has.
"""
from __future__ import annotations
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

CA, CB, CT = "tab:orange", "tab:blue", "0.5"   # model_a, gradient, true
LA, LB = "model_a (one-shot)", "gradient (stepwise)"


def _ax(path):
    fig, ax = plt.subplots(figsize=(7, 5))
    return fig, ax, path


def _save(fig, path):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout(); fig.savefig(path, dpi=170); plt.close(fig)


# --------------------------------------------------------------- 1. geometry errors (absolute)
def plot_geometry_vs_floor(t5_a, t5_b, floor, path):
    """Absolute geometry errors for both models + AE floor as dashed reference.
    coord MSE and Chamfer on left panel (×10⁻⁵); per-descriptor MAE on right panel."""
    def _v(t5, key):
        if t5 is None:
            return np.nan
        if key.startswith("desc:"):
            return t5.get("descriptor_mae", {}).get(key[5:], np.nan)
        return t5.get(key, np.nan)

    def _f(key):
        if key.startswith("desc:"):
            return floor.get("descriptor_mae", {}).get(key[5:], np.nan)
        return floor.get(key, np.nan)

    main_keys   = ["coord_mse_mean", "chamfer_mean"]
    main_labels = ["coord MSE", "Chamfer"]
    desc_keys   = [f"desc:{k}" for k in (floor.get("descriptor_mae") or {})]
    desc_labels = list((floor.get("descriptor_mae") or {}).keys())

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5))

    # ── left: coord MSE + Chamfer (scale ×10⁻⁵) ──
    scale = 1e5
    x1 = np.arange(len(main_keys)); w = 0.32
    va = [_v(t5_a, k) for k in main_keys]
    vb = [_v(t5_b, k) for k in main_keys]
    fl = [_f(k)       for k in main_keys]
    ax1.bar(x1 - w / 2, [v * scale if np.isfinite(v) else np.nan for v in va], w, color=CA, label=LA)
    ax1.bar(x1 + w / 2, [v * scale if np.isfinite(v) else np.nan for v in vb], w, color=CB, label=LB)
    for xi, fv in zip(x1, fl):
        if np.isfinite(fv):
            ax1.plot([xi - w, xi + w], [fv * scale, fv * scale], color="k", lw=1.5, ls="--")
    ax1.set_xticks(x1); ax1.set_xticklabels(main_labels, fontsize=10)
    ax1.set_ylabel("error  (×10⁻⁵)"); ax1.set_title("coord MSE & Chamfer")
    ax1.legend(fontsize=8); ax1.grid(axis="y", alpha=0.3)
    # value labels on bars
    for bars in (ax1.patches[:len(main_keys)], ax1.patches[len(main_keys):2*len(main_keys)]):
        for bar in bars:
            h = bar.get_height()
            if np.isfinite(h) and h > 0:
                ax1.text(bar.get_x() + bar.get_width() / 2, h + 0.3,
                         f"{h:.2f}", ha="center", va="bottom", fontsize=8)

    # ── right: per-descriptor MAE ──
    if desc_keys:
        x2 = np.arange(len(desc_keys))
        da = [_v(t5_a, k) for k in desc_keys]
        db = [_v(t5_b, k) for k in desc_keys]
        df = [_f(k)       for k in desc_keys]
        ax2.bar(x2 - w / 2, da, w, color=CA, label=LA)
        ax2.bar(x2 + w / 2, db, w, color=CB, label=LB)
        for xi, fv in zip(x2, df):
            if np.isfinite(fv):
                ax2.plot([xi - w, xi + w], [fv, fv], color="k", lw=1.5, ls="--")
        ax2.set_xticks(x2); ax2.set_xticklabels(desc_labels, rotation=30, ha="right", fontsize=8)
        ax2.set_ylabel("descriptor MAE (absolute)"); ax2.set_title("Per-descriptor errors")
        ax2.legend(fontsize=8); ax2.grid(axis="y", alpha=0.3)
    else:
        ax2.axis("off")

    fig.suptitle("Plot 1 — Geometry errors  (dashed = shared AE floor)", fontsize=11)
    _save(fig, path)


# --------------------------------------------------------------- 2. error vs progress
def plot_accumulation(t3_a, t3_b, path):
    fig, ax, _ = _ax(path)
    if t3_b and t3_b.get("_curve_mean") is not None:
        g = np.asarray(t3_b["_grid"]); m = np.asarray(t3_b["_curve_mean"]); s = np.asarray(t3_b["_curve_std"])
        ax.plot(g, m, color=CB, lw=2, label=f"{LB} rollout (mean ±1σ)")
        ax.fill_between(g, m - s, m + s, color=CB, alpha=0.2)
    if t3_b:
        ax.scatter([1.0], [t3_b["final_error_mean"]], color=CB, marker="D", s=70, zorder=5,
                   label=f"{LB} rollout final = {t3_b['final_error_mean']:.2e}")
    if t3_a:
        # model_a is one-shot: its error is independent of trajectory progress.
        # Draw as a horizontal constant line spanning the full progress axis.
        err_a = t3_a["final_error_mean"]
        ax.axhline(err_a, color=CA, lw=2, ls="--",
                   label=f"{LA} one-shot = {err_a:.2e}  (constant — progress-independent)")
    ax.set_xlabel("normalized optimization progress"); ax.set_ylabel("decoded-shape coord MSE")
    ax.set_title("Plot 2 — Accumulation error vs progress")
    ax.legend(fontsize=8)
    _save(fig, path)


# --------------------------------------------------------------- 3. magnitude scatter
def plot_magnitude_scatter(t1_a, t1_b, path):
    fig, ax, _ = _ax(path)
    lim = 0.0
    for t1, c, lab in ((t1_a, CA, LA), (t1_b, CB, LB)):
        if not t1:
            continue
        mt = np.asarray(t1["_mag_true"]); mp = np.asarray(t1["_mag_pred"])
        ax.scatter(mt, mp, s=14, alpha=0.55, color=c,
                   label=f"{lab}  (r̃={t1['magnitude_ratio_median']:.2f})")
        lim = max(lim, np.nanpercentile(np.concatenate([mt, mp]), 99))
    if lim > 0:
        ax.plot([0, lim], [0, lim], "k--", lw=1, label="y=x (perfect)")
        ax.set_xlim(0, lim); ax.set_ylim(0, lim)
    ax.set_xlabel("‖Δz_true‖ (latent)"); ax.set_ylabel("‖Δz_pred‖ (latent)")
    ax.set_title("Theme 1 — displacement magnitude (below y=x = under-shoot / mode averaging)")
    ax.legend(fontsize=8)
    _save(fig, path)


# --------------------------------------------------------------- 4. descriptor-space coverage
def plot_coverage(theme6, path):
    """Per-descriptor distribution grid: real vs model_a vs gradient as side-by-side violins,
    one panel per shape descriptor. A model's violin being NARROWER or SHIFTED vs the gray 'real'
    violin = distribution mismatch / mode collapse. Title shows the 1-D Wasserstein (↓ better)."""
    keys = theme6.get("_descriptor_keys", [])
    real = np.asarray(theme6.get("_real_descriptors", []), dtype=float)
    if real.size == 0 or not keys:
        return
    a = theme6.get("model_a", {}); b = theme6.get("gradient", {})
    fa = np.asarray(a["_fake_descriptors"], float) if a.get("available") and a.get("_fake_descriptors") else None
    fb = np.asarray(b["_fake_descriptors"], float) if b.get("available") and b.get("_fake_descriptors") else None
    w1a = a.get("per_descriptor_w1", {}); w1b = b.get("per_descriptor_w1", {})
    cov_a = a.get("density_coverage", {}).get("coverage", float("nan"))
    cov_b = b.get("density_coverage", {}).get("coverage", float("nan"))

    n = len(keys); ncol = 4; nrow = int(np.ceil(n / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(3.3 * ncol, 3.0 * nrow))
    axes = np.atleast_1d(axes).ravel()
    for i, k in enumerate(keys):
        ax = axes[i]
        series, colors, ticks = [], [], []
        for arr, c, lab in ((real, CT, "real"), (fa, CA, "A"), (fb, CB, "B")):
            if arr is None:
                continue
            v = arr[:, i]; v = v[np.isfinite(v)]
            if v.size:
                series.append(v); colors.append(c); ticks.append(lab)
        if not series:
            ax.axis("off"); continue
        parts = ax.violinplot(series, positions=range(len(series)), showmeans=True, showextrema=False)
        for pc, c in zip(parts["bodies"], colors):
            pc.set_facecolor(c); pc.set_alpha(0.55); pc.set_edgecolor("0.3")
        ax.set_xticks(range(len(ticks))); ax.set_xticklabels(ticks, fontsize=8)
        sub = f"W1 A={w1a.get(k, float('nan')):.3f}  B={w1b.get(k, float('nan')):.3f}"
        ax.set_title(f"{k}\n{sub}", fontsize=8)
        ax.tick_params(axis="y", labelsize=7)
    for j in range(n, len(axes)):
        axes[j].axis("off")
    fig.suptitle(f"Theme 6 — per-descriptor distribution: real vs model_a (A, cov={cov_a:.2f}) vs "
                 f"gradient (B, cov={cov_b:.2f})\nnarrower/shifted violin vs 'real' = mismatch/collapse · "
                 f"W1 = 1-D Wasserstein (↓ better)", fontsize=10)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=170); plt.close(fig)


# --------------------------------------------------------------- 5. AoA scatter + Bland-Altman
def plot_aoa(t4_a, t4_b, path):
    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(11, 4.6))
    lo, hi = 1e9, -1e9
    for t4, c, lab in ((t4_a, CA, LA), (t4_b, CB, LB)):
        if not t4 or not t4.get("available"):
            continue
        ap = np.asarray(t4["_aoa_pred"]); at = np.asarray(t4["_aoa_true"])
        ax.scatter(at, ap, s=16, alpha=0.6, color=c,
                   label=f"{lab} (MAE={t4['aoa_mae']:.2f}, bias={t4['aoa_bias']:+.2f}, R²={t4['aoa_r2_to_identity']:.2f})")
        ax2.scatter(at, ap - at, s=16, alpha=0.6, color=c)
        lo = min(lo, at.min(), ap.min()); hi = max(hi, at.max(), ap.max())
    if hi > lo:
        ax.plot([lo, hi], [lo, hi], "k--", lw=1, label="y=x")
    ax.set_xlabel("true final AoA [deg]"); ax.set_ylabel("predicted AoA [deg]")
    ax.set_title("Theme 4 — AoA: decoupled head, BOTH models\n(model_a one-shot feats vs gradient per-step feats)")
    ax.legend(fontsize=7)
    ax2.axhline(0, color="k", lw=1); ax2.set_xlabel("true AoA [deg]")
    ax2.set_ylabel("residual (pred − true)"); ax2.set_title("Bland–Altman")
    _save(fig, path)


# --------------------------------------------------------------- 6. cosine histograms
def plot_cosine_hist(t2_a, t2_b, path):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6))
    for ax, field, title in ((axes[0], "_cos_raw", "raw latent"), (axes[1], "_cos_whitened", "whitened latent")):
        for t2, c, lab in ((t2_a, CA, LA), (t2_b, CB, LB)):
            if not t2:
                continue
            v = np.asarray(t2[field]); v = v[np.isfinite(v)]
            if v.size:
                ax.hist(v, bins=24, range=(-1, 1), alpha=0.5, color=c,
                        label=f"{lab} (med={np.median(v):.2f})")
        ax.axvline(0, color="k", lw=1, ls=":", label="chance")
        ax.set_xlabel("cosine(Δz_pred, Δz_true)"); ax.set_title(f"Theme 2 — direction ({title})")
        ax.legend(fontsize=7)
    _save(fig, path)


# --------------------------------------------------------------- 3. per-step Δ vs progress
def plot_stepdelta(stepdelta, path, n_bins=10):
    """Bars = TRUE mean per-step Δz magnitude over the 140 test cases, binned by trajectory
    progress. Blue line = the gradient model's predicted mean per-step Δz (teacher-forced,
    native delta space -> no re-encode artifact). model_a is omitted: it is one-shot and has
    no per-step Δ to predict. The honest view of whether the stepwise model under-shoots."""
    if not stepdelta:
        return
    prog = np.asarray(stepdelta["progress"]); mt = np.asarray(stepdelta["mag_true"]); mp = np.asarray(stepdelta["mag_pred"])
    ok = np.isfinite(prog) & np.isfinite(mt) & np.isfinite(mp)
    prog, mt, mp = prog[ok], mt[ok], mp[ok]
    edges = np.linspace(0.0, 1.0, n_bins + 1); centers = 0.5 * (edges[:-1] + edges[1:])
    bt = np.full(n_bins, np.nan); bp = np.full(n_bins, np.nan); cnt = np.zeros(n_bins, int)
    for b in range(n_bins):
        hi = prog <= edges[b + 1] if b == n_bins - 1 else prog < edges[b + 1]
        m = (prog >= edges[b]) & hi
        if m.sum():
            bt[b] = float(np.mean(mt[m])); bp[b] = float(np.mean(mp[m])); cnt[b] = int(m.sum())
    ratio = float(np.nansum(bp * cnt) / max(np.nansum(bt * cnt), 1e-12))
    fig, ax = plt.subplots(figsize=(8.5, 5))
    ax.bar(centers * 100, bt, width=9.0, color="0.72", label="TRUE mean step Δ (140 test cases)")
    ax.plot(centers * 100, bp, color=CB, marker="o", lw=2.2, label="gradient predicted mean step Δ")
    ax.set_xlabel("trajectory progress [%]"); ax.set_ylabel("mean ‖Δz‖ per step (native latent)")
    ax.set_title(f"Theme 1 — per-step Δ magnitude vs progress  ·  gradient predicts ~{ratio:.0%} of true\n"
                 f"(model_a omitted: one-shot, no per-step Δ)")
    ax.legend()
    _save(fig, path)


def make_all(res_a, res_b, theme6, floor, out_dir, stepdelta=None):
    p = Path(out_dir) / "plots"
    g = lambda d, k: (d or {}).get(k)
    plot_geometry_vs_floor(g(res_a, "theme5"), g(res_b, "theme5"), floor, p / "1_geometry_vs_floor.png")
    plot_accumulation(g(res_a, "theme3"), g(res_b, "theme3"), p / "2_accumulation_vs_progress.png")
    plot_stepdelta(stepdelta, p / "3_stepdelta_vs_progress.png")     # replaces the misleading scatter
    plot_coverage(theme6, p / "4_descriptor_coverage.png")
    plot_aoa(g(res_a, "theme4"), g(res_b, "theme4"), p / "5_aoa_scatter.png")
    plot_cosine_hist(g(res_a, "theme2"), g(res_b, "theme2"), p / "6_cosine_histograms.png")
    return str(p)
