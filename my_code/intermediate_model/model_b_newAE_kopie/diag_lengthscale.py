"""
Schritt 1: Lengthscale / Delta-Magnitude Diagnostics

Erzeugt zwei Plots:
  1. Per-Case Delta-L2 Range  — wie viel variiert die Schrittgrösse ZWISCHEN Trajektorien?
  2. Mean ± Std Delta-L2 vs normalisierter Trajectorie-Position (wie Gabe Fig 4.6)
     + Vergleich globale Normalisierung vs. per-case Normalisierung

Run: python3 diag_lengthscale.py
Output: outputs/diag_lengthscale/
"""
import sys, json, os
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

LOCAL = Path(__file__).resolve().parent
sys.path.insert(0, str(LOCAL))
import pipeline as pipe
import model as m

OUT = LOCAL / "outputs" / "diag_lengthscale"
OUT.mkdir(parents=True, exist_ok=True)

# ── 1. Daten laden und enkodieren ─────────────────────────────────────────────
print("Lade Daten ...")
prepared = pipe.prepare_data_b(step=5)
device   = "cpu"
bae      = m.build_ae(device)

for split_name, traj in [("train", prepared["train_trajectory"]),
                          ("test",  prepared["test_trajectory"])]:
    print(f"\n[{split_name}] enkodiere {traj['num_pairs']} Pairs ...")

    z_curr = m.encode_airfoils(bae, traj["pair_curr_airfoils_np"], device=device)
    z_next = m.encode_airfoils(bae, traj["pair_next_airfoils_np"], device=device)
    delta_raw = (z_next - z_curr).reshape(len(z_curr), -1)          # (N, 96)
    delta_l2  = np.linalg.norm(delta_raw, axis=1)                   # (N,)
    case_nums = np.asarray(traj["pair_case_nums_np"], dtype=np.int64)
    slice_curr = np.asarray(traj["pair_slice_curr_np"], dtype=np.int64)
    slice_next = np.asarray(traj["pair_slice_next_np"], dtype=np.int64)

    # ── Normalisierte Trajektorie-Position pro Pair ──────────────────────────
    # max_slice_per_case = maximaler slice_next pro Case, NUR aus den Pairs.
    # Rollout_slices_list NICHT verwenden — der Rollout geht über die letzten Pairs
    # hinaus und würde max_slice künstlich aufblasen → zu kleine progress-Werte.
    max_slice_per_case: dict = {}
    for i in range(len(case_nums)):
        c = int(case_nums[i])
        s = int(slice_next[i])
        if c not in max_slice_per_case or s > max_slice_per_case[c]:
            max_slice_per_case[c] = s

    progress = np.array([
        slice_curr[i] / max(max_slice_per_case.get(int(case_nums[i]), 1), 1)
        for i in range(len(case_nums))
    ], dtype=np.float32)

    print(f"  progress range: {progress.min():.3f} – {progress.max():.3f}"
          f"  (pairs >0.75: {(progress>0.75).sum()}, >0.5: {(progress>0.5).sum()})")

    # ── 2. Per-Case Statistiken ───────────────────────────────────────────────
    unique_cases = np.unique(case_nums)
    case_mean_l2  = []
    case_std_l2   = []
    case_max_l2   = []
    case_min_l2   = []
    case_scale    = {}   # case_num -> mean_l2 (= lengthscale); minimum 1e-4

    for c in unique_cases:
        mask = case_nums == c
        vals = delta_l2[mask]
        mu   = float(np.mean(vals))
        case_mean_l2.append(mu)
        case_std_l2.append(float(np.std(vals)))
        case_max_l2.append(float(np.max(vals)))
        case_min_l2.append(float(np.min(vals)))
        case_scale[int(c)] = max(mu, 1e-4)  # Minimum 1e-4 damit ratio nicht explodiert

    case_mean_l2 = np.array(case_mean_l2)
    case_std_l2  = np.array(case_std_l2)
    case_max_l2  = np.array(case_max_l2)
    case_min_l2  = np.array(case_min_l2)

    # ── Plot 1: Per-Case Delta-L2 Range ──────────────────────────────────────
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    fig.suptitle(f"Per-Case Delta-L2 Range  [{split_name}]  n={len(unique_cases)} cases", fontsize=12)

    ax = axes[0]
    ax.hist(case_mean_l2, bins=30, color="steelblue", edgecolor="white", alpha=0.85)
    ax.axvline(np.mean(case_mean_l2), color="red", lw=1.5, label=f"mean={np.mean(case_mean_l2):.4f}")
    ax.set_xlabel("Per-Case Mean  ||δ||₂")
    ax.set_ylabel("Anzahl Cases")
    ax.set_title("Verteilung der mittleren Schrittgrösse pro Case")
    ax.legend()

    ax = axes[1]
    sorted_idx = np.argsort(case_mean_l2)
    x = np.arange(len(unique_cases))
    ax.fill_between(x, case_min_l2[sorted_idx], case_max_l2[sorted_idx],
                    alpha=0.3, color="steelblue", label="min–max range")
    ax.plot(x, case_mean_l2[sorted_idx], color="steelblue", lw=1.2, label="mean per case")
    ax.plot(x, case_mean_l2[sorted_idx] + case_std_l2[sorted_idx],
            color="steelblue", lw=0.7, ls="--", alpha=0.7, label="mean ± std")
    ax.plot(x, np.maximum(0, case_mean_l2[sorted_idx] - case_std_l2[sorted_idx]),
            color="steelblue", lw=0.7, ls="--", alpha=0.7)
    ax.set_xlabel("Cases (nach mean ||δ|| sortiert)")
    ax.set_ylabel("||δ||₂")
    ax.set_title("Range pro Case (sortiert)")
    ax.legend(fontsize=8)

    plt.tight_layout()
    plt.savefig(OUT / f"plot1_percase_range_{split_name}.png", dpi=150)
    plt.close()
    print(f"  → {OUT}/plot1_percase_range_{split_name}.png")
    print(f"     case mean_l2: min={case_mean_l2.min():.4f}  mean={case_mean_l2.mean():.4f}  max={case_mean_l2.max():.4f}")
    print(f"     ratio max/min case scale: {case_mean_l2.max()/max(case_mean_l2.min(),1e-9):.1f}×")

    # ── Plot 1b: Gefiltert (p5-p95, ohne Ausreisser) ─────────────────────────
    p5,  p95 = np.percentile(case_mean_l2, 5),  np.percentile(case_mean_l2, 95)
    keep_filt = (case_mean_l2 >= p5) & (case_mean_l2 <= p95)
    cm_filt   = case_mean_l2[keep_filt]
    cs_filt   = case_std_l2[keep_filt]
    ratio_filt = cm_filt.max() / max(cm_filt.min(), 1e-9)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    fig.suptitle(f"Per-Case Delta-L2 Range — GEFILTERT p5–p95  [{split_name}]"
                 f"  (n={keep_filt.sum()}/{len(unique_cases)} cases)", fontsize=11)
    ax = axes[0]
    ax.hist(cm_filt, bins=25, color="steelblue", edgecolor="white", alpha=0.85)
    ax.axvline(np.mean(cm_filt), color="red", lw=1.5, label=f"mean={np.mean(cm_filt):.4f}")
    ax.set_xlabel("Per-Case Mean  ||δ||₂  (ohne Ausreisser)")
    ax.set_ylabel("Anzahl Cases")
    ax.set_title(f"Verteilung (p5–p95)  ratio={ratio_filt:.1f}×")
    ax.legend()
    ax = axes[1]
    x_f = np.arange(len(cm_filt))
    si  = np.argsort(cm_filt)
    ax.fill_between(x_f, case_min_l2[keep_filt][si], case_max_l2[keep_filt][si],
                    alpha=0.3, color="steelblue", label="min–max range")
    ax.plot(x_f, cm_filt[si], color="steelblue", lw=1.2, label="mean per case")
    ax.set_xlabel("Cases (sortiert)"); ax.set_ylabel("||δ||₂")
    ax.set_title(f"Range pro Case  (p5–p95)  ratio={ratio_filt:.1f}×"); ax.legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(OUT / f"plot1b_percase_range_filtered_{split_name}.png", dpi=150)
    plt.close()
    print(f"  → {OUT}/plot1b_percase_range_filtered_{split_name}.png  (ratio={ratio_filt:.1f}×)")

    # ── Plot 2: Lengthscale über Trajektorie (Gabe-Style Fig 4.6) ─────────────
    N_BINS = 50
    bins = np.linspace(0, 1, N_BINS + 1)
    bin_centers = 0.5 * (bins[:-1] + bins[1:])
    bin_mean = np.full(N_BINS, np.nan)
    bin_std  = np.full(N_BINS, np.nan)
    bin_count = np.zeros(N_BINS, dtype=int)

    for k in range(N_BINS):
        mask = (progress >= bins[k]) & (progress < bins[k + 1])
        vals = delta_l2[mask]
        if len(vals) > 2:
            bin_mean[k]  = np.mean(vals)
            bin_std[k]   = np.std(vals)
            bin_count[k] = len(vals)

    # Per-case normalisierte Deltas
    case_norm_l2 = np.array([delta_l2[i] / max(case_scale[int(case_nums[i])], 1e-9)
                              for i in range(len(case_nums))], dtype=np.float32)
    bin_norm_mean = np.full(N_BINS, np.nan)
    bin_norm_std  = np.full(N_BINS, np.nan)
    for k in range(N_BINS):
        mask = (progress >= bins[k]) & (progress < bins[k + 1])
        vals = case_norm_l2[mask]
        if len(vals) > 2:
            bin_norm_mean[k] = np.mean(vals)
            bin_norm_std[k]  = np.std(vals)

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle(f"Delta-L2 Magnitude vs Trajektorie-Position  [{split_name}]", fontsize=12)

    # Links: global (wie Gabe Fig 4.6)
    ax = axes[0]
    valid = ~np.isnan(bin_mean)
    ax.fill_between(bin_centers[valid],
                    np.maximum(0, bin_mean[valid] - bin_std[valid]),
                    bin_mean[valid] + bin_std[valid],
                    alpha=0.3, color="steelblue", label="σ")
    ax.plot(bin_centers[valid], bin_mean[valid], color="black", lw=1.5, label="μ")
    ax.axvline(0.25, color="red", lw=1, ls="--", alpha=0.7, label="25%")
    ax.set_xlabel("Normalisierte Trajektorie-Position")
    ax.set_ylabel("||δ||₂  (latent raw)")
    ax.set_title("Global (alle Cases zusammen)")
    ax.legend()

    # Rechts: per-case normalisiert
    ax = axes[1]
    valid = ~np.isnan(bin_norm_mean)
    ax.fill_between(bin_centers[valid],
                    np.maximum(0, bin_norm_mean[valid] - bin_norm_std[valid]),
                    bin_norm_mean[valid] + bin_norm_std[valid],
                    alpha=0.3, color="darkorange", label="σ")
    ax.plot(bin_centers[valid], bin_norm_mean[valid], color="black", lw=1.5, label="μ")
    ax.axhline(1.0, color="gray", lw=0.8, ls="--", alpha=0.5, label="mean=1 (perfect norm)")
    ax.axvline(0.25, color="red", lw=1, ls="--", alpha=0.7, label="25%")
    ax.set_xlabel("Normalisierte Trajektorie-Position")
    ax.set_ylabel("||δ||₂ / case_mean_scale")
    ax.set_title("Per-Case normalisiert (÷ case-mean scale)")
    ax.legend()

    plt.tight_layout()
    plt.savefig(OUT / f"plot2_lengthscale_trajectory_{split_name}.png", dpi=150)
    plt.close()
    print(f"  → {OUT}/plot2_lengthscale_trajectory_{split_name}.png")

    # ── JSON Summary ──────────────────────────────────────────────────────────
    summary = {
        "split": split_name,
        "n_pairs": int(len(delta_l2)),
        "n_cases": int(len(unique_cases)),
        "global_delta_l2": {
            "mean": float(np.mean(delta_l2)),
            "std":  float(np.std(delta_l2)),
            "p10":  float(np.percentile(delta_l2, 10)),
            "p25":  float(np.percentile(delta_l2, 25)),
            "p75":  float(np.percentile(delta_l2, 75)),
            "p90":  float(np.percentile(delta_l2, 90)),
            "max":  float(np.max(delta_l2)),
        },
        "per_case_mean_scale": {
            "min":   float(case_mean_l2.min()),
            "mean":  float(case_mean_l2.mean()),
            "std":   float(case_mean_l2.std()),
            "max":   float(case_mean_l2.max()),
            "ratio_max_min":    float(case_mean_l2.max() / max(case_mean_l2.min(), 1e-9)),
            "ratio_p95_p5":    float(np.percentile(case_mean_l2, 95) / max(np.percentile(case_mean_l2, 5), 1e-9)),
            "ratio_p90_p10":   float(np.percentile(case_mean_l2, 90) / max(np.percentile(case_mean_l2, 10), 1e-9)),
            "n_near_zero_cases": int(np.sum(case_mean_l2 < 0.01)),
        },
        "early_25pct_mean_l2":    float(np.mean(delta_l2[progress < 0.25])),
        "late_75pct_plus_mean_l2": float(np.mean(delta_l2[progress > 0.75])),
        "ratio_early_to_late":    float(np.mean(delta_l2[progress < 0.25]) /
                                        max(np.mean(delta_l2[progress > 0.75]), 1e-9)),
        "bin_data": {
            "centers":   bin_centers[~np.isnan(bin_mean)].tolist(),
            "mean":      bin_mean[~np.isnan(bin_mean)].tolist(),
            "std":       bin_std[~np.isnan(bin_mean)].tolist(),
            "norm_mean": bin_norm_mean[~np.isnan(bin_norm_mean)].tolist(),
            "norm_std":  bin_norm_std[~np.isnan(bin_norm_std)].tolist(),
        },
    }
    with open(OUT / f"lengthscale_summary_{split_name}.json", "w") as f:
        json.dump(summary, f, indent=2)
    print(f"  Per-Case scale ratio (max/min): {summary['per_case_mean_scale']['ratio_max_min']:.1f}×")
    print(f"  Early (0-25%) mean ||δ||: {summary['early_25pct_mean_l2']:.4f}")
    print(f"  Late  (75%+) mean ||δ||:  {summary['late_75pct_plus_mean_l2']:.4f}")
    print(f"  Early/Late ratio:          {summary['ratio_early_to_late']:.2f}×")

print(f"\nAlle Outputs in: {OUT}")
