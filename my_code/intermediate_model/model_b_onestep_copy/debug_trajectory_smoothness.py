"""
debug_trajectory_smoothness.py
================================
Beantwortet die Kernfrage:

  LIEGT DAS ZICKZACK IM AE-LATENTSPACE ODER SCHON IN DER SLSQP-OPTIMIERUNG?

Messung:
  traj_cos_XY  = cos(Δxy_k,   Δxy_{k+1})   in AIRFOIL xy-Raum (384-dim)
  traj_cos_Z   = cos(Δz_k,    Δz_{k+1})    in LATENT-Raum     (231-dim)

  Interpretation:
  - traj_cos_XY >> 0  UND  traj_cos_Z << 0  → BAE erzeugt Zickzack (AE-Problem)
  - traj_cos_XY ≈ traj_cos_Z ≈ -0.477       → SLSQP selbst ist Zickzack (Optimierungs-Problem)
  - Beide positiv                              → Kein echtes Zickzack-Problem

Usage:
    python debug_trajectory_smoothness.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
import model
import pipeline

OUT_DIR = ROOT / "outputs" / "frac100" / "debug_traj_smoothness"
OUT_DIR.mkdir(parents=True, exist_ok=True)

SEED     = 42
N_CASES  = 200   # Anzahl Trajektorien für die Analyse
DEVICE   = "cpu"

def save_fig(name: str):
    p = OUT_DIR / name
    plt.savefig(p, dpi=130, bbox_inches="tight")
    plt.close()
    print(f"  → {p.name}")


# ── Setup ──────────────────────────────────────────────────────────────────────
print("\n[SETUP] Lade AE und Daten …")
model.set_seed(SEED)
model.LOADING_AE  = True
model.LOADING_DDM = False

data = pipeline.prepare_data_b(step=5)
train_airfoils = np.asarray(data["airfoils_train_np"], dtype=np.float32)
val_airfoils   = np.asarray(data["airfoils_val_np"],   dtype=np.float32)

bae_model = model.build_ae(DEVICE)
bae_model, _, _ = model.train_or_load_ae(bae_model, train_airfoils, val_airfoils, DEVICE)
bae_model.eval()

traj = data["train_trajectory"]
all_curr_xy  = np.asarray(traj["pair_curr_airfoils_np"], dtype=np.float32)   # (N, 2, 192)
all_next_xy  = np.asarray(traj["pair_next_airfoils_np"], dtype=np.float32)
slice_c      = np.asarray(traj["pair_slice_curr_np"],    dtype=np.int64)
case_c       = np.asarray(traj["pair_case_nums_np"],     dtype=np.int64)
case_nums    = traj["case_nums_np"]

print(f"  Pairs total: {len(all_curr_xy)}   Cases: {len(case_nums)}")


# ══════════════════════════════════════════════════════════════════════════════
# Für jede Trajektorie: berechne aufeinanderfolgende Deltas in XY und in Z
# ══════════════════════════════════════════════════════════════════════════════
rng = np.random.default_rng(SEED)
selected = rng.choice(len(case_nums), size=min(N_CASES, len(case_nums)), replace=False)

cos_xy_all  = []   # traj_cos in Airfoil xy-Raum
cos_z_all   = []   # traj_cos in Latent-Raum
n_pairs_xy  = []   # Anzahl konsekutiver Paare pro Fall

print(f"\n[1/2] Berechne traj_cos in XY und Latent für {len(selected)} Trajektorien …")

for idx, case_idx in enumerate(selected):
    cn   = int(case_nums[case_idx])
    mask = case_c == cn
    if mask.sum() < 3:   # brauchen mind. 3 Airfoils für konsekutive Paare
        continue

    order = np.argsort(slice_c[mask])
    xy_curr = all_curr_xy[mask][order]    # (K, 2, 192)
    xy_next = all_next_xy[mask][order]    # (K, 2, 192)
    slices  = slice_c[mask][order]

    N = len(xy_curr)

    # ── Deltas in XY-Raum ──────────────────────────────────────────────────
    # Δxy_k = x_next_k - x_curr_k, flattened to (K, 384)
    delta_xy = (xy_next - xy_curr).reshape(N, -1).astype(np.float64)

    # ── Encode → Deltas in Latent-Raum ────────────────────────────────────
    z_curr = model.encode_airfoils(bae_model, xy_curr, DEVICE)   # (K, latent_dim)
    z_next = model.encode_airfoils(bae_model, xy_next, DEVICE)
    delta_z = (z_next - z_curr).reshape(N, -1).astype(np.float64)

    # ── Konsekutive Cosines ────────────────────────────────────────────────
    # cos(delta_k, delta_{k+1}) für k = 0..N-2
    # Nur wenn die Slice-Nummern wirklich aufeinanderfolgen (kein Gap)
    for k in range(N - 1):
        # Nur aufeinanderfolgende Steps (kein Sprung in slice_curr)
        step_gap = int(slices[k + 1]) - int(slices[k])
        if step_gap > 10:   # erlaubt step=5 Kompression, aber keine Lücken
            continue

        dxy1 = delta_xy[k]
        dxy2 = delta_xy[k + 1]
        dz1  = delta_z[k]
        dz2  = delta_z[k + 1]

        norm_xy1 = np.linalg.norm(dxy1)
        norm_xy2 = np.linalg.norm(dxy2)
        norm_z1  = np.linalg.norm(dz1)
        norm_z2  = np.linalg.norm(dz2)

        if norm_xy1 < 1e-8 or norm_xy2 < 1e-8:
            continue   # Schritt ist null (kein Fortschritt)
        if norm_z1  < 1e-8 or norm_z2  < 1e-8:
            continue

        c_xy = float(np.dot(dxy1, dxy2) / (norm_xy1 * norm_xy2))
        c_z  = float(np.dot(dz1,  dz2)  / (norm_z1  * norm_z2))

        cos_xy_all.append(c_xy)
        cos_z_all.append(c_z)

cos_xy = np.array(cos_xy_all, dtype=np.float32)
cos_z  = np.array(cos_z_all,  dtype=np.float32)

print(f"  Konsekutive Paare analysiert: {len(cos_xy)}")


# ══════════════════════════════════════════════════════════════════════════════
# Auswertung und Plots
# ══════════════════════════════════════════════════════════════════════════════
print("\n" + "="*65)
print("ERGEBNIS: Trajektorie-Glattheit im Vergleich")
print("="*65)

mean_xy  = float(cos_xy.mean())
mean_z   = float(cos_z.mean())
neg_xy   = float(np.mean(cos_xy < 0))
neg_z    = float(np.mean(cos_z  < 0))
pos_xy   = float(np.mean(cos_xy > 0.3))
pos_z    = float(np.mean(cos_z  > 0.3))

print(f"\n  {'Raum':>12}  {'mean cos':>10}  {'% neg (cos<0)':>14}  {'% smooth (cos>0.3)':>18}")
print("  " + "-"*60)
print(f"  {'XY (Airfoil)':>12}  {mean_xy:+10.4f}  {neg_xy:>14.1%}  {pos_xy:>18.1%}")
print(f"  {'Latent (BAE)':>12}  {mean_z:+10.4f}  {neg_z:>14.1%}  {pos_z:>18.1%}")

print(f"\n  Differenz (XY - Latent): {mean_xy - mean_z:+.4f}")

print("\n  ── Interpretation ──")
if mean_xy > 0.2 and mean_z < 0:
    print(f"  ✅ XY glatt (cos_xy={mean_xy:+.3f}) ABER Latent Zickzack (cos_z={mean_z:+.3f})")
    print(f"  → BAE-Encoder erzeugt das Zickzack. Die SLSQP-Optimierung selbst ist GLATT.")
    print(f"  → Ein Latentspace mit Trajektorie-Regularisierung würde das beheben.")
elif mean_xy < -0.1 and mean_z < -0.1:
    delta = abs(mean_xy - mean_z)
    print(f"  ⚠  BEIDE Räume haben Zickzack: cos_xy={mean_xy:+.3f}, cos_z={mean_z:+.3f}")
    print(f"  → SLSQP-Optimierung selbst erzeugt Zickzack (BAE bildet es nur ab).")
    print(f"  → Diff={delta:.3f}: ", end="")
    if delta > 0.15:
        print("BAE verstärkt das Problem zusätzlich.")
    else:
        print("BAE bildet es getreu ab ohne es zu verschlechtern.")
elif mean_xy > 0.3 and mean_z > 0.1:
    print(f"  ✅ Beide Räume sind glatt: kein echtes Zickzack-Problem.")
else:
    print(f"  ⚠  Gemischtes Bild: cos_xy={mean_xy:+.3f}, cos_z={mean_z:+.3f}")
    print(f"  → Weitere Analyse nötig.")

# Gemeinsamer Plot
fig, axes = plt.subplots(1, 3, figsize=(15, 4))

# Histogram xy
axes[0].hist(cos_xy, bins=60, color="steelblue", edgecolor="white", lw=0.3, alpha=0.85)
axes[0].axvline(mean_xy, color="tomato", lw=2, label=f"mean={mean_xy:+.3f}")
axes[0].axvline(0, color="black", lw=0.9, ls="--", label="orthogonal")
axes[0].set_xlabel("cos(Δxy_k, Δxy_{k+1})"); axes[0].set_ylabel("Count")
axes[0].set_title("Trajektorie-Glattheit\nin AIRFOIL xy-Raum")
axes[0].legend()

# Histogram z
axes[1].hist(cos_z, bins=60, color="darkorange", edgecolor="white", lw=0.3, alpha=0.85)
axes[1].axvline(mean_z, color="tomato", lw=2, label=f"mean={mean_z:+.3f}")
axes[1].axvline(0, color="black", lw=0.9, ls="--", label="orthogonal")
axes[1].set_xlabel("cos(Δz_k, Δz_{k+1})"); axes[1].set_ylabel("Count")
axes[1].set_title("Trajektorie-Glattheit\nin LATENT-Raum")
axes[1].legend()

# Scatter: xy vs z per pair
axes[2].scatter(cos_xy, cos_z, s=4, alpha=0.25, color="purple")
axes[2].axhline(0, color="black", lw=0.7, ls="--")
axes[2].axvline(0, color="black", lw=0.7, ls="--")
axes[2].set_xlabel("cos in XY-Raum"); axes[2].set_ylabel("cos in Latent-Raum")
axes[2].set_title("XY vs. Latent\npro konsekutivem Paar")
# Referenzlinie (wenn BAE perfekt glatt: y=x)
lim = [-1, 1]
axes[2].plot(lim, lim, "r--", lw=1, label="y=x (perfekte Erhaltung)")
axes[2].legend(fontsize=8)

plt.suptitle(
    f"Zickzack-Quelle: XY mean={mean_xy:+.3f}  |  Latent mean={mean_z:+.3f}",
    fontsize=11, fontweight="bold"
)
plt.tight_layout()
save_fig("traj_smoothness_xy_vs_latent.png")


# ── Zusatz: per Step-Nummer ────────────────────────────────────────────────────
print("\n[2/2] Traj-cos nach Schritt-Position …")

# Neu: auch Schritt-Position tracken
cos_xy_by_step = {}
cos_z_by_step  = {}

for case_idx in selected:
    cn   = int(case_nums[case_idx])
    mask = case_c == cn
    if mask.sum() < 3:
        continue
    order = np.argsort(slice_c[mask])
    xy_curr = all_curr_xy[mask][order]
    xy_next = all_next_xy[mask][order]
    slices  = slice_c[mask][order]
    N = len(xy_curr)
    delta_xy = (xy_next - xy_curr).reshape(N, -1).astype(np.float64)
    z_curr = model.encode_airfoils(bae_model, xy_curr, DEVICE)
    z_next = model.encode_airfoils(bae_model, xy_next, DEVICE)
    delta_z  = (z_next - z_curr).reshape(N, -1).astype(np.float64)

    for k in range(N - 1):
        step_gap = int(slices[k + 1]) - int(slices[k])
        if step_gap > 10:
            continue
        dxy1, dxy2 = delta_xy[k], delta_xy[k+1]
        dz1,  dz2  = delta_z[k],  delta_z[k+1]
        n1 = np.linalg.norm(dxy1); n2 = np.linalg.norm(dxy2)
        m1 = np.linalg.norm(dz1);  m2 = np.linalg.norm(dz2)
        if n1 < 1e-8 or n2 < 1e-8 or m1 < 1e-8 or m2 < 1e-8:
            continue
        s = int(slices[k])
        cos_xy_by_step.setdefault(s, []).append(float(np.dot(dxy1,dxy2)/(n1*n2)))
        cos_z_by_step.setdefault(s,  []).append(float(np.dot(dz1, dz2)/(m1*m2)))

steps_sorted = sorted(set(cos_xy_by_step) & set(cos_z_by_step))
mean_xy_per_step = [np.mean(cos_xy_by_step[s]) for s in steps_sorted]
mean_z_per_step  = [np.mean(cos_z_by_step[s])  for s in steps_sorted]

print(f"\n  {'Step':>6}  {'cos_XY':>8}  {'cos_Z':>8}  {'Δ(XY-Z)':>9}")
print("  " + "-"*38)
for s, cxy, cz in zip(steps_sorted, mean_xy_per_step, mean_z_per_step):
    mark = " ← BAE erzeugt ZZ" if cxy > 0.2 and cz < 0 else ""
    print(f"  {s:6d}  {cxy:+8.4f}  {cz:+8.4f}  {cxy-cz:+9.4f}{mark}")

fig, ax = plt.subplots(figsize=(10, 4))
ax.plot(steps_sorted, mean_xy_per_step, "o-", color="steelblue", label="XY-Raum")
ax.plot(steps_sorted, mean_z_per_step,  "s-", color="darkorange", label="Latent-Raum")
ax.axhline(0, color="black", ls="--", lw=0.8)
ax.fill_between(steps_sorted, mean_xy_per_step, mean_z_per_step, alpha=0.15,
                color="green", label="Differenz (BAE-Effekt)")
ax.set_xlabel("SLSQP-Schritt k"); ax.set_ylabel("mean traj_cos")
ax.set_title("Trajektorie-Glattheit pro Schritt\nXY-Raum vs. Latent-Raum")
ax.legend(); ax.set_ylim(-1.1, 1.1)
plt.tight_layout()
save_fig("traj_cos_per_step.png")

print(f"\n  Alle Plots: {OUT_DIR}/")
print("="*65)
