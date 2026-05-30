"""
debug_val_loss.py
=================
Targeted post-training diagnostics: warum steckt val_loss bei ~1.3e-2?
Ist 1e-4 erreichbar? Was ist der Bayes-Floor?

Requires: trained DDM checkpoint + trained AE checkpoint.
Set LOAD_DDM=True below.

Sections
  A  Loss-Komponentenzerlegung (aus Trainings-History-CSV)
  B  Fixed-t MSE-Breakdown: welches t-Regime ist der Engpass?
  C  Bayes-Floor (KNN): minimaler erreichbarer MSE bei gegebenen Daten
  D  Capacity-Test: kann die Architektur 1e-4 auf 32 Samples erreichen?
  E  Gradient-Gesundheit: sterben Gradienten in frühen Schichten?
  F  Verdict + Empfehlungen

Usage:
    python debug_val_loss.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler

# ── Pfad-Setup ─────────────────────────────────────────────────────────────────
ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
import model
import pipeline

OUT_DIR = ROOT / "outputs" / "frac100" / "debug_val_loss"
OUT_DIR.mkdir(parents=True, exist_ok=True)

# ── Config ─────────────────────────────────────────────────────────────────────
LOAD_DDM       = True      # Checkpoint laden statt trainieren
SEED           = 42
KNN_K          = 20        # Nachbarn für Bayes-Floor
N_CAPACITY     = 32        # Samples für Capacity-Test
CAPACITY_EPOCHS = 800      # Epochen im Capacity-Test
DEVICE         = "cpu"     # "cuda" wenn verfügbar

def save_fig(name: str):
    p = OUT_DIR / name
    plt.savefig(p, dpi=120, bbox_inches="tight")
    plt.close()
    print(f"  → {p.name}")


# ══════════════════════════════════════════════════════════════════════════════
# Setup: AE + DDM laden
# ══════════════════════════════════════════════════════════════════════════════
print("\n[SETUP] Lade AE + DDM …")
model.set_seed(SEED)
model.LOADING_AE  = True
model.LOADING_DDM = LOAD_DDM

# Daten laden
prepared_b = pipeline.prepare_data_b(step=5)
train_traj = prepared_b["train_trajectory"]
val_traj   = prepared_b["val_trajectory"]
train_airfoils = np.asarray(prepared_b["airfoils_train_np"], dtype=np.float32)
val_airfoils   = np.asarray(prepared_b["airfoils_val_np"],   dtype=np.float32)

device = DEVICE

# AE
bae_model = model.build_ae(device)
bae_model, _, _ = model.train_or_load_ae(bae_model, train_airfoils, val_airfoils, device)
bae_model.eval()

# Latent Splits + Normalisierung
train_split = model.build_latent_split(bae_model, train_traj, device, filter_small_steps=True)
val_split   = model.build_latent_split(bae_model, val_traj,   device, filter_small_steps=False)

max_slice = int(max(
    np.max(train_traj.get("pair_slice_next_np", np.asarray([1], dtype=np.int64))),
    np.max(val_traj.get("pair_slice_next_np",   np.asarray([1], dtype=np.int64))),
))

cond_mean, cond_std = model.compute_condition_normalization(
    train_split["c_curr"], train_split["c_next"]
)
model.set_condition_norm_stats(cond_mean, cond_std)

delta_mean, delta_scale = model.compute_delta_normalization(
    train_split["z_curr"], train_split["z_next"]
)
alpha_mean, alpha_scale = model.compute_alpha_normalization(
    train_split["alpha_curr"], train_split["alpha_next"]
)
alpha_delta_mean, alpha_delta_scale = model.compute_alpha_delta_normalization(
    train_split["alpha_curr"], train_split["alpha_next"]
)
norm_stats = {
    "condition_mean": cond_mean, "condition_std": cond_std,
    "delta_mean": delta_mean,   "delta_scale": delta_scale,
    "alpha_mean": alpha_mean,   "alpha_scale": alpha_scale,
    "alpha_delta_mean": alpha_delta_mean, "alpha_delta_scale": alpha_delta_scale,
    "max_slice": max_slice,     "train_split": train_split,
}

# Loader
batch_sz = 64
val_loader   = model.make_loader(val_split,   shuffle=False, batch_size=batch_sz, max_slice=max_slice)
train_loader = model.make_loader(train_split, shuffle=True,  batch_size=batch_sz, max_slice=max_slice)

# UNet + Sampler
unet    = model.UNET(**model.UNET_CFG).to(device)
sampler = model.BaselineSampler_AoA(**model.SAMPLER_CFG)

csv_dir = OUT_DIR
unet, history, loaded = model.train_or_load_ddm(
    bae_model, unet, sampler, train_loader, val_loader, norm_stats, device, csv_dir
)
unet.eval()
print(f"  DDM geladen={loaded}  params={sum(p.numel() for p in unet.parameters()):,}")


# ══════════════════════════════════════════════════════════════════════════════
# A — Loss-Komponentenzerlegung
# ══════════════════════════════════════════════════════════════════════════════
print("\n" + "="*70)
print("SECTION A — Loss-Komponentenzerlegung")
print("="*70)

# Lade Training-History CSV (falls vorhanden)
csv_paths = list((ROOT / "outputs" / "frac100" / "metrics" / "csv").glob("training_history*.csv"))
hist_df = None
if csv_paths:
    hist_df = pd.read_csv(sorted(csv_paths)[-1])
    last = hist_df.iloc[-1]
    ep   = int(last.get("epoch", len(hist_df)))
    print(f"\n  Letzte Epoche im CSV: {ep}")
    print(f"\n  val_total           = {last.get('val_total',       float('nan')):.3e}")
    print(f"  val_noise           = {last.get('val_noise',       float('nan')):.3e}  (SNR-gewichtet, w=1.0)")
    print(f"  val_alpha × 0.1     = {last.get('val_alpha',       float('nan')) * 0.1:.3e}")
    print(f"  val_direction × 1.0 = {last.get('val_direction_loss', float('nan')):.3e}  (1 - cos, w=1.0)")
    print(f"  val_logmag  × 0.005 = {last.get('val_log_mag_loss',   float('nan')) * 0.005:.3e}")

    # Beiträge
    noise_contrib = float(last.get('val_noise',          0.0))
    alpha_contrib = float(last.get('val_alpha',          0.0)) * float(model.ALPHA_NEXT_LOSS_WEIGHT)
    dir_contrib   = float(last.get('val_direction_loss', 0.0)) * float(model.DIRECTION_LOSS_WEIGHT)
    mag_contrib   = float(last.get('val_log_mag_loss',   0.0)) * float(model.LOG_MAG_LOSS_WEIGHT)
    total_est     = noise_contrib + alpha_contrib + dir_contrib + mag_contrib

    print(f"\n  Geschätzter val_total (Summe Komponenten): {total_est:.3e}")
    print(f"\n  Anteil pro Komponente:")
    for name, val in [("noise",     noise_contrib),
                      ("alpha×0.1", alpha_contrib),
                      ("dir×1.0",   dir_contrib),
                      ("logmag×0.005", mag_contrib)]:
        pct = 100 * val / max(total_est, 1e-12)
        bar = "█" * int(pct / 2)
        print(f"    {name:>14}: {val:.3e}  ({pct:5.1f}%)  {bar}")

    print(f"\n  ─── Ziel: val_total = 1e-4 ───")
    print(f"  val_direction_loss allein = {dir_contrib:.3e} (cos = {1 - float(last.get('val_direction_loss',1)):.3f})")
    print(f"  Für total=1e-4 bräuchte direction_loss ≈ 1e-4 → cos ≈ 0.9999")
    print(f"  Aktuell cos ≈ {1 - float(last.get('val_direction_loss',1)):.3f}  →  Faktor {dir_contrib / 1e-4:.0f}× zu hoch")
    if dir_contrib > 1e-4:
        print(f"  ⚠  direction_loss allein verhindert 1e-4 (solange w=1.0 bleibt)")

    # Konvergenzkurve speichern
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    axes[0].semilogy(hist_df["epoch"], hist_df["train_total"], label="train")
    axes[0].semilogy(hist_df["epoch"], hist_df["val_total"],   label="val")
    axes[0].axhline(1e-4, color="red", ls="--", lw=1, label="Ziel 1e-4")
    axes[0].legend(); axes[0].set_title("Total Loss"); axes[0].set_xlabel("Epoch")

    if "val_direction_loss" in hist_df.columns:
        axes[1].semilogy(hist_df["epoch"], hist_df["val_direction_loss"], label="direction (unweighted)")
    if "val_noise" in hist_df.columns:
        axes[1].semilogy(hist_df["epoch"], hist_df["val_noise"], label="noise (SNR-wgt)")
    if "val_log_mag_loss" in hist_df.columns:
        axes[1].semilogy(hist_df["epoch"], hist_df["val_log_mag_loss"] * 0.005, label="logmag×0.005")
    if "train_surface_loss" in hist_df.columns and hist_df["train_surface_loss"].notna().any():
        axes[1].semilogy(hist_df["epoch"], hist_df["train_surface_loss"].clip(lower=1e-8), label="surface (train)")
    axes[1].axhline(1e-4, color="red", ls="--", lw=1, label="Ziel 1e-4")
    axes[1].legend(); axes[1].set_title("Komponenten"); axes[1].set_xlabel("Epoch")
    plt.tight_layout()
    save_fig("A_loss_breakdown.png")
else:
    print("  Kein Training-History CSV gefunden. Überspringe A.")


# ══════════════════════════════════════════════════════════════════════════════
# B — Fixed-t MSE Breakdown
# ══════════════════════════════════════════════════════════════════════════════
print("\n" + "="*70)
print("SECTION B — Fixed-t MSE-Breakdown")
print("="*70)

model.set_seed(SEED)
T_VALUES = [0, 10, 25, 50, 100, 150, 250, 400, 600, 800, 999]
tbin_audit = model.evaluate_fixed_t_denoising(
    unet, sampler, val_loader, norm_stats, device,
    timesteps=T_VALUES, max_samples=512
)
rows_by_t = {r["t"]: r for r in tbin_audit["rows"]}

print(f"\n  {'t':>5}  {'noise_amp':>9}  {'mse_delta':>10}  {'cos':>7}  {'cos_shuf':>8}  {'uplift':>7}  {'mag':>6}")
print("  " + "-"*65)
mse_vals, cos_vals, t_vals = [], [], []
for tv in T_VALUES:
    if tv not in rows_by_t:
        continue
    r = rows_by_t[tv]
    mse = r["mse_normalized_delta"]
    cos = r["cos_true_mean"]
    cos_s = r["cos_shuffled_mean"]
    uplift = cos - cos_s
    mag = r["mag_ratio_median"]
    print(f"  {tv:5d}  {r['noise_amplitude']:9.4f}  {mse:10.4e}  {cos:7.3f}  {cos_s:8.3f}  {uplift:+7.3f}  {mag:6.2f}")
    mse_vals.append(mse); cos_vals.append(cos); t_vals.append(tv)

# Bottleneck: größtes MSE-Regime
bottleneck_t = T_VALUES[int(np.argmax(mse_vals))]
print(f"\n  Bottleneck t-Wert (höchstes MSE): t={bottleneck_t}")
print(f"  MSE bei t=0 (cleanstes Signal):  {rows_by_t.get(0, {}).get('mse_normalized_delta', float('nan')):.4e}")
print(f"  → Wenn t=0 schon {rows_by_t.get(0,{}).get('mse_normalized_delta',1):.2e} hat,"
      f" ist val_noise-Floor ≈ SNR_GAMMA × mse(t=0) = {5 * rows_by_t.get(0,{}).get('mse_normalized_delta',1):.2e}")

fig, axes = plt.subplots(1, 2, figsize=(12, 4))
axes[0].semilogy(t_vals, mse_vals, "o-"); axes[0].set_xlabel("t"); axes[0].set_ylabel("MSE")
axes[0].axhline(1e-4, color="red", ls="--", lw=1, label="Ziel 1e-4")
axes[0].set_title("MSE vs. t (fixed-t denoising)"); axes[0].legend()
axes[1].plot(t_vals, cos_vals, "o-"); axes[1].set_xlabel("t"); axes[1].set_ylabel("cos similarity")
axes[1].set_title("Cosine-Similarity vs. t"); axes[1].set_ylim(0, 1)
plt.tight_layout(); save_fig("B_fixed_t_breakdown.png")


# ══════════════════════════════════════════════════════════════════════════════
# C — Bayes-Floor (KNN-basiert)
# ══════════════════════════════════════════════════════════════════════════════
print("\n" + "="*70)
print("SECTION C — Bayes-Floor (KNN-Schätzung des irreduciblen Fehlers)")
print("="*70)

# Trainingsdaten in latent space
z_tr = train_split["z_curr"].reshape(len(train_split["z_curr"]), -1).astype(np.float32)
d_tr = (train_split["z_next"] - train_split["z_curr"]).reshape(len(train_split["z_curr"]), -1).astype(np.float32)
c_tr = train_split["c_curr"].astype(np.float32)

z_va = val_split["z_curr"].reshape(len(val_split["z_curr"]), -1).astype(np.float32)
d_va = (val_split["z_next"] - val_split["z_curr"]).reshape(len(val_split["z_curr"]), -1).astype(np.float32)
c_va = val_split["c_curr"].astype(np.float32)

# Feature-Vektor: (z_curr normiert, c normiert) — gleiche Skalierung wie Modell
scaler = StandardScaler().fit(np.hstack([z_tr, c_tr]))
feat_tr = scaler.transform(np.hstack([z_tr, c_tr]))
feat_va = scaler.transform(np.hstack([z_va, c_va]))

print(f"\n  Suche {KNN_K} Nachbarn (n_train={len(feat_tr)}, n_val={len(feat_va)}) …")
knn = NearestNeighbors(n_neighbors=KNN_K, algorithm="ball_tree", metric="euclidean")
knn.fit(feat_tr)
_, indices = knn.kneighbors(feat_va)   # (n_val, K)

# KNN-Vorhersage = Mittelwert der K nächsten Nachbar-Deltas
d_knn_pred = d_tr[indices].mean(axis=1)           # (n_val, latent_dim)

# MSE im rohen Latent-Space
mse_knn = float(np.mean((d_knn_pred - d_va) ** 2))

# Normierter MSE (wie im val_noise): delta → normalize_delta → MSE
dm  = torch.from_numpy(np.asarray(norm_stats["delta_mean"],  dtype=np.float32)).to(device)
ds  = torch.from_numpy(np.asarray(norm_stats["delta_scale"], dtype=np.float32)).to(device)
z_tr_shp = train_split["z_curr"].shape[1:]  # (C, H)

d_knn_t = torch.from_numpy(d_knn_pred.reshape(-1, *z_tr_shp)).to(device)
d_va_t  = torch.from_numpy(d_va.reshape(-1, *z_tr_shp)).to(device)
d_knn_norm = model.normalize_delta(d_knn_t, dm, ds)
d_va_norm  = model.normalize_delta(d_va_t,  dm, ds)
mse_knn_norm = float(F.mse_loss(d_knn_norm, d_va_norm).item())

# Cosine-Similarity der KNN-Vorhersage
cos_knn = float(F.cosine_similarity(
    (d_knn_norm - 0.5).flatten(1),
    (d_va_norm  - 0.5).flatten(1),
    dim=1
).mean().item())

print(f"\n  KNN({KNN_K}) Ergebnisse:")
print(f"    MSE (roh, latent space):  {mse_knn:.4e}")
print(f"    MSE (normiert [0,1]):     {mse_knn_norm:.4e}  ← Bayes-Floor für val_noise")
print(f"    Cosine-Similarity:        {cos_knn:.4f}")
print(f"\n  Aktuelles Modell bei t=0:   mse={rows_by_t.get(0,{}).get('mse_normalized_delta',1):.4e}  cos={rows_by_t.get(0,{}).get('cos_true_mean',0):.4f}")
print(f"\n  Interpretation:")
if mse_knn_norm < 1e-4:
    print(f"  ✅ Bayes-Floor ({mse_knn_norm:.2e}) < 1e-4 → 1e-4 wäre theoretisch erreichbar")
    print(f"     Aktuelles Modell ist {rows_by_t.get(0,{}).get('mse_normalized_delta',1)/mse_knn_norm:.1f}× über dem Floor")
elif mse_knn_norm < 1e-3:
    print(f"  ⚠  Bayes-Floor ({mse_knn_norm:.2e}) liegt zwischen 1e-4 und 1e-3")
    print(f"     Mit mehr Kapazität/Daten: ~{mse_knn_norm:.1e} erreichbar, nicht 1e-4")
else:
    print(f"  ❌ Bayes-Floor ({mse_knn_norm:.2e}) >> 1e-4")
    print(f"     Fundamentale Datenmehrdeutigkeit verhindert 1e-4")
    print(f"     Grund: gleiche (z_curr, c) → sehr unterschiedliche delta_z")

# KNN-Verteilung der MSE-Werte
per_sample_mse = ((d_knn_pred - d_va) ** 2).mean(axis=1)
fig, ax = plt.subplots(figsize=(8, 4))
ax.hist(per_sample_mse, bins=50, edgecolor="black", alpha=0.7)
ax.axvline(mse_knn, color="red", ls="--", label=f"Mean={mse_knn:.2e}")
ax.axvline(1e-4 / (ds.cpu().numpy() ** 2).mean() if True else 1e-4, color="green", ls=":", label="Ziel ~1e-4 skaliert")
ax.set_xlabel("MSE pro Sample (roh)"); ax.set_ylabel("Count")
ax.set_title(f"Bayes-Floor Verteilung: KNN({KNN_K}) MSE pro Val-Sample")
ax.legend(); plt.tight_layout(); save_fig("C_bayes_floor.png")


# ══════════════════════════════════════════════════════════════════════════════
# D — Capacity-Test (Kann die Architektur 1e-4 auf N Samples erreichen?)
# ══════════════════════════════════════════════════════════════════════════════
print("\n" + "="*70)
print("SECTION D — Capacity-Test (Overfitting auf kleinem Subset)")
print("="*70)
print(f"  Trainiere frischen UNet für {CAPACITY_EPOCHS} Epochen auf {N_CAPACITY} Samples …")
print(f"  Ziel: wenn val_loss < 1e-4 auf Trainingsdaten → Architektur reicht aus")

model.set_seed(SEED + 1)
small_unet = model.UNET(**model.UNET_CFG).to(device)
small_opt  = torch.optim.AdamW(small_unet.parameters(), lr=3e-4, weight_decay=1e-5)

# Kleines Subset: N_CAPACITY Trainings-Samples
_cap_split = {k: v[:N_CAPACITY] for k, v in train_split.items()
              if isinstance(v, np.ndarray) and len(v) == len(train_split["z_curr"])}
small_loader = model.make_loader(
    _cap_split, shuffle=True, batch_size=min(N_CAPACITY, 16), max_slice=max_slice
)

_dm = torch.from_numpy(np.asarray(norm_stats["delta_mean"],       dtype=np.float32)).to(device)
_ds = torch.from_numpy(np.asarray(norm_stats["delta_scale"],      dtype=np.float32)).to(device)
_am = torch.from_numpy(np.asarray(norm_stats["alpha_mean"],       dtype=np.float32)).to(device).view(1,1)
_as = torch.from_numpy(np.asarray(norm_stats["alpha_scale"],      dtype=np.float32)).to(device).view(1,1)
_adm= torch.from_numpy(np.asarray(norm_stats["alpha_delta_mean"], dtype=np.float32)).to(device).view(1,1)
_ads= torch.from_numpy(np.asarray(norm_stats["alpha_delta_scale"],dtype=np.float32)).to(device).view(1,1)

cap_losses = []
small_unet.train()
print_every = max(1, CAPACITY_EPOCHS // 10)

for ep in range(1, CAPACITY_EPOCHS + 1):
    ep_loss = 0.0
    ep_n    = 0
    for z_c, z_n, _, _, c_in, a_c, a_n, z_prev in small_loader:
        z_c  = z_c.to(device).float()
        z_n  = z_n.to(device).float()
        c_in = c_in.to(device).float()
        a_c  = a_c.to(device).float()
        a_n  = a_n.to(device).float()
        z_prev = z_prev.to(device).float()
        bs   = z_c.shape[0]

        delta_raw  = z_n - z_c
        delta_norm = model.normalize_delta(delta_raw, _dm, _ds)
        t = torch.randint(0, sampler.T, (bs,), device=device).long()
        delta_noisy, _ = sampler.schedule_x.forward_diffusion_sample(
            delta_norm, t, device=device, noise_std=sampler.noise_std_x
        )
        alpha_in = model.normalize_alpha_tensor(a_c, _am, _as)
        alpha_target = model.normalized_alpha_delta_tensor(a_c, a_n, _adm, _ads)

        out, alpha_out = small_unet(delta_noisy, alpha_in.view(bs, 1), c_in, z_c, t, z_prev=z_prev)
        delta_pred = out  # x0-mode

        # SNR-Gewichtung
        abar = model.get_index_from_list(sampler.schedule_x.alphas_cumprod, t, delta_norm.shape)
        snr  = (abar / (1 - abar + 1e-8)).clamp(model.SNR_MIN_WEIGHT, model.SNR_GAMMA)
        loss_noise = (snr * (delta_pred - delta_norm) ** 2).mean()
        loss_alpha = F.mse_loss(alpha_out, alpha_target)
        loss_dir   = (1.0 - F.cosine_similarity(delta_pred.flatten(1), delta_norm.flatten(1))).mean()
        loss = loss_noise + model.ALPHA_NEXT_LOSS_WEIGHT * loss_alpha + model.DIRECTION_LOSS_WEIGHT * loss_dir

        small_opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(small_unet.parameters(), 1.0)
        small_opt.step()
        ep_loss += loss.item() * bs
        ep_n    += bs

    avg = ep_loss / max(ep_n, 1)
    cap_losses.append(avg)
    if ep % print_every == 0 or ep == 1:
        print(f"    cap_ep={ep:4d}  loss={avg:.4e}")

final_cap = cap_losses[-1]
print(f"\n  Finaler Loss auf {N_CAPACITY} Samples nach {CAPACITY_EPOCHS} Epochen: {final_cap:.4e}")
if final_cap < 1e-4:
    print(f"  ✅ Architektur KANN 1e-4 erreichen (bei perfekter Datendichte)")
elif final_cap < 1e-3:
    print(f"  ⚠  Architektur kommt bis ~{final_cap:.1e} — nahe aber nicht 1e-4")
else:
    print(f"  ❌ Architektur kann nicht unter 1e-3 kommen ({final_cap:.2e})")
    print(f"     → Kapazitätsproblem: UNet zu klein / Loss-Formulierung begrenzt")

fig, ax = plt.subplots(figsize=(8, 4))
ax.semilogy(range(1, CAPACITY_EPOCHS+1), cap_losses)
ax.axhline(1e-4, color="red", ls="--", lw=1.5, label="Ziel 1e-4")
ax.axhline(final_cap, color="orange", ls=":", lw=1.5, label=f"Final {final_cap:.2e}")
ax.set_xlabel("Epoch"); ax.set_ylabel("Total Loss (train = val, N=32)")
ax.set_title(f"Capacity-Test: UNet auf {N_CAPACITY} Samples"); ax.legend()
plt.tight_layout(); save_fig("D_capacity_test.png")


# ══════════════════════════════════════════════════════════════════════════════
# E — Gradient-Gesundheit
# ══════════════════════════════════════════════════════════════════════════════
print("\n" + "="*70)
print("SECTION E — Gradient-Gesundheit (eine Backward-Pass)")
print("="*70)

unet.train()
for z_c, z_n, _, _, c_in, a_c, a_n, z_prev in val_loader:
    z_c  = z_c.to(device).float()
    z_n  = z_n.to(device).float()
    c_in = c_in.to(device).float()
    a_c  = a_c.to(device).float()
    z_prev = z_prev.to(device).float()
    bs   = z_c.shape[0]
    break  # nur ein Batch

delta_raw  = z_n - z_c
delta_norm = model.normalize_delta(delta_raw, _dm, _ds)
t = torch.randint(0, sampler.T, (bs,), device=device).long()
delta_noisy, _ = sampler.schedule_x.forward_diffusion_sample(
    delta_norm, t, device=device, noise_std=sampler.noise_std_x
)
a_c_dev = a_c.to(device)
alpha_in = model.normalize_alpha_tensor(a_c_dev, _am, _as)

out, alpha_out = unet(delta_noisy, alpha_in.view(bs, 1), c_in, z_c, t, z_prev=z_prev)
abar = model.get_index_from_list(sampler.schedule_x.alphas_cumprod, t, delta_norm.shape)
snr  = (abar / (1 - abar + 1e-8)).clamp(model.SNR_MIN_WEIGHT, model.SNR_GAMMA)
loss = (snr * (out - delta_norm)**2).mean()
unet.zero_grad()
loss.backward()

print(f"\n  {'Layer':>40}  {'GradNorm':>10}  {'Status'}")
print("  " + "-"*65)
dead_count = 0
for name, param in unet.named_parameters():
    if param.grad is None:
        print(f"  {name:>40}  {'NO GRAD':>10}  ⚠")
        dead_count += 1
        continue
    gnorm = param.grad.norm().item()
    status = "✅" if gnorm > 1e-7 else ("⚠  TINY" if gnorm > 1e-12 else "❌ DEAD")
    print(f"  {name:>40}  {gnorm:10.3e}  {status}")
    if gnorm < 1e-7:
        dead_count += 1

print(f"\n  Tote/winzige Gradienten: {dead_count} / {sum(1 for _ in unet.parameters())}")
unet.eval()


# ══════════════════════════════════════════════════════════════════════════════
# F — Verdict + Empfehlungen
# ══════════════════════════════════════════════════════════════════════════════
print("\n" + "="*70)
print("SECTION F — VERDICT: Ist val_loss = 1e-4 erreichbar?")
print("="*70)

t0_mse  = rows_by_t.get(0, {}).get("mse_normalized_delta", float("nan"))
t0_cos  = rows_by_t.get(0, {}).get("cos_true_mean",        float("nan"))
dir_val = float(last.get("val_direction_loss", float("nan"))) if hist_df is not None else float("nan")
noise_floor_estimate = 5.0 * t0_mse  # SNR_GAMMA × MSE(t=0)

print(f"""
  Aktuelle Messwerte (Epoch {ep if hist_df is not None else "?"}):
    val_total            ≈ {last.get('val_total', float('nan')):.3e}
    t=0 MSE              = {t0_mse:.3e}  (cleanstes Signal, floor für noise_loss)
    t=0 cos              = {t0_cos:.3f}
    direction_loss (raw) = {dir_val:.4f}  → Beitrag {dir_val * model.DIRECTION_LOSS_WEIGHT:.3e}
    Bayes-Floor (KNN)    = {mse_knn_norm:.3e}  (normierter Latent-MSE)
    Noise-Loss-Floor ≈   ~ {noise_floor_estimate:.3e}  (SNR_GAMMA=5 × mse_t=0)
    Capacity (N=32)      = {final_cap:.3e}  nach {CAPACITY_EPOCHS} Epochs

  ── Barrieren für val_total = 1e-4 ──
  1. direction_loss × w=1.0:  Beitrag {dir_val * model.DIRECTION_LOSS_WEIGHT:.3e}  ({dir_val*model.DIRECTION_LOSS_WEIGHT/1e-4:.0f}× zu groß)
     cos = {1-dir_val:.4f} — bräuchte cos ≈ 0.9999
     Fundamentale Datenmehrdeutigkeit (KNN-cos={cos_knn:.3f}) macht das unmöglich.

  2. noise_loss-Floor: ~{noise_floor_estimate:.2e}  ({noise_floor_estimate/1e-4:.0f}× über 1e-4)
     Auch ohne alle anderen Losses wäre floor ~{noise_floor_estimate:.2e}.

  3. Bayes-Floor: {mse_knn_norm:.2e}  →  {"NICHT 1e-4 erreichbar" if mse_knn_norm > 1e-4 else "THEORETISCH erreichbar"}

  ── Was realistisch erreichbar ist ──
  Mit DIRECTION_LOSS_WEIGHT = 0:  val ≈ noise + alpha×0.1 + logmag×0.005 ≈ {noise_contrib + alpha_contrib + mag_contrib:.3e}
  Mit allen Weights = 0:          val ≈ noise_loss ≈ {noise_contrib:.3e}  (Untergrenze mit Architektur)
  Optimales Szenario:             ~{noise_floor_estimate:.2e} (SNR-gewichteter Bayes-Floor)

  ── Empfehlungen ──
  A) Zielvariable ändern: val_noise (nicht total) als Hauptmetrik
  B) DIRECTION_LOSS_WEIGHT auf 0.1-0.3 senken (derzeit größte Barriere)
  C) Für val_noise < 1e-3: mehr Daten oder Latentspace-Glättung nötig (Zickzack!)
  D) Für val_noise < 1e-4: fundamentale Änderung nötig (smootherer AE)
""")

print(f"\n  Alle Plots gespeichert: {OUT_DIR}/")
print("=" * 70)


# ══════════════════════════════════════════════════════════════════════════════
# G — Per-Step Delta_z Prediction Error
# ══════════════════════════════════════════════════════════════════════════════
print("\n" + "="*70)
print("SECTION G — Per-Step Delta_z Prediction Error (t=0, clean signal)")
print("="*70)
print("  Zeigt: wie gut prediziert das Modell δz am echten SLSQP-Schritt k?")
print("  t=0: kein Rauschen → sauberste Messung der Prediction-Qualität.\n")

model.set_seed(SEED)
unet.eval()

# Alle Val-Samples mit step (slice_curr) zusammensammeln
slice_curr_all = val_split["slice_curr"]        # (N,) int
z_c_all   = val_split["z_curr"]                 # (N, C, H)
z_n_all   = val_split["z_next"]
z_prev_all= val_split.get("z_prev", val_split["z_curr"])  # fallback: z_curr (erster Schritt)
# c_input wird in make_loader on-the-fly gebaut — hier manuell rekonstruieren
c_all     = model.build_condition_inputs(
    val_split["c_curr"], val_split["c_next"],
    val_split["slice_curr"], val_split["slice_next"],
    max_slice,
    step_compressions_np=val_split.get("step_compressions"),
)

N_val = len(slice_curr_all)
mse_per_sample   = np.zeros(N_val, dtype=np.float32)
cos_per_sample   = np.zeros(N_val, dtype=np.float32)
mag_per_sample   = np.zeros(N_val, dtype=np.float32)

BS = 64
with torch.no_grad():
    for start in range(0, N_val, BS):
        end  = min(start + BS, N_val)
        bs   = end - start
        z_c  = torch.from_numpy(z_c_all[start:end]).to(device).float()
        z_n  = torch.from_numpy(z_n_all[start:end]).to(device).float()
        c_in = torch.from_numpy(c_all[start:end]).to(device).float()
        z_pr = torch.from_numpy(z_prev_all[start:end]).to(device).float()

        delta_raw  = z_n - z_c
        delta_norm = model.normalize_delta(delta_raw, _dm, _ds)

        # t=0: keine Noise-Hinzufügung → sauberster Test
        t_zero = torch.zeros(bs, device=device, dtype=torch.long)
        # alpha_input: bei delta_x0-Modus = normierter alpha_curr
        # Näherung: aus progress-Condition können wir alpha nicht rekonstruieren,
        # also nehmen wir Nullvektor (konservativ)
        alpha_in_zero = torch.zeros(bs, 1, device=device)

        out, _ = unet(delta_norm, alpha_in_zero, c_in, z_c, t_zero, z_prev=z_pr)
        pred_norm = out  # x0-Modus

        # MSE im normierten Raum
        mse_s = ((pred_norm - delta_norm)**2).flatten(1).mean(dim=1).cpu().numpy()

        # Cosine auf zentriertem Signal (DC entfernen)
        pred_ac = (pred_norm - 0.5).flatten(1)
        true_ac = (delta_norm - 0.5).flatten(1)
        cos_s = F.cosine_similarity(pred_ac, true_ac, dim=1, eps=1e-8).cpu().numpy()

        # Magnitude-Ratio (roh)
        pred_raw = model.denormalize_delta(pred_norm, _dm, _ds)
        true_raw = delta_raw
        pred_l2  = pred_raw.flatten(1).norm(dim=1).cpu().numpy()
        true_l2  = true_raw.flatten(1).norm(dim=1).cpu().numpy()
        mag_s    = pred_l2 / np.clip(true_l2, 1e-6, None)

        mse_per_sample[start:end] = mse_s
        cos_per_sample[start:end] = cos_s
        mag_per_sample[start:end] = mag_s

# ── Analyse nach slice_curr ──────────────────────────────────────────────
unique_slices = np.unique(slice_curr_all)
max_s = int(unique_slices.max())

# Bins: 0,5,10,15,20,25,30,35,40,45,50+ (oder weniger wenn kurze Trajectories)
bin_edges = list(range(0, max_s + 1, 5)) + [max_s + 1]
bin_labels = [f"{bin_edges[i]}-{bin_edges[i+1]-1}" for i in range(len(bin_edges)-1)]

print(f"  {'Schritt':>12}  {'n':>5}  {'mse(t=0)':>10}  {'cos(AC)':>8}  {'mag':>6}  {'besser>0.5?':>11}")
print("  " + "-"*58)

bin_mse, bin_cos, bin_mag, bin_n = [], [], [], []
for i, (lo, hi) in enumerate(zip(bin_edges[:-1], bin_edges[1:])):
    mask = (slice_curr_all >= lo) & (slice_curr_all < hi)
    if mask.sum() == 0:
        continue
    n    = int(mask.sum())
    mse  = float(mse_per_sample[mask].mean())
    cos  = float(cos_per_sample[mask].mean())
    mag  = float(np.median(mag_per_sample[mask]))
    frac_ok = float((cos_per_sample[mask] > 0.5).mean())
    bar  = "▓" * int(frac_ok * 10)
    print(f"  {bin_labels[i]:>12}  {n:>5}  {mse:10.4e}  {cos:8.4f}  {mag:6.3f}  {frac_ok:6.1%}  {bar}")
    bin_mse.append(mse); bin_cos.append(cos); bin_mag.append(mag); bin_n.append(n)

slices_used = [bin_edges[i] for i in range(len(bin_edges)-1)
               if (slice_curr_all >= bin_edges[i]).sum() > 0
               and (slice_curr_all < bin_edges[i+1]).sum() > 0][:len(bin_mse)]

# Härtest vs. einfachsten Schritt
if bin_mse:
    hardest  = bin_labels[[i for i in range(len(bin_mse)) if (slice_curr_all >= bin_edges[i]).sum() > 0][np.argmax(bin_mse)]]
    easiest  = bin_labels[[i for i in range(len(bin_mse)) if (slice_curr_all >= bin_edges[i]).sum() > 0][np.argmin(bin_mse)]]
    print(f"\n  Härtester Schritt  (höchstes MSE): {hardest}")
    print(f"  Einfachster Schritt (niedrigstes MSE): {easiest}")
    print(f"  MSE-Faktor easy→hard: {max(bin_mse)/min(bin_mse):.1f}×")
    print(f"\n  cos > 0.5 bedeutet: Modell zeigt in die richtige Richtung")
    print(f"  cos < 0.0 bedeutet: Modell zeigt FALSCH (Zickzack-Problem!)")
    n_negative = int((cos_per_sample < 0.0).sum())
    print(f"  Negative cos (falsche Richtung): {n_negative}/{N_val} = {n_negative/N_val:.1%}")

# Scatterplot: slice_curr vs. cos
fig, axes = plt.subplots(1, 3, figsize=(15, 4))
axes[0].scatter(slice_curr_all, cos_per_sample, alpha=0.15, s=4, c="steelblue")
axes[0].axhline(0.5, color="green", ls="--", lw=1, label="cos=0.5")
axes[0].axhline(0.0, color="red",   ls="--", lw=1, label="cos=0")
axes[0].set_xlabel("slice_curr (SLSQP-Schritt)"); axes[0].set_ylabel("cos(δz_pred, δz_true) [AC]")
axes[0].set_title("Cos-Similarity per Step (t=0)"); axes[0].legend()

axes[1].scatter(slice_curr_all, mse_per_sample, alpha=0.15, s=4, c="darkorange")
axes[1].set_xlabel("slice_curr"); axes[1].set_ylabel("MSE (normiert)")
axes[1].set_title("MSE per Step (t=0)"); axes[1].set_yscale("log")

axes[2].scatter(slice_curr_all, np.clip(mag_per_sample, 0, 5), alpha=0.15, s=4, c="purple")
axes[2].axhline(1.0, color="black", ls="--", lw=1, label="mag=1 (perfekt)")
axes[2].set_xlabel("slice_curr"); axes[2].set_ylabel("mag_ratio (pred/true)")
axes[2].set_title("Magnitude-Ratio per Step"); axes[2].legend()

plt.tight_layout(); save_fig("G_per_step_delta_error.png")

print(f"\n  → G_per_step_delta_error.png")
print("=" * 70)
