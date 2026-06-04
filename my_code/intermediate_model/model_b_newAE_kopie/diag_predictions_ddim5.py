"""
Diagnostics: DDIM-5 Predictions vs terminal_x0 Magnitude-Kalibrierung

Core question: Does DDIM-5 improve magnitude calibration over terminal_x0?
- terminal_x0: 1 UNet call at t=T-1 → underpredicts physically (0.2-0.9x)
- DDIM-5:      5 iterative reverse steps t=999->799->599->399->199->0
  -> Hypothesis: closer to traj-normalized L2=1.0 after iterative refinement

Plots:
  plot_ddim5_vs_terminal_magnitude.png  -- Direct comparison magnitude ratio
  plot_ddim5_traj_normalized.png        -- DDIM-5 traj-normalized L2 over position
  plot_ddim5_vs_terminal_direction.png  -- Cosine similarity DDIM-5 vs terminal_x0

Run: python3 diag_predictions_ddim5.py
Output: outputs/diag_predictions/
"""
import sys, json
from pathlib import Path
import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

LOCAL = Path(__file__).resolve().parent
sys.path.insert(0, str(LOCAL))
import pipeline as pipe
import model as m
import torch.nn.functional as F

OUT = LOCAL / "outputs" / "diag_predictions"
OUT.mkdir(parents=True, exist_ok=True)

device = "cpu"
N_BINS = 35
MAX_PAIRS = 1500  # Limit for compute time (DDIM-5 is 5x slower than terminal_x0)

# ── 0. Setup ───────────────────────────────────────────────────────────────────
print("Loading data and model ...")
prepared = pipe.prepare_data_b(step=5)
bae = m.build_ae(device)

train_split = m.build_latent_split(bae, prepared["train_trajectory"], device, filter_small_steps=True)
test_split  = m.build_latent_split(bae, prepared["test_trajectory"],  device, filter_small_steps=False)

max_slice = int(max(
    prepared["train_trajectory"]["pair_slice_next_np"].max(),
    prepared["test_trajectory"]["pair_slice_next_np"].max(),
))

condition_mean, condition_std = m.compute_condition_normalization(train_split["c_curr"], train_split["c_next"])
m.set_condition_norm_stats(condition_mean, condition_std)

traj_centers, traj_means = m.compute_traj_scale_profile(
    train_split["z_curr"], train_split["z_next"],
    train_split["slice_curr"], train_split["slice_next"],
    max_slice, n_bins=m.TRAJ_NORM_N_BINS,
)

for sp in [train_split, test_split]:
    prog = sp["slice_curr"].astype(np.float32) / max(float(max_slice), 1.0)
    sp["traj_scale"] = m.lookup_traj_scale_np(prog, traj_centers, traj_means)

_zc, _zn = train_split["z_curr"], train_split["z_next"]
_ts = train_split["traj_scale"].reshape(-1, 1, 1)
delta_mean, delta_scale = m.compute_delta_normalization(_zc, _zc + (_zn - _zc) / _ts)

alpha_stats = m.compute_alpha_normalization(train_split["alpha_curr"], train_split["alpha_next"])
alpha_delta_stats = m.compute_alpha_delta_normalization(train_split["alpha_curr"], train_split["alpha_next"])
norm_stats = {
    "condition_mean": condition_mean, "condition_std": condition_std,
    "delta_mean": delta_mean, "delta_scale": delta_scale,
    "alpha_mean": alpha_stats[0], "alpha_scale": alpha_stats[1],
    "alpha_delta_mean": alpha_delta_stats[0], "alpha_delta_scale": alpha_delta_stats[1],
    "max_slice": max_slice,
    "traj_norm_enabled": True,
    "traj_profile_centers": traj_centers,
    "traj_profile_means": traj_means,
}

unet = m.build_unet_from_cfg(device)
ckpt = m.DDM_STATE_PATH
if ckpt and Path(str(ckpt)).exists():
    unet.load_state_dict(torch.load(str(ckpt), map_location=device))
    print(f"Checkpoint loaded: {Path(str(ckpt)).name[:80]}")
else:
    print("WARNING: No checkpoint found — random weights")
unet.eval()

sampler = m.BaselineSampler_AoA(**m.SAMPLER_CFG)
dm_t = torch.from_numpy(delta_mean).to(device)
ds_t = torch.from_numpy(delta_scale).to(device)
tc_t = torch.from_numpy(traj_centers).to(device)
tm_t = torch.from_numpy(traj_means).to(device)
alpha_mean_t  = torch.from_numpy(np.asarray(norm_stats["alpha_mean"], dtype=np.float32)).view(1,1)
alpha_scale_t = torch.from_numpy(np.asarray(norm_stats["alpha_scale"], dtype=np.float32)).view(1,1)

# ── 1. Collect predictions: terminal_x0 AND ddim_5 ───────────────────────────
print(f"\n[1] Collecting predictions (max {MAX_PAIRS} pairs) ...")

results = {
    "progress":        [],
    "true_phys_l2":    [],
    "true_traj_l2":    [],
    "t1_phys_l2":      [],   # terminal_x0 physical
    "t1_traj_l2":      [],   # terminal_x0 traj-scaled
    "t1_cos":          [],   # cosine terminal_x0 vs true
    "d5_phys_l2":      [],   # ddim_5 physical
    "d5_traj_l2":      [],   # ddim_5 traj-scaled
    "d5_cos":          [],   # cosine ddim_5 vs true
}

loader = m.make_loader(test_split, shuffle=False, batch_size=32, max_slice=max_slice)
n_done = 0

with torch.no_grad():
    for z_curr, z_next, _, _, c, alpha_curr, alpha_next, z_prev_b, ts_b in loader:
        if n_done >= MAX_PAIRS:
            break
        bs = z_curr.shape[0]
        ts_b = ts_b.float().view(bs, *([1]*(z_curr.ndim-1)))

        # True delta
        delta_raw     = (z_next - z_curr).float()            # physical
        delta_raw_traj = delta_raw / ts_b                    # traj-scaled
        true_phys_l2  = delta_raw.flatten(1).norm(dim=1)
        true_traj_l2  = delta_raw_traj.flatten(1).norm(dim=1)

        # Alpha input
        alpha_norm = m.normalize_alpha_tensor(alpha_curr.float(), alpha_mean_t, alpha_scale_t)
        noise = sampler.noise_std_x * torch.randn_like(z_curr)

        # ── terminal_x0 ──
        t_term = torch.full((bs,), sampler.T - 1, dtype=torch.long)
        t1_norm, _ = m.unet_infer_compat(unet, noise, alpha_norm, c.float(),
                                          z_curr.float(), t_term, z_prev=z_prev_b.float())
        t1_traj = m.denormalize_delta(t1_norm.clamp(0,1), dm_t, ds_t)
        t1_phys = t1_traj * ts_b
        t1_phys_l2 = t1_phys.flatten(1).norm(dim=1)
        t1_traj_l2 = t1_traj.flatten(1).norm(dim=1)
        t1_cos = F.cosine_similarity(t1_phys.flatten(1), delta_raw.flatten(1), dim=1, eps=1e-8)

        # ── ddim_5: 5 iterative reverse steps ──
        d5_norm, _ = m._sample_ddim_x0(
            unet, sampler, noise, alpha_norm, c.float(), z_curr.float(), num_steps=5
        )
        d5_traj = m.denormalize_delta(d5_norm.clamp(0,1), dm_t, ds_t)
        d5_phys = d5_traj * ts_b
        d5_phys_l2 = d5_phys.flatten(1).norm(dim=1)
        d5_traj_l2 = d5_traj.flatten(1).norm(dim=1)
        d5_cos = F.cosine_similarity(d5_phys.flatten(1), delta_raw.flatten(1), dim=1, eps=1e-8)

        # Progress
        prog = np.interp(
            ts_b.squeeze(-1).squeeze(-1).cpu().numpy().ravel()[:bs],
            traj_means[::-1].tolist(), traj_centers[::-1].tolist()
        )

        results["progress"].extend(prog.tolist())
        results["true_phys_l2"].extend(true_phys_l2.cpu().numpy().tolist())
        results["true_traj_l2"].extend(true_traj_l2.cpu().numpy().tolist())
        results["t1_phys_l2"].extend(t1_phys_l2.cpu().numpy().tolist())
        results["t1_traj_l2"].extend(t1_traj_l2.cpu().numpy().tolist())
        results["t1_cos"].extend(t1_cos.cpu().numpy().tolist())
        results["d5_phys_l2"].extend(d5_phys_l2.cpu().numpy().tolist())
        results["d5_traj_l2"].extend(d5_traj_l2.cpu().numpy().tolist())
        results["d5_cos"].extend(d5_cos.cpu().numpy().tolist())
        n_done += bs
        if n_done % 200 == 0:
            print(f"  {n_done}/{MAX_PAIRS} pairs ...")

print(f"  Done: {n_done} pairs")
for k in results:
    results[k] = np.array(results[k])

# ── 2. Bin-Statistiken ─────────────────────────────────────────────────────────
prog = results["progress"]
bins = np.linspace(0, 1, N_BINS + 1)
centers = 0.5 * (bins[:-1] + bins[1:])

def bin_mean(arr, valid_mask=None):
    out = np.full(N_BINS, np.nan)
    for k in range(N_BINS):
        m_k = (prog >= bins[k]) & (prog < bins[k+1])
        if valid_mask is not None:
            m_k = m_k & valid_mask
        if m_k.sum() > 2:
            out[k] = float(np.mean(arr[m_k]))
    return out

true_phys  = bin_mean(results["true_phys_l2"])
true_traj  = bin_mean(results["true_traj_l2"])
t1_phys    = bin_mean(results["t1_phys_l2"])
t1_traj    = bin_mean(results["t1_traj_l2"])
t1_cos     = bin_mean(results["t1_cos"])
d5_phys    = bin_mean(results["d5_phys_l2"])
d5_traj    = bin_mean(results["d5_traj_l2"])
d5_cos     = bin_mean(results["d5_cos"])
t1_ratio   = bin_mean(results["t1_phys_l2"] / np.maximum(results["true_phys_l2"], 1e-6),
                      results["true_phys_l2"] > 0.01)
d5_ratio   = bin_mean(results["d5_phys_l2"] / np.maximum(results["true_phys_l2"], 1e-6),
                      results["true_phys_l2"] > 0.01)
v = ~np.isnan(true_phys)

# ── 3. Plots ───────────────────────────────────────────────────────────────────

# Plot A: Physical Magnitude Ratio
fig, axes = plt.subplots(1, 3, figsize=(15, 4))
fig.suptitle("DDIM-5 vs terminal_x0: Magnitude Calibration  [test]", fontsize=11)

ax = axes[0]
ax.plot(centers[v], true_phys[v], 'b-', lw=1.5, label='True ||δ|| physical')
ax.plot(centers[v], t1_phys[v],  'r--', lw=1.5, label='terminal_x0')
ax.plot(centers[v], d5_phys[v],  'g-.',  lw=1.5, label='DDIM-5')
ax.axvline(0.25, color='gray', lw=0.7, ls='--', alpha=0.6, label='25%')
ax.set_xlabel("Normalized Trajectory Position")
ax.set_ylabel("||δ||₂ (physical)")
ax.set_title("Physical Delta L2")
ax.legend(fontsize=8)

ax = axes[1]
ax.axhline(1.0, color='gray', lw=0.8, ls='--', label='Target = 1.0')
ax.plot(centers[v], true_traj[v], 'b-',  lw=1.5, label='True traj-scaled')
ax.plot(centers[v], t1_traj[v],  'r--',  lw=1.5, label='terminal_x0 traj-scaled')
ax.plot(centers[v], d5_traj[v],  'g-.',   lw=1.5, label='DDIM-5 traj-scaled')
ax.axvline(0.25, color='gray', lw=0.7, ls='--', alpha=0.6)
ax.set_xlabel("Normalized Trajectory Position")
ax.set_ylabel("||δ||₂ (traj-normalized)")
ax.set_title("Traj-Normalized Delta L2\n(model should predict ≈ 1.0)")
ax.legend(fontsize=8)

ax = axes[2]
ax.axhline(1.0, color='green', lw=0.8, ls='--', label='Perfect (ratio = 1)')
ax.plot(centers[v], t1_ratio[v], 'r--', lw=1.5, label=f'terminal_x0 (mean={np.nanmean(t1_ratio[v]):.2f}×)')
ax.plot(centers[v], d5_ratio[v], 'g-.',  lw=1.5, label=f'DDIM-5       (mean={np.nanmean(d5_ratio[v]):.2f}×)')
ax.axvline(0.25, color='gray', lw=0.7, ls='--', alpha=0.6)
ax.set_xlabel("Normalized Trajectory Position")
ax.set_ylabel("pred / true  (physical, excl. near-zero)")
ax.set_title("Magnitude Ratio pred/true\n(pairs with true > 0.01 only)")
ax.legend(fontsize=8)
ax.set_ylim(0, 3)

plt.tight_layout()
plt.savefig(OUT / "plot_ddim5_vs_terminal_magnitude.png", dpi=150)
plt.close()
print(f"\n  → plot_ddim5_vs_terminal_magnitude.png")
print(f"     terminal_x0 ratio (excl. near-zero): {np.nanmean(t1_ratio[v]):.3f}×")
print(f"     DDIM-5       ratio (excl. near-zero): {np.nanmean(d5_ratio[v]):.3f}×")

# Plot B: Direction (Cosine Similarity)
fig, axes = plt.subplots(1, 2, figsize=(11, 4))
fig.suptitle("DDIM-5 vs terminal_x0: Direction Quality  [test]", fontsize=11)

ax = axes[0]
ax.plot(centers[v], t1_cos[v], 'r--', lw=1.5, label=f'terminal_x0 (mean={np.nanmean(t1_cos[v]):.3f})')
ax.plot(centers[v], d5_cos[v], 'g-.',  lw=1.5, label=f'DDIM-5       (mean={np.nanmean(d5_cos[v]):.3f})')
ax.axhline(0, color='gray', lw=0.7, ls='--')
ax.axvline(0.25, color='gray', lw=0.7, ls='--', alpha=0.6)
ax.set_xlabel("Normalized Trajectory Position")
ax.set_ylabel("Cosine Similarity (pred, true)")
ax.set_title("Direction Quality over Trajectory")
ax.legend(fontsize=9)

ax = axes[1]
ax.hist(results["t1_cos"], bins=40, alpha=0.6, color='red',   label=f'terminal_x0 (μ={np.mean(results["t1_cos"]):.3f})', density=True)
ax.hist(results["d5_cos"], bins=40, alpha=0.6, color='green', label=f'DDIM-5       (μ={np.mean(results["d5_cos"]):.3f})', density=True)
ax.axvline(0, color='gray', lw=0.7)
ax.set_xlabel("Cosine Similarity")
ax.set_ylabel("Density")
ax.set_title("Distribution of Cosine Similarity")
ax.legend(fontsize=9)

plt.tight_layout()
plt.savefig(OUT / "plot_ddim5_vs_terminal_direction.png", dpi=150)
plt.close()
print(f"  → plot_ddim5_vs_terminal_direction.png")
print(f"     terminal_x0 mean cosine: {np.mean(results['t1_cos']):.4f}")
print(f"     DDIM-5       mean cosine: {np.mean(results['d5_cos']):.4f}")

# ── 4. Summary JSON ────────────────────────────────────────────────────────────
summary = {
    "n_pairs": int(n_done),
    "terminal_x0": {
        "mean_phys_l2":   float(np.mean(results["t1_phys_l2"])),
        "mean_traj_l2":   float(np.mean(results["t1_traj_l2"])),
        "mean_cosine":    float(np.mean(results["t1_cos"])),
        "ratio_excl_nearzero": float(np.nanmean(t1_ratio[v])),
    },
    "ddim_5": {
        "mean_phys_l2":   float(np.mean(results["d5_phys_l2"])),
        "mean_traj_l2":   float(np.mean(results["d5_traj_l2"])),
        "mean_cosine":    float(np.mean(results["d5_cos"])),
        "ratio_excl_nearzero": float(np.nanmean(d5_ratio[v])),
    },
    "true": {
        "mean_phys_l2":   float(np.mean(results["true_phys_l2"])),
        "mean_traj_l2":   float(np.mean(results["true_traj_l2"])),
    },
}
with open(OUT / "ddim5_vs_terminal_summary.json", "w") as f:
    json.dump(summary, f, indent=2)
print(f"  → ddim5_vs_terminal_summary.json")
print(f"\nSummary:")
print(f"  True physical mean:      {summary['true']['mean_phys_l2']:.4f}")
print(f"  terminal_x0 phys mean:   {summary['terminal_x0']['mean_phys_l2']:.4f}  (ratio {summary['terminal_x0']['mean_phys_l2']/summary['true']['mean_phys_l2']:.2f}×)")
print(f"  DDIM-5       phys mean:  {summary['ddim_5']['mean_phys_l2']:.4f}  (ratio {summary['ddim_5']['mean_phys_l2']/summary['true']['mean_phys_l2']:.2f}×)")
print(f"  terminal_x0 cosine:      {summary['terminal_x0']['mean_cosine']:.4f}")
print(f"  DDIM-5       cosine:     {summary['ddim_5']['mean_cosine']:.4f}")
print(f"\nAll outputs in: {OUT}")
