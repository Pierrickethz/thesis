"""
Diagnostics Pipeline: Model-Vorhersage-Qualität nach traj_norm

Drei Analysen:
  1. Pred vs True δ-Magnitude über Trajektorie-Position
     (Hauptfrage: Ist die 4-5× Überschätzung gleichmässig oder phase-spezifisch?)
  2. Rollout-Akkumulation
     (Supervisor-Wunsch: z_k - z_0 über Schritte + JSON mit Delta-Grössen)
  3. Magnitude-Fehler vs Case-Lengthscale
     (Korreliert die Überschätzung mit der Case-spezifischen Schrittgrösse?)

Run: python3 diag_predictions.py
Output: outputs/diag_predictions/
"""
import sys, json, os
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

OUT = LOCAL / "outputs" / "diag_predictions"
OUT.mkdir(parents=True, exist_ok=True)

device = "cpu"
N_BINS = 40

# ── 0. Daten + Modell laden ────────────────────────────────────────────────────
print("Lade Daten ...")
prepared = pipe.prepare_data_b(step=5)
bae = m.build_ae(device)

train_split = m.build_latent_split(bae, prepared["train_trajectory"], device, filter_small_steps=True)
val_split   = m.build_latent_split(bae, prepared["val_trajectory"],   device, filter_small_steps=False)
test_split  = m.build_latent_split(bae, prepared["test_trajectory"],  device, filter_small_steps=False)

max_slice = int(max(
    prepared["train_trajectory"].get("pair_slice_next_np", [1]).max(),
    prepared["val_trajectory"].get("pair_slice_next_np", [1]).max(),
    prepared["test_trajectory"].get("pair_slice_next_np", [1]).max(),
))

# Condition normalization
condition_mean, condition_std = m.compute_condition_normalization(train_split["c_curr"], train_split["c_next"])
m.set_condition_norm_stats(condition_mean, condition_std)

# Trajectory normalization profile
traj_centers, traj_means = m.compute_traj_scale_profile(
    train_split["z_curr"], train_split["z_next"],
    train_split["slice_curr"], train_split["slice_next"],
    max_slice, n_bins=m.TRAJ_NORM_N_BINS,
)
print(f"Traj profile: {traj_means.min():.4f} → {traj_means.max():.4f} (ratio {traj_means.max()/traj_means.min():.1f}×)")

# Apply traj_scale to splits
for sp in [train_split, val_split, test_split]:
    prog = sp["slice_curr"].astype(np.float32) / max(float(max_slice), 1.0)
    sp["traj_scale"] = m.lookup_traj_scale_np(prog, traj_centers, traj_means)

# Delta normalization on traj-scaled data
_zc, _zn = train_split["z_curr"], train_split["z_next"]
_ts = train_split["traj_scale"].reshape(-1, 1, 1)
_delta_scaled = (_zn - _zc) / _ts
delta_mean, delta_scale = m.compute_delta_normalization(_zc, _zc + _delta_scaled)

norm_stats = {
    "condition_mean": condition_mean, "condition_std": condition_std,
    "delta_mean": delta_mean, "delta_scale": delta_scale,
    "alpha_mean": m.compute_alpha_normalization(train_split["alpha_curr"], train_split["alpha_next"])[0],
    "alpha_scale": m.compute_alpha_normalization(train_split["alpha_curr"], train_split["alpha_next"])[1],
    "alpha_delta_mean": m.compute_alpha_delta_normalization(train_split["alpha_curr"], train_split["alpha_next"])[0],
    "alpha_delta_scale": m.compute_alpha_delta_normalization(train_split["alpha_curr"], train_split["alpha_next"])[1],
    "max_slice": max_slice,
    "traj_norm_enabled": True,
    "traj_profile_centers": traj_centers,
    "traj_profile_means": traj_means,
}

# UNet laden
unet = m.build_unet_from_cfg(device)
if not m.DDM_STATE_PATH or not Path(str(m.DDM_STATE_PATH)).exists():
    print(f"WARNUNG: Kein DDM-Checkpoint gefunden unter {m.DDM_STATE_PATH}")
    print("Starte mit zufälligen Gewichten (nur für Struktur-Test).")
else:
    unet.load_state_dict(torch.load(str(m.DDM_STATE_PATH), map_location=device))
    print(f"DDM Checkpoint geladen: {m.DDM_STATE_PATH}")
unet.eval()

sampler = m.BaselineSampler_AoA(**m.SAMPLER_CFG)
dm_t = torch.from_numpy(delta_mean).to(device)
ds_t = torch.from_numpy(delta_scale).to(device)
tc_t = torch.from_numpy(traj_centers).to(device)
tm_t = torch.from_numpy(traj_means).to(device)

# ── 1. Pred vs True Magnitude über Trajektorie-Position ───────────────────────
print("\n[1] Pred vs True Magnitude über Trajektorie-Position ...")

def predict_batch(split, max_n=2000):
    """Für jeden Pair: Modell einmal bei t=T-1 (terminal_x0) aufrufen."""
    loader = m.make_loader(split, shuffle=False, batch_size=64, max_slice=max_slice)
    true_l2_list, pred_l2_list, true_traj_l2_list, pred_traj_l2_list, progress_list = [], [], [], [], []
    n_done = 0
    with torch.no_grad():
        for z_curr, z_next, _, _, c, alpha_curr, alpha_next, z_prev_b, ts_b in loader:
            if n_done >= max_n:
                break
            bs = z_curr.shape[0]
            ts_b = ts_b.float().view(bs, *([1]*(z_curr.ndim-1)))
            # True physical delta
            delta_raw = z_next - z_curr                          # physical
            delta_raw_traj = delta_raw / ts_b                    # traj-scaled
            # Normalize to model space
            delta_norm = m.normalize_delta(delta_raw_traj, dm_t, ds_t)
            # Predict: single terminal_x0 call
            terminal_t = torch.full((bs,), sampler.T - 1, dtype=torch.long)
            noise = m.sampler.noise_std_x * torch.randn_like(z_curr)
            alpha_curr_norm = m.normalize_alpha_tensor(
                alpha_curr.float(),
                torch.from_numpy(np.asarray(norm_stats["alpha_mean"], dtype=np.float32)).view(1,1),
                torch.from_numpy(np.asarray(norm_stats["alpha_scale"], dtype=np.float32)).view(1,1),
            )
            pred_traj_norm, _ = m.unet_infer_compat(
                unet, noise, alpha_curr_norm, c.float(), z_curr.float(), terminal_t, z_prev=z_prev_b.float()
            )
            pred_traj_raw = m.denormalize_delta(pred_traj_norm.clamp(0,1), dm_t, ds_t)
            # Physical pred delta = traj-scaled × traj_scale
            pred_raw = pred_traj_raw * ts_b
            # L2s
            true_l2_list.append(delta_raw.flatten(1).norm(dim=1).cpu().numpy())
            pred_l2_list.append(pred_raw.flatten(1).norm(dim=1).cpu().numpy())
            true_traj_l2_list.append(delta_raw_traj.flatten(1).norm(dim=1).cpu().numpy())
            pred_traj_l2_list.append(pred_traj_raw.flatten(1).norm(dim=1).cpu().numpy())
            # Progress (from slice_curr encoded in c via condition normalization)
            # Use ts_b as proxy: traj_scale ≈ profile(progress)
            # Reconstruct progress from traj_scale via nearest-bin lookup
            ts_np = ts_b.squeeze().numpy()
            prog = np.interp(ts_np, traj_means[::-1], traj_centers[::-1])  # reverse (means decrease)
            progress_list.append(prog)
            n_done += bs
    return (np.concatenate(true_l2_list), np.concatenate(pred_l2_list),
            np.concatenate(true_traj_l2_list), np.concatenate(pred_traj_l2_list),
            np.concatenate(progress_list))

for split_name, split in [("test", test_split), ("train", train_split)]:
    print(f"  Prediziere {split_name} ...")
    true_l2, pred_l2, true_traj, pred_traj, progress = predict_batch(split, max_n=3000)

    bins = np.linspace(0, 1, N_BINS + 1)
    centers = 0.5 * (bins[:-1] + bins[1:])
    bin_true_mean, bin_pred_mean = np.full(N_BINS, np.nan), np.full(N_BINS, np.nan)
    bin_true_traj, bin_pred_traj = np.full(N_BINS, np.nan), np.full(N_BINS, np.nan)
    bin_ratio = np.full(N_BINS, np.nan)

    for k in range(N_BINS):
        mask = (progress >= bins[k]) & (progress < bins[k+1])
        if mask.sum() > 2:
            bin_true_mean[k] = np.mean(true_l2[mask])
            bin_pred_mean[k] = np.mean(pred_l2[mask])
            bin_true_traj[k] = np.mean(true_traj[mask])
            bin_pred_traj[k] = np.mean(pred_traj[mask])
            bin_ratio[k] = np.mean(pred_l2[mask]) / max(np.mean(true_l2[mask]), 1e-9)

    valid = ~np.isnan(bin_true_mean)

    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    fig.suptitle(f"Pred vs True δ-Magnitude über Trajektorie  [{split_name}]", fontsize=11)

    # Plot 1: Physical magnitude
    ax = axes[0]
    ax.plot(centers[valid], bin_true_mean[valid], 'b-', lw=1.5, label='True ||δ|| (physical)')
    ax.plot(centers[valid], bin_pred_mean[valid], 'r--', lw=1.5, label='Pred ||δ|| (physical)')
    ax.axvline(0.25, color='gray', lw=0.8, ls='--', alpha=0.6)
    ax.set_xlabel("Normalisierte Trajektorie-Position")
    ax.set_ylabel("||δ||₂ (physical)")
    ax.set_title("Physical Delta L2")
    ax.legend(fontsize=8)

    # Plot 2: Traj-normalized magnitude (should be ~1.0)
    ax = axes[1]
    ax.plot(centers[valid], bin_true_traj[valid], 'b-', lw=1.5, label='True traj-scaled (target=1.0)')
    ax.plot(centers[valid], bin_pred_traj[valid], 'r--', lw=1.5, label='Pred traj-scaled')
    ax.axhline(1.0, color='gray', lw=0.8, ls='--', alpha=0.7, label='Target=1.0')
    ax.axvline(0.25, color='gray', lw=0.8, ls='--', alpha=0.6)
    ax.set_xlabel("Normalisierte Trajektorie-Position")
    ax.set_ylabel("||δ||₂ (traj-normalized)")
    ax.set_title("Traj-Normalized Delta L2\n(Modell sollte ~1.0 predizieren)")
    ax.legend(fontsize=8)

    # Plot 3: Ratio pred/true (physical)
    ax = axes[2]
    ax.plot(centers[valid], bin_ratio[valid], 'k-', lw=1.5)
    ax.axhline(1.0, color='green', lw=1, ls='--', label='Perfect (ratio=1)')
    ax.axvline(0.25, color='gray', lw=0.8, ls='--', alpha=0.6)
    ax.set_xlabel("Normalisierte Trajektorie-Position")
    ax.set_ylabel("pred / true (physical)")
    ax.set_title(f"Magnitude Ratio pred/true\nGlobal: {np.mean(pred_l2/np.maximum(true_l2,1e-9)):.2f}×")
    ax.legend(fontsize=8)
    ax.set_ylim(0, min(np.nanpercentile(bin_ratio[valid], 95) * 1.5, 20))

    plt.tight_layout()
    plt.savefig(OUT / f"plot1_pred_vs_true_magnitude_{split_name}.png", dpi=150)
    plt.close()
    print(f"  → plot1_pred_vs_true_magnitude_{split_name}.png")
    print(f"     Physical ratio global: {np.mean(pred_l2/np.maximum(true_l2,1e-9)):.2f}×")
    print(f"     Traj-norm pred mean:   {np.mean(pred_traj):.3f} (target: 1.0)")

    # ── 3. Magnitude-Fehler vs Case-Lengthscale ──────────────────────────────
    case_nums = split["case_nums"]
    unique_cases = np.unique(case_nums)
    case_true_scale, case_ratio = [], []
    for c in unique_cases:
        mask = case_nums == c
        if mask.sum() < 2:
            continue
        case_true_scale.append(np.mean(true_l2[mask[:len(true_l2)]]))
        case_ratio.append(np.mean(pred_l2[mask[:len(pred_l2)]] / np.maximum(true_l2[mask[:len(true_l2)]], 1e-9)))

    case_true_scale = np.array(case_true_scale)
    case_ratio = np.array(case_ratio)

    fig, ax = plt.subplots(figsize=(7, 5))
    ax.scatter(case_true_scale, case_ratio, alpha=0.5, s=20, color='steelblue')
    # Trend line
    z = np.polyfit(case_true_scale, case_ratio, 1)
    xfit = np.linspace(case_true_scale.min(), case_true_scale.max(), 100)
    ax.plot(xfit, np.polyval(z, xfit), 'r-', lw=1.5, label=f'Trend (slope={z[0]:.1f})')
    ax.axhline(1.0, color='green', lw=0.8, ls='--', label='Perfect ratio=1')
    ax.set_xlabel("Case mean true ||δ|| (Lengthscale)")
    ax.set_ylabel("Case mean pred/true ratio")
    ax.set_title(f"Magnitude-Fehler vs Case-Lengthscale  [{split_name}]")
    ax.legend(fontsize=9)
    corr = float(np.corrcoef(case_true_scale, case_ratio)[0, 1])
    ax.text(0.05, 0.95, f"Pearson r = {corr:.3f}", transform=ax.transAxes, va='top', fontsize=10)
    plt.tight_layout()
    plt.savefig(OUT / f"plot3_ratio_vs_lengthscale_{split_name}.png", dpi=150)
    plt.close()
    print(f"  → plot3_ratio_vs_lengthscale_{split_name}.png  (corr={corr:.3f})")


# ── 2. Rollout-Akkumulation ────────────────────────────────────────────────────
print("\n[2] Rollout-Akkumulation (Supervisor-Request) ...")

# Wähle 5 repräsentative Test-Cases
test_traj = prepared["test_trajectory"]
case_nums_rollout = np.asarray(test_traj["case_nums_np"])
selected_cases = case_nums_rollout[:5]  # erste 5 Cases

rollout_data = {}

for case_idx, case_num in enumerate(selected_cases):
    case_mask = case_nums_rollout == int(case_num)
    if not np.any(case_mask):
        continue

    case_pos = int(np.where(case_mask)[0][0])
    z_init_np = test_traj["case_init_airfoils_np"][case_pos:case_pos+1]
    z_final_np = test_traj["case_final_airfoils_np"][case_pos:case_pos+1]
    rollout_slices = test_traj["case_rollout_slices_list"][case_pos]
    rollout_conds  = test_traj["case_rollout_conditions_list"][case_pos]
    alpha_init = test_traj["case_alpha_np"][case_pos:case_pos+1]

    z_init = m.encode_airfoils(bae, z_init_np, device=device)
    z_final = m.encode_airfoils(bae, z_final_np, device=device)

    n_steps = len(rollout_slices) - 1
    z_curr_np = z_init.copy()
    z_prev_np = z_init.copy()

    step_records = []
    accumulated_drift = [0.0]  # ||z_k - z_0||

    with torch.no_grad():
        for step_i in range(n_steps):
            slice_curr = int(rollout_slices[step_i])
            slice_next = int(rollout_slices[step_i + 1])
            progress = float(slice_curr) / max(float(max_slice), 1.0)

            # Build condition
            raw_curr = rollout_conds[step_i:step_i+1]
            raw_next = rollout_conds[step_i+1:step_i+2]
            c_in = m.build_condition_inputs(
                raw_curr, raw_next,
                np.array([slice_curr]), np.array([slice_next]),
                max_slice=max_slice,
            )
            c_t = torch.from_numpy(c_in).float()
            z_t = torch.from_numpy(z_curr_np).float()
            zp_t = torch.from_numpy(z_prev_np).float()
            a_t  = torch.tensor(alpha_init, dtype=torch.float32)
            alpha_mean_t = torch.from_numpy(np.asarray(norm_stats["alpha_mean"], dtype=np.float32)).view(1,1)
            alpha_scale_t = torch.from_numpy(np.asarray(norm_stats["alpha_scale"], dtype=np.float32)).view(1,1)
            alpha_norm = m.normalize_alpha_tensor(a_t, alpha_mean_t, alpha_scale_t)

            # terminal_x0 call
            noise = sampler.noise_std_x * torch.randn_like(z_t)
            terminal_t = torch.full((1,), sampler.T - 1, dtype=torch.long)
            pred_traj_norm, _ = m.unet_infer_compat(unet, noise, alpha_norm, c_t, z_t, terminal_t, z_prev=zp_t)

            # Denormalize + unscale
            pred_traj_raw = m.denormalize_delta(pred_traj_norm.clamp(0,1), dm_t, ds_t)
            ts_val = float(np.interp(progress, traj_centers, traj_means))
            pred_raw = pred_traj_raw * ts_val

            # Clip
            pred_l2_val = float(pred_raw.flatten(1).norm(dim=1).item())
            if m.ROLLOUT_DELTA_CLIP > 0 and pred_l2_val > m.ROLLOUT_DELTA_CLIP:
                pred_raw = pred_raw * (m.ROLLOUT_DELTA_CLIP / pred_l2_val)
                pred_l2_val = m.ROLLOUT_DELTA_CLIP

            z_next_np = z_curr_np + pred_raw.numpy()

            # True delta
            # Find the true z_next if available
            true_l2_val = float(np.nan)

            drift = float(np.linalg.norm((z_next_np - z_init).reshape(-1)))
            accumulated_drift.append(drift)

            step_records.append({
                "step": step_i,
                "slice_curr": slice_curr,
                "slice_next": slice_next,
                "progress": round(progress, 4),
                "traj_scale": round(ts_val, 5),
                "pred_physical_l2": round(pred_l2_val, 5),
                "pred_traj_l2": round(float(pred_traj_raw.flatten(1).norm(dim=1).item()), 5),
                "accumulated_drift": round(drift, 5),
            })

            z_prev_np = z_curr_np.copy()
            z_curr_np = z_next_np

    # Distance to true final
    dist_to_final = float(np.linalg.norm((z_curr_np - z_final).reshape(-1)))

    rollout_data[int(case_num)] = {
        "n_steps": n_steps,
        "final_drift": round(float(accumulated_drift[-1]), 5),
        "dist_to_true_final": round(dist_to_final, 5),
        "steps": step_records,
    }
    print(f"  Case {case_num}: {n_steps} steps, final drift={accumulated_drift[-1]:.3f}, dist_to_final={dist_to_final:.4f}")

# Rollout JSON speichern
with open(OUT / "rollout_accumulation.json", "w") as f:
    json.dump(rollout_data, f, indent=2)
print(f"  → rollout_accumulation.json")

# Rollout Accumulation Plot
fig, axes = plt.subplots(1, 2, figsize=(12, 5))
fig.suptitle("Rollout Akkumulation: z_k - z_0 über Schritte", fontsize=11)

ax = axes[0]
for case_num, data in rollout_data.items():
    drifts = [0.0] + [s["accumulated_drift"] for s in data["steps"]]
    steps  = list(range(len(drifts)))
    ax.plot(steps, drifts, marker='o', markersize=3, label=f"Case {case_num}")
ax.set_xlabel("Rollout-Schritt")
ax.set_ylabel("||z_k - z_0||₂ (akkumulierte Drift)")
ax.set_title("Latente Drift vom Startpunkt")
ax.legend(fontsize=8)

ax = axes[1]
for case_num, data in rollout_data.items():
    pred_l2s = [s["pred_physical_l2"] for s in data["steps"]]
    progs    = [s["progress"] for s in data["steps"]]
    ax.plot(progs, pred_l2s, marker='o', markersize=3, label=f"Case {case_num}")
xp = np.linspace(0, 1, 50)
ax.plot(xp, np.interp(xp, traj_centers, traj_means), 'k--', lw=2, label='Expected (traj profile)')
ax.set_xlabel("Normalisierte Trajektorie-Position")
ax.set_ylabel("Pred ||δ||₂ (physical, nach clip)")
ax.set_title("Vorhergesagte Schrittgrösse vs. Profil")
ax.legend(fontsize=8)

plt.tight_layout()
plt.savefig(OUT / "plot2_rollout_accumulation.png", dpi=150)
plt.close()
print(f"  → plot2_rollout_accumulation.png")

print(f"\nAlle Outputs in: {OUT}")
