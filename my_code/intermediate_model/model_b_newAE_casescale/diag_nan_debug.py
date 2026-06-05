"""
Debug: Warum NaN-z bei Schritt 2 des chained Rollouts?

Hypothese: NaN kommt nicht vom AE-Decoder (z ausserhalb Bounds),
sondern vom UNet das z_1_pred als Input bekommt und NaN produziert
weil z_1_pred ausserhalb der Trainings-Verteilung liegt.

Tests:
  A. Messe Abstand z_1_pred von Trainings-Verteilung (Mahalanobis / std-Abstand)
  B. Führe UNet-Inference mit z_1_pred aus → produziert UNet selbst NaN?
  C. Führe AE.decode(z_1_pred) aus → produziert Decoder NaN?
  D. Swepe Schritgrösse 0.01–1.0 → bei welcher Grösse tritt NaN auf?

Run: python3 diag_nan_debug.py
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

OUT = LOCAL / "outputs" / "diag_nan"
OUT.mkdir(parents=True, exist_ok=True)

device = "cpu"

# ── Setup ────────────────────────────────────────────────────────────────────
print("Loading ...")
prepared = pipe.prepare_data_b(step=5)
bae = m.build_ae(device)

train_split = m.build_latent_split(bae, prepared["train_trajectory"], device, filter_small_steps=True)
test_traj   = prepared["test_trajectory"]

ms = int(max(
    prepared["train_trajectory"]["pair_slice_next_np"].max(),
    prepared["test_trajectory"]["pair_slice_next_np"].max(),
))
cm, cstd = m.compute_condition_normalization(train_split["c_curr"], train_split["c_next"])
m.set_condition_norm_stats(cm, cstd)
tc, tm = m.compute_traj_scale_profile(
    train_split["z_curr"], train_split["z_next"],
    train_split["slice_curr"], train_split["slice_next"], ms,
)
for sp in [train_split]:
    sp["traj_scale"] = m.lookup_traj_scale_np(
        sp["slice_curr"].astype(np.float32) / ms, tc, tm)
zc, zn = train_split["z_curr"], train_split["z_next"]
ts = train_split["traj_scale"].reshape(-1,1,1)
dm, ds = m.compute_delta_normalization(zc, zc + (zn-zc)/ts)
alpha_s = m.compute_alpha_normalization(train_split["alpha_curr"], train_split["alpha_next"])
alpha_ds = m.compute_alpha_delta_normalization(train_split["alpha_curr"], train_split["alpha_next"])

norm_stats = {
    "condition_mean": cm, "condition_std": cstd,
    "delta_mean": dm, "delta_scale": ds,
    "alpha_mean": alpha_s[0], "alpha_scale": alpha_s[1],
    "alpha_delta_mean": alpha_ds[0], "alpha_delta_scale": alpha_ds[1],
    "max_slice": ms, "traj_norm_enabled": True,
    "traj_profile_centers": tc, "traj_profile_means": tm,
    "use_case_scale_condition": m.USE_CASE_SCALE_CONDITION,
    "case_scale_norm_mean": float(np.mean(train_split["case_scale"])),
    "case_scale_norm_std":  float(np.std(train_split["case_scale"])*4),
    "case_scale_inference_default": float(np.mean(train_split["case_scale"])),
    "case_scale_reg": None,
}
unet = m.build_unet_from_cfg(device)
ckpt = m.DDM_STATE_PATH
if ckpt and Path(str(ckpt)).exists():
    unet.load_state_dict(torch.load(str(ckpt), map_location=device))
    print(f"Checkpoint: {Path(str(ckpt)).name[:60]}")
unet.eval()

sampler = m.BaselineSampler_AoA(**m.SAMPLER_CFG)
dm_t = torch.from_numpy(dm).to(device)
ds_t = torch.from_numpy(ds).to(device)
tc_t = torch.from_numpy(tc).to(device)
tm_t = torch.from_numpy(tm).to(device)
am_t = torch.from_numpy(np.asarray(norm_stats["alpha_mean"], dtype=np.float32)).view(1,1)
as_t = torch.from_numpy(np.asarray(norm_stats["alpha_scale"], dtype=np.float32)).view(1,1)
adm_t = torch.from_numpy(np.asarray(norm_stats["alpha_delta_mean"], dtype=np.float32)).view(1,1)
ads_t = torch.from_numpy(np.asarray(norm_stats["alpha_delta_scale"], dtype=np.float32)).view(1,1)

# Training latent statistics for distribution distance
z_train_flat = zc.reshape(len(zc), -1)  # (N, 96)
z_train_mean = z_train_flat.mean(axis=0)
z_train_std  = z_train_flat.std(axis=0) + 1e-8

print(f"\n[setup] Training latent: mean.mean={z_train_mean.mean():.4f}  std.mean={z_train_std.mean():.4f}")

# ── Test ALL cases to find which ones produce NaN at step 2 ──────────────────
print("\nTesting ALL cases to find which fail at step 2 ...")
failing_cases = []
passing_cases = []
for ci in range(len(test_traj["case_nums_np"])):
    n_steps = len(test_traj["case_rollout_slices_list"][ci]) - 1
    if n_steps < 2:
        continue
    # Quick test: just run step 1 → step 2 silently
    z_ci = m.encode_airfoils(bae, test_traj["case_init_airfoils_np"][ci:ci+1], device)
    cond_ci   = np.asarray(test_traj["case_rollout_conditions_list"][ci], dtype=np.float32)
    slice_ci  = np.asarray(test_traj["case_rollout_slices_list"][ci], dtype=np.int64)
    alpha_ci  = np.asarray(test_traj["case_alpha_np"][ci:ci+1], dtype=np.float32)

    def _quick_step(z_np, s_idx):
        sl_c, sl_n = int(slice_ci[s_idx]), int(slice_ci[s_idx+1])
        prog = float(sl_c)/ms; ts = float(np.interp(prog, tc, tm))
        raw_c = cond_ci[s_idx:s_idx+1].copy()
        raw_c = m.update_deployable_rollout_conditions(raw_c, z_np, bae, device)
        c_in = torch.from_numpy(m.build_condition_inputs(
            raw_c, cond_ci[s_idx+1:s_idx+2],
            np.array([sl_c]), np.array([sl_n]), ms,
            case_scale_np=np.array([m.CASE_SCALE_INFERENCE_DEFAULT]))).float()
        if torch.isnan(c_in).any():
            return None, "c_NaN"
        z_t = torch.from_numpy(z_np).float()
        alph = m.normalize_alpha_tensor(torch.from_numpy(alpha_ci).float(), am_t, as_t)
        noise = sampler.noise_std_x * torch.randn_like(z_t)
        t_term = torch.full((1,), sampler.T-1, dtype=torch.long)
        with torch.no_grad():
            pred_norm, _ = m.unet_infer_compat(unet, noise, alph, c_in, z_t, t_term, z_prev=z_t)
        if torch.isnan(pred_norm).any() or torch.isinf(pred_norm).any():
            return None, "pred_NaN"
        pred_t = m.denormalize_delta(pred_norm.clamp(0,1), dm_t, ds_t)
        pred_p = pred_t * ts
        z_next = (z_t + pred_p).detach().numpy()
        if np.isnan(z_next).any():
            return None, "z_NaN"
        return z_next, "ok"

    z1, s1 = _quick_step(z_ci, 0)
    if z1 is None:
        failing_cases.append((ci, int(test_traj["case_nums_np"][ci]), "step1_"+s1, n_steps))
        continue
    z2, s2 = _quick_step(z1, 1)
    if z2 is None:
        failing_cases.append((ci, int(test_traj["case_nums_np"][ci]), "step2_"+s2, n_steps))
    else:
        passing_cases.append(ci)

print(f"\n  Failing: {len(failing_cases)}/{len(failing_cases)+len(passing_cases)} tested cases")
print(f"  Passing: {len(passing_cases)}")
if failing_cases:
    print(f"  First 5 failing: {failing_cases[:5]}")
else:
    print("  NO cases fail in diagnostic — NaN must come from batch-level rollout interaction!")

# Use first failing case for detailed analysis, or case with most steps if none fail
if failing_cases:
    case_idx = failing_cases[0][0]
    print(f"\n→ Detailed analysis on FAILING case_idx={case_idx}")
else:
    case_idx = max(range(len(test_traj["case_nums_np"])),
                   key=lambda i: len(test_traj["case_rollout_slices_list"][i]))
    print(f"\n→ No failing cases found. Using longest trajectory: case_idx={case_idx}")
z_init = m.encode_airfoils(bae, test_traj["case_init_airfoils_np"][case_idx:case_idx+1], device)
cond_path  = np.asarray(test_traj["case_rollout_conditions_list"][case_idx], dtype=np.float32)
slice_path = np.asarray(test_traj["case_rollout_slices_list"][case_idx], dtype=np.int64)
alpha_init = np.asarray(test_traj["case_alpha_np"][case_idx:case_idx+1], dtype=np.float32)

def run_step(z_curr_np, step_idx, scale=1.0, use_area_update=True):
    """Run one terminal_x0 step. Returns z_next_np, has_nan_unet, has_nan_decode, area_margin_val."""
    z_t = torch.from_numpy(z_curr_np).float()
    sl_c = slice_path[step_idx]; sl_n = slice_path[step_idx+1]
    prog = float(sl_c) / ms
    traj_s = float(np.interp(prog, tc, tm))

    raw_c = cond_path[step_idx:step_idx+1].copy()
    raw_n = cond_path[step_idx+1:step_idx+2].copy()

    # Simulate what rollout_cases does: update area_margin from current z
    area_margin_before = raw_c[0, m.CONDITION_COLUMN_NAMES_FULL.index("area_margin")] if "area_margin" in m.ACTIVE_CONDITION_NAMES else float('nan')
    if use_area_update and "area_margin" in m.ACTIVE_CONDITION_NAMES:
        raw_c = m.update_deployable_rollout_conditions(raw_c, z_curr_np, bae, device)
    area_margin_after = raw_c[0, m.CONDITION_COLUMN_NAMES_FULL.index("area_margin")] if "area_margin" in m.ACTIVE_CONDITION_NAMES else float('nan')

    c = torch.from_numpy(
        m.build_condition_inputs(raw_c, raw_n,
            np.array([sl_c]), np.array([sl_n]), ms,
            case_scale_np=np.array([float(np.mean(train_split["case_scale"]))]))
    ).float()

    alpha_state = torch.from_numpy(alpha_init).float()
    alpha_norm = m.normalize_alpha_tensor(alpha_state, am_t, as_t)
    noise = sampler.noise_std_x * torch.randn_like(z_t)
    t_term = torch.full((1,), sampler.T-1, dtype=torch.long)
    z_prev = z_t.clone()

    with torch.no_grad():
        pred_norm, _ = m.unet_infer_compat(unet, noise, alpha_norm, c, z_t, t_term, z_prev=z_prev)

    has_nan_c = bool(torch.isnan(c).any() or torch.isinf(c).any())
    has_nan_unet = bool(torch.isnan(pred_norm).any())
    has_inf_unet = bool(torch.isinf(pred_norm).any())
    pred_traj = m.denormalize_delta(pred_norm.clamp(0,1), dm_t, ds_t)
    pred_phys = pred_traj * traj_s * scale
    z_next = z_t + pred_phys
    has_nan_z = bool(torch.isnan(z_next).any())

    try:
        xy = m.decode_latents(bae, z_next.detach().numpy(), device)
        has_nan_decode = bool(np.isnan(xy).any())
    except Exception:
        has_nan_decode = True

    print(f"    area_margin: {area_margin_before:.4f} → {area_margin_after:.4f} "
          f"  c_NaN={has_nan_c}  UNet_NaN={has_nan_unet}  UNet_Inf={has_inf_unet}"
          f"  z_NaN={has_nan_z}  AE_NaN={has_nan_decode}")

    return z_next.detach().numpy(), has_nan_unet or has_nan_c, has_nan_decode, pred_phys.norm().item(), traj_s

# ── TEST A & B & C: per step ───────────────────────────────────────────────────
print("\n[Tests A+B+C] Step-by-step NaN analysis ...")
results = []
z_curr = z_init.copy()
for step_i in range(min(3, len(slice_path)-1)):
    z_flat = z_curr.reshape(-1)
    z_std_dist = float(np.max(np.abs((z_flat - z_train_mean) / z_train_std)))
    z_l2_from_mean = float(np.linalg.norm(z_flat - z_train_mean))
    z_l2_from_train_nearest = float(np.min(np.linalg.norm(z_train_flat - z_flat, axis=1)))

    z_next, nan_unet, nan_decode, step_norm, ts = run_step(z_curr, step_i, use_area_update=True)

    row = {
        "step": step_i,
        "z_max_std_dist": round(z_std_dist, 3),
        "z_l2_from_train_mean": round(z_l2_from_mean, 4),
        "z_l2_nearest_train": round(z_l2_from_train_nearest, 4),
        "step_norm_physical": round(step_norm, 5),
        "traj_scale": round(ts, 5),
        "nan_in_unet_output": nan_unet,
        "nan_in_ae_decode": nan_decode,
    }
    results.append(row)
    print(f"  Step {step_i}: max_std_dist={z_std_dist:.2f}  l2_to_nearest={z_l2_from_train_nearest:.4f}  "
          f"step_norm={step_norm:.4f}  UNet_NaN={nan_unet}  AE_NaN={nan_decode}")
    z_curr = z_next

# ── TEST D: Step size sweep ───────────────────────────────────────────────────
print("\n[Test D] Step-size sweep: at which scale does NaN appear?")
z_step0 = z_init.copy()
z_step1_true = None
scale_results = []
for scale in [0.01, 0.05, 0.1, 0.2, 0.3, 0.5, 0.7, 1.0, 1.5, 2.0]:
    # Step 1 with this scale
    z_1, _, _, sn, _ = run_step(z_step0, 0, scale=scale)
    # Step 2 with resulting z_1
    _, nan_u2, nan_d2, _, _ = run_step(z_1, 1, scale=1.0)
    # Distance of z_1 from training
    z1_flat = z_1.reshape(-1)
    dist = float(np.linalg.norm(z1_flat - z_train_mean))
    nan_step2 = nan_u2 or nan_d2
    scale_results.append({"scale": scale, "step1_norm": round(sn, 5),
                           "z1_l2_from_mean": round(dist,4), "nan_at_step2": nan_step2})
    print(f"  scale={scale:.2f}: step_norm={sn:.4f}  z1_dist={dist:.4f}  NaN@step2={nan_step2}")

# ── Summary Plot ──────────────────────────────────────────────────────────────
fig, axes = plt.subplots(1, 2, figsize=(12, 4))
fig.suptitle("NaN-z Debug: Why Step 2 Fails", fontsize=11)

ax = axes[0]
scales = [r["scale"] for r in scale_results]
dists  = [r["z1_l2_from_mean"] for r in scale_results]
nans   = [r["nan_at_step2"] for r in scale_results]
colors = ["red" if n else "green" for n in nans]
ax.bar(range(len(scales)), dists, color=colors, alpha=0.7)
ax.set_xticks(range(len(scales)))
ax.set_xticklabels([f"{s:.2f}" for s in scales], rotation=45)
ax.set_xlabel("Step 1 scale factor")
ax.set_ylabel("||z_1_pred - z_train_mean|| (L2)")
ax.set_title("Distance from training mean after Step 1\n(red=NaN at step 2, green=OK)")
# Threshold line
thresh_scales = [r["scale"] for r in scale_results if not r["nan_at_step2"]]
if thresh_scales:
    ax.axhline(max([r["z1_l2_from_mean"] for r in scale_results if not r["nan_at_step2"]]),
               color="orange", lw=1.5, ls="--", label="max OK dist")
    ax.legend(fontsize=9)

ax = axes[1]
step_labels = [f"Step {r['step']}" for r in results]
dists_per_step = [r["z_l2_from_train_mean"] for r in results]
nan_per_step   = [r["nan_in_unet_output"] or r["nan_in_ae_decode"] for r in results]
colors2 = ["red" if n else "steelblue" for n in nan_per_step]
ax.bar(step_labels, dists_per_step, color=colors2, alpha=0.8)
ax.set_xlabel("Rollout Step")
ax.set_ylabel("||z_curr - z_train_mean||")
ax.set_title("z_curr distance from training mean\n(red=NaN occurred)")
for i, (l, d) in enumerate(zip(step_labels, dists_per_step)):
    ax.text(i, d+0.001, f"{d:.3f}", ha="center", fontsize=9)

plt.tight_layout()
plt.savefig(OUT / "nan_debug.png", dpi=150)
plt.close()

# ── Save JSON ──────────────────────────────────────────────────────────────────
summary = {
    "hypothesis": "NaN at step 2 due to distribution shift of z_1_pred",
    "per_step": results,
    "scale_sweep": scale_results,
    "verdict": {
        "nan_from_unet": any(r["nan_in_unet_output"] for r in results),
        "nan_from_ae_decode": any(r["nan_in_ae_decode"] for r in results),
        "threshold_scale_no_nan": max([r["scale"] for r in scale_results if not r["nan_at_step2"]], default=None),
        "threshold_l2_no_nan": max([r["z1_l2_from_mean"] for r in scale_results if not r["nan_at_step2"]], default=None),
    }
}
with open(OUT / "nan_debug.json", "w") as f:
    json.dump(summary, f, indent=2)
print(f"\nOutputs: {OUT}")
print(f"Verdict: NaN from UNet={summary['verdict']['nan_from_unet']}  "
      f"NaN from AE={summary['verdict']['nan_from_ae_decode']}")
print(f"Max scale without NaN: {summary['verdict']['threshold_scale_no_nan']}")
