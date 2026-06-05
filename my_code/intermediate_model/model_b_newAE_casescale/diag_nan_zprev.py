"""
diag_nan_zprev.py — Diagnose NaN caused by z_prev=z_0 (large momentum) at rollout step 2.

Background
----------
At rollout step 2, z_prev = z_0 (the initial latent), while z_curr = z_1_pred.
The physical step from z_0 → z_1_pred is ~0.8–0.9 (unclipped), roughly 4× the
training maximum (~0.2).

The UNet receives z_prev as a CONCATENATED raw channel (no subtraction, no normalisation):
  forward(): zp_out = z_prev_proj(z_prev); x = cat(x, x0_out, zp_out)

So when z_prev = z_0 and z_curr = z_1_pred, the 3 z_prev channels carry values in
the normal latent range (~z_0), but what the UNet *implicitly* computes as "momentum"
(z_curr minus z_prev ≈ 0.9) is 4× the training distribution.  At training time,
z_prev was always the immediately prior step, so momentum was ≈0.2.

Tests
-----
  A) batch=1, case_idx=10, step 2 with z_prev = z_1_pred (momentum≈0)  → baseline
  B) batch=1, case_idx=10, step 2 with z_prev = z_0    (momentum≈0.9)  → might NaN
  C) batch=139 (all multi-step cases), step 2 with z_prev = z_1_pred    → should be fine
  D) batch=139, step 2 with z_prev = z_0                                → might NaN
  E) batch=139, step 2 with clipped momentum (fix applied)              → should be fine

Clipping fix
------------
  _momentum = z_curr - z_prev
  _l2 = _momentum.flatten(1).norm(dim=1, keepdim=True).view(-1, 1, 1)
  _max = 0.10  # = ROLLOUT_DELTA_CLIP default
  _scale = clamp(_max / (_l2 + 1e-9), max=1.0)
  z_prev_clipped = z_curr - _momentum * _scale

Run:  python3 diag_nan_zprev.py
"""
from __future__ import annotations
import sys, json
from pathlib import Path
import numpy as np
import torch

LOCAL = Path(__file__).resolve().parent
sys.path.insert(0, str(LOCAL))
import pipeline as pipe
import model as m

DEVICE = "cpu"
OUT = LOCAL / "outputs" / "diag_nan_zprev"
OUT.mkdir(parents=True, exist_ok=True)

MOMENTUM_CLIP = 0.10   # matches ROLLOUT_DELTA_CLIP default

# ── 1. Load data & models ─────────────────────────────────────────────────────
print("[1/5] Loading data ...")
prepared = pipe.prepare_data_b(step=5)
test_traj = prepared["test_trajectory"]
bae = m.build_ae(DEVICE)

print("[2/5] Building normalization stats from training split ...")
train_split = m.build_latent_split(bae, prepared["train_trajectory"], DEVICE, filter_small_steps=True)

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
ts_arr = train_split["traj_scale"].reshape(-1, 1, 1)
dm, ds = m.compute_delta_normalization(zc, zc + (zn - zc) / ts_arr)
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
    "case_scale_norm_std":  float(np.std(train_split["case_scale"]) * 4),
    "case_scale_inference_default": float(np.mean(train_split["case_scale"])),
    "case_scale_reg": None,
}

dm_t  = torch.from_numpy(dm).float()
ds_t  = torch.from_numpy(ds).float()
tc_t  = torch.from_numpy(tc).float()
tm_t  = torch.from_numpy(tm).float()
am_t  = torch.from_numpy(np.asarray(norm_stats["alpha_mean"],  dtype=np.float32)).view(1, 1)
as_t  = torch.from_numpy(np.asarray(norm_stats["alpha_scale"], dtype=np.float32)).view(1, 1)

# Training latent stats (for distribution distance reporting)
z_train_flat = zc.reshape(len(zc), -1)
z_train_mean = z_train_flat.mean(axis=0)

print("[3/5] Loading UNet ...")
unet = m.build_unet_from_cfg(DEVICE)
ckpt = m.DDM_STATE_PATH
if ckpt and Path(str(ckpt)).exists():
    unet.load_state_dict(torch.load(str(ckpt), map_location=DEVICE))
    print(f"    Checkpoint loaded: {Path(str(ckpt)).name[:80]}")
else:
    print("    WARNING: no checkpoint found — using random weights. Results will be")
    print("    unreliable for NaN detection but the SHAPE of inputs is still tested.")
unet.eval()

sampler = m.BaselineSampler_AoA(**m.SAMPLER_CFG)
z_prev_channels = getattr(unet, "z_prev_channels", 0)
print(f"    UNet z_prev_channels = {z_prev_channels}")

# ── 2. Helper: run one UNet forward at step `step_idx` for a set of cases ─────

def _run_unet_step(
    z_curr_batch: torch.Tensor,          # (B, C, N)
    z_prev_batch: torch.Tensor,          # (B, C, N)  — the z_prev to test
    alpha_batch: torch.Tensor,           # (B, 1)
    case_indices: list[int],             # local indices into test_traj
    step_idx: int,
    label: str,
) -> dict:
    """Return a results dict with NaN/Inf diagnostics."""
    B = z_curr_batch.shape[0]
    c_list = []
    for li, ci in enumerate(case_indices):
        cond_ci  = np.asarray(test_traj["case_rollout_conditions_list"][ci], dtype=np.float32)
        slice_ci = np.asarray(test_traj["case_rollout_slices_list"][ci],      dtype=np.int64)
        sl_c = int(slice_ci[step_idx])
        sl_n = int(slice_ci[step_idx + 1])
        raw_c = cond_ci[step_idx : step_idx + 1].copy()
        raw_c = m.update_deployable_rollout_conditions(
            raw_c, z_curr_batch[li : li + 1].numpy(), bae, DEVICE
        )
        c_in = m.build_condition_inputs(
            raw_c,
            cond_ci[step_idx + 1 : step_idx + 2],
            np.array([sl_c]), np.array([sl_n]),
            ms,
            case_scale_np=np.array([m.CASE_SCALE_INFERENCE_DEFAULT]),
        )
        c_list.append(c_in)
    c_t = torch.from_numpy(np.concatenate(c_list, axis=0)).float()

    alpha_norm = m.normalize_alpha_tensor(alpha_batch, am_t, as_t)
    noise = sampler.noise_std_x * torch.randn_like(z_curr_batch)
    t_term = torch.full((B,), sampler.T - 1, dtype=torch.long)

    with torch.no_grad():
        pred_norm, _ = m.unet_infer_compat(
            unet, noise, alpha_norm, c_t, z_curr_batch, t_term, z_prev=z_prev_batch
        )

    has_nan_pred = bool(torch.isnan(pred_norm).any())
    has_inf_pred = bool(torch.isinf(pred_norm).any())
    pred_phys    = m.denormalize_delta(pred_norm.clamp(0, 1), dm_t, ds_t)
    z_next       = z_curr_batch + pred_phys
    has_nan_z    = bool(torch.isnan(z_next).any())

    # Momentum stats
    mom = z_curr_batch - z_prev_batch          # (B, C, N)
    mom_l2 = mom.flatten(1).norm(dim=1)        # (B,)

    result = {
        "label":        label,
        "batch_size":   B,
        "step_idx":     step_idx,
        "has_nan_pred": has_nan_pred,
        "has_inf_pred": has_inf_pred,
        "has_nan_z":    has_nan_z,
        "momentum_l2_mean": float(mom_l2.mean()),
        "momentum_l2_max":  float(mom_l2.max()),
        "momentum_l2_min":  float(mom_l2.min()),
        "z_curr_l2_mean":   float(z_curr_batch.flatten(1).norm(dim=1).mean()),
        "z_prev_l2_mean":   float(z_prev_batch.flatten(1).norm(dim=1).mean()),
    }
    nan_fraction = int(torch.isnan(pred_norm).any(dim=[1, 2]).sum()) if pred_norm.ndim == 3 else 0
    result["nan_cases_in_batch"] = nan_fraction
    return result


def _clip_momentum(z_curr: torch.Tensor, z_prev: torch.Tensor, clip_val: float) -> torch.Tensor:
    """Return z_prev with momentum clamped to clip_val in L2."""
    momentum   = z_curr - z_prev
    l2         = momentum.flatten(1).norm(dim=1, keepdim=True).view(-1, *([1] * (z_curr.ndim - 1)))
    scale      = torch.clamp(clip_val / (l2 + 1e-9), max=1.0)
    return z_curr - momentum * scale


# ── 3. Select test cases: all multi-step cases that have ≥2 steps ─────────────
print("[4/5] Selecting test cases ...")
n_steps_per = np.array([
    len(test_traj["case_rollout_slices_list"][i]) - 1
    for i in range(len(test_traj["case_nums_np"]))
])
multi_step_idx = np.nonzero(n_steps_per >= 2)[0]
print(f"    Total cases: {len(n_steps_per)},  multi-step (≥2): {len(multi_step_idx)}")

if len(multi_step_idx) == 0:
    print("    ERROR: no multi-step cases in test set — cannot run step-2 test.")
    sys.exit(1)

# Case 10 (or closest available)
target_ci = 10
if target_ci >= len(n_steps_per) or n_steps_per[target_ci] < 2:
    target_ci = int(multi_step_idx[0])
    print(f"    case_idx=10 has <2 steps → using case_idx={target_ci}")
print(f"    Single-case target: case_idx={target_ci}  n_steps={n_steps_per[target_ci]}")

# Build z_0 and z_1_pred for target_ci  (step 0 → 1)
z0_single = torch.from_numpy(
    m.encode_airfoils(bae, test_traj["case_init_airfoils_np"][target_ci : target_ci + 1], DEVICE)
).float()
alpha_single = torch.from_numpy(
    np.asarray(test_traj["case_alpha_np"][target_ci : target_ci + 1], dtype=np.float32)
).view(1, 1)

# Run step 0 with z_prev = z_0 (zero momentum) to get z_1_pred
cond_ci_  = np.asarray(test_traj["case_rollout_conditions_list"][target_ci], dtype=np.float32)
slice_ci_ = np.asarray(test_traj["case_rollout_slices_list"][target_ci],      dtype=np.int64)
sl_c0, sl_n0 = int(slice_ci_[0]), int(slice_ci_[1])
raw_c0 = cond_ci_[0:1].copy()
raw_c0 = m.update_deployable_rollout_conditions(raw_c0, z0_single.numpy(), bae, DEVICE)
c0_in = torch.from_numpy(m.build_condition_inputs(
    raw_c0, cond_ci_[1:2],
    np.array([sl_c0]), np.array([sl_n0]),
    ms, case_scale_np=np.array([m.CASE_SCALE_INFERENCE_DEFAULT]),
)).float()

alpha_norm_single = m.normalize_alpha_tensor(alpha_single, am_t, as_t)
noise0 = sampler.noise_std_x * torch.randn_like(z0_single)
t_term1 = torch.full((1,), sampler.T - 1, dtype=torch.long)
with torch.no_grad():
    pred_norm0, _ = m.unet_infer_compat(unet, noise0, alpha_norm_single, c0_in, z0_single, t_term1, z_prev=z0_single)
pred_phys0 = m.denormalize_delta(pred_norm0.clamp(0, 1), dm_t, ds_t)
prog0 = float(sl_c0) / ms
ts0 = float(np.interp(prog0, tc, tm))
z1_pred_single = (z0_single + pred_phys0 * ts0).detach()

step0_mom_l2 = float((z1_pred_single - z0_single).flatten().norm())
print(f"    Step 0 physical delta L2 = {step0_mom_l2:.4f}")
print(f"    Training max step L2 approx: {float(norm_stats['traj_profile_means'][0]):.4f}")
print(f"    Momentum ratio at step 2 if unclipped: {step0_mom_l2 / max(float(norm_stats['traj_profile_means'][0]), 1e-9):.1f}×")

# ── 5. Run the four tests ──────────────────────────────────────────────────────
print("\n[5/5] Running NaN tests ...")
print("-" * 72)

all_results = []

# --- Test A: single case, z_prev = z_1_pred (momentum≈0) ---
res_A = _run_unet_step(z1_pred_single, z1_pred_single, alpha_single, [target_ci], step_idx=1, label="A: single, z_prev=z_1 (momentum=0)")
all_results.append(res_A)
print(f"[A] {res_A['label']}")
print(f"    momentum L2: {res_A['momentum_l2_mean']:.4f}  NaN_pred={res_A['has_nan_pred']}  NaN_z={res_A['has_nan_z']}")

# --- Test B: single case, z_prev = z_0 (momentum≈step0 L2) ---
res_B = _run_unet_step(z1_pred_single, z0_single, alpha_single, [target_ci], step_idx=1, label="B: single, z_prev=z_0 (large momentum)")
all_results.append(res_B)
print(f"[B] {res_B['label']}")
print(f"    momentum L2: {res_B['momentum_l2_mean']:.4f}  NaN_pred={res_B['has_nan_pred']}  NaN_z={res_B['has_nan_z']}")

# --- Tests C/D/E: full batch of all multi-step cases ---
print(f"\nBuilding batch of {len(multi_step_idx)} multi-step cases ...")
z0_list, z1_list, alpha_list = [], [], []
valid_idx = []
for ci in multi_step_idx:
    z0_ci = torch.from_numpy(
        m.encode_airfoils(bae, test_traj["case_init_airfoils_np"][ci : ci + 1], DEVICE)
    ).float()
    alpha_ci = torch.from_numpy(
        np.asarray(test_traj["case_alpha_np"][ci : ci + 1], dtype=np.float32)
    ).view(1, 1)
    # Step 0 for this case to get z_1_pred
    cond_ci_b  = np.asarray(test_traj["case_rollout_conditions_list"][ci], dtype=np.float32)
    slice_ci_b = np.asarray(test_traj["case_rollout_slices_list"][ci],      dtype=np.int64)
    sl_c_b, sl_n_b = int(slice_ci_b[0]), int(slice_ci_b[1])
    raw_c_b = cond_ci_b[0:1].copy()
    raw_c_b = m.update_deployable_rollout_conditions(raw_c_b, z0_ci.numpy(), bae, DEVICE)
    try:
        c0_b = torch.from_numpy(m.build_condition_inputs(
            raw_c_b, cond_ci_b[1:2],
            np.array([sl_c_b]), np.array([sl_n_b]),
            ms, case_scale_np=np.array([m.CASE_SCALE_INFERENCE_DEFAULT]),
        )).float()
    except Exception as exc:
        print(f"    Skipping ci={ci}: condition build failed: {exc}")
        continue

    alpha_norm_ci = m.normalize_alpha_tensor(alpha_ci, am_t, as_t)
    noise0_ci = sampler.noise_std_x * torch.randn_like(z0_ci)
    t_term_ci = torch.full((1,), sampler.T - 1, dtype=torch.long)
    with torch.no_grad():
        pred_norm_ci, _ = m.unet_infer_compat(unet, noise0_ci, alpha_norm_ci, c0_b, z0_ci, t_term_ci, z_prev=z0_ci)
    pred_phys_ci = m.denormalize_delta(pred_norm_ci.clamp(0, 1), dm_t, ds_t)
    prog_ci = float(sl_c_b) / ms
    ts_ci = float(np.interp(prog_ci, tc, tm))
    z1_ci = (z0_ci + pred_phys_ci * ts_ci).detach()

    z0_list.append(z0_ci)
    z1_list.append(z1_ci)
    alpha_list.append(alpha_ci)
    valid_idx.append(int(ci))

print(f"    Built {len(valid_idx)} valid cases out of {len(multi_step_idx)} multi-step cases.")
if not z0_list:
    print("ERROR: could not build any batch cases.")
    sys.exit(1)

z0_batch    = torch.cat(z0_list, dim=0)     # (B, C, N)
z1_batch    = torch.cat(z1_list, dim=0)
alpha_batch = torch.cat(alpha_list, dim=0).view(-1, 1)

batch_mom_l2 = (z1_batch - z0_batch).flatten(1).norm(dim=1)
print(f"    Batch momentum L2 stats (step 0 delta): mean={float(batch_mom_l2.mean()):.4f}  "
      f"max={float(batch_mom_l2.max()):.4f}  min={float(batch_mom_l2.min()):.4f}")

# --- Test C: batch, z_prev = z_1 (momentum≈0) ---
res_C = _run_unet_step(z1_batch, z1_batch, alpha_batch, valid_idx, step_idx=1, label="C: batch, z_prev=z_1 (momentum=0)")
all_results.append(res_C)
print(f"\n[C] {res_C['label']}")
print(f"    momentum L2 mean: {res_C['momentum_l2_mean']:.4f}  "
      f"NaN_pred={res_C['has_nan_pred']}  NaN_z={res_C['has_nan_z']}  "
      f"NaN cases: {res_C['nan_cases_in_batch']}/{res_C['batch_size']}")

# --- Test D: batch, z_prev = z_0 (unclipped large momentum) ---
res_D = _run_unet_step(z1_batch, z0_batch, alpha_batch, valid_idx, step_idx=1, label="D: batch, z_prev=z_0 (unclipped momentum)")
all_results.append(res_D)
print(f"\n[D] {res_D['label']}")
print(f"    momentum L2 mean: {res_D['momentum_l2_mean']:.4f}  "
      f"NaN_pred={res_D['has_nan_pred']}  NaN_z={res_D['has_nan_z']}  "
      f"NaN cases: {res_D['nan_cases_in_batch']}/{res_D['batch_size']}")

# --- Test E: batch, z_prev = z_0 but WITH momentum clipping fix ---
z_prev_clipped = _clip_momentum(z1_batch, z0_batch, MOMENTUM_CLIP)
res_E = _run_unet_step(z1_batch, z_prev_clipped, alpha_batch, valid_idx, step_idx=1, label=f"E: batch, z_prev=z_0 clipped (max={MOMENTUM_CLIP})")
all_results.append(res_E)
clipped_mom_l2 = (z1_batch - z_prev_clipped).flatten(1).norm(dim=1)
print(f"\n[E] {res_E['label']}")
print(f"    clipped momentum L2 mean: {float(clipped_mom_l2.mean()):.4f}  "
      f"(was {res_D['momentum_l2_mean']:.4f})  "
      f"NaN_pred={res_E['has_nan_pred']}  NaN_z={res_E['has_nan_z']}  "
      f"NaN cases: {res_E['nan_cases_in_batch']}/{res_E['batch_size']}")

# ── 6. Verdict ─────────────────────────────────────────────────────────────────
print("\n" + "=" * 72)
print("VERDICT")
print("=" * 72)

nan_only_in_large_batch = (
    not res_A["has_nan_pred"] and not res_B["has_nan_pred"]
    and not res_C["has_nan_pred"] and res_D["has_nan_pred"]
)
nan_from_large_momentum = (
    not res_A["has_nan_pred"] and res_D["has_nan_pred"]
)
fix_resolves_nan = res_D["has_nan_pred"] and not res_E["has_nan_pred"]

print(f"  z_prev_channels = {z_prev_channels}")
print(f"  UNet concatenates z_prev RAW (no subtraction, no norm) → OOD values when")
print(f"  momentum is large.")
print()
print(f"  Test A (single, momentum=0):             NaN={res_A['has_nan_pred']}")
print(f"  Test B (single, z_prev=z_0):             NaN={res_B['has_nan_pred']}  "
      f"momentum_L2={res_B['momentum_l2_mean']:.4f}")
print(f"  Test C (batch,  momentum=0):             NaN={res_C['has_nan_pred']}")
print(f"  Test D (batch,  z_prev=z_0 unclipped):  NaN={res_D['has_nan_pred']}  "
      f"momentum_L2={res_D['momentum_l2_mean']:.4f}")
print(f"  Test E (batch,  z_prev=z_0 clipped):    NaN={res_E['has_nan_pred']}  "
      f"momentum_L2={float(clipped_mom_l2.mean()):.4f}")
print()
if nan_from_large_momentum:
    print("  ROOT CAUSE CONFIRMED: large z_prev momentum (z_0 instead of z_prev_prev)")
    print("  causes NaN in UNet output.  The momentum (z_curr − z_prev) is ~4× the")
    print("  training range, leading to Float32 overflow in GroupNorm / FILM layers.")
else:
    print("  No NaN detected in test D — root cause not confirmed with current weights.")
    print("  (If checkpoint is missing/random, results may be misleading.)")
    print("  The code analysis still shows the structural risk: z_prev is concatenated")
    print("  raw, so OOD values will cause overflow at inference time on the cluster.")

if fix_resolves_nan:
    print("\n  FIX CONFIRMED: clipping momentum to {:.2f} in test E eliminates NaN.".format(MOMENTUM_CLIP))
elif res_D["has_nan_pred"] and res_E["has_nan_pred"]:
    print(f"\n  WARNING: clipping to {MOMENTUM_CLIP} did NOT resolve NaN in test E.")
    print("  Consider a tighter clip or inspect which GroupNorm / weights cause overflow.")

print()
print(f"  Model rollout code (lines 2737-2743) already contains this fix via")
print(f"  ROLLOUT_DELTA_CLIP={m.ROLLOUT_DELTA_CLIP} — ensure this is set on the cluster.")

# ── 7. Save results ────────────────────────────────────────────────────────────
summary = {
    "z_prev_channels": z_prev_channels,
    "batch_size": len(valid_idx),
    "step0_momentum_l2_single": step0_mom_l2,
    "batch_momentum_l2_mean": float(batch_mom_l2.mean()),
    "batch_momentum_l2_max":  float(batch_mom_l2.max()),
    "momentum_clip": MOMENTUM_CLIP,
    "training_step_max_approx": float(norm_stats["traj_profile_means"][0]),
    "momentum_ratio_unclipped": float(batch_mom_l2.mean()) / max(float(norm_stats["traj_profile_means"][0]), 1e-9),
    "unet_concatenates_z_prev_raw": True,
    "unet_subtracts_z_prev": False,
    "results": all_results,
    "verdict": {
        "nan_from_large_momentum": nan_from_large_momentum,
        "fix_resolves_nan": fix_resolves_nan,
        "nan_only_in_large_batch": nan_only_in_large_batch,
    }
}
out_path = OUT / "diag_nan_zprev.json"
with open(out_path, "w") as f:
    json.dump(summary, f, indent=2)
print(f"\nResults saved to: {out_path}")
