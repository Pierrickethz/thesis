"""
Verify: extreme area_margin at z_1_pred (without clip) causes UNet NaN.

Tests:
  - Run step 1 with various scales → record area_margin after decode
  - Check: does extreme area_margin → UNet NaN?
  - Find threshold: at which area_margin does UNet start producing NaN?

Run: python3 diag_nan_area.py
"""
import sys, json
from pathlib import Path
import numpy as np
import torch

LOCAL = Path(__file__).resolve().parent
sys.path.insert(0, str(LOCAL))
import pipeline as pipe
import model as m

OUT = LOCAL / "outputs" / "diag_nan"
OUT.mkdir(parents=True, exist_ok=True)

device = "cpu"
print("Loading ...")
prepared = pipe.prepare_data_b(step=5)
bae = m.build_ae(device)
train_split = m.build_latent_split(bae, prepared["train_trajectory"], device, filter_small_steps=True)
test_traj = prepared["test_trajectory"]
ms = int(max(prepared["train_trajectory"]["pair_slice_next_np"].max(),
             prepared["test_trajectory"]["pair_slice_next_np"].max()))

cm, cstd = m.compute_condition_normalization(train_split["c_curr"], train_split["c_next"])
m.set_condition_norm_stats(cm, cstd)
tc, tm = m.compute_traj_scale_profile(
    train_split["z_curr"], train_split["z_next"],
    train_split["slice_curr"], train_split["slice_next"], ms)
zc, zn = train_split["z_curr"], train_split["z_next"]
ts_ = train_split["traj_scale"].reshape(-1,1,1)
dm, ds = m.compute_delta_normalization(zc, zc + (zn-zc)/ts_)
alpha_s  = m.compute_alpha_normalization(train_split["alpha_curr"], train_split["alpha_next"])
alpha_ds = m.compute_alpha_delta_normalization(train_split["alpha_curr"], train_split["alpha_next"])
m.CASE_SCALE_NORM_MEAN = float(np.mean(train_split["case_scale"]))
m.CASE_SCALE_NORM_STD  = float(np.std(train_split["case_scale"])*4)
m.CASE_SCALE_INFERENCE_DEFAULT = m.CASE_SCALE_NORM_MEAN

unet = m.build_unet_from_cfg(device)
ckpt = m.DDM_STATE_PATH
if ckpt and Path(str(ckpt)).exists():
    unet.load_state_dict(torch.load(str(ckpt), map_location=device))
unet.eval()
sampler = m.BaselineSampler_AoA(**m.SAMPLER_CFG)
dm_t = torch.from_numpy(dm).to(device)
ds_t = torch.from_numpy(ds).to(device)
am_t = torch.from_numpy(np.asarray(alpha_s[0], dtype=np.float32)).view(1,1)
as_t = torch.from_numpy(np.asarray(alpha_s[1], dtype=np.float32)).view(1,1)
adm_t = torch.from_numpy(np.asarray(alpha_ds[0], dtype=np.float32)).view(1,1)
ads_t = torch.from_numpy(np.asarray(alpha_ds[1], dtype=np.float32)).view(1,1)

area_idx = m.CONDITION_COLUMN_NAMES_FULL.index("area_margin")

# Test with BATCH of all cases simultaneously (replicate rollout behaviour)
print("\n[Batch Test] Run step 2 for ALL 139 cases in one batch (like rollout) ...")
case_nums = np.asarray(test_traj["case_nums_np"])
n_cases = len(case_nums)

z_all = torch.from_numpy(m.encode_airfoils(bae, test_traj["case_init_airfoils_np"], device)).float()
alpha_all = torch.from_numpy(np.asarray(test_traj["case_alpha_np"], dtype=np.float32)).float()

results = {}
for scale in [0.10, 0.30, 0.50, 0.70, 1.00]:
    # Step 1 for all cases (take large step)
    cond_path_0 = np.asarray(test_traj["case_rollout_conditions_list"][0], dtype=np.float32)

    # Simple: use same conditions for all (just testing batch NaN behavior)
    z_1_pred_list = []
    area_margins_after_step1 = []
    for ci in range(n_cases):
        cp = np.asarray(test_traj["case_rollout_conditions_list"][ci], dtype=np.float32)
        sp = np.asarray(test_traj["case_rollout_slices_list"][ci], dtype=np.int64)
        if len(sp) < 2: continue
        sl_c, sl_n = int(sp[0]), int(sp[1])
        prog = float(sl_c)/ms; ts = float(np.interp(prog, tc, tm))
        raw_c = cp[0:1].copy()
        # NO update_deployable here for step 1 (z_0 is fine)
        c_in = torch.from_numpy(m.build_condition_inputs(raw_c, cp[1:2],
            np.array([sl_c]), np.array([sl_n]), ms,
            case_scale_np=np.array([m.CASE_SCALE_INFERENCE_DEFAULT]))).float()
        z_t = z_all[ci:ci+1]
        alph = m.normalize_alpha_tensor(alpha_all[ci:ci+1], am_t, as_t)
        noise = sampler.noise_std_x * torch.randn_like(z_t)
        t_term = torch.full((1,), sampler.T-1, dtype=torch.long)
        with torch.no_grad():
            pred_norm, _ = m.unet_infer_compat(unet, noise, alph, c_in, z_t, t_term, z_prev=z_t)
        pred_t = m.denormalize_delta(pred_norm.clamp(0,1), dm_t, ds_t)
        pred_p = pred_t * ts * scale
        z_1 = (z_t + pred_p).detach().numpy()
        z_1_pred_list.append(z_1[0])

        # Now compute area_margin for z_1_pred
        decoded = m.decode_latents(bae, z_1, device)
        area_curr = float(m._polygon_area_batch(decoded)[0])
        area_min  = float(cp[0, m.CONDITION_COLUMN_NAMES_FULL.index("area_min")])
        area_margin_new = (area_curr - area_min) / max(abs(area_min), 1e-8)
        area_margins_after_step1.append(area_margin_new)

    # Step 2: simulate accumulated AoA state (KEY difference vs diagnostic!)
    z_1_batch = torch.from_numpy(np.stack(z_1_pred_list)).float()

    # Get accumulated alpha after step 1 (this is what analyze_rollout_drops does)
    alpha_1_list = []
    for ci in range(len(z_1_pred_list)):
        cp = np.asarray(test_traj["case_rollout_conditions_list"][ci], dtype=np.float32)
        sp = np.asarray(test_traj["case_rollout_slices_list"][ci], dtype=np.int64)
        if len(sp) < 2: continue
        sl_c, sl_n = int(sp[0]), int(sp[1])
        prog = float(sl_c)/ms; ts_v = float(np.interp(prog, tc, tm))
        raw_c = cp[0:1].copy()
        c_in = torch.from_numpy(m.build_condition_inputs(raw_c, cp[1:2],
            np.array([sl_c]), np.array([sl_n]), ms,
            case_scale_np=np.array([m.CASE_SCALE_INFERENCE_DEFAULT]))).float()
        z_t = z_all[ci:ci+1]; alph = m.normalize_alpha_tensor(alpha_all[ci:ci+1], am_t, as_t)
        noise = sampler.noise_std_x * torch.randn_like(z_t)
        t_term = torch.full((1,), sampler.T-1, dtype=torch.long)
        with torch.no_grad():
            _, alpha_pred = m.unet_infer_compat(unet, noise, alph, c_in, z_t, t_term, z_prev=z_t)
        # Accumulate alpha delta (as rollout does)
        alpha_next = m.predicted_alpha_delta_to_next(alpha_pred, alpha_all[ci:ci+1], adm_t, ads_t)
        alpha_1_list.append(alpha_next.detach().numpy()[0])

    alpha_1_batch = torch.from_numpy(np.stack(alpha_1_list)).float()
    alpha_1_stats = alpha_1_batch.numpy()

    # Build conditions for step 2
    c_list = []
    for ci in range(len(z_1_pred_list)):
        cp = np.asarray(test_traj["case_rollout_conditions_list"][ci], dtype=np.float32)
        sp = np.asarray(test_traj["case_rollout_slices_list"][ci], dtype=np.int64)
        if len(sp) < 3: continue
        sl_c, sl_n = int(sp[1]), int(sp[2])
        raw_c = cp[1:2].copy()
        raw_c = m.update_deployable_rollout_conditions(raw_c, z_1_pred_list[ci:ci+1], bae, device)
        c_in = m.build_condition_inputs(raw_c, cp[2:3],
            np.array([sl_c]), np.array([sl_n]), ms,
            case_scale_np=np.array([m.CASE_SCALE_INFERENCE_DEFAULT]))
        c_list.append(c_in)

    c_batch = torch.from_numpy(np.concatenate(c_list, axis=0)).float()
    bs = len(c_list)
    z_b = z_1_batch[:bs]

    # Test A: initial alpha (as in broken diagnostic)
    alph_init = m.normalize_alpha_tensor(alpha_all[:bs], am_t, as_t)
    # Test B: accumulated alpha after step 1 (as in actual rollout)
    alph_accum = m.normalize_alpha_tensor(alpha_1_batch[:bs], am_t, as_t)

    noise_b = sampler.noise_std_x * torch.randn_like(z_b)
    t_b = torch.full((bs,), sampler.T-1, dtype=torch.long)

    with torch.no_grad():
        pred_init,  _ = m.unet_infer_compat(unet, noise_b, alph_init,  c_batch, z_b, t_b, z_prev=z_b)
        pred_accum, _ = m.unet_infer_compat(unet, noise_b, alph_accum, c_batch, z_b, t_b, z_prev=z_b)

    n_nan_init  = int(torch.isnan(pred_init).any( dim=tuple(range(1,pred_init.ndim))).sum())
    n_nan_accum = int(torch.isnan(pred_accum).any(dim=tuple(range(1,pred_accum.ndim))).sum())
    area_margins = np.array(area_margins_after_step1)

    alpha_range = f"[{alpha_1_stats.min():.3f}, {alpha_1_stats.max():.3f}]"
    print(f"  scale={scale:.2f}: "
          f"NaN(init_alpha)={n_nan_init}  NaN(accum_alpha)={n_nan_accum}  "
          f"alpha_accum={alpha_range}  area=[{area_margins.min():.2f},{area_margins.max():.2f}]")

    results[scale] = {
        "n_nan_init_alpha": int(n_nan_init),
        "n_nan_accum_alpha": int(n_nan_accum),
        "alpha_accum_min": float(alpha_1_stats.min()),
        "alpha_accum_max": float(alpha_1_stats.max()),
        "area_margin_min": float(area_margins.min()),
        "area_margin_max": float(area_margins.max()),
    }

with open(OUT / "nan_area_analysis.json", "w") as f:
    json.dump(results, f, indent=2)
print(f"\n→ {OUT}/nan_area_analysis.json")
print("\nConclusion:")
print("  NaN(init_alpha) > 0 at any scale  → NOT alpha accumulation")
print("  NaN(accum_alpha) > 0 at scale>0.1 → CONFIRMED: accumulated AoA causes NaN")
print("  Both = 0                            → NaN source still unknown")
