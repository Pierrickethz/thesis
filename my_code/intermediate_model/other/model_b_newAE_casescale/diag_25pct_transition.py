"""
Debug: 25%-Transition-Dip in Cosine Similarity

Three tests to understand WHY cosine drops to ~0 at trajectory position 0.25:

Test A: Is the dip global or case-specific?
  → Per-case cosine at position ~0.25 vs ~0.10
  → If dip only for a subset of cases: multi-modal problem
  → If dip for all cases: normalization or scale artifact

Test B: PCA of true delta directions at 0.25 vs 0.10
  → Are true delta vectors coherent (single cluster) or multi-modal (multiple clusters)?
  → Multi-modal = model CANNOT learn a single direction → cosine dip is expected
  → Single cluster = model SHOULD be able to learn → something else is wrong

Test C: AoA correlation
  → Is the cosine dip worse for cases with large AoA changes at position 0.25?
  → Would indicate AoA dynamics drive the geometry delta, and model confuses sources

Run: python3 diag_25pct_transition.py
Output: outputs/diag_25pct/
"""
import sys, json
from pathlib import Path
import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
import torch.nn.functional as F

LOCAL = Path(__file__).resolve().parent
sys.path.insert(0, str(LOCAL))
import pipeline as pipe
import model as m

OUT = LOCAL / "outputs" / "diag_25pct"
OUT.mkdir(parents=True, exist_ok=True)

device = "cpu"
ZONE_25 = (0.22, 0.30)   # 25% transition zone
ZONE_10 = (0.07, 0.13)   # control zone (cosine ~0.6, known-good)

# ── Setup ────────────────────────────────────────────────────────────────────
print("Loading data and model ...")
prepared = pipe.prepare_data_b(step=5)
bae = m.build_ae(device)

train_split = m.build_latent_split(bae, prepared["train_trajectory"], device, filter_small_steps=True)
test_split  = m.build_latent_split(bae, prepared["test_trajectory"],  device)

max_slice = int(max(
    prepared["train_trajectory"]["pair_slice_next_np"].max(),
    prepared["test_trajectory"]["pair_slice_next_np"].max(),
))
cm, cs = m.compute_condition_normalization(train_split["c_curr"], train_split["c_next"])
m.set_condition_norm_stats(cm, cs)
traj_centers, traj_means = m.compute_traj_scale_profile(
    train_split["z_curr"], train_split["z_next"],
    train_split["slice_curr"], train_split["slice_next"],
    max_slice, n_bins=m.TRAJ_NORM_N_BINS,
)
for sp in [train_split, test_split]:
    prog = sp["slice_curr"].astype(np.float32) / max(float(max_slice), 1.0)
    sp["traj_scale"] = m.lookup_traj_scale_np(prog, traj_centers, traj_means)
    sp["progress"]   = prog
    # case_scale
    cn = sp["case_nums"]
    dl = np.linalg.norm((sp["z_next"] - sp["z_curr"]).reshape(len(cn), -1), axis=1)
    cs_arr = np.ones(len(cn), dtype=np.float32)
    for c in np.unique(cn):
        mask = cn == c
        cs_arr[mask] = max(float(np.mean(dl[mask])), 1e-4)
    sp["case_scale"] = cs_arr

m.CASE_SCALE_NORM_MEAN = float(np.mean(train_split["case_scale"]))
m.CASE_SCALE_NORM_STD  = float(np.std(train_split["case_scale"]) * 4.0)
m.CASE_SCALE_INFERENCE_DEFAULT = m.CASE_SCALE_NORM_MEAN
_zc, _zn = train_split["z_curr"], train_split["z_next"]
_ts = train_split["traj_scale"].reshape(-1, 1, 1)
delta_mean, delta_scale = m.compute_delta_normalization(_zc, _zc + (_zn - _zc) / _ts)
alpha_stats       = m.compute_alpha_normalization(train_split["alpha_curr"], train_split["alpha_next"])
alpha_delta_stats = m.compute_alpha_delta_normalization(train_split["alpha_curr"], train_split["alpha_next"])

norm_stats = {
    "condition_mean": cm, "condition_std": cs,
    "delta_mean": delta_mean, "delta_scale": delta_scale,
    "alpha_mean": alpha_stats[0], "alpha_scale": alpha_stats[1],
    "alpha_delta_mean": alpha_delta_stats[0], "alpha_delta_scale": alpha_delta_stats[1],
    "max_slice": max_slice,
    "traj_norm_enabled": True,
    "traj_profile_centers": traj_centers,
    "traj_profile_means": traj_means,
    "use_case_scale_condition": m.USE_CASE_SCALE_CONDITION,
    "case_scale_norm_mean": float(m.CASE_SCALE_NORM_MEAN),
    "case_scale_norm_std":  float(m.CASE_SCALE_NORM_STD),
    "case_scale_inference_default": float(m.CASE_SCALE_INFERENCE_DEFAULT),
    "case_scale_reg": None,
}
unet = m.build_unet_from_cfg(device)
ckpt = m.DDM_STATE_PATH
if ckpt and Path(str(ckpt)).exists():
    unet.load_state_dict(torch.load(str(ckpt), map_location=device))
    print(f"Checkpoint: {Path(str(ckpt)).name[:60]}")
unet.eval()
sampler    = m.BaselineSampler_AoA(**m.SAMPLER_CFG)
dm_t = torch.from_numpy(delta_mean).to(device)
ds_t = torch.from_numpy(delta_scale).to(device)
tc_t = torch.from_numpy(traj_centers).to(device)
tm_t = torch.from_numpy(traj_means).to(device)
am_t = torch.from_numpy(np.asarray(norm_stats["alpha_mean"], dtype=np.float32)).view(1,1)
as_t = torch.from_numpy(np.asarray(norm_stats["alpha_scale"], dtype=np.float32)).view(1,1)


def get_pairs_in_zone(split, zone):
    prog = split["progress"]
    mask = (prog >= zone[0]) & (prog < zone[1])
    return {k: v[mask] for k, v in split.items()
            if hasattr(v, "__len__") and len(v) == len(prog)}


def predict_terminal_x0(pairs, max_n=300):
    """terminal_x0 predictions for pairs subset.
    Returns cos, true_dirs, pred_dirs, aoa_deltas, case_nums_processed."""
    loader = m.make_loader(pairs, shuffle=False, batch_size=32, max_slice=max_slice)
    cos_list, true_dir_list, pred_dir_list, alpha_delta_list, case_num_list = [], [], [], [], []
    # Build a flat list of case_nums in loader order (same as dataset order)
    case_nums_flat = np.asarray(pairs["case_nums"])
    n = 0
    with torch.no_grad():
        for z_curr, z_next, _, _, c, alpha_curr, alpha_next, zp, ts_b in loader:
            if n >= max_n:
                break
            bs = z_curr.shape[0]
            ts_b = ts_b.float().view(bs, *([1]*(z_curr.ndim-1)))
            delta_raw = (z_next - z_curr).float()
            noise = sampler.noise_std_x * torch.randn_like(z_curr)
            t_term = torch.full((bs,), sampler.T - 1, dtype=torch.long)
            alpha_norm = m.normalize_alpha_tensor(alpha_curr.float(), am_t, as_t)
            pred_norm, _ = m.unet_infer_compat(unet, noise, alpha_norm, c.float(),
                                                 z_curr.float(), t_term, z_prev=zp.float())
            pred_traj = m.denormalize_delta(pred_norm.clamp(0,1), dm_t, ds_t)
            pred_phys = pred_traj * ts_b
            cos = F.cosine_similarity(pred_phys.flatten(1), delta_raw.flatten(1), dim=1, eps=1e-8)
            cos_list.append(cos.cpu().numpy())
            true_dir_list.append(delta_raw.flatten(1).cpu().numpy())
            pred_dir_list.append(pred_phys.flatten(1).cpu().numpy())
            alpha_delta_list.append((alpha_next - alpha_curr).abs().cpu().numpy().ravel())
            case_num_list.append(case_nums_flat[n:n+bs])
            n += bs
    return (np.concatenate(cos_list), np.concatenate(true_dir_list),
            np.concatenate(pred_dir_list), np.concatenate(alpha_delta_list),
            np.concatenate(case_num_list))


# ── TEST A: Per-Case Cosine Dip ──────────────────────────────────────────────
print("\n[Test A] Per-case cosine at transition zone vs control zone ...")

results_a = {}
for split_name, split in [("test", test_split), ("train", train_split)]:
    case_nums  = split["case_nums"]
    unique_cases = np.unique(case_nums)
    prog       = split["progress"]

    per_case = {}
    for zone_name, zone in [("z10", ZONE_10), ("z25", ZONE_25)]:
        zone_pairs = get_pairs_in_zone(split, zone)
        if len(zone_pairs.get("z_curr", [])) < 5:
            continue
        cos_z, true_d, pred_d, aoa_d, case_nums_z = predict_terminal_x0(zone_pairs, max_n=500)
        for c in np.unique(case_nums_z):
            cmask = case_nums_z == c
            if cmask.sum() < 2:
                continue
            if c not in per_case:
                per_case[c] = {}
            per_case[c][zone_name] = float(np.mean(cos_z[cmask]))

    # Cases with both zones available
    both = [(c, per_case[c]) for c in per_case if "z10" in per_case[c] and "z25" in per_case[c]]
    cos_10 = np.array([d["z10"] for _, d in both])
    cos_25 = np.array([d["z25"] for _, d in both])
    dip    = cos_10 - cos_25   # positive = dip
    n_strong_dip = int(np.sum(dip > 0.3))   # cases with dip > 0.3
    n_no_dip     = int(np.sum(dip < 0.0))   # cases where 25% is actually better

    results_a[split_name] = {
        "n_cases": len(both),
        "mean_cos_z10": float(np.mean(cos_10)),
        "mean_cos_z25": float(np.mean(cos_25)),
        "mean_dip":     float(np.mean(dip)),
        "n_strong_dip": n_strong_dip,
        "n_no_dip":     n_no_dip,
        "frac_strong_dip": n_strong_dip / max(len(both), 1),
    }
    print(f"  [{split_name}] {len(both)} cases: "
          f"cos@0.10={np.mean(cos_10):.3f}  cos@0.25={np.mean(cos_25):.3f}  "
          f"dip>0.3: {n_strong_dip}/{len(both)} ({100*n_strong_dip/max(len(both),1):.0f}%)"
          f"  no dip: {n_no_dip}")

    # Per-case scatter plot
    fig, ax = plt.subplots(figsize=(7, 5))
    sc = ax.scatter(cos_10, cos_25, alpha=0.6, s=25,
                    c=dip, cmap="RdYlGn_r", vmin=-0.3, vmax=0.6)
    plt.colorbar(sc, label="Dip (cos@0.10 - cos@0.25)")
    ax.axhline(0, color="gray", lw=0.7, ls="--")
    ax.axvline(0, color="gray", lw=0.7, ls="--")
    ax.plot([-1, 1], [-1, 1], "k--", lw=0.5, alpha=0.4, label="no dip line")
    ax.set_xlabel("Cosine @ position 0.10 (control zone)")
    ax.set_ylabel("Cosine @ position 0.25 (transition zone)")
    ax.set_title(f"Per-Case Cosine: Control vs Transition  [{split_name}]\n"
                 f"Strong dip (>0.3): {n_strong_dip}/{len(both)} = "
                 f"{100*n_strong_dip/max(len(both),1):.0f}%")
    ax.legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(OUT / f"testA_percase_dip_{split_name}.png", dpi=150)
    plt.close()
    print(f"  → testA_percase_dip_{split_name}.png")


# ── TEST B: PCA of True Delta Directions ─────────────────────────────────────
print("\n[Test B] PCA of true delta directions at 0.25 vs 0.10 ...")

for split_name, split in [("test", test_split)]:
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    fig.suptitle(f"PCA of True Delta Directions  [{split_name}]\n"
                 f"Multi-modal = model cannot learn a single direction",
                 fontsize=10)

    explained = {}
    for zone_name, zone, ax in zip(
        ["Control (0.10)", "Transition (0.25)", "Late (0.70-0.80)"],
        [ZONE_10, ZONE_25, (0.70, 0.80)],
        axes
    ):
        zone_pairs = get_pairs_in_zone(split, zone)
        n = len(zone_pairs.get("z_curr", []))
        if n < 5:
            ax.text(0.5, 0.5, f"Too few pairs\n(n={n})",
                    ha="center", va="center", transform=ax.transAxes)
            continue
        # True delta directions (unit vectors)
        zc = zone_pairs["z_curr"].astype(np.float32)
        zn = zone_pairs["z_next"].astype(np.float32)
        ts = zone_pairs["traj_scale"].reshape(-1, 1, 1)
        deltas = ((zn - zc) / ts).reshape(n, -1)   # traj-normalized
        norms  = np.linalg.norm(deltas, axis=1, keepdims=True)
        unit_d = deltas / np.maximum(norms, 1e-8)   # unit vectors

        # PCA to 2D
        pca = PCA(n_components=2)
        pca.fit(unit_d)
        proj = pca.transform(unit_d)
        var_explained = float(pca.explained_variance_ratio_.sum())
        explained[zone_name] = var_explained

        ax.scatter(proj[:, 0], proj[:, 1], alpha=0.4, s=15, c="steelblue")
        ax.set_title(f"{zone_name}\nn={n}, PCA variance={var_explained:.1%}")
        ax.set_xlabel("PC1"); ax.set_ylabel("PC2")
        ax.axhline(0, color="gray", lw=0.5); ax.axvline(0, color="gray", lw=0.5)
        # Tight cluster → high variance explained → coherent direction
        # Scattered → low variance explained → multi-modal

    plt.tight_layout()
    plt.savefig(OUT / f"testB_pca_directions_{split_name}.png", dpi=150)
    plt.close()
    print(f"  [{split_name}] PCA variance explained:")
    for name, var in explained.items():
        coherence = "coherent ✓" if var > 0.3 else "scattered (multi-modal?)"
        print(f"    {name}: {var:.1%}  → {coherence}")
    print(f"  → testB_pca_directions_{split_name}.png")


# ── TEST C: AoA Correlation ────────────────────────────────────────────────
print("\n[Test C] AoA correlation with transition dip ...")

for split_name, split in [("test", test_split)]:
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    fig.suptitle(f"AoA Change vs Cosine Similarity  [{split_name}]", fontsize=10)

    for zone_name, zone, ax in zip(
        ["Control (0.10)", "Transition (0.25)"],
        [ZONE_10, ZONE_25],
        axes
    ):
        zone_pairs = get_pairs_in_zone(split, zone)
        n = len(zone_pairs.get("z_curr", []))
        if n < 5:
            continue
        cos_z, _, _, aoa_d, _ = predict_terminal_x0(zone_pairs, max_n=300)
        corr = float(np.corrcoef(aoa_d[:len(cos_z)], cos_z)[0, 1])
        ax.scatter(aoa_d[:len(cos_z)], cos_z, alpha=0.5, s=15, color="steelblue")
        z = np.polyfit(aoa_d[:len(cos_z)], cos_z, 1)
        xf = np.linspace(aoa_d.min(), aoa_d.max(), 50)
        ax.plot(xf, np.polyval(z, xf), "r-", lw=1.5, label=f"r={corr:.3f}")
        ax.axhline(0, color="gray", lw=0.7, ls="--")
        ax.set_xlabel("|Δα| (AoA change)")
        ax.set_ylabel("Cosine Similarity (pred, true)")
        ax.set_title(f"{zone_name}  (n={len(cos_z)})")
        ax.legend(fontsize=9)
        print(f"  [{split_name}] {zone_name}: corr(|ΔAoA|, cos) = {corr:.3f}")

    plt.tight_layout()
    plt.savefig(OUT / f"testC_aoa_correlation_{split_name}.png", dpi=150)
    plt.close()
    print(f"  → testC_aoa_correlation_{split_name}.png")


# ── Summary JSON ─────────────────────────────────────────────────────────────
summary = {
    "test_A": results_a,
    "interpretation": {
        "strong_dip_fraction_>50pct": "Global artifact (normalization/scale issue)",
        "strong_dip_fraction_<30pct": "Case-specific (multi-modal problem)",
        "pca_variance_z25_>30pct":    "Coherent direction — model should learn it",
        "pca_variance_z25_<15pct":    "Multi-modal — cosine dip is expected",
        "aoa_corr_<-0.3":             "AoA drives geometry delta at this position",
    }
}
with open(OUT / "summary.json", "w") as f:
    json.dump(summary, f, indent=2)
print(f"\nAll outputs in: {OUT}")
print("\nInterpretation guide:")
print("  Test A frac_strong_dip > 50% → ALL cases show dip → normalization artifact")
print("  Test A frac_strong_dip < 30% → only some cases → multi-modal")
print("  Test B PCA var > 30% at 0.25 → coherent direction, model should learn it")
print("  Test B PCA var < 15% at 0.25 → scattered, dip is expected (multi-modal)")
print("  Test C corr < -0.3 at 0.25  → AoA dominates geometry at that position")
