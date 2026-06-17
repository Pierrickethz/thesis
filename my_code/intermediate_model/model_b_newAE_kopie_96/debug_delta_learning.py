"""
debug_delta_learning.py
=======================
Diagnoses WHY latent delta_z predictions are poorly learned.

Runs 5 analyses on the TRAINING DATA (not model predictions), to separate:
  - Data-side issues  (ambiguous / unlearnable deltas)
  - Model-side issues (architecture / training unable to exploit the signal)

Run after run_pipeline.py (AE checkpoint must exist).

Output: outputs/frac100/debug/  with plots + summary.md
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.linear_model import Ridge
from sklearn.metrics import r2_score
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parent))
import model
import pipeline

# ── Config ────────────────────────────────────────────────────────────────────
OUT_DIR = Path(__file__).resolve().parent / "outputs" / "frac100" / "debug"
DEVICE = "cpu"
SEED = 42
KNN_K = 20       # neighbours for K-NN delta-coherence analysis
N_PCA_COMPONENTS = 2

# ── Setup ─────────────────────────────────────────────────────────────────────
OUT_DIR.mkdir(parents=True, exist_ok=True)
model.set_seed(SEED)
model.LOADING_AE = True
model.LOADING_DDM = False
rng = np.random.default_rng(SEED)
findings: list[str] = []   # collected conclusions written to summary.md


def save_fig(name: str):
    path = OUT_DIR / name
    plt.savefig(path, dpi=120, bbox_inches="tight")
    plt.close()
    print(f"  saved: {path.name}")


# ══════════════════════════════════════════════════════════════════════════════
# Load data + encode to latent space
# ══════════════════════════════════════════════════════════════════════════════
print("\n[1/6] Loading data and encoding airfoils to latent space …")

data = pipeline.prepare_data_b(step=5)

# Load AE (build_ae loads from checkpoint automatically when LOADING_AE=True)
bae_model = model.build_ae(DEVICE)
bae_model.eval()

# Encode train split
traj_train = data["train_trajectory"]
z_curr = model.encode_airfoils(bae_model, traj_train["pair_curr_airfoils_np"], DEVICE)
z_next = model.encode_airfoils(bae_model, traj_train["pair_next_airfoils_np"], DEVICE)

# True deltas: shape (N, latent_dim) or (N, C, H, W) — flatten
N = z_curr.shape[0]
z_c_flat = z_curr.reshape(N, -1).astype(np.float32)
z_n_flat = z_next.reshape(N, -1).astype(np.float32)
delta_true = z_n_flat - z_c_flat          # (N, latent_dim)
delta_l2   = np.linalg.norm(delta_true, axis=1)   # (N,)

conditions     = traj_train["pair_conditions_np"].astype(np.float32)   # (N, C)
step_curr      = traj_train["pair_slice_curr_np"].astype(int)
step_compr     = traj_train["pair_step_compressions_np"].astype(int)
case_nums      = traj_train["pair_case_nums_np"].astype(int)

COND_NAMES = model.CONDITION_COLUMN_NAMES_FULL[:conditions.shape[1]]
latent_dim = delta_true.shape[1]

print(f"  N pairs   : {N}")
print(f"  latent_dim: {latent_dim}")
print(f"  conditions: {conditions.shape[1]}")


# ══════════════════════════════════════════════════════════════════════════════
# ANALYSIS 1 — Linear predictability: can conditions predict delta at all?
# ══════════════════════════════════════════════════════════════════════════════
print("\n[2/6] Analysis 1 — Linear predictability (Ridge regression) …")

scaler_c = StandardScaler()
C_scaled = scaler_c.fit_transform(conditions)

# Reduce delta to PCA(32) for tractability
pca_delta = PCA(n_components=min(32, latent_dim), random_state=SEED)
delta_pca = pca_delta.fit_transform(delta_true)   # (N, 32)

# 80/20 split (by index, no shuffling to keep trajectories intact-ish)
split = int(0.8 * N)
C_tr, C_te = C_scaled[:split], C_scaled[split:]
D_tr, D_te = delta_pca[:split], delta_pca[split:]

ridge = Ridge(alpha=1.0)
ridge.fit(C_tr, D_tr)
D_pred = ridge.predict(C_te)

r2_per_dim = [r2_score(D_te[:, d], D_pred[:, d]) for d in range(D_te.shape[1])]
r2_mean = float(np.mean(r2_per_dim))
r2_median = float(np.median(r2_per_dim))
r2_positive_frac = float(np.mean(np.array(r2_per_dim) > 0.0))

fig, ax = plt.subplots(figsize=(9, 3))
ax.bar(range(len(r2_per_dim)), r2_per_dim, color=["steelblue" if r > 0 else "tomato" for r in r2_per_dim])
ax.axhline(0, color="black", linewidth=0.8)
ax.axhline(r2_mean, color="green", linewidth=1.5, linestyle="--", label=f"mean R²={r2_mean:.3f}")
ax.set_xlabel("PCA component of delta_z")
ax.set_ylabel("R² (linear ridge)")
ax.set_title("Analysis 1 — Linear predictability of delta_z from conditions")
ax.legend()
save_fig("a1_linear_predictability.png")

msg = (
    f"**Analysis 1 — Linear Predictability**\n"
    f"- Ridge R² (mean): {r2_mean:.4f}, median: {r2_median:.4f}\n"
    f"- Fraction of PCA components with R²>0: {r2_positive_frac:.1%}\n"
)
if r2_mean < 0.05:
    msg += "- ⚠️  VERDICT: Conditions have very low linear signal for delta_z. "
    msg += "The problem is **data ambiguity** — similar conditions → very different deltas.\n"
elif r2_mean < 0.20:
    msg += "- ⚠️  VERDICT: Weak linear signal. A nonlinear model (diffusion) is needed but signal is limited.\n"
else:
    msg += "- ✅ VERDICT: Reasonable linear signal exists. Model should be able to learn this.\n"
findings.append(msg)
print(f"  R² mean={r2_mean:.4f}, median={r2_median:.4f}, positive frac={r2_positive_frac:.1%}")


# ══════════════════════════════════════════════════════════════════════════════
# ANALYSIS 2 — K-NN delta coherence: do similar conditions → similar deltas?
# ══════════════════════════════════════════════════════════════════════════════
print(f"\n[3/6] Analysis 2 — K-NN delta coherence (k={KNN_K}) …")

from sklearn.neighbors import NearestNeighbors

nn = NearestNeighbors(n_neighbors=KNN_K + 1, algorithm="ball_tree", metric="euclidean", n_jobs=-1)
nn.fit(C_scaled)
_, indices = nn.kneighbors(C_scaled)  # (N, K+1); first column = self

# For each point: average pairwise cosine similarity of true deltas among its K neighbours
delta_norm = delta_true / (np.linalg.norm(delta_true, axis=1, keepdims=True) + 1e-8)

knn_cosines = np.zeros(N, dtype=np.float32)
for i in range(N):
    nbrs = indices[i, 1:]   # exclude self
    d_nbrs = delta_norm[nbrs]         # (K, latent_dim)
    d_self = delta_norm[i:i+1]        # (1, latent_dim)
    cos_to_nbrs = (d_nbrs @ d_self.T).squeeze()   # (K,)
    knn_cosines[i] = float(cos_to_nbrs.mean())

knn_mean   = float(knn_cosines.mean())
knn_median = float(np.median(knn_cosines))
low_coherence_frac = float(np.mean(knn_cosines < 0.1))

fig, axes = plt.subplots(1, 2, figsize=(11, 4))
axes[0].hist(knn_cosines, bins=60, color="steelblue", edgecolor="white", linewidth=0.3)
axes[0].axvline(knn_mean, color="tomato", linewidth=2, label=f"mean={knn_mean:.3f}")
axes[0].axvline(knn_median, color="orange", linewidth=1.5, linestyle="--", label=f"median={knn_median:.3f}")
axes[0].set_xlabel("avg cosine(delta_z, delta_z of K condition-neighbours)")
axes[0].set_ylabel("count")
axes[0].set_title(f"K-NN delta coherence (k={KNN_K})")
axes[0].legend()

# scatter: knn_cosine vs true delta magnitude
axes[1].scatter(delta_l2, knn_cosines, s=3, alpha=0.3, c="steelblue")
axes[1].axhline(0, color="tomato", linewidth=0.8)
axes[1].set_xlabel("true delta L2 norm")
axes[1].set_ylabel("K-NN delta cosine coherence")
axes[1].set_title("Delta size vs K-NN coherence")

plt.tight_layout()
save_fig("a2_knn_delta_coherence.png")

msg = (
    f"**Analysis 2 — K-NN Delta Coherence (k={KNN_K})**\n"
    f"- Avg cosine of delta_z among {KNN_K} condition-nearest neighbours: "
    f"mean={knn_mean:.4f}, median={knn_median:.4f}\n"
    f"- Fraction with coherence < 0.1 (nearly random): {low_coherence_frac:.1%}\n"
)
if knn_mean < 0.1:
    msg += ("- ⚠️  VERDICT: Even condition-neighbours have barely correlated deltas. "
            "**Fundamental ambiguity** — the task is poorly posed given current conditions.\n")
elif knn_mean < 0.25:
    msg += "- ⚠️  VERDICT: Low coherence. Conditions are weakly predictive of delta direction.\n"
else:
    msg += "- ✅ VERDICT: Reasonable coherence. Conditions carry signal about delta direction.\n"
findings.append(msg)
print(f"  K-NN cosine mean={knn_mean:.4f}, median={knn_median:.4f}, low-coherence={low_coherence_frac:.1%}")


# ══════════════════════════════════════════════════════════════════════════════
# ANALYSIS 3 — Delta magnitude vs diffusion noise floor
# ══════════════════════════════════════════════════════════════════════════════
print("\n[4/6] Analysis 3 — Delta magnitude vs noise floor …")

# Estimate noise floor from the diffusion schedule (T=1000, end_x=0.02)
# At t=T, sigma ~ sqrt(1 - alpha_bar_T). With DDPM schedule as in model.py:
# "start_x": 1e-4, "end_x": 2.0e-2 → linear beta schedule
T = 1000
betas = np.linspace(1e-4, 0.02, T, dtype=np.float64)
alphas = 1.0 - betas
alpha_bar = np.cumprod(alphas)
# At t=1 (first step) and t=T (last step):
sigma_t1  = float(np.sqrt(1.0 - alpha_bar[0]))     # noise std at t=1
sigma_tT  = float(np.sqrt(1.0 - alpha_bar[-1]))     # noise std at t=T (fully noised)
signal_to_noise_per_dim = delta_l2 / (np.sqrt(latent_dim) * sigma_tT)

fig, axes = plt.subplots(1, 3, figsize=(14, 4))

# Distribution of delta L2 norms
axes[0].hist(delta_l2, bins=60, color="steelblue", edgecolor="white", linewidth=0.3)
axes[0].axvline(delta_l2.mean(), color="tomato", linewidth=2, label=f"mean={delta_l2.mean():.2f}")
axes[0].axvline(np.percentile(delta_l2, 5), color="orange", linewidth=1.5, linestyle="--",
                label=f"p5={np.percentile(delta_l2, 5):.2f}")
axes[0].set_xlabel("true delta_z L2 norm")
axes[0].set_ylabel("count")
axes[0].set_title("True delta magnitude distribution")
axes[0].legend(fontsize=8)

# Delta norm by step_curr
step_bins = np.arange(0, min(step_curr.max() + 2, 25))
mean_delta_by_step = [delta_l2[step_curr == s].mean() if (step_curr == s).any() else np.nan
                      for s in step_bins]
axes[1].plot(step_bins, mean_delta_by_step, "o-", color="steelblue", markersize=4)
axes[1].set_xlabel("step_curr")
axes[1].set_ylabel("mean true delta L2")
axes[1].set_title("Delta magnitude vs optimization step")

# Signal-to-noise ratio
axes[2].hist(signal_to_noise_per_dim, bins=60, color="steelblue", edgecolor="white", linewidth=0.3)
axes[2].axvline(1.0, color="tomato", linewidth=1.5, linestyle="--", label="SNR=1 (signal ≈ noise)")
axes[2].axvline(signal_to_noise_per_dim.mean(), color="green", linewidth=2,
                label=f"mean SNR={signal_to_noise_per_dim.mean():.2f}")
frac_low_snr = float(np.mean(signal_to_noise_per_dim < 1.0))
axes[2].set_xlabel("||delta_z|| / noise_floor")
axes[2].set_ylabel("count")
axes[2].set_title(f"Delta SNR vs noise floor\n(σ_T={sigma_tT:.3f}, {frac_low_snr:.1%} below SNR=1)")
axes[2].legend(fontsize=8)

plt.tight_layout()
save_fig("a3_delta_magnitude_noise.png")

msg = (
    f"**Analysis 3 — Delta Magnitude vs Noise Floor**\n"
    f"- True delta L2: mean={delta_l2.mean():.3f}, p5={np.percentile(delta_l2,5):.3f}, "
    f"p95={np.percentile(delta_l2,95):.3f}\n"
    f"- Noise floor σ_T = {sigma_tT:.4f} (fully noised diffusion)\n"
    f"- Effective SNR (||delta||/noise_floor): mean={signal_to_noise_per_dim.mean():.2f}\n"
    f"- Fraction with SNR < 1 (delta buried in noise): {frac_low_snr:.1%}\n"
)
if frac_low_snr > 0.3:
    msg += "- ⚠️  VERDICT: Many deltas are smaller than the diffusion noise floor → hard to recover.\n"
elif frac_low_snr > 0.1:
    msg += "- ⚠️  VERDICT: Some deltas are near the noise floor. Tiny-delta pairs are difficult.\n"
else:
    msg += "- ✅ VERDICT: Deltas are generally above the noise floor.\n"
findings.append(msg)
print(f"  delta_l2 mean={delta_l2.mean():.3f}, SNR mean={signal_to_noise_per_dim.mean():.2f}, "
      f"low-SNR frac={frac_low_snr:.1%}")


# ══════════════════════════════════════════════════════════════════════════════
# ANALYSIS 4 — Condition–Delta correlation heatmap
# ══════════════════════════════════════════════════════════════════════════════
print("\n[5/6] Analysis 4 — Condition–Delta PCA correlation heatmap …")

n_pca = min(10, latent_dim)
pca10 = PCA(n_components=n_pca, random_state=SEED)
delta_pca10 = pca10.fit_transform(delta_true)   # (N, 10)

corr_matrix = np.zeros((conditions.shape[1], n_pca), dtype=np.float32)
for ci in range(conditions.shape[1]):
    for di in range(n_pca):
        mask = np.isfinite(conditions[:, ci]) & np.isfinite(delta_pca10[:, di])
        if mask.sum() > 10:
            corr_matrix[ci, di] = float(np.corrcoef(conditions[mask, ci], delta_pca10[mask, di])[0, 1])

fig, ax = plt.subplots(figsize=(11, 5))
im = ax.imshow(corr_matrix, aspect="auto", cmap="RdBu_r", vmin=-0.5, vmax=0.5)
ax.set_xticks(range(n_pca))
ax.set_xticklabels([f"Δz-PCA{i}\n({pca10.explained_variance_ratio_[i]:.1%})" for i in range(n_pca)],
                   fontsize=8)
ax.set_yticks(range(len(COND_NAMES)))
ax.set_yticklabels(COND_NAMES, fontsize=9)
ax.set_title("Pearson correlation: conditions vs delta_z PCA components\n"
             "(shows which conditions carry signal for which latent directions)")
plt.colorbar(im, ax=ax, fraction=0.03, label="Pearson r")

for ci in range(conditions.shape[1]):
    for di in range(n_pca):
        r = corr_matrix[ci, di]
        if abs(r) > 0.15:
            ax.text(di, ci, f"{r:.2f}", ha="center", va="center", fontsize=7,
                    color="white" if abs(r) > 0.3 else "black")
plt.tight_layout()
save_fig("a4_condition_delta_correlation.png")

max_abs_corr = float(np.abs(corr_matrix).max())
mean_abs_corr = float(np.abs(corr_matrix).mean())
best_cond_idx = int(np.abs(corr_matrix).sum(axis=1).argmax())
best_cond_name = COND_NAMES[best_cond_idx] if best_cond_idx < len(COND_NAMES) else str(best_cond_idx)
worst_cond_indices = np.where(np.abs(corr_matrix).max(axis=1) < 0.05)[0]
worst_cond_names = [COND_NAMES[i] for i in worst_cond_indices if i < len(COND_NAMES)]

msg = (
    f"**Analysis 4 — Condition–Delta PCA Correlation**\n"
    f"- Max |r|: {max_abs_corr:.4f}, mean |r|: {mean_abs_corr:.4f}\n"
    f"- Most informative condition: '{best_cond_name}'\n"
    f"- Conditions with max |r| < 0.05 (near-zero signal): {worst_cond_names}\n"
)
if max_abs_corr < 0.1:
    msg += "- ⚠️  VERDICT: No condition has meaningful linear correlation with delta_z. **Strong ambiguity.**\n"
elif mean_abs_corr < 0.05:
    msg += "- ⚠️  VERDICT: Most correlations are very weak. Signal is sparse across conditions.\n"
else:
    msg += "- ✅ Some conditions carry linear signal. Nonlinear model may extract more.\n"
findings.append(msg)
print(f"  max |r|={max_abs_corr:.4f}, mean |r|={mean_abs_corr:.4f}, "
      f"best condition: '{best_cond_name}'")


# ══════════════════════════════════════════════════════════════════════════════
# ANALYSIS 5 — Latent trajectory smoothness per case
# ══════════════════════════════════════════════════════════════════════════════
print("\n[6/6] Analysis 5 — Latent trajectory smoothness …")

# Encode ALL airfoils (train) once per unique row, track by case+slice
traj = data["train_trajectory"]
all_curr  = traj["pair_curr_airfoils_np"]
slice_c   = traj["pair_slice_curr_np"]
case_c    = traj["pair_case_nums_np"]

# Per-case: encode the rollout airfoils and compute step-to-step L2
rollout_conditions_list = traj.get("case_rollout_conditions_list", [])
rollout_slices_list     = traj.get("case_rollout_slices_list", [])
case_nums_list          = traj["case_nums_np"]

# Sample up to 60 cases
n_cases = min(60, len(case_nums_list))
selected_cases = np.random.choice(len(case_nums_list), size=n_cases, replace=False)

# We need to re-encode rollout airfoils. Use case_rollout_row_indices if available,
# else reconstruct from pair arrays.
# Simple approach: for each case, find all pairs by case_num and sort by slice_curr.
step_sizes_by_case = []
cosine_by_case     = []

for i in selected_cases:
    cn = int(case_nums_list[i])
    mask = case_c == cn
    if mask.sum() < 2:
        continue
    order = np.argsort(slice_c[mask])
    airfoils_case = all_curr[mask][order]           # ordered by slice
    slices_case   = slice_c[mask][order]

    z_case = model.encode_airfoils(bae_model, airfoils_case, DEVICE)
    z_flat = z_case.reshape(len(z_case), -1)

    diffs  = z_flat[1:] - z_flat[:-1]
    norms  = np.linalg.norm(diffs, axis=1)
    step_sizes_by_case.extend(norms.tolist())

    if len(diffs) >= 2:
        d_norm = diffs / (norms.reshape(-1, 1) + 1e-8)
        cos_seq = (d_norm[:-1] * d_norm[1:]).sum(axis=1)   # cosine between consecutive deltas
        cosine_by_case.extend(cos_seq.tolist())

step_sizes_by_case = np.array(step_sizes_by_case, dtype=np.float32)
cosine_by_case     = np.array(cosine_by_case, dtype=np.float32)

fig, axes = plt.subplots(1, 2, figsize=(11, 4))

axes[0].hist(step_sizes_by_case, bins=60, color="steelblue", edgecolor="white", linewidth=0.3)
axes[0].axvline(step_sizes_by_case.mean(), color="tomato", linewidth=2,
                label=f"mean={step_sizes_by_case.mean():.3f}")
axes[0].set_xlabel("L2 distance between consecutive latents (step_size=5)")
axes[0].set_ylabel("count")
axes[0].set_title("Latent step size distribution (train cases)")
axes[0].legend()

axes[1].hist(cosine_by_case, bins=60, color="steelblue", edgecolor="white", linewidth=0.3)
axes[1].axvline(cosine_by_case.mean(), color="tomato", linewidth=2,
                label=f"mean={cosine_by_case.mean():.3f}")
axes[1].axvline(0, color="black", linewidth=0.8, linestyle="--", label="orthogonal")
axes[1].set_xlabel("cosine(delta_t, delta_{t+1})")
axes[1].set_ylabel("count")
axes[1].set_title("Trajectory direction consistency\n(consecutive step cosines in latent space)")
axes[1].legend()

plt.tight_layout()
save_fig("a5_trajectory_smoothness.png")

traj_cos_mean   = float(cosine_by_case.mean())
traj_neg_frac   = float(np.mean(cosine_by_case < 0.0))
step_cv = float(step_sizes_by_case.std() / (step_sizes_by_case.mean() + 1e-8))

msg = (
    f"**Analysis 5 — Latent Trajectory Smoothness**\n"
    f"- Step-to-step L2: mean={step_sizes_by_case.mean():.3f}, CV={step_cv:.2f}\n"
    f"- Consecutive delta cosine: mean={traj_cos_mean:.4f}\n"
    f"- Fraction of trajectory direction reversals (cos < 0): {traj_neg_frac:.1%}\n"
)
if traj_neg_frac > 0.25:
    msg += "- ⚠️  VERDICT: Many direction reversals in latent space trajectories. **Non-monotone paths** → hard to predict next delta.\n"
elif traj_cos_mean < 0.1:
    msg += "- ⚠️  VERDICT: Low directional consistency. Trajectories wander rather than trend in a direction.\n"
else:
    msg += "- ✅ VERDICT: Trajectories have reasonable directional consistency.\n"
findings.append(msg)
print(f"  traj_cos mean={traj_cos_mean:.4f}, neg frac={traj_neg_frac:.1%}, step CV={step_cv:.2f}")


# ══════════════════════════════════════════════════════════════════════════════
# BONUS — Already-computed model metrics from existing CSV
# ══════════════════════════════════════════════════════════════════════════════
metrics_csv = Path(__file__).resolve().parent / "outputs" / "frac100" / "metrics" / "csv" / "latent_step_pair_metrics.csv"
existing_fig_msg = ""
if metrics_csv.exists():
    df_m = pd.read_csv(metrics_csv)
    fig, axes = plt.subplots(1, 3, figsize=(14, 4))

    # delta_cosine by true delta size quartile
    df_m["delta_q"] = pd.qcut(df_m["true_delta_norm_l2"], q=4, labels=["tiny","small","medium","large"],
                               duplicates="drop")
    df_m.groupby("delta_q", observed=True)["delta_cosine"].mean().plot(
        kind="bar", ax=axes[0], color="steelblue", edgecolor="white")
    axes[0].set_title("Model: delta cosine by true delta size")
    axes[0].set_ylabel("mean delta cosine")
    axes[0].axhline(0, color="tomato", linewidth=0.8)
    axes[0].set_xlabel("")

    # direction quality pie
    dq = df_m["direction_quality"].value_counts()
    axes[1].pie(dq.values, labels=dq.index, autopct="%1.0f%%",
                colors=["tomato","orange","steelblue"])
    axes[1].set_title(f"Direction quality\n(n={len(df_m)})")

    # xy_mse by step_curr (first 20 steps)
    by_step = df_m[df_m["step_curr"] < 20].groupby("step_curr")["delta_cosine"].mean()
    axes[2].plot(by_step.index, by_step.values, "o-", color="steelblue", markersize=5)
    axes[2].axhline(0, color="tomato", linewidth=0.8, linestyle="--")
    axes[2].set_xlabel("step_curr")
    axes[2].set_ylabel("mean delta cosine")
    axes[2].set_title("Model: delta cosine vs optimization step")

    plt.tight_layout()
    save_fig("a0_model_prediction_summary.png")

    n_wrong   = int((df_m["delta_cosine"] < 0).sum())
    n_weak    = int((df_m["delta_cosine"] < 0.3).sum())
    n_total   = len(df_m)
    mag_ratio = float(df_m["delta_norm_l2_ratio"].median())
    existing_fig_msg = (
        f"**Existing Model Metrics Summary (from latent_step_pair_metrics.csv)**\n"
        f"- n={n_total} test pairs\n"
        f"- Wrong direction (cosine < 0): {n_wrong} = {n_wrong/n_total:.1%}\n"
        f"- Weak direction (cosine < 0.3): {n_weak} = {n_weak/n_total:.1%}\n"
        f"- Median magnitude ratio (pred/true): {mag_ratio:.3f}  "
        f"({'underpredicted ↓' if mag_ratio < 0.8 else 'overpredicted ↑' if mag_ratio > 1.2 else 'ok'})\n"
    )


# ══════════════════════════════════════════════════════════════════════════════
# Write summary
# ══════════════════════════════════════════════════════════════════════════════
summary_lines = [
    "# Delta Learning Debug — Summary\n",
    f"model_b_onestep | step_compression=5 | N_train_pairs={N}\n",
    "",
]
if existing_fig_msg:
    summary_lines += ["---", "", existing_fig_msg, ""]
summary_lines += ["---", ""]
for i, f in enumerate(findings):
    summary_lines.append(f"### Finding {i+1}\n")
    summary_lines.append(f)
    summary_lines.append("")

# Overall verdict
all_text = "\n".join(findings)
n_warnings = all_text.count("⚠️")
n_ok       = all_text.count("✅")
summary_lines += [
    "---",
    f"## Overall: {n_warnings} warnings, {n_ok} OK",
    "",
    "### What to try next:",
]
if r2_mean < 0.05 or knn_mean < 0.1:
    summary_lines.append("- ❗ **Add more conditions** (current state is too ambiguous for the model to learn from).")
    summary_lines.append("  Candidates: `cl_val`, `area_current`, `cd_val_current`, direction from previous step.")
if traj_neg_frac > 0.25:
    summary_lines.append("- ❗ **Momentum conditioning** — pass z_prev-z_curr as extra input to give the model trajectory context.")
if frac_low_snr > 0.1:
    summary_lines.append("- ❗ **Noise schedule** — consider a lower σ_T to not bury small deltas in noise.")
if mag_ratio < 0.5 if existing_fig_msg else False:
    summary_lines.append("- ❗ **Delta gain** — model severely underpredicts magnitude. Try ROLLOUT_GEOMETRY_DELTA_GAIN > 1.")

summary_path = OUT_DIR / "summary.md"
summary_path.write_text("\n".join(summary_lines))
print(f"\n  summary written: {summary_path}")

print(f"\n✅ Debug complete. All outputs in: {OUT_DIR}")
print(f"   Findings: {n_warnings} warnings, {n_ok} OK")
