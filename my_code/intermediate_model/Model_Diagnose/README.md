# Model_Diagnose — one-shot (model_a) vs. stepwise (gradient) diffusion comparison

A unified, **apples-to-apples** diagnostic that compares the two airfoil diffusion models at
**full training (n748)** on the shared held-out test cases, with the same metric code and the
same frozen Bézier AE for both. Mirrors the `model_b_newAE_kopie` diagnostic *themes* (delta
magnitude, direction, rollout accumulation, AoA error, geometry/AE-floor) and adds a
distributional/coverage theme, following a literature review of generative-model comparison.

## The two models
| | model_a (`model_a_newAE_kopie_new`) | gradient (`gradient_diffusion_model`, `x0_progress`) |
|---|---|---|
| paradigm | **one-shot**: z_init → z_final in one diffusion sample | **stepwise**: predicts Δz per step, **autoregressive rollout** |
| AoA | geometry sampler runs **fixed-alpha** (DDM_WEIGHTS=(1,0) → echoes the input AoA, not a prediction); AoA is predicted by a **separate decoupled head** `aoa_head.pt` | decoupled diffusion head `aoa_head.pt` (same architecture). **Fair AoA = head-vs-head** (both predict final AoA over the 140 cases) |
| both share | the same wavy 128-CP Bézier AE, the same test cases (140), the same conditions | |

## Fairness principles (from the methodology review)
1. **Shared endpoints only for headline numbers** — final latent, decoded final airfoil (x,y),
   final AoA. Per-step metrics are a *diagnostic for the stepwise model only*; model_a appears
   as a single point / horizontal line (its one shot = "one giant step").
2. **Subtract the shared AE floor** — every accuracy metric is reported **relative to the AE
   reconstruction floor** (encode→decode the true final), so A-vs-B differences reflect the
   *generative* gap, not the shared AE.
3. **Baselines**: `z_init` ("do-nothing") and `mean-shape` bound how much each model adds; the
   mean-shape is exactly where a regression-to-the-mean failure collapses.
4. **Matched stochasticity** — K samples per case from *both* models for any diversity/
   distribution metric; report mean-of-K and best-of-K for accuracy.

## Themes, metrics, plots
| Theme | Key metrics | Plot |
|---|---|---|
| **1 Δ-Magnitude** | magnitude ratio `r=‖Δz_pred‖/‖Δz_true‖` (median+IQR), signed-mag bias, **Var(Δz_pred)/Var(Δz_true)** (mode-averaging fingerprint) | pred-vs-true magnitude scatter (`y=x`, A & B) |
| **2 Direction** | cosine(Δz_pred,Δz_true): **raw** and **whitened** (per-dim std), vs chance(0) | cosine histograms (raw \| whitened panels) |
| **3 Accumulation** | error-vs-progress curve `e(i)` (gradient), growth slope, teacher-forced vs free-running gap; **final-state error A(one-shot) vs B(rollout)** | error-vs-progress curve + A & do-nothing as horizontal lines |
| **4 AoA** | MAE, RMSE, bias, corr, **R²-to-`y=x`**; coupled(A) vs decoupled(B) | pred-vs-true AoA scatter + Bland–Altman inset |
| **5 Geometry vs floor** | coord MSE, **Chamfer**, Hausdorff, per-descriptor errors (thickness/camber/area/LE-radius/TE-angle), all **/ AE-floor** | grouped bar chart with AE-floor baseline |
| **6 Distribution/coverage** | descriptor-space **Sliced-W1**, energy dist, **MMD²(+perm p)**, **Density & Coverage** (Naeem 2020), per-condition **diversity** | 2-D descriptor-space coverage scatter (real + A + B) + per-descriptor histograms |

## Layout
```
Model_Diagnose/
  common.py        # reuse gradient airfoil helpers + descriptors, whitening, AE-floor, baselines
  dist_metrics.py  # SW-1, energy, MMD, density/coverage, diversity (pure numpy)
  adapters.py      # load each full checkpoint -> uniform per-case records
  compare.py       # 6-theme metric suite from records (identical code for both models)
  plots.py         # the 6 comparison plots
  run_diagnose.py  # orchestrate -> outputs/comparison_summary.json + report.md + plots/
  run_model_diagnose.sh
```

## Run (on the cluster, after the n748 runs finish) — NO retraining
Both models are loaded from their **saved checkpoints**:
- gradient: per-run `best.pt` (e.g. `gradient_ddpm_cp128_x0_progress_n748/best.pt`)
- model_a: the fixed `model_a_newAE_kopie_new/checkpoint_ddm/` (the most recent full-data run)

```bash
# 0) model_a: load checkpoint_ddm + infer (NO training) -> diag_predictions_a.npz
cd ../model_a_newAE_kopie_new
python -u model_a_diag.py --out ../dataefficiency/outputs/model_a_newAE_kopie_new_n748 --device auto

# 1) the unified comparison
cd ../Model_Diagnose
python -u run_diagnose.py \
  --gradient_ckpt ../gradient_diffusion_model/outputs/gradient_ddpm_cp128_x0_progress_n748/best.pt \
  --model_a_dir   ../dataefficiency/outputs/model_a_newAE_kopie_new_n748 \
  --out outputs --device cuda --k_samples 8
```
Or just `bash run_model_diagnose.sh`. Outputs land in `Model_Diagnose/outputs/` (metrics JSON +
`report.md` + `plots/`). `model_a_diag.py` reloads the trained weights only — it never trains.

## References (methodology review)
Naeem et al. 2020 (Density & Coverage); Sajjadi 2018 / Kynkäänniemi 2019 (precision/recall);
Gretton 2012 (MMD); "Sample-based statistical distances for generative models in science" 2024
(SW/MMD for low-data); Graves & Farimani 2024 "Airfoil Diffusion" (Chamfer); Chen et al. 2020
"BézierGAN"; Liu et al. 2024 "AFBench" (diversity 𝒟, smoothness ℳ); exposure-bias / rollout
accumulation (Bengio 2015 scheduled sampling; "Why Exposure Bias Matters" 2022). FID is
deliberately **not** used (meaningless features + unstable covariance at N≈140).
