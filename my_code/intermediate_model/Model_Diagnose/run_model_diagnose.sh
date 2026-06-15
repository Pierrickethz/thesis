#!/usr/bin/env bash
# Model_Diagnose — one-shot (model_a) vs stepwise (gradient) at full training (n748).
# Prereq: gradient n748 done (continue bash) AND model_a n748 re-run once WITH the npz export.
set -euo pipefail
REPO=/cluster/home/pdeboer/thesis/my_code/intermediate_model
cd "$REPO/.." && git pull --ff-only

# 1) model_a: LOAD the saved DDM checkpoint (checkpoint_ddm/ = the most recent full-data run)
#    and run inference only -> writes diag_predictions_a.npz. NO training, NO run_pipeline.
cd "$REPO/model_a_newAE_kopie_new"
python -u model_a_diag.py \
  --out "$REPO/dataefficiency/outputs/model_a_newAE_kopie_new_n748" --device auto

# 2) the unified comparison (same cases, same metric code, same frozen AE for both models)
#    --ae_floor omitted -> uses ae.forward() (recon_direct), which gives the TRUE shared floor
#    matching model_a's own evaluate_bezier_autoencoder (~7.5e-7).
cd "$REPO/Model_Diagnose"
python -u run_diagnose.py \
  --gradient_ckpt "$REPO/dataefficiency/outputs/gradient_ddpm_cp128_x0_progress_n748/best.pt" \
  --model_a_dir   "$REPO/dataefficiency/outputs/model_a_newAE_kopie_new_n748" \
  --out outputs --device cuda --k_samples 8

echo "DONE -> Model_Diagnose/outputs/{comparison_summary.json, report.md, plots/*.png}"
