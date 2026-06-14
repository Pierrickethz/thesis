#!/usr/bin/env bash
# Model_Diagnose — one-shot (model_a) vs stepwise (gradient) at full training (n748).
# Prereq: gradient n748 done (continue bash) AND model_a n748 re-run once WITH the npz export.
set -euo pipefail
REPO=/cluster/home/pdeboer/thesis/my_code/intermediate_model
cd "$REPO/.." && git pull --ff-only

# 1) model_a n748 -> writes diag_predictions_a.npz into its output dir (needed by the diagnostic).
#    This re-run trains the model_a DDM at n748, seed 42 (~min, AE is loaded not trained).
#    FAST alternative (NO retrain) if checkpoint_ddm still holds a full-data model_a:
#       MODEL_A_LOAD_DDM=1 MODEL_A_NCASES=748 MODEL_A_SEED=42 python -u run_pipeline.py
cd "$REPO/model_a_newAE_kopie_new"
MODEL_A_NCASES=748 MODEL_A_SEED=42 python -u run_pipeline.py

# 2) the unified comparison (same cases, same metric code, same frozen AE for both models)
cd "$REPO/Model_Diagnose"
python -u run_diagnose.py \
  --gradient_ckpt "$REPO/gradient_diffusion_model/outputs/gradient_ddpm_cp128_x0_progress_n748/best.pt" \
  --model_a_dir   "$REPO/dataefficiency/outputs/model_a_newAE_kopie_new_n748" \
  --out outputs --device cuda --k_samples 8

echo "DONE -> Model_Diagnose/outputs/{comparison_summary.json, report.md, plots/*.png}"
