# Test Inference Delta MSE Progress

Diagnostic for Model B / step5 inference quality over DDPM timesteps.

It measures whether the model's clean delta estimate converges toward the true
delta during denoising. The recommended mode is `teacher_forced`, which evaluates
one-step denoising at every timestep:

```bash
cd /cluster/home/pdeboer/thesis_clean

python my_code/intermediate_model/test_inference_delta_mse_progress/test_inference_delta_mse_progress.py \
  --split test \
  --batch-size 128 \
  --device cuda \
  --mode teacher_forced \
  --out my_code/intermediate_model/test_inference_delta_mse_progress/outputs
```

Outputs:

- `test_teacher_forced_normalized_delta_mse_progress.png`
- `test_teacher_forced_raw_delta_mse_progress.png`
- `test_teacher_forced_normalized_delta_magnitude_progress.png`
- `test_teacher_forced_raw_delta_magnitude_progress.png`
- CSV summaries for MSE and delta magnitude over all 1000 timesteps.

Interpretation:

- MSE target line is `0`, because the true delta has zero prediction error.
- Delta-magnitude plots include a red horizontal true-target line.
- A well-learned denoising model should move toward lower MSE as inference
  progress goes from noisy `t999` to clean `t0`.
