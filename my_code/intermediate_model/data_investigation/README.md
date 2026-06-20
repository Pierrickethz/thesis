# Data Investigation: Upper-Surface Smoothness

This folder contains a focused check for the hypothesis:

> the vanilla diffusion rollout becomes too smooth in the upper-middle airfoil
> surface after roughly 50 percent trajectory progress.

The script compares two trajectories for the same training case:

- `vanilla_ddpm_rollout`: autoregressive inference from the gradient diffusion checkpoint
- `slsqp_training_data`: the stored optimization trajectory used to build the gradient-model data

For every trajectory step it selects the upper surface in a normalized chord window
(`x=0.35..0.75` by default), then writes:

- `second_diff_l2_rms`: RMS norm of discrete XY second differences
- `d2y_dx2_l2_rms`: RMS second derivative of the resampled upper surface y(x)

Run from this folder:

```bash
python upper_surface_smoothness.py \
  --checkpoint ../other/gradient_diffusion_model/outputs/gradient_ddpm_frac100/best.pt \
  --data-dir /path/to/biased_data \
  --ae-checkpoint /path/to/model_a_newAE_kopie/checkpoint_ae/ae_state_dict.pt \
  --split train \
  --case-index 0 \
  --delta-clip 0.0 \
  --dense-ddpm \
  --out outputs/vanilla_train_case0
```

Outputs:

- `upper_surface_smoothness.csv`
- `second_diff_l2_rms_over_progress.png`
- `d2y_dx2_l2_rms_over_progress.png`
- `airfoil_snapshots_upper_region.png`
- `summary.json`

With `--dense-ddpm`, it also writes:

- `dense_ddpm_inference_steps.csv`
- `dense_ddpm_d2y_dx2_l2_rms_vs_training.png`
- `dense_ddpm_second_diff_l2_rms_vs_training.png`
- `dense_ddpm_airfoil_snapshots.png`

Use `--case-num` for a specific case, or `--case-index` to pick by sorted case order.
Use `--x-lo` and `--x-hi` to move the yellow measured region.
Use `--dense-transition-index` to choose which trajectory transition gets the full
1000-step ancestral DDPM trace (`-1` means the final transition).
