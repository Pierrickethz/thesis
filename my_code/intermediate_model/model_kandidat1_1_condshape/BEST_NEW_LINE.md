Best New Side Branch: `model_kandidat1_1_condshape`

Status:
- Best new side branch after the main champion.
- Keep for follow-up experiments and comparisons.
- Do not replace the main champion with this model.

Reference metrics:
- `generated_samples = 140`
- `sdf_mse = 0.00011934574992795076`
- `sdf_mae = 0.00613358739231314`
- `latent_mse = 0.002888959859098707`
- `aoa_mae = 2.409886360168457`
- `aoa_rmse = 2.8660346945160144`
- `aoa_corr = 0.20467245242690324`
- `contour_extraction_success_rate = 1.0`

Why this branch is worth keeping:
- Best result among the new information-rich variants.
- Better than `condaug` and `condgeom`.
- Geometry is much closer to target than the other recent variants.

Current ranking:
1. Main champion: `model_kandidat1_1`
2. Best new side branch: `model_kandidat1_1_condshape`

Suggested next experiments from this branch:
- multiple seeds
- `condshape + small geometry surrogate loss`
