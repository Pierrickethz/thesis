# gradient_diffusion_model

Variant note: this duplicate is `gradient_diffusion_model_joint_aoa`. It keeps the
trajectory `delta_z` geometry task, but changes AoA to model_a_newAE_kopie-style
joint diffusion: the shared UNet predicts both geometry and `alpha_next` (not
`delta_alpha`) with separate geometry/AoA noise schedules.

Plain baseline for a **gradient-conditioned diffusion model** on Bezier-AE latent trajectory steps.

It trains on optimization trajectory pairs:

```text
z_current -> z_next
目标/target: delta_z = z_next - z_current
condition: c = [mach, reynolds, cl_target, min_area]
extra condition: gradient proxy = previous latent step z_current - z_previous
```

Important: this folder does **not** magically recover the true SLSQP adjoint gradient. The Diniz dataset stores optimization trajectory slices. Unless you saved the actual optimizer gradient during data generation, the code uses a simple trajectory-gradient proxy: the previous optimization step direction. This is useful as a first simple experiment, but it is not the exact SLSQP gradient.

## Why this matches the paper idea

The paper uses all airfoils on optimization trajectories to train a Bezier latent diffusion model. It reports that the optimization changes are strongest early in the trajectory and then shrink, and that Bezier-variable changes along trajectories can be analyzed statistically. This code builds consecutive trajectory pairs from the same `case_num` / `slice_num` ordering and trains a DDPM to generate the next latent step.

## Folder

```text
gradient_diffusion_model/
├── run_train.py
├── README.md
└── gradient_diffusion_model/
    ├── __init__.py
    ├── bezier_autoencoder.py
    ├── config.py
    ├── dataset.py
    ├── diffusion.py
    ├── sample.py
    ├── train.py
    ├── unet.py
    └── utils.py
```

## Train

Edit `run_train.py` and set:

```python
ae_checkpoint = "/path/to/your/trained_bezier_ae.pt"
```

Then run:

```bash
python run_train.py
```

Or directly:

```bash
python -m gradient_diffusion_model.train \
  --data_dir /cluster/home/pdeboer/thesis/external/OptimizingDiffusionSciTech2024-main/data/biased_data \
  --ae_checkpoint /path/to/your/trained_bezier_ae.pt \
  --output_dir outputs/gradient_ddpm \
  --epochs 200 \
  --step 1
```

## Sample

```bash
python -m gradient_diffusion_model.sample \
  --checkpoint outputs/gradient_ddpm/best.pt \
  --data_dir /cluster/home/pdeboer/thesis/external/OptimizingDiffusionSciTech2024-main/data/biased_data \
  --ae_checkpoint /path/to/your/trained_bezier_ae.pt \
  --split val \
  --num 16 \
  --out_npz samples_gradient_ddpm.npz
```

## What to replace later for true gradients

In `dataset.py`, replace this line:

```python
grad_proxy_airfoils = current_airfoils - prev_airfoils
```

with real SLSQP/adjoint gradients saved from data generation, preferably in the same latent shape as `z_current`.

Then the model becomes closer to:

```text
(delta_z_t, real_gradient_z, z_current, condition, timestep) -> noise
```
