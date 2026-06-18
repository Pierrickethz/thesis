# Gradient Diffusion Model Step5 - mental model

This note explains what the `gradient_diffusion_model_step5` model is learning,
what "training" and "generation" mean in this codebase, and how this relates to
Gabe's Gradient Diffusion idea.

## One-sentence summary

The model learns to generate a latent update

```text
delta_z = z_{i+5} - z_i
```

conditioned on the current airfoil latent state `z_i`, trajectory/flow
conditions, angle-of-attack conditioning, and a gradient proxy. During inference,
the generated `delta_z` is added back to `z_i`:

```text
z_pred = z_i + predicted_delta_z
```

The autoencoder then decodes `z_pred` back into an airfoil.

## What Step5 means

The isolated Step5 folder trains on compressed trajectory updates:

```text
z_0 -> z_5
z_1 -> z_6
z_2 -> z_7
...
```

These training pairs are overlapping. This is intentional.

So a single training example contains:

```text
current latent: z_i
target latent:  z_{i+5}
target update:  delta_z = z_{i+5} - z_i
```

This matches the Gradient Diffusion idea of learning optimization updates, but in
our case the update lives in the Bezier-AE latent space, not directly in topology
pixels or airfoil coordinates.

## Relation to Gabe's Gradient Diffusion paper

Gabe's method:

```text
seed/intermediate design + conditions + noise -> DDIM denoising -> gradient update
```

Our Step5 model:

```text
z_i + conditions + noisy delta_z_t -> UNet/DDIM -> predicted delta_z
```

Conceptually this is the same central idea:

```text
learn/generate optimization updates, then apply them iteratively
```

Important differences:

- Gabe works on topology-optimization design fields; we work in airfoil AE latent space.
- Gabe describes the standard DDPM target as predicting added noise; our best arms often use `prediction_type="x0"`, meaning the UNet predicts the clean update directly.
- Gabe uses DDIM inference, described with 10 denoising steps; our current evaluation/rollout often uses DDIM-5.
- Gabe's noise augmentation is not the same as DDPM `q_sample`. In our code, DDPM `q_sample` always noises the target update. Gabe's noise augmentation additionally perturbs the seed/intermediate design and adjusts the target update.

## Data object names

Typical tensors in one dataset item:

```text
z_current      current latent z_i
z_next         target latent z_{i+5}
delta          normalized target update delta_z
grad           gradient/proxy-gradient condition
c              flow/design condition vector
alpha          alpha/AoA conditioning value
z_initial      optional history condition
z_from_initial optional history condition, z_current - z_initial
```

The model does not directly output an airfoil. It outputs a normalized latent
update.

## Training: what does the model learn?

Training happens in `DDPM.loss(...)` in:

```text
gradient_diffusion_model/diffusion.py
```

For each batch, the clean target update is:

```python
x0 = batch["delta"]
```

This `x0` is the normalized version of:

```text
true delta_z = z_{i+5} - z_i
```

Then the code samples a random diffusion timestep:

```python
t = torch.randint(0, self.timesteps, (batch_size,))
```

and applies forward diffusion:

```python
x_t, noise = self.q_sample(x0, t)
```

The formula inside `q_sample` is:

```text
x_t = sqrt(alpha_bar_t) * x0 + sqrt(1 - alpha_bar_t) * epsilon
```

Meaning:

```text
clean delta_z -> noisy delta_z_t
```

The UNet then receives:

```text
noisy delta_z_t
grad condition
z_current
c
alpha
t
optional history conditions
```

and predicts either:

```text
epsilon  if prediction_type == "epsilon"
x0       if prediction_type == "x0"
```

For the current strong arms, `prediction_type="x0"` is common. In that case the
model learns:

```text
UNet(noisy delta_z_t, conditions, t) ~= clean delta_z
```

The main training loss is MSE between model output and the target. Extra losses
can be added, for example:

```text
direction_loss
log_mag_loss
direction_vector_loss
```

These extra losses encourage the generated update to point in a better latent
direction and have a more realistic magnitude.

## q_sample is not an optimization step

This is a common source of confusion.

`q_sample` does not move the airfoil toward the target. It only corrupts the true
latent update with diffusion noise:

```text
true delta_z -> noisy delta_z_t
```

So if we visualize:

```text
z_i + noisy delta_z_t
```

that is not a real optimizer state. It is only a visualization of a corrupted
latent update applied to the current latent.

## Generation: what happens at inference?

Generation means:

```text
start from random noise and denoise it into predicted delta_z
```

The main fast sampler is `ddim_sample(...)` in:

```text
gradient_diffusion_model/diffusion.py
```

It starts with:

```python
x = torch.randn(shape)
```

This is random noise in the normalized delta-z latent space.

Then it chooses a short sequence of timesteps. With `num_steps=5`, the code uses
roughly:

```text
999 -> 799 -> 599 -> 400 -> 200 -> 0
```

At each step, the UNet estimates a clean update `x0` and the corresponding noise
direction `eps`. The DDIM update is:

```text
x_{t_prev} = sqrt(alpha_bar_{t_prev}) * x0
           + sqrt(1 - alpha_bar_{t_prev}) * eps
```

With `eta=0.0`, this is deterministic apart from the initial random noise.

At the end:

```text
x ~= predicted clean delta_z_norm
```

Then the code unnormalizes:

```python
delta = delta_norm * d_std + d_mean
```

and applies the update:

```python
z_pred = z_current + delta
```

Finally, the AE decodes:

```python
airfoil_pred = ae.decode_z(z_pred)
```

## DDPM sample vs DDIM sample

There are two samplers in `diffusion.py`.

`sample(...)`:

```text
full DDPM reverse sampling
999 -> 998 -> ... -> 0
stochastic at every step
slower
```

`ddim_sample(...)`:

```text
fast DDIM sampling
few large jumps, e.g. 5 steps
default eta=0.0, no extra stochastic noise per step
used for evaluation/rollout in many current runs
```

Both return the same type of object:

```text
predicted normalized delta_z
```

Neither returns an airfoil directly.

## Optimization chain vs diffusion chain

There are two different chains.

Diffusion chain:

```text
random/noisy delta_z -> denoised delta_z -> predicted delta_z
```

This happens inside one call to `sample(...)` or `ddim_sample(...)`.

Optimization or rollout chain:

```text
z_0 -> z_5_pred -> z_10_pred -> z_15_pred -> ...
```

This happens only when we call the model repeatedly and feed each predicted
latent state back in as the next `z_current`.

So:

```text
DDIM intermediate states are not optimization states.
```

They are intermediate denoising states of the generated update.

## What the evaluation functions mean

`test_evaluation_delta(...)`:

```text
tests the denoising/training objective on held-out batches
```

It calls:

```python
sampler.loss(unet, batch)
```

This is useful as a technical test loss, but it is not the main practical quality
measure. It does not decode airfoils.

`evaluate_generation_delta(...)`:

```text
generates predicted delta_z with sample/ddim_sample
adds it to z_current
decodes the resulting latent
compares generated airfoil against target airfoil
```

This is closer to the practical question:

```text
Does the model generate a good next airfoil?
```

Rollout evaluation is even more important when judging final model quality,
because small one-step errors can compound over multiple autoregressive updates.

## Current explanatory plots

`train_with_q_sample.png`:

```text
z_i | z_i + noisy delta_z_t | z_i + predicted delta_z | z_{i+5}
```

This plot explains training/noising. The noisy column is not an optimization
step. It is a corrupted latent update visualized as an airfoil.

`generating_delta_sampler_ddim.png`:

```text
initial current airfoil | t=999 | t=500 | t=350 | t=5 | initial + x0_pred | target next
```

This plot explains DDIM generation of the update. The purple intermediate
airfoils are:

```text
z_current + current DDIM delta sample
```

They are denoising states, not true optimizer states.

## Why the model can learn

The training dataset contains many trajectory updates, not just final airfoils.
Each optimized trajectory gives many examples of:

```text
from this state, under these conditions, this was the next useful update
```

The diffusion model learns the conditional distribution of those updates:

```text
p(delta_z | z_current, grad, c, alpha, history)
```

Because it sees noisy versions of the target update at many timesteps, it learns
how to recover plausible clean updates from noise. During inference, this learned
denoising process can start from pure noise and produce a likely update for the
given current state and conditions.

## Important caveats

- The gradient condition is a proxy, not necessarily the true SLSQP adjoint gradient.
- The model predicts in AE latent space; decoder nonlinearities can make
  intermediate visualizations look odd.
- A good one-step loss does not guarantee a good rollout.
- DDIM denoising states should not be interpreted as physical optimizer states.
- `prediction_type="x0"` means the model predicts clean delta directly, even if
  some older metric labels still say "epsilon".

## Useful code locations

```text
gradient_diffusion_model/diffusion.py
  q_sample
  loss
  sample
  ddim_sample

gradient_diffusion_model/metrics.py
  test_evaluation_delta
  evaluate_generation_delta

gradient_diffusion_model/rollout.py
  autoregressive rollout over multiple predicted updates

gradient_diffusion_model/plotting.py
  train_with_q_sample plot
  generating_delta_sampler_ddim plot

run_arm.py
  arm definitions and training hyperparameters
```
