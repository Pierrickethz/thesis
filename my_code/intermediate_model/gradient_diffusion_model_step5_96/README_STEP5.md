# Gradient Diffusion Step5 Isolation

This folder is an isolated copy of `gradient_diffusion_model` for testing
overlapping 5-step latent deltas.

Training pairs are overlapping:

- `x0 -> x5`
- `x1 -> x6`
- `x2 -> x7`

The first N50 run is:

```bash
cd /cluster/home/pdeboer/thesis/my_code/intermediate_model/gradient_diffusion_model_step5
./run_step5_n50.sh
```

After the checkpoint exists:

```bash
cd /cluster/home/pdeboer/thesis/my_code/intermediate_model/gradient_diffusion_model_step5
./eval_step5_n50.sh
```
