# AE_Comparison

Compares three geometry autoencoders with the same roundtrip task:

```text
xy -> latent representation -> xy reconstruction
```

Models:

- Bezier AE from `model_a_newAE_kopie_new/checkpoint_ae/ae_state_dict.pt`
- SDF AE using the `model_kandidat1_1_channelwise` code path, with fallback to `model_kandidat1_1_channelwise_ddm_new`
- SDF AE using the `model_kandidat1_1_bestae` code path

The SDF AEs are trained inside this folder on the same selected 200 training cases by default. The Bezier AE is loaded from its existing checkpoint.

## Cluster run

```bash
cd /cluster/home/pdeboer/thesis/my_code/intermediate_model/AE_Comparison
./run_ae_comparison.sh
```

Useful overrides:

```bash
N_TRAIN_CASES=200 N_VAL_CASES=50 EPOCHS=500 DEVICE=cuda FORCE_RETRAIN_SDF=1 ./run_ae_comparison.sh
```

## Outputs

- `outputs/metrics/ae_reconstruction_metrics.json`
- `outputs/metrics/ae_reconstruction_per_sample.csv`
- `outputs/selected_samples.json`
- `outputs/plots/bezier_cp128_xy_latent_xy.png`
- `outputs/plots/sdf_channelwise_xy_latent_xy.png`
- `outputs/plots/sdf_bestae_xy_latent_xy.png`
