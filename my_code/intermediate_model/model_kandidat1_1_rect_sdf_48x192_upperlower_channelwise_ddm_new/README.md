# model_kandidat1_1_rect_sdf_48x192_chordwise

Rectangular SDF variant of kandidat1_1 with a chordwise shape code.

Key changes:
- keeps 2D signed-distance fields
- uses anisotropic grid H=48, W=192
- compresses the encoder output into a chordwise latent size 4x48 with 4 channels
- expands this strip latent back to the rectangular decoder grid before SDF reconstruction
- preserves the same Model-A style outputs: chain plots, true-vs-generated plots, metrics JSON/CSV

Expected output folder:
- outputs/model_kandidat1_1_rect_sdf_48x192_chordwise/frac100

Expected checkpoint/cache folders:
- my_code/checkpoints/model_kandidat1_1_rect_sdf_48x192_chordwise
- my_code/cache/model_kandidat1_1_rect_sdf_48x192_chordwise


Channelwise multi-DDM variant: trains one DDM per latent channel and ensembles them into one final latent for evaluation and plotting.
