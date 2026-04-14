# model_kandidat1_1_rect_sdf_48x192

Rectangular SDF variant of kandidat1_1.

Key changes:
- keeps 2D signed-distance fields
- uses anisotropic grid H=48, W=192
- uses spatial AE latent size 12x48 with 4 channels
- preserves the same Model-A style outputs: chain plots, true-vs-generated plots, metrics JSON/CSV

Expected output folder:
- outputs/model_kandidat1_1_rect_sdf_48x192/frac100

Expected checkpoint/cache folders:
- my_code/checkpoints/model_kandidat1_1_rect_sdf_48x192
- my_code/cache/model_kandidat1_1_rect_sdf_48x192
