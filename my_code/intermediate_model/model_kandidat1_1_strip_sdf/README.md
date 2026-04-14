# model_kandidat1_1_strip_sdf

Strip-SDF Variante von `model_kandidat1_1`.

## Idee
Statt eines 2D SDF-Grids wird ein Airfoil als 1D Strip-Repräsentation gespeichert:
- Kanal 0: `y_upper(x)`
- Kanal 1: `y_lower(x)`
- feste `x`-Stützstellen über die Chord

Damit bleibt die gleiche Model-A-Analogie erhalten:
- initiales Airfoil -> konditionierender Strip
- finales Airfoil -> Ziel-Strip
- AE auf Strip-Repräsentation
- Diffusion im latenten Raum
- gleiche Outputs für Plots und Generation-Metriken

## Wichtige Dateien
- `components/strip_sdf.py`: Strip-Repräsentation, Konvertierung und Strip-AE
- `components/unet1D_a.py`: 1D UNet für latente Strip-Sequenzen
- `components/sampler1D_a.py`: Diffusionssampler
- `pipeline.py`: Datenvorbereitung und Cache-Erzeugung
- `model.py`: Training, Evaluation, Plot-Erzeugung
- `metrics.py`: Generation-Metriken und Geometriestatistiken
- `plotting/plotting_a.py`: Chainplots, true-vs-generated, AE-Rekonstruktionen
- `run_pipeline.py`: CPU-Run analog zu kandidat1_1

## Outputs
Die Output-Logik ist bewusst ähnlich gehalten wie in `model_kandidat1_1`:
- `metrics/generation_metrics_a_new.json`
- `metrics/block_a_reconstruction_shape_metrics_a_new.json`
- `metrics/block_a_airfoil_statistics_per_sample_a_new.csv`
- `plots/strip_test/true_vs_generated_airfoils_a_new.png`
- `plots/strip_test/latent_chain_a_new.png`
- `plots/strip_test/forward_diffusion_strip_a_new.png`
- `plots/strip_test/reverse_diffusion_strip_a_new.png`

## Wichtige Unterschiede zu kandidat1_1
- Repräsentation ist 1D Strip statt 2D SDF
- AE ist 1D Conv-AE
- Diffusions-UNet ist 1D
- Rekonstruktion zurück zu Airfoil erfolgt direkt aus Upper/Lower-Strips

