# Bottlenecks Gradient Diffusion Model

Stand: 2026-06-15

Dieses Dokument sammelt die aktuellen Engpaesse des Gradient-Diffusion-Modells separat von `ModelABC.md`. Ziel ist, die Diagnose fortlaufend zu pflegen: Was ist der Bottleneck, welche Evidenz haben wir, welche Tests haben geholfen, und welche naechsten Hebel sind sinnvoll.

## Aktueller bester Geometry-Run

Aktueller Champion:

```text
my_code/intermediate_model/gradient_diffusion_model/outputs/gradient_ddpm_cp128_x0_progress_logmag_frac100
```

Der Run `x0_progress_logmag` ist aktuell der beste Gradient-Diffusion-Geometry-Run.

Vergleich zum vorherigen Champion:

| Run | one-step XY-MSE | clipped rollout mean | rollout median | rollout p90 |
|---|---:|---:|---:|---:|
| `x0_progress` | `5.317e-05` | `5.028e-05` | `3.627e-05` | `8.140e-05` |
| `x0_progress_logmag` | `5.272e-05` | `4.101e-05` | `2.587e-05` | `6.516e-05` |

Interpretation: `logmag` verbessert den lokalen one-step MSE nur minimal, aber den Rollout deutlich. Der Gewinn ist also rollout-seitig und spricht fuer bessere Schrittgroessen-/Magnitude-Kalibrierung im autoregressiven Betrieb.

Nach der vollstaendigen `diag_pipeline` auf `x0_progress_logmag`:

- full rollout: `4.246e-05` mean, `2.666e-05` median, `6.435e-05` p90
- one-step: `5.272e-05`
- globale `magnitude_ratio_median`: `0.972`
- per-dim dispersion: `0.908`, also etwas mean-reverting/unterdispers
- bester Sampler-Sweep: `DDIM-5 x8` mit `5.302e-05` one-step sweep

Wichtige Dateien:

```text
my_code/intermediate_model/gradient_diffusion_model/outputs/gradient_ddpm_cp128_x0_progress_logmag_frac100/metrics/metrics_summary_readable.json
my_code/intermediate_model/gradient_diffusion_model/outputs/gradient_ddpm_cp128_x0_progress_logmag_frac100/plots/rollout_eval_clip0.075.json
my_code/intermediate_model/gradient_diffusion_model/outputs/gradient_ddpm_cp128_x0_progress_logmag_frac100/sampler_sweep/sampler_sweep.json
```

## Bottleneck 1: Asymmetrische Lengthscale-Generation

Die zentrale Diagnose zeigt: Der verbleibende Engpass ist nicht globale Rollout-Magnitude, sondern der Aufbau neuer kurzskaliger Welligkeit.

Wichtigster Plot:

```text
my_code/intermediate_model/gradient_diffusion_model/outputs/gradient_ddpm_cp128_x0_progress_logmag_frac100/diag_waviness/W3_case_progress_lengthscale_bottleneck.png
```

Detailplots:

```text
my_code/intermediate_model/gradient_diffusion_model/outputs/gradient_ddpm_cp128_x0_progress_logmag_frac100/diag_waviness/W1_direction_and_scatter.png
my_code/intermediate_model/gradient_diffusion_model/outputs/gradient_ddpm_cp128_x0_progress_logmag_frac100/diag_waviness/W2_diagnosis_by_direction.png
my_code/intermediate_model/gradient_diffusion_model/outputs/gradient_ddpm_cp128_x0_progress_logmag_frac100/diag_oracle_magnitude/oracle_magnitude_by_waviness.png
```

Zugehoerige Tabellen:

```text
my_code/intermediate_model/gradient_diffusion_model/outputs/gradient_ddpm_cp128_x0_progress_logmag_frac100/diag_waviness/waviness_diagnosis.json
my_code/intermediate_model/gradient_diffusion_model/outputs/gradient_ddpm_cp128_x0_progress_logmag_frac100/diag_waviness/waviness_per_pair_metrics.csv
my_code/intermediate_model/gradient_diffusion_model/outputs/gradient_ddpm_cp128_x0_progress_logmag_frac100/diag_waviness/waviness_case_direction_metrics.csv
my_code/intermediate_model/gradient_diffusion_model/outputs/gradient_ddpm_cp128_x0_progress_logmag_frac100/diag_waviness/waviness_progress_direction_metrics.csv
```

### Kernaussage

Smooth-to-wavy Schritte sind eine andere Schwierigkeitsklasse als wavy-to-smooth Schritte. Das Modell kann vorhandene Welligkeit sehr gut abbauen, aber es kann neue kurzskalige Welligkeit nur unzureichend aufbauen.

Das ist nicht nur ein AE-Problem: Der AE hat zwar einen messbaren Waviness-Floor, aber in der aktuellen Diagnose liegen die smooth-to-wavy Fehler deutlich ueber dem AE-Floor, waehrend wavy-to-smooth fast am AE-Floor liegt.

Globale Zahlen aus `waviness_diagnosis.json`:

| Richtung | xy_mse median | AE floor median | model residual median | cos_norm median | magnitude ratio median |
|---|---:|---:|---:|---:|---:|
| wavy-to-smooth | `2.485e-05` | `2.080e-05` | `2.317e-06` | `0.995` | `0.951` |
| flat | `2.987e-05` | `2.163e-05` | `4.279e-06` | `0.444` | `0.957` |
| smooth-to-wavy | `6.675e-05` | `2.178e-05` | `4.331e-05` | `0.529` | `0.512` |

Daraus folgt:

- smooth-to-wavy hat ca. `2.69x` hoeheren median `xy_mse` als wavy-to-smooth.
- Der model-only residual ist ca. `18.7x` hoeher (`4.331e-05` vs. `2.317e-06`).
- Die AE floors sind aehnlich (`~2.1e-05`), also ist der aktuelle Fehler nicht primaer ein AE-Rekonstruktionslimit.
- wavy-to-smooth liegt fast am AE-Floor; smooth-to-wavy liegt deutlich darueber.

### Was der Hauptplot zeigt

- Im Panel "Worst smooth-to-wavy cases" dominieren die roten Balken fast durchgehend. Bei schwierigen Cases ist also nicht der ganze Case schlecht, sondern spezifisch die Richtung, in der neue Welligkeit erzeugt werden muss.
- Im Progress-Panel bleibt smooth-to-wavy ueber alle Progress-Bins der hoechste Fehler. Frueh ist der Effekt am staerksten (`~9e-05` mean xy_mse), aber selbst spaet bleibt smooth-to-wavy deutlich ueber wavy-to-smooth.
- Im Residual-Panel sieht man die gleiche Struktur ohne AE-Floor: smooth-to-wavy bleibt deutlich hoeher, waehrend wavy-to-smooth nahe Null bleibt.
- Im Direction/Magnitude-Panel ist der Mechanismus sichtbar: wavy-to-smooth hat fast perfekte Richtung (`cos_norm ~0.97-1.00`) und passende Magnitude (`~0.92-0.97`). Smooth-to-wavy faellt dagegen in Richtung und Magnitude ab; spaet liegt die Magnitude nur noch bei ca. `0.31`, Richtung ca. `0.41`.

Top-Failure-Cases aus `waviness_case_direction_metrics.csv`:

| case | smooth-to-wavy xy_mse mean | model residual mean | cos_norm median | magnitude ratio median |
|---:|---:|---:|---:|---:|
| `742` | `3.78e-04` | `2.25e-04` | `-0.150` | `1.489` |
| `470` | `2.07e-04` | `1.96e-04` | `0.060` | `0.655` |
| `934` | `1.67e-04` | `1.49e-04` | `0.662` | `0.589` |
| `961` | `1.74e-04` | `1.41e-04` | `0.359` | `0.500` |

Diese Cases zeigen, dass der Fehler nicht nur ein kleiner globaler Bias ist. In den schwierigsten smooth-to-wavy Abschnitten kippt teils die Richtung, und/oder die Schrittgroesse ist stark falsch kalibriert.

Progress-Struktur aus `waviness_progress_direction_metrics.csv`:

| Progress-Bin | smooth-to-wavy xy_mse mean | wavy-to-smooth xy_mse mean | smooth-to-wavy cos_norm | smooth-to-wavy magnitude |
|---|---:|---:|---:|---:|
| `0.000-0.125` | `8.96e-05` | `3.48e-05` | `0.666` | `0.670` |
| `0.125-0.250` | `8.44e-05` | `3.10e-05` | `0.580` | `0.599` |
| `0.250-0.500` | `7.75e-05` | `3.06e-05` | `0.531` | `0.504` |
| `0.500-0.750` | `6.73e-05` | `2.98e-05` | `0.439` | `0.406` |
| `0.750-1.000` | `6.81e-05` | `3.39e-05` | `0.413` | `0.312` |

Interpretation: Das Problem ist kein reines Early-Rollout-Problem mehr. Fruehe Schritte sind schwer, aber smooth-to-wavy bleibt ueber die gesamte Trajektorie schwieriger. Je spaeter die Trajektorie, desto staerker unterschaetzt das Modell die smooth-to-wavy Magnitude.

### Oracle-Split

Oracle-Magnitude Diagnose:

```text
actual smooth-to-wavy median                  = 6.762e-05
model direction + true magnitude              = 9.322e-05
true direction + model magnitude              = 4.226e-05
```

Damit ist reine Magnitude-Korrektur nicht ausreichend. Wenn man nur die wahre Magnitude auf die Modellrichtung legt, wird smooth-to-wavy sogar schlechter. Die Richtung bzw. der lokale State ist der wichtigere Fehler. Gleichzeitig zeigen die negativen Ablations (`early_dir`, `wavy_dir`), dass ein harter Direction-Loss den Rollout destabilisiert.

Der naechste Hebel sollte deshalb vorsichtig sein: `logmag` behalten, grosse bzw. smooth-to-wavy Schritte mild reweighten, aber keinen starken separaten Direction-Loss erzwingen.

### Thesis-Kurzform

> The remaining bottleneck of the gradient diffusion model is asymmetric lengthscale generation, not merely AE reconstruction. The AE does have a measurable waviness floor, but in the current diagnostic the smooth-to-wavy and wavy-to-smooth AE floors are similar, while the model-only residual differs by about 18.7x. The model removes existing waviness almost at the AE floor, but fails to create new short-scale waviness. Smooth-to-wavy transitions have approximately 2.7x higher decoded median XY-MSE than wavy-to-smooth transitions, and the failure is visible across cases and progress bins through lower direction cosine and strong magnitude undershoot.

## Bottleneck 2: AE-Waviness-Floor ist real, aber nicht der aktuelle Hauptfehler

Fruehere AE-Tests zeigen, dass der Autoencoder Waviness tatsaechlich etwas glaettet und dass wavy Shapes schwieriger sind. Das erklaert einen Teil der Gesamtproblematik, aber nicht den aktuellen smooth-to-wavy DDM-Residual.

AE-Zahlen aus den Zwischen-Slice-Tests auf Case `52`, Slices `1/7/19`:

| AE / Metrik | alter Model-B-AE | shared/new AE | Interpretation |
|---|---:|---:|---|
| `xy_recon_mse_mean` | `2.30e-04` | `7.81e-06` | neuer AE global ca. `29x` besser |
| `xy_recon_rmse_mean` | `1.52e-02` | `2.79e-03` | neuer AE deutlich naeher an der Kontur |
| `middle_band_y_waviness_abs_error_mean` | `1.18e-04` | `1.11e-04` | Waviness lokal nur leicht besser |
| `tip_error_l2_mean` | `7.25e-02` | `1.13e-02` | neuer AE deutlich besser am Tip |

AE-Waviness-Kapazitaetstests:

| Gruppe / AE | 32-CP erster AE | 32-CP wavy | 48-CP wavy | 64-CP wide |
|---|---:|---:|---:|---:|
| `smooth_third` shape_mse | `4.25e-04` | `4.33e-04` | `3.45e-04` | `3.66e-04` |
| `wavy_third` shape_mse | `1.045e-03` | `9.65e-04` | `7.82e-04` | `5.96e-04` |
| `waviest_10%` shape_mse | `1.003e-03` | `9.57e-04` | `8.15e-04` | `6.35e-04` |
| `wavy/smooth` Gap | `2.46x` | ca. `2.23x` | `2.27x` | `1.63x` |

Diese AE-Tests zeigen zwei Dinge gleichzeitig:

- Ja, der AE hat einen Waviness-/Lengthscale-Floor: wavy Konturen sind schwerer zu rekonstruieren als glatte.
- Der gewaehlte wavy/shared AE reduziert diesen Gap stark.
- In der aktuellen Gradient-Diffusion-Diagnose ist der relevante Unterschied aber nicht der AE-Floor selbst: `smooth_to_wavy` AE floor `2.178e-05` vs. `wavy_to_smooth` AE floor `2.080e-05` ist fast gleich. Der grosse Unterschied entsteht im DDM model residual (`4.331e-05` vs. `2.317e-06`).

Praezise Aussage: Der AE begrenzt Waviness grundsaetzlich, aber der aktuell verbleibende Bottleneck des Gradient-Diffusion-Modells ist nicht nur AE-Rekonstruktion, sondern die gelernte Dynamik fuer das Erzeugen neuer kurzskaliger Welligkeit im Latent-Step.

## Bottleneck 3: First-25% Rollout-Drift ist reduziert, aber nicht komplett weg

Vor `logmag` war Teacher-Force-First25 ein starker Hinweis, dass die ersten 25% kausal wichtig sind:

- baseline rollout ungefaehr `5.20e-05`
- `teacher_force_first25` ungefaehr `4.22e-05`
- simples fruehes Skalieren half kaum (`early_scale` etwa `5.05e-05` bis `5.22e-05`)

Nach `x0_progress_logmag` ist dieser Engpass kleiner:

- `first25` rollout baseline: `4.290e-05`
- `teacher_force_first25`: `3.956e-05`
- relative Verbesserung: ca. `7.8%`
- rollout-only `early_scale=0.75`: `4.030e-05`

Interpretation: `logmag` hat fruehen Drift und Rollout-Akkumulation reduziert. First-25 ist aber nicht der Hauptengpass mehr; smooth-to-wavy bleibt ueber die gesamte Trajektorie schwieriger.

Wichtige Dateien:

```text
my_code/intermediate_model/gradient_diffusion_model/outputs/gradient_ddpm_cp128_x0_progress_logmag_frac100/diag_first25/first25_diagnosis.json
my_code/intermediate_model/gradient_diffusion_model/outputs/gradient_ddpm_cp128_x0_progress_logmag_frac100/diag_first25/first25_progress_bins.png
my_code/intermediate_model/gradient_diffusion_model/outputs/gradient_ddpm_cp128_x0_progress_logmag_frac100/diag_first25/first25_rollout_variants.png
```

## Bottleneck 4: AoA ist nicht gut durch den Latent-AE-Code nutzbar

AoA wurde separat diagnostiziert, weil der Verdacht war, dass der AE die AoA-Information zwar indirekt in der Geometrie kodiert, der separate Head sie aber schlecht nutzt.

Wichtigster Plot:

```text
my_code/intermediate_model/gradient_diffusion_model/outputs/gradient_ddpm_cp128_x0_progress_frac100/diag_aoa_information/aoa_information_probes.png
```

Ergebnis der AoA-Probes:

| Probe | alpha_next MAE | delta_alpha MAE / Hinweis |
|---|---:|---|
| `conditions_alpha_current` | `0.764` | beste einfache Probe, corr ca. `0.531` |
| `conditions` | ca. `0.773` final AoA MAE | bereits sehr stark |
| `z_current`, `z_next`, `delta_z`, `full_deployable` | schlechter/instabil | Latent-Geometrie traegt AoA nicht robust genug |
| trainierter diffusion AoA head | final AoA MAE `2.954`, RMSE `4.721`, corr `-0.093` | deutlich schlechter als einfache Probe |

Interpretation: AoA ist nicht zuverlaessig als versteckte Information im AE-Latent nutzbar. Die einfachen Bedingungen plus `alpha_current` erklaeren AoA besser als der Latent-Code. Der separate Diffusion-AoA-Head bzw. Delta-AoA-Akkumulation ist aktuell der falsche Pfad.

Naechster sinnvoller AoA-Hebel:

- kein AoA-Diffusion-Head als Delta-Akkumulator
- deterministischer Head fuer `alpha_next` oder final AoA
- Input mindestens `conditions + alpha_current`
- optional `z_current` nur als Zusatz, nicht als Hauptquelle

## Was schon probiert wurde

Tool-Ablation gegen `x0_progress`:

| Arm | Ergebnis |
|---|---|
| `x0_progress_logmag` | bester Arm; Rollout ca. `18.4%` besser |
| `x0_progress_wavw` | schlechter; Rollout ca. `+11.8%` |
| `x0_progress_early_dir` | schlechter; Rollout ca. `+27.5%` |
| `x0_progress_wavy_dir` | schlechter; Rollout ca. `+50.0%` |
| `x0_progress_early_wavy_dir` | leicht schlechter; Rollout ca. `+5.1%` |

Schlussfolgerung:

- `logmag` hilft.
- Harte Direction-Loss-Arms helfen nicht und destabilisieren den Rollout.
- Reines Waviness-Reweighting ohne vorsichtige Magnitude-/Step-Logik hilft nicht.
- Naechste Tests sollten auf `x0_progress_logmag` aufbauen, nicht mehr auf `x0_progress`.

## Naechste sinnvolle Tests

Gegen den neuen Champion `x0_progress_logmag`:

- `x0_progress_logmag_earlyscale075_eval`: kein Training, nur Rollout mit `early_scale=0.75`, um zu pruefen, ob Deployment-Skalierung robust genug ist.
- `x0_progress_logmag_bigstepw`: `logmag` behalten und grosse Schritte mild reweighten.
- `x0_progress_logmag_early_bigstepw`: `logmag` behalten und nur grosse fruehe Schritte mild reweighten.
- `x0_progress_logmag_wavy_bigstepw`: `logmag` behalten und smooth/wavy plus grosse Schritte mild reweighten.
- Kein harter Direction-Loss als naechster Hauptpfad, weil die aktuelle Evidenz dagegen spricht.

Diagnose des aktuellen Champions:

```bash
cd /cluster/home/pdeboer/thesis/my_code/intermediate_model/gradient_diffusion_model
python diag_pipeline.py \
  --checkpoint outputs/gradient_ddpm_cp128_x0_progress_logmag_frac100/best.pt \
  --only single_step waviness sampler first25 oracle_magnitude rollout \
  --device cuda
```

Zusammenfassung, wenn die Einzel-Diagnosen schon existieren:

```bash
python diag_pipeline.py \
  --checkpoint outputs/gradient_ddpm_cp128_x0_progress_logmag_frac100/best.pt \
  --summarize-only
```

## Aktuelle Thesis-Formulierung

> The remaining bottleneck of the gradient diffusion model is asymmetric lengthscale generation, not merely AE reconstruction. The AE does have a measurable waviness floor, but in the current diagnostic the smooth-to-wavy and wavy-to-smooth AE floors are similar, while the model-only residual differs by about 18.7x. The model removes existing waviness almost at the AE floor, but fails to create new short-scale waviness. Smooth-to-wavy transitions have approximately 2.7x higher decoded median XY-MSE than wavy-to-smooth transitions, and the failure is visible across cases and progress bins through lower direction cosine and strong magnitude undershoot.
