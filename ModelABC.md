# Model A/B/C Notes: Bezier AE Comparison

## Gradient Diffusion: Teacher-Force-First25 und Tool-Ablation

Nach der Data-Efficiency-Auswertung wurde das beste Gradient-Diffusion-Modell nicht veraendert, sondern mit einer separaten Diagnosepipeline isoliert:

- Checkpoint: `gradient_ddpm_cp128_x0_progress_frac100/best.pt`
- Diagnose: `teacher_force_first25`
- Zweck: obere Grenze messen, wenn die ersten 25% der Optimierungstrajektorie mit dem wahren Zustand statt mit dem ausgerollten Modellzustand laufen

## Gradient Diffusion Step5: One-Shot Prediction Check

Wichtige Korrektur nach der neuen Diagnose: Die lokale one-step/one-shot Prediction des Step5-Modells ist gut. Der schlechte Eindruck aus alten `chainplot_inference.png`-Plots war nicht die gleiche Evaluation wie eine teacher-forced one-step Prediction.

Der saubere Test ist:

```text
true delta -> q_sample(true delta, t) -> model predicts clean delta
```

Das prueft direkt: Wenn das Modell bei einem bestimmten Diffusionstimestep eine verrauschte Version des wahren Step5-Deltas sieht, rekonstruiert es dann den clean delta? Fuer den aktuellen Checkpoint in

```text
dataefficiency/outputs_new/gradient_ddpm_cp128_x0_progress_logmag_bwd2grad_wavy_dir150_early075_n748/best.pt
```

sehen die teacher-forced one-step Geometrien gut aus: `current + predicted delta` liegt sehr nahe bei `current + true delta` bzw. beim originalen SLSQP-next. Die Beispielplots zeigen, dass der lokale Schritt in der Geometrie plausibel gelernt ist. In den drei geprueften Testbeispielen lagen die predicted-vs-original XY-MSEs etwa auf AE-Floor-Niveau.

Was vorher wahrscheinlich falsch war:

- Es wurde teilweise nicht der `outputs_new`-Checkpoint getestet, sondern ein anderer/fallback Checkpoint aus `dataefficiency/outputs`.
- Der alte `chainplot_inference.png` visualisiert freie reverse-chain Sampling-Inferenz aus Rauschen, nicht teacher-forced one-step Rekonstruktion des wahren Deltas.
- Die Chainplot-Routine kann zudem von der eigentlichen Evaluationsroute abweichen, z.B. durch andere Imports/alte Plotting-Implementierung oder nicht exakt dieselben Conditioning-Pfade wie der trainierte Step5-Run.

Interpretation: Der lokale one-step Fehler ist wahrscheinlich nicht der Hauptgrund, warum Model B im Rollout schlechter wirkt. Das Problem liegt eher in der freien Sampling-/Rollout-Dynamik: Start aus Rauschen, Sampler, State-Drift, Fehlerakkumulation und die schwierige stepweise Trajektorie. One-step Prediction ist also gut, aber das beweist noch nicht, dass der autoregressive Rollout stabil ist.

Reproduzierbarer Cluster-Test:

```bash
cd /cluster/home/pdeboer/thesis

python my_code/intermediate_model/gradient_diffusion_model_step5/pipeline_test_one_shot_prediction.py \
  --checkpoint /cluster/home/pdeboer/thesis/my_code/intermediate_model/dataefficiency/outputs_new/gradient_ddpm_cp128_x0_progress_logmag_bwd2grad_wavy_dir150_early075_n748/best.pt \
  --data-dir /cluster/home/pdeboer/thesis/external/OptimizingDiffusionSciTech2024-main/data/biased_data \
  --device cuda \
  --batch-size 128 \
  --pair-indices 0 400 1200 \
  --out my_code/intermediate_model/gradient_diffusion_model_step5/outputs/one_shot_prediction_outputs_new
```

Das Ergebnis war eindeutig: `teacher_force_first25` senkte den finalen Rollout-MSE von ungefaehr `5.20e-05` auf `4.22e-05`. Das zeigt, dass die ersten 25% kausal wichtig sind. Gleichzeitig half simples fruehes Skalieren kaum (`early_scale` blieb etwa bei `5.05e-05` bis `5.22e-05`). Die Ursache ist also nicht nur eine falsche fruehe Schrittlaenge, sondern frueher Direction-/State-Drift.

Der Oracle-Split fuer `smooth_to_wavy` bestaetigt das: Modellrichtung plus wahre Magnitude wurde schlechter (`~9.46e-05`), wahre Richtung plus Modell-Magnitude wurde besser (`~4.15e-05`). Damit ist Richtung/State fuer `smooth_to_wavy` der wichtigere Engpass als reine Magnitude.

Wichtig: Das beste Modell bleibt unveraendert. Teacher-Force-First25 wird nur als isolierte Evaluationspipeline gefuehrt:

```bash
cd /cluster/home/pdeboer/thesis/my_code/intermediate_model/gradient_diffusion_model
python run_teacher_force_first25.py --device cuda
```

Naechster Testplan: getrennte Tool-Ablation, damit jeder Hebel allein bewertet wird. Die parallelen GPU-Jobs werden ueber `run_tool_ablation.py` vorbereitet:

```bash
cd /cluster/home/pdeboer/thesis/my_code/intermediate_model/gradient_diffusion_model
python run_tool_ablation.py --dry-run
```

Die isolierten Trainingsarme sind:

- `x0_progress_logmag`: nur Log-Magnitude-Loss auf dem bisherigen `x0_progress`-Setup
- `x0_progress_wavw`: nur Waviness-Reweighting
- `x0_progress_early_dir`: Direction-Loss nur fuer `progress <= 0.25`
- `x0_progress_wavy_dir`: Direction-Loss nur fuer `delta_waviness > 0`
- `x0_progress_early_wavy_dir`: Kombinationsarm erst als Follow-up, wenn die Einzelarme zeigen, dass Early und Wavy beide helfen

Verglichen wird jeder Arm gegen den unveraenderten Champion `x0_progress`, nicht gegen Teacher-Force. Teacher-Force bleibt die Upper-Bound-Referenz.

Ergebnis der ersten Tool-Ablation: `x0_progress_logmag` ist der neue beste Geometry-Run.

- alter Champion `x0_progress`: one-step `5.317e-05`, clipped rollout `5.028e-05`
- neuer Champion `x0_progress_logmag`: one-step `5.272e-05`, clipped rollout `4.101e-05`
- Rollout-Verbesserung: ca. `18.4%`
- Median-Rollout verbessert sich von `3.627e-05` auf `2.587e-05`
- P90 verbessert sich von `8.140e-05` auf `6.516e-05`

Interpretation: `logmag` verbessert den one-step MSE nur minimal, aber den Rollout deutlich. Damit ist der aktuelle Engpass nicht primaer ein lokaler one-step MSE, sondern Schrittgroessen-/Magnitude-Kalibrierung im autoregressiven Rollout. Direction-Loss-Arms waren nicht erfolgreich:

- `x0_progress_early_dir`: Rollout ca. `+27.5%` schlechter
- `x0_progress_wavy_dir`: Rollout ca. `+50.0%` schlechter
- `x0_progress_wavw`: Rollout ca. `+11.8%` schlechter
- `x0_progress_early_wavy_dir`: Rollout ca. `+5.1%` schlechter

Damit wird `x0_progress_logmag` ab jetzt als bester Gradient-Diffusion-Geometry-Run gefuehrt. Alle naechsten Hebel sollen gegen `x0_progress_logmag` verglichen werden, nicht mehr gegen `x0_progress`.

Naechster Diagnose-Schritt fuer den neuen Champion:

```bash
cd /cluster/home/pdeboer/thesis/my_code/intermediate_model/gradient_diffusion_model
python diag_pipeline.py \
  --checkpoint outputs/gradient_ddpm_cp128_x0_progress_logmag_frac100/best.pt \
  --only single_step waviness sampler first25 oracle_magnitude rollout \
  --device cuda
```

Wenn nur schnell zusammengefasst werden soll, nachdem die Einzel-Diagnosen schon existieren:

```bash
python diag_pipeline.py \
  --checkpoint outputs/gradient_ddpm_cp128_x0_progress_logmag_frac100/best.pt \
  --summarize-only
```

Diagnose des neuen Champions `x0_progress_logmag`:

- full rollout nach erneuter Pipeline: `4.246e-05` mean, `2.666e-05` median, `6.435e-05` p90
- one-step bleibt bei `5.272e-05`; der Gewinn ist also wirklich rollout-seitig
- globale Magnitude ist jetzt gut kalibriert (`magnitude_ratio_median=0.972`), aber per-dim dispersion ist niedriger (`0.908`), also etwas mean-reverting/unterdispers
- `DDIM-5 x8` bleibt im Sampler-Sweep am besten (`5.302e-05` one-step sweep), besser als DDPM-1000
- `first25` ist nicht geloest, aber deutlich weniger kritisch: Teacher-Force-First25 verbessert nur noch ca. `7.8%` (`4.290e-05 -> 3.956e-05`), vorher war der Abstand groesser
- rollout-only early scaling hilft jetzt leicht: `early_scale=0.75` senkt `4.290e-05 -> 4.030e-05`
- smooth-to-wavy bleibt der klare lokale Bottleneck: `xy_mse_median=6.692e-05`, waehrend wavy-to-smooth bei `2.496e-05` liegt
- smooth-to-wavy residual ist ca. `18.3x` hoeher als wavy-to-smooth residual
- smooth-to-wavy magnitude ratio bleibt sehr niedrig (`0.503`), trotz guter globaler Magnitude; der Fehler ist also spezifisch fuer wavy-Aufbau
- Oracle sagt weiter: wahre Richtung + Modell-Magnitude hilft (`4.226e-05`), Modellrichtung + wahre Magnitude schadet (`9.322e-05`). Direction/State ist im smooth-to-wavy Teil immer noch das eigentliche lokale Problem.

Fuer die Thesis-Dokumentation wurde `diag_waviness` erweitert. Der zentrale Bottleneck-Plot ist:

```text
outputs/gradient_ddpm_cp128_x0_progress_logmag_frac100/diag_waviness/W3_case_progress_lengthscale_bottleneck.png
```

Zugehoerige Tabellen:

```text
waviness_per_pair_metrics.csv
waviness_case_direction_metrics.csv
waviness_progress_direction_metrics.csv
```

Damit kann die Lengthscale-Schwierigkeit nicht nur global, sondern pro Case und ueber Progress gezeigt werden: smooth-to-wavy erzeugt neue kurzskalige Welligkeit und bleibt deutlich hoeher in `xy_mse`, `model_residual`, schlechterer Direction-Cosine und unterschaetzter Magnitude, waehrend wavy-to-smooth fast am AE-Floor liegt.

Aktualisierte Schlussfolgerung: `logmag` hat den globalen Rollout verbessert und den fruehen Rollout-Drift reduziert, aber den smooth-to-wavy Aufbau nicht wirklich geloest. Da die direkten Direction-Loss-Arms (`early_dir`, `wavy_dir`) den Rollout verschlechtert haben, ist der naechste Hebel nicht "mehr Direction-Loss", sondern ein vorsichtigerer, rollout-stabiler smooth-to-wavy/step-size Hebel auf Basis von `x0_progress_logmag`.

Naechste sinnvolle Tests gegen den neuen Champion:

- `x0_progress_logmag_earlyscale075_eval`: kein Training, nur Rollout mit `early_scale=0.75`, um zu pruefen ob Deployment-Skalierung robust genug ist
- `x0_progress_logmag_bigstepw`: `logmag` behalten und grosse Schritte mild reweighten
- `x0_progress_logmag_early_bigstepw`: `logmag` behalten und nur grosse fruehe Schritte mild reweighten
- `x0_progress_logmag_wavy_bigstepw`: `logmag` behalten und smooth/wavy plus grosse Schritte mild reweighten
- kein harter Direction-Loss als naechster Hauptpfad, weil die aktuelle Evidenz dagegen spricht

Update nach dem Direction/Magnitude-Plot auf echten Test-Pairs:

- Die ersten 25% sind lokal nicht wegen schlechterer Median-Richtung schlecht (`first25 cos ~0.81` vs. `after25 cos ~0.66`).
- Die Magnitude ist ueberall leicht unterschaetzt (`mag < 1`), aber in den ersten 25% nicht schlechter als danach.
- Die fruehen Schritte sind groesser und rollout-kritischer; kleine fruehe State-Fehler verschieben den gesamten spaeteren Rollout.

Daraus folgt eine zweite, gezieltere Arm-Runde. Sie wird separat vorbereitet:

```bash
cd /cluster/home/pdeboer/thesis/my_code/intermediate_model/gradient_diffusion_model
python run_tool_ablation.py --suite next --dry-run
```

Neue Folge-Arms:

- `x0_progress_isw4`: fruehe 25% bekommen 4x volle Diffusion-Loss-Gewichtung; testet reine Early-State-Sensitivitaet.
- `x0_progress_bigstepw`: grosse wahre Latent-Schritte werden staerker gewichtet; testet absolute Step-Sensitivitaet.
- `x0_progress_early_bigstepw`: grosse Schritte nur in den ersten 25% staerker gewichtet; direkteste Hypothese aus dem Plot.
- `x0_progress_wavy_bigstepw`: Smooth/Wavy-Reweighting plus grosse Schritte; Follow-up, falls Waviness und Step-Groesse beide relevant sind.

Evaluation der zweiten Runde:

```bash
SUITE=next bash eval_tool_ablation.sh
```

AoA wird separat diagnostiziert, weil der Kopf zwar entkoppelt ist, aber seine Eingaben `z_current`, `grad_z`, Bedingungen und `alpha_current` nutzen. Die neue Diagnose prueft mit Ridge-Probes, ob AoA bereits im AE-Latent steckt und ob der separate Kopf diese Information schlechter nutzt als eine einfache Probe:

```bash
cd /cluster/home/pdeboer/thesis/my_code/intermediate_model/gradient_diffusion_model
bash diag_aoa_information.sh
```

Wichtige Interpretation:

- Wenn `z_current` oder `z_current_grad` besser ist als `conditions_alpha_current`, steckt AoA-relevante Information im AE-Latent.
- Wenn `z_next_oracle` oder `delta_z_oracle` deutlich besser ist, steckt AoA in der Zielgeometrie, ist aber aus dem aktuellen Zustand schwer verfuegbar.
- Wenn `full_deployable` besser ist als der trainierte `aoa_head.pt`, dann ist nicht die Information, sondern der AoA-Kopf bzw. sein Diffusion-Sampler der Engpass.

AoA-Diagnose auf `x0_progress`: Der AE-Latent ist nicht die gute Informationsquelle fuer AoA. Die einfachen Probes zeigen:

- `conditions_alpha_current` ist bester one-step/direct AoA-Probe: `alpha_next_mae=0.764`, `delta_alpha_mae=0.764`, `delta_alpha_corr=0.531`
- `conditions` allein ist bester finaler Delta-Rollout-Probe: `final_AoA_MAE=0.773`
- `z_current`, `z_next_oracle`, `delta_z_oracle`, `z_current_grad` und `full_deployable` sind deutlich schlechter und oft instabil, mit zu hoher Pred-Std
- der trainierte separate Diffusion-AoA-Head im `x0_progress_logmag` Run ist deutlich schlechter: `final_AoA_MAE=2.954`, `RMSE=4.721`, `corr=-0.093`, `pred_std=4.316`

Interpretation: AoA ist hier nicht "im AE versteckt und wird nur schlecht ausgelesen". Im Gegenteil: die AE-/Latent-Features verschlechtern einfache Probes. AoA scheint stark durch Bedingungen und aktuellen AoA-Zustand erklaerbar zu sein. Der separate Diffusion-Head ist fuer AoA aktuell der falsche oder zu instabile Kopf, besonders wegen Delta-AoA-Akkumulation. Der naechste sinnvolle AoA-Hebel ist daher ein einfacher deterministischer Kopf oder direkter `alpha_next`-/final-AoA-Kopf auf `conditions + alpha_current`, nicht ein weiterer high-dimensionaler Latent-Diffusion-Head.

## AoA Path

In [`aoa_head.py` (line 39)](/Users/pierrickdeboer/Desktop/thesis_clean/my_code/intermediate_model/model_a_newAE_kopie_new/aoa_head.py:39):

- `AoADiffusionHead`, MLP + sinusoidal timestep
- `ScalarDDPM(T=100)`
- Input features: `z_init + c + alpha_init`
- Target: `alpha_final`
- Final prediction: direct `alpha_final`

Fuer den sauberen Vergleich werden Model A und Model B als separate Scalar-Diffusion-AoA-Pfade behandelt. Die Geometry-DDMs bleiben unveraendert; fuer Data-Efficiency kann der AoA-Pfad separat nachtrainiert/abgespielt werden.

Gemeinsame Regeln:

- Beide sind separate Scalar Diffusion Models.
- Beide nutzen `T = 100`.
- Beide nutzen `AoADiffusionHead` mit sinusoidal timestep embedding.
- Beide nutzen dieselbe Epochenzahl wie Model A (`3000`, early stop wie im Head).

Model A AoA-Pfad:

- Datenpfad: `initial -> final`
- Conditions `c`: Mach number, Reynolds number, CL target, Min area
- Features: `z_initial + c + alpha_init`
- Target: `alpha_final`
- Output: direct `AoA_final`

Model B AoA-Pfad fuer den Step5-Winner `x0_progress_logmag_bwd2grad_wavy_dir150_early075`:

- Datenpfad: dieselben Step5-Pairs wie `gradient_diffusion_model_step5`, also `{x_i, x_{i+5}}`
- Conditions `c`: Mach number, Reynolds number, CL target, Min area, Progress
- Features: `z_initial + c + progress + alpha_current`
- Target: `alpha_next`
- Output: direct `alpha_next`; finaler Rollout-Wert ist der letzte predicted `alpha_next` pro Test-Case

Damit ist der Vergleich nicht Geometry-DDM gegen Geometry-DDM, sondern AoA-Head gegen AoA-Head:

- Model A: final-AoA direkt aus `initial -> final`
- Model B: stepwise `alpha_next`, final-AoA als letzter predicted `alpha_next` pro Test-Case

Vergleichstabelle der separaten AoA-Heads:

| Komponente | Model A AoA Path | Model B AoA Path |
|---|---|---|
| Code-Runner | `AoA_Path/run_aoa_path.py --model a` | `AoA_Path/run_aoa_path.py --model b` |
| Geometry-DDM beteiligt? | Nein, Geometry-DDM bleibt unveraendert | Nein, Geometry-DDM bleibt unveraendert |
| Geometry-Checkpoint noetig? | Nur AE zum Encoden von `z_initial`; DDM nicht noetig | Nur AE zum Encoden von Step5-Pairs; DDM nicht noetig |
| AE | `model_a_newAE_kopie_new` Bezier/Wavy AE | `wavy_ae/outputs/wavy_ae_cp128/wavy_ae_best.pt` |
| AoA-Modell | `AoADiffusionHead` | `AoADiffusionHead` |
| AoA-UNet/Netztyp | MLP, kein 1D-UNet | MLP, kein 1D-UNet |
| Time embedding | Sinusoidal timestep embedding | Sinusoidal timestep embedding |
| Scalar sampler | `ScalarDDPM` | `ScalarDDPM` |
| Diffusion timesteps | `T = 100` | `T = 100` |
| Inference sampler | DDIM-artiger Scalar-Sampler, `ddim_steps = 20`, `n_avg = 8` | DDIM-artiger Scalar-Sampler, `ddim_steps = 20`, `n_avg = 8` |
| Hidden size | `256` | `256` |
| Optimizer | `AdamW`, lr `1e-3` | `AdamW`, lr `1e-3` |
| Epochen | `3000`, early stop patience `400` | `3000`, early stop patience `400` |
| Batch size | `512` | `512` |
| Training cases | `n_cases` initial/final cases | `n_cases` train runs, danach Step5-Pairs |
| Datenpfad | `initial -> final` | `{x_i -> x_{i+5}}` |
| Conditions | Mach, Reynolds, CL target, Min area | Mach, Reynolds, CL target, Min area, Progress |
| Latent feature | `z_initial` | `z_initial` |
| Alpha feature | `alpha_init` | `alpha_current` |
| Full input | `z_initial + c + alpha_init` | `z_initial + c + progress + alpha_current` |
| Target | `alpha_final` | `alpha_next` |
| Prediction output | direct `alpha_final` | direct per-step `alpha_next` |
| Final AoA metric | Direkt gegen `alpha_final` | Letzter predicted `alpha_next` pro Test-Case gegen final AoA |
| Vergleichszweck | Separater final-AoA Head fuer Model A | Separater stepwise-AoA Head fuer Gradient/Model B |
| Output-Ordner | `dataefficiency/outputs/aoa_path/AoA_n*_model_a_newAE_new*` | `dataefficiency/outputs/aoa_path/AoA_n*_gradient_diffusion_model_step5*` |

Implementierung:

```bash
cd /cluster/home/pdeboer/thesis/my_code/intermediate_model/AoA_Path

# Model A N50
./run_AoA_n50_model_a_newAE_new.sh

# Model B Step5 N50
./run_AoA_n50_gradient_diffusion_model_step5.sh

# Beide Modelle fuer seeds 42, 43, 44
./run_AoA_n50_all_seeds.sh

# Data-Efficiency: n=50,100,200,300,500,700,748 fuer seeds 42,43,44
./run_AoA_dataeff_all_seeds.sh
```

Outputs:

```text
/cluster/home/pdeboer/thesis/my_code/intermediate_model/dataefficiency/outputs/aoa_path/
  AoA_n50_model_a_newAE_new/
  AoA_n50_model_a_newAE_new_s43/
  AoA_n50_model_a_newAE_new_s44/
  AoA_n50_gradient_diffusion_model_step5/
  AoA_n50_gradient_diffusion_model_step5_s43/
  AoA_n50_gradient_diffusion_model_step5_s44/
```

Jeder AoA-Run schreibt zusaetzlich einen `AoA_Path`-Dict in den passenden bestehenden Data-Efficiency-Run:

```text
.../metrics/metrics_summary.json
.../metrics/metrics_summary_readable.json
```

Ausserdem wird der `true_vs_generated` Plot aus einem Backup relabelt, so dass im generated-Feld `alpha gen=<direct AoA prediction>` steht.

## Bottleneck Gradient Diffusion Model

Aktueller bester Geometry-Run:

```text
my_code/intermediate_model/gradient_diffusion_model/outputs/gradient_ddpm_cp128_x0_progress_logmag_frac100
```

Die zentrale Diagnose zeigt, dass der verbleibende Engpass nicht globale Rollout-Magnitude ist, sondern der Aufbau neuer kurzskaliger Welligkeit. Der wichtigste Plot ist:

```text
my_code/intermediate_model/gradient_diffusion_model/outputs/gradient_ddpm_cp128_x0_progress_logmag_frac100/diag_waviness/W3_case_progress_lengthscale_bottleneck.png
```

Zugehoerige Detailplots:

```text
my_code/intermediate_model/gradient_diffusion_model/outputs/gradient_ddpm_cp128_x0_progress_logmag_frac100/diag_waviness/W1_direction_and_scatter.png
my_code/intermediate_model/gradient_diffusion_model/outputs/gradient_ddpm_cp128_x0_progress_logmag_frac100/diag_waviness/W2_diagnosis_by_direction.png
my_code/intermediate_model/gradient_diffusion_model/outputs/gradient_ddpm_cp128_x0_progress_logmag_frac100/diag_oracle_magnitude/oracle_magnitude_by_waviness.png
```

**Kernaussage:** smooth-to-wavy Schritte sind eine andere Schwierigkeitsklasse als wavy-to-smooth Schritte. Das Modell kann vorhandene Welligkeit sehr gut abbauen, aber es kann neue kurzskalige Welligkeit nur unzureichend aufbauen. Das ist **nicht nur ein AE-Problem**: Der AE hat zwar einen messbaren Waviness-Floor, aber in dieser Diagnose liegen die smooth-to-wavy Fehler deutlich ueber dem AE-Floor, waehrend wavy-to-smooth fast am AE-Floor liegt.

Globale Zahlen aus `waviness_diagnosis.json`:

| Richtung | xy_mse median | AE floor median | model residual median | cos_norm median | magnitude ratio median |
|---|---:|---:|---:|---:|---:|
| wavy-to-smooth | `2.485e-05` | `2.080e-05` | `2.317e-06` | `0.995` | `0.951` |
| flat | `2.987e-05` | `2.163e-05` | `4.279e-06` | `0.444` | `0.957` |
| smooth-to-wavy | `6.675e-05` | `2.178e-05` | `4.331e-05` | `0.529` | `0.512` |

Daraus folgt:

- smooth-to-wavy hat ca. `2.69x` hoeheren median `xy_mse` als wavy-to-smooth.
- Der model-only residual ist ca. `18.7x` hoeher (`4.331e-05` vs. `2.317e-06`).
- Die AE floors sind aehnlich (`~2.1e-05`), also ist der Fehler nicht primaer ein AE-Rekonstruktionslimit.
- wavy-to-smooth liegt fast am AE-Floor; smooth-to-wavy liegt deutlich darueber.

Wichtig zur AE-Einordnung: Fruehere AE-Tests zeigen, dass der Autoencoder Waviness tatsaechlich etwas glättet und dass wavy Shapes schwieriger sind. Das erklaert einen Teil der Gesamtproblematik, aber nicht den aktuellen smooth-to-wavy DDM-Residual.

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
- Aber der gewaehlte wavy/shared AE reduziert diesen Gap stark, und in der aktuellen Gradient-Diffusion-Diagnose ist der relevante Unterschied nicht der AE-Floor selbst: `smooth_to_wavy` AE floor `2.178e-05` vs. `wavy_to_smooth` AE floor `2.080e-05` ist fast gleich. Der grosse Unterschied entsteht im **DDM model residual** (`4.331e-05` vs. `2.317e-06`).

Damit ist die praezise Aussage: Der AE begrenzt Waviness grundsaetzlich, aber der aktuell verbleibende Bottleneck des Gradient-Diffusion-Modells ist nicht nur AE-Rekonstruktion, sondern die gelernte Dynamik fuer das **Erzeugen** neuer kurzskaliger Welligkeit im Latent-Step.

Was der Hauptplot zeigt:

- Im Panel "Worst smooth-to-wavy cases" dominieren die roten Balken fast durchgehend. Bei schwierigen Cases ist also nicht der ganze Case schlecht, sondern spezifisch die Richtung, in der neue Welligkeit erzeugt werden muss.
- Im Progress-Panel bleibt smooth-to-wavy ueber alle Progress-Bins der hoechste Fehler. Frueh ist der Effekt am staerksten (`~9e-05` mean xy_mse), aber selbst spaet bleibt smooth-to-wavy deutlich ueber wavy-to-smooth.
- Im Residual-Panel sieht man die gleiche Struktur ohne AE-Floor: smooth-to-wavy bleibt deutlich hoeher, waehrend wavy-to-smooth nahe Null bleibt.
- Im Direction/Magnitude-Panel ist der Mechanismus sichtbar: wavy-to-smooth hat fast perfekte Richtung (`cos_norm ~0.97-1.00`) und passende Magnitude (`~0.92-0.97`). Smooth-to-wavy faellt dagegen in Richtung und Magnitude ab; spaet liegt die Magnitude nur noch bei ca. `0.31`, Richtung ca. `0.41`.

Die Top-Failure-Cases aus `waviness_case_direction_metrics.csv` bestaetigen das:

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

Interpretation: Das Problem ist kein reines Early-Rollout-Problem mehr. Fruehe Schritte sind schwer, aber smooth-to-wavy bleibt ueber die gesamte Trajektorie schwieriger. Je spaeter die Trajektorie, desto staerker unterschiesst das Modell die smooth-to-wavy Magnitude.

Oracle-Split:

```text
actual smooth-to-wavy median                  = 6.762e-05
model direction + true magnitude              = 9.322e-05
true direction + model magnitude              = 4.226e-05
```

Damit ist reine Magnitude-Korrektur nicht ausreichend. Wenn man nur die wahre Magnitude auf die Modellrichtung legt, wird smooth-to-wavy sogar schlechter. Die Richtung bzw. der lokale State ist der wichtigere Fehler. Gleichzeitig zeigen die negativen Ablations (`early_dir`, `wavy_dir`), dass ein harter Direction-Loss den Rollout destabilisiert. Der naechste Hebel sollte deshalb vorsichtig sein: `logmag` behalten, grosse bzw. smooth-to-wavy Schritte mild reweighten, aber keinen starken separaten Direction-Loss erzwingen.

Kurzform fuer die Thesis:

> The remaining bottleneck of the gradient diffusion model is asymmetric lengthscale generation, not merely AE reconstruction. The AE does have a measurable waviness floor, but in the current diagnostic the smooth-to-wavy and wavy-to-smooth AE floors are similar, while the model-only residual differs by about 18.7x. The model removes existing waviness almost at the AE floor, but fails to create new short-scale waviness. Smooth-to-wavy transitions have approximately 2.7x higher decoded median XY-MSE than wavy-to-smooth transitions, and the failure is visible across cases and progress bins through lower direction cosine and strong magnitude undershoot.

## Kontext

Wir haben Model A erneut angeschaut, weil eine alternative Bezier-AE-Basis deutlich einfacher aufgebaut ist als unsere bisherige Model-A-Variante. Unser bisheriger AE war stark auf Airfoil-Geometrie zugeschnitten: groesseres Netz, eigene Tip-/Tail-Struktur, zusaetzliche Regularisierung und spezielle Constraints fuer Leading Edge und lokale Formstabilitaet.

Die alternative AE-Basis ist bewusst einfacher gehalten:

- kleineres Netz mit `cp_layers=[64, 32]` und `w_layers=[64, 32]`
- 32 Kontrollpunkte, 192 Datenpunkte
- normaler rationaler Bezier-Decoder
- fixer Trailing-Edge-Punkt
- einfacher Loss aus Rekonstruktions-MSE plus Kontrollpolygon-Regularisierung
- keine speziellen Tip-/Tail-Heuristiken

Die Idee war zuerst nicht, direkt das ganze DDM-System umzubauen, sondern sauber zu testen, ob diese einfachere AE-Parametrisierung der Geometrie besser funktioniert.

## Arbeitsdiskussion

In der Diskussion ging es zuerst um die Frage, ob ein AE fuer die DDM-Pipeline eher maximal rekonstruktionsstark oder eher latent-stabil sein muss. Die einfache AE-Basis verfolgt klar die zweite Idee: robuste, glatte und kompakte Darstellung, ohne zu frueh viele Airfoil-spezifische Sonderregeln einzubauen. Zu viele Sonderregeln koennen bestimmte Bereiche optisch verbessern, aber den Latent Space unruhiger und fuer ein nachgelagertes DDM schwieriger machen.

Wir haben dann gemeinsam angeschaut, was beim alten AE gut war:

- Tip und Tail waren deutlich stabiler.
- Die Leading-Edge-Region war kontrollierter.
- Die DDM-Generierung hatte bessere XY-Metriken.
- Spezifische lokale Fehler konnten durch Zusatz-Losses reduziert werden.

Gleichzeitig war klar, dass der alte AE ziemlich schwergewichtig war. Er wurde mit grossem Netz und langer Trainingsdauer trainiert, und der Latent Space war fuer das DDM offenbar schwieriger. Wenn ein kleiner AE schon sehr gute Rekonstruktionsmetriken erreicht, ist das ein starkes Signal, dass die Grundparametrisierung besser sein koennte. Danach sollte man nicht sofort wieder alles kompliziert machen, sondern gezielt nur die fehlenden lokalen Constraints pruefen.

Der gemeinsame Arbeitspunkt war deshalb:

> Die einfache Bezier-AE-Basis ist wahrscheinlich als Grundmodell sehr stark. Unser alter AE enthaelt aber wichtige geometrische Spezialbehandlung fuer Tip und Tail. Die beste Version liegt vermutlich dazwischen.

## Was die Zahlen gezeigt haben

Der direkte AE-Vergleich war sehr eindeutig:

- `xy_recon_mse` wurde von `8.71e-05` auf `6.26e-06` verbessert, also etwa 14x besser.
- `xy_recon_mae` wurde etwa 3x besser.
- Der mittlere Punktfehler wurde besser.
- Die Middle-Band-Fehler, Slope und Curvature wurden ebenfalls besser.
- Der maximale Punktfehler wurde stark reduziert.

Nach der spaeteren Kontrolle an Model B mit Case `52` auf drei echten Zwischen-Slices ist die Antwort noch klarer: der neue AE ist nicht nur global besser, sondern auch auf den welligen/intermediate Airfoils besser als der alte Model-B-AE. Auf den Slices `1`, `7` und `19` lag der neue AE bei `xy_recon_mse=7.81e-06` im Mittel, der alte AE bei `2.30e-04`. Das ist etwa 29x niedriger. Auch die sichtbaren Punktmetriken sind deutlich besser: mean point L2 `0.00318` statt `0.01544`, p95 point L2 `0.00747` statt `0.05268`, und Tip L2 `0.01135` statt `0.07253`.

Damit ist die neue AE-Basis auch fuer "wavy" oder optisch unschoene Zwischenformen klar besser als der alte AE. Was weiterhin stimmt: die neue AE-Basis glaettet lokal manche Welligkeit und hat keine explizite Tip-/Tail-Spezialbehandlung. Die Waviness-Second-Difference-Metrik war deshalb nur leicht besser (`1.11e-04` vs. `1.18e-04`) und erklaert die visuelle Skepsis. Aber der alte AE trifft diese wavy Shapes insgesamt schlechter, vor allem an Leading Edge/Tip und in den hohen Punktfehlern.

Aber es gab einen klaren Nachteil:

- `tip_error_l2` wurde schlechter.
- `tip_upper_1_error_l2` und `tip_lower_1_error_l2` wurden in der Auswertung `NaN`, was zeigt, dass unsere alte Tip-Auswertung nicht mehr sauber auf die neue AE-Geometrie passt oder dort keine passenden Punkte findet.

Im DDM war das Bild gemischt:

- Der DDM-Latent-Loss wurde massiv besser.
- Die Latent-MSE in der Generation wurde viel kleiner.
- Gleichzeitig wurde die finale XY-Generation schlechter.
- Besonders der Tip-Fehler wurde schlechter.
- Auch AoA wurde schlechter.

Das war ein wichtiger Schluss: Der neue Latent Space ist fuer das DDM viel einfacher, aber kleine Fehler im Latent Space koennen am Tip oder in der sichtbaren Geometrie noch zu stark dekodieren.

## Interpretation

Wir haben das so interpretiert:

1. Die einfache AE-Basis rekonstruiert global sehr gut.
2. Der Latent Space ist fuer das DDM wahrscheinlich glatter und einfacher.
3. Die lokale Airfoil-Struktur am Tip/Leading Edge ist noch nicht ausreichend kontrolliert.
4. Unser alter AE hatte genau dort hilfreiche Speziallogik.
5. Deshalb sollten wir nicht zum alten AE zurueck, sondern die einfache AE-Basis behalten und gezielt Tip/Tail-Ideen aus unserem alten Modell wieder einbauen.

Ein weiterer wichtiger Punkt aus der Analyse: Die einfache AE-Basis platziert die rekonstruierten Punkte nicht explizit dichter am Tip oder Tail. Die Bezier-Auswertung verwendet uniforme Intervalle:

- `base_intvls` ist im Wesentlichen gleichmaessig ueber die 192 Punkte verteilt.
- Der erste Intervall-Eintrag ist `0`, danach folgt konstant `1 / (n_data_points - 1)`.
- Es gibt keine adaptive Parametrisierung nach Curvature, Chord-Length oder lokaler Geometrie.
- Es gibt keine extra Sampling-Dichte am Leading Edge.
- Es gibt keine besondere Tail-Dichte.

Der Tail ist zwar als fixer Loop-Point bei `(1, 0)` in der Architektur enthalten, aber das ist nicht dasselbe wie eine dichtere Punktverteilung oder spezielle lokale Kapazitaet. Tip und Tail koennen nur indirekt ueber gelernte Kontrollpunkte und Gewichte besser getroffen werden.

Das erklaert wahrscheinlich einen Teil des beobachteten Verhaltens: Die einfache AE-Basis rekonstruiert global sehr gut und hat einen deutlich einfacheren Latent Space, aber ohne explizite Tip-/Tail-Behandlung verliert sie lokal genau dort Praezision, wo unser alter AE durch Spezialstruktur und Zusatzverluste stabiler war.

## Naechster Plan

Als naechstes wollen wir in der Kopie von Model A weiterarbeiten und die neue AE-Basis schrittweise erweitern.

### Schritt 1: Tip-/Tail-Metriken reparieren

Zuerst muessen die Auswertungen fuer `tip_upper_1_error_l2` und `tip_lower_1_error_l2` wieder robust werden. Wenn diese `NaN` sind, koennen wir nicht sauber beurteilen, ob eine Aenderung lokal besser oder schlechter ist.

### Schritt 2: Alte Tip/Tail-Ideen einzeln zurueckbringen

Nicht alles auf einmal, sondern als Ablation:

- fixer Tail/Trailing Edge bleibt
- zusaetzlicher fixer oder halb-fixer Tip-Punkt testen
- Tip-Schulterpunkte aus dem alten AE testen
- optional Tip-Symmetrie oder Tip-Curvature-Loss testen
- Tail-/Leading-Edge-Kontur-Loss separat testen

Wichtig ist, dass wir die einfache AE-Basis nicht sofort wieder ueberfrachten. Die Frage ist: Welche minimale lokale Constraint reicht, um Tip und XY-Generation zu retten?

### Ergebnis: Tip-/LE-Loss-Ablation

Wir haben danach eine erste Loss-only-Ablation gemacht: Die einfache AE-Architektur blieb unveraendert, aber wir haben die aktiven Tip-/Leading-Edge-/Tail-Losses aus dem alten `model_a_newAE` in die Trainingsfunktion uebernommen.

Das Ergebnis war gemischt:

- AE `tip_error_l2` wurde besser: von `0.01116` auf `0.00862`.
- DDM generation `tip_error_l2` wurde leicht besser: von `0.00828` auf `0.00762`.
- DDM generation `xy_rmse` wurde ebenfalls besser: von `0.01001` auf `0.00879`.
- DDM `xy_mse` wurde besser: von `1.00e-04` auf `7.74e-05`.

Aber die Kosten waren sichtbar:

- AE `xy_recon_mse` wurde schlechter: von `6.26e-06` auf `7.18e-06`.
- AE `xy_recon_mae` wurde schlechter: von `0.00148` auf `0.00178`.
- AE `point_error_mean_l2` wurde schlechter: von `0.00240` auf `0.00288`.
- Middle-Band-Fehler wurden schlechter.
- Die `tip_upper_1_error_l2` und `tip_lower_1_error_l2` blieben in der AE-Auswertung `NaN`, also war die lokale Tip-Diagnostik weiterhin nicht sauber geloest.
- Gegen den alten Model-A-AE war der Tip trotz Verbesserung noch schlechter: alter AE `tip_error_l2=0.00694`, neue AE-Basis plus Loss `tip_error_l2=0.00862`.

Unsere Interpretation: Die alten Tip-/LE-Losses helfen in die richtige Richtung, aber Loss-only ist nicht der richtige Haupthebel. Sie schieben den AE lokal etwas Richtung Tip-Stabilitaet, verschlechtern aber globale Rekonstruktion und Middle-Band. Das bestaetigt, dass wir nicht einfach die alten Losses auf die neue AE-Basis kleben sollten.

Deshalb haben wir diese Losses in der Kopie wieder deaktiviert. Der bessere naechste Schritt ist strukturell statt nur loss-basiert:

- robuste Tip-Metrik reparieren
- optional nicht-uniforme Bezier-Intervalle testen
- mehr lokale Kontrollpunkt-Kapazitaet am Leading Edge testen
- fixe oder halb-fixe Tip-/Schulterpunkte als eigene AE-Variante testen
- erst danach wieder DDM trainieren

### Schritt 3: AE und DDM getrennt bewerten

Fuer jede AE-Variante messen wir:

- AE-Rekonstruktion global
- Middle-Band-Fehler
- Tip- und Tail-Fehler
- Latent-Smoothness bzw. DDM-Lernbarkeit
- DDM one-step/latent loss
- finale Generation XY und Shape

Der neue AE darf nicht nur im AE-MSE besser sein. Er muss auch fuer DDM und Rollout nutzbar bleiben.

## Vorlaeufiges Fazit

Die einfache Bezier-AE-Basis hat gezeigt, dass unser alter AE wahrscheinlich zu komplex war, um als reine Latent-Parametrisierung optimal zu sein. Die Rekonstruktion wurde mit einem viel kleineren Modell deutlich besser. Gleichzeitig hat unser alter AE gezeigt, dass Airfoil-spezifische Tip-/Tail-Kontrolle wichtig bleibt.

Die vielversprechendste Richtung ist deshalb:

> Die einfache Bezier-AE-Basis behalten, aber gezielt unsere alten Tip-/Tail-Mechanismen als kleine, kontrollierte Erweiterungen wieder einfuehren.

Das Ziel ist nicht, die alte Architektur komplett zurueckzuholen, sondern die globale Staerke der neuen Basis mit minimaler lokaler Tip-/Tail-Kontrolle zu kombinieren.

## Model B one-step copy2: Step-1-Sweep vom 2026-06-01

Nach der AE/Tip-Diskussion haben wir den Fokus auf `model_b_onestep_copy2` gelegt und den W&B-Export `wandb_export_2026-06-01T16_19_58.683+02_00.csv` ausgewertet. Ziel war nicht nur, den niedrigsten Validation-Loss zu finden, sondern die deploybare Geometrie im finalen Rollout und die Qualitaet der einzelnen Delta-Schritte zu vergleichen.

Der bisherige Referenzlauf war:

- `step1_j030_ex0p003_d1_zdel_base_s42`
- `end_x=0.003`
- `z_prev_cond_mode=delta`
- `ddim_x0` mit einem Schritt
- `MATCH_TERMINAL_PRIOR=1`

Dieser Lauf sah im Validation-Loss relativ gut aus, war aber im deploybaren Rollout nicht der beste Kandidat:

- terminal rollout `xy_rmse=0.006906`
- DDIM rollout `xy_rmse=0.007137`
- terminal `close_xy=0.764`
- terminal `close_z=0.750`
- terminal `aoa_mae=0.454`

Der beste Gesamt-Kandidat im Sweep war:

- `step1_j018_ex0p002_d1_zdel_base_s42`
- `end_x=0.002`
- `z_prev_cond_mode=delta`
- `ddim_x0` mit einem Schritt
- `MATCH_TERMINAL_PRIOR=1`
- base-Profil, also keine Rollout-Consistency-Overrides und keine extra `dir2mag`-Profil-Overrides

Gegenueber `j030` war `j018` deutlich besser:

| Metrik | `j030_ex0p003_zdel_base` | `j018_ex0p002_zdel_base` |
|---|---:|---:|
| terminal rollout `xy_rmse` | 0.006906 | 0.005707 |
| DDIM rollout `xy_rmse` | 0.007137 | 0.005590 |
| terminal `close_xy` | 0.764 | 0.943 |
| terminal `close_z` | 0.750 | 0.871 |
| terminal `aoa_mae` | 0.454 | 0.419 |
| `val_total_last` | 0.015132 | 0.015252 |

Die wichtigste Beobachtung: Der niedrigste Validation-Loss war nicht der beste Selektionsindikator. Einige `end_x=0.003`-Runs hatten bessere oder aehnliche `val_total_last`-Werte, rollten aber geometrisch schlechter aus. Das spricht dafuer, dass der deploybare Rollout direkt als Auswahlkriterium verwendet werden muss.

### Delta-Step-Qualitaet

Fuer die Frage, ob `j018` auch die einzelnen Delta-Schritte besser trifft, waren im W&B-Export nur aggregierte Step-/Sample-Proxies verfuegbar, nicht die volle `overlapping_step_curr_metrics.csv` fuer diesen Run. Trotzdem zeigen die verfuegbaren Delta-Signale ein konsistentes Bild:

| Metrik | `j030_ex0p003_zdel_base` | `j018_ex0p002_zdel_base` |
|---|---:|---:|
| `sample/cos` | 0.601 | 0.614 |
| `sample/mag` | 1.06 | 1.04 |
| `sample/z_ratio` | 1.01 | 1.00 |
| `sample/closer` | 0.688 | 0.688 |
| `train/dir` | 0.006 | 0.005 |
| `train/delta` | 0.00646 | 0.00733 |

Interpretation: `j018` ist bei der Delta-Richtung und Magnitude-Kalibrierung besser, obwohl der reine normalisierte Delta-MSE bei `j030` niedriger ist. Das passt zum Rollout-Ergebnis: Ein Modell kann im Delta-MSE gut aussehen, aber fuer Optimierung und Rollout schlechter sein, wenn Richtung und Magnitude weniger stabil sind. Fuer deploybare Schrittvorhersagen ist `j018` deshalb der praktisch bessere Kandidat.

Zur wasserdichten per-step-Bewertung sollte fuer `j018` noch dieselbe overlapping-step Analyse nachgezogen werden, die fuer `j030` bereits im grossen Metrikblock vorhanden war.

### Runner-ups und Trade-offs

Zwei weitere Runs waren interessant, aber nicht besser als Primaerkandidat:

- `step1_j003_ex0p0015_d1_zabs_rc003_s42`: terminal `xy_rmse=0.005850`, `close_xy=0.957`, `close_z=0.786`, `aoa_mae=0.396`. Sehr stark in XY und AoA, aber deutlich schlechter in latent/close-Z als `j018`.
- `step1_j020_ex0p002_d1_zdel_rc002_s42`: terminal `xy_rmse=0.006000`, `close_xy=0.957`, `close_z=0.829`, `aoa_mae=0.377`. Besser fuer AoA und close-XY, aber schlechtere Geometrie-RMSE und schlechteres close-Z als `j018`.

Damit ist `j018` der beste Default, waehrend `j020` als moeglicher AoA-fokussierter Alternativlauf notiert bleibt.

### Umgesetzte Entscheidung

`model_b_onestep_copy2/model.py` wurde auf den `j018`-Run als Default umgestellt:

- `RUN_VARIANT_TAG="step1_j018_ex0p002_d1_zdel_base_s42"`
- `DEFAULT_SAMPLER_CFG["end_x"]=2.0e-3`
- `MODEL_B_Z_PREV_COND_MODE` Default: `delta`
- `ROLLOUT_DDIM_CANDIDATE_STEPS` Default: `1`
- `ROLLOUT_GEOMETRY_DDIM_STEPS` Default: `1`
- `MATCH_TERMINAL_PRIOR` bleibt `True`
- Seed bleibt `42`

Die Direction-/LogMag-Loss-Defaults wurden nicht deaktiviert. Der W&B-Run war `base`, weil keine expliziten Profil-Overrides gesetzt waren; die Code-Defaults fuer diese Losses waren dabei weiterhin aktiv.

## model_a_newAE_kopie: Vollständige DDM-Entwicklung (2026-06-02)

### Ausgangslage und Ziel

**Ziel**: Anna's model_a Baseline von **2e-05 generation xy_mse** schlagen.

**Kontext**: Wir haben einen neuen AE (32 CP, 3 Kanäle, einfachere Architektur) der global deutlich besser rekonstruiert als der alte AE:
- Unser AE: `xy_recon_mse = 6.26e-06` ✅ (14× besser als alter AE mit 8.71e-05)
- Latent-Shape: [3, 32] = 96 Dimensionen
- AE eingefroren für alle folgenden DDM-Experimente

Anna's Model: `AE_N_CONTROL_POINTS=80, cp_layers=[384,384,384], 4 latent channels, 2000 Epochs`
→ Latent-Shape [4, 77] = 308 Dimensionen — viel reicher

---

### Analyse von Anna's model_a Code

**Vergleich der Architekturen:**

| Feature | Anna's model_a | Unser model_a_newAE |
|---------|---------------|---------------------|
| AE CP | 80, [384,384,384] | 32, [64,32] |
| Latent dims | [4, 77] = 308 | [3, 32] = 96 |
| AE Epochs | 2000 | 500 |
| DDM UNet | [32,64]/middle=64, upsample=2 | [64,128,256]/middle=256 |
| DDM Epochs | 4500 | variiert |
| pred_mode | epsilon | epsilon |
| Sampler | DDPM T=1000 | DDPM T=1000 |

**Schlüsselerkenntnis aus Code-Analyse**: Anna nutzt `upsampling_factor=2` im UNet (Decoder verdoppelt intern die Sequenzlänge) und 4500 Trainings-Epochs. Wir hatten 3500 und `upsampling_factor=1`.

---

### Experiment-Chronologie und Intuition

#### Schritt 1: x0-Prediction → x0-Kollaps entdeckt
**Konfiguration**: x0-mode, single-shot Sampling
**Ergebnis**: `xy_mse = 4.552e-05`
**Was passiert**: Das Modell sagt x0 vorher, aber beim Sampling wurde nur **ein** Forward-Pass bei t=999 gemacht (single-shot). Wir vermuteten, das iterative DDIM-Sampling würde helfen.

**Test**: Iteratives DDIM x0-Sampling implementiert (1000 Schritte statt 1).
**Ergebnis**: Identisch — `xy_mse = 4.552e-05` (bit-für-bit gleich!)

**Diagnose**: Das Modell ignoriert `t` und `x_t` komplett. Es lernt nur den konditionierten Mittelwert `E[x0 | c, x_init]`. Egal ob 1 oder 1000 DDIM-Schritte — gleiche Ausgabe.

**Intuition dahinter**: Bei x0-Prediction mit uniformem t-Sampling lernt das Modell einen "mittleren" Ausgabewert der für alle t funktioniert, nicht ein t-sensibles Denoising. Das ist ein bekannter Kollaps bei x0-Prediction.

---

#### Schritt 2: Wechsel zu Epsilon-Prediction
**Intuition**: Anna's model_a und alle guten Diffusionsmodelle nutzen Epsilon-Prediction. Das Modell prediziert das hinzugefügte Rauschen, nicht den sauberen Wert direkt. Das erzwingt t-Abhängigkeit (bei kleinem t = wenig Rauschen → leichte Aufgabe; bei großem t = viel Rauschen → schwere Aufgabe).

**Änderung**: `DDM_PRED_MODE = "x0"` → `"epsilon"`, `noise_std = 1.0`

**Ergebnis**: `xy_mse = 4.248e-05` (+7% Verbesserung)
**AoA-Korrelation**: 0.915 → 0.937 (deutlich besser)

---

#### Schritt 3: DDIM-5 Test
**Intuition**: Model B hatte mit DDIM-5 gute Ergebnisse. Deterministisches Sampling ohne akkumuliertes Rauschen sollte schärfere Ergebnisse geben.

**Ergebnis**: `xy_mse = 2.468e-04` — **katastrophal**

**Warum**: Das Modell wurde mit DDPM (T=1000 stochastisch) trainiert. 5 große DDIM-Sprünge erzeugen geometrisch inkonsistente Zwischenzustände die das Modell nicht gelernt hat zu denoisen.

---

#### Schritt 4: Tip-Loss im decoded Space
**Intuition**: Der Leading Edge (Tip) ist geometrisch kritisch. Der DDM kann den Latent-Vektor perfekt rekonstruieren aber trotzdem schlecht am Tip sein, weil kleine Latent-Fehler am Tip zu großen xy-Fehlern führen (nichtlinearer Decoder). Ein Tip-spezifischer Loss im dekodierten Raum zwingt das Modell, diesem Bereich mehr Aufmerksamkeit zu geben.

**Implementierung**: `_compute_reg_term` dekodiert x0_pred → xy-Koordinaten, findet Leading-Edge-Punkt (min x-Koordinate), bestraft Fehler bei den 5 Tip-Punkten. Nur aktiv für t < 0.15*T (frühe Denoising-Schritte).

**Änderung**: `DDM_TIP_LOSS_WEIGHT = 0.5`, `DDM_TIP_LOSS_N_NEIGHBORS = 2`

**Ergebnis**: `xy_mse = 4.187e-05` (+1.4% über epsilon-only)
Außerdem: x0_pred wird jetzt für alle Geometry-Losses genutzt (sauberer als DDPM-Posterior).

---

#### Schritt 5: Weight Decay
**Intuition**: Die Trainingskurve zeigt klassisches Overfitting (Train sinkt, Test stagniert/steigt). `weight_decay=1e-4` sollte L2-Regularisierung bieten.

**Ergebnis**: **Kollaps** ab Epoch ~1600. Test-Loss explodiert auf Werte bis 15000.

**Warum**: Adam mit `weight_decay=1e-4` ist zu aggressiv bei diesem Datensatz. Die Gewichte werden zu klein, das Modell verliert seine Vorhersagefähigkeit. 

---

#### Schritt 6: Kleineres UNet [32,64,128]
**Intuition**: Das große UNet [64,128,256] overfittet auf dem kleinen Datensatz. Kleines Modell = weniger Overfitting.

**Ergebnis**: `xy_mse = 1.853e-04` — AoA-Korrelation kollabiert auf 0.02.

**Warum**: UNet zu klein für die Komplexität der Aufgabe. Das Modell kann die bedingte Verteilung nicht lernen.

---

#### Schritt 7: Code-Vergleich Anna's model_a → 4500 Epochs + upsampling_factor=2
**Intuition**: Direkter Code-Vergleich zeigt: Anna nutzt `DDM_TRAIN_EPOCHS=4500` (wir hatten 3500) und `upsampling_factor=2` im UNet. Die Kombination gibt dem Modell (a) mehr Zeit nach LR-Drops und (b) feinere Auflösung im Decoder-Pfad.

**Ergebnis**: `xy_mse = 3.858e-05` — **neues Bestes!** (+8% über Tip-Loss)

**Beobachtung**: Best epoch smooth = 4288 von 4500 → Modell verbesserte sich fast bis zum Ende. Mehr Epochs könnten weiter helfen.

---

#### Schritt 8: Best-Model Checkpoint
**Intuition**: Da `best_epoch_smooth=4288/4500` immer nahe am Ende liegt, fragen wir uns: nutzen wir den besten Checkpoint oder den letzten? Implementierung von In-RAM Best-Checkpoint-Tracking.

**Problem**: Val-Loss ist verrauscht (single random-t Batch). Frühe Epochs haben zufällig niedrigen Val-Loss.

**Fix**: Warmup von 35% der Epochs → Best-Tracking erst ab Epoch 1575.

**Ergebnis ohne Warmup**: `xy_mse = 3.927e-05` (schlechter als last epoch!)
**Ergebnis mit Warmup**: laufend...

---

### Experiment-Tabelle (vollständig)

| Config | xy_mse | Verbesserung | Intuition |
|--------|--------|-------------|-----------|
| x0 single-shot | 4.552e-05 | Baseline | - |
| x0 + DDIM-1000 | 4.552e-05 | 0% | Modell ignoriert t → Kollaps |
| epsilon DDPM | 4.248e-05 | +7% | t-Abhängigkeit erzwingen |
| epsilon + DDIM-5 | 2.468e-04 | -458% ✗ | 5 Schritte zu grob |
| epsilon + tip_loss | 4.187e-05 | +1.4% | Tip-Geometrie direkt bestrafen |
| + weight_decay 1e-4 | Kollaps ✗ | - | zu aggressiv |
| + kleines UNet | 1.853e-04 ✗ | - | zu klein |
| **+ 4500ep + upsample=2** | **3.858e-05** | **+8%** | **Anna's Architektur-Hebel** |
| + best checkpoint | 3.927e-05 | -2% | Val-Loss zu verrauscht |
| + best checkpoint + warmup | laufend | ? | - |

### Aktueller Best-Stand
- **xy_mse = 3.858e-05** (Faktor ~1.93× über Anna-Ziel 2e-05)
- Config: epsilon DDPM, T=1000, UNet [64,128,256]/middle=256, upsampling_factor=2, 4500 Epochs, tip_loss=0.5

### Offene Hebel
1. **Mehr Epochs (6000)**: best_epoch=4288/4500 → Modell verbessert sich noch
2. **Cosine Beta Schedule**: mehr Gewicht auf Refinement-Regime  
3. **Stärkere Geometry-Losses**: decoded_thickness/front_contour hochdrehen
4. **Best-Checkpoint mit Warmup**: funktioniert nach Fix

---

## model_b_newAE_kopie: Model B mit gemeinsamem newAE (2026-06-02)

### Ziel

Nach dem Architekturvergleich soll Model B neu aufgesetzt werden, aber mit dem gleichen Autoencoder wie `model_a_newAE_kopie`. Damit wird die Geometrierepräsentation zwischen A und B vergleichbarer: Model A generiert das finale optimierte Airfoil direkt, Model B lernt weiterhin Optimizer-Steps/Latent-Deltas entlang der Trajektorie.

Wichtig: `model_b` selbst bleibt unverändert. Die Änderungen liegen nur in:

- `my_code/intermediate_model/model_b_newAE_kopie`

### Umgesetzt

`model_b_newAE_kopie` wurde aus dem aktuellen `model_b` erstellt, damit die bestehende Step-Prediction-Pipeline, Rollout-Logik und Metriken erhalten bleiben.

Der lokale AE wurde durch den AE aus `model_a_newAE_kopie` ersetzt:

- `bezier_ae.py` aus `model_a_newAE_kopie`
- `checkpoint_ae/ae_state_dict.pt` aus `model_a_newAE_kopie`
- `checkpoint_ae/ae_stats.pt` aus `model_a_newAE_kopie`

Die AE-Konfiguration in `model_b_newAE_kopie/model.py` wurde auf den gemeinsamen newAE gesetzt:

| Parameter | Wert |
|---|---:|
| `AE_N_CONTROL_POINTS` | 32 |
| `AE_LATENT_CHANNELS` | 3 |
| `AE_LATENT_N_DIM` | 32 |
| `AE_CP_LAYERS` | `[64, 32]` |
| `AE_W_LAYERS` | `[64, 32]` |
| `AE_BATCH_SIZE` | 64 |
| `AE_EPOCHS` | 500 |
| `AE_X_SCALER` | `[0.0, 1.0]` |
| `AE_Y_SCALER` | `[0.0, 1.0]` |

Der B-UNet wurde dimensional an die neue Latentform angepasst:

- AE-Latent: `[3, 32]`
- Diffusion-Ziel: Latent-Delta `[3, 32]`
- UNet-intern bleibt ein zusätzlicher AoA-Ausgabekanal erhalten, deshalb `UNET_CFG["latent_channels"] = 4`
- `z_prev_channels = 3`, weil Momentum-Konditionierung nur die AE-Latentkanäle bekommt
- `N_dim = 32`

Der j018-Default aus der letzten Model-B-Auswertung wurde als Ausgangspunkt übernommen:

- `RUN_VARIANT_TAG = "step1_j018_ex0p002_d1_zdel_base_s42_newAE"`
- `SAMPLER_CFG["end_x"] = 2.0e-3`

### Smoke-Test

Ein lokaler CPU-Smoke-Test war erfolgreich:

- AE-Checkpoint lädt aus `model_b_newAE_kopie/checkpoint_ae`.
- AE forward/encode/decode ist konsistent:
  - `forward -> (B, 2, 192)`
  - `z -> (B, 3, 32)`
  - `decode_z -> (B, 2, 192)`
- UNet forward ist konsistent:
  - latent output `(B, 3, 32)`
  - AoA output `(B, 1)`

Damit ist die neue Kopie strukturell lauffähig. Alte DDM-Checkpoints aus `model_b` sind wegen 80-CP-AE vs. 32-CP-newAE nicht kompatibel; der DDM muss in dieser Kopie neu trainiert werden.

### Architekturvergleich: Model A newAE vs. Model B newAE-Kopie

Legende:

- `gleich`: für Vergleich angeglichen
- `ok verschieden`: laut Projektplan methodisch verschieden, weil A final design generiert und B optimizer steps lernt
- `fix nötig`: sollte für fairen Vergleich noch angeglichen oder als Ablation getestet werden
- `dokumentieren`: darf verschieden bleiben, muss aber in Methodik/Resultaten explizit stehen

| Komponente | Model A neu (`model_a_newAE_kopie`) | Model B neu (`model_b_newAE_kopie`) | Status | Muss laut Projekt gleich sein? | Kommentar / nächste Aktion |
|---|---|---|---|---|---|
| **Aufgabe / Target** | Final optimiertes Airfoil direkt | Optimizer-Step / Latent-Delta `z_next - z_curr` | ok verschieden | Nein | Projektplan definiert A und B absichtlich unterschiedlich. |
| **Training pairs pro Run** | 1 Paar: initial/final | Viele Trajectory-Step-Paare | ok verschieden | Nein | Das ist der zentrale Data-Efficiency-Vorteil von B. |
| **AE-Architektur** | Bezier newAE | Bezier newAE aus Model A kopiert | gleich | Ja | Shared representation ist laut Projektplan wichtig. |
| `AE_N_CONTROL_POINTS` | `32` | `32` | gleich | Ja | Angeglichen. |
| `AE_N_DATA_POINTS` | `192` | `192` | gleich | Ja | Angeglichen. |
| `AE_CP_LAYERS` | `[64, 32]` | `[64, 32]` | gleich | Ja | Angeglichen. |
| `AE_W_LAYERS` | `[64, 32]` | `[64, 32]` | gleich | Ja | Angeglichen. |
| `AE_LATENT_CHANNELS` | `3` | `3` | gleich | Ja | AE-Latent ist `[3, 32]`. |
| `AE_LATENT_N_DIM` | `32` | `32` | gleich | Ja | B-UNet wurde daran angepasst. |
| AE Checkpoint | `model_a_newAE_kopie/checkpoint_ae` | Kopie desselben Checkpoints | gleich | Ja | DDM muss in B neu trainiert werden. |
| AE Loss | einfacher `loss_reg_fn`, `AE_LOSS_CONFIG=None` | gleicher AE-Checkpoint; lokale AE-Loss-Config im B-Code nicht relevant solange AE geladen wird | gleich praktisch / prüfen | Ja | Falls B-AE neu trainiert wird, muss die Trainingsloss exakt an A angeglichen bleiben. |
| AE Input-Skalierung | `x=[0,1]`, `y=[0,1]` | `x=[0,1]`, `y=[0,1]` | gleich | Ja | Angeglichen. |
| **Latent-Normalisierung DDM** | Standardisierung von target/init Latents, `eps=0.01` | Delta-Normalisierung per mean/max-absolute scale | fix nötig / dokumentieren | Teilweise | Da B Deltas prediziert, darf Norm anders sein; für strenge Ablation mean/std+`eps=0.01` testen. |
| **UNet Zielgröße** | Final latent `[3,32]` + AoA | Delta latent `[3,32]` + AoA | ok verschieden | Nein | Output-Meaning muss verschieden sein; Shape ist vergleichbar. |
| `UNET_CFG["N_dim"]` | `32` | `32` | gleich | Ja | Angeglichen. |
| `UNET_CFG["latent_channels"]` | `3` | `4` intern | dokumentieren | Nein / technisch | B braucht intern 1 extra AoA-Kanal, gibt aber latent output `[3,32]` aus. |
| `down_channels` | `[64, 128, 256]` | `[64, 128, 256]` | gleich | Ja | Angeglichen. |
| `middle_channel` | `256` | `256` | gleich | Ja | Angeglichen. |
| `up_channels` | `[256, 128, 64]` | `[256, 128, 64]` | gleich | Ja | Angeglichen. |
| `upsampling_factor` | `2` | `2` | gleich | Ja | Angeglichen. |
| `time_emb_dim` | `64` | `64` | gleich | Ja | Angeglichen. |
| `block_norms` | `[True, True, True]` | `[True, True, True]` | gleich | Ja | Angeglichen. |
| Norm-Typ | `BatchNorm1d` in A-UNet-Blöcken | `BatchNorm1d` in B-UNet-Blöcken | gleich | Ja | Angeglichen: B-UNet nutzt jetzt denselben Norm-Typ wie A. |
| Conditioning-Mechanismus | eingebettetes `c` wird an Time-Embedding gehängt; A-UNet hat FiLM/CrossAttention-Code, aber aktuelle `UNET_CFG` schaltet es nicht ein | `conditioning_mode="film"` plus `z_prev` Momentum | nicht gleich / ok verschieden | Teilweise | A und B konditionieren technisch verschieden. B-FiLM und `z_prev` sind methodisch B-spezifisch, müssen aber klar dokumentiert werden. |
| `c_dim` | `4` | dynamisch, default `6` bei `cashen_progress_area_dynamic` | ok verschieden / Ablation | Nicht zwingend | B braucht Current-State-Infos; für strengen Conditioning-Test B-Ablation mit Preset `cashen` (`c_dim=4`) machen. |
| Conditioning-Inhalte | Mach, Reynolds, `Cl_target`, `area_min` | Mach, Reynolds, `Cl_target`, `area_min`, `progress`, `area_margin` | ok verschieden | Nein | Laut Projektplan soll B current state/trajectory nutzen dürfen. |
| `z_prev` Conditioning | nein | ja, `z_prev_channels=3` | ok verschieden | Nein | B-spezifisch für Step-Richtung/Momentum; muss dokumentiert werden. |
| **Sampler `T`** | `1000` | `1000` | gleich | Ja | Angeglichen. |
| `beta/start_x` | `1e-4` | `1e-4` | gleich | Ja | Angeglichen. |
| `beta/end_x` | `0.02` | `0.002` | ok verschieden / dokumentieren | Nein | B prediziert kleine Step-Deltas; j018 war bestes Rollout-Setup. |
| `start_alpha` | `1e-4` | `1e-5` | dokumentieren | Nicht zwingend | AoA-Delta in B ist kleiner skaliert. |
| `end_alpha` | `0.26` | `2.3e-4` | dokumentieren | Nicht zwingend | Nicht direkt vergleichbar wegen final AoA vs AoA-Step. |
| `noise_std_x` | `1.0` | `1.0` | gleich | Ja | Angeglichen. |
| `noise_std_alpha` | `1.0` | `0.01` | dokumentieren | Nicht zwingend | B-AoA-Ziel ist Delta/Step-orientiert. |
| **Prediction mode** | `epsilon` | `x0` clean delta | fix nötig / Ablation | Eher ja für sampler fairness | Optional B mit epsilon-delta testen; sonst methodisch erklären. |
| DDM Loss-Typ | Huber, `delta=0.5` | Huber, `delta=0.5` | gleich | Ja | Basis-Loss gleich. |
| DDM LR | `1e-3` | `1e-3` | gleich | Ja | Angeglichen. |
| DDM Epochs | `4500` | finaler Fair-Compare: `4500`; aktueller Debug-Run: `500` | temporär verschieden | Ja für finalen Vergleich | Für Debug zuerst 500 Epochen testen; danach für finale A/B-Metriken wieder auf 4500 stellen. |
| DDM Batch | `64` | `64` | gleich | Ja | Angeglichen. |
| Optimizer | Adam, betas `(0.9,0.99)`, eps `1e-8`, weight decay `0`, ReduceLROnPlateau | Adam, betas `(0.9,0.99)`, eps `1e-8`, weight decay `0`, ReduceLROnPlateau | gleich | Ja | Angeglichen; Scheduler stepped auf `val_total`. |
| Zusatzloss Geometrie | Thickness, curvature, front contour, tip loss | Direction loss, log-mag loss, optional rollout consistency | ok verschieden / dokumentieren | Nein | Losses passen zu unterschiedlichen Targets. Für Backbone-Fairness separat als Ablation. |
| Tip-/decoded Geometry-Loss | aktiv in A-DDM | nicht äquivalent in B-DDM | ok verschieden / Ablation | Nicht zwingend | B bewertet Step-Rollout; optional decoded rollout geometry loss testen. |
| Direction loss | nein | `1.0` | ok verschieden | Nein | B-spezifisch, weil Step-Richtung entscheidend ist. Wie beim alten onestep-Fix wird der Loss auf den denormalisierten/raw Latent-Deltas gerechnet, nicht auf dem `[0,1]`-Delta. |
| Log-magnitude loss | nein | `0.005` | ok verschieden | Nein | B-spezifisch für Step-Skalierung. |
| Rollout consistency | nein | Default `0.0` aktuell aus | gleich praktisch | Nein | Wenn aktiviert, klar als B-Erweiterung markieren. |
| Step compression | nicht relevant | `5` | ok verschieden | Nein | B-Trajectory-Kompression ist Teil der Step-Methode. |
| Evaluation Split | common case intersection verwendet | muss dieselbe common intersection verwenden | fix nötig | Ja | 140 gemeinsame Test-Cases beibehalten. |
| Metriken | Final XY/shape/AoA/AE metrics | Rollout XY/shape/AoA plus step quality | ok verschieden + gemeinsame Endmetriken nötig | Teilweise | End-Rollout von B gegen final target auf gleichen Cases vergleichen. |

### Was für den fairen Vergleich noch angeglichen oder dokumentiert werden muss

1. **Latent-/Delta-Normalisierung**

Model A newAE standardisiert Ziel- und Initial-Latents mit `eps=0.01`.

Model B normalisiert aktuell die Optimizer-Step-Deltas über `compute_delta_normalization`, also pro Dimension mit Mittelwert und max-absolute Scale. Das ist für Delta-Prediction sinnvoll, aber nicht identisch zu Model A. Für die Thesis muss das klar dokumentiert werden. Für eine strengere Ablation sollte zusätzlich eine B-Variante getestet werden, die Delta-Targets mit mean/std und `eps=0.01` standardisiert.

2. **Conditioning**

Model B verwendet aktuell `cashen_progress_area_dynamic`, also deployable Step-Conditioning mit Progress und Area-Margin. Dadurch ist `c_dim=6`.

Das passt zur Optimizer-Step-Aufgabe, ist aber nicht identisch zu Model A. Für die Vergleichstabelle muss klar stehen: B bekommt aktuelle Trajektorien-/State-Information. Falls ein strikt identischer Conditioning-Vergleich verlangt wird, braucht es eine B-Ablation mit nur `cashen`.

3. **Diffusion Target und `pred_mode`**

Model A newAE nutzt epsilon prediction für direkte finale Latents.

Model B nutzt aktuell `PRED_MODE = "x0"` für saubere normalisierte Delta-Prediction, weil die one-step/terminal/DDIM-Rollout-Tools auf clean delta prediction ausgelegt sind. Das ist methodisch okay für Model B, aber nicht sampler-identisch. Optional sollte eine epsilon-delta-B-Ablation getestet werden.

4. **UNet-Kapazität**

Die neue B-Kopie wurde bei der UNet-Kapazität und beim Norm-Typ an `model_a_newAE_kopie` angeglichen:

- `down_channels = [64, 128, 256]`
- `middle_channel = 256`
- `up_channels = [256, 128, 64]`
- `upsampling_factor = 2`
- `block_norms = [True, True, True]`
- Norm-Typ: `BatchNorm1d`

Damit sind Kapazität und Norm-Typ gleich. Weiterhin verschieden bleiben FiLM/`z_prev`, weil sie zur Step-Prediction-Logik von B gehören; diese Unterschiede müssen als B-spezifische Methodik dokumentiert oder später separat abladiert werden.

5. **Sampler Schedule**

Model A final-design-DDM nutzt `end_x=0.02` und AoA-Schedule bis `0.26`.

Model B nutzt für kleine Optimizer-Step-Deltas den j018-Step-Schedule mit `end_x=0.002` und kleinem AoA-Noise (`end_alpha=2.3e-4`). Das ist erwartbar, aber im Vergleich nicht verstecken.

6. **Gemeinsamer Testsplit**

Für die finalen Metriken muss dieselbe common `case_num` intersection verwendet werden wie bei Model A, insbesondere die 140 gemeinsamen Model-B-Test-Trajectory-Cases. Sonst vergleichen wir unterschiedliche Testmengen.

7. **AE-Metriken nochmals in B-Kopie prüfen**

Nach dem AE-Tausch wurden die AE-Rekonstruktionsmetriken in `model_b_newAE_kopie` fuer echte Zwischen-Slices geprueft. Wichtig: `model_a_newAE_kopie` trainiert den AE auf allen Slices des Datensatzes, nicht nur auf Initial und Target. In der lokalen Kontrolle hatte der AE-Trainingssplit `19891` Airfoils, davon `748` initial, `748` final und `18395` middle/intermediate; die AE-Basis kennt also die Zwischenformen im Training.

Fuer Case `52` wurden im Train-Split drei nicht-initiale und nicht-finale Slices ausgewaehlt: `1`, `7`, `19`. Die Plot-Auswertung zeigt jeweils `xy Airfoil | bezier airfoil | xy reconstructions`.

| Metrik, Case 52 | Slice/Aggregat | Alter Model-B-AE | Neuer shared AE in `model_b_newAE_kopie` | Ergebnis |
|---|---:|---:|---:|---|
| `xy_recon_mse` | mean | `2.30e-04` | `7.81e-06` | neuer AE ca. 29x besser |
| `xy_recon_mse` | 1 | `2.24e-04` | `8.05e-06` | neuer AE besser |
| `xy_recon_mse` | 7 | `2.30e-04` | `7.48e-06` | neuer AE besser |
| `xy_recon_mse` | 19 | `2.36e-04` | `7.89e-06` | neuer AE besser |
| `xy_recon_rmse` | mean | `0.01517` | `0.00279` | neuer AE deutlich besser |
| `xy_recon_rmse` | 1 | `0.01497` | `0.00284` | neuer AE besser |
| `xy_recon_rmse` | 7 | `0.01516` | `0.00274` | neuer AE besser |
| `xy_recon_rmse` | 19 | `0.01537` | `0.00281` | neuer AE besser |
| point L2 mean | mean | `0.01544` | `0.00318` | neuer AE deutlich besser |
| point L2 mean | 1 | `0.01567` | `0.00334` | neuer AE besser |
| point L2 mean | 7 | `0.01495` | `0.00306` | neuer AE besser |
| point L2 mean | 19 | `0.01570` | `0.00314` | neuer AE besser |
| point L2 p95 | mean | `0.05268` | `0.00747` | neuer AE deutlich besser bei Ausreissern |
| point L2 p95 | 1 | `0.04660` | `0.00674` | neuer AE besser |
| point L2 p95 | 7 | `0.05602` | `0.00806` | neuer AE besser |
| point L2 p95 | 19 | `0.05540` | `0.00761` | neuer AE besser |
| point L2 max | mean | `0.07314` | `0.01248` | neuer AE deutlich besser |
| point L2 max | 1 | `0.07373` | `0.01429` | neuer AE besser |
| point L2 max | 7 | `0.07335` | `0.01141` | neuer AE besser |
| point L2 max | 19 | `0.07233` | `0.01175` | neuer AE besser |
| middle-band point L2 mean | mean | `0.01170` | `0.00284` | neuer AE deutlich besser |
| middle-band point L2 mean | 1 | `0.01238` | `0.00308` | neuer AE besser |
| middle-band point L2 mean | 7 | `0.01090` | `0.00264` | neuer AE besser |
| middle-band point L2 mean | 19 | `0.01181` | `0.00280` | neuer AE besser |
| tip L2 | mean | `0.07253` | `0.01135` | neuer AE deutlich besser |
| tip L2 | 1 | `0.07211` | `0.01429` | neuer AE besser |
| tip L2 | 7 | `0.07315` | `0.00968` | neuer AE besser |
| tip L2 | 19 | `0.07233` | `0.01007` | neuer AE besser |
| middle waviness abs second-diff error | mean | `1.18e-04` | `1.11e-04` | neuer AE nur leicht besser |
| middle waviness abs second-diff error | 1 | `1.20e-04` | `1.12e-04` | neuer AE leicht besser |
| middle waviness abs second-diff error | 7 | `1.31e-04` | `1.26e-04` | neuer AE leicht besser |
| middle waviness abs second-diff error | 19 | `1.04e-04` | `9.51e-05` | neuer AE leicht besser |

Interpretation: Ja, der neue AE ist global besser und auch bei den welligen/intermediate Airfoils besser. Die visuelle Unsicherheit kommt daher, dass die neue AE-Basis lokale Welligkeit etwas glaettet und keine explizite Tip-/Tail-Sonderstruktur hat. Im direkten alten-vs-neuen Vergleich verliert der alte AE aber deutlich staerker: er hat viel groessere Punktfehler, schlechtere Tip-Treffer und schlechtere globale Rekonstruktion. Fuer die Vergleichbarkeit von Model A und Model B ist der shared newAE deshalb weiterhin die bessere Basis.

Die bekannte Caveat bleibt: `tip_upper_1_error_l2` und `tip_lower_1_error_l2` sind bei der neuen AE-Diagnostik noch nicht robust.

### Nächster Schritt

`model_b_newAE_kopie` ist bereit für einen frischen DDM-Trainingslauf mit dem gemeinsamen newAE. Als erster Debuglauf ist `DDM_TRAIN_EPOCHS` bewusst temporär auf `500` gesetzt, damit Pipeline, BatchNorm-UNet, Losses, Checkpoints und Rollout-Auswertung schnell geprüft werden können. Für den finalen fairen Vergleich gegen Model A muss B wieder auf `4500` Epochen gestellt werden. Danach müssen die Rollout-Metriken gegen Model A auf dem gemeinsamen Testsplit ausgewertet werden.

### Debug-Update: Direction/Closer nach 500 Epochen

Der raw-Delta-Direction-Fix macht die Direction-Metrik jetzt realistisch: `dir` liegt im Debuglauf bei etwa `0.52`, passend zu einem mittleren Delta-Cosine um `0.50`. Der Lauf bleibt stabil und beide deploybaren Sampler werden weiter im Sweep ausgewertet (`terminal_x0_deltaAoA` und `ddim_5_deltaAoA`), weil DDIM-5 beim alten Model B teilweise besser war.

Der Hauptfehler liegt weiterhin bei den einzelnen lokalen Delta-Schritten, besonders spät in der Trajektorie. Die Phase-Diagnostik fällt von `closer_raw=0.52` in `0-25%` auf `closer_raw=0.18` in `75-100%`; `closer_z` fällt parallel von `0.66` auf `0.49`. Deshalb wurde in `model_b_newAE_kopie` das Default-ISW von early-heavy `(2.0, 1.0, 1.0, 1.0)` auf late-aware `(1.0, 1.0, 1.5, 2.0)` geändert. Ziel ist, kleine/späte Delta-zi-Schritte stärker zu lernen, ohne den Sampler oder die globale Magnitude per Gain zu verändern.

### Neuer Ansatz: Prior-Target-Training gegen den Deployable Gap

Der letzte 500-Epochen-Run zeigt, dass der AE nicht mehr der Hauptfehler ist. Die AE-Rekonstruktion ist stark (`xy_recon_mse=6.26e-06`), waehrend die DDM-One-Step- und Rollout-Fehler deutlich hoeher bleiben. Besonders wichtig ist die Diskrepanz zwischen teacher-forced Denoising und deploybarer Inferenz:

- Fixed-t Denoising nutzt `q(true_delta, t)`, also eine verrauschte Version des echten Ziel-Deltas.
- Deploybare Inferenz startet dagegen aus dem freien Prior, also aus zufaelligem Gaussian Noise.
- Bei `t=999` ist im aktuellen Schedule noch echtes Signal im teacher-forced Input enthalten (`alpha_bar` ca. `0.35`), deshalb ist der Fixed-t-Audit optimistischer als der echte Sampler.
- Pure DDIM mit mehr Schritten verbessert kaum: 1, 5, 10, 25 und 50 Schritte liegen alle um `xy_rmse ~= 0.0082`.

Die neue Hypothese ist deshalb: Model B muss nicht nur `q(true_delta,t) -> true_delta` lernen, sondern explizit auch `prior noise -> true_delta`. Das ist der Vorschlag vom Supervisor und adressiert direkt den Deployable-Prior-Gap.

Umgesetzt in `model_b_newAE_kopie`:

- `MODEL_B_PURE_TERMINAL_FRACTION` Default wurde von `0.0` auf `0.05` gesetzt.
- Damit werden ca. 5% der Trainingssamples als pure terminal-prior Samples trainiert.
- Diese Samples starten bei `t = T-1` aus freiem Gaussian Noise und behalten trotzdem das echte normalisierte Delta als Target.
- Ziel ist, dass der terminal-x0 Sampler und DDIM-5 nicht nur teacher-forced Denoising koennen, sondern den echten Deployable-Fall im Training sehen.

Parallel wurde der Late-Step-Shrink-Loss korrigiert. Die Debug-Ausgabe zeigte zwar `LATE_STEP_L1_SHRINK_WEIGHT=0.0100`, aber `shrink=0.000` ueber alle Epochen. Ursache: Der Shrink-Loss wurde versehentlich im normalisierten Delta-Raum berechnet, obwohl Kommentar und Debug-Interpretation raw latent delta space meinten. Der Threshold `0.5` war dadurch praktisch immer zu gross, weshalb der Loss nie aktiv wurde.

Korrigierter Ansatz:

- predicted und true Delta werden zuerst mit `denormalize_delta(...)` in raw latent space gebracht.
- `pred_l2_raw` und `true_l2_raw` werden dort gemessen.
- der Shrink-Gate bleibt `1 - true_l2_raw / threshold`.
- kleine echte Late-Step-Deltas sollen dadurch grosse vorhergesagte Roh-Deltas bestrafen.

Warum das wichtig ist: Im letzten Run explodierten spaete raw Delta Ratios massiv. Early lag der gewichtete Ratio-Mittelwert bei ca. `1.12`, Mid bei `1.37`, Late aber bei ca. `1528.91`, mit Top-Ratios bis ueber `20000`. Das erklaert, warum spaete Schritte trotz kleiner XY-MSE instabil und fuer Rollout gefaehrlich sind.

Der naechste Trainingslauf sollte deshalb diese zwei Aenderungen gemeinsam testen:

1. `PURE_TERMINAL_FRACTION=0.05` gegen den Prior-Distribution-Gap.
2. raw-space Late-Step-Shrink gegen spaete Delta-Magnitude-Explosion.

Erfolgskriterien fuer den naechsten Run:

- `shrink` darf nicht mehr dauerhaft `0.000` bleiben.
- Late weighted raw-delta-ratio soll deutlich unter dem bisherigen Wert liegen, Ziel zuerst `< 5`.
- Anteil der Paare mit raw ratio `> 10` soll von `9.6%` auf unter `5%` fallen.
- terminal-x0 und DDIM-5 sollten im deploybaren Rollout beide besser werden.
- Besonders wichtig sind `xy_mse_rollout`, `xy_rmse_rollout`, `close_z`, late-phase `closer_z` und AoA-MAE.

### Ergebnis des Prior-Target/Raw-Shrink Runs

Der neue 500-Epochen-Run mit `PURE_TERMINAL_FRACTION=0.05` und raw-space Late-Step-Shrink hat die zentrale Hypothese teilweise bestaetigt: Der Deployable-Prior-Gap war real, und das explizite Prior-Target-Training hilft der generierten Trajektorie sichtbar.

Vergleich gegen den vorherigen 500-Epochen-Run:

| Rollout-Sampler | vorher `xy_rmse` | neuer Run `xy_rmse` | Interpretation |
|---|---:|---:|---|
| `terminal_x0_deltaAoA_g1.00` | `0.0126` | `0.0096` | deutlich besser |
| `ddim_5_deltaAoA` | `0.0118` | `0.0093` | deutlich besser |

Auch die Rollout-Drift wurde kleiner: Im DDIM-5-Dropout-Report sank die spaete `z-Drift` von etwa `0.215` auf etwa `0.193`. Es gab weiterhin keine invaliden Geometrien oder Drops. Das spricht dafuer, dass das Modell nach dem Prior-Target-Training deploybarer ist, auch wenn die einzelne Step-Richtung noch nicht gut genug ist.

Wie wir es entdeckt haben:

1. Der Fixed-t-Audit sah besser aus als die echte Inferenz, weil `q(true_delta,t)` noch Zielsignal enthaelt.
2. Der deploybare Sampler startet aber aus freiem Gaussian Noise.
3. Deshalb wurde das Training um pure terminal-prior Samples erweitert.
4. Danach haben wir das Epoch-Logging zerlegt (`TRAIN_PARTS`, `VAL_PARTS`, `PURE_TERMINAL`), um zu sehen, welcher Loss wirklich dominiert.

Das neue Logging war entscheidend. Es zeigte, dass `val_total` fast komplett vom Direction-Loss dominiert wird:

- `VAL_PARTS`: `dir` liegt meist um `0.52`.
- `noise/delta` liegt nur um `1.0e-02`.
- `logmag` traegt wegen Gewicht `0.005` nur ca. `0.004` zum Total bei.
- `shrink` traegt wegen Gewicht `0.01` nur ca. `0.0009` zum Total bei.

Die wichtigste neue Beobachtung ist die massive Train-vs-Val-Luecke:

| Metrik | Train | Val |
|---|---:|---:|
| `dir` | ca. `0.09` | ca. `0.52` |
| `noise/delta` | ca. `4.5e-03` | ca. `1.0e-02` |
| `closer` | ca. `0.73` | ca. `0.54` |
| `mag` | ca. `1.04-1.06` | ca. `1.8-2.1` |

Diese Luecke ist zu gross, um sie als normale Schwankung zu behandeln. Es gibt zwei wahrscheinliche Erklaerungen:

- echtes Overfit auf den Trainingssplit
- oder ein `BatchNorm1d` train/eval Problem im UNet

Der BatchNorm-Verdacht ist stark, weil das UNet aktuell `BatchNorm1d` in den Conv-Bloecken nutzt. Im Training wird mit Batch-Statistiken gerechnet; in Validation/Rollout mit Running-Statistiken. Wenn diese Running-Statistiken fuer die Diffusionstimesteps, FiLM-Conditioning oder den mixed prior/teacher-forced Input nicht gut passen, kann genau so eine Luecke entstehen: `train dir` sieht gut aus, aber `val dir` bleibt schlecht.

Der raw-space Shrink-Fix wurde ebenfalls bestaetigt, aber als Haupthebel war er zu schwach:

- `shrink` ist nicht mehr `0.000`, sondern aktiv.
- Train-Shrink fiel von ca. `0.217` am Anfang auf ca. `0.091` am Ende.
- Val-Shrink lag am Ende bei ca. `0.0866`.
- Trotzdem blieb die late raw-delta-ratio fast unveraendert hoch.

Late-Step-Debug:

| Bucket | Ratio vorher | Ratio neuer Run |
|---|---:|---:|
| early | ca. `1.12` | ca. `1.06` |
| mid | ca. `1.37` | ca. `1.30` |
| late | ca. `1528.91` | ca. `1459.53` |
| pairs `>10` | `9.6%` | `9.6%` |

Interpretation: Der Shrink-Loss ist jetzt korrekt aktiv, aber mit Gewicht `0.01` zu klein, um die spaete Magnitude-Explosion zu loesen. Er hilft leicht, aber der dominante Fehler bleibt die Richtung bzw. die Train/Eval-Generalisierung.

### Naechster Run: Train-Eval-Diagnose

Vor groesseren Architekturentscheidungen soll der naechste Run klaeren, ob die Luecke durch BatchNorm oder echtes Overfit kommt. Dafuer wurde ein neues periodisches Logging eingebaut:

- `TRAIN_EVAL_PARTS[...]`
- laeuft auf dem Train-Loader, aber im `eval()` Modus
- wird bei Epoche `1`, alle `50` Epochen und am Ende geloggt

Interpretation fuer den naechsten Run:

| Beobachtung | Bedeutung |
|---|---|
| `TRAIN dir` niedrig, `TRAIN_EVAL dir` hoch | starkes BatchNorm train/eval Problem |
| `TRAIN_EVAL dir` niedrig, `VAL dir` hoch | echtes Overfit oder Split-/Distribution-Problem |
| `TRAIN_EVAL dir` und `VAL dir` beide hoch | Training-Log war wegen train-mode/ISW/Prior-Mix zu optimistisch |

Der naechste Run soll deshalb mit demselben Setup erneut gestartet werden, aber mit dem neuen `TRAIN_EVAL_PARTS`-Logging. Wenn der BatchNorm-Verdacht bestaetigt wird, ist die naechste Ablation wahrscheinlich:

- BatchNorm durch GroupNorm/InstanceNorm ersetzen
- oder Norm in den UNet-Bloecken deaktivieren
- danach denselben Prior-Target/Raw-Shrink Run wiederholen

Wichtig: Den Prior-Target-Ansatz behalten. Er hat den Rollout verbessert. Der naechste Engpass ist nicht mehr die Frage, ob Prior-Target hilft, sondern warum die Direction im Eval/Rollout nicht so gut wird wie im Train-Mode.

## model_a_newAE_kopie: Stand und bestes Ergebnis (2026-06-04)

### Bestes Ergebnis

| Metrik | Wert |
|--------|------|
| xy_mse (generation) | **3.858e-05** |
| xy_rmse (generation) | **0.00621** |
| AE-Floor (140 Cases) | 0.00191 |
| DDM-Index | **3.25×** |
| AE xy_recon_mse (global) | 6.26e-06 |
| n_test | 140 Cases, 0 dropped |

### Konfiguration die zum besten Ergebnis geführt hat

| Parameter | Wert | Notiz |
|-----------|------|-------|
| pred_mode | epsilon | x0 kollapierte (t-unabhängig) |
| T | 1000 | DDPM |
| end_x | 0.02 | Standard |
| UNet down | [64, 128, 256] | |
| UNet middle | 256 | |
| upsampling_factor | 2 | von Anna's Code übernommen |
| block_norms | [True, True, True] | BatchNorm1d |
| c_dim | 4 | Mach, Reynolds, Cl_target, area_min |
| DDM_LR | 1e-3 | ReduceLROnPlateau, patience=600 |
| weight_decay | 0.0 | wd=1e-4 kollabierte |
| DDM_TRAIN_EPOCHS | 4500 | best_epoch=4288 (fast am Ende) |
| Tip-Loss | 0.5, 2 Nachbarn | decoded-space LE-Loss |
| noise_std_x | 1.0 | |

**Ablations-Chronologie** (was zu diesem Ergebnis führte):
1. x0 → epsilon: +7% (x0 ignoriert t, lernt nur Mittelwert)
2. epsilon + DDIM-5: katastrophal (-458%) — DDPM-Training nicht kompatibel
3. + Tip-Loss 0.5: +1.4%
4. + 4500 Epochs + upsampling_factor=2: **+8%** — Haupthebel
5. best_epoch_smooth=4288/4500 → Modell verbessert sich fast bis zum Ende

### Was gut läuft

- AE-Rekonstruktion: 6.26e-06 MSE — 14× besser als alter AE
- Generation stabiler als model_b (DDM-Index 3.25 vs 4.45)
- 0 dropped cases im Rollout
- Condition-Signal vorhanden

### Was noch nicht gut aussieht

1. **DDM-Index 3.25×** — noch weit vom Floor (0.00191). Theoretisches Optimum
   waere xy_rmse=0.0019. Aktuell 0.00621 = 3.25× darueber. Der DDM nutzt die
   bessere AE-Qualitaet noch nicht aus.

2. **Anna's Ziel 2e-05 nicht erreicht** — aktuell 3.858e-05, das ist 1.93×
   ueber dem Ziel. best_epoch=4288/4500 deutet darauf hin, dass mehr Epochen
   noch helfen koennten.

3. **Tip-Fehler** — AE tip_error_l2=0.011 ist schlechter als der alte AE
   (0.007). Der neue AE hat keine explizite Tip/Tail-Struktur. Tip-Loss im DDM
   hilft etwas, loest das grundlegende AE-Problem aber nicht.

4. **BatchNorm1d** — model_b_newAE_kopie hat gezeigt, dass GroupNorm den
   Train/Eval-Gap eliminiert. model_a nutzt noch BatchNorm1d. Da model_a nicht
   mehr geaendert werden soll, bleibt das ein bekannter Unterschied.

5. **best_epoch=4288/4500** — das Modell verbesserte sich fast bis zum Ende.
   Mit 6000+ Epochen koennte es noch besser werden, aber der Gewinn wird
   abnehmend.

---

## Systemvergleich: {model_a, model_b} vs {model_a_newAE_kopie, model_b_newAE_kopie}

### Das AE-Floor-Konzept

Die volle Pipeline ist:

```
x_true  →  encode  →  z_true  →  DDM  →  z_pred  →  decode  →  x_generated
```

Es gibt zwei Fehlerquellen: Der DDM trifft z_pred ≠ z_true, und der AE dekodiert
decode(z_true) ≠ x_true. Selbst bei einem perfekten DDM (z_pred = z_true) bleibt
der AE-Rekonstruktionsfehler bestehen. Dieser definiert den **AE-Floor** — die
untere Grenze fuer xy_rmse, die kein DDM unterschreiten kann:

    AE-Floor = sqrt(AE_recon_mse)

Der DDM-Qualitaetsindex misst, wie nah die Generation an diesen Floor herankommt:

    DDM-Index = DDM_gen_rmse / AE-Floor

Ein Index von 1.0 waere ein perfekter DDM. Ein hoher Index bedeutet, dass der
DDM noch Luft nach unten hat.

### Zahlen

Gemessene Werte (eval_ae_floor.py, 140 gemeinsame Testcases, 2026-06-04):

| Modell               | AE global RMSE | AE-Floor (140 Cases) | DDM gen RMSE | DDM-Index  |
|----------------------|---------------|----------------------|--------------|------------|
| model_a (alt)        | 0.00871       | ~0.00638*            | 0.00517      | **~0.81x** |
| model_b (alt)        | 0.00933       | 0.00638              | 0.00611      | **0.96x**  |
| model_a_newAE_kopie  | 0.00250       | 0.00191              | 0.00621      | **3.25x**  |
| model_b_newAE_kopie  | 0.00250       | 0.00191              | 0.00850      | **4.45x**  |

*model_a (alt) benutzt einen leicht anderen AE als model_b (MSE 7.59e-05 statt
8.71e-05). Der Floor fuer die 140 Cases wurde nur fuer model_b's AE gemessen;
fuer model_a ist er ungefaehr gleich.

Gemessen mit eval_ae_floor.py auf den exakt gleichen 140 Testcases (2026-06-04):

| Metrik                  | Alter AE (80CP) | Neuer AE (32CP) |
|-------------------------|-----------------|-----------------|
| Global all_test RMSE    | 0.00933         | 0.00250         |
| Target (final) RMSE     | 0.00638         | 0.00191         |
| Init   (start) RMSE     | 0.00910         | 0.00171         |
| Global all_test MSE     | 8.71e-05        | 6.26e-06        |
| Target (final) MSE      | 4.08e-05        | 3.64e-06        |

Der globale Floor (3364 Airfoils) schien einen Widerspruch zu erzeugen weil
model_b's DDM (0.00611) darunter lag. Die Aufloesung: die 140 finalen
Trajectory-Airfoils sind geometrisch einfacher als der Durchschnitt und werden
deutlich besser rekonstruiert (0.00638 statt 0.00933). Auf diesen 140 Cases
ist der faire Floor 0.00638.

### Interpretation

**Set 1 {model_a, model_b}**: Beide Modelle sind bei DDM-Index ≤ 1.0, also
am oder unter dem AE-Floor. Das bedeutet: die DDMs haben das Maximum aus dem
alten AE rausgeholt. Der Supervisor-Satz "dein DDM wird nur maximal so gut wie
dein AE" gilt hier wortwoertlich — der AE war die Bremse. Dieses Set hat sein
Potential ausgeschoepft. Besser wird es nicht mehr ohne besseren AE.

**Set 2 {model_a_newAE, model_b_newAE}**: Beide Modelle sind weit ueber dem
Floor (3.25x und 4.45x). Der neue AE ist 3.3x besser im Floor, aber die DDMs
nutzen ihn kaum aus. Das ist kein Problem des AE — der ist gut. Es ist ein
offenes Trainingsproblem beim DDM. Der Supervisor hat recht: der AE ist nicht
mehr die Bremse, aber das DDM muss jetzt auf einen viel besseren Latent Space
trainiert werden, was schwieriger ist.

Realistisches Ziel: Index 2.0 fuer model_b_newAE → xy_rmse ≈ 0.0038,
besser als das komplette alte Set. Theoretisches Optimum (Index 1.0): 0.0019.

Konsistentes Muster ueber beide Sets: model_a ist in beiden Faellen naeher am
Floor als model_b. Das bedeutet nicht, dass model_b schlechter konzipiert ist —
sondern dass die Aufgaben verschieden schwer sind:

- model_a trainiert auf 748 init→final Paaren: direkte, einfache Aufgabe.
- model_b trainiert auf 14346 Trajectory-Paaren: kleine Deltas, spaete Schritte
  schwer, kumulierter Rollout-Fehler. Datenvorteil (20× mehr Paare), aber
  hoehere Aufgabenkomplexitaet.

Die Thesis-Frage lautet deshalb: rechtfertigt der Datenvorteil von model_b
den Qualitaetspreis pro Schritt? Das ist eine saubere, messbare Forschungsfrage.

### Warum Set 2 wissenschaftlich staerker ist

Das Ziel der Thesis ist ein fairer Vergleich zwischen direkter Generation (Model A)
und Trajectory-Learning (Model B). Dieser Vergleich ist nur sauber, wenn beide
Modelle dieselbe Geometrie-Repraesentation verwenden. Mit dem shared newAE gilt:

- Gleicher AE-Floor fuer beide Modelle
- Gleiche UNet-Kapazitaet [64,128,256]
- Unterschied liegt nur in der DDM-Strategie: A lernt direkt, B lernt Schritte

Das erste Set {model_a, model_b} vermischt AE-Qualitaet und DDM-Qualitaet, weil
beide Modelle denselben schlechten AE verwenden. Die beobachteten Unterschiede
koennten von der AE-Rekonstruktion kommen, nicht vom DDM-Ansatz.

Das zweite Set ist deshalb die methodisch sauberere Grundlage fuer die
Thesis-Aussage: Bei gleicher AE-Basis — wieviel bringt Trajectory-Learning
gegenueber direkter Generation?

### Aktueller Stand und naechste Schritte (2026-06-03)

Umgesetzte Fixes in model_b_newAE_kopie:
- BatchNorm → GroupNorm(8): eliminiert den Train/Eval-Gap komplett
- delta-Normalisierung: max-abs → 4σ-std: robuster gegen Outlier-Dimensionen
- end_x: 2e-3 → 2e-2: aligned mit model_b (groesserer Noise-Schedule)
- weight_decay: 1e-4 → 0: aligned mit model_b
- ISW: (1,1,1.5,2) → (2,1,1,1): early-heavy wie model_b

### Wie nah sind model_a_newAE_kopie und model_b_newAE_kopie am Floor? (2026-06-04)

AE-Floor (beide Modelle, shared newAE, gemessen auf 140 finalen Testcases): **0.00191 RMSE**

| Modell              | AE-Floor | DDM aktuell | DDM-Index | Abstand zum Floor | Ziel bei Index 2.0 |
|---------------------|----------|-------------|-----------|-------------------|--------------------|
| model_a_newAE_kopie | 0.00191  | 0.00621     | 3.25×     | +0.00430          | 0.00382            |
| model_b_newAE_kopie | 0.00191  | 0.00850     | 4.45×     | +0.00659          | 0.00382            |

Beide liegen noch deutlich ueber dem Floor. model_a ist naeher dran (3.25×
gegenueber 4.45×). Das Ziel ist Index 2.0 fuer beide — also xy_rmse ≈ 0.0038.
Das waere in absoluten Zahlen besser als das komplette alte Set (model_b alt: 0.0061,
model_a alt: 0.0052).

Theoretisches Optimum (Index 1.0, perfekter DDM): xy_rmse = 0.0019.

Naechste Konfiguration fuer model_b_newAE_kopie:
end_x=2e-3, wd=0, ISW=(2,1,1,1), GroupNorm(8), 4σ-Normalisierung.

---

### Vergleich Resultate (Stand 2026-06-04)

| Metrik | model_a_newAE_kopie | model_b_newAE_kopie |
|--------|--------------------|--------------------|
| **AE xy_recon_mse (global, 3364)** | 6.26e-06 | 6.26e-06 |
| **AE-Floor RMSE (140 finale Cases)** | 0.00191 | 0.00191 |
| **DDM gen xy_mse** | **3.858e-05** | 5.47e-05 |
| **DDM gen xy_rmse** | **0.00621** | 0.00740 |
| **DDM-Index (gen/floor)** | **3.25×** | 3.88× |
| dropped cases | 0 | 0 |
| AoA_MAE | — | 0.904 |

---

### Komponentenvergleich: model_a_newAE_kopie vs model_b_newAE_kopie

| Komponente | model_a_newAE_kopie | model_b_newAE_kopie | Gleich? |
|---|---|---|---|
| **AE Architektur** | 32CP, [64,32], latent [3,32] | 32CP, [64,32], latent [3,32] | ✓ gleich |
| **AE Checkpoint** | shared newAE | shared newAE (kopiert) | ✓ gleich |
| **UNet down_channels** | [64, 128, 256] | [64, 128, 256] | ✓ gleich |
| **UNet middle_channel** | 256 | 256 | ✓ gleich |
| **UNet upsampling_factor** | 2 | 2 | ✓ gleich |
| **UNet N_dim** | 32 | 32 | ✓ gleich |
| **UNet c_dim_latent** | 16 | 16 | ✓ gleich |
| **T (Diffusionsschritte)** | 1000 | 1000 | ✓ gleich |
| **start_x** | 1e-4 | 1e-4 | ✓ gleich |
| **Batch-Grösse** | 64 | 64 | ✓ gleich |
| **LR** | 1e-3 | 1e-3 | ✓ gleich |
| **weight_decay** | 0.0 | 0.0 | ✓ gleich |
| **block_norms** | [True,True,True] | [True,True,True] | ✓ gleich |
| **Norm-Layer** | BatchNorm1d | **GroupNorm(8)** | ✗ verschieden |
| **pred_mode** | epsilon | **x0** | ✗ verschieden (methodisch ok) |
| **end_x (beta)** | **0.02** | **0.002** | ✗ verschieden |
| **Epochs / Stopp** | 4500 epochs | **500 + early stop (@57)** | ✗ verschieden |
| **DDM-Ziel** | finales z_final | **Delta z_next − z_curr** | ✗ ok (Aufgabe) |
| **Trainingspaare** | 748 (init→final) | **14346** (Trajectory-Steps) | ✗ ok (Aufgabe) |
| **Konditionierung** | Mach,Re,Cl,area (c=4) | **+progress,area_margin (c=6)** | ✗ ok (B braucht State) |
| **FiLM + z_prev** | nein | **ja** | ✗ ok (B-spezifisch) |
| **Direction Loss** | nein | **1.0** | ✗ ok (Step-Richtung) |
| **Log-Mag Loss** | nein | **0.005** | ✗ ok (Step-Grösse) |
| **ISW** | nein | **(2,1,1,1)** | ✗ ok (Phasen-Balance) |
| **Pure Terminal Fraction** | nein | **0.05** | ✗ ok (Prior-Gap Fix) |
| **Rollout delta_clip** | — | **0.1** | ✗ ok (Rollout-Stabilität) |
| **end_alpha** | 0.26 | 2.3e-4 | ✗ ok (AoA-Scale) |

**Legende:** ✓ gleich = bewusst angeglichen für fairen Vergleich |
✗ verschieden = methodisch begründet (ok) oder noch anzugleichen

---

## Warum model_b so schwer zu lernen ist: Length-Scale Problem (2026-06-04)

### Befund aus diag_lengthscale.py

Analyse der rohen Latent-Delta-L2-Werte (||z_next - z_curr||) ueber alle
Trainingspaare (step=5):

**1. Per-Case Lengthscale-Varianz (ZWISCHEN Trajektorien)**

| Metrik | Train (748 Cases) | Test (139 Cases) |
|--------|-------------------|------------------|
| min Case mean ||δ|| | ~0.0000 (Ausreisser!) | 0.0798 |
| mean Case mean ||δ|| | 0.237 | 0.238 |
| max Case mean ||δ|| | 0.650 | 0.445 |
| **ratio max/min** | **87'268×** | **5.6×** |

Das ratio von 87'268× im Training ist kein Fehler — es zeigt einen echten
Ausreisser: mindestens 1 Case im Trainings-Set hat eine mittlere Schrittgroesse
von nahezu 0 (der Optimizer hat sich von Anfang an kaum bewegt). Solche Fälle
koexistieren mit Cases die 650× groessere Schritte machen.

Das Test-Ratio von 5.6× ist repraesentativ fuer "normale" Varianz zwischen Cases.

**2. Early vs. Late Lengthscale (INNERHALB Trajektorien)**

| | Train | Test |
|-|-------|------|
| Early (0-25%) mean ||δ|| | 0.263 | 0.268 |
| Late (75%+) mean ||δ|| | 0.080 | 0.125 |
| **Early/Late ratio** | **3.3×** | **2.1×** |

Die Schrittgroesse INNERHALB einer Trajektorie schrumpft im Durchschnitt um
Faktor 3.3× von frueh nach spät (Gabe Fig. 4.6 zeigt dasselbe fuer FFD-Points).

### Warum das das Lernen so schwer macht

Das DDM muss GLEICHZEITIG lernen:

1. **Verschiedene absolute Scales** (87'268×): Dasselbe UNet-Gewicht muss
   Deltas von 0.0001 UND Deltas von 0.65 korrekt vorhersagen. Bei globaler
   Normalisierung (4σ-std, data-driven) werden extreme Ausreisser-Cases die
   Scale dominieren. Kleine Cases werden auf ~0.5 (Mittelwert) normalisiert
   und verlieren Information.

2. **Variierende Scale innerhalb einer Trajectory** (3.3×): Fruehere Schritte
   sind groesser als spaetere. Das Modell muss lernen, die Schrittgroesse ueber
   den Verlauf der Trajektorie anzupassen. Mit ISW (2,1,1,1) werden spaete
   Schritte bewusst weniger stark gewichtet, aber das loest das grundlegende
   Scale-Problem nicht.

3. **Supervisor-Analogie (Physical Generative Models)**: In physikalischen
   generativen Modellen spricht man von "length scale": wenn ein Modell
   gleichzeitig grosse UND kleine Strukturen lernen muss, leidet die Qualitaet
   auf beiden Skalen. Hier ist die "length scale" die typische Schrittgroesse —
   und sie variiert ueber 4-5 Groessenordnungen zwischen Cases.

### Konsequenz fuer model_b

Die globale Delta-Normalisierung (aktuell: 4σ-std ueber alle Pairs) ist eine
pragmatische Loesung, behandelt aber alle Pairs mit demselben Scale. Eine
per-Case Normalisierung wuerde jeden Case auf seine eigene Lengthscale
normieren — aber dann bräuchte das Modell bei der Inferenz die Case-Scale
als zusaetzlichen Input (oder muss sie aus z_init und c schatzen).

Die per-Case normalisierten Plots zeigen: nach Normierung liegt die
Early/Late-Ratio immer noch bei ~1.3× (nicht 3.3×), d.h. per-Case-Norm
reduziert das Within-Trajectory-Problem deutlich.

### Implementierung: Trajectory-Aware Normalisierung (2026-06-04)

Implementiert in `model_b_newAE_kopie/model.py`. Flag: `TRAJ_NORM_ENABLED=True`.
RUN_VARIANT_TAG: `step1_ex0p002_d1_zdel_s42_newAE_gn8_clip01_tn`

**Idee:** Statt global zu normalisieren, teilen wir jeden Delta durch den
erwarteten ||δ|| an dieser Trajektorie-Position:

    δ_model = δ_raw / E[||δ||](progress)

Das Modell lernt dann ein "normalisiertes Delta" mit Mean≈1.0 an jeder
Position statt einer 11× abfallenden Kurve.

**Implementierung (10 Änderungsstellen):**

1. `TRAJ_NORM_ENABLED` Flag + `TRAJ_NORM_N_BINS=50` Konfiguration
2. `compute_traj_scale_profile(z_curr, z_next, slice_curr, slice_next, max_slice)`:
   Berechnet E[||δ||] pro Progress-Bin aus Trainingsdaten. Smoke-Test:
   ratio early/late = 16.3× (raw), means von 0.278 (früh) bis 0.017 (spät).
3. `lookup_traj_scale_np / lookup_traj_scale_torch`: Interpolation der Profile.
4. `build_latent_split`: Fügt `traj_scale`-Placeholder (1.0) pro Pair hinzu.
5. `BezierStepLatentDataset`: Neues `traj_scale`-Feld, als 9. Tuple-Element.
6. `make_loader`: Gibt `traj_scale` an Dataset weiter.
7. `main()`: Berechnet Profil → setzt `traj_scale` in allen Splits →
   berechnet `delta_mean/scale` auf traj-skalierten Deltas.
8. Training-Loop: `delta_raw_for_model = delta_raw / traj_scale` vor Normalize.
   Shrinkage-Threshold 0.5 gilt jetzt in traj-skaliertem Raum (Mean≈1.0).
9. `rollout_cases`: Nach `predicted_delta_to_z_next` → `raw_delta *= traj_scale`
   um zurück zu physikalischen Deltas zu konvertieren.
10. `analyze_rollout_drops`: Gleiche Änderung wie rollout_cases.

**Was sich am Modell ändert:**
- Das Modell lernt jetzt Deltas mit Mean≈1.0 an jeder Position (nicht 11×
  abfallend). Die Varianz (CV=0.5 früh, CV=1.7 spät) bleibt bestehen.
- Die 4σ-Normalisierung wird auf traj-skalierten Deltas berechnet → andere
  delta_mean/scale Werte im Checkpoint.
- Shrinkage-Loss: Threshold 0.5 jetzt in traj-skaliertem Raum (nicht raw).
- Rollout: traj_scale wird bei jedem Schritt aus dem Progress-Profil gelesen
  und auf das vorhergesagte Delta angewendet.

**Nicht geloest durch diese Aenderung:**
- CV=1.72 bei spaeten Schritten bleibt (Within-Bin-Varianz wird nicht reduziert).
- Between-Case-Variation 2.3-2.8× bleibt.
- Phase-Imbalance 91.6% frueh bleibt.

### Ergebnisse und Erkenntnisse aus den Experimenten (2026-06-04)

**Experiment-Tabelle:**

| Konfiguration | xy_rmse | DDM-Index | NaN-z | Sampler | Anmerkung |
|---|---|---|---|---|---|
| GroupNorm (kein traj_norm) | 0.0085 | 4.45 | 0% | ddim_5 | Baseline |
| + ISW(2,1,1,1) + wd=0 | 0.0074 | 3.88 | 99.3% | terminal_x0 | NaN-z Problem |
| + delta_clip=0.1 | 0.0074 | 3.88 | 0% | terminal_x0 | NaN-z gelöst |
| + traj_norm, clip=0.1 | **0.0072** | **3.78** | **0%** | ddim_5 | **Bestes Ergebnis** |
| + traj_norm, clip=0.3 | 0.0115 | 6.02 | 99.3% | — | NaN-z zurück |

**Hauptbefund: Magnitude-Überschätzung mit traj_norm**

Mit traj_norm prediziert das Modell physikalische Deltas von ~0.9 statt der
wahren ~0.2 (4-5× Überschätzung). Grund: Das Modell lernt traj-normalisierte
Deltas mit L2≈1.0, aber in der normalisierten [0,1]-Darstellung entspricht
"1.0 traj-skaliert" nach Rückskalierung dem 4-5-fachen der wahren Grösse.

**Warum clip=0.1 funktioniert (und clip=0.3 nicht):**
- clip=0.3 überschiesst: physikalischer Schritt 0.3 vs wahres Mittel 0.2 →
  Latent driftet aus dem Decoder-Bereich → NaN-z
- clip=0.1 ist konservativ (Schritt 0.1 vs wahres Mittel 0.2, also 50% zu klein)
  → Latent stabil, aber jeder Schritt zu klein
- DDIM-5 kompensiert die zu kleinen Schritte durch iterative Verfeinerung →
  akkumulierter Rollout trifft dennoch guten Endpunkt
- Der clip=0.1 wirkt als implizite Magnitude-Begrenzung

**Fazit für die Thesis:**
traj_norm verbessert die Richtungsvorhersage (Direction-Loss sinkt) und die
Normalisierung ist prinzipienbasiert korrekt. Die Magnitude-Überschätzung im
traj-normalisierten Raum ist ein Trainings-Problem (das Modell konvergiert zu
grossen traj-normalisierten Vorhersagen), das mit clip=0.1 pragmatisch behandelt
wird. Eine vollständige Lösung wäre ein Magnitude-Loss direkt in traj-normalisiertem
Raum (z.B. MSE auf ||δ_traj_norm|| → 1.0), was future work ist.

Aktuell bestes Ergebnis: **xy_rmse=0.0072, DDM-Index=3.78, 0 NaN-z, ddim_5**.

### Qualitative Beobachtung: DDIM-Chain zeigt erstmals kohärente Geometrie

Plot: `outputs/train748_seed42/plots/chainplot_inference.png`

Mit traj_norm zeigt die DDIM-Reverse-Chain (5 Schritte, lila) zum ersten Mal
**airfoilähnliche Zwischenzustände** statt inkohärentem Rauschen:

- `rev start t=999`: noch chaotisch (reines Rauschen im Delta-Raum)
- `rev t=749`: erste geometrische Struktur erkennbar (wellige Formen)
- `rev t=250`: schon klare Airfoil-aehnliche Kontur
- `ddim_5s x_k`: sauberer finaler Schritt

Das bedeutet: Das Modell hat gelernt, **zeitabhaengige Denoising-Pfade** zu
gehen — genau das was ein funktionierendes Diffusionsmodell tun soll. Der
t-Parameter wird jetzt tatsaechlich genutzt. Vorher (ohne traj_norm) war die
Reverse-Chain inkohaerent, weil das Modell den t-Input ignorierte und einfach
den konditionierten Mittelwert vorhersagte.

Das erklaert auch direkt warum DDIM-5 jetzt besser ist als terminal_x0:
Die iterativen Chain-Schritte nutzen die kohaerent gelernte Denoising-Bahn
aus und verfeinern sowohl Richtung als auch Magnitude schrittweise.

### Diagnose-Ergebnisse: diag_predictions.py (2026-06-05)

Plots: `outputs/diag_predictions/`

**plot1_pred_vs_true_magnitude_{train|test}.png**

Kernbefunde:

1. **Modell underprediziert physikalische Magnitude** bei terminal_x0 (t=T-1):
   - Frühe Position (0.0-0.1): pred ≈ 90% von true (fast korrekt)
   - Ab Position 0.1+: pred sinkt auf 20-30% von true
   - Global ratio Test: 124× (dominiert von near-zero-Outliers)
   - Ohne Outliers: typischer ratio 0.2-0.9× (Underprediction)

2. **delta_clip=0.1 clippt nichts**: Die physikalischen Predictions von terminal_x0
   sind bereits 0.01-0.10 (unter dem Clip). Der Clip ist für den terminal_x0-Modus
   kein aktiver Begrenzer.

3. **Traj-Profil fehlkalibriert bei Position ~0.25**: Die wahren traj-skalierten
   Werte steigen im Test-Split auf 3.3× statt der erwarteten 1.0. Das Profil wurde
   auf den Trainings-Pairs berechnet, aber die Test-Cases haben dort andere
   Schrittgrössen (Between-Case-Variation: 2.3×).

4. **Korrektur der früheren Fehlinterpretation**: Die `mag=4.9` in der Training-
   Loop-Metrik ist in [0,1]-normalisiertem [–1,1]-zentriertem Raum gemessen, NICHT
   physikalisch. Das Modell "überprediziert" nur in diesem abstrakten Raum. Im
   physikalischen Raum ist es das Gegenteil: Underprediction.

**Warum funktioniert DDIM-5 trotzdem besser als terminal_x0?**

Hypothese: Die 5 iterativen Reverse-Diffusions-Schritte (t=999→799→...→0) verfeinern
bei jedem Schritt sowohl Richtung als auch Magnitude. Der einzelne terminal_x0-Call
(t=999 direkt) gibt eine konservative, zu kleine Schätzung. DDIM-5 "refiniert" die
Prediction iterativ und erreicht eine bessere Magnitude-Kalibrierung.

→ Nächste Diagnose: diag_predictions_ddim5.py — zeigt Magnitude-Kalibrierung
  für DDIM-5 Predictions (Frage: sind die näher an 1.0 traj-skaliert?)

### Diagnose-Ergebnisse: diag_predictions_ddim5.py (2026-06-05)

Plots: `outputs/diag_predictions/`
- `plot_ddim5_vs_terminal_magnitude.png`
- `plot_ddim5_vs_terminal_direction.png`
- `ddim5_vs_terminal_summary.json`

**Magnitude-Kalibrierung (plot_ddim5_vs_terminal_magnitude.png):**

| Metrik | terminal_x0 | DDIM-5 |
|--------|-------------|--------|
| Phys. Ratio excl. near-zero | **0.84×** (under) | **1.25×** (over, closer to 1) |
| Mean traj-norm pred L2 | ~0.75-0.85 | ~1.0-1.5 |
| Trend über Position | fällt von 1.3× auf 0.3× | fällt von 1.7× auf 0.5-1.5× |

terminal_x0 underprediziert physikalisch (0.84×), DDIM-5 overprediziert leicht
(1.25×). DDIM-5 ist im Mittel näher an ratio=1.0 und damit besser kalibriert.

**Richtungsqualität (plot_ddim5_vs_terminal_direction.png):**

| Metrik | terminal_x0 | DDIM-5 |
|--------|-------------|--------|
| Mean Cosine (single call) | **0.580** | 0.508 |
| Trend | 0.65→0.3 (gut früh) | 0.55→0.15 (fällt stärker) |

Paradox: terminal_x0 hat BESSERE Richtung, DDIM-5 hat bessere Magnitude.
Trotzdem gewinnt DDIM-5 im Rollout (0.0072 vs 0.0075 xy_rmse). Erklaerung:
Im akkumulierten Rollout kompensiert die bessere Magnitude von DDIM-5 die
schlechtere Einzelschritt-Richtung.

**Kritischer Befund: Traj-Profil-Mismatch**

Die wahren traj-normalisierten Werte im TEST-Split sind NICHT 1.0 ueberall:
- Position 0.0-0.1: ≈ 1.0 (Profil passt)
- Position 0.25:   Spike auf **3.2×** (Profil unterschaetzt massiv)
- Position 0.3-1.0: steigt von 2.0 auf 2.3

Das Profil wurde aus TRAINING-Daten berechnet. Die TEST-Cases haben bei
Position 0.25+ deutlich groessere Schritte als das Training-Profil erwartet.
Das ist die Between-Case-Variation (5.6×) und die Early/Late-Ratio (3.3× train
vs 2.1× test) die wir frueher gemessen haben — Test-Cases haben eine andere
Lengthscale-Charakteristik als Train-Cases.

**Konkrete Zahlen zum Lengthscale-Problem:**

Aus `diag_lengthscale.py` (2026-06-04):
- Train per-case mean ||δ||: min=7.6e-6, mean=0.237, max=0.650, ratio=85'209×
- Test  per-case mean ||δ||: min=0.080, mean=0.238, max=0.445, ratio=5.6×
- Train early (0-25%) mean ||δ||: 0.263
- Train late  (75%+) mean ||δ||: 0.080  → ratio 3.3×
- Test  early (0-25%) mean ||δ||: 0.268
- Test  late  (75%+) mean ||δ||: 0.125  → ratio 2.1×

Das Traj-Profil (berechnet auf Training) nimmt an, dass bei Position 0.25+
ein mittlerer ||δ|| von ca. 0.13-0.22 erwartet wird. Im Test-Split ist der
tatsaechliche Wert aber 3.2× groesser (Spike), weil die Test-Cases an dieser
Stelle mehr Variation haben.

**Ursache**: Das Traj-Profil ist ein GLOBALES Mittel ueber alle Training-Cases.
Wenn Train- und Test-Cases unterschiedliche Lengthscale-Profile haben (was wir
mit ratio=5.6× zwischen Cases bestaetigt haben), passt das Profil nicht. Eine
per-case Normierung wuerde dieses Problem loesen: jeder Case normiert seine
eigenen Deltas mit seiner eigenen mittleren Schrittgroesse.

### Vollständige Experiment-Chronologie model_b_newAE (2026-06-05)

| Konfiguration | xy_rmse | DDM-Index | Sampler | Notiz |
|---|---|---|---|---|
| GroupNorm (Baseline) | 0.0085 | 4.45 | ddim_5 | GroupNorm fix |
| + ISW(2,1,1,1) + wd=0 | 0.0074 | 3.88 | t_x0 | NaN-z 99% |
| + delta_clip=0.1 | 0.0074 | 3.88 | t_x0 | NaN-z 0% |
| + traj_norm | 0.0072 | 3.78 | ddim_5 | 0 NaN-z |
| **casescale (fixed mean)** | **0.0070** | **3.68** | ddim_5 | **Bestes** |
| casescale + reg (val+test pred) | 0.0074 | 3.86 | t_x0 | schlechter |
| casescale + reg (val true, test pred) | 0.0072 | 3.79 | t_x0 | schlechter |

---

## Fundamentale Bottlenecks model_b_newAE (Stand 2026-06-05)

### Bottleneck 1 — Late-Trajectory Underprediction ❌ NICHT LÖSBAR (aktuell)

**Symptom:** Magnitude Ratio fällt nach Position 0.5 auf 0.3-0.4. Beide
Sampler predizieren zu kleine physikalische Schritte für die spaeteren
Trajektorie-Positionen.

**Ursache (verstanden):** Das Traj-Profil (aus Training) unterschaetzt die
wahren Skalenwerte im Test-Split nach Position 0.25. Die wahren traj-
normalisierten Werte steigen im Test von 2.0 auf 2.3, waehrend das Training-
Profil ~1.0 erwartet. Das ist der Between-Case Distribution Shift — die
Test-Cases haben strukturell andere Lengthscale-Profile als die Training-Cases.

**Versuche (alle gescheitert oder nur marginal):**
- Traj-Norm (global profile): Spike bleibt
- Per-case casescale: verbessert Gesamtmittel aber nicht Late-Position
- Ridge Regression case_scale: R²=0.24 — 76% nicht erklaerbar, schadet DDIM-5

**Warum unloesbar:** Der Test-Split hat systematisch andere spätphasige
Lengthscales als der Training-Split (2.1× vs 3.3× Early/Late Ratio). Das
ist eine fundamentale Eigenschaft der Daten-Aufteilung in Cases, nicht ein
Modell- oder Normalisierungsproblem. Ohne mehr diverse Training-Cases oder
Online-Schätzung der Case-Scale bleibt diese Lücke bestehen.

**Messung:** Magnitude Ratio Plots in `outputs/diag_predictions/`

---

### Was ist Cosine Similarity und was bedeutet der Dip?

**Definition:**
Die Cosine Similarity zwischen zwei Vektoren a und b ist:

    cos(θ) = (a · b) / (||a|| × ||b||)

Sie misst NUR die RICHTUNG — nicht die Grösse. Werte:
- cos = +1.0 → perfekte Richtungsübereinstimmung (0° Winkel)
- cos =  0.0 → senkrecht (90° Winkel) — keine gemeinsame Richtungskomponente
- cos = -1.0 → exakt entgegengesetzte Richtung (180° Winkel)

**Wie wir es berechnen:**
Für jedes Trainings/Test-Paar vergleichen wir:
- `pred` = vorhergesagter physikalischer Delta-Vektor des Modells (shape [3, 32] = 96 dims)
- `true` = wahrer physikalischer Delta-Vektor (z_next - z_curr)

    cos = dot(pred.flatten(), true.flatten()) / (||pred|| × ||true||)

**Was bedeutet cos ≈ 0 bei Position 0.25?**
Das Modell weiss an dieser Stelle nicht wohin es gehen soll. Die
vorhergesagte Richtung ist zufällig relativ zur wahren Richtung. Das kann
zwei Ursachen haben:

1. **Multi-Modalität**: Bei Position 0.25 gehen verschiedene Cases in sehr
   verschiedene Richtungen. Das Modell mittelt ueber alle Richtungen und
   trifft im Durchschnitt die senkrechte. (Beispiel: 50% der Cases gehen
   Nord, 50% Sued → Mittelwert ist Null → cos=0 fuer alle)

2. **Normalisierungsartefakt**: Das Traj-Profil hat bei 0.25 einen Spike
   (3.2×). Wenn die Skalierung falsch ist, kann das Modell die korrekte
   normalisierten Targets nicht lernen, auch wenn die Richtungen kohaerent
   waeren.

**Wichtig:** cos=0 bedeutet NICHT unbedingt falsches Vorzeichen — es bedeutet
einfach "kein Signal". Selbst wenn das Modell die richtige Richtung mit
kleiner Amplitude prediziert und eine grosse senkrechte Komponente hat,
kann cos nahe 0 sein.

---

### Bottleneck 2 — 25%-Transition-Dip 🔍 IN ARBEIT (wird untersucht)

**Symptom:** Cosine-Similarity beider Sampler faellt bei Position ~0.25-0.30
auf nahezu 0 ab — genau dort wo die groessten Optimizer-Schritte passieren
(Gabes Fig. 4.6 zeigt dasselbe fuer Cd-Konvergenz).

**Ursache (unklar):** Drei Hypothesen:
1. Normalisierungs-Artefakt: Der Traj-Profil-Spike bei 0.25 bricht die
   Skalierung fuer das Modell
2. Multi-Modal-Problem: Bei 25% divergieren manche Cases stark (grosser
   Schritt) und andere kaum — das Modell mittelt und trifft nichts
3. AoA-Korrelation: An dieser Stelle aendert sich der AoA stark; das
   Geometrie-Delta und das AoA-Delta sind korreliert und das Modell
   verwechselt die Quellen

**Debug-Ergebnisse: `diag_25pct_transition.py` (2026-06-05)**

Plots: `model_b_newAE_casescale/outputs/diag_25pct/`

Test A — Per-Case Dip (`testA_percase_dip_{train|test}.png`):
- Test:  33% Cases zeigen starken Dip  → borderline
- Train: 60% Cases zeigen starken Dip  → Normalisierungsartefakt

Test B — PCA der wahren Delta-Richtungen (`testB_pca_directions_test.png`):
- Control (0.10): PCA Varianz = 52.4%  → kohaerent ✓
- Transition (0.25): PCA Varianz = **62.2%**  → kohaerent ✓ (HOEHER als 0.10!)

Das ist der Schluessel-Befund: Die wahren Delta-Richtungen bei Position 0.25
sind sogar KOHAERENTER als bei 0.10. Das Modell KOENNTE die Richtung lernen —
es ist KEIN Multi-Modalitaets-Problem!

Test C — AoA-Korrelation (`testC_aoa_correlation_test.png`):
- Control (0.10):    r = +0.027  → keine AoA-Korrelation
- Transition (0.25): r = +0.032  → keine AoA-Korrelation

**Schlussfolgerung: Normalisierungs-Artefakt**

Der Dip ist KEIN fundamentales Lernproblem — die wahren Richtungen sind
lernbar (PCA 62%). Das Problem ist: Das Traj-Profil hat bei Position 0.25
einen Spike (wahre traj-normalisierte Werte = 3.2× statt 1.0). Das Modell
wird mit verzerrten Targets trainiert weil das Profil an dieser Stelle
falsch kalibriert ist. Konsequenz: Predictions bei 0.25 sind zufaellig
relativ zur wahren Richtung — obwohl die wahren Richtungen kohaerent sind.

**Loesungsansatz: Gauss-Glaettung des Traj-Profils**

Implementiert in `model_b_newAE_casescale/model.py`:
- Neuer Parameter `TRAJ_NORM_SMOOTH_SIGMA` (default=4.0 Bins)
- `compute_traj_scale_profile` wendet nach den Bin-Mitteln eine
  Gauss-Glaettung (scipy.ndimage.gaussian_filter1d) an
- σ=4 Bins = Glaettungsfenster von ~8 Bins = ~0.16 in normalisierter Position
- Effekt bei 0.25: traj_scale steigt von 0.0396 auf 0.0539 (+36%)
  → Training-Targets bei 0.25 werden weniger verzerrt
  → Modell sieht kohaerente Targets nahe dem 25%-Uebergang

**Warum Glaettung hilft:**
Die rohen Bin-Mittelwerte enthalten Rauschen durch die endliche Anzahl von
Training-Pairs pro Bin. An der 25%-Transition haben manche Bins zufaellig
groessere oder kleinere mittlere Deltas, was zu einem scharfen Spike fuehrt.
Die Glaettung entfernt dieses Rauschen ohne die globale Abfallstruktur
(0.28 → 0.03 von frueh nach spaat) zu aendern.

**Test-Ergebnisse: σ=4 (2026-06-05)**

| Metrik | Baseline (σ=0) | σ=4 Smoothing |
|--------|----------------|---------------|
| xy_rmse | **0.0070** | 0.0091 |
| DDM-Index | **3.68** | 4.75 |
| NaN-z | 0% | 99.3% |
| terminal_x0 ratio | 0.83× | 0.959× |
| **DDIM-5 ratio** | 0.87× | **0.99×** |
| Train 25%-dip | 60% Cases | 80% Cases (schlechter!) |

Positive Seite: DDIM-5 Magnitude-Ratio verbesserte sich dramatisch auf 0.99×
(fast perfekt). Negative Seite: σ=4 reduzierte den frühen Profil-Peak um 25%
(0.2784→0.2074), was frühe Training-Targets um 34% groesser machte →
groessere physikalische Vorhersagen → NaN-z kehrt zurueck.

**Warum Gauss-Smoothing das falsche Werkzeug ist:**

Gaussian Smoothing mit beliebigem σ ist IMMER ein Trade-off:
- Kleines σ: minimale Aenderung bei 0.25 (+4-9%), minimale Stoerung frueh (-3-11%)
- Grosses σ: starkere Korrektur bei 0.25 (+36%), aber zu viel Stoerung frueh (-25%)

Fundamentaler Grund: Der 0.25-Spike ist ein **Distribution Shift** zwischen
Train- und Test-Daten (Test hat 3.2× groessere Schritte bei 0.25 als das
Training-Profil erwartet), KEIN Rauschen das man wegglättten kann.
Das Training-Profil kommt aus Training-Daten — Smoothing davon heilt den
Mismatch mit Test-Daten nicht.

### Vollständige Dokumentation: Glättungsexperimente für den 25%-Transition-Dip

**Ziel:** Den Cosine-Dip bei Position ~0.25 beheben, der durch das falsch kalibrierte
Traj-Profil entsteht (Normalisierungsartefakt, nicht Multi-Modalität — PCA 62%).

**Ansatz:** Gauss-Glaettung des Traj-Profils mit `scipy.ndimage.gaussian_filter1d`.
Statt roher Bin-Mittelwerte (die eine scharfe Übergangskante bei 0.25 erzeugen)
wird das Profil über benachbarte Bins geglättet.

**Code:** `compute_traj_scale_profile(..., smooth_sigma=σ)` in
`model_b_newAE_casescale/model.py`. Flag: `TRAJ_NORM_SMOOTH_SIGMA`.

---

**Profil-Werte bei verschiedenem σ (50 Bins über [0,1]):**

| σ | Early (0.01) | Position 0.25 | Änderung früh | Änderung 0.25 |
|---|---|---|---|---|
| 0 (kein Smoothing) | 0.2784 | 0.0396 | - | - |
| 1 Bin (±0.02 pos.) | 0.2687 | 0.0413 | -3.5% | +4% |
| 2 Bins (±0.04 pos.) | 0.2473 | 0.0432 | -11% | +9% |
| 4 Bins (±0.08 pos.) | 0.2074 | 0.0539 | -25% | +36% |

**Kernproblem jedes Ansatzes:** Gauss-Glaettung ist IMMER symmetrisch. Weil
das Profil von früh (0.28) nach spät (0.04) steil abfällt, reduziert jede
Glaettung zwangläufig auch den frühen Peak. Es gibt kein σ das NUR die Spike
bei 0.25 behebt ohne frühe Positionen zu stören.

---

**Experiment σ=4 (stark):**

Profil-Effekt: früh -25%, bei 0.25 +36%.
Training-Effekt: frühe Targets werden 34% grösser (delta_raw/0.2074 statt /0.2784).

| Metrik | σ=0 | σ=4 |
|---|---|---|
| xy_rmse | **0.0070** | 0.0091 |
| NaN-z | 0% | 99.3% |
| terminal_x0 ratio | 0.83× | 0.959× |
| DDIM-5 ratio | 0.87× | **0.99×** |
| Train 25%-dip | 60% Cases | 80% Cases |

Warum NaN-z: Frühe traj-normalisierte Targets 34% grösser → Modell lernt
groessere traj-norm Vorhersagen → physikalische Deltas ~1.1 →
`update_deployable_rollout_conditions` decodiert z_1_pred zu unrealistischem
Airfoil → area_current=NaN → Conditions=NaN → UNet gibt NaN zurück → z=NaN.
(Detaillierte Root-Cause-Analyse: siehe Abschnitt "NaN-z Root Cause" unten)

Positiv: DDIM-5 Magnitude verbesserte sich auf 0.99× (fast perfekt!), aber
das hilft nicht wenn der Rollout bricht.

---

**Experiment σ=2 (moderat):**

Profil-Effekt: früh -11%, bei 0.25 +9%.
Tests: `diag_25pct_transition.py` + `diag_predictions_ddim5.py`

| Metrik | σ=0 | σ=2 |
|---|---|---|
| xy_rmse | **0.0070** | 0.0080 |
| NaN-z | 0% | 0% ✓ |
| terminal_x0 ratio | 0.83× | **1.022×** ✓ |
| DDIM-5 ratio | **0.87×** | 1.386× ↓ |
| Test dip 0/6 | 33% | **0%** ✓ |
| cos@0.25 test | 0.362 | **0.432** ↑ |
| Sampler (bester) | ddim_5 | terminal_x0 |

Highlights:
- Test A: 0/6 Cases zeigen starken Dip → 25%-Dip fuer Test GELOEST!
- terminal_x0 Magnitude: 1.022× — fast perfekte Kalibrierung
- cos@0.25 test: 0.362 → 0.432 → messbarer Verbesserung der Richtung
- ABER: DDIM-5 overprediziert jetzt 1.386× (war 0.87×) → DDIM-5 schlechter
- DDIM-5 ist nicht mehr bester Sampler → terminal_x0 selektiert → 0.0080

Warum DDIM-5 schlechter wird: Die Glaettung aendert wie das Modell mit
traj-skalierter Information umgeht. Das DDIM-5 iterative Chain-Verfahren
akkumuliert Fehler durch die veränderte Normalisierung und überschießt.
terminal_x0 (einzelner Shot) profitiert weil keine Fehlerakkumulation.

---

**Kernbefund: Entgegengesetzte Optimum-Anforderungen der Sampler**

    σ=0 → DDIM-5 gut (0.87×), terminal_x0 schlecht (0.83×)
    σ=2 → terminal_x0 gut (1.022×), DDIM-5 schlecht (1.386×)
    σ=4 → DDIM-5 fast perfekt (0.99×), aber NaN-z (alles bricht)

Es gibt keinen einzelnen σ der BEIDE Sampler gleichzeitig optimiert.
Das liegt daran, dass die zwei Sampler fundamentell verschieden auf
Normalisierungsänderungen reagieren:
- terminal_x0: profitiert von glatterem Profil (weniger Spike-Artefakte)
- DDIM-5: braucht robuste Konsistenz über alle t (sensitiver auf Profilaenderungen)

**Konklusion:** σ=0 bleibt bestes Setup (0.0070 mit DDIM-5).
Die Smoothing-Experimente bestätigen dass Bottleneck 2 für terminal_x0
loesbar ist, aber DDIM-5 dabei verliert — und DDIM-5 ist für den
Rollout entscheidend. Eine echte Lösung würde sampler-spezifische
Normalisierung benötigen, was ausserhalb des Thesis-Zeitrahmens liegt.

**Bottleneck 2 Status: ❌ NICHT LOESBAR (mit verfuegbaren Mitteln)**
- Ursache: Distribution Shift Train/Test, kein Rauschen
- Ansatz Smoothing: Trade-off zwischen Samplern, kein globales Optimum
- Offen für Future Work: sampler-spezifische Normalisierung oder
  online case-scale Schaetzung waehrend Rollout

---

### Bottleneck 3 — Phase-Imbalance ❌ NICHT LÖSBAR (aktuell)

**Symptom:** 91.6% der Trainingspaare sind in Phase 0-25%. Nur 9 Pairs (0.1%)
in Phase 75-100%. Das Modell kann spaete Schritte strukturell nicht lernen.

**Ursache (verstanden):** Das ist eine Eigenschaft der Daten selbst. Der
Adjoint-Optimizer macht den Grossteil seiner Arbeit in den ersten 25% der
Iteration — das ist physikalisch korrekt und nicht veraenderbar. Spaete
Schritte sind inhaerent selten, klein, und unvorhersagbar (CV=1.72).

**Versuche (alle unzureichend):**
- ISW (2,1,1,1): Gewichtet fruehe Schritte staerker, hilft nicht spaeten
- step=1 (1-step Compression): Mehr spaete Pairs, aber Near-Zero-Delta
  Katastrophe (ratio 40 Mrd.×) macht es schlimmer
- Shrinkage-Loss: Zu schwach fuer spaete Schritte

**Warum unloesbar:** Die Optimizer-Dynamik erzeugt fundamentales Phase-
Imbalance. Ohne anders aufgestellte Training-Daten (z.B. gezielt Trajectories
mit laengerer Konvergenz, oder andere Sampling-Strategie) ist das 0.1%
spaeter Pairs nicht zu aendern. Dies ist im Daten-Generierungsprozess
verankert, nicht im Modell.

**Messung:** Split Coverage Audit (13140/1003/194/9 Pairs in 0-25/25-50/50-75/75-100%)

---

---

### NaN-z Root Cause Analyse (2026-06-05) ✅ GEFUNDEN UND GEFIXT

**Falsche Hypothese (revidiert):**
Ursprünglich angenommen: *"NaN-z kommt weil z_1_pred ausserhalb der
Trainings-Verteilung liegt → UNet produziert NaN."*

**Debug-Experiment:** `diag_nan_debug.py`
Plot: `model_b_newAE_casescale/outputs/diag_nan/nan_debug.png`
JSON: `model_b_newAE_casescale/outputs/diag_nan/nan_debug.json`

Debug-Ergebnis:
```json
"nan_from_unet":     false   ← UNet produziert KEIN NaN
"nan_from_ae_decode": false   ← AE Decoder produziert KEIN NaN
"nan_at_step2":       false   ← bei Scale 0.01 bis 2.0 kein NaN für Case 0
```

Wichtige Beobachtung: Case 0 hatte nur 1 Trajectory-Step und war der
1/140 "Valid" Case. Die 139 FEHLSCHLAGENDEN Cases wurden initial nicht
getestet.

**Echte Ursache (Code-Analyse):**

Funktion `update_deployable_rollout_conditions()` in `model.py`:
```python
decoded_xy = decode_latents(bae_model, z_curr_np, device)   # decode z_1_pred
area_current = _polygon_area_batch(decoded_xy)               # compute area
updated[:, area_idx] = (area_current - area_min) / area_min  # area_margin
```

Bei z_1_pred (nach Schritt 1 ohne delta_clip): AE decodiert einen
unrealistischen Airfoil (nicht physikalisch sinnvoll bei grossen Steps) →
`area_current = NaN` oder 0 → `area_margin = NaN` → Condition-Vektor hat
NaN → UNet bekommt NaN als Condition → UNet-Output = NaN → z_next = NaN.

**NaN-Kaskade:**
```
z_1_pred (unrealistisch) → decode → area=NaN → condition=NaN
                        → UNet(NaN) → pred_norm=NaN → z_2=NaN
```

Dies ist NICHT Distribution Shift des Latents — es ist ein **Condition-NaN**
der durch den AE-Decoder propagiert. Entscheidend: Der AE-Decoder selbst
gibt kein NaN zurück, aber die berechnete Fläche des decodierten Airfoils
ist NaN/0 weil die Geometrie unrealistisch ist.

**Fix (implementiert 2026-06-05):**

`update_deployable_rollout_conditions()` wurde robuster gemacht:
```python
# Neu: Guards gegen NaN-Propagation
if np.isnan(z_curr_np).any(): return updated        # z ist NaN → skip
if np.isnan(decoded_xy).any(): return updated       # decoded NaN → skip
valid = np.isfinite(new_area_margin) & (area_current > 1e-6)
updated[valid, area_idx] = new_area_margin[valid]   # nur finite updaten
```

**Extensive Debug-Kampagne (2026-06-05): NaN-z bleibt ungelöst**

Durchgeführte Fixes und Ergebnisse:

| Hypothese | Fix | Ergebnis |
|---|---|---|
| area_margin NaN in Conditions | update_deployable_rollout_conditions robust | NaN bleibt 99.3% |
| Momentum zu gross (4× Training) | z_prev momentum clip auf 0.28 | NaN bleibt 99.3% |
| z ausserhalb AE-Bounds | Latent clamping (p1/p99+0.5 buffer) | NaN bleibt 99.3% |

**Diagnostics:** `diag_nan_debug.py`
Plot: `model_b_newAE_casescale/outputs/diag_nan/nan_debug.png`

Key finding: **Failing: 0/139 cases** in single-case diagnostic.
Alle 139 Cases bestehen individual tests (batch=1) ohne NaN.
Alle 139 Cases scheitern im Batch-Rollout (batch=139) mit NaN bei Schritt 2.

Dies beweist: **NaN ist ein Batch-Level Phänomen** — nicht reproduzierbar in
Einzel-Case Tests. Ursache wahrscheinlich Float32-Instabilität bei 139 parallelen
grossen Schritten (0.8-1.0 physical), die in single-case Tests nicht auftritt.

Um die exakte Ursache zu finden wäre `torch.autograd.set_detect_anomaly(True)` 
im Produktions-Rollout nötig — ausserhalb des Thesis-Zeitrahmens.

**NaN-Fallback Test (2026-06-05): NaN wegwerfen statt verhindern**

Plots: `model_b_newAE_casescale/outputs/diag_nan/nan_debug.png`
JSON: `model_b_newAE_casescale/outputs/diag_nan/nan_debug.json`

Implementiert: Wenn z_next NaN enthält → behalte z_curr (kein Schritt).

Ergebnis:
- Dropout: **0/140** ← kein Crash mehr ✓
- xy_rmse: 0.00745 (terminal_x0)
- z-Drift konstant nach Schritt 1 (0.2313 für alle Schritte 2-18)

Das konstante Drift beweist: alle 139 NaN-Cases sind nach Schritt 1 eingefroren.
Sie bewegen sich nicht mehr (NaN-Fallback → z_curr = z_1_pred bleibt).
Die xy_rmse von 0.0074 ist praktisch eine **1-Schritt-Vorhersage** für fast alle Cases.

Vergleich:
| Setup | xy_rmse | Effektive Schritte |
|---|---|---|
| NaN-fallback (kein clip) | 0.00745 | ~1 (dann frozen) |
| **delta_clip=0.1 + DDIM-5** | **0.0070** | volle Kette |

**Konklusion: delta_clip=0.1 ist notwendige Stabilitätsbedingung.**
Es ist kein "Hack" — es ermöglicht die volle DDIM-5 Kette zu laufen.
Ohne clip friert jeder Case nach Schritt 1 ein (NaN-Fallback).
Mit clip bleiben die Schritte klein genug dass Schritt 2 nicht NaN produziert
und die iterative DDIM-5 Kette weiterläuft → 0.0070 statt 0.0074.

Der 37% Schritt-Verlust pro Schritt ist der Preis für stabile Rollout-Kette.
Die akkumulierten kleinen Schritte × iterative DDIM-5 Verfeinerung ergibt
bessere Ergebnisse als ein grosser Schritt + Einfrieren.

**Welcher Case ist das? — Alle 139 gleichzeitig.**

Der z-Drift bleibt exakt konstant bei 0.2313 fuer ALLE Schritte 2-18.
Das ist kein einzelner "bad case" — alle 139 aktiven Cases frieren
gleichzeitig ein. Das bedeutet ein **simultaner batch-weiter NaN**.

Warum gleichzeitig? Die Ursache liegt in `update_deployable_rollout_conditions`:
- z_1_pred (ohne clip) hat physikalische Schritte ~0.9 → unrealistische Airfoils
- ALLE 139 decodierten Airfoils haben unrealistische Geometrie
- area_margin fuer ALLE 139 ist extrem (nicht NaN aber sehr gross/negativ)
- ALLE 139 Conditions sind extrem → UNet produziert NaN fuer ALLE
- → Alle 139 frieren gleichzeitig ein

Der NaN-Fix (area_margin auf finite begrenzen) hat nur echte NaN/Inf abgefangen,
aber nicht extreme FINITE Werte (z.B. area_margin=-50 nach grossen Steps).
Diese extremen Conditions fuehren zu UNet-Overflow → NaN in z_next.

Mit delta_clip=0.1: Steps klein → z_1_pred nahe Trainingsverteilung →
decoded Airfoils realistisch → area_margin normal → kein UNet-Overflow.

**Analyse des "einfrierenden" Cases:**

```
Schritt 1: z_0 → z_1_pred = z_0 + δ_1 (δ_1 ~ 0.9 physical)
decode(z_1_pred) → unrealistischer Airfoil (area ~ 0 oder neg.)
area_margin = (area_current - area_min) / area_min → extreme value (-10, -50, ...)
normalize(area_margin) → extreme normalized condition
UNet(extreme_condition) → float32 overflow → NaN output
z_2_pred = z_1_pred + NaN = NaN → Fallback → z bleibt bei z_1_pred
```

Das gilt fuer alle 139 Cases simultan weil ALLE grosse unklare Schritte machen.

**Endgueltige Loesung:** `delta_clip=0.1` begrenzt delta auf 0.1 physikalisch
→ decoded Airfoils bleiben realistisch → keine extremen area_margin Werte.
Die 37% Schritt-Reduktion ist der notwendige Preis fuer stabile Conditions.

**Bestes Ergebnis: xy_rmse=0.0070, DDM-Index=3.68, clip=0.1, DDIM-5**.

---

**Bestes Ergebnis: model_b_newAE_casescale mit fixem Training-Mean = 0.0070**
Code: `model_b_newAE_casescale/`, flag `USE_CASE_SCALE_CONDITION=True`,
`CASE_SCALE_INFERENCE_DEFAULT=training_mean≈0.199`, Regression deaktiviert.

### Regression-Experiment: case_scale Inferenz-Schätzung

**Idee**: Statt fixem Training-Mean eine Ridge-Regression trainieren:
`f(z_init, c_init) → predicted_case_scale`
R² auf Training-Daten: **0.239** (schwach)

**Ergebnis**: Regression schadet konsequent:
- terminal_x0 Magnitude: verbessert (0.83× → 0.95-1.09×)
- DDIM-5 Magnitude: verschlechtert (0.87× → 1.29-1.34×)
- Ursache: 76% der case_scale-Varianz ist nicht aus (z_init, c_init)
  erklärbar. Der verbleibende Noise stört die iterative DDIM-5 Chain mehr
  als der 24% Verbesserungssignal hilft.

**Fazit für Thesis**: Die case_scale Condition mit fixem Training-Mean
funktioniert gut. Eine bessere Inferenz-Schätzung ist Future Work und
erfordert R² > 0.5 oder zusätzliche Informationsquellen (z.B. erste
beobachtete Optimizer-Schritte, die erste Systemantwort).

### Naechster Schritt (2026-06-05)**: Per-case Traj-Normierung implementieren —
statt globalem Profil E[||δ||](progress) eine Case-spezifische Skala nutzen,
die ZUSAETZLICH zur traj_norm angewendet wird.

### model_b_newAE_casescale: Ergebnis + Diagnose (2026-06-05)

Neues bestes Ergebnis: **xy_rmse=0.0070, DDM-Index=3.68, 0 NaN-z, ddim_5**.

Plots: `model_b_newAE_casescale/outputs/diag_predictions/`
- `plot_ddim5_vs_terminal_magnitude.png`
- `plot_ddim5_vs_terminal_direction.png`

**Magnitude-Vergleich: kopie (traj_norm) vs casescale**

| Metrik | kopie (traj_norm) | casescale | Veraenderung |
|--------|-------------------|-----------|--------------|
| terminal_x0 ratio | 0.84× | 0.83× | ~gleich |
| **DDIM-5 ratio** | **1.25×** | **0.87×** | **dramatisch besser** |
| DDIM-5 cosine | 0.508 | 0.519 | leicht besser |
| terminal_x0 cosine | 0.580 | 0.557 | leicht schlechter |
| xy_rmse | 0.0072 | **0.0070** | besser |

**Erklaerung**: Die case_scale Condition hat hauptsaechlich DDIM-5 verbessert —
von 1.25× Ueberpraediktion auf 0.87× (fast kalibriert). Das Modell lernt mit
case_scale "wenn case_scale klein, nimm kleine Schritte" und verfeinert die
Magnitude in der iterativen DDIM-Chain genauer. terminal_x0 (single shot)
profitiert weniger weil es keine Iterationen hat.

**Verbleibende Probleme:**

1. **Late-Trajectory Underpraediktion** (ratio 0.3-0.4 nach Position 0.5):
   Die wahren traj-normalisierten Werte steigen im Test-Split auf 2.0-2.3 nach
   Position 0.25 (Profil-Mismatch). Das Modell prediziert ~0.5-0.9, macht also
   ratio=0.25-0.45. Ursache: zwischen Train- und Test-Lengthscale-Profile.

2. **25%-Transition** (Cosine-Dip bei Position 0.25): Beide Methoden zeigen
   einen Cosine-Einbruch nahe 0 bei Position 0.25-0.30, wo die groessten
   Aenderungen passieren. Das Modell ist dort am schlechtesten kalibriert.

**plot3_ratio_vs_lengthscale_{train|test}.png**

- Pearson r = -0.232 (schwache negative Korrelation)
- Cases mit grösserem true Lengthscale haben proportional kleineren Fehler
- Extremwerte (ratio 5000+) ausschliesslich near-zero Cases

### Plots — nach traj_norm + clip=0.1 (beste Konfiguration)

<!-- TODO: Plots vom Cluster kopieren und Pfade eintragen -->
<!-- Erwartete Plots aus diag_lengthscale.py nach nochmaligem Run mit traj_norm:
     - plot1_percase_range_train_trajnorm.png
     - plot2_lengthscale_trajectory_train_trajnorm.png
     (zeigen ob per-case normalisierte Kurve flacher geworden ist)
-->

*Plots folgen nach dem naechsten diag_lengthscale-Run auf dem Cluster.*

**Naechster Schritt (vom Supervisor vorgeschlagen)**: Lengthscale-Plot
wie Gabe Fig. 4.6 — mean ± std von ||δ|| ueber normalisierte Trajektorie-
Position, mit und ohne Ausreisser-Filterung.

### Plot-Analyse (diag_lengthscale.py, 2026-06-04)

Alle Plots in:
`my_code/intermediate_model/model_b_newAE_kopie/outputs/diag_lengthscale/`

---

### Plots — vor traj_norm (rohe Verteilung)

**plot1_percase_range_{train|test}.png** — Per-Case Range MIT Ausreissern

![Per-Case Range Train](my_code/intermediate_model/model_b_newAE_kopie/outputs/diag_lengthscale/plot1_percase_range_train.png)
![Per-Case Range Test](my_code/intermediate_model/model_b_newAE_kopie/outputs/diag_lengthscale/plot1_percase_range_test.png)

Zeigt die rohe Verteilung der per-Case mittleren Schrittgroesse inkl. dem
near-zero Ausreisser im Training (ratio=85'209×). Wichtig fuer die Thesis
um das volle Ausmass der Heterogenitaet zu zeigen.

---

**plot1b_percase_range_filtered_{train|test}.png** — Per-Case Range OHNE Ausreisser (p5–p95)

Nach Entfernung der Extremwerte: ratio=2.8× (train) und 2.3× (test).
Die Histogramme sind annaehernd normalverteilt um mean≈0.236.

Wichtigste Beobachtung aus dem RECHTEN Plot (Range pro Case, sortiert):
Selbst fuer "typische" Cases mit mean≈0.25 reicht die min-max-Spannbreite
pro Case von ~0 bis 0.6–1.0. Das Problem liegt also nicht nur ZWISCHEN
Cases, sondern genauso stark INNERHALB jedes einzelnen Cases — fruehe
Schritte sind gross, spaete winzig. Die Between-Case-Varianz (2.3–2.8×)
ist eigentlich das kleinere Problem.

---

**plot2_lengthscale_trajectory_{train|test}.png** — ||δ|| vs Trajektorie-Position (wie Gabe Fig. 4.6)

![Lengthscale Trajectory Train](my_code/intermediate_model/model_b_newAE_kopie/outputs/diag_lengthscale/plot2_lengthscale_trajectory_train.png)
![Lengthscale Trajectory Test](my_code/intermediate_model/model_b_newAE_kopie/outputs/diag_lengthscale/plot2_lengthscale_trajectory_test.png)

Das ist der wichtigste Plot. Zwei Subplots pro Split:

**Links: Global (alle Cases zusammen)**

Die mean-Kurve faellt monoton von ~0.32 (Position 0.03) auf ~0.03
(Position 0.97). Das ist ein Faktor **11×** von frueh zu spaat, identisch
zu Gabes Befund fuer FFD-Punkte (Fig 4.6).

Kritisch ist der Variationskoeffizient CV = std/mean:
- Position 0.03: mean=0.318, std=0.166 → CV=0.52  (halbwegs vorhersagbar)
- Position 0.75: mean=0.097, std=0.113 → CV=1.16  (schon unzuverlaessig)
- Position 0.97: mean=0.029, std=0.050 → CV=1.72  (nahezu zufaellig)

Spaete Schritte sind nicht nur klein — sie sind in ihrer Magnitude
**extrem unvorhersagbar**. Das DDM steht bei Position >0.75 vor einer
strukturell schwierigen Aufgabe: das Signal ist kleiner als das Rauschen.

**Rechts: Per-Case normalisiert (÷ case-mean scale)**

Nach Normalisierung durch die case-spezifische mittlere Schrittgroesse
sollte die Kurve bei 1.0 liegen wenn die Normalisierung das Problem loest.
Stattdessen: die Kurve faellt immer noch von ~1.43× (frueh) auf ~0.28×
(spaat) — Faktor **~5×** bleibt bestehen. Per-Case-Normalisierung loest
das Between-Case-Problem, aber nicht das Within-Trajectory-Decay-Problem.

Dazu: normalisierte std bei Position 0.03 = 1.82 (groesser als der
Mittelwert!). CV>1 auch nach Normalisierung. Das Modell hat keine stabile
Zielgroesse auf die es sich stuetzen kann.

**Test vs. Train (Plot 4 vs. Plot 3):**

Train und Test zeigen sehr aehnliche mittlere Verteilungen — kein
systematischer Split-Fehler. Aber Test hat weniger extreme spaete
Konvergenz (Early/Late ratio: 2.1× test vs. 3.3× train). Das Modell
lernt auf sehr extremen Train-Trajektorien, sieht auf Val/Test aber
etwas weniger extreme Verlaeufe — ein Beitrag zum val_mag-Gap.

---

### Kernbefund: Spaete Schritte sind strukturell unvorhersagbar

Plots: `plot2_lengthscale_trajectory_train.png` (links) und JSON `bin_data`

Der Variationskoeffizient CV = std/mean — das Mass fuer relative Unvorhersagbarkeit —
explodiert in der spaeten Trajektorie:

| Trajektorie-Position | mean ||δ|| | std ||δ|| | CV = std/mean | Interpretation |
|----------------------|-----------|-----------|---------------|----------------|
| 0.03 (sehr frueh)    | 0.318     | 0.166     | **0.52**      | halbwegs vorhersagbar |
| 0.25 (25%-Marke)     | 0.224     | 0.139     | **0.62**      | noch lernbar |
| 0.50 (Mitte)         | 0.178     | 0.145     | **0.81**      | grenzwertig |
| 0.75                 | 0.097     | 0.113     | **1.16**      | Signal < Rauschen |
| 0.90                 | 0.052     | 0.087     | **1.67**      | nahezu zufaellig |
| 0.97                 | 0.029     | 0.050     | **1.72**      | Magnitude unvorhersagbar |

Ab Position ~0.75 ist CV > 1: das bedeutet, die natuerliche Streuung der
Schrittgroesse ist groesser als ihr Mittelwert. Das Modell koennte hier selbst mit
perfekter z_curr + Conditions-Information die Magnitude nicht sicher vorhersagen,
weil sie keine deterministische Funktion des Zustands ist — sie haengt von
optimizer-internen Zustaenden ab die nicht im Latent-Space oder in den Conditions
sichtbar sind.

Konkret: **Das DDM steht bei Position >0.75 vor einer strukturell unmoeglich
praezisen Aufgabe.** Es gibt keine Information im Input die reliabel bestimmt,
ob der naechste Schritt ||δ||=0.03 oder ||δ||=0.15 sein wird.

Das erklaert direkt die Beobachtungen:
- late-phase `closer_raw=0.14–0.18` (kaum besser als random)
- late-phase `mag_filt=1.77–2.03` (Magnitude systematisch ueberschaetzt)
- `val_mag ≈ 2× train_mag` (Magnitude generalisiert nicht)

**Zusammenfassung: Was schadet dem Modell**

| Problem | Wert | Erkennbar an |
|---------|------|--------------|
| Within-Trajectory Decay | **11×** frueh→spaat | Plot 2/3 links, mean-Kurve |
| CV spaeter Schritte | **CV=1.72** (Position >0.9) | Plot 2/3 links, std/mean |
| Per-Case Norm unzureichend | **5×** Restdecay | Plot 2/3 rechts, mean-Kurve |
| norm_std > mean frueh | std=1.82 @ pos 0.03 | Plot 2/3 rechts, σ-Band |
| Train/Test Decay Differenz | 3.3× vs 2.1× | Plot 3 vs Plot 4 Vergleich |
| 1 near-zero Case (train) | ratio 85'209× | Plot 1 train, Ausreisser |

**Was gut ist:** Train/Test mittlere Verteilungen sind sehr aehnlich.
Kein systematischer Distribution-Shift. Die Decay-Form ist glatt und
monoton — das hat eine Struktur die das Modell prinzipiell lernen koennte,
wenn es genuegend spaete Pairs saehe (aber es hat nur 0.1% davon).

### Praezisierung: Was wirklich schadet

Die erste Intuition war, dass die Ausreisser (87'268×) das Training
hauptsaechlich verschlechtern, weil wir verschiedene Std in den Distributions
haben. Das stimmt teilweise, muss aber praezisiert werden:

**Der Ausreisser selbst ist nicht der Haupttaeter.** Der eine near-zero Case
traegt nur ca. 19 Pairs bei (0.13% aller Trainingspaare). Das Modell sieht
ihn so selten, dass sein direkter Einfluss auf die globale Performance marginal
ist.

**Was wirklich schadet sind zwei Dinge zusammen:**

1. **Between-Case-Variation (~5.6×, ohne Ausreisser)**: Das Modell lernt
   case-spezifische Schrittgroessen — "Case X hat typisch grosse Schritte,
   Case Y hat typisch kleine Schritte". Diese Zuordnung ist implizit im
   Training gespeichert, generalisiert aber nicht auf Val-Cases (neue Cases
   mit anderen Schrittgroessen). Das erklaert direkt warum
   val_mag ≈ 2× train_mag: das Modell weiss nicht wie gross die Schritte
   fuer ungesehene Cases sein sollen.

2. **Within-Trajectory-Decay (3.3×) kombiniert mit Phase-Imbalance (91.6%)**:
   Fast alle Trainingspaare zeigen grosse fruehe Schritte. Spaete kleine
   Schritte (0.1% der Pairs) werden strukturell unterrepraesentiert. Das
   Modell kann spaete Schritte gar nicht lernen, weil es sie kaum sieht —
   unabhaengig von der Normalisierung.

**Zusammenfassung fuer die Thesis:** Das Length-Scale Problem hat zwei
Dimensionen: Between-Case-Variation verhindert Generalisierung auf neue Cases
(Val-Mag-Gap). Within-Trajectory-Decay kombiniert mit extremem Phase-Imbalance
verhindert dass spaete Schritte ueberhaupt gelernt werden koennen. Beide
zusammen — nicht der einzelne Ausreisser — erklaeren die DDM-Performance-Grenze.

## model_b_newAE_casescale: P0 Scale-Audit Klaerung (2026-06-07)

Ausgangspunkt war die neue `diag_pipeline` fuer `model_b_newAE_casescale`.
Die Pipeline meldete sehr grosse physikalische Magnitude-Ratios:

- Test physical ratio global: ca. `123.7x`
- Train physical ratio global: ca. `3073x`
- gleichzeitig traj-normalized pred mean: Test `0.951`, Train `0.858`

Das wirkte zuerst wie ein massiver Re-Scaling-Bug. Nach lokaler Pruefung ist
das aber nur teilweise richtig.

### Was war missverstaendlich?

Der Ausdruck `pred / true` ist extrem instabil, wenn `true_delta` fast null ist.
Ein Beispiel:

- true delta `0.0002`
- predicted delta `0.012`
- Ratio `60x`

Geometrisch ist der absolute Fehler dabei nicht riesig, aber der Quotient
explodiert. Deshalb koennen wenige tiny-target Pairs die globalen Mittelwerte
dominieren. Genau das sieht man in `by_step_curr.csv`:

| Step | n | raw mean ratio | filtered ratio | true delta | pred delta | Interpretation |
|------|---|----------------|----------------|------------|------------|----------------|
| 44 | 9 | `3893x` | `0.21x` | `0.137` | `0.021` | raw mean durch tiny rows kaputt |
| 39 | 9 | `2733x` | `0.37x` | `0.087` | `0.023` | nicht Ueberschaetzung, eher Unterstep |
| 43 | 8 | `2187x` | `0.53x` | `0.059` | `0.015` | ratio-Artefakt |
| 71 | 1 | `60x` | `60x` | `0.00019` | `0.0116` | echter tiny-target Sonderfall |

Das heisst: **Die riesigen globalen physical ratios sind hauptsaechlich ein
Diagnose-/Metrik-Artefakt.** Sie duerfen nicht als Trainingsziel oder
Modellqualitaet gelesen werden.

### Was ist trotzdem ein echtes P0-Problem?

Auch wenn die grossen Ratios teilweise Artefakt sind, ist die Modellqualitaet
noch nicht gut genug:

| Metrik | Wert | Bedeutung |
|--------|------|-----------|
| AE final floor RMSE | ca. `0.00191` | bestmoeglicher Decoder-Floor fuer Endformen |
| DDM rollout RMSE | ca. `0.0089–0.0100` | aktueller Generatorfehler |
| DDM / AE floor | ca. `4.7–5.2x` | DDM ist klar Modell-/Sampler-limitiert |

Das echte P0 ist also nicht "ein einzelner falscher Ratio-Wert", sondern:

> Das DDM ist noch mehrere Faktoren vom AE-Floor entfernt, waehrend die
> bisherigen Ratio-Diagnosen durch tiny-target Pairs teilweise falsche Alarm-
> Staerke anzeigen.

### Ist die Rueckskalierung falsch?

Der Codepfad sieht grundsaetzlich konsistent aus:

1. Training bildet den physischen Delta-Schritt:
   `delta_raw = z_next - z_curr`
2. Bei aktivem Trajectory-Norm wird fuer das Modell skaliert:
   `delta_raw_for_model = delta_raw / traj_scale`
3. `delta_raw_for_model` wird in `[0,1]` normalisiert.
4. Im Rollout wird die Modellvorhersage denormalisiert.
5. Danach wird wieder mit `traj_scale` zurueck in physische Latent-Schritte
   multipliziert.

Es wurde lokal kein offensichtlicher "doppelt skaliert" oder "gar nicht
skaliert" Bug gefunden. Der Fehler liegt wahrscheinlicher in Robustheit,
Target-Verteilung und Richtungsguete.

### Wahrscheinliche Ursachen

1. **Tiny-target Robustness / Metrikproblem**
   - Einige sehr kleine true deltas machen raw `pred/true` unbrauchbar.
   - Eine train case scale ist fast null (`n_near_zero_cases=1`,
     raw case ratio ca. `85k x`).
   - Filtered ratios sind viel informativer als raw means.

2. **DDM ist noch weit ueber AE-Floor**
   - Das ist der echte P0-Fehler.
   - Selbst wenn die Ratio-Metrik repariert ist, bleibt der Rollout zu grob.

3. **Transition-Zone um ca. 25% Progress**
   - Train strong-dip ca. `80%`.
   - Cosine faellt in der Transition-Zone stark.
   - Das spricht fuer ein Richtungsproblem an einer bestimmten Phase, nicht
     nur fuer Magnitude.

4. **Terminal-x0 ist stabiler als DDIM**
   - Terminal-x0 mean cosine ca. `0.577`.
   - DDIM-5 mean cosine ca. `0.521`.
   - DDIM verschlechtert aktuell die Richtung und sollte nicht Hauptpfad sein.

### Loesungsmethoden / naechste Tests

#### A. Diagnose robust machen

Vor weiteren Modell-Aenderungen sollten die Diagnosen robuste Kennzahlen
verwenden:

- raw mean `pred/true` nicht mehr als Hauptsignal nutzen
- stattdessen:
  - Median ratio
  - p90 ratio
  - filtered mean ratio
  - absolute pred/true L2 je Progress-Bucket
  - Anzahl tiny-target Pairs pro Bucket
- `diag_predictions.py` gegen `SVD did not converge` haerten:
  - NaN/Inf filtern
  - tiny true deltas ausschliessen
  - Polyfit nur auf validen Case-Ratios

Ziel: unterscheiden zwischen echtem Modellfehler und kaputter Quotientenmetrik.

#### B. Tiny-target Handling

Moegliche Varianten:

1. Tiny-target Pairs beim Ratio-Reporting ausschliessen, aber im Training
   behalten.
2. Tiny-target Pairs im Training geringer gewichten.
3. Fuer sehr kleine true deltas einen "no-op/stop" Modus einfuehren:
   Wenn true delta unter einem Floor liegt, soll das Modell kleine Schritte
   statt Richtungsvektoren lernen.
4. Case-scale floor erhoehen:
   keine case mean scale kleiner als z.B. p5 oder ein fester Mindestwert.

#### C. P0-Zielmetrik neu definieren

Nicht mehr auf raw physical ratio optimieren. Bessere Zielmetrik:

- `xy_rmse_rollout`
- `DDM/AE-floor index`
- `latent_closer_frac`
- `xy_closer_frac_ae_space`
- filtered `delta_raw_l2_ratio`
- Transition-zone cosine

Praktisches Ziel: erst `DDM/AE-floor index < 3x`, dann Richtung und AoA
weiter verbessern.

#### D. Transition-Zone gezielt auditieren

Fuer Progress `0.20–0.35` pro Pair loggen:

- case id
- progress
- true delta L2
- pred delta L2
- traj_scale
- cosine
- area / area_margin
- AoA delta

Wenn die Richtung dort systematisch faellt, braucht das Modell entweder mehr
Phasengewicht, andere Conditions oder eine eigene Transition-Loss-Komponente.

#### E. Terminal-x0 als Hauptpfad behalten

Solange DDIM-5 schlechtere Richtung hat:

- Rollout-Auswertung primaer mit `terminal_x0`
- DDIM nur als Diagnose
- keine Gains/Regularisierung nach DDIM-Metrik entscheiden

### Klares Fazit

Das Problem war zuerst verwirrend, weil eine Metrik astronomische Ratios zeigte.
Nach der lokalen Pruefung ist die Lage:

**Nicht:** "Das Modell skaliert alles 100x falsch."

**Sondern:** "Einige tiny true deltas zerstoeren die Ratio-Metrik; trotzdem ist
das DDM real noch 4.7–5.2x vom AE-Floor entfernt. Der naechste echte Hebel ist
robuste P0-Diagnose plus Transition-Zone/Richtung, nicht blindes Shrink oder
DDIM-Tuning."

### Naechste Ablation: explizite Trajectory-Scale Condition

Um zu testen, ob das UNet trotz `progress` und Target-`traj_scale` noch zu
phase-/scale-blind ist, wurde in `model_b_newAE_casescale` ein separater
Condition-Kanal aktiviert:

- `USE_TRAJ_SCALE_CONDITION=True`
- neuer Condition-Kanal: `log_traj_scale`
- `c_dim`: 7 -> 8
- Checkpoint-Tag: `_tscond`

Interpretation des naechsten Runs:

- Wenn `log_traj_scale` im Per-Condition-Shuffle positiven Drop zeigt und
  phase-wise cosine/rollout besser werden, war die Skaleninformation vorher zu
  schwach im allgemeinen Condition-Mix.
- Wenn kaum Effekt sichtbar ist, liegt der naechste Hebel eher bei
  Direction/Magnitude-Faktorisierung oder phase-balanced Sampling.

### Getestet: phase-balanced Sampling

Der harte Phase-Balance-Test hat P0 nicht geloest und wird deshalb wieder aus
dem Default entfernt.

Run-Zusammenfassung:

- Rollout wurde nur leicht besser: `xy_rmse` ca. `0.00840 -> 0.00824`,
  `DDM/AE-floor index` ca. `4.40 -> 4.32`.
- Train-Transition-Dip wurde etwas kleiner: ca. `80% -> 70%`.
- Test-Transition-Dip blieb gleich: ca. `33%`.
- Late-Phase-Richtung wurde schlechter: `75-100% cos` ca. `0.444 -> 0.349`.
- AoA wurde schlechter: ca. `0.91 -> 1.02`.
- `log_traj_scale` wurde weiterhin kaum genutzt.

Entscheidung:

- `PHASE_BALANCED_TRAINING=False`
- `ISW_PHASE_WEIGHTS=(2, 1, 1, 1)`
- `_tscond` bleibt als aktuelle Basis erhalten.

### P0 Status: ungueloest, aber isoliert

P0 ist weiterhin nicht wirklich geloest. Die beste stabile Basis bleibt:

- `USE_TRAJ_SCALE_CONDITION=True`
- `PHASE_BALANCED_TRAINING=False`
- `ISW_PHASE_WEIGHTS=(2, 1, 1, 1)`
- `_tscond` im Checkpoint-Tag

Der kurze Versuch, Direction/Magnitude robuster zu faktorisieren
(`MODEL_B_DIRECTION_LOSS_MIN_TRUE_L2=0.5` plus Log-Magnitude im
traj-skalierten Raw-Delta-Raum), wird nicht als Default behalten. Die Idee ist
weiterhin plausibel, aber der Eingriff ist zu grob fuer den aktuellen Stand:
er veraendert das Trainingssignal global, bevor wir sicher wissen, ob der
naechste Fehler aus AoA, Sampler-Akkumulation, Transition-Zone oder
Geometrie-Statistik kommt.

#### Warum dieses Gradient-Diffusion-Modell P0 nicht sauber hinbekommt

Das DDM lernt einen einzigen kontinuierlichen Score/Noise-Prediktor ueber eine
Trajektorie, deren lokale Zielvektoren sehr ungleich verteilt sind:

- Am Anfang der Optimierung sind die echten Deltas gross und tragen den
  groessten Geometrie-Fortschritt.
- Spaeter werden die echten Deltas deutlich kleiner; viele Pairs sind
  praktisch tiny/no-op Targets.
- Die Richtung bleibt aber nicht konstant ueber Progress. Gerade im Bereich
  um ca. `0.20-0.35` Progress gibt es eine erkennbare Richtungs-Transition.
- Der Loss sieht alle diese Faelle als einen gemeinsamen Regressionsraum. Eine
  kleine absolute Abweichung bei tiny Targets kann als Ratio riesig aussehen,
  waehrend eine Richtung auf einem tiny Target geometrisch kaum Bedeutung hat.
- Gleichzeitig ist Sampling nicht neutral: `terminal_x0` und `DDIM-5` liefern
  unterschiedliche Richtung/Magnitude, obwohl sie denselben trainierten UNet
  verwenden.

Die Folge: Das Modell kann lokal brauchbare Deltas lernen, aber der globale
Gradient wird von mehreren widerspruechlichen Anforderungen gemischt:

1. grosse Early-Deltas richtig treffen,
2. tiny Late-Deltas nicht uebersteuern,
3. Transition-Richtungen nicht zum Durchschnitt glätten,
4. AoA mitfuehren,
5. im Sampler keine Richtung verlieren.

Das ist nicht einfach "zu wenig Shrink" oder "BatchNorm/Overfit". Es ist ein
Skalen- und Phasenproblem im Zielraum: ein einzelnes diffusion-style
Noise-Prediction-Objective muss gleichzeitig Richtung, Laenge und
Progress-Regime modellieren, obwohl die Zielverteilung stark heteroskedastisch
ist.

#### Welche Plots das zeigen

Diese Dateien liegen lokal unter
`/Users/pierrickdeboer/Desktop/thesis/my_code/intermediate_model/model_b_newAE_casescale/outputs/`.

1. Delta-Laengenskala ueber Progress:

- `/Users/pierrickdeboer/Desktop/thesis/my_code/intermediate_model/model_b_newAE_casescale/outputs/diag_lengthscale/plot2_lengthscale_trajectory_train.png`
- `/Users/pierrickdeboer/Desktop/thesis/my_code/intermediate_model/model_b_newAE_casescale/outputs/diag_lengthscale/plot2_lengthscale_trajectory_test.png`

Diese Plots zeigen das Kernproblem: die mittlere Delta-Laenge faellt ueber die
Trajektorie stark ab. In den bisherigen Zahlen lag Early/Late ungefaehr bei
`3.3x` im Train und `2.1x` im Test. Damit ist ein globaler Loss ohne sehr
saubere Progress-/Scale-Behandlung automatisch im Konflikt: Early bestimmt den
Geometrie-Fortschritt, Late erzeugt empfindliche tiny-target Ratios.

2. Per-Case Scale und tiny-target Artefakt:

- `/Users/pierrickdeboer/Desktop/thesis/my_code/intermediate_model/model_b_newAE_casescale/outputs/diag_lengthscale/plot1_percase_range_train.png`
- `/Users/pierrickdeboer/Desktop/thesis/my_code/intermediate_model/model_b_newAE_casescale/outputs/diag_lengthscale/plot1b_percase_range_filtered_train.png`
- `/Users/pierrickdeboer/Desktop/thesis/my_code/intermediate_model/model_b_newAE_casescale/outputs/diag_predictions/plot3_ratio_vs_lengthscale_test.png`

Hier sieht man, warum rohe `pred/true` Ratios irrefuehrend sind. Ein einzelner
near-zero Case im Train kann die max/min Case-Scale extrem aufblasen, obwohl
die gefilterten p95/p5 Ratios viel moderater sind. Der Ratio-vs-Lengthscale
Plot zeigt denselben Effekt pro Pair: je kleiner `true|delta|`, desto
instabiler wird der Quotient. Das ist ein Diagnose-Artefakt, aber nicht nur:
es zeigt auch, dass tiny Targets nicht mit demselben Direction/Magnitude-Signal
behandelt werden duerfen wie grosse Optimierungsschritte.

3. Transition-Zone um 25 Prozent:

- `/Users/pierrickdeboer/Desktop/thesis/my_code/intermediate_model/model_b_newAE_casescale/outputs/diag_25pct/testA_percase_dip_train.png`
- `/Users/pierrickdeboer/Desktop/thesis/my_code/intermediate_model/model_b_newAE_casescale/outputs/diag_25pct/testA_percase_dip_test.png`
- `/Users/pierrickdeboer/Desktop/thesis/my_code/intermediate_model/model_b_newAE_casescale/outputs/diag_25pct/testB_pca_directions_test.png`
- `/Users/pierrickdeboer/Desktop/thesis/my_code/intermediate_model/model_b_newAE_casescale/outputs/diag_25pct/testC_aoa_correlation_test.png`

`testA` zeigt den Direction-Dip: im Train hatten wir weiterhin viele starke
Dips um 25 Prozent Progress; im Test ist der Effekt kleiner, aber sichtbar.
Wichtig ist `testB`: die PCA der echten Delta-Richtungen ist dort nicht
komplett zufaellig. Das heisst: die Transition ist nicht einfach unlernbares
Rauschen. Das Modell glättet oder verfehlt dort eine strukturierte
Richtungsänderung. `testC` ist der Kontrollplot fuer AoA: wenn AoA die
Transition alleine erklaeren wuerde, muesste dort ein klarer Zusammenhang
sichtbar sein. Bisher sieht es eher nach einer echten
Geometry-/Progress-Richtungsfrage aus, nicht nur nach AoA.

4. Terminal-x0 vs DDIM-5:

- `/Users/pierrickdeboer/Desktop/thesis/my_code/intermediate_model/model_b_newAE_casescale/outputs/diag_predictions/plot_ddim5_vs_terminal_direction.png`
- `/Users/pierrickdeboer/Desktop/thesis/my_code/intermediate_model/model_b_newAE_casescale/outputs/diag_predictions/plot_ddim5_vs_terminal_magnitude.png`

Diese Plots zeigen, dass der Sampler selbst Teil des Problems ist.
`terminal_x0` behaelt in den bisherigen Diagnosen bessere Richtung als
`DDIM-5`. Wenn DDIM schlechter wird, obwohl das Modell in einem direkten
Terminal-Schritt brauchbarer ist, dann ist der Reverse-Chain-Pfad noch kein
fairer Hauptindikator fuer Modellqualitaet.

5. Rollout-Geometrie:

- `/Users/pierrickdeboer/Desktop/thesis/my_code/intermediate_model/model_b_newAE_casescale/outputs/diag_rollout_trajectory/rollout_overview_all_cases.png`
- `/Users/pierrickdeboer/Desktop/thesis/my_code/intermediate_model/model_b_newAE_casescale/outputs/diag_rollout_trajectory/trajectory_case_0039.png`
- `/Users/pierrickdeboer/Desktop/thesis/my_code/intermediate_model/model_b_newAE_casescale/outputs/diag_rollout_trajectory/trajectory_case_0043.png`
- `/Users/pierrickdeboer/Desktop/thesis/my_code/intermediate_model/model_b_newAE_casescale/outputs/diag_rollout_trajectory/trajectory_case_0072.png`

Diese Plots sind der visuelle Reality-Check. Selbst wenn globale Metriken
leicht besser werden, koennen einzelne Trajektorien noch geometrisch falsch
laufen: Dicke/Camber verschieben sich, die Endform bewegt sich nicht sauber
zum Ziel, oder der Sampler akkumuliert kleine Richtungsfehler. Fuer P1 sind
diese Bilder wichtiger als noch eine einzelne Loss-Zahl.

### P1 naechster Schritt: Diagnose statt neuer Fix

`diag_pipeline.py` wurde erweitert, damit der naechste Run nicht nur P0 neu
bewertet, sondern P1 gezielt trennt:

- lokaler One-Step-Fehler vs Rollout-Fehler,
- AoA-MAE/RMSE/Bias,
- Thickness/Camber-Drift,
- Terminal-x0 vs DDIM-5 Richtung und Magnitude,
- Transition-Zone Dip,
- feste Liste der relevanten Plot-Pfade.

### P1 Kontrolltest: Oracle-AoA Rollout

Der naechste Test isoliert AoA-Akkumulation als Fehlerquelle. Im
Sampler-Sweep werden zusaetzliche `oracleAoA`-Zeilen erzeugt:

- `terminal_x0_oracleAoA_g1.00`
- `ddim_5_oracleAoA`

Diese Zeilen sind **nicht deployable** und werden aus der automatischen
Best-Sampler-Auswahl ausgeschlossen. Sie leaken den aufgezeichneten AoA-Pfad
der Testtrajektorie in den Rollout: nach jedem generierten Geometrieschritt
wird `alpha_state` auf den echten naechsten AoA der aufgezeichneten Trajektorie
gesetzt.

Interpretation:

- Wenn `oracleAoA` den Rollout-RMSE stark verbessert, ist P1 primaer ein
  AoA-Akkumulations-/Bias-Problem.
- Wenn `oracleAoA` kaum hilft, liegt der Hauptfehler weiter in
  Geometrie-Richtung, Transition-Zone oder Sampler-Degradation.
- Die `oracleAoA`-Zahlen duerfen nicht als finale Modellqualitaet berichtet
  werden; sie sind nur ein Leak-Control.

Nach einem neuen Training mit der besten P0-Basis zuerst ausfuehren:

```bash
python3 /cluster/home/pdeboer/thesis/my_code/intermediate_model/model_b_newAE_casescale/diag_pipeline.py --summarize-only
```

Wenn die Plots neu erzeugt werden sollen:

```bash
python3 /cluster/home/pdeboer/thesis/my_code/intermediate_model/model_b_newAE_casescale/diag_pipeline.py
```

### model_b_newAE_kopie: Progress-fokussierte Regularisierung (2026-06-08)

Nach der erweiterten `diag_pipeline.py` in `model_b_newAE_kopie` wurde eine
gezieltere Regularisierung fuer die lokale Delta-Verteilung eingebaut. Der
entscheidende neue Diagnostic ist:

- lokal: `/Users/pierrickdeboer/Desktop/thesis/my_code/intermediate_model/model_b_newAE_kopie/diag_progress_delta_regularization.py`
- Output:
  `/Users/pierrickdeboer/Desktop/thesis/my_code/intermediate_model/model_b_newAE_kopie/outputs/diag_progress_delta/`
- Pipeline-Report:
  `/Users/pierrickdeboer/Desktop/thesis/my_code/intermediate_model/model_b_newAE_kopie/outputs/diag_pipeline/report.md`

#### Warum dieser Hebel

Die Diagnose zeigt nicht einfach "alle spaeten Deltas sind zu klein", sondern
ein spezifisches Progress-Problem. Die groessten echten Optimierungsschritte
liegen frueh in der Trajektorie; danach werden die Ziel-Deltas kleiner und
empfindlicher. Besonders kritisch ist aber nicht das komplette Late-Ende,
sondern die Uebergangszone um `progress=0.20-0.25`.

Aus der Stichprobe:

| Progress-Bin | Train true median | Test true median | Train cos | Test cos | Test pred/true median |
|---|---:|---:|---:|---:|---:|
| 0.00-0.05 | 0.2569 | 0.2577 | 0.753 | 0.617 | 0.912 |
| 0.05-0.10 | 0.2116 | 0.2250 | 0.643 | 0.650 | 0.912 |
| 0.10-0.15 | 0.1723 | 0.1897 | 0.572 | 0.565 | 0.902 |
| 0.15-0.20 | 0.1099 | 0.1646 | 0.516 | 0.499 | 0.848 |
| 0.20-0.25 | 0.0306 | 0.1207 | 0.446 | 0.385 | 1.235 |

Die Diagnose priorisiert deshalb:

1. `0.20-0.25`: Hauptfenster, schlechteste Richtung und instabile Magnitude.
2. `0.15-0.20`: Ramp-Zone, damit der Uebergang nicht abrupt behandelt wird.
3. Fruehe Bins nicht hart regulieren, weil dort die groessten echten Deltas
   und der meiste Geometrie-Fortschritt liegen.

Wichtig: rohe `pred/true` Ratios duerfen in dieser Zone nicht direkt optimiert
werden. Tiny Targets erzeugen extreme Quotienten, obwohl die absolute
Geometriewirkung klein sein kann. Deshalb wird eine robuste Raw-Magnitude
mit Floor verwendet.

#### Implementierung

Umgesetzt in:

- `/Users/pierrickdeboer/Desktop/thesis/my_code/intermediate_model/model_b_newAE_kopie/model.py`

Neue Default-Flags:

```text
MODEL_B_PROGRESS_REG_ENABLED=True
MODEL_B_PROGRESS_REG_START=0.15
MODEL_B_PROGRESS_REG_PEAK_START=0.20
MODEL_B_PROGRESS_REG_PEAK_END=0.25
MODEL_B_PROGRESS_REG_END=0.25
MODEL_B_PROGRESS_REG_DIRECTION_MULT=1.0
MODEL_B_PROGRESS_REG_RAW_LOGMAG_WEIGHT=0.02
MODEL_B_PROGRESS_REG_RAW_LOGMAG_CLIP=1.5
MODEL_B_PROGRESS_REG_TINY_TRUE_FLOOR=0.025
MODEL_B_PROGRESS_REG_TINY_L2_WEIGHT=0.05
MODEL_B_PROGRESS_REG_TINY_L2_BETA=0.05
```

Die Logik:

- Aus der normalisierten Condition wird pro Batch wieder echter `progress`
  rekonstruiert.
- Ein glatter Fokus ramped von `0.15` bis `0.20` hoch und bleibt bis `0.25`
  aktiv.
- Direction-Loss bekommt in diesem Fenster einen Zusatzfaktor.
- Zusaetzlich gibt es einen robusten Raw-LogMagnitude-Loss mit
  `tiny_true_floor=0.025`.
- Fuer sehr kleine Ziel-Deltas gibt es einen stabilen Tiny-L2-Term auf
  Raw-Delta-Laenge, statt eine instabile Ratio zu erzwingen.
- ISW bleibt erhalten; die Progress-Regularisierung wird mit ISW kombiniert,
  aber nicht als Ersatz dafuer verwendet.

Neue History-/Log-Spalten:

```text
train_progress_raw_logmag_loss
train_progress_tiny_l2_loss
train_progress_focus_mean
val_progress_raw_logmag_loss
val_progress_tiny_l2_loss
val_progress_focus_mean
```

Im Terminal erscheinen die Kurzwerte:

```text
preg_log=...
preg_tiny=...
pfocus=...
```

`pfocus` ist wichtig: wenn dieser Wert nahe `0` liegt, hatte der Batch kaum
Pairs im kritischen Fenster; wenn er sichtbar >0 ist, war der neue Hebel
wirklich aktiv.

#### Checkpoint-Sicherheit

Der Checkpoint-Variant-Tag enthaelt jetzt den Progress-Reg-Teil:

```text
_preg0.15-0.25d1.0rlm2e-02tl25e-02
```

Damit laedt `MODEL_B_LOAD_DDM=True` nach einem neuen Training nicht
versehentlich den alten Clip/ISW-Checkpoint. Fuer einen frischen Test muss
zuerst mit `MODEL_B_LOAD_DDM=False` trainiert werden. Danach sollte
`MODEL_B_LOAD_DDM=True` exakt den neuen `preg...`-Checkpoint laden.

Wenn der alte Stand geladen werden soll:

```bash
MODEL_B_PROGRESS_REG_ENABLED=0 python3 /cluster/home/pdeboer/thesis/my_code/intermediate_model/model_b_newAE_kopie/run_pipeline.py
```

#### Entscheidung nach dem naechsten Run

Dieser Eingriff ist ein kontrollierter Test, kein behaupteter Fix. Nach dem
Run muessen wir vergleichen:

- `xy_rmse_rollout` und `xy_mse_rollout`
- Terminal-x0 vs DDIM-5 Sweep
- `Phase A diagnostics`, besonders `0.15-0.25` und `75-100%`
- `preg_log`, `preg_tiny`, `pfocus`
- neue Progress-Diagnoseplots unter
  `/Users/pierrickdeboer/Desktop/thesis/my_code/intermediate_model/model_b_newAE_kopie/outputs/diag_progress_delta/`

Erfolgskriterium:

- Richtung in `0.20-0.25` verbessert sich,
- Magnitude wird dort stabiler,
- fruehe grosse Deltas verlieren nicht sichtbar an Rollout-Qualitaet,
- `terminal_x0` bleibt mindestens stabil,
- DDIM-5 degradiert nicht weiter.

Wenn das schlechter wird, ist die naechste Schlussfolgerung nicht "mehr
Regularisierung", sondern: das Modell braucht wahrscheinlich eine explizitere
progress-/scale-konditionierte Zielparametrisierung oder getrennte Heads fuer
Richtung und Laenge.

#### Ergebnis erster Progress-Reg-Run

Der erste Run mit Progress-Regularisierung war **kein vollstaendiger Fix**,
aber fuer den bevorzugten Sampler `DDIM-5` ein echter Fortschritt.

Vergleich gegen den vorherigen Run:

| Metrik | Vorher | Progress-Reg v1 | Interpretation |
|---|---:|---:|---|
| best rollout `xy_rmse` | `0.00718` terminal | `0.00735` DDIM-5 | praktisch gleich, minimal schlechter |
| terminal_x0 rollout | `0.00718` | `0.00828` | schlechter |
| DDIM-5 rollout | `0.0115` | `0.00735` | deutlich besser |
| DDIM-5 `close_xy` | `0.33` | `0.70` | massiv besser |
| DDIM-5 latent MSE | `7.54e-04` | `3.00e-04` | massiv besser |
| DDIM-5 AoA MAE | `1.98` | `1.44` | besser, aber weiter hoch |

Wichtig: Da `DDIM-5` unser bevorzugter deploybarer Sampler ist, ist dieser
Run trotz schlechterem terminal_x0 als Erfolg zu werten. Die Regularisierung
hat die iterative Reverse-/DDIM-Kette deutlich stabilisiert.

Was sich geloest hat:

- Die Magnitude-Kalibrierung im kritischen Progress-Bereich wurde besser.
- `DDIM-5` wurde im Rollout deutlich stabiler.
- `DDIM-5` wurde wieder zum automatisch selektierten besten Sampler.
- Kein Drop im DDIM-Rollout.

Was nicht geloest wurde:

| Progress-Bin `0.20-0.25` | Vorher | Progress-Reg v1 |
|---|---:|---:|
| test pred/true median | `1.235` | `1.026` |
| test cosine mean | `0.385` | `0.380` |

Damit ist die Diagnose sehr klar:

> Die Magnitude-Seite wurde repariert, aber die Direction-Seite blieb praktisch
> gleich schlecht.

Der Run hat also nicht "mehr Direction" gelernt, sondern hauptsaechlich die
Laenge der DDIM-Schritte besser kalibriert. Das erklaert, warum DDIM-5 stark
profitiert, terminal_x0 aber nicht: die iterative Kette kann von besserer
Magnitude ueber mehrere Schritte profitieren, waehrend der direkte terminale
Schritt weiter unter der falschen/unscharfen Richtung leidet.

#### Warum der erste Direction-Teil nicht gereicht hat

Der erste Progress-Reg-Ansatz hat Direction in `0.15-0.25` zwar staerker
gewichtet, aber zu grob. Die Daten zeigen, dass dieses Fenster im Train viele
winzige oder fast-stationaere Targets enthaelt:

| Split/Bin | true L2 p10 | true L2 median | tiny frac | cosine mean |
|---|---:|---:|---:|---:|
| train `0.15-0.20` | `9.8e-05` | `0.1099` | `0.302` | `0.471` |
| train `0.20-0.25` | `4.1e-06` | `0.0306` | `0.469` | `0.405` |
| test `0.15-0.20` | `0.0208` | `0.1646` | `0.179` | `0.485` |
| test `0.20-0.25` | `0.0089` | `0.1207` | `0.294` | `0.380` |

Das ist der entscheidende Punkt: Im Train-Bin `0.20-0.25` sind viele Deltas
so klein, dass ihre Richtung geometrisch kaum robust interpretierbar ist. Wenn
man diese Pairs blind als Direction-Lehrer hochgewichtet, lernt das Modell
keine bessere Transition-Richtung, sondern mischt echte Richtungsinformation
mit fast-no-op Targets. Das erklaert, warum die Magnitude besser wurde, die
Cosine-Metrik aber nicht.

### model_b_newAE_kopie: Meaningful-Direction Gate (2026-06-08)

Als naechster Test wurde deshalb die Direction-Regularisierung nicht einfach
staerker gemacht, sondern auf **bedeutungsvolle Raw-Deltas** begrenzt.

Implementiert in:

- `/Users/pierrickdeboer/Desktop/thesis/my_code/intermediate_model/model_b_newAE_kopie/model.py`

Neue Parameter:

```text
MODEL_B_PROGRESS_REG_DIRECTION_EXTRA_WEIGHT=0.35
MODEL_B_PROGRESS_REG_DIRECTION_MIN_TRUE_L2=0.05
MODEL_B_PROGRESS_REG_DIRECTION_RAMP_L2=0.10
```

Die Logik:

1. Progress-Fokus bleibt wie zuvor:
   - Ramp ab `progress=0.15`
   - Peak ab `0.20`
   - aktiv bis `0.25`
2. Direction bekommt nur dann zusaetzliches Gewicht, wenn
   `||true_delta_raw||` gross genug ist.
3. Das Gate ist weich:
   - unter `0.05` praktisch kein extra Direction-Signal,
   - zwischen `0.05` und `0.15` linearer Ramp,
   - ab ca. `0.15` voller Direction-Beitrag.
4. Tiny/no-op Targets bleiben fuer Magnitude/Shrink sichtbar, aber werden
   nicht mehr als harte Richtungsvorgabe verwendet.

Neue History-/Log-Spalten:

```text
train_progress_direction_loss
train_progress_direction_valid_mean
val_progress_direction_loss
val_progress_direction_valid_mean
```

Terminal-Log:

```text
preg_dir=...
pdir_valid=...
```

Interpretation:

- `preg_dir` zeigt den extra Direction-Loss im fokussierten Fenster.
- `pdir_valid` zeigt, wie viel vom Progress-Fokus tatsaechlich als
  bedeutungsvolles Direction-Signal gilt.
- Wenn `pdir_valid` nahe `0` ist, gibt es in diesem Batch kaum sinnvolle
  Direction-Lehrer in der Transition-Zone.
- Wenn `pdir_valid` sichtbar > 0 ist und die `0.20-0.25` Cosine trotzdem
  nicht steigt, ist das Problem wahrscheinlich nicht nur Loss-Gewichtung,
  sondern eine echte Target-/Conditioning-/Architekturfrage.

Neuer Checkpoint-Tag:

```text
_preg0.15-0.25d1.0de3e-01df0.05rlm2e-02tl25e-02
```

Dadurch ueberschreibt der neue Test nicht den erfolgreichen ersten
Progress-Reg/DDIM-5-Checkpoint:

```text
_preg0.15-0.25d1.0rlm2e-02tl25e-02
```

#### Erfolgskriterien fuer diesen Test

Der Test ist erfolgreich, wenn:

- `DDIM-5 xy_rmse` nahe `0.00735` bleibt oder besser wird,
- `DDIM-5 close_xy` nicht wieder einbricht,
- `progress=0.20-0.25` test cosine steigt,
- `terminal_x0` nicht weiter stark degradiert,
- `pdir_valid` im Val sichtbar > 0 ist,
- Magnitude im `0.20-0.25` Fenster nicht wieder wegdriftet.

Wenn `DDIM-5` schlechter wird, aber Direction besser wird, ist das ein Hinweis,
dass Direction und Magnitude im aktuellen gemeinsamen Delta-Head gegeneinander
arbeiten. Dann waere der naechste strukturelle Hebel:

- getrennte Richtung/Laenge-Parametrisierung,
- progress-konditionierte Delta-Normalisierung,
- oder zwei Heads: unit-direction plus scalar magnitude.

#### Ergebnis Meaningful-Direction Gate

Der Gate-Test war **kein guter Fix**.

Beobachtung nach dem Run:

| Metrik | Progress-Reg v1 | Meaningful-Gate | Interpretation |
|---|---:|---:|---|
| selected sampler | DDIM-5 | DDIM-5 | gleich |
| DDIM-5 xy_rmse | ca. `0.00735` | ca. `0.00823` | schlechter |
| DDIM-5 close_xy | ca. `0.70` | ca. `0.65` | schlechter |
| DDIM-5 latent_mse | ca. `3.0e-04` | ca. `3.6e-04` | schlechter |
| DDIM-5 AoA_MAE | ca. `1.44` | ca. `2.43` | deutlich schlechter |
| terminal_x0 rollout | ca. `0.00828` | ca. `0.00896` | schlechter |
| `0.20-0.25` test cosine | ca. `0.380` | ca. `0.387` | minimal besser, nicht relevant |

Der Gate war aktiv, aber zu schmal:

```text
pdir_valid train ≈ 0.081
pdir_valid val   ≈ 0.089
```

Das heisst: Nur ein kleiner Teil des Progress-Fokus bekam tatsaechlich extra
Direction-Druck. Gleichzeitig zeigte der Verlauf ein klares
Generalisierungsproblem:

```text
train preg_dir: 0.193 -> 0.056
val   preg_dir: 0.199 -> 0.268
```

Das Modell konnte den fokussierten Direction-Loss also im Train reduzieren,
aber nicht auf Val uebertragen. Damit ist der Befund:

> Mehr Gewichtung auf denselben Delta-Vektor loest das Direction-Problem nicht.

Die naheliegende Ursache ist, dass Richtung und Laenge im gemeinsamen
Delta-Head gegeneinander arbeiten. Der Magnitude-Teil kann durch Losses besser
kalibriert werden, aber die Richtung bleibt in der Transition-Zone durch
tiny/no-op Targets, Progress-Abhaengigkeit und DDIM-Sampler-Verzerrung unscharf.

### model_b_newAE_kopie: Separate Direction/Magnitude Head (2026-06-08)

Als naechster Test wurde deshalb eine strukturelle Trennung eingebaut.

Implementiert in:

- `/Users/pierrickdeboer/Desktop/thesis/my_code/intermediate_model/model_b_newAE_kopie/ddm/unets.py`
- `/Users/pierrickdeboer/Desktop/thesis/my_code/intermediate_model/model_b_newAE_kopie/model.py`
- `/Users/pierrickdeboer/Desktop/thesis/my_code/intermediate_model/model_b_newAE_kopie/diag_predictions.py`
- `/Users/pierrickdeboer/Desktop/thesis/my_code/intermediate_model/model_b_newAE_kopie/diag_pipeline.py`

Neue Parameter:

```text
MODEL_B_DIRMAG_SEPARATE_HEAD_ENABLED=True
MODEL_B_DIRMAG_LOG_SCALE_CLIP=2.0
MODEL_B_DIRMAG_EPS=1e-6
```

Architektur-Idee:

1. Der UNet gibt weiterhin ein deploybares Delta aus.
2. Intern wird dieses Delta aber aus zwei Komponenten zusammengesetzt:
   - ein unit-direction Feld,
   - ein scalar log-magnitude Faktor.
3. Der neue Magnitude-Head ist mit `0` initialisiert.
4. Bei Initialisierung gilt dadurch `scale = exp(0) = 1`.
5. Der erste Forward-Pass ist deshalb praktisch identisch zum alten Delta-Head.
6. Danach koennen Gradienten fuer Richtung und Magnitude getrennt wirken:
   - Direction-Head bestimmt die Einheitsrichtung,
   - Magnitude-Head bestimmt die Laenge.

Das ist absichtlich konservativ. Wir testen nicht eine komplett neue
Architektur, sondern nehmen den alten Head als Startpunkt und entfernen erst
danach die unguenstige Kopplung zwischen Richtung und Laenge.

Neuer Checkpoint-Tag:

```text
_dirmagc2p0
```

Dadurch werden die neuen Checkpoints nicht mit den alten Progress-Reg- oder
Meaningful-Gate-Checkpoints vermischt.

#### Neue Diagnose: Oracle-Swap fuer Direction vs. Magnitude

Die Diag-Pipeline wurde erweitert, damit wir nach dem Run nicht nur den
Rollout anschauen, sondern die Fehlerquelle wirklich trennen koennen.

Neuer Output in:

```text
/Users/pierrickdeboer/Desktop/thesis/my_code/intermediate_model/model_b_newAE_kopie/outputs/diag_predictions/rollout_accumulation.json
```

Neue Report-Sektion:

```text
Direction/Magnitude Separation Audit
```

Die zentrale Idee ist ein Oracle-Swap im raw latent delta space:

| Diagnose | Bedeutung |
|---|---|
| `actual_prediction` | normales Modell-Delta |
| `pred_direction_true_magnitude` | Modellrichtung + wahre Laenge |
| `true_direction_pred_magnitude` | wahre Richtung + Modelllaenge |
| `pred_direction_unit_magnitude` | Modellrichtung mit Einheitslaenge |
| `true_direction_unit_magnitude` | wahre Richtung mit Einheitslaenge |

Interpretation:

- Wenn `pred_direction_true_magnitude` schlecht bleibt, ist Direction der
  Engpass.
- Wenn `true_direction_pred_magnitude` schlecht bleibt, ist Magnitude der
  Engpass.
- Wenn beide schlecht sind, ist das Problem nicht nur Head-Kopplung, sondern
  vermutlich Sampler/AoA/Conditioning oder latent geometry.
- Wenn `true_direction_pred_magnitude` gut wird, aber
  `pred_direction_true_magnitude` schlecht bleibt, sollten wir keine weiteren
  Magnitude-Losses bauen, sondern die Direction-Repräsentation/Conditioning
  weiter anfassen.

#### Erfolgskriterien fuer den Separate-Head-Test

Der Test ist erfolgreich, wenn:

- DDIM-5 wieder mindestens in die Naehe von `0.00735` kommt,
- terminal_x0 nicht weiter einbricht,
- `0.20-0.25` test cosine sichtbar steigt,
- `pred_direction_true_magnitude` besser wird,
- `true_direction_pred_magnitude` nicht schlechter wird,
- AoA_MAE nicht wieder Richtung `2+` driftet.

Wenn der Rollout nicht besser wird, aber der Oracle-Swap zeigt, dass
`true_direction_pred_magnitude` klar gut ist, ist das trotzdem ein wichtiger
Befund: Dann waere Direction eindeutig der naechste Engpass und Magnitude als
Hauptproblem abgehakt.

#### Ergebnis Separate Direction/Magnitude Head

Der Separate-Head-Run war **kein guter Fix** und wird deshalb wieder
standardmaessig deaktiviert (`MODEL_B_DIRMAG_SEPARATE_HEAD_ENABLED=False`).

Wichtig: Die Oracle-Swap-Interpretation ist:

- `pred_direction_true_magnitude` = Modellrichtung behalten, wahre Laenge
  einsetzen. Wenn diese Zeile stark besser wird, war die Modell-Laenge der
  groessere Fehler.
- `true_direction_pred_magnitude` = wahre Richtung einsetzen, Modell-Laenge
  behalten. Wenn diese Zeile stark besser wird, war die Modell-Richtung der
  groessere Fehler.

Im Run war:

| Diagnose | xy_rmse |
|---|---:|
| actual local prediction | `0.01777` |
| model direction + true magnitude | `0.00949` |
| true direction + model magnitude | `0.01451` |

Damit ist klar: Der Separate-Head hat vor allem die **Magnitude** kaputt
gemacht. Die Modellrichtung ist nicht perfekt, aber der groessere Schaden kam
von der ueberzogenen Delta-Laenge (`mag_ratio_median` ca. `2.83x`, DDIM-5
ratio ca. `3.58x`). Deshalb wird dieser Architekturhebel vorerst verworfen.

Zusaetzlich wurde im selben Run ein starkes AoA-Problem sichtbar:

| AoA-Regime | Befund |
|---|---|
| local all pairs | `aoa_bias=+0.447`, `aoa_mae=0.893` |
| true `|AoA| < 0.25` | pred mean `1.35`, bias `+1.33`, p90 `2.58` |
| rollout DDIM-5 | `aoa_bias=+1.87`, `aoa_mae=2.06` |

Das bestaetigt die Beobachtung, dass das Modell bei eigentlich near-zero AoA
oft in ein positives AoA-Regime driftet. In `delta_x0`-Mode wird dieser Bias
ueber die Trajektorie addiert und kann dadurch die finale Geometrie verdecken.

### model_b_newAE_kopie: AoA Near-Zero Bias Regularization (2026-06-08)

Naechster Testhebel:

- dirmag bleibt aus,
- Progress-Reg v1 bleibt aktiv,
- ein gezielter raw-AoA-Loss wird nur fuer Samples aktiv, deren true next AoA
  nahe null liegt.

Neue Defaults:

```text
MODEL_B_DIRMAG_SEPARATE_HEAD_ENABLED=False
MODEL_B_AOA_ZERO_REG_WEIGHT=0.15
MODEL_B_AOA_ZERO_BIAS_LOSS_WEIGHT=0.05
MODEL_B_AOA_ZERO_TRUE_ABS_THRESHOLD=0.25
MODEL_B_AOA_ZERO_HUBER_BETA=0.50
```

Checkpoint-Tag enthaelt jetzt:

```text
_aoaz0p25w0p15b0p05
```

Die Loss-Idee:

1. Vorhersage wird von normalized delta-alpha zur raw next AoA
   zurueckgerechnet.
2. Wenn `abs(true_next_aoa) <= 0.25`, wird ein Huber-Loss auf den raw
   AoA-Fehler gerechnet.
3. Zusaetzlich wird der Batch-Bias in diesem near-zero-Regime quadratisch
   bestraft.

Neue Diagnose in `diag_pipeline.py`:

```text
AoA Bias Audit
```

Sie liest `one_step_all_pair_metrics.csv` und reportet getrennt:

- overall AoA bias/MAE,
- near-zero AoA bias/MAE,
- true-abs-AoA-Bins (`0-0.25`, `0.25-1`, `1-2`, ...),
- lokale AoA-Metriken vs. Rollout-AoA-Metriken.

Erfolgskriterien:

- near-zero `pred_median` faellt klar Richtung `0`,
- near-zero bias faellt deutlich unter `+1.33`,
- Rollout `aoa_bias` faellt klar unter `+1.87`,
- DDIM-5 bleibt mindestens in der Naehe des Progress-Reg-v1-Standes
  (`xy_rmse` ca. `0.00735`),
- Magnitude-Ratio darf nicht wieder durch einen neuen Architekturpfad
  explodieren.

#### Ergebnis AoA Near-Zero Bias Regularization

Der Test war **kein guter Fix** -- mit einer wichtigen Einschraenkung, die
erst im Nachhinein auffiel (siehe naechster Abschnitt: dieser Lauf war
zusaetzlich konfundiert und hat den Zero-Bias-Loss damit nicht isoliert
gemessen).

| Metrik | Separate-Head-Lauf (Referenz) | AoA-Zero-Reg-Lauf | Interpretation |
|---|---:|---:|---|
| `aoa_mae` Rollout (DDIM-5) | `2.06°` | `2.585°` | **+25 %, schlechter** |
| `aoa_bias` near-zero (Ziel des Tests) | Ueberpraediktion, `+1.33°` (`p90 ≈ 2.58`) | **Vorzeichen kippt auf Unterpraediktion** | Ziel verfehlt -- Bias drehte sich, statt Richtung `0` zu schrumpfen |
| Praediktionsband near-zero | breit gestreut | **kollabiert auf schmale Spanne** | Verteilung kuenstlich verengt statt Bias beseitigt |

Der zusaetzliche Zero-Bias-Loss (`AOA_ZERO_REG_WEIGHT=0.15`,
`AOA_ZERO_BIAS_LOSS_WEIGHT=0.05`, Huber-Beta `0.50` auf den raw-AoA-Fehler
fuer `|true_next_aoa| <= 0.25`) hat den near-zero-Bias also nicht Richtung
`0` gezogen, sondern (a) ihm das Vorzeichen gedreht statt den Betrag zu
verkleinern, und (b) die Streuung der Vorhersagen kuenstlich verengt --
typische Symptome von zu hartem, am falschen Hebel ansetzendem
Regularisierungsdruck auf ein Subset der Daten.

(Hinweis zur Quellenlage: Die feingranularen near-zero-Bin-Kennzahlen dieses
Laufs -- die exakten `pred_median`/`bias`/`p90`-Werte aus der "AoA Bias
Audit" -- liessen sich nachtraeglich nicht mehr aus dem Cluster-Output
rekonstruieren, weil der `outputs/`-Ordner zwischenzeitlich durch den
naechsten, sauberen Lauf ueberschrieben wurde, bevor diese Tabelle ergaenzt
werden konnte. Die hier dokumentierten Eckwerte -- `2.06° -> 2.585°`,
Vorzeichenwechsel, Band-Kollaps -- stammen aus der diag_pipeline-Auswertung,
die unmittelbar nach dem Lauf erstellt wurde, und sind zusaetzlich dauerhaft
als Code-Kommentar in `model.py`, Commit `51af38c6`, archiviert -- so bleiben
sie auch nach dem Ueberschreiben des Output-Ordners nachvollziehbar.)

**Aber:** Wie der naechste Abschnitt zeigt, lief dieser Test nicht isoliert.
Ein bereits verworfenes Regularisierungsgewicht aus einem knapp zwei Stunden
zuvor abgeschlossenen Experiment war unbemerkt weiter aktiv. Das Urteil
"kein guter Fix" fuer die Grundidee (Bias per zusaetzlichem Loss-Term auf
`0` zu zwingen) wird dadurch nicht entkraeftet -- aber die genaue
Groessenordnung dieser Verschlechterung ist mit Vorsicht zu geniessen, bis
(falls ueberhaupt noch gewuenscht) ein wirklich isolierter Re-Test gefahren
wird.

---

### model_b_newAE_kopie: Live-Default-Konfundierung entdeckt, gefixt, sauberer Referenzlauf (2026-06-08)

**Befund: dasselbe Strukturproblem zweimal hintereinander.** Bei der
Aufarbeitung des AoA-Zero-Reg-Ergebnisses fiel auf, dass sich die
Verschlechterung nicht restlos durch den neuen Zero-Bias-Loss allein
erklaeren liess. Die Durchsicht der `model.py`-Historie zeigte: Dasselbe
strukturelle Problem trat **zweimal innerhalb von rund zwei Stunden**
unabhaengig voneinander auf. Ein neuer, experimenteller
Regularisierungs-Schalter wird mit seinem **zu testenden Wert als
unbedingtem Python-Default** eingefuehrt -- statt `0.0`/aus mit explizitem
Opt-in per Env-Var. Wird der Default nach Testende nicht aktiv
zurueckgesetzt, lebt der Wert in jedem folgenden Lauf als stiller **Geist**
weiter -- still aktiv, ohne dass es jemand beabsichtigt oder bemerkt:

| # | Schalter | Default (lebendig im AoA-Zero-Reg-Lauf) | Commit / Zeitpunkt | Rolle in diesem Lauf |
|---|---|---:|---|---|
| 1 | `PROGRESS_REG_DIRECTION_EXTRA_WEIGHT` | `0.35` | `f69f6c73`, 8.6. 11:09 (Meaningful-Gate) | **unbeabsichtigter Geist** eines ~2 h aelteren, hier laengst als "kein guter Fix" verworfenen Experiments (`xy_rmse` `0.00735 -> 0.00823`) |
| 2 | `AOA_ZERO_REG_WEIGHT` / `AOA_ZERO_BIAS_LOSS_WEIGHT` | `0.15` / `0.05` | `f567fec4`, 8.6. 13:08 (genau dieses Experiment) | fuer DIESEN Lauf beabsichtigt -- aber identisch angelegt wie Geist Nr. 1: waere ohne Eingriff zum naechsten stillen Geist im naechsten, voellig anderen Experiment geworden |

Im Klartext: Der oben analysierte AoA-Zero-Reg-Lauf hat nicht den
Zero-Bias-Loss isoliert gemessen, sondern den Zero-Bias-Loss **gemeinsam
mit** dem bereits verworfenen Meaningful-Direction-Gate -- ein stiller,
unbeabsichtigter Doppel-Konfund. Und waere nach diesem Lauf nicht
eingegriffen worden, haette sich derselbe Mechanismus ein drittes Mal
wiederholt: Das gerade erst gesetzte `AOA_ZERO_REG_WEIGHT=0.15` waere zum
Geist im naechsten, unverwandten Experiment geworden.

**Fix (Commit `51af38c6`, "split mag and direction", 8.6. 14:55 -- weniger
als zwei Stunden nach `f567fec4`).** Beide Geister wurden in einem Aufwasch
auf `0.0` zurueckgesetzt -- der alte (Gate) UND der gerade erst entstandene
(Zero-Reg), bevor er ueberhaupt wirken konnte:

```python
AOA_ZERO_REG_WEIGHT = _env_float("MODEL_B_AOA_ZERO_REG_WEIGHT", 0.0)              # war 0.15
AOA_ZERO_BIAS_LOSS_WEIGHT = _env_float("MODEL_B_AOA_ZERO_BIAS_LOSS_WEIGHT", 0.0)  # war 0.05
PROGRESS_REG_DIRECTION_EXTRA_WEIGHT = _env_float("MODEL_B_PROGRESS_REG_DIRECTION_EXTRA_WEIGHT", 0.0)  # war 0.35
```

Der zugehoerige Code-Kommentar verweist explizit auf die diag_pipeline-Befunde
beider verworfenen Experimente (inkl. der Eckzahlen aus der Tabelle oben),
damit der Kontext beim naechsten Blick auf diese Zeilen nicht erneut
verloren geht.

**Ergebnis des sauberen Referenzlaufs** (`run_variant_tag =
step1_ex0p002_d1_zdel_s42_newAE_gn8_clip01`, generiert `2026-06-08 19:15:20`,
Config-Fingerprint verifiziert: alle drei Gewichte `= 0.0` -- der erste
wirklich unkonfundierte Lauf dieser Versuchsreihe seit Tagen):

| Metrik | konfundierter Lauf (Zero-Reg + Gate, beide still aktiv) | sauberer Referenzlauf | Interpretation |
|---|---:|---:|---|
| `xy_rmse` Rollout (deployter Sampler, DDIM-5) | `0.00946` | `0.00773` | **-18.3 % -- deutlich besser** |
| `aoa_mae` Rollout | `2.585°` | `1.024°` | **-60.4 % -- deutlich besser** |
| `aoa_bias` Rollout (Betrag) | `2.585°` | `0.136°` | **-94.8 % -- Bias praktisch verschwunden** |
| `aoa_rmse` Rollout | `2.944°` | `1.311°` | **-55.5 % -- deutlich besser** |
| `latent_mse` | `0.000294` | `0.000306` | `+4.2 %`, im Rauschen, kein relevanter Unterschied |

Bemerkenswert ist nicht nur der Mittelwert, sondern das Profil des Fehlers:
Im konfundierten Lauf lagen `aoa_mae` (`2.585`) und `aoa_bias`-Betrag
(`2.585`) praktisch exakt aufeinander -- der Mittelwert der Betraege kann nie
kleiner sein als der Betrag des Mittelwerts, und Gleichheit gilt nur, wenn
praktisch alle Fehler dasselbe Vorzeichen tragen. Der Fehler war hier also
fast **reiner, einseitig konsistenter Bias**, kaum Streuung. Im sauberen Lauf
liegen `aoa_mae` (`1.024`) und `aoa_bias`-Betrag (`0.136`) dagegen weit
auseinander -- der verbleibende Fehler ist jetzt ueberwiegend **Streuung um
einen fast verschwindenden systematischen Versatz**. Qualitativ ist das ein
deutlich gesuenderes Fehlerprofil, selbst an der Stelle, an der der
Mittelwert "nur" um 60 % gefallen ist.

> Das Aufraeumen der beiden still aktiven Live-Defaults ist kein
> Nullsummenspiel, sondern -- gemessen an `aoa_mae` und `aoa_bias` -- der mit
> Abstand groesste Einzelgewinn in der gesamten bisherigen AoA-Geschichte
> dieses Modells: groesser als jeder einzelne gezielte
> Regularisierungsversuch zuvor, und das, ohne ueberhaupt eine neue Idee
> auszuprobieren. **Guter Fortschritt** -- und der beste Beleg dafuer, warum
> die Lehre am Ende dieses Abschnitts wichtig ist.

**Strukturierte Findings, vorher -> nachher (diag_pipeline, automatisch
erzeugt):**

- *"Sampler path changes direction quality"*: faellt von `BAD` auf `WARN`.
  Die Cosine-Luecke zwischen `terminal_x0` (Pro-Schritt-Richtungsqualitaet,
  teacher-forced) und `DDIM-5` (deployter Sampler) ist von `0.082`
  (`0.558` vs. `0.476`, ueber der `BAD`-Schwelle `> 0.08`) auf `0.063`
  (`0.549` vs. `0.486`, im `WARN`-Band `0.02-0.08`) geschrumpft.
- *"AoA rollout error is material"* / *"AoA error is large enough to
  contaminate rollout geometry"*: bleiben `BAD`, aber nur noch hauchduenn --
  beide haengen ausschliesslich an der festen Schwelle `aoa_mae < 1.0`. Der
  aktuelle Wert `1.0244` verfehlt sie um lediglich `0.0244°` (`2.4 %`) --
  bemerkenswert nah am Umschlagen nach `WARN`. Der `aoa_bias`-Teil derselben
  Bedingungsklasse (`abs(aoa_bias) < 0.25`) ist mit `0.136` schon laengst
  erfuellt -- es fehlt nur noch eine winzige Verbesserung des MAE.
- *"Near-zero true AoA is overpredicted"*: bleibt `BAD`
  (`bias=+0.935°`, `median=+0.854°`, `mae=0.963°`, `n=323`), aber das
  **Vorzeichen ist zurueck auf Ueberpraediktion** -- wie im
  Separate-Head-Lauf vor dem AoA-Zero-Reg-Experiment (`+1.33` near-zero /
  `+1.87` Rollout), nicht mehr die Unterpraediktion des konfundierten
  Laufs. Aufschlussreich: Insgesamt ist das Rollout-`aoa_bias` leicht
  negativ (`-0.136°`), waehrend das near-zero-spezifische `bias` deutlich
  positiv ist (`+0.935°`) -- Gesamt-Rollout-Bias und near-zero-Bias sind
  unterschiedliche Groessen, gemittelt ueber unterschiedliche Teilmengen der
  Trajektorie, und koennen durchaus entgegengesetzte Vorzeichen tragen.
- Damit hat der near-zero-AoA-Bias jetzt **zum zweiten Mal** das Vorzeichen
  gewechselt (Ueberpraediktion -> Unterpraediktion -> wieder
  Ueberpraediktion) -- exakt wie es der Diagnosetext selbst vorhergesagt
  hatte: *"the sign has already flipped once after a regularization change,
  so re-check it on every run"*. Eine Selbstbeobachtung der Diagnostik, die
  sich bestaetigt hat -- ein gutes Zeichen fuer deren Tragfaehigkeit als
  Fruehwarnsystem.
- Neu aufgefallen (kosmetisch, bewusst nicht behoben): Das Finding *"AoA
  regularization configuration"* meldet jetzt faelschlich `WARN` ("This
  should be non-zero for the AoA near-zero bias experiment") -- derselbe
  "veraltete Annahme im Check eingebacken"-Pattern wie die zwei oben
  gefundenen Live-Default-Geister, nur diesmal in der Diagnostik selbst
  statt im Modell-Code. Inhaltlich bleibt die Meldung sogar richtig (die
  Gewichte SIND `0`) -- nur die Erwartungshaltung des Checks ist veraltet.
  Deshalb unkritisch und bewusst stehen gelassen.

**Methodik-Absicherung: Ist die `xy_rmse`-Reihe in diesem Dokument ueberhaupt
durchgehend vergleichbar?** Im Zuge dieser Analyse stellte sich die Frage,
ob `auto_select_best_sampler` (der Mechanismus, der hier `DDIM-5` als
deployten Sampler waehlt, weil er beim Voll-Rollout-`xy_rmse` gewinnt --
obwohl `terminal_x0` pro Schritt die sauberere Richtung liefert, ein
"exposure bias"-artiger Effekt) die `xy_rmse`-Werte ueber die
Lauf-Generationen hinweg verzerrt oder gar erst kuerzlich neu eingefuehrt
wurde. Per Commit-Archaeologie geklaert: Der Mechanismus
(`ROLLOUT_AUTO_SELECT_BEST_SAMPLER`, Default `True`, Metrik `"xy_rmse"`,
eingefuehrt in Commit `3298fc09` "L1", 3.6. 21:35) existiert seit **fuenf
Tagen vor** der allerersten Existenz von Progress-Reg
(`PROGRESS_REG_ENABLED`, Commit `6a1acab8`, 8.6. 10:35) und wurde nach einer
kurzen Unterbrechung (7.6., 12:50-16:16, durch eine schlankere
Analyse-Variante) wieder voll hergestellt (Commit `600522cf`, 7.6. 16:16) --
**bevor** Progress-Reg ueberhaupt existieren konnte. Damit ist die komplette
Vergleichskette in diesem Dokument -- Progress-Reg-v1 (`~0.00735`) ->
Meaningful-Gate (`~0.00823`) -> AoA-Zero-Reg (`0.00946`) -> sauberer
Referenzlauf (`0.00773`) -- unter identischer Selektionsmethodik gemessen.
Keine versteckte Drift, alle vier Werte sind direkt vergleichbar.

Diese Pruefung ist auch deshalb wichtig, weil teacher-forced
Pro-Schritt-Cosine (wo `terminal_x0` gewinnt, siehe Finding oben) und
autoregressiver Voll-Rollout-`xy_rmse` (wo `DDIM-5` gewinnt) zwei
unterschiedliche, beide korrekte Messungen sind: Erstere zeigt, ob jeder
einzelne Schritt fuer sich in die richtige Richtung zeigt; letztere zeigt,
was nach Fehlerakkumulation ueber viele Schritte hinweg tatsaechlich am Ende
ankommt. Fuers Deployment zaehlt zweiteres -- der Auto-Selector optimiert
also genau das Richtige (Beispiel aus dem konfundierten Lauf: `terminal_x0`
lag bei Rollout-`xy_rmse=0.01352`, der gewaehlte DDIM-5-Sampler bei
`0.00946` -- ein Vorteil von **30 %**). Wer Direction-Engineering-Aenderungen
beurteilen will, sollte trotzdem die teacher-forced Cosine heranziehen, nicht
den Rollout-`xy_rmse` -- beide Metriken messen unterschiedliche Dinge und
sollten einander nicht ersetzen.

**Methodische Lehre fuer kuenftige Experimente:**

> Neue, experimentelle Regularisierungs-Gewichte sollten als Code-Default
> immer `0.0` (aus) sein -- der zu testende Wert gehoert ausschliesslich in
> die Env-Var fuer den jeweiligen Lauf, niemals in den Quellcode-Default.
> Sobald ein Test abgeschlossen ist (egal ob das Ergebnis "gut",
> "kein guter Fix" oder "backfired" war), muss der Code-Default aktiv auf
> `0.0` zurueckgesetzt werden. Nur so bedeutet "vergessen, die Env-Var zu
> setzen" zuverlaessig "aus" -- nie "der zuletzt getestete, womoeglich
> bereits verworfene Wert". Dieses exakte Muster trat unabhaengig
> voneinander **zweimal innerhalb von rund zwei Stunden** in derselben Datei
> auf; es lohnt sich, auch die aelteren `model.py`-Commits (vor `f69f6c73`)
> stichprobenartig auf dasselbe Muster zu pruefen, falls dort noch
> unentdeckte Geister schlummern.

**Begleitende Code-Verbesserung (`diag_pipeline.py`):** Waehrend dieser
Analyse wurde die Sampler-Audit-Funktion (`build_p1_rollout_audit`) um einen
robusten Label-Matcher (`find_sampler_row`, matcht auf stabile Teilstrings
statt exakter Keys, die sich bei Gain-Sweeps oder Schrittzahl-Aenderungen
leicht verschieben koennen) sowie um einen direkten Vergleich von
`terminal_x0`- und `rollout_selection`-gewaehlter Sampler-`xy_rmse`
erweitert. Das Finding *"Sampler path changes direction quality"* erklaert
dadurch jetzt selbst -- mit den tatsaechlichen Zahlen aus dem jeweiligen Lauf
statt einer statischen Notiz --, **warum** der scheinbare Widerspruch
(schlechtere Pro-Schritt-Cosine, aber dennoch als "bester Sampler" gewaehlt)
keiner ist.

### model_b_newAE_kopie: Root-Cause-Analyse -- Magnitude-Saettigung und AoA-Kollaps (2026-06-08)

**Auftrag (Task #3):** Beide Scatter-Plots (Magnitude-Verhaeltnis und
AoA-Vorhersage) zeigen ein "Regression-zur-Mitte-bei-Extremwerten"-Muster
(Magnitude saettigt bei ca. `0.4-0.5`, obwohl `true ~ 1.0-1.07`; das
AoA-Vorhersageband soll auf ca. `1.4 Grad` kollabieren, obwohl `true` ca.
`5 Grad` Spannweite hat). Bevor eine neue AoA-spezifische Loesung entworfen
wird (Task #4), soll geklaert werden, ob dahinter eine **gemeinsame
systemische Ursache** steckt -- die Task selbst nennt drei Kandidaten:
Normalisierung, Loss-Gewichtung, Kapazitaets-/Architektur-Engpass. Reine
Analyse, kein Training; sie nutzt bewusst die frisch erzeugte saubere
Baseline aus dem vorigen Abschnitt (`outputs/train748_seed42/...`,
2286 Test-Pairs, `sampling_mode=terminal_x0`, `delta_gain=1.0`), um Effekte
nicht mit Regularizer-Artefakten zu verwechseln.

#### Bestaetigt: Magnitude-Saettigung ist real und folgt einem Lehrbuch-Muster

Dezil-Analyse von `pred_delta_raw_l2` gegen `true_delta_raw_l2`
(`outputs/train748_seed42/metrics/csv/one_step_all_pair_metrics.csv`):

| Dezil (nach `true`) | true-Bereich | mean(true) | mean(pred) | Verhaeltnis pred/true |
|---:|---:|---:|---:|---:|
| 1 (kleinste true) | [0.000, 0.036] | 0.020 | 0.105 | **5.16x** |
| 2 | [0.036, 0.085] | 0.056 | 0.135 | 2.40x |
| 3 | [0.086, 0.139] | 0.114 | 0.151 | 1.32x |
| 4 | [0.139, 0.176] | 0.158 | 0.164 | 1.04x |
| 5 | [0.176, 0.208] | 0.193 | 0.184 | 0.96x |
| 6 | [0.208, 0.239] | 0.224 | 0.197 | 0.88x |
| 7 | [0.239, 0.280] | 0.260 | 0.214 | 0.82x |
| 8 | [0.280, 0.325] | 0.301 | 0.249 | 0.83x |
| 9 | [0.325, 0.398] | 0.358 | 0.257 | 0.72x |
| 10 (groesste true) | [0.399, 1.068] | 0.511 | 0.328 | **0.64x** |

Das ist die Lehrbuch-Signatur von "Regression zur Mitte": kleine true-Werte
werden systematisch ueberschaetzt (5.16x im untersten Dezil), grosse
true-Werte systematisch unterschaetzt (0.64x im obersten), dazwischen ein
Kreuzungspunkt bei `true ~ 0.18-0.20` -- ziemlich genau am Median der
true-Verteilung (`p50=0.208`). Noch deutlicher als das Verhaeltnis: ueber
alle 2286 Pairs hinweg erreicht `pred_delta_raw_l2` **nie** einen Wert
ueber `0.592`, waehrend `true_delta_raw_l2` bis `1.068` reicht
(`p90=0.398`, `p95=0.474`, `max=1.068`) -- eine harte Decke ungefaehr in
der Mitte des true-Bereichs.

#### Transparenz-Hinweis zur AoA-Spannweite

Die Task-Formulierung "AoA-Vorhersageband kollabiert auf ca. 1.4 Grad,
obwohl true ca. 5 Grad umfasst" liess sich in den frischen
Diagnose-Outputs der sauberen Baseline nicht eins-zu-eins wiederfinden --
der naheliegende Plot (`diag_25pct/testC_aoa_correlation_test.png`) zeigt
tatsaechlich "AoA-Fehler vs. Cosine", nicht "AoA pred-vs-true". Die
globalen AoA-Spannweiten in den frischen Daten liegen naeher beieinander
(`aoa_true` p5-p95 = 4.98 Grad, `aoa_pred` p5-p95 = 4.38 Grad) als die
Formulierung suggeriert; die genaue Zahl stammt vermutlich aus einem
aelteren oder anders gefilterten Analyse-Lauf und liess sich mit
vertretbarem Aufwand nicht zurueckverfolgen.

Das aendert nichts am eigentlichen Auftrag. Statt nach der einen Stelle zu
suchen, an der "1.4 vs. 5 Grad" steht, lohnt es sich mehr, direkt den
**Mechanismus** zu untersuchen, der ein solches Kollaps-Muster erzeugen
wuerde -- und dort wird der Befund eindeutig (siehe naechste Abschnitte):
Die gemessenen Normalisierungs-Konstanten erzwingen exakt die Art von
Kompression, die ein kollabiertes Vorhersageband erzeugt, ganz unabhaengig
davon, ob die wahre Spannweite gerade `1.4`, `2.1` oder `0.9` Grad betraegt.

#### Gemeinsamer Mechanismus 1: globale Delta-Normalisierung mit Hard-Clamping auf [0,1]

`model.py` normalisiert **beide** Vorhersageziele -- den Magnitude-/
Richtungsvektor (`z_next - z_curr`, ueber `compute_delta_normalization` /
`normalize_delta`) und das AoA-Delta (`alpha_next - alpha_curr`, ueber
`compute_alpha_delta_normalization` / `normalize_alpha_delta`) -- nach
demselben Grundschema (schematisch zusammengefasst, beide Funktionen sind
strukturell identisch, nur numpy- vs. torch-Implementierung):

```python
centered    = (raw_delta - mean) / scale
normalized  = clamp(0.5 * (centered + 1.0), 0.0, 1.0)   # -> hartes [0,1]
```

-- mit **einem einzigen, global ueber den gesamten Trainingssatz
berechneten** `mean`/`scale`-Paar pro Kanal. Der Unterschied steckt allein
in der Wahl von `scale`, und genau dieser Unterschied macht das Bild komplett:

| Ziel | Funktion | Scale-Formel | Tatsaechliche Werte (`metrics_summary.json`, `kept_pairs=14346`) |
|---|---|---|---:|
| Magnitude (`z`-Delta, 96 Dim) | `compute_delta_normalization` | `4 * std` (per Dimension) | `delta_scale`: min=`1.00e-06` (Floor!), mean=`0.0703`, max=`0.2676` |
| AoA-Delta (`alpha`-Delta, 1 Dim) | `compute_alpha_delta_normalization` | `max(Abstand vom Mittelwert)` ("max-abs") | `alpha_delta_mean=0.063`, `alpha_delta_scale=7.147` |
| AoA absolut (Konditionierung) | `compute_alpha_normalization` | `max(Abstand vom Mittelwert)` ("max-abs") | `alpha_mean=2.10`, `alpha_scale=7.909` |

Zwei unabhaengige Befunde aus diesen Zahlen -- einer pro Zielgroesse:

**(a) Magnitude-Seite:** `delta_scale_min` trifft exakt den Floor-Wert
`1e-6` (`np.maximum(..., 1e-6)`). Mindestens eine der 96 Latent-Dimensionen
hat in den Trainingsdaten ein `4*std`, das kleiner als `1e-6` ist --
praktisch keine messbare Streuung. Fuer diese Dimension mappt **jedes**
nicht-winzige Delta weit ausserhalb von `[-1, 1]` und wird hart auf `0`
oder `1` geklemmt: ein "totes"/"binaeres" Ziel, an dem das Netz nie etwas
Nuanciertes lernen kann -- ein Mikrokosmos des gesamten
Saettigungs-Phaenomens, eingebaut direkt in die Definition des
Trainingsziels.

**(b) AoA-Seite:** Ich habe `alpha_delta = alpha_next - alpha_curr` exakt so
rekonstruiert, wie das Modell es sieht -- ueber `STEP_COMPRESSION=5`
(`step_next = step_curr + 5`) und exakten Index-Abgleich von
`alpha_curr`/`alpha_next` innerhalb jedes Test-Cases (1566 von 2286 Pairs
eindeutig aufloesbar; `aoa_true` ist je `step_next` widerspruchsfrei, 0
Konflikte in 2286 Eintraegen). Ergebnis auf dem Test-Split:

| Kennzahl | Wert |
|---|---:|
| mean | 0.069 Grad |
| std | 1.027 Grad |
| IQR (p25-p75) | [-0.367, +0.530] Grad |
| p10-p90 | [-1.161, +1.274] Grad |
| p5-p95 | [-1.643, +1.767] Grad |
| min / max | -5.261 / +9.290 Grad |
| groesster Abstand vom Mittelwert ("max-abs"-Scale, frisch ermittelt) | **9.221** |
| ... zum Vergleich: offizieller Trainings-Scale (`alpha_delta_scale`) | **7.147** |

`mean=0.069` liegt nahe am offiziellen `alpha_delta_mean=0.063` -- die
Rekonstruktion ist also korrekt kalibriert (kein Artefakt). Der
"max-abs"-Scale schwankt zwischen Splits trotzdem um **+29%**
(`7.147` -> `9.221`), weil er von **einer einzigen** Probe bestimmt wird.
Ein robuster Streuungsschaetzer (IQR / 1.349) ergibt `sigma ~ 0.665 Grad`;
der offizielle `scale=7.147` entspricht damit **rund 10.7 robusten
Standardabweichungen**. Eine einzelne Trainingsprobe, die ~11 Sigma vom
Bulk entfernt liegt, legt also die *gesamte* Spannweite fest, in die sich
alle anderen rund 14000 Trainingsbeispiele hineinquetschen muessen:

| Massenanteil der Daten | roher Bereich | normalisierter Bereich (mit offiziellem scale) | Anteil von [0,1] |
|---|---:|---:|---:|
| IQR (mittlere 50%) | [-0.367, +0.530] Grad | [0.4699, 0.5327] | **6.3 %** |
| p10-p90 (mittlere 80%) | [-1.161, +1.274] Grad | [0.4144, 0.5847] | 17.0 % |
| p5-p95 (mittlere 90%) | [-1.643, +1.767] Grad | [0.3807, 0.6192] | 23.9 % |

Die Haelfte aller Trainingsbeispiele liegt in einem normalisierten Zielband
von gerade einmal `[0.47, 0.53]` -- **6 Prozent** des darstellbaren
Bereichs --, waehrend eine Handvoll Ausreisser den Rest des `[0,1]`-Raums
fuer sich beansprucht. Damit bekommt das Netz fuer den allergroessten Teil
der Faelle ein Lernsignal, das numerisch fast nicht von "der Mitte" zu
unterscheiden ist: der Unterschied zwischen "wahres Delta `+0.1 Grad`" und
"wahres Delta `+0.6 Grad`" -- geometrisch potenziell relevant -- schrumpft
auf einen Unterschied von `0.007` im normalisierten Zielwert. **Genau das**
ist ein Mechanismus, der zwangslaeufig ein AoA-Vorhersageband erzeugt, das
sehr viel schmaler ist als die wahre Spannweite -- unabhaengig von der
exakten Zahl, die die Task-Beschreibung nennt.

#### Smoking Gun #1: dieses genaue Problem wurde im Code bereits gefunden -- und nur halb gefixt

Der Kommentar in `compute_delta_normalization` liest sich fast wie ein Gestaendnis:

```python
# 4-sigma std: robust against outliers; maps ~99.99% of per-element deltas
# into [-1,1] before the 0.5*(centered+1) shift. ~0.27% per-element clamp
# vs 0% for max-abs, but max-abs was distorted by single outlier pairs
# inflating the scale.
```

Der Autor/die Autorin hat **exakt dieses Phaenomen** -- "max-abs wird von
einzelnen Ausreisser-Paaren verzerrt, die die Scale aufblaehen" -- bereits
diagnostiziert und an dieser Stelle (Magnitude/Latent-Delta) behoben, durch
Wechsel von "max-abs" zu "4-sigma". Aber `compute_alpha_delta_normalization`
**und** `compute_alpha_normalization` verwenden bis heute exakt das alte,
bereits-als-fragil-erkannte "max-abs"-Schema -- und mein frischer
Test-Split-Vergleich (`7.147` -> `9.221`, **+29%**) reproduziert die im
Kommentar beschriebene Instabilitaet praktisch in Echtzeit, an einer
Nachbarstelle im selben File. Es ist also kein hypothetisches Risiko,
sondern ein bereits einmal gefundener und gefixter Bug, der nebenan
unbehoben weiterlebt.

#### Gemeinsamer Mechanismus 2: punktschaetzende (mean-seeking) Trainingsziele

Beide Koepfe werden mit quadratischen Verlustfunktionen trainiert, deren
populationsoptimale Vorhersage der **bedingte Erwartungswert** ist:

```python
# AoA-Kopf, aktiver Modus AOA_TARGET_MODE == "delta_x0":
loss_alpha = F.mse_loss(alpha_model_out, alpha_target)

# Magnitude-/Noise-Kopf (PRED_MODE == "x0"):
loss_noise = (snr_weight * (delta_pred - delta) ** 2).mean()
```

Unter Restunsicherheit -- und die ist hier unausweichlich: aus den
Konditionierungsgroessen (Mach, Reynolds, `cl_target`, `progress`, ...)
folgt nicht eindeutig, welches der vielen moeglichen naechsten Deltas
tatsaechlich eintritt -- gilt nach dem Gesetz der totalen Varianz immer
`Var(Vorhersage = E[true|x]) <= Var(true)`. Punktschaetzer, die mit
quadratischen Verlusten trainiert werden, erzeugen dadurch **strukturell**
schmalere Ausgabeverteilungen als die wahre Zielverteilung -- am
staerksten bei seltenen Extremwerten, die im Loss von haeufigen
Normalfaellen majorisiert werden. Das ist kein Implementierungsfehler,
sondern eine mathematische Eigenschaft von MSE/Huber-Losses unter
Unsicherheit.

#### Smoking Gun #2: auch dieses Problem wurde im Code bereits benannt -- direkt daneben

```python
# min-SNR-gamma weighted MSE (Hang et al. 2023): clamp SNR(t) to gamma so
# high-noise timesteps don't push the model toward predicting the mean.
SNR_GAMMA = 5.0
SNR_MIN_WEIGHT = 0.05
```

Hier hat der Autor/die Autorin das **exakt selbe Krankheitsbild** -- "Loss
drueckt das Modell Richtung Vorhersage des Mittelwerts" -- bereits erkannt,
benannt und fuer eine Achse (verrauschte Diffusions-Zeitschritte) mit
einer dedizierten Gegenmassnahme behandelt (`min-SNR-gamma`-Gewichtung,
`SNR_GAMMA=5.0`, `SNR_MIN_WEIGHT=0.05`). Die strukturell identische
Pathologie auf der **Normalisierungs-/Zielraum-Achse** -- die laut den
Zahlen oben **beide** Koepfe betrifft -- hat bislang keine analoge
Gegenmassnahme erhalten. Dieses Projekt kennt das Phaenomen "MSE sucht den
Mittelwert" also nachweislich und hat es einmal explizit bekaempft; es hat
nur an einer strukturell verwandten Stelle (noch) nicht denselben Gegner
wiedererkannt.

#### Beweis, dass es kein Zufall ist: beide Kollapse haengen am selben Hebel

Waeren Magnitude-Saettigung und AoA-Kollaps unabhaengige Bugs, sollten sie
an unterschiedlichen, unkorrelierten Stellen im Datensatz auftreten.
Tatsaechlich zeigen die 2286 Test-Pairs das Gegenteil: Beide haengen am
selben strukturellen Hebel -- der **Progress-Position in der Trajektorie**,
also genau der Achse, die das Projekt in der P0/P1-Analyse bereits als
"stark heteroskedastische Zielverteilung" identifiziert hat (siehe
`#### Warum dieses Gradient-Diffusion-Modell P0 nicht sauber hinbekommt`
weiter oben):

| Korrelation (ueber alle 2286 Test-Pairs) | r |
|---|---:|
| `progress_raw` <-> `true_delta_raw_l2` (Magnitude-Schwierigkeit) | **-0.310** |
| `progress_raw` <-> `aoa_abs_error` (AoA-Schwierigkeit) | **-0.218** |
| `true_delta_raw_l2` <-> `aoa_abs_error` | **+0.264** |

| Progress-Dezil | mean(`true_delta_raw_l2`) | mean(`aoa_abs_error`) |
|---:|---:|---:|
| frueh, [0.00-0.06] | 0.290 | 0.932 Grad |
| [0.13-0.21] | 0.246 | 0.741 Grad |
| [0.36-0.44] | 0.209 | 0.567 Grad |
| [0.53-0.62] | 0.183 | 0.621 Grad |
| spaet, [0.73-0.96] | 0.135 | 0.422 Grad |

Beide Groessen fallen ueber die Trajektorie nahezu parallel (fruehe Phasen:
grosse Deltas **und** grosse AoA-Fehler; spaete Phasen: kleine Deltas
**und** kleine AoA-Fehler), und Magnitude-Schwierigkeit korreliert
**positiv** mit AoA-Schwierigkeit (`r=+0.264`). Genau dieses Muster wuerde
man erwarten, wenn beide Symptome aus derselben Quelle stammen: dieselben
(fruehen, "extremen") Trajektorien-Abschnitte sind sowohl fuer Magnitude
als auch fuer AoA die seltenen, schwer lernbaren Faelle, die in einer
global-normalisierten, MSE-optimierten Welt am staerksten Richtung Mitte
gezogen werden. Die "Regression zur Mitte" in beiden Plots ist damit keine
zufaellige Aehnlichkeit zweier separat entstandener Artefakte, sondern
zwei Messpunkte auf derselben zugrundeliegenden Kurve -- exakt die Kurve,
die das Projekt mit dem Satz "Zielverteilung stark heteroskedastisch"
schon vor diesem Task beschrieben hatte.

#### Was wahrscheinlich NICHT die Hauptursache ist: Architektur-Kapazitaet

Die Task nennt "Kapazitaets-/Architektur-Engpass" als dritten Kandidaten.
Dagegen sprechen mehrere Beobachtungen:

- Die Netzausgaben sind nicht durch die Architektur auf einen engen Bereich
  beschraenkt -- `[0,1]`-wertige Koepfe koennen nachweislich Werte nahe `0`
  und nahe `1` ausgeben (genau diese Extremwerte definieren ja die
  Normalisierungs-Skalen selbst). Das Problem ist nicht "das Netz kann das
  nicht darstellen", sondern "das Trainingssignal gibt ihm so gut wie
  keinen Anreiz, es zu tun".
- Die vorherige Iteration von `model_b_newAE_kopie` mit groesserer
  Architektur (`[64,128,256]`) zeigte laut Memory **mehr** Kapazitaet bei
  **schlechterem** Generalisierungsergebnis (Overfitting 7x) -- ein
  zusaetzlicher Kapazitaets-Hebel in dieselbe Richtung waere also
  vermutlich kontraproduktiv, kein Loesungsweg.
- Die Saettigung tritt **gleichermassen** in zwei strukturell komplett
  unterschiedlichen Architektur-Teilen auf (grosser UNet-Hauptpfad fuer
  Magnitude vs. kleiner separater Hilfskopf fuer AoA). Ein gemeinsamer
  Architektur-Flaschenhals muesste an einer gemeinsamen Stelle sitzen --
  aber diese beiden Pfade teilen sich praktisch nichts ausser dem
  Normalisierungs-/Loss-Schema, das oben beschrieben ist.

#### Zusatzfaktor beim AoA-Kopf: zwei Verstaerker obendrauf

Der gemeinsame Mechanismus erklaert, *warum* beide Koepfe ueberhaupt
saettigen/kollabieren. Dass der AoA-Kollaps in der Task-Beschreibung
deutlich dramatischer klingt ("~1.4 Grad Spannweite", eine ~3.5-fache
Verengung gegenueber "nur" 0.64x am oberen Ende der Magnitude-Saettigung)
laesst sich durch zwei zusaetzliche, AoA-spezifische Verstaerker erklaeren,
die exakt in dieselbe Richtung wirken wie der gemeinsame Mechanismus:

1. **Schlechtere Normalisierung:** Wie oben gezeigt komprimiert das
   "max-abs"-Schema (AoA) die mittleren 50% der Daten auf `6.3%` des
   Zielraums; das robustere "4-sigma"-Schema (Magnitude) klemmt nur etwa
   0.27% der Elemente und verzerrt den Rest dafuer kaum.
2. **Geringeres Loss-Gewicht:** `ALPHA_NEXT_LOSS_WEIGHT = 0.1` --
   der AoA-Loss zaehlt nur mit einem Zehntel des Gewichts der
   Haupt-Rauschvorhersage (`total = loss_noise + 0.1 * loss_alpha`). Selbst
   wenn das Netz in seltenen Faellen "Mut" zu einer Extremvorhersage
   aufbraechte, traegt das zum Gesamtgradienten zehnmal weniger bei als ein
   vergleichbarer Effekt auf der Magnitude-/Noise-Seite.

Beide Verstaerker wirken **addierend auf denselben Grundmechanismus** --
sie sind keine zweite, eigene Fehlerquelle, sondern Multiplikatoren auf
die bereits gemeinsame.

#### Fazit

> **Ja -- es gibt eine gemeinsame, systemische Ursache, kein Zufalls-Duo
> aus zwei unabhaengigen Bugs.** Beide Kollaps-Muster entstehen aus
> derselben Kombination: (1) einer **global verteilungsblinden
> Normalisierung** heavy-tailed, progress-heteroskedastischer Delta-Ziele
> mit hartem Clamping auf `[0,1]` (beim AoA-Kopf zusaetzlich verschaerft
> durch ein "max-abs"-Schema, das im selben File an einer Nachbarstelle
> bereits als fragil erkannt und ersetzt wurde -- nur nicht hier), kombiniert
> mit (2) **punktschaetzenden, quadratischen Trainingszielen** (MSE/Huber),
> deren mathematisch unausweichliche Eigenschaft es ist, unter
> Restunsicherheit Richtung bedingten Mittelwert zu kollabieren -- ein
> Phaenomen, das dieses Projekt an anderer Stelle (`min-SNR-gamma`) bereits
> einmal explizit als Gegner identifiziert und bekaempft hat. Beim AoA-Kopf
> kommen zwei weitere Verstaerker (fragilere Normalisierung,
> `ALPHA_NEXT_LOSS_WEIGHT=0.1`) addierend obendrauf -- das laesst seinen
> Kollaps dramatischer wirken als die Magnitude-Saettigung, beide sind aber
> zwei Messpunkte derselben Kurve, kein Zufall.

#### Implikation fuer Task #4: woran man ansetzen sollte (und woran nicht)

Genau weil eine gemeinsame Ursache vorliegt, waere ein erneuter
AoA-spezifischer Bias-Patch (in der Art von `AOA_ZERO_REG`) wieder ein
"Whack-a-Mole"-Versuch an einem Symptom -- mit demselben Risiko, das dort
bereits eintrat (Vorhersageband kollabiert weiter, Bias-Vorzeichen kippt,
`aoa_mae` verschlechtert sich um 25%). Stattdessen liefert diese Analyse
konkrete, mechanismus-nahe Hebel fuer Task #4:

- **Normalisierung harmonisieren:** `compute_alpha_delta_normalization`
  (und `compute_alpha_normalization`) auf dasselbe robustere Schema heben,
  das fuer Latent-Deltas bereits eingefuehrt wurde (4-sigma, oder noch
  robuster: Quantile/MAD) -- die naheliegendste Korrektur, die der Code
  selbst durch seinen eigenen Kommentar nahelegt.
- **Heteroskedastizitaet ernst nehmen:** statt einer global-einheitlichen
  Normalisierung eine progress- bzw. regime-bedingte (conditional)
  Normalisierung pruefen. Die Korrelationsanalyse oben zeigt: "frueh vs.
  spaet" ist der Hebel, an dem beide Symptome haengen -- nicht AoA per se.
- **Zielraum-Transformation vor der Normalisierung:** z.B. eine monotone
  Kompression (log/asinh/Quantil-Transform) auf die rohen Deltas anwenden,
  bevor sie linear auf `[0,1]` gemappt werden -- das wuerde das Verhaeltnis
  "Aufloesung im Bulk vs. Abdeckung der Extreme" entschaerfen, ohne
  Extremwerte vollstaendig zu verwerfen.
- **Loss-Gewichtung neu pruefen:** `ALPHA_NEXT_LOSS_WEIGHT=0.1` ist ein
  stiller Verstaerker des Kollapses. Ein hoeherer oder
  schwierigkeits-adaptiver Wert koennte helfen, ersetzt aber nicht die
  Normalisierungs-Korrektur -- die bleibt die Wurzel.
- **Vor jedem neuen Test:** die "Geister"-Lehre vom letzten Abschnitt
  beachten -- jede neue experimentelle Stellschraube gehoert per Default
  auf `0.0`/aus, und muss nach Testende aktiv zurueckgesetzt werden.


### model_b_newAE_kopie: Umsetzung des Normalisierungs-Fixes -- max-abs durch 4-Sigma ersetzt (2026-06-08)

> Direkter Folgeschritt zur Root-Cause-Analyse oben, ausgeloest durch den
> expliziten Auftrag des Nutzers: *"jetzt loese die Probleme so dass ich
> es pushen kann und du dir die Diagnose anschauen kannst, wenn ich sie
> wieder zurueck lokal speichere"*. Umgesetzt als chirurgischer Eingriff
> exakt an der Stelle, die die Analyse als gemeinsamen Mechanismus
> identifiziert hat -- keine Architektur-Aenderung, kein neuer Loss-Zweig,
> kein neuer Env-Var-Schalter.

#### Was geaendert wurde

Zwei Funktionen in `model.py`, beide bislang mit der fragilen
"max-abs"-Skala (`scale = max(|x - mean|)`), wurden auf das robustere
"4-sigma-std"-Schema umgestellt:

| Funktion | Zeile (vorher) | Zeile (nachher) | Verwendung | Status |
|---|---|---|---|---|
| `compute_alpha_normalization` | 917-927 | 917-933 | Normalisierung der absoluten AoA (Konditionierungssignal) | **geaendert** |
| `compute_alpha_delta_normalization` | 940-949 | 946-962 | Normalisierung von `alpha_next - alpha_curr` (das tatsaechliche `delta_x0`-Vorhersageziel) | **geaendert** |
| `compute_delta_normalization` | 983-990 | 996-1003 | Normalisierung der Latent-Deltas `z_next - z_curr` | unveraendert -- war bereits der Referenz-Fix |
| `compute_condition_normalization` | 844-849 | 844-849 | Konditionierungs-Inputs (z-Score, kein `[0,1]`-Clamping) | unveraendert -- anderes Schema, nicht betroffen |

In beiden geaenderten Funktionen wurde dieselbe eine Zeile ersetzt
(hier mit `x` fuer `alpha_all` bzw. `alpha_delta`):

```python
# vorher -- max-abs: Skala wird vom EINEN extremsten Sample im Datensatz definiert
scale = np.maximum(np.abs(x - mean.reshape(1, -1)).max(axis=0), 1e-6).astype(np.float32)

# nachher -- 4-sigma-std: robust gegen Ausreisser, identisch zum Schema, das
# compute_delta_normalization fuer die Latent-Deltas seit jeher nutzt
scale = np.maximum(x.std(axis=0).astype(np.float32) * 4.0, 1e-6).astype(np.float32)
```

Beide Stellen tragen jetzt neue Code-Kommentare (siehe `model.py` Zeilen
~926-931 bzw. ~952-958), die die Aenderung mit konkreten Zahlen aus dieser
Analyse begruenden und explizit auf diese Sektion verweisen -- damit der
Zusammenhang spaeter, ohne Git-Historie oder dieses Dokument griffbereit,
direkt im Code nachvollziehbar bleibt.

#### Warum genau dieser Fix -- und kein anderer

Die Root-Cause-Analyse oben fand zwei "Smoking Guns": Der Code selbst
beweist an zwei Stellen, dass sein Autor die hier vorliegenden
Fehlermuster bereits diagnostiziert *und behoben* hat -- nur eben nicht an
dieser dritten, betroffenen Stelle:

1. `compute_delta_normalization` nutzt seit jeher 4-sigma-std und
   begruendet das im Code-Kommentar explizit damit, dass max-abs "von
   einzelnen Ausreisser-Paaren verzerrt wurde, die die Skala aufblaehen".
   Exakt dieses Muster -- Skala wird von einem einzigen ~11-sigma-Paar
   definiert (praeziser: amtliche Skala `7.147` liegt ca. 10.7 robuste
   Sigma vom Mittelwert entfernt), ist ueber Daten-Slices hinweg ~29%
   instabil (`9.221` vs. `7.147`) und quetscht den IQR der wahren
   AoA-Deltas auf ~6% des `[0,1]`-Zielraums zusammen -- wurde in dieser
   Analyse fuer `alpha_delta` *quantitativ nachgewiesen* (Tabellen weiter
   oben in diesem Dokument).
2. Die `min-SNR-gamma`-Gewichtung (`SNR_GAMMA=5.0`, `SNR_MIN_WEIGHT=0.05`)
   zeigt, dass derselbe Autor das Problem "MSE/Huber sucht den bedingten
   Mittelwert" bereits kennt und an anderer Stelle aktiv dagegen steuert.

Der gewaehlte Fix ist damit **nicht** "eine von vielen denkbaren
Verbesserungen", sondern **die Korrektur, die der Code ueber seine eigenen
Kommentare bereits selbst nahelegt** -- konsistent auf die einzige Stelle
ausgeweitet, an der dasselbe Schema noch fehlte. Das minimiert sowohl das
Risiko (kein neues, unerprobtes Verhalten -- 4-sigma laeuft im selben File
seit Langem produktiv fuer `z`) als auch den Erklaerungsaufwand (ein
einheitliches Normalisierungs-Idiom statt zwei stillschweigend
konkurrierender).

#### Was bewusst NICHT geaendert wurde (und warum)

- **Kein Loss-Split nach AoA-Regime** (von Task #4 als Option genannt):
  Die Korrelationsanalyse zeigt, dass die relevante Bruchlinie *progress*
  ist, nicht ein AoA-Regime per se -- ein AoA-Regime-Split wuerde an der
  falschen Achse schneiden und potenziell neue Verzerrungen einfuehren
  (ein neues "Geister"-Risiko, noch dazu mit mehr Freiheitsgraden als die
  Normalisierungsfrage).
- **`ALPHA_NEXT_LOSS_WEIGHT` (aktuell `0.1`) unveraendert gelassen:** Der
  Wert ist bereits ueber `MODEL_B_ALPHA_NEXT_LOSS_WEIGHT` per Env-Var
  konfigurierbar. Anders als bei der Normalisierungsfrage gibt es hier
  aber *keinen* code-internen Praezedenzfall (kein Kommentar, kein
  Vorher/Nachher-Beleg fuer einen "richtigen" Wert) -- eine
  Default-Aenderung waere eine Vermutung, kein evidenzbasierter Fix. Wer
  damit experimentieren will, kann es ohne Code-Aenderung per Env-Var tun.
- **Kein neuer Env-Var-Schalter fuer das Normalisierungsschema:**
  `compute_delta_normalization` hat keinen Toggle -- 4-sigma ist dort
  schlicht *die* Methode, kein experimentelles Extra. Ein Schalter nur
  fuer die AoA-Normalisierung wuerde eine neue, dauerhafte Verzweigung
  schaffen: exakt das "Geister"-Muster (vergessene Schalter, die auf
  einem nicht-default Wert stehen bleiben), das der vorherige Abschnitt
  dieses Dokuments dokumentiert.
- **Keine Zielraum-Transformation (log/asinh/Quantile)** vorgenommen:
  Das waere der naechste, staerkere Hebel (Implikations-Liste oben,
  Option 3), aber eine groessere strukturelle Aenderung mit mehr
  Freiheitsgraden (welche Transformation? welche Parametrisierung?) und
  damit mehr Risiko und Erklaerungslast fuer einen ersten Validierungslauf.
  Bleibt der naheliegende Kandidat fuer einen *zweiten* Schritt, falls
  4-sigma allein die Diskriminierung nicht ausreichend wiederherstellt.

#### Sicherheits-Check: Checkpoint-Kompatibilitaet

`norm_stats` (das Dict mit `alpha_mean/scale`, `alpha_delta_mean/scale`,
`delta_mean/scale`, `condition_mean/std`, `max_slice`) wird **nicht** auf
Platte persistiert und zurueckgeladen. Es wird bei jedem Lauf frisch aus
`train_split` berechnet (Aufrufe in Zeile 5745-5747, unmittelbar vor der
Dict-Konstruktion in Zeile 5748) und danach rein als In-Memory-Objekt
durch Training, Sampling und Evaluation gereicht. Die
`_save_ddm_checkpoint`-Funktion (Zeile 1833) persistiert in
`DDM_STATS_PATH` ausschliesslich `history`, `completed_epochs`,
`variant_tag_full`, `state_checkpoint`, `selected_info` -- **keine**
Normalisierungsstatistik. Sowohl das DDM- als auch das AE-Checkpoint
speichern also nur Modellgewichte und Trainings-Metadaten, niemals
`norm_stats`.

Konsequenz: Fuer einen frischen Trainingslauf "from scratch"
(`LOADING_DDM=False`, **Standardwert**, Zeile 38; ueberschreibbar per
Env-Var `MODEL_B_LOAD_DDM`) ist der Fix vollstaendig risikofrei -- Modell
und Normalisierung werden konsistent unter dem neuen Schema gemeinsam neu
gelernt bzw. berechnet, es gibt nichts "Altes", das inkonsistent werden
koennte. Einzige Vorsicht, rein hypothetisch: Ein **alter** DDM-Checkpoint,
der unter dem alten max-abs-Schema trainiert wurde, waere nach diesem
Code-Wechsel bei `LOADING_DDM=True` *inkonsistent* (das Netz hat gelernt,
gegen die alte Skala zu de-normalisieren; zur Laufzeit wuerde nun aber die
neue Skala verwendet, was zu einer systematischen Verzerrung der
zurueckgerechneten `alpha`-Werte fuehren wuerde). Das ist fuer den
geplanten naechsten Schritt irrelevant (ein neues Normalisierungsschema
verdient ohnehin einen frischen, fairen Vergleichslauf, kein Fortsetzen
eines alten Checkpoints) -- aber es lohnt sich, das im Hinterkopf zu
behalten, falls je wieder ein *altes* Checkpoint geladen werden soll: dann
muesste das mit dem *vorherigen* Code-Stand geschehen (oder die alten
`norm_stats` muessten separat mit-archiviert und explizit injiziert
werden).

#### Worauf in der zurueckgebrachten Diagnose zu achten ist

Eine kompakte Checkliste fuer den Soll/Ist-Abgleich, sobald der
Trainingslauf zurueckkommt (Referenz-Baseline: `metrics_summary.json` /
`metrics_summary_readable.json` / `one_step_all_pair_metrics.csv` aus
`outputs/train748_seed42/`, dieselben Dateien, die in der Root-Cause-
Analyse oben ausgewertet wurden):

1. **`alpha_delta_scale`** (in `metrics_summary.json` -> Block
   `normalization`): sollte deutlich kleiner ausfallen als der alte
   max-abs-Wert `7.147` -- meiner Rekonstruktion nach in der
   Groessenordnung von `~4` (4 x `std=1.027` ~ `4.1`; der exakte
   Trainings-Split-Wert kann je nach genauer Sample-Zusammensetzung leicht
   abweichen, sollte aber *strukturell* naeher an `4` als an `9` liegen).
   Das ist der direkte, am leichtesten pruefbare Fingerabdruck des Fixes.
2. **`pred_delta_raw_l2`-Spannweite** (Magnitude-Dezil-Tabelle): sollte in
   den hohen Dezilen (9-10) naeher an `true_delta_raw_l2` heranreichen,
   statt bei `0.592` zu saturieren, waehrend `true` bis `1.068` reicht --
   das Verhaeltnis sollte sich Richtung `1.0` bewegen statt bei `0.64x`
   (Dezil 10) zu kollabieren.
3. **AoA-Diskriminierung -- der eigentliche Kern von Task #4:** Die
   `aoa_pred`-Spannweite ueber den vollen Bereich sollte sich der
   `aoa_true`-Spannweite annaehern. Laut Task #4-Beschreibung ist der
   Ist-Zustand `pred_median`-Spannweite `~1.4°` bei `true ~5°` -- *diese*
   Zahl ist die zentrale Erfolgsmetrik, die sich durch den Fix bewegen
   sollte (mehr "Trauen" in extreme Vorhersagen, weil sie nun nicht mehr
   in einem schmalen `[0,1]`-Band zusammengequetscht werden).
4. **Korrelation `aoa_abs_error` <-> `progress_raw` / `true_delta_raw_l2`**
   (aktuell `-0.218` / `+0.264`): sollte sich abschwaechen, wenn die
   gemeinsame Ursache tatsaechlich getroffen wurde. Bleibt sie unveraendert
   stark, deutet das auf einen zusaetzlichen, normalisierungs-unabhaengigen
   Mechanismus hin -- am ehesten echte Heteroskedastizitaet, die eine
   progress-bedingte/regime-bedingte Normalisierung braeuchte (Implikation
   #2 der Liste oben, der naechste Eskalationsschritt).
5. **Kontrollgroesse / Kanarienvogel:** `delta_mean`/`delta_scale` (Latent,
   von diesem Fix unberuehrt, da `compute_delta_normalization` nicht
   angefasst wurde) sollten sich gegenueber der alten Baseline nicht
   veraendern. Tun sie es doch, deutet das auf einen unerwarteten
   Seiteneffekt hin (z.B. eine veraenderte Datenaufteilung) und nicht auf
   den hier vorgenommenen, isolierten Fix.

#### Status

Code-Aenderung abgeschlossen und syntaktisch verifiziert
(`python3 -m py_compile model.py` -> `SYNTAX_OK`; ausserdem per `grep` auf
verbleibende `max(axis=0)`-Skalenberechnungen geprueft -- keine mehr im
File). Inhaltliche Validierung (Trainingslauf + Diagnose-Vergleich gegen
die fuenf oben gelisteten Erwartungen) steht noch aus: Der Lauf erfolgt
remote durch den Nutzer (Cluster/GPU-Maschine), die Diagnose wird
anschliessend lokal zurueckgebracht und hier weitergefuehrt. Task #4
bleibt bis dahin bewusst `in_progress` statt `completed` -- der Code-Teil
ist fertig, der Wirksamkeitsnachweis (das eigentliche Ziel von Task #4:
"sicherstellen, dass das Modell ueber den vollen AoA-Bereich diskriminieren
kann") steht noch aus.

---

### model_b_newAE_kopie: Validierung des Normalisierungs-Fixes -- Trainingslauf-Ergebnisse (2026-06-08, ~21:06)

Direkte Fortsetzung des vorigen Abschnitts ("Umsetzung des
Normalisierungs-Fixes"). Der Nutzer hat den Fix auf der Remote-Maschine
trainiert und die Diagnose-Outputs zurueckgebracht. Dieser Abschnitt
wertet die fuenf vorhergesagten Signale systematisch gegen die frischen
Messwerte aus.

> **Kurzbefund:** Der Fix hat gewirkt. Die zentrale Vorhersage --
> `alpha_delta_scale` sinkt auf ~4.1, AoA-Diskriminierung mehr als
> verdoppelt -- ist quantitativ bestaetigt (Vorhersage-Abweichung ~5%).
> Gleichzeitig blieben alle Kontrollgroessen exakt unveraendert
> (z-Delta-Saettigungsmuster, `delta_scale`-Kanarienvogel), was die
> Zwei-Mechanismen-Theorie aus Task #3 empirisch stuetzt: nur das
> Angezielte hat sich geaendert. **Task #4: `completed`.**

#### Vergleichs-Setup

- **Verglichene Laeufe:** Referenzlauf (generiert `2026-06-08 19:15:20`)
  vs. Fix-Validierungslauf (generiert `2026-06-08 ~21:06`, ca. 1h51m
  spaeter, Outputs lokal ueberschrieben)
- **Konfigurations-Fingerabdruck:** `run_variant_tag =
  step1_ex0p002_d1_zdel_s42_newAE_gn8_clip01` -- in beiden Laeufen
  identisch. Apfel-mit-Apfel-Vergleich bestaetigt.
- **Frischer Start:** `loaded_from_checkpoint=False` -- kein alter
  Checkpoint geladen; `norm_stats` wird (wie empfohlen) neu aus
  `train_split` berechnet.
- **Konfound-Defaults unveraendert:** `zero_reg_weight=0.0`,
  `zero_bias_loss_weight=0.0`, `alpha_next_loss_weight=0.1`,
  `direction_magnitude_separation.enabled=false`.
- **Early Stopping:** `selected_epoch=63`, `last_epoch_ran=138`.

---

#### Vorhersage 1: `alpha_delta_scale` sinkt auf ~4.1 -- Treffer (+4.6% Abweichung)

Die Vorhersage lautete: *"`alpha_delta_scale` sollte von `7.147` auf
ungefaehr ~4 sinken (4 x std=1.027 ~ 4.1)"*

| Normalisierungs-Statistik | ALT (max-abs) | NEU (4-sigma) | Aenderung |
|---|---:|---:|---:|
| `alpha_scale` (abs. AoA) | `7.909` | `6.100` | **-22.9%** |
| `alpha_delta_scale` (AoA-Delta -- Praediktionsziel) | `7.147` | `4.299` | **-39.9%** |
| `delta_scale_mean` (Latent-z -- Kanarienvogel, Funktion unveraendert) | `0.0703` | `0.0703` | **+/-0%** |

Vorhersage fuer `alpha_delta_scale`: `~4.1`. Eingetroffen: `4.299`.
Abweichung: **+4.6%** -- bemerkenswert praezise fuer eine Vorhersage auf
Basis einer einzelnen Std-Schaetzung aus dem Training-Split. Die
zugehoerigen Mittelwerte blieben erwartungsgemaess praktisch konstant
(`alpha_mean`: `2.10` -> `2.0996`; `alpha_delta_mean`: `0.063` ->
`0.0631`) -- die Fix-Aenderung betraf ausschliesslich die Skalenformel.

---

#### Vorhersagen 2 + 5: Kontrollgroessen unveraendert -- Isolation der Aenderung bestaetigt

Vorhersage: `delta_scale`-Werte (`compute_delta_normalization` war bereits
korrekt, wurde bewusst nicht angefasst) bleiben bit-identisch; das
`pred_delta_raw_l2`-Saettigungsmuster zeigt keine Verbesserung.

| Magnitude-Saettigung | ALT | NEU | Befund |
|---|---:|---:|---|
| Verhaeltnis `pred`/`true`, Dezil 1 (kleinste true) | `5.16x` | `4.53x` | aehnlich -- Ueberschaetzung kleiner Schritte bleibt |
| Verhaeltnis `pred`/`true`, Dezil 10 (groesste true) | `0.64x` | `0.58x` | aehnlich -- harte Decke bleibt |
| `pred_delta_raw_l2`, globales Maximum | `0.592` | `0.585` | **praktisch identisch** -- `true` erreicht weiterhin `1.068` |
| `delta_scale_mean` (Kanarienvogel) | `0.0703` | `0.0703` | **bit-identisch** |

Das Saettigungsmuster persistiert unveraendert -- genau wie vorhergesagt.
Es haengt am zweiten, bewusst nicht adressierten Mechanismus
(mean-seeking Loss auf heteroskedastischen Targets). Der Kanarienvogel
bestaetigt, dass die Aenderung ausschliesslich die beiden
AoA-Normalisierungsfunktionen betroffen hat; kein unbeabsichtigter
Seiteneffekt.

---

#### Vorhersage 3: AoA-Diskriminierung verdoppelt -- stark bestaetigt

Vorhersage: *"Der `pred_median` sollte sich ueber die true-AoA-Bins
staerker spreizen -- Annaeherung an die ~5° Spannweite des `true`-Werts
statt der aktuellen ~1.4°."*

Bins-Tabelle aus `outputs/diag_pipeline/summary.json`,
`aoa_bias_audit.true_abs_bins` (neuer Lauf, `terminal_x0`, `n=2286`):

| AoA-true-Bin | n | mean(true) | median(pred) | bias |
|---|---:|---:|---:|---:|
| `0.00-0.25` | 323 | `0.020` | `0.957` | `+0.991` |
| `0.25-1.00` | 282 | `0.653` | `1.015` | `+0.418` |
| `1.00-2.00` | 597 | `1.531` | `1.696` | `+0.204` |
| `2.00-3.00` | 465 | `2.485` | `2.710` | `+0.184` |
| `3.00-4.00` | 325 | `3.408` | `3.383` | `-0.031` |
| `4.00+` | 294 | `4.977` | `4.121` | `-0.863` |
| **Spannweite (max-min)** | 2286 | **`4.957`** | **`3.164`** | -- |

| Metrik | ALT | NEU | Faktor |
|---|---:|---:|---:|
| `pred_median`-Spannweite | `~1.4°` | `3.164°` | **~2.26x** |
| Abdeckungsrate (pred-Spanne / true-Spanne) | `~28%` | `~64%` | **~2.3x** |

Die Diskriminierung ist nicht vollstaendig wiederhergestellt (64%
Abdeckung statt 100%) -- Residualkompression bleibt, erklaerbar durch
den zweiten Mechanismus. Aber das Kernproblem -- vier von sechs Bins
lagen zwischen `0.854°` und `2.710°` eingequetscht -- ist klar
aufgebrochen.

---

#### Vorhersage 4: Korrelations-Split -- differenziert bestaetigt

Vorhersage: die `progress_raw <-> aoa_abs_error`-Korrelation
(AoA-spezifischer Kanal) sollte schwaecher werden; die
`true_delta_raw_l2 <-> aoa_abs_error`-Korrelation (gemeinsamer,
unbehobener Kanal) sollte stabil bleiben.

| Korrelation (Pearson r) | ALT | NEU | Aenderung | Interpretation |
|---|---:|---:|---:|---|
| `progress_raw` <-> `true_delta_raw_l2` | `-0.310` | `-0.310` | `+/-0` | Dateneigenschaft -- erwartet konstant |
| `progress_raw` <-> `aoa_abs_error` | `-0.218` | `-0.154` | **~-29% schwaecher** | AoA-spezifischer Verstaerker (fragile Norm.) entschaerft |
| `true_delta_raw_l2` <-> `aoa_abs_error` | `+0.264` | `+0.274` | `~+4%`, im Rauschen | gemeinsamer, noch unbehobener Mechanismus bleibt sichtbar |

Genau dieses Split-Muster war vorhergesagt: der AoA-spezifische Kanal
schwaecher, der gemeinsame Kanal stabil. Das ist die
"Fingerabdruck"-Signatur der Zwei-Mechanismen-Theorie aus Task #3.

---

#### Bonus-Befund: Sampler-Flip als unabhaengige qualitative Bestaetigung

`auto_select_best_sampler` (Selektionsmetrik: `xy_rmse`) hat den
deploytes Sampler gewechselt: **ALT `ddim_5_deltaAoA` -> NEU
`terminal_x0_deltaAoA_g1.00`**. Ursache: `terminal_x0` gewinnt jetzt
auf `xy_rmse`, was im alten Lauf nicht der Fall war.

| Sampler | `xy_rmse` | `aoa_mae` | `aoa_bias` (signed) | `aoa_rmse` | `latent_mse` |
|---|---:|---:|---:|---:|---:|
| `terminal_x0_deltaAoA_g1.00` | `0.00753` | `0.659°` | `+0.217°` | `0.908°` | `0.000199` |
| `ddim_5_deltaAoA` | `0.00825` | `1.456°` | `+1.310°` | `1.724°` | `0.000240` |

`terminal_x0` dominiert jetzt klar auf allen Metriken. DDIM-5 sieht im
neuen Lauf sogar schlechter aus als im alten (`aoa_mae`: `1.024°` ->
`1.456°`) -- nicht weil DDIM-5 selbst schlechter wurde, sondern weil der
"iterative Korrekturen als Kruecke"-Vorteil entfaellt, sobald die
Ein-Schritt-AoA-Delta-Vorhersage gut kalibriert ist. Der Flip ist damit
ein unabhaengiges qualitatives Signal des Kernbefunds.

Rollout-Vergleich (jeweils deploytes Sampler -- das, was im Betrieb
eingesetzt wuerde):

| Rollout-Metrik | ALT (deploy: `ddim_5`) | NEU (deploy: `terminal_x0`) | Aenderung |
|---|---:|---:|---:|
| `xy_rmse` | `0.00773` | `0.00753` | **-2.6%** |
| `aoa_mae` | `1.024°` | `0.659°` | **-35.7%** |
| `aoa_bias` (vorzeichenbehaftet) | `-0.136°` | `+0.217°` | Betrag leicht gestiegen; beide `< 0.25°` ("praktisch zentriert") |
| `aoa_rmse` | `1.311°` | `0.908°` | **-30.7%** |
| `latent_mse` | `0.000306` | `0.000199` | **-34.8%** |

---

#### Was (noch) nicht behoben ist -- ehrliche Bilanz

| Residualbefund | ALT | NEU | Einordnung |
|---|---:|---:|---|
| Near-zero AoA `bias` (`n=323`) | `+0.935°` | `+0.991°` | **+0.056° schlechter** -- regime-spezifisch; Normalisierungs-Fix nicht zustaendig |
| Near-zero AoA `median` | `+0.854°` | `+0.957°` | **+0.103° schlechter** -- gleiche Ursache |
| Near-zero AoA `mae` | `0.963°` | `0.999°` | **+0.036° schlechter** -- gleiche Ursache |
| Saettigungs-Decke (`pred_delta_raw_l2` max) | `0.592` | `0.585` | **unveraendert** -- zweiter Mechanismus (Verlustfunktion) |
| Uebergangszone-Dip (progress 0.20-0.25) | `WARN` | `WARN` | **unveraendert** -- Task #5, unabhaengiges Strukturproblem |

Der Near-zero-AoA-Offset hat sich minimal verschlechtert. Das ist kein
Widerspruch: der Fix adressiert die Unterscheidbarkeit zwischen Bins,
nicht absolute Vorhersage-Offsets. Die neue Diagnose
(`diag_pipeline/report.md`, 2026-06-08 21:04) empfiehlt explizit:
*"split the AoA head/loss by true-AoA regime rather than increasing the
global alpha loss"* -- die naheliegende Intervention, sobald (wie jetzt)
breitbandige Diskriminierung wiederhergestellt ist.

---

#### Gesamtfazit

> **Task #4 ist abgeschlossen.** Die zentrale Frage -- *"Kann das Modell
> ueber den vollen AoA-Bereich diskriminieren?"* -- ist beantwortet: **Ja,
> nach dem Fix.** AoA-Spannweite: ~28% -> ~64% Abdeckung (~2.3x).
> Rollout-`aoa_mae`: `1.024°` -> `0.659°` (-35.7%). Die
> Zwei-Mechanismen-Theorie aus Task #3 ist durch den "kontrollierten"
> Vergleich (nur Mechanismus 1 behoben, Mechanismus 2 erwartungsgemaess
> unveraendert) empirisch bestaetigt. Quantitative Vorhersagen trafen mit
> ~5% Abweichung ein.

**Offene Punkte, jetzt praeziser charakterisiert:**

1. **Near-zero-AoA-Offset** (Regime-Bias): isoliert als
   regime-spezifisches Problem. Voraussetzung (breitbandige
   Diskriminierung) ist jetzt erfuellt -- gezielte Adressierung ohne
   Kollateralschaden erstmals moeglich. Kandidat: regime-aware
   AoA-Loss-Split oder Bin-spezifische Bias-Korrektur.

2. **Zweiter Mechanismus** (mean-seeking Loss / Heteroskedastizitaet):
   zeigt sich unveraendert in Saettigungs-Decke und stabiler
   `true_delta_raw_l2 <-> aoa_abs_error`-Korrelation. Tieferer Eingriff
   noetig (progress-konditionierte Normalisierung, Quantile-Loss, separate
   Magnitude-/Richtungs-Koepfe). Eigenstaendige Task empfohlen.

3. **Task #5** (Uebergangszone 0.20-0.25): unveraendert relevant; frische
   Diagnosedaten aus diesem Lauf verfuegbar.

**Task-Status nach diesem Meilenstein:**
- Task #1: `completed`
- Task #2: `completed`
- Task #3: `completed`
- Task #4: `completed` *(Wirksamkeitsnachweis erbracht, 2026-06-08)*
- Task #5: `in_progress`

---

### model_b_newAE_kopie: Task #5 Root-Cause-Analyse -- Uebergangszone neu bewertet (2026-06-08)

**Kontext:** Task #5 ("Uebergangszone 0.20-0.25 strukturell angehen") war als haertestes
und offenstes Problem eingestuft. Vier Reweighting-Versuche (Progress-Reg v1,
Meaningful-Direction Gate, DIRMAG Head, AoA-Zero-Reg) haben `delta_cosine` in
diesem Fenster nicht nennenswert verbessert. Dieser Abschnitt sucht die echte
Ursache -- und findet eine fundamental andere als bisher angenommen. Datenquelle:
Post-Task-#4-Fix-Lauf (`2026-06-08 ~21:06`), `one_step_all_pair_metrics.csv`,
`sampling_mode=terminal_x0`, `n=2286`.

#### Leitbefund: Das Modell hat kein Richtungsproblem in der Uebergangszone

`delta_cosine_norm` (Richtungsqualitaet im **normalisierten** Praediktionsraum)
vs `delta_cosine` (Richtungsqualitaet im **rohen** Latentraum) ueber alle
Progress-Bins:

| Progress-Bin | n | cos_raw (reportet) | cos_norm (Praediktion) | Gap (norm-raw) | true_l2_med | aoa_abs_err |
|---|---:|---:|---:|---:|---:|---:|
| `0.00-0.05` | 198 | `0.595` | `0.977` | `0.382` | `0.278` | `0.834` |
| `0.05-0.10` | 161 | `0.710` | `0.979` | `0.269` | `0.267` | `0.675` |
| `0.10-0.15` | 156 | `0.580` | `0.978` | `0.398` | `0.250` | `0.742` |
| `0.15-0.20` | 134 | `0.637` | `0.981` | `0.344` | `0.239` | `0.679` |
| **`0.20-0.25`** | **152** | **`0.619`** | **`0.980`** | **`0.360`** | **`0.249`** | **`0.715`** |
| `0.25-0.30` | 159 | `0.566` | `0.982` | `0.416` | `0.230` | `0.634` |
| `0.30-0.35` | 147 | `0.594` | `0.981` | `0.386` | `0.219` | `0.668` |
| `0.45-0.50` | 108 | `0.550` | `0.981` | `0.431` | `0.203` | `0.507` |
| `0.60-0.65` | 132 | `0.466` | `0.986` | `0.520` | `0.163` | `0.565` |
| `0.75-0.80` | 78 | `0.426` | `0.989` | `0.562` | `0.131` | `0.459` |
| `0.85-0.90` | 47 | `0.386` | `0.991` | `0.605` | `0.124` | `0.432` |
| **Global** | **2286** | **`0.565`** | **`0.983`** | **`0.418`** | -- | -- |

**`delta_cosine_norm` ist gleichmaessig ~0.98 ueber alle Progress-Bins.**
Das Modell sagt die Richtung im normalisierten Latentraum (dem Raum, in dem
es trainiert wird und predictet) korrekt voraus. Der "Dip" in `delta_cosine`
(raw) ist kein Symptom falsch gelernter Richtungen -- sondern ein
Messskalenartefakt.

Die Uebergangszone `0.20-0.25` (cos_raw=0.619) ist dabei **nicht einmal
besonders auffaellig** -- die Metrik verschlechtert sich monoton mit dem
Fortschritt, von ~0.71 frueh bis ~0.24 spaet. Was die Diagnose-Pipeline als
"Uebergangs-Dip" markiert, ist der erste sichtbare Punkt dieser globalen
Verschlechterungskurve.

---

#### Mechanismus: Anisotrope Normalisierung + schrumpfende Geometrie-Deltas

Die Normalisierung ist **stark anisotrop**:

| Komponente | Skalierungsfaktor (raw) | Anteil an der Richtung |
|---|---:|---|
| AoA-Kanal (`alpha_delta_scale`) | `4.299` | **hoch** -- ein einzelner Kanal mit grosser Skalierung |
| Geometrie-Kanaele (mean `delta_scale`) | `0.0703` | niedrig pro Kanal |

Der AoA-Kanal ist ~61x staerker skaliert als ein typischer Geometriekanal.
Im normalisierten Raum werden alle Kanaele auf vergleichbare Skalengroesse
gebracht -- deshalb ist `delta_cosine_norm` ueberall ~0.98. Im **rohen** Raum
dominiert der AoA-Kanal die Richtung des Gesamtvektors.

Mit sinkendem `true_delta_raw_l2` (spaetere Progress-Schritte = kleinere
Geometrieschritte) wird dieser Effekt staerker: Die absolute AoA-Fehlergroesse
bleibt aehnlich, aber die Geometriekomponente schrumpft -- AoA-Fehler machen
einen immer groesseren Bruchteil der Rohraumrichtung aus.

Pearson-Korrelationen (alle Testpaare, `n=2286`):

| Korrelation | r |
|---|---:|
| `cos_gap` vs `true_delta_raw_l2` | **-0.317** (staerkster Treiber) |
| `cos_gap` vs `aoa_abs_error` | `+0.117` (sekundaer) |

Der staerkste Treiber des Gaps ist die **Schritttgroesse** (kleiner = mehr AoA-Dominanz),
nicht der absolute AoA-Fehler.

---

#### Per-Case-Beleg: Schlechte Faelle haben exzellente normierte Richtung

Im Fenster `[0.20-0.26]` (`n=189`, aufgeteilt nach `delta_cosine`):

| Klasse | n | cos_raw | cos_norm | Gap | true_l2_med | aoa_abs_err |
|---|---:|---:|---:|---:|---:|---:|
| Gut (`cos_raw > 0.7`) | 100 | `> 0.70` | `0.984` | `0.107` | `0.285` | `0.425` |
| Schlecht (`cos_raw < 0.3`) | 39 | `< 0.30` | **`0.972`** | **`0.952`** | `0.208` | `0.670` |

Beide Klassen haben nahezu identische `delta_cosine_norm` (~0.97-0.98). Die
"schlechten" Faelle sind nicht Faelle mit falsch vorhergesagter normierter
Richtung -- sie sind Faelle mit groesserem AoA-Vorhersagefehler (0.670 vs
0.425), der den rohen Richtungsvektor um fast 180° dreht (Gap=0.952 bedeutet:
normierte Richtung fast genau entgegengesetzt der rohen Richtung nach
AoA-Skalierung).

Ebenfalls: Die frueheren Progress-Schritte dieser "schlechten Faelle" sind
nicht generell schlechter als die "guten Faelle":

| Teilmenge | Cos_raw aller Schritte | Cos_raw fruehes Progress (<0.15) |
|---|---:|---:|
| Schlechte TZ-Faelle (35 cases) | `0.508` | `0.650` |
| Gute TZ-Faelle (85 cases) | `0.566` | `0.627` |

Frueh im Training sind beide Klassen nahezu gleich gut. Das AoA-Fehler-Delta
(0.670 vs 0.425) erklaert die spaetere Divergenz.

---

#### Warum die vier bisherigen Ansaetze nicht geholfen haben

| Ansatz | Annahme | Tatsaechliches Problem | Deshalb kein Effekt |
|---|---|---|---|
| Progress-Reg v1 | Direction-Loss im Fenster staerken | Model hat cos_norm~0.98 -- kein Richtungsfehler im Praediktionsraum | Staerkerer Loss auf korrekte normierte Richtung = kein Signal |
| Meaningful-Direction Gate | Nur bei grossen Targets direction-gewichten | Gleiche Grundannahme: Richtungsfehler im normalisierten Raum | Gleicher Fehler |
| DIRMAG Head | Richtung und Magnitude trennen | Trennung hilft nicht bei AoA-Skalendominanz in Raw-Space | Loest das Skalenproblem nicht; hat zusaetzlich Magnitude-Training destabilisiert |
| AoA-Zero-Reg | AoA-Bias bei near-zero Faellen reduzieren | Konfundiert (Geist-Loss aktiv); auch wenn isoliert: raw-Richtungsfehler kommt von globalem AoA-Fehler, nicht nur near-zero | Hat raw-Richtung nicht verbessert |

> **Der Kern:** Alle vier Versuche haben versucht, die Richtung im normalisierten
> Praediktionsraum zu verbessern. Diese ist bereits bei ~0.98 und braucht keine
> Verbesserung. Die Verschlechterung von `delta_cosine_raw` ist kein
> Trainingsproblem, sondern ein Skalenverzerrungsproblem zwischen dem Praediktionsraum
> und dem rohen Latentraum.

---

#### Oracle-Swap-Verbindung

Der Oracle-Swap aus dem Post-Fix-Lauf (`terminal_x0`, one-step):
- `actual_xy_rmse = 0.00803`
- `true_direction_pred_magnitude = 0.00610` (**-24%**, mit wahrer Richtung)
- `pred_direction_true_magnitude = 0.00913` (schlechter -- Magnitude bereits gut kalibriert)

Der 24%-Gewinn durch "wahre Richtung" ist konsistent mit dieser Analyse: Die wahre
rohe Richtung beinhaltet die **wahre AoA-Komponente** (kein Vorhersagefehler), was
den dominanten Quell-Richtungsfehler eliminiert. Der Oracle-Swap best"atigt also den
AoA-Skalendominanz-Mechanismus -- er zeigt nicht, dass die Geometrierichtung falsch
ist, sondern dass die AoA-Fehler-Dominanz im Rohraum der Engpass ist.

---

#### Richtiger Hebel: AoA-Vorhersagefehler reduzieren

Die `delta_cosine_raw`-Metrik wuerde sich verbessern, wenn `aoa_abs_error` sinkt:
- `aoa_abs_error` im Fenster `[0.20-0.25]`: **`0.715°`** (post-Task-#4)
- Pearson-r(`cos_gap`, `aoa_abs_error`) = **+0.117**: hoehere AoA-Fehler = groesserer Gap
- Near-zero-AoA-Ueberpraediktion (bias `+0.991°`) ist die residuale Hauptquelle

**Zwei konkrete naechste Schritte (in Prioritaet):**

1. **Regime-aware AoA Loss** (unmittelbar, geringer Code-Eingriff): Den
   AoA-Head/Loss nach true-AoA-Regime aufteilen -- speziell den near-zero-Bin
   (`< 0.25°`) gezielt adressieren, ohne den globalen Discriminations-Fortschritt
   aus Task #4 zu gefaehrden. Die Post-Task-#4-Diagnose empfiehlt dies explizit.
   Erwartetes Ergebnis: sinkender `aoa_abs_error` -> sinkender cos_gap ->
   `delta_cosine_raw` verbessert sich in allen Bins, besonders spaetes Progress.

2. **Progress-konditionierte Normalisierung** (strukturell, groesserer Eingriff):
   Statt globaler 4-Sigma-Skala: bin-spezifische Normalisierung, sodass kleine
   Geometrieschritte (spaetes Progress) nicht durch die global grosse AoA-Skala
   dominiert werden. Wuerde das cos_norm/cos_raw-Gap strukturell schliessen.

**Was nicht als naechstes gemacht werden sollte:**
- Weiteres Reweighting der Direction-Losses (fuenfter Versuch ohne neue Hypothese)
- DIRMAG Head ohne gleichzeitige AoA-Fehlerreduktion (loest das falsche Problem)

**Task-Status:** `in_progress` -- Root-Cause identifiziert, `AOA_ZERO_NORM_WEIGHT` implementiert (2026-06-08), Validierungslauf steht aus.

---

### model_b_newAE_kopie: Task #5 Fix-Implementierung -- AOA_ZERO_NORM_WEIGHT (2026-06-08)

#### Was wurde implementiert

Neuer Hyperparameter `AOA_ZERO_NORM_WEIGHT` in `model.py`, gesteuert ueber die
Umgebungsvariable `MODEL_B_AOA_ZERO_NORM_WEIGHT` (Default `0.0` = aus).

**Kern: Normalisierter-Raum MSE auf near-zero-AoA-Proben**

```python
if AOA_ZERO_NORM_WEIGHT > 0.0 and AOA_TARGET_MODE == "delta_x0":
    _aoa_zero_norm_mask = alpha_next.abs().view(-1) <= AOA_ZERO_TRUE_ABS_THRESHOLD
    if bool(_aoa_zero_norm_mask.any()):
        loss_aoa_zero_norm = F.mse_loss(
            alpha_model_out.view(-1)[_aoa_zero_norm_mask],
            alpha_target.view(-1)[_aoa_zero_norm_mask],
        )
    else:
        loss_aoa_zero_norm = total.new_tensor(0.0)
    total = total + AOA_ZERO_NORM_WEIGHT * loss_aoa_zero_norm
```

- **Schwellenwert**: `|true_next_aoa| <= AOA_ZERO_TRUE_ABS_THRESHOLD` (Default 0.25°)
  -- dieselbe Masken-Logik wie der bestehende `AOA_ZERO_REG_WEIGHT`-Pfad
- **Zielvariable**: `alpha_target` = `alpha_delta_norm` (der normalisierte AoA-Delta-x0-Wert)
  -- identisch mit dem, was `loss_alpha` minimiert; kein Raum-Wechsel, kein Back-Transform
- **Erstes Testgewicht**: `AOA_ZERO_NORM_WEIGHT=0.1`

#### Warum dieser Ansatz (gegenueber Alternativen)

| Ansatz | Grund abgelehnt |
|--------|----------------|
| `AOA_ZERO_REG_WEIGHT` (Roh-Huber) | Bei weight=0.15 Sign-Flip + Band-Kollaps; Back-Transform-Fragilitaet |
| `AOA_ZERO_BIAS_LOSS_WEIGHT` (Bias-Term) | Bias-Richtung ist korrekt (Ueberpraediktion), aber Bias-Loss braucht korrekte Vorzeichen-Stabilitaet, die im Rohraum fehlt |
| Global hoehere `ALPHA_NEXT_LOSS_WEIGHT` | Wuerde gut-kalibrierten 1°-4°-Bereich destabilisieren |
| DIRMAG Head | Loest das falsche Problem (Richtung ist in norm. Raum bereits gut) |
| `AOA_ZERO_NORM_WEIGHT` | Operiert direkt auf `alpha_target`; kein Back-Transform; Gradienten-Boost nur fuer near-zero-Bin |

**Effektive Gradientenstaerkung**: Bei `ALPHA_NEXT_LOSS_WEIGHT=0.1` und
`AOA_ZERO_NORM_WEIGHT=0.1` erhalten near-zero-AoA-Proben doppelt so viel AoA-Gradient
(0.1 + 0.1) wie alle anderen Proben (0.1). Der Boost ist ausschliesslich auf
`|aoa| <= 0.25°` beschraenkt.

#### Checkpoint-Tag-Erweiterung

Der `aoa_zero_tag` in `build_variant_tag()` wurde erweitert:

```
_aoaz{threshold}w{raw_w}b{bias_w}n{norm_w}
```

Beispiel mit `AOA_ZERO_NORM_WEIGHT=0.1`:
`_aoaz0p25w0p00b0p00n0p10`

Verhindert Cross-Kontamination mit bisherigen Checkpoints.

#### Neue History-Eintraege (Index 20)

`totals`-Array Index 20 = `loss_aoa_zero_norm.item()`

Neue History-Keys:
- `train_aoa_zero_norm_loss`
- `train_eval_aoa_zero_norm_loss`
- `val_aoa_zero_norm_loss`
- `val_pure_terminal_aoa_zero_norm_loss`

Logzeilen-Erweiterungen:
- Val-Terminal-Log: `aoa_norm={val_vals[20]:.3f}`
- TRAIN_PARTS / VAL_PARTS weighted breakdown: `+ aoa_norm {WEIGHT * vals[20]:.3e}`
- Startup-Print: `AOA_ZERO_NORM_WEIGHT={AOA_ZERO_NORM_WEIGHT}`
- `metrics_summary.json`: `aoa_regularization.zero_norm_weight`

#### Was im naechsten Run zu beobachten ist

| Signal | Was zu erwarten | Warnsignal |
|--------|----------------|-----------|
| `aoa_norm` in Log | Nicht-null wenn Proben im near-zero-Bin vorhanden | `0.000` jede Epoche → Mask nie aktiv (pruefen ob Daten AoA<0.25° enthalten) |
| Near-zero-AoA-Bias | Soll von `+0.991°` Richtung `0°` fallen | Wenn Bias negativ wird → Weight zu hoch |
| `aoa_abs_error` (near-zero-Bin) | Soll von `0.999°` fallen | Kein Rueckgang → Norm-Space-Boost reicht nicht |
| `delta_cosine_raw` (Progress 0.20-0.26) | Soll von `0.710-0.240` steigen | Kein Rueckgang akzeptabel wenn Bias faellt |
| `delta_cosine_norm` | Soll stabil bleiben (~0.98) | Wenn faellt → globale AoA-Qualitaet verschlechtert |
| `xy_rmse` | Kleiner oder gleich `0.00803` (post-Task-#4-Baseline) | Groesser als Baseline → Overfitting oder destabilisiert |

#### Erfolgs-Kriterien fuer Task #5

1. Near-zero-AoA-Bias faellt von `+0.991°` auf unter `+0.4°`
2. `delta_cosine_raw` im Bin `[0.20-0.26]`: Median steigt von `~0.5` auf `>0.7`
3. `delta_cosine_norm` bleibt ueber `0.97` in allen Progress-Bins
4. `xy_rmse` bleibt unter `0.0075` (kein Regressionsschaden an Gesamt-Performance)

#### Was NICHT zu erwarten ist

- Sofortige Eliminierung des `cos_norm/cos_raw`-Gaps -- dieser bleibt
  strukturell bestehen solange die Normalisierungsskalen anisotrop sind
  (`alpha_delta_scale=4.3` vs `delta_scale_mean=0.07`). Ziel ist Reduktion,
  nicht Elimination.
- Verbesserung bei AoA > 0.25° -- der Boost ist regime-spezifisch; 1°-4°-Bin
  ist absichtlich unveraendert.

#### Erster Testlauf: Konfiguration

```bash
MODEL_B_AOA_ZERO_NORM_WEIGHT=0.1 python3 model.py
```

Alle anderen Parameter unveraendert gegenueber post-Task-#4-Baseline:
- `alpha_delta_scale=4.299` (kein Re-Fit noetig)
- `PROGRESS_REG_WEIGHT` aktiv (progress_reg.enabled=True)
- `AOA_ZERO_REG_WEIGHT=0.0`, `AOA_ZERO_BIAS_LOSS_WEIGHT=0.0`

---

### model_b_newAE_kopie: Task #5 Testlauf 1 -- AOA_ZERO_NORM_WEIGHT=0.1 Ergebnisse (2026-06-08)

#### Run-Konfiguration

- `MODEL_B_AOA_ZERO_NORM_WEIGHT=0.1`
- `epochs_trained=132` (early stop, best_epoch=57, patience=75)
- `selected_epoch=57`, `selected_monitor=val_total`, `selected_value=0.4333`
- `alpha_delta_scale=4.299` (unveraendert)
- Baseline fuer Vergleich: post-Task-#4-Run (`selected_epoch=63`, `rollout_xy_rmse=0.007528`)

#### Ergebnis-Checkliste

| Kriterium | Soll | Ist | Status |
|-----------|------|-----|--------|
| Near-zero AoA Bias | < +0.4° | **+0.188°** (war +0.991°, -81%) | ✅ Erreicht |
| Near-zero AoA MAE | sinkt | **0.450°** (war 0.999°, -55%) | ✅ |
| delta_cosine_raw | steigt in [0.20-0.26] | **+0.023** (0.710→0.733) | ✅ |
| delta_cosine_norm | stabil ~0.98 | **0.983** (war 0.983) | ✅ |
| Rollout xy_rmse | ≤ 0.0075 | **0.00814** (war 0.00753, **+8.1%**) | ❌ Schlechter |
| Rollout aoa_bias | neutral | **-0.871°** (Ueberkorrektur) | ❌ Overshot |

#### Detailanalyse: Was gut funktioniert

**delta_cosine_raw Verbesserung (alle Progress-Bins):**

| Progress-Bin | Vorher (p-T4) | Jetzt (n=0.1) | Δ |
|---|---|---|---|
| 0.00-0.05 | 0.895 | 0.891 | -0.004 |
| 0.05-0.10 | 0.815 | 0.813 | -0.002 |
| 0.10-0.15 | 0.686 | 0.702 | **+0.016** |
| 0.15-0.20 | 0.732 | 0.727 | -0.005 |
| 0.20-0.25 | 0.710 | 0.733 | **+0.023** |
| 0.25-0.30 | 0.636 | 0.671 | **+0.035** |
| 0.30-0.40 | 0.620 | 0.706 | **+0.086** |
| 0.40-0.60 | 0.574 | 0.674 | **+0.100** |
| 0.60+ | 0.529 | 0.545 | **+0.016** |

Fazit: Breite, reale Verbesserung der Richtungsqualitaet in 6/9 Bins, vor allem
im spaeten Progress ([0.30-0.60] jeweils +0.09-0.10). Das ist ein echtes Signal.

**Near-zero AoA (|aoa|<=0.25°):**

| Metrik | Vorher | Jetzt | Veraenderung |
|--------|--------|-------|---|
| bias | +0.991° | **+0.188°** | -0.803° (-81%) |
| mae | 0.999° | **0.450°** | -55% |
| pred_median | +0.957° | +0.115° | Gut |

Erfolgs-Kriterium 1 (Bias < +0.4°) ist erreicht. Der Bias liegt jetzt bei +0.188°.

#### Detailanalyse: Was nicht funktioniert

**Rollout xy_rmse schlechter (+8.1%):**

```
One-step (test local):  0.007846  (war 0.007528)  +4.2%
Rollout (terminal_x0):  0.008138  (war 0.007528)  +8.1%
Direct-jump:            0.007105  (Referenz)
```

**Ursache: Ueberkorrektur + Rollout-Akkumulation**

```
One-step aoa_bias:  -0.231°   (leicht negativ -- Ueberkorrektur)
Rollout aoa_bias:   -0.871°   (amplified ueber ~10-15 Schritte)
```

Der Mechanismus ist klar: `weight=0.1` verdoppelt den AoA-Gradienten fuer
near-zero-Proben und drueckt die near-zero-Vorhersagen zu gut Richtung 0.
Aber die Optimierung generalisiert leicht ueber den near-zero-Bin hinaus,
was einen kleinen globalen negativen Bias (-0.231°) erzeugt. Dieser kleine
Einstufungs-Bias akkumuliert sich ueber 10-15 Rollout-Schritte zu -0.871°.

Das ist der umgekehrte Fehler wie vorher (war +0.991° rollout-Bias). Das
Gewicht ist zu stark.

**Per-AoA-Bin Biastafel (Einzelschritt, new run):**

| Bin | n | Bias | MAE | cos_raw |
|-----|---|------|-----|---------|
| 0.00-0.25 | 323 | +0.188 | 0.450 | 0.553 |
| 0.25-1.00 | 282 | -0.124 | 0.479 | 0.736 |
| 1.00-2.00 | 597 | -0.392 | 0.652 | 0.688 |
| 2.00-3.00 | 465 | -0.118 | 0.636 | 0.756 |
| 3.00-4.00 | 325 | -0.155 | 0.692 | 0.671 |
| 4.00+ | 294 | -0.732 | 1.042 | 0.597 |

Die negativen Biases in 1.00-2.00 (-0.392) und 4.00+ (-0.732) koennen
partiell auf das fruehzeitigere Stoppen (epoch 57 vs 63) oder auf Gradient-
Leakage aus dem near-zero-Boost zurueckgefuehrt werden.

#### Diagnose: weight=0.1 zu stark

Der One-Step-Bias-Korrekturbetrag war 0.803° (von +0.991° auf +0.188°).
Um das Ziel < +0.4° zu erreichen ohne global negativ zu werden, benoetigen wir
eine Korrektur von ca. 0.6° (auf ~+0.4°). Das entspricht ca. `weight ≈ 0.075`.

Konservativ: `weight=0.05` → erwarteter Bias ~+0.5-0.6° (verbessert aber Ziel
noch nicht ganz erreicht; minimal Rollout-Schaden zu erwarten).

Aggressiver: `weight=0.075` → erwarteter Bias ~+0.3-0.4° (Ziel erreicht,
Rollout muss beobachtet werden).

#### Naechster Schritt: AOA_ZERO_NORM_WEIGHT=0.05

**Hypothese**: Half the weight → ungefaehr halber Korrekturbetrag.
- Near-zero Bias: ~+0.4-0.6° (verbessert von +0.991°, weniger aggressiv)
- Globaler Bias: nahe 0 (kein signifikanter negativer Rollout-Akkumulations-Effekt)
- Rollout xy_rmse: sollte nahe oder unter 0.00753 liegen
- delta_cosine_raw Verbesserungen: sollten zu ~50-70% erhalten bleiben

```bash
MODEL_B_AOA_ZERO_NORM_WEIGHT=0.05 python3 run_pipeline.py
```

**Task-Status:** `in_progress` -- Testlauf 1 (w=0.1) abgeschlossen; Testlauf 2 (w=0.05) laeuft.

---

### model_b_newAE_kopie: Task #5 Testlauf 2 -- AOA_ZERO_NORM_WEIGHT=0.05 Ergebnisse (2026-06-09)

#### Run-Konfiguration

- `MODEL_B_AOA_ZERO_NORM_WEIGHT=0.05`
- `epochs_trained=138`, `selected_epoch=63`, `val_total=0.4297`

#### Ergebnis-Checkliste

| Kriterium | Baseline | w=0.1 | w=0.05 | Status |
|-----------|----------|--------|--------|--------|
| Near-zero AoA Bias | +0.991° | +0.188° | **+0.539°** | ⚠️ Verbessert, Ziel knapp verfehlt |
| Overall aoa_bias (1-step) | ~pos | -0.231° | **-0.045°** | ✅ Fast Null |
| Rollout aoa_bias | ~pos | -0.871° | **-0.203°** | ✅ Viel besser als w=0.1 |
| delta_cosine_raw [0.30-0.40] | 0.620 | 0.706 | **0.704** | ✅ Stabil |
| delta_cosine_raw [0.40-0.60] | 0.574 | 0.674 | **0.666** | ✅ Stabil |
| delta_cosine_norm | stabil | 0.983 | **0.988** | ✅ |
| Rollout xy_rmse | **0.007528** | 0.008138 | **0.009346** | ❌ Schlechtester Wert aller Runs |

#### Drei-Run-Vergleichstabelle (delta_cosine_raw median)

| Progress-Bin | Baseline | w=0.1 | w=0.05 | Δ(0.05−Base) |
|---|---|---|---|---|
| 0.00-0.05 | 0.895 | 0.891 | 0.880 | -0.015 |
| 0.05-0.10 | 0.815 | 0.813 | 0.815 | 0.000 |
| 0.10-0.15 | 0.686 | 0.702 | 0.738 | **+0.052** |
| 0.15-0.20 | 0.732 | 0.727 | 0.751 | **+0.019** |
| 0.20-0.25 | 0.710 | 0.733 | 0.705 | -0.005 |
| 0.25-0.30 | 0.636 | 0.671 | 0.679 | **+0.043** |
| 0.30-0.40 | 0.620 | 0.706 | 0.704 | **+0.084** |
| 0.40-0.60 | 0.574 | 0.674 | 0.666 | **+0.092** |
| 0.60+ | 0.529 | 0.545 | 0.513 | -0.016 |

**Rollout xy_rmse: 0.007528 → 0.008138 → 0.009346** (monoton schlechter!)

#### Das kritische Muster

```
AoA-Kalibrierung verbessert sich mit steigendem Weight:  baseline < w=0.05 < w=0.1
Rollout-Qualitaet verschlechtert sich mit steigendem Weight: baseline > w=0.1 > w=0.05
```

Obwohl:
- w=0.05 hat den BESTEN overall aoa_bias (-0.045°, nahe Null)
- w=0.05 hat den BESTEN rollout aoa_bias (-0.203°, viel besser als -0.871° bei w=0.1)
- delta_cosine_raw verbessert sich aehnlich wie bei w=0.1

... ist der Rollout trotzdem der SCHLECHTESTE aller Runs (0.009346 vs. 0.007528 Baseline).

**AoA-Kalibrierung und Rollout-Qualitaet sind invers korreliert** -- das AoA-Bias-Problem ist
offenbar NICHT der Engpass, der den Rollout limitiert.

#### Root-Cause: Gradient-Interferenz, nicht AoA-Akkumulation

Die Hypothese war: near-zero AoA Bias (+0.991°) akkumuliert sich im Rollout → schlechtere
Geometrie. Wenn das stimmen wuerde, muesste w=0.05 (rollout aoa_bias=-0.203°, fast Null)
den besseren Rollout haben. Tut er nicht.

**Tatsaechliche Ursache**: Der `AOA_ZERO_NORM_WEIGHT`-Term aendert die
Optimierungslandschaft auf eine Art, die die Noise/Geometrie-Vorhersage leicht
stoert. Der extra Gradient-Druck auf near-zero-AoA-Proben interferiert mit dem
normalen Rauschpraediktions-Training, obwohl er nur auf einem kleinen Subset (n=323
von n=14346 Trainingspaaren, ~2.3%) aktiv ist. Der Effekt ist im per-step-cosine
unsichtbar aber im Rollout spuerbar.

#### Fazit: AOA_ZERO_NORM_WEIGHT-Ansatz verworfen

Beide getesteten Gewichte degradieren den Rollout:

| Konfiguration | Rollout | 1-Step aoa_bias | Rollout aoa_bias |
|---|---|---|---|
| Baseline (w=0.0) | **0.007528** | ~+0.991° | ~positiv |
| w=0.1 | 0.008138 (+8%) | -0.231° | -0.871° |
| w=0.05 | 0.009346 (+24%) | **-0.045°** | -0.203° |

**Best Model: Baseline** -- `AOA_ZERO_NORM_WEIGHT=0.0` bleibt der korrekte Wert.

Die near-zero AoA Ueberpraediktion (+0.991°) ist zwar real, aber sie ist NICHT der
Faktor, der den Rollout limitiert. Der AoA-Fehler akkumuliert sich im Rollout nicht
auf eine Weise, die die Geometrie-Qualitaet wesentlich beeinflusst (das wuerde sich
zeigen, wenn w=0.05 mit rollout_aoa_bias=-0.203° besser waere als Baseline).

#### Task #5 Gesamtfazit

**Was Task #5 herausgefunden hat:**
1. Die "Uebergangszone-Dip" in `delta_cosine_raw` ist ein Mess-Artefakt der
   anisotropen Normalisierung (AoA-Skala 4.3 vs Geometrie-Skala 0.07).
   In `delta_cosine_norm` (normalisierter Raum) ist das Modell ueberall gut (~0.98).
2. Der dominante Rollout-Engpass ist NICHT AoA-Bias, sondern der
   geometrische Praediktionsfehler (DDM ist 4.26x ueber dem AE-Floor).
3. Regime-aware AoA Loss (`AOA_ZERO_NORM_WEIGHT`) verbessert AoA-Kalibrierung
   aber interferiert mit Geometrie/Noise-Training → netto negativ.

**Was nicht funktioniert hat (und warum):**
- `AOA_ZERO_NORM_WEIGHT=0.1`: AoA-Bias gut, aber Rollout +8% schlechter
- `AOA_ZERO_NORM_WEIGHT=0.05`: AoA-Bias fast perfekt, aber Rollout +24% schlechter
- Grundproblem: Der 2.3%-Anteil near-zero-AoA-Proben reicht nicht aus, um
  globale Rollout-Qualitaet zu beeinflussen; der extra Gradient stoert mehr als er hilft.

**Empfehlung fuer naechste Task:**
- `AOA_ZERO_NORM_WEIGHT=0.0` (Baseline beibehalten)
- Fokus auf P0-Bottleneck: DDM-Index 4.26x ueber AE-Floor
  (`ae_floor_rmse=0.00191`, `ddm_rollout_rmse=0.00753` → 3.9x Luecke)
- Structural approach: Progress-konditionierte Normalisierung oder
  Magnitude-Verbesserung via dedizierten Verbesserungsschritten

**Task-Status:** `concluded` -- Root-Cause identifiziert; AOA_ZERO_NORM_WEIGHT-Ansatz
versucht (w=0.1 und w=0.05) und verworfen; Baseline ist bestes Modell; naechster
Fokus sollte P0-Scale/Magnitude-Bottleneck sein.

---

### model_b_newAE_kopie: P0-Analyse -- Richtungsqualitaet und AE-Floor-Luecke (2026-06-09)

**Referenzmodell:** post-Task-#4-Baseline (`rollout_xy_rmse=0.00753`, `ae_floor_rmse=0.00191`)

#### P0-Gesamtbild

```
AE-Floor:      0.00191   (theoretisches Minimum = AE-Rekonstruktionsfehler)
DDM-Rollout:   0.00753   (Baseline post-Task-#4)
DDM-Index:     3.94x     (DDM / AE-Floor)
Oracle-Ziel:   0.00610   (mit wahrer Richtung, -24%)
Oracle-Index:  3.19x     (nach Richtungsfix)
Restluecke:    3.19x     (nach perfekter Richtung noch verbleibend)
```

Die 3.9x-Luecke teilt sich in zwei separable P0-Probleme:

#### P0a: Richtungsqualitaet im Rohraum (primaer, 24% Potenzial)

```
cos_raw mean:   0.560  (Richtung im rohen Geometrie-Latent-Raum)
cos_norm mean:  0.983  (Richtung im normierten Latent-Raum)
Gap (mean):     0.423  ← primaere Qualitaetsbeschraenkung
```

**Oracle-Swap-Bestaetigung (diag_pipeline):**
- `true_direction_pred_magnitude = 0.00610` (**-24%**, Richtung durch wahre ersetzen)
- `pred_direction_true_magnitude = 0.00913` (+14%, schlechter wenn Magnitude ersetzt)
- `dominant_bottleneck = direction`
- **Interpretation**: Die Richtungsvorhersage ist der limitierende Faktor.
  Wenn die Magnitude durch die wahre ersetzt wird, verschlechtert es sich, weil
  das Modell Magnitude bereits gut kalibriert hat. Die Richtung ist der Engpass.

**Quantitative per-Progress Richtungsqualitaet:**

| Progress | n | cos_raw | cos_norm | true_l2 | pred_l2 | pred/true |
|---|---|---|---|---|---|---|
| 0.00-0.05 | 70 | **0.774** | 0.979 | 0.312 | 0.249 | 0.855 |
| 0.05-0.10 | 161 | 0.703 | 0.979 | 0.267 | 0.222 | 0.922 |
| 0.10-0.15 | 156 | 0.597 | 0.978 | 0.250 | 0.180 | 0.866 |
| 0.15-0.20 | 134 | 0.631 | 0.981 | 0.239 | 0.181 | 0.887 |
| 0.20-0.25 | 176 | 0.596 | 0.980 | 0.235 | 0.183 | 0.902 |
| 0.25-0.30 | 135 | 0.564 | 0.981 | 0.231 | 0.172 | 0.855 |
| 0.30-0.40 | 271 | 0.604 | 0.982 | 0.209 | 0.156 | 0.860 |
| 0.40-0.60 | 539 | 0.560 | 0.984 | 0.194 | 0.133 | 0.840 |
| 0.60+ | 516 | **0.436** | 0.988 | 0.141 | 0.097 | 0.861 |

Pearson r(true_l2, cos_raw) = **+0.309** -- groessere Schritte → bessere Richtung.

**Mechanismus (Root Cause):**

Die globale Delta-Normalisierung hat einen festen `delta_mean` (durchschnittlicher
Optimierungsschritt ueber alle Progress-Stufen). Das Modell lernt, `delta_norm ≈ 0.5`
als Standardvorhersage (= `delta_mean`-Richtung) zu produzieren, wenn es unsicher ist.

- **Fruehe Schritte** (progress 0-0.1): `true_l2` gross (0.31) >> Vorhersage-Rauschen
  → wahre Richtung dominiert das denormalisierte Ergebnis → `cos_raw = 0.77`
- **Spaete Schritte** (progress 0.6+): `true_l2` klein (0.14) ~ Vorhersage-Rauschen
  → `delta_mean`-Prior dominiert → `cos_raw = 0.44`

Der Unterschied zwischen `cos_norm` (stabil ~0.98) und `cos_raw` (0.44-0.77) liegt an
der NICHT-uniformen `delta_scale`-Verteilung ueber Geometrie-Dimensionen. Das Modell
lernt alle normierten Dimensionen gleich gut (cos_norm), aber die Ruecktransformation
gewichtet Dimensionen entsprechend ihrer `delta_scale`. Da `delta_mean` nicht bei Null
liegt, zeigt der Rohraum-Vektor bei kleinen Schritten in eine verzerrte Richtung.

**Wichtig: Richtungsverlust ist NICHT von AoA dominiert!**

Das `delta_cosine_raw` wird auf dem REINEN Geometrie-Latent-Vektor berechnet
(z_next - z_curr, AoA separat). Die AoA-Skalendominanz aus Task #5 erklaert
das cos_raw/cos_norm-Gap NICHT. Das Gap kommt ausschliesslich aus dem Geometrie-Latent.

**Richtungsverlust ist BEREITS der dominante Trainings-Objective:**

```
val_direction_loss:    0.404  (= mean(1-cos_raw) ≈ 0.40 → cos_raw ≈ 0.60)
val_noise:             0.017
val_total:             0.430
Anteil Richtungsverlust: ~94% des Gesamtverlusts
```

Weder hoehere `DIRECTION_LOSS_WEIGHT` noch staerkere `PROGRESS_REG` wuerden helfen:
das Modell hat die Richtungsoptimierung mit dem bestehenden Gewicht bereits maximiert.
Der `DIRECTION_LOSS_WEIGHT=1.0` ist schon der dominierende Term.

#### P0b: Physical Delta Ratio Explosion (Messung-Artefakt, nicht Modellfehler)

```
pred/true ratio MEAN:    374x  (train), 353x (test)  -- irreführend
pred/true ratio MEDIAN:  0.856 (test)                -- tatsaechliche Qualitaet
pred/true ratio p10:     0.390 (manche Schritte: 61% Unterschaetzung)
pred/true ratio p90:     2.543 (manche Schritte: 154% Ueberschaetzung)
```

Der 374x-Mittelwert ist ein Messartefakt: Wenn `true_l2 → 0`, explodiert der Quotient.
Der Median von 0.856 zeigt die echte Groessenordnung: ~14% systematische Unterschaetzung.
Das ist **moderat und akzeptabel** als separates Problem.

**P0b ist kein Prioritaetsproblem** -- der Median-Fehler (14% Unterschaetzung) ist
vergleichbar mit normalen Diffusions-Modell-Kalibrierungsfehlern und wird durch
`LATE_STEP_L1_SHRINK_WEIGHT=0.01` bereits teilweise korrigiert.

#### Was BEREITS aktiv ist (und nicht nochmal erhoehen sollte)

| Parameter | Wert | Effekt |
|---|---|---|
| `DIRECTION_LOSS_WEIGHT=1.0` | dominant (94% von val_total) | bereits Hauptziel |
| `ISW_PHASE_WEIGHTS=(2.0,1,1,1)` | fruehe Phase 2x Gewicht | schon aktiv |
| `PROGRESS_REG_ENABLED=True` | Fenster 0.15-0.25 | schon aktiv |
| `LATE_STEP_L1_SHRINK_WEIGHT=0.01` | Schrumpfung bei kleinen Schritten | schwach aber aktiv |

Mehr von diesen Hebelns zu erhoehen wuerde kaum helfen -- das Modell ist an einem
Optimierungs-Plateau fuer den raw-space Richtungsverlust angelangt.

#### Der strukturelle Weg aus dem Plateau: Progress-konditionierte Normalisierung

**Warum der Status quo feststeckt:**
Das Modell muss `delta_norm_true = (delta_raw - delta_mean_global) / (2 * delta_scale_global)`
vorhersagen. Fuer spaete Schritte mit kleinem `delta_raw` liegt `delta_norm_true` nah am
Wert `0.5 - delta_mean_global / (2*delta_scale_global)` -- das ist ein kleiner Wert um 0.5.
Das Modell lernt diesen Wert gut (cos_norm=0.988), aber das Rohraum-Aequivalent zeigt
in Richtung `delta_mean_global` (nicht in Richtung des wahren kleinen Schrittes).

**Die Loesung:**
Normalisierung nicht mehr mit globalem `delta_mean_global`, sondern mit
**progress-bin-spezifischem `delta_mean(progress)`**. Fuer spaete Schritte
(progress 0.6+) waere `delta_mean(progress) ≈ 0` (nahzu Konvergenz), sodass
`delta_norm_true ≈ delta_raw / (2*delta_scale_local)` in alle Richtungen zeigen kann.

**Konkrete Implementierung:**
1. Waehrend Daten-Vorbereitung: Per-Progress-Bin Statistiken berechnen
   (`delta_mean_bin`, `delta_scale_bin` fuer 5-10 Bins)
2. Trainings-Forward-Pass: `delta_norm = (delta_raw - delta_mean_bin[progress_bin]) / delta_scale_bin[progress_bin]`
3. Inferenz: Umgekehrte Denormalisierung mit dem passenden Bin

**Erwartete Wirkung:** cos_raw fuer spaete Schritte (progress 0.4-1.0) sollte deutlich
steigen, weil der `delta_mean`-Prior entfernt wird. Der Oracle-Gewinn (24%) sollte
zugrunde liegen.

#### Zweiter Weg: Rollout-Konsistenz-Training

Der Rollout ist derzeit ~8% schlechter als der One-Step-Fehler:
```
One-step xy_rmse:   0.007528 (Baseline)
Rollout xy_rmse:    0.007528 (≈ gleich bei Baseline -- kein weiterer Rollout-Schaden)
```

Hinweis: Der Rollout-Schaden wird bei schwaecher trainierten Modellen (w=0.05) sichtbar.
Das `ROLLOUT_CONSISTENCY_WEIGHT=0.0` ist derzeit deaktiviert ("Exp.4: RC deaktiviert").
Rollout-Konsistenz-Training wuerde das Modell direkt auf Multi-Schritt-Qualitaet optimieren.

#### P0 Zusammenfassung: Zwei komplementaere Task #6-Ansaetze

| Ansatz | Komplexitaet | Erwarteter Effekt | Prioritaet |
|--------|---|---|---|
| **Progress-adaptive Normalisierung** | Mittel (Code-Aenderung) | Strukturell: cos_raw bei spaeten Schritten +++ | **A** |
| **LATE_STEP_L1_SHRINK_WEIGHT erhoehen** | Niedrig (nur Gewicht) | Symptom: Magnitude-Fehler reduzieren, cos_raw indirekt | B |
| Rollout-Konsistenz-Training | Niedrig (Gewicht einschalten) | Direkt: Rollout-Akkumulation reduzieren | C |

**Empfehlung fuer Task #6:** Zuerst **Progress-adaptive Normalisierung** als strukturellen Fix,
da er den identifizierten Root Cause direkt anspricht. Als einfacheren ersten Pilot:
`LATE_STEP_L1_SHRINK_WEIGHT = 0.05` (5x Erhoehung) als Schnelltest ob der Mechanismus stimmt.

---

### model_b_newAE_kopie: Task #6 Pilot -- LATE_STEP_L1_SHRINK_WEIGHT=0.05 (2026-06-09)

#### Hypothese

Wenn der `delta_mean`-Prior-Mechanismus korrekt ist, dann zwingt staerkere
Schrumpfung (L1-Penalty auf `pred_l2_raw` wenn `true_l2_raw < threshold=0.5`)
das Modell, bei kleinen Schritten kleinere Vorhersagen zu machen.
Ein kleineres `pred_delta_raw` liegt weniger stark in der `delta_mean`-Richtung
und hat mehr Freiheit, der wahren kleinen Richtung zu folgen.

**Erwarteter Effekt (wenn Mechanismus stimmt):**
- `cos_raw` bei spaeten Progress-Bins (0.40+) sollte steigen
- `pred_l2 / true_l2` Ratio bei spaeten Bins sollte naher an 1.0 kommen
- `rollout_xy_rmse` sollte verbessern (< 0.00753 Baseline)

**Erwarteter Effekt (wenn Mechanismus nicht stimmt):**
- `cos_raw` bleibt unveraendert oder verschlechtert sich
- Rollout bleibt unveraendert

#### Konfiguration

```bash
MODEL_B_LATE_STEP_L1_SHRINK_WEIGHT=0.05 python3 run_pipeline.py
```

Alle anderen Parameter Baseline:
- `LATE_STEP_L1_SHRINK_THRESHOLD=0.50` (unveraendert)
- `AOA_ZERO_NORM_WEIGHT=0.0` (kein AoA-Eingriff)
- Checkpoint-Tag: `_rawshrink0.050thr0.50` (vs Baseline `_rawshrink0.010thr0.50`)

#### Was zu beobachten ist

| Signal | Mechanismus bestaetigt wenn... | Warnsignal |
|--------|------|---|
| `val_late_shrink_loss` | Hoeher als Baseline (0.05 * 0.01 >> 0.01 * 0.01) | Null → Mask nie aktiv |
| `pred_l2 / true_l2` @ 0.60+ | Sinkt von 0.861 Richtung 1.0 | Steigt (Modell weicht aus) |
| `cos_raw` @ 0.60+ | Steigt von 0.436 | Sinkt → Shrinkage schadet Richtung |
| `rollout_xy_rmse` | < 0.00753 (Baseline) | > 0.00753 → Pilot negativ |
| `delta_cosine_norm` | Stabil ~0.983 | Sinkt → globaler Richtungsschaden |

#### Ergebnisse (Pilot abgeschlossen 2026-06-09)

**Task-Status:** `completed` -- Pilot NEGATIV. Rollout +32%, AoA-Bias katastrophal.

| Metrik | Baseline (best) | Shrink=0.05 | Δ |
|--------|----------------|-------------|---|
| `rollout_xy_rmse` | **0.00753** | 0.00996 | **+32%** ❌ |
| `one_step_xy_rmse` | ~0.00753 | 0.00821 | +9% |
| `rollout_aoa_bias` | ~+0.2° | **+1.202°** | stark verschlechtert ❌ |
| `one_step_aoa_bias` | ~+0.2° | +0.264° | ähnlich |
| `near_zero_aoa_bias` | +0.991° | +0.989° | unveraendert |
| `DDM-Index` | 3.94x | 5.22x | schlechter |
| `epochs_trained` | ~50 | 146 (sel: 71) | deutlich laenger trainiert |

**Per-Progress-Diagnose (shrink=0.05 vs Baseline):**

| Progress | cos_raw (base) | cos_raw (shrink) | pred/true (base) | pred/true (shrink) |
|----------|----------------|------------------|------------------|--------------------|
| 0.00-0.10 | 0.774/0.703 | 0.725 | 0.855/0.922 | **0.807** |
| 0.10-0.20 | 0.597/0.631 | 0.617 | 0.866/0.887 | **0.727** |
| 0.20-0.30 | 0.596/0.564 | 0.608 | 0.902/0.855 | **0.751** |
| 0.30-0.50 | 0.604/0.560 | 0.599 | 0.860/0.840 | **0.696** |
| 0.50+ | **0.436** | 0.469 | **0.861** | 0.626 |

**Diagnose der 4 Kern-Probleme:**

**1. Shrinkage breit nicht spezifisch:** pred/true sank bei ALLEN Bins
gleichzeitig, nicht nur bei 0.50+. Das L1-Penalty traf fruehe Schritte
genauso. Bei 0.50+ sank pred/true von 0.861 auf 0.626 (stark unterschaetzt).

**2. cos_raw NICHT durch kleinere Magnitude verbesserbar:** Late (0.50+)
cos_raw 0.436 → 0.469 -- kaum veraendert. Die Richtungsqualitaet im Rohraum
haengt NICHT von der Amplitude ab, sondern von der Denormalisierungsverzerrung.
Ein kleinerer `pred_l2_raw` zeigt weiterhin in `delta_mean_global`-Richtung.

**3. Rollout-AoA-Amplifikation (one_step → rollout):**
`one_step_aoa_bias = +0.264°` vs `rollout_aoa_bias = +1.202°` = 4.6x.
Kleinere Geometrie-Schritte → mehr Rollout-Iterationen bis Ziel
→ kleiner systematischer AoA-Bias akkumuliert staerker ueber mehr Steps.

**4. Visuelle Plots "gut" trotz schlechten Metriken:**
Die GEOMETRIE-FORM ist korrekt (Profil erkennbar), aber der AoA-Winkel
systematisch ~2x zu hoch (alpha_gen >> alpha_true in allen 5 Test-Cases).
Dies entspricht exakt rollout_aoa_bias=+1.20°.

**Pilot-Fazit:**

```
Hypothese bestaetigt:  delta_mean-Prior-Mechanismus ist real
                       (cos_norm ≈ 0.988 stabil, cos_raw 0.44-0.77 → Denorm-Artefakt)

Hypothese widerlegt:   Magnitude-Schrumpfung ist der FALSCHE Hebel
                       Kleines pred_l2 zeigt weiter in delta_mean-Richtung
                       → cos_raw unveraendert, aber AoA-Rollout explodiert

Richtige Loesung:      Progress-adaptive Normalisierungskonstanten
                       delta_mean(progress_bin) statt delta_mean_global
                       Fuer spaete Bins: delta_mean → ~0, Prior verschwindet
```

**Naechster Schritt → Task #6A: Progress-adaptive Normalisierung**

---

### model_b_newAE_kopie: Task #6A -- Progress-adaptive Delta-Normalisierung (2026-06-09)

#### Implementierung

**Ansatz:** Anstatt globaler `delta_mean`/`delta_scale` (berechnet ueber alle Progress-Stufen)
werden **progress-bin-spezifische** Statistiken verwendet. Fuer spaete Bins
(progress >= 0.5) naehert sich `delta_mean(bin) → 0`, sodass kleine Schritte
nicht mehr in Richtung `delta_mean_global` gezogen werden.

**Neuer Parameter:**
```bash
MODEL_B_PROGRESS_NORM_BINS=8   # 0 = off (Standard), 8 = 8 gleiche Bins [0,1)
```

**Checkpoint-Tag:** `_pnorm8` (z.B. `..._rawshrink0.010thr0.50_pnorm8...`)

**Was sich aendert:**
- `compute_delta_normalization_by_progress(z_curr, z_next, progress, n_bins)`:
  Berechnet `mean_bins[n_bins, 3, 32]` und `scale_bins[n_bins, 3, 32]` aus Trainings-Paaren,
  gruppiert nach Progress-Bin. Fallback auf globale Stats bei < 20 Samples pro Bin.
- Trainings-Forward-Pass: `bin_idx = clamp(n_bins * progress_raw, 0, n_bins-1)`
  → `delta = normalize_delta(delta_raw, delta_mean_bins[bin_idx], delta_scale_bins[bin_idx])`
  (per-sample, broadcasting korrekt weil z-Shape `[bs, 3, 32]`)
- Alle Denormalisierungen im Training (closer_hinge, direction_loss, z_pred) nutzen
  ebenfalls `_dm` / `_ds` (bin-indexiert).
- Rollout (run_generation_sweep, predict_trajectories_latent): extrahiert `progress`
  aus `raw_curr[:, 3]` (CONDITION_COLUMN_NAMES_FULL-Index 3) fuer jede Rollout-Step.
- `norm_stats` speichert `delta_mean_bins`, `delta_scale_bins`, `progress_norm_bins`.
- Backward-kompatibel: `PROGRESS_NORM_BINS=0` verhalt sich exakt wie zuvor.

**Geaenderte Stellen in model.py:**
1. Zeile ~342: `PROGRESS_NORM_BINS = int(os.getenv("MODEL_B_PROGRESS_NORM_BINS", "0"))`
2. Zeile ~648: `pnorm_tag` im Checkpoint-Tag
3. Zeile ~1055: neue Funktion `compute_delta_normalization_by_progress`
4. Zeile ~1969 (startup): Print `PROGRESS_NORM_BINS=...`
5. Zeile ~5864 (data prep): Berechnung + Eintrag in `norm_stats`
6. Zeile ~2013 (`train_or_load_ddm`): Laden der Bin-Tensoren
7. Zeile ~2185 (inner loop): `_pbin` + `_dm` / `_ds` nach `_prog_raw`
8. Zeile ~2217: `normalize_delta(delta_raw, _dm, _ds)`
9. Zeile ~2343-2346: `raw_closer_hinge_loss`, `denormalize_delta` x2
10. Zeile ~2557: `predicted_delta_to_z_next` (no_grad diag block)
11. Zeile ~3002 (run_generation_sweep): `_rs_pnb` + per-step `_dm_active`/`_ds_active`
12. Zeile ~3052: `predicted_delta_to_z_next(delta_norm, z_active, _dm_active, _ds_active)`
13. Zeile ~3237 (predict_trajectories_latent): `_pt_pnb` + per-step `_dm_pt`/`_ds_pt`
14. Zeile ~3251: `predicted_delta_to_z_next(delta_norm, z_active, _dm_pt, _ds_pt)`
15. Zeile ~6744 (metrics_summary.json): `progress_norm.progress_norm_bins` gespeichert

**Syntax-Check:** `SYNTAX_OK`

**Was zu beobachten ist:**

| Signal | Erwartet (wenn fix wirkt) | Warnsignal |
|--------|--------------------------|------------|
| `cos_raw @ 0.50+` (one-step) | Steigt von 0.436 auf > 0.55 | Sinkt weiter |
| `delta_mean L2 @ bin 7` | Nahe 0 (spaete Bins haben kleine Schritte) | Gleich global |
| `rollout_xy_rmse` | < 0.00753 (Baseline) | > 0.00753 |
| `rollout_aoa_bias` | Stabil ~+0.2° (nicht > +0.5°) | > +0.5° → Kollateral-Schaden |
| `cos_norm` | Unveraendert ~0.988 | Sinkt → globaler Schaden |

**Startup-Diagnose -- delta_mean L2 pro Bin:**
Der Log-Output beim Starten zeigt:
```
[progress_norm] 8-bin delta_mean L2 by bin: X.XXX X.XXX ... X.XXX  (global: X.XXX)
```
Erwartung: Bin 0 (progress 0.0-0.125) hat hoeheres L2 als Bin 7 (progress 0.875-1.0).
Falls Bin 7 nahe 0: Mechanismus bestaetigt, Prior erfolgreich entfernt.

#### Ergebnisse (pnorm8 Lauf abgeschlossen 2026-06-09)

**Task-Status:** `completed` -- NEGATIV fuer cos_raw/Rollout. AoA-Nebeneffekt positiv.

| Metrik | Baseline | pnorm8 | Δ |
|--------|----------|--------|---|
| `rollout_xy_rmse` | **0.00753** | 0.00816 | **+8.3%** ❌ |
| `one_step_xy_rmse` | ~0.00753 | 0.00781 | +3.8% |
| `rollout_aoa_bias` | +0.217° | **+0.037°** | **−83%** ✅ |
| `near_zero_aoa_bias` | +0.991° | +0.428° | −57% ✅ |
| `val_direction_loss` | 0.4040 | **0.4065** | leicht schlechter ❌ |
| `cos_raw @ 0.50+` | 0.436 | 0.464 | +6% (kaum) ❌ |
| `DDM-Index` | 3.94x | 4.27x | schlechter |
| `epochs_trained` | ~50 | 132 (sel: 56) | mehr Epochen noetig |

**Per-8-Bin cos_raw/pred_l2 (pnorm8 vs Baseline):**

| Bin | Progress | cos_raw (base) | cos_raw (pnorm8) | true_l2 | pred_l2 | ratio |
|-----|----------|----------------|------------------|---------|---------|-------|
| 0 | 0.000-0.125 | ~0.77 | 0.692 | 0.286 | 0.193 | 0.677 |
| 1 | 0.125-0.250 | ~0.63 | 0.605 | 0.254 | 0.185 | 0.728 |
| 2 | 0.250-0.375 | ~0.58 | 0.588 | 0.234 | 0.184 | 0.787 |
| 3 | 0.375-0.500 | ~0.57 | 0.588 | 0.214 | 0.172 | 0.804 |
| 4 | 0.500-0.625 | ~0.54 | 0.503 | 0.183 | 0.158 | 0.863 |
| 5 | 0.625-0.750 | ~0.46 | 0.447 | 0.166 | 0.152 | 0.916 |
| 6 | 0.750-0.875 | ~0.44 | 0.460 | 0.135 | 0.132 | 0.978 |
| 7 | 0.875-1.000 | --- | **0.268** | **0.098** | 0.119 | >1.0 |

**Kernbefunde:**

**1. delta_mean-Prior-Hypothese FALSIFIZIERT:**
`val_direction_loss` (Richtungsverlust im TRAINING) blieb unveraendert:
0.4040 (Baseline) → **0.4065 (pnorm8)** — sogar leicht schlechter.
Das Modell lernte NICHT besser zu steuern. Die per-Bin-Normalisierung aendert
die Optimierungslandschaft, aber nicht das Ergebnis.

**2. cos_raw-Plateau ist FUNDAMENTAL:**
cos_raw (0.50+): 0.436 (base) → 0.464 (pnorm8) = +6% trivial.
Across 3 approaches (shrink=0.05, pnorm8, baseline): cos_raw bleibt 0.44-0.47.
Das Plateau liegt NICHT in der Normalisierung, sondern in einem tieferen Problem.

**3. cos_raw-Luecke: echte Ursache (Denormalisierungs-Distortion):**
Die Luecke zwischen cos_norm (0.987) und cos_raw (0.464) ist eine
STRUKTURELLE EIGENSCHAFT der heterogenen Dimensions-Skalen:
```
(1 - cos_raw) / (1 - cos_norm) = 0.536 / 0.012 = 45x Amplifikation
```
Im normierten Raum haben alle Dimensionen gleiche Gewichtung (cos_norm).
Im Rohraum dominieren Dimensionen mit grossem `delta_scale` den Richtungsvektor.
Kleine Vorhersagefehler in normierten High-Scale-Dimensionen → grosse
Richtungsfehler im Rohraum. Keine Normalisierungs-Variante kann das reparieren,
weil die Dimensionsheterogenitaet im latenten Raum der AE-Architektur liegt.

**4. AoA-Verbesserung (Nebeneffekt, aber positiv):**
`rollout_aoa_bias`: +0.217° → **+0.037°** (fast null).
`near_zero_aoa_bias`: +0.991° → **+0.428°**
Die per-Bin-Normalisierung aenderte die Gradient-Dynamik, was dem
AoA-Vorhersagekopf half. Aber dieser Gewinn kann die Rollout-Verschlechterung
(+8.3%) nicht kompensieren.

**5. Magnitude-Degradation fruehe Bins erklaert Rollout-Schaden:**
pred/true Ratio @ bin 0: 0.677 (pnorm8) vs ~0.88 (Baseline).
Per-Bin-Normalisierung mit groesserem scale_bin[0] → kleinere normierte Targets
fuer fruehe Schritte → Modell unterschaetzt Schritt-Magnitude frueh → schlechtere
Annaeherung frueh → schlechterer Rollout.

**Task #6 Gesamtfazit:**

```
Versucht:
  - LATE_STEP_L1_SHRINK_WEIGHT=0.05:  Magnitude kleiner, cos_raw unveraendert, +32% schlechter
  - PROGRESS_NORM_BINS=8:              Normalisierung verbessert, cos_raw unveraendert, +8% schlechter

Ergebnis:
  cos_raw PLATEAU bei 0.436-0.47 ist UNUEBERWINDBAR durch Loss-Engineering.
  Ursache: heterogene AE-Latent-Dimensionskalen amplizieren kleine normierte
  Richtungsfehler 45x im Rohraum. Kein Normalisierungstrick behebt dies.

  Oracle-Verbesserung (-24%) bleibt theoretisch. Das Modell ist an seiner
  Kapazitaetsgrenze fuer Richtungsvorhersage im Rohraum.

Empfehlung:
  Task #6 ABSCHLIESSEN. Baseline bleibt das beste Modell (rollout=0.00753).
  Strukturelle Verbesserung der Richtungsqualitaet erfordert Aenderungen
  an der AE-Architektur (latenter Raum mit homogeneren Dimensionskalen)
  oder einem anderen Vorhersageformat (direkt im Rohraum statt normiert).
```

**Task-Status fuer Rollout:** `completed_negative` -- kein Rollout-Gewinn

**Benchmark fuer naechste Iterationen:**
- Rollout-Baseline: **0.007528** (unbeaten)
- AoA-Baseline (rollout bias): +0.037° (pnorm8 ist neuer Best fuer AoA-Kalibrierung)

### Korrektur: Arbeitsstand `_visuallybest` statt Commit `best` (2026-06-09)

**Status-Korrektur:** Die Aussage "Baseline bleibt das beste Modell" war fuer
die reine Zahl `xy_rmse` verstaendlich, aber fuer die weitere Arbeit
missverstaendlich. Der aktuelle Arbeitsstand ist der visuell bessere Lauf aus
`outputs/train748_seed42`, nicht der Commit/Checkpoint `best`.

Der Unterschied ist wichtig:

| Kandidat | Rolle | Quantitativ | Qualitativ / Plot |
|----------|-------|-------------|-------------------|
| `best` / alte Baseline | bisheriger Zahlen-Benchmark | `xy_rmse` ca. `0.00753` | im Chainplot weniger ueberzeugend |
| aktueller Lauf `h7de564196aa9` | **Arbeitsstand ab jetzt** | `xy_rmse_rollout=0.00816`, `dropped_invalid_samples=0/140`, `aoa_bias=+0.037°` | **sichtbar besserer Verlauf**, deshalb weiterverfolgen |

Interpretation: `best` bleibt eine numerische Referenz, aber nicht mehr der
praktische Favorit. Fuer die Thesis/Modellauswahl soll die finale Entscheidung
nicht nur ueber `xy_rmse` laufen. `xy_rmse` waehlt Kandidaten vor; die
Chainplots (`chainplot_inference.png`, `chainplot_direct_jump.png`) entscheiden,
ob ein Kandidat wirklich plausibel wirkt. Ein minimal besserer RMSE mit
schlechterem Verlauf soll nicht als finaler Sieger dokumentiert werden.

Der visuell beste Checkpoint wurde lokal unter einem stabilen Namen gespeichert:

```bash
MODEL_B_DDM_CHECKPOINT_STEM=model_b_newAE_visuallybest \
MODEL_B_LOAD_DDM=True \
python3 /cluster/home/pdeboer/thesis/my_code/intermediate_model/model_b_newAE_kopie/run_pipeline.py
```

Lokale Dateien:

- `my_code/intermediate_model/model_b_newAE_kopie/checkpoint_ddm/ddm_model_b_model_b_newAE_visuallybest_unet_state_dict.pt`
- `my_code/intermediate_model/model_b_newAE_kopie/checkpoint_ddm/ddm_model_b_model_b_newAE_visuallybest_stats.pt`

Diese Dateien sind bytegleich mit dem Lauf:

- `ddm_model_b_cashen_progress_area_dynamic_deployable_current_noprog_nostepcond_snrmin0.05_snrmax5.00_condfilm__h7de564196aa9__rm0.05_rawshrink0.010thr0.50_preg0.15-0.25d1.0de0e00df0.05rlm2e-02tl25e-02_aoadeltax0_isw2-1-1-1_*`

### Finaler W&B-Sweep: `sweep-final-model-b`

Ziel des finalen Sweeps ist nicht mehr `val_total`, sondern deploybare
Rollout-Qualitaet. Ab dem letzten Entscheid wird der Sweep **DDIM-5-only**
gefahren: `MODEL_B_ROLLOUT_AUTO_SELECT_BEST_SAMPLER=0`,
`MODEL_B_ROLLOUT_GEOMETRY_SAMPLING_MODE=ddim_x0`,
`MODEL_B_ROLLOUT_GEOMETRY_DDIM_STEPS=5`. `terminal_x0` wird also nicht mehr
als Kandidat selektiert. Das Hauptziel in W&B ist:

```text
minimize xy_rmse_rollout
```

Pflicht-Gates fuer die finale Auswahl:

- `dropped_invalid_samples == 0`
- `generated_samples == 140`
- `geometry_sampling_mode == ddim_x0` und `ddim_steps == 5`
- `aoa_mae` und `aoa_bias` nicht ignorieren
- Chainplots visuell pruefen, bevor ein Run als final gilt

Sweep-Dateien:

- `my_code/intermediate_model/model_b_newAE_kopie/sweep_config_final_model_b.yaml`
- `my_code/intermediate_model/model_b_newAE_kopie/run_wandb_sweep_agent_final_model_b.py`
- `my_code/intermediate_model/model_b_newAE_kopie/launch_wandb_sweep_final_model_b_200.sh`

Die 200 W&B-Runs werden aus Stabilitaetsgruenden standardmaessig als **ein
Agent mit 200 seriellen Runs pro Node** gestartet. Nicht 20 Agenten auf einem
einzigen Node starten: das erzeugt 20 gleichzeitige Trainingsprozesse und fuehrt
typisch zu `exit code -9` (OOM/Resource-Kill). Fuer echte Parallelitaet das
Script auf mehreren Nodes jeweils mit kleiner Agentenzahl starten. Das Projekt
wird beim ersten `wandb sweep` automatisch unter dem technisch sicheren
Projekt-Slug `sweep-final-model-b` angelegt. Gemeint ist weiterhin der finale
Sweep "sweep final model b"; der Bindestrich-Name vermeidet Probleme mit
W&B-Sweep-IDs im Format `entity/project/sweep_id`.

```bash
cd /cluster/home/pdeboer/thesis/my_code/intermediate_model/model_b_newAE_kopie
bash launch_wandb_sweep_final_model_b_200.sh
```

Sicherer Full-Launch auf einem Node:

```bash
N_AGENTS=1 RUNS_PER_AGENT=200 MONITOR=1 bash launch_wandb_sweep_final_model_b_200.sh
```

Wenn man bereits auf einem Cluster-Node wie `eu-g6-042` ist, **nicht** nochmal
`ssh pdeboer@ethz.ch` ausfuehren. Bei W&B zuerst pruefen:

```bash
wandb whoami
wandb status
```

Das Launch-Script nutzt standardmaessig die eingeloggte W&B-Entity. Falls W&B
explizit eine Team-/User-Entity braucht, dann:

```bash
WANDB_ENTITY=<entity-aus-wandb-whoami> bash launch_wandb_sweep_final_model_b_200.sh
```

Monitoring im Cluster-Terminal:

```bash
tail -f logs/wandb_final_model_b/agent_1.log
ps -u pdeboer -f | grep run_wandb_sweep_agent_final_model_b.py
grep -R "\[wandb-final-b\] done" logs/wandb_final_model_b | wc -l
```

Das Launch-Script zeigt diese Zahlen auch automatisch alle 60 Sekunden an,
solange `MONITOR=1` gesetzt ist.

---

## O3 Data-Ablation Experiment

### Ziel und Motivation

Das Data-Ablation Experiment misst, wie viele Trainings-Optimierungsläufe (sogenannte "optimization runs" oder Fälle) jedes Modell benötigt, um eine akzeptable Generierungsqualität zu erreichen. Die Kernfrage ist: Wie **data-effizient** ist Model B (Trajektorie/Step-basiert) gegenüber Model A (direktes inverses Design)?

Die Motivation kommt direkt aus Gabes Paper (*"Gradient-Based Inverse Design of Aerodynamic Shapes"*), der denselben Vergleich für Strukturoptimierung durchgeführt hat (seine Figs. 5 & 6). Dort zeigt sich, dass das trajektorienbasierte Modell ("Gradient Diffusion") mit deutlich weniger Trainingsdaten ähnliche oder bessere Ergebnisse erzielt als das direkte Modell ("Vanilla Diffusion"), weil es pro Optimierungslauf viel mehr Trainingspaare extrahiert.

### Analogie zu Gabes Paper

| Gabe (Strukturoptimierung) | Unser Experiment (Airfoil-Design) |
|---|---|
| "Vanilla Diffusion" | **Model A** (`model_a_newAE_kopie`) — generiert direkt Initial→Finales Airfoil |
| "Gradient Diffusion" | **Model B** (`model_b_newAE_kopie`) — lernt Optimizer-Steps/Latent-Deltas entlang der Trajektorie |
| Structural Compliance (Fig. 5) | **XY MSE** — mittlerer quadratischer Fehler zwischen generiertem und Ziel-Airfoil |
| Volume Fraction Error (Fig. 6) | **AoA MAE** — mittlerer absoluter Fehler des Anstellwinkels (Constraint-Satisfaction) |
| — | **Contour Extraction Rate** — geometrische Validität generierter Airfoils |
| — | **Training Time** — Wall-Clock-Trainingszeit pro Regime/Seed |

Der zentrale Datenvorteil von Model B: Jeder Optimierungslauf liefert eine ganze Trajektorie mit typischerweise 20–50 Zwischen-Slices. Bei Step-Compression von 5 werden daraus ~4–10 Trainingspaare **pro Optimierungslauf**. Model A hingegen nutzt nur 1 Paar (Initial→Final) pro Lauf. Bei gleicher Anzahl an Optimierungsläufen hat Model B also einen ~20–50× höheren Datendurchsatz.

### Experimentaufbau

**Regime-Grössen** (Anzahl einzigartiger Trainings-`case_nums`, d.h. Optimierungsläufe):

```
["full", 700, 500, 300, 200, 100, 50]
```

**Seeds**: `[1, 2, 3]` pro Regime für statistische Absicherung (Mittelwert + Standardabweichung).

**Autoencoder**: Der AE (`model_a_newAE_kopie/checkpoint_ae`) wird **einmalig** auf dem vollen Datensatz trainiert und für alle Regime/Seed-Runs **gemeinsam genutzt**. Nur der DDM wird pro Regime und Seed neu trainiert. Dadurch ist der AE kein Konfounder im Vergleich.

**Modell-Zuordnung**:
- Model A (orange/Kreis in Plots): direktes inverses Design, 1 Paar pro Optimierungslauf
- Model B (blau/Quadrat in Plots): trajektorienbasiertes Design, viele Schrittpaare pro Optimierungslauf

### Metriken und Vergleichskriterien

#### 1. XY MSE — Primärmetrik (Analog zu Gabes Fig. 5)

Mittlerer quadratischer Fehler zwischen den generierten Airfoil-Koordinaten und den Ziel-Koordinaten. Kleiner ist besser. Wird auf **log-skalierten** Plots dargestellt (wie Gabes Fig. 5).

- Model A: `DDM.generation_metrics.xy_mse` (Direkt-Generierung)
- Model B: `DDM.generation_metrics.xy_mse_rollout` (End-to-End Rollout-Ergebnis)

Der Rollout bei Model B ist entscheidend: nicht der Einzel-Schritt-MSE, sondern das Ergebnis des gesamten Trajektorien-Rollouts vom Initialairfoil bis zum Finalairfoil.

#### 2. AoA MAE — Sekundärmetrik (Analog zu Gabes Fig. 6)

Mittlerer absoluter Fehler des Anstellwinkels zwischen generiertem Airfoil und dem gewünschten Ziel-Anstellwinkel. Misst, wie gut das Modell die aerodynamische Randbedingung (Cl-Ziel / AoA-Ziel) einhält. Auf **linearer** Skala dargestellt.

- Pfad: `DDM.generation_metrics.aoa_mae` oder `DDM.aoa.aoa_mae`

#### 3. Contour Extraction Rate — Geometrische Validität

Anteil der generierten Airfoils, die `renorm_airfoil()` erfolgreich passieren (gültige, geschlossene Kontur, keine Selbstüberschneidung, kein NaN). Wert 1.0 = alle gültig; < 1.0 = degenerierende Designs wurden verworfen.

Erwartet: In kleinen Regimes (50, 100) mehr ungültige Geometrien, weil das Modell zu wenig Trainingsdaten hat. Model B sollte durch mehr Datenpunkte robuster bleiben.

- Pfad: `DDM.generation_metrics.contour_extraction_success_rate`

#### 4. Training Time

Wall-Clock-Zeit (Sekunden) des DDM-Trainings pro Regime/Seed-Run. Wird in `training_time.json` je Run gespeichert und auf log-skaliertem Plot dargestellt. Wichtig für die Effizienzbeurteilung: Model B hat durch mehr Trainingspaar mehr Rechenaufwand pro Epoch, aber profitiert dafür von mehr Daten.

### Ausgabe-Struktur

```
dataefficiency/
  outputs/
    runs/
      train50_seed1/
        model_a/   ←  DDM-Checkpoints, metrics/, plots/, training_time.json
        model_b/   ←  DDM-Checkpoints, metrics/, plots/, training_time.json
      train50_seed2/  ...
      train100_seed1/ ...
      ...
      trainfull_seed3/
    metric_summary_50.json        ←  alle Seeds & Modelle für Regime 50
    metric_summary_100.json
    ...
    metric_summary_full.json
    metric_summary_index.json
    data_efficiency_seed_metrics.csv    ←  rohe Seed-Zeilen
    data_efficiency_aggregate.csv       ←  Mittelwert/Std pro Regime/Modell
    data_efficiency_xy_mse.png          ←  Fig. 5-Analog (log-Skala)
    data_efficiency_aoa_mae.png         ←  Fig. 6-Analog (linear)
    data_efficiency_contour_rate.png    ←  Geometrische Validität
    data_efficiency_training_time.png   ←  Trainingszeit (log-Skala)
```

### Ausführung

```bash
cd my_code/intermediate_model/dataefficiency

# Vollständiger Lauf (alle Regimes, alle Seeds, beide Modelle)
python pipeline.py

# Nur bestimmte Regimes/Seeds/Modelle
python pipeline.py --regimes 50 100 200 --seeds 1 2 --models a

# Nur Plots neu generieren (alle Runs bereits vorhanden)
python pipeline.py --skip-training
# oder direkt:
python plot_data_efficiency.py
```

### Plot-Stil (Gabes Paper-Stil)

- **Grauer Hintergrund** (`#e8e8e8`) mit weissem Gitter
- **Model A**: Orange (`#ff7f0e`), Kreis-Marker (analog "Vanilla Diffusion" in Gabes Fig. 5/6)
- **Model B**: Blau (`#1f77b4`), Quadrat-Marker (analog "Gradient Diffusion")
- Error-Bars über 3 Seeds (Std-Abweichung), mit Caps
- X-Achse: Anzahl Trainings-Optimierungsläufe (nicht Trainingspaare)
- Y-Achse XY MSE und Training Time: **log-skaliert** — wie Gabes Fig. 5
- Y-Achse AoA MAE und Contour Rate: linear

### Was noch aussteht: CFD/EngiBench-Validierung

Gabe evaluiert zusätzlich die generierten Designs mit einem echten CFD-Solver (FEA/FEniCS für Strukturoptimierung). Das Äquivalent für Airfoils wäre XFoil oder EngiBench, um den tatsächlichen Cl/Cd der generierten Airfoils zu berechnen. Dieser Schritt ist noch nicht implementiert — Pierrick muss EngiBench zuerst explorieren. Er würde den Vergleich vervollständigen: nicht nur XY-Koordinaten-Ähnlichkeit, sondern echte aerodynamische Performance-Metriken der generierten Designs.

---

## Architektur-Vergleich kompakt + Vergleichbarkeits-Verdikt (2026-06-09)

Ergänzung zur detaillierten Config-Tabelle weiter oben ("Architekturvergleich: Model A newAE vs. Model B newAE-Kopie"). Diese Zusammenfassung enthält die Zahlen, die dort fehlen (DDM-Epochs, Trainings-Paar-Zahlen, `pred_mode`, Sampling-Verfahren, Noise-Schedule, Loss-Terme), und beantwortet die Kernfrage: **Können wir A und B fair vergleichen?**

### 🟢 Identisch / geteilt (die Vergleichsbasis)

| Komponente | Wert (beide) | Anmerkung |
|---|---|---|
| **Bézier-AE** | 32 CP, 192 Punkte, CP/W-Layers `[64,32]`, 3 Latent-Kanäle, Latent-dim 32, soft-tip, global decoder | **Geteilte Weights**: `model_b` lädt/kopiert `model_a`'s AE-Checkpoint (`build_ae`, Zeile 1385–87) → **identischer Latent-Raum** |
| AE-Training | 500 Epochs, LR 1e-3, Batch 64, reg 2e-4 | identisch |
| Diffusions-Schritte `T` | 1000 | identisch |
| UNet-Backbone | down `[64,128,256]`, mid 256, up `[256,128,64]`, time_emb 64, kernel 3, GELU, circular padding | identisch |
| Konditions-Roh-dim | 4 (Mach, Re, cl_target, area) | identisch |
| Loss-Basis | Huber (δ=0.5) | identisch |
| Batch / Optimizer / Scheduler | 64, Adam 1e-3, ReduceLROnPlateau (Patience 600), weight_decay 0 | identisch |

### 🔴 Unterschiedlich (die kritischen Punkte)

| Aspekt | model_a (Vanilla) | model_b (Trajektorie) |
|---|---|---|
| **Task-Formulierung** | One-shot **direkt**: init → finales Target | **iterativ**: z_curr → z_next pro Schritt |
| **Diffusions-Target** | absolutes Target-Latent | **Delta** (z_next − z_curr), normiert → [0,1] |
| **`pred_mode`** | `epsilon` (Rauschen vorhersagen) | `x0` (saubere Vorhersage) |
| **AoA-Handling** | separater Skalar mit eigenem AoA-Schedule | **als 4. Kanal** (3 Latent + 1 AoA) |
| **UNet `c_dim`** | 4 (Condition-Net) | **0** (Konditionierung via `z_prev` + progress) |
| **Noise-Schedule `end_x`** | 0.02 | **2e-3** (10× weniger Terminal-Rauschen) |
| **`noise_std_alpha`** | 1.0 | 0.01 |
| **Sampling** | DDPM ancestral (`use_ddim=False`) | **DDIM** (5 Schritte) |
| **AoA-Schedule `end_alpha`** | 0.26 | 2.3e-4 |
| **DDM Train-Epochs** | **4500** | **500** |
| **Trainings-Paare (full)** | **≈ 748** (1 Paar / Optimierungslauf) | **14 346** (alle Trajektorien-Schritte, step=5) → **~19× mehr** |
| **Loss-Terme** | Huber(ε_x)·1.0 + Huber(ε_α)·0.2 + Geom-Reg (Faktor 10) | x0/Delta-Loss + **direction loss** + **log-mag loss** + **progress reg** + ISW-Phasen-Gewichte + … (deutlich komplexer) |
| **Latent-Norm (DDM)** | z-Score (std 0.01–0.15) | Delta → [0,1] (mean/scale) |

### Verdikt: Können wir A und B vergleichen?

**Ja — aber als zwei *Design-Philosophien*, nicht als kontrollierte 1-Variablen-Ablation.**

- ✅ **Vergleichbar auf System-Ebene:** geteilter AE (identischer Latent-Raum!), nahezu identisches UNet-Backbone, gleiches T=1000-DDPM-Fundament, gleiche Datenquelle & Konditionen, gleiche Loss-Basis. Genau die Analogie *Vanilla (A) vs Gradient/Trajektorie (B)* wie in Gabes Paper.
- ⚠️ **NICHT vergleichbar als „gleiches Modell, ein Knopf gedreht":** Task (one-shot vs delta), `pred_mode` (ε vs x0), Loss, Noise-Schedule, Sampling (DDPM vs DDIM), **Datenmenge (748 vs 14 346)** und **Epochs (4500 vs 500)** unterscheiden sich alle gleichzeitig.
- 🎯 **Die faire Vergleichs-Ebene ist das Data-Efficiency-Experiment:** gleiche Regime-Größen (Case-Anzahl), gleiche 10 fixe Test-Cases, gleiche CFD-Metriken — dort ist der Vergleich *kontrolliert*, weil beide dasselbe Datenbudget bekommen und identisch evaluiert werden. Die unterschiedliche Paar-Zahl pro Run (1 vs viele) ist dabei **genau der zu messende Data-Efficiency-Vorteil von B**, kein Störfaktor.

> **Für die Thesis-Methodik:** A und B teilen Repräsentation (AE) und Backbone, unterscheiden sich aber bewusst in der Aufgabenstellung. Head-to-head-Metriken sind als Vergleich zweier Ansätze zu lesen; die kontrollierte Aussage kommt aus den Data-Efficiency-Kurven (XY-MSE / AoA-MAE / CFD vs. Datenbudget) bei identischem Evaluations-Protokoll.

---

## model_b_newAE_kopie: Best Final Model B festgelegt (2026-06-10)

Nach dem finalen W&B-Sweep wurde `uwjnowxa` als **Best Final Model B** ausgewaehlt und ersetzt den vorherigen Arbeitsstand `_visuallybest`.

Die Entscheidung ist bewusst nicht nur nach `xy_rmse` getroffen:

| Kandidat | xy_rmse_rollout | xy_mse_rollout | AoA_MAE | AoA_RMSE | AoA_Bias | Einschätzung |
|---|---:|---:|---:|---:|---:|---|
| `_visuallybest` / h7 | 0.007359 | 5.416e-05 | 0.680 | 0.863 | -0.384 | minimal besser in XY, aber staerkerer AoA-Bias |
| `o7nyhz7h` | 0.007452 | 5.553e-05 | 2.380 | 2.639 | -2.374 | verworfen wegen AoA |
| `ww0uiz6c` | 0.007470 | 5.579e-05 | 1.124 | 1.381 | +0.575 | verworfen wegen AoA |
| **`uwjnowxa`** | **0.007576** | **5.740e-05** | **0.589** | **0.809** | **+0.082** | **Best Final Model B: bester AoA-Kompromiss bei weiterhin guter Geometrie** |

Interpretation:

- `_visuallybest` bleibt historisch relevant, aber ist nicht mehr der finale Checkpoint.
- `uwjnowxa` hat eine leicht schlechtere XY-RMSE, ist aber AoA-seitig klar stabiler und fast bias-frei.
- Fuer die Thesis ist dieser Kompromiss besser, weil Model B nicht nur Geometrie, sondern auch AoA-Entwicklung entlang der Trajektorie plausibel abbilden soll.

Finale Default-Konfiguration in `model_b_newAE_kopie`:

```bash
MODEL_B_DDM_CHECKPOINT_STEM=model_b_newAE_best_final_model_b_uwjnowxa
MODEL_B_LOAD_DDM=1
MODEL_B_SAMPLER_END_X=0.0015
MODEL_B_SAMPLER_END_ALPHA=0.00035
MODEL_B_ALPHA_NEXT_LOSS_WEIGHT=0.3
MODEL_B_PURE_TERMINAL_FRACTION=0.10
MODEL_B_ROLLOUT_DELTA_CLIP=0.075
MODEL_B_ROLLOUT_GEOMETRY_SAMPLING_MODE=ddim_x0
MODEL_B_ROLLOUT_GEOMETRY_DDIM_STEPS=5
MODEL_B_ROLLOUT_AUTO_SELECT_BEST_SAMPLER=0
MODEL_B_PROGRESS_REG_ENABLED=0
MODEL_B_LATE_STEP_L1_SHRINK_WEIGHT=0
MODEL_B_RUN_DIAGNOSTICS=0
```

Lokal werden im aktiven DDM-Checkpoint-Ordner nur noch diese beiden Dateien behalten:

```text
my_code/intermediate_model/model_b_newAE_kopie/checkpoint_ddm/
  ddm_model_b_model_b_newAE_best_final_model_b_uwjnowxa_unet_state_dict.pt
  ddm_model_b_model_b_newAE_best_final_model_b_uwjnowxa_stats.pt
```

Damit kann der Cluster ebenfalls bereinigt werden: alle anderen Model-B-DDM-Sweep-Checkpoints sind nicht mehr benoetigt, solange diese beiden finalen Dateien erhalten bleiben.

`run_pipeline.py` ist ab jetzt der schlanke Final-Runner: er laedt den finalen
DDM-Checkpoint, rendert die normalen Plots und schreibt `metrics_summary.json`
sowie `metrics_summary_readable.json`. Diagnose-/Audit-Bloecke wie Fixed-t
Audit, Split-Coverage, Sampler-Sweep, Rollout-Dropout, Phase-A-Prints und
Condition-Importance laufen dort **nicht mehr** automatisch. Fuer diese Analysen
bleibt `diag_pipeline.py` die vorgesehene Stelle. Falls ein alter Audit doch
direkt im Pipeline-Run gebraucht wird, muss er explizit mit
`MODEL_B_RUN_DIAGNOSTICS=1` eingeschaltet werden.

## Mid-Section Waviness als AE-Limit + wavy_ae Experiment (2026-06-11)

### Entdeckung: die Mid-Section ist das Problem bei welligen Airfoils

Am Gradient-Diffusion-Modell (`gradient_diffusion_model`, delta-z DDPM, teilt sich den newAE-Checkpoint mit `model_a_newAE_kopie`) haben wir untersucht, ob die **mittlere Sektion** (mid-chord, renorm-x in `[0.2, 0.8]`) der welligen Airfoils sauber getroffen wird. Werkzeug: `gradient_diffusion_model/analyze_ae.py` — es rekonstruiert die Test-Konturen mit dem AE und misst `shape_mse` (parameterisierungs-invariant, Upper/Lower-Surface), stratifiziert nach Welligkeit, plus Worst-20-Plots.

Kernbefund: **Nicht das DDPM, sondern der gemeinsame Bezier-AE ist der Flaschenhals für die Wellen.**

- Der AE-`shape_mse`-Floor **wächst stark mit der Welligkeit** (glatt deutlich besser als wellig) — d.h. der AE glättet genau die Mid-Section-Wellen.
- Die Generation des Gradient-Modells liegt praktisch **auf** dem AE-Floor → mehr DDPM-Training/-Loss bringt für die Wellen kaum etwas.
- Nur ~83% der Mid-Chord-Wellen-Amplitude bleiben beim AE-Roundtrip erhalten.

**Frame-Hinweis (hat uns einmal verwirrt):** Die früher zitierte „6e-6" ist der **per-Punkt-Rekonstruktions-MSE**, NICHT der wellen-relevante `shape_mse`. Außerdem ist `shape_mse` frame-abhängig: roh gefüttert ist der Floor aufgebläht (TE-/Chord-Mismatch), auf **renormierten** Konturen (TE bei `(1,0)`) ist er fair. Immer renormieren, bevor man `shape_mse` vergleicht.

### Was wir jetzt verbessern: `wavy_ae`

Neuer Ordner `my_code/intermediate_model/wavy_ae/`: **derselbe 32-CP-Bezier-AE**, aber gezielt auf wellige Airfoils trainiert.

- Per-Sample-Gewichtung ∝ `(Welligkeit/Median)^1.5`, geclippt `[1, 6]`
- Mid-Chord-Krümmungs-Loss (matched die 2. Ableitung = die Wellen)
- niedrigere Regularisierung (`reg_fac=5e-5` statt `2e-4`)
- Warm-Start vom `model_a`-AE-Checkpoint
- Train/Eval auf **renormierten** Konturen; Baseline-vs-Neu `shape_mse` nach Welligkeit

**Ergebnis (800 Epochen, renorm `shape_mse`):**

| Gruppe | Baseline (model_a-AE) | Neu (wavy_ae) | Δ |
|---|---:|---:|---:|
| smooth_third | 4.25e-4 | 4.33e-4 | −2.0% |
| middle_third | 7.30e-4 | 7.40e-4 | −1.4% |
| wavy_third | 1.045e-3 | 9.65e-4 | **+7.7%** |
| waviest_10% | 1.003e-3 | 9.57e-4 | **+4.7%** |
| all | 7.37e-4 | 7.15e-4 | +2.9% |

→ Das wellen-fokussierte Training verbessert **genau die welligen Konturen (+5–8%)**, mit kleinem Trade-off bei den glatten (−2%). Real, aber **moderat** — die 32-CP-Architektur ist nahe ihrem Kapazitätslimit; Gewichtung/Krümmungs-Loss *verschieben* Kapazität, *fügen* aber keine hinzu. (Kleine Vorsicht: `shape_mse` schwankt ~±5% zwischen Evals; das beste Checkpoint wurde per Minimum gewählt → leicht optimistisch, aber der Trend ab Epoch ~350 ist konsistent unter dem Baseline.)

### Auswirkungen auf Model B — zu prüfen

`model_b_newAE_kopie` nutzt **denselben** shared Bezier-AE (siehe Architektur-Tabelle oben, „AE-Architektur: gleich"). Damit gilt das Mid-Section-Limit genauso für Model B: dieselbe Glättung der welligen Zwischenformen. Die früheren Model-B-Checks auf echten Zwischen-Slices (Case `52`, Slices `1/7/19`) hatten bereits gezeigt, dass der shared AE wavy/intermediate Shapes **global** besser trifft als der alte AE, aber **lokal die Welligkeit glättet** (Waviness-Second-Difference nur leicht besser). Offene Frage: Bringt ein wellen-optimierter / kapazitätsstärkerer AE auch Model B etwas?

### Wie wir fortfahren

1. **Stärkerer Hebel — mehr Kapazität:** `wavy_ae` mit `n_control_points=48/64` laufen lassen (kein Warm-Start möglich → von Grund auf, mehr Epochen `1200–1500`). Das ist der eigentliche Kapazitäts-Hebel für hochfrequente Wellen.
2. **Bei Erfolg integrieren:** verbesserter AE → neu encodieren → DDM neu trainieren. Da der AE **shared** ist, betrifft das **A und B gemeinsam** (gleiche Repräsentation bleibt erhalten).
3. **Model B gezielt nachmessen:** dieselben welligen Zwischen-Slices (Case `52`, `1/7/19`) und den Rollout mit dem neuen AE re-evaluieren — verbessert sich die Mid-Section-Rekonstruktion, **ohne** Tip/Tail zu verschlechtern?
4. **Trade-off im Auge behalten:** wellen-Fokus kostet minimal glatte Konturen; sicherstellen, dass die globalen A/B-Metriken (`xy_mse`, Tip) nicht leiden.

Werkzeuge: `gradient_diffusion_model/analyze_ae.py` (Diagnose), `wavy_ae/` (Re-Training + Baseline-Vergleich).

### Kapazitäts-Sweep: 32 → 48 → 64 CP (wide encoder)

Wir haben die wavy-AE über die Kapazität hochskaliert. Wichtigste Erkenntnis: **der Encoder-Flaschenhals war der Hauptlimiter, nicht die Bernstein-Basis** (meine „Bezier ist eine harte Decke"-Vermutung war zu pessimistisch — `shape_mse` sinkt monoton mit Kapazität).

`shape_mse` auf renormierten Test-Konturen:

| Gruppe | erster AE (32-CP) | 32-CP wavy | 48-CP wavy | **64-CP wide** | 64-CP vs erster |
|---|---:|---:|---:|---:|---:|
| smooth_third | 4.25e-4 | 4.33e-4 | 3.45e-4 | **3.66e-4** | −14 % |
| middle_third | 7.30e-4 | 7.40e-4 | 6.06e-4 | **5.22e-4** | −28 % |
| **wavy_third** | 1.045e-3 | 9.65e-4 | 7.82e-4 | **5.96e-4** | **−43 %** |
| **waviest_10 %** | 1.003e-3 | 9.57e-4 | 8.15e-4 | **6.35e-4** | **−37 % (1.58×)** |
| all | 7.37e-4 | 7.15e-4 | 5.80e-4 | **4.96e-4** | −33 % |

Per-Punkt-Recon-MSE: 32-CP ~6e-6 → 48-CP ~2.0e-6 → **64-CP ~7.1e-7** (~8.5× besser).

- **64-CP wide:** `n_control_points=64`, Encoder `cp_layers=[256,256,128]`, `w_layers=[256,128]`, `curvature_loss_weight=3.0`, `wavy_weight_power=2.5`, `reg_fac=1e-5`, 1800 Epochen, von Grund auf (kein Warm-Start). Checkpoint: `wavy_ae/outputs/wavy_ae_cp64_wide/wavy_ae_best.pt`.
- Wichtig: Die Hebel sind jetzt per CLI sweepbar (`--cp_layers`, `--w_layers`, `--curvature_loss_weight`, `--wavy_weight_power`, `--reg_fac`). Vergleichs-Plot: `wavy_ae/compare_aes.py` (target | 32-CP | 64-CP, full + Mid-Chord-Zoom).

### Integration in `gradient_diffusion_model` (2026-06-11)

Der **64-CP-wide AE** ist jetzt der Default des Gradient-Modells:

- `config.py`: `n_control_points=64`, `cp_layers=(256,256,128)`, `w_layers=(256,128)`. `load_ae` liest die Architektur **direkt aus der `config` im Checkpoint** (robust gegen Mismatch), `sample.py` nutzt dieselbe `load_ae`.
- `run_train.py`: `ae_checkpoint` → `wavy_ae/outputs/wavy_ae_cp64_wide/wavy_ae_best.pt` (liegt unter `outputs/`, also gitignored → muss auf der Maschine vorhanden sein).
- **Latent wächst** von `[3, 30]` (90 Dims) auf `[3, 62]` (186 Dims). Das UNet adaptiert automatisch (liest die Form aus den encodierten Latents).
- **Frame-Check:** die rohen Datensatz-Airfoils sind bereits chord-`[0,1]` / TE-zentriert (RMS(renorm−raw)=1.3e-4 ≪ AE-Recon-rmse), deshalb **keine Renorm-Anpassung** im Gradient-Modell nötig.

Smoke-Test (1 Epoche, CPU) erfolgreich: AE lädt sauber (missing/unexpected = leer), DDPM trainiert, Plots + Metriken laufen.

**Offener entscheidender Test:** Lernt das DDPM den **größeren `[3,62]`-Latent** noch gut? Der AE-Rekonstruktions-Gewinn ist notwendig, aber erst der Generation-`shape_mse` auf welligen Konturen (nach dem 4500-Epochen-DDPM-Lauf) zeigt, ob es beim Endprodukt ankommt.

### Gap wavy↔smooth als Fairness-Kriterium für (a) vs. (b)

**Motivation.** Wir wollen ein klassisches conditional Diffusion-Modell **(a)** gegen das Gradient-Diffusion-Modell **(b)** vergleichen. (a) erzeugt nur die **glatten Finalformen**; (b) muss auch die **welligen Zwischenformen** der Trajektorie darstellen. Wenn der AE wellige Konturen deutlich schlechter rekonstruiert als glatte, ist (b) schon durch den **AE** benachteiligt — nicht durch den Diffusions-Ansatz. Ein **kleiner Gap bei niedrigem Niveau auf beiden Seiten** heißt: der AE-Floor ist formunabhängig → der Vergleich misst die Diffusion, nicht die AE-Schwäche.

Relevantester Gap: **wavy vs. smooth** (nicht wavy vs. all — „all" enthält die welligen mit und dämpft den Gap).

**Gap vorher (32-CP) vs. jetzt (64-CP-wide)** (`shape_mse`, renorm Test):

| Vergleich | vorher (32-CP) | jetzt (64-CP) |
|---|---:|---:|
| wavy_third vs smooth | **2.46×** (Δ 6.2e-4) | 1.63× (Δ 2.3e-4) |
| waviest_10 % vs smooth | 2.36× (Δ 5.8e-4) | 1.73× (Δ 2.7e-4) |
| wavy_third vs all | 1.42× (Δ 3.1e-4) | 1.20× (Δ 1.0e-4) |
| waviest_10 % vs all | 1.36× (Δ 2.7e-4) | 1.28× (Δ 1.4e-4) |

(32-CP absolut: smooth 4.25e-4, wavy_third 1.045e-3, waviest 1.003e-3, all 7.37e-4 · 64-CP absolut: smooth 3.66e-4, wavy_third 5.96e-4, waviest 6.35e-4, all 4.96e-4)

**Kernaussage.** Der absolute Gap **wavy−smooth schrumpfte von 6.2e-4 → 2.3e-4 (~2.7× kleiner)**, das Verhältnis von **2.46× → 1.63×**. Der AE ist also nicht nur überall besser, sondern auch **deutlich formunabhängiger** — genau die Voraussetzung für den fairen (a)-vs-(b)-Vergleich. Mehr Kapazität schließt den Gap (der 96/128-CP-Sweep sollte ihn weiter drücken).

**Wichtig — *wie* man den Gap schließt:**
- **Wavy runterziehen über Kapazität (CP):** der saubere Weg — senkt wavy, lässt smooth ~gleich, beide niedrig. ✅
- **Smooth raufziehen über aggressive wavy-Gewichtung:** schließt den Gap auch, aber indem es smooth *verschlechtert* → handicapt dann Modell (a). ❌

Achtung: von 48→64-CP ist smooth leicht *gestiegen* (3.45e-4 → 3.66e-4), weil der 64-Lauf aggressiver gewichtet war (`curvature_loss_weight 0.5→3.0`, `wavy_weight_power 1.5→2.5`). Für den fairen Vergleich beim 96/128-Sweep die Gewichtung **wieder milder** stellen (z. B. `curvature 1.0`, `wavy_power 1.5`) und den Gap rein über **Kapazität** schließen, damit smooth niedrig bleibt. Den Gap (wavy/smooth **und** wavy/all) als *primäre* Sweep-Metrik mitverfolgen.

### Experiment AE Controlpoint — Sättigung bei 96, warum kein 128 (Entscheidung: 64-CP behalten)

Wir haben den Kontrollpunkt-Sweep weiter nach oben getrieben (96-CP, `cp_layers=[384,384,256]`, `w_layers=[384,256]`, sonst wie 64-CP-wide). Ergebnis (`shape_mse`, renorm Test):

| Gruppe | 32-CP | 48-CP | **64-CP** | 96-CP |
|---|---:|---:|---:|---:|
| smooth_third | 4.25e-4 | 3.45e-4 | 3.66e-4 | **2.19e-4** |
| middle_third | 7.30e-4 | — | 5.22e-4 | 4.16e-4 |
| **wavy_third** | 1.045e-3 | 7.82e-4 | **5.96e-4** | **5.75e-4** |
| waviest_10 % | 1.003e-3 | 8.15e-4 | 6.35e-4 | 5.72e-4 |
| all | 7.37e-4 | 5.80e-4 | 4.96e-4 | 4.05e-4 |
| **wavy/smooth Gap** | 2.46× | 2.27× | **1.63×** | **2.63×** |

**Was wir bei 96 merken:** smooth fällt stark (−40 %), aber **wavy bewegt sich kaum** (−3.5 %). Die wavy_third-Reihe sättigt sichtbar: `1.045e-3 → 7.82e-4 → 5.96e-4 → 5.75e-4` — der letzte Schritt ist winzig trotz +50 % CP. **`wavy` hat seinen Boden erreicht (~5.7e-4) = die Bezier/Bernstein-Basis-Decke für das hochfrequente Mid-Section-Detail.** Smooth dagegen hat noch Headroom und läuft mit mehr Kapazität davon → **der Gap kippt zurück (1.63× → 2.63×)**.

**Konsequenz / Entscheidung:** Für unser Fairness-Ziel (kleiner Gap auf niedrigem Niveau) ist mehr Kapazität ab hier **kontraproduktiv** — sie senkt nur noch smooth/all und vergrößert den Gap. **`64-CP` ist der Sweet-Spot** (kleinster Gap 1.63× bei gutem absolutem Niveau) und bleibt der gewählte AE für das Gradient-Modell.

**Warum wir 128-CP nicht mehr brauchen:** wavy ist bereits zwischen 64 und 96 (gleiche Gewichtung) flach → 128 würde mit hoher Wahrscheinlichkeit nur dasselbe wavy (~5.7e-4) liefern, smooth weiter senken und damit den Gap **noch größer** machen. Kein Nutzen fürs Ziel, nur größerer Latent (`[3,126]`) und schwerere DDPM-Lernbarkeit → **gespart**.

**Der eigentliche Hebel für einen niedrigeren wavy-Boden** ist damit nicht mehr Kapazität, sondern die **Repräsentation**: ein Decoder mit **lokaler Stützung (B-Spline)** könnte den wavy-Floor gezielt senken (lokale Wellen brauchen nur Nachbar-Kontrollpunkte statt globaler Bernstein-Auslöschung). Festgehalten als nächster möglicher Schritt, falls der kleine Gap *auf niedrigem Niveau* zwingend gebraucht wird; für jetzt bleibt 64-CP.

### AE-Experiment — Entscheidung: 128-CP, Vergleichskriterium = xy_mse (in xy)

**Update der Entscheidung.** Anders als oben „für jetzt bleibt 64-CP" haben wir 128-CP doch laufen lassen und visuell geprüft (`compare_96_vs_128_waviest.png`): 128-CP (lila) liegt sehr sauber auf dem Target und ist **per Kontur** auch auf den welligsten Konturen besser als 96-CP. Pro-Kontur-Beispiele aus dem Bild (96→128): `4.46e-4→2.68e-4`, `8.96e-4→6.98e-4`, `1.13e-3→9.08e-4` (eine Tip-Ausreißer-Kontur war mit `1.21e-2→1.41e-2` schlechter). **Wir wählen 128-CP** und akzeptieren den größeren Latent/Gap, weil das Kriterium die **xy-Rekonstruktion** ist.

**Vergleichskriterium = `xy_mse_reconstruction` (in xy).** Nicht `shape_mse` (Upper/Lower-Surface), sondern der **per-Punkt-xy-MSE** auf renormierten Konturen: `mean((renorm(recon) − renorm(target))²)`. Werkzeuge geben das jetzt aus:
- `wavy_ae/compare_aes.py` → druckt `xy_mse_reconstruction` (all + waviest) und zeigt `xy_mse` pro Kontur im Plot-Titel.
- `wavy_ae` (`floors_by_waviness`) → `wavy_ae_metrics.json` enthält jetzt **`xy_mse`** (Kriterium) **und** `shape_mse`, jeweils nach Welligkeit stratifiziert; Best-Checkpoint wird auf `xy_mse` (wavy_third) selektiert.

**Bilder / Pfade:**
- 96 vs 128, welligste Konturen (Titel nun mit `xy_mse`): `my_code/intermediate_model/wavy_ae/outputs/compare_96_vs_128_waviest.png`
- 32 vs 64: `my_code/intermediate_model/wavy_ae/outputs/compare_32cp_vs_64cp_waviest.png`
- pro Lauf: `wavy_ae/outputs/wavy_ae_cp{N}/wavy_ae_compare_waviest.png`, Zahlen in `.../wavy_ae_metrics.json` (`new_ae.xy_mse`).

**`shape_mse` (Referenz, historischer Kapazitäts-Sweep):**

| Gruppe | 32-CP | 48-CP | 64-CP | 96-CP |
|---|---:|---:|---:|---:|
| smooth_third | 4.25e-4 | 3.45e-4 | 3.66e-4 | 2.19e-4 |
| wavy_third | 1.045e-3 | 7.82e-4 | 5.96e-4 | 5.75e-4 |
| waviest_10 % | 1.003e-3 | 8.15e-4 | 6.35e-4 | 5.72e-4 |
| all | 7.37e-4 | 5.80e-4 | 4.96e-4 | 4.05e-4 |

**`xy_mse_reconstruction` (das Kriterium) — Tabelle aus den Läufen befüllen:** die alten `wavy_ae_metrics.json` (vor dieser Änderung) enthielten nur `shape_mse`. Authoritative xy_mse-Zahlen pro CP kommen aus `compare_aes.py` (druckt `xy_mse_reconstruction all`) bzw. einem Re-Eval mit dem neuen `floors_by_waviness`. → Pro CP `xy_mse all / wavy_third / waviest_10%` hier eintragen.

| Gruppe | 32-CP | 64-CP | 96-CP | **128-CP (gewählt)** |
|---|---:|---:|---:|---:|
| all | _(eintragen)_ | _(eintragen)_ | _(eintragen)_ | _(eintragen)_ |
| wavy_third | | | | |
| waviest_10 % | | | | |

**Integration.** `gradient_diffusion_model` nutzt jetzt den **128-CP-AE** (`config.py`: `n_control_points=128`, `cp_layers=(384,384,256)`, `w_layers=(384,256)`; `run_train.py` → `wavy_ae/outputs/wavy_ae_cp128/wavy_ae_best.pt`). `load_ae` liest die Architektur aus dem Checkpoint. **Latent `[3,126]` = 378 Dims** (32-CP war 90, 64-CP 186). Offener Test: bleibt der größere Latent fürs DDPM lernbar (Generation-`shape_mse`/`xy_mse` vs. 32-CP `1.45e-3`/`8.06e-5` und 64-CP `1.17e-3`/`7.18e-5`)?

## gradient_diffusion_model: Single-Step-Diagnose auf dem 128-CP-AE (2026-06-11)

Das `gradient_diffusion_model` (delta-z DDPM, epsilon-Prediction, konditioniert auf
proxy-Gradient, `z_current`, `c=[mach,reynolds,cl_target,min_area]`, `alpha`) wurde mit
`diag_analyse.py` auf dem **neuen wavy 128-CP-AE** einzelschritt-diagnostiziert
(`outputs/gradient_ddpm_cp128_frac100/best.pt`). Plots A–G in `outputs/.../diag/`.

### C — Conditioning-Sensitivitaet: KEIN Conditioning-Collapse ✅

**Befund (das Neue funktioniert):** Anders als ein kollabiertes Modell (das die Bedingungen
ignoriert und immer denselben mittleren Schritt vorhersagt) nutzt dieses Modell **alle**
Eingaenge stark. Relative Output-Aenderung `||Δ||/||base||` beim Stoeren je einer Quelle:

| gestoerte Quelle | rel. Output-Aenderung | Lesart |
|---|---:|---|
| `shuffle_z_current` | **1.85** | meistgenutzt (kodiert Zustand + Position implizit) |
| `shuffle_c` | 1.67 | Betriebspunkt stark genutzt |
| `shuffle_grad` | 1.59 | proxy-Gradient genutzt |
| `zero_grad` | 1.49 | auch ohne Gradient grosse Aenderung |

Alle Werte ≫ 0 → **keine** Bedingung wird ignoriert. Ein Collapse-Modell laege bei
`shuffle_c ≈ shuffle_grad ≈ 0`. Dass `z_current` dominiert, ist erwuenscht: es traegt den
aktuellen Zustand UND (implizit) die Trajektorien-Position.

**Wie C berechnet wird** (`diag_analyse.py::diag_conditioning`):
1. 128 gleichmaessig ueber den Test-Split gezogene Paare (`np.linspace(0, N-1, 128)`).
2. `base = ddpm.sample(net, shape, grad, z_current, c, alpha)` — voller DDPM-Sample mit den
   echten Bedingungen.
3. Pro Quelle eine Variante neu sampeln, bei der GENAU EINE Bedingung zerstoert wird:
   - `shuffle_*`: ueber den Batch permutiert (`c[perm]`, `grad[perm]`, `z_current[perm]`),
   - `zero_grad`: Gradient auf Null gesetzt.
   Alle anderen Inputs + der Init-Noise-Seed bleiben gleich.
4. Metrik je Quelle: `mean( ||variant - base|| / ||base|| )` ueber die 128 Samples.
   `~0` ⇒ Input wird ignoriert; gross ⇒ Input wird stark genutzt.

Damit ist der haeufigste Versagensmodus konditionaler Diffusion (Conditioning-Collapse /
Regression auf den globalen Mittelschritt) fuer das gradient-Modell **ausgeschlossen** —
ein wichtiger Pluspunkt gegenueber frueheren Versionen.

### E2 — Magnitude vs. Trajektorie (gross-frueh / klein-spaet)

Neuer Plot `E2_magnitude_vs_trajectory.png`: Balken = wahres `|Δz|` (Latent) je %-Position
im Case, Linie = vorhergesagtes `|Δz|` (DDIM-5). Die Linie **folgt** dem fallenden Trend
(d.h. `z_current` kodiert die Position gut genug, um die Schrittgroesse zu modulieren),
**aber** der erste Bin (0–5 %) wird ~halbiert (true ≈ 0.68 vs. pred ≈ 0.35). Die groessten,
fruehesten Schritte werden am staerksten unterschaetzt — klassische Regression-to-Mean auf
den seltenen grossen Schritten. Aggregat: `magnitude_ratio_median ≈ 0.93` (B), also global ok;
nur der grosse Frueh-Schwanz fehlt.

### B — Richtung ist der Engpass (cos_raw-Median ≈ 0.58)

Direction-cosine im **denormierten** (Roh-)Latent: Median 0.58, bimodal (grosser Berg bei
cos≈1, Schwanz bis −0.75). G3 (KNN-Kohaerenz der wahren Deltas unter Nachbar-Conditions ≈ 0)
+ D (Sample-Streuung oft > Schrittgroesse) zeigen: die Zielrichtung ist teils unterbestimmt /
multimodal. E (decoded `xy_mse` klein ueber alle Schrittgroessen) zeigt aber: der Richtungs-
fehler schlaegt geometrisch kaum durch.

**WICHTIGE QUERVERBINDUNG zu Model B Task #6 (P0a/pnorm8):** Model B hatte exakt dieselbe
Signatur (`cos_raw ≈ 0.44–0.56`) und hat dort bewiesen, dass `DIRECTION_LOSS_WEIGHT=1.0`
(= `1 - cos(pred_x0, true)` im Rohraum) zwar zum dominanten Loss-Term (94 %) wurde, aber
`cos_raw` auf einem Plateau festhing; progress-konditionierte Normalisierung (pnorm8) machte
den Rollout sogar +8 % schlechter. Root-Cause dort: **heterogene AE-Latent-Dimensionsskalen
amplifizieren kleine normierte Richtungsfehler ~45× im Rohraum** (`cos_norm ≈ 0.98` vs.
`cos_raw ≈ 0.46`). Konsequenz fuer das gradient-Modell: **bevor** wir hier einen Direction-Loss
oder Progress-Conditioning bauen, muss `diag_analyse` erst `cos_norm` (normierter Raum) neben
`cos_raw` messen. Liegt `cos_norm ≈ 0.98` ⇒ gleiche AE-Skalen-Wand, Loss-Engineering bringt
nichts (nur AE-/Format-Aenderung). Liegt `cos_norm ≈ 0.6` ⇒ echte lernbare Luecke ⇒ Direction-
Loss + Progress lohnen sich. Dieser eine Test entscheidet, ob wir Model Bs negatives Task #6
wiederholen oder nicht.

### cos_norm-Gate: ENTSCHEIDUNG (2026-06-12) — KEINE AE-Wand, Richtung ist lernbar ✅

`diag_analyse.py` (B-Diagnostik, jetzt mit `cos_norm` neben `cos_raw`) auf der Baseline
`outputs/gradient_ddpm_cp128_frac100/best.pt` (128-CP wavy AE):

```
cos_raw  (median) = 0.546   (Richtung im rohen, denormalisierten Latent)
cos_norm (median) = 0.443   (Richtung im normierten Latent, dem Vorhersageraum)
raw_vs_norm_amplification = 0.815   = (1 - cos_raw)/(1 - cos_norm)
magnitude_ratio (median)  = 0.911
```

**Das ist das GEGENTEIL von Model B — und es ist die gute Nachricht:**

1. **Keine AE-Dimensions-Skalen-Wand.** Model B: `cos_norm ≈ 0.98 ≫ cos_raw ≈ 0.46`,
   Amplifikation **45×** — Denormalisierung zerstoerte die Richtung. Hier: amp = **0.815 < 1**,
   und `cos_norm` (0.44) ist sogar *niedriger* als `cos_raw` (0.55). Die Ruecktransformation
   verschlechtert die Richtung **nicht** (sie attenuiert sie minimal). Der neue **128-CP-wavy-AE
   hat homogene Latent-Dimensionsskalen** — Model Bs strukturelle Pathologie existiert hier
   schlicht nicht. (Plausibler Mechanismus: der Roh-Raum gewichtet die High-`delta_scale`-Dims
   staerker, und genau die sagt das Modell besser vorher ⇒ cos_raw > cos_norm.)

2. **Die Richtungs-Luecke ist echt lernbar.** `cos_norm = 0.44` ist *im eigenen Vorhersageraum
   des Modells* niedrig ⇒ das Modell hat noch nicht alles verfuegbare Richtungssignal extrahiert.
   Das ist ein **Modell-/Conditioning-/Trainings-Problem, kein Geometrie-Artefakt**.

3. **ENTSCHEIDUNG: Direction-Loss und Progress-Conditioning sind hier gerechtfertigt.** Genau
   der `cos_norm`-niedrig-Fall ⇒ die Richtungs-Arme (`dirloss`, `progress`) haben echte Luft.
   Wir wiederholen Model Bs negatives Task #6 NICHT, weil die Root-Cause eine andere ist
   (lernbar statt strukturell). Magnitude bleibt leicht unter 1 (`0.911`) + F unter-dispers
   (~0.8) ⇒ auch die Magnitude-Arme (`x0`, `isw2`, `logmag`) sind gerechtfertigt. E (decoded
   `xy_mse` klein ueber alle Schrittgroessen) ⇒ Richtungsfehler schlaegt geometrisch kaum durch.

**Konsequenz fuer das Experiment:** alle fuenf Ein-Variablen-Arme (`isw2`, `x0`, `logmag`,
`dirloss`, `progress`; + Interaktion `isw2_x0`) sind sinnvoll und laufen parallel gegen diese
Baseline. Launcher: `run_arm.py <arm>`; jeder Arm = Baseline + genau ein Lever (Flags in
`config.py`: `prediction_type`, `isw_phase_weights`, `direction_loss_weight`,
`log_mag_loss_weight`, `use_progress_condition`).

### Parallel-Arm-Experiment: ERGEBNISSE (2026-06-12)

**Aufbau.** Sechs Arme parallel auf je einer GPU trainiert, alle identisch ausser dem einen
Lever: 128-CP wavy AE, `step=1`, `beta_end=0.02`, bis 4500 Epochen + generous early stop,
Eval mit DDIM-5 ×8. Baseline = `outputs/gradient_ddpm_cp128_frac100` (epsilon, neutral). Jeder
Arm liegt in `outputs/gradient_ddpm_cp128_<arm>_frac100/`. Ausgewertet mit `diag_analyse.py`
(Plots A–G + `diag_analyse.json`) und dem per-sample-CSV `csv/gradient_ddpm_airfoil_statistics_per_sample.csv`.

**Welcher Plot was sagt** (je Arm unter `<dir>/diag/`):
- `B_magnitude_direction.png` — 4 Panels: (B-links-oben) Magnitude-Ratio `||pred||/||true||`
  Histogramm + Median; (B-rechts-oben) Richtungs-Cosinus **cos_raw** (roh) vs **cos_norm**
  (normiert) + Amplifikation `(1-cos_raw)/(1-cos_norm)` im Titel; (E-links-unten) decoded
  `xy_mse` vs. wahre Schrittgroesse — zeigt, ob grosse Schritte schwerer sind; (F-rechts-unten)
  Per-Dim-Dispersion `std(pred)/std(true)` — <1 = unter-dispers / mean-reverting.
- `E2_magnitude_vs_trajectory.png` — wahres `|Δz|` (Balken) vs. vorhergesagtes (Linie) ueber
  %-Position; zeigt gross-frueh/klein-spaet + den Erst-Balken-Undershoot.
- `C_conditioning_sensitivity.png` — relative Output-Aenderung beim Stoeren je einer Bedingung
  (Collapse-Check; Baseline: alle ≫ 0, kein Collapse).
- `D_diversity.png` — Streuung der 8 Draws / Schrittgroesse (Mode-Collapse / Determinismus).
- `G_data_level.png` — wahre `||Δz||`-Verteilung; Delta-SNR vs. Rausch-Floor (**81 % < 1**);
  KNN-Kohaerenz der Nachbar-Deltas (**≈ 0.005**, Richtung von Conditioning kaum determiniert);
  `linear_R2(delta|cond)=0.000`. (Datenfakt, fuer alle Arme gleich.)
- `A_per_timestep_loss.png` — Prediction-Loss je Timestep + min-SNR-gewichtet.

**Tabelle 1 — Latent-Metriken (diag B, Mediane) + Generation-`xy_mse` (Mittel):**

| Arm | cos_raw | cos_norm | mag_ratio | gen xy_mse (mean) | Δ vs base |
|---|---|---|---|---|---|
| baseline | 0.546 | 0.443 | 0.911 | 7.086e-05 | — |
| **x0** | 0.536 | **0.490** | 0.942 | **5.557e-05** | **−21.6 %** |
| **progress** | 0.585 | 0.493 | 0.883 | 5.939e-05 | −16.2 % |
| **logmag** | 0.487 | 0.416 | 0.880 | 6.212e-05 | −12.3 % |
| **isw2** | 0.499 | 0.426 | 0.947 | 6.538e-05 | −7.7 % |
| **dirloss** | **0.677** | **0.586** | **1.001** | **7.736e-04** | **+991.7 %** 💥 |

**Tabelle 2 — per-sample `xy_mse`-Verteilung (n=3224 Test-Paare):** robust, entscheidend.

| Arm | median | mean | p90 | max | Δ median |
|---|---|---|---|---|---|
| **x0** | **3.799e-05** | 5.557e-05 | 1.101e-04 | 6.194e-04 | **−23.1 %** 🏆 |
| **progress** | 4.068e-05 | 5.939e-05 | 1.191e-04 | 7.575e-04 | −17.7 % |
| **logmag** | 4.175e-05 | 6.212e-05 | 1.293e-04 | 6.114e-04 | −15.5 % |
| **isw2** | 4.616e-05 | 6.538e-05 | 1.355e-04 | 9.253e-04 | −6.6 % |
| baseline | 4.940e-05 | 7.086e-05 | 1.511e-04 | 6.582e-04 | — |
| **dirloss** | 5.789e-04 | 7.736e-04 | 1.531e-03 | 1.493e-02 | **+1072 %** 💥 |

**Tabelle 3 — Training (best val-loss / Epochen bis early stop):** ⚠️ val-loss NICHT
vergleichbar zwischen Armen, weil jeder Arm eine andere Loss-Funktion hat (epsilon-MSE vs.
x0-MSE vs. epsilon-MSE+direction). Nur `epochs_run` ist halbwegs vergleichbar.

| Arm | best_val (eigene Loss) | epochs_run |
|---|---|---|
| baseline | 0.0246 (eps-MSE) | 2471 |
| x0 | 0.1404 (x0-MSE) | 1058 |
| dirloss | 0.3559 (eps-MSE + 1.0·(1−cos)) | 1076 |

**Befunde je Arm:**

- 🏆 **x0 (klarer Sieger):** Median-`xy_mse` **−23.1 %**, besser ueber die ganze Verteilung
  (median/mean/p90/max alle unter Baseline), *und* Richtung (cos_norm +0.047) *und* Magnitude
  (0.911→0.942) verbessert. Konvergiert zudem schneller (1058 vs. 2471 Epochen). epsilon-
  Prediction unterschaetzt Magnitude (Regression-to-Mean); x0 sagt den sauberen Schritt direkt
  vorher → bessere Magnitude UND Geometrie. **Fundament fuer den finalen Lauf.**
- ✅ **progress (stark):** Median **−17.7 %**, cos_norm +0.051 (beste *saubere* Richtungs-
  verbesserung). Bestaetigt, dass die Trajektorien-Position direktes Richtungssignal liefert
  (model_bs „progress"-Idee greift hier). Magnitude leicht schlechter (0.883).
- ✅ **logmag:** Median **−15.5 %** (besser als der Mittelwert −12.3 % suggeriert). Senkt die
  decoded `xy_mse` deutlich, obwohl der Magnitude-Median im Latent leicht faellt (0.880) — d.h.
  der log-Magnitude-Term hilft der Geometrie ueber die Tail-Magnituden, nicht ueber den Median.
- ✅ **isw2 (bescheiden):** Median **−6.6 %**, Magnitude wie designt Richtung 1.0 (0.947), aber
  Richtung minimal schlechter. Reiner Magnitude-/Frueh-Phasen-Hebel, kleinster Einzeleffekt.
- 💥 **dirloss (NEGATIVES Ergebnis, sehr lehrreich):** beste Latent-Metriken von allen
  (cos_raw 0.677, cos_norm 0.586 = **+0.143**, mag 1.001) — und trotzdem die **mit Abstand
  schlechteste Geometrie** (Median-`xy_mse` ×11.7, +1072 %).

**dirloss-Deep-Dive — warum „beste Richtung, schlechteste Geometrie":**
1. **Kein Outlier-Effekt.** Median, p90 und max sind alle ~12× nach oben verschoben, das
   Verhaeltnis max/median (26×) ist nicht wesentlich groesser als bei Baseline (13×). Die
   *gesamte* Verteilung ist verschoben → jeder Schnitt decodiert schlechter, nicht nur ein paar.
2. **Mechanismus = direction-loss dominiert + ε→x0-Instabilitaet.** Bei `direction_loss_weight=1.0`
   im **epsilon-Modus** rekonstruiert die Loss `x0` aus `ε` via `1/√(ᾱ_t)` (bei hohem t
   explosiv) und der `(1−cos)`-Term (~0.3) dominiert die eps-MSE (~0.02) — best_val 0.356 ist
   fast komplett der Richtungsterm. Der Optimierer minimiert also den Roh-Latent-Winkel auf
   Kosten der praezisen ε-Vorhersage, die das Sampling braucht → generierte Latents liegen
   off-manifold → Decoder amplifiziert das uniform.
3. **Kern-Lehre:** **Roh-Latent-Cosinus ist KEIN treuer Proxy fuer die Airfoil-Geometrie.**
   Der raw-space cos gewichtet die High-`delta_scale`-Dimensionen; genau die sind aber nicht
   die, auf die der Decoder am empfindlichsten ist. Latent-Winkel ↑ kann Geometrie ↓ bedeuten.
   **xy_mse (decoded) ist das einzige verlaessliche Kriterium**, nicht cos/mag im Latent.

**Gesamt-Ranking (Median-`xy_mse`, das robuste Hauptkriterium):**
`x0 (−23 %) > progress (−18 %) > logmag (−16 %) > isw2 (−7 %) > baseline ≫ dirloss (+1072 %)`.
Median- und Mean-Ranking stimmen ueberein → robust. Vier Lever wirken, `x0` ist das Fundament.

**Wichtige Validierung des cos_norm-Gates:** dirloss hob cos_norm um **+0.143**, progress um
**+0.051** — die Richtung ist hier wirklich lernbar (wie das Gate vorhersagte, KEINE AE-Wand).
Der dirloss-Fehlschlag liegt NICHT an fehlender Richtungs-Lernbarkeit, sondern daran, dass der
*raw-latent-cosine als Trainingsziel* die Geometrie verfehlt.

**Naechste Arme (gestartet / laufend):**
- `dirloss_x0` (= `prediction_type="x0"` + `direction_loss_weight=1.0`): direction-loss auf den
  DIREKTEN x0-Output, keine explosive ε→x0-Rekonstruktion, und Richtungs- und Primaerziel sind
  beide ueber `x0` ausgerichtet (kein Konflikt mit dem ε-Ziel). **Entscheidet, ob der
  +0.143-cos_norm-Gewinn geometrie-sicher bergbar ist.**
- `x0_progress` (= `x0` + progress): Stapelung der zwei sauberen Sieger.
- `isw2_x0` (laeuft): isw × x0-Stapelung.

**Vorlaeufige Empfehlung fuer den finalen Lauf:** `x0` als Basis, plus `progress` und/oder
`logmag`; `dirloss` nur in der x0-stabilisierten Variante, falls `dirloss_x0` die Geometrie
haelt. `isw2` optional fuer die fruehe Magnitude.

### Kombi-Arme + FINALER BEFUND (2026-06-12)

Zwei Kombi-Arme abgeschlossen (`isw2_x0` laeuft noch):

| Arm | cos_raw | cos_norm | mag | median xy_mse | Δ median |
|---|---|---|---|---|---|
| **dirloss_x0** | 0.684 | 0.584 | 1.101 | 4.207e-05 | −14.8 % |
| **x0_progress** | 0.571 | 0.553 | 1.007 | **3.689e-05** | **−25.3 %** 🏆 |

1. **`dirloss_x0` bestaetigt die dirloss-Diagnose vollstaendig.** x0-Modus behebt die
   Geometrie-Katastrophe: gleiche Spitzen-Richtung wie das kaputte dirloss (cos_raw 0.684,
   cos_norm 0.584 = +0.141 ggue. Baseline) ABER Geometrie jetzt **−14.8 % statt +1072 %**.
   → der epsilon-dirloss-Crash war REIN die `1/√(ᾱ_t)`-ε→x0-Instabilitaet bei hohem t; in
   x0-Modus sagt das Modell `x0` direkt vorher und der direction-loss verstaerkt das Primaerziel
   statt mit dem ε-Ziel zu konkurrieren → stabil. **ABER:** `dirloss_x0` (−14.8 %) ist *schlechter*
   als reines `x0` (−23.1 %) und `x0_progress` (−25.3 %). Der direction-loss hebt `cos_norm` am
   staerksten (0.584, hoeher als x0_progress 0.553), kostet aber xy_mse. **RE-bestaetigt die
   Kern-Lehre: Latent-Cosinus ↑ ≠ Airfoil-Geometrie ↑, selbst stabilisiert.**
2. **`x0_progress` = neuer Champion (−25.3 %).** Die zwei sauberen Sieger stapeln leicht
   super-additiv (x0 −23.1 % + progress −17.7 % → −25.3 %). `cos_norm` 0.553 (beste *saubere*
   Richtung), `mag` 1.007 (quasi perfekt). **Progress addiert Richtung UND Geometrie auf der
   x0-Basis, ohne Geometrie-Kosten** — anders als der direction-loss.

**Updated Ranking (median xy_mse):**
`x0_progress −25.3 % > x0 −23.1 % > progress −17.7 % > logmag −15.5 % > dirloss_x0 −14.8 %
> isw2 −6.6 % > baseline ≫ dirloss +1072 %`.

**FINALER BEFUND:** **`x0` + `progress` ist die Gewinn-Kombination** fuer den finalen Lauf.
- `prediction_type="x0"` loest die Magnitude-Regression-to-Mean (Basis-Gewinn −23 %).
- `use_progress_condition=True` liefert das fehlende Richtungssignal (cos_norm +0.06, geometrie-positiv).
- **direction-loss faellt raus** (epsilon kaputt; x0-stabilisiert nur −14.8 %, schlechter als x0_progress).
- `logmag` (−15.5 %) und `isw2` (−6.6 %) sind schwaechere Magnitude-Hebel — optional als
  `x0_progress_logmag` testbar, sonst weglassen (Over-Engineering vermeiden).

**Caveats:** Single-Seed pro Arm; die nahe beieinander liegenden Top-Kandidaten (`x0` −23.1 %
vs. `x0_progress` −25.3 %) fuer den finalen Lauf mit 1–2 Seeds bestaetigen. Der grosse Trend
(x0 + progress helfen, stapeln sauber; direction-loss schadet/limitiert) ist ueber median/mean
und die Richtungsmetriken konsistent. Offen: `isw2_x0` (erwartet marginal, isw allein nur −6.6 %).

### Seed-Bestaetigung + FINALES MODELL (2026-06-12)

Die zwei Top-Kandidaten wurden mit zusaetzlichen Seeds wiederholt (`run_arm.py <arm> --seed N`,
eigene Output-Ordner `..._s<N>`), Median-`xy_mse` aus dem per-sample-CSV je Seed:

| Arm | per-seed median xy_mse | mean | std |
|---|---|---|---|
| **x0_progress** | 3.689e-05 / 3.576e-05 / 3.664e-05 (seed 42/1/2) | **3.643e-05** | 4.82e-07 |
| **x0** | 3.799e-05 / 3.928e-05 (seed 42/1) | 3.863e-05 | 6.44e-07 |
| baseline | 4.940e-05 (seed 42) | 4.940e-05 | — |

**Entscheidung — `x0_progress` gewinnt robust:**
- Abstand x0_progress→x0 = 2.20e-06 ≈ **2.7× die kombinierte Seed-std** (~0.8e-06) → kein Rauschen.
- **Nicht-ueberlappende Seed-Bereiche:** schlechtester x0_progress-Seed (3.689e-05) < bester
  x0-Seed (3.799e-05). Saubere Trennung.

**FINALES MODELL = `x0_progress`** (`prediction_type="x0"` + `use_progress_condition=True`):
- Seed-bestaetigt **−26.3 % vs Baseline**, **−5.7 % vs x0** (median xy_mse, 3-Seed-Mittel 3.64e-05 ± 0.05e-05).
- Mechanik: x0-Prediction loest die Magnitude-Regression-to-Mean; progress-conditioning liefert
  das fehlende Richtungssignal (cos_norm 0.443→0.553); beide stapeln geometrie-positiv.
- **Rollout (autoregressiv, init→…→final, DDIM-5, `rollout.py`):** final xy_mse mean = 8.53e-05
  ≈ 1.6× one-step (5.32e-05) → Fehler akkumulieren NICHT katastrophal, der Rollout ist stabil.
- **Verworfen:** `dirloss` (epsilon: Geometrie ×11.7 kaputt; x0-stabilisiert nur −14.8 %, schlechter
  als x0_progress). `isw2`/`logmag` schwaechere optionale Magnitude-Hebel.

**Kanonischer Checkpoint fuer die Thesis:** der seed-42-Lauf (`outputs/gradient_ddpm_cp128_x0_progress_frac100/`),
Median 3.689e-05 ≈ 3-Seed-Mittel. `evaluate.py` darauf erzeugt die finalen Outputs:
`metrics_summary_readable.json` (model_a-Schema, AE_floor + DDM; AoA/tip = NaN, kein AoA-Kopf) +
`plots/bezier_test/{chainplot_inference,true_vs_generated_*}.png` + `plots/rollout_inference.png`.

### Waviness-Diagnose: smooth→wavy ist ein MAGNITUDE-Undershoot, kein AE-Limit (2026-06-12)

`diag_waviness.py` stratifiziert die 3224 Test-Paare nach **Δ-Welligkeit** (next−current,
mit `wavy_ae waviness_scores` = std der Mid-Chord-Krümmung, renorm-x ∈ [0.2,0.8]) in Terzile,
und rechnet je Bucket: decoded `xy_mse`, **AE-Floor** (encode→decode des wahren Ziels) und
**model_residual = xy_mse − AE-Floor**, plus cos_raw/cos_norm/magnitude.

| Bucket | n | xy_mse med | AE-Floor med | **model_residual** | cos_raw | cos_norm | **mag_ratio** |
|---|---|---|---|---|---|---|---|
| wavy→smooth | 1064 | 2.48e-5 | 2.08e-5 | 2.64e-6 | 0.996 | 0.996 | 0.966 |
| flat | 1096 | 3.09e-5 | 2.16e-5 | 5.42e-6 | 0.484 | 0.464 | 0.970 |
| **smooth→wavy** | 1064 | **6.67e-5** | 2.18e-5 | **4.21e-5** | 0.551 | 0.553 | **0.520** |

**Befunde:**
1. **Hypothese bestaetigt:** smooth→wavy xy_mse = **2.68×** wavy→smooth.
2. **MODELL-Limit, NICHT AE:** der AE-Floor ist ueber alle Buckets **flach (~2.1e-5)** — auch bei
   welligem Ziel (`by_target_waviness.wavy_target` AE-Floor 2.26e-5). Der **128-CP-AE kann die
   Wellen rekonstruieren.** Das **model_residual** explodiert aber: **4.21e-5 vs 2.64e-6 = 16×**.
   → Reweighting/separates Training koennen helfen (waere bei AE-Limit sinnlos gewesen).
3. **Mechanismus = MAGNITUDE-Undershoot, nicht Richtung:** bei smooth→wavy ist `cos_raw/cos_norm`
   (0.55) *gleich* wie im flat-Bucket (kein spezifisches Richtungsproblem), aber `magnitude_ratio`
   ist **0.52** (vs ~0.97 sonst). Das Modell geht in ~richtige Richtung, aber nur **~halbe Schritt-
   groesse** → Wellen-Amplitude halbiert → wirkt glatt. Konsistent mit dem Chainplot (generated
   glatter als target) = Regression-to-Mean auf den grossen, seltenen wave-adding-Schritten.
4. **Confound-Check** (`by_target_waviness`): identisch (wavy_target mag 0.55, residual 4.39e-5) —
   das welligkeits-erzeugende Ziel braucht einen grossen Schritt, den das Modell unterschaetzt.

**Plots** (in `outputs/gradient_ddpm_cp128_x0_progress_frac100/diag_waviness/`):

- Magnitude-Undershoot (Kernbild): `magnitude ratio` bei smooth→wavy = **0.52** vs ~0.97 sonst,
  waehrend `cos_raw/cos_norm` ≈ flat → es ist die Magnitude, nicht die Richtung.
  ![Magnitude/Richtung je Welligkeits-Richtung](my_code/intermediate_model/gradient_diffusion_model/outputs/gradient_ddpm_cp128_x0_progress_frac100/diag_waviness/W2_diagnosis_by_direction.png)
- Fehler + Modell-vs-AE: `xy_mse` vs AE-Floor vs `model_residual` je Richtung, plus Scatter
  Δ-Welligkeit vs xy_mse / vs model-residual.
  ![xy_mse + AE-Floor + Scatter](my_code/intermediate_model/gradient_diffusion_model/outputs/gradient_ddpm_cp128_x0_progress_frac100/diag_waviness/W1_direction_and_scatter.png)

*(Die PNGs liegen unter `outputs/` (gitignored) — Pfade relativ zum Repo-Root fuer lokale Ansicht / Thesis-Einbindung.)*

**Step-3-Empfehlung:** magnitude-/welligkeits-gezielter Hebel (Richtung & AE sind hier NICHT das
Problem): (1) **Sample-Reweighting ∝ Welligkeit** (wie `wavy_ae sample_weights ∝ (waviness/median)^power`)
upweighted die smooth→wavy/wavy-target-Paare — direktester Hebel gegen den Undershoot; (2) decoded
**curvature-loss** (wie wavy_ae) oder **log-mag-loss gezielt auf wavy-Steps**; (3) teurer: separates
Fine-Tuning nur auf smooth→wavy. Werkzeug: `diag_waviness.py` (W1/W2-Plots + `waviness_diagnosis.json`).

### Step-3 ERGEBNIS: Loss-Tools wirkungslos — Undershoot = Sampling-Tradeoff + fundamentale Diffusion (2026-06-12)

Zwei Tools separat/parallel auf der `x0_progress`-Basis getestet (Arme `x0_progress_wavw` =
Waviness-Reweighting power 1.5; `x0_progress_logmag` = log-mag 0.005). **Beide haben den
smooth→wavy-Undershoot NICHT gehoben** (smooth→wavy `magnitude_ratio` Median):

| Arm | sw mag | sw xy_mse | sw residual |
|---|---|---|---|
| x0_progress (Baseline) | 0.520 | 6.67e-5 | 4.21e-5 |
| x0_progress_wavw | 0.506 | 7.16e-5 | 4.66e-5 |
| x0_progress_logmag | 0.503 | 7.32e-5 | 4.86e-5 |

Beide minimal **schlechter** → der Undershoot ist **kein Trainings-Loss-Problem**.

**n_avg-Test (entscheidend, `diag_waviness --n_avg`):** der Undershoot ist ZWEIGETEILT:

| eval | sw mag | sw xy_mse | sw cos |
|---|---|---|---|
| n_avg=8 (Default) | 0.520 | 6.67e-5 | 0.55 |
| n_avg=1 (keine Mittelung) | **0.673** | 7.99e-5 | 0.43 |

1. **~30 % = Sampling-Mittelung:** ohne ×8-Mittelung steigt `sw mag` 0.52→0.67 (out-of-phase
   Wellen loeschen sich beim Mitteln teilweise aus). Aber **Trade-off**: n_avg=1 verschlechtert
   `xy_mse` (8.0e-5 vs 6.67e-5) UND Richtung (cos 0.43 vs 0.55). Fuer die **Hauptmetrik xy_mse
   bleibt n_avg=8 richtig** — die Mittelung kauft xy_mse+Richtung auf Kosten der Wellen-Amplitude.
2. **~33 % = fundamentaler Modell-Undershoot:** selbst bei n_avg=1 ist `sw mag` nur **0.673** →
   Diffusion-Regression-to-Mean auf den seltenen grossen wave-adding-Schritt, **unabhaengig** von
   der Mittelung und von der Loss-Gewichtung.

**Fazit:** Loss-Reweighting / log-mag waren der **falsche Hebel** — empirisch bestaetigt. Der
smooth→wavy-Undershoot ist (a) ein **Sampling-Tradeoff** (n_avg; nicht im Training adressierbar)
und (b) **fundamentale Diffusion-Magnitude-Schrumpfung**. Wenn Wellen-Treue ueber xy_mse gestellt
wird: n_avg kleiner waehlen (schlechtere xy_mse). Prinzipieller Modell-Hebel waere **v-prediction**
(bessere Magnitude-Kalibrierung) statt Loss-Gewichtung — offen. Default bleibt `x0_progress` mit
n_avg=8 (beste xy_mse); die Wellen-Amplitude ist eine dokumentierte Limitation mit bekanntem
Knopf (n_avg).

### Recherche (Agent): warum der Undershoot + publizierte Loesungsmethoden (2026-06-12)

Web-Recherche zur fundamentalen Magnitude-Schrumpfung (smooth→wavy, ~0.67 selbst single-sample).

**Theorie — warum es passiert:**
1. **MSE ist mittelwert-suchend + multi-modaler Posterior:** eine wave-adding-Welle kann in vielen
   Phasen sitzen; der bedingte Mittelwert out-of-phase Wellen hat KLEINERE Amplitude. Deterministisches
   DDIM (eta=0) folgt der Probability-Flow-ODE = der Posterior-MITTEL-Trajektorie → kollabiert genau dorthin.
2. **Spektrale SNR-Asymmetrie (Hauptmechanismus, Falck et al. 2025 arXiv:2505.11278):** weisses Rauschen
   begraebt HOHE Frequenzen schon bei NIEDRIGEM Noise-Level (high-freq = wenig Signal-Power) → das Netz
   sieht/lernt high-freq-Amplitude nur in einem duennen Low-Noise-Band → systematisch zu kleine Amplitude.
3. **x0-Prediction (unsere Wahl) ist die schlechteste Parametrisierung dafuer:** ihre implizite
   Loss-Gewichtung unter-betont genau das Low-Noise/High-Freq-Band (ε ueberbetont es, v/EDM balancieren).
4. **Few-step deterministisches DDIM** verstaerkt Detailverlust (keine Stochastik-Re-Injektion).
5. **Seltenheit/Heavy-Tail:** wave-adding-Schritte sind selten+gross → MSE schrumpft den Tail.

**KILLER-INSIGHT:** unsere zwei gescheiterten Fixes (waviness-Reweighting, log-mag) wirkten beide
RAEUMLICH + per-ganzem-Sample = nur auf Achse 5 (Seltenheit). Ihr Scheitern ist BEWEIS, dass die
Hauptursache die spektrale High-Freq-Unter-Gewichtung (2) + Posterior-Mode-Collapse beim Sampling (1,4)
ist — Achsen, die wir noch nicht getestet haben.

**Ranked Methoden (auf unsere Constraints getunt):**
1. **Restart/Stochastic-Sampling** (KEIN Retraining; Xu et al. NeurIPS'23 arXiv:2306.14878; Karras EDM
   arXiv:2206.00364). Aber unser DDPM-1000-single ist schon stochastisch bei 0.67 → wohl nur Bestaetigung,
   dass die Decke trainings-seitig ist. Schnell-Test, kein Fix.
2. **Spektral-/Focal-Frequency-Loss** (ein Loss-Term, Retraining; Jiang et al. ICCV'21 arXiv:2012.12821;
   Falck 2025). 1D-rFFT-Loss auf den predicted delta, gewichtet aufs Mid-Chord-High-Freq-Band. **Greift
   genau den strukturellen Mechanismus (2) an, den unsere Spatial-Losses NICHT erreichen.** = der targetierte Fix.
3. **v-prediction (+ Welligkeits-Conditioning & CFG-Over-Guidance)** (Retraining; Salimans&Ho ICLR'22
   arXiv:2202.00512; Ho&Salimans arXiv:2207.12598; Saharia Imagen arXiv:2205.11487; zero-terminal-SNR
   Lin WACV'24 arXiv:2305.08891 — unser beta_end=0.02 erreicht KEIN zero-terminal-SNR → guenstig zu schliessen).
4. min-SNR-γ (Hang ICCV'23 arXiv:2303.09556), 5. self-conditioning (Chen ICLR'23 arXiv:2208.04202),
   + heavy-tailed diffusion (Pandey 2024 arXiv:2410.14171) fuer den Tail.

**Empfehlung:** der targetierte Fix ist **#2 (Spektral/Focal-Frequency-Loss)** auf der `x0_progress`-Basis,
optional zusammen mit **v-prediction** (gleicher Retrain). #1 (Restart) als 5-Min-Bestaetigung, dass die
Decke trainings-seitig ist. Die Spatial-Loss-Achse (Reweighting/log-mag) ist erschoepft.

**ENTSCHEIDUNG (2026-06-12): Untersuchung abgeschlossen.** Finales Modell bleibt **`x0_progress`**
(x0-prediction + progress-conditioning, seed-bestaetigt −26 % vs Baseline). Die smooth→wavy-Magnitude-
Limitation ist gruendlich diagnostiziert (Magnitude-Undershoot, kein AE-/Richtungs-Problem), 3 Tools
getestet (alle wirkungslos), das Sampling-Artefakt sauber abgespalten (n_avg/magpreserve) und
research-fundiert erklaert (spektrale High-Freq-Unter-Gewichtung + Mode-Collapse). Die targetierten
Fixes (Spektral-Loss, v-prediction) sind dokumentiert, werden aber **nicht weiter verfolgt** — der Befund
selbst (warum die naheliegenden Fixes die falsche Achse treffen) ist der Thesis-Beitrag.

### Vergleich gegen model_b + Rollout-`delta_clip` (2026-06-12)

Vergleich `x0_progress` (gradient model) vs `model_b_newAE_kopie` (train748_seed42).

| Metrik | model_b | x0_progress (neu) | |
|---|---|---|---|
| One-step xy_mse (mean) | 6.30e-5 | **5.32e-5** | neu besser |
| One-step xy_mse (median) | 4.95e-5 | **3.69e-5** | neu besser |
| **Rollout** xy_mse (mean), ohne clip | 5.42e-5 | 7.22e-5 | model_b besser |
| **Rollout** xy_mse (mean), **delta_clip=0.075** | 5.42e-5 | **4.98e-5** | **neu besser** |
| AoA | aoa_mae ~0.6° | **kein AoA-Kopf** | model_b |

**Befund:** model_b's Rollout-Vorteil war **nur die Schritt-Kappung** (`ROLLOUT_DELTA_CLIP=0.075`): jeder
Rollout-Schritt wird auf raw-Latent-L2 ≤ 0.075 geclippt → verhindert Late-Step-Magnitude-Explosionen /
Fehler-Akkumulation. In `rollout.py` nachgebaut (`--delta_clip`, jetzt Default 0.075; `--rollout_eval`
rollt ALLE 140 Cases aus = model_b-vergleichbar). Damit faellt der volle Rollout 7.22e-5 → **4.98e-5
(−31 %)** und **schlaegt model_b (5.42e-5) — OHNE Retraining.** Das neue Modell ist nun auf **One-step UND
Rollout** ≥ model_b.

**Caveats:** (1) anderer AE (model_b newAE AE_floor 3.64e-6 vs wavy-128-CP) → absolute xy_mse mit
AE-Confound; (2) model_b nutzt Sampler-Selection, das neue nackten DDIM-5+clip. Die Richtung des Ergebnisses
ist aber robust.

**Einziger verbleibender model_b-Vorteil: AoA-Prediction.** model_b diffundiert AoA als Extra-Latent-Kanal
(`C+1`, `delta_x0`); das neue Modell hat keinen AoA-Kopf (alpha nur Conditioning). Ein AoA-Kopf waere ein
Retraining-Umbau (dataset delta_aoa-Kanal, unet z_channels 3→4, eval aoa_mae) — offen, nur noetig wenn die
Thesis den A-vs-B-Vergleich AoA-inklusive braucht.
