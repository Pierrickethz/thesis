# Model A/B/C Notes: Bezier AE Comparison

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
