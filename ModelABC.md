# Model A/B/C Notes: AE Comparison And Anna Discussion

## Kontext

Wir haben Model A erneut angeschaut, weil Anna einen Bezier-Autoencoder mitgebracht hat, der deutlich einfacher aufgebaut ist als unsere bisherige Model-A-Variante. Unser bisheriger AE war stark auf die Airfoil-Geometrie zugeschnitten: groesseres Netz, eigene Tip-/Tail-Struktur, zusaetzliche Regularisierung und spezielle Constraints fuer Leading Edge und lokale Formstabilitaet.

Annas Version war dagegen bewusst einfacher gehalten:

- kleineres Netz mit `cp_layers=[64, 32]` und `w_layers=[64, 32]`
- 32 Kontrollpunkte, 192 Datenpunkte
- normaler rationaler Bezier-Decoder
- fixer Trailing-Edge-Punkt
- einfacher Loss aus Rekonstruktions-MSE plus Kontrollpolygon-Regularisierung
- keine speziellen Tip-/Tail-Heuristiken

Die Idee war zuerst nicht, direkt das ganze DDM-System umzubauen, sondern sauber zu testen, ob der neue AE als Reparametrisierung der Geometrie besser funktioniert.

## Wie das Gespraech mit Anna gelaufen ist

Anna hat zuerst erklaert, dass sie den AE absichtlich nicht zu stark mit Airfoil-spezifischen Regeln ueberladen wollte. Ihr Argument war, dass ein Bezier-AE zuerst einmal eine robuste, glatte und kompakte Darstellung lernen soll. Wenn man zu frueh sehr viele geometrische Sonderregeln einbaut, kann der AE zwar bestimmte Bereiche optisch besser treffen, aber der Latent Space wird eventuell unruhiger und fuer ein nachgelagertes DDM schwieriger zu lernen.

Wir haben dann gemeinsam angeschaut, was bei unserem alten AE gut war:

- Tip und Tail waren deutlich stabiler.
- Die Leading-Edge-Region war kontrollierter.
- Die DDM-Generierung hatte bessere XY-Metriken.
- Spezifische lokale Fehler konnten durch unsere Zusatz-Losses reduziert werden.

Gleichzeitig war aber klar, dass der alte AE ziemlich schwergewichtig war. Er wurde mit grossem Netz und langer Trainingsdauer trainiert, und der Latent Space war fuer das DDM offenbar schwieriger. Anna meinte sinngemaess: Wenn ein kleiner AE schon sehr gute Rekonstruktionsmetriken erreicht, dann ist das ein starkes Signal, dass die Grundparametrisierung besser ist. Danach sollte man nicht sofort wieder alles kompliziert machen, sondern gezielt nur die fehlenden lokalen Constraints zurueckbringen.

Das war der Punkt, an dem wir uns auf folgenden Gedanken geeinigt haben:

> Annas AE ist wahrscheinlich als Grundmodell besser. Unser alter AE enthaelt aber wichtige geometrische Spezialbehandlung fuer Tip und Tail. Die beste Version liegt vermutlich dazwischen.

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

Das war ein wichtiger gemeinsamer Schluss: Der neue AE macht den Latent Space fuer das DDM viel einfacher, aber kleine Fehler im Latent Space koennen am Tip oder in der sichtbaren Geometrie noch zu stark dekodieren.

## Gemeinsame Interpretation

Wir haben das so interpretiert:

1. Annas AE rekonstruiert global sehr gut.
2. Der Latent Space ist fuer das DDM wahrscheinlich glatter und einfacher.
3. Die lokale Airfoil-Struktur am Tip/Leading Edge ist noch nicht ausreichend kontrolliert.
4. Unser alter AE hatte genau dort hilfreiche Speziallogik.
5. Deshalb sollten wir nicht zum alten AE zurueck, sondern Annas AE als Basis nehmen und gezielt Tip/Tail-Ideen aus unserem alten Modell wieder einbauen.

Das Teamwork war hier sehr hilfreich, weil Anna von der AE-Seite kam und stark auf Einfachheit, saubere Parametrisierung und generalisierbaren Latent Space geachtet hat. Wir hatten dagegen die DDM- und Rollout-Erfahrung und wussten, welche lokalen Geometriefehler spaeter in der Generierung teuer werden. Dadurch wurde klar, dass die beste Richtung nicht "Anna-AE gegen unseren AE" ist, sondern eine Kombination:

- Annas kleiner, stabiler Bezier-AE als Kern
- unsere Tip-/Tail- und Leading-Edge-Kontrolle als gezielte Zusatzstruktur
- danach erneuter DDM-Test, nicht nur AE-Rekonstruktion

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

Wichtig ist, dass wir Annas AE nicht sofort wieder ueberfrachten. Die Frage ist: Welche minimale lokale Constraint reicht, um Tip und XY-Generation zu retten?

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

Annas AE hat gezeigt, dass unser alter AE wahrscheinlich zu komplex war, um als reine Latent-Parametrisierung optimal zu sein. Die Rekonstruktion wurde mit einem viel kleineren Modell deutlich besser. Gleichzeitig hat unser alter AE gezeigt, dass Airfoil-spezifische Tip-/Tail-Kontrolle wichtig bleibt.

Die vielversprechendste Richtung ist deshalb:

> Annas Bezier-AE als Basis behalten, aber gezielt unsere alten Tip-/Tail-Mechanismen als kleine, kontrollierte Erweiterungen wieder einfuehren.

Das Gespraech war produktiv, weil beide Perspektiven zusammengekommen sind: Anna hat geholfen, den AE wieder einfacher und sauberer zu denken; wir haben aus der DDM-Pipeline gesehen, wo reine Rekonstruktion nicht genug ist. Daraus ist ein klarerer Plan entstanden, statt nur weiter an Loss-Gewichten oder DDM-Sweeps zu drehen.
