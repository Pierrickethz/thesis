# Analyse

Dieser Ordner erzeugt einen sauberen Vergleich fuer `model_a`:

1. `pipeline_model_a_before_weighting.py`
   - `model_a` ohne DDM Sample-Weighting
2. `pipeline_model_a_with_weighting.py`
   - `model_a` mit DDM Sample-Weighting
3. `pipeline_compare_weighting.py`
   - erstellt x-aufgeloeste Vergleichsplots aus beiden Varianten

Die Vergleichsplots verwenden die Profil-x-Achse als gemeinsame Achse und speichern:

- `Thickness(x) Mean`
- `Thickness Error(x) Mean`
- `Leading-Edge Error(x) Mean`
- `XY MSE(x) Mean`

## Aufruf

```bash
cd /cluster/home/pdeboer/thesis/my_code/intermediate_model/Analyse
python3 pipeline_model_a_before_weighting.py
python3 pipeline_model_a_with_weighting.py
python3 pipeline_compare_weighting.py
```

Wenn Checkpoints schon vorhanden sind und nur Analyse/Plots neu erzeugt werden sollen:

```bash
python3 pipeline_model_a_before_weighting.py --load-existing
python3 pipeline_model_a_with_weighting.py --load-existing
python3 pipeline_compare_weighting.py
```
