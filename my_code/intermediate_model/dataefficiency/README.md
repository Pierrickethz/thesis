# Data Efficiency

This folder compares the generated-airfoil MSE trend across training fractions for:

- `../model_a`
- `../model_b`

Expected inputs are the fraction metrics written by each model pipeline:

```text
../model_a/outputs/frac100/metrics/metrics_summary.json
../model_a/outputs/frac75/metrics/metrics_summary.json
...
../model_b/outputs/frac100/metrics/metrics_summary.json
../model_b/outputs/frac75/metrics/metrics_summary.json
...
```

Run the full data-efficiency sweep and plot:

```bash
python3 my_code/intermediate_model/dataefficiency/pipeline.py
```

Useful variants:

```bash
python3 my_code/intermediate_model/dataefficiency/pipeline.py --models a
python3 my_code/intermediate_model/dataefficiency/pipeline.py --models b
python3 my_code/intermediate_model/dataefficiency/pipeline.py --fractions 100 50 10
python3 my_code/intermediate_model/dataefficiency/pipeline.py --skip-runs
```

Outputs:

- `outputs/data_efficiency_mse.csv`
- `outputs/data_efficiency_mse.png`
