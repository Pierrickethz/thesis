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

The orchestrator checks each model's AE checkpoint before the fraction loop:

- `../model_a/checkpoint_ae/ae_state_dict.pt`
- `../model_b/checkpoint_ae/ae_state_dict.pt`

If a checkpoint is missing, that model trains its AE once on the first requested fraction run.
All later fractions force AE loading from the saved checkpoint, while the DDM is still trained
per fraction.

DDM checkpoints are intentionally never loaded by this pipeline. Every fraction trains its DDM
from scratch so the data-efficiency comparison is not contaminated by an earlier run.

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
