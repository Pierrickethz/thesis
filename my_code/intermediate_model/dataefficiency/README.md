# Data Efficiency

This folder runs the O3 data-ablation experiment for:

- `../model_a`
- `../model_b`

The regimes are counts of expensive training optimization runs, i.e. unique training
`case_num` values:

```text
50, 100, 200, 300, 500, 700, full
```

Each regime uses three random seeds by default. For a given regime and seed, the same
sampled `case_num` set is passed to Model A and Model B. Model B then extracts its
sliding-window training pairs from those same optimization runs.

Run the full sweep and plot:

```bash
python3 my_code/intermediate_model/dataefficiency/pipeline.py
```

Useful variants:

```bash
python3 my_code/intermediate_model/dataefficiency/pipeline.py --models a
python3 my_code/intermediate_model/dataefficiency/pipeline.py --models b
python3 my_code/intermediate_model/dataefficiency/pipeline.py --regimes 50 100 full
python3 my_code/intermediate_model/dataefficiency/pipeline.py --seeds 1 2 3
python3 my_code/intermediate_model/dataefficiency/pipeline.py --skip-plot
```

The orchestrator checks each model's AE checkpoint before the run loop:

- `../model_a/checkpoint_ae/ae_state_dict.pt`
- `../model_b/checkpoint_ae/ae_state_dict.pt`

If a checkpoint is missing, that model trains its AE once on the first requested run.
All later runs force AE loading from the saved checkpoint.

DDM checkpoints are intentionally never loaded by this pipeline. Every regime/seed trains
its DDM from scratch so the data-efficiency comparison is not contaminated by an earlier run.

Outputs:

- `outputs/runs/train700_seed1/model_a/metrics/metrics_summary.json`
- `outputs/runs/train700_seed1/model_b/metrics/metrics_summary.json`
- `outputs/metric_summary_50.json`
- `outputs/metric_summary_100.json`
- `outputs/metric_summary_200.json`
- `outputs/metric_summary_300.json`
- `outputs/metric_summary_500.json`
- `outputs/metric_summary_700.json`
- `outputs/metric_summary_full.json`
- `outputs/data_efficiency_seed_metrics.csv`
- `outputs/data_efficiency_mse.csv`
- `outputs/data_efficiency_mse.png`
