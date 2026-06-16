# Data Efficiency

This folder collects and plots the O3 data-ablation experiment for:

- `../model_a_newAE_kopie_new`
- `../gradient_diffusion_model`

The regimes are counts of expensive training optimization runs, i.e. unique training
`case_num` values:

```text
full, 700, 500, 300, 200, 100, 50
```

Each regime uses three random seeds by default. For a given regime and seed, the same
sampled `case_num` set is used so Model A and Gradient Diffusion are compared on the
same number of expensive optimization runs.

Run the full sweep and plot:

```bash
python3 my_code/intermediate_model/dataefficiency/pipeline.py
```

Useful variants for the Model-A/Model-B orchestrator:

```bash
python3 my_code/intermediate_model/dataefficiency/pipeline.py --models a
python3 my_code/intermediate_model/dataefficiency/pipeline.py --models b
python3 my_code/intermediate_model/dataefficiency/pipeline.py --regimes full 700 50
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

Gradient Diffusion runs are collected from the flat output folders. The preferred current
variant is `x0_progress_logmag`:

```text
outputs/gradient_ddpm_cp128_x0_progress_logmag_n50/metrics/metrics_summary.json
outputs/gradient_ddpm_cp128_x0_progress_logmag_n50_s43/metrics/metrics_summary.json
outputs/gradient_ddpm_cp128_x0_progress_logmag_n50_s44/metrics/metrics_summary.json
```

If a matching `x0_progress_logmag` run is missing, the plotter falls back to the old
`x0_progress` folder for that regime/seed. The selected variant is written to
`outputs/data_efficiency_seed_metrics.csv` in the `run_variant` column.

Outputs:

- `outputs/model_a_newAE_kopie_new_n700_s43/metrics/metrics_summary.json`
- `outputs/gradient_ddpm_cp128_x0_progress_logmag_n700_s43/metrics/metrics_summary.json`
- `outputs/metric_summary_50.json`
- `outputs/metric_summary_100.json`
- `outputs/metric_summary_200.json`
- `outputs/metric_summary_300.json`
- `outputs/metric_summary_500.json`
- `outputs/metric_summary_700.json`
- `outputs/metric_summary_full.json`
- `outputs/data_efficiency_seed_metrics.csv`
- `outputs/data_efficiency_aggregate.csv`
- `outputs/data_efficiency_xy_mse.png`
