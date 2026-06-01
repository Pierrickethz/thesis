# Anna Model A Pipeline

This folder trains a Model A DDM on top of Anna's fixed Bezier AE.

Expected checkpoint:

```text
checkpoint_ae/ae_state_dict.pt
```

Run:

```bash
python3 run_pipeline.py
```

Behavior:

- The AE is always loaded from `checkpoint_ae/ae_state_dict.pt`.
- The AE is not retrained.
- The DDM trains from scratch by default and writes to `checkpoint_ddm/`.
- Set `ANNA_LOAD_DDM=1` to load an existing DDM checkpoint instead.
- Outputs, plots, CSV metrics, and JSON summaries follow the same structure as `model_a_newAE`.
