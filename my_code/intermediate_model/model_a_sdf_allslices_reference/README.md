This folder restores the old SDF-based `model_a` reference that was trained on all
available `slice_num` rows, before the first switch to `initial/final` pairing.

Provenance:
- restored from commit `293df9ea^`
- the switch commit itself was `293df9ea` (`model A - only ini and fin`)

What is included:
- historical SDF `model_a`
- local SDF components, sampler, UNet, metrics, and plotting utilities
- a small local pipeline and `run_pipeline.py` wrapper so it can be run in isolation

Run:
```bash
python3 /Users/pierrickdeboer/Desktop/thesis/my_code/intermediate_model/model_a_sdf_allslices_reference/run_pipeline.py
```
