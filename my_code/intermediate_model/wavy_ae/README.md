# wavy_ae

Re-train the **same Bezier autoencoder** to better reconstruct **wavy** (high
mid-chord curvature) airfoils. Motivation: the gradient diffusion model is
already near the AE's reconstruction floor, and that floor is dominated by the
wavy contours — the current AE smooths the mid-chord waves (see
`gradient_diffusion_model/analyze_ae.py`). This experiment tries to push that
floor down on wavy shapes.

Everything runs on **chord-renormalized** contours (x→[0,1], TE centered), the
frame in which the waves are well defined and the reconstruction floor is
measured with `shape_mse`.

## Levers (in `wavy_ae/config.py`)
- **per-sample wavy weighting** — loss weight ∝ `(waviness / median)^power`, clamped,
  so the AE spends capacity on wavy contours.
- **curvature loss** — matches the local 2nd-difference (the waves) in the
  mid-chord band in decoded space.
- **lower `reg_fac`** (5e-5 vs model_a's 2e-4) — lets the control polygon wiggle.
- **`n_control_points`** — 32 = current architecture (warm-started from model_a).
  Bump to 48/64 for more high-frequency capacity (disables warm-start).

## Run
```bash
python run_train.py
# or
python -m wavy_ae.train --baseline_ae_checkpoint /path/to/model_a/ae_state_dict.pt --epochs 800
```

## Output (`outputs/wavy_ae/`)
- `wavy_ae_best.pt` / `wavy_ae_last.pt` — trained AE
- `wavy_ae_metrics.json` — baseline-vs-new `shape_mse` stratified by waviness
- `wavy_ae_compare_waviest.png` — target vs current-AE vs new-AE on the waviest contours
- `wavy_ae_loss.png`, `wavy_ae_history.csv`

The console prints a baseline-vs-new table; the key number is `wavy_third` /
`waviest_10pct` `shape_mse` — that is where the current AE struggles.

> Note: this trains a standalone AE for analysis. Swapping it into the gradient
> model would require matching the latent/normalization frame and re-encoding.
