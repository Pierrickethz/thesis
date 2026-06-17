# Architekturvergleich: Model A vs. Step5 Winner

Vergleich zwischen:

- `model_a_newAE_kopie_new`
- `gradient_diffusion_model_step5`, Arm `x0_progress_logmag_bwd2grad_wavy_dir150_early075`

Die Werte unten sind aus Codepfaden gelesen, nicht aus README-Kommentaren. Wichtigste Belege:

- Model A Data: `model_a_newAE_kopie_new/pipeline.py:55-107`
- Model A Hyperparams/Build: `model_a_newAE_kopie_new/model.py:84-204`, `842-863`, `1030-1143`
- Model A UNet/DDM intern: `model_a_newAE_kopie_new/ddm/unets.py:250-385`, `ddm/ddms.py:31-120`, `467-580`
- Step5 Data: `gradient_diffusion_model_step5/gradient_diffusion_model/dataset.py:50-129`, `142-207`
- Step5 Config/Arm: `gradient_diffusion_model_step5/gradient_diffusion_model/config.py:4-89`, `run_arm.py:213-221`, `678-695`
- Step5 Train/UNet/DDPM intern: `gradient_diffusion_model_step5/gradient_diffusion_model/train.py:129-194`, `unet.py:34-104`, `diffusion.py:5-247`

## Architektur

| Komponente | Model A `model_a_newAE_kopie_new` | Step5 Winner `x0_progress_logmag_bwd2grad_wavy_dir150_early075` |
|---|---|---|
| Data | Direct pairs: pro `case_num` wird erste `initial==1`-Zeile mit erster `final==1`-Zeile gemerged. Input ist `init_airfoil`, Target ist `final_airfoil`. Conditions aus final row: `mach`, `reynolds`, `cl_target`, `min_area`. | Trajectory pairs: pro Case alle lokalen Paare `x_i -> x_{i+step}` mit `step=5`. Zusätzlich `x_{i-1}`, `x_{i-2}`, `x_initial`, `progress`, `delta_waviness`. Target ist `delta_z = z_{i+5} - z_i`. |
| Training pairs | Eine Trainingsprobe pro Optimierungsrun/Case. Data efficiency subset hält erste `N` Cases. | Mehrere lokale Paare pro Case. Bei n100: `train_pairs=2221`, val `901`, test `2664`; bei n50: `train_pairs=991`. |
| AE architecture | Bezier AE: `n_control_points=128`, `n_data_points=192`, `cp_layers=[384,384,256]`, `w_layers=[384,256]`, `latent_channels=3`, `latent_n_dim=128`, `w_multiplier=2`, `w_min=0.1`, fixed loop endpoints when unrestricted false. | Gleiches Bezier-AE-Klassenlayout und gleiche Default-Architektur: `n_control_points=128`, `n_data_points=192`, `cp_layers=(384,384,256)`, `w_layers=(384,256)`, `w_multiplier=2`, `w_min=0.1`. Wird aus shared `wavy_ae_cp128` checkpoint geladen. |
| AE training/loading | `LOADING_AE=True` in pipeline; lädt shared/checkpoint, sonst 500 epochs, batch 64, Adam lr `1e-3`, reg `2e-4`, cosine scheduler. | Lädt AE checkpoint in `load_ae`; trainiert AE nicht im Step5-Run. |
| Latent representation | `encode(... return_z=True, normalize_output=False)` im Model-A-DDM-Pfad; latents werden danach separat standardisiert mit train target + train init. | `encode(... z_ae_mode=True, normalize_output=True)`, also AE-normalized Bezier latent; Dataset standardisiert `delta` und `grad` mit `LATENT_STD_EPS=1e-2`. |
| UNet input/target | Diffundiert final target latent `z_final` und AoA scalar; `x_init` wird als zusätzlicher latent input in UNet gegeben. | Diffundiert lokalen Delta-Latent `delta_z`; UNet bekommt `delta_t`, `grad`, `z_current`, conditions, `alpha`, time. |
| UNet core | `UNET`: `N_dim=128`, `latent_channels=3`, `down_channels=[64,128]`, `middle_channel=128`, `up_channels=[128,64]`, `time_emb_dim=64`, `upsampling_factor=2`, kernel 3, circular padding, GELU. | `SimpleGradientUNet1D`: `z_channels=3`, `n_points=128`, `base=64`, `time_dim=64`; blocks are `in->64`, `64->128`, mid `128->128`, up concat `192->64`, out `64->3`; avg pool + nearest upsample. |
| UNet conditioning dimensions | `c_dim=4`, `c_dim_latent=16`; cond network maps raw c to 16-dim latent. `alpha` is a separate noisy scalar output path. | `cfg.cond_dim` becomes 5 because `progress` is appended to 4 base conditions. `cfg.alpha_dim=1`; alpha is conditioning scalar only, not geometry target. |
| FiLM + z_prev | `film_conditioning=False`; `embed_c=False`; conditions are still concatenated through `cond_emb/cond_map`. `x0`/initial latent is passed to UNet. | No FiLM. `self_condition=False`, `use_z_initial_condition=False`, `use_z_from_initial_condition=False` for winner. `z_current` is always an input; `grad=bwd2` is always an input. |
| Norm layer | Model A UNet uses `block_norms=[True,True,True]` in active config; this activates norm in down/mid/up blocks. | Step5 `ConvBlock` has Conv1d+GELU+Conv1d+GELU; no normalization layer. |
| DDM schedule | `BaselineSampler_AoA`: `T=1000`, x beta start/end `1e-4 -> 0.02`, AoA beta `1e-4 -> 0.26`, pred mode `epsilon`, DDIM off. | `DDPM`: `timesteps=1000`, `beta_start=1e-4`, `beta_end=2e-2`; winner overrides `prediction_type="x0"`. Eval uses `eval_ddim_steps=5`, `eval_n_avg=8`. |
| DDM objective | Network predicts epsilon for target latent and alpha noise. Geometry loss only: `DDM_WEIGHTS=(1.0,0.0)`, so AoA loss is computed but not weighted into geometry DDM. Loss type MSE. | Network predicts clean `x0` delta. Base loss MSE on normalized delta target. Extra raw-latent losses: direction + log magnitude. |
| Direction/LogMag loss | None in Model A DDM. | `direction_loss_weight=0.150`; only for `progress <= 0.75` and only positive `delta_waviness`; `log_mag_loss_weight=0.005`; direction vector loss off. |
| ISW `(2,1,1,1)` | Not used in active Model A. | `isw_phase_weights=None`; no ISW. |
| State augmentation / self-conditioning | Not present in Model A DDM. | `self_condition=False`, `self_condition_prob=0.5` unused; `state_aug_prob=0.0`, `state_aug_std=0.0`. |
| Conditions | `mach`, `reynolds`, `cl_target`, `min_area`; standardized by fixed `PARAMS_MEAN_STD`. `alpha_final` is separately normalized for AoA path. | Same four base conditions plus `progress`; standardized from train split. Alpha target/current from `idx_next` is standardized and used as scalar conditioning. |
| Optimizer | DDM uses Adam lr `1e-3`, betas `(0.9,0.99)`, weight decay `0`; ReduceLROnPlateau patience `600`; batch 32; epochs 4500. | AdamW lr `1e-4`, batch 32, epochs 4500, early stopping patience 600, min delta `1e-5`, restore best weights. |
| Rollout / delta clip | Model A is direct final generation; no trajectory rollout delta clip. | Rollout diagnostics use autoregressive step rollout; best comparison uses `delta_clip=0.075`. n100 clipped rollout xy_mse `4.2627e-05`, unclipped `5.9723e-05`. |
| Extra tools/functions | Separate AoA diffusion head, AE floor eval, diagnostics, plotting, run summaries. | Diagnostics pipeline: rollout clipped/unclipped, oracle magnitude/direction, first25 teacher-force/scaling, AoA information probes, sampler sweep, diag comparisons. |

## Results

| Metrik | Model A `model_a_newAE_kopie_new_frac100` | Step5 Winner n100 |
|---|---:|---:|
| AE xy_recon_mse global/test | `1.1459e-06` on all Model-A test airfoils (`n_test=3364`) | AE endpoint floor target xy_mse `2.3908e-05` on 140 final endpoints; trajectory floor `2.8627e-05` |
| AE-Floor RMSE, 140 cases | Not separately stored as fair endpoint floor in Model-A summary | `4.8896e-03` target endpoint RMSE |
| DDM generated xy_mse | `2.1016e-05` direct final generation | one-step local `6.1136e-05`; clipped rollout final `4.2627e-05` |
| DDM generated xy_rmse | `4.5843e-03` | one-step local `7.8190e-03`; clipped rollout RMSE approx `sqrt(4.2627e-05)=6.528e-03` |
| DDM-index gen/floor | Model A vs its own AE test recon: `2.1016e-05 / 1.1459e-06 = 18.34` | rollout/fair endpoint floor: `4.2627e-05 / 2.3908e-05 = 1.78` |
| dropped cases | `0` | `0` |
| contour rate | `1.0` | `1.0` |
| AoA MAE | `0.3667` | trained diffusion AoA head in metrics: `9.4217`; note diagnostics indicated simple AoA probes are better than this diffusion head. |

## Kurzfazit

Model A ist eine direkte inverse Generierung `initial -> final`. Step5 Winner ist kein direkter Finalgenerator, sondern ein lokales trajectory-step Modell `x_i -> x_{i+5}` im AE-Latentraum. Deshalb ist die faire Ergebniszeile für Step5 meist der clipped rollout, nicht nur die one-step local MSE. Der Winner nutzt keine FiLM/history/self-conditioning-Extras, sondern gewinnt über `x0`-Prediction, Progress-Conditioning, `bwd2`-Gradient, Direction-Loss für frühe smooth-to-wavy Schritte und kleinen LogMag-Loss.
