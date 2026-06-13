from dataclasses import dataclass
from pathlib import Path

@dataclass
class Config:
    data_dir: str = "/cluster/home/pdeboer/thesis/external/OptimizingDiffusionSciTech2024-main/data/biased_data"
    output_dir: str = "outputs/gradient_ddpm"
    ae_checkpoint: str | None = None

    # data-ablation (thesis O3): train on the first `n_train_cases` TRAINING cases = optimization
    # RUNS (by case_num). This is the expensive unit of data generation; the stepwise model just
    # amplifies the same runs into more trajectory pairs. n_train_cases (absolute) takes precedence
    # over data_fraction (%). Mirrors model_a's subset_fraction (one sample/case, arr[:n_keep] after
    # sort by case_num) so both models see the SAME cases. Val/test always stay full. None = all.
    n_train_cases: int | None = None
    data_fraction: float = 100.0

    seed: int = 42
    batch_size: int = 32
    epochs: int = 4500
    lr: float = 1e-4
    num_workers: int = 0

    # Early stopping (generous): stop only after a long validation-loss plateau,
    # so a slow-converging DDPM is never cut off prematurely. Set patience to 0/None
    # to disable. min_delta is the minimum val-loss improvement that counts as progress.
    early_stop_patience: int = 600
    early_stop_min_delta: float = 1e-5
    restore_best_weights: bool = True

    # trajectory pairs
    step: int = 1                 # z_k -> z_{k+step}
    use_prev_delta_as_gradient: bool = True

    # Bezier AE architecture. Must match the trained AE checkpoint. These defaults
    # are the wavy_ae "128-CP wide" AE (best reconstruction on wavy/mid-section contours).
    # load_ae also reads the architecture from the checkpoint's stored config, so a
    # mismatch is auto-corrected; keep these in sync for clarity.
    n_control_points: int = 128
    n_data_points: int = 192
    cp_layers: tuple = (384, 384, 256)
    w_layers: tuple = (384, 256)
    w_multiplier: float = 2.0
    w_min: float = 0.1
    z_ae_mode: bool = True
    normalize_z: bool = True

    # diffusion
    timesteps: int = 1000
    beta_start: float = 1e-4
    beta_end: float = 2e-2

    # fast generation eval: use DDIM with this many steps (None = full ancestral
    # DDPM) and average eval_n_avg samples (reduces single-shot variance).
    eval_ddim_steps: int | None = None
    eval_n_avg: int = 1
    # how to combine the eval_n_avg samples: "mean" (variance reduction, best xy_mse but
    # shrinks wavy amplitude) or "magpreserve" (averaged direction rescaled to the mean
    # individual magnitude -> keeps direction, restores amplitude).
    eval_avg_mode: str = "mean"

    # ===================================================================== #
    # Experiment levers. Each is an INDEPENDENT one-variable arm vs. the
    # baseline (epsilon prediction, neutral loss, 4-dim condition). They all
    # compose, so combined arms (e.g. ISW+x0) are possible too. Defaults below
    # reproduce the baseline exactly.
    # ===================================================================== #

    # ISW phase weighting (E2 magnitude lever, mirrors model_b's ISW_PHASE_WEIGHTS).
    # The loss is reweighted per sample by trajectory position: progress in [0,1) is
    # split into len(isw_phase_weights) equal phase bins and the bin's weight scales
    # that sample's loss. (2.0,1,1,1) => the first 25% of every trajectory (the large
    # early steps) counts 2x, fighting the early-magnitude under-shoot. None/(1,1,1,1)
    # => neutral (plain MSE; keeps the pre-ISW baseline reproducible).
    isw_phase_weights: tuple | None = None

    # Prediction parameterization. "epsilon" (predict the injected noise, the baseline)
    # or "x0" (predict the clean delta directly). x0 tends to preserve step magnitude
    # better than epsilon (which regresses magnitude to the mean) -> E2 lever.
    prediction_type: str = "epsilon"   # "epsilon" | "x0"

    # Direction loss (B / cos_raw lever, mirrors model_b's DIRECTION_LOSS_WEIGHT).
    # >0 adds w * mean(1 - cos(pred_x0, true)) computed in the RAW (denormalized)
    # latent — the space cos_raw lives in. pred_x0 is reconstructed from the model
    # output (direct in x0-mode, via the closed form in epsilon-mode). 0 = off.
    direction_loss_weight: float = 0.0

    # Log-magnitude loss (E2 magnitude lever, mirrors model_b's LOG_MAG_LOSS_WEIGHT).
    # >0 adds w * mean( clamp(log(||pred_x0||/||true||), -5, 5)^2 ) in raw latent,
    # penalizing magnitude under-/over-shoot directly. 0 = off.
    log_mag_loss_weight: float = 0.0

    # Progress conditioning (B / direction lever, mirrors model_b's "progress" preset).
    # Appends the trajectory position scalar to the condition vector c (cond_dim 4->5),
    # so the model can disambiguate "same z_current, different trajectory stage ->
    # different direction". False = baseline 4-dim condition.
    use_progress_condition: bool = False

    # Waviness reweighting (smooth->wavy magnitude-undershoot lever, mirrors wavy_ae's
    # sample_weights). >0 reweights each sample's loss by clip((target_waviness /
    # median_waviness) ** power, clip), upweighting the wave-adding / wavy-target pairs
    # that the model under-shoots. 0 = off. Composes with the other per-sample weights.
    waviness_weight_power: float = 0.0
    waviness_weight_clip: tuple = (1.0, 6.0)

    # Decoupled AoA head: every geometry training run ALSO trains + evaluates a separate
    # AoA-increment predictor (model_b-style diffusion, but a separate network so the
    # geometry is unchanged). On => fills the AoA metrics + saves aoa_head.pt. This makes
    # the data-ablation runs automatically include AoA. mode: "diffusion" (model_b-like)
    # or "mlp" (cheap deterministic fallback).
    train_aoa_head: bool = True
    aoa_head_mode: str = "diffusion"

    # simple model
    base_channels: int = 64
    time_dim: int = 64
    cond_dim: int = 4
    alpha_dim: int = 1

    # metrics: None means use full test trajectory set
    max_generation_metric_samples: int | None = None

    device: str = "cuda"

    @property
    def output_path(self) -> Path:
        return Path(self.output_dir)
