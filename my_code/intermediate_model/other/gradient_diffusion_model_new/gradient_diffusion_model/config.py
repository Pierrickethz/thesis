from dataclasses import dataclass
from pathlib import Path

@dataclass
class Config:
    data_dir: str = "/cluster/home/pdeboer/thesis/external/OptimizingDiffusionSciTech2024-main/data/biased_data"
    output_dir: str = "outputs/gradient_ddpm"
    ae_checkpoint: str | None = None

    n_train_cases: int | None = None
    data_fraction: float = 100.0

    seed: int = 42
    batch_size: int = 32
    epochs: int = 4500
    lr: float = 1e-4
    num_workers: int = 0

    early_stop_patience: int = 600
    early_stop_min_delta: float = 1e-5
    restore_best_weights: bool = True

    step: int = 1
    use_prev_delta_as_gradient: bool = True
    gradient_mode: str = "prev_delta"

    n_control_points: int = 128
    n_data_points: int = 192
    cp_layers: tuple = (384, 384, 256)
    w_layers: tuple = (384, 256)
    w_multiplier: float = 2.0
    w_min: float = 0.1
    z_ae_mode: bool = True
    normalize_z: bool = True

    timesteps: int = 1000
    beta_start: float = 1e-4
    beta_end: float = 2e-2

    eval_ddim_steps: int | None = None
    eval_n_avg: int = 1

    eval_avg_mode: str = "mean"

    isw_phase_weights: tuple | None = None

    prediction_type: str = "epsilon"

    direction_loss_weight: float = 0.0
    direction_loss_progress_max: float | None = None
    direction_loss_delta_waviness_positive_only: bool = False
    direction_vector_loss_weight: float = 0.0
    direction_vector_loss_progress_max: float | None = None

    log_mag_loss_weight: float = 0.0

    use_progress_condition: bool = False

    self_condition: bool = False
    self_condition_prob: float = 0.5
    use_z_initial_condition: bool = False
    use_z_from_initial_condition: bool = False

    waviness_weight_power: float = 0.0
    waviness_weight_clip: tuple = (1.0, 6.0)

    delta_l2_weight_power: float = 0.0
    delta_l2_weight_progress_max: float | None = None
    delta_l2_weight_clip: tuple = (1.0, 6.0)

    state_aug_prob: float = 0.0
    state_aug_std: float = 0.0
    state_aug_progress_max: float | None = None

    train_aoa_head: bool = False
    aoa_head_mode: str = "diffusion"

    base_channels: int = 64
    down_channels: tuple = (64, 128, 256)
    middle_channel: int = 256
    up_channels: tuple = (256, 128, 64)
    embed_c: bool = True
    ddm_weights: tuple = (1.0, 0.20)
    time_dim: int = 64
    cond_dim: int = 4
    alpha_dim: int = 1

    max_generation_metric_samples: int | None = None

    device: str = "cuda"

    @property
    def output_path(self) -> Path:
        return Path(self.output_dir)
