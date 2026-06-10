from dataclasses import dataclass
from pathlib import Path

@dataclass
class Config:
    data_dir: str = "/cluster/home/pdeboer/thesis/external/OptimizingDiffusionSciTech2024-main/data/biased_data"
    output_dir: str = "outputs/gradient_ddpm"
    ae_checkpoint: str | None = None

    seed: int = 42
    batch_size: int = 32
    epochs: int = 4500
    lr: float = 1e-4
    num_workers: int = 0

    # Early stopping (generous): stop only after a long validation-loss plateau,
    # so a slow-converging DDPM is never cut off prematurely. Set patience to 0/None
    # to disable. min_delta is the minimum val-loss improvement that counts as progress.
    early_stop_patience: int = 1000
    early_stop_min_delta: float = 1e-5
    restore_best_weights: bool = True

    # trajectory pairs
    step: int = 1                 # z_k -> z_{k+step}
    use_prev_delta_as_gradient: bool = True

    # Bezier AE defaults. Must match your trained AE if you load a checkpoint.
    n_control_points: int = 32
    n_data_points: int = 192
    z_ae_mode: bool = True
    normalize_z: bool = True

    # diffusion
    timesteps: int = 1000
    beta_start: float = 1e-4
    beta_end: float = 2e-2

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
