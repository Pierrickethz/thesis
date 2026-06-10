"""Small entry point similar to your prepare/run file."""
from pathlib import Path

from gradient_diffusion_model.config import Config
from gradient_diffusion_model.train import train

fractions = [100]
repo_root = Path(__file__).resolve().parents[0]
local_root = Path(__file__).resolve().parent


def resolve_existing_dir(*candidates):
    for candidate in candidates:
        path = Path(candidate)
        if path.exists():
            return path
    return Path(candidates[0])


data_dir = resolve_existing_dir(
    "/cluster/home/pdeboer/thesis/external/OptimizingDiffusionSciTech2024-main/data/biased_data",
    repo_root / "external" / "OptimizingDiffusionSciTech2024-main" / "data" / "biased_data",
)


def main():
    for fraction in fractions:
        cfg = Config(
            data_dir=str(data_dir),
            output_dir=str(local_root / "outputs" / f"gradient_ddpm_frac{fraction}"),
            ae_checkpoint=None,  # set this to your trained Bezier AE checkpoint path
            batch_size=32,
            epochs=200,
            step=1,
            device="cuda",
        )
        train(cfg)


if __name__ == "__main__":
    main()
