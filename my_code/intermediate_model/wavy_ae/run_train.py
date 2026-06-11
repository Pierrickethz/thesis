"""Entry point: re-train the Bezier AE to better capture wavy airfoils.

Resolves the data + baseline-AE-checkpoint paths for both the cluster and a
local checkout, then trains and prints a baseline-vs-new comparison.
"""
from pathlib import Path

from wavy_ae.config import WavyAEConfig
from wavy_ae.train import train

repo_root = Path(__file__).resolve().parents[0]   # .../wavy_ae
local_root = Path(__file__).resolve().parent


def resolve_existing(*candidates):
    for c in candidates:
        if Path(c).exists():
            return Path(c)
    return Path(candidates[0])


data_dir = resolve_existing(
    "/cluster/home/pdeboer/thesis/external/OptimizingDiffusionSciTech2024-main/data/biased_data",
    repo_root.parents[2] / "external" / "OptimizingDiffusionSciTech2024-main" / "data" / "biased_data",
)

# the current AE (model_a) — used for warm-start and as the baseline to beat
baseline_ae = resolve_existing(
    "/cluster/home/pdeboer/thesis/my_code/intermediate_model/model_a_newAE_kopie/checkpoint_ae/ae_state_dict.pt",
    repo_root.parent / "model_a_newAE_kopie" / "checkpoint_ae" / "ae_state_dict.pt",
)


def main():
    cfg = WavyAEConfig(
        data_dir=str(data_dir),
        output_dir=str(local_root / "outputs" / "wavy_ae"),
        baseline_ae_checkpoint=str(baseline_ae),
        epochs=800,
        n_control_points=32,          # current architecture; bump to 48/64 for more wave capacity
        warm_start_from_baseline=True,
        device="cuda",
    )
    print(f"[paths] data_dir={cfg.data_dir}")
    print(f"[paths] baseline_ae={cfg.baseline_ae_checkpoint} (exists={Path(cfg.baseline_ae_checkpoint).exists()})")
    train(cfg)


if __name__ == "__main__":
    main()
