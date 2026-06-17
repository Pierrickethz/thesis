"""Small entry point similar to your prepare/run file."""
import hashlib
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
    repo_root.parents[2] / "external" / "OptimizingDiffusionSciTech2024-main" / "data" / "biased_data",
    repo_root / "external" / "OptimizingDiffusionSciTech2024-main" / "data" / "biased_data",
)

WAVY_AE_CHECKPOINT = resolve_existing_dir(
    "/cluster/home/pdeboer/thesis/my_code/intermediate_model/wavy_ae/outputs/wavy_ae_cp96/wavy_ae_best.pt",
    repo_root.parent / "wavy_ae" / "outputs" / "wavy_ae_cp96" / "wavy_ae_best.pt",
    repo_root.parents[2] / "wavy_ae" / "outputs" / "wavy_ae_cp96" / "wavy_ae_best.pt",
)

def _file_md5(path: Path) -> str:
    p = Path(path)
    if not p.exists():
        return "<missing>"
    return hashlib.md5(p.read_bytes()).hexdigest()

def main():
    ae_checkpoint = WAVY_AE_CHECKPOINT
    print("=" * 70)
    print("[AE checkpoint] gradient_diffusion_model uses the wavy_ae 96-CP-wide AE")
    print(f"  ae_checkpoint : {ae_checkpoint}")
    print(f"  exists        : {Path(ae_checkpoint).exists()}")
    print(f"  md5           : {_file_md5(ae_checkpoint)}")
    if not Path(ae_checkpoint).exists():
        print("  WARNING: checkpoint not found -> run wavy_ae cp96 first "
              "(or set ae_checkpoint to your trained AE).")
    print("=" * 70)

    isw_phase_weights = (2.0, 1.0, 1.0, 1.0)
    run_tag = "isw2" if isw_phase_weights else "baseline"

    for fraction in fractions:
        cfg = Config(
            data_dir=str(data_dir),
            output_dir=str(local_root / "outputs" / f"gradient_ddpm_cp96_{run_tag}_frac{fraction}"),
            ae_checkpoint=str(ae_checkpoint),
            batch_size=32,
            epochs=4500,
            step=1,
            beta_end=0.02,
            eval_ddim_steps=5,
            eval_n_avg=8,
            isw_phase_weights=isw_phase_weights,
            device="cuda",
        )
        train(cfg)

if __name__ == "__main__":
    main()
