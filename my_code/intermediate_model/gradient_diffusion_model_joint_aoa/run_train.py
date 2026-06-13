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

# New Bezier AE from the wavy_ae experiment: 128 control points + wide encoder
# ([384,384,256]/[384,256]). Best reconstruction on wavy/mid-section contours -> raises
# the pipeline ceiling the most. NOTE: bigger latent ([3,126]) -> heavier for the DDPM
# (open learnability test). This checkpoint lives under wavy_ae/outputs/ (gitignored)
# -> it must exist on the machine you run on (produced by the wavy_ae cp128 run).
WAVY_AE_CHECKPOINT = resolve_existing_dir(
    "/cluster/home/pdeboer/thesis/my_code/intermediate_model/wavy_ae/outputs/wavy_ae_cp128/wavy_ae_best.pt",
    repo_root.parent / "wavy_ae" / "outputs" / "wavy_ae_cp128" / "wavy_ae_best.pt",
)


def _file_md5(path: Path) -> str:
    p = Path(path)
    if not p.exists():
        return "<missing>"
    return hashlib.md5(p.read_bytes()).hexdigest()


def main():
    ae_checkpoint = WAVY_AE_CHECKPOINT
    print("=" * 70)
    print("[AE checkpoint] gradient_diffusion_model_joint_aoa uses the wavy_ae 128-CP-wide AE")
    print(f"  ae_checkpoint : {ae_checkpoint}")
    print(f"  exists        : {Path(ae_checkpoint).exists()}")
    print(f"  md5           : {_file_md5(ae_checkpoint)}")
    if not Path(ae_checkpoint).exists():
        print("  WARNING: checkpoint not found -> run wavy_ae cp128 first "
              "(or set ae_checkpoint to your trained AE).")
    print("=" * 70)

    # ISW phase weighting (E2 magnitude lever): weight the first 25% of every trajectory
    # 2x so the large early steps stop being under-shot (E2 showed the first bin ~halved).
    # Set to None for the pre-ISW baseline; (2.0,1,1,1) is the active experiment. Keep a
    # distinct output_dir so baseline vs ISW stays a clean one-variable comparison.
    isw_phase_weights = (2.0, 1.0, 1.0, 1.0)
    run_tag = "isw2" if isw_phase_weights else "baseline"

    for fraction in fractions:
        cfg = Config(
            data_dir=str(data_dir),
            output_dir=str(local_root / "outputs" / f"gradient_ddpm_joint_aoa_next_cp128_{run_tag}_frac{fraction}"),
            ae_checkpoint=str(ae_checkpoint),  # wavy_ae 128-CP-wide AE (architecture auto-read from ckpt)
            batch_size=32,
            epochs=4500,
            step=1,             # canonical single-step task (next recorded slice; pairs are overlapping/stride-1).
            beta_end=0.02,      # baseline schedule; the beta_end=0.002 hypothesis is a separate CLI experiment.
            eval_ddim_steps=5,  # fast generation eval: DDIM-5 x8 ~= DDPM-1000 quality at ~200x fewer model calls.
            eval_n_avg=8,
            isw_phase_weights=isw_phase_weights,
            device="cuda",
        )
        train(cfg)


if __name__ == "__main__":
    main()
