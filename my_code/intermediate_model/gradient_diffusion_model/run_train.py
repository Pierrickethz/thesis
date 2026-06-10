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

# Use exactly the same trained Bezier-AE checkpoint as model_a_newAE_kopie so that
# both experiments share an identical latent space / decoder.
MODEL_A_AE_CHECKPOINT = resolve_existing_dir(
    "/cluster/home/pdeboer/thesis/my_code/intermediate_model/model_a_newAE_kopie/checkpoint_ae/ae_state_dict.pt",
    repo_root.parent / "model_a_newAE_kopie" / "checkpoint_ae" / "ae_state_dict.pt",
)


def _file_md5(path: Path) -> str:
    p = Path(path)
    if not p.exists():
        return "<missing>"
    return hashlib.md5(p.read_bytes()).hexdigest()


def main():
    ae_checkpoint = MODEL_A_AE_CHECKPOINT
    model_a_ckpt = MODEL_A_AE_CHECKPOINT
    print("=" * 70)
    print("[AE checkpoint check] gradient_diffusion_model vs model_a_newAE_kopie")
    print(f"  gradient model ae_checkpoint : {ae_checkpoint}")
    print(f"  model_a_newAE_kopie checkpoint: {model_a_ckpt}")
    print(f"  exists                        : {Path(ae_checkpoint).exists()}")
    same_path = Path(ae_checkpoint).resolve() == Path(model_a_ckpt).resolve()
    same_md5 = _file_md5(ae_checkpoint) == _file_md5(model_a_ckpt)
    print(f"  same file path                : {same_path}")
    print(f"  same file contents (md5)      : {same_md5} (md5={_file_md5(ae_checkpoint)})")
    print(f"  -> loading SAME AE checkpoint as model_a_newAE_kopie: {bool(same_path and same_md5)}")
    print("=" * 70)

    for fraction in fractions:
        cfg = Config(
            data_dir=str(data_dir),
            output_dir=str(local_root / "outputs" / f"gradient_ddpm_frac{fraction}"),
            ae_checkpoint=str(ae_checkpoint),  # same Bezier AE checkpoint as model_a_newAE_kopie
            batch_size=32,
            epochs=4500,
            step=1,
            device="cuda",
        )
        train(cfg)


if __name__ == "__main__":
    main()
