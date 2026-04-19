from __future__ import annotations

import json
from pathlib import Path

if __package__:
    from .candidates import TOP_CANDIDATES
    from ..main_bezier import model as base_model
    from ..main_bezier import pipeline as base_pipeline
else:
    import sys

    _THIS_DIR = Path(__file__).resolve().parent
    _PARENT = _THIS_DIR.parent
    if str(_PARENT) not in sys.path:
        sys.path.insert(0, str(_PARENT))
    from main_bezier import model as base_model
    from main_bezier import pipeline as base_pipeline
    from main_bezier_sweep_kandidaten.candidates import TOP_CANDIDATES


fractions = [100]
local_root = Path(__file__).resolve().parent
output_root = local_root / "outputs"


def ensure_dir(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    return path


def save_json(obj, path: Path) -> None:
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2)


def run_candidate(candidate: dict, prepared_a: dict, fraction: int) -> None:
    candidate_root = ensure_dir(output_root / candidate["name"])
    fraction_root = ensure_dir(candidate_root / f"frac{fraction}")

    base_model.DATA_DIR = str(base_pipeline.data_dir_a)
    base_model.DEVICE = "auto"
    base_model.TRAIN_FRACTION = fraction
    base_model.OUTPUT_DIR = str(fraction_root)
    base_model.SEED = base_pipeline.seed
    base_model.BATCH_SIZE = base_pipeline.batch_size
    base_model.LOADING_AE = True
    base_model.LOADING_DDM = True
    base_model.AE_CHECKPOINT_DIR = base_model.LOCAL_ROOT / "checkpoint_ae"
    base_model.AE_STATE_PATH = base_model.AE_CHECKPOINT_DIR / "ae_state_dict.pt"
    base_model.AE_STATS_PATH = base_model.AE_CHECKPOINT_DIR / "ae_stats.pt"
    base_model.DDM_STATE_PATH = Path(candidate["ddm_checkpoint_path"])
    base_model.DDM_STATS_PATH = Path(candidate["ddm_stats_path"])
    base_model.DDM_CHECKPOINT_DIR = base_model.DDM_STATE_PATH.parent
    base_model.SAVE_DIFFUSION_PLOTS = True

    save_json(candidate, candidate_root / "candidate_info.json")
    print(f"\nRunning {candidate['name']} from {candidate['run_tag']}")
    base_model.main(prepared_a)
    print(f"Saved candidate output to {fraction_root}")


def main() -> None:
    prepared_a = base_pipeline.prepare_data_a()
    for fraction in fractions:
        for candidate in TOP_CANDIDATES:
            run_candidate(candidate, prepared_a, fraction)


if __name__ == "__main__":
    main()
