import sys
import os
import argparse
from pathlib import Path

_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))


def _env_flag(name: str, default: bool) -> bool:
    value = os.environ.get(name)
    if value is None:
        return bool(default)
    normalized = value.strip().lower()
    if normalized in {"1", "true", "yes", "y", "on"}:
        return True
    if normalized in {"0", "false", "no", "n", "off"}:
        return False
    raise ValueError(f"{name} must be a boolean flag, got {value!r}.")


LOAD_AE = _env_flag("MODEL_B_LOAD_AE", True)
# Default True: load the bestcase checkpoint instead of retraining from scratch.
# Override with MODEL_B_LOAD_DDM=0 to force a fresh training run.
LOAD_DDM = _env_flag("MODEL_B_LOAD_DDM", True)
# Checkpoint stem override: loads ddm_model_b_<STEM>_unet_state_dict.pt from checkpoint_ddm/.
# Empty string → use the auto-generated variant name (normal training path).
DDM_CHECKPOINT_STEM = os.environ.get(
    "MODEL_B_DDM_CHECKPOINT_STEM",
    # Full stem of the bestcase checkpoint (rollout=0.00753, post-Task-4).
    # Exists on both cluster and local under this exact name — no rename needed.
    "cashen_progress_area_dynamic_deployable_current_noprog_nostepcond_snrmin0.05_snrmax5.00_condfilm_nocloser_step1_ex0p002_d1_zdel_s42_newAE_gn8_clip01_pureterm0.05_rawshrink0.010thr0.50_aoadeltax0_isw2-1-1-1",
).strip()
if DDM_CHECKPOINT_STEM:
    os.environ["MODEL_B_DDM_CHECKPOINT_STEM"] = DDM_CHECKPOINT_STEM


def _default_fractions() -> list[int]:
    try:
        from dataefficiency.pipeline import FRACTIONS
    except Exception:
        return [100]
    return list(FRACTIONS)


def main():
    parser = argparse.ArgumentParser(description="Run model_b for one training fraction.")
    parser.add_argument("--fraction", type=int, default=100)
    parser.add_argument("--all", action="store_true", help="Run fractions from dataefficiency.pipeline.")
    args = parser.parse_args()

    import model
    import pipeline

    model.LOADING_AE  = LOAD_AE
    model.LOADING_DDM = LOAD_DDM

    if LOAD_DDM:
        import model as M
        M.refresh_checkpoint_paths()
        stem_info = f" (stem-override: {DDM_CHECKPOINT_STEM})" if DDM_CHECKPOINT_STEM else ""
        print(f"[run_pipeline] LOAD_DDM=True{stem_info}  → lade: {M.DDM_STATE_PATH}")
        print(f"[run_pipeline] LOAD_DDM=True  → stats: {M.DDM_STATS_PATH}")
        if not M.DDM_STATE_PATH.exists() or not M.DDM_STATS_PATH.exists():
            print(
                "  WARNING: Checkpoint-Dateien nicht vollständig gefunden! "
                "Stelle sicher dass State- und Stats-Datei lokal kopiert wurden."
            )
    else:
        print("[run_pipeline] LOAD_DDM=False → Training startet von Null")

    fractions = _default_fractions() if args.all else [args.fraction]
    for fraction in fractions:
        pipeline.main(fraction=fraction)


if __name__ == "__main__":
    main()
