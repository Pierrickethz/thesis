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
    return value.strip().lower() in {"1", "true", "yes", "y", "on"}


LOAD_AE = _env_flag("MODEL_B_LOAD_AE", True)
LOAD_DDM = _env_flag("MODEL_B_LOAD_DDM", False)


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
        print(f"[run_pipeline] LOAD_DDM=True  → preferred best: {M.DDM_BEST_STATE_PATH}")
        print(f"[run_pipeline] LOAD_DDM=True  → preferred best stats: {M.DDM_BEST_STATS_PATH}")
        print(f"[run_pipeline] LOAD_DDM=True  → lade: {M.DDM_STATE_PATH}")
        print(f"[run_pipeline] LOAD_DDM=True  → stats: {M.DDM_STATS_PATH}")
        if not (M.DDM_BEST_STATE_PATH.exists() and M.DDM_BEST_STATS_PATH.exists()) and not M.DDM_STATE_PATH.exists():
            print(f"  WARNING: Checkpoint-Datei nicht gefunden! "
                  f"Stelle sicher dass der Cluster-Checkpoint lokal kopiert wurde.")
    else:
        print("[run_pipeline] LOAD_DDM=False → Training startet von Null")

    fractions = _default_fractions() if args.all else [args.fraction]
    for fraction in fractions:
        pipeline.main(fraction=fraction)


if __name__ == "__main__":
    main()
