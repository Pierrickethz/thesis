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
        try:
            state_path, stats_path, reason = M.resolve_existing_ddm_checkpoint()
            print(f"[run_pipeline] LOAD_DDM=True  → lade ({reason}): {state_path}")
            print(f"[run_pipeline] LOAD_DDM=True  → stats: {stats_path}")
        except FileNotFoundError as exc:
            print(str(exc))
            raise
    else:
        print("[run_pipeline] LOAD_DDM=False → Training startet von Null")

    fractions = _default_fractions() if args.all else [args.fraction]
    for fraction in fractions:
        pipeline.main(fraction=fraction, load_ddm=LOAD_DDM)


if __name__ == "__main__":
    main()
