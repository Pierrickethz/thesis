import sys
import os
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

os.environ["MODEL_B_LOAD_AE"] = "1"
os.environ["MODEL_B_LOAD_DDM"] = "1"

import model
import pipeline


LOAD_AE = True
LOAD_DDM = True


def main():
    model.LOADING_AE  = LOAD_AE
    model.LOADING_DDM = LOAD_DDM

    print(f"[run_pipeline] LOAD_AE=True   → lade: {model.AE_STATE_PATH}")
    if LOAD_DDM:
        import model as M
        M.refresh_checkpoint_paths()
        print(f"[run_pipeline] LOAD_DDM=True  → lade: {M.DDM_STATE_PATH}")
        print(f"[run_pipeline] LOAD_DDM=True  → stats: {M.DDM_STATS_PATH}")
        if not M.DDM_STATE_PATH.exists():
            print(f"  WARNING: Checkpoint-Datei nicht gefunden! "
                  f"Stelle sicher dass der Cluster-Checkpoint lokal kopiert wurde.")
    else:
        print("[run_pipeline] LOAD_DDM=False → Training startet von Null")

    pipeline.main()


if __name__ == "__main__":
    main()
