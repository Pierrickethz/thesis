import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import model
import pipeline

# ═══════════════════════════════════════════════════════════════
#  KONFIGURATION — hier einstellen vor dem Start
# ═══════════════════════════════════════════════════════════════

LOAD_AE  = True   # True  → AE-Checkpoint laden
                  # False → AE neu trainieren

LOAD_DDM = True   # True  → DDM-Checkpoint laden  (nur evaluieren / weiter-loggen)
                  # False → DDM neu trainieren von Null

# ═══════════════════════════════════════════════════════════════


def main():
    model.LOADING_AE  = LOAD_AE
    model.LOADING_DDM = LOAD_DDM

    if LOAD_DDM:
        # Checkpoint-Pfad anzeigen damit man sieht was geladen wird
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
