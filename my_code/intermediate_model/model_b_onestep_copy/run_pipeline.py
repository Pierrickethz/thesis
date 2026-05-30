import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import model
import pipeline


LOAD_AE  = True
LOAD_DDM = False

# ── Surface alignment loss (upper/lower Bezier curve fitting) ─────────────
# Weight: exp(-k*t) × ISW   calibrated: W=0.3 at t=0,  0.05 at t=100
#   t=0   → 0.300  (full, clean signal)
#   t=100 → 0.050
#   t=200 → ~0.008
#   t=999 → ~0     (near-zero, noisy signal)
# × ISW: 2× weight for early trajectory phase (0-25%) same as main noise loss
# ── Training-Schedule ─────────────────────────────────────────────────────
# Supervisor-Feedback: DDMs brauchen sehr lange Training.
# 300 Epochen (15min) → 1500 Epochen (~75min) + Cosine-Annealing LR-Schedule
model.DDM_TRAIN_EPOCHS  = 1500          # war 300
model.DDM_LR            = 3e-4          # Startwert (unverändert)
model.DDM_LR_MIN_FACTOR = 0.01          # eta_min = 3e-4 × 0.01 = 3e-6 am Ende

# ── Hebel 1: direction_loss senken ────────────────────────────────────────
# Diagnose: direction_loss ist 52.8% von val_total (7.28e-03 bei w=1.0)
# Senken auf 0.1 → erwartet val_total von 1.38e-02 auf ~6e-03
model.DIRECTION_LOSS_WEIGHT = 0.1       # war 1.0

# ── Surface alignment loss ─────────────────────────────────────────────────
model.CURVE_LOSS_WEIGHT       = 0.1
model.CURVE_LOSS_T_MAX        = 700   # linear decay: w(0)=0.1, w(700)=0.0 → ~70% active
model.CURVE_LOSS_UPPER_WEIGHT = 1.0
model.CURVE_LOSS_LOWER_WEIGHT = 1.0


def main():
    model.LOADING_AE  = LOAD_AE
    model.LOADING_DDM = LOAD_DDM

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
