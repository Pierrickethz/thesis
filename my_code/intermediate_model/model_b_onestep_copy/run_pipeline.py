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
# Experiment: ISW-Baseline + CosineAnnealing, sonst NICHTS geändert.
# Einzige Variable: LR-Schedule (war kein Schedule, jetzt Cosine 3e-4→3e-6)
# Epochen: 600 (2× Baseline) — genug für LR-Schedule-Effekt ohne zu viel Overfit
model.DDM_TRAIN_EPOCHS  = 600
model.DDM_LR            = 3e-4
model.DDM_LR_MIN_FACTOR = 0.01          # CosineAnnealing: 3e-4 → 3e-6
model.DDM_WEIGHT_DECAY  = 0.0           # kein weight decay für diesen Test

# ── Goal-Conditioning (Idee 1) ─────────────────────────────────────────────
# Model B bekommt z_final (finales optimiertes Airfoil) als extra Input.
# Training: echtes z_final aus Dataset.
# Inference: z_final kommt von Model A (oder Fallback = z_curr).
model.USE_Z_TARGET_COND = False   # deaktiviert
# c_next als zusätzliche Conditions: kein Leakage, im Rollout immer verfügbar
model.USE_C_NEXT_COND = True
model.update_condition_dim()   # c_dim neu berechnen: 6 → 11 (6 c_curr + 1 progress + 4 c_next-basis)

# ── Regularisierung: NICHTS ändern (Baseline-Werte) ───────────────────────
model.DIRECTION_LOSS_WEIGHT = 1.0       # Baseline: 1.0 (implizite Regularisierung!)
model.CURVE_LOSS_WEIGHT     = 0.0       # deaktiviert (bringt nichts, s. Experimente)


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
