"""Entry point: train + evaluate model_b_onestep.

Run from anywhere:
    python3 path/to/model_b_onestep/run_pipeline.py
"""
import sys
from pathlib import Path

# Put this folder on sys.path so plain `import model` / `import pipeline` find the siblings.
sys.path.insert(0, str(Path(__file__).resolve().parent))

import model
import pipeline


def main():
    model.LOADING_AE = True
    # The DDM architecture and schedule changed (T=1000, noise_std=0.01, no null embeddings,
    # USE_INITIAL_CONDITIONS_ONLY, etc.). Old checkpoints are incompatible — always retrain.
    # Flip this to True only after a successful run produces a checkpoint with the new config.
    model.LOADING_DDM = False
    pipeline.main()


if __name__ == "__main__":
    main()
