import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import model
import pipeline


def main():
    model.LOADING_AE = True
    model.LOADING_DDM = False
    pipeline.main()


if __name__ == "__main__":
    main()
