from pathlib import Path

LOAD_AE = True
LOAD_DDM = True

if __package__:
    from . import model, pipeline
else:
    import sys

    _THIS_DIR = Path(__file__).resolve().parent
    if str(_THIS_DIR) not in sys.path:
        sys.path.insert(0, str(_THIS_DIR))
    import model
    import pipeline


def main():
    model.LOADING_AE = bool(LOAD_AE)
    model.LOADING_DDM = bool(LOAD_DDM)
    pipeline.main()


if __name__ == "__main__":
    main()
