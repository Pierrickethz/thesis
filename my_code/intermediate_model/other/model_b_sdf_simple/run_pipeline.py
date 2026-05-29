from pathlib import Path

try:
    if __package__:
        from . import model
        from . import pipeline
    else:
        raise ImportError
except Exception:
    import importlib
    import sys

    _THIS_DIR = Path(__file__).resolve().parent
    _PARENT = _THIS_DIR.parent
    if str(_PARENT) not in sys.path:
        sys.path.insert(0, str(_PARENT))
    model = importlib.import_module("model_b_sdf_simple.model")
    pipeline = importlib.import_module("model_b_sdf_simple.pipeline")


def main():
    model.LOADING_AE = True
    model.LOADING_REGRESSOR = False
    pipeline.main()


if __name__ == "__main__":
    main()
