from pathlib import Path

try:
    if __package__:
        from . import model
        from . import pipeline
    else:
        raise ImportError
except Exception:
    import importlib.util
    import sys

    _THIS_DIR = Path(__file__).resolve().parent
    _PARENT = _THIS_DIR.parent
    if str(_PARENT) not in sys.path:
        sys.path.insert(0, str(_PARENT))
    model_spec = importlib.util.spec_from_file_location("model_b_onestep_model", _THIS_DIR / "model.py")
    model = importlib.util.module_from_spec(model_spec)
    assert model_spec.loader is not None
    model_spec.loader.exec_module(model)
    spec = importlib.util.spec_from_file_location("model_b_onestep_pipeline", _THIS_DIR / "pipeline.py")
    pipeline = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(pipeline)


def main():
    model.LOADING_AE = False
    model.LOADING_DDM = False
    pipeline.main()


if __name__ == "__main__":
    main()
