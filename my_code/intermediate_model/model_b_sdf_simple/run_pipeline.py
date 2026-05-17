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
    model_spec = importlib.util.spec_from_file_location("model_b_sdf_simple_model", _THIS_DIR / "model.py")
    model = importlib.util.module_from_spec(model_spec)
    assert model_spec.loader is not None
    model_spec.loader.exec_module(model)
    pipeline_spec = importlib.util.spec_from_file_location("model_b_sdf_simple_pipeline", _THIS_DIR / "pipeline.py")
    pipeline = importlib.util.module_from_spec(pipeline_spec)
    assert pipeline_spec.loader is not None
    pipeline_spec.loader.exec_module(pipeline)


def main():
    model.LOADING_AE = True
    model.LOADING_REGRESSOR = False
    pipeline.main()


if __name__ == "__main__":
    main()
