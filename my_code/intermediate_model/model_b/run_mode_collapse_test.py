CONDITION_PRESET = "mach_cl_min_area_progress"

try:
    if __package__:
        from . import model
        from .mode_collapse_test_pipeline import main
    else:
        raise ImportError
except Exception:
    import importlib.util
    import sys
    from pathlib import Path

    _THIS_DIR = Path(__file__).resolve().parent
    _PARENT = _THIS_DIR.parent
    if str(_PARENT) not in sys.path:
        sys.path.insert(0, str(_PARENT))
    model_spec = importlib.util.spec_from_file_location("model_b_model", _THIS_DIR / "model.py")
    model = importlib.util.module_from_spec(model_spec)
    model_spec.loader.exec_module(model)
    pipeline_spec = importlib.util.spec_from_file_location("model_b_mode_collapse_test_pipeline", _THIS_DIR / "mode_collapse_test_pipeline.py")
    _pipeline = importlib.util.module_from_spec(pipeline_spec)
    pipeline_spec.loader.exec_module(_pipeline)
    main = _pipeline.main


if __name__ == "__main__":
    model.set_condition_preset(CONDITION_PRESET)
    main()
