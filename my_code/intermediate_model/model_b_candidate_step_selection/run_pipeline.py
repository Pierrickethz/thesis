from pathlib import Path

LOAD_AE = True
LOAD_DDM = True
LOAD_SCORER = True
CONDITION_PRESET = "mach_cl_min_area_progress"

try:
    if __package__:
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
    spec = importlib.util.spec_from_file_location("model_b_pipeline", _THIS_DIR / "pipeline.py")
    pipeline = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(pipeline)


def main():
    pipeline.model.LOADING_AE = bool(LOAD_AE)
    pipeline.model.LOADING_DDM = bool(LOAD_DDM)
    pipeline.model.LOADING_SCORER = bool(LOAD_SCORER)
    pipeline.model.set_condition_preset(CONDITION_PRESET)
    pipeline.main() #main from pipeline.py opening


if __name__ == "__main__":
    main()
