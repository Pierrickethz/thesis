from pathlib import Path

try:
    if __package__:
        from . import mode_collapse_test_pipeline
    else:
        raise ImportError
except Exception:
    import importlib.util
    import sys

    _THIS_DIR = Path(__file__).resolve().parent
    _PARENT = _THIS_DIR.parent
    if str(_PARENT) not in sys.path:
        sys.path.insert(0, str(_PARENT))
    spec = importlib.util.spec_from_file_location("model_b_segmented_curriculum_mode_collapse_test_pipeline", _THIS_DIR / "mode_collapse_test_pipeline.py")
    mode_collapse_test_pipeline = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mode_collapse_test_pipeline)


def main():
    mode_collapse_test_pipeline.main()


if __name__ == "__main__":
    main()
