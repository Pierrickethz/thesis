from pathlib import Path

try:
    if __package__:
        from . import latent_segment_visualization_pipeline as pipeline
    else:
        raise ImportError
except Exception:
    import importlib.util
    import sys

    _THIS_DIR = Path(__file__).resolve().parent
    _PARENT = _THIS_DIR.parent
    if str(_PARENT) not in sys.path:
        sys.path.insert(0, str(_PARENT))
    spec = importlib.util.spec_from_file_location("model_b_segmented_curriculum_latent_segment_viz", _THIS_DIR / "latent_segment_visualization_pipeline.py")
    pipeline = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(pipeline)


def main():
    pipeline.main()


if __name__ == "__main__":
    main()
