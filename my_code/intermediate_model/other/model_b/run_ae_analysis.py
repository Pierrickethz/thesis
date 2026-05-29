from __future__ import annotations

import importlib.util
from pathlib import Path


def load_pipeline():
    try:
        from . import ae_analysis_pipeline
        return ae_analysis_pipeline
    except Exception:
        this_dir = Path(__file__).resolve().parent
        spec = importlib.util.spec_from_file_location("model_b_ae_analysis_pipeline", this_dir / "ae_analysis_pipeline.py")
        module = importlib.util.module_from_spec(spec)
        assert spec.loader is not None
        spec.loader.exec_module(module)
        return module


def main() -> None:
    pipeline = load_pipeline()
    pipeline.main()


if __name__ == "__main__":
    main()
