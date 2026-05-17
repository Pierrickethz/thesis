from pathlib import Path

LOAD_AE = True

if __package__:
    from . import model, sdf_ae_test_pipeline
else:
    import sys

    _THIS_DIR = Path(__file__).resolve().parent
    if str(_THIS_DIR) not in sys.path:
        sys.path.insert(0, str(_THIS_DIR))
    import model
    import sdf_ae_test_pipeline


def main():
    model.LOADING_AE = bool(LOAD_AE)
    model.OUTPUT_DIR = str(Path(__file__).resolve().parent / "outputs" / "ae_test")
    model.AE_CHECKPOINT_DIR = str(Path(__file__).resolve().parent / "checkpoint_ae")
    sdf_ae_test_pipeline.main()


if __name__ == "__main__":
    main()
