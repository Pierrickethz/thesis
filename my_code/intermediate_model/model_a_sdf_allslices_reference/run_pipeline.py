from pathlib import Path

if __package__:
    from . import pipeline
else:
    import sys

    _THIS_DIR = Path(__file__).resolve().parent
    if str(_THIS_DIR) not in sys.path:
        sys.path.insert(0, str(_THIS_DIR))
    import pipeline


def main():
    pipeline.main()


if __name__ == "__main__":
    main()
