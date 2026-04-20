from pathlib import Path

try:
    if __package__:
        from . import pipeline
    else:
        raise ImportError
except Exception:
    import sys

    _THIS_DIR = Path(__file__).resolve().parent
    _PARENT = _THIS_DIR.parent
    for path in (_THIS_DIR, _PARENT):
        if str(path) not in sys.path:
            sys.path.insert(0, str(path))
    import pipeline


def main():
    pipeline.main(fraction=100)


if __name__ == "__main__":
    main()
