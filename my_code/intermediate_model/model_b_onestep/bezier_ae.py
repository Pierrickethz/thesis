try:
    if __package__:
        from ..model_a_newAE.bezier_ae import *  # noqa: F401,F403
    else:
        raise ImportError
except Exception:
    import sys
    from pathlib import Path

    _THIS_DIR = Path(__file__).resolve().parent
    _PARENT = _THIS_DIR.parent
    if str(_PARENT) not in sys.path:
        sys.path.insert(0, str(_PARENT))
    from model_a_newAE.bezier_ae import *  # noqa: F401,F403
