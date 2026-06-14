"""Shared geometry + descriptor helpers for Model_Diagnose.

Reuses the gradient package's battle-tested airfoil functions (renorm_airfoil,
split_upper_lower) so the upper/lower split + normalization MATCH the rest of the codebase,
and builds the consistent shape-descriptor vector used for Themes 5 & 6 on top of them.
Everything is applied UNIFORMLY to true / model_a / gradient airfoils -> fair comparison.

Airfoil convention: xy is a (2, P) array (row 0 = x, row 1 = y), P ~ 192 points.
"""
from __future__ import annotations
import sys
import pathlib
import numpy as np

# make the gradient package importable (its metrics expose the shared airfoil helpers)
_GRAD = pathlib.Path(__file__).resolve().parent.parent / "gradient_diffusion_model"
if str(_GRAD) not in sys.path:
    sys.path.insert(0, str(_GRAD))
from gradient_diffusion_model.metrics import renorm_airfoil, split_upper_lower  # noqa: E402


# canonical descriptor order (used to build vectors for distributional metrics)
DESCRIPTOR_KEYS = (
    "max_thickness", "x_max_thickness", "max_camber_abs", "x_max_camber_abs",
    "area", "le_radius", "te_angle", "waviness",
)


# ----------------------------------------------------------------------------- geometry errors
def _as2(xy):
    xy = np.asarray(xy, dtype=np.float64)
    if xy.ndim == 2 and xy.shape[0] != 2 and xy.shape[1] == 2:
        xy = xy.T
    return xy


def coord_mse(gen, true):
    g, t = renorm_airfoil(gen), renorm_airfoil(true)
    if g is None or t is None or g.shape != t.shape:
        return float("nan")
    return float(np.mean((g - t) ** 2))


def coord_rmse(gen, true):
    m = coord_mse(gen, true)
    return float(np.sqrt(m)) if np.isfinite(m) else float("nan")


def chamfer(gen, true):
    """Symmetric Chamfer distance (order-invariant). Robust to point-ordering mismatches
    that inflate naive coordinate MSE. Operates on renormalized (2,P) contours."""
    g, t = renorm_airfoil(gen), renorm_airfoil(true)
    if g is None or t is None:
        return float("nan")
    a, b = g.T, t.T                                   # (P,2)
    d2 = np.sum((a[:, None, :] - b[None, :, :]) ** 2, axis=2)
    return float(np.mean(d2.min(axis=1)) + np.mean(d2.min(axis=0)))


def hausdorff(gen, true):
    """Worst-case local deviation (catches a single bad spike MSE averages away)."""
    g, t = renorm_airfoil(gen), renorm_airfoil(true)
    if g is None or t is None:
        return float("nan")
    a, b = g.T, t.T
    d = np.sqrt(np.sum((a[:, None, :] - b[None, :, :]) ** 2, axis=2))
    return float(max(d.min(axis=1).max(), d.min(axis=0).max()))


# ----------------------------------------------------------------------------- descriptors
def _polygon_area(xy):
    x, y = xy[0], xy[1]
    return float(0.5 * abs(np.sum(x[:-1] * y[1:] + x[-1] * y[0]
                                  - x[1:] * y[:-1] - x[0] * y[-1])))


def _le_radius(xy):
    """Algebraic (Kåsa) circle fit to the ~9 points nearest the leading edge (min x)."""
    x, y = xy[0], xy[1]
    le = int(np.argmin(x))
    idx = np.arange(le - 4, le + 5) % xy.shape[1]
    px, py = x[idx], y[idx]
    A = np.c_[2 * px, 2 * py, np.ones_like(px)]
    bb = px ** 2 + py ** 2
    try:
        sol, *_ = np.linalg.lstsq(A, bb, rcond=None)
        r = np.sqrt(max(sol[2] + sol[0] ** 2 + sol[1] ** 2, 0.0))
        return float(r)
    except Exception:
        return float("nan")


def _te_angle(xy):
    """Trailing-edge wedge angle (deg) between upper and lower surface slopes near x=1."""
    s = split_upper_lower(xy)
    if s is None:
        return float("nan")
    x, yu, yl = s
    m = x >= 0.85
    if m.sum() < 3:
        return float("nan")
    su = np.polyfit(x[m], yu[m], 1)[0]
    sl = np.polyfit(x[m], yl[m], 1)[0]
    return float(np.degrees(np.arctan(su) - np.arctan(sl)))


def _waviness(xy, lo=0.2, hi=0.8):
    """Std of the mid-chord 2nd-difference curvature of upper+lower surfaces (the wavy_ae
    'waviness' definition): detects the wavy diffusion artifact in the mid-section."""
    s = split_upper_lower(xy)
    if s is None:
        return float("nan")
    x, yu, yl = s
    m = (x >= lo) & (x <= hi)
    if m.sum() < 5:
        return float("nan")
    wu = np.std(np.diff(yu[m], 2)) if m.sum() > 3 else np.nan
    wl = np.std(np.diff(yl[m], 2)) if m.sum() > 3 else np.nan
    return float(np.nanmean([wu, wl]))


def descriptors(xy) -> dict:
    """Aerodynamically interpretable shape descriptors, computed uniformly for any airfoil."""
    xy = renorm_airfoil(xy)
    if xy is None:
        return {k: float("nan") for k in DESCRIPTOR_KEYS}
    s = split_upper_lower(xy)
    if s is None:
        d = {k: float("nan") for k in DESCRIPTOR_KEYS}
        d["area"] = _polygon_area(xy)
        return d
    x, yu, yl = s
    th = yu - yl
    cam = 0.5 * (yu + yl)
    return {
        "max_thickness": float(np.max(th)),
        "x_max_thickness": float(x[int(np.argmax(th))]),
        "max_camber_abs": float(np.max(np.abs(cam))),
        "x_max_camber_abs": float(x[int(np.argmax(np.abs(cam)))]),
        "area": _polygon_area(xy),
        "le_radius": _le_radius(xy),
        "te_angle": _te_angle(xy),
        "waviness": _waviness(xy),
    }


def descriptor_matrix(xy_list) -> np.ndarray:
    """(N, len(DESCRIPTOR_KEYS)) matrix of descriptors for a list of airfoils."""
    rows = []
    for xy in xy_list:
        d = descriptors(xy)
        rows.append([d[k] for k in DESCRIPTOR_KEYS])
    return np.asarray(rows, dtype=np.float64)


def descriptor_errors(gen, true) -> dict:
    """Absolute per-descriptor error |gen - true| (aerodynamically interpretable accuracy)."""
    dg, dt = descriptors(gen), descriptors(true)
    return {k: float(abs(dg[k] - dt[k])) for k in DESCRIPTOR_KEYS}


# ----------------------------------------------------------------------------- latent helpers
def flat(z):
    """Flatten a latent (C,P) / (1,C,P) to a 1-D vector."""
    return np.asarray(z, dtype=np.float64).reshape(-1)


def cosine(a, b):
    a, b = flat(a), flat(b)
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    if na < 1e-12 or nb < 1e-12:
        return float("nan")
    return float(np.dot(a, b) / (na * nb))


def magnitude(a):
    return float(np.linalg.norm(flat(a)))


def whiten(delta, std):
    """Per-dimension standardized latent delta (every latent coord weighted equally)."""
    d = flat(delta)
    s = np.asarray(std, dtype=np.float64).reshape(-1)
    s = np.where(s < 1e-8, 1.0, s)
    return d / s
