"""Distribution / coverage / diversity metrics in (standardized) shape-descriptor space.

All pure numpy, robust at small N (~140 test cases). Used for Theme 6: do the generated
final designs match the DATA distribution, and is the model diverse or mode-averaged?
FID is deliberately NOT used (Inception features meaningless for airfoils; covariance
unstable at N<<feature-dim). See Naeem et al. 2020 (Density&Coverage), Gretton 2012 (MMD),
"Sample-based statistical distances for generative models in science" 2024 (SW/MMD).
"""
from __future__ import annotations
import numpy as np


# ----------------------------------------------------------------------------- helpers
def standardize(real: np.ndarray, *others: np.ndarray, eps: float = 1e-8):
    """Standardize every set by the REAL set's per-column mean/std (so all live on the
    same scale as the data). Returns the standardized arrays in the given order."""
    real = np.asarray(real, dtype=np.float64)
    mu = np.nanmean(real, axis=0)
    sd = np.nanstd(real, axis=0)
    sd = np.where(sd < eps, 1.0, sd)
    out = [(real - mu) / sd]
    for o in others:
        out.append((np.asarray(o, dtype=np.float64) - mu) / sd)
    return out if len(out) > 1 else out[0]


def _clean(a: np.ndarray) -> np.ndarray:
    a = np.asarray(a, dtype=np.float64)
    if a.ndim == 1:
        a = a[:, None]
    return a[np.all(np.isfinite(a), axis=1)]


# ----------------------------------------------------------------------------- distances
def sliced_wasserstein1(x: np.ndarray, y: np.ndarray, n_proj: int = 200, seed: int = 0) -> float:
    """Average 1-D Wasserstein-1 over random unit projections. Robust at small N, cheap,
    no neural feature extractor. x,y are (n,d) and (m,d) in the SAME (standardized) space."""
    x, y = _clean(x), _clean(y)
    if x.size == 0 or y.size == 0:
        return float("nan")
    d = x.shape[1]
    rng = np.random.default_rng(seed)
    dirs = rng.standard_normal((n_proj, d))
    dirs /= (np.linalg.norm(dirs, axis=1, keepdims=True) + 1e-12)
    total = 0.0
    for w in dirs:
        px = np.sort(x @ w)
        py = np.sort(y @ w)
        # 1-D W1 via inverse-CDF on a common quantile grid
        q = np.linspace(0.0, 1.0, max(len(px), len(py)))
        total += float(np.mean(np.abs(np.quantile(px, q) - np.quantile(py, q))))
    return total / n_proj


def wasserstein1_1d(x: np.ndarray, y: np.ndarray) -> float:
    """Per-descriptor 1-D Wasserstein-1 (interpretable: 'A's thickness dist is too narrow')."""
    x = np.asarray(x, float); y = np.asarray(y, float)
    x = x[np.isfinite(x)]; y = y[np.isfinite(y)]
    if x.size == 0 or y.size == 0:
        return float("nan")
    q = np.linspace(0.0, 1.0, max(len(x), len(y)))
    return float(np.mean(np.abs(np.quantile(x, q) - np.quantile(y, q))))


def energy_distance(x: np.ndarray, y: np.ndarray) -> float:
    """Parameter-free energy distance: 2 E‖X-Y‖ - E‖X-X'‖ - E‖Y-Y'‖ (>=0, 0 iff equal)."""
    x, y = _clean(x), _clean(y)
    if x.size == 0 or y.size == 0:
        return float("nan")

    def _mean_pdist(a, b):
        # mean pairwise Euclidean distance between rows of a and b
        d2 = np.sum((a[:, None, :] - b[None, :, :]) ** 2, axis=2)
        return float(np.mean(np.sqrt(np.maximum(d2, 0.0))))

    return float(2 * _mean_pdist(x, y) - _mean_pdist(x, x) - _mean_pdist(y, y))


def _rbf_gram(a, b, gamma):
    d2 = np.sum((a[:, None, :] - b[None, :, :]) ** 2, axis=2)
    return np.exp(-gamma * d2)


def mmd2(x: np.ndarray, y: np.ndarray, gamma: float | None = None, n_perm: int = 200,
         seed: int = 0) -> dict:
    """Unbiased MMD^2 with an RBF kernel (median-heuristic bandwidth) + permutation p-value.
    Returns {mmd2, gamma, p_value}. =0 iff distributions match."""
    x, y = _clean(x), _clean(y)
    if x.shape[0] < 2 or y.shape[0] < 2:
        return {"mmd2": float("nan"), "gamma": float("nan"), "p_value": float("nan")}
    if gamma is None:
        z = np.vstack([x, y])
        d2 = np.sum((z[:, None, :] - z[None, :, :]) ** 2, axis=2)
        med = np.median(d2[d2 > 0]) if np.any(d2 > 0) else 1.0
        gamma = 1.0 / (med + 1e-12)

    def _stat(a, b):
        n, m = len(a), len(b)
        kaa = _rbf_gram(a, a, gamma); kbb = _rbf_gram(b, b, gamma); kab = _rbf_gram(a, b, gamma)
        np.fill_diagonal(kaa, 0.0); np.fill_diagonal(kbb, 0.0)
        return (kaa.sum() / (n * (n - 1)) + kbb.sum() / (m * (m - 1)) - 2 * kab.mean())

    obs = float(_stat(x, y))
    rng = np.random.default_rng(seed)
    z = np.vstack([x, y]); n = len(x)
    count = 0
    for _ in range(n_perm):
        perm = rng.permutation(len(z))
        if _stat(z[perm[:n]], z[perm[n:]]) >= obs:
            count += 1
    return {"mmd2": obs, "gamma": float(gamma), "p_value": float((count + 1) / (n_perm + 1))}


# ----------------------------------------------------------------------------- fidelity/diversity
def _knn_radii(a: np.ndarray, k: int) -> np.ndarray:
    """For each row of a, distance to its k-th nearest neighbour within a."""
    d2 = np.sum((a[:, None, :] - a[None, :, :]) ** 2, axis=2)
    d = np.sqrt(np.maximum(d2, 0.0))
    d.sort(axis=1)
    kk = min(k, d.shape[1] - 1)
    return d[:, kk]


def density_coverage(real: np.ndarray, fake: np.ndarray, k: int = 5) -> dict:
    """Density & Coverage (Naeem et al. 2020). Balls are built around the REAL samples.
    Density (fidelity, can exceed 1): how deep fakes sit inside real manifold.
    Coverage (diversity, in [0,1]): fraction of real samples with a fake in their ball.
    Coverage is the robust, interpretable MODE-COVERAGE number (catches collapse)."""
    real, fake = _clean(real), _clean(fake)
    if len(real) < k + 1 or len(fake) == 0:
        return {"density": float("nan"), "coverage": float("nan"), "k": int(k)}
    radii = _knn_radii(real, k)                       # (N_real,)
    d2 = np.sum((real[:, None, :] - fake[None, :, :]) ** 2, axis=2)
    dist = np.sqrt(np.maximum(d2, 0.0))               # (N_real, N_fake)
    inside = dist <= radii[:, None]                   # fake j inside ball of real i
    density = float((1.0 / k) * np.mean(inside.sum(axis=0)))
    coverage = float(np.mean(inside.any(axis=1)))
    return {"density": density, "coverage": coverage, "k": int(k)}


def precision_recall(real: np.ndarray, fake: np.ndarray, k: int = 5) -> dict:
    """Improved precision/recall (Kynkäänniemi 2019). Precision=fidelity, recall=diversity."""
    real, fake = _clean(real), _clean(fake)
    if len(real) < k + 1 or len(fake) < k + 1:
        return {"precision": float("nan"), "recall": float("nan"), "k": int(k)}
    rr = _knn_radii(real, k); rf = _knn_radii(fake, k)
    d2 = np.sum((real[:, None, :] - fake[None, :, :]) ** 2, axis=2)
    dist = np.sqrt(np.maximum(d2, 0.0))               # (N_real, N_fake)
    precision = float(np.mean((dist <= rr[:, None]).any(axis=0)))   # fake within some real ball
    recall = float(np.mean((dist <= rf[None, :]).any(axis=1)))      # real within some fake ball
    return {"precision": precision, "recall": recall, "k": int(k)}


def per_condition_diversity(samples_per_case: list[np.ndarray]) -> dict:
    """Mean pairwise distance among the K decoded-descriptor samples of the SAME case,
    averaged over cases. The cleanest direct detector of regression-to-the-mean: a hedging
    model produces near-identical samples (diversity -> 0). samples_per_case[i] is (K,d)."""
    spreads = []
    for s in samples_per_case:
        s = _clean(s)
        if len(s) < 2:
            continue
        d2 = np.sum((s[:, None, :] - s[None, :, :]) ** 2, axis=2)
        d = np.sqrt(np.maximum(d2, 0.0))
        iu = np.triu_indices(len(s), k=1)
        spreads.append(float(np.mean(d[iu])))
    if not spreads:
        return {"mean_pairwise_spread": float("nan"), "n_cases": 0}
    return {"mean_pairwise_spread": float(np.mean(spreads)),
            "median_pairwise_spread": float(np.median(spreads)), "n_cases": len(spreads)}
