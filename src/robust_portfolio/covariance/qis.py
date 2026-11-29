"""Quadratic-inverse shrinkage (QIS), Ledoit and Wolf (2022, Bernoulli 28(3)).

Follows the authors' official code (pald22/covShrinkage, commit
f33ae8c410517de0b80f505193fa88de2e439d82): demean, effective n = N - 1,
S = Xc'Xc / n, ascending eigendecomposition, smoothed Stein shrinker over the
non-null eigenvalues, trace rescaling. Differences from the official code are
deliberate: no pandas, and a non-null eigenvalue at or below machine
precision raises instead of being clipped to zero.
"""

import numpy as np
from numpy.typing import ArrayLike

from .estimate import CovarianceEstimate, describe_covariance
from .sample import _training_returns


def qis_shrunk_eigenvalues(eigenvalues, p, n):
    """QIS eigenvalues for ascending sample eigenvalues ``eigenvalues`` (length p)."""
    lam = np.asarray(eigenvalues, dtype=np.float64)
    c = p / n
    h = min(c ** 2, 1 / c ** 2) ** 0.35 / p ** 0.35
    nonnull = lam[max(1, p - n + 1) - 1:]
    scale = float(lam[-1]) if lam[-1] > 0 else 1.0
    if np.any(nonnull <= 1e3 * np.finfo(float).eps * scale * p):
        raise FloatingPointError("non-null sample eigenvalue at machine precision; QIS undefined")
    inv = 1.0 / nonnull
    lj = inv[:, None]                     # row j: 1/lambda_j
    diff = lj - inv[None, :]              # (1/lambda_j) - (1/lambda_i)
    denom = diff ** 2 + h ** 2 * lj ** 2
    theta = np.mean(lj * diff / denom, axis=0)
    htheta = np.mean(lj * (h * lj) / denom, axis=0)
    a2 = theta ** 2 + htheta ** 2
    if p <= n:
        delta = 1.0 / ((1 - c) ** 2 * inv + 2 * c * (1 - c) * inv * theta + c ** 2 * inv * a2)
    else:
        delta0 = 1.0 / ((c - 1) * np.mean(inv))
        delta = np.concatenate([np.full(p - n, delta0), 1.0 / (inv * a2)])
    return delta * (lam.sum() / delta.sum())


def qis_covariance(returns: ArrayLike) -> CovarianceEstimate:
    """QIS estimate from one ordered training window (rows = dates)."""
    values = _training_returns(returns)
    big_n, p = values.shape
    location = values.mean(axis=0)
    centered = values - location
    n = big_n - 1
    sample = centered.T @ centered / n
    sample = (sample + sample.T) / 2
    lam, vectors = np.linalg.eigh(sample)
    delta = qis_shrunk_eigenvalues(lam, p, n)
    covariance = (vectors * delta) @ vectors.T
    covariance = (covariance + covariance.T) / 2
    return describe_covariance(covariance, location, big_n, "qis", normalization="1/(N-1)")
