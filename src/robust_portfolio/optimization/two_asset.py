"""Analytic two-asset global minimum-variance test fixture."""

import numpy as np
from numpy.typing import ArrayLike, NDArray


def _positive_definite_covariance(covariance: ArrayLike) -> NDArray[np.float64]:
    matrix = np.asarray(covariance, dtype=np.float64)
    if matrix.shape != (2, 2) or not np.isfinite(matrix).all():
        raise ValueError("covariance must be a finite 2x2 matrix")
    if not np.allclose(matrix, matrix.T, rtol=0, atol=1e-12):
        raise ValueError("covariance must be symmetric")
    if np.linalg.eigvalsh(matrix)[0] <= 0:
        raise ValueError("two-asset analytic GMV requires positive definiteness")
    return matrix


def two_asset_gmv(
    covariance: ArrayLike, *, long_only: bool = True
) -> NDArray[np.float64]:
    """Return ordered [A, B] GMV weights, either free or long-only.

    For a positive-definite matrix the objective is strictly convex. In the
    long-only case, its unconstrained scalar optimum is projected to [0, 1].
    """
    matrix = _positive_definite_covariance(covariance)
    a, b, c = matrix[0, 0], matrix[1, 1], matrix[0, 1]
    weight_a = (b - c) / (a + b - 2 * c)
    if long_only:
        weight_a = np.clip(weight_a, 0.0, 1.0)
    return np.array([weight_a, 1.0 - weight_a], dtype=np.float64)


def two_asset_variance(weights: ArrayLike, covariance: ArrayLike) -> float:
    """Evaluate variance without changing weights or repairing covariance."""
    vector = np.asarray(weights, dtype=np.float64)
    matrix = _positive_definite_covariance(covariance)
    if vector.shape != (2,) or not np.isfinite(vector).all():
        raise ValueError("weights must be a finite two-element vector")
    if not np.isclose(vector.sum(), 1.0, rtol=0, atol=1e-12):
        raise ValueError("weights must sum to one")
    return float(vector @ matrix @ vector)
