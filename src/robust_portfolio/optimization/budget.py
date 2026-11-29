"""Budget-only GMV (constraint set U): w = H^-1 1 / 1'H^-1 1 by a linear solve."""

import numpy as np
from numpy.typing import ArrayLike, NDArray


def budget_gmv(covariance: ArrayLike, *, rcond: float = 1e-12) -> NDArray[np.float64]:
    """Closed-form budget-only GMV. Rejects singular or indefinite input;
    never regularizes it (a singular sample estimate is 'not defined' under U)."""
    h = np.asarray(covariance, dtype=np.float64)
    if h.ndim != 2 or h.shape[0] != h.shape[1] or not np.isfinite(h).all():
        raise ValueError("covariance must be a finite square matrix")
    if not np.allclose(h, h.T, rtol=0, atol=1e-12 * max(1.0, np.abs(h).max())):
        raise ValueError("covariance must be symmetric")
    eig = np.linalg.eigvalsh(h)
    if eig[0] <= rcond * eig[-1]:
        raise np.linalg.LinAlgError("covariance is singular or indefinite: U solution not defined")
    x = np.linalg.solve(h, np.ones(h.shape[0]))
    return x / x.sum()
