"""Training-window sample covariance with the project's 1/n convention."""

import numpy as np
from numpy.typing import ArrayLike, NDArray

from .estimate import CovarianceEstimate, describe_covariance


def _training_returns(returns: ArrayLike) -> NDArray[np.float64]:
    values = np.asarray(returns, dtype=np.float64)
    if values.ndim != 2 or values.shape[0] < 2 or values.shape[1] < 2:
        raise ValueError("returns must have at least two rows and two assets")
    if not np.isfinite(values).all():
        raise ValueError("returns must be finite")
    return values


def _sample_and_location(values):
    location = values.mean(axis=0)
    centered = values - location
    return (centered.T @ centered) / values.shape[0], location


def sample_covariance(returns: ArrayLike) -> NDArray[np.float64]:
    """Estimate covariance from one ordered training window, without repair."""
    return _sample_and_location(_training_returns(returns))[0]


def fit_sample_covariance(returns: ArrayLike) -> CovarianceEstimate:
    """Return the sample covariance and training-window diagnostics."""
    values = _training_returns(returns)
    covariance, location = _sample_and_location(values)
    return describe_covariance(covariance, location, values.shape[0], "sample")
