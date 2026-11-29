"""Common diagnostics for covariance estimators, without matrix repair."""

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray


@dataclass(frozen=True)
class CovarianceEstimate:
    covariance: NDArray[np.float64]
    location: NDArray[np.float64]
    n_observations: int
    estimator: str
    spectrum: NDArray[np.float64]
    rank: int
    condition_number: float
    normalization: str = "1/n"
    shrinkage: float | None = None
    target_variance: float | None = None
    target: str | None = None
    repair_log: tuple[str, ...] = ()


def describe_covariance(covariance, location, n_observations, estimator, **parameters):
    if not np.isfinite(covariance).all() or not np.isfinite(location).all():
        raise FloatingPointError("covariance or training mean is not finite")
    spectrum = np.linalg.eigvalsh(covariance)
    abs_spectrum = np.abs(spectrum)
    rank_tol = abs_spectrum.max() * len(spectrum) * np.finfo(spectrum.dtype).eps
    rank = int(np.count_nonzero(abs_spectrum > rank_tol))
    condition = (
        float(spectrum[-1] / spectrum[0])
        if rank == len(spectrum) and spectrum[0] > 0 else float("inf")
    )
    return CovarianceEstimate(covariance, location, n_observations, estimator,
                              spectrum, rank, condition, **parameters)
