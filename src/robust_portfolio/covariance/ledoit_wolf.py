"""Scaled-identity Ledoit–Wolf covariance for one ordered training window."""

import numpy as np
from numpy.typing import ArrayLike
from sklearn.covariance import LedoitWolf

from .estimate import CovarianceEstimate, describe_covariance
from .sample import _training_returns


def ledoit_wolf_covariance(returns: ArrayLike) -> CovarianceEstimate:
    """Use sklearn's centered estimate as-is, with no post-scaling or repair."""
    values = _training_returns(returns)
    fit = LedoitWolf(assume_centered=False, store_precision=False).fit(values)
    covariance = fit.covariance_
    shrinkage = float(fit.shrinkage_)
    # The estimator preserves the trace of S, so the target scale is its mean diagonal.
    target_variance = float(np.diag(covariance).mean())
    if not 0.0 <= shrinkage <= 1.0:
        raise FloatingPointError("invalid Ledoit–Wolf estimate")
    return describe_covariance(
        covariance, fit.location_, values.shape[0], "ledoit_wolf",
        shrinkage=shrinkage, target_variance=target_variance, target="trace(S)/p * I",
    )
