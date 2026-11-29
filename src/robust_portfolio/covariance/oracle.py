"""Rotation-equivariant oracle (simulation only): sample eigenvectors with
eigenvalues u_i' Sigma u_i. Needs the population Sigma; never a strategy."""

import numpy as np
from numpy.typing import ArrayLike

from .estimate import CovarianceEstimate, describe_covariance
from .sample import _training_returns


def rotation_equivariant_oracle(returns: ArrayLike, population: ArrayLike) -> CovarianceEstimate:
    values = _training_returns(returns)
    sigma = np.asarray(population, dtype=np.float64)
    if sigma.shape != (values.shape[1],) * 2:
        raise ValueError("population covariance does not match the asset dimension")
    location = values.mean(axis=0)
    centered = values - location
    sample = centered.T @ centered / values.shape[0]
    _, vectors = np.linalg.eigh((sample + sample.T) / 2)
    d = np.einsum("ji,jk,ki->i", vectors, sigma, vectors)
    covariance = (vectors * d) @ vectors.T
    covariance = (covariance + covariance.T) / 2
    return describe_covariance(covariance, location, values.shape[0], "oracle_rotation_equivariant")
