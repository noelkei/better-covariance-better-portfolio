"""Fixed-unit-noise correlation spectral averaging (project baseline)."""

from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray

from .estimate import CovarianceEstimate, describe_covariance
from .sample import _sample_and_location, _training_returns


@dataclass(frozen=True)
class SpectralEstimate(CovarianceEstimate):
    q: float = 0.0
    q_effective: float = 0.0
    upper_edge: float = 0.0
    bulk_count: int = 0
    raw_correlation_spectrum: NDArray[np.float64] | None = None
    averaged_spectrum: NDArray[np.float64] | None = None
    clean_correlation_spectrum: NDArray[np.float64] | None = None


def _symmetrize(matrix):
    asymmetry = float(np.max(np.abs(matrix - matrix.T)))
    scale = float(np.max(np.abs(matrix)))
    if asymmetry > 1e-10 * scale:
        raise FloatingPointError("materially asymmetric spectral reconstruction")
    return (matrix * 0.5 + matrix.T * 0.5 if asymmetry else matrix), asymmetry


def spectral_covariance(returns: ArrayLike) -> SpectralEstimate:
    """Fit the specified rule on a single training window in input order."""
    values = _training_returns(returns)
    n, p = values.shape
    if np.any(np.all(values == values[0], axis=0)):
        raise ValueError("spectral covariance requires nonconstant asset columns")
    sample, location = _sample_and_location(values)
    variance = np.diag(sample)
    if not np.isfinite(sample).all() or np.any(variance <= 0):
        raise ValueError("spectral covariance requires positive finite sample variances")
    sd = np.sqrt(variance)
    correlation, input_asymmetry = _symmetrize(sample / sd[:, None] / sd[None, :])
    eigenvalues, vectors = np.linalg.eigh(correlation)
    if eigenvalues[0] < -1e-10 * max(1.0, eigenvalues[-1]):
        raise FloatingPointError("materially negative sample correlation eigenvalue")
    q, q_effective = p / n, p / (n - 1)
    edge = (1 + np.sqrt(q_effective)) ** 2
    bulk = eigenvalues <= edge
    averaged = eigenvalues.copy()
    if bulk.any():
        averaged[bulk] = eigenvalues[bulk].mean()
    # PSD is checked to the numerical matrix tolerance, never clipped.
    if averaged.min() < -1e-10 * max(1.0, eigenvalues[-1]):
        raise FloatingPointError("materially negative averaged eigenvalue")
    intermediate = (vectors * averaged) @ vectors.T if bulk.any() else correlation
    diagonal = np.diag(intermediate)
    if not np.isfinite(intermediate).all() or np.any(diagonal <= 0):
        raise FloatingPointError("spectral correlation requires a positive reconstructed diagonal")
    d = np.sqrt(diagonal)
    clean, output_asymmetry = _symmetrize(intermediate / d[:, None] / d[None, :])
    covariance, covariance_asymmetry = _symmetrize(clean * sd[:, None] * sd[None, :])
    log = tuple(f"{name}: symmetrized roundoff (max absolute skew {amount:.17g})"
                for name, amount in (("sample correlation", input_asymmetry),
                                     ("clean correlation", output_asymmetry),
                                     ("final covariance", covariance_asymmetry))
                if amount)
    base = describe_covariance(covariance, location, n, "spectral", repair_log=log)
    if base.spectrum[0] < -1e-10 * base.spectrum[-1]:
        raise FloatingPointError("materially negative final covariance eigenvalue")
    return SpectralEstimate(
        **vars(base), q=q, q_effective=q_effective, upper_edge=float(edge),
        bulk_count=int(bulk.sum()), raw_correlation_spectrum=eigenvalues,
        averaged_spectrum=averaged, clean_correlation_spectrum=np.linalg.eigvalsh(clean),
    )
