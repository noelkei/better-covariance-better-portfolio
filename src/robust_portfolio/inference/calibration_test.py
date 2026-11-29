"""R5 calibration statistic and QLIKE comparisons (docs/experimental_protocol.md, Study B1 inference).

ell = log(sum_d r_d^2) - log(sum_d v_hat,d): zero when the forecast matches the
realised second moment on average, positive when risk was underpredicted.
Delta method on the means of (r_d^2, v_hat,d) with gradient
(1/mean r^2, -1/mean v_hat), the prewhitened Parzen HAC of :mod:`.hac` with
factor T/(T-2) (two estimated means; section 0 states T/(T-4) for its four
moments), and the studentized circular block bootstrap of the daily pairs
centred at the sample ell (H0: ell = 0).

QLIKE: L_d = log v_hat,d + r_d^2 / v_hat,d (Patton, 2011). Paired QLIKE
differences on a common target use the same bootstrap on the daily loss
differences (mean functional, factor T/(T-1)).
"""

import numpy as np
from numpy.typing import ArrayLike

from .bootstrap import (LOG_SECOND_MOMENT_RATIO, MEAN, BootstrapTestResult, as_data_matrix,
                        studentized_block_bootstrap_test)
from .ewc import EwcTestResult, ewc_test


def _pairs(r: ArrayLike, vhat: ArrayLike) -> tuple[np.ndarray, np.ndarray]:
    r = np.asarray(r, dtype=float)
    vhat = np.asarray(vhat, dtype=float)
    if r.ndim != 1 or r.shape != vhat.shape or not (np.all(np.isfinite(r)) and np.all(np.isfinite(vhat))):
        raise ValueError("r and vhat must be finite 1-D arrays of equal length")
    if np.any(vhat <= 0.0):
        raise ValueError("variance forecasts must be positive")
    return r, vhat


def calibration_ratio(r: ArrayLike, vhat: ArrayLike) -> float:
    r, vhat = _pairs(r, vhat)
    return float(np.log(np.sum(r**2)) - np.log(np.sum(vhat)))


def calibration_ratio_test(r: ArrayLike, vhat: ArrayLike, *, block_size: int, n_boot: int = 4999, seed: int,
                           level: float = 0.95, hac_options: dict | None = None,
                           studentization: str = "hac") -> BootstrapTestResult:
    """Test H0: ell = 0 on daily pairs (r_d, v_hat,d)."""
    r, vhat = _pairs(r, vhat)
    x = as_data_matrix(np.column_stack([r**2, vhat]), 2)
    return studentized_block_bootstrap_test(x, LOG_SECOND_MOMENT_RATIO, block_size=block_size, n_boot=n_boot,
                                            seed=seed, null_value=0.0, level=level, hac_options=hac_options,
                                            studentization=studentization)


def qlike_losses(r: ArrayLike, vhat: ArrayLike) -> np.ndarray:
    r, vhat = _pairs(r, vhat)
    return np.log(vhat) + r**2 / vhat


def qlike(r: ArrayLike, vhat: ArrayLike) -> float:
    """Mean QLIKE loss mean_d (log v_hat,d + r_d^2 / v_hat,d)."""
    return float(qlike_losses(r, vhat).mean())


def qlike_difference_test(r: ArrayLike, v1: ArrayLike, v2: ArrayLike, *, block_size: int, n_boot: int = 4999,
                          seed: int, level: float = 0.95, hac_options: dict | None = None,
                           studentization: str = "hac") -> BootstrapTestResult:
    """Test H0: E[L1 - L2] = 0 for two forecasts of the same target (positive: forecast 1 worse)."""
    diff = qlike_losses(r, v1) - qlike_losses(r, v2)
    if np.all(diff == diff[0]):
        raise ValueError("constant loss difference: the test is degenerate")
    x = as_data_matrix(diff, 1)
    return studentized_block_bootstrap_test(x, MEAN, block_size=block_size, n_boot=n_boot, seed=seed,
                                            null_value=0.0, level=level, hac_options=hac_options,
                                            studentization=studentization)


def ewc_calibration_ratio_test(r: ArrayLike, vhat: ArrayLike, *, q: int, level: float = 0.95) -> EwcTestResult:
    """EWC fixed-b t-test of ell = 0, u_t = (r_t^2 - m1)/m1 - (v_hat,t - m2)/m2."""
    r, vhat = _pairs(r, vhat)
    x = as_data_matrix(np.column_stack([r**2, vhat]), 2)
    return ewc_test(x, LOG_SECOND_MOMENT_RATIO, q=q, null_value=0.0, level=level)


def ewc_qlike_difference_test(r: ArrayLike, v1: ArrayLike, v2: ArrayLike, *, q: int,
                              level: float = 0.95) -> EwcTestResult:
    """EWC fixed-b t-test of E[L1 - L2] = 0 (u_t = L1_t - L2_t - mean)."""
    diff = qlike_losses(r, v1) - qlike_losses(r, v2)
    if np.all(diff == diff[0]):
        raise ValueError("constant loss difference: the test is degenerate")
    return ewc_test(as_data_matrix(diff, 1), MEAN, q=q, null_value=0.0, level=level)
