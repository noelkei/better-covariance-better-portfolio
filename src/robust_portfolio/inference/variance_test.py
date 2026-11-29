"""Ledoit and Wolf (2011) test of equal variances (docs/experimental_protocol.md, Study B1 inference).

Delta = log s1^2 - log s2^2 for two return series observed on the same dates.
The log ratio does not depend on the variance divisor (T or T-1); the
reported variances use T-1, the delta method uses the 1/T moment
parametrisation nu = (mu1, mu2, gamma1, gamma2), gamma = E r^2, with gradient
(-2 mu1/s1^2, 2 mu2/s2^2, 1/s1^2, -1/s2^2). The HAC long-run covariance carries
the factor T/(T-4). The primary p-value is the studentized circular block
bootstrap of :mod:`.bootstrap`; the HAC normal p-value is reported alongside
and is known to be liberal in finite samples.
"""

from dataclasses import replace

import numpy as np
from numpy.typing import ArrayLike

from .bootstrap import LOG_VARIANCE_RATIO, BootstrapTestResult, as_data_matrix, studentized_block_bootstrap_test
from .ewc import EwcTestResult, ewc_from_influence, ewc_test


def variance_moments(r1: ArrayLike, r2: ArrayLike) -> dict:
    """Moments, 1/T variances and the delta-method gradient (for checks and reporting)."""
    x = as_data_matrix(np.column_stack([r1, r2]), 2)
    m = LOG_VARIANCE_RATIO.transform(x).mean(axis=0)
    return {"nu": m, "var1_T": m[2] - m[0] ** 2, "var2_T": m[3] - m[1] ** 2,
            "delta": float(LOG_VARIANCE_RATIO.value(m)), "gradient": LOG_VARIANCE_RATIO.gradient(m)}


def variance_test(r1: ArrayLike, r2: ArrayLike, *, block_size: int, n_boot: int = 4999, seed: int,
                  level: float = 0.95, hac_options: dict | None = None,
                  studentization: str = "hac") -> BootstrapTestResult:
    """Test H0: Var(r1) = Var(r2) on Delta = log s1^2 - log s2^2 (positive: r1 riskier)."""
    x = as_data_matrix(np.column_stack([r1, r2]), 2)
    result = studentized_block_bootstrap_test(x, LOG_VARIANCE_RATIO, block_size=block_size, n_boot=n_boot,
                                              seed=seed, null_value=0.0, level=level, hac_options=hac_options,
                                            studentization=studentization)
    var1, var2 = np.var(x, axis=0, ddof=1)
    return replace(result, extra={**result.extra, "var1": float(var1), "var2": float(var2)})


def ewc_variance_test(r1: ArrayLike, r2: ArrayLike, *, q: int, level: float = 0.95) -> EwcTestResult:
    """EWC fixed-b t-test of Delta = 0 (see :mod:`.ewc`), u_t = g' (V_t - V_bar), V = (r1, r2, r1^2, r2^2)."""
    x = as_data_matrix(np.column_stack([r1, r2]), 2)
    return ewc_test(x, LOG_VARIANCE_RATIO, q=q, null_value=0.0, level=level)


def abs_deviation_influence(r1: ArrayLike, r2: ArrayLike) -> tuple[float, np.ndarray]:
    """Delta_abs = log mean|r1 - mean r1| - log mean|r2 - mean r2| and its influence series.

    Secondary robust scale contrast (needs only a finite second moment for a
    sqrt(T) limit). For D = E|r - mu|, the influence of D_hat is
    psi_t = |r_t - mu| - D + c (r_t - mu) with c = P(r < mu) - P(r > mu), the
    derivative of E|r - mu| in mu (it accounts for estimating the mean; it
    assumes no atom at mu). c is estimated by the sample fractions below and
    above the sample mean. u_t = psi1_t / D1 - psi2_t / D2.
    """
    x = as_data_matrix(np.column_stack([r1, r2]), 2)
    dev = x - x.mean(axis=0)
    d = np.abs(dev).mean(axis=0)
    if not np.all(d > 0.0):
        raise FloatingPointError("zero mean absolute deviation")
    c = np.mean(dev < 0, axis=0) - np.mean(dev > 0, axis=0)
    psi = np.abs(dev) - d + c * dev
    return float(np.log(d[0]) - np.log(d[1])), psi[:, 0] / d[0] - psi[:, 1] / d[1]


def ewc_abs_scale_test(r1: ArrayLike, r2: ArrayLike, *, q: int, null_value: float = 0.0,
                       level: float = 0.95) -> EwcTestResult:
    """EWC fixed-b t-test of Delta_abs = null_value (see :func:`abs_deviation_influence`)."""
    estimate, u = abs_deviation_influence(r1, r2)
    return ewc_from_influence("delta_abs", estimate, u, q=q, null_value=null_value, level=level)
