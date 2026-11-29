"""Prewhitened Parzen HAC long-run covariance (docs/experimental_protocol.md, Study B1 inference).

Long-run covariance Psi = sum_{j=-inf}^{inf} Gamma_j of a stationary T x k
moment series V_t, estimated as in the HAC routine of the Ledoit and Wolf
(2008) Sharpe-ratio code, which their (2011) variance note reuses:

1. Andrews and Monahan (1992) VAR(1) prewhitening: OLS without intercept of
   V_t on V_{t-1} (V is centred), singular values of the coefficient matrix
   capped at 0.97, residuals recomputed with the capped matrix.
2. Parzen kernel estimate on the residuals with the Andrews (1991) AR(1)
   plug-in bandwidth S_T = 2.6614 (alpha(2) n)^(1/5), alpha(2) from univariate
   AR(1) fits per column with equal weights; lags j = 1, 2, ... while j < S_T;
   Gamma_j = sum_t e_t e_{t-j}' / n with n the number of residual rows.
3. Recolouring Psi = (I - A)^-1 Psi_e (I - A)^-T.
4. Small-sample factor T / (T - dof) with T the rows of V (dof = 4 for the
   four moments of the variance test). dof = 0 means no factor.

Centring: by default the function subtracts column means (``demean=True``);
callers that pass already-centred moments get an exact no-op. Prewhitening
residuals are not re-centred (as in the reference code).
"""

from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike

PARZEN_CONSTANT = 2.6614
SINGULAR_VALUE_CAP = 0.97


@dataclass(frozen=True)
class LongRunCovariance:
    psi: np.ndarray                  # k x k long-run covariance (factor applied)
    bandwidth: float                 # S_T used by the kernel
    alpha2: float | None             # Andrews alpha(2); None when bandwidth was given
    var_matrix: np.ndarray | None    # capped VAR(1) matrix A; None without prewhitening
    singular_values: np.ndarray | None  # uncapped singular values of the OLS VAR matrix
    factor: float                    # T / (T - dof)
    n_obs: int                       # T, rows of V


def parzen_kernel(x: ArrayLike) -> np.ndarray:
    """Parzen kernel: 1-6x^2+6|x|^3 on |x|<=1/2, 2(1-|x|)^3 on 1/2<|x|<=1, else 0."""
    a = np.abs(np.asarray(x, dtype=float))
    return np.where(a <= 0.5, 1.0 - 6.0 * a**2 + 6.0 * a**3, np.where(a <= 1.0, 2.0 * (1.0 - a) ** 3, 0.0))


def _as_matrix(values: ArrayLike) -> np.ndarray:
    v = np.asarray(values, dtype=float)
    if v.ndim == 1:
        v = v[:, None]
    if v.ndim != 2 or v.shape[0] < 3 or not np.all(np.isfinite(v)):
        raise ValueError("expected a finite T x k array with T >= 3")
    return v


def ar1_fit(x: ArrayLike) -> tuple[float, float]:
    """OLS of x_t on (1, x_{t-1}); returns (rho, residual variance with divisor = number of pairs)."""
    x = np.asarray(x, dtype=float)
    y, z = x[1:] - x[1:].mean(), x[:-1] - x[:-1].mean()
    szz = float(z @ z)
    if szz <= 0.0:
        raise ValueError("AR(1) fit of a constant column")
    rho = float(z @ y) / szz
    resid = y - rho * z
    return rho, float(resid @ resid) / resid.size


def andrews_alpha2(values: ArrayLike) -> float:
    """Andrews (1991, eq. 6.4) alpha(2) for an AR(1) approximating model, equal weights.

    alpha(2) = sum_a 4 rho_a^2 sigma_a^4 / (1-rho_a)^8 / sum_a sigma_a^4 / (1-rho_a)^4.
    The residual-variance divisor is common to all columns and cancels.
    """
    v = _as_matrix(values)
    num = den = 0.0
    for column in v.T:
        rho, s2 = ar1_fit(column)
        num += 4.0 * rho**2 * s2**2 / (1.0 - rho) ** 8
        den += s2**2 / (1.0 - rho) ** 4
    if not den > 0.0 or not np.isfinite(num):
        raise FloatingPointError("invalid Andrews alpha(2)")
    return num / den


def parzen_bandwidth(values: ArrayLike) -> tuple[float, float]:
    """Andrews (1991) plug-in bandwidth for the Parzen kernel: (S_T, alpha(2))."""
    v = _as_matrix(values)
    alpha2 = andrews_alpha2(v)
    return PARZEN_CONSTANT * (alpha2 * v.shape[0]) ** 0.2, alpha2


def kernel_long_run_covariance(values: ArrayLike, bandwidth: float) -> np.ndarray:
    """Gamma_0 + sum_{1<=j<S} k(j/S) (Gamma_j + Gamma_j'), Gamma_j = sum_t v_t v_{t-j}' / n.

    No centring and no small-sample factor; ``values`` are used as given.
    """
    v = _as_matrix(values)
    n = v.shape[0]
    psi = v.T @ v / n
    j = 1
    while j < bandwidth and j < n:
        gamma = v[j:].T @ v[:-j] / n
        psi += parzen_kernel(j / bandwidth) * (gamma + gamma.T)
        j += 1
    return psi


def long_run_covariance(values: ArrayLike, *, prewhiten: bool = True, bandwidth: float | None = None,
                        dof: int = 0, singular_value_cap: float = SINGULAR_VALUE_CAP,
                        demean: bool = True) -> LongRunCovariance:
    """Prewhitened Parzen HAC estimate of the long-run covariance of the rows of ``values``.

    ``bandwidth`` overrides the Andrews plug-in (used by tests); ``dof`` sets the
    small-sample factor T/(T-dof).
    """
    v = _as_matrix(values)
    t_obs, k = v.shape
    if not 0 <= dof < t_obs:
        raise ValueError("dof must satisfy 0 <= dof < T")
    if demean:
        v = v - v.mean(axis=0)
    a_mat = sv = None
    work = v
    if prewhiten:
        lagged, current = v[:-1], v[1:]
        a_ls = np.linalg.lstsq(lagged, current, rcond=None)[0].T  # current ~ lagged @ A'
        u, sv, wt = np.linalg.svd(a_ls)
        a_mat = u @ np.diag(np.minimum(sv, singular_value_cap)) @ wt
        work = current - lagged @ a_mat.T
    alpha2 = None
    if bandwidth is None:
        bandwidth, alpha2 = parzen_bandwidth(work)
    psi = kernel_long_run_covariance(work, float(bandwidth))
    if prewhiten:
        d = np.linalg.inv(np.eye(k) - a_mat)
        psi = d @ psi @ d.T
    factor = t_obs / (t_obs - dof)
    psi = factor * (psi + psi.T) / 2.0
    return LongRunCovariance(psi, float(bandwidth), alpha2, a_mat, sv, factor, t_obs)
