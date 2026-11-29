"""Univariate GARCH(1,1) by Gaussian quasi-maximum likelihood, for block-size calibration.

Model for one return series x_t: e_t = x_t - mu (mu = sample mean, not
estimated jointly), h_t = omega + alpha e_{t-1}^2 + beta h_{t-1}, with h_0 the
sample variance of e. Gaussian QML: maximise -1/2 sum_t (log h_t + e_t^2 / h_t).

Estimation is on e / s (s = sample standard deviation) so that omega is of
order 1 - alpha - beta, then omega is rescaled by s^2. Constraints: omega > 0,
alpha >= 0, beta >= 0, alpha + beta <= 1 - 1e-6 (SLSQP with bounds and one
inequality constraint). Starting values (alpha, beta) in ((0.05, 0.90),
(0.10, 0.80), (0.02, 0.97)) with omega = 1 - alpha - beta (variance
targeting); the best successful start is kept. ``converged`` is False when no
start reports success; callers must treat that as a failure, not repair it.
"""

from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike
from scipy.optimize import minimize
from scipy.signal import lfilter

STARTS = ((0.05, 0.90), (0.10, 0.80), (0.02, 0.97))
PERSISTENCE_MAX = 1.0 - 1e-6


@dataclass(frozen=True)
class Garch11Fit:
    mu: float
    omega: float
    alpha: float
    beta: float
    loglik: float
    converged: bool
    message: str
    conditional_variance: np.ndarray   # fitted h_t on the sample
    standardized_residuals: np.ndarray  # (x_t - mu) / sqrt(h_t)

    @property
    def persistence(self) -> float:
        return self.alpha + self.beta

    @property
    def unconditional_variance(self) -> float:
        return self.omega / (1.0 - self.alpha - self.beta)


def garch11_variance(e: np.ndarray, omega: float, alpha: float, beta: float, h0: float) -> np.ndarray:
    """h_0 = h0; h_t = omega + alpha e_{t-1}^2 + beta h_{t-1} for t >= 1 (linear filter)."""
    h = np.empty(e.size)
    h[0] = h0
    h[1:] = lfilter([1.0], [1.0, -beta], omega + alpha * e[:-1] ** 2, zi=[beta * h0])[0]
    return h


def _negloglik(params, e2, e):
    omega, alpha, beta = params
    h = garch11_variance(e, omega, alpha, beta, 1.0)
    if np.any(h <= 0.0) or not np.all(np.isfinite(h)):
        return 1e12
    return 0.5 * float(np.sum(np.log(h) + e2 / h))


def fit_garch11(x: ArrayLike) -> Garch11Fit:
    x = np.asarray(x, dtype=float)
    if x.ndim != 1 or x.size < 50 or not np.all(np.isfinite(x)):
        raise ValueError("expected a finite 1-D series with at least 50 observations")
    mu = float(x.mean())
    scale = float(x.std())
    if not scale > 0.0:
        raise ValueError("constant series")
    e = (x - mu) / scale  # unit sample variance, so h_0 = 1
    e2 = e**2
    constraint = {"type": "ineq", "fun": lambda p: PERSISTENCE_MAX - p[1] - p[2]}
    bounds = [(1e-8, 10.0), (0.0, 1.0), (0.0, 1.0)]
    best, messages = None, []
    for alpha0, beta0 in STARTS:
        res = minimize(_negloglik, np.array([1.0 - alpha0 - beta0, alpha0, beta0]), args=(e2, e),
                       method="SLSQP", bounds=bounds, constraints=[constraint],
                       options={"maxiter": 500, "ftol": 1e-10})
        messages.append(f"start ({alpha0},{beta0}): {res.message}")
        if res.success and (best is None or res.fun < best.fun):
            best = res
    converged = best is not None
    if best is None:  # report the last attempt but flag it
        best = res
    omega_s, alpha, beta = (float(v) for v in best.x)
    h = garch11_variance(e, omega_s, alpha, beta, 1.0) * scale**2
    loglik = -float(best.fun) - 0.5 * x.size * (np.log(2 * np.pi) + 2 * np.log(scale))
    return Garch11Fit(mu, omega_s * scale**2, alpha, beta, loglik, converged, "; ".join(messages), h,
                      (x - mu) / np.sqrt(h))


def standardize_rows(z: np.ndarray) -> np.ndarray:
    """Centre each column and scale to unit (1/n) variance, so resampled draws have mean 0 and E z^2 = 1."""
    z = np.asarray(z, dtype=float)
    z = z - z.mean(axis=0)
    return z / np.sqrt(np.mean(z**2, axis=0))


def simulate_garch11_paths(fits: list[Garch11Fit], z_rows: np.ndarray, n_series: int, n_obs: int,
                           burn_in: int, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Pseudo-series from fitted recursions driven by jointly resampled rows of ``z_rows``.

    ``z_rows`` (n, c) with c >= len(fits): the first len(fits) columns are the
    GARCH innovations, any extra columns are carried along unchanged (e.g. a
    forecast ratio). Returns (returns (K,T,m), conditional variances (K,T,m),
    resampled rows (K,T,c)), started at the unconditional variance.
    """
    m = len(fits)
    omega = np.array([f.omega for f in fits])
    alpha = np.array([f.alpha for f in fits])
    beta = np.array([f.beta for f in fits])
    mu = np.array([f.mu for f in fits])
    if np.any(alpha + beta >= 1.0):
        raise ValueError("non-stationary GARCH fit")
    idx = rng.integers(0, z_rows.shape[0], size=(n_series, burn_in + n_obs))
    h = np.broadcast_to(omega / (1.0 - alpha - beta), (n_series, m)).copy()
    e_prev = np.zeros((n_series, m))
    out_r = np.empty((n_series, n_obs, m))
    out_h = np.empty((n_series, n_obs, m))
    for t in range(burn_in + n_obs):
        if t:
            h = omega + alpha * e_prev**2 + beta * h
        e_prev = np.sqrt(h) * z_rows[idx[:, t], :m]
        if t >= burn_in:
            out_h[:, t - burn_in] = h
            out_r[:, t - burn_in] = e_prev
    return out_r + mu, out_h, z_rows[idx[:, burn_in:]]
