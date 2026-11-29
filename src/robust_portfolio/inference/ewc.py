"""Equal-weighted-cosine (EWC) fixed-b t-test for smooth functions of means.

Candidate primary procedure of an approach review (size study v3, amendment A4): Müller
(2014, JBES) and Lazarus, Lewis, Stock and Watson (2018, JBES). For
theta = f(nu), nu = mean V_t, the scalar delta-method influence series is
u_t = grad f(nu_hat)' (V_t - V_bar). With
Lambda_j = sqrt(2/T) sum_{t=1}^T u_t cos(pi j (t - 1/2) / T), j = 1..q,
Omega_hat = (1/q) sum_j Lambda_j^2 estimates the long-run variance of u, and
t = sqrt(T) (theta_hat - theta_0) / sqrt(Omega_hat) is referred to Student t
with q degrees of freedom (two-sided p-value; interval
theta_hat +/- t_{q, (1+level)/2} sqrt(Omega_hat / T)).

The cosine weights sum to zero over t for j = 1..q < 2T, so Omega_hat does not
depend on centring u. No small-sample factor is applied.
"""

from dataclasses import dataclass
from functools import lru_cache
import math

import numpy as np
from numpy.typing import ArrayLike
from scipy.stats import t as student_t

from .bootstrap import MeanFunctional


@dataclass(frozen=True)
class EwcTestResult:
    name: str
    estimate: float
    null_value: float
    omega: float      # long-run variance estimate of u
    se: float         # sqrt(omega / T)
    t_stat: float
    q: int
    p_value: float
    ci_low: float
    ci_high: float
    level: float
    n_obs: int

    def as_dict(self) -> dict:
        return {k: getattr(self, k) for k in self.__dataclass_fields__}


@lru_cache(maxsize=32)
def cosine_basis(n_obs: int, q: int) -> np.ndarray:
    """(q, T) matrix sqrt(2/T) cos(pi j (t - 1/2) / T), j = 1..q, t = 1..T."""
    if not 1 <= q < n_obs:
        raise ValueError("need 1 <= q < T")
    t = (np.arange(1, n_obs + 1) - 0.5) / n_obs
    basis = math.sqrt(2.0 / n_obs) * np.cos(np.pi * np.arange(1, q + 1)[:, None] * t[None, :])
    basis.setflags(write=False)
    return basis


def ewc_long_run_variance(u: ArrayLike, q: int) -> float:
    u = np.asarray(u, dtype=float)
    if u.ndim != 1 or not np.all(np.isfinite(u)):
        raise ValueError("expected a finite 1-D series")
    lam = cosine_basis(u.size, int(q)) @ u
    return float(np.mean(lam**2))


def influence_series(y: np.ndarray, functional: MeanFunctional) -> tuple[float, np.ndarray]:
    """(theta_hat, u) with u_t = grad f(V_bar)' (V_t - V_bar)."""
    means = y.mean(axis=0)
    return float(functional.value(means)), (y - means) @ functional.gradient(means)


def ewc_from_influence(name: str, estimate: float, u: np.ndarray, *, q: int, null_value: float = 0.0,
                       level: float = 0.95) -> EwcTestResult:
    """EWC t-test given theta_hat and its influence series u (length T)."""
    omega = ewc_long_run_variance(u, q)
    if not (np.isfinite(estimate) and omega > 0.0):
        raise FloatingPointError("degenerate statistic or zero long-run variance")
    n_obs = u.size
    se = math.sqrt(omega / n_obs)
    t_stat = (estimate - null_value) / se
    crit = float(student_t.ppf(0.5 + level / 2, q))
    return EwcTestResult(name, float(estimate), float(null_value), omega, se, t_stat, int(q),
                         float(2.0 * student_t.sf(abs(t_stat), q)), estimate - crit * se, estimate + crit * se,
                         float(level), int(n_obs))


def ewc_test(x: np.ndarray, functional: MeanFunctional, *, q: int, null_value: float = 0.0,
             level: float = 0.95) -> EwcTestResult:
    """Two-sided EWC t-test of theta = null_value with a t_q reference."""
    y = functional.transform(x)
    estimate, u = influence_series(y, functional)
    return ewc_from_influence(functional.name, estimate, u, q=q, null_value=null_value, level=level)
