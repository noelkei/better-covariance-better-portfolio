"""Studentized circular block bootstrap for smooth functions of means.

Every Study B statistic is theta = f(mean_t Y_t) for a daily moment vector
Y_t built from the data X_t:

- variance test: X = (r1, r2), Y = (r1, r2, r1^2, r2^2), f = log var1 - log var2;
- R5 calibration: X = (r^2, v_hat), Y = X, f = log mean r^2 - log mean v_hat;
- paired loss difference: X = (L1 - L2), Y = X, f = mean.

Original standard error: delta method, sqrt(g' Psi g / T) with Psi the
prewhitened Parzen HAC estimate of :mod:`.hac`. Bootstrap (Ledoit and Wolf,
2008, section 3.2; reused in their 2011 variance note): l = floor(T/b) blocks of
length b with starting points drawn uniformly from 1..T and wrapping
circularly; the same row indices for all columns; the bootstrap sample has
T* = l b rows (the reference code drops the remainder T - l b). The bootstrap
standard error uses the block-sum estimator Psi* = (1/l) sum_j zeta_j zeta_j',
zeta_j = b^(-1/2) sum_{t in block j} (Y*_t - mean Y*), gradient evaluated at
the bootstrap means, se* = sqrt(g*' Psi* g* / T*). Statistic
d = |theta - theta_0| / se, d* = |theta* - theta| / se*,
p = (1 + #{d* >= d}) / (M + 1), and the symmetric bootstrap-t interval
theta +/- q se with q the ceil((M+1) level)-th order statistic of d*.

Studentization of the original statistic (``studentization``):

- ``"hac"`` (as specified in docs/experimental_protocol.md, Study B1 inference): d uses se_HAC.
- ``"block"`` (consistent variant): d uses the same natural block estimator as
  the draws, applied to the original data: the first l b rows cut into l
  non-overlapping blocks of length b, centred at their mean,
  Psi_b = (1/l) sum_j zeta_j zeta_j', gradient at the full-sample means,
  se_b = sqrt(g' Psi_b g / (l b)). The interval is theta +/- q se_b. The HAC
  p-value and interval are still reported separately.

Implementation: block sums of the centred Y are precomputed for every start
point, so each draw needs only l look-ups. Draws are generated in fixed chunks
of ``CHUNK`` draws from ``numpy.random.default_rng(seed)``; results are
deterministic for given (seed, T, b, M).
"""

from collections.abc import Callable
from dataclasses import dataclass, field
import math

import numpy as np
from numpy.typing import ArrayLike
from scipy.stats import norm

from .hac import LongRunCovariance, long_run_covariance

CHUNK = 128


@dataclass(frozen=True)
class MeanFunctional:
    """theta = value(mean Y), Y = transform(X); n_moments sets the HAC factor T/(T-n_moments)."""
    name: str
    n_moments: int
    transform: Callable[[np.ndarray], np.ndarray]
    value: Callable[[np.ndarray], np.ndarray]
    gradient: Callable[[np.ndarray], np.ndarray]
    true_value: Callable[[np.ndarray, np.ndarray], float]  # (mean of X, stationary covariance of X)


def _variance_moments(x):
    return np.column_stack([x[:, 0], x[:, 1], x[:, 0] ** 2, x[:, 1] ** 2])


def _log_variance_ratio(m):
    m = np.asarray(m)
    return np.log(m[..., 2] - m[..., 0] ** 2) - np.log(m[..., 3] - m[..., 1] ** 2)


def _log_variance_ratio_gradient(m):
    m = np.asarray(m)
    s1 = m[..., 2] - m[..., 0] ** 2
    s2 = m[..., 3] - m[..., 1] ** 2
    return np.stack([-2.0 * m[..., 0] / s1, 2.0 * m[..., 1] / s2, 1.0 / s1, -1.0 / s2], axis=-1)


LOG_VARIANCE_RATIO = MeanFunctional(
    "delta", 4, _variance_moments, _log_variance_ratio, _log_variance_ratio_gradient,
    lambda mu, sigma: float(np.log(sigma[0, 0]) - np.log(sigma[1, 1])))


def _log_mean_ratio(m):
    m = np.asarray(m)
    return np.log(m[..., 0]) - np.log(m[..., 1])


def _log_mean_ratio_gradient(m):
    m = np.asarray(m)
    return np.stack([1.0 / m[..., 0], -1.0 / m[..., 1]], axis=-1)


LOG_SECOND_MOMENT_RATIO = MeanFunctional(
    "ell", 2, lambda x: x, _log_mean_ratio, _log_mean_ratio_gradient,
    lambda mu, sigma: float(np.log(mu[0]) - np.log(mu[1])))

MEAN = MeanFunctional(
    "mean", 1, lambda x: x, lambda m: np.asarray(m)[..., 0], lambda m: np.ones_like(np.asarray(m)),
    lambda mu, sigma: float(mu[0]))


@dataclass(frozen=True)
class BootstrapTestResult:
    name: str
    estimate: float
    null_value: float
    se_hac: float
    p_hac: float
    p_boot: float
    ci_low: float           # studentized bootstrap-t interval (se of ``studentization``)
    ci_high: float
    hac_ci_low: float       # estimate +/- z se_hac
    hac_ci_high: float
    level: float
    block_size: int
    n_boot: int
    seed: int
    n_obs: int
    bandwidth: float
    studentization: str = "hac"
    se_block: float = float("nan")  # natural block SE of the original statistic at block_size
    extra: dict = field(default_factory=dict)

    def as_dict(self) -> dict:
        out = {k: getattr(self, k) for k in self.__dataclass_fields__ if k != "extra"}
        out.update(self.extra)
        return out


def as_data_matrix(x: ArrayLike, columns: int) -> np.ndarray:
    a = np.asarray(x, dtype=float)
    if a.ndim == 1 and columns == 1:
        a = a[:, None]
    if a.ndim != 2 or a.shape[1] != columns or a.shape[0] < 3 or not np.all(np.isfinite(a)):
        raise ValueError(f"expected a finite T x {columns} array")
    return a


def hac_standard_error(y: np.ndarray, functional: MeanFunctional,
                       hac_options: dict | None = None) -> tuple[float, float, LongRunCovariance]:
    """(theta_hat, delta-method HAC standard error, long-run covariance) for moments y."""
    means = y.mean(axis=0)
    estimate = float(functional.value(means))
    grad = functional.gradient(means)
    options = {"dof": functional.n_moments, **(hac_options or {})}
    lrc = long_run_covariance(y - means, **options)
    var = float(grad @ lrc.psi @ grad) / y.shape[0]
    if not (np.isfinite(estimate) and var > 0.0):
        raise FloatingPointError("degenerate statistic or zero standard error")
    return estimate, math.sqrt(var), lrc


def block_standard_error(y: np.ndarray, functional: MeanFunctional, block_size: int) -> float:
    """Natural non-overlapping block SE of theta_hat: first l b rows, l = floor(T/b) blocks."""
    b = int(block_size)
    n_blocks = y.shape[0] // b
    if b < 1 or n_blocks < 2:
        raise ValueError("need block_size >= 1 and at least two blocks")
    grad = functional.gradient(y.mean(axis=0))
    used = y[: n_blocks * b]
    sums = (used - used.mean(axis=0)).reshape(n_blocks, b, -1).sum(axis=1) @ grad  # b^(1/2) g' zeta_j
    var = float(np.mean(sums**2)) / b / (n_blocks * b)
    if not var > 0.0:
        raise FloatingPointError("zero block standard error")
    return math.sqrt(var)


def circular_block_indices(n_obs: int, block_size: int, starts: ArrayLike) -> np.ndarray:
    """Row indices of circular blocks: start s gives s, s+1, ..., s+b-1 (mod T), blocks concatenated."""
    starts = np.asarray(starts)
    idx = (starts[..., :, None] + np.arange(block_size)) % n_obs
    return idx.reshape(*starts.shape[:-1], starts.shape[-1] * block_size)


def block_sums(y: np.ndarray, block_size: int) -> np.ndarray:
    """Row s holds sum_{i<b} y[(s+i) mod T]."""
    n = y.shape[0]
    ext = np.concatenate([y, y[: block_size - 1]], axis=0)
    out = ext[:n].copy()
    for i in range(1, block_size):
        out += ext[i:i + n]
    return out


def bootstrap_draws(y: np.ndarray, functional: MeanFunctional, block_size: int, n_boot: int,
                    rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """(theta*, se*) for n_boot circular block bootstrap draws of the rows of y."""
    n_obs = y.shape[0]
    b = int(block_size)
    n_blocks = n_obs // b
    if b < 1 or n_blocks < 2:
        raise ValueError("need block_size >= 1 and at least two blocks")
    ybar = y.mean(axis=0)
    sums = block_sums(y - ybar, b)
    n_star = n_blocks * b
    theta = np.empty(n_boot)
    se = np.empty(n_boot)
    for lo in range(0, n_boot, CHUNK):
        hi = min(lo + CHUNK, n_boot)
        starts = rng.integers(0, n_obs, size=(hi - lo, n_blocks))
        g_blocks = sums[starts]                               # (c, l, k) centred block sums
        mc = g_blocks.sum(axis=1) / n_star                    # centred bootstrap means
        m = ybar + mc
        theta[lo:hi] = functional.value(m)
        grad = functional.gradient(m)
        proj = np.einsum("clk,ck->cl", g_blocks, grad) - b * np.einsum("ck,ck->c", mc, grad)[:, None]
        # proj_j = b^(1/2) g*' zeta_j, hence g*' Psi* g* = mean_j proj_j^2 / b
        se[lo:hi] = np.sqrt((proj**2).mean(axis=1) / b / n_star)
    return theta, se


def bootstrap_t_quantile(d_star: np.ndarray, level: float) -> float:
    """ceil((M+1) level)-th order statistic of d* (capped at M)."""
    m = d_star.size
    rank = min(m, math.ceil((m + 1) * level))
    return float(np.partition(d_star, rank - 1)[rank - 1])


def studentized_block_bootstrap_test(x: np.ndarray, functional: MeanFunctional, *, block_size: int,
                                     n_boot: int, seed: int, null_value: float = 0.0, level: float = 0.95,
                                     hac_options: dict | None = None,
                                     studentization: str = "hac") -> BootstrapTestResult:
    """Two-sided test of theta = null_value with HAC and studentized-bootstrap p-values."""
    if n_boot < 1:
        raise ValueError("n_boot must be positive")
    if studentization not in ("hac", "block"):
        raise ValueError("studentization must be 'hac' or 'block'")
    y = functional.transform(x)
    estimate, se_hac, lrc = hac_standard_error(y, functional, hac_options)
    se_block = block_standard_error(y, functional, block_size)
    se = se_hac if studentization == "hac" else se_block
    d = abs(estimate - null_value) / se
    theta_star, se_star = bootstrap_draws(y, functional, block_size, n_boot, np.random.default_rng(seed))
    if not np.all(se_star > 0.0):
        raise FloatingPointError("zero bootstrap standard error")
    d_star = np.abs(theta_star - estimate) / se_star
    q = bootstrap_t_quantile(d_star, level)
    z = float(norm.ppf(0.5 + level / 2))
    return BootstrapTestResult(
        name=functional.name, estimate=estimate, null_value=float(null_value), se_hac=se_hac,
        p_hac=float(2.0 * norm.sf(abs(estimate - null_value) / se_hac)),
        p_boot=float((1 + np.count_nonzero(d_star >= d)) / (n_boot + 1)),
        ci_low=estimate - q * se, ci_high=estimate + q * se,
        hac_ci_low=estimate - z * se_hac, hac_ci_high=estimate + z * se_hac, level=float(level),
        block_size=int(block_size), n_boot=int(n_boot), seed=int(seed), n_obs=int(y.shape[0]),
        bandwidth=lrc.bandwidth, studentization=studentization, se_block=se_block,
        extra={"bootstrap_t_quantile": q})
