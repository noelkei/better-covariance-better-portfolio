"""Block-size calibration in the style of Ledoit and Wolf (2008, Algorithm 3.1).

Two pseudo-data models: the VAR(1) model below (as specified in
docs/experimental_protocol.md, Study B1 inference) and a GARCH(1,1) model with volatility
clustering (:func:`calibrate_variance_test_garch`,
:func:`calibrate_calibration_test_garch`), described at those functions.

VAR(1) model:

1. Fit a VAR(1) by OLS (no intercept) to the centred data X (T x m).
2. Generate K pseudo-series of length T: x_t = A x_{t-1} + e*_t, e*_t drawn
   with replacement from the centred OLS residual rows, started at zero with a
   burn-in, and the sample mean added back.
3. The model's true parameter comes from its stationary moments: mean = sample
   mean of X, covariance Sigma solving Sigma = A Sigma A' + Sigma_e
   (scipy.linalg.solve_discrete_lyapunov) with Sigma_e the 1/n covariance of the
   centred residuals, i.e. the covariance of the resampling distribution.
4. For each candidate b, the coverage of the nominal ``level`` studentized
   bootstrap-t interval (M draws) over the K pseudo-series; choose the b with
   coverage closest to ``level`` (ties: smaller b).

Generic over :class:`.bootstrap.MeanFunctional`: the VAR is fitted to the data
X that the functional transforms, so for the variance test X = (r1, r2) and for
the R5 statistic X = (r^2, v_hat). The same pseudo-series and HAC standard
errors are used for every b. Limitation: a VAR(1) with iid resampled residuals
has no conditional heteroskedasticity, so the calibration does not reproduce
volatility clustering beyond the linear dependence it captures.
"""

from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike
from scipy.linalg import solve_discrete_lyapunov

from .bootstrap import (LOG_SECOND_MOMENT_RATIO, LOG_VARIANCE_RATIO, MeanFunctional, block_standard_error,
                        bootstrap_draws, bootstrap_t_quantile, hac_standard_error)
from .garch import fit_garch11, simulate_garch11_paths, standardize_rows

CANDIDATES = (1, 2, 4, 6, 8, 10)
GARCH_CANDIDATES = (1, 2, 4, 6, 8, 10, 15, 20, 30, 50, 75, 100)


@dataclass(frozen=True)
class BlockCalibration:
    chosen_block_size: int
    coverage: dict[int, float]
    true_value: float
    sample_estimate: float
    var_matrix: np.ndarray
    spectral_radius: float
    n_pseudo: int
    n_boot: int
    burn_in: int
    level: float
    seed: int
    failures: int  # (pseudo-series, b) pairs with a non-finite statistic or standard error; counted as not covered


@dataclass(frozen=True)
class FittedVar1:
    mean: np.ndarray
    var_matrix: np.ndarray
    residuals: np.ndarray        # centred residual rows used for resampling
    stationary_covariance: np.ndarray


def fit_var1(x: ArrayLike) -> FittedVar1:
    x = np.asarray(x, dtype=float)
    if x.ndim == 1:
        x = x[:, None]
    mean = x.mean(axis=0)
    xc = x - mean
    a = np.linalg.lstsq(xc[:-1], xc[1:], rcond=None)[0].T
    radius = float(np.max(np.abs(np.linalg.eigvals(a))))
    if not radius < 1.0:
        raise ValueError(f"fitted VAR(1) is not stationary (spectral radius {radius:.4f})")
    e = xc[1:] - xc[:-1] @ a.T
    e = e - e.mean(axis=0)
    sigma_e = e.T @ e / e.shape[0]
    sigma = solve_discrete_lyapunov(a, sigma_e)
    return FittedVar1(mean, a, e, (sigma + sigma.T) / 2.0)


def simulate_var1(fit: FittedVar1, n_obs: int, n_series: int, burn_in: int,
                  rng: np.random.Generator) -> np.ndarray:
    """(n_series, n_obs, m) pseudo-series with residual rows resampled with replacement."""
    m = fit.mean.size
    draws = rng.integers(0, fit.residuals.shape[0], size=(n_series, burn_in + n_obs))
    state = np.zeros((n_series, m))
    out = np.empty((n_series, n_obs, m))
    at = fit.var_matrix.T
    for t in range(burn_in + n_obs):
        state = state @ at + fit.residuals[draws[:, t]]
        if t >= burn_in:
            out[:, t - burn_in] = state
    return out + fit.mean


def select_block_size(coverage: dict[int, float], level: float) -> int:
    """Candidate with coverage closest to ``level``; ties go to the smaller block."""
    return min(sorted(coverage), key=lambda b: round(abs(coverage[b] - level), 12))


def calibrate_block_size(x: ArrayLike, functional: MeanFunctional, *, seed: int,
                         candidates: tuple[int, ...] = CANDIDATES, n_pseudo: int = 200, n_boot: int = 499,
                         burn_in: int = 500, level: float = 0.95, hac_options: dict | None = None,
                         studentization: str = "hac") -> BlockCalibration:
    """Coverage of the studentized bootstrap-t interval per block size on VAR(1) pseudo-series (as specified)."""
    x = np.asarray(x, dtype=float)
    if x.ndim == 1:
        x = x[:, None]
    fit = fit_var1(x)
    true_value = functional.true_value(fit.mean, fit.stationary_covariance)
    sample_estimate = float(functional.value(functional.transform(x).mean(axis=0)))
    gen_seq, boot_seq = np.random.SeedSequence(seed).spawn(2)
    pseudo = simulate_var1(fit, x.shape[0], n_pseudo, burn_in, np.random.default_rng(gen_seq))
    coverage, failures = interval_coverage(pseudo, functional, true_value, candidates, n_boot=n_boot, level=level,
                                           rng=np.random.default_rng(boot_seq), studentization=studentization,
                                           hac_options=hac_options)
    return BlockCalibration(
        chosen_block_size=select_block_size(coverage, level), coverage=coverage, true_value=float(true_value),
        sample_estimate=sample_estimate, var_matrix=fit.var_matrix,
        spectral_radius=float(np.max(np.abs(np.linalg.eigvals(fit.var_matrix)))), n_pseudo=n_pseudo,
        n_boot=n_boot, burn_in=burn_in, level=level, seed=seed, failures=failures)


def interval_coverage(pseudo: np.ndarray, functional: MeanFunctional, true_value: float,
                      candidates: tuple[int, ...], *, n_boot: int, level: float, rng: np.random.Generator,
                      studentization: str = "hac", hac_options: dict | None = None) -> tuple[dict[int, float], int]:
    """Coverage of the bootstrap-t interval per block size over pseudo-series (K, T, m).

    Non-evaluable (series, b) pairs count as not covered and are returned as failures.
    """
    hits = {b: 0 for b in candidates}
    failures = 0
    for series in pseudo:
        y = functional.transform(series)
        se_hac = None
        if studentization == "hac":
            try:
                estimate, se_hac, _ = hac_standard_error(y, functional, hac_options)
            except (FloatingPointError, ValueError, np.linalg.LinAlgError):
                failures += len(candidates)
                continue
        else:
            estimate = float(functional.value(y.mean(axis=0)))
        for b in candidates:
            theta, se_star = bootstrap_draws(y, functional, b, n_boot, rng)
            try:
                se = se_hac if se_hac is not None else block_standard_error(y, functional, b)
            except FloatingPointError:
                failures += 1
                continue
            with np.errstate(invalid="ignore", divide="ignore"):
                d_star = np.abs(theta - estimate) / se_star
            if not (np.all(np.isfinite(d_star)) and np.isfinite(estimate)):
                failures += 1
                continue
            q = bootstrap_t_quantile(d_star, level)
            hits[b] += abs(estimate - true_value) <= q * se
    return {b: hits[b] / pseudo.shape[0] for b in candidates}, failures


@dataclass(frozen=True)
class GarchCalibration:
    chosen_block_size: int
    coverage: dict[int, float]
    candidates: tuple[int, ...]
    true_value: float
    sample_estimate: float
    fits: list[dict]          # mu, omega, alpha, beta, persistence, converged per fitted series
    studentization: str
    n_pseudo: int
    n_boot: int
    burn_in: int
    level: float
    seed: int
    failures: int


def _fit_summary(fit) -> dict:
    return {"mu": fit.mu, "omega": fit.omega, "alpha": fit.alpha, "beta": fit.beta,
            "persistence": fit.persistence, "unconditional_variance": fit.unconditional_variance,
            "converged": fit.converged, "message": fit.message}


def _admissible(candidates: tuple[int, ...], n_obs: int) -> tuple[int, ...]:
    out = tuple(b for b in candidates if b <= n_obs / 20)
    if not out:
        raise ValueError("no candidate block size satisfies b <= T/20")
    return out


def _check_fits(fits) -> None:
    bad = [i for i, f in enumerate(fits) if not f.converged or not f.persistence < 1.0]
    if bad:
        raise RuntimeError(f"GARCH(1,1) QML fit failed or is non-stationary for series {bad}")


def calibrate_variance_test_garch(r1: ArrayLike, r2: ArrayLike, *, seed: int,
                                  candidates: tuple[int, ...] = GARCH_CANDIDATES, n_pseudo: int = 200,
                                  n_boot: int = 499, burn_in: int = 500, level: float = 0.95,
                                  studentization: str = "block", hac_options: dict | None = None) -> GarchCalibration:
    """Block-size calibration for Delta with univariate GARCH(1,1) fits and jointly resampled residuals.

    Each series gets a Gaussian-QML GARCH(1,1) fit (:mod:`.garch`). The rows of
    standardized residuals (z1_t, z2_t) are centred and scaled to unit variance
    per column, then resampled jointly as iid rows (cross-correlation kept,
    serial dependence only through the fitted recursions). Pseudo-series
    r_i = mu_i + sqrt(h_i) z*_i with burn-in. Because E z*^2 = 1, the model's
    variances are omega_i / (1 - alpha_i - beta_i), so
    Delta_true = log(omega1/(1-a1-b1)) - log(omega2/(1-a2-b2)).
    Candidates are restricted to b <= T/20. A failed or non-stationary fit raises.
    """
    x = np.column_stack([np.asarray(r1, dtype=float), np.asarray(r2, dtype=float)])
    cands = _admissible(tuple(candidates), x.shape[0])
    fits = [fit_garch11(x[:, 0]), fit_garch11(x[:, 1])]
    _check_fits(fits)
    z = standardize_rows(np.column_stack([f.standardized_residuals for f in fits]))
    true_value = float(np.log(fits[0].unconditional_variance) - np.log(fits[1].unconditional_variance))
    gen_seq, boot_seq = np.random.SeedSequence(seed).spawn(2)
    pseudo, _, _ = simulate_garch11_paths(fits, z, n_pseudo, x.shape[0], burn_in, np.random.default_rng(gen_seq))
    coverage, failures = interval_coverage(pseudo, LOG_VARIANCE_RATIO, true_value, cands, n_boot=n_boot,
                                           level=level, rng=np.random.default_rng(boot_seq),
                                           studentization=studentization, hac_options=hac_options)
    sample = float(LOG_VARIANCE_RATIO.value(LOG_VARIANCE_RATIO.transform(x).mean(axis=0)))
    return GarchCalibration(select_block_size(coverage, level), coverage, cands, true_value, sample,
                            [_fit_summary(f) for f in fits], studentization, n_pseudo, n_boot, burn_in, level,
                            seed, failures)


def calibrate_calibration_test_garch(r: ArrayLike, vhat: ArrayLike, *, seed: int,
                                     candidates: tuple[int, ...] = GARCH_CANDIDATES, n_pseudo: int = 200,
                                     n_boot: int = 499, burn_in: int = 500, level: float = 0.95,
                                     studentization: str = "block",
                                     hac_options: dict | None = None) -> GarchCalibration:
    """Block-size calibration for ell with a GARCH(1,1) fit to r and a resampled forecast ratio.

    r gets a Gaussian-QML GARCH(1,1) fit with conditional variance h_t; the
    forecast enters through q_t = v_hat,t / h_t. Rows (z_t, q_t), z centred and
    scaled to unit variance, are resampled jointly as iid rows; pseudo-series
    r* = mu + sqrt(h*) z*, v_hat* = q* h*. Since q*_t is independent of h*_t,
    E r*^2 = mu^2 + sigma_u^2 and E v_hat* = mean(q) sigma_u^2 with
    sigma_u^2 = omega/(1-alpha-beta), so ell_true = log(mu^2 + sigma_u^2) -
    log(mean(q) sigma_u^2). Limitation: q is iid in the pseudo world, so any
    persistence of the forecast error beyond that of h is not reproduced.
    """
    r = np.asarray(r, dtype=float)
    vhat = np.asarray(vhat, dtype=float)
    if r.shape != vhat.shape or np.any(vhat <= 0.0):
        raise ValueError("r and positive vhat of equal length required")
    cands = _admissible(tuple(candidates), r.size)
    fit = fit_garch11(r)
    _check_fits([fit])
    q = vhat / fit.conditional_variance
    rows = np.column_stack([standardize_rows(fit.standardized_residuals[:, None])[:, 0], q])
    s2 = fit.unconditional_variance
    true_value = float(np.log(fit.mu**2 + s2) - np.log(q.mean() * s2))
    gen_seq, boot_seq = np.random.SeedSequence(seed).spawn(2)
    pr, ph, prow = simulate_garch11_paths([fit], rows, n_pseudo, r.size, burn_in, np.random.default_rng(gen_seq))
    pseudo = np.stack([pr[..., 0] ** 2, prow[..., 1] * ph[..., 0]], axis=-1)
    coverage, failures = interval_coverage(pseudo, LOG_SECOND_MOMENT_RATIO, true_value, cands, n_boot=n_boot,
                                           level=level, rng=np.random.default_rng(boot_seq),
                                           studentization=studentization, hac_options=hac_options)
    sample = float(np.log(np.mean(r**2)) - np.log(np.mean(vhat)))
    return GarchCalibration(select_block_size(coverage, level), coverage, cands, true_value, sample,
                            [_fit_summary(fit)], studentization, n_pseudo, n_boot, burn_in, level, seed, failures)
