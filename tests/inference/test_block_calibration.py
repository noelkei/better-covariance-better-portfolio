"""Block-size calibration: VAR(1) fit, stationary moments, selection rule, smoke runs."""

import numpy as np
import pytest

from robust_portfolio.inference.block_calibration import (calibrate_block_size, fit_var1, select_block_size,
                                                          simulate_var1)
from robust_portfolio.inference.bootstrap import LOG_SECOND_MOMENT_RATIO, LOG_VARIANCE_RATIO


def test_selection_rule_ties_to_smaller_block():
    assert select_block_size({1: 0.92, 2: 0.98, 4: 0.94}, 0.95) == 4
    assert select_block_size({4: 0.97, 1: 0.93, 2: 0.99}, 0.95) == 1
    assert select_block_size({6: 0.95, 8: 0.95}, 0.95) == 6


def _var_data(n, seed):
    rng = np.random.default_rng(seed)
    a = np.array([[0.3, 0.1], [0.05, 0.2]])
    x = np.zeros((n, 2))
    for t in range(1, n):
        x[t] = a @ x[t - 1] + rng.standard_normal(2) * [0.01, 0.02]
    return x + [0.001, -0.002]


def test_stationary_covariance_solves_lyapunov_and_matches_simulation():
    fit = fit_var1(_var_data(3000, 30))
    a, s = fit.var_matrix, fit.stationary_covariance
    sigma_e = fit.residuals.T @ fit.residuals / fit.residuals.shape[0]
    np.testing.assert_allclose(a @ s @ a.T + sigma_e, s, rtol=1e-10)
    sim = simulate_var1(fit, 4000, 50, 300, np.random.default_rng(1))
    pooled = sim.reshape(-1, 2)
    np.testing.assert_allclose(np.cov(pooled, rowvar=False), s, rtol=0.05)
    np.testing.assert_allclose(pooled.mean(axis=0), fit.mean, atol=3e-4)


def test_calibration_smoke_and_determinism():
    x = _var_data(400, 31)
    kw = dict(seed=5, n_pseudo=60, n_boot=99)
    a = calibrate_block_size(x, LOG_VARIANCE_RATIO, **kw)
    b = calibrate_block_size(x, LOG_VARIANCE_RATIO, **kw)
    assert a.coverage == b.coverage and a.chosen_block_size == b.chosen_block_size
    assert set(a.coverage) == {1, 2, 4, 6, 8, 10}
    assert all(0.0 <= c <= 1.0 for c in a.coverage.values())
    assert a.coverage[1] >= 0.8
    assert a.chosen_block_size == select_block_size(a.coverage, 0.95)
    s = fit_var1(x).stationary_covariance
    assert a.true_value == pytest.approx(np.log(s[0, 0] / s[1, 1]))
    assert a.failures == 0


def test_calibration_for_ell():
    rng = np.random.default_rng(32)
    v = 1e-4 * np.exp(0.3 * rng.standard_normal(500))
    r = np.sqrt(v) * rng.standard_normal(500)
    x = np.column_stack([r**2, v])
    out = calibrate_block_size(x, LOG_SECOND_MOMENT_RATIO, seed=1, candidates=(1, 4), n_pseudo=40, n_boot=99)
    assert out.true_value == pytest.approx(np.log(np.mean(r**2) / np.mean(v)), rel=1e-12)
    assert out.true_value == pytest.approx(out.sample_estimate)
    assert set(out.coverage) == {1, 4}
