"""Independent checks of the prewhitened Parzen HAC estimator."""

import numpy as np
import pytest

from robust_portfolio.inference.hac import (andrews_alpha2, ar1_fit, kernel_long_run_covariance,
                                            long_run_covariance, parzen_bandwidth, parzen_kernel)


def test_parzen_kernel_values():
    x = np.array([0.0, 0.25, 0.5, 0.75, 1.0, 1.5, -0.25])
    expected = [1.0, 1 - 6 / 16 + 6 / 64, 0.25, 2 * 0.25**3, 0.0, 0.0, 1 - 6 / 16 + 6 / 64]
    np.testing.assert_allclose(parzen_kernel(x), expected, atol=1e-15)


def test_no_lags_no_prewhitening_is_plain_covariance_times_factor():
    v = np.random.default_rng(0).standard_normal((50, 3))
    t = v.shape[0]
    vc = v - v.mean(axis=0)
    plain = vc.T @ vc / t
    for dof in (0, 4):
        lrc = long_run_covariance(v, prewhiten=False, bandwidth=1.0, dof=dof)
        np.testing.assert_allclose(lrc.psi, plain * t / (t - dof), rtol=1e-13)
        assert lrc.factor == pytest.approx(t / (t - dof))


def test_fixed_bandwidth_matches_direct_double_sum():
    v = np.random.default_rng(1).standard_normal((40, 2)).cumsum(axis=0) * 0.1
    vc = v - v.mean(axis=0)
    t, s = vc.shape[0], 4.3
    direct = np.zeros((2, 2))
    for j in range(-t + 1, t):
        w = parzen_kernel(j / s) if abs(j) < s else 0.0
        for a in range(t):
            b = a - j
            if 0 <= b < t:
                direct += w * np.outer(vc[a], vc[b]) / t
    lrc = long_run_covariance(v, prewhiten=False, bandwidth=s, dof=0)
    np.testing.assert_allclose(lrc.psi, direct, rtol=1e-12)


def test_ar1_fit_and_alpha2_formula():
    rng = np.random.default_rng(2)
    x = np.zeros(4000)
    for t in range(1, x.size):
        x[t] = 0.5 * x[t - 1] + rng.standard_normal()
    rho, s2 = ar1_fit(x)
    assert rho == pytest.approx(0.5, abs=0.04)
    assert s2 == pytest.approx(1.0, abs=0.06)
    # one column: alpha(2) = 4 rho^2 / (1-rho)^4 (sigma cancels)
    assert andrews_alpha2(x[:, None]) == pytest.approx(4 * rho**2 / (1 - rho) ** 4, rel=1e-12)
    bw, alpha2 = parzen_bandwidth(x[:, None])
    assert bw == pytest.approx(2.6614 * (alpha2 * x.size) ** 0.2, rel=1e-12)


def test_prewhitened_estimate_recovers_var1_long_run_covariance():
    rng = np.random.default_rng(3)
    a = np.array([[0.5, 0.1], [0.0, 0.3]])
    chol = np.array([[1.0, 0.0], [0.6, 0.8]])
    n = 60000
    e = rng.standard_normal((n + 200, 2)) @ chol.T
    v = np.zeros_like(e)
    for t in range(1, e.shape[0]):
        v[t] = a @ v[t - 1] + e[t]
    v = v[200:]
    d = np.linalg.inv(np.eye(2) - a)
    truth = d @ (chol @ chol.T) @ d.T
    lrc = long_run_covariance(v, dof=0)
    np.testing.assert_allclose(lrc.psi, truth, rtol=0.08)
    np.testing.assert_allclose(lrc.var_matrix, a, atol=0.02)


def test_singular_values_are_capped():
    rng = np.random.default_rng(4)
    v = np.zeros(3000)
    for t in range(1, v.size):
        v[t] = 0.995 * v[t - 1] + rng.standard_normal()
    lrc = long_run_covariance(v[:, None], dof=0)
    assert lrc.singular_values[0] > 0.97
    assert np.linalg.svd(lrc.var_matrix, compute_uv=False)[0] == pytest.approx(0.97)
    # univariate: residuals and recolouring with the capped coefficient 0.97
    vc = v - v.mean()
    e = vc[1:] - 0.97 * vc[:-1]
    psi_e = kernel_long_run_covariance(e[:, None], lrc.bandwidth)
    assert lrc.psi[0, 0] == pytest.approx(psi_e[0, 0] / (1 - 0.97) ** 2, rel=1e-10)


def test_rejects_bad_input():
    with pytest.raises(ValueError):
        long_run_covariance(np.ones((2, 2)))
    with pytest.raises(ValueError):
        long_run_covariance(np.array([[1.0], [np.nan], [2.0]]))
