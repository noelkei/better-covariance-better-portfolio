"""EWC fixed-b t-test: hand computation, iid variance, centring, wrappers."""

import numpy as np
import pytest
from scipy.stats import t as student_t

from robust_portfolio.inference.bootstrap import LOG_SECOND_MOMENT_RATIO, LOG_VARIANCE_RATIO
from robust_portfolio.inference.calibration_test import (ewc_calibration_ratio_test, ewc_qlike_difference_test,
                                                         qlike_losses)
from robust_portfolio.inference.ewc import cosine_basis, ewc_long_run_variance, ewc_test, influence_series
from robust_portfolio.inference.variance_test import ewc_variance_test


def test_hand_computation_tiny_series():
    u = np.array([1.0, -2.0, 0.5, 0.5])
    # T = 4: cos(pi j (t - 1/2)/4) at t = 1..4
    c1 = np.cos(np.pi * np.array([0.5, 1.5, 2.5, 3.5]) / 4)
    c2 = np.cos(2 * np.pi * np.array([0.5, 1.5, 2.5, 3.5]) / 4)
    lam1 = np.sqrt(2 / 4) * (u @ c1)
    lam2 = np.sqrt(2 / 4) * (u @ c2)
    assert ewc_long_run_variance(u, 1) == pytest.approx(lam1**2, rel=1e-13)
    assert ewc_long_run_variance(u, 2) == pytest.approx((lam1**2 + lam2**2) / 2, rel=1e-13)
    # explicit numbers: c1 = (cos(pi/8), cos(3pi/8), -cos(3pi/8), -cos(pi/8))
    a, b = np.cos(np.pi / 8), np.cos(3 * np.pi / 8)
    assert lam1 == pytest.approx(np.sqrt(0.5) * (a - 2 * b - 0.5 * b - 0.5 * a))


def test_basis_orthonormal_and_centring_invariance():
    basis = cosine_basis(50, 10)
    np.testing.assert_allclose(basis @ basis.T, np.eye(10), atol=1e-12)
    np.testing.assert_allclose(basis.sum(axis=1), 0, atol=1e-12)
    u = np.random.default_rng(0).standard_normal(50)
    assert ewc_long_run_variance(u + 3.0, 10) == pytest.approx(ewc_long_run_variance(u, 10), rel=1e-10)
    with pytest.raises(ValueError):
        cosine_basis(10, 10)


def test_iid_omega_estimates_variance():
    rng = np.random.default_rng(1)
    vals = [ewc_long_run_variance(2.0 * rng.standard_normal(2000), 8) for _ in range(400)]
    assert np.mean(vals) == pytest.approx(4.0, rel=0.05)  # E Omega_hat = sigma^2 for iid data
    assert ewc_long_run_variance(2.0 * rng.standard_normal(40000), 2000) == pytest.approx(4.0, rel=0.08)


def test_ewc_test_matches_formula_and_t_reference():
    rng = np.random.default_rng(2)
    r = 0.01 * rng.standard_normal((500, 2))
    res = ewc_variance_test(r[:, 0], r[:, 1], q=8)
    y = LOG_VARIANCE_RATIO.transform(r)
    m = y.mean(axis=0)
    u = (y - m) @ LOG_VARIANCE_RATIO.gradient(m)
    est, u2 = influence_series(y, LOG_VARIANCE_RATIO)
    np.testing.assert_allclose(u, u2)
    assert res.estimate == pytest.approx(np.log(np.var(r[:, 0]) / np.var(r[:, 1])))
    omega = ewc_long_run_variance(u, 8)
    tstat = np.sqrt(500) * res.estimate / np.sqrt(omega)
    assert res.t_stat == pytest.approx(tstat)
    assert res.p_value == pytest.approx(2 * student_t.sf(abs(tstat), 8))
    crit = student_t.ppf(0.975, 8)
    assert res.ci_high - res.estimate == pytest.approx(crit * np.sqrt(omega / 500))


def test_ewc_ell_and_qlike_wrappers():
    rng = np.random.default_rng(3)
    v = 1e-4 * np.exp(0.3 * rng.standard_normal(1000))
    r = np.sqrt(v) * rng.standard_normal(1000)
    res = ewc_calibration_ratio_test(r, v, q=6)
    direct = ewc_test(np.column_stack([r**2, v]), LOG_SECOND_MOMENT_RATIO, q=6)
    assert res.as_dict() == direct.as_dict()
    m1, m2 = np.mean(r**2), np.mean(v)
    u = (r**2 - m1) / m1 - (v - m2) / m2
    assert res.omega == pytest.approx(ewc_long_run_variance(u, 6), rel=1e-10)
    q = ewc_qlike_difference_test(r, 2 * v, v, q=6)
    d = qlike_losses(r, 2 * v) - qlike_losses(r, v)
    assert q.estimate == pytest.approx(d.mean())
    assert q.omega == pytest.approx(ewc_long_run_variance(d - d.mean(), 6), rel=1e-10)
    assert q.p_value < 0.01


def test_null_rejection_near_nominal_iid():
    rng = np.random.default_rng(4)
    p = [ewc_variance_test(*rng.standard_normal((2, 300)), q=6).p_value for _ in range(800)]
    assert np.mean(np.array(p) <= 0.05) == pytest.approx(0.05, abs=0.025)


def test_abs_scale_hand_values_and_influence():
    from robust_portfolio.inference.variance_test import abs_deviation_influence, ewc_abs_scale_test
    r1 = np.array([1.0, -1.0, 3.0, -3.0])   # mean 0, MAD 2, c = 0
    r2 = np.array([0.0, 2.0, 4.0, 2.0])     # mean 2, MAD 1, two of four at the mean -> c = 1/4 - 1/4 = 0
    theta, u = abs_deviation_influence(r1, r2)
    assert theta == pytest.approx(np.log(2.0))
    np.testing.assert_allclose(u, (np.abs(r1) - 2) / 2 - (np.abs(r2 - 2) - 1) / 1)
    res = ewc_abs_scale_test(r1 * 10, r2, q=2)
    assert res.estimate == pytest.approx(np.log(20.0))


def test_abs_scale_influence_variance_skewed_iid():
    # exponential data: the mean-estimation term c = P(r<mu) - P(r>mu) = 1 - 2/e matters
    from robust_portfolio.inference.variance_test import abs_deviation_influence
    rng = np.random.default_rng(7)
    n, reps = 1000, 3000
    est, pred = [], []
    for _ in range(reps):
        x = rng.exponential(size=(n, 2))
        th, u = abs_deviation_influence(x[:, 0], x[:, 1])
        est.append(th)
        pred.append(np.mean(u**2) / n)
    assert np.std(est) == pytest.approx(np.sqrt(np.mean(pred)), rel=0.05)
