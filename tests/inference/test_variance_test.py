"""Ledoit-Wolf (2011) variance test: hand moments, SE, p-values, determinism."""

from dataclasses import asdict

import numpy as np
import pytest

from robust_portfolio.inference.bootstrap import LOG_VARIANCE_RATIO
from robust_portfolio.inference.variance_test import variance_moments, variance_test

R1 = np.array([0.01, -0.02, 0.03, 0.00])
R2 = np.array([0.02, 0.01, -0.01, 0.00])


def test_hand_computed_moments_and_gradient():
    out = variance_moments(R1, R2)
    np.testing.assert_allclose(out["nu"], [0.005, 0.005, 3.5e-4, 1.5e-4], rtol=1e-12)
    assert out["var1_T"] == pytest.approx(3.25e-4)
    assert out["var2_T"] == pytest.approx(1.25e-4)
    assert out["delta"] == pytest.approx(np.log(2.6), rel=1e-12)
    # divisor-free: same as with T-1 variances
    assert out["delta"] == pytest.approx(np.log(np.var(R1, ddof=1) / np.var(R2, ddof=1)), rel=1e-12)
    np.testing.assert_allclose(out["gradient"], [-0.01 / 3.25e-4, 0.01 / 1.25e-4, 1 / 3.25e-4, -1 / 1.25e-4],
                               rtol=1e-12)


def test_gradient_matches_finite_differences():
    nu = np.array([0.003, -0.001, 2e-4, 1e-4])
    grad = LOG_VARIANCE_RATIO.gradient(nu)
    for i in range(4):
        h = np.zeros(4)
        h[i] = 1e-7 * max(abs(nu[i]), 1e-4)
        fd = (LOG_VARIANCE_RATIO.value(nu + h) - LOG_VARIANCE_RATIO.value(nu - h)) / (2 * h[i])
        assert grad[i] == pytest.approx(fd, rel=1e-6)


def test_hac_se_hand_formula_without_lags():
    rng = np.random.default_rng(11)
    r = 0.01 * rng.standard_normal((30, 2))
    res = variance_test(r[:, 0], r[:, 1], block_size=1, n_boot=9, seed=0,
                        hac_options={"prewhiten": False, "bandwidth": 1.0})
    y = LOG_VARIANCE_RATIO.transform(r)
    m = y.mean(axis=0)
    gv = (y - m) @ LOG_VARIANCE_RATIO.gradient(m)
    t = 30
    assert res.se_hac == pytest.approx(np.sqrt(np.mean(gv**2) * t / (t - 4) / t), rel=1e-12)


def test_iid_normal_se_matches_theory():
    # Var(log s1^2 - log s2^2) ~ 4 (1 - rho^2) / T for iid bivariate normal
    t, rho = 20000, 0.5
    z = np.random.default_rng(12).standard_normal((t, 2))
    r = 0.01 * np.column_stack([z[:, 0], rho * z[:, 0] + np.sqrt(1 - rho**2) * z[:, 1]])
    res = variance_test(r[:, 0], r[:, 1], block_size=1, n_boot=99, seed=1)
    assert res.se_hac == pytest.approx(np.sqrt(4 * (1 - rho**2) / t), rel=0.07)


def test_exact_null_and_strong_alternative():
    r = 0.01 * np.random.default_rng(13).standard_normal(500)
    # same values in reverse order: equal sample variances, non-degenerate dependence
    null = variance_test(r, r[::-1], block_size=2, n_boot=199, seed=2)
    assert abs(null.estimate) < 1e-12
    assert null.p_boot >= 0.99 and null.p_hac > 0.99
    alt = variance_test(r, 2 * r + 0.001 * np.random.default_rng(14).standard_normal(500), block_size=2,
                        n_boot=199, seed=2)
    assert alt.estimate < -1.0
    assert alt.p_boot == pytest.approx(1 / 200)
    assert alt.ci_high < 0


def test_null_p_values_roughly_uniform():
    rng = np.random.default_rng(15)
    p = []
    for i in range(60):
        z = rng.standard_normal((400, 2))
        p.append(variance_test(z[:, 0], 0.3 * z[:, 0] + np.sqrt(0.91) * z[:, 1], block_size=1, n_boot=199,
                               seed=i).p_boot)
    p = np.array(p)
    assert 0.35 < p.mean() < 0.65
    assert np.mean(p <= 0.05) <= 0.15


def test_determinism_and_fields():
    r = 0.01 * np.random.default_rng(16).standard_normal((300, 2))
    a = variance_test(r[:, 0], r[:, 1], block_size=4, n_boot=299, seed=7)
    b = variance_test(r[:, 0], r[:, 1], block_size=4, n_boot=299, seed=7)
    c = variance_test(r[:, 0], r[:, 1], block_size=4, n_boot=299, seed=8)
    assert asdict(a) == asdict(b)
    assert (a.ci_low, a.p_boot) != (c.ci_low, c.p_boot)
    d = a.as_dict()
    for key in ("estimate", "se_hac", "p_hac", "p_boot", "ci_low", "ci_high", "block_size", "n_boot", "seed",
                "var1", "var2"):
        assert key in d
    assert d["var1"] == pytest.approx(np.var(r[:, 0], ddof=1))
    assert a.ci_low < a.estimate < a.ci_high
