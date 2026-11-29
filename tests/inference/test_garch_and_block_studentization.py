"""GARCH(1,1) QML fit, GARCH-based calibration and consistent block studentization."""

import numpy as np
import pytest

from robust_portfolio.inference.block_calibration import (calibrate_calibration_test_garch,
                                                          calibrate_variance_test_garch)
from robust_portfolio.inference.bootstrap import LOG_VARIANCE_RATIO, block_standard_error
from robust_portfolio.inference.garch import (fit_garch11, garch11_variance, simulate_garch11_paths,
                                              standardize_rows)
from robust_portfolio.inference.variance_test import variance_test


def _garch(n, seed, omega=2e-6, alpha=0.08, beta=0.9, rho=0.8, m=2):
    rng = np.random.default_rng(seed)
    z = rng.standard_normal((n + 500, m))
    if m == 2:
        z[:, 1] = rho * z[:, 0] + np.sqrt(1 - rho**2) * z[:, 1]
    h = np.full(m, omega / (1 - alpha - beta))
    r = np.empty_like(z)
    hs = np.empty_like(z)
    for t in range(z.shape[0]):
        if t:
            h = omega + alpha * r[t - 1] ** 2 + beta * h
        hs[t], r[t] = h, np.sqrt(h) * z[t]
    return r[500:], hs[500:]


def test_variance_filter_matches_loop():
    e = np.random.default_rng(0).standard_normal(50)
    h = garch11_variance(e, 0.1, 0.2, 0.7, 1.5)
    ref = [1.5]
    for t in range(1, 50):
        ref.append(0.1 + 0.2 * e[t - 1] ** 2 + 0.7 * ref[-1])
    np.testing.assert_allclose(h, ref, rtol=1e-12)


def test_qml_recovers_parameters():
    r, _ = _garch(8000, 1, m=1)
    fit = fit_garch11(r[:, 0])
    assert fit.converged
    assert fit.alpha == pytest.approx(0.08, abs=0.02)
    assert fit.beta == pytest.approx(0.90, abs=0.03)
    assert fit.unconditional_variance == pytest.approx(1e-4, rel=0.25)
    np.testing.assert_allclose(fit.standardized_residuals, (r[:, 0] - fit.mu) / np.sqrt(fit.conditional_variance))


def test_standardize_rows():
    z = standardize_rows(np.random.default_rng(2).standard_normal((100, 2)) * [1, 3] + 1)
    np.testing.assert_allclose(z.mean(axis=0), 0, atol=1e-14)
    np.testing.assert_allclose(np.mean(z**2, axis=0), 1, rtol=1e-12)


def test_pseudo_series_true_delta():
    r, _ = _garch(3000, 3)
    fits = [fit_garch11(r[:, 0]), fit_garch11(1.2 * r[:, 1])]
    z = standardize_rows(np.column_stack([f.standardized_residuals for f in fits]))
    pr, ph, _ = simulate_garch11_paths(fits, z, 40, 5000, 500, np.random.default_rng(4))
    true = np.log(fits[0].unconditional_variance) - np.log(fits[1].unconditional_variance)
    pooled = pr.reshape(-1, 2)
    assert np.log(pooled[:, 0].var() / pooled[:, 1].var()) == pytest.approx(true, abs=0.03)
    # cross-correlation of innovations is kept
    zc = np.corrcoef(z.T)[0, 1]
    pz = (pr - [f.mu for f in fits]) / np.sqrt(ph)
    assert np.corrcoef(pz.reshape(-1, 2).T)[0, 1] == pytest.approx(zc, abs=0.01)


def test_block_standard_error_hand_and_b1():
    rng = np.random.default_rng(5)
    r = 0.01 * rng.standard_normal((23, 2))
    y = LOG_VARIANCE_RATIO.transform(r)
    g = LOG_VARIANCE_RATIO.gradient(y.mean(axis=0))
    b, l = 5, 4
    used = y[:20] - y[:20].mean(axis=0)
    zeta = [b**-0.5 * used[j * b:(j + 1) * b].sum(axis=0) for j in range(l)]
    psi = sum(np.outer(z, z) for z in zeta) / l
    assert block_standard_error(y, LOG_VARIANCE_RATIO, b) == pytest.approx(np.sqrt(g @ psi @ g / 20), rel=1e-12)
    # b = 1: the iid delta-method SE (no small-sample factor)
    yc = y - y.mean(axis=0)
    assert block_standard_error(y, LOG_VARIANCE_RATIO, 1) == pytest.approx(np.sqrt(np.mean((yc @ g) ** 2) / 23))


def test_block_studentization_option():
    r, _ = _garch(2000, 6)
    a = variance_test(r[:, 0], r[:, 1], block_size=20, n_boot=199, seed=1, studentization="block")
    h = variance_test(r[:, 0], r[:, 1], block_size=20, n_boot=199, seed=1)
    assert a.studentization == "block" and h.studentization == "hac"
    assert a.se_hac == h.se_hac and a.p_hac == h.p_hac and a.se_block == h.se_block
    assert a.ci_high - a.estimate == pytest.approx(a.extra["bootstrap_t_quantile"] * a.se_block)
    with pytest.raises(ValueError):
        variance_test(r[:, 0], r[:, 1], block_size=20, n_boot=9, seed=1, studentization="other")


def test_garch_calibrations_smoke():
    r, h = _garch(2000, 7)
    out = calibrate_variance_test_garch(r[:, 0], r[:, 1], seed=1, n_pseudo=20, n_boot=49)
    assert out.candidates == (1, 2, 4, 6, 8, 10, 15, 20, 30, 50, 75, 100)  # b <= T/20 = 100
    assert set(out.coverage) == set(out.candidates) and out.chosen_block_size in out.candidates
    f = out.fits
    assert out.true_value == pytest.approx(np.log(f[0]["unconditional_variance"] / f[1]["unconditional_variance"]))
    again = calibrate_variance_test_garch(r[:, 0], r[:, 1], seed=1, n_pseudo=20, n_boot=49)
    assert again.coverage == out.coverage
    short = calibrate_variance_test_garch(r[:500, 0], r[:500, 1], seed=1, n_pseudo=5, n_boot=19)
    assert max(short.candidates) <= 25
    ell = calibrate_calibration_test_garch(r[:, 0], h[:, 0], seed=2, n_pseudo=20, n_boot=49)
    fit = ell.fits[0]
    q = h[:, 0] / fit_garch11(r[:, 0]).conditional_variance
    s2 = fit["unconditional_variance"]
    assert ell.true_value == pytest.approx(np.log(fit["mu"] ** 2 + s2) - np.log(q.mean() * s2))
