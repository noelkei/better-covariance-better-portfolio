"""R5 calibration statistic, QLIKE and paired QLIKE differences."""

import numpy as np
import pytest

from robust_portfolio.inference.calibration_test import (calibration_ratio, calibration_ratio_test, qlike,
                                                         qlike_difference_test, qlike_losses)


def test_ell_zero_when_sums_match():
    rng = np.random.default_rng(20)
    r = rng.standard_normal(200)
    v = np.exp(rng.standard_normal(200))
    v *= np.sum(r**2) / np.sum(v)
    assert abs(calibration_ratio(r, v)) < 1e-14
    res = calibration_ratio_test(r, v, block_size=2, n_boot=99, seed=0)
    assert abs(res.estimate) < 1e-14 and res.p_boot == 1.0


def test_ell_hand_value_and_se_without_lags():
    r = np.array([0.01, -0.02, 0.015, 0.0, 0.03, -0.01])
    v = np.array([1e-4, 2e-4, 1.5e-4, 1e-4, 3e-4, 2e-4])
    assert calibration_ratio(r, v) == pytest.approx(np.log(np.sum(r**2) / np.sum(v)), rel=1e-12)
    res = calibration_ratio_test(r, v, block_size=1, n_boot=9, seed=0,
                                 hac_options={"prewhiten": False, "bandwidth": 1.0})
    m1, m2 = np.mean(r**2), np.mean(v)
    gv = (r**2 - m1) / m1 - (v - m2) / m2
    t = 6
    assert res.se_hac == pytest.approx(np.sqrt(np.mean(gv**2) * t / (t - 2) / t), rel=1e-12)


def test_ell_iid_se_matches_theory():
    # r = sqrt(v) z, vhat = v iid: T Var(ell) -> 2 E[v^2] / E[v]^2
    t = 20000
    rng = np.random.default_rng(21)
    v = 1e-4 * np.exp(0.5 * rng.standard_normal(t))
    r = np.sqrt(v) * rng.standard_normal(t)
    res = calibration_ratio_test(r, v, block_size=1, n_boot=99, seed=1)
    assert res.se_hac == pytest.approx(np.sqrt(2 * np.exp(0.25) / t), rel=0.08)


def test_ell_detects_underprediction():
    rng = np.random.default_rng(22)
    v = 1e-4 * np.exp(0.3 * rng.standard_normal(3000))
    r = np.sqrt(1.5 * v) * rng.standard_normal(3000)
    res = calibration_ratio_test(r, v, block_size=4, n_boot=199, seed=2)
    assert res.estimate > 0.2 and res.p_boot == pytest.approx(1 / 200) and res.ci_low > 0


def test_qlike_hand_values():
    np.testing.assert_allclose(qlike_losses([1.0, 0.0], [1.0, np.e]), [1.0, 1.0])
    assert qlike([1.0, 0.0], [1.0, np.e]) == pytest.approx(1.0)
    with pytest.raises(ValueError):
        qlike([1.0], [0.0])


def test_qlike_difference_sign_and_degenerate_case():
    rng = np.random.default_rng(23)
    v = 1e-4 * np.exp(0.3 * rng.standard_normal(3000))
    r = np.sqrt(v) * rng.standard_normal(3000)
    res = qlike_difference_test(r, 2 * v, v, block_size=4, n_boot=199, seed=3)
    assert res.estimate == pytest.approx(qlike(r, 2 * v) - qlike(r, v), rel=1e-12)
    assert res.estimate > 0 and res.p_boot < 0.01
    with pytest.raises(ValueError):
        qlike_difference_test(r, v, v, block_size=4, n_boot=9, seed=3)
