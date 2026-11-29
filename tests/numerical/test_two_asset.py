"""Independent checks for the two-asset learning fixture."""

import numpy as np
import pytest
from scipy.optimize import minimize_scalar

from robust_portfolio.covariance.sample import sample_covariance
from robust_portfolio.optimization.two_asset import two_asset_gmv, two_asset_variance


def test_sample_covariance_hand_calculation_and_n_normalization():
    returns = np.array([[1.0, 0.0], [-1.0, 1.0], [0.0, -1.0]])
    expected = np.array([[2.0, -1.0], [-1.0, 2.0]]) / 3
    np.testing.assert_allclose(sample_covariance(returns), expected, atol=1e-15)
    np.testing.assert_allclose(
        sample_covariance(returns), np.cov(returns, rowvar=False, bias=True)
    )
    assert not np.allclose(sample_covariance(returns), np.cov(returns, rowvar=False))


def test_sample_covariance_preserves_singular_estimate():
    returns = np.array([[0.0, 0.0], [1.0, 2.0], [2.0, 4.0]])
    estimate = sample_covariance(returns)
    assert np.linalg.matrix_rank(estimate) == 1
    np.testing.assert_allclose(estimate, np.array([[2 / 3, 4 / 3], [4 / 3, 8 / 3]]))


@pytest.mark.parametrize("returns", [[[1.0, 2.0]], [[1.0], [2.0]], [[np.nan, 0], [1, 2]]])
def test_sample_covariance_rejects_invalid_input(returns):
    with pytest.raises(ValueError):
        sample_covariance(returns)


def test_wrong_estimate_raises_true_decision_loss():
    truth = np.diag([4.0, 1.0])
    mistaken = np.diag([1.0, 4.0])
    oracle = two_asset_gmv(truth)
    estimated = two_asset_gmv(mistaken)
    np.testing.assert_allclose(oracle, [0.2, 0.8])
    np.testing.assert_allclose(estimated, [0.8, 0.2])
    assert two_asset_variance(oracle, truth) == pytest.approx(0.8)
    assert two_asset_variance(estimated, truth) == pytest.approx(2.6)
    assert two_asset_variance([0.5, 0.5], truth) == pytest.approx(1.25)
    assert two_asset_variance(estimated, truth) / two_asset_variance(oracle, truth) - 1 == pytest.approx(2.25)


@pytest.mark.parametrize(
    "matrix",
    [
        np.diag([4.0, 1.0]),
        np.array([[4.0, 1.2], [1.2, 1.0]]),
        np.array([[1.0, 1.2], [1.2, 4.0]]),
        np.array([[2.0, -0.4], [-0.4, 3.0]]),
    ],
)
def test_long_only_formula_matches_independent_scalar_optimizer(matrix):
    weights = two_asset_gmv(matrix)
    result = minimize_scalar(
        lambda w: np.array([w, 1 - w]) @ matrix @ np.array([w, 1 - w]),
        bounds=(0, 1),
        method="bounded",
        options={"xatol": 1e-12},
    )
    assert result.success
    assert weights[0] == pytest.approx(result.x, abs=1e-5)
    assert two_asset_variance(weights, matrix) <= result.fun + 1e-10


def test_boundary_and_unrestricted_short_position():
    matrix = np.array([[4.0, 1.2], [1.2, 1.0]])
    np.testing.assert_allclose(two_asset_gmv(matrix), [0.0, 1.0])
    np.testing.assert_allclose(two_asset_gmv(matrix, long_only=False), [-1 / 13, 14 / 13])


@pytest.mark.parametrize(
    "matrix",
    [
        [[1.0, 2.0], [0.0, 1.0]],
        [[1.0, 1.0], [1.0, 1.0]],
        [[1.0, 2.0], [2.0, 1.0]],
    ],
)
def test_invalid_covariance_is_not_repaired(matrix):
    with pytest.raises(ValueError):
        two_asset_gmv(matrix)
