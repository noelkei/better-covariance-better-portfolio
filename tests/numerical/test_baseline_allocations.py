"""Independent fixtures for the baseline estimators and constrained allocations."""

import cvxpy as cp
import numpy as np
import pytest

from robust_portfolio.covariance.ledoit_wolf import ledoit_wolf_covariance
from robust_portfolio.covariance.sample import fit_sample_covariance
from robust_portfolio.optimization.allocation import constrained_gmv, equal_weight
from robust_portfolio.optimization.two_asset import two_asset_gmv


def test_ledoit_wolf_reconstructs_nontrivial_shrinkage_from_hand_moments():
    x = np.array([[1, 2], [2, 0], [3, 1], [4, 2], [9, 5], [8, 4]], dtype=float)
    # S from centered products divided by six; beta is the sum of squared
    # deviations of each centered outer product from S, divided by six squared.
    sample = np.array([[107 / 12, 9 / 2], [9 / 2, 26 / 9]])
    target = 425 / 72
    beta, distance = 13777 / 972, 152065 / 2592
    delta = beta / distance
    expected = (1 - delta) * sample + delta * target * np.eye(2)
    result = ledoit_wolf_covariance(x)
    assert result.normalization == "1/n"
    assert result.n_observations == 6
    assert result.shrinkage == pytest.approx(110216 / 456195)
    assert result.target_variance == pytest.approx(target)
    np.testing.assert_allclose(result.location, [9 / 2, 7 / 3])
    np.testing.assert_allclose(result.covariance, expected, rtol=1e-13)
    shifted_reversed = ledoit_wolf_covariance(x[:, ::-1] + [71, -92])
    np.testing.assert_allclose(shifted_reversed.covariance, expected[::-1, ::-1], rtol=1e-13)


def test_equal_weight_has_unit_budget_including_one_asset():
    for n in [1, 3, 17]:
        result = equal_weight(n)
        assert result.shape == (n,)
        assert result.sum() == pytest.approx(1.0)
        np.testing.assert_array_equal(result, np.repeat(1 / n, n))
    with pytest.raises(ValueError):
        equal_weight(0)


def test_sample_diagnostics_preserve_rank_deficiency_without_repair():
    result = fit_sample_covariance([[0, 0], [1, 2], [2, 4]])
    np.testing.assert_allclose(result.location, [1, 2])
    np.testing.assert_allclose(result.spectrum, [0, 10 / 3], atol=1e-14)
    assert result.rank == 1 and np.isinf(result.condition_number)
    assert not result.repair_log


@pytest.mark.parametrize("matrix", [np.diag([4., 1.]), np.array([[4., 1.2], [1.2, 1.]])])
def test_gmv_matches_two_asset_interior_and_boundary(matrix):
    result = constrained_gmv(matrix)
    assert result.status == "optimal"
    np.testing.assert_allclose(result.weights, two_asset_gmv(matrix), atol=1e-8)
    assert result.variance == pytest.approx(two_asset_gmv(matrix) @ matrix @ two_asset_gmv(matrix))
    assert result.primal_residual <= 1e-7
    assert result.stationarity_residual <= 1e-7
    assert result.complementarity_residual <= 1e-7
    assert result.dual_violation <= 1e-7


def test_gmv_inverse_variances_and_capped_boundary_in_original_units():
    matrix = np.diag([1.0, 4.0, 9.0])
    c1 = constrained_gmv(matrix)
    c2 = constrained_gmv(1e-6 * matrix, upper=2 / 3)
    np.testing.assert_allclose(c1.weights, np.array([36, 9, 4]) / 49, atol=1e-8)
    np.testing.assert_allclose(c2.weights, [2 / 3, 3 / 13, 4 / 39], atol=1e-8)
    assert c2.variance == pytest.approx(1e-6 * (4 / 9 + 4 / 13))
    assert c2.objective_scale == pytest.approx(1e-6 * 14 / 3)


def test_capped_correlated_gmv_is_no_worse_than_dense_feasible_grid():
    matrix = np.array([[1., .3, .2], [.3, 4., .5], [.2, .5, 9.]])
    cap = np.array([.55, .7, .2])
    result = constrained_gmv(matrix, upper=cap)
    a, b = np.meshgrid(np.arange(201) / 200, np.arange(201) / 200)
    grid = np.column_stack([a.ravel(), b.ravel(), (1 - a - b).ravel()])
    feasible = grid[(grid >= -1e-13).all(axis=1) & (grid <= cap + 1e-13).all(axis=1)]
    grid_variances = np.einsum("ij,jk,ik->i", feasible, matrix, feasible)
    assert result.status == "optimal"
    assert result.primal_residual <= 1e-7
    assert 0 <= grid_variances.min() - result.variance <= 0.0003
    perm = [2, 0, 1]
    reordered = constrained_gmv(matrix[np.ix_(perm, perm)], upper=cap[perm])
    np.testing.assert_allclose(reordered.weights, result.weights[perm], atol=1e-8)


@pytest.mark.parametrize("matrix,variance", [(np.ones((3, 3)), 1.0), (np.zeros((3, 3)), 0.0)])
def test_singular_covariance_uses_original_nonunique_objective(matrix, variance):
    result = constrained_gmv(matrix)
    assert result.status == "optimal"
    assert result.variance == pytest.approx(variance)
    assert result.primal_residual <= 1e-7
    assert result.scaled_min_eigenvalue <= 1e-14


def test_rejects_infeasible_caps_material_indefiniteness_and_asymmetry():
    with pytest.raises(ValueError, match="infeasible"):
        constrained_gmv(np.eye(3), upper=.3)
    with pytest.raises(ValueError, match="indefinite"):
        constrained_gmv([[1, 2], [2, 1]])
    with pytest.raises(ValueError, match="symmetric"):
        constrained_gmv([[1, .1], [.1001, 1]])


def test_solver_failure_has_no_fallback_weights(monkeypatch):
    def fail(*_args, **_kwargs):
        raise cp.error.SolverError("fixture failure")

    monkeypatch.setattr(cp.Problem, "solve", fail)
    result = constrained_gmv(np.eye(3))
    assert result.status == "solver_error"
    assert result.weights is None and result.variance is None
    assert "fixture failure" in result.message
