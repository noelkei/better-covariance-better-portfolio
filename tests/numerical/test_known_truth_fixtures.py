"""Known-truth checks; no replication study or market outcome is produced."""

import numpy as np
import pytest

from robust_portfolio.covariance.ledoit_wolf import ledoit_wolf_covariance
from robust_portfolio.covariance.sample import fit_sample_covariance
from robust_portfolio.covariance.spectral import spectral_covariance
from robust_portfolio.optimization.allocation import constrained_gmv
from robust_portfolio.simulation.population import draw_development_sample, make_population


def test_spectral_reconstruction_against_analytic_two_by_two_block():
    patterns = np.array([[1., 1., 1.], [1., -1., -1.],
                         [-1., 1., -1.], [-1., -1., 1.]])
    x = np.tile(patterns, (16, 1)) @ np.array([[2, 2.4, 0], [0, 1.8, 0], [0, 0, 4.]])
    fit = spectral_covariance(x)
    assert fit.upper_edge == pytest.approx((1 + np.sqrt(3 / 63)) ** 2)
    assert fit.q == 3 / 64 and fit.bulk_count == 2
    np.testing.assert_allclose(fit.raw_correlation_spectrum, [.2, 1., 1.8])
    np.testing.assert_allclose(fit.averaged_spectrum, [.6, .6, 1.8])
    np.testing.assert_allclose(fit.clean_correlation_spectrum, [.5, 1., 1.5])
    assert sum(fit.averaged_spectrum) == pytest.approx(sum(fit.raw_correlation_spectrum))
    np.testing.assert_allclose(fit.covariance, [[4, 3, 0], [3, 9, 0], [0, 0, 16]],
                               atol=1e-13)
    perm = [2, 0, 1]
    reordered = spectral_covariance(x[:, perm])
    np.testing.assert_allclose(reordered.covariance, fit.covariance[np.ix_(perm, perm)],
                               atol=1e-13)


def test_spectral_all_bulk_preserves_marginals_in_wide_singular_case():
    x = np.array([[1, 1, 1, 3 + 1e-11], [0, 1, -1, 0], [-1, -1, 2, -3.]])
    fit = spectral_covariance(x)
    assert fit.bulk_count == 4
    assert np.count_nonzero(abs(fit.raw_correlation_spectrum) < 1e-12) == 2
    np.testing.assert_allclose(fit.covariance, np.diag(x.var(axis=0)), atol=1e-13)
    assert fit.rank == 4


def test_spectral_rejects_constant_column_even_when_mean_rounds():
    with pytest.raises(ValueError, match="nonconstant"):
        spectral_covariance([[.1, 0], [.1, 2], [.1, 3]])


def test_populations_have_known_scale_spectrum_and_a3_a4_share_truth():
    p = 12
    identity, spiked, factor, heavy = (make_population(a, p) for a in ("A1", "A2", "A3", "A4"))
    np.testing.assert_array_equal(identity.covariance, np.eye(p))
    np.testing.assert_allclose(np.linalg.eigvalsh(spiked.covariance),
                               np.array([1.] * (p - 2) + [3., 6.]) / (1 + 7 / p))
    np.testing.assert_array_equal(factor.covariance, heavy.covariance)
    residual = np.linspace(.2, 1., p)
    rng = np.random.default_rng(np.random.SeedSequence(1729, spawn_key=(3, p)))
    b = rng.standard_normal((p, 3)) / np.sqrt(3)
    raw = b @ np.diag([1, .5, .25]) @ b.T + np.diag(residual)
    np.testing.assert_allclose(factor.covariance, raw / np.diag(raw).mean())
    assert np.linalg.eigvalsh(factor.covariance)[0] > 0 and heavy.degrees_of_freedom == 5


def test_development_draws_reproduce_and_t_has_one_variance_corrected_radius():
    pop = make_population("A4", 3)
    x = draw_development_sample(pop, 8, 2)
    np.testing.assert_array_equal(x, draw_development_sample(pop, 8, 2))
    assert not np.array_equal(x, draw_development_sample(pop, 8, 3))
    assert not np.array_equal(x, draw_development_sample(make_population("A3", 3), 8, 2))
    rng = np.random.default_rng(np.random.SeedSequence(20260920, spawn_key=(11, 4, 3, 8, 2)))
    z = rng.standard_normal((8, 3))
    chi = rng.chisquare(5, size=8)
    whitened = np.linalg.solve(np.linalg.cholesky(pop.covariance), x.T).T
    np.testing.assert_allclose(whitened, z * np.sqrt(3 / chi[:, None]), atol=1e-13)


def test_estimators_use_one_training_draw_and_compare_to_matching_oracles():
    pop = make_population("A2", 5)
    draw = draw_development_sample(pop, 9, 0)
    estimates = [f(draw) for f in (fit_sample_covariance, ledoit_wolf_covariance, spectral_covariance)]
    for upper in (None, 2 / 5):
        oracle = constrained_gmv(pop.covariance, upper=upper)
        assert oracle.status == "optimal"
        for fit in estimates:
            assert fit.n_observations == len(draw)
            result = constrained_gmv(fit.covariance, upper=upper)
            assert result.status == "optimal"
            true_variance = result.weights @ pop.covariance @ result.weights
            assert true_variance >= oracle.variance - 1e-8
