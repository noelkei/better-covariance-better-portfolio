"""Checks of the circular block bootstrap engine against a naive implementation."""

import numpy as np
import pytest

from robust_portfolio.inference.bootstrap import (CHUNK, LOG_SECOND_MOMENT_RATIO, LOG_VARIANCE_RATIO,
                                                  block_sums, bootstrap_draws, bootstrap_t_quantile,
                                                  circular_block_indices)


def test_circular_indices_wrap():
    idx = circular_block_indices(10, 4, np.array([8, 0]))
    np.testing.assert_array_equal(idx, [8, 9, 0, 1, 0, 1, 2, 3])
    np.testing.assert_array_equal(circular_block_indices(5, 1, np.array([4, 2])), [4, 2])


def test_block_sums_wrap():
    y = np.arange(6.0)[:, None]
    np.testing.assert_array_equal(block_sums(y, 3)[:, 0], [3, 6, 9, 12, 9, 6])


def _naive(y, functional, b, starts):
    """Ledoit-Wolf (2008) bootstrap SE written out literally for one draw."""
    rows = y[circular_block_indices(y.shape[0], b, starts)]
    l = starts.size
    m = rows.mean(axis=0)
    g = functional.gradient(m)
    psi = np.zeros((y.shape[1], y.shape[1]))
    for j in range(l):
        zeta = b**-0.5 * (rows[j * b:(j + 1) * b] - m).sum(axis=0)
        psi += np.outer(zeta, zeta)
    psi /= l
    return float(functional.value(m)), float(np.sqrt(g @ psi @ g / (l * b)))


@pytest.mark.parametrize("b", [1, 3, 7])
def test_vectorised_draws_match_naive(b):
    rng = np.random.default_rng(5)
    r = 0.01 * rng.standard_normal((103, 2))
    y = LOG_VARIANCE_RATIO.transform(r)
    n_boot = CHUNK + 3  # crosses a chunk boundary
    theta, se = bootstrap_draws(y, LOG_VARIANCE_RATIO, b, n_boot, np.random.default_rng(9))
    # replay the starting points with the same generator and chunking
    gen = np.random.default_rng(9)
    starts = np.concatenate([gen.integers(0, 103, size=(CHUNK, 103 // b)), gen.integers(0, 103, size=(3, 103 // b))])
    for i in (0, CHUNK - 1, CHUNK, n_boot - 1):
        t_naive, se_naive = _naive(y, LOG_VARIANCE_RATIO, b, starts[i])
        assert theta[i] == pytest.approx(t_naive, rel=1e-10, abs=1e-12)
        assert se[i] == pytest.approx(se_naive, rel=1e-9)


def test_ell_draws_match_naive():
    rng = np.random.default_rng(6)
    v = np.exp(rng.standard_normal(60))
    y = np.column_stack([v * rng.standard_normal(60) ** 2, v])
    theta, se = bootstrap_draws(y, LOG_SECOND_MOMENT_RATIO, 4, 5, np.random.default_rng(2))
    starts = np.random.default_rng(2).integers(0, 60, size=(5, 15))
    for i in range(5):
        t_naive, se_naive = _naive(y, LOG_SECOND_MOMENT_RATIO, 4, starts[i])
        assert theta[i] == pytest.approx(t_naive, rel=1e-12)
        assert se[i] == pytest.approx(se_naive, rel=1e-10)


def test_quantile_order_statistic():
    d = np.arange(1.0, 5000.0)  # M = 4999 -> 4750th order statistic
    assert bootstrap_t_quantile(d, 0.95) == 4750.0
    assert bootstrap_t_quantile(np.arange(1.0, 500.0), 0.95) == 475.0


def test_too_few_blocks():
    with pytest.raises(ValueError):
        bootstrap_draws(np.ones((5, 1)), LOG_SECOND_MOMENT_RATIO, 3, 2, np.random.default_rng(0))
