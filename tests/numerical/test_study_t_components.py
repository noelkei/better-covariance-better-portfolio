"""Study T components: QIS, rotation-equivariant oracle, budget-only GMV, kappa, MV loss."""

import numpy as np
import pytest

from robust_portfolio.covariance.oracle import rotation_equivariant_oracle
from robust_portfolio.covariance.qis import qis_covariance, qis_shrunk_eigenvalues
from robust_portfolio.metrics import gmv_variance, kappa, mv_loss
from robust_portfolio.optimization.budget import budget_gmv


def _transcribed_official_qis(Y):
    """Independent loop-by-loop transcription of the official QIS.py
    (pald22/covShrinkage f33ae8c, read 2026-11-14; not executed), written
    with explicit loops so it shares no vectorized code with the package."""
    N, p = Y.shape
    Y = Y - Y.mean(axis=0)
    n = N - 1
    c = p / n
    sample = Y.T @ Y / n
    sample = (sample + sample.T) / 2
    lam, u = np.linalg.eigh(sample)
    lam = lam.clip(min=0)
    h = (min(c ** 2, 1 / c ** 2) ** 0.35) / p ** 0.35
    inv = [1 / x for x in lam[max(1, p - n + 1) - 1:p]]
    m = len(inv)
    theta, htheta = [], []
    for i in range(m):
        t = ht = 0.0
        for j in range(m):
            d = inv[j] - inv[i]
            den = d * d + inv[j] * inv[j] * h * h
            t += inv[j] * d / den
            ht += inv[j] * inv[j] * h / den
        theta.append(t / m)
        htheta.append(ht / m)
    a2 = [theta[i] ** 2 + htheta[i] ** 2 for i in range(m)]
    if p <= n:
        delta = [1 / ((1 - c) ** 2 * inv[i] + 2 * c * (1 - c) * inv[i] * theta[i] + c ** 2 * inv[i] * a2[i])
                 for i in range(m)]
    else:
        delta0 = 1 / ((c - 1) * (sum(inv) / m))
        delta = [delta0] * (p - n) + [1 / (inv[i] * a2[i]) for i in range(m)]
    delta = np.array(delta) * (lam.sum() / sum(delta))
    return u @ np.diag(delta) @ u.T


def _draw(N, p, seed, factor=True):
    rng = np.random.default_rng(seed)
    if factor:
        a = rng.standard_normal((p, 3))
        sigma = a @ a.T + np.diag(rng.uniform(0.5, 2.0, p))
    else:
        sigma = np.eye(p)
    x = rng.standard_normal((N, p)) @ np.linalg.cholesky(sigma).T + rng.standard_normal(p)
    return x, sigma


@pytest.mark.parametrize("N,p", [(20, 5), (127, 49), (253, 49), (64, 200), (505, 120), (40, 49)])
def test_qis_matches_transcription_of_official_code(N, p):
    x, _ = _draw(N, p, seed=N * 1000 + p)
    np.testing.assert_allclose(qis_covariance(x).covariance, _transcribed_official_qis(x),
                               rtol=1e-10, atol=1e-12)


def test_qis_preserves_trace_and_is_rotation_and_scale_equivariant():
    x, _ = _draw(127, 49, seed=1)
    est = qis_covariance(x).covariance
    xc = x - x.mean(axis=0)
    assert np.trace(est) == pytest.approx(np.trace(xc.T @ xc / 126), rel=1e-12)
    q, _ = np.linalg.qr(np.random.default_rng(2).standard_normal((49, 49)))
    np.testing.assert_allclose(qis_covariance(x @ q).covariance, q.T @ est @ q, rtol=1e-8, atol=1e-10)
    np.testing.assert_allclose(qis_covariance(3.0 * x).covariance, 9.0 * est, rtol=1e-10)


def test_qis_null_directions_share_one_eigenvalue_when_p_exceeds_n():
    x, _ = _draw(64, 200, seed=3)
    eig = np.linalg.eigvalsh(qis_covariance(x).covariance)
    assert eig[0] > 0
    # The p - n null directions (n = N - 1) share delta0, which need not be the smallest value.
    values, counts = np.unique(np.round(eig / eig.max(), 9), return_counts=True)
    assert counts.max() == 200 - 63


def test_qis_beats_sample_in_frobenius_on_identity_truth():
    x, sigma = _draw(126, 49, seed=4, factor=False)
    xc = x - x.mean(axis=0)
    s = xc.T @ xc / 125
    assert np.linalg.norm(qis_covariance(x).covariance - sigma) < 0.6 * np.linalg.norm(s - sigma)


def test_qis_rejects_degenerate_nonnull_eigenvalue():
    with pytest.raises(FloatingPointError):
        qis_shrunk_eigenvalues(np.array([0.0, 1.0, 2.0]), 3, 10)


def test_oracle_eigenvalues_are_population_quadratic_forms_and_reach_truth_with_true_vectors():
    x, sigma = _draw(253, 49, seed=5)
    est = rotation_equivariant_oracle(x, sigma).covariance
    xc = x - x.mean(axis=0)
    _, u = np.linalg.eigh(xc.T @ xc / 253)
    np.testing.assert_allclose(np.diag(u.T @ est @ u), np.diag(u.T @ sigma @ u), rtol=1e-10)
    # Frobenius optimality within the rotation-equivariant class.
    for d in (np.linalg.eigvalsh(qis_covariance(x).covariance), np.linalg.eigvalsh(xc.T @ xc / 253)):
        rival = (u * d) @ u.T
        assert np.linalg.norm(est - sigma) <= np.linalg.norm(rival - sigma) + 1e-12


def test_budget_gmv_closed_form_and_singular_rejection():
    sigma = np.array([[2.0, 0.5], [0.5, 1.0]])
    w = budget_gmv(sigma)
    # Two assets: w1 = (s22 - s12) / (s11 + s22 - 2 s12).
    assert w[0] == pytest.approx(0.5 / 2.0)
    assert w @ sigma @ w == pytest.approx(gmv_variance(sigma))
    with pytest.raises(np.linalg.LinAlgError):
        budget_gmv(np.ones((3, 3)))


def test_kappa_reproduces_amendment_a3_values_and_divisor():
    assert [round(kappa(n, 49), 3) for n in (63, 126, 252, 504)] == [21.115, 2.67, 1.536, 1.225]
    assert round(kappa(252, 200), 2) == 23.76 and round(kappa(504, 200), 3) == 2.747
    # kappa = [(n-2)/(n-p-1)] / [(n-p)/n]: T1 over T2 with S divided by n instead of n-1.
    n, p = 126, 49
    t1, t2_n1 = (n - 2) / (n - p - 1), (n - p) / (n - 1)
    assert kappa(n, p) == pytest.approx(t1 / (t2_n1 * (n - 1) / n))
    with pytest.raises(ValueError):
        kappa(50, 49)


def test_mv_loss_is_zero_for_proportional_matrices_and_positive_otherwise():
    _, sigma = _draw(10, 6, seed=6)
    assert mv_loss(3.0 * sigma, sigma) == pytest.approx(0.0, abs=1e-12)
    assert mv_loss(np.diag(np.diag(sigma)), sigma) > 0
