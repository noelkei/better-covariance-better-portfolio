import numpy as np
import pytest

from robust_portfolio.simulation.population import make_population
from robust_portfolio.simulation.study_a import CONSTRAINTS, METHODS, oracles, run_replication
from robust_portfolio.simulation import study_a_supplement as sup

U = CONSTRAINTS.index("U")
EQUIVARIANT = ("S", "LW", "QIS", "ORC")


@pytest.fixture(scope="module")
def a3():
    pop = make_population("A3", 12)
    return pop, oracles(pop.covariance)


def test_evaluate_sample_reproduces_run_replication(a3):
    pop, orc = a3
    for rep in range(3):
        a = run_replication(pop, 40, rep, 99, orc)
        b = sup.rotation_replication(pop, None, 40, rep, 99, orc)
        for key in a:
            np.testing.assert_array_equal(a[key], b[key])


@pytest.mark.parametrize("fix_ones", [True, False])
def test_haar_matrix_is_orthogonal_and_reproducible(fix_ones):
    q = sup.haar_orthogonal(12, fix_ones=fix_ones)
    np.testing.assert_allclose(q @ q.T, np.eye(12), atol=1e-12)
    np.testing.assert_array_equal(q, sup.haar_orthogonal(12, fix_ones=fix_ones))
    assert np.allclose(q @ np.ones(12), np.ones(12), atol=1e-12) == fix_ones


def test_rotation_equivariant_estimators_have_identical_decision_loss(a3):
    """Under Q with Q1 = 1, S, LW, QIS and ORC give the same U decision loss and
    Frobenius error on every rotated draw (so the same law); SPEC does not."""
    pop, orc = a3
    q = sup.haar_orthogonal(12, fix_ones=True)
    rot = sup.rotate_population(pop, q, "A3R")
    orc_r = oracles(rot.covariance)
    assert orc_r.variance["U"] == pytest.approx(orc.variance["U"], rel=1e-12)
    spec_diff = []
    for rep in range(8):
        a = sup.rotation_replication(pop, None, 40, rep, 99, orc)
        b = sup.rotation_replication(pop, q, 40, rep, 99, orc_r)
        for m in EQUIVARIANT:
            i = METHODS.index(m)
            assert b["dl"][i, U] == pytest.approx(a["dl"][i, U], rel=1e-7, abs=1e-10)
            assert b["frob"][i] == pytest.approx(a["frob"][i], rel=1e-9)
            assert b["mvl"][i] == pytest.approx(a["mvl"][i], rel=1e-7, abs=1e-10)
        spec_diff.append(abs(b["dl"][METHODS.index("SPEC"), U] - a["dl"][METHODS.index("SPEC"), U]))
    assert max(spec_diff) > 1e-4                      # SPEC is not rotation-equivariant


def test_unrestricted_haar_keeps_frobenius_but_not_budget_problem(a3):
    pop, orc = a3
    q = sup.haar_orthogonal(12, fix_ones=False)
    rot = sup.rotate_population(pop, q, "A3H")
    a = sup.rotation_replication(pop, None, 40, 0, 99, orc)
    b = sup.rotation_replication(pop, q, 40, 0, 99, oracles(rot.covariance))
    for m in EQUIVARIANT:
        assert b["frob"][METHODS.index(m)] == pytest.approx(a["frob"][METHODS.index(m)], rel=1e-9)


def test_a6_volatility_has_unit_mean_and_target_unconditional_covariance(a3):
    pop, _ = a3
    sigma = pop.covariance
    w = np.full(12, 1 / 12)
    h_means, ew_var, pooled = [], [], np.zeros((12, 12))
    reps, n = 300, 504
    for rep in range(reps):
        x, fut, h_next, hbar, h = sup.a6_path(sigma, n, rep, 7)
        h_means.append(h.mean())
        ew_var.append(np.mean((x @ w) ** 2))
        pooled += x.T @ x / n / reps
        assert hbar == pytest.approx(np.mean(1 + 0.98 ** np.arange(21) * (h_next - 1)))
    h_means, ew_var = np.array(h_means), np.array(ew_var)
    mcse = h_means.std(ddof=1) / np.sqrt(reps)
    assert abs(h_means.mean() - 1) < 3.5 * mcse
    target = float(w @ sigma @ w)
    assert abs(ew_var.mean() - target) < 3.5 * ew_var.std(ddof=1) / np.sqrt(reps)
    assert np.linalg.norm(pooled - sigma) / np.linalg.norm(sigma) < 0.05
    assert h_means.std() > 0.05                       # volatility does move


def test_a6_control_shares_z_draws(a3):
    pop, _ = a3
    x1, f1, *_rest1, h = sup.a6_path(pop.covariance, 63, 0, 7)
    x0, f0, h0_next, _, h0 = sup.a6_path(pop.covariance, 63, 0, 7, 0.0, 0.0)
    assert np.all(h0 == 1.0) and h0_next == 1.0
    np.testing.assert_allclose(x1, x0 * np.sqrt(h)[:, None], rtol=1e-12)


def test_a6_replication_fields(a3):
    pop, orc = a3
    r = sup.a6_replication(pop, 63, 0, 7, orc)
    assert r["rv"].shape == (len(METHODS), len(CONSTRAINTS))
    assert np.isfinite(r["rv"][METHODS.index("LW"), U]) and r["h_next"] > 0


def test_p200_short_window_marks_sample_not_defined():
    pop = make_population("A3", 200)
    orc = oracles(pop.covariance)
    r = sup.rotation_replication(pop, None, 126, 0, 99, orc, sup.PN_METHODS)
    s = METHODS.index("S")
    assert np.isnan(r["dl"][s]).all() and not r["fail"][s].any() and np.isnan(r["sc_pred"])
    for m in sup.PN_METHODS:
        assert np.isfinite(r["dl"][METHODS.index(m)]).all()
    assert np.isnan(r["dl"][METHODS.index("ORC")]).all()
