import numpy as np
import pytest

from robust_portfolio.metrics import kappa
from robust_portfolio.simulation.population import make_population
from robust_portfolio.simulation.study_a import CONSTRAINTS, METHODS, oracles, run_replication


@pytest.fixture(scope="module")
def setup():
    pop = make_population("A3", 12)
    return pop, oracles(pop.covariance)


def test_decision_loss_nonnegative_and_oracle_is_matched(setup):
    pop, orc = setup
    for rep in range(5):
        r = run_replication(pop, 40, rep, 99, orc)
        dl = r["dl"][~np.isnan(r["dl"])]
        assert dl.min() > -1e-7               # matched-constraint oracle is optimal
    # C1 oracle variance >= U oracle variance; C2 >= C1.
    assert orc.variance["U"] <= orc.variance["C1"] + 1e-12 <= orc.variance["C2"] + 2e-12


def test_pairing_same_draw_gives_identical_results_and_streams_differ(setup):
    pop, orc = setup
    a = run_replication(pop, 40, 3, 99, orc)
    b = run_replication(pop, 40, 3, 99, orc)
    c = run_replication(pop, 40, 3, 98, orc)
    np.testing.assert_array_equal(a["dl"], b["dl"])
    assert not np.allclose(a["dl"], c["dl"], equal_nan=True)


def test_orc_frobenius_not_worse_than_eigenvalue_shrinkers(setup):
    pop, orc = setup
    for rep in range(5):
        r = run_replication(pop, 40, rep, 99, orc)
        i = METHODS.index
        assert r["frob"][i("ORC")] <= min(r["frob"][i("S")], r["frob"][i("QIS")]) + 1e-12


def test_sc_forecast_is_kappa_times_sample_forecast_and_ew_ignores_constraints(setup):
    pop, orc = setup
    r = run_replication(pop, 40, 0, 99, orc)
    s, u = METHODS.index("S"), CONSTRAINTS.index("U")
    assert r["sc_pred"] == pytest.approx(kappa(40, 12) * r["pred_var"][s, u])
    ew = METHODS.index("EW")
    assert np.ptp(r["true_var"][ew]) == 0.0


def test_sample_not_defined_when_p_exceeds_n_minus_one():
    pop = make_population("A1", 12)
    orc = oracles(pop.covariance)
    r = run_replication(pop, 10, 0, 99, orc)
    assert np.isnan(r["dl"][METHODS.index("S")]).all()
    assert not r["fail"][METHODS.index("S")].any()
    assert not np.isnan(r["dl"][METHODS.index("LW")]).any()
