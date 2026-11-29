"""Amendment A7 scale cell: pairing, permutation and invariance checks."""

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from robust_portfolio.backtest.engine import _lw_standardized  # noqa: E402
from robust_portfolio.covariance.ledoit_wolf import ledoit_wolf_covariance  # noqa: E402
from robust_portfolio.simulation import scale_cell as sc  # noqa: E402
from robust_portfolio.simulation.population import Population, draw_sample, make_population  # noqa: E402
from robust_portfolio.simulation.study_a import oracles  # noqa: E402

P = 20


@pytest.fixture(scope="module")
def setup():
    r = sc.correlation(make_population("A3", P).covariance)
    d = np.random.default_rng(5).lognormal(-4.5, 1.0, P)
    return r, d


def test_correlation_unit_diagonal(setup):
    r, _ = setup
    assert np.allclose(np.diag(r), 1.0) and np.array_equal(r, r.T)
    assert np.all(np.linalg.eigvalsh(r) > 0)


def test_permutation_deterministic_and_a_permutation():
    sd = np.arange(1.0, 201.0)
    p1, d1 = sc.permuted_profile(sd)
    p2, d2 = sc.permuted_profile(sd)
    assert np.array_equal(p1, p2) and np.array_equal(d1, d2)
    assert sorted(p1.tolist()) == list(range(200))
    assert np.array_equal(d1, sd[p1])
    assert not np.array_equal(p1, np.arange(200))


def test_scaled_draw_is_exact_draw_from_drd(setup):
    """X_D = X_I D equals the Study A Cholesky draw from N(0, D R D) on the same Z."""
    r, d = setup
    x0 = sc.base_draw(r, 60, 3, sc.SMOKE_STREAM)
    direct = draw_sample(Population("A3", sc.scaled_covariance(r, d)), 60, 3, sc.SMOKE_STREAM)
    assert np.allclose(x0 * d, direct, rtol=1e-10, atol=1e-14)


def test_replication_pairs_populations_on_same_draw(setup, monkeypatch):
    r, d = setup
    seen = []
    orig = sc.evaluate
    monkeypatch.setattr(sc, "evaluate", lambda x, s, o: seen.append(x.copy()) or orig(x, s, o))
    profiles = {"I": None, "B2": d}
    orcs = {k: oracles(r if v is None else sc.scaled_covariance(r, v)) for k, v in profiles.items()}
    sc.replication(r, profiles, orcs, 40, 0, sc.SMOKE_STREAM)
    assert np.array_equal(seen[1], seen[0] * d)


def test_lwz_column_scale_equivariant_lw_not(setup):
    r, d = setup
    x = sc.base_draw(r, 40, 1, sc.SMOKE_STREAM)
    h0, h1 = _lw_standardized(x), _lw_standardized(x * d)
    assert np.allclose(h1, d[:, None] * h0 * d[None, :], rtol=1e-10)
    # LW is only equivariant to a common scalar, not to column scales
    c = 0.013
    assert np.allclose(ledoit_wolf_covariance(c * x).covariance, c**2 * ledoit_wolf_covariance(x).covariance,
                       rtol=1e-10)
    l1 = ledoit_wolf_covariance(x * d).covariance
    assert not np.allclose(l1, d[:, None] * ledoit_wolf_covariance(x).covariance * d[None, :], rtol=1e-3)


def test_dl_nonnegative_and_s_undefined_when_p_exceeds_n(setup):
    r, d = setup
    profiles = {"I": None, "B2": d}
    orcs = {k: oracles(r if v is None else sc.scaled_covariance(r, v)) for k, v in profiles.items()}
    for n in (15, 60):
        res = sc.replication(r, profiles, orcs, n, 2, sc.SMOKE_STREAM)
        for out in res.values():
            dl = out["dl"]
            assert np.all(dl[np.isfinite(dl)] >= -1e-6)
            assert not out["fail"].any()
            s = sc.METHODS.index("S")
            assert np.isnan(dl[s]).all() == (n - 1 < P)


def test_dl_invariant_to_common_scalar(setup):
    """Multiplying D by a constant leaves every DL unchanged (units do not matter)."""
    r, d = setup
    res = {}
    for k, v in (("a", d), ("b", 37.0 * d)):
        res[k] = sc.replication(r, {k: v}, {k: oracles(sc.scaled_covariance(r, v))}, 60, 4, sc.SMOKE_STREAM)[k]
    assert np.allclose(res["a"]["dl"], res["b"]["dl"], rtol=1e-5, atol=1e-7, equal_nan=True)


def test_prediction_check_sign():
    m, k = len(sc.METHODS), len(sc.CONSTRAINTS)
    base = {"dl": np.zeros((50, m, k))}
    scaled = {"dl": np.zeros((50, m, k))}
    scaled["dl"][:, sc.METHODS.index("LW"), :] = 1.0 + np.linspace(-0.1, 0.1, 50)[:, None]
    out = sc.prediction_check(base, scaled)
    assert out["U"]["holds"] and out["U"]["resolved_2mcse"]
    assert out["C1"]["change"] == pytest.approx(1.0)
