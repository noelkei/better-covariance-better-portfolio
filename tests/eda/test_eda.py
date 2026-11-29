"""Checks of the pre-modelling EDA tools on synthetic data with known answers."""

import numpy as np
import pytest

from robust_portfolio import eda


def test_hill_recovers_pareto_alpha():
    rng = np.random.default_rng(1)
    for alpha in (2.0, 3.0, 4.0):
        x = rng.pareto(alpha, 200_000) + 1.0          # exact Pareto(alpha) on [1, inf)
        est, se = eda.hill(x, 5_000)
        assert abs(est - alpha) < 3.5 * se
        assert se == pytest.approx(est / np.sqrt(5_000))


def test_hill_is_scale_invariant_and_validates_k():
    x = np.random.default_rng(2).standard_t(4, 5_000)
    assert eda.hill(x, 100)[0] == pytest.approx(eda.hill(250 * x, 100)[0], rel=1e-12)
    with pytest.raises(ValueError):
        eda.hill(x, 0)
    with pytest.raises(ValueError):
        eda.hill(x, 5_000)


def test_mp_edge_formula_and_null_largest_eigenvalue():
    assert eda.mp_edge(49, 252) == pytest.approx((1 + np.sqrt(49 / 251)) ** 2)
    assert eda.mp_edge(1, 2) == pytest.approx(4.0)
    rng = np.random.default_rng(3)
    p, n = 100, 400
    top = [np.linalg.eigvalsh(eda.correlation(rng.standard_normal((n, p))))[-1] for _ in range(20)]
    # Tracy-Widom fluctuations are O(n^-2/3); the edge is approached from about this close
    assert abs(np.mean(top) - eda.mp_edge(p, n)) < 0.06 * eda.mp_edge(p, n)


def test_acf_of_iid_noise_is_near_zero_and_ar1_is_recovered():
    rng = np.random.default_rng(4)
    n = 20_000
    r = eda.acf(rng.standard_normal(n), 20)
    assert np.all(np.abs(r) < 4 / np.sqrt(n))
    e = rng.standard_normal(n)
    x = np.empty(n)
    x[0] = e[0]
    for t in range(1, n):
        x[t] = 0.6 * x[t - 1] + e[t]
    assert eda.acf(x, 2) == pytest.approx([0.6, 0.36], abs=0.03)
    q, pval = eda.ljung_box(rng.standard_normal(2_000), 10)
    assert 0.0 <= pval <= 1.0 and q >= 0.0


def test_date_filters_reject_out_of_holdout_dates():
    eda.assert_within(np.array(["1971-03-12", "1989-12-29"], dtype="datetime64[D]"), *eda.B1_DEV)
    for bad in ("1990-01-02", "1971-03-11"):
        with pytest.raises(eda.HoldoutViolation):
            eda.assert_within(np.array(["1980-01-02", bad], dtype="datetime64[D]"), *eda.B1_DEV)
    with pytest.raises(eda.HoldoutViolation):
        eda.assert_within(np.array(["2018-06-01"], dtype="datetime64[D]"), *eda.B2_WARMUP)
    dates = np.arange(np.datetime64("2018-05-25"), np.datetime64("2018-06-08"))
    d, v = eda.truncate(dates, np.arange(dates.size), *eda.B2_WARMUP)
    assert d.max() == np.datetime64("2018-05-31") and v.size == d.size
    with pytest.raises(eda.HoldoutViolation):
        eda.Panel("B2", dates, ("A",), np.zeros((dates.size, 1)), eda.B2_WARMUP)


def test_spectral_summaries_on_known_matrices():
    lam = np.ones(10)
    assert eda.participation_ratio(lam) == pytest.approx(10)
    assert eda.effective_rank(lam) == pytest.approx(10)
    spike = np.r_[10.0, np.zeros(9)]
    assert eda.participation_ratio(spike) == pytest.approx(1)
    assert eda.effective_rank(spike) == pytest.approx(1)
    # bias correction moves the PR of iid data back toward p
    x = np.random.default_rng(5).standard_normal((200, 40))
    r = eda.correlation(x)
    raw = eda.participation_ratio(np.linalg.eigvalsh(r))
    assert raw < eda.corrected_participation_ratio(r, 200) <= 40 + 1e-9


def test_circular_shift_null_matches_iid_edge_and_removes_common_factor():
    rng = np.random.default_rng(6)
    n, p = 500, 20
    fresh = [np.linalg.eigvalsh(eda.correlation(rng.standard_normal((n, p))))[-1] for _ in range(200)]
    null_iid = eda.circular_shift_null(rng.standard_normal((n, p)), 200, rng)
    assert np.median(null_iid) == pytest.approx(np.median(fresh), rel=0.05)
    x = rng.standard_normal((n, 1)) + 0.5 * rng.standard_normal((n, p))   # correlation 0.8
    assert np.linalg.eigvalsh(eda.correlation(x))[-1] > 10
    null = eda.circular_shift_null(x, 100, rng)
    assert np.percentile(null, 95) < 1.25 * eda.mp_edge(p, n)
    assert eda.shift_gap(n, p) == 25
    with pytest.raises(ValueError):
        eda.shift_gap(10, 20)


def test_family_tools():
    r = np.array([[1, .8, .1], [.8, 1, .2], [.1, .2, 1.]])
    names, m = eda.family_average_correlation(r, ["a", "a", "b"])
    assert names == ["a", "b"] and m[0, 0] == pytest.approx(.8) and np.isnan(m[1, 1])
    assert m[0, 1] == pytest.approx(.15)
    wb = eda.within_between(r, ["a", "a", "b"])
    assert wb["within_mean"] == pytest.approx(.8) and wb["between_mean"] == pytest.approx(.15)
    assert eda.max_abs_offdiag(r)[0] == pytest.approx(.8)
    dates = np.array(["2000-01-28", "2000-01-31", "2000-02-01", "2000-02-29"], dtype="datetime64[D]")
    assert eda.month_end_rows(dates).tolist() == [1, 3]
