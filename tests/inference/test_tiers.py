import numpy as np
import pytest
from scipy import stats

from robust_portfolio.inference.tiers import (classify, crisis_days_mask, crisis_echo_mask,
                                              equivalence_bound)


def _days(n, start="2020-01-01"):
    return np.datetime64(start) + np.arange(n)


def test_crisis_echo_mask_drops_window_and_following_sessions():
    d = _days(20)
    keep = crisis_echo_mask(d, [("2020-01-03", "2020-01-05")], echo=4)
    assert keep.tolist() == [True, True] + [False] * 3 + [False] * 4 + [True] * 11
    days_only = crisis_days_mask(d, [("2020-01-03", "2020-01-05")])
    assert (~days_only).sum() == 3


def test_crisis_echo_mask_truncates_at_sample_end_and_ignores_absent_windows():
    d = _days(6)
    keep = crisis_echo_mask(d, [("2020-01-05", "2020-01-05"), ("2021-01-01", "2021-02-01")], echo=252)
    assert keep.tolist() == [True] * 4 + [False, False]


def test_crisis_echo_mask_rejects_unsorted_dates():
    with pytest.raises(ValueError):
        crisis_echo_mask(_days(5)[::-1], [("2020-01-02", "2020-01-03")])


def test_equivalence_bound_is_the_larger_absolute_limit_of_the_90_percent_interval():
    crit = stats.t.ppf(0.95, 4)
    assert equivalence_bound(0.01, 0.02, 4) == pytest.approx(0.01 + crit * 0.02)
    assert equivalence_bound(-0.03, 0.01, 4) == pytest.approx(0.03 + crit * 0.01)


def test_equivalence_bound_matches_tost_boundary():
    est, se, q = 0.012, 0.004, 4
    m = equivalence_bound(est, se, q)
    p_hi = stats.t.cdf((est - m) / se, q)
    p_lo = 1 - stats.t.cdf((est + m) / se, q)
    assert max(p_hi, p_lo) == pytest.approx(0.05)


def test_classify_tiers_and_labels():
    assert classify(0.20, 0.1, {"abs_scale": 0.1})["label"] == "not significant"
    r = classify(0.01, 0.1, {"abs_scale": 0.05, "crisis_echo": 0.02})
    assert r["significant"] and r["robust"] and r["label"] == "significant, robust"
    r = classify(0.01, -0.1, {"abs_scale": -0.05, "crisis_echo": 0.02})
    assert r["significant"] and not r["robust"] and r["label"] == "significant, crisis-dependent"
    r = classify(0.01, -0.1, {"abs_scale": 0.0, "crisis_echo": float("nan")})
    assert r["disagreeing_companions"] == ["abs_scale", "crisis_echo"]
    assert not classify(float("nan"), 0.1, {})["significant"]
