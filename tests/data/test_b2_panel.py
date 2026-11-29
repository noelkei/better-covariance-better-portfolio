from datetime import date

import numpy as np

from robust_portfolio.data.b2_panel import (Actions, factor_convention_returns, greedy_deduplicate, weekly_log_returns,
                                            parse_actions, total_returns, validate_against_adjusted)

D = [date(2020, 1, d) for d in (2, 3, 6, 7)]


def test_total_return_adds_dividend_on_ex_date_and_applies_splits():
    close = np.array([100.0, 99.0, 50.0, 51.0])
    acts = Actions(cash={D[1]: 1.0}, split={D[2]: 2.0})
    r = total_returns(close, D, acts)
    np.testing.assert_allclose(r, [0.0, 0.0101010101010101, 0.02], rtol=1e-12)


def test_adjusted_series_built_with_factor_convention_passes_and_missing_event_is_flagged():
    raw = np.array([100.0, 99.0, 99.5, 100.2])
    acts = Actions(cash={D[1]: 1.0})
    # Back-adjust with the multiplicative factor 1 - d/P_{t-1}, then round to cents.
    factor = 1 - 1.0 / 100.0
    adj = np.round(np.array([raw[0] * factor, raw[1], raw[2], raw[3]]), 2)
    assert validate_against_adjusted(raw, adj, D, acts) == []
    flags = validate_against_adjusted(raw, adj, D, Actions())
    assert [f[0] for f in flags] == [D[1]] and flags[0][3] is False


def test_factor_and_cash_conventions_differ_by_second_order_term():
    raw = np.array([100.0, 101.0])
    acts = Actions(cash={D[1]: 1.0})
    a = factor_convention_returns(raw, D[:2], acts)[0]
    b = total_returns(raw, D[:2], acts)[0]
    # d (P_t - P + d) / (P (P - d)) with P=100, P_t=101, d=1
    assert abs((a - b) - 2 / 9900) < 1e-12


def test_parse_actions_sums_same_day_cash_and_flags_unsupported():
    acts = parse_actions({
        "cash_dividends": [{"ex_date": "2020-01-03", "rate": 0.25}, {"ex_date": "2020-01-03", "rate": 0.05}],
        "reverse_splits": [{"ex_date": "2020-01-06", "old_rate": 4, "new_rate": 1}],
        "spin_offs": [{"ex_date": "2020-01-07"}], "name_changes": [{}]})
    assert acts.cash == {D[1]: 0.30} and acts.split == {D[2]: 0.25}
    assert [o["kind"] for o in acts.other] == ["spin_offs"]


def test_greedy_deduplicate_keeps_priority_member_and_uses_absolute_correlation():
    rng = np.random.default_rng(0)
    a, c = rng.standard_normal(500), rng.standard_normal(500)
    returns = {"A": a, "B": a + 0.01 * rng.standard_normal(500), "NEG": -a, "C": c}
    kept, dropped = greedy_deduplicate(["A", "B", "NEG", "C"], returns, 0.95)
    assert kept == ["A", "C"] and set(dropped) == {"B", "NEG"} and dropped["NEG"][1] < -0.99


def test_greedy_deduplicate_refuses_nan_instead_of_silently_disabling():
    import pytest
    rng = np.random.default_rng(1)
    a = rng.standard_normal(100)
    bad = a.copy()
    bad[5] = np.nan
    with pytest.raises(ValueError, match="non-finite"):
        greedy_deduplicate(["A", "BAD", "C"], {"A": a, "BAD": bad, "C": a * 1.0001}, 0.95)


def test_weekly_log_returns_sums_logs_within_calendar_weeks():
    from datetime import date
    days = [date(2020, 1, 2), date(2020, 1, 3), date(2020, 1, 6), date(2020, 1, 7), date(2020, 1, 13)]
    r = np.array([0.01, -0.02, 0.03, 0.0, 0.05])
    w = weekly_log_returns(r, days)
    assert np.allclose(w, [np.log(1.01) + np.log(0.98), np.log(1.03), np.log(1.05)])


def test_greedy_deduplicate_drops_pair_hidden_by_daily_noise_at_the_weekly_horizon():
    # Two products share a weekly signal; independent daily noise that cancels within the
    # week (bid-ask bounce) holds their daily correlation below the threshold.
    rng = np.random.default_rng(2)
    weeks, per = 120, 5
    signal = np.repeat(rng.standard_normal(weeks) / per, per)

    def bounce():
        e = 0.6 * rng.standard_normal((weeks, per))
        return (e - e.mean(axis=1, keepdims=True)).ravel()

    a, b = signal + bounce(), signal + bounce()
    c = rng.standard_normal(weeks * per)
    daily = {"A": a, "B": b, "C": c}
    weekly = {k: v.reshape(weeks, per).sum(axis=1) for k, v in daily.items()}
    assert abs(np.corrcoef(a, b)[0, 1]) < 0.95
    kept, dropped = greedy_deduplicate(["A", "B", "C"], daily, 0.95)
    assert kept == ["A", "B", "C"]
    kept, dropped = greedy_deduplicate(["A", "B", "C"], daily, 0.95, also=[weekly])
    assert kept == ["A", "C"] and dropped["B"][0] == "A" and dropped["B"][2] == 1


def test_load_actions_keeps_distinct_events_without_id(tmp_path):
    """Events lacking an id are deduplicated on content, not all skipped."""
    import json
    from robust_portfolio.data.b2_actions import load_actions
    (tmp_path / "raw").mkdir()
    ev = [{"symbol": "A", "ex_date": "2020-01-03", "rate": 0.1},
          {"symbol": "A", "ex_date": "2020-02-03", "rate": 0.2},
          {"symbol": "A", "ex_date": "2020-02-03", "rate": 0.2}]          # repeated on a second page
    (tmp_path / "raw" / "p0.json").write_text(json.dumps({"corporate_actions": {"cash_dividends": ev[:2]}}))
    (tmp_path / "raw" / "p1.json").write_text(json.dumps({"corporate_actions": {"cash_dividends": ev[2:]}}))
    (tmp_path / "manifest.json").write_text(json.dumps({"symbols": ["A"], "pages": [{"file": "p0.json"}, {"file": "p1.json"}]}))
    acts = load_actions(tmp_path)["A"]
    assert acts.cash == {date(2020, 1, 3): 0.1, date(2020, 2, 3): 0.2}
