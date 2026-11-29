"""Fixture tests for reported outcome summaries."""

import numpy as np
import pytest

from robust_portfolio.backtest.engine import StrategyPath
from robust_portfolio.backtest.outcomes import max_drawdown, summarize_path


def test_summarize_path_hand_values():
    g = np.array([0.01, -0.02, 0.03, -0.01, 0.0, 0.02])
    v = np.full(6, 2e-4)
    targets = np.array([[0.5, 0.5], [0.8, 0.2]])
    path = StrategyPath("X", g, v, np.array([0.0, 0.6]), targets)
    hold = np.arange(1, 7)
    decisions = [0, 3]
    dates = np.datetime64("2001-01-01") + np.arange(7).astype("timedelta64[D]")
    out = summarize_path(path, hold, decisions, dates, cost=0.001)
    assert out["ann_vol"] == pytest.approx(np.sqrt(252 * g.var(ddof=1)))
    assert out["calibration_ratio"] == pytest.approx(g.var(ddof=1) / 2e-4)
    assert out["ell"] == pytest.approx(np.log(np.sum(g ** 2)) - np.log(np.sum(v)))
    assert out["turnover_one_way_monthly"] == pytest.approx(0.3)
    assert out["enh"] == pytest.approx(np.mean([1 / 0.5, 1 / 0.68]))
    assert out["max_weight"] == pytest.approx(0.65)
    # Cost 0.001 * 0.6 charged on decision day 3 (holding index 2).
    net = g.copy()
    net[2] = (1 + g[2]) * (1 - 0.0006) - 1
    assert out["net_wealth_5bp"] == pytest.approx(np.prod(1 + net))
    assert out["complete"] and out["missing_forecasts"] == 0


def test_max_drawdown_simple_path():
    r = np.array([0.1, -0.5, 0.2])
    w = np.cumprod(1 + r)                     # 1.1, 0.55, 0.66
    assert max_drawdown(r) == pytest.approx(1 - 0.55 / 1.1)


def test_incomplete_path_is_flagged():
    g = np.array([np.nan, 0.01, -0.01, 0.02])
    path = StrategyPath("X", g, np.full(4, 1e-4), np.zeros(2), np.array([[np.nan, np.nan], [0.5, 0.5]]))
    out = summarize_path(path, np.arange(1, 5), [0, 2], np.datetime64("2001-01-01") + np.arange(5).astype("timedelta64[D]"))
    assert out["days"] == 3 and not out["complete"]


def test_r5_outcomes_use_forecast_days_and_report_the_rest():
    """A missing forecast no longer removes calibration keys."""
    g = np.array([0.01, -0.02, 0.015, 0.01])
    v = np.array([np.nan, 1e-4, 2e-4, 1e-4])
    path = StrategyPath("X", g, v, np.zeros(2), np.array([[0.5, 0.5], [0.5, 0.5]]))
    out = summarize_path(path, np.arange(1, 5), [0, 2], np.datetime64("2001-01-01") + np.arange(5).astype("timedelta64[D]"))
    assert out["missing_forecasts"] == 1 and out["forecast_days"] == 3
    assert out["ell"] == pytest.approx(np.log(np.sum(g[1:] ** 2)) - np.log(np.sum(v[1:])))
