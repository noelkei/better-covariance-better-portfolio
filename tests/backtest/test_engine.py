"""Independent accounting, timing and leakage checks for the walk-forward engine."""

import numpy as np
import pytest

from robust_portfolio.backtest.engine import month_end_positions, run_windows


def _panel(T=700, p=6, seed=0):
    rng = np.random.default_rng(seed)
    a = rng.standard_normal((p, 2)) * 0.005
    f = rng.standard_normal((T, 2))
    r = f @ a.T + 0.008 * rng.standard_normal((T, p)) + 0.0002
    dates = np.datetime64("2001-01-01") + np.arange(T).astype("timedelta64[D]")
    return r, dates


def test_month_end_positions():
    d = np.array(["2020-01-30", "2020-01-31", "2020-02-03", "2020-02-28", "2020-03-02"], dtype="datetime64[D]")
    assert month_end_positions(d) == [1, 3, 4]


def test_gross_and_net_returns_match_a_share_ledger():
    r, dates = _panel()
    me = month_end_positions(dates)
    decisions = [t for t in me if t >= 130][:-1]
    end = me[-1]
    out, _, hold = run_windows(r, decisions, end, [126], estimators=("LW",), constraints=("U", "C1"))
    prices = np.vstack([np.ones(r.shape[1]), np.cumprod(1 + r, axis=0)])   # price at close of row t is prices[t+1]
    cost = 0.0005
    for name in ("LW-U", "LW-C1", "EW"):
        path = out[126][name]
        value, shares = 1.0, None
        dec = set(decisions)
        for j, d in enumerate(hold):
            if d - 1 in dec:                     # trade at the close of decision day d-1
                k = decisions.index(d - 1)
                target = path.targets[k]
                px = prices[d]                   # close of row d-1
                if shares is not None:
                    value = float(shares @ px)
                    traded = float(np.abs(target * value / px - shares) @ px) / value
                    value *= 1 - cost * traded
                shares = target * value / px
            value = float(shares @ prices[d + 1])
        # Terminal wealth of the share ledger (costs paid out of wealth at each trade)
        # must equal the compounded net returns of the engine.
        net = path.net(cost, hold, decisions)
        assert np.prod(1 + net) == pytest.approx(value, rel=1e-12)
        assert np.all(np.isfinite(path.gross))


def test_no_lookahead_future_perturbation_leaves_past_decisions_unchanged():
    r, dates = _panel()
    me = month_end_positions(dates)
    decisions = [t for t in me if t >= 130][:-1]
    end = me[-1]
    base, _, _ = run_windows(r, decisions, end, [126], estimators=("QIS", "SPEC"), constraints=("U", "C2"))
    cut = decisions[2]
    r2 = r.copy()
    r2[cut + 1:] *= -3.0                       # change everything after the third decision close
    pert, _, _ = run_windows(r2, decisions, end, [126], estimators=("QIS", "SPEC"), constraints=("U", "C2"))
    for name in ("QIS-U", "SPEC-C2"):
        np.testing.assert_array_equal(base[126][name].targets[:3], pert[126][name].targets[:3])
        assert not np.allclose(base[126][name].targets[3:], pert[126][name].targets[3:])


def test_forecast_uses_drifted_holdings_and_sc_scales_by_kappa():
    r, dates = _panel()
    me = month_end_positions(dates)
    decisions = [t for t in me if t >= 130][:-1]
    out, fits, hold = run_windows(r, decisions, me[-1], [126], estimators=("S",), constraints=("U",))
    s, sc = out[126]["S-U"], out[126]["SC-U"]
    from robust_portfolio.metrics import kappa
    np.testing.assert_allclose(sc.forecast, s.forecast * kappa(126, r.shape[1]))
    # Day 0 of segment 0 uses the target itself; day 1 uses drifted weights.
    w0 = s.targets[0]
    h = fits[126]["S"][0]
    assert s.forecast[0] == pytest.approx(w0 @ h @ w0)
    w1 = w0 * (1 + r[hold[0]]) / (1 + w0 @ r[hold[0]])
    assert s.forecast[1] == pytest.approx(w1 @ h @ w1)


def test_sample_strategies_omitted_when_p_exceeds_n_minus_one():
    r, dates = _panel(T=400, p=40)
    me = month_end_positions(dates)
    decisions = [t for t in me if t >= 70][:-1]
    out, fits, _ = run_windows(r, decisions, me[-1], [30], estimators=("S", "LW"), constraints=("U",))
    assert "S-U" not in out[30] and "SC-U" not in out[30] and "LW-U" in out[30]
    assert "EWforecast-S" not in out[30]


def test_lwz_is_scale_equivariant_while_lw_is_not():
    from robust_portfolio.backtest.engine import ESTIMATORS
    rng = np.random.default_rng(3)
    x = rng.standard_normal((60, 8))
    scale = np.array([1e-3, 1, 10, 1, 1, 0.1, 1, 5])
    h1 = ESTIMATORS["LWZ"](x * scale)
    h0 = ESTIMATORS["LWZ"](x)
    np.testing.assert_allclose(h1, h0 * scale[:, None] * scale[None, :], rtol=1e-10)
    g1 = ESTIMATORS["LW"](x * scale)
    g0 = ESTIMATORS["LW"](x)
    assert not np.allclose(g1, g0 * scale[:, None] * scale[None, :], rtol=1e-6)


def test_injected_solver_failures_keep_drifted_holdings(monkeypatch):
    """A failure at the first decision leaves no position until the next
    success; a failure mid-sample keeps the drifted holdings, trades nothing and is logged."""
    import robust_portfolio.backtest.engine as eng
    r, dates = _panel()
    me = month_end_positions(dates)
    decisions = [t for t in me if t >= 130][:6]
    end = decisions[-1] + 10
    real = eng.solve
    calls = {"n": 0}

    def flaky(h, c, p):
        k = calls["n"]
        calls["n"] += 1
        if k in (0, 3):
            raise RuntimeError("injected")
        return real(h, c, p)

    monkeypatch.setattr(eng, "solve", flaky)
    out, _, hold = run_windows(r, decisions, end, [126], estimators=("LW",), constraints=("U",), with_ew=False)
    path = out[126]["LW-U"]
    seg = np.searchsorted(np.asarray(decisions), hold, side="left") - 1
    assert [k for k, _ in path.failures] == [0, 3]
    assert np.isnan(path.gross[seg == 0]).all() and np.isfinite(path.gross[seg >= 1]).all()
    assert np.isnan(path.targets[[0, 3]]).all() and path.traded[3] == 0.0
    # Segments 2 and 3 are one buy-and-hold of the decision-2 target.
    w = path.targets[2].copy()
    for j in np.nonzero((seg == 2) | (seg == 3))[0]:
        rp = float(w @ r[hold[j]])
        assert path.gross[j] == pytest.approx(rp, abs=1e-15)
        w = w * (1 + r[hold[j]]) / (1 + rp)
