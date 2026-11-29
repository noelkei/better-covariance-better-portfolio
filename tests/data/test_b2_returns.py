from datetime import date

import numpy as np
import pytest

from robust_portfolio.data.b2_panel import Actions, Bars
from robust_portfolio.data.b2_returns import build_b2_returns, load_b2_panel, save_b2_panel, universe_sha256

D = [date(2020, 1, d) for d in (2, 3, 6, 7)]
UNIVERSE = ("DIV", "SPL", "BTC")


def bars(close):
    return Bars(list(D), np.array(close, float), np.ones(len(D)))


def inputs():
    raw = {"DIV": bars([100.0, 99.0, 99.5, 101.0]), "SPL": bars([40.0, 41.0, 20.0, 21.0])}
    acts = {"DIV": Actions(cash={D[1]: 1.0}), "SPL": Actions(split={D[2]: 2.0})}
    crypto = {"BTC": np.array([7000.0, 7350.0, 7350.0, 6615.0])}
    return raw, acts, crypto


def test_returns_add_dividend_on_ex_date_apply_split_and_use_crypto_price_ratio():
    dates, symbols, r = build_b2_returns(UNIVERSE, D, *inputs(), expected_universe_sha256=universe_sha256(UNIVERSE))
    assert symbols == UNIVERSE and r.shape == (3, 3)
    assert dates.dtype == np.dtype("datetime64[D]") and str(dates[0]) == "2020-01-03" and str(dates[-1]) == "2020-01-07"
    np.testing.assert_allclose(r[:, 0], [0.0, 0.5 / 99.0, 1.5 / 99.5], rtol=1e-12)
    np.testing.assert_allclose(r[:, 1], [0.025, 40.0 / 41.0 - 1.0, 0.05], rtol=1e-12)
    np.testing.assert_allclose(r[:, 2], [0.05, 0.0, -0.1], rtol=1e-12)


def test_save_load_round_trip_and_order_hash_checks(tmp_path):
    out = build_b2_returns(UNIVERSE, D, *inputs())
    path = tmp_path / "panel.npz"
    save_b2_panel(path, *out)
    dates, symbols, r = load_b2_panel(path, universe_sha256(UNIVERSE))
    assert symbols == UNIVERSE and np.array_equal(r, out[2]) and np.array_equal(dates, out[0])
    reordered = ("SPL", "DIV", "BTC")
    with pytest.raises(ValueError, match="approved universe"):
        load_b2_panel(path, universe_sha256(reordered))
    with pytest.raises(ValueError, match="approved universe"):
        build_b2_returns(reordered, D, *inputs(), expected_universe_sha256=universe_sha256(UNIVERSE))
    # Symbols changed in the file without the stored hash.
    data = dict(np.load(path))
    data["symbols"] = np.array(reordered)
    np.savez(path, **data)
    with pytest.raises(ValueError, match="stored universe hash"):
        load_b2_panel(path, None)


def test_refuses_nan_nonpositive_prices_missing_sessions_and_unsupported_actions(tmp_path):
    raw, acts, crypto = inputs()
    for bad in (np.nan, np.inf, 0.0, -1.0):
        r2 = dict(raw, DIV=bars([100.0, bad, 99.5, 101.0]))
        with pytest.raises(ValueError, match="DIV"):
            build_b2_returns(UNIVERSE, D, r2, acts, crypto)
    with pytest.raises(ValueError, match="BTC: non-finite"):
        build_b2_returns(UNIVERSE, D, raw, acts, {"BTC": np.array([7000.0, np.nan, 7350.0, 6615.0])})
    short = dict(raw, SPL=Bars(D[:3], np.array([40.0, 41.0, 20.0]), np.ones(3)))
    with pytest.raises(ValueError, match="missing bar"):
        build_b2_returns(UNIVERSE, D, short, acts, crypto)
    with pytest.raises(ValueError, match="unsupported"):
        build_b2_returns(UNIVERSE, D, raw, dict(acts, SPL=Actions(other=[{"kind": "spin_offs"}])), crypto)
    with pytest.raises(ValueError, match="duplicate"):
        build_b2_returns(("DIV", "DIV", "BTC"), D, raw, acts, crypto)
    path = tmp_path / "panel.npz"
    dates, symbols, r = build_b2_returns(UNIVERSE, D, raw, acts, crypto)
    r[1, 2] = np.nan
    save_b2_panel(path, dates, symbols, r)
    with pytest.raises(ValueError, match="non-finite"):
        load_b2_panel(path, universe_sha256(UNIVERSE))
