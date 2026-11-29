"""Study B2 daily total-return panel (protocol section Study B2).

Exchange-traded products: simple total returns reconstructed from raw closes
and dated actions with ``b2_panel.total_returns``,
``(P_t * s_t + d_t) / P_{t-1} - 1`` (cash added on the ex-date, split factor
``s_t = new/old``). BTC and ETH: ``p_t / p_{t-1} - 1`` from prices sampled at
each NYSE session close. Row ``i`` is the return from ``sessions[i]`` to
``sessions[i + 1]``; columns follow the approved universe order exactly.
"""

import hashlib
from pathlib import Path

import numpy as np

from .b2_panel import align, total_returns

CRYPTO = ("BTC", "ETH")


def universe_sha256(symbols):
    """Hash convention of the approved universe: sha256 of the newline-joined symbols."""
    return hashlib.sha256("\n".join(symbols).encode()).hexdigest()


def _check_universe(universe, expected_sha256):
    universe = tuple(universe)
    if len(set(universe)) != len(universe):
        raise ValueError("universe contains duplicate symbols")
    if expected_sha256 is not None and universe_sha256(universe) != expected_sha256:
        raise ValueError("asset order or membership differs from the approved universe")
    return universe


def _finite_positive(name, prices):
    prices = np.asarray(prices, float)
    if not np.all(np.isfinite(prices)):
        raise ValueError(f"{name}: non-finite price")
    if np.any(prices <= 0):
        raise ValueError(f"{name}: non-positive price")
    return prices


def build_b2_returns(universe, sessions, raw_bars, actions, crypto, expected_universe_sha256=None):
    """Return ``(dates, symbols, returns)``.

    ``universe``: symbols in the approved order; ``sessions``: datetime.date
    session list; ``raw_bars``: symbol -> ``b2_panel.Bars`` (raw closes);
    ``actions``: symbol -> ``b2_panel.Actions``; ``crypto``: symbol -> price
    array aligned with ``sessions``. ``dates`` is ``sessions[1:]`` as
    datetime64[D], ``returns`` a ``(len(sessions) - 1, p)`` float array.
    Refuses missing sessions, unsupported actions, non-finite or non-positive
    prices, non-finite returns and (with ``expected_universe_sha256``) an
    order different from the approved universe.
    """
    symbols = _check_universe(universe, expected_universe_sha256)
    sessions = list(sessions)
    if len(sessions) < 2 or any(b <= a for a, b in zip(sessions, sessions[1:])):
        raise ValueError("sessions must be strictly increasing with at least two entries")
    out = np.empty((len(sessions) - 1, len(symbols)))
    for j, s in enumerate(symbols):
        if s in CRYPTO:
            if s not in crypto:
                raise ValueError(f"{s}: no crypto prices")
            p = _finite_positive(s, crypto[s])
            if p.shape != (len(sessions),):
                raise ValueError(f"{s}: crypto prices not aligned with sessions")
            r = p[1:] / p[:-1] - 1.0
        else:
            if s not in raw_bars:
                raise ValueError(f"{s}: no raw bars")
            if s not in actions:
                raise ValueError(f"{s}: no corporate-action record")
            if actions[s].other:
                raise ValueError(f"{s}: unsupported actions {[o['kind'] for o in actions[s].other]}")
            try:
                close, _ = align(raw_bars[s], sessions)
            except KeyError as e:
                raise ValueError(f"{s}: missing bar for session {e.args[0]}") from None
            close = _finite_positive(s, close)
            r = total_returns(close, sessions, actions[s])
        if not np.all(np.isfinite(r)):
            raise ValueError(f"{s}: non-finite return")
        out[:, j] = r
    dates = np.array([d.isoformat() for d in sessions[1:]], dtype="datetime64[D]")
    return dates, symbols, out


def save_b2_panel(path, dates, symbols, returns):
    np.savez(path, dates=dates, symbols=np.array(symbols), returns=returns,
             universe_sha256=np.array(universe_sha256(symbols)))


def load_b2_panel(path, expected_universe_sha256):
    """Load ``(dates, symbols, returns)`` and verify the universe hash and contents."""
    with np.load(Path(path), allow_pickle=False) as data:
        dates, returns = data["dates"], data["returns"]
        symbols = tuple(str(s) for s in data["symbols"])
        stored = str(data["universe_sha256"])
    if stored != universe_sha256(symbols):
        raise ValueError("stored universe hash does not match the stored symbols")
    _check_universe(symbols, expected_universe_sha256)
    if dates.dtype != np.dtype("datetime64[D]") or np.any(np.diff(dates) <= np.timedelta64(0, "D")):
        raise ValueError("dates must be strictly increasing datetime64[D]")
    if returns.shape != (len(dates), len(symbols)):
        raise ValueError("returns shape does not match dates and symbols")
    if not np.all(np.isfinite(returns)):
        raise ValueError("non-finite return in stored panel")
    return dates, symbols, returns
