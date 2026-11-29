"""Sample continuously traded crypto prices at NYSE session closes (Study B2).

Kraken OHLCVT rows are ``timestamp, open, high, low, close, volume, trades``
with the timestamp marking the start of the candle (UTC seconds); empty
intervals are absent. The price for a session is the close of the last
candle that ends at or before the session close.
"""

import numpy as np

from .calendar import close_time


def read_ohlcvt_csv(text):
    """Parse a headerless Kraken OHLCVT CSV into (start_seconds, close, volume)."""
    rows = [line.split(",") for line in text.splitlines() if line.strip()]
    start = np.array([int(r[0]) for r in rows], dtype=np.int64)
    close = np.array([float(r[4]) for r in rows])
    volume = np.array([float(r[5]) for r in rows])
    if np.any(np.diff(start) <= 0):
        raise ValueError("candle timestamps are not strictly increasing")
    return start, close, volume


def sample_at_closes(start, close, interval_seconds, sessions):
    """Price and staleness (seconds) at each session close."""
    ends = start + interval_seconds
    targets = np.array([int(close_time(d).timestamp()) for d in sessions], dtype=np.int64)
    idx = np.searchsorted(ends, targets, side="right") - 1
    if np.any(idx < 0):
        raise ValueError("no candle before the first session close")
    return close[idx], targets - ends[idx]


def merge_sources(primary, secondary, switch_seconds):
    """Concatenate candle arrays: primary strictly before ``switch_seconds``
    (candle start), secondary from it on. Each is (start, close, volume, interval)."""
    s1, c1, v1, i1 = primary
    s2, c2, v2, i2 = secondary
    a, b = s1 < switch_seconds, s2 >= switch_seconds
    return (np.concatenate([s1[a], s2[b]]), np.concatenate([c1[a], c2[b]]),
            np.concatenate([v1[a], v2[b]]), np.concatenate([np.full(a.sum(), i1), np.full(b.sum(), i2)]))
