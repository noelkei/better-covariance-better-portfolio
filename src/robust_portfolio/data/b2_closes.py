"""Regular-session closes for Study B2 from 1-minute SIP bars (amendment A4).

Close of session d = close of the last 1-minute bar that starts before the
official close (16:00 or 13:00 New York), searched first in the final 10
minutes and then in the final 60 minutes (fallback files). A last trade more
than 60 minutes before the close counts as no regular-session trade (the
previous close is carried and the session counted). Staleness = official
close - end of that bar.
"""

from datetime import datetime
import json
from pathlib import Path

import numpy as np

from .b2_panel import Bars
from .calendar import close_time


def _bars_of(path):
    return json.loads(Path(path).read_bytes()).get("bars") or {}


MAX_STALENESS_S = 3600   # a close older than 60 minutes counts as no regular-session trade (amendment A4)


def minute_closes(directory, sessions, symbols, max_staleness=MAX_STALENESS_S):
    """Return {symbol: Bars} (dates, close, minute volume) plus a staleness map
    {symbol: seconds array} and the list of (session, symbol) still missing."""
    directory = Path(directory)
    close = {s: np.full(len(sessions), np.nan) for s in symbols}
    vol = {s: np.zeros(len(sessions)) for s in symbols}
    stale = {s: np.full(len(sessions), np.nan) for s in symbols}
    for i, d in enumerate(sessions):
        found = {}
        for sub in ("raw", "fallback"):
            path = directory / sub / f"{d.isoformat()}.json"
            if path.exists():
                for s, bars in _bars_of(path).items():
                    if s in close and bars and s not in found:
                        found[s] = bars
        official = close_time(d)
        for s, bars in found.items():
            last = bars[-1]
            start = datetime.fromisoformat(last["t"].replace("Z", "+00:00"))
            if start >= official:
                raise ValueError(f"{s} {d}: bar at or after the official close")
            if (official - start).total_seconds() - 60.0 > max_staleness:
                continue
            close[s][i] = last["c"]
            vol[s][i] = sum(b["v"] for b in bars)
            stale[s][i] = (official - start).total_seconds() - 60.0
    missing = [(d, s) for i, d in enumerate(sessions) for s in symbols if np.isnan(close[s][i])]
    out = {s: Bars(list(sessions), close[s], vol[s]) for s in symbols}
    return out, stale, missing
