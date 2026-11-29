"""Study B2 panel construction: bar loading, screens, returns and validation.

Study returns are reconstructed from raw closes and dated corporate actions
(simple total return, dividend added on the ex-date:
``(P_t * s_t + d_t) / P_{t-1} - 1`` with split factor ``s_t = new/old``).
Alpaca ``adjustment=all`` closes, which Alpaca builds with the multiplicative
factor ``1 - d / P_{t-1}`` and rounds to cents, are used only as an
independent check under their own convention and rounding bound.
"""

from dataclasses import dataclass, field
from datetime import date, datetime
import json
from pathlib import Path

import numpy as np

from .calendar import NEW_YORK


@dataclass
class Bars:
    dates: list            # datetime.date, New York session dates
    close: np.ndarray
    volume: np.ndarray


def ny_date(stamp):
    return datetime.fromisoformat(stamp.replace("Z", "+00:00")).astimezone(NEW_YORK).date()


def load_bars(directory):
    """Read every raw page saved by scripts/data_alpaca_bars.py."""
    directory = Path(directory)
    manifest = json.loads((directory / "manifest.json").read_text())
    rows = {}
    for page in manifest["pages"]:
        payload = json.loads((directory / "raw" / page["file"]).read_bytes())
        for symbol, bars in (payload.get("bars") or {}).items():
            rows.setdefault(symbol, []).extend(bars)
    out = {}
    for symbol, bars in rows.items():
        bars.sort(key=lambda b: b["t"])
        dates = [ny_date(b["t"]) for b in bars]
        if len(set(dates)) != len(dates):
            raise ValueError(f"duplicate session bars for {symbol}")
        out[symbol] = Bars(dates, np.array([b["c"] for b in bars], float),
                           np.array([b["v"] for b in bars], float))
    return out


def coverage_failures(bars, sessions):
    """Sessions without a bar (sorted), per symbol; extra non-session bars are reported too."""
    wanted = set(sessions)
    out = {}
    for symbol, b in bars.items():
        have = set(b.dates)
        missing, extra = sorted(wanted - have), sorted(have - wanted)
        if missing or extra:
            out[symbol] = {"missing": [d.isoformat() for d in missing[:20]], "n_missing": len(missing),
                           "extra": [d.isoformat() for d in extra[:20]], "n_extra": len(extra)}
    return out


def align(b, sessions):
    index = {d: i for i, d in enumerate(b.dates)}
    pos = [index[d] for d in sessions]
    return b.close[pos], b.volume[pos]


def median_dollar_volume(b, sessions):
    close, volume = align(b, sessions)
    return float(np.median(close * volume))


@dataclass
class Actions:
    cash: dict = field(default_factory=dict)     # ex_date -> summed cash amount per share
    split: dict = field(default_factory=dict)    # ex_date -> new/old share factor
    other: list = field(default_factory=list)    # unsupported events (flag for review)


SPLIT_KINDS = ("forward_splits", "reverse_splits")   # unit_splits -> unsupported
IGNORED_KINDS = ("name_changes",)


def parse_actions(groups):
    """Alpaca corporate-action groups for one symbol -> Actions."""
    acts = Actions()
    for kind, events in groups.items():
        for e in events:
            if kind == "cash_dividends":
                ex = date.fromisoformat(e["ex_date"])
                acts.cash[ex] = acts.cash.get(ex, 0.0) + float(e["rate"])
            elif kind in SPLIT_KINDS:
                ex = date.fromisoformat(e["ex_date"])
                acts.split[ex] = acts.split.get(ex, 1.0) * float(e["new_rate"]) / float(e["old_rate"])
            elif kind not in IGNORED_KINDS:
                acts.other.append({"kind": kind, **{k: e.get(k) for k in ("ex_date", "process_date", "effective_date")}})
    return acts


def total_returns(close, sessions, acts):
    """Reconstructed simple total returns for sessions[1:]."""
    split = np.array([acts.split.get(d, 1.0) for d in sessions[1:]])
    cash = np.array([acts.cash.get(d, 0.0) for d in sessions[1:]])
    return (close[1:] * split + cash) / close[:-1] - 1.0


def factor_convention_returns(close, sessions, acts):
    """Returns implied by the multiplicative-factor convention used for adjusted closes."""
    split = np.array([acts.split.get(d, 1.0) for d in sessions[1:]])
    cash = np.array([acts.cash.get(d, 0.0) for d in sessions[1:]])
    return close[1:] * split / (close[:-1] - cash) - 1.0


def validate_against_adjusted(raw_close, adj_close, sessions, acts, slack=1e-6, event_tolerance=1e-4):
    """Flag sessions where adjusted-close returns differ from the factor-convention
    reconstruction by more than the cent-rounding bound of the adjusted prices
    (on event days, by more than the larger of that bound and ``event_tolerance``,
    1 bp as in the protocol, to absorb rounding of amounts and factors).
    Returns a list of (date, difference, bound, is_event_day)."""
    implied = factor_convention_returns(raw_close, sessions, acts)
    adjusted = adj_close[1:] / adj_close[:-1] - 1.0
    bound = (0.005 / adj_close[:-1] + 0.005 / adj_close[1:]) * (1.0 + np.abs(adjusted)) + slack
    diff = adjusted - implied
    events = set(acts.cash) | set(acts.split)
    is_event = np.array([d in events for d in sessions[1:]])
    bound = np.where(is_event, np.maximum(bound, event_tolerance), bound)
    bad = np.nonzero(np.abs(diff) > bound)[0]
    return [(sessions[i + 1], float(diff[i]), float(bound[i]), sessions[i + 1] in events) for i in bad]


def weekly_log_returns(daily, sessions):
    """Calendar-week (Monday to Sunday) sums of log(1 + r) of a daily series.

    ``sessions[i]`` is the date of ``daily[i]``. Used for de-duplication at a
    horizon where asynchronous closes and tick-size noise no longer hold the
    measured correlation of near-identical products down (amendment A6)."""
    daily = np.asarray(daily, float)
    if len(daily) != len(sessions):
        raise ValueError("daily returns and sessions differ in length")
    week = np.array([(d - date(1970, 1, 5)).days // 7 for d in sessions])
    _, index = np.unique(week, return_inverse=True)
    out = np.zeros(index.max() + 1)
    np.add.at(out, index, np.log1p(daily))
    return out


def greedy_deduplicate(order, returns, threshold, also=()):
    """Forward pass in priority order: keep a product unless its absolute
    correlation with an already kept product exceeds ``threshold``.
    ``returns``: symbol -> 1-D array over the same warm-up sessions.
    ``also``: further symbol -> array maps at other horizons (for example
    weekly returns); a product is then dropped if the threshold is exceeded at
    any horizon, and each drop records (kept product, correlation, horizon
    index), horizon 0 being ``returns``."""
    horizons = [returns, *also]
    kept, dropped = [], {}
    matrices = [None] * len(horizons)
    for symbol in order:
        zs = []
        for h in horizons:
            x = np.asarray(h[symbol], float)
            if not np.isfinite(x).all() or x.std() == 0:
                # A NaN would make argmax pick it and silently keep every later product.
                raise ValueError(f"{symbol}: non-finite or constant warm-up returns in de-duplication")
            zs.append((x - x.mean()) / x.std())
        hit = None
        if kept:
            for k, (m, z) in enumerate(zip(matrices, zs)):
                corr = m @ z / len(z)
                j = int(np.argmax(np.abs(corr)))
                if abs(corr[j]) > threshold and (hit is None or abs(corr[j]) > abs(hit[1])):
                    hit = (kept[j], float(corr[j]), k)
        if hit is not None:
            dropped[symbol] = hit if also else hit[:2]
            continue
        kept.append(symbol)
        matrices = [z[None, :] if m is None else np.vstack([m, z]) for m, z in zip(matrices, zs)]
    return kept, dropped
