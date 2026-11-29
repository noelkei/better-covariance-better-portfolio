"""Two-tier reading of the primary Study B contrasts (amendment A6).

An approach review measured that the A5 "triangulation rule" (Holm
significance plus sign agreement with two companion estimates) lowers the
family-wise error by at most 1.6 points: the companions share almost all of
their data with the primary estimate. A6 therefore treats sign agreement as a
robustness label, not as error control:

* tier 1, ``significant``: Holm-adjusted p below the level (per-family FWER);
* tier 2, ``robust``: significant, and every companion estimate has the sign
  of the primary estimate.

A significant result that is not robust is reported with the companions that
disagree (for example ``significant, crisis-dependent``), never dropped. The
error rates of both tiers are measured in size study v6.

The crisis companion excludes each crisis window and the ``echo`` sessions
that follow it, because after a crash the rolling covariance windows still
contain the crash and forecasts over-predict risk; excluding the crisis days
alone keeps that mirror image and biases the estimate.
"""

from __future__ import annotations

import numpy as np
from scipy import stats

ECHO_SESSIONS = 252


def crisis_echo_mask(dates, windows, echo: int = ECHO_SESSIONS) -> np.ndarray:
    """Boolean mask, False on days inside a crisis window or among the ``echo``
    sessions (rows of ``dates``) that follow the window's last day.

    ``dates`` are the holding days (sorted datetime64); ``windows`` are
    (first, last) ISO dates, inclusive."""
    dates = np.asarray(dates).astype("datetime64[D]")
    if dates.size and np.any(np.diff(dates) <= np.timedelta64(0, "D")):
        raise ValueError("dates must be strictly increasing")
    keep = np.ones(dates.size, bool)
    for lo, hi in windows:
        inside = (dates >= np.datetime64(lo)) & (dates <= np.datetime64(hi))
        if not inside.any():
            continue
        last = int(np.nonzero(inside)[0][-1])
        keep &= ~inside
        keep[last + 1:last + 1 + echo] = False
    return keep


def crisis_days_mask(dates, windows) -> np.ndarray:
    """False on days inside a crisis window only (the A4 descriptive exclusion)."""
    dates = np.asarray(dates).astype("datetime64[D]")
    keep = np.ones(dates.size, bool)
    for lo, hi in windows:
        keep &= ~((dates >= np.datetime64(lo)) & (dates <= np.datetime64(hi)))
    return keep


def equivalence_bound(estimate: float, se: float, q: int, level: float = 0.90) -> float:
    """Smallest margin at which the two one-sided t(q) tests at (1 - level)/2
    each reject: the larger absolute limit of the ``level`` interval. It needs no prespecified margin."""
    crit = float(stats.t.ppf(0.5 + level / 2, q))
    return float(max(abs(estimate - crit * se), abs(estimate + crit * se)))


def classify(p_holm: float, estimate: float, companions: dict[str, float], level: float = 0.05) -> dict:
    """Tier labels for one contrast.

    ``companions`` maps a companion name (``abs_scale``, ``crisis_echo``) to its
    point estimate; a companion with a different sign (or exactly zero) breaks
    robustness."""
    significant = bool(np.isfinite(p_holm) and p_holm < level)
    sign = np.sign(estimate)
    disagree = sorted(k for k, v in companions.items() if not (np.isfinite(v) and np.sign(v) == sign))
    robust = significant and sign != 0 and not disagree
    if not significant:
        label = "not significant"
    elif robust:
        label = "significant, robust"
    else:
        names = {"crisis_echo": "crisis-dependent", "abs_scale": "not robust to the scale measure"}
        label = "significant, " + "; ".join(names.get(k, f"{k} disagrees") for k in disagree)
    return {"significant": significant, "robust": bool(robust), "label": label,
            "disagreeing_companions": disagree}
