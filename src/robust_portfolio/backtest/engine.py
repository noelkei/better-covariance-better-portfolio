"""Walk-forward GMV engine with daily drift, proportional costs and risk forecasts.

Timing (protocol Study B1): at the close of decision day t the estimator sees
rows t-n+1..t only; the target portfolio is bought at that close and held
from the first return after t; holdings drift daily; the next decision trades
back to target. Day-d forecasts use the drifted holdings at the start of day d
and the covariance of the last decision. Costs: c per unit of traded notional
(one-way proportional), charged at the decision close on that day's wealth;
the initial purchase is not charged (all strategies start fully invested).
A failed fit or solve keeps the drifted holdings (no trade) and is logged;
there is no equal-weight fallback.
"""

from dataclasses import dataclass, field

import numpy as np

from ..covariance.ledoit_wolf import ledoit_wolf_covariance
from ..covariance.qis import qis_covariance
from ..covariance.sample import fit_sample_covariance
from ..covariance.spectral import spectral_covariance
from ..metrics import kappa
from ..optimization.allocation import constrained_gmv, equal_weight
from ..optimization.budget import budget_gmv

def _lw_standardized(x):
    """LWZ (amendment A4): Ledoit-Wolf on standardized returns, then the sample
    standard deviations restored (shrinks the correlation matrix toward I)."""
    x = np.asarray(x, float)
    sd = x.std(axis=0)                      # divisor n, as the sample estimator
    if np.any(sd <= 0):
        raise ValueError("LWZ requires nonconstant columns")
    z = ledoit_wolf_covariance(x / sd).covariance
    return z * sd[:, None] * sd[None, :]


ESTIMATORS = {
    "S": lambda x: fit_sample_covariance(x).covariance,
    "LWZ": _lw_standardized,
    "LW": lambda x: ledoit_wolf_covariance(x).covariance,
    "SPEC": lambda x: spectral_covariance(x).covariance,
    "QIS": lambda x: qis_covariance(x).covariance,
}
CONSTRAINTS = ("U", "C1", "C2")


def month_end_positions(dates):
    """Positions of the last trading day of each calendar month."""
    months = np.asarray(dates, dtype="datetime64[M]")
    return np.nonzero(months[1:] != months[:-1])[0].tolist() + [len(months) - 1]


def solve(h, constraint, p):
    h = (h + h.T) / 2
    if constraint == "U":
        return budget_gmv(h)
    res = constrained_gmv(h, upper=None if constraint == "C1" else 2.0 / p)
    if res.weights is None:
        raise RuntimeError(f"solver: {res.status}")
    return res.weights


@dataclass
class StrategyPath:
    name: str
    gross: np.ndarray                 # daily gross returns over the holding days
    forecast: np.ndarray              # day-d forecast of r_d's variance (NaN for EW)
    traded: np.ndarray                # traded notional fraction at each decision (0 for the first)
    targets: np.ndarray               # K x p target weights (NaN row = failed, holdings kept)
    failures: list = field(default_factory=list)
    start_weights: np.ndarray | None = None   # holding-day x p, recorded for EW only

    def net(self, cost, hold, decisions):
        """Net daily returns: the cost of decision k (k >= 1) is charged at its close,
        i.e. on holding day decisions[k], after that day's gross return."""
        factor = np.ones_like(self.gross)
        idx = np.searchsorted(hold, decisions[1:])
        factor[idx] *= 1.0 - cost * self.traded[1:]
        return (1.0 + self.gross) * factor - 1.0


def run_windows(returns, decisions, end, windows, estimators=("S", "LW", "SPEC", "QIS"),
                constraints=CONSTRAINTS, with_ew=True):
    """Run every (estimator, constraint) strategy for each window.

    returns: T x p daily simple returns; decisions: increasing row positions of
    decision closes; holdings run from decisions[0]+1 to ``end`` (inclusive).
    Returns {window: {strategy_name: StrategyPath}} plus the per-window list of
    fitted covariances {window: {estimator: [K x p x p]}} for common-target forecasts.
    """
    R = np.asarray(returns, float)
    T, p = R.shape
    if decisions[0] - max(windows) + 1 < 0:
        raise ValueError("not enough warm-up rows before the first decision")
    if end >= T or end <= decisions[-1]:
        raise ValueError("end must lie after the last decision and inside the data")
    hold = np.arange(decisions[0] + 1, end + 1)
    # Position k of each holding day: index of the decision whose holdings apply.
    seg = np.searchsorted(np.asarray(decisions), hold, side="left") - 1
    out, fits = {}, {}
    for n in windows:
        out[n], fits[n] = {}, {}
        targets = {}
        for est in estimators:
            if est == "S" and n - 1 < p:
                # Singular sample covariance: S (and SC) are 'not defined' in this cell
                # (protocol B2); they are omitted, not failed or replaced.
                continue
            covs, tgt = [], {c: [] for c in constraints}
            fail = {c: [] for c in constraints}
            for k, t in enumerate(decisions):
                x = R[t - n + 1: t + 1]
                try:
                    h = ESTIMATORS[est](x)
                except Exception as error:          # estimator not defined/failed
                    h = None
                    for c in constraints:
                        fail[c].append((k, f"estimator: {error}"))
                covs.append(h)
                for c in constraints:
                    if h is None:
                        tgt[c].append(None)
                        continue
                    try:
                        tgt[c].append(solve(h, c, p))
                    except Exception as error:
                        tgt[c].append(None)
                        fail[c].append((k, f"{c}: {error}"))
            fits[n][est] = covs
            for c in constraints:
                targets[f"{est}-{c}"] = (tgt[c], covs, fail[c])
        if with_ew:
            ew = [equal_weight(p)] * len(decisions)
            targets["EW"] = (ew, [None] * len(decisions), [])
        for name, (tgts, covs, fail) in targets.items():
            out[n][name] = _hold(R, hold, seg, tgts, covs, fail, name, record=(name == "EW"))
        if with_ew:
            wew = out[n]["EW"].start_weights
            for est in fits[n]:
                covs = fits[n][est]
                v = np.full(len(hold), np.nan)
                for j in range(len(hold)):
                    h = covs[seg[j]]
                    if h is not None:
                        v[j] = float(wew[j] @ h @ wew[j])
                out[n][f"EWforecast-{est}"] = StrategyPath(f"EWforecast-{est}", out[n]["EW"].gross, v,
                                                           out[n]["EW"].traded, out[n]["EW"].targets)
        sc_base = out[n].get("S-U")
        if sc_base is not None and n >= p + 2:      # SC needs n >= p + 2
            out[n]["SC-U"] = StrategyPath("SC-U", sc_base.gross, sc_base.forecast * kappa(n, p),
                                          sc_base.traded, sc_base.targets, sc_base.failures)
    return out, fits, hold


def _hold(R, hold, seg, targets, covs, failures, name, record=False):
    p = R.shape[1]
    K = len(targets)
    gross = np.full(len(hold), np.nan)
    forecast = np.full(len(hold), np.nan)
    traded = np.zeros(K)
    tgt_arr = np.full((K, p), np.nan)
    w = None            # current drifted weights
    cov = None
    start = np.full((len(hold), p), np.nan) if record else None
    for j, d in enumerate(hold):
        k = seg[j]
        if j == 0 or seg[j - 1] != k:          # first holding day after decision k: trade
            target = targets[k]
            if target is not None:
                tgt_arr[k] = target
                if w is not None:
                    traded[k] = float(np.abs(target - w).sum())
                w = np.array(target, float)
                cov = covs[k]
            # else: keep drifted w and the previous covariance (logged in failures)
        if w is None:
            continue
        if record:
            start[j] = w
        if cov is not None:
            forecast[j] = float(w @ cov @ w)
        rp = float(w @ R[d])
        gross[j] = rp
        w = w * (1.0 + R[d]) / (1.0 + rp)
    return StrategyPath(name, gross, forecast, traded, tgt_arr, list(failures), start)
