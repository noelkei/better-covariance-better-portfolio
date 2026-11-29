"""Study A scale cell (amendment A7, items 15-18): known-truth check of the B2
scale-mismatch reading. Explanatory check, not a confirmation.

Populations share one correlation matrix R (the A3p200 correlation) and differ
only in the diagonal scale matrix D: Sigma_D = D R D. Each replication draws
one Gaussian sample X_I = Z chol(R)' (stream ``SCALE_STREAM``, Study A draw
identity of setting A3 at p = 200) and uses X_D = X_I D for every other
population. Because chol(D R D) = D chol(R), X_D is an exact draw from
N(0, D R D) built from the same innovations Z, so all populations are paired
draw by draw.

Methods S, LW, LWZ, SPEC, QIS, ORC; constraint sets U and C1; DL uses the
matched-constraint oracle of the population actually simulated.
"""

import numpy as np

from ..backtest.engine import _lw_standardized
from ..covariance.ledoit_wolf import ledoit_wolf_covariance
from .population import Population, draw_sample
from .study_a import _estimate, _solve, oracles
from .study_a_summary import _mcse, _mean, _median, _ratio_of_means

SCALE_STREAM = 37            # new stream (used before: 11, 21, 22, 31-36)
SMOKE_STREAM = 38
PERMUTATION_SEED = 1729      # A7 item 16: one fixed permutation, numpy default_rng(1729)
METHODS = ("S", "LW", "LWZ", "SPEC", "QIS", "ORC")
CONSTRAINTS = ("U", "C1")


def correlation(cov):
    sd = np.sqrt(np.diag(cov))
    r = cov / np.outer(sd, sd)
    r = (r + r.T) / 2
    np.fill_diagonal(r, 1.0)
    return r


def permuted_profile(sd, seed=PERMUTATION_SEED):
    """Map the volatility profile onto R's assets: asset i gets sd[perm[i]]."""
    sd = np.asarray(sd, float)
    perm = np.random.default_rng(seed).permutation(len(sd))
    return perm, sd[perm]


def scaled_covariance(r, d):
    cov = d[:, None] * r * d[None, :]
    return (cov + cov.T) / 2


def base_draw(r, n, rep, stream):
    """X_I = Z chol(R)', Study A draw identity (stream, 3, p, n, rep)."""
    return draw_sample(Population("A3", r), n, rep, stream)


def _fit(name, x, sigma):
    if name == "LWZ":
        return _lw_standardized(x), None
    if name == "LW":
        est = ledoit_wolf_covariance(x)
        return est.covariance, est.shrinkage
    return _estimate(name, x, sigma), None


def evaluate(x, sigma, orc):
    """One sample against one population. NaN = failure or 'not defined'
    (S with n - 1 < p is not defined, as in the Study A p > n cell)."""
    n, p = x.shape
    m, k = len(METHODS), len(CONSTRAINTS)
    out = {key: np.full((m, k), np.nan) for key in ("dl", "true_var", "pred_var")}
    out["fail"] = np.zeros((m, k), bool)
    out["lw_shrinkage"] = np.nan
    for i, name in enumerate(METHODS):
        if name == "S" and n - 1 < p:
            continue
        try:
            h, shrink = _fit(name, x, sigma)
        except Exception:
            out["fail"][i, :] = True
            continue
        if name == "LW":
            out["lw_shrinkage"] = shrink
        for j, c in enumerate(CONSTRAINTS):
            try:
                w = _solve(h, c, p)
            except Exception:
                out["fail"][i, j] = True
                continue
            tv = float(w @ sigma @ w)
            out["true_var"][i, j] = tv
            out["dl"][i, j] = tv / orc.variance[c] - 1.0
            out["pred_var"][i, j] = float(w @ ((h + h.T) / 2) @ w)
    return out


def replication(r, profiles, orcs, n, rep, stream):
    """profiles: name -> scale vector d (None for D = I). Same Z for all."""
    x0 = base_draw(r, n, rep, stream)
    res = {}
    for name, d in profiles.items():
        x = x0 if d is None else x0 * d
        sigma = r if d is None else scaled_covariance(r, d)
        res[name] = evaluate(x, sigma, orcs[name])
    return res


def stack(records):
    return {key: np.array([rec[key] for rec in records]) for key in records[0]}


# ---------------------------------------------------------------- summaries
def summarize(a, seed=0):
    mi, ci = METHODS.index, CONSTRAINTS.index
    out = {"reps": int(a["dl"].shape[0]), "methods": {}, "paired_vs_LWZ": {}, "calibration": {},
           "lw_shrinkage_mean": _mean(a["lw_shrinkage"]), "lw_shrinkage_mcse": _mcse(a["lw_shrinkage"])}
    for m in METHODS:
        out["methods"][m], out["paired_vs_LWZ"][m], out["calibration"][m] = {}, {}, {}
        for c in CONSTRAINTS:
            dl = a["dl"][:, mi(m), ci(c)]
            out["methods"][m][c] = {"dl_mean": _mean(dl), "dl_mcse": _mcse(dl), "dl_median": _median(dl),
                                    "defined": int((~np.isnan(dl)).sum()),
                                    "failures": int(a["fail"][:, mi(m), ci(c)].sum()),
                                    "dl_min": float(np.nanmin(dl)) if np.isfinite(dl).any() else float("nan")}
            if m != "LWZ":
                d = dl - a["dl"][:, mi("LWZ"), ci(c)]
                out["paired_vs_LWZ"][m][c] = {"mean": _mean(d), "mcse": _mcse(d),
                                              "pairs": int((~np.isnan(d)).sum())}
            pred, true = a["pred_var"][:, mi(m), ci(c)], a["true_var"][:, mi(m), ci(c)]
            ratio = pred / true
            rom, rom_se = _ratio_of_means(pred, true, seed=seed)
            out["calibration"][m][c] = {"ratio_mean": _mean(ratio), "ratio_mcse": _mcse(ratio),
                                        "ratio_of_means": rom, "ratio_of_means_bootstrap_se": rom_se,
                                        "log_ratio_mean": _mean(np.log(ratio)),
                                        "log_ratio_mcse": _mcse(np.log(ratio))}
    return out


def prediction_check(a_base, a_scaled):
    """A7 item 18: change of the paired LW - LWZ DL difference from D = I to the
    B2 profile, paired across populations on the same draws (difference in
    differences per replication). 'holds' is the sign of the point estimate;
    'resolved' says whether it is more than 2 MCSE from zero."""
    mi, ci = METHODS.index, CONSTRAINTS.index
    out = {}
    for c in CONSTRAINTS:
        def gap(a):
            return a["dl"][:, mi("LW"), ci(c)] - a["dl"][:, mi("LWZ"), ci(c)]
        g0, g1 = gap(a_base), gap(a_scaled)
        dd = g1 - g0
        est, se = _mean(dd), _mcse(dd)
        out[c] = {"lw_minus_lwz_base": _mean(g0), "lw_minus_lwz_base_mcse": _mcse(g0),
                  "lw_minus_lwz_scaled": _mean(g1), "lw_minus_lwz_scaled_mcse": _mcse(g1),
                  "change": est, "change_mcse": se, "pairs": int((~np.isnan(dd)).sum()),
                  "holds": bool(est > 0), "resolved_2mcse": bool(abs(est) > 2 * se)}
    return out
