"""Summaries of Study A replication arrays (means, medians, MCSE, paired
differences, rank agreement, attenuation and R5 calibration)."""

import numpy as np
from scipy import stats

from .study_a import CONSTRAINTS, METHODS

CORE = ("S", "LW", "SPEC", "QIS")


def _mcse(x):
    x = x[~np.isnan(x)]
    return float(x.std(ddof=1) / np.sqrt(len(x))) if len(x) > 1 else float("nan")


def _mean(x):
    x = x[~np.isnan(x)]
    return float(x.mean()) if len(x) else float("nan")


def _median(x):
    x = x[~np.isnan(x)]
    return float(np.median(x)) if len(x) else float("nan")


def _ratio_of_means(num, den, boot=1000, seed=0):
    ok = ~(np.isnan(num) | np.isnan(den))
    num, den = num[ok], den[ok]
    if len(num) < 2:
        return float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(num), (boot, len(num)))
    reps = num[idx].mean(axis=1) / den[idx].mean(axis=1)
    return float(num.mean() / den.mean()), float(reps.std(ddof=1))


def summarize_cell(a, seed=0):
    mi, ci = METHODS.index, CONSTRAINTS.index
    out = {"reps": int(a["dl"].shape[0]), "methods": {}, "paired_vs_LW": {}, "rank_agreement": {},
           "attenuation": {}, "r5": {}}
    for m in METHODS:
        row = {}
        for c in CONSTRAINTS:
            dl = a["dl"][:, mi(m), ci(c)]
            row[c] = {"dl_mean": _mean(dl), "dl_mcse": _mcse(dl), "dl_median": _median(dl),
                      "l1_mean": _mean(a["l1"][:, mi(m), ci(c)]), "enh_mean": _mean(a["enh"][:, mi(m), ci(c)]),
                      "failures": int(a["fail"][:, mi(m), ci(c)].sum()),
                      "defined": int((~np.isnan(dl)).sum())}
        row["frob_mean"], row["frob_mcse"] = _mean(a["frob"][:, mi(m)]), _mcse(a["frob"][:, mi(m)])
        row["mvl_mean"], row["mvl_mcse"] = _mean(a["mvl"][:, mi(m)]), _mcse(a["mvl"][:, mi(m)])
        out["methods"][m] = row
    for m in ("S", "SPEC", "QIS", "ORC", "EW"):
        out["paired_vs_LW"][m] = {}
        for c in CONSTRAINTS:
            d = a["dl"][:, mi(m), ci(c)] - a["dl"][:, mi("LW"), ci(c)]
            out["paired_vs_LW"][m][c] = {"mean": _mean(d), "mcse": _mcse(d), "sd": float(np.nanstd(d, ddof=1))}
    idx = [mi(m) for m in CORE]
    for c in ("U", "C1"):
        taus = []
        for r in range(a["dl"].shape[0]):
            f, d = a["frob"][r, idx], a["dl"][r, idx, ci(c)]
            ok = ~(np.isnan(f) | np.isnan(d))
            if ok.sum() >= 3:
                taus.append(stats.kendalltau(f[ok], d[ok]).statistic)
        taus = np.array(taus, float)
        out["rank_agreement"][c] = {"kendall_tau_mean": _mean(taus), "mcse": _mcse(taus),
                                    "share_perfect": float(np.mean(taus > 0.999)) if len(taus) else float("nan"),
                                    "replications": int(len(taus))}
    rng = np.random.default_rng(seed)
    R = a["dl"].shape[0]

    def spread(rows, c):
        means = np.nanmean(a["dl"][rows][:, idx, ci(c)], axis=0)
        return float(np.nanmax(means) - np.nanmin(means))
    allrows = np.arange(R)
    for c in ("C1", "C2"):
        base = spread(allrows, "U")
        val = spread(allrows, c) / base if base > 0 else float("nan")
        boot = [spread(b, c) / spread(b, "U") for b in (rng.integers(0, R, R) for _ in range(500))]
        out["attenuation"][c + "_over_U"] = {"ratio": val, "bootstrap_se": float(np.nanstd(boot, ddof=1))}
    true_s = a["true_var"][:, mi("S"), ci("U")]
    forecasts = {m: (a["pred_var"][:, mi(m), ci("U")], a["true_var"][:, mi(m), ci("U")])
                 for m in ("S", "LW", "SPEC", "QIS", "ORC")}
    forecasts["SC"] = (a["sc_pred"], true_s)
    abs_sc = np.abs(np.log(forecasts["SC"][0] / forecasts["SC"][1]))
    for m, (pred, true) in forecasts.items():
        lr = np.log(pred / true)
        rom, rom_se = _ratio_of_means(pred, true, seed=seed)
        out["r5"][m] = {"log_ratio_mean": _mean(lr), "log_ratio_mcse": _mcse(lr), "log_ratio_median": _median(lr),
                        "ratio_of_means": rom, "ratio_of_means_se": rom_se,
                        "abs_log_minus_SC_mean": _mean(np.abs(lr) - abs_sc),
                        "abs_log_minus_SC_mcse": _mcse(np.abs(lr) - abs_sc)}
    return out
