"""Descriptive outcomes of walk-forward strategy paths (protocol Study B1/B2)."""

import numpy as np

ANNUAL = 252


def max_drawdown(returns):
    wealth = np.cumprod(1.0 + returns)
    peak = np.maximum.accumulate(np.concatenate([[1.0], wealth]))[1:]
    return float(np.max(1.0 - wealth / peak))


def summarize_path(path, hold, decisions, dates, cost=0.0005):
    g = path.gross
    ok = np.isfinite(g)
    out = {"days": int(ok.sum()), "holding_days": int(len(g)),
           "complete": bool(ok.all()),          # False: fewer days than the comparison set
           "failures": len(path.failures)}
    g = g[ok]
    v = path.forecast[ok]
    out["ann_vol"] = float(np.sqrt(ANNUAL * g.var(ddof=1)))
    out["missing_forecasts"] = int((~np.isfinite(v)).sum())   # reported, never silently dropped
    fv = np.isfinite(v)
    if fv.any():
        # On the days with a forecast; the count of excluded days is reported beside them.
        gv, vv = g[fv], v[fv]
        out["calibration_ratio"] = float(gv.var(ddof=1) / vv.mean())
        out["ell"] = float(np.log(np.sum(gv ** 2)) - np.log(np.sum(vv)))
        out["qlike"] = float(np.mean(np.log(vv) + gv ** 2 / vv))
        out["forecast_days"] = int(fv.sum())
    t = path.targets
    good = np.isfinite(t).all(axis=1)
    out["turnover_one_way_monthly"] = float(np.mean(path.traded[1:]) / 2.0)
    out["enh"] = float(np.mean(1.0 / np.sum(t[good] ** 2, axis=1)))
    out["max_weight"] = float(np.mean(np.max(t[good], axis=1)))
    out["short_share"] = float(np.mean(np.sum(np.clip(t[good], None, 0), axis=1)))
    net = path.net(cost, hold, decisions)[ok]
    out["net_wealth_5bp"] = float(np.prod(1.0 + net))
    out["max_drawdown_5bp"] = max_drawdown(net)
    years = np.asarray(dates)[hold][ok].astype("datetime64[Y]").astype(int) + 1970
    decades = {}
    for d0 in range(int(years.min() // 10 * 10), int(years.max()) + 1, 10):
        m = (years >= d0) & (years < d0 + 10)
        if m.sum() > 60:
            row = {"ann_vol": float(np.sqrt(ANNUAL * g[m].var(ddof=1)))}
            mv = m & fv
            if mv.sum() > 60:
                row["calibration_ratio"] = float(g[mv].var(ddof=1) / v[mv].mean())
            decades[f"{d0}s"] = row
    out["decades"] = decades
    return out
