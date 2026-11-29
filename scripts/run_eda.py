"""Pre-modelling data audit and EDA on development data only (B1 1971-03-12..1989-12-29,
B2 warm-up 2016-06-02..2018-05-31). Descriptive; no portfolio outcome or estimator
comparison is computed.

Usage: python scripts/run_eda.py --run-id <id>
Writes reports/runs/eda/<id>/{results.json, manifest.json, eda_summary.md, fig_*.pdf/png}.
Never overwrites an existing run directory.
"""

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import time

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_v, "1")      # single process, one BLAS thread
import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402
import numpy as np  # noqa: E402
import scipy  # noqa: E402
from scipy import stats  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from robust_portfolio import eda  # noqa: E402
from robust_portfolio.inference.garch import fit_garch11  # noqa: E402
from robust_portfolio.simulation.population import make_population  # noqa: E402
from robust_portfolio.simulation.study_a import make_a5_population  # noqa: E402

FRENCH = ROOT / "data/sources/french/2026-11-13/49_Industry_Portfolios_daily_CSV.zip"
# B2 version: v3 (amendment A6, weekly de-duplication) by default; v2 reproduces the first EDA run.
B2_VERSIONS = {v: (ROOT / f"data/work/b2/{v}/b2_panel_returns.npz",
                   ROOT / f"reports/provenance/data/b2_universe_2026-11-14_{v}.json",
                   ROOT / f"reports/provenance/data/b2_panel_2026-11-14_{v}.json") for v in ("v2", "v3")}
B2_NPZ, UNIVERSE_V2, PANEL_V2 = B2_VERSIONS["v3"]   # names kept from v2; set by main(b2_version)
UNIVERSE_V1 = ROOT / "reports/provenance/data/b2_universe_2026-11-13.json"   # stage counts only
STAGE1 = ROOT / "data/work/b2/stage1.json"                                    # families and priority only
FRENCH_RECORD = ROOT / "reports/provenance/data/french_49_daily_2026-11-13.json"
SIZE_V4 = ROOT / "reports/runs/size_study/size_study_b_v4_confirm.json"     # null GARCH fits (simulation input)
CODE = ("src/robust_portfolio/eda.py", "scripts/run_eda.py", "tests/eda/test_eda.py",
        "src/robust_portfolio/data/french.py", "src/robust_portfolio/data/b2_returns.py",
        "src/robust_portfolio/inference/garch.py", "src/robust_portfolio/simulation/population.py",
        "src/robust_portfolio/simulation/study_a.py")
SEED = 20261114
HILL_FRACTIONS = (0.025, 0.05)        # primary k = floor(2.5% n); sensitivity 5%
SIZE_NULL_PERSISTENCE = 0.98          # GARCH persistence of the amendment A4 size-study nulls
STUDY_A_N = (63, 126, 252, 504)

# Flag rules fixed before the first run (they decide "concern" vs "confirmatory").
RULES = {
    "Q1": "concern if the median Hill alpha (k = 2.5% n) of a panel is below 4, or if more than 25% of its "
          "assets have the iid 95% CI upper bound below 4; also report whether the panel median lies below "
          "the 5th percentile of the same Hill rule applied to iid t(5) samples of the same n",
    "Q2": "confirmatory for the EWC choice if the EW |r| ACF stays above the iid 95% band at lag 20; concern "
          "for the size-study null grid if the median fitted GARCH persistence exceeds 0.98",
    "Q3": "concern for SPEC's fixed Gaussian edge if the 95th percentile of the circular-shift null largest "
          "eigenvalue exceeds the MP edge by more than 10%",
    "Q4": "concern (non-stationarity) if the max/min ratio of the rolling 252-day lambda1 share exceeds 1.5",
    "Q5": "concern for LW's scaled-identity target if the max/min annualized volatility ratio exceeds 10",
    "Q6": "confirmatory of block structure if the mean within-family correlation exceeds the mean "
          "between-family correlation by at least 0.2; concern if any |off-diagonal correlation| > 0.95",
    "Q7": "concern if any B1 value is missing in the development window, or if any B2 product has more "
          "than 5% exactly-zero warm-up returns",
    "Q8": "informative only (no flag)",
}

BLUE, ORANGE, GREEN, YELLOW, PINK, DGREEN, PURPLE = ("#2a78d6", "#eb6834", "#1baf7a", "#eda100",
                                                      "#e87ba4", "#008300", "#6250d6")
INK, MUTED, GRID = "#1f1f1e", "#8a8984", "#e6e5e0"
CLASS_COLOR = dict(zip(eda.CLASS_ORDER, (BLUE, PINK, ORANGE, YELLOW, GREEN, PURPLE)))
CLASS_MARKER = dict(zip(eda.CLASS_ORDER, ("o", "D", "s", "^", "v", "P")))


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def git(*args):
    return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True).stdout


def style():
    plt.rcParams.update({"font.size": 8, "axes.titlesize": 8.5, "axes.labelsize": 8, "legend.fontsize": 7,
                         "xtick.labelsize": 7, "ytick.labelsize": 7, "axes.spines.top": False,
                         "axes.spines.right": False, "axes.edgecolor": MUTED, "xtick.color": MUTED,
                         "ytick.color": MUTED, "axes.labelcolor": INK, "axes.titlecolor": INK,
                         "legend.frameon": False, "font.family": "DejaVu Sans", "pdf.fonttype": 42})


def finish(ax, grid_axis="y"):
    if grid_axis:
        ax.grid(axis=grid_axis, color=GRID, lw=0.6)
    ax.set_axisbelow(True)


def save(fig, out, name):
    for ext in ("pdf", "png"):
        fig.savefig(out / f"{name}.{ext}", dpi=200, bbox_inches="tight")
    plt.close(fig)


def q(x, ps=(0, 5, 25, 50, 75, 95, 100)):
    x = np.asarray(x, float)
    return {f"p{p}": float(np.percentile(x, p)) for p in ps}


def fnum(x, d=2):
    return f"{x:.{d}f}"


# --------------------------------------------------------------------------- questions

def q1_tails(b1, b2, b2_class, b1_no87, rng):
    out = {}
    refs = {}
    for name, x in (("B1", b1.returns), ("B1_excl_1987Q4", b1_no87), ("B2", b2.returns)):
        n, p = x.shape
        mom = eda.moments(x)
        res = {"n": n, "p": p, "skewness": q(mom["skewness"]), "excess_kurtosis": q(mom["excess_kurtosis"])}
        for frac in HILL_FRACTIONS:
            k = eda.hill_k(n, frac)
            est = np.array([eda.hill(x[:, j], k) for j in range(p)])
            a, se = est[:, 0], est[:, 1]
            upper = a + 1.96 * se
            res[f"hill_k{frac}"] = {
                "k": k, "alpha": q(a), "share_alpha_below_4": float(np.mean(a < 4)),
                "share_ci_upper_below_4": float(np.mean(upper < 4)),
                "share_alpha_below_2": float(np.mean(a < 2)),
                "per_asset_alpha": a.tolist(), "per_asset_se": se.tolist()}
            if name != "B1_excl_1987Q4":
                key = (name, n, k)
                refs[key] = {f"t{df}": eda.hill_reference(df, n, k, 400 if n > 2000 else 1000, rng)
                             for df in (3, 4, 5)}
                res[f"hill_k{frac}"]["iid_t_reference"] = {
                    d: {"p5": float(np.percentile(v, 5)), "p50": float(np.median(v)),
                        "p95": float(np.percentile(v, 95))} for d, v in refs[key].items()}
                med = float(np.median(a))
                res[f"hill_k{frac}"]["median_below_t5_p5"] = bool(med < np.percentile(refs[key]["t5"], 5))
        out[name] = res
    a = np.array(out["B2"]["hill_k0.025"]["per_asset_alpha"])
    out["B2"]["hill_alpha_median_by_class"] = {c: float(np.median(a[b2_class == c]))
                                               for c in eda.CLASS_ORDER if np.any(b2_class == c)}
    flags = {}
    for name in ("B1", "B2"):
        h = out[name]["hill_k0.025"]
        flags[name] = bool(h["alpha"]["p50"] < 4 or h["share_ci_upper_below_4"] > 0.25)
    out["flag_concern"] = flags
    return out, refs


def q2_dependence(b1, b2):
    out = {}
    for panel in (b1, b2):
        x = panel.returns
        n, p = x.shape
        ew = x.mean(axis=1)
        lb_r = np.array([eda.ljung_box(x[:, j], 20)[1] for j in range(p)])
        lb_r2 = np.array([eda.ljung_box(x[:, j] ** 2, 20)[1] for j in range(p)])
        lag1 = np.array([eda.acf(x[:, j], 1)[0] for j in range(p)])
        fits = [fit_garch11(x[:, j]) for j in range(p)]
        pers = np.array([f.persistence for f in fits])
        conv = np.array([f.converged for f in fits])
        ew_fit = fit_garch11(ew)
        abs_acf = eda.acf(np.abs(ew), 100)
        res = {
            "n": n, "band_95_iid": 1.96 / np.sqrt(n),
            "ew_acf_r": eda.acf(ew, 100).tolist(), "ew_acf_abs": abs_acf.tolist(),
            "ew_acf_sq": eda.acf(ew**2, 100).tolist(),
            "ew_lag1_autocorr": float(eda.acf(ew, 1)[0]),
            "ew_abs_acf_at_lags": {str(h): float(abs_acf[h - 1]) for h in (1, 5, 20, 60, 100)},
            "ew_abs_acf_first_lag_inside_band": next((h + 1 for h, v in enumerate(abs_acf)
                                                      if abs(v) < 1.96 / np.sqrt(n)), None),
            "asset_lag1_autocorr": q(lag1),
            "share_ljungbox20_r_p_lt_0.05": float(np.mean(lb_r < 0.05)),
            "share_ljungbox20_r2_p_lt_0.05": float(np.mean(lb_r2 < 0.05)),
            "garch_converged": int(conv.sum()), "garch_fits": p,
            "garch_persistence": q(pers[conv]),
            "garch_persistence_per_asset": pers.tolist(),
            "garch_alpha_median": float(np.median([f.alpha for f, c in zip(fits, conv) if c])),
            "share_persistence_above_0.98": float(np.mean(pers[conv] > SIZE_NULL_PERSISTENCE)),
            "share_persistence_at_bound_0.999": float(np.mean(pers[conv] > 0.999)),
            "share_gaussian_garch_fourth_moment_index_ge_1": float(np.mean(
                [3 * f.alpha**2 + 2 * f.alpha * f.beta + f.beta**2 >= 1 for f, c in zip(fits, conv) if c])),
            "ew_garch": {"alpha": ew_fit.alpha, "beta": ew_fit.beta, "persistence": ew_fit.persistence,
                         "converged": ew_fit.converged,
                         "half_life_days": float(np.log(0.5) / np.log(ew_fit.persistence))},
        }
        res["flag_confirm_ewc"] = bool(abs_acf[19] > 1.96 / np.sqrt(n))
        res["flag_concern_null_grid"] = bool(np.median(pers[conv]) > SIZE_NULL_PERSISTENCE)
        out[panel.name] = res
    return out


def _spec_json(s):
    return {k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in s.items()}


def q3_spectra(b1, b2, b1_no87, b2_class, rng):
    out = {}
    s_b1 = eda.spectrum_summary(b1.returns)
    s_b1x = eda.spectrum_summary(b1_no87)
    s_b2 = eda.spectrum_summary(b2.returns)
    s_b2_first = eda.spectrum_summary(b2.returns[:252])
    s_b2_last = eda.spectrum_summary(b2.returns[-252:])
    roll = eda.rolling_spectra(b1, 252)
    null_b1 = eda.circular_shift_null(b1.returns, 200, rng)
    null_b2 = eda.circular_shift_null(b2.returns, 200, rng)
    ends = np.linspace(0, len(roll["end_dates"]) - 1, 50).astype(int)
    rows = eda.month_end_rows(b1.dates)
    rows = rows[rows >= 251]
    null_252 = np.concatenate([eda.circular_shift_null(b1.returns[rows[i] - 251:rows[i] + 1], 20, rng)
                               for i in ends])
    null_b2_252 = eda.circular_shift_null(b2.returns[-252:], 200, rng)
    for key, s, null in (("B1_full_dev", s_b1, null_b1), ("B1_excl_1987Q4", s_b1x, None),
                         ("B2_warmup_503", s_b2, null_b2), ("B2_warmup_first_252", s_b2_first, None),
                         ("B2_warmup_last_252", s_b2_last, null_b2_252)):
        d = _spec_json(s)
        if null is not None:
            d["circular_shift_null_lambda_max"] = {"reps": int(null.size), "p50": float(np.median(null)),
                                                   "p95": float(np.percentile(null, 95))}
            d["null_p95_over_mp_edge"] = float(np.percentile(null, 95) / s["mp_edge"])
            d["n_above_null_p95"] = int(np.sum(s["eigenvalues"] > np.percentile(null, 95)))
            d["eigenvalues_between_mp_and_noise_edge"] = d["n_above_edge"] - d["n_above_null_p95"]
            d["circular_shift_min_lag_days"] = eda.shift_gap(s["n"], s["p"])
            g = eda.iid_gaussian_lambda_max(s["n"], s["p"], 200, rng)
            d["iid_gaussian_lambda_max_p95"] = float(np.percentile(g, 95))
            d["null_p95_over_gaussian_p95"] = float(np.percentile(null, 95) / np.percentile(g, 95))
        out[key] = d
    spectra = roll["spectra"]
    out["B1_rolling_252"] = {
        "windows": int(spectra.shape[0]), "mp_edge": roll["edge"],
        "n_above_edge": q(roll["n_above_edge"]),
        "median_spectrum": np.median(spectra, axis=0).tolist(),
        "p10_spectrum": np.percentile(spectra, 10, axis=0).tolist(),
        "p90_spectrum": np.percentile(spectra, 90, axis=0).tolist(),
        "circular_shift_null_lambda_max": {"reps": int(null_252.size), "p50": float(np.median(null_252)),
                                           "p95": float(np.percentile(null_252, 95))},
        "null_p95_over_mp_edge": float(np.percentile(null_252, 95) / roll["edge"]),
        "circular_shift_min_lag_days": eda.shift_gap(252, 49), "null_windows": int(ends.size),
    }
    noise = float(np.percentile(null_252, 95))
    between = ((spectra > roll["edge"]) & (spectra <= noise)).sum(axis=1)
    out["B1_rolling_252"]["eigenvalues_between_mp_and_noise_edge"] = q(between)
    out["B1_rolling_252"]["share_windows_with_any_between"] = float(np.mean(between > 0))
    g = eda.iid_gaussian_lambda_max(252, 49, 1000, rng)
    out["B1_rolling_252"]["iid_gaussian_lambda_max_p95"] = float(np.percentile(g, 95))
    out["B1_rolling_252"]["null_p95_over_gaussian_p95"] = float(np.percentile(null_252, 95) / np.percentile(g, 95))
    # covariance (not correlation) leading eigenvector of B2: who carries it?
    cov = np.cov(b2.returns, rowvar=False)
    w, v = np.linalg.eigh(cov)
    lead = v[:, -1] ** 2
    crypto = np.array([s in ("BTC", "ETH") for s in b2.symbols])
    out["B2_covariance_leading_eigvec"] = {
        "lambda1_share_of_trace": float(w[-1] / w.sum()),
        "squared_loading_on_BTC_ETH": float(lead[crypto].sum()),
        "correlation_lambda1_squared_loading_on_equity": float(
            (np.linalg.eigh(eda.correlation(b2.returns))[1][:, -1] ** 2)[b2_class == "Equity"].sum()),
    }
    flags = {k: bool(out[k]["null_p95_over_mp_edge"] > 1.10)
             for k in ("B1_full_dev", "B1_rolling_252", "B2_warmup_503", "B2_warmup_last_252")}
    out["flag_concern_spec_edge"] = flags
    return out, roll, (null_b1, null_252, null_b2)


def q4_stability(b1, roll):
    ew = b1.returns.mean(axis=1)
    rows = eda.month_end_rows(b1.dates)
    rows = rows[rows >= 251]
    ew_vol = np.array([np.std(ew[r - 251:r + 1], ddof=1) * np.sqrt(252) for r in rows])
    share = roll["lambda1_share"]
    corr = roll["mean_corr"]
    pre87 = roll["end_dates"] < np.datetime64("1987-10-01")
    out = {
        "windows": int(share.size), "first_end": str(roll["end_dates"][0]), "last_end": str(roll["end_dates"][-1]),
        "lambda1_share": q(share), "mean_corr": q(corr),
        "lambda1_share_max_over_min": float(share.max() / share.min()),
        "lambda1_share_pre_oct1987_range": [float(share[pre87].min()), float(share[pre87].max())],
        "argmin_date": str(roll["end_dates"][np.argmin(share)]),
        "argmax_date": str(roll["end_dates"][np.argmax(share)]),
        "spearman_lambda1_share_vs_ew_vol": float(stats.spearmanr(share, ew_vol)[0]),
        "ew_vol_annualized": q(ew_vol),
        "participation_ratio": q(roll["participation_ratio"]),
        "series": {"end_dates": [str(d) for d in roll["end_dates"]], "lambda1_share": share.tolist(),
                   "mean_corr": corr.tolist(), "ew_vol": ew_vol.tolist(),
                   "n_above_edge": roll["n_above_edge"].tolist()},
    }
    out["flag_concern_nonstationary"] = bool(out["lambda1_share_max_over_min"] > 1.5)
    return out


def q5_scale(b1, b2, b2_class, b2_family):
    out = {}
    for panel in (b1, b2):
        v = eda.annualized_vol(panel.returns)
        var = v**2
        res = {"annualized_vol": q(v), "max_over_min_vol": float(v.max() / v.min()),
               "max_over_min_variance": float(var.max() / var.min()),
               "argmax": panel.symbols[int(np.argmax(v))], "argmin": panel.symbols[int(np.argmin(v))],
               "lw_target_variance_over_median_variance": float(var.mean() / np.median(var)),
               "lw_target_equivalent_vol": float(np.sqrt(var.mean())), "median_vol": float(np.median(v)),
               "per_asset_vol": dict(zip(panel.symbols, v.tolist()))}
        if panel.name == "B2":
            crypto = np.array([s in ("BTC", "ETH") for s in panel.symbols])
            res["trace_share_BTC_ETH"] = float(var[crypto].sum() / var.sum())
            res["lw_target_variance_over_median_excl_crypto"] = float(var[~crypto].mean() / np.median(var[~crypto]))
            res["max_over_min_vol_excl_crypto"] = float(v[~crypto].max() / v[~crypto].min())
            res["median_vol_by_class"] = {c: float(np.median(v[b2_class == c])) for c in eda.CLASS_ORDER}
            res["lw_target_variance_over_median_bond_variance"] = float(var.mean() / np.median(var[b2_class == "Bonds"]))
            res["share_assets_with_variance_below_target_over_4"] = float(np.mean(var < var.mean() / 4))
            fam = np.array(b2_family)
            res["median_vol_by_family"] = {f: float(np.median(v[fam == f])) for f in sorted(set(b2_family))}
        res["flag_concern_lw_scale"] = bool(res["max_over_min_vol"] > 10)
        out[panel.name] = res
    return out


def q6_blocks(b2, b2_family, b2_class):
    r = eda.correlation(b2.returns)
    order = eda.family_order(b2.symbols, dict(zip(b2.symbols, b2_family)), r)
    fam = np.array(b2_family)[order]
    names, m = eda.family_average_correlation(r[np.ix_(order, order)], fam)
    wb_f = eda.within_between(r, b2_family)
    wb_c = eda.within_between(r, b2_class)
    mx, (i, j) = eda.max_abs_offdiag(r)
    a = np.abs(r - np.eye(r.shape[0]))
    iu = np.triu_indices_from(a, 1)
    top = np.argsort(a[iu])[::-1][:5]
    out = {
        "family_order": names, "family_average_correlation": m.tolist(),
        "within_between_family": wb_f, "within_between_class": wb_c,
        "max_abs_offdiag": {"value": mx, "pair": [b2.symbols[i], b2.symbols[j]]},
        "top5_abs_pairs": [[b2.symbols[iu[0][t]], b2.symbols[iu[1][t]], float(r[iu[0][t], iu[1][t]])]
                           for t in top],
        "share_negative_pairs": float(np.mean(r[iu] < 0)),
        "family_counts": {f: int(np.sum(fam == f)) for f in names},
    }
    cnames, cm = eda.family_average_correlation(r, b2_class)
    out["class_average_correlation"] = {"order": cnames, "matrix": cm.tolist()}
    cls = np.asarray(b2_class)
    def block(a, b):
        return float(r[np.ix_(cls == a, cls == b)].mean())
    out["mean_corr_equity_bonds"] = block("Equity", "Bonds")
    out["mean_corr_crypto_noncrypto"] = float(r[np.ix_(cls == "Crypto", cls != "Crypto")].mean())
    out["corr_BTC_ETH"] = float(r[b2.symbols.index("BTC"), b2.symbols.index("ETH")])
    out["bond_family_mean_corr_with_equity"] = {
        f: float(r[np.ix_(np.array(b2_family) == f, cls == "Equity")].mean())
        for f in sorted(set(b2_family)) if eda.ASSET_CLASS[f] == "Bonds"}
    out["flag_confirm_blocks"] = bool(wb_f["within_mean"] - wb_f["between_mean"] >= 0.2)
    out["flag_concern_near_duplicate"] = bool(mx > 0.95)
    return out, r, order, names, m, fam


def q7_quality(b1_audit, b2, uni, pan, uni_v1, stage1):
    counts = uni_v1["counts"]
    prio = set(stage1["priority"])
    excluded = uni.get("excluded_v2", uni.get("excluded"))
    excl, dup, val, keep = (set(excluded), set(uni["dropped_as_duplicates"]),
                            set(uni["validation_failed"]), set(uni["universe"]))
    disjoint = not (excl & dup or excl & val or excl & keep or dup & val or dup & keep or val & keep)
    reasons = {"stale (no trade within 60 min of close)": 0, "no regular-session trade >= 5 sessions": 0,
               "cash-like (amendment A4)": 0}
    for v in excluded.values():
        if v.startswith("stale"):
            reasons["stale (no trade within 60 min of close)"] += 1
        elif v.startswith("no regular-session trade"):
            reasons["no regular-session trade >= 5 sessions"] += 1
        elif v.startswith("cash-like"):
            reasons["cash-like (amendment A4)"] += 1
        else:
            reasons.setdefault("other", 0)
            reasons["other"] += 1
    funnel = [
        ["Alpaca directory exchange-traded products", counts["directory_etps"]],
        ["with a bar on 2016-06-01", counts["bar_on_2016_06_01"]],
        ["metadata-eligible", counts["metadata_eligible"]],
        ["passed stage-1 coverage and liquidity (incl. BTC, ETH)", counts["passed_stage1_incl_crypto"]],
        ["after exclusions (amendment A4: stale/no-trade, cash-like)", len(prio - excl)],
        ["after near-duplicate removal (|rho| > 0.95; daily, and weekly in v3)", len(prio - excl - dup)],
        ["after validation failures", len(prio - excl - dup - val)],
        ["final universe (priority cap p = 200)", len(keep)],
    ]
    carried = pan["carried_sessions_per_product"]
    cq = uni["close_quality"]
    stale10 = np.array([v["share_stale_over_10min"] for v in cq.values()])
    ext = pan["extreme_returns_abs_gt_0.25"]
    in_warm = [e for e in ext if eda.B2_WARMUP[0] <= e["date"] <= eda.B2_WARMUP[1]]
    zeros = np.mean(b2.returns == 0.0, axis=0)
    out = {
        "B1": b1_audit,
        "B2_funnel": funnel, "B2_sets_disjoint": disjoint,
        "B2_not_reached_beyond_cap": len(prio - excl - dup - val - keep),
        "B2_v2_exclusion_reasons": reasons, "B2_validation_failed": len(val), "B2_dropped_duplicates": len(dup),
        "B2_carried_sessions_full_panel_record": {
            "period": f"{pan['first_return']}..{pan['last_return']}",
            "products_with_any": int(sum(v > 0 for v in carried.values())),
            "total": int(sum(carried.values())), "max": int(max(carried.values())),
            "top5": sorted(carried.items(), key=lambda kv: -kv[1])[:5]},
        "B2_close_staleness_record": {"share_stale_over_10min": q(stale10),
                                      "products_with_share_over_1pct": int(np.sum(stale10 > 0.01))},
        "B2_extreme_abs_gt_25pct_record": {
            "count_full_panel": len(ext), "count_in_warmup": len(in_warm),
            "warmup_events": [[e["symbol"], e["date"], e["action_on_date"]] for e in in_warm],
            "with_action_on_date": int(sum(e["action_on_date"] for e in ext))},
        "B2_warmup_zero_return_share": q(zeros),
        "B2_warmup_zero_return_top5": sorted(zip(b2.symbols, zeros.tolist()), key=lambda kv: -kv[1])[:5],
        "B2_products_zero_share_over_5pct": [s for s, z in zip(b2.symbols, zeros) if z > 0.05],
        "B2_zero_over_5pct_median_vol": float(np.median(eda.annualized_vol(b2.returns)[zeros > 0.05])),
        "B2_all_median_vol": float(np.median(eda.annualized_vol(b2.returns))),
        "B2_spearman_zero_share_vs_vol": float(stats.spearmanr(zeros, eda.annualized_vol(b2.returns))[0]),
        "B2_zero_over_5pct_record_staleness": {s: cq[s]["share_stale_over_10min"]
                                               for s, z in zip(b2.symbols, zeros) if z > 0.05 and s in cq},
        "B2_zero_over_5pct_vol": {s: float(v) for s, z, v in zip(b2.symbols, zeros, eda.annualized_vol(b2.returns))
                                  if z > 0.05},
        "B2_close_staleness_top5": sorted(((k, v["share_stale_over_10min"]) for k, v in cq.items()),
                                          key=lambda kv: -kv[1])[:5],
        "B2_warmup_max_abs_return": {"value": float(np.abs(b2.returns).max()),
                                     "symbol": b2.symbols[int(np.argmax(np.abs(b2.returns).max(axis=0)))]},
    }
    out["flag_concern"] = bool(b1_audit["missing_cells_in_development_window"] > 0 or np.any(zeros > 0.05))
    return out


def q8_dimension(b1, b2, q3, roll):
    out = {}
    keys = ("participation_ratio", "participation_ratio_bias_corrected", "effective_rank",
            "participation_ratio_inverse_spectrum", "condition_number", "n_above_edge", "lambda1_share", "p", "n")
    for name, src in (("B1_full_dev", q3["B1_full_dev"]), ("B2_warmup_503", q3["B2_warmup_503"]),
                      ("B2_warmup_last_252", q3["B2_warmup_last_252"])):
        out[name] = {k: src[k] for k in keys}
    out["B1_rolling_252_median_PR"] = float(np.median(roll["participation_ratio"]))
    pops = {"A1": make_population("A1", 49).covariance, "A2": make_population("A2", 49).covariance,
            "A3": make_population("A3", 49).covariance, "A5": make_a5_population(b1.returns).covariance}
    for name, c in pops.items():
        d = np.sqrt(np.diag(c))
        lam = np.linalg.eigvalsh(c / d[:, None] / d[None, :])[::-1]
        out[f"population_{name}_correlation"] = {
            "participation_ratio": eda.participation_ratio(lam), "effective_rank": eda.effective_rank(lam),
            "participation_ratio_inverse_spectrum": eda.participation_ratio(1 / lam),
            "condition_number": float(lam[0] / lam[-1]), "lambda1_share": float(lam[0] / 49),
            "eigenvalues_above_bbp_1_plus_sqrt_q": {str(n): int(np.sum(lam > 1 + np.sqrt(49 / (n - 1))))
                                                    for n in STUDY_A_N}}
    out["study_a_q_effective"] = {str(n): 49 / (n - 1) for n in STUDY_A_N}
    return out


# --------------------------------------------------------------------------- figures

def fig_q1(out, res, refs, b1, b2, b2_class):
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.0), constrained_layout=True,
                             gridspec_kw={"width_ratios": [1, 1.6]})
    for ax, name, panel in ((axes[0], "B1", b1), (axes[1], "B2", b2)):
        h = res["Q1"][name]["hill_k0.025"]
        a, se = np.array(h["per_asset_alpha"]), np.array(h["per_asset_se"])
        o = np.argsort(a)
        x = np.arange(a.size)
        ref = h["iid_t_reference"]["t5"]
        ax.axhspan(ref["p5"], ref["p95"], color=GRID, lw=0, zorder=0, label="iid t(5): 5-95% of Hill rule")
        ax.axhline(4, color=INK, lw=0.8, ls="--", zorder=1, label="alpha = 4 (4th moment boundary)")
        if name == "B1":
            ax.errorbar(x, a[o], yerr=1.96 * se[o], fmt="o", ms=3, color=BLUE, ecolor=BLUE, elinewidth=0.6,
                        capsize=0, markeredgecolor="white", markeredgewidth=0.4, label="industry, iid 95% CI")
        else:
            cls = b2_class[o]
            for c in eda.CLASS_ORDER:      # no error bars: with k = 12 they span most of the axis
                m = cls == c
                ax.plot(x[m], a[o][m], CLASS_MARKER[c], ms=3.4, color=CLASS_COLOR[c], markeredgecolor="white",
                        markeredgewidth=0.3, label=c)
        n, k = res["Q1"][name]["n"], h["k"]
        title = ("B1 industries, 1971-03-12..1989-12-29" if name == "B1" else "B2 products, warm-up 2016-06..2018-05")
        note = "" if name == "B1" else " (iid CI half-width ~ 0.57 alpha)"
        ax.set_title(f"{title}\nHill tail index of |r|, n = {n}, k = {k}{note}", loc="left")
        ax.set_xlabel("assets, sorted by estimate")
        ax.set_xticks([])
        ax.set_ylim(0, 9 if name == "B1" else max(12.0, float(np.ceil(a.max() + 0.5))))
        finish(ax)
    axes[0].set_ylabel("tail index alpha")
    axes[0].legend(loc="upper left", fontsize=6.3)
    axes[1].legend(loc="upper left", ncol=2, fontsize=6.3)
    save(fig, out, "fig_q1_tails")


def fig_q2(out, res):
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.6), constrained_layout=True,
                             gridspec_kw={"width_ratios": [1, 1, 0.8]})
    lags = np.arange(1, 101)
    for ax, name, title in ((axes[0], "B1", "B1 EW average, 1971-89"), (axes[1], "B2", "B2 EW average, warm-up")):
        r = res["Q2"][name]
        band = r["band_95_iid"]
        ax.axhspan(-band, band, color=GRID, lw=0, zorder=0)
        ax.axhline(0, color=MUTED, lw=0.6)
        ax.vlines(lags, 0, r["ew_acf_r"], color=MUTED, lw=0.9, label="r")
        ax.plot(lags, r["ew_acf_abs"], color=BLUE, lw=1.4, label="|r|")
        ax.set_title(f"{title}\nACF, n = {r['n']} (grey: iid 95% band)", loc="left")
        ax.set_xlabel("lag (trading days)")
        ax.set_ylim(-0.15, 0.45)
        finish(ax)
    axes[0].set_ylabel("autocorrelation")
    axes[0].legend(loc="upper right")
    ax = axes[2]
    for i, (name, c) in enumerate((("B1", BLUE), ("B2", ORANGE))):
        pers = np.array(res["Q2"][name]["garch_persistence_per_asset"])
        jitter = np.random.default_rng(i).uniform(-0.18, 0.18, pers.size)
        ax.scatter(i + jitter, pers, s=6, color=c, alpha=0.7, lw=0)
        ax.plot([i - 0.28, i + 0.28], [np.median(pers)] * 2, color=INK, lw=1.2)
    ax.axhline(SIZE_NULL_PERSISTENCE, color=INK, lw=0.8, ls="--")
    ax.text(1.42, SIZE_NULL_PERSISTENCE - 0.02, "size study v3\nnull 0.98", fontsize=6, va="top", color=INK)
    ax.set_xticks([0, 1])
    ax.set_xticklabels([f"B1\n(n = {res['Q2']['B1']['n']:,})", f"B2\n(n = {res['Q2']['B2']['n']})"])
    ax.set_xlim(-0.5, 1.9)
    ax.set_ylim(min(0.6, np.min(res["Q2"]["B2"]["garch_persistence_per_asset"]) - 0.02), 1.005)
    ax.set_title("GARCH(1,1) persistence\nalpha + beta per asset (bar: median)", loc="left")
    finish(ax)
    save(fig, out, "fig_q2_dependence")


def fig_q3(out, res, nulls):
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.7), constrained_layout=True)
    q3 = res["Q3"]
    panels = ((axes[0], "B1_full_dev", "B1, full development", nulls[0]),
              (axes[1], "B1_rolling_252", "B1, rolling n = 252 (median, 10-90%)", nulls[1]),
              (axes[2], "B2_warmup_503", "B2, warm-up n = 503", nulls[2]))
    for ax, key, title, null in panels:
        d = q3[key]
        if key == "B1_rolling_252":
            lam = np.array(d["median_spectrum"])
            rank = np.arange(1, lam.size + 1)
            ax.fill_between(rank, d["p10_spectrum"], d["p90_spectrum"], color=BLUE, alpha=0.18, lw=0)
            p, n = 49, 252
        else:
            lam = np.array(d["eigenvalues"])
            rank = np.arange(1, lam.size + 1)
            p, n = d["p"], d["n"]
        edge = d["mp_edge"]
        ax.plot(rank, lam, "o-", ms=2.2, lw=0.8, color=BLUE, label="sample correlation eigenvalues")
        ax.axhline(edge, color=ORANGE, lw=1.0, label="MP upper edge (SPEC)")
        ax.axhline(np.percentile(null, 95), color=INK, lw=0.9, ls="--", label="circular-shift null, 95th pct")
        ax.set_yscale("log")
        ax.set_xscale("log")
        n_above = int(np.sum(lam > edge)) if key != "B1_rolling_252" else int(d["n_above_edge"]["p50"])
        ax.set_title(f"{title}\np = {p}, q = {p / (n - 1):.3f}, above edge: {n_above}", loc="left")
        ax.set_xlabel("eigenvalue rank")
        finish(ax, "both")
    axes[0].set_ylabel("eigenvalue")
    axes[0].legend(loc="upper right", fontsize=6)
    save(fig, out, "fig_q3_spectra")


def fig_q4(out, res):
    s = res["Q4"]["series"]
    t = np.array(s["end_dates"], dtype="datetime64[D]")
    fig, axes = plt.subplots(3, 1, figsize=(7.2, 4.4), sharex=True, constrained_layout=True)
    for ax, key, label, color in ((axes[0], "lambda1_share", "lambda1 / p", BLUE),
                                  (axes[1], "mean_corr", "mean pairwise corr.", ORANGE),
                                  (axes[2], "ew_vol", "EW ann. volatility", GREEN)):
        ax.plot(t, s[key], color=color, lw=1.3)
        ax.axvspan(np.datetime64("1987-10-19"), np.datetime64("1988-10-19"), color=GRID, lw=0)
        ax.set_ylabel(label)
        finish(ax)
    axes[0].set_title("B1 rolling 252-day windows at month-ends, 1972-1989 "
                      "(grey: windows containing 19 Oct 1987)", loc="left")
    save(fig, out, "fig_q4_rolling")


def fig_q5(out, res, b1, b2, b2_family):
    vols = res["Q5"]["B2"]["per_asset_vol"]
    fam = np.array(b2_family)
    key_class = {c: i for i, c in enumerate(eda.CLASS_ORDER)}
    fams = sorted(set(b2_family), key=lambda f: (key_class[eda.ASSET_CLASS[f]], np.median(
        [vols[s] for s, g in zip(b2.symbols, b2_family) if g == f])))
    fig, ax = plt.subplots(figsize=(7.2, 4.6), constrained_layout=True)
    rows = ["B1 industries (1971-89)"] + fams
    rng = np.random.default_rng(7)
    v1 = np.array(list(res["Q5"]["B1"]["per_asset_vol"].values()))
    ax.scatter(v1, np.zeros(v1.size) + rng.uniform(-0.2, 0.2, v1.size), s=9, color=MUTED, lw=0)
    for i, f in enumerate(fams, start=1):
        v = np.array([vols[s] for s, g in zip(b2.symbols, b2_family) if g == f])
        c = eda.ASSET_CLASS[f]
        ax.scatter(v, np.full(v.size, i) + rng.uniform(-0.2, 0.2, v.size), s=10, color=CLASS_COLOR[c],
                   marker=CLASS_MARKER[c], lw=0, label=c)
    h, l = ax.get_legend_handles_labels()
    uniq = dict(zip(l, h))
    ax.legend([uniq[c] for c in eda.CLASS_ORDER], eda.CLASS_ORDER, loc="center right", fontsize=6.5)
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels([r.replace("_", " ") for r in rows])
    ax.invert_yaxis()
    ax.set_xscale("log")
    ax.set_xlabel("annualized volatility (log scale)")
    ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
    r = res["Q5"]["B2"]
    ax.set_title(f"Scale heterogeneity: B2 warm-up by family (max/min vol = {r['max_over_min_vol']:.0f}, "
                 f"variance ratio {r['max_over_min_variance']:.0f}) vs B1", loc="left")
    finish(ax, "x")
    save(fig, out, "fig_q5_scale")


def fig_q6(out, res, r, order, names, m, fam):
    cmap = LinearSegmentedColormap.from_list("div", [BLUE, "#f4f3ef", ORANGE])
    fig, axes = plt.subplots(1, 2, figsize=(7.4, 3.9), constrained_layout=True,
                             gridspec_kw={"width_ratios": [1, 1]})
    ax = axes[0]
    im = ax.imshow(r[np.ix_(order, order)], cmap=cmap, vmin=-1, vmax=1, interpolation="nearest")
    bounds = np.nonzero(fam[1:] != fam[:-1])[0] + 0.5
    for b in bounds:
        ax.axhline(b, color="white", lw=0.4)
        ax.axvline(b, color="white", lw=0.4)
    ax.set_xticks([])
    cls = np.array([eda.ASSET_CLASS[f] for f in fam])
    big = [c for c in eda.CLASS_ORDER if np.sum(cls == c) >= 10]
    small = [c for c in eda.CLASS_ORDER if 0 < np.sum(cls == c) < 10]
    centers = [(np.nonzero(cls == c)[0].mean(), c.replace("Real estate / infra", "Real est.")) for c in big]
    if small:
        centers.append((np.nonzero(np.isin(cls, small))[0].mean(), ", ".join(small)))
    ax.set_yticks([c for c, _ in centers])
    ax.set_yticklabels([n for _, n in centers], fontsize=6)
    ax.tick_params(axis="y", length=0)
    ax.set_title("B2 warm-up correlation, ordered by class/family\n(within family: average-linkage clustering)",
                 loc="left")
    for s in ax.spines.values():
        s.set_visible(False)
    ax = axes[1]
    ax.imshow(m, cmap=cmap, vmin=-1, vmax=1, interpolation="nearest")
    ax.set_xticks(range(len(names)))
    ax.set_yticks(range(len(names)))
    lab = [n.replace("_", " ") for n in names]
    ax.set_xticklabels(lab, rotation=90, fontsize=5.5)
    ax.set_yticklabels(lab, fontsize=5.5)
    for i in range(len(names)):
        for j in range(len(names)):
            if np.isfinite(m[i, j]) and abs(m[i, j]) >= 0.5:
                ax.text(j, i, f"{m[i, j]:.1f}".replace("0.", "."), ha="center", va="center", fontsize=4,
                        color=INK)
    ax.set_title("Family-average correlation\n(diagonal: within-family mean)", loc="left")
    for s in ax.spines.values():
        s.set_visible(False)
    cb = fig.colorbar(im, ax=axes, shrink=0.6, pad=0.01)
    cb.outline.set_visible(False)
    cb.ax.tick_params(labelsize=6)
    save(fig, out, "fig_q6_blocks")


# --------------------------------------------------------------------------- summary

def verdict(flag_concern=None, flag_confirm=None):
    if flag_concern:
        return "**CONCERN**"
    if flag_confirm:
        return "**CONFIRMATORY**"
    return "**INFORMATIVE**"


def summary_md(res, man):
    r1, r2, r3, r4, r5, r6, r7, r8 = (res[f"Q{i}"] for i in range(1, 9))
    L = []
    w = L.append
    pct = lambda x: f"{x:.0%}"  # noqa: E731

    # ---- derived readings used in the table and the text
    b1h, b1x, b2h = r1["B1"]["hill_k0.025"], r1["B1_excl_1987Q4"]["hill_k0.025"], r1["B2"]["hill_k0.025"]
    b1h5, b2h5 = r1["B1"]["hill_k0.05"], r1["B2"]["hill_k0.05"]
    t1, t2 = b1h["iid_t_reference"], b2h["iid_t_reference"]

    def between(med, ref):
        """Which iid-t reference medians bracket an empirical Hill median."""
        m = {d: ref[d]["p50"] for d in ("t3", "t4", "t5")}
        if med < m["t3"]:
            return "heavier than t(3)"
        if med < m["t4"]:
            return "between t(3) and t(4)"
        if med < m["t5"]:
            return "between t(4) and t(5)"
        return "lighter than t(5)"

    q1_read = {"B1": between(b1h["alpha"]["p50"], t1), "B2": between(b2h["alpha"]["p50"], t2)}
    q1_concern = r1["flag_concern"]["B1"] or r1["flag_concern"]["B2"]
    v4 = r2["size_study_v4_null_fits"]
    q2_rule = r2["B1"]["flag_concern_null_grid"] or r2["B2"]["flag_concern_null_grid"]
    q2_covered = r2["B1"]["garch_persistence"]["p50"] <= v4["persistence_range"][1]
    fl3 = r3["flag_concern_spec_edge"]
    q7_zero_only = (r7["B1"]["missing_cells_in_development_window"] == 0 and r7["flag_concern"])

    w(f"# Pre-modelling data audit and EDA (run `{man['run_id']}`)\n")
    w("Descriptive analysis of development data only: **B1** French 49 industries "
      f"{man['windows']['B1']['first']}..{man['windows']['B1']['last']} ({man['windows']['B1']['rows']:,} daily "
      f"returns, p = 49) and **B2** warm-up {man['windows']['B2']['first']}..{man['windows']['B2']['last']} "
      f"({man['windows']['B2']['rows']} returns, p = 200). The loaders drop every later row right after "
      "parsing and assert the windows (`robust_portfolio.eda.assert_within`, recorded in `manifest.json`). "
      "No portfolio, strategy outcome or estimator comparison was computed; the equal-weight (EW) average "
      "below is a descriptive index of the cross-section, not a strategy. The flag rules were fixed in "
      "`scripts/run_eda.py` (`RULES`, copied into the manifest) before the first run; where the rule and the "
      "calibrated reading differ, both are shown.\n")
    w("| Q | Question | Rule verdict | Reading | Design link |\n|---|---|---|---|---|")
    rows = [
        ("Q1", "Heavy tails", verdict(q1_concern),
         f"Hill medians {b1h['alpha']['p50']:.2f} (B1) / {b2h['alpha']['p50']:.2f} (B2) < 4, but iid t(5) gives "
         f"{t1['t5']['p50']:.2f} with the same rule; B1 {q1_read['B1']}, B2 {q1_read['B2']}",
         "variance-test validity (amendment A4); t(5) DGP (A4)"),
        ("Q2", "Volatility clustering", verdict(q2_rule, r2["B1"]["flag_confirm_ewc"]),
         ("B1 median persistence " f"{r2['B1']['garch_persistence']['p50']:.3f} just above 0.98; "
          + ("covered by the v4 fitted nulls" if q2_covered else "not covered by the v4 nulls")),
         "EWC (A4.1), size-study nulls"),
        ("Q3", "Spectrum vs MP edge", verdict(any(fl3.values())),
         "noise edge / MP edge " + ", ".join(
             f"{k.replace('_', ' ')} {r3[k]['null_p95_over_mp_edge']:.2f}" for k in fl3)
         + " (iid-Gaussian p95 ≈ MP edge)",
         "SPEC edge, QIS, A3/A5"),
        ("Q4", "Stability 1971-89", verdict(r4["flag_concern_nonstationary"]),
         f"λ1/p {r4['lambda1_share']['p0']:.2f}–{r4['lambda1_share']['p100']:.2f}, Spearman with EW vol "
         f"{r4['spearman_lambda1_share_vs_ew_vol']:.2f}", "R5 calibration (ell)"),
        ("Q5", "Scale heterogeneity", verdict(r5["B2"]["flag_concern_lw_scale"]),
         f"B2 vol ratio {r5['B2']['max_over_min_vol']:.0f} (B1 {r5['B1']['max_over_min_vol']:.1f})",
         "LW target, LWZ (A4.5)"),
        ("Q6", "B2 block structure", verdict(r6["flag_concern_near_duplicate"], r6["flag_confirm_blocks"]),
         f"within {r6['within_between_family']['within_mean']:.2f} vs between "
         f"{r6['within_between_family']['between_mean']:.2f}; max |ρ| {r6['max_abs_offdiag']['value']:.3f}",
         "B1 vs B2 contrast, dedup rule"),
        ("Q7", "Data quality", verdict(r7["flag_concern"], not r7["flag_concern"]),
         ("B1 complete; B2 zero-return shares > 5% in low-vol bond funds (price discreteness)"
          if q7_zero_only else "see section"), "amendments A1 and A4"),
        ("Q8", "Effective dimension", "**INFORMATIVE**",
         f"PR {r8['B1_full_dev']['participation_ratio']:.1f} (B1), {r8['B2_warmup_503']['participation_ratio']:.1f} (B2)",
         "p/n regimes of Study A"),
    ]
    for row in rows:
        w("| " + " | ".join(row) + " |")
    w("")

    # ------------------------------------------------------------------ Q1
    w("## Q1 Marginals: how heavy-tailed are daily returns?\n")
    w("*Why.* The Study B variance tests (amendment A4) studentize centred squared returns, whose variance is a "
      "fourth moment; Study A's heavy-tail DGP A4 is a t(5). *Method.* Per asset: sample skewness and excess "
      "kurtosis; Hill estimator of the tail index of |r| with k = floor(2.5% n) (sensitivity 5%), iid "
      "standard error alpha/sqrt(k). Because Hill is biased for Student-t tails at finite k, the same rule is "
      "applied to iid t(3), t(4), t(5) samples of the same n (400 replications for B1, 1,000 for B2); the "
      "empirical medians are read against these reference distributions, not against the nominal alpha. "
      "B1 is repeated without 1987-10-01..1987-12-31 (A4 item 4). Failure mode: Hill is sensitive to k and "
      "its iid standard error is too small under volatility clustering.\n")
    w("*Results.*\n")
    e1, e1x = r1["B1"]["excess_kurtosis"], r1["B1_excl_1987Q4"]["excess_kurtosis"]
    w(f"- B1 (n = {r1['B1']['n']:,}, k = {b1h['k']}): excess kurtosis median {e1['p50']:.1f} "
      f"(range {e1['p0']:.1f}–{e1['p100']:.1f}); without 1987Q4 median {e1x['p50']:.1f} "
      f"(range {e1x['p0']:.1f}–{e1x['p100']:.1f}). Skewness median {r1['B1']['skewness']['p50']:.2f} "
      f"(without 1987Q4 {r1['B1_excl_1987Q4']['skewness']['p50']:.2f}).")
    w(f"- B1 Hill alpha: median {b1h['alpha']['p50']:.2f} (5–95%: {b1h['alpha']['p5']:.2f}–"
      f"{b1h['alpha']['p95']:.2f}); estimate < 4 for {pct(b1h['share_alpha_below_4'])} of industries, iid CI "
      f"upper bound < 4 for {pct(b1h['share_ci_upper_below_4'])}; k = 5%: median {b1h5['alpha']['p50']:.2f}. "
      f"Without 1987Q4: median {b1x['alpha']['p50']:.2f}, < 4 for {pct(b1x['share_alpha_below_4'])}.")
    w(f"- Same Hill rule on iid t at B1's (n, k), median [5–95%]: t(3) {t1['t3']['p50']:.2f} "
      f"[{t1['t3']['p5']:.2f}–{t1['t3']['p95']:.2f}], t(4) {t1['t4']['p50']:.2f} "
      f"[{t1['t4']['p5']:.2f}–{t1['t4']['p95']:.2f}], t(5) {t1['t5']['p50']:.2f} "
      f"[{t1['t5']['p5']:.2f}–{t1['t5']['p95']:.2f}].")
    e2 = r1["B2"]["excess_kurtosis"]
    w(f"- B2 (n = 503, k = {b2h['k']}): excess kurtosis median {e2['p50']:.1f} (range {e2['p0']:.1f}–"
      f"{e2['p100']:.1f}); Hill median {b2h['alpha']['p50']:.2f} (5–95%: {b2h['alpha']['p5']:.2f}–"
      f"{b2h['alpha']['p95']:.2f}), < 4 for {pct(b2h['share_alpha_below_4'])}, CI upper < 4 for "
      f"{pct(b2h['share_ci_upper_below_4'])}; k = 5%: median {b2h5['alpha']['p50']:.2f}. iid t reference at this "
      f"(n, k): t(3) {t2['t3']['p50']:.2f}, t(4) {t2['t4']['p50']:.2f}, t(5) {t2['t5']['p50']:.2f} "
      f"[{t2['t5']['p5']:.2f}–{t2['t5']['p95']:.2f}]. With k = {b2h['k']} every per-asset estimate is very noisy.")
    w("- B2 median Hill alpha by class: " + ", ".join(
        f"{c} {v:.2f}" for c, v in r1["B2"]["hill_alpha_median_by_class"].items()) + ".")
    w(f"- Cross-check from the GARCH fits (Q2): share of assets whose Gaussian-GARCH fourth-moment condition "
      f"3α² + 2αβ + β² < 1 fails: B1 {pct(r2['B1']['share_gaussian_garch_fourth_moment_index_ge_1'])}, "
      f"B2 {pct(r2['B2']['share_gaussian_garch_fourth_moment_index_ge_1'])}.")
    w("- Figure: `fig_q1_tails.pdf` (grey band: 5–95% of the Hill rule on iid t(5)).\n")
    w(f"*Implication.* The pre-registered rule fires (Hill medians below 4), but the calibrated reading is "
      f"milder: the same rule returns {t1['t5']['p50']:.2f} on iid t(5) data, whose fourth moment exists, so "
      "'Hill < 4' at this k does not show an infinite fourth moment. Against the references, B1's typical "
      f"industry tail is {q1_read['B1']} (without 1987Q4 it is "
      f"{between(b1x['alpha']['p50'], t1)}), and B2's is {q1_read['B2']}. Study A's t(5) (A4) is therefore a "
      "reasonable heavy-tail benchmark: about as heavy as B1 outside the crash, lighter than the "
      "1987-inclusive development data. The fourth moment is borderline rather than clearly infinite "
      f"(the GARCH fourth-moment condition fails for {pct(r2['B1']['share_gaussian_garch_fourth_moment_index_ge_1'])} "
      "of B1 industries); that is enough to make variance-of-variance estimates unstable, and is consistent "
      "with using the EWC fixed-b reference (A4 item 1) and the size study's resampled-residual null (v4 "
      "`N4resid`, which carries the empirical tails including October 1987). Remaining concern: kurtosis-based quantities in B1 are dominated by 1987Q4 (median excess "
      f"kurtosis {e1['p50']:.1f} vs {e1x['p50']:.1f} without it), so the crisis-excluded sensitivity of A4 "
      "item 4 matters for every fourth-moment statistic.\n")

    # ------------------------------------------------------------------ Q2
    w("## Q2 Volatility clustering\n")
    w("*Why.* Size study v3 (amendment A4) found that the specified HAC/bootstrap variance test over-rejects under persistent GARCH "
      "volatility; EWC (A4 item 1) was chosen on size studies with GARCH nulls. *Method.* ACF (lags 1–100) of "
      "r and |r| for the EW average; Ljung–Box(20) on r and r² per asset; Gaussian-QML GARCH(1,1) per asset "
      "and for the EW average (`robust_portfolio.inference.garch.fit_garch11`). Failure mode: on 503 "
      "observations GARCH persistence is weakly identified and drifts to the unit bound.\n")
    w("*Results.*\n")
    for name in ("B1", "B2"):
        d = r2[name]
        w(f"- {name} (n = {d['n']:,}, iid band ±{d['band_95_iid']:.3f}): EW |r| ACF at lags 1/5/20/60/100 = " +
          "/".join(f"{v:.3f}" for v in d["ew_abs_acf_at_lags"].values()) +
          f"; first lag inside the band: {d['ew_abs_acf_first_lag_inside_band']}. Ljung–Box(20) rejects at 5% "
          f"for r² in {pct(d['share_ljungbox20_r2_p_lt_0.05'])} and for r in "
          f"{pct(d['share_ljungbox20_r_p_lt_0.05'])} of assets. Lag-1 autocorrelation of r: EW "
          f"{d['ew_lag1_autocorr']:.3f}, per-asset median {d['asset_lag1_autocorr']['p50']:.3f} "
          f"(5–95%: {d['asset_lag1_autocorr']['p5']:.3f}–{d['asset_lag1_autocorr']['p95']:.3f}).")
        w(f"- {name} GARCH(1,1): {d['garch_converged']}/{d['garch_fits']} converged; persistence median "
          f"{d['garch_persistence']['p50']:.3f} (5–95%: {d['garch_persistence']['p5']:.3f}–"
          f"{d['garch_persistence']['p95']:.3f}); > 0.98 for {pct(d['share_persistence_above_0.98'])}, > 0.999 for "
          f"{pct(d['share_persistence_at_bound_0.999'])}; median α {d['garch_alpha_median']:.3f}. EW average: "
          f"α {d['ew_garch']['alpha']:.3f}, β {d['ew_garch']['beta']:.3f}, persistence "
          f"{d['ew_garch']['persistence']:.3f}, half-life {d['ew_garch']['half_life_days']:.0f} days.")
    w(f"- Size-study nulls: the size study v3 grid used persistence 0.98; the v4 confirmation nulls "
      f"(`{v4['source']}`) use {v4['fits']} GARCH fits to B1 development paths with persistence "
      f"{v4['persistence_range'][0]:.3f}–{v4['persistence_range'][1]:.3f} (Gaussian fourth-moment index "
      f"{v4['gaussian_fourth_moment_index_range'][0]:.3f}–{v4['gaussian_fourth_moment_index_range'][1]:.3f}).")
    w("- Figure: `fig_q2_dependence.pdf`.\n")
    w("*Implication.* Clustering is strong and long-lived in both panels (|r| autocorrelation outside the iid "
      f"band up to lag {r2['B1']['ew_abs_acf_first_lag_inside_band']} in B1), which is the regime in which the "
      "original plug-in HAC failed: confirmatory of EWC. The rule's concern (B1 median persistence "
      f"{r2['B1']['garch_persistence']['p50']:.3f} > 0.98) is marginal and "
      + ("is already covered by the v4 nulls, whose fitted persistences reach "
         f"{v4['persistence_range'][1]:.3f}; the upper tail of single industries "
         f"(95th percentile {r2['B1']['garch_persistence']['p95']:.3f}) lies above that."
         if q2_covered else "is not covered by the v4 nulls; a size check at higher persistence is needed.")
      + f" B2's warm-up fits are lower (median {r2['B2']['garch_persistence']['p50']:.3f}) but noisy at n = 503; "
      "the B2 size cell (T = 2,100) is not informed by them. Separate observation: B1 industry returns have "
      f"strong positive lag-1 autocorrelation (median {r2['B1']['asset_lag1_autocorr']['p50']:.2f}; "
      "plausibly non-synchronous trading of the constituents), B2 does not. All Study B risk "
      "quantities are daily, so this does not bias them, but daily-to-monthly scaling of B1 variances would "
      "understate monthly risk.\n")

    # ------------------------------------------------------------------ Q3
    w("## Q3 Cross-sectional structure: correlation spectrum vs Marchenko–Pastur\n")
    w("*Why.* SPEC averages every correlation eigenvalue below the fixed MP edge (1 + sqrt(q))², "
      "q = p/(n − 1); QIS shrinks the whole spectrum nonlinearly; Study A's factor DGPs (A3, A5) assume a few "
      "spikes over a bulk. *Method.* Sample correlation eigenvalues versus the MP edge, and an empirical noise "
      "edge: columns circularly shifted apart (column j by g·π(j), g = n // p, π a random permutation), which "
      "keeps marginals and each series' clustering but removes contemporaneous cross-correlation; the 95th "
      "percentile of the largest eigenvalue over 200 shifts (B1 rolling: 20 shifts in each of 50 windows). "
      "Failure mode: with g = 1 (B2 at n = 252) lag-1 cross-dependence survives the shift.\n")
    w("*Results.*\n")
    for key, lab in (("B1_full_dev", "B1 full development"), ("B1_excl_1987Q4", "B1 without 1987Q4"),
                     ("B2_warmup_503", "B2 warm-up"), ("B2_warmup_first_252", "B2 first 252 warm-up rows"),
                     ("B2_warmup_last_252", "B2 last 252 warm-up rows")):
        d = r3[key]
        extra = ""
        if "null_p95_over_mp_edge" in d:
            extra = (f"; noise edge (shift null p95, min lag {d['circular_shift_min_lag_days']} d) "
                     f"{d['circular_shift_null_lambda_max']['p95']:.3f} = {d['null_p95_over_mp_edge']:.2f} × MP "
                     f"= {d['null_p95_over_gaussian_p95']:.2f} × the iid-Gaussian p95 "
                     f"({d['iid_gaussian_lambda_max_p95']:.3f}); "
                     f"eigenvalues above it: {d['n_above_null_p95']}")
        w(f"- {lab}: p = {d['p']}, n = {d['n']}, q = {d['q_effective']:.3f}, MP edge {d['mp_edge']:.3f}; "
          f"λ1 = {d['lambda1']:.2f} (λ1/p = {d['lambda1_share']:.3f}); above the MP edge: {d['n_above_edge']} "
          f"eigenvalues, {pct(d['share_above_edge'])} of the trace; mean correlation "
          f"{d['mean_offdiag_corr']:.3f}{extra}.")
    d = r3["B1_rolling_252"]
    w(f"- B1 rolling 252-day windows ({d['windows']} month-ends): MP edge {d['mp_edge']:.3f}; eigenvalues "
      f"above it median {d['n_above_edge']['p50']:.0f} (range {d['n_above_edge']['p0']:.0f}–"
      f"{d['n_above_edge']['p100']:.0f}); noise edge {d['circular_shift_null_lambda_max']['p95']:.3f} = "
      f"{d['null_p95_over_mp_edge']:.2f} × MP = {d['null_p95_over_gaussian_p95']:.2f} × the iid-Gaussian p95 "
      f"({d['iid_gaussian_lambda_max_p95']:.3f}).")
    d = r3["B2_covariance_leading_eigvec"]
    w(f"- B2 on the covariance scale: λ1 is {pct(d['lambda1_share_of_trace'])} of the trace and its eigenvector "
      f"puts {pct(d['squared_loading_on_BTC_ETH'])} of its squared mass on BTC and ETH; on the correlation "
      f"scale the leading eigenvector has {pct(d['correlation_lambda1_squared_loading_on_equity'])} of its mass "
      "on equity products.")
    w("- Figure: `fig_q3_spectra.pdf`.\n")
    a5 = r8["population_A5_correlation"]["eigenvalues_above_bbp_1_plus_sqrt_q"]
    a3 = r8["population_A3_correlation"]["eigenvalues_above_bbp_1_plus_sqrt_q"]
    flagged = [k for k, v in fl3.items() if v]
    w(f"*Implication.* B1 is a one-factor panel: λ1/p = {r3['B1_full_dev']['lambda1_share']:.2f}, only "
      f"{r3['B1_full_dev']['n_above_edge']} eigenvalues above the edge on the full development sample and a "
      f"median of {r3['B1_rolling_252']['n_above_edge']['p50']:.0f} at n = 252. A5 inherits this by "
      f"construction (population spikes above 1 + sqrt(q) at n = 63/126/252/504: {'/'.join(map(str, a5.values()))}); "
      f"A3 has three ({'/'.join(map(str, a3.values()))}), so A3 is richer in factors than the real B1 data. "
      f"B2 has {r3['B2_warmup_503']['n_above_edge']} eigenvalues above the edge (asset-class blocks, Q6): SPEC "
      "and QIS face a different spectrum shape there, which is one reason B1 and B2 can rank estimators "
      "differently. "
      + (("Concern: the empirical noise edge is above the Gaussian MP edge by more than 10% in "
          + ", ".join(k.replace("_", " ") for k in flagged)
          + ". The 95th percentile for iid Gaussian data of the same (n, p) is essentially the MP edge (ratios "
          + ", ".join(f"{r3[k]['null_p95_over_gaussian_p95']:.2f}" for k in flagged)
          + " against it), so the excess is due to these data's heavy tails and volatility clustering, not to "
            "finite-n spread. The practical size is small: sample eigenvalues falling between the two edges "
            f"number {r3['B1_rolling_252']['eigenvalues_between_mp_and_noise_edge']['p50']:.0f} in the median B1 "
            f"252-day window (max {r3['B1_rolling_252']['eigenvalues_between_mp_and_noise_edge']['p100']:.0f}; "
            f"any in {r3['B1_rolling_252']['share_windows_with_any_between']:.0%} of windows), "
            f"{r3['B2_warmup_last_252']['eigenvalues_between_mp_and_noise_edge']} in B2's last 252 warm-up rows and "
            f"{r3['B2_warmup_503']['eigenvalues_between_mp_and_noise_edge']} on the full warm-up. Such eigenvalues lie beyond "
            "SPEC's fixed asymptotic edge and are kept unaveraged, mostly at n = 252, the primary window. This "
            "is a property of the pre-registered method to report, not a reason to change SPEC before EF.")
         if flagged else
         "The empirical noise edge is within 10% of the MP edge: SPEC's fixed Gaussian edge is adequate here.")
      + " On the covariance scale B2's leading direction is crypto (Q5), which matters for any covariance-scale "
      "method (S, LW, QIS) but not for SPEC, which works on correlations.\n")

    # ------------------------------------------------------------------ Q4
    w("## Q4 Stability of the dependence structure (B1, 1972–1989)\n")
    w("*Why.* R5 compares predicted and realised variance with a trailing window; a drifting correlation "
      "structure produces miscalibration even without estimation error. *Method.* Trailing 252-day sample "
      "correlation at each month-end: λ1/p, mean pairwise correlation, eigenvalues above the edge; EW "
      "volatility on the same windows. Failure mode: overlapping windows make the series very smooth, so "
      "the range is not a count of independent regimes.\n")
    w(f"*Results.* {r4['windows']} windows ({r4['first_end']}..{r4['last_end']}). λ1/p median "
      f"{r4['lambda1_share']['p50']:.3f}, range {r4['lambda1_share']['p0']:.3f} ({r4['argmin_date']}) to "
      f"{r4['lambda1_share']['p100']:.3f} ({r4['argmax_date']}), max/min {r4['lambda1_share_max_over_min']:.2f}; "
      f"before October 1987 {r4['lambda1_share_pre_oct1987_range'][0]:.3f}–"
      f"{r4['lambda1_share_pre_oct1987_range'][1]:.3f}. Mean pairwise correlation median "
      f"{r4['mean_corr']['p50']:.3f} (range {r4['mean_corr']['p0']:.3f}–{r4['mean_corr']['p100']:.3f}). "
      f"Spearman(λ1/p, EW volatility) = {r4['spearman_lambda1_share_vs_ew_vol']:.2f}; EW volatility "
      f"{r4['ew_vol_annualized']['p0']:.1%}–{r4['ew_vol_annualized']['p100']:.1%}. Figure: `fig_q4_rolling.pdf`.\n")
    w("*Implication.* " + (
        "The market-mode strength is not stationary: λ1/p varies by a factor "
        f"{r4['lambda1_share_max_over_min']:.2f} over all windows and by "
        f"{r4['lambda1_share_pre_oct1987_range'][1] / r4['lambda1_share_pre_oct1987_range'][0]:.2f} before the 1987 "
        "crash enters, and it rises with volatility. "
        "A trailing-window forecast therefore lags regime changes, so R5's development calibration gap "
        "(ell > 0) mixes estimation error with non-stationarity; Study A, with stationary DGPs, can only "
        "isolate the first part. This is a concern for interpreting ell, not for the procedure."
        if r4["flag_concern_nonstationary"] else
        "The structure is broadly stable; non-stationarity is a minor contributor to R5.") + "\n")

    # ------------------------------------------------------------------ Q5
    b1v, b2v = r5["B1"], r5["B2"]
    w("## Q5 Scale heterogeneity\n")
    w("*Why.* LW shrinks toward μI with μ = tr(S)/p, which is not scale-equivariant; A4 item 5 added LWZ "
      "(LW on standardized returns) for this reason. *Method.* Annualized volatility (sd × sqrt 252); "
      "μ expressed as an equivalent volatility sqrt(μ); share of the trace held by BTC and ETH.\n")
    w(f"*Results.* B1: {b1v['annualized_vol']['p0']:.1%}–{b1v['annualized_vol']['p100']:.1%} "
      f"(max/min {b1v['max_over_min_vol']:.1f}, variance ratio {b1v['max_over_min_variance']:.1f}); LW target "
      f"equivalent vol {b1v['lw_target_equivalent_vol']:.1%} vs median {b1v['median_vol']:.1%}. B2: "
      f"{b2v['annualized_vol']['p0']:.1%} ({b2v['argmin']}) to {b2v['annualized_vol']['p100']:.1%} ({b2v['argmax']}); "
      f"max/min {b2v['max_over_min_vol']:.0f} (variance ratio {b2v['max_over_min_variance']:,.0f}); without "
      f"crypto {b2v['max_over_min_vol_excl_crypto']:.0f}. BTC + ETH hold {pct(b2v['trace_share_BTC_ETH'])} of the "
      f"trace. LW target equivalent vol {b2v['lw_target_equivalent_vol']:.1%} vs median "
      f"{b2v['median_vol']:.1%}; μ is {b2v['lw_target_variance_over_median_bond_variance']:.0f} × the median "
      f"bond-fund variance, and {pct(b2v['share_assets_with_variance_below_target_over_4'])} of products have "
      "variance below μ/4. Median volatility by class: " +
      ", ".join(f"{c} {v:.1%}" for c, v in b2v["median_vol_by_class"].items()) + ". Figure: `fig_q5_scale.pdf`.\n")
    w("*Implication.* B1 is nearly homogeneous in scale, so LW's target is reasonable there. In B2 the "
      "target is pulled up by crypto and sits far above the variance of the bond block, so LW's shrinkage "
      "moves low-variance products toward a much larger common variance. This confirms the need for the "
      "secondary LWZ (A4 item 5) and the protocol's descriptive note on scale; B2 LW results must be read "
      "with it. It is a recorded property of LW, not a new defect.\n")

    # ------------------------------------------------------------------ Q6
    wb, wc = r6["within_between_family"], r6["within_between_class"]
    cm = r6["class_average_correlation"]
    w("## Q6 B2 block structure\n")
    w("*Why.* B2 mixes asset classes; the dedup rule removes pairs with |ρ| > 0.95 on the warm-up. "
      "*Method.* Correlation ordered by class and family (within family: average-linkage clustering on "
      "1 − ρ); family- and class-average correlations.\n")
    w(f"*Results.* Within-family mean correlation {wb['within_mean']:.3f} vs between-family "
      f"{wb['between_mean']:.3f} ({wb['within_pairs']:,} vs {wb['between_pairs']:,} pairs); by class "
      f"{wc['within_mean']:.3f} vs {wc['between_mean']:.3f}. Equity–bond mean {r6['mean_corr_equity_bonds']:.3f}; "
      "bond families vs equity: " + ", ".join(f"{k.replace('bond_', '')} {v:.2f}" for k, v in
                                             r6["bond_family_mean_corr_with_equity"].items()) +
      f". Crypto vs the rest {r6['mean_corr_crypto_noncrypto']:.3f}; BTC–ETH {r6['corr_BTC_ETH']:.2f}. Negative "
      f"pairs {pct(r6['share_negative_pairs'])}. Largest |off-diagonal| {r6['max_abs_offdiag']['value']:.4f} "
      f"({' / '.join(r6['max_abs_offdiag']['pair'])}); top pairs " +
      "; ".join(f"{a}/{b} {c:.3f}" for a, b, c in r6["top5_abs_pairs"]) + ".")
    w("\nClass-average correlation (diagonal: within class):\n")
    w("| | " + " | ".join(cm["order"]) + " |\n|---" * 1 + "|---" * len(cm["order"]) + "|")
    for name, row in zip(cm["order"], cm["matrix"]):
        w(f"| {name} | " + " | ".join("–" if v is None or v != v else f"{v:.2f}" for v in row) + " |")
    w("\nFigure: `fig_q6_blocks.pdf`.\n")
    w("*Implication.* B2 is block-structured (an equity block, bond sub-blocks with low or negative equity "
      "correlation, crypto nearly uncorrelated with everything else in the warm-up), unlike B1's single market "
      "factor; B1–B2 comparisons stay descriptive. "
      + ("The near-duplicate rule holds on the warm-up: the largest |ρ| sits just at the 0.95 cut, as expected "
         "when the screen was run on these rows (confirmatory)." if not r6["flag_concern_near_duplicate"] else
         "Concern: a pair exceeds the 0.95 near-duplicate threshold on the warm-up.")
      + " No Study A DGP combines blocks with heterogeneous scales (A7 is deferred), so Study A does not "
      "cover B2's structure.\n")

    # ------------------------------------------------------------------ Q7
    w("## Q7 Data quality\n")
    b1a = r7["B1"]
    w(f"*B1.* Rows up to 1989-12-29: {b1a['rows_up_to_development_end']:,} from {b1a['first_row']}; rows with "
      f"a missing value before 1971-03-12: {b1a['rows_with_missing_before_dev_start']:,}; missing cells inside "
      f"the development window: {b1a['missing_cells_in_development_window']}; first date after which every row "
      f"is complete (rows ≤ 1989-12-29 only): {b1a['first_complete_date_within_rows_up_to_dev_end']}.\n")
    w(f"*B2 funnel* (stage counts from the provenance records; the last four rows by set arithmetic on the "
      f"universe record ({UNIVERSE_V2.name}) and the stage-1 priority list; the sets are disjoint: {r7['B2_sets_disjoint']}):\n")
    w("| stage | products |\n|---|---|")
    for lab, n in r7["B2_funnel"]:
        w(f"| {lab} | {n:,} |")
    w("")
    rs = r7["B2_v2_exclusion_reasons"]
    w("- exclusions: " + ", ".join(f"{k} {v}" for k, v in rs.items()) +
      f"; validation failures {r7['B2_validation_failed']}; near-duplicates {r7['B2_dropped_duplicates']}; "
      f"eligible but beyond the p = 200 cap {r7['B2_not_reached_beyond_cap']}.")
    c = r7["B2_carried_sessions_full_panel_record"]
    w(f"- Carried sessions (record; whole panel period {c['period']}): {c['products_with_any']} products, "
      f"{c['total']} sessions in total, max {c['max']} (" + ", ".join(f"{k} {v}" for k, v in c["top5"]) + ").")
    s = r7["B2_close_staleness_record"]
    w(f"- Close staleness (record): share of sessions whose close bar is older than 10 minutes, median "
      f"{s['share_stale_over_10min']['p50']:.2%}, max {s['share_stale_over_10min']['p100']:.2%}, "
      f"{s['products_with_share_over_1pct']} products above 1% (top: " +
      ", ".join(f"{k} {v:.1%}" for k, v in r7["B2_close_staleness_top5"]) + ").")
    e = r7["B2_extreme_abs_gt_25pct_record"]
    warm = ", ".join(f"{a} {b}" for a, b, _ in e["warmup_events"])
    w(f"- |r| > 25% (record): {e['count_full_panel']} in the whole panel, {e['count_in_warmup']} in the warm-up "
      f"({warm or 'none'}), {e['with_action_on_date']} on an action date; evaluation-period values are not "
      "reproduced here.")
    z = r7["B2_warmup_zero_return_share"]
    zs = r7["B2_zero_over_5pct_record_staleness"]
    stale_zero = sorted((k for k, v in zs.items() if v > 0.01), key=lambda k: -zs[k])
    w(f"- Warm-up exactly-zero returns per product: median {z['p50']:.1%}, max {z['p100']:.1%}; "
      f"{len(r7['B2_products_zero_share_over_5pct'])} products above 5% (top: " +
      ", ".join(f"{k} {v:.1%}" for k, v in r7["B2_warmup_zero_return_top5"]) +
      f"). Their median volatility is {r7['B2_zero_over_5pct_median_vol']:.1%} against "
      f"{r7['B2_all_median_vol']:.1%} for all products; Spearman(zero share, volatility) = "
      f"{r7['B2_spearman_zero_share_vs_vol']:.2f}. Of these, {len(stale_zero)} also have recorded close "
      "staleness above 1% (" + ", ".join(f"{k} {zs[k]:.1%}" for k in stale_zero) + "). Warm-up max |r| "
      f"{r7['B2_warmup_max_abs_return']['value']:.1%} ({r7['B2_warmup_max_abs_return']['symbol']}).\n")
    w("*Implication.* B1 is complete in the development window (confirmatory). " + (
        "The pre-registered rule fires on B2 zero-return shares above 5%. For most of these products the "
        "pattern points to price discreteness rather than stale prices: zero returns concentrate in the "
        "lowest-volatility bond funds (negative rank correlation with volatility) whose recorded close "
        "staleness is small, i.e. there were trades near the close but the price did not move by a cent. For "
        "the few that also show recorded staleness above 1%, a stale-close contribution cannot be excluded "
        "from these data. Discreteness adds rounding noise of "
        "order 2 × (1 cent)²/12 / P² to the daily returns of products whose variance is already tiny, the same mechanism behind "
        "amendment A1. It slightly inflates those products' measured variance and is not a reason to exclude "
        "them; it should be named when GMV weights on short bond funds are discussed."
        if q7_zero_only else ("Concern: see above." if r7["flag_concern"] else
                              "No stale-price pattern in the warm-up (confirmatory of amendment A4)."))
      + " The carried-session and staleness counts cover the whole panel period because they are taken from "
      "the records as built; they are counts, not returns.\n")

    # ------------------------------------------------------------------ Q8
    w("## Q8 Effective dimension\n")
    w("*Why.* Study A indexes difficulty by q = p/(n − 1); the number of directions that actually carry "
      "variance, and the number that drive Σ⁻¹ (GMV weights), may be very different from p. *Method.* "
      "Participation ratio PR = (Σλ)²/Σλ² and effective rank exp(H(λ/Σλ)) of the correlation spectrum, PR "
      "with a first-order Gaussian bias correction of tr(R̂²), PR of the inverse spectrum 1/λ, condition "
      "number; Study A population correlations for comparison.\n")
    w("| matrix | p | n | PR | PR bias-corr. | eff. rank | PR of 1/λ | cond. no. |\n|---|---|---|---|---|---|---|---|")
    for key, lab in (("B1_full_dev", "B1 sample, full development"), ("B2_warmup_503", "B2 sample, warm-up"),
                     ("B2_warmup_last_252", "B2 sample, last 252 rows")):
        d = r8[key]
        w(f"| {lab} | {d['p']} | {d['n']:,} | {d['participation_ratio']:.2f} | "
          f"{d['participation_ratio_bias_corrected']:.2f} | {d['effective_rank']:.1f} | "
          f"{d['participation_ratio_inverse_spectrum']:.1f} | {d['condition_number']:,.0f} |")
    for name in ("A1", "A2", "A3", "A5"):
        d = r8[f"population_{name}_correlation"]
        w(f"| Study A {name} population | 49 | – | {d['participation_ratio']:.2f} | – | {d['effective_rank']:.1f} | "
          f"{d['participation_ratio_inverse_spectrum']:.1f} | {d['condition_number']:,.0f} |")
    w("")
    w(f"B1 rolling-252 median PR {r8['B1_rolling_252_median_PR']:.2f}. A5 equals the B1 full-development "
      "correlation by construction. Study A q for n = 63/126/252/504: " +
      "/".join(f"{v:.3f}" for v in r8["study_a_q_effective"].values()) + ".\n")
    b2s, b2l = r8["B2_warmup_503"], r8["B2_warmup_last_252"]
    w("*Implication.* The variance-weighted dimension of the real panels is tiny (PR "
      f"{r8['B1_full_dev']['participation_ratio']:.1f} for B1, {b2s['participation_ratio']:.1f} for B2) compared "
      f"with A1 (49) or A3 ({r8['population_A3_correlation']['participation_ratio']:.1f}), but the GMV problem "
      "lives in the inverse spectrum. For B1 the inverse spectrum is spread over many directions (PR of 1/λ "
      f"{r8['B1_full_dev']['participation_ratio_inverse_spectrum']:.0f} of 49), as in the populations. For B2 "
      f"at n = 252 the sample inverse spectrum concentrates on a few tiny eigenvalues (PR of 1/λ "
      f"{b2l['participation_ratio_inverse_spectrum']:.1f}, condition number {b2l['condition_number']:,.0f}), "
      "the regime where the sample GMV is driven by noise directions and shrinkage matters most. q alone does "
      "not describe difficulty: the DGP's spectrum shape must be named next to q in every Study A summary.\n")

    # ------------------------------------------------------------------ concerns
    w("## Concerns raised\n")
    concerns = []
    if q1_concern:
        concerns.append(
            "Q1 (rule fired; calibrated reading milder): Hill medians are below 4 but in the range of iid "
            "t(4)–t(5) under the same estimator, so the fourth moment is borderline, not clearly infinite. "
            "B1 fourth-moment statistics are dominated by 1987Q4, so the A4 item 4 crisis-excluded "
            "sensitivities matter for every variance-based test.")
    if q2_rule:
        concerns.append(
            f"Q2 (rule fired, marginal): B1 median GARCH persistence {r2['B1']['garch_persistence']['p50']:.3f} "
            "exceeds the size study v3 grid value 0.98; "
            + ("the v4 fitted nulls already reach " f"{v4['persistence_range'][1]:.3f}, so no new size run is "
               "implied; single industries reach " f"{r2['B1']['garch_persistence']['p95']:.3f}."
               if q2_covered else "not covered by v4."))
    if any(fl3.values()):
        concerns.append("Q3: the empirical noise edge exceeds SPEC's Gaussian MP edge by more than 10% ("
                        + ", ".join(f"{k.replace('_', ' ')} {r3[k]['null_p95_over_mp_edge']:.2f}×"
                                    for k in fl3 if fl3[k])
                        + "), caused by tails and clustering, not finite n; in practice at most "
                        f"{int(max(r3['B1_rolling_252']['eigenvalues_between_mp_and_noise_edge']['p100'], r3['B2_warmup_last_252']['eigenvalues_between_mp_and_noise_edge']))}"
                        " sample eigenvalue(s) per window fall between the two edges. A method property to "
                        "report; no change before EF.")
    if r4["flag_concern_nonstationary"]:
        concerns.append("Q4: the B1 market-mode strength is non-stationary over 1971–1989 and co-moves with "
                        "volatility; R5's ell mixes estimation error with regime change.")
    if r5["B2"]["flag_concern_lw_scale"]:
        concerns.append(f"Q5: B2 volatilities span a factor {r5['B2']['max_over_min_vol']:.0f}; BTC and ETH hold "
                        f"{pct(r5['B2']['trace_share_BTC_ETH'])} of the trace and LW's target variance is "
                        f"{r5['B2']['lw_target_variance_over_median_bond_variance']:.0f} × the median bond-fund "
                        "variance (already addressed by the secondary LWZ, A4 item 5).")
    if r6["flag_concern_near_duplicate"]:
        concerns.append("Q6: a warm-up correlation exceeds the 0.95 near-duplicate threshold.")
    if r7["flag_concern"]:
        concerns.append("Q7 (rule fired): several low-volatility B2 bond funds have > 5% zero warm-up "
                        "returns; the evidence points mostly to cent discreteness; a few also show recorded close staleness.")
    concerns.append("Not covered by Study A: B2's combination of block structure and scale heterogeneity "
                    "(A7 deferred); A3 has more factors than real B1.")
    for c in concerns:
        w(f"- {c}")
    w("")
    w("These are pre-modelling observations on development data. They change no frozen choice; each was "
      "considered before EF.\n")
    w("Files: `results.json` (all numbers), `manifest.json` (git state, hashes, windows, rules), figures "
      "`fig_q1_tails`, `fig_q3_spectra`, `fig_q4_rolling`, `fig_q5_scale`, `fig_q6_blocks` "
      "(pdf and png).")
    return "\n".join(L) + "\n"


# --------------------------------------------------------------------------- main

def to_jsonable(o):
    if isinstance(o, dict):
        return {str(k): to_jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [to_jsonable(v) for v in o]
    if isinstance(o, np.ndarray):
        return to_jsonable(o.tolist())
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, np.bool_):
        return bool(o)
    return o


def main(run_id, out_root=None, b2_version="v3"):
    global B2_NPZ, UNIVERSE_V2, PANEL_V2
    B2_NPZ, UNIVERSE_V2, PANEL_V2 = B2_VERSIONS[b2_version]
    out = Path(out_root or ROOT / "reports/runs/eda") / run_id
    if out.exists():
        raise SystemExit(f"{out} exists; choose a new run id")
    git_head, dirty = git("rev-parse", "HEAD").strip(), git("status", "--porcelain").splitlines()
    started = datetime.now(timezone.utc).isoformat()
    t0 = time.time()
    rng = np.random.default_rng(SEED)
    style()

    uni = json.loads(UNIVERSE_V2.read_text())
    pan = json.loads(PANEL_V2.read_text())
    uni_v1 = json.loads(UNIVERSE_V1.read_text())
    stage1_full = json.loads(STAGE1.read_text())
    stage1 = {"families": stage1_full["families"], "priority": stage1_full["priority"]}
    del stage1_full

    b1, b1_audit = eda.load_b1_development(FRENCH)
    b2 = eda.load_b2_warmup(B2_NPZ, uni["universe_sha256"])
    eda.assert_within(b1.dates, *eda.B1_DEV)
    eda.assert_within(b2.dates, *eda.B2_WARMUP)
    b1_no87 = eda.without_window(b1, *eda.CRASH_1987)
    b2_family = [stage1["families"][s] for s in b2.symbols]
    b2_class = np.array([eda.ASSET_CLASS[f] for f in b2_family])

    res = {}
    res["Q1"], refs = q1_tails(b1, b2, b2_class, b1_no87, rng)
    res["Q2"] = q2_dependence(b1, b2)
    res["Q3"], roll, nulls = q3_spectra(b1, b2, b1_no87, b2_class, rng)
    res["Q4"] = q4_stability(b1, roll)
    res["Q5"] = q5_scale(b1, b2, b2_class, b2_family)
    res["Q6"], r, order, names, m, fam = q6_blocks(b2, b2_family, b2_class)
    res["Q7"] = q7_quality(b1_audit, b2, uni, pan, uni_v1, stage1)
    res["Q8"] = q8_dimension(b1, b2, res["Q3"], roll)
    v4 = json.loads(SIZE_V4.read_text())["manifest"]["garch_fits"]
    res["Q2"]["size_study_v4_null_fits"] = {
        "source": str(SIZE_V4.relative_to(ROOT)),
        "persistence_range": [min(f["persistence"] for f in v4.values()), max(f["persistence"] for f in v4.values())],
        "gaussian_fourth_moment_index_range": [min(f["gaussian_fourth_moment_index"] for f in v4.values()),
                                               max(f["gaussian_fourth_moment_index"] for f in v4.values())],
        "fits": len(v4)}

    out.mkdir(parents=True)
    fig_q1(out, res, refs, b1, b2, b2_class)
    fig_q2(out, res)
    fig_q3(out, res, nulls)
    fig_q4(out, res)
    fig_q5(out, res, b1, b2, b2_family)
    fig_q6(out, res, r, order, names, m, fam)

    man = {"b2_version": b2_version,
        "run_id": run_id, "started_utc": started, "runtime_s": round(time.time() - t0, 1),
        "purpose": "pre-modelling data audit and EDA on development data only; descriptive",
        "holdout_statement": "B1 rows after 1989-12-29 and B2 rows after 2018-05-31 are dropped immediately "
                             "after parsing and every panel is asserted inside its window; no portfolio, "
                             "strategy outcome or estimator comparison is computed",
        "windows": {
            "B1": {"permitted": list(eda.B1_DEV), "first": str(b1.dates[0]), "last": str(b1.dates[-1]),
                   "rows": int(b1.dates.size), "p": len(b1.symbols),
                   "crash_excluded_sensitivity": list(eda.CRASH_1987), "rows_excl_crash": int(b1_no87.shape[0])},
            "B2": {"permitted": list(eda.B2_WARMUP), "first": str(b2.dates[0]), "last": str(b2.dates[-1]),
                   "rows": int(b2.dates.size), "p": len(b2.symbols)},
        },
        "record_fields_read": {
            str(UNIVERSE_V2.relative_to(ROOT)): "universe, universe_sha256, excluded_v2, dropped_as_duplicates, "
                                                "validation_failed, close_quality",
            str(PANEL_V2.relative_to(ROOT)): "carried_sessions_per_product, extreme_returns_abs_gt_0.25 "
                                             "(counts and warm-up events only), first/last_return",
            str(UNIVERSE_V1.relative_to(ROOT)): "counts (stage counts of the pipeline only)",
            str(STAGE1.relative_to(ROOT)): "families, priority",
        },
        "rules_preregistered": RULES, "seed": SEED, "hill_fractions": HILL_FRACTIONS,
        "git_head_at_start": git_head, "git_dirty_at_start": dirty,
        "code_sha256": {c: sha(ROOT / c) for c in CODE},
        "input_sha256": {str(p.relative_to(ROOT)): sha(p) for p in
                         (FRENCH, B2_NPZ, UNIVERSE_V2, PANEL_V2, UNIVERSE_V1, STAGE1, FRENCH_RECORD, SIZE_V4)},
        "b2_npz_matches_panel_record": sha(B2_NPZ) == pan["panel_sha256"],
        "french_zip_matches_record": sha(FRENCH) == json.loads(FRENCH_RECORD.read_text())["archive_sha256"],
        "protocol_sha256": sha(ROOT / "docs/experimental_protocol.md"),
        "python": platform.python_version(), "numpy": np.__version__, "scipy": scipy.__version__,
        "matplotlib": matplotlib.__version__,
    }
    if not (man["b2_npz_matches_panel_record"] and man["french_zip_matches_record"]):
        raise SystemExit("input hash mismatch with the provenance records")
    (out / "results.json").write_text(json.dumps(to_jsonable(res), indent=1))
    (out / "manifest.json").write_text(json.dumps(to_jsonable(man), indent=1))
    (out / "eda_summary.md").write_text(summary_md(res, man))
    print(f"wrote {out} in {man['runtime_s']} s")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--run-id", required=True)
    ap.add_argument("--out-root", default=None, help="trial runs only; default reports/runs/eda")
    ap.add_argument("--b2", choices=("v2", "v3"), default="v3", help="B2 universe version (amendment A6)")
    a = ap.parse_args()
    main(a.run_id, a.out_root, a.b2)
