"""Inference for a Study B run (protocol amendments A4 and A6).

Usage: python scripts/infer_study_b.py reports/runs/study_b/<id>
Reads the run's paths.npz and writes inference.json next to outcomes.json.

Primary: EWC fixed-b t-tests (q = 4, t(4) reference) with Holm per family.
Family 1 (variance, n = 252): LW-S, QIS-LW, SPEC-LW under U and C1.
Family 2 (R5, n = 252, U): ell = 0 for SC, LW, SPEC, QIS.
Each primary result carries two tiers (A6 item 3): "significant" (Holm) and
"significant, robust" (same sign in Delta_abs and in the crisis-and-echo-
excluded estimate; for R5 the latter only), with the error rates of both tiers
measured in size study v6 printed next to the family. Delta_abs is reported
with its own interval next to every Delta, and every contrast reports its
equivalence bound (A6 items 2 and 5).
Secondary (unadjusted): other windows and constraints, LWZ, EW common-target
QLIKE differences, TOST at the fixed margins, days-only crisis exclusion, the
as-specified HAC/bootstrap p-values, tail diagnostics, R6 transfer checks and
(B2) the bond-block weight diagnostic (A6 items 2, 6 and 8).
"""

import hashlib
import json
from pathlib import Path
import platform
import re
import subprocess
import sys

import numpy as np
import scipy
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from robust_portfolio.eda import hill, hill_k  # noqa: E402
from robust_portfolio.inference import (LOG_VARIANCE_RATIO, abs_deviation_influence,  # noqa: E402
                                        calibration_ratio_test, ewc_abs_scale_test, ewc_calibration_ratio_test,
                                        ewc_qlike_difference_test, ewc_variance_test, holm, influence_series,
                                        variance_test)
from robust_portfolio.inference.tiers import (classify, crisis_days_mask, crisis_echo_mask,  # noqa: E402
                                              equivalence_bound)

Q = 4
LEVEL = 0.05
PRIMARY_N = "252"
PRIMARY_PAIRS = (("LW", "S"), ("QIS", "LW"), ("SPEC", "LW"))
R5_SET = ("SC", "LW", "SPEC", "QIS")
MARGIN_DELTA, MARGIN_ELL = 0.05, 0.10
CRISES = {"B1": [("2008-09-01", "2009-06-30"), ("2020-02-15", "2020-05-31")],
          "B2": [("2020-02-15", "2020-05-31")],
          "dev": [("1987-10-01", "1987-12-31")]}
SIZE_STUDY = ROOT / "reports/runs/size_study/size_study_b_v6_tiers.json"
SIZE_STUDY_X = ROOT / "reports/runs/size_study/size_study_b_v6x_exchange.json"   # exchangeability null
SIZE_LENGTH = {"B1": "T8817", "B2": "T2100"}      # B2 borrows B1 development pairs (A6 item 1)
# R6 transfer predictions written before EF (A6 item 6): Study A cell A5 for B1, A3p200 direction for B2.
TRANSFER = {"B1": {"LW-S U": -0.030, "QIS-LW U": -0.013, "SPEC-LW U": 0.095,
                   "LW-S C1": 0.009, "QIS-LW C1": 0.022, "SPEC-LW C1": 0.030},
            "B2": {"QIS-LW U": -0.54, "QIS-LW C1": -0.35}}
TRANSFER_ELL = {"SC": 0.0, "LW": 0.32, "QIS": 0.22, "SPEC": 0.59}
# Tail-adjusted predictions from the A5t cell (A5 covariance, t(5) rows), written before EF.
TRANSFER_ELL_T5 = {"SC": 0.246, "LW": 0.425, "QIS": 0.419, "SPEC": 0.649}
LOW_VOL = 0.02               # bond-block diagnostic: warm-up annual volatility below 2% (A6 item 8)
WARMUP_END = "2018-05-31"


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def tost(estimate, se, margin, q=Q):
    """Two one-sided tests of |theta| < margin with a t(q) reference; returns p."""
    t_lo = (estimate + margin) / se
    t_hi = (estimate - margin) / se
    return float(max(1 - stats.t.cdf(t_lo, q), stats.t.cdf(t_hi, q)))


def g(paths, n, name, part):
    return paths.get(f"{n}|{name}|{part}")


def _interval(res, margin):
    return {"se": res.se, "t": res.t_stat, "p_ewc": res.p_value, "ci_low": res.ci_low, "ci_high": res.ci_high,
            "equivalence_bound": equivalence_bound(res.estimate, res.se, Q),
            "tost_p_fixed_margin": tost(res.estimate, res.se, margin)}


def variance_contrast(paths, n, a, b, mask):
    r1, r2 = g(paths, n, a, "gross"), g(paths, n, b, "gross")
    if r1 is None or r2 is None:
        return None
    ok = np.isfinite(r1) & np.isfinite(r2) & mask
    res = ewc_variance_test(r1[ok], r2[ok], q=Q)
    return {"delta": res.estimate, "days": int(ok.sum()), **_interval(res, MARGIN_DELTA)}


def abs_contrast(paths, n, a, b, mask):
    r1, r2 = g(paths, n, a, "gross"), g(paths, n, b, "gross")
    ok = np.isfinite(r1) & np.isfinite(r2) & mask
    res = ewc_abs_scale_test(r1[ok], r2[ok], q=Q)
    return {"delta_abs": res.estimate, **_interval(res, MARGIN_DELTA)}


def ell_test(paths, n, name, mask):
    r, v = g(paths, n, name, "gross"), g(paths, n, name, "forecast")
    if r is None or v is None:
        return None
    ok = np.isfinite(r) & np.isfinite(v) & mask
    res = ewc_calibration_ratio_test(r[ok], v[ok], q=Q)
    return {"ell": res.estimate, "days": int(ok.sum()), **_interval(res, MARGIN_ELL)}


def tail_summary(x):
    """Hill indices (top 2.5% and 5%) of |x| and the share of sum(x^2) in the top 1% of days."""
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    sq = np.sort(x**2)[::-1]
    top = max(int(np.ceil(0.01 * x.size)), 1)
    return {"hill_2.5pct": hill(x, hill_k(x.size, 0.025))[0], "hill_5pct": hill(x, hill_k(x.size, 0.05))[0],
            "top1pct_share_of_sum_sq": float(sq[:top].sum() / sq.sum())}


def size_evidence(panel):
    """Joint-null family error of the tiers from size study v6, ranges over block lengths."""
    if not SIZE_STUDY.exists():
        raise SystemExit(f"size study v6 missing: {SIZE_STUDY}")
    data = json.loads(SIZE_STUDY.read_text())
    key = SIZE_LENGTH[panel]
    cells = {k: v for k, v in data["results"].items() if k.startswith(key + "|")}
    out = {"source": str(SIZE_STUDY.relative_to(ROOT)), "sha256": sha(SIZE_STUDY), "length": key,
           "note": "null-imposed resampling of B1 development pairs; crash_in is the relevant column "
                   "(both evaluation periods contain crashes); B2 borrows B1 pairs (A6 item 1)"}
    for fam in ("variance", "r5"):
        for tier in ("tier1", "tier2"):
            for split in ("crash_in", "all"):
                rates = [v["family_error"][f"{fam} {tier}"][split]["rate"] for v in cells.values()]
                out[f"{fam} {tier} {split}"] = [min(rates), max(rates)]
    x = json.loads(SIZE_STUDY_X.read_text())
    xc = {k: v for k, v in x["results"].items() if k.startswith(key + "|")}
    out["exchange_null_sha256"] = sha(SIZE_STUDY_X)
    for tier in ("tier1", "tier2"):
        for split in ("crash_in", "all"):
            rates = [v["family_error"][f"variance {tier}"][split]["rate"] for v in xc.values()]
            out[f"variance {tier} {split} exchange_null"] = [min(rates), max(rates)]
    out["reading"] = ("headline: the unconditional (all) range over both nulls; the crash-in split depends on how "
                      "the null is built (A6 item 1)")
    return out


def git_state():
    head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    dirty = subprocess.run(["git", "status", "--porcelain"], cwd=ROOT, capture_output=True, text=True).stdout
    return head, [x for x in dirty.splitlines() if x.strip()]


def bond_block(paths, man):
    """Mean GMV weight in products with warm-up volatility below 2% (A6 item 8, B2 only)."""
    sys.path.insert(0, str(ROOT / "scripts"))
    import run_study_b
    R, dates, names, data_sha = run_study_b.load("B2")
    if data_sha != man["data_sha256"] or list(names) != man["assets"]:
        raise SystemExit("B2 panel differs from the run manifest")
    warm = R[dates <= np.datetime64(WARMUP_END)]
    low = warm.std(axis=0) * np.sqrt(252) < LOW_VOL
    rec = json.loads(run_study_b.B2_RECORD.read_text())
    uni = json.loads((ROOT / "reports/provenance/data/b2_universe_2026-11-14_v3.json").read_text())
    if rec["universe_sha256"] != uni["universe_sha256"]:
        raise SystemExit("universe record differs from the panel record")
    quality = uni["close_quality"]
    out = {"low_vol_products": [names[i] for i in np.nonzero(low)[0]], "strategies": {}}
    for n in ("252", "504"):
        for m in ("S", "LW", "LWZ", "QIS"):
            for c in ("U", "C1"):
                w = g(paths, n, f"{m}-{c}", "targets")
                if w is None:
                    if g(paths, n, f"{m}-{c}", "gross") is not None:
                        raise SystemExit(f"run has no saved targets for n{n} {m}-{c} (A6 item 8 needs them)")
                    continue
                w = w[np.isfinite(w).all(axis=1)]
                mean_w = w.mean(axis=0)
                top = np.argsort(-np.abs(mean_w))[:10]
                out["strategies"][f"n{n} {m}-{c}"] = {"decisions_used": int(w.shape[0]),
                    "net_weight_low_vol_mean": float(w[:, low].sum(axis=1).mean()),
                    "gross_weight_low_vol_mean": float(np.abs(w[:, low]).sum(axis=1).mean()),
                    "top10_mean_weight": {names[i]: float(mean_w[i]) for i in top},
                    "top10_share_stale_over_10min": {names[i]: quality.get(names[i], {}).get("share_stale_over_10min")
                                                     for i in top}}
    return out


def main(run_dir, secondary_bootstrap=True, out_name="inference.json", require_ef=True):
    run_dir = Path(run_dir)
    out = run_dir / out_name
    if out.exists():
        raise SystemExit(f"{out_name} exists; inference is written once per run")
    head, dirty = git_state()
    data = json.loads((run_dir / "outcomes.json").read_text())
    man = data["manifest"]
    if man["period"] == "eval":
        # One primary inference per evaluation run, from the frozen code.
        if out_name != "inference.json" or not secondary_bootstrap:
            raise SystemExit("evaluation inference is written once, as inference.json, with all sections")
        tags = subprocess.run(["git", "tag", "--points-at", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout
        if require_ef and not any(re.fullmatch(r"ef-\d{4}-\d{2}-\d{2}", t) for t in tags.split()):
            raise SystemExit("evaluation inference requires HEAD to carry the EF tag")
    npz = ROOT / man["paths_npz"] / "paths.npz"
    if sha(npz) != man["paths_npz_sha256"]:
        raise SystemExit("paths.npz differs from the run manifest")
    paths = dict(np.load(npz))
    dates = paths["hold_dates"].astype("datetime64[D]")
    full = np.ones(len(dates), bool)
    panel_key = "dev" if man["period"] == "dev" else man["panel"]
    windows = [str(w) for w in man["windows"]]
    echo = crisis_echo_mask(dates, CRISES[panel_key])
    days_only = crisis_days_mask(dates, CRISES[panel_key])
    res = {"procedure": f"EWC fixed-b t-test, q = {Q}, t({Q}) reference (A4); two tiers (A6)",
           "period": man["period"], "panel": man["panel"],
           "size_evidence": size_evidence(man["panel"]),
           "delta_interval_note": "approximate: the influence series of Delta has an estimated tail index near 2 "
                                  "on development data (A6 item 2); Delta_abs needs finite second moments only",
           "crisis_windows": CRISES[panel_key], "crisis_echo_sessions": 252,
           "days_excluded_crisis_echo": int((~echo).sum()), "days_excluded_crisis_only": int((~days_only).sum())}
    # Family 1.
    fam1 = {}
    for c in ("U", "C1"):
        for a, b in PRIMARY_PAIRS:
            r = variance_contrast(paths, PRIMARY_N, f"{a}-{c}", f"{b}-{c}", full)
            if r is None:
                raise SystemExit(f"primary pair {a}-{b} {c} missing: the Holm family must have 6 tests")
            fam1[f"{a}-{b} {c}"] = r
    if len(fam1) != 6:
        raise SystemExit("family 1 must have 6 tests")
    adj = holm({k: v["p_ewc"] for k, v in fam1.items()})
    for k, v in fam1.items():
        a, rest = k.split("-", 1)
        b, c = rest.split(" ")
        v["p_holm"] = adj[k]
        v["robust_abs_scale"] = abs_contrast(paths, PRIMARY_N, f"{a}-{c}", f"{b}-{c}", full)
        v["crisis_echo_excluded"] = variance_contrast(paths, PRIMARY_N, f"{a}-{c}", f"{b}-{c}", echo)
        v["tiers"] = classify(adj[k], v["delta"], {"abs_scale": v["robust_abs_scale"]["delta_abs"],
                                                   "crisis_echo": v["crisis_echo_excluded"]["delta"]}, LEVEL)
        # Share of the estimate carried by the crisis-and-echo days: EWC q = 4 cannot make a
        # crisis-dominated estimate significant, so significance and estimate may rest on different days.
        # Defined only when |Delta| exceeds its standard error; near zero the ratio is not interpretable.
        v["crisis_share_of_estimate"] = (float(1 - v["crisis_echo_excluded"]["delta"] / v["delta"])
                                         if abs(v["delta"]) > v["se"] else None)
        if man["panel"] == "B2":
            # Reading rule: LW is not scale-equivariant; every B2 contrast with LW is read next to
            # its LWZ counterpart (unadjusted, outside Holm).
            bb = b if b != "LW" else "LWZ"
            aa = a if a != "LW" else "LWZ"
            r = variance_contrast(paths, PRIMARY_N, f"{aa}-{c}", f"{bb}-{c}", full)
            if r is not None:
                v["lwz_counterpart"] = {"contrast": f"{aa}-{bb} {c}", "delta": r["delta"], "ci_low": r["ci_low"],
                                        "ci_high": r["ci_high"], "p_ewc": r["p_ewc"]}
    if man["panel"] == "B2":
        fam1["LW-S U"]["note"] = ("check against T1 (n = 252, p = 200, q about 0.8): the sign is predetermined; "
                                  "not a finding (A6 item 10)")
    res["family_variance"] = fam1
    # Family 2 (R5).
    fam2 = {m: ell_test(paths, PRIMARY_N, f"{m}-U", full) for m in R5_SET}
    if any(v is None for v in fam2.values()):
        raise SystemExit("the R5 family must have 4 tests")
    adj = holm({k: v["p_ewc"] for k, v in fam2.items()})
    for k, v in fam2.items():
        v["p_holm"] = adj[k]
        v["crisis_echo_excluded"] = ell_test(paths, PRIMARY_N, f"{k}-U", echo)
        v["tiers"] = classify(adj[k], v["ell"], {"crisis_echo": v["crisis_echo_excluded"]["ell"]}, LEVEL)
        v["crisis_share_of_estimate"] = (float(1 - v["crisis_echo_excluded"]["ell"] / v["ell"])
                                         if abs(v["ell"]) > v["se"] else None)
    res["family_r5"] = fam2
    res["r5_descriptive_S"] = ell_test(paths, PRIMARY_N, "S-U", full)
    # Tail diagnostics (A6 item 2), descriptive.
    tails = {}
    for c in ("U", "C1"):
        for m in ("S", "LW", "QIS", "SPEC"):
            tails[f"returns {m}-{c}"] = tail_summary(g(paths, PRIMARY_N, f"{m}-{c}", "gross"))
        for a, b in PRIMARY_PAIRS:
            r1, r2 = g(paths, PRIMARY_N, f"{a}-{c}", "gross"), g(paths, PRIMARY_N, f"{b}-{c}", "gross")
            ok = np.isfinite(r1) & np.isfinite(r2)
            x = np.column_stack([r1[ok], r2[ok]])
            tails[f"influence Delta {a}-{b} {c}"] = tail_summary(
                influence_series(LOG_VARIANCE_RATIO.transform(x), LOG_VARIANCE_RATIO)[1])
            tails[f"influence Delta_abs {a}-{b} {c}"] = tail_summary(abs_deviation_influence(r1[ok], r2[ok])[1])
    res["tail_diagnostics"] = tails
    # R6 transfer checks (A6 item 6).
    if man["period"] == "eval":
        checks = {}
        for k, pred in TRANSFER.get(man["panel"], {}).items():
            v = fam1[k]
            checks[k] = {"predicted": pred, "estimate": v["delta"], "same_sign": bool(np.sign(pred) == np.sign(v["delta"]))}
            if man["panel"] == "B1":       # B2 predictions give a direction only (A6 item 6)
                checks[k]["prediction_inside_95ci"] = bool(v["ci_low"] <= pred <= v["ci_high"])
                # Gap with its interval: same EWC se, so the gap interval is the CI shifted.
                checks[k]["gap"] = [v["delta"] - pred, v["ci_low"] - pred, v["ci_high"] - pred]
            elif "lwz_counterpart" in v:
                lz = v["lwz_counterpart"]["delta"]
                checks[k]["same_sign_lwz_counterpart"] = bool(np.sign(pred) == np.sign(lz))
        if man["panel"] == "B1":
            for m, pred in TRANSFER_ELL.items():
                v = fam2[m]
                checks[f"ell {m} U"] = {"predicted_before_tails": pred, "estimate": v["ell"],
                                        "same_sign_or_zero": bool(pred == 0 or np.sign(pred) == np.sign(v["ell"])),
                                        "prediction_inside_95ci": bool(v["ci_low"] <= pred <= v["ci_high"]),
                                        "gap": [v["ell"] - pred, v["ci_low"] - pred, v["ci_high"] - pred]}
                pt = TRANSFER_ELL_T5[m]
                checks[f"ell {m} U"].update({"predicted_t5": pt, "prediction_t5_inside_95ci": bool(v["ci_low"] <= pt <= v["ci_high"]),
                                             "gap_t5": [v["ell"] - pt, v["ci_low"] - pt, v["ci_high"] - pt]})
        res["transfer_checks_r6"] = checks
    # Secondary contrasts (unadjusted).
    sec = {}
    for n in windows:
        for c in ("U", "C1", "C2"):
            for a, b in PRIMARY_PAIRS + (("LWZ", "S"), ("QIS", "LWZ"), ("SPEC", "LWZ"), ("LW", "EW"), ("QIS", "EW")):
                if n == PRIMARY_N and c in ("U", "C1") and (a, b) in PRIMARY_PAIRS:
                    continue
                bb = b if b == "EW" else f"{b}-{c}"
                r = variance_contrast(paths, n, f"{a}-{c}", bb, full)
                if r is not None:
                    r["delta_abs"] = abs_contrast(paths, n, f"{a}-{c}", bb, full)["delta_abs"]
                    sec[f"n{n} {a}-{b} {c}"] = r
        for m in ("S", "SC", "LW", "LWZ", "SPEC", "QIS"):
            for c in ("U", "C1"):
                if m == "SC" and c != "U":
                    continue
                if n == PRIMARY_N and c == "U" and m in R5_SET:
                    continue
                r = ell_test(paths, n, f"{m}-{c}", full)
                if r is not None:
                    sec[f"n{n} ell {m} {c}"] = r
        rew = g(paths, n, "EW", "gross")
        for a, b in (("S", "LW"), ("QIS", "LW"), ("SPEC", "LW"), ("LWZ", "LW")):
            va, vb = g(paths, n, f"EWforecast-{a}", "forecast"), g(paths, n, f"EWforecast-{b}", "forecast")
            if va is None or vb is None:
                continue
            ok = np.isfinite(va) & np.isfinite(vb) & np.isfinite(rew)
            q = ewc_qlike_difference_test(rew[ok], va[ok], vb[ok], q=Q)
            sec[f"n{n} QLIKE(EW) {a}-{b}"] = {"diff": q.estimate, "se": q.se, "p_ewc": q.p_value,
                                             "ci_low": q.ci_low, "ci_high": q.ci_high}
    res["secondary_unadjusted"] = sec
    # As-specified HAC / bootstrap for the primary families (secondary, labelled liberal).
    if secondary_bootstrap:
        spec = {}
        for c in ("U", "C1"):
            for a, b in PRIMARY_PAIRS:
                r1, r2 = g(paths, PRIMARY_N, f"{a}-{c}", "gross"), g(paths, PRIMARY_N, f"{b}-{c}", "gross")
                ok = np.isfinite(r1) & np.isfinite(r2)
                t = variance_test(r1[ok], r2[ok], block_size=10, n_boot=4999, seed=20261114)
                spec[f"{a}-{b} {c}"] = {"p_hac": t.p_hac, "p_boot_b10": t.p_boot}
        for m in R5_SET:
            r, v = g(paths, PRIMARY_N, f"{m}-U", "gross"), g(paths, PRIMARY_N, f"{m}-U", "forecast")
            ok = np.isfinite(r) & np.isfinite(v)
            t = calibration_ratio_test(r[ok], v[ok], block_size=10, n_boot=4999, seed=20261114)
            spec[f"ell {m} U"] = {"p_hac": t.p_hac, "p_boot_b10": t.p_boot}
        res["as_specified_secondary"] = {"note": "liberal under persistent volatility (size 34-62% in the size study)",
                                         "tests": spec}
    # Days-only crisis exclusion (descriptive, A6 item 4).
    crisis = {}
    for c in ("U", "C1"):
        for a, b in PRIMARY_PAIRS:
            r = variance_contrast(paths, PRIMARY_N, f"{a}-{c}", f"{b}-{c}", days_only)
            crisis[f"{a}-{b} {c}"] = {"delta": r["delta"], "ci_low": r["ci_low"], "ci_high": r["ci_high"]}
    for m in R5_SET:
        r = ell_test(paths, PRIMARY_N, f"{m}-U", days_only)
        crisis[f"ell {m} U"] = {"ell": r["ell"], "ci_low": r["ci_low"], "ci_high": r["ci_high"]}
    res["crisis_days_excluded_descriptive"] = crisis
    if man["panel"] == "B2":
        res["bond_block_diagnostic"] = bond_block(paths, man)
    code = sorted(list((ROOT / "src/robust_portfolio/inference").glob("*.py"))
                  + [ROOT / "src/robust_portfolio/eda.py", ROOT / "src/robust_portfolio/data/b2_returns.py",
                     ROOT / "scripts/run_study_b.py", Path(__file__)])
    res["manifest"] = {"secondary_bootstrap": bool(secondary_bootstrap), "git_head": head, "git_dirty": bool(dirty), "dirty_files": dirty[:50],
                       "paths_npz_sha256": man["paths_npz_sha256"], "run_id": man["run_id"],
                       "code_sha256": {str(p.relative_to(ROOT)): sha(p) for p in code},
                       "protocol_sha256": sha(ROOT / "docs/experimental_protocol.md"),
                       "python": platform.python_version(), "numpy": np.__version__, "scipy": scipy.__version__}
    out.write_text(json.dumps(res, indent=1) + "\n")
    print(json.dumps({fam: {k: (round(v["p_holm"], 4), round(v.get("delta", v.get("ell", 0)), 4), v["tiers"]["label"])
                            for k, v in res[fam].items()} for fam in ("family_variance", "family_r5")}, indent=1))
    return res


if __name__ == "__main__":
    main(sys.argv[1])
