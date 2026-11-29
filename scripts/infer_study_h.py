"""Inference for a Study H run (amendment A7, items 6-11).

Usage: python scripts/infer_study_h.py reports/runs/study_h/<id>
Writes inference.json once, next to outcomes.json.

Confirmatory family H (H40 only; Holm, 3 tests, n = 252, U), directions fixed
by B1 and theory: H-a LW-S Delta < 0; H-b ell_LW > 0; H-c ell_SC > 0
(A7 revised).
EWC q = 4 and the A6 tiers (companions: Delta_abs for H-a; the crisis-and-
echo-excluded estimate for all). Verdict per test: "replicated" (significant,
robust, predicted sign), "contradicted" (significant, opposite sign) or "not
established". One TOST outside Holm: LW-S under C1, margin 0.05.
Sensitivity panels (H42, H32) get the same statistics with unadjusted
intervals and no verdict. Everything else is descriptive.
"""

import json
from pathlib import Path
import platform
import sys

import numpy as np
import scipy

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
import infer_study_b as ib  # noqa: E402  (same EWC tests, tiers and helpers as B1/B2)
import run_study_h as rh  # noqa: E402
from robust_portfolio.inference import holm  # noqa: E402
from robust_portfolio.inference.tiers import classify, crisis_days_mask, crisis_echo_mask  # noqa: E402

N = "252"
CRISES_H = [("1929-09-01", "1932-07-31"), ("1937-08-01", "1938-03-31")]   # A7 item 9
PREDICTED = {"H-a LW-S U": -1, "H-b ell LW U": 1, "H-c ell SC U": 1}
TOST_MARGIN = 0.05
REFERENCE_NEAR = {"H-a LW-S U": -0.024}      # nearer end of the H-a reference range [-0.047, -0.024] (A7 item 6)
H42_FIRST_HOLDING = np.datetime64("1931-04-01")


def reading(v, key):
    """Reading label of a "not established" result (A7 item 7, revised)."""
    est = v.get("delta", v.get("ell"))
    share = v.get("crisis_share_of_estimate")
    if v["tiers"]["significant"]:                 # significant but not robust: keep the A6 tier label
        return v["tiers"]["label"]
    if np.sign(est) == PREDICTED[key] and share is not None and share > 0.5 and not v["tiers"]["significant"]:
        return "crisis-dominated (A6 cap)"
    ref = REFERENCE_NEAR.get(key)
    if ref is not None:
        if v["ci_low"] <= ref <= v["ci_high"]:
            return "uninformative (low precision)"
        if v["ci_low"] <= 0 <= v["ci_high"]:
            return "smaller than predicted"
    return None


def verdict(tier, sign, predicted):
    if tier["significant"] and np.sign(sign) == -predicted:
        return "contradicted"
    if tier["robust"] and np.sign(sign) == predicted:
        return "replicated"
    return "not established"


def main(run_dir):
    run_dir = Path(run_dir)
    out = run_dir / "inference.json"
    if out.exists():
        raise SystemExit("inference.json exists; inference is written once per run")
    head, dirty = ib.git_state()
    tags, ok = rh.at_hf_tag()
    if rh.foreign_dirty(dirty) or not ok:
        raise SystemExit("Study H inference requires a clean tree (own outputs aside) at the hf- tag")
    data = json.loads((run_dir / "outcomes.json").read_text())
    man = data["manifest"]
    if head != man["git_head_at_start"]:
        raise SystemExit("inference must run on the commit that produced the run")
    if man.get("study") != "H":
        raise SystemExit("not a Study H run")
    npz = ROOT / man["paths_npz"] / "paths.npz"
    if ib.sha(npz) != man["paths_npz_sha256"]:
        raise SystemExit("paths.npz differs from the run manifest")
    res = infer(dict(np.load(npz)), man)
    res["manifest"] = {"git_head": head, "git_tags": tags, "dirty_files": dirty, "run_id": man["run_id"],
                       "paths_npz_sha256": man["paths_npz_sha256"],
                       "code_sha256": {str(p.relative_to(ROOT)): ib.sha(p) for p in sorted(
                           list((ROOT / "src/robust_portfolio/inference").glob("*.py"))
                           + [Path(__file__), ROOT / "scripts/infer_study_b.py", ROOT / "scripts/run_study_h.py",
                              ROOT / "src/robust_portfolio/eda.py"])},
                       "protocol_sha256": ib.sha(ROOT / "docs/experimental_protocol.md"),
                       "python": platform.python_version(), "numpy": np.__version__, "scipy": scipy.__version__}
    out.write_text(json.dumps(res, indent=1) + "\n")
    primary = man["panel"] == "H40"
    key = "family_h" if primary else "family_h_statistics_unadjusted"
    print(json.dumps({k: {"est": round(v.get("delta", v.get("ell")), 4), "ci": [round(v["ci_low"], 4), round(v["ci_high"], 4)],
                          **({"p_holm": round(v["p_holm"], 4), "tier": v["tiers"]["label"], "verdict": v["verdict"]}
                             if primary else {})} for k, v in res[key].items()}, indent=1))
    print("TOST LW-S C1:", json.dumps(res["tost_lw_s_c1"]))


def infer(paths, man):
    """All Study H statistics from a run's paths (no git or file checks; testable)."""
    dates = paths["hold_dates"].astype("datetime64[D]")
    full = np.ones(len(dates), bool)
    echo = crisis_echo_mask(dates, CRISES_H)
    days_only = crisis_days_mask(dates, CRISES_H)
    stats_ = {
        "H-a LW-S U": ib.variance_contrast(paths, N, "LW-U", "S-U", full),
        "H-b ell LW U": ib.ell_test(paths, N, "LW-U", full),
        "H-c ell SC U": ib.ell_test(paths, N, "SC-U", full),
    }
    if any(v is None for v in stats_.values()):
        raise SystemExit("family H must have 3 tests")
    excl = {"H-a LW-S U": ib.variance_contrast(paths, N, "LW-U", "S-U", echo),
            "H-b ell LW U": ib.ell_test(paths, N, "LW-U", echo),
            "H-c ell SC U": ib.ell_test(paths, N, "SC-U", echo)}
    comp = {
        "H-a LW-S U": {"abs_scale": ib.abs_contrast(paths, N, "LW-U", "S-U", full)["delta_abs"],
                       "crisis_echo": excl["H-a LW-S U"]["delta"]},
        "H-b ell LW U": {"crisis_echo": excl["H-b ell LW U"]["ell"]},
        "H-c ell SC U": {"crisis_echo": excl["H-c ell SC U"]["ell"]},
    }
    primary = man["panel"] == "H40"
    adj = holm({k: v["p_ewc"] for k, v in stats_.items()})
    fam = {}
    for k, v in stats_.items():
        est = v.get("delta", v.get("ell"))
        v["companions"] = comp[k]
        e = excl[k]
        v["crisis_echo_excluded"] = {"estimate": e.get("delta", e.get("ell")), "ci_low": e["ci_low"],
                                     "ci_high": e["ci_high"], "days": e["days"]}   # descriptive (A7 item 11)
        v["predicted_sign"] = PREDICTED[k]
        ce = comp[k]["crisis_echo"]
        v["crisis_share_of_estimate"] = float(1 - ce / est) if abs(est) > v["se"] else None
        if primary:
            v["p_holm"] = adj[k]
            v["tiers"] = classify(adj[k], est, comp[k], ib.LEVEL)
            v["verdict"] = verdict(v["tiers"], est, PREDICTED[k])
            if v["verdict"] == "not established":
                v["reading"] = reading(v, k)
            elif v["verdict"] == "contradicted" and not v["tiers"]["robust"]:
                v["reading"] = v["tiers"]["label"]
        else:   # sensitivity panels: estimates and unadjusted intervals only, no test (A7 item 4)
            for key in ("p_ewc", "t", "tost_p_fixed_margin", "equivalence_bound"):
                v.pop(key, None)
        fam[k] = v
    tost = ib.variance_contrast(paths, N, "LW-C1", "S-C1", full)
    res = {"study": "H", "panel": man["panel"], "role": "confirmatory (H40)" if primary else "sensitivity, descriptive",
           "procedure": "EWC fixed-b t-test, q = 4, t(4) reference; Holm over 3 tests; A6 tiers (A7 items 6-9)",
           "crisis_windows": CRISES_H, "crisis_echo_sessions": 252,
           "days_excluded_crisis_echo": int((~echo).sum()), "days": int(len(dates)),
           "size_evidence": {**ib.size_evidence("B1"),
                             "study_h_note": "borrowed from B1 development pairs at T = 8,817; family H mixes one "
                                             "variance contrast and two ell tests, so the B1 family rates are indicative "
                                             "only (A7 item 10)"},
           "family_h" if primary else "family_h_statistics_unadjusted": fam,
           "tost_lw_s_c1": {"delta": tost["delta"], "se": tost["se"], "ci_low": tost["ci_low"],
                            "ci_high": tost["ci_high"], "margin": TOST_MARGIN,
                            **({"p_tost": ib.tost(tost["delta"], tost["se"], TOST_MARGIN)} if primary else {})}}
    # Descriptive: other contrasts and windows, ell for the other methods, EW common target, crisis-days only.
    desc = {}
    for n in [str(w) for w in man["windows"]]:
        for c in ("U", "C1"):
            for a, b in (("LW", "S"), ("QIS", "LW"), ("SPEC", "LW"), ("LWZ", "LW"), ("LW", "EW")):
                bb = b if b == "EW" else f"{b}-{c}"
                r = ib.variance_contrast(paths, n, f"{a}-{c}", bb, full)
                if r is not None:
                    desc[f"n{n} {a}-{b} {c}"] = {k: r[k] for k in ("delta", "ci_low", "ci_high")
                                                 + (("p_ewc",) if primary else ())}
            for m in ("S", "SC", "LW", "LWZ", "SPEC", "QIS"):
                if m == "SC" and c != "U":
                    continue
                r = ib.ell_test(paths, n, f"{m}-{c}", full)
                if r is not None:
                    desc[f"n{n} ell {m} {c}"] = {k: r[k] for k in ("ell", "ci_low", "ci_high")
                                                 + (("p_ewc",) if primary else ())}
        rew = ib.g(paths, n, "EW", "gross")
        for m in ("S", "LW", "QIS", "SPEC"):
            v = ib.g(paths, n, f"EWforecast-{m}", "forecast")
            if v is None:
                continue
            ok = np.isfinite(v) & np.isfinite(rew)
            desc[f"n{n} ell EWforecast {m}"] = float(np.log(np.sum(rew[ok] ** 2)) - np.log(np.sum(v[ok])))
    for c in ("U", "C1"):
        r = ib.variance_contrast(paths, N, f"LWZ-{c}", f"S-{c}", full)
        if r is not None:
            desc[f"n{N} LWZ-S {c} (target-mismatch reading, A7 item 7)"] = {
                k: r[k] for k in ("delta", "ci_low", "ci_high")}
    if primary:
        on42 = dates >= H42_FIRST_HOLDING
        desc["H40 family statistics on H42 holding dates"] = {
            "H-a LW-S U": ib.variance_contrast(paths, N, "LW-U", "S-U", on42)["delta"],
            "H-b ell LW U": ib.ell_test(paths, N, "LW-U", on42)["ell"],
            "H-c ell SC U": ib.ell_test(paths, N, "SC-U", on42)["ell"]}
    res["descriptive_unadjusted"] = desc
    res["crisis_days_excluded_descriptive"] = {
        "LW-S U": ib.variance_contrast(paths, N, "LW-U", "S-U", days_only)["delta"],
        "ell LW U": ib.ell_test(paths, N, "LW-U", days_only)["ell"],
        "ell SC U": ib.ell_test(paths, N, "SC-U", days_only)["ell"]}
    res["tail_diagnostics"] = {f"returns {m}-U": ib.tail_summary(ib.g(paths, N, f"{m}-U", "gross"))
                               for m in ("S", "LW", "QIS", "SPEC") if ib.g(paths, N, f"{m}-U", "gross") is not None}
    return res


if __name__ == "__main__":
    main(sys.argv[1])
