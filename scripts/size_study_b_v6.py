"""Size study v6 (amendment A6): crash-conditional size and the error rates of the two tiers.

Null-imposed circular block resampling of the B1 development pairs (as in
v5, ``scripts/size_study_b.py --study realistic``), with three additions
asked for by the code and approach reviews:

1. Every resample records whether it contains the row of 1987-10-19, the day
   that dominates the development variance differences; sizes are reported
   overall and conditional on that flag.
2. Joint nulls: within each constraint every strategy is rescaled to LW's
   variance (family 1), and every R5 forecast is rescaled so that ell = 0
   (family 2). The family-wise error of tier 1 (Holm) and tier 2 (Holm plus
   sign agreement of the companions, ``robust_portfolio.inference.tiers``) is
   measured with exactly the code that ``scripts/infer_study_b.py`` uses.
3. The crisis companion excludes 1987-Q4 plus the following 252 sessions
   (A6); the A5 rule with days-only exclusion is measured for comparison.

A second null (``--null exchange``) permutes the four strategy
labels independently in every resampled block, within each constraint, after
putting all four on LW's variance. It holds in every resample, crash or not,
so it has no peso effect; it covers the variance family only (ell compares a
strategy with its own forecast, so label exchange does not apply).

The development pairs are a resampling population only; no statistic of the
development period itself is reported. Machine limit until 2026-11-14 15:00:
at most 2 workers.
"""

import argparse
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import platform
import subprocess
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from robust_portfolio.inference import (ewc_abs_scale_test, ewc_calibration_ratio_test,  # noqa: E402
                                        ewc_variance_test, holm)
from robust_portfolio.inference.tiers import classify, crisis_days_mask, crisis_echo_mask  # noqa: E402

DEV2_PATHS = ROOT / "data/runs/study_b/2026-11-14-b1-dev2/paths.npz"
Q = 4
LEVEL = 0.05
LENGTHS = (2100, 8817)
BLOCKS = (21, 63, 250)
PAIRS = (("LW", "S"), ("QIS", "LW"), ("SPEC", "LW"))
R5_SET = ("SC", "LW", "SPEC", "QIS")
CRASH_DAY = "1987-10-19"
DEV_CRISIS = [("1987-10-01", "1987-12-31")]
BATCH = 125
_POP = {}


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def population():
    if not _POP:
        z = np.load(DEV2_PATHS)
        dates = z["hold_dates"].astype("datetime64[D]")
        gross = {f"{m}-{c}": np.asarray(z[f"252|{m}-{c}|gross"]) for m in ("S", "LW", "QIS", "SPEC")
                 for c in ("U", "C1")}
        gross["SC-U"] = np.asarray(z["252|SC-U|gross"])
        forecast = {m: np.asarray(z[f"252|{m}-U|forecast"]) for m in R5_SET}
        if not all(np.isfinite(x).all() for x in [*gross.values(), *forecast.values()]):
            raise ValueError("development paths contain non-finite values")
        var_null, mad_null = {}, {}
        for c in ("U", "C1"):
            ref = gross[f"LW-{c}"]
            for m in ("S", "LW", "QIS", "SPEC"):
                x = gross[f"{m}-{c}"]
                var_null[f"{m}-{c}"] = x * math.sqrt(np.var(ref) / np.var(x))
                mad_null[f"{m}-{c}"] = x * (np.mean(np.abs(ref - ref.mean())) / np.mean(np.abs(x - x.mean())))
        r5 = {}
        for m in R5_SET:
            r = gross[f"{m}-U"]
            r5[m] = (r, forecast[m] * (np.sum(r**2) / np.sum(forecast[m])))
        crash = np.nonzero(dates == np.datetime64(CRASH_DAY))[0]
        if crash.size != 1:
            raise ValueError("crash day not found exactly once")
        _POP.update(dates=dates, var_null=var_null, mad_null=mad_null, r5=r5, crash=int(crash[0]),
                    echo=crisis_echo_mask(dates, DEV_CRISIS), days=crisis_days_mask(dates, DEV_CRISIS))
    return _POP


def resample_indices(n_pop, n_obs, block, k, rng):
    n_blocks = -(-n_obs // block)
    starts = rng.integers(0, n_pop, size=(k, n_blocks))
    return ((starts[..., None] + np.arange(block)) % n_pop).reshape(k, -1)[:, :n_obs]


def one_resample(pop, idx):
    """Statistics of one resample under the joint nulls."""
    echo, days = pop["echo"][idx], pop["days"][idx]
    out = {"crash": bool(np.any(idx == pop["crash"])), "variance": {}, "r5": {}}
    for c in ("U", "C1"):
        for a, b in PAIRS:
            x1, x2 = pop["var_null"][f"{a}-{c}"][idx], pop["var_null"][f"{b}-{c}"][idx]
            d = ewc_variance_test(x1, x2, q=Q)
            out["variance"][f"{a}-{b} {c}"] = {
                "p": d.p_value, "est": d.estimate,
                "abs_on_var_null": ewc_abs_scale_test(x1, x2, q=Q).estimate,
                "echo": ewc_variance_test(x1[echo], x2[echo], q=Q).estimate,
                "days": ewc_variance_test(x1[days], x2[days], q=Q).estimate,
                "p_abs_on_mad_null": ewc_abs_scale_test(pop["mad_null"][f"{a}-{c}"][idx],
                                                        pop["mad_null"][f"{b}-{c}"][idx], q=Q).p_value}
    for m in R5_SET:
        r, v = pop["r5"][m][0][idx], pop["r5"][m][1][idx]
        e = ewc_calibration_ratio_test(r, v, q=Q)
        out["r5"][m] = {"p": e.p_value, "est": e.estimate,
                        "echo": ewc_calibration_ratio_test(r[echo], v[echo], q=Q).estimate,
                        "days": ewc_calibration_ratio_test(r[days], v[days], q=Q).estimate}
    return out


MEMBERS = ("S", "LW", "QIS", "SPEC")


def one_resample_exchange(pop, idx, block, rng):
    """Variance-family statistics under the exchangeability null (labels permuted per block)."""
    echo, days = pop["echo"][idx], pop["days"][idx]
    out = {"crash": bool(np.any(idx == pop["crash"])), "variance": {}, "r5": {}}
    n_blocks = -(-idx.size // block)
    for c in ("U", "C1"):
        x = np.column_stack([pop["var_null"][f"{m}-{c}"][idx] for m in MEMBERS])
        perm = np.repeat(np.array([rng.permutation(4) for _ in range(n_blocks)]), block, axis=0)[:idx.size]
        y = np.take_along_axis(x, perm, axis=1)
        for a, b in PAIRS:
            x1, x2 = y[:, MEMBERS.index(a)], y[:, MEMBERS.index(b)]
            d = ewc_variance_test(x1, x2, q=Q)
            ab = ewc_abs_scale_test(x1, x2, q=Q)
            out["variance"][f"{a}-{b} {c}"] = {
                "p": d.p_value, "est": d.estimate, "abs_on_var_null": ab.estimate,
                "echo": ewc_variance_test(x1[echo], x2[echo], q=Q).estimate,
                "days": ewc_variance_test(x1[days], x2[days], q=Q).estimate, "p_abs_on_mad_null": ab.p_value}
    return out


def evaluate(stats_):
    """Tier decisions for one resample (the infer_study_b rule) and the A5 rule for comparison."""
    res = {}
    for fam in ("variance", "r5"):
        s = stats_[fam]
        if not s:
            continue
        adj = holm({k: v["p"] for k, v in s.items()})
        t1 = t2 = a5 = False
        for k, v in s.items():
            comp = {"crisis_echo": v["echo"]}
            old = {"crisis_days": v["days"]}
            if fam == "variance":
                comp["abs_scale"] = v["abs_on_var_null"]
                old["abs_scale"] = v["abs_on_var_null"]
            t = classify(adj[k], v["est"], comp, LEVEL)
            t1 |= t["significant"]
            t2 |= t["robust"]
            a5 |= classify(adj[k], v["est"], old, LEVEL)["robust"]
        res[fam] = {"tier1": t1, "tier2": t2, "a5_rule": a5}
    return res


def job(args):
    seed, n_obs, block, batch, null = args
    pop = population()
    rng = np.random.default_rng(np.random.SeedSequence([seed, 606 if null == "rescale" else 607, n_obs, block, batch]))
    idx = resample_indices(pop["dates"].size, n_obs, block, BATCH, rng)
    rows = []
    for i in range(BATCH):
        s = one_resample(pop, idx[i]) if null == "rescale" else one_resample_exchange(pop, idx[i], block, rng)
        rows.append({"crash": s["crash"], "fwer": evaluate(s),
                     "reject": {**{f"delta {k}": v["p"] < LEVEL for k, v in s["variance"].items()},
                                **{f"delta_abs {k}": v["p_abs_on_mad_null"] < LEVEL
                                   for k, v in s["variance"].items()},
                                **{f"ell {k}": v["p"] < LEVEL for k, v in s["r5"].items()}}})
    return n_obs, block, rows


def rate(flags):
    flags = np.asarray(flags, bool)
    if flags.size == 0:
        return {"rate": None, "n": 0, "mcse": None}
    p = float(flags.mean())
    return {"rate": p, "n": int(flags.size), "mcse": math.sqrt(p * (1 - p) / flags.size)}


def summarise(rows):
    crash = np.array([r["crash"] for r in rows])
    split = {"all": np.ones(crash.size, bool), "crash_in": crash, "crash_out": ~crash}
    out = {"crash_share": float(crash.mean()), "per_test_size": {}, "family_error": {}}
    for k in rows[0]["reject"]:
        flags = np.array([r["reject"][k] for r in rows])
        out["per_test_size"][k] = {s: rate(flags[m]) for s, m in split.items()}
    for fam in [f for f in ("variance", "r5") if f in rows[0]["fwer"]]:
        for rule in ("tier1", "tier2", "a5_rule"):
            flags = np.array([r["fwer"][fam][rule] for r in rows])
            out["family_error"][f"{fam} {rule}"] = {s: rate(flags[m]) for s, m in split.items()}
    return out


def main(n_sims, workers, seed, output, null="rescale"):
    target = ROOT / "reports/runs/size_study" / output
    if target.exists():
        raise FileExistsError(f"{target} exists; outputs are immutable")
    if workers > 2:
        raise SystemExit("machine limit: at most 2 workers until 2026-11-14 15:00")
    started = time.time()
    jobs = [(seed, n, b, k, null) for n in LENGTHS for b in BLOCKS for k in range(n_sims // BATCH)]
    rows = {}
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for n, b, r in pool.map(job, jobs):
            rows.setdefault(f"T{n}|L{b}", []).extend(r)
    results = {k: summarise(v) for k, v in sorted(rows.items())}
    git = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    dirty = subprocess.run(["git", "status", "--porcelain"], cwd=ROOT, capture_output=True, text=True).stdout
    code = sorted(list((ROOT / "src/robust_portfolio/inference").glob("*.py")) + [Path(__file__)])
    manifest = {
        "version": 6, "null": null,
        "purpose": "crash-conditional EWC size and joint-null error rates of the A6 tiers",
        "q": Q, "level": LEVEL, "lengths": LENGTHS, "blocks": BLOCKS, "n_sims_per_cell": n_sims,
        "population": {"file": str(DEV2_PATHS.relative_to(ROOT)), "sha256": sha(DEV2_PATHS),
                       "rows": int(population()["dates"].size), "window": 252,
                       "note": "at T = 8,817 each population row appears about twice per resample"},
        "crash_day": CRASH_DAY, "crisis_window": DEV_CRISIS, "echo_sessions": 252,
        "joint_null_variance": "within each constraint every strategy rescaled to LW's 1/n variance",
        "joint_null_r5": "each forecast rescaled by sum r^2 / sum v (ell = 0 in the population)",
        "delta_abs_size": "separate null: strategies rescaled to LW's mean absolute deviation",
        "tier2_companions": {"variance": ["abs_scale (on the variance null)", "crisis_echo"],
                             "r5": ["crisis_echo"]},
        "a5_rule": "tier 2 with days-only crisis exclusion, as amendment A5 specified",
        "seed": seed, "seed_rule": "SeedSequence([seed, 606, T, L, batch])", "batch": BATCH,
        "workers": workers, "seconds": round(time.time() - started, 1),
        "started_utc": datetime.fromtimestamp(started, timezone.utc).isoformat(),
        "git_head": git, "git_dirty": bool(dirty), "git_dirty_files": dirty.split("\n")[:50],
        "code_sha256": {str(p.relative_to(ROOT)): sha(p) for p in code},
        "python": platform.python_version(), "numpy": np.__version__,
    }
    target.write_text(json.dumps({"manifest": manifest, "results": results}, indent=1) + "\n")
    print(json.dumps({k: {"crash_share": v["crash_share"],
                          **{f: {s: round(x["rate"], 3) for s, x in v["family_error"][f].items() if x["rate"] is not None}
                             for f in v["family_error"]}} for k, v in results.items()}, indent=1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--sims", type=int, default=1000)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--seed", type=int, default=20261114)
    ap.add_argument("--output", default=None)
    ap.add_argument("--null", choices=("rescale", "exchange"), default="rescale")
    a = ap.parse_args()
    out = a.output or ("size_study_b_v6_tiers.json" if a.null == "rescale" else "size_study_b_v6x_exchange.json")
    main(a.sims, a.workers, a.seed, out, a.null)
