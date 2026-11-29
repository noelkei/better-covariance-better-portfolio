"""Empirical size of the Study B tests on simulated null data (version 2).

Usage: python scripts/size_study_b.py --sims 1000 --boot 499 --workers 6
       python scripts/size_study_b.py --study ewc --sims 2000 --workers 6
       python scripts/size_study_b.py --study confirm --sims 2000 --workers 6 --seed 20261117
       (version 4, main_confirm: size_study_b_v4_confirm.json; reads the B1 development paths
       only to fit GARCH parameters)
       python scripts/size_study_b.py --study realistic --sims 2000 --workers 6 --seed 20261118
       (version 5, main_realistic: size_study_b_v5_realistic.json; null-imposed block resampling of the
       development pairs and the Delta_abs contrast)
The bootstrap study writes reports/runs/size_study/size_study_b_v2.json; the
EWC study (version 3, see main_ewc) writes size_study_b_v3_ewc.json (configuration, seeds,
runtime, code hashes, block calibrations, results). Simulation only.
Version 1 (reports/runs/size_study/size_study_b.json, as-specified methods on
the "separate" and "common" DGPs, M=999, 2000 simulations) was produced by an
earlier revision of this script; its code hash is in its manifest.

Null DGPs (equal unconditional variance, so Delta = 0 in population):
- separate: two GARCH(1,1) recursions, identical parameters, corr(z1,z2)=0.8;
- common: r_i = sqrt(h1) z_i, a shared conditional variance;
- portfolio: two long-only portfolios of 10 assets from one CCC-GARCH factor
  model (market factor GARCH persistence 0.98, idiosyncratic GARCH, constant
  idiosyncratic correlation), the second rescaled to the first's unconditional
  variance.
R5 null (ell = 0): forecast = true conditional variance of the series
(separate: series 1 with h1; portfolio: w1' H_t w1). The common DGP's series 1
is distributed as the separate one's, so ell is not repeated there.

Methods: HAC p-value; as-specified HAC-studentized bootstrap (b = 1, 4, 10);
consistent block-studentized bootstrap (b = 10, 20, 50, 100); block
studentization with b from the GARCH calibration, run once per DGP and length
on a separate calibration draw (calibration inside every simulation is not
affordable). The as-specified VAR(1) calibration is run on the same draw and
reported. Rejection at 5% means p <= 0.05.
"""

import os

for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_var, "1")

import argparse  # noqa: E402
from concurrent.futures import ProcessPoolExecutor  # noqa: E402
from dataclasses import asdict  # noqa: E402
from datetime import datetime, timezone  # noqa: E402
import hashlib  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
from pathlib import Path  # noqa: E402
import platform  # noqa: E402
import subprocess  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402

import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from robust_portfolio.inference import (LOG_SECOND_MOMENT_RATIO, LOG_VARIANCE_RATIO,  # noqa: E402
                                        calibrate_block_size, calibrate_calibration_test_garch,
                                        calibrate_variance_test_garch, calibration_ratio_test, variance_test)

GARCH = {"alpha": 0.08, "beta": 0.90, "unconditional_variance": 1e-4, "innovation_correlation": 0.8,
         "burn_in": 1000, "innovations": "Gaussian"}
GARCH["omega"] = GARCH["unconditional_variance"] * (1 - GARCH["alpha"] - GARCH["beta"])
PORTFOLIO = {"n_assets": 10, "betas": np.linspace(0.6, 1.4, 10).tolist(),
             "factor": {"alpha": 0.08, "beta": 0.90, "unconditional_variance": 1e-4},
             "idiosyncratic": {"alpha": 0.06, "beta": 0.90, "unconditional_variance": 0.6e-4,
                               "constant_correlation": 0.2},
             "w1": "equal weight", "w2": "proportional to beta^-4 (low-beta tilt), sum 1, then rescaled to Var(w1'R)",
             "burn_in": 1000, "innovations": "Gaussian, factor independent of idiosyncratic shocks"}
DGPS = ("separate", "common", "portfolio")
LENGTHS = (8817, 2100)
METHODS = (("hac", 1), ("hac", 4), ("hac", 10), ("block", 10), ("block", 20), ("block", 50), ("block", 100),
           ("block", "cal"))
TEST_LEVEL = 0.05
CAL = {"n_pseudo": 200, "n_boot": 499, "burn_in": 500}


def simulate_pair(n_obs, seed, scenario="separate"):
    """Bivariate GARCH(1,1); returns r (T,2), h (T,2). "common": h2 := h1."""
    g = GARCH
    rng = np.random.default_rng(seed)
    total = g["burn_in"] + n_obs
    z = rng.standard_normal((total, 2))
    rho = g["innovation_correlation"]
    z[:, 1] = rho * z[:, 0] + math.sqrt(1 - rho**2) * z[:, 1]
    if scenario not in ("separate", "common"):
        raise ValueError(scenario)
    common = scenario == "common"
    om, al, be = g["omega"], g["alpha"], g["beta"]
    h1 = h2 = g["unconditional_variance"]
    z1, z2 = z[:, 0].tolist(), z[:, 1].tolist()
    r1l, r2l, h1l, h2l = [0.0] * total, [0.0] * total, [0.0] * total, [0.0] * total
    for t in range(total):
        if t:
            h1 = om + al * r1l[t - 1] ** 2 + be * h1
            h2 = h1 if common else om + al * r2l[t - 1] ** 2 + be * h2
        h1l[t], h2l[t] = h1, h2
        r1l[t], r2l[t] = math.sqrt(h1) * z1[t], math.sqrt(h2) * z2[t]
    r = np.column_stack([r1l, r2l])[g["burn_in"]:]
    h = np.column_stack([h1l, h2l])[g["burn_in"]:]
    return r, h


def portfolio_population():
    p = PORTFOLIO
    betas = np.array(p["betas"])
    n = betas.size
    corr = np.full((n, n), p["idiosyncratic"]["constant_correlation"])
    np.fill_diagonal(corr, 1.0)
    cov = (np.outer(betas, betas) * p["factor"]["unconditional_variance"]
           + corr * p["idiosyncratic"]["unconditional_variance"])
    w1 = np.full(n, 1.0 / n)
    w2 = betas**-4.0 / np.sum(betas**-4.0)
    w2 = w2 * math.sqrt(float(w1 @ cov @ w1) / float(w2 @ cov @ w2))
    return {"betas": betas, "corr": corr, "cov": cov, "w1": w1, "w2": w2,
            "var1": float(w1 @ cov @ w1), "var2": float(w2 @ cov @ w2),
            "corr12": float(w1 @ cov @ w2 / math.sqrt(float(w1 @ cov @ w1) * float(w2 @ cov @ w2)))}


def simulate_portfolio(n_obs, seed):
    """Two portfolio return series (T,2) and the conditional variance of portfolio 1 (T,)."""
    p, pop = PORTFOLIO, portfolio_population()
    n = pop["betas"].size
    rng = np.random.default_rng(seed)
    total = p["burn_in"] + n_obs
    zf = rng.standard_normal(total)
    ze = rng.standard_normal((total, n)) @ np.linalg.cholesky(pop["corr"]).T
    f, e = p["factor"], p["idiosyncratic"]
    omega = np.r_[f["unconditional_variance"] * (1 - f["alpha"] - f["beta"]),
                  np.full(n, e["unconditional_variance"] * (1 - e["alpha"] - e["beta"]))]
    alpha = np.r_[f["alpha"], np.full(n, e["alpha"])]
    beta = np.r_[f["beta"], np.full(n, e["beta"])]
    z = np.column_stack([zf, ze])
    h = np.r_[f["unconditional_variance"], np.full(n, e["unconditional_variance"])]
    hs = np.empty((total, n + 1))
    eps = np.empty((total, n + 1))
    prev = np.zeros(n + 1)
    for t in range(total):
        if t:
            h = omega + alpha * prev**2 + beta * h
        prev = np.sqrt(h) * z[t]
        hs[t], eps[t] = h, prev
    hs, eps = hs[p["burn_in"]:], eps[p["burn_in"]:]
    assets = np.outer(eps[:, 0], pop["betas"]) + eps[:, 1:]
    r = assets @ np.column_stack([pop["w1"], pop["w2"]])
    s = np.sqrt(hs[:, 1:]) * pop["w1"]
    vhat1 = (pop["w1"] @ pop["betas"]) ** 2 * hs[:, 0] + np.einsum("ti,ij,tj->t", s, pop["corr"], s)
    return r, vhat1


def draw(dgp, n_obs, seed):
    """(r (T,2), ell pair (r, vhat) or None)."""
    if dgp == "portfolio":
        r, v = simulate_portfolio(n_obs, seed)
        return r, (r[:, 0], v)
    r, h = simulate_pair(n_obs, seed, dgp)
    return r, ((r[:, 0], h[:, 0]) if dgp == "separate" else None)


def seeds_for(base, dgp, n_obs, index, count):
    return [int(s) for s in np.random.SeedSequence([base, DGPS.index(dgp), n_obs, index]).generate_state(count)]


def calibration_job(job):
    base, dgp, n_obs, test, kind = job
    seed_data, seed_cal = seeds_for(base, dgp, n_obs, 10**6, 2)
    r, ell = draw(dgp, n_obs, seed_data)
    t0 = time.time()
    if kind == "garch":
        fn = calibrate_variance_test_garch if test == "var" else calibrate_calibration_test_garch
        args = (r[:, 0], r[:, 1]) if test == "var" else ell
        res = asdict(fn(*args, seed=seed_cal, **CAL))
        for f in res["fits"]:
            f.pop("message")
    else:
        x = r if test == "var" else np.column_stack([ell[0] ** 2, ell[1]])
        functional = LOG_VARIANCE_RATIO if test == "var" else LOG_SECOND_MOMENT_RATIO
        res = asdict(calibrate_block_size(x, functional, seed=seed_cal, **CAL))
        res["var_matrix"] = np.asarray(res["var_matrix"]).tolist()
    res["coverage"] = {str(k): v for k, v in res["coverage"].items()}
    res["seconds"] = round(time.time() - t0, 1)
    res["data_seed"], res["calibration_seed"] = seed_data, seed_cal
    return (dgp, n_obs, test, kind), res


def method_name(stud, b):
    return f"{'asspec_hac' if stud == 'hac' else 'block'}_b{b}"


def one_simulation(job):
    base, dgp, n_obs, index, n_boot, b_cal = job
    tests = ("var", "ell") if dgp != "common" else ("var",)
    seeds = seeds_for(base, dgp, n_obs, index, 1 + 2 * len(METHODS))
    r, ell = draw(dgp, n_obs, seeds[0])
    out = {}
    for ti, test in enumerate(tests):
        cell = {}
        for mi, (stud, b) in enumerate(METHODS):
            block = b_cal[test] if b == "cal" else b
            seed = seeds[1 + ti * len(METHODS) + mi]
            if test == "var":
                res = variance_test(r[:, 0], r[:, 1], block_size=block, n_boot=n_boot, seed=seed,
                                    studentization=stud)
            else:
                res = calibration_ratio_test(*ell, block_size=block, n_boot=n_boot, seed=seed, studentization=stud)
            cell[method_name(stud, b)] = {"p_boot": res.p_boot, "covers": res.ci_low <= 0.0 <= res.ci_high,
                                          "se_block": res.se_block}
            cell["_common"] = {"estimate": res.estimate, "se_hac": res.se_hac, "p_hac": res.p_hac,
                               "bandwidth": res.bandwidth}
        out[test] = cell
    return out


def rate(flags):
    flags = np.asarray(flags, dtype=float)
    p = float(flags.mean())
    return {"rate": p, "mcse": math.sqrt(p * (1 - p) / flags.size)}


def summarise(sims, b_cal):
    out = {}
    for test in sims[0]:
        common = [s[test]["_common"] for s in sims]
        est = np.array([c["estimate"] for c in common])
        cell = {"n_sims": len(sims), "estimate_mean": float(est.mean()), "estimate_sd": float(est.std(ddof=1)),
                "se_hac_mean": float(np.mean([c["se_hac"] for c in common])),
                "bandwidth_mean": float(np.mean([c["bandwidth"] for c in common])),
                "hac_reject": rate([c["p_hac"] <= TEST_LEVEL for c in common]),
                "calibrated_block_size": b_cal[test], "methods": {}}
        for stud, b in METHODS:
            name = method_name(stud, b)
            rows = [s[test][name] for s in sims]
            cell["methods"][name] = {"reject": rate([x["p_boot"] <= TEST_LEVEL for x in rows]),
                                     "ci_coverage_of_0": rate([x["covers"] for x in rows]),
                                     "se_block_mean": float(np.mean([x["se_block"] for x in rows]))}
        out[test] = cell
    return out


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main(n_sims, n_boot, workers, base_seed, output):
    started = time.time()
    pop = portfolio_population()
    cal_jobs = [(base_seed, dgp, n, test, kind) for dgp in DGPS for n in LENGTHS
                for test in (("var", "ell") if dgp != "common" else ("var",)) for kind in ("garch", "var1")]
    results, calibrations, timings = {}, {}, {}
    with ProcessPoolExecutor(max_workers=workers) as pool:
        t0 = time.time()
        for key, res in pool.map(calibration_job, cal_jobs):
            calibrations["{}_T{}_{}_{}".format(*key)] = res
            print("calibration", key, res["chosen_block_size"], res["coverage"], flush=True)
        timings["calibration"] = round(time.time() - t0, 1)
        for dgp in DGPS:
            for n in LENGTHS:
                b_cal = {test: calibrations[f"{dgp}_T{n}_{test}_garch"]["chosen_block_size"]
                         for test in (("var", "ell") if dgp != "common" else ("var",))}
                t0 = time.time()
                jobs = [(base_seed, dgp, n, i, n_boot, b_cal) for i in range(n_sims)]
                sims = list(pool.map(one_simulation, jobs, chunksize=max(1, n_sims // (8 * workers))))
                cell = f"{dgp}_T{n}"
                results[cell] = summarise(sims, b_cal)
                timings[cell] = round(time.time() - t0, 1)
                print(cell, {t: {m: v["reject"]["rate"] for m, v in c["methods"].items()} | {"hac": c["hac_reject"]["rate"]}
                             for t, c in results[cell].items()}, flush=True)
    git = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    dirty = bool(subprocess.run(["git", "status", "--porcelain"], cwd=ROOT, capture_output=True, text=True).stdout)
    code = sorted(list((ROOT / "src/robust_portfolio/inference").glob("*.py")) + [Path(__file__)])
    manifest = {
        "version": 2, "purpose": "size of as-specified and corrected Study B variance and ell tests",
        "spec": "docs/experimental_protocol.md, Study B1 inference; corrected variants added after review on 2026-11-14",
        "garch_pair": GARCH, "portfolio_model": PORTFOLIO,
        "portfolio_population": {k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in pop.items()
                                 if k not in ("cov", "corr")},
        "dgps": DGPS, "lengths": LENGTHS, "methods": [method_name(s, b) for s, b in METHODS],
        "n_sims": n_sims, "n_boot": n_boot, "test_level": TEST_LEVEL, "rejection_rule": "p <= 0.05",
        "calibration": {**CAL, "garch_candidates": "(1,2,4,6,8,10,15,20,30,50,75,100), b <= T/20",
                        "garch_studentization": "block", "var1_candidates": "(1,2,4,6,8,10)",
                        "var1_studentization": "hac (as specified)",
                        "draw": "one calibration draw per DGP and T, sim index 10**6"},
        "base_seed": base_seed,
        "seed_rule": "SeedSequence([base_seed, dgp index, T, sim]).generate_state(17): "
                     "[data, var boot per method (8), ell boot per method (8)]",
        "mcse": "sqrt(p(1-p)/n_sims) per rate",
        "started_utc": datetime.fromtimestamp(started, timezone.utc).isoformat(),
        "seconds": round(time.time() - started, 1), "seconds_by_stage": timings, "workers": workers,
        "git_head": git, "git_dirty": dirty, "code_sha256": {str(p.relative_to(ROOT)): sha(p) for p in code},
        "python": platform.python_version(), "numpy": np.__version__, "machine": platform.machine(),
    }
    out = ROOT / "reports/runs/size_study"
    out.mkdir(parents=True, exist_ok=True)
    target = out / output
    if target.exists():
        raise FileExistsError(f"{target} exists; outputs are immutable, choose another --output")
    target.write_text(json.dumps({"manifest": manifest, "calibrations": calibrations, "results": results},
                                 indent=1, default=lambda o: bool(o) if isinstance(o, np.bool_) else float(o)) + "\n")
    print(json.dumps({"seconds": manifest["seconds"], "output": str(target)}))


# ---------------------------------------------------------------------------
# Version 3: EWC fixed-b t-test (size study v3, amendment A4). --study ewc
# ---------------------------------------------------------------------------

EWC_QS = (4, 6, 8, 12, 16, 24)
POWER_DELTAS = (0.02, 0.05, 0.10)
POWER_ELLS = (0.1, 0.3)
ROLLING = {"window": 252, "hold": 21, "forecast": "mean of r^2 over the previous 252 days, frozen for 21 days"}
REGIME = {"multipliers": (1.0, 4.0), "p_stay": (0.996, 0.98),
          "note": "common two-state Markov variance multiplier m_t on GARCH innovations eps_t: r_t = sqrt(m_t) eps_t; "
                  "started from the stationary distribution; exogenous to eps"}
DELTA_NULLS = {"separate": "core", "common": "core", "portfolio": "core", "regime": "extra"}
ELL_NULLS = {"E1_garch": "core", "E1_portfolio": "core", "E2_garch_rolling": "core",
             "E2_portfolio_rolling": "core", "E3_regime_rolling": "extra"}


def regime_path(n_obs, seed):
    rng = np.random.default_rng(seed)
    m_lo, m_hi = REGIME["multipliers"]
    p11, p22 = REGIME["p_stay"]
    u = rng.random(n_obs + 1)
    state = int(u[0] < (1 - p11) / (2 - p11 - p22))  # 1 = high
    out = np.empty(n_obs)
    for t in range(n_obs):
        out[t] = m_hi if state else m_lo
        state = int(u[t + 1] < p22) if state else int(u[t + 1] >= p11)
    return out


def rolling_frozen(x, n_eval):
    """Forecast for the last n_eval days: trailing-window mean of x^2, refreshed every ``hold`` days."""
    w, k = ROLLING["window"], ROLLING["hold"]
    x2 = x**2
    v = np.empty(n_eval)
    for s in range(0, n_eval, k):
        v[s:s + k] = x2[s:s + w].mean()
    return v


def _ewc_stats(x, functional):
    """(estimate, se per q, HAC p-value) for one null sample."""
    from robust_portfolio.inference import cosine_basis, influence_series
    from robust_portfolio.inference.bootstrap import hac_standard_error
    y = functional.transform(x)
    est, u = influence_series(y, functional)
    lam = cosine_basis(y.shape[0], max(EWC_QS)) @ u
    se = [math.sqrt(float(np.mean(lam[:q] ** 2)) / y.shape[0]) for q in EWC_QS]
    _, se_hac, _ = hac_standard_error(y, functional)
    from scipy.stats import norm
    return est, se, float(2 * norm.sf(abs(est) / se_hac))


def ewc_simulation(job):
    base, n_obs, index = job
    s_pair, s_common, s_port, s_reg, s_chain = [
        int(v) for v in np.random.SeedSequence([base, 99, n_obs, index]).generate_state(5)]
    w = ROLLING["window"]
    pair, h = simulate_pair(n_obs + w, s_pair, "separate")
    common, _ = simulate_pair(n_obs, s_common, "common")
    port, vport = simulate_portfolio(n_obs + w, s_port)
    reg_eps, _ = simulate_pair(n_obs + w, s_reg, "separate")
    reg = reg_eps * np.sqrt(regime_path(n_obs + w, s_chain))[:, None]
    delta = {"separate": pair[w:], "common": common, "portfolio": port[w:], "regime": reg[w:]}
    ell = {"E1_garch": (pair[w:, 0], h[w:, 0]), "E1_portfolio": (port[w:, 0], vport[w:]),
           "E2_garch_rolling": (pair[w:, 0], rolling_frozen(pair[:, 0], n_obs)),
           "E2_portfolio_rolling": (port[w:, 0], rolling_frozen(port[:, 0], n_obs)),
           "E3_regime_rolling": (reg[w:, 0], rolling_frozen(reg[:, 0], n_obs))}
    out = {"delta": {k: _ewc_stats(x, LOG_VARIANCE_RATIO) for k, x in delta.items()}, "ell": {}, "moments": {}}
    for k, (r, v) in ell.items():
        out["ell"][k] = _ewc_stats(np.column_stack([r**2, v]), LOG_SECOND_MOMENT_RATIO)
        out["moments"][k] = (float(np.mean(r**2)), float(np.mean(v)))
    return out


def ewc_summary(sims, kind, shifts):
    from scipy.stats import t as student_t
    crit = {q: float(student_t.ppf(0.975, q)) for q in EWC_QS}
    out = {}
    for name in sims[0][kind]:
        est = np.array([s[kind][name][0] for s in sims])
        se = np.array([s[kind][name][1] for s in sims])
        cell = {"n_sims": len(sims), "estimate_mean": float(est.mean()), "estimate_sd": float(est.std(ddof=1)),
                "hac_size": rate([s[kind][name][2] <= TEST_LEVEL for s in sims]), "ewc": {}}
        for i, q in enumerate(EWC_QS):
            row = {"size": rate(np.abs(est) / se[:, i] > crit[q]),
                   "se_mean_over_sd": float(se[:, i].mean() / est.std(ddof=1)),
                   "ci_halfwidth_mean": float(crit[q] * se[:, i].mean())}
            # exact shift: u (hence se) is invariant to rescaling series 2 / the forecast
            row["power"] = {str(d): rate(np.abs(est + d) / se[:, i] > crit[q])["rate"] for d in shifts}
            cell["ewc"][str(q)] = row
        out[name] = cell
    return out


def choose_q(results, grids):
    """Per T: largest q whose worst-case size over the nulls in ``grids`` is <= 7%."""
    out = {}
    for t_key, res in results.items():
        cells = [(kind, name) for kind, table in (("delta", DELTA_NULLS), ("ell", ELL_NULLS))
                 for name, grid in table.items() if grid in grids]
        worst = {q: max(res[kind][name]["ewc"][str(q)]["size"]["rate"] for kind, name in cells) for q in EWC_QS}
        ok = [q for q in EWC_QS if worst[q] <= 0.07]
        out[t_key] = {"worst_case_size": {str(q): worst[q] for q in EWC_QS},
                      "chosen_q": max(ok) if ok else None, "nulls": [f"{k}:{n}" for k, n in cells]}
    return out


def main_ewc(n_sims, workers, base_seed, output):
    started = time.time()
    results, timings = {}, {}
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for n in LENGTHS:
            t0 = time.time()
            sims = list(pool.map(ewc_simulation, [(base_seed, n, i) for i in range(n_sims)],
                                 chunksize=max(1, n_sims // (8 * workers))))
            moments = {k: np.array([s["moments"][k] for s in sims]) for k in ELL_NULLS}
            results[f"T{n}"] = {
                "delta": ewc_summary(sims, "delta", POWER_DELTAS), "ell": ewc_summary(sims, "ell", POWER_ELLS),
                "ell_true_by_simulation": {k: {"pooled_log_ratio": float(np.log(m[:, 0].mean() / m[:, 1].mean())),
                                               "note": "pooled over simulations; 0 by stationarity"}
                                           for k, m in moments.items()}}
            timings[f"T{n}"] = round(time.time() - t0, 1)
            print(f"T{n}", json.dumps({k: {n2: {q: c["ewc"][q]["size"]["rate"] for q in c["ewc"]} | {"hac": c["hac_size"]["rate"]}
                                           for n2, c in v.items()} for k, v in results[f"T{n}"].items()
                                       if k in ("delta", "ell")}), flush=True)
    selection = {"core_grid": choose_q(results, ("core",)), "extended_grid": choose_q(results, ("core", "extra"))}
    git = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    dirty = bool(subprocess.run(["git", "status", "--porcelain"], cwd=ROOT, capture_output=True, text=True).stdout)
    code = sorted(list((ROOT / "src/robust_portfolio/inference").glob("*.py")) + [Path(__file__)])
    manifest = {
        "version": 3, "purpose": "size and power of the EWC fixed-b t-test (candidate primary)",
        "procedure": "u_t = g'(V_t - V_bar); Lambda_j = sqrt(2/T) sum_t u_t cos(pi j (t-1/2)/T); "
                     "Omega = mean_j<=q Lambda_j^2; t = sqrt(T) theta / sqrt(Omega) vs t_q, two-sided 5%",
        "qs": EWC_QS, "lengths": LENGTHS, "n_sims": n_sims, "test_level": TEST_LEVEL,
        "delta_nulls": DELTA_NULLS, "ell_nulls": ELL_NULLS, "garch_pair": GARCH, "portfolio_model": PORTFOLIO,
        "rolling_forecast": ROLLING, "regime": REGIME,
        "power": {"delta": POWER_DELTAS, "ell": POWER_ELLS,
                  "method": "exact shift of the null estimate (series 2 or the forecast rescaled by a constant "
                            "leaves u and Omega unchanged)"},
        "selection_rule": "largest q with worst-case size <= 7% over the grid at each T",
        "hac_size": "as-specified prewhitened Parzen HAC normal test on the same draws",
        "base_seed": base_seed,
        "seed_rule": "SeedSequence([base_seed, 99, T, sim]).generate_state(5): [separate pair (T+252), common pair, "
                     "portfolio (T+252), regime GARCH pair (T+252), regime chain]",
        "mcse": "sqrt(p(1-p)/n_sims) per rate",
        "started_utc": datetime.fromtimestamp(started, timezone.utc).isoformat(),
        "seconds": round(time.time() - started, 1), "seconds_by_stage": timings, "workers": workers,
        "git_head": git, "git_dirty": dirty, "code_sha256": {str(p.relative_to(ROOT)): sha(p) for p in code},
        "python": platform.python_version(), "numpy": np.__version__, "machine": platform.machine(),
    }
    target = ROOT / "reports/runs/size_study" / output
    if target.exists():
        raise FileExistsError(f"{target} exists; outputs are immutable, choose another --output")
    target.write_text(json.dumps({"manifest": manifest, "selection": selection, "results": results}, indent=1,
                                 default=lambda o: bool(o) if isinstance(o, np.bool_) else float(o)) + "\n")
    print(json.dumps({"seconds": manifest["seconds"], "selection": selection}))


# ---------------------------------------------------------------------------
# Version 4: confirmation of EWC q=4 (amendment A4) on further nulls. --study confirm
# ---------------------------------------------------------------------------

DEV_PATHS = ROOT / "data/runs/study_b/2026-11-14-b1-dev/paths.npz"
PRIMARY_PAIRS = (("LW", "S"), ("QIS", "LW"), ("SPEC", "LW"))
CONFIRM_QS = (4, 8)
CRASH = -0.20
BATCH = 100


def fit_development_strategies():
    """Gaussian-QML GARCH(1,1) fits to the B1 development n=252 gross paths of the primary family.

    Only parameters are estimated; no statistic, p-value or interval is computed on these series.
    """
    from robust_portfolio.inference import fit_garch11
    from robust_portfolio.inference.garch import standardize_rows
    data = np.load(DEV_PATHS, allow_pickle=False)
    fits, z = {}, {}
    for c in ("U", "C1"):
        for name in ("S", "LW", "QIS", "SPEC"):
            key = f"252|{name}-{c}|gross"
            f = fit_garch11(data[key])
            if not f.converged or not f.persistence < 1:
                raise RuntimeError(f"GARCH fit failed for {key}")
            fits[f"{name}-{c}"] = f
            z[f"{name}-{c}"] = f.standardized_residuals
    for k in z:
        z[k] = standardize_rows(z[k][:, None])[:, 0]
    return fits, z


def garch_paths(omega, alpha, beta, z, shock=None):
    """Vectorised GARCH(1,1): z (K, n, m) innovations, parameters (m,); h starts at the unconditional
    variance; ``shock`` (K, n, m) is added to e_t before it feeds the recursion. Returns (e, h)."""
    k, n, m = z.shape
    h = np.broadcast_to(omega / (1 - alpha - beta), (k, m)).copy()
    e = np.empty_like(z)
    hs = np.empty_like(z)
    prev = np.zeros((k, m))
    for t in range(n):
        if t:
            h = omega + alpha * prev**2 + beta * h
        prev = np.sqrt(h) * z[:, t]
        if shock is not None:
            prev = prev + shock[:, t]
        e[:, t], hs[:, t] = prev, h
    return e, hs


def _confirm_stats(x, functional):
    from robust_portfolio.inference import cosine_basis, influence_series
    from robust_portfolio.inference.bootstrap import hac_standard_error
    from scipy.stats import norm
    y = functional.transform(x)
    est, u = influence_series(y, functional)
    lam = cosine_basis(y.shape[0], max(CONFIRM_QS)) @ u
    se = [math.sqrt(float(np.mean(lam[:q] ** 2)) / y.shape[0]) for q in CONFIRM_QS]
    _, se_hac, _ = hac_standard_error(y, functional)
    return est, se, float(2 * norm.sf(abs(est) / se_hac))


def portfolio_population_p(p):
    pp = dict(PORTFOLIO)
    betas = np.linspace(0.6, 1.4, p)
    corr = np.full((p, p), pp["idiosyncratic"]["constant_correlation"])
    np.fill_diagonal(corr, 1.0)
    cov = np.outer(betas, betas) * pp["factor"]["unconditional_variance"] + corr * pp["idiosyncratic"]["unconditional_variance"]
    w1 = np.full(p, 1.0 / p)
    w2 = betas**-4.0 / np.sum(betas**-4.0)
    w2 = w2 * math.sqrt(float(w1 @ cov @ w1) / float(w2 @ cov @ w2))
    return {"betas": betas, "corr": corr, "w1": w1, "w2": w2, "var1": float(w1 @ cov @ w1),
            "var2": float(w2 @ cov @ w2), "corr12": float(w1 @ cov @ w2 / math.sqrt(float(w1 @ cov @ w1 * (w2 @ cov @ w2))))}


def confirm_cells(fits):
    cells = {}
    for c in ("U", "C1"):
        for a, b in PRIMARY_PAIRS:
            for innov in ("gauss", "resid"):
                cells[f"N4{innov}:{a}-{c}_vs_{b}-{c}"] = ("delta", "N4", (f"{a}-{c}", f"{b}-{c}"), innov)
    for name in fits:
        for innov in ("gauss", "resid"):
            cells[f"N4{innov}:{name}:E1E2"] = ("ell", "N4", (name,), innov)
    cells["N6:separate_crash_additive"] = ("delta", "N6", "separate", "additive")
    cells["N6:separate_crash_feedback"] = ("delta", "N6", "separate", "feedback")
    cells["N6:portfolio10_crash_additive"] = ("delta", "N6", "portfolio10", "additive")
    cells["N3:portfolio49"] = ("delta_ell", "N3", "portfolio49", None)
    return cells


def confirm_job(job):
    base, cell_id, cell, spec, n_obs, batch, n_in_batch = job
    kind, family, target, variant = spec
    ss = np.random.SeedSequence([base, 404, cell_id, n_obs, batch])
    rng = np.random.default_rng(ss)
    w = ROLLING["window"]
    burn = 500
    out = []
    if family == "N4":
        fits, zres = fit_development_strategies()
        names = list(target)
        f = [fits[nm] for nm in names]
        omega = np.array([x.omega for x in f])
        alpha = np.array([x.alpha for x in f])
        beta = np.array([x.beta for x in f])
        if len(names) == 2:  # rescale series 2 to series 1's unconditional variance
            omega[1] *= f[0].unconditional_variance / f[1].unconditional_variance
        n_tot = burn + w + n_obs
        if variant == "gauss":
            if len(names) == 2:
                rho = float(np.corrcoef(zres[names[0]], zres[names[1]])[0, 1])
                g = rng.standard_normal((n_in_batch, n_tot, 2))
                g[..., 1] = rho * g[..., 0] + math.sqrt(1 - rho**2) * g[..., 1]
            else:
                g = rng.standard_normal((n_in_batch, n_tot, 1))
        else:
            rows = np.column_stack([zres[nm] for nm in names])
            from robust_portfolio.inference.garch import standardize_rows
            rows = standardize_rows(rows)
            g = rows[rng.integers(0, rows.shape[0], size=(n_in_batch, n_tot))]
        e, h = garch_paths(omega, alpha, beta, g)
        e, h = e[:, burn:], h[:, burn:]
        for i in range(n_in_batch):
            if len(names) == 2:
                out.append({"delta": _confirm_stats(e[i, w:], LOG_VARIANCE_RATIO)})
            else:
                r = e[i, :, 0]
                out.append({"E1": _confirm_stats(np.column_stack([r[w:] ** 2, h[i, w:, 0]]), LOG_SECOND_MOMENT_RATIO),
                            "E2": _confirm_stats(np.column_stack([r[w:] ** 2, rolling_frozen(r, n_obs)]),
                                                 LOG_SECOND_MOMENT_RATIO)})
    elif family == "N6":
        n_tot = GARCH["burn_in"] + n_obs
        crash_at = rng.integers(0, n_obs, size=n_in_batch)
        if target == "separate":
            rho = GARCH["innovation_correlation"]
            g = rng.standard_normal((n_in_batch, n_tot, 2))
            g[..., 1] = rho * g[..., 0] + math.sqrt(1 - rho**2) * g[..., 1]
            par = np.array([GARCH["omega"]] * 2), np.array([GARCH["alpha"]] * 2), np.array([GARCH["beta"]] * 2)
            shock = None
            if variant == "feedback":
                shock = np.zeros_like(g)
                shock[np.arange(n_in_batch), GARCH["burn_in"] + crash_at, :] = CRASH
            r, _ = garch_paths(*par, g, shock)
            r = r[:, GARCH["burn_in"]:]
        else:
            pop = portfolio_population()
            r = _portfolio_batch(pop, n_in_batch, n_tot, GARCH["burn_in"], rng)[0]
        if variant == "additive":
            r = r.copy()
            r[np.arange(n_in_batch), crash_at, :] += CRASH
        for i in range(n_in_batch):
            out.append({"delta": _confirm_stats(r[i], LOG_VARIANCE_RATIO)})
    else:  # N3: p = 49 portfolio null; Delta and ell E1/E2 for portfolio 1
        pop = portfolio_population_p(49)
        n_tot = PORTFOLIO["burn_in"] + w + n_obs
        r, v1 = _portfolio_batch(pop, n_in_batch, n_tot, PORTFOLIO["burn_in"], rng)
        for i in range(n_in_batch):
            x = r[i, :, 0]
            out.append({"delta": _confirm_stats(r[i, w:], LOG_VARIANCE_RATIO),
                        "E1": _confirm_stats(np.column_stack([x[w:] ** 2, v1[i, w:]]), LOG_SECOND_MOMENT_RATIO),
                        "E2": _confirm_stats(np.column_stack([x[w:] ** 2, rolling_frozen(x, n_obs)]),
                                             LOG_SECOND_MOMENT_RATIO)})
    return cell, n_obs, out


def _portfolio_batch(pop, k, n_tot, burn, rng):
    """CCC-GARCH factor portfolios for a batch: returns r (k, n, 2) and the conditional variance of w1 (k, n)."""
    f, e = PORTFOLIO["factor"], PORTFOLIO["idiosyncratic"]
    p = pop["betas"].size
    z = np.concatenate([rng.standard_normal((k, n_tot, 1)),
                        rng.standard_normal((k, n_tot, p)) @ np.linalg.cholesky(pop["corr"]).T], axis=2)
    omega = np.r_[f["unconditional_variance"] * (1 - f["alpha"] - f["beta"]),
                  np.full(p, e["unconditional_variance"] * (1 - e["alpha"] - e["beta"]))]
    alpha = np.r_[f["alpha"], np.full(p, e["alpha"])]
    beta = np.r_[f["beta"], np.full(p, e["beta"])]
    eps, hs = garch_paths(omega, alpha, beta, z)
    eps, hs = eps[:, burn:], hs[:, burn:]
    assets = eps[..., :1] * pop["betas"] + eps[..., 1:]
    r = assets @ np.column_stack([pop["w1"], pop["w2"]])
    s = np.sqrt(hs[..., 1:]) * pop["w1"]
    v1 = (pop["w1"] @ pop["betas"]) ** 2 * hs[..., 0] + np.einsum("kti,ij,ktj->kt", s, pop["corr"], s)
    return r, v1


def confirm_summary(rows):
    from scipy.stats import t as student_t
    crit = {q: float(student_t.ppf(0.975, q)) for q in CONFIRM_QS}
    est = np.array([x[0] for x in rows])
    se = np.array([x[1] for x in rows])
    out = {"n_sims": len(rows), "estimate_mean": float(est.mean()), "estimate_sd": float(est.std(ddof=1)),
           "hac_size": rate([x[2] <= TEST_LEVEL for x in rows])}
    for i, q in enumerate(CONFIRM_QS):
        out[f"ewc_q{q}"] = {"size": rate(np.abs(est) / se[:, i] > crit[q]),
                            "se_mean_over_sd": float(se[:, i].mean() / est.std(ddof=1))}
    return out


def main_confirm(n_sims, workers, base_seed, output):
    started = time.time()
    fits, _ = fit_development_strategies()
    cells = confirm_cells(fits)
    jobs = [(base_seed, ci, cell, spec, n, b, BATCH) for ci, (cell, spec) in enumerate(cells.items())
            for n in LENGTHS for b in range(n_sims // BATCH)]
    collected = {}
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for cell, n, out in pool.map(confirm_job, jobs):
            for row in out:
                for stat, val in row.items():
                    collected.setdefault((cell, n, stat), []).append(val)
    results = {}
    for (cell, n, stat), rows in sorted(collected.items()):
        results.setdefault(f"T{n}", {})[f"{cell}|{stat}"] = confirm_summary(rows)
    worst = {t: {q: max(v[f"ewc_q{q}"]["size"]["rate"] for v in res.values()) for q in CONFIRM_QS}
             for t, res in results.items()}
    fit_table = {k: {"omega": f.omega, "alpha": f.alpha, "beta": f.beta, "persistence": f.persistence,
                     "unconditional_variance": f.unconditional_variance, "converged": f.converged,
                     "gaussian_fourth_moment_index": 3 * f.alpha**2 + 2 * f.alpha * f.beta + f.beta**2}
                 for k, f in fits.items()}
    git = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    dirty = bool(subprocess.run(["git", "status", "--porcelain"], cwd=ROOT, capture_output=True, text=True).stdout)
    code = sorted(list((ROOT / "src/robust_portfolio/inference").glob("*.py")) + [Path(__file__)])
    manifest = {
        "version": 4, "purpose": "confirm EWC q=4 (amendment A4) on further nulls",
        "decision_threshold": "worst-case size <= 7.5%", "qs": CONFIRM_QS, "lengths": LENGTHS, "n_sims": n_sims,
        "batch": BATCH, "test_level": TEST_LEVEL,
        "nulls": {
            "N4gauss": "Gaussian-QML GARCH(1,1) fitted to B1 development n=252 gross paths (parameters only); "
                       "series 2 omega rescaled to series 1 unconditional variance; Gaussian innovations with the "
                       "correlation of the fitted standardized residuals; mu = 0; burn-in 500",
            "N4resid": "as N4gauss but innovations are jointly resampled iid rows of the standardized development "
                       "residuals (centred, unit variance): empirical fat tails including October 1987",
            "N4 ell": "per strategy fit: E1 v_hat = h, E2 252-day trailing mean of r^2 frozen 21 days; mu = 0",
            "N6": "one common crash day of -20% at a uniform position in the evaluation sample; additive = added "
                  "to both returns after simulation; feedback = added to both returns inside the GARCH recursion",
            "N3": "portfolio null with p = 49 assets (betas 0.6..1.4, other settings as the 10-asset model)",
            "gjr_t": "not implemented: only Gaussian GARCH(1,1) QML is available; N4resid stands in for fat tails"},
        "development_data": {"file": str(DEV_PATHS.relative_to(ROOT)), "sha256": sha(DEV_PATHS),
                             "keys": [f"252|{k}|gross" for k in fits], "use": "GARCH parameter fits only"},
        "garch_fits": fit_table, "portfolio49_population": {k: v for k, v in portfolio_population_p(49).items()
                                                            if k in ("var1", "var2", "corr12")},
        "base_seed": base_seed, "seed_rule": "SeedSequence([base_seed, 404, cell index, T, batch])",
        "mcse": "sqrt(p(1-p)/n_sims) per rate",
        "started_utc": datetime.fromtimestamp(started, timezone.utc).isoformat(),
        "seconds": round(time.time() - started, 1), "workers": workers, "git_head": git, "git_dirty": dirty,
        "code_sha256": {str(p.relative_to(ROOT)): sha(p) for p in code},
        "python": platform.python_version(), "numpy": np.__version__, "machine": platform.machine(),
    }
    target = ROOT / "reports/runs/size_study" / output
    if target.exists():
        raise FileExistsError(f"{target} exists; outputs are immutable, choose another --output")
    target.write_text(json.dumps({"manifest": manifest, "worst_case": worst, "results": results}, indent=1,
                                 default=lambda o: bool(o) if isinstance(o, np.bool_) else float(o)) + "\n")
    print(json.dumps({"seconds": manifest["seconds"], "worst_case": worst}))


# ---------------------------------------------------------------------------
# Version 5: null-imposed block resampling of B1 development pairs and the robust
# scale contrast Delta_abs. --study realistic
# ---------------------------------------------------------------------------

DEV2_PATHS = ROOT / "data/runs/study_b/2026-11-14-b1-dev2/paths.npz"
RESAMPLE_BLOCKS = (21, 63, 250)
R5_STRATEGIES = ("S", "SC", "LW", "QIS", "SPEC")
Q4_1987 = ("1987-10-01", "1987-12-31")
_DEV2 = {}


def dev2_population(population):
    """Development series as numpy arrays; population 'full' or 'ex_q4_1987' (rows of Oct-Dec 1987 removed)."""
    if population not in _DEV2:
        data = np.load(DEV2_PATHS, allow_pickle=False)
        dates = data["hold_dates"]
        keep = np.ones(dates.size, bool)
        if population == "ex_q4_1987":
            keep = ~((dates >= Q4_1987[0]) & (dates <= Q4_1987[1]))
        _DEV2[population] = {k: np.asarray(data[k])[keep] for k in data.files
                             if k.startswith("252|") and (k.endswith("|gross") or k.endswith("|forecast"))}
        _DEV2[population]["_n"] = int(keep.sum())
    return _DEV2[population]


def resample_indices(n_pop, n_obs, block, k, rng):
    """Circular block bootstrap row indices (k, n_obs): blocks of length ``block``, uniform starts."""
    n_blocks = -(-n_obs // block)
    starts = rng.integers(0, n_pop, size=(k, n_blocks))
    return ((starts[..., None] + np.arange(block)) % n_pop).reshape(k, -1)[:, :n_obs]


def _abs_stats(r, null_value):
    from robust_portfolio.inference import abs_deviation_influence, cosine_basis
    est, u = abs_deviation_influence(r[:, 0], r[:, 1])
    lam = cosine_basis(u.size, max(CONFIRM_QS)) @ u
    return est - null_value, [math.sqrt(float(np.mean(lam[:q] ** 2)) / u.size) for q in CONFIRM_QS]


def realistic_cells():
    cells = {}
    for pop in ("full", "ex_q4_1987"):
        for c in ("U", "C1"):
            for a, b in PRIMARY_PAIRS:
                for block in RESAMPLE_BLOCKS:
                    cells[f"R:{pop}:{a}-{c}_vs_{b}-{c}:L{block}"] = ("resample_pair", pop, (f"{a}-{c}", f"{b}-{c}"), block)
        for name in R5_STRATEGIES:
            for block in RESAMPLE_BLOCKS:
                cells[f"R:{pop}:ell:{name}-U:L{block}"] = ("resample_ell", pop, f"{name}-U", block)
    for dgp in ("separate", "common", "portfolio", "regime"):
        cells[f"V3abs:{dgp}"] = ("v3_abs", dgp, None, None)
    for c in ("U", "C1"):
        for a, b in PRIMARY_PAIRS:
            for innov in ("gauss", "resid"):
                cells[f"N4{innov}abs:{a}-{c}_vs_{b}-{c}"] = ("n4_abs", innov, (f"{a}-{c}", f"{b}-{c}"), None)
    return cells


def realistic_job(job):
    base, cell_id, cell, spec, n_obs, batch, k = job
    kind, a1, a2, a3 = spec
    rng = np.random.default_rng(np.random.SeedSequence([base, 505, cell_id, n_obs, batch]))
    out = {"rows": [], "abs_moments": []}
    if kind == "resample_pair":
        data = dev2_population(a1)
        x1, x2 = data[f"252|{a2[0]}|gross"], data[f"252|{a2[1]}|gross"]
        # null-imposed populations: equal (1/n) variances for Delta, equal mean absolute deviations for Delta_abs
        x2_var = x2 * math.sqrt(np.var(x1) / np.var(x2))
        x2_abs = x2 * (np.mean(np.abs(x1 - x1.mean())) / np.mean(np.abs(x2 - x2.mean())))
        idx = resample_indices(x1.size, n_obs, a3, k, rng)
        for i in range(k):
            out["rows"].append({"delta": _confirm_stats(np.column_stack([x1[idx[i]], x2_var[idx[i]]]),
                                                        LOG_VARIANCE_RATIO),
                                "delta_abs": _abs_stats(np.column_stack([x1[idx[i]], x2_abs[idx[i]]]), 0.0)})
    elif kind == "resample_ell":
        data = dev2_population(a1)
        r, v = data[f"252|{a2}|gross"], data[f"252|{a2}|forecast"]
        v = v * (np.sum(r**2) / np.sum(v))  # ell = 0 in the resampling population
        idx = resample_indices(r.size, n_obs, a3, k, rng)
        for i in range(k):
            out["rows"].append({"ell": _confirm_stats(np.column_stack([r[idx[i]] ** 2, v[idx[i]]]),
                                                      LOG_SECOND_MOMENT_RATIO)})
    elif kind == "v3_abs":
        if a1 == "portfolio":
            r = _portfolio_batch(portfolio_population(), k, PORTFOLIO["burn_in"] + n_obs, PORTFOLIO["burn_in"], rng)[0]
        else:
            g = rng.standard_normal((k, GARCH["burn_in"] + n_obs, 2))
            rho = GARCH["innovation_correlation"]
            g[..., 1] = rho * g[..., 0] + math.sqrt(1 - rho**2) * g[..., 1]
            par = [np.full(2, GARCH[x]) for x in ("omega", "alpha", "beta")]
            if a1 == "common":
                _, h = garch_paths(*(p[:1] for p in par), g[..., :1])
                r = np.sqrt(h) * g
            else:
                r, _ = garch_paths(*par, g)
            r = r[:, GARCH["burn_in"]:]
            if a1 == "regime":
                chain = np.stack([regime_path(n_obs, int(s)) for s in rng.integers(0, 2**31, size=k)])
                r = r * np.sqrt(chain)[..., None]
        out["rows"] = [{"delta_abs": _abs_stats(r[i], 0.0)} for i in range(k)]
        out["abs_moments"] = np.abs(r - r.mean(axis=1, keepdims=True)).mean(axis=1).tolist()
    else:  # n4_abs
        fits, zres = fit_development_strategies()
        f = [fits[nm] for nm in a2]
        omega = np.array([x.omega for x in f])
        alpha = np.array([x.alpha for x in f])
        beta = np.array([x.beta for x in f])
        omega[1] *= f[0].unconditional_variance / f[1].unconditional_variance
        n_tot = 500 + n_obs
        if a1 == "gauss":
            rho = float(np.corrcoef(zres[a2[0]], zres[a2[1]])[0, 1])
            g = rng.standard_normal((k, n_tot, 2))
            g[..., 1] = rho * g[..., 0] + math.sqrt(1 - rho**2) * g[..., 1]
        else:
            from robust_portfolio.inference.garch import standardize_rows
            rows = standardize_rows(np.column_stack([zres[nm] for nm in a2]))
            g = rows[rng.integers(0, rows.shape[0], size=(k, n_tot))]
        r, _ = garch_paths(omega, alpha, beta, g)
        r = r[:, 500:]
        out["rows"] = [{"delta_abs": _abs_stats(r[i], 0.0)} for i in range(k)]
        out["abs_moments"] = np.abs(r - r.mean(axis=1, keepdims=True)).mean(axis=1).tolist()
    return cell, n_obs, out


def summarise_with_truth(rows, truth):
    """confirm_summary for rows whose estimate is shifted by a known or simulated true value."""
    shifted = [(x[0] - truth, x[1], x[2] if len(x) > 2 else None) for x in rows]
    from scipy.stats import t as student_t
    est = np.array([x[0] for x in shifted])
    se = np.array([x[1] for x in shifted])
    out = {"n_sims": len(rows), "true_value": truth, "estimate_minus_truth_mean": float(est.mean()),
           "estimate_sd": float(est.std(ddof=1))}
    if shifted[0][2] is not None:
        out["hac_size"] = rate([x[2] <= TEST_LEVEL for x in shifted])
    for i, q in enumerate(CONFIRM_QS):
        crit = float(student_t.ppf(0.975, q))
        out[f"ewc_q{q}"] = {"size": rate(np.abs(est) / se[:, i] > crit),
                            "se_mean_over_sd": float(se[:, i].mean() / est.std(ddof=1))}
    return out


def main_realistic(n_sims, workers, base_seed, output):
    started = time.time()
    cells = realistic_cells()
    jobs = [(base_seed, ci, cell, spec, n, b, BATCH) for ci, (cell, spec) in enumerate(cells.items())
            for n in LENGTHS for b in range(n_sims // BATCH)]
    rows, moments = {}, {}
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for cell, n, out in pool.map(realistic_job, jobs):
            for row in out["rows"]:
                for stat, val in row.items():
                    rows.setdefault((cell, n, stat), []).append(val)
            moments.setdefault((cell, n), []).extend(out["abs_moments"])
    results = {}
    for (cell, n, stat), vals in sorted(rows.items()):
        truth = 0.0
        if stat == "delta_abs" and cells[cell][0] in ("v3_abs", "n4_abs"):
            m = np.array(moments[(cell, n)])  # pooled mean absolute deviations of both series over all simulations
            truth = float(np.log(m[:, 0].mean()) - np.log(m[:, 1].mean()))
        results.setdefault(f"T{n}", {})[f"{cell}|{stat}"] = summarise_with_truth(vals, truth)
    worst = {}
    for t_key, res in results.items():
        groups = {"delta_resample": [v for k, v in res.items() if k.startswith("R:") and k.endswith("|delta")],
                  "delta_abs_resample": [v for k, v in res.items() if k.startswith("R:") and k.endswith("|delta_abs")],
                  "ell_resample": [v for k, v in res.items() if k.startswith("R:") and k.endswith("|ell")],
                  "delta_abs_v3": [v for k, v in res.items() if k.startswith("V3abs")],
                  "delta_abs_n4": [v for k, v in res.items() if k.startswith("N4")]}
        worst[t_key] = {g: {q: max(v[f"ewc_q{q}"]["size"]["rate"] for v in vs) for q in CONFIRM_QS}
                        for g, vs in groups.items() if vs}
    populations = {}
    for pop in ("full", "ex_q4_1987"):
        d = dev2_population(pop)
        populations[pop] = {"n_rows": d["_n"]}
    git = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    dirty = bool(subprocess.run(["git", "status", "--porcelain"], cwd=ROOT, capture_output=True, text=True).stdout)
    code = sorted(list((ROOT / "src/robust_portfolio/inference").glob("*.py")) + [Path(__file__)])
    manifest = {
        "version": 5, "purpose": "EWC size under null-imposed block resampling of B1 development pairs; "
                                 "robust scale contrast Delta_abs",
        "qs": CONFIRM_QS, "lengths": LENGTHS, "n_sims": n_sims, "batch": BATCH, "test_level": TEST_LEVEL,
        "resampling": {"blocks": RESAMPLE_BLOCKS, "scheme": "circular block bootstrap of the development pair, "
                       "same indices for both series, uniform starts, blocks concatenated and truncated to T",
                       "delta_null": "series 2 rescaled by sd1/sd2 (1/n variances): Delta = 0 in the population",
                       "delta_abs_null": "series 2 rescaled by MAD1/MAD2: Delta_abs = 0 in the population",
                       "ell_null": "forecast rescaled by sum r^2 / sum v: ell = 0 in the population",
                       "populations": populations, "q4_1987_removed": Q4_1987,
                       "pairs": [f"{a}-{c} vs {b}-{c}" for c in ("U", "C1") for a, b in PRIMARY_PAIRS],
                       "r5_strategies": [f"{s}-U" for s in R5_STRATEGIES]},
        "delta_abs": "log mean|r1 - mean r1| - log mean|r2 - mean r2|; influence psi = |r-mu| - D + c (r-mu), "
                     "c = P(r<mu) - P(r>mu); EWC on u = psi1/D1 - psi2/D2",
        "delta_abs_truth": "0 for resampling populations; for simulated DGPs the pooled log ratio of mean absolute "
                           "deviations over the same simulations (exactly 0 only for identically distributed pairs)",
        "development_data": {"file": str(DEV2_PATHS.relative_to(ROOT)), "sha256": sha(DEV2_PATHS),
                             "use": "resampling population and GARCH fits only; no statistic, p-value or interval "
                                    "computed on the development pairs themselves"},
        "base_seed": base_seed, "seed_rule": "SeedSequence([base_seed, 505, cell index, T, batch])",
        "mcse": "sqrt(p(1-p)/n_sims) per rate",
        "started_utc": datetime.fromtimestamp(started, timezone.utc).isoformat(),
        "seconds": round(time.time() - started, 1), "workers": workers, "git_head": git, "git_dirty": dirty,
        "code_sha256": {str(p.relative_to(ROOT)): sha(p) for p in code},
        "python": platform.python_version(), "numpy": np.__version__, "machine": platform.machine(),
    }
    target = ROOT / "reports/runs/size_study" / output
    if target.exists():
        raise FileExistsError(f"{target} exists; outputs are immutable, choose another --output")
    target.write_text(json.dumps({"manifest": manifest, "worst_case": worst, "results": results}, indent=1,
                                 default=lambda o: bool(o) if isinstance(o, np.bool_) else float(o)) + "\n")
    print(json.dumps({"seconds": manifest["seconds"], "worst_case": worst}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sims", type=int, default=1000)
    parser.add_argument("--boot", type=int, default=499)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--seed", type=int, default=20261115)
    parser.add_argument("--output", default=None)
    parser.add_argument("--study", choices=("bootstrap", "ewc", "confirm", "realistic"), default="bootstrap")
    args = parser.parse_args()
    if args.study == "realistic":
        main_realistic(args.sims, args.workers, args.seed, args.output or "size_study_b_v5_realistic.json")
    elif args.study == "confirm":
        main_confirm(args.sims, args.workers, args.seed, args.output or "size_study_b_v4_confirm.json")
    elif args.study == "ewc":
        main_ewc(args.sims, args.workers, args.seed, args.output or "size_study_b_v3_ewc.json")
    else:
        main(args.sims, args.boot, args.workers, args.seed, args.output or "size_study_b_v2.json")
