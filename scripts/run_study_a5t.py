"""Supplementary Study A cell A5t (amendment A6 item 6).

A5's covariance (B1 development industries) with multivariate t(5) rows
(common radial scale, covariance unchanged), n = 252, U, 2,000 replications on
its own stream 36, paired with a Gaussian A5 control that uses the same Gaussian
draws without the radial factor. Purpose, fixed before EF: (i) a tail-adjusted
prediction of the B1 R5 statistic, ell ~ -log(predicted / true variance), for
R6; (ii) a direct test of the reading that heavy common-scale tails explain
most of the development calibration gap. Supplementary and descriptive; the
SF-frozen Study A run is unchanged.

Usage: python scripts/run_study_a5t.py [--reps 2000]
Writes reports/runs/study_a_supplement/2026-11-14-a5t/summary.json (refuses to overwrite).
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
import zlib

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_v, "1")
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from robust_portfolio.data.french import complete_panel, parse_french_daily  # noqa: E402
from robust_portfolio.simulation.population import Population, draw_sample  # noqa: E402
from robust_portfolio.simulation.study_a import METHODS, make_a5_population, oracles  # noqa: E402
from robust_portfolio.simulation import study_a_supplement as sup  # noqa: E402

FRENCH = ROOT / "data/sources/french/2026-11-13/49_Industry_Portfolios_daily_CSV.zip"
STREAM = 36
N = 252
NU = 5
OUT = ROOT / "reports/runs/study_a_supplement/2026-11-14-a5t"
REPORTED = ("S", "LW", "SPEC", "QIS", "ORC")


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def ratio_of_means(pred, true, boot=1000, seed=0):
    pred, true = np.asarray(pred), np.asarray(true)
    ok = np.isfinite(pred) & np.isfinite(true)
    pred, true = pred[ok], true[ok]
    r = pred.sum() / true.sum()
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, pred.size, size=(boot, pred.size))
    b = pred[idx].sum(axis=1) / true[idx].sum(axis=1)
    return float(r), float(b.std(ddof=1)), int(ok.sum())


def main(reps):
    if OUT.exists():
        raise SystemExit(f"{OUT} exists; outputs are immutable")
    started = time.time()
    panel = complete_panel(parse_french_daily(FRENCH), "1971-03-12", "1989-12-29")
    base = make_a5_population(panel.returns)
    sigma = base.covariance
    orc = oracles(sigma)
    designs = {"A5-gauss": Population("A5", sigma, None), "A5t": Population("A5", sigma, NU)}
    rec = {d: {"pred": {m: [] for m in REPORTED}, "true": {m: [] for m in REPORTED}, "dl": {m: [] for m in REPORTED},
               "sc_pred": []} for d in designs}
    u = list(METHODS).index
    for rep in range(reps):
        for d, pop in designs.items():
            x = draw_sample(pop, N, rep, STREAM)       # same Gaussian draw; A5t adds the radial factor
            out = sup.evaluate_sample(x, sigma, orc, methods=REPORTED)
            for m in REPORTED:
                rec[d]["pred"][m].append(out["pred_var"][u(m), 0])
                rec[d]["true"][m].append(out["true_var"][u(m), 0])
                rec[d]["dl"][m].append(out["dl"][u(m), 0])
            rec[d]["sc_pred"].append(out["sc_pred"])
    summary = {}
    for d in designs:
        cell = {}
        for m in REPORTED + ("SC",):
            pred = rec[d]["sc_pred"] if m == "SC" else rec[d]["pred"][m]
            true = rec[d]["true"]["S" if m == "SC" else m]
            r, se, k = ratio_of_means(pred, true, seed=zlib.crc32(f"{d}|{m}".encode()))
            cell[m] = {"pred_over_true": r, "boot_se": se, "implied_ell": float(-np.log(r)), "reps": k}
            if m != "SC":
                dl = np.asarray(rec[d]["dl"][m])
                cell[m]["dl_mean"] = float(np.nanmean(dl))
        summary[d] = cell
    git = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    dirty = subprocess.run(["git", "status", "--porcelain"], cwd=ROOT, capture_output=True, text=True).stdout
    code = [Path(__file__), ROOT / "src/robust_portfolio/simulation/study_a_supplement.py",
            ROOT / "src/robust_portfolio/simulation/study_a.py", ROOT / "src/robust_portfolio/simulation/population.py"]
    manifest = {"label": "supplementary, after SF; descriptive (A6 item 6)", "stream": STREAM, "n": N, "nu": NU,
                "reps": reps, "constraint": "U",
                "pairing": "A5-gauss and A5t share the Gaussian draw; A5t multiplies each row by sqrt((nu-2)/chi2_nu)",
                "implied_ell": "-log(sum predicted / sum true variance), the Study A analogue of the Study B ell",
                "french_sha256": sha(FRENCH), "git_head": git, "git_dirty": bool(dirty),
                "code_sha256": {str(p.relative_to(ROOT)): sha(p) for p in code},
                "seconds": round(time.time() - started, 1),
                "started_utc": datetime.fromtimestamp(started, timezone.utc).isoformat(),
                "python": platform.python_version(), "numpy": np.__version__}
    OUT.mkdir(parents=True)
    (OUT / "summary.json").write_text(json.dumps({"manifest": manifest, "cells": summary}, indent=1) + "\n")
    print(json.dumps({d: {m: (round(v["pred_over_true"], 3), round(v["implied_ell"], 3)) for m, v in c.items()}
                      for d, c in summary.items()}, indent=1), f"{manifest['seconds']} s")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--reps", type=int, default=2000)
    main(ap.parse_args().reps)
