"""Run the Study A scale cell of amendment A7 (items 15-18): Sigma_D = D R D with
R the A3p200 correlation and D the B2 v3 warm-up volatility profile, against
the D = I baseline on the same draws. Explanatory check; no p-values, no Holm.

Usage: python scripts/run_study_a_scale.py --stage {smoke,full} --reps R --run-id <id> [--workers 4]
Writes reports/runs/study_a_scale/<id>/summary.json and raw arrays to
data/runs/study_a_scale/<id>/. Never overwrites an existing run directory.

Populations (all paired on the same Gaussian innovations Z):
- I: D = I, Sigma = R (the A7 baseline).
- B2: D = B2 warm-up daily standard deviations, permuted by default_rng(1729).
- A3native: D = sqrt(diag) of the A3p200 covariance, i.e. the A3p200 population
  itself (descriptive bridge to the supplement's A3p200 cell; not in item 18).
"""

import argparse
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
from functools import lru_cache
import hashlib
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import time

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_v, "1")          # one BLAS thread per worker process
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from robust_portfolio.data.b2_returns import load_b2_panel  # noqa: E402
from robust_portfolio.simulation import population as popmod  # noqa: E402
from robust_portfolio.simulation import scale_cell as sc  # noqa: E402
from robust_portfolio.simulation.population import make_population  # noqa: E402
from robust_portfolio.simulation.study_a import oracles  # noqa: E402

LABEL = "Study A scale cell, amendment A7 items 15-18 (tag a7-preregistered-2026-11-14); explanatory check"
P = 200
NS = (126, 252, 504)
POPULATIONS = ("I", "B2", "A3native")
WARMUP = ("2016-06-01", "2018-05-31")
B2_PANEL = ROOT / "data/work/b2/v3/b2_panel_returns.npz"
B2_RECORD = ROOT / "reports/provenance/data/b2_panel_2026-11-14_v3.json"
MAX_WORKERS = 4
CHUNK = 50


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def vec_sha(v):
    return hashlib.sha256(np.ascontiguousarray(v, dtype=np.float64).tobytes()).hexdigest()


@lru_cache(maxsize=None)
def b2_profile():
    """Daily sd (ddof=1) of the 200 B2 v3 series over the warm-up, loaded as
    run_study_b.load('B2') (panel hash checked against its provenance record)."""
    record = json.loads(B2_RECORD.read_text())
    if sha(B2_PANEL) != record["panel_sha256"]:
        raise SystemExit("B2 panel file differs from its provenance record")
    dates, names, R = load_b2_panel(B2_PANEL, record["universe_sha256"])
    dates = np.asarray(dates, "datetime64[D]")
    keep = (dates >= np.datetime64(WARMUP[0])) & (dates <= np.datetime64(WARMUP[1]))
    sd = R[keep].std(axis=0, ddof=1)
    meta = {"rows": int(keep.sum()), "first_date": str(dates[keep][0]), "last_date": str(dates[keep][-1]),
            "panel_sha256": record["panel_sha256"], "universe_sha256": record["universe_sha256"],
            "record": str(B2_RECORD.relative_to(ROOT)), "record_sha256": sha(B2_RECORD)}
    return sd, tuple(names), meta


@lru_cache(maxsize=None)
def setup():
    cov = make_population("A3", P).covariance
    r = sc.correlation(cov)
    sd, _, _ = b2_profile()
    perm, d_b2 = sc.permuted_profile(sd)
    profiles = {"I": None, "B2": d_b2, "A3native": np.sqrt(np.diag(cov))}
    orcs = {k: oracles(r if v is None else sc.scaled_covariance(r, v)) for k, v in profiles.items()}
    return r, profiles, orcs, perm


def work(args):
    n, reps, stream = args
    r, profiles, orcs, _ = setup()
    recs = [sc.replication(r, profiles, orcs, n, rep, stream) for rep in reps]
    return n, {k: sc.stack([x[k] for x in recs]) for k in profiles}


def git(*args):
    return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True).stdout


def stats(v):
    v = np.asarray(v, float)
    q = np.quantile(v, [0.0, 0.1, 0.25, 0.5, 0.75, 0.9, 1.0])
    return {"min": q[0], "p10": q[1], "p25": q[2], "median": q[3], "p75": q[4], "p90": q[5], "max": q[6],
            "mean": float(v.mean()), "max_over_min": float(v.max() / v.min()),
            "variance_max_over_min": float((v.max() / v.min()) ** 2)}


def main(stage, reps, run_id, workers):
    workers = min(workers, MAX_WORKERS)
    git_head, dirty = git("rev-parse", "HEAD").strip(), git("status", "--porcelain").splitlines()
    out = ROOT / "reports/runs/study_a_scale" / run_id
    raw = ROOT / "data/runs/study_a_scale" / run_id
    out.mkdir(parents=True, exist_ok=False)
    raw.mkdir(parents=True, exist_ok=False)
    stream = sc.SMOKE_STREAM if stage == "smoke" else sc.SCALE_STREAM
    r, profiles, orcs, perm = setup()
    sd, names, b2meta = b2_profile()
    tasks = [(n, list(range(s, min(reps, s + CHUNK))), stream) for n in NS for s in range(0, reps, CHUNK)]
    started = time.time()
    parts = {}
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for n, res in pool.map(work, tasks):      # order preserved: replication order within n
            for k, arr in res.items():
                parts.setdefault((k, n), []).append(arr)
    seconds = round(time.time() - started, 1)
    arrays = {}
    for key, arrs in parts.items():
        arrays[key] = {f: np.concatenate([x[f] for x in arrs]) for f in arrs[0]}
        np.savez_compressed(raw / f"{key[0]}_n{key[1]}.npz", **arrays[key])
    np.save(raw / "R.npy", r)
    np.save(raw / "D_B2_permuted.npy", profiles["B2"])
    cells = {f"{k}_n{n}": sc.summarize(arrays[(k, n)]) for k in POPULATIONS for n in NS}
    prediction = {f"n{n}": sc.prediction_check(arrays[("I", n)], arrays[("B2", n)]) for n in NS}
    bridge = {f"n{n}": sc.prediction_check(arrays[("I", n)], arrays[("A3native", n)]) for n in NS}
    code = [Path(__file__)] + sorted((ROOT / "src/robust_portfolio").rglob("*.py"))
    d_b2 = profiles["B2"]
    manifest = {
        "run_id": run_id, "study": "A-scale", "label": LABEL, "stage": stage, "stream": stream,
        "reps_per_cell": reps, "p": P, "n_grid": NS, "methods": sc.METHODS, "constraints": sc.CONSTRAINTS,
        "populations": {"I": "Sigma = R (D = I), A7 baseline",
                        "B2": "Sigma = D R D, D = permuted B2 v3 warm-up daily sd",
                        "A3native": "Sigma = D_A R D_A = A3p200 covariance (descriptive bridge, not item 18)"},
        "pairing": "X_I = Z chol(R)' from draw_sample(Population('A3', R), n, rep, stream); X_D = X_I * d "
                   "(exact draw from N(0, D R D) on the same Z)",
        "seeds": {"draw_seed": popmod._DRAW_SEED, "structure_seed": popmod._STRUCTURE_SEED,
                  "draw_spawn_key": f"({stream}, 3, {P}, n, replication)",
                  "permutation_seed": sc.PERMUTATION_SEED,
                  "permutation_rule": "np.random.default_rng(1729).permutation(200); asset i of R gets sd[perm[i]]",
                  "streams_used_before": [11, 21, 22, 31, 32, 33, 34, 35, 36]},
        "R_sha256": vec_sha(r), "R_source": "correlation of make_population('A3', 200).covariance",
        "R_min_eigenvalue": float(np.linalg.eigvalsh(r)[0]),
        "b2_profile": {**b2meta, "sd_ddof": 1, "warmup": WARMUP,
                       "sd_sha256_universe_order": vec_sha(sd), "sd_sha256_permuted": vec_sha(d_b2),
                       "summary": stats(sd)},
        "permutation": [int(i) for i in perm],
        "permuted_assets": [names[i] for i in perm],
        "A3native_sd_summary": stats(profiles["A3native"]),
        "oracle_variance": {k: {c: o.variance[c] for c in sc.CONSTRAINTS} for k, o in orcs.items()},
        "oracle_C1_active_assets": {k: int((o.weights["C1"] > 1e-8).sum()) for k, o in orcs.items()},
        "prediction_rule": "A7 item 18: change = mean over replications of (LW-LWZ)_B2 - (LW-LWZ)_I; "
                           "'holds' = change > 0; 'resolved_2mcse' = |change| > 2 MCSE (descriptive, no test)",
        "started_utc": datetime.fromtimestamp(started, timezone.utc).isoformat(),
        "seconds": seconds, "workers": workers, "chunk": CHUNK,
        "git_head_at_start": git_head, "git_dirty_at_start": dirty,
        "code_sha256": {str(p.relative_to(ROOT)): sha(p) for p in code if "__pycache__" not in p.parts},
        "protocol_sha256": sha(ROOT / "docs/experimental_protocol.md"),
        "python": platform.python_version(), "numpy": np.__version__,
        "raw_arrays": str(raw.relative_to(ROOT)),
    }
    import osqp
    import scipy
    import sklearn
    manifest.update(scipy=scipy.__version__, osqp=osqp.__version__, sklearn=sklearn.__version__)
    (out / "summary.json").write_text(json.dumps(
        {"manifest": manifest, "prediction_item18": prediction, "bridge_I_to_A3native": bridge,
         "cells": cells}, indent=1, default=float) + "\n")
    print(json.dumps({"seconds": seconds, "cells": len(cells), "prediction": {
        n: {c: (round(v["change"], 4), round(v["change_mcse"], 4), v["holds"]) for c, v in p.items()}
        for n, p in prediction.items()}}))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--stage", choices=("smoke", "full"), required=True)
    ap.add_argument("--reps", type=int, required=True)
    ap.add_argument("--run-id", required=True)
    ap.add_argument("--workers", type=int, default=MAX_WORKERS)
    a = ap.parse_args()
    main(a.stage, a.reps, a.run_id, a.workers)
