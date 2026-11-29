"""Run the supplementary Study A designs (added after SF following a review;
 descriptive, not part of the frozen Study A run).

Usage: python scripts/run_study_a_supplement.py --stage {smoke,full} --reps R --run-id <id> [--workers 6]
Writes reports/runs/study_a_supplement/<id>/summary.json and raw arrays to
data/runs/study_a_supplement/<id>/. Never overwrites an existing run directory.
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
from robust_portfolio.data.french import complete_panel, parse_french_daily  # noqa: E402
from robust_portfolio.simulation import population as popmod  # noqa: E402
from robust_portfolio.simulation.population import make_population  # noqa: E402
from robust_portfolio.simulation.study_a import METHODS, make_a5_population, oracles  # noqa: E402
from robust_portfolio.simulation.study_a_summary import summarize_cell  # noqa: E402
from robust_portfolio.simulation import study_a_supplement as sup  # noqa: E402

LABEL = "supplementary, added after SF (tag sf-2026-11-14) following a review; descriptive"
P = 49
NS = (63, 126, 252, 504)
NS_P200 = (126, 252, 504)
ROT_DESIGNS = ("A3", "A3R", "A3H", "A5", "A5R", "A5H")
A6_DESIGNS = ("A6", "A6-0")
FRENCH = ROOT / "data/sources/french/2026-11-13/49_Industry_Portfolios_daily_CSV.zip"
FROZEN = ROOT / "reports/runs/study_a/2026-11-14-scientific/summary.json"
MAX_WORKERS = 6


@lru_cache(maxsize=None)
def base_population(name, p=P):
    if name == "A5":
        panel = complete_panel(parse_french_daily(FRENCH), "1971-03-12", "1989-12-29")
        return make_a5_population(panel.returns)
    return make_population(name, p)


@lru_cache(maxsize=None)
def rotation(kind):
    return sup.haar_orthogonal(P, sup.ROTATION_SEED, fix_ones=(kind == "R"))


@lru_cache(maxsize=None)
def setup(design):
    """(base population, Q or None, oracles of the evaluated population, kind)."""
    if design in ROT_DESIGNS:
        base = base_population(design[:2])
        q = rotation(design[2]) if len(design) == 3 else None
        pop = base if q is None else sup.rotate_population(base, q, design)
        return base, q, oracles(pop.covariance), "rotation"
    if design in A6_DESIGNS:
        base = base_population("A3")
        return base, None, oracles(base.covariance), "a6"
    if design == "A3p200":
        base = base_population("A3", 200)
        return base, None, oracles(base.covariance), "p200"
    raise ValueError(design)


def work(args):
    design, n, reps, stream = args
    base, q, orc, kind = setup(design)
    if kind == "a6":
        ab = (sup.GARCH_ALPHA, sup.GARCH_BETA) if design == "A6" else (0.0, 0.0)
        recs = [sup.a6_replication(base, n, r, stream, orc, *ab) for r in reps]
    else:
        methods = sup.PN_METHODS if n - 1 < base.covariance.shape[0] else METHODS
        recs = [sup.rotation_replication(base, q, n, r, stream, orc, methods) for r in reps]
    return design, n, sup.stack(recs)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def git(*args):
    return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True).stdout


def main(stage, reps, run_id, workers):
    workers = min(workers, MAX_WORKERS)
    git_head, dirty = git("rev-parse", "HEAD").strip(), git("status", "--porcelain").splitlines()
    out = ROOT / "reports/runs/study_a_supplement" / run_id
    raw = ROOT / "data/runs/study_a_supplement" / run_id
    out.mkdir(parents=True, exist_ok=False)
    raw.mkdir(parents=True, exist_ok=False)
    stream = sup.SMOKE_STREAM if stage == "smoke" else sup.SUPPLEMENT_STREAM
    cells = ([(d, n) for d in ROT_DESIGNS for n in NS] + [(d, n) for d in A6_DESIGNS for n in NS]
             + [("A3p200", n) for n in NS_P200])
    tasks = []
    for d, n in cells:
        chunk = max(1, reps // (20 if d == "A3p200" else 10))
        tasks += [(d, n, list(range(s, min(reps, s + chunk))), stream) for s in range(0, reps, chunk)]
    tasks.sort(key=lambda t: t[0] != "A3p200")        # slow cells first
    started = time.time()
    parts = {}
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for design, n, arr in pool.map(work, tasks):
            parts.setdefault((design, n), []).append(arr)
    arrays = {}
    for key, arrs in parts.items():
        # pool.map preserves task order, and tasks are in replication order within a cell
        arrays[key] = {k: np.concatenate([x[k] for x in arrs]) for k in arrs[0]}
        np.savez_compressed(raw / f"{key[0]}_n{key[1]}.npz", **arrays[key])
    for kind in ("R", "H"):
        np.save(raw / f"rotation_Q_{kind}.npy", rotation(kind))
    summary = {}
    for (design, n), a in sorted(arrays.items()):
        cell = summarize_cell(a)
        if design in ROT_DESIGNS or design == "A3p200":
            cell["supplement"] = sup.rotation_extras(a)
        if design in ROT_DESIGNS and len(design) == 3:
            cell["supplement"]["equivariance_vs_" + design[:2]] = sup.equivariance_check(
                arrays[(design[:2], n)], a)
        if design in A6_DESIGNS:
            cell["supplement"] = sup.a6_extras(a)
        summary[f"{design}_n{n}"] = cell
    code = sorted(list((ROOT / "src/robust_portfolio").rglob("*.py"))
                  + [Path(__file__), ROOT / "scripts/report_study_a_supplement.py"])
    manifest = {
        "run_id": run_id, "study": "A-supplement", "label": LABEL, "stage": stage,
        "stream": stream, "reps_per_cell": reps, "p": P, "n_grid": NS, "n_grid_p200": NS_P200,
        "designs": {"rotation": ROT_DESIGNS, "a6": A6_DESIGNS, "p200": ["A3p200"]},
        "seeds": {"draw_seed": popmod._DRAW_SEED, "structure_seed": popmod._STRUCTURE_SEED,
                  "rotation_seed": sup.ROTATION_SEED,
                  "draw_spawn_key": "(stream, setting_id, p, n, replication); A6 setting_id 6",
                  "rotation_spawn_key": "(p, fix_ones)"},
        "rotation_Q_sha256": {k: hashlib.sha256(rotation(k).tobytes()).hexdigest() for k in ("R", "H")},
        "rotation_definition": {"R": "Haar on the stabiliser of 1 (Q1 = 1)", "H": "unrestricted Haar O(p)"},
        "a6": {"alpha": sup.GARCH_ALPHA, "beta": sup.GARCH_BETA,
               "omega": 1 - sup.GARCH_ALPHA - sup.GARCH_BETA, "burn_in": sup.BURN_IN,
               "horizon": sup.HORIZON, "market_proxy": "equal weights",
               "covariance": "A3 (p=49)", "control": "A6-0: alpha=beta=0 on the same z draws"},
        "p_gt_n_methods": sup.PN_METHODS,
        "frozen_reference_run": str(FROZEN.relative_to(ROOT)), "frozen_reference_sha256": sha(FROZEN),
        "started_utc": datetime.fromtimestamp(started, timezone.utc).isoformat(),
        "seconds": round(time.time() - started, 1), "workers": workers,
        "git_head_at_start": git_head, "git_dirty_at_start": dirty,
        "code_sha256": {str(p.relative_to(ROOT)): sha(p) for p in code
                        if "__pycache__" not in p.parts and p.exists()},
        "protocol_sha256": sha(ROOT / "docs/experimental_protocol.md"),
        "french_archive_sha256": sha(FRENCH), "python": platform.python_version(),
        "numpy": np.__version__, "raw_arrays": str(raw.relative_to(ROOT)),
    }
    import osqp
    import scipy
    manifest.update(scipy=scipy.__version__, osqp=osqp.__version__)
    (out / "summary.json").write_text(json.dumps({"manifest": manifest, "cells": summary}, indent=1) + "\n")
    print(json.dumps({"seconds": manifest["seconds"], "cells": len(summary)}))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--stage", choices=("smoke", "full"), required=True)
    ap.add_argument("--reps", type=int, required=True)
    ap.add_argument("--run-id", required=True)
    ap.add_argument("--workers", type=int, default=MAX_WORKERS)
    a = ap.parse_args()
    main(a.stage, a.reps, a.run_id, a.workers)
