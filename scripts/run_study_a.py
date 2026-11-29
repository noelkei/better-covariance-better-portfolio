"""Run Study A (protocol 1.0) for one stage and write an immutable run directory.

Usage: python scripts/run_study_a.py --stage pilot --reps 100 --run-id <id> [--workers 10]
Writes reports/runs/study_a/<id>/summary.json (+ raw arrays to data/runs/study_a/<id>/).
"""

import argparse
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import platform
import subprocess
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from robust_portfolio.data.french import complete_panel, parse_french_daily  # noqa: E402
from robust_portfolio.simulation.population import make_population  # noqa: E402
from robust_portfolio.simulation.study_a import (STAGE_STREAMS, make_a5_population, oracles,  # noqa: E402
                                                 run_replication, stack)
from robust_portfolio.simulation.study_a_summary import summarize_cell  # noqa: E402

P = 49
NS = (63, 126, 252, 504)
DGPS = ("A1", "A2", "A3", "A4", "A5")
FRENCH = ROOT / "data/sources/french/2026-11-13/49_Industry_Portfolios_daily_CSV.zip"


def population(dgp):
    if dgp == "A5":
        panel = complete_panel(parse_french_daily(FRENCH), "1971-03-12", "1989-12-29")
        return make_a5_population(panel.returns)
    return make_population(dgp, P)


def work(args):
    dgp, n, reps, stream, methods = args
    pop = population(dgp)
    orc = oracles(pop.covariance)
    return dgp, n, stack([run_replication(pop, n, r, stream, orc, methods) for r in reps])


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main(stage, reps, run_id, workers, with_pn):
    out = ROOT / "reports/runs/study_a" / run_id
    raw = ROOT / "data/runs/study_a" / run_id
    out.mkdir(parents=True, exist_ok=False)
    raw.mkdir(parents=True, exist_ok=False)
    stream = STAGE_STREAMS[stage]
    chunk = max(1, reps // 10)
    cells = [(d, n, ("S", "LW", "SPEC", "QIS", "ORC", "EW")) for d in DGPS for n in NS]
    if with_pn:
        cells += [(d, 40, ("LW", "SPEC", "QIS", "EW")) for d in DGPS]
    tasks = [(d, n, list(range(s, min(reps, s + chunk))), stream, m)
             for d, n, m in cells for s in range(0, reps, chunk)]
    started = time.time()
    parts = {}
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for dgp, n, arr in pool.map(work, tasks):
            parts.setdefault((dgp, n), []).append(arr)
    summary = {}
    for (dgp, n), arrs in sorted(parts.items()):
        a = {k: np.concatenate([x[k] for x in arrs]) for k in arrs[0]}
        np.savez_compressed(raw / f"{dgp}_n{n}.npz", **a)
        summary[f"{dgp}_n{n}"] = summarize_cell(a)
    git = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    dirty = bool(subprocess.run(["git", "status", "--porcelain"], cwd=ROOT, capture_output=True, text=True).stdout)
    manifest = {"run_id": run_id, "study": "A", "stage": stage, "stream": stream, "reps_per_cell": reps,
                "p": P, "n_grid": NS, "dgps": DGPS, "p_gt_n_cell": with_pn,
                "started_utc": datetime.fromtimestamp(started, timezone.utc).isoformat(),
                "seconds": round(time.time() - started, 1), "workers": workers,
                "git_head": git, "git_dirty": dirty,
                "code_sha256": {str(p.relative_to(ROOT)): sha(p) for p in sorted(
                    list((ROOT / "src/robust_portfolio").rglob("*.py")) + [Path(__file__)])
                    if "__pycache__" not in p.parts},
                "protocol_sha256": sha(ROOT / "docs/experimental_protocol.md"),
                "french_archive_sha256": sha(FRENCH), "python": platform.python_version(),
                "numpy": np.__version__, "raw_arrays": str(raw.relative_to(ROOT))}
    (out / "summary.json").write_text(json.dumps({"manifest": manifest, "cells": summary}, indent=1) + "\n")
    print(json.dumps({"seconds": manifest["seconds"], "cells": len(summary)}))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--stage", choices=tuple(STAGE_STREAMS), required=True)
    ap.add_argument("--reps", type=int, required=True)
    ap.add_argument("--run-id", required=True)
    ap.add_argument("--workers", type=int, default=10)
    ap.add_argument("--p-gt-n", action="store_true")
    a = ap.parse_args()
    main(a.stage, a.reps, a.run_id, a.workers, a.p_gt_n)
