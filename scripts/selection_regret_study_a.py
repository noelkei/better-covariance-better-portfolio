"""Selection regret in Study A: what it costs to choose an estimator by a matrix loss.

Per replication, among S, LW, SPEC and QIS (where defined), pick the estimator
with the smallest Frobenius loss, or the smallest MV loss, and record its
decision loss minus the smallest decision loss among the four (the regret of
choosing by that loss). Mean regret with MCSE per cell, constraints U and C1.
Summary of the frozen scientific run's stored arrays; no new simulation.
Writes reports/runs/study_a_supplement/2026-11-14-selection-regret/summary.json.
"""

import hashlib
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data/runs/study_a/2026-11-14-scientific"
OUT = ROOT / "reports/runs/study_a_supplement/2026-11-14-selection-regret"
METHODS = ("S", "LW", "SPEC", "QIS", "ORC", "EW")      # array order of the run (study_a.METHODS)
CAND = [METHODS.index(m) for m in ("S", "LW", "SPEC", "QIS")]
CONSTRAINTS = ("U", "C1", "C2")


def regret(z, loss, c):
    dl = z["dl"][:, CAND, CONSTRAINTS.index(c)]
    ml = z[loss][:, CAND]
    ok = np.isfinite(dl) & np.isfinite(ml)
    out = []
    for i in range(dl.shape[0]):
        k = np.nonzero(ok[i])[0]
        if k.size < 2:
            continue
        chosen = k[np.argmin(ml[i, k])]
        out.append(dl[i, chosen] - dl[i, k].min())
    r = np.array(out)
    return {"mean": float(r.mean()), "mcse": float(r.std(ddof=1) / np.sqrt(r.size)),
            "share_zero": float(np.mean(r == 0)), "reps": int(r.size)}


def main():
    if OUT.exists():
        raise SystemExit(f"{OUT} exists")
    cells = {}
    for f in sorted(RAW.glob("A*_n*.npz")):
        z = np.load(f)
        cells[f.stem] = {c: {loss: regret(z, loss, c) for loss in ("frob", "mvl")} for c in ("U", "C1")}
    OUT.mkdir(parents=True)
    man = {"source": str(RAW.relative_to(ROOT)), "candidates": ["S", "LW", "SPEC", "QIS"],
           "definition": "DL(estimator with the smallest matrix loss) - min DL among candidates, per replication",
           "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
           "inputs_sha256": {f.name: hashlib.sha256(f.read_bytes()).hexdigest() for f in sorted(RAW.glob("A*_n*.npz"))}}
    (OUT / "summary.json").write_text(json.dumps({"manifest": man, "cells": cells}, indent=1) + "\n")
    for k, v in cells.items():
        print(k, {c: (round(x["frob"]["mean"], 4), round(x["mvl"]["mean"], 4)) for c, x in v.items()})


if __name__ == "__main__":
    main()
