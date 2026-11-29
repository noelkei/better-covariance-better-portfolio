"""Decomposition of the Study A selection regret (exploratory).

Same definition as scripts/selection_regret_study_a.py (choose the estimator with the
smallest Frobenius loss per replication; regret = its decision loss minus the smallest
decision loss among the candidates), split into (i) the share of replications in which
S is chosen and their contribution to the mean regret, and (ii) the regret when only
LW, SPEC and QIS are candidates. Summary of the frozen scientific run's stored arrays;
no new simulation. Writes
reports/runs/study_a_supplement/2026-11-14-selection-regret-decomp/summary.json.
"""

import hashlib
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data/runs/study_a/2026-11-14-scientific"
OUT = ROOT / "reports/runs/study_a_supplement/2026-11-14-selection-regret-decomp"
METHODS = ("S", "LW", "SPEC", "QIS", "ORC", "EW")
CONSTRAINTS = ("U", "C1", "C2")


def pick(z, cand, c):
    idx = [METHODS.index(m) for m in cand]
    dl = z["dl"][:, idx, CONSTRAINTS.index(c)]
    fl = z["frob"][:, idx]
    reg, chosen = [], []
    for i in range(dl.shape[0]):
        k = np.nonzero(np.isfinite(dl[i]) & np.isfinite(fl[i]))[0]
        if k.size < 2:
            continue
        j = k[np.argmin(fl[i, k])]
        reg.append(dl[i, j] - dl[i, k].min())
        chosen.append(cand[j])
    return np.array(reg), np.array(chosen)


def main():
    if OUT.exists():
        raise SystemExit(f"{OUT} exists")
    cells = {}
    for f in sorted(RAW.glob("A*_n*.npz")):
        z = np.load(f)
        cells[f.stem] = {}
        for c in ("U", "C1"):
            r4, ch = pick(z, ("S", "LW", "SPEC", "QIS"), c)
            r3, _ = pick(z, ("LW", "SPEC", "QIS"), c)
            s = ch == "S"
            cells[f.stem][c] = {
                "regret_4": float(r4.mean()), "regret_4_mcse": float(r4.std(ddof=1) / np.sqrt(r4.size)),
                "share_S_chosen": float(s.mean()), "contribution_S_chosen": float(r4[s].sum() / r4.size) if r4.size else float("nan"),
                "regret_without_S": float(r3.mean()), "regret_without_S_mcse": float(r3.std(ddof=1) / np.sqrt(r3.size)),
                "reps": int(r4.size)}
    OUT.mkdir(parents=True)
    man = {"label": "exploratory decomposition after the final review; descriptive",
           "source": str(RAW.relative_to(ROOT)), "loss": "Frobenius",
           "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
           "inputs_sha256": {f.name: hashlib.sha256(f.read_bytes()).hexdigest() for f in sorted(RAW.glob("A*_n*.npz"))}}
    (OUT / "summary.json").write_text(json.dumps({"manifest": man, "cells": cells}, indent=1) + "\n")
    for k, v in cells.items():
        u = v["U"]
        print(k, round(u["regret_4"], 3), round(u["share_S_chosen"], 2), round(u["contribution_S_chosen"], 3), round(u["regret_without_S"], 3))


if __name__ == "__main__":
    main()
