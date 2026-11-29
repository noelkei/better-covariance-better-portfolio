"""B2 bond-block diagnostic on the warm-up only (A6 items 8 and 11).

GMV weights at the window ending 2018-05-31 (n = 252 and 504 where defined)
for S, LW, LWZ, SPEC and QIS, U and C1, and their net and gross weight in the
products whose warm-up volatility is below 2% a year. No return after
2018-05-31 is read. Writes reports/provenance/data/b2_bond_block_warmup_2026-11-14.json.
"""

import hashlib
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
from robust_portfolio.backtest.engine import ESTIMATORS, solve  # noqa: E402
import run_study_b  # noqa: E402

OUT = ROOT / "reports/provenance/data/b2_bond_block_warmup_2026-11-14.json"


def main():
    R, dates, names, data_sha = run_study_b.load("B2")
    warm = R[dates <= np.datetime64("2018-05-31")]
    vol = warm.std(axis=0) * np.sqrt(252)
    low = vol < 0.02
    rows = {}
    for n in (252, 503):            # the warm-up has 503 returns; 504 needs a session past it
        x = warm[-n:]
        for est in ("S", "LW", "LWZ", "SPEC", "QIS"):
            if est == "S" and n - 1 < len(names):
                continue
            h = ESTIMATORS[est](x)
            for c in ("U", "C1"):
                w = solve(h, c, len(names))
                rows[f"n{n} {est}-{c}"] = {"net_low_vol": float(w[low].sum()), "gross_low_vol": float(np.abs(w[low]).sum()),
                                           "gross": float(np.abs(w).sum())}
    out = {"panel_sha256": data_sha, "window_end": "2018-05-31", "low_vol_threshold": 0.02,
           "low_vol_products": [names[i] for i in np.nonzero(low)[0]], "strategies": rows,
           "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(), "outcomes_computed": False}
    OUT.write_text(json.dumps(out, indent=1) + "\n")
    for k, v in rows.items():
        print(k, round(v["net_low_vol"], 3))


if __name__ == "__main__":
    main()
