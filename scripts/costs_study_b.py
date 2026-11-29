"""Pre-registered cost appendix for a Study B run (protocol Study B1: net of 5 bps is
secondary; 0 and 20 bps are shown in an appendix).

Usage: python scripts/costs_study_b.py reports/runs/study_b/<run-id>
Reads the run's paths.npz (hash-checked against its manifest) and writes
costs_appendix.json next to outcomes.json (refuses to overwrite). The 5 bps
values must reproduce outcomes.json exactly; the script stops otherwise.
"""

import hashlib
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from robust_portfolio.backtest.engine import StrategyPath  # noqa: E402
from robust_portfolio.backtest.outcomes import ANNUAL, max_drawdown  # noqa: E402

COSTS_BP = (0, 5, 20)


def main(run_dir):
    run_dir = Path(run_dir)
    out = run_dir / "costs_appendix.json"
    if out.exists():
        raise SystemExit(f"{out} exists; outputs are immutable")
    data = json.loads((run_dir / "outcomes.json").read_text())
    man, outcomes = data["manifest"], data["outcomes"]
    npz = ROOT / man["paths_npz"] / "paths.npz"
    if hashlib.sha256(npz.read_bytes()).hexdigest() != man["paths_npz_sha256"]:
        raise SystemExit("paths.npz differs from the run manifest")
    z = np.load(npz)
    hold_dates = z["hold_dates"].astype("datetime64[D]")
    dec_dates = z["decision_dates"].astype("datetime64[D]")
    # Positions of decision days among holding days; the engine charges decision k >= 1
    # at holding day decisions[k] (StrategyPath.net). Re-expressed on a common index.
    idx = np.arange(len(hold_dates))
    hold = idx + 1
    decisions = np.concatenate([[0], np.searchsorted(hold_dates, dec_dates[1:]) + 1])
    assert np.array_equal(hold_dates[decisions[1:] - 1], dec_dates[1:]), "decision dates must be holding days"
    res = {}
    for n, strategies in outcomes.items():
        res[n] = {}
        for name, summary in strategies.items():
            if name.startswith("EWforecast") or name == "SC-U":
                continue
            g = z[f"{n}|{name}|gross"]
            path = StrategyPath(name, g, z[f"{n}|{name}|forecast"], z[f"{n}|{name}|traded"], np.empty((0, 0)))
            ok = np.isfinite(g)
            row = {}
            for bp in COSTS_BP:
                net = path.net(bp / 1e4, hold, decisions)[ok]
                row[f"{bp}bp"] = {"net_wealth": float(np.prod(1.0 + net)), "max_drawdown": max_drawdown(net),
                                  "ann_vol_net": float(np.sqrt(ANNUAL * net.var(ddof=1)))}
            if not (np.isclose(row["5bp"]["net_wealth"], summary["net_wealth_5bp"], rtol=1e-12, atol=0)
                    and np.isclose(row["5bp"]["max_drawdown"], summary["max_drawdown_5bp"], rtol=1e-12, atol=0)):
                raise SystemExit(f"5 bps check failed for {n} {name}")
            res[n][name] = row
    payload = {"note": "pre-registered cost appendix (0, 5, 20 bps one-way on traded notional); descriptive; "
                       "5 bps reproduces outcomes.json exactly",
               "run_id": man["run_id"], "paths_npz_sha256": man["paths_npz_sha256"],
               "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(), "costs": res}
    out.write_text(json.dumps(payload, indent=1) + "\n")
    print(f"wrote {out}")


if __name__ == "__main__":
    main(sys.argv[1])
