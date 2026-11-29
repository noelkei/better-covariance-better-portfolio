"""Build the Study B2 panel v3 (amendments A4 and A6): v3 universe, regular-session closes.

ETP returns: total returns from regular-session minute closes (isolated
no-trade sessions carry the previous close) and dated actions; BTC/ETH from
Kraken prices at the session close. Writes data/work/b2/v3/b2_panel_returns.npz
and reports/provenance/data/b2_panel_2026-11-14_v3.json (data-quality counts
only; no performance statistic). New in v3: a session
without a regular-session trade that is also an action ex-date is listed, and
the build stops if it is a split date (the carried close would create a
spurious split-sized jump).
"""

import hashlib
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "src"))
import data_b2_screens as v1  # noqa: E402
import data_b2_screens_v2 as v2  # noqa: E402
from robust_portfolio.data.b2_actions import load_actions  # noqa: E402
from robust_portfolio.data.b2_closes import minute_closes  # noqa: E402
from robust_portfolio.data.b2_returns import build_b2_returns, load_b2_panel, save_b2_panel  # noqa: E402

OUT = ROOT / "data/work/b2/v3/b2_panel_returns.npz"
RECORD = ROOT / "reports/provenance/data/b2_panel_2026-11-14_v3.json"
UNIVERSE = ROOT / "reports/provenance/data/b2_universe_2026-11-14_v3.json"


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def main():
    rules, days, _ = v1.context()
    uni = json.loads(UNIVERSE.read_text())
    universe = uni["universe"]
    etps = [s for s in universe if s not in ("BTC", "ETH")]
    closes, info = v2.regular_closes(etps, days)
    actions = load_actions(ROOT / "data/sources/alpaca/2026-11-13-actions")
    prices, _ = v1.crypto_prices()
    raw_minutes, _, _ = minute_closes(v2.CLOSES, days, etps)
    carried_actions = []
    for s in etps:
        for i in np.nonzero(np.isnan(raw_minutes[s].close))[0]:
            t = days[i]
            kind = "split" if t in actions[s].split else "cash" if t in actions[s].cash else None
            if kind:
                carried_actions.append({"symbol": s, "date": str(t), "action": kind})
    if any(c["action"] == "split" for c in carried_actions):
        raise SystemExit(f"carried close on a split date: {carried_actions}")
    dates, symbols, R = build_b2_returns(universe, days, closes, actions, prices,
                                         expected_universe_sha256=uni["universe_sha256"])
    save_b2_panel(OUT, dates, symbols, R)
    load_b2_panel(OUT, uni["universe_sha256"])
    extreme = []
    for j, s in enumerate(symbols):
        for i in np.nonzero(np.abs(R[:, j]) > 0.25)[0]:
            t = days[i + 1]
            a = actions.get(s)
            extreme.append({"symbol": s, "date": str(t), "return": round(float(R[i, j]), 4),
                            "action_on_date": bool(a and (t in a.cash or t in a.split))})
    me = np.asarray([d.isoformat() for d in days], "datetime64[M]")
    month_end = [i for i in range(len(days) - 1) if me[i + 1] != me[i]]
    first_decision = next(days[i] for i in month_end if i >= rules["warmup_sessions"])
    record = {"version": "v3 (amendments A4 and A6)", "universe_sha256": uni["universe_sha256"], "p": len(symbols),
              "T": int(R.shape[0]), "first_return": str(dates[0]), "last_return": str(dates[-1]),
              "first_decision_with_full_504_warmup": str(first_decision),
              "panel_sha256": sha(OUT), "panel_path": str(OUT.relative_to(ROOT)),
              "carried_sessions_per_product": {s: info[s]["missing_sessions"] for s in etps},
              "extreme_returns_abs_gt_0.25": extreme,
              "carried_sessions_on_action_dates": carried_actions,
              "close_rule": "last regular-session 1-minute bar within 60 minutes of the official close",
              "inputs_sha256": {"universe_record": sha(UNIVERSE),
                                "closes_manifest": sha(ROOT / "data/sources/alpaca/2026-11-14-close-minutes/manifest.json"),
                                "actions_manifest": sha(ROOT / "data/sources/alpaca/2026-11-13-actions/manifest.json"),
                                "crypto": sha(ROOT / "data/work/b2/crypto_close_prices.npz")},
              "script_sha256": sha(Path(__file__)), "outcomes_computed": False}
    RECORD.write_text(json.dumps(record, indent=1) + "\n")
    print(json.dumps({k: record[k] for k in ("p", "T", "first_return", "first_decision_with_full_504_warmup",
                                             "panel_sha256")}), len(extreme), "extreme days")
    for e in extreme:
        print(e)


if __name__ == "__main__":
    main()
