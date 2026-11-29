"""Study B2 universe screens, version 3 (amendment A6): v2 plus weekly de-duplication.

Identical to version 2 (scripts/data_b2_screens_v2.py, amendment A4) except:
  1. De-duplication also uses weekly warm-up returns (calendar-week sums of
     log returns): a product is dropped when its absolute correlation with an
     already kept product exceeds 0.95 at the daily OR the weekly horizon.
     Asynchronous closes and tick-size noise hold the daily correlation of
     near-identical bond funds down (SHY and SCHO: 0.89 daily, 0.97 weekly).
  2. The record adds, without changing any rule, the exclusions the
     no-trade and staleness rules would make on warm-up sessions only
     (trading activity, never returns).
No evaluation-period return statistic is computed beyond the validation comparison.
"""

import hashlib
import json
import re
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
from robust_portfolio.data.b2_panel import (align, greedy_deduplicate, load_bars,  # noqa: E402
                                            total_returns, validate_against_adjusted, weekly_log_returns)
from robust_portfolio.data.universe import final_size, size_bands  # noqa: E402

WORK = ROOT / "data/work/b2"
OUT = WORK / "v3"
SRC = ROOT / "data/sources"
CLOSES = SRC / "alpaca/2026-11-14-close-minutes"
MAX_RUN = 5
CASH_LIKE = re.compile(r"(?i)T-Bill|0-1 Year|1-3 Month|Ultra[- ]Short|Short Maturity|Floating|"
                       r"Short Duration Bond Active|Treasury Floating")
RECORD = ROOT / "reports/provenance/data/b2_universe_2026-11-14_v3.json"
V2_RECORD = ROOT / "reports/provenance/data/b2_universe_2026-11-14_v2.json"


regular_closes = v2.regular_closes


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    rules, days, listings = v1.context()
    s1 = json.loads((WORK / "stage1.json").read_text())
    etps = [s for s in s1["priority"] if s not in ("BTC", "ETH")]
    closes, info = regular_closes(etps, days)
    excluded = {s: f"no regular-session trade on {i['longest_missing_run']} consecutive sessions"
                for s, i in info.items() if i["longest_missing_run"] >= MAX_RUN}
    excluded.update({s: "no regular-session trade on the first session" for s in etps
                     if s not in excluded and not np.isfinite(closes[s].close[0])})
    # Stale-price rule, the same 1% threshold as for crypto (protocol B2): a product without a
    # regular-session trade in the last 60 minutes on more than 1% of sessions is excluded.
    limit = 0.01 * len(days)
    excluded.update({s: f"stale: no trade in the last 60 minutes on {info[s]['missing_sessions']} sessions (> 1%)"
                     for s in etps if s not in excluded and info[s]["missing_sessions"] > limit})
    cash_like = {s: f"cash-like (amendment A4): {listings[s].name}" for s in etps
                 if s not in excluded and CASH_LIKE.search(listings[s].name)}
    excluded.update(cash_like)
    order = [s for s in s1["priority"] if s not in excluded]
    # Stage 2 on regular-session warm-up returns.
    actions = load_actions(SRC / "alpaca/2026-11-13-actions")
    prices, _ = v1.crypto_prices()
    warm_n = rules["warmup_sessions"]
    warm = days[:warm_n]

    def warm_returns(syms):
        out = {}
        for s in syms:
            if s in prices:
                p = prices[s][:warm_n]
                out[s] = p[1:] / p[:-1] - 1
            else:
                out[s] = total_returns(align(closes[s], warm)[0], warm, actions[s])
        return out

    returns = warm_returns(order)
    weekly = {sym: weekly_log_returns(x, warm[1:]) for sym, x in returns.items()}
    raw = load_bars(SRC / "alpaca/2026-11-13-raw-full")
    adjusted = {}
    for directory in sorted(SRC.glob("alpaca/2026-11-1*-adjusted*")):
        adjusted.update(load_bars(directory))
    resolutions = json.loads((ROOT / "references/b2_validation_resolutions.json").read_text())
    banned = size_bands(rules["windows"], rules["band_tolerance"])
    validation, failed = {}, {}

    def check(s):
        if s in ("BTC", "ETH"):
            return []
        if s not in adjusted:
            return None
        if adjusted[s].dates != days:
            return ["adjusted series incomplete"]
        problems = [f"unsupported actions: {[o['kind'] for o in actions[s].other]}"] if actions[s].other else []
        flags = validate_against_adjusted(align(raw[s], days)[0], align(adjusted[s], days)[0], days, actions[s])
        res = resolutions.get(s)
        if res and all(abs(actions[s].cash.get(__import__("datetime").date.fromisoformat(k), -1) - v) < 1e-6
                       for k, v in res["issuer_ex_date_amounts_usd"].items()):
            flags = [f for f in flags if str(f[0]) not in set(res["resolved_dates"])]
        validation[s] = {"flagged_days": len(flags)}
        if flags:
            problems.append(f"{len(flags)} flagged days")
        return problems

    while True:
        kept, dropped = greedy_deduplicate([s for s in order if s not in failed], returns,
                                           rules["duplicate_abs_correlation"], also=[weekly])
        target = final_size(len(kept), rules["cap"], banned)
        head = kept[:target]
        pending, newly = [], {}
        for s in head:
            if s in validation or s in failed:
                continue
            problems = check(s)
            if problems is None:
                pending.append(s)
            elif problems:
                newly[s] = problems
        if pending:
            (OUT / "need_adjusted.txt").write_text("\n".join(pending) + "\n")
            raise SystemExit(f"{len(pending)} candidates need adjusted bars: data/work/b2/v3/need_adjusted.txt")
        if not newly:
            break
        failed.update(newly)
    universe = head
    digest = hashlib.sha256("\n".join(universe).encode()).hexdigest()
    (OUT / "b2_universe.txt").write_text("\n".join(universe) + "\n")
    v1rec = json.loads(V2_RECORD.read_text())
    # Counterfactual: the no-trade and staleness rules on warm-up sessions only.
    warm_closes, warm_info = regular_closes(etps, warm)
    warm_limit = 0.01 * len(warm)
    warm_excluded = {s for s, i in warm_info.items()
                     if i["longest_missing_run"] >= MAX_RUN or not np.isfinite(warm_closes[s].close[0])
                     or i["missing_sessions"] > warm_limit}
    activity_rules = {s for s, why in excluded.items() if not why.startswith("cash-like")}
    counterfactual = {"sessions": len(warm), "excluded_full_period": len(activity_rules),
                      "excluded_warmup_only": len(warm_excluded),
                      "excluded_only_with_full_period": sorted(activity_rules - warm_excluded),
                      "excluded_only_with_warmup": sorted(warm_excluded - activity_rules)}
    fam = {}
    for s in universe:
        fam[s1["families"][s]] = fam.get(s1["families"][s], 0) + 1
    record = {"version": "v3 (amendments A4 and A6)", "rules_sha256": v1.sha_file(v1.RULES_PATH), "p": len(universe),
              "universe": universe, "universe_sha256": digest, "families": fam,
              "excluded": excluded, "validation_failed": failed,
              "dropped_as_duplicates": dropped,
              "dropped_horizon": {s: ("daily", "weekly")[d[2]] for s, d in dropped.items()},
              "entered_vs_v2": sorted(set(universe) - set(v1rec["universe"])),
              "left_vs_v2": sorted(set(v1rec["universe"]) - set(universe)),
              "activity_rules_on_warmup_only": counterfactual,
              "close_quality": {s: info[s] for s in universe if s in info},
              "closes_manifest_sha256": v1.sha_file(CLOSES / "manifest.json"),
              "outcomes_computed": False, "script_sha256": v1.sha_file(Path(__file__))}
    RECORD.write_text(json.dumps(record, indent=1, default=str) + "\n")
    print(json.dumps({"p": len(universe), "excluded_no_regular_trade": excluded,
                      "validation_failed": len(failed), "entered": record["entered_vs_v2"],
                      "left": record["left_vs_v2"], "counterfactual": counterfactual, "sha": digest}, indent=1))


if __name__ == "__main__":
    main()
