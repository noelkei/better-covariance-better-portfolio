"""Study B2 universe screens (protocol section Study B2, rules b2-universe-rules-v1).

stage1: coverage and warm-up liquidity from raw bars; priority order.
stage2: warm-up total returns (raw closes + actions), near-duplicate pass.
stage3: validation against adjusted closes in priority order, final size.
Only warm-up returns are computed before EF; no portfolio outcome.
"""

import argparse
from datetime import date
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from robust_portfolio.data.b2_actions import load_actions  # noqa: E402
from robust_portfolio.data.b2_panel import (align, coverage_failures, greedy_deduplicate,  # noqa: E402
                                            load_bars, median_dollar_volume, total_returns,
                                            validate_against_adjusted)
from robust_portfolio.data.calendar import sessions  # noqa: E402
from robust_portfolio.data.catalogue import parse_directory  # noqa: E402
from robust_portfolio.data.universe import (classify, final_size, load_rules, priority_order,  # noqa: E402
                                            size_bands)

RULES_PATH = ROOT / "references/b2_universe_rules_v1.json"
WORK = ROOT / "data/work/b2"
SRC = ROOT / "data/sources"
RECORD = ROOT / "reports/provenance/data"


def sha_file(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def context():
    rules = load_rules(RULES_PATH)
    days = sessions(rules["data_start"], rules["data_end"])
    d = SRC / "catalogue/2026-11-13-nasdaqtrader"
    listings = {x.symbol: x for x in parse_directory((d / "nasdaqlisted.txt").read_text(),
                                                     (d / "otherlisted.txt").read_text())}
    return rules, days, listings


def crypto_prices():
    data = np.load(WORK / "crypto_close_prices.npz")
    return {"BTC": data["BTC"], "ETH": data["ETH"]}, [str(x) for x in data["dates"]]


def stage1():
    rules, days, listings = context()
    bars = load_bars(SRC / "alpaca/2026-11-13-raw-full")
    if bars["SPY"].dates != days:
        raise SystemExit("calendar disagrees with SPY sessions")
    eligible = (WORK / "eligible_metadata.txt").read_text().split()
    gaps = coverage_failures({s: bars[s] for s in eligible if s in bars}, days)
    excluded = {s: "coverage: no bars returned" for s in eligible if s not in bars}
    excluded.update({s: f"coverage: {g['n_missing']} missing, {g['n_extra']} extra sessions" for s, g in gaps.items()})
    warm = days[:rules["warmup_sessions"]]
    liquidity, families = {}, {}
    for s in eligible:
        if s in excluded:
            continue
        liquidity[s] = median_dollar_volume(bars[s], warm)
        if liquidity[s] < rules["min_median_dollar_volume_usd"]:
            excluded[s] = f"liquidity: median dollar volume {liquidity[s]:.0f}"
        else:
            families[s] = classify(listings[s], rules)
    prices, cdays = crypto_prices()
    assert cdays == [str(d) for d in days]
    crypto = np.load(WORK / "crypto_close_prices.npz")
    for asset in ("BTC", "ETH"):
        liquidity[asset] = float(np.median(crypto[asset + "_warmup_dollar_volume"]))
        if liquidity[asset] < rules["min_median_dollar_volume_usd"]:
            excluded[asset] = f"liquidity: median dollar volume {liquidity[asset]:.0f}"
        else:
            families[asset] = "crypto"
    ranks = {s: -liquidity[s] for s in families}
    order = priority_order(families, ranks, rules["family_order"], set(rules["verified_first"]))
    missing_verified = [s for s in rules["verified_first"] if s not in families]
    out = {"rules_sha256": sha_file(RULES_PATH), "sessions": len(days), "warmup_end": str(warm[-1]),
           "eligible": len(eligible), "excluded": excluded, "passed": len(families),
           "families": families, "liquidity": liquidity, "priority": order,
           "verified_missing": missing_verified}
    (WORK / "stage1.json").write_text(json.dumps(out, indent=1))
    (WORK / "stage1_etps.txt").write_text("\n".join(s for s in order if s not in ("BTC", "ETH")) + "\n")
    counts = {}
    for f in families.values():
        counts[f] = counts.get(f, 0) + 1
    print(json.dumps({"eligible": len(eligible), "passed": len(families), "verified_missing": missing_verified,
                      "excluded_coverage": sum(v.startswith("coverage") for v in excluded.values()),
                      "excluded_liquidity": sum(v.startswith("liquidity") for v in excluded.values()),
                      "families": counts, "warmup_end": str(warm[-1])}, indent=1))


def warmup_returns(order, bars, actions, days, warm_n):
    prices, _ = crypto_prices()
    warm = days[:warm_n]
    out = {}
    for s in order:
        if s in prices:
            p = prices[s][:warm_n]
            out[s] = p[1:] / p[:-1] - 1
        else:
            close, _ = align(bars[s], warm)
            out[s] = total_returns(close, warm, actions[s])
    return out


def stage2():
    rules, days, _ = context()
    s1 = json.loads((WORK / "stage1.json").read_text())
    bars = load_bars(SRC / "alpaca/2026-11-13-raw-full")
    actions = load_actions(SRC / "alpaca/2026-11-13-actions")
    unsupported = {s: a.other for s, a in actions.items() if a.other}
    order = s1["priority"]
    returns = warmup_returns(order, bars, actions, days, rules["warmup_sessions"])
    kept, dropped = greedy_deduplicate(order, returns, rules["duplicate_abs_correlation"])
    out = {"kept": kept, "dropped": dropped, "unsupported_actions": unsupported}
    (WORK / "stage2.json").write_text(json.dumps(out, indent=1, default=str))
    head = [s for s in kept if s not in ("BTC", "ETH")][: rules["cap"] + 80]
    (WORK / "stage2_validate.txt").write_text("\n".join(head) + "\n")
    print(json.dumps({"kept_after_dedup": len(kept), "dropped": len(dropped),
                      "unsupported_action_symbols": len(unsupported),
                      "to_validate": len(head)}, indent=1))


def stage3():
    rules, days, _ = context()
    s1 = json.loads((WORK / "stage1.json").read_text())
    bars = load_bars(SRC / "alpaca/2026-11-13-raw-full")
    adjusted = {}
    for directory in sorted(SRC.glob("alpaca/2026-11-13-adjusted*")):
        adjusted.update(load_bars(directory))
    actions = load_actions(SRC / "alpaca/2026-11-13-actions")
    order = list(s1["priority"])
    banned = size_bands(rules["windows"], rules["band_tolerance"])
    returns = warmup_returns(order, bars, actions, days, rules["warmup_sessions"])
    validation, failed = {}, {}
    resolutions = json.loads((ROOT / "references/b2_validation_resolutions.json").read_text())

    def check(s):
        if s in ("BTC", "ETH"):
            return []
        if s not in adjusted:
            return None  # not yet downloaded: fetch, do not fail
        if adjusted[s].dates != days:
            return ["adjusted series incomplete"]
        problems = []
        if actions[s].other:
            problems.append(f"unsupported actions: {[o['kind'] for o in actions[s].other]}")
        raw_close, _ = align(bars[s], days)
        adj_close, _ = align(adjusted[s], days)
        flags = validate_against_adjusted(raw_close, adj_close, days, actions[s])
        res = resolutions.get(s)
        if res:
            issuer = {k: v for k, v in res["issuer_ex_date_amounts_usd"].items()}
            ok = all(abs(actions[s].cash.get(date.fromisoformat(k), -1) - v) < 1e-6
                     for k, v in issuer.items())
            if ok:
                flags = [f for f in flags if str(f[0]) not in set(res["resolved_dates"])]
        validation[s] = {"flagged_days": len(flags),
                         "flags": [(str(d), round(x * 1e4, 3), round(b * 1e4, 3), ev) for d, x, b, ev in flags[:10]],
                         "max_abs_flag_bp": max((abs(x) * 1e4 for _, x, _, _ in flags), default=0.0)}
        if flags:
            problems.append(f"{len(flags)} flagged days")
        return problems

    while True:
        kept, dropped = greedy_deduplicate([s for s in order if s not in failed], returns,
                                           rules["duplicate_abs_correlation"])
        target = final_size(len(kept), rules["cap"], banned)
        head = kept[:target]
        newly, pending = {}, []
        for s in head:
            if s in validation or s in failed:
                continue
            problems = check(s)
            if problems is None:
                pending.append(s)
            elif problems:
                newly[s] = problems
        if pending:
            (WORK / "stage3_need_adjusted.txt").write_text("\n".join(pending) + "\n")
            raise SystemExit(f"{len(pending)} candidates need adjusted bars: stage3_need_adjusted.txt")
        if not newly:
            break
        failed.update(newly)
    universe = head
    digest = hashlib.sha256("\n".join(universe).encode()).hexdigest()
    (WORK / "b2_universe.txt").write_text("\n".join(universe) + "\n")
    fam = {}
    for s in universe:
        f = s1["families"][s]
        fam[f] = fam.get(f, 0) + 1
    record = {"rules_sha256": sha_file(RULES_PATH), "p": len(universe), "universe": universe,
              "universe_sha256": digest, "families": fam, "validation_failed": failed,
              "dropped_as_duplicates": {s: v for s, v in dropped.items()},
              "stage1_excluded_counts": {"coverage": sum(v.startswith("coverage") for v in s1["excluded"].values()),
                                         "liquidity": sum(v.startswith("liquidity") for v in s1["excluded"].values())},
              "stage1_excluded": s1["excluded"], "validation": {s: validation[s] for s in universe if s in validation},
              "warmup_end": s1["warmup_end"], "outcomes_computed": False,
              "resolutions_sha256": sha_file(ROOT / "references/b2_validation_resolutions.json"),
              "script_sha256": sha_file(Path(__file__))}
    RECORD.mkdir(parents=True, exist_ok=True)
    (RECORD / "b2_universe_2026-11-13.json").write_text(json.dumps(record, indent=1, default=str) + "\n")
    print(json.dumps({"p": len(universe), "families": fam, "validation_failed": len(failed),
                      "universe_sha256": digest}, indent=1))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("stage1", "stage2", "stage3"))
    {"stage1": stage1, "stage2": stage2, "stage3": stage3}[parser.parse_args().stage]()
