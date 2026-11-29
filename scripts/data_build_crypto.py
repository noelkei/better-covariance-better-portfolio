"""Build BTC and ETH prices at NYSE session closes from local Kraken files (Study B2).

Archive 60-minute candles up to 2026-09-30 23:59 UTC, then REST 240-minute
candles (October 2026). Cross-checks the REST candles against the archive's
240-minute file on their overlap. Writes local prices and a committed summary.
"""

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from robust_portfolio.data.calendar import close_time, sessions  # noqa: E402
from robust_portfolio.data.crypto import merge_sources, read_ohlcvt_csv, sample_at_closes  # noqa: E402

KRAKEN = ROOT / "data/sources/kraken"
SWITCH = int(datetime(2026, 10, 1, tzinfo=timezone.utc).timestamp())
PAIRS = {"BTC": ("XBTUSD", "XXBTZUSD"), "ETH": ("ETHUSD", "XETHZUSD")}


def rest(pair, key):
    payload = json.loads((KRAKEN / f"2026-11-13-rest-240-{pair}/OHLC").read_text())
    rows = payload["result"][key]
    start = np.array([int(r[0]) for r in rows], dtype=np.int64)
    close = np.array([float(r[4]) for r in rows])
    volume = np.array([float(r[6]) for r in rows])
    return start, close, volume


def main():
    days = sessions("2016-06-01", "2026-10-30")
    out, summary = {}, {"sessions": len(days), "first": str(days[0]), "last": str(days[-1]), "assets": {}}
    for asset, (pair, key) in PAIRS.items():
        base = KRAKEN / "2026-11-13-ohlcvt/extract"
        s60, c60, v60 = read_ohlcvt_csv((base / f"full/{pair}_60.csv").read_text())
        s240, c240, _ = read_ohlcvt_csv((base / f"full/{pair}_240.csv").read_text())
        q3s, q3c, _ = read_ohlcvt_csv((base / f"2026Q3/{pair}_60.csv").read_text())
        rs, rc, rv = rest(pair, key)
        # Cross-checks on overlaps.
        common = np.intersect1d(q3s, s60)
        q3_match = bool(np.array_equal(q3c[np.isin(q3s, common)], c60[np.isin(s60, common)]))
        lap = np.intersect1d(rs[rs < SWITCH], s240)
        rest_diff = np.abs(rc[np.isin(rs, lap)] / c240[np.isin(s240, lap)] - 1)
        merged = merge_sources((s60, c60, v60, 3600), (rs, rc, rv, 14400), SWITCH)
        start, close, _, width = merged
        ends = start + width
        price, stale = sample_at_closes(ends - 3600, close, 3600, days)  # start shifted so end = true end
        out[asset] = price
        # Dollar volume traded between consecutive session closes, over the warm-up.
        close_ts = np.array([int(close_time(d).timestamp()) for d in days[:504]])
        cum = np.concatenate([[0.0], np.cumsum(merged[2] * close)])
        pos = np.searchsorted(ends, close_ts, side="right")
        dollar = np.diff(cum[pos])
        out[asset + "_warmup_dollar_volume"] = dollar
        summary["assets"][asset] = {
            "pair": pair, "archive_first_candle_utc": datetime.fromtimestamp(int(s60[0]), timezone.utc).isoformat(),
            "q3_file_matches_full_archive": q3_match, "rest_vs_archive_240_overlap_candles": int(lap.size),
            "rest_vs_archive_240_max_rel_diff": float(rest_diff.max()) if lap.size else None,
            "stale_over_1h": int((stale > 3600).sum()), "stale_over_4h": int((stale > 4 * 3600).sum()),
            "stale_over_4h_share": float((stale > 4 * 3600).mean()), "max_staleness_hours": float(stale.max() / 3600),
            "passes_staleness_rule": bool((stale > 4 * 3600).mean() <= 0.01),
            "warmup_median_dollar_volume_usd": float(np.median(out[asset + "_warmup_dollar_volume"])),
        }
    target = ROOT / "data/work/b2/crypto_close_prices.npz"
    np.savez(target, dates=np.array([str(d) for d in days]), **out)
    summary["local_file_sha256"] = hashlib.sha256(target.read_bytes()).hexdigest()
    summary["script_sha256"] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    summary["inputs_sha256"] = (KRAKEN / "2026-11-13-ohlcvt/extract_sha256.txt").read_text().splitlines()
    record = ROOT / "reports/provenance/data/b2_crypto_2026-11-13.json"
    record.write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary["assets"], indent=1))


if __name__ == "__main__":
    main()
