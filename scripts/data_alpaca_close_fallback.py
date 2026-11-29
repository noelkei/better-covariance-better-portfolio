"""Fallback pass for B2 regular-session closes (amendment A4): for (session, symbol) pairs
without a bar in the last 10 minutes, request 1-minute bars over the whole
regular session (09:30 to close - 1 s) and save them under fallback/."""

import argparse
from collections import defaultdict
from datetime import datetime, time as dtime, timedelta
import json
from pathlib import Path
import sys
import time
from urllib.parse import urlencode

from alpaca_credentials import DEFAULT_PATH, load_credentials
from alpaca_source_probe import HOST, ROOT, acquire_one, sha

sys.path.insert(0, str(ROOT / "src"))
from robust_portfolio.data.b2_closes import minute_closes  # noqa: E402
from robust_portfolio.data.calendar import NEW_YORK, close_time, sessions  # noqa: E402


def main(directory, symbols_file, start, end, minutes):
    cred = load_credentials(DEFAULT_PATH)
    symbols = symbols_file.read_text().split()
    days = sessions(start, end)
    _, _, missing = minute_closes(directory, days, symbols)
    by_day = defaultdict(list)
    for d, s in missing:
        by_day[d].append(s)
    fb = directory / "fallback"
    fb.mkdir(exist_ok=True, mode=0o700)
    print(f"{len(missing)} missing pairs on {len(by_day)} sessions", flush=True)
    for d, syms in sorted(by_day.items()):
        target = fb / f"{d.isoformat()}.json"
        if target.exists():
            continue
        open_ = (datetime.combine(d, dtime(9, 30), NEW_YORK) if minutes is None
                 else close_time(d) - timedelta(minutes=minutes))
        q = dict(symbols=",".join(syms), timeframe="1Min", feed="sip", adjustment="raw",
                 start=open_.isoformat(), end=(close_time(d) - timedelta(seconds=1)).isoformat(),
                 limit=10000, sort="asc")
        bars, token, page = {}, None, 0
        while True:
            if token:
                q["page_token"] = token
            tmp = fb / f"{d.isoformat()}.p{page}.json"
            rec = acquire_one(f"{HOST}/v2/stocks/bars?{urlencode(q)}", tmp, cred, max_time=300)
            if rec["returncode"] or rec["http_code"] != 200:
                raise SystemExit(f"{d}: HTTP {rec['http_code']}")
            payload = json.loads(tmp.read_bytes())
            for s, b in (payload.get("bars") or {}).items():
                bars.setdefault(s, []).extend(b)
            token = payload.get("next_page_token")
            page += 1
            time.sleep(0.31)
            if not token:
                break
        target.write_text(json.dumps({"bars": bars, "pages": page}))
    manifest = {"missing_pairs_before": len(missing), "sessions": len(by_day), "window_minutes": minutes,
                "files_sha256": {p.name: sha(p.read_bytes()) for p in sorted(fb.glob("*.json"))
                                 if not p.name.endswith("request.json")},
                "script_sha256": sha(Path(__file__).read_bytes())}
    (directory / f"fallback_manifest_{start}_{end}.json").write_text(json.dumps(manifest, indent=1) + "\n")
    print("done")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dir", type=Path, required=True)
    ap.add_argument("--symbols-file", type=Path, required=True)
    ap.add_argument("--start", default="2016-06-01")
    ap.add_argument("--end", default="2026-10-30")
    ap.add_argument("--minutes", type=int, default=None, help="window before the close (default: whole session)")
    a = ap.parse_args()
    main(a.dir, a.symbols_file, a.start, a.end, a.minutes)
