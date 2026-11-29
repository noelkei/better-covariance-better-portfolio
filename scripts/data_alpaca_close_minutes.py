"""Download 1-minute SIP bars in the last 10 minutes before each session's
official close (15:50-15:59:59 New York, 12:50-12:59:59 on early-close days)
for a symbol list (Study B2 close reconstruction, amendment A4).

Alpaca's 1Day bar close is not the regular-session close on volatile days
(e.g. SPY 2020-03-12: the daily close and the last regular minute differ by about 3%), so B2
returns are rebuilt from the last regular-session minute. Keys stay in the
private file (alpaca_source_probe.acquire_one). Resumable: existing day files
are skipped.
"""

import argparse
from datetime import timedelta
import json
from pathlib import Path
import sys
import time
from urllib.parse import urlencode

from alpaca_credentials import DEFAULT_PATH, load_credentials
from alpaca_source_probe import HOST, ROOT, acquire_one, sha

sys.path.insert(0, str(ROOT / "src"))
from robust_portfolio.data.calendar import close_time, sessions  # noqa: E402


def main(out, symbols_file, start, end):
    cred = load_credentials(DEFAULT_PATH)
    raw = out / "raw"
    raw.mkdir(parents=True, exist_ok=True, mode=0o700)
    symbols = symbols_file.read_text().split()
    days = sessions(start, end)
    for i, d in enumerate(days):
        target = raw / f"{d.isoformat()}.json"
        if target.exists():
            continue
        close = close_time(d)
        query = dict(symbols=",".join(symbols), timeframe="1Min", feed="sip", adjustment="raw",
                     start=(close - timedelta(minutes=10)).isoformat(),
                     end=(close - timedelta(seconds=1)).isoformat(), limit=10000, sort="asc")
        for attempt in range(5):
            tmp = raw / f"{d.isoformat()}.try{attempt}.json"
            rec = acquire_one(f"{HOST}/v2/stocks/bars?{urlencode(query)}", tmp, cred, max_time=300)
            if rec["returncode"] == 0 and rec["http_code"] == 200:
                payload = json.loads(tmp.read_bytes())
                if payload.get("next_page_token"):
                    raise SystemExit(f"{d}: more than one page; reduce the symbol list")
                tmp.rename(target)
                Path(str(tmp) + ".request.json").rename(str(target) + ".request.json")
                Path(str(tmp) + ".headers").rename(str(target) + ".headers")
                break
            if rec["http_code"] in (401, 403):
                raise SystemExit(f"access refused at {d}")
            time.sleep(5 * (attempt + 1))
        else:
            raise SystemExit(f"{d}: failed after retries")
        time.sleep(0.31)
        if i % 100 == 0:
            print(f"{i}/{len(days)} {d}", flush=True)
    manifest = {"purpose": "B2 close reconstruction from the last regular-session minute (amendment A4)",
                "symbols": symbols, "symbols_sha256": sha("\n".join(symbols).encode()),
                "sessions": len(days), "window": "close-10min .. close-1s, 1Min SIP raw",
                "files_sha256": {p.name: sha(p.read_bytes()) for p in sorted(raw.glob("*.json"))
                                 if not p.name.endswith("request.json")},
                "script_sha256": sha(Path(__file__).read_bytes()),
                "credential_values_or_hashes_in_manifest": False}
    (out / "manifest.json").write_text(json.dumps(manifest, indent=1) + "\n")
    print("done", len(days))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--symbols-file", type=Path, required=True)
    ap.add_argument("--start", default="2016-06-01")
    ap.add_argument("--end", default="2026-10-30")
    a = ap.parse_args()
    main(a.out, a.symbols_file, a.start, a.end)
