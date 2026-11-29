"""Multi-symbol Alpaca daily bars with provenance (Study B2).

Keys are read from the private local file by alpaca_credentials and passed to
curl on stdin; they never enter arguments, manifests or output. Every page is
stored raw with its request record. Stops on any access, TLS or rate failure.
"""

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import time
from urllib.parse import urlencode

from alpaca_credentials import DEFAULT_PATH, load_credentials
from alpaca_source_probe import HOST, ROOT, acquire_one, sha


def run(out, symbols, start, end, adjustment, asof, batch, purpose):
    credentials = load_credentials(DEFAULT_PATH)
    raw = out / "raw"
    raw.mkdir(parents=True, exist_ok=False, mode=0o700)
    pages, bars = [], {}
    chunks = [symbols[i:i + batch] for i in range(0, len(symbols), batch)]
    for c, chunk in enumerate(chunks):
        token = None
        page = 0
        while True:
            query = dict(symbols=",".join(chunk), timeframe="1Day", start=start, end=end,
                         feed="sip", adjustment=adjustment, sort="asc", limit=10000, asof=asof)
            if token:
                query["page_token"] = token
            for attempt in range(4):
                target = raw / f"chunk{c:04d}_page{page:04d}_try{attempt}.json"
                record = acquire_one(f"{HOST}/v2/stocks/bars?{urlencode(query)}", target, credentials,
                                     max_time=300)
                failed = (record["returncode"] or record["http_code"] != 200
                          or record["ssl_verify_result"] != 0)
                if not failed:
                    break
                if record["http_code"] in (401, 403) or record["ssl_verify_result"] != 0:
                    raise SystemExit(f"stopped at {target.name}: HTTP {record['http_code']}")
                time.sleep(5 * (attempt + 1))  # timeout or 429/5xx: back off and retry
            else:
                raise SystemExit(f"stopped at {target.name} after retries")
            pages.append({"file": target.name, **{k: record.get(k) for k in
                          ("http_code", "sha256", "bytes", "started_at", "returncode")}})
            payload = json.loads(target.read_bytes())
            for symbol, rows in (payload.get("bars") or {}).items():
                bars.setdefault(symbol, 0)
                bars[symbol] += len(rows)
            token = payload.get("next_page_token")
            page += 1
            time.sleep(0.32)  # stay under 200 requests/minute
            if not token:
                break
        print(f"chunk {c + 1}/{len(chunks)} done", flush=True)
    manifest = {"purpose": purpose, "start": start, "end": end, "adjustment": adjustment,
                "asof": asof, "feed": "sip", "symbols_requested": len(symbols),
                "symbols_sha256": sha("\n".join(symbols).encode()),
                "symbols_with_bars": len(bars), "bars_per_symbol": bars, "pages": pages,
                "finished_at": datetime.now(timezone.utc).isoformat(),
                "credential_values_or_hashes_in_manifest": False,
                "script_sha256": sha(Path(__file__).read_bytes()),
                "transport_sha256": sha((ROOT / "scripts/alpaca_source_probe.py").read_bytes())}
    with (out / "manifest.json").open("x") as file:
        json.dump(manifest, file, indent=2, sort_keys=True)
        file.write("\n")
    print(f"{len(bars)} of {len(symbols)} symbols returned bars")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--symbols-file", type=Path, required=True)
    parser.add_argument("--start", required=True)
    parser.add_argument("--end", required=True)
    parser.add_argument("--adjustment", choices=("raw", "all", "split", "dividend"), required=True)
    parser.add_argument("--asof", default="2026-11-13")
    parser.add_argument("--batch", type=int, default=200)
    parser.add_argument("--purpose", required=True)
    args = parser.parse_args()
    symbols = [s for s in args.symbols_file.read_text().split() if s]
    run(args.out, symbols, args.start, args.end, args.adjustment, args.asof, args.batch, args.purpose)
