"""Multi-symbol Alpaca corporate actions with provenance (Study B2).

The API window filters on process dates, so the requested window is wider
than the study period; events are later selected by ex-date. Keys stay in the
private local file (see alpaca_source_probe.acquire_one).
"""

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import time
from urllib.parse import urlencode

from alpaca_credentials import DEFAULT_PATH, load_credentials
from alpaca_source_probe import HOST, ROOT, acquire_one, sha


def run(out, symbols, start, end, batch, purpose):
    credentials = load_credentials(DEFAULT_PATH)
    raw = out / "raw"
    raw.mkdir(parents=True, exist_ok=False, mode=0o700)
    pages = []
    for c in range(0, len(symbols), batch):
        chunk, token, page = symbols[c:c + batch], None, 0
        while True:
            query = dict(symbols=",".join(chunk), start=start, end=end, limit=1000, sort="asc")
            if token:
                query["page_token"] = token
            for attempt in range(4):
                target = raw / f"chunk{c // batch:04d}_page{page:04d}_try{attempt}.json"
                record = acquire_one(f"{HOST}/v1/corporate-actions?{urlencode(query)}", target,
                                     credentials, max_time=300)
                if not (record["returncode"] or record["http_code"] != 200):
                    break
                if record["http_code"] in (401, 403):
                    raise SystemExit(f"stopped at {target.name}: HTTP {record['http_code']}")
                time.sleep(5 * (attempt + 1))
            else:
                raise SystemExit(f"stopped at {target.name} after retries")
            pages.append({"file": target.name, "symbols": chunk if page == 0 else None,
                          **{k: record.get(k) for k in ("http_code", "sha256", "bytes", "started_at")}})
            token = json.loads(target.read_bytes()).get("next_page_token")
            page += 1
            time.sleep(0.32)
            if not token:
                break
        print(f"chunk {c // batch + 1} done", flush=True)
    manifest = {"purpose": purpose, "process_date_start": start, "process_date_end": end,
                "symbols": symbols, "pages": pages,
                "finished_at": datetime.now(timezone.utc).isoformat(),
                "credential_values_or_hashes_in_manifest": False,
                "script_sha256": sha(Path(__file__).read_bytes())}
    with (out / "manifest.json").open("x") as file:
        json.dump(manifest, file, indent=2)
        file.write("\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--symbols-file", type=Path, required=True)
    parser.add_argument("--start", default="2016-05-01")
    parser.add_argument("--end", default="2026-11-13")
    parser.add_argument("--batch", type=int, default=50)
    parser.add_argument("--purpose", required=True)
    args = parser.parse_args()
    run(args.out, args.symbols_file.read_text().split(), args.start, args.end, args.batch, args.purpose)
