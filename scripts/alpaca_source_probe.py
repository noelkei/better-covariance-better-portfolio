"""Bounded read-only Alpaca acquisition; secrets never enter arguments or manifests."""

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import platform
import subprocess
from urllib.parse import urlencode

if __package__:
    from .alpaca_credentials import DEFAULT_PATH, load_credentials
else:
    from alpaca_credentials import DEFAULT_PATH, load_credentials

ROOT = Path(__file__).resolve().parents[1]
HOST = "https://data.alpaca.markets"


def sha(data):
    return hashlib.sha256(data).hexdigest()


def jobs():
    result = []
    for symbol in ("SPY", "AGG"):
        for adjustment in ("raw", "all"):
            query = {"timeframe": "1Day", "start": "2026-09-17T00:00:00-04:00",
                     "end": "2026-09-21T23:59:59-04:00", "feed": "sip",
                     "adjustment": adjustment, "sort": "asc", "limit": 1000,
                     "asof": "2026-09-21"}
            result.append((f"{symbol.lower()}_{adjustment}.json",
                           HOST + f"/v2/stocks/{symbol}/bars?" + urlencode(query)))
    actions = {"symbols": "SPY,AGG", "start": "2026-08-01", "end": "2026-11-07",
               "data_quality": "all", "limit": 1000, "sort": "asc"}
    result.append(("actions.json", HOST + "/v1/corporate-actions?" + urlencode(actions)))
    return result


def acquire_one(url, target, credentials, max_time=60):
    # Do not follow redirects: a custom auth header must never reach another host.
    if not url.startswith(HOST + "/"):
        raise ValueError("Only the Alpaca market-data host is allowed")
    config = "\n".join('header = "' + header + '"' for header in (
        "APCA-API-KEY-ID: " + credentials["api_key_id"],
        "APCA-API-SECRET-KEY: " + credentials["secret_key"],
        "Accept: application/json")) + "\n"
    for file in (target, Path(str(target) + ".headers")):
        with file.open("xb"):
            pass
        file.chmod(0o600)
    started = datetime.now(timezone.utc).isoformat()
    proc = subprocess.run([
        "curl", "--config", "-", "--silent", "--show-error", "--proto", "=https",
        "--connect-timeout", "15", "--max-time", str(max_time), "--dump-header", str(target) + ".headers",
        "--output", str(target), "--write-out", "%{json}", url,
    ], input=config, text=True, capture_output=True)
    details = json.loads(proc.stdout) if proc.stdout else {}
    stderr = proc.stderr
    for value in credentials.values():
        stderr = stderr.replace(value, "[redacted]")
    record = {"url": url, "started_at": started,
              "finished_at": datetime.now(timezone.utc).isoformat(),
              "returncode": proc.returncode, "stderr": stderr,
              "sha256": sha(target.read_bytes()), "bytes": target.stat().st_size,
              "transport": "curl with default TLS verification; auth headers on stdin; no redirects"}
    record.update({key: details.get(key) for key in
                   ("http_code", "content_type", "ssl_verify_result", "url_effective")})
    with Path(str(target) + ".request.json").open("x") as output:
        json.dump(record, output, indent=2, sort_keys=True)
        output.write("\n")
    return record


def probe(outdir, credential_path):
    credentials = load_credentials(credential_path)
    outdir.mkdir(parents=True, exist_ok=False, mode=0o700)
    raw = outdir / "raw"
    raw.mkdir(mode=0o700)
    requests = {}
    for name, url in jobs():
        result = acquire_one(url, raw / name, credentials)
        requests[name] = result
        print(f"{name}: HTTP {result['http_code']}, {result['bytes']} bytes", flush=True)
        if result["returncode"] or result["http_code"] != 200 or result["ssl_verify_result"] != 0:
            print("Stopped at the first failed request; no retry, feed fallback or purchase.", flush=True)
            break
    manifest = {
        "purpose": "bounded development access/adjustment probe; not a scientific run",
        "requests": requests, "expected_new_york_days": ["2026-09-17", "2026-09-18", "2026-09-21"],
        "actions_window_is_process_dates_not_ex_dates": True,
        "series_admitted_to_panel": 0, "source_gate_passed": False,
        "credential_values_or_hashes_in_manifest": False,
        "reproducibility": {"python": platform.python_version(),
            "source_hashes": {name: sha((ROOT / name).read_bytes()) for name in
                ("scripts/alpaca_source_probe.py", "scripts/alpaca_credentials.py", "uv.lock")}},
    }
    with (outdir / "acquisition.json").open("x") as output:
        json.dump(manifest, output, indent=2, sort_keys=True)
        output.write("\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--outdir", type=Path, required=True)
    parser.add_argument("--credentials", type=Path, default=DEFAULT_PATH)
    args = parser.parse_args()
    probe(args.outdir, args.credentials)
