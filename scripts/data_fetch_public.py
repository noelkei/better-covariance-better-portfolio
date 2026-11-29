"""Fetch fixed public files with provenance (no credentials, no redirects off-host).

Writes each file and a manifest under ``--out`` (must not exist). Raw files stay
local in ``data/``; the manifest records URL, times, HTTP status and SHA-256.
"""

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import subprocess
from urllib.parse import urlparse


def sha(data):
    return hashlib.sha256(data).hexdigest()


def fetch(url, target):
    started = datetime.now(timezone.utc).isoformat()
    proc = subprocess.run(
        ["curl", "-q", "--silent", "--show-error", "--proto", "=https", "--max-time", "120",
         "--dump-header", str(target) + ".headers", "--output", str(target),
         "--write-out", "%{json}", url],
        capture_output=True, text=True,
    )
    meta = json.loads(proc.stdout) if proc.stdout else {}
    record = {"url": url, "started_at": started,
              "finished_at": datetime.now(timezone.utc).isoformat(),
              "returncode": proc.returncode, "stderr": proc.stderr}
    record.update({k: meta.get(k) for k in
                   ("http_code", "content_type", "ssl_verify_result", "url_effective")})
    if target.exists():
        record.update(sha256=sha(target.read_bytes()), bytes=target.stat().st_size)
    return record


def main(out, urls, purpose):
    out.mkdir(parents=True, exist_ok=False)
    records = {}
    for url in urls:
        name = Path(urlparse(url).path).name
        if name in records:
            raise ValueError(f"duplicate file name: {name}")
        records[name] = fetch(url, out / name)
        print(name, records[name].get("http_code"), records[name].get("bytes"), flush=True)
    manifest = {"purpose": purpose, "files": records,
                "script_sha256": sha(Path(__file__).read_bytes())}
    with (out / "manifest.json").open("x") as file:
        json.dump(manifest, file, indent=2, sort_keys=True)
        file.write("\n")
    failed = [n for n, r in records.items() if r.get("http_code") != 200 or r["returncode"]]
    if failed:
        raise SystemExit(f"failed downloads: {failed}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--purpose", required=True)
    parser.add_argument("urls", nargs="+")
    args = parser.parse_args()
    main(args.out, args.urls, args.purpose)
