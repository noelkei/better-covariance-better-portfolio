"""Record the provenance and structural checks of the local French B1 archive.

Reads data/sources/french/<date>/ (raw, local) and writes a small committed
record under reports/provenance/data/. Computes no portfolio outcome.
"""

import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from robust_portfolio.data.french import complete_panel, first_complete_date, parse_french_daily  # noqa: E402

DEV = ("1971-03-12", "1989-12-29")
EVAL = ("1990-01-02", "2024-12-31")


def main(source_dir, out):
    manifest = json.loads((source_dir / "manifest.json").read_text())
    archive = source_dir / "49_Industry_Portfolios_daily_CSV.zip"
    digest = hashlib.sha256(archive.read_bytes()).hexdigest()
    if digest != manifest["files"][archive.name]["sha256"]:
        raise SystemExit("archive hash differs from acquisition manifest")
    panel = parse_french_daily(archive)
    dev, ev = complete_panel(panel, *DEV), complete_panel(panel, *EVAL)
    record = {
        "dataset": "Kenneth R. French 49 Industry Portfolios, daily, value-weighted",
        "vintage_line": panel.header.splitlines()[0],
        "acquisition": {name: {k: meta.get(k) for k in ("url", "started_at", "http_code", "sha256", "bytes")}
                        for name, meta in manifest["files"].items()},
        "archive_sha256": digest,
        "columns": list(panel.names),
        "rows": int(panel.returns.shape[0]),
        "first_date": str(panel.dates[0]), "last_date": str(panel.dates[-1]),
        "first_complete_date": str(first_complete_date(panel)),
        "development": {"start": str(dev.dates[0]), "end": str(dev.dates[-1]), "rows": len(dev.dates)},
        "evaluation": {"start": str(ev.dates[0]), "end": str(ev.dates[-1]), "rows": len(ev.dates),
                       "months": int(np.unique(ev.dates.astype("datetime64[M]")).size)},
        "outcomes_computed": False,
        "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "parser_sha256": hashlib.sha256((ROOT / "src/robust_portfolio/data/french.py").read_bytes()).hexdigest(),
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("x") as file:
        json.dump(record, file, indent=2)
        file.write("\n")
    print(json.dumps({k: record[k] for k in ("archive_sha256", "first_complete_date", "development", "evaluation")}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=ROOT / "data/sources/french/2026-11-13")
    parser.add_argument("--out", type=Path, default=ROOT / "reports/provenance/data/french_49_daily_2026-11-13.json")
    args = parser.parse_args()
    main(args.source, args.out)
