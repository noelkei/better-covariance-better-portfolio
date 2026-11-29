"""Metadata-only audit of the pre-1971 part of the frozen French 49-industry file.

Study H (backward holdout, amendment A7) needs a panel rule fixed before any
return in 1926-1971 is looked at. This script reads only the missing-value
mask and the calendar (dates): it computes no return statistic. Output:
reports/provenance/data/holdout_metadata_2026-11-14.json
"""

import hashlib
import json
from pathlib import Path

import numpy as np

from robust_portfolio.data.french import _text_from, parse_french_daily

ROOT = Path(__file__).resolve().parents[1]
ZIP = ROOT / "data/sources/french/2026-11-13/49_Industry_Portfolios_daily_CSV.zip"
MONTHLY = ROOT / "data/sources/french/2026-11-14/49_Industry_Portfolios_CSV.zip"
OUT = ROOT / "reports/provenance/data/holdout_metadata_2026-11-14.json"
FIRMS = "Number of Firms in Portfolios"
END = np.datetime64("1971-03-11")   # day before B1 development starts


def firm_counts():
    """Monthly number of firms per industry (metadata section only; no return is parsed)."""
    lines = _text_from(MONTHLY).splitlines()
    start = [i for i, line in enumerate(lines) if line.strip() == FIRMS]
    if len(start) != 1:
        raise ValueError("firm-count section not found once")
    names = [n.strip() for n in lines[start[0] + 1].split(",")[1:]]
    months, rows = [], []
    for line in lines[start[0] + 2:]:
        if not line.strip():
            break
        f = line.split(",")
        months.append(f[0].strip())
        rows.append([int(float(x)) for x in f[1:]])
    return names, months, np.array(rows)


def main():
    raw = ZIP.read_bytes()
    panel = parse_french_daily(raw)
    keep = panel.dates <= END
    dates, miss = panel.dates[keep], panel.missing[keep]
    columns = {}
    for j, name in enumerate(panel.names):
        m = miss[:, j]
        if not m.any():
            columns[name] = {"missing_days": 0}
            continue
        idx = np.nonzero(m)[0]
        columns[name] = {
            "missing_days": int(m.sum()),
            "first_missing": str(dates[idx[0]]),
            "last_missing": str(dates[idx[-1]]),
            "complete_after": str(dates[idx[-1] + 1]) if idx[-1] + 1 < len(dates) else None,
            "contiguous_from_start": bool(idx[0] == 0 and np.all(np.diff(idx) == 1)),
        }
    years = dates.astype("datetime64[Y]").astype(int) + 1970
    weekday = (dates.astype("datetime64[D]").view("int64") - 4) % 7  # 0 = Monday
    per_year = {int(y): int((years == y).sum()) for y in np.unique(years)}
    saturdays = {int(y): int(((years == y) & (weekday == 5)).sum()) for y in np.unique(years)}
    gaps = np.diff(dates).astype(int)
    long_gaps = [(str(dates[i]), str(dates[i + 1]), int(g)) for i, g in enumerate(gaps) if g > 4]
    complete_cols = [n for n, c in columns.items() if c["missing_days"] == 0]
    fnames, months, counts = firm_counts()
    sel = np.array([m <= "197102" for m in months])
    firms = {}
    for j, n in enumerate(fnames):
        if n not in complete_cols:
            continue
        c = counts[sel, j]
        firms[n] = {"min": int(c.min()), "min_month": months[int(np.argmin(c))],
                    "median": float(np.median(c)), "months_below_5": int((c < 5).sum()),
                    "months_below_10": int((c < 10).sum())}
    assert set(firms) == set(complete_cols), "firm-count columns differ from the daily file"
    record = {
        "source": str(ZIP.relative_to(ROOT)),
        "source_sha256": hashlib.sha256(raw).hexdigest(),
        "scope": "missing-value mask, calendar (1926-07-01..1971-03-11) and monthly firm counts (1926-07..1971-02) only; no return statistic computed",
        "first_date": str(dates[0]), "last_date": str(dates[-1]), "rows": int(len(dates)),
        "columns": columns,
        "complete_columns": complete_cols,
        "n_complete_columns": len(complete_cols),
        "sessions_per_year": per_year,
        "saturday_sessions_per_year": {k: v for k, v in saturdays.items() if v},
        "calendar_gaps_over_4_days": long_gaps,
        "monthly_source": str(MONTHLY.relative_to(ROOT)),
        "monthly_source_sha256": hashlib.sha256(MONTHLY.read_bytes()).hexdigest(),
        "firms_per_complete_industry_1926_07_to_1971_02": firms,
        "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    }
    if OUT.exists():
        # Never overwrite the committed record: check that the rule reproduces (the script hash may differ).
        old = json.loads(OUT.read_text())
        fresh = json.loads(json.dumps(record))            # same JSON types as the stored record
        same = all(old.get(k) == v for k, v in fresh.items() if k != "script_sha256")
        print("record reproduces" if same else "RECORD DIFFERS from the committed one")
        if not same:
            raise SystemExit(1)
    else:
        OUT.write_text(json.dumps(record, indent=1) + "\n")
    print(json.dumps({k: record[k] for k in ("rows", "n_complete_columns", "first_date", "last_date")}))
    for n, c in columns.items():
        if c["missing_days"]:
            print(n, c)
    print("gaps>4d:", long_gaps)
    thin = {n: v for n, v in firms.items() if v["months_below_10"]}
    print("industries with <10 firms in some month:", thin)
    print("total firms (sum of 40) first/last month:", int(sum(counts[sel][0, fnames.index(n)] for n in firms)),
          int(sum(counts[sel][-1, fnames.index(n)] for n in firms)))
    print("sessions/yr sample:", {y: per_year[y] for y in (1927, 1933, 1945, 1951, 1953, 1968)})


if __name__ == "__main__":
    main()
