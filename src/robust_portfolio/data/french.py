"""Parser for Kenneth R. French daily industry-portfolio CSV archives (Study B1).

Values in the file are percent returns; ``-99.99`` and ``-999`` code missing
observations. The parser never fills or repairs missing values: it returns a
mask, and :func:`complete_panel` refuses any missing value in the requested
period.
"""

from dataclasses import dataclass
import io
import zipfile

import numpy as np
from numpy.typing import NDArray

VALUE_WEIGHTED_DAILY = "Average Value Weighted Returns -- Daily"
MISSING_CODES = (-99.99, -999.0)


@dataclass(frozen=True)
class FrenchPanel:
    dates: NDArray[np.datetime64]      # trading dates, strictly increasing
    names: tuple[str, ...]             # column labels as in the file, stripped
    returns: NDArray[np.float64]       # simple returns in decimals, NaN where missing
    header: str                        # free-text lines before the first section

    @property
    def missing(self):
        return np.isnan(self.returns)


def _text_from(source):
    if isinstance(source, (bytes, bytearray)):
        data = bytes(source)
    else:
        with open(source, "rb") as file:
            data = file.read()
    if data[:2] == b"PK":
        with zipfile.ZipFile(io.BytesIO(data)) as archive:
            members = [m for m in archive.namelist() if m.lower().endswith(".csv")]
            if len(members) != 1:
                raise ValueError(f"expected one CSV member, found {members}")
            data = archive.read(members[0])
    return data.decode("ascii")


def parse_french_daily(source, section=VALUE_WEIGHTED_DAILY):
    """Parse one section of a French daily CSV (path, bytes or zip)."""
    lines = _text_from(source).splitlines()
    titles = [i for i, line in enumerate(lines) if line.strip() == section]
    if len(titles) != 1:
        raise ValueError(f"section {section!r} found {len(titles)} times")
    start = titles[0]
    header = "\n".join(line for line in lines[:start] if line.strip())
    columns = lines[start + 1].split(",")
    if columns[0].strip() != "":
        raise ValueError("unexpected column header layout")
    names = tuple(name.strip() for name in columns[1:])
    if len(set(names)) != len(names) or any(not name for name in names):
        raise ValueError("empty or duplicated column names")
    dates, rows = [], []
    for line in lines[start + 2:]:
        if not line.strip():
            break
        fields = line.split(",")
        if len(fields) != len(names) + 1:
            raise ValueError(f"row with {len(fields)} fields: {line[:40]!r}")
        stamp = fields[0].strip()
        if len(stamp) != 8 or not stamp.isdigit():
            raise ValueError(f"bad date field {stamp!r}")
        dates.append(np.datetime64(f"{stamp[:4]}-{stamp[4:6]}-{stamp[6:]}", "D"))
        rows.append([float(value) for value in fields[1:]])
    if not rows:
        raise ValueError("empty section")
    values = np.array(rows, dtype=float)
    missing = np.zeros(values.shape, dtype=bool)
    for code in MISSING_CODES:
        missing |= np.isclose(values, code, rtol=0.0, atol=1e-9)
    if np.any(values[~missing] <= -100.0):
        raise ValueError("return at or below -100% that is not a missing code")
    returns = np.where(missing, np.nan, values / 100.0)
    dates = np.array(dates, dtype="datetime64[D]")
    if np.any(np.diff(dates) <= np.timedelta64(0, "D")):
        raise ValueError("dates are not strictly increasing")
    return FrenchPanel(dates, names, returns, header)


def complete_panel(panel, start, end=None):
    """Rows in [start, end] (inclusive); raise if any value there is missing."""
    start = np.datetime64(start, "D")
    end = panel.dates[-1] if end is None else np.datetime64(end, "D")
    keep = (panel.dates >= start) & (panel.dates <= end)
    if not keep.any():
        raise ValueError("no rows in the requested period")
    block = panel.returns[keep]
    if np.isnan(block).any():
        rows, cols = np.nonzero(np.isnan(block))
        first = panel.dates[keep][rows[0]]
        raise ValueError(f"missing value at {first} column {panel.names[cols[0]]}")
    return FrenchPanel(panel.dates[keep], panel.names, block, panel.header)


def first_complete_date(panel):
    """First date from which every later row is complete."""
    incomplete = np.isnan(panel.returns).any(axis=1)
    if incomplete[-1]:
        raise ValueError("last row is incomplete")
    last_bad = np.nonzero(incomplete)[0]
    return panel.dates[0] if last_bad.size == 0 else panel.dates[last_bad[-1] + 1]
