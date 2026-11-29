"""Study B2 catalogue: live US-listed exchange-traded products from the Nasdaq
Trader symbol directory (metadata only, protocol, Study B2).

Candidates are rows flagged ETF=Y plus non-ETF rows whose name says ETN
(ETNs are not flagged as ETFs in the directory). Test issues are dropped.
"""

from dataclasses import dataclass

EXCHANGES = {"Q": "NASDAQ", "A": "NYSE American", "N": "NYSE", "P": "NYSE Arca",
             "Z": "Cboe BZX", "V": "IEX"}


@dataclass(frozen=True)
class Listing:
    symbol: str          # Alpaca/CQS style, e.g. "BRK.B"
    name: str
    exchange: str
    structure: str       # "ETF" (directory flag) or "ETN" (name)


def _rows(text):
    lines = [line for line in text.splitlines() if line.strip()]
    if not lines or not lines[-1].startswith("File Creation Time"):
        raise ValueError("directory file is truncated (no creation-time trailer)")
    header = lines[0].split("|")
    for line in lines[1:-1]:
        fields = line.split("|")
        if len(fields) != len(header):
            raise ValueError(f"bad directory row: {line[:40]!r}")
        yield dict(zip(header, fields))


def _is_etn(name):
    return " ETN" in f" {name.upper()} ".replace("ETNS", "ETN")


def parse_directory(nasdaqlisted, otherlisted):
    """Return sorted candidate listings from the two directory files' text."""
    out = {}
    for row in _rows(nasdaqlisted):
        if row["Test Issue"] == "Y":
            continue
        structure = "ETF" if row["ETF"] == "Y" else ("ETN" if _is_etn(row["Security Name"]) else None)
        if structure:
            out[row["Symbol"]] = Listing(row["Symbol"], row["Security Name"], "NASDAQ", structure)
    for row in _rows(otherlisted):
        if row["Test Issue"] == "Y":
            continue
        structure = "ETF" if row["ETF"] == "Y" else ("ETN" if _is_etn(row["Security Name"]) else None)
        if structure:
            symbol = row["CQS Symbol"] or row["ACT Symbol"]
            if symbol in out:
                raise ValueError(f"symbol listed twice: {symbol}")
            out[symbol] = Listing(symbol, row["Security Name"],
                                  EXCHANGES.get(row["Exchange"], row["Exchange"]), structure)
    return sorted(out.values(), key=lambda listing: listing.symbol)
