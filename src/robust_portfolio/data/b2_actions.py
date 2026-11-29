"""Load Alpaca corporate-action pages saved by scripts/data_alpaca_actions.py."""

import json
from pathlib import Path

from .b2_panel import parse_actions


def load_actions(directory):
    directory = Path(directory)
    manifest = json.loads((directory / "manifest.json").read_text())
    groups = {s: {} for s in manifest["symbols"]}
    seen = set()
    for page in manifest["pages"]:
        payload = json.loads((directory / "raw" / page["file"]).read_bytes())
        for kind, events in (payload.get("corporate_actions") or {}).items():
            for event in events:
                symbol = event.get("symbol") or event.get("old_symbol") or event.get("new_symbol")
                # Pages can repeat an event; deduplicate on its id, or on its full content when the
                # id is missing (an id-less key of None would otherwise skip every later id-less event).
                key = event.get("id") or (kind, json.dumps(event, sort_keys=True))
                if key in seen:
                    continue
                seen.add(key)
                if symbol in groups:
                    groups[symbol].setdefault(kind, []).append(event)
    return {s: parse_actions(g) for s, g in groups.items()}
