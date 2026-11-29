"""Run Study H (amendment A7): the B1 walk-forward on US industries before 1971.

Usage:
  python scripts/run_study_h.py --panel H40 --dry-run
  python scripts/run_study_h.py --panel H40 --run-id <id>        (once, from the hf- tag)

Same engine, estimators, windows and outputs as scripts/run_study_b.py (B1), on
the frozen FIZ December-2024 file restricted to rows before 1971-03-12. The
panels are fixed by the metadata-only audit
(reports/provenance/data/holdout_metadata_2026-11-14.json):
  H40  the 40 industries without a missing value over 1926-07-01..1971-03-11
  H42  H40 plus PerSv and Paper, data from 1929-07-01
  H32  H40 without the eight industries with median monthly firm count below 5
"""

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import platform
import re
import subprocess
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
from robust_portfolio.backtest.engine import ESTIMATORS, month_end_positions, run_windows, solve  # noqa: E402
from robust_portfolio.backtest.outcomes import summarize_path  # noqa: E402
from robust_portfolio.data.french import parse_french_daily  # noqa: E402
import run_study_b  # noqa: E402  (same frozen French file and helpers as B1)

WINDOWS = (63, 126, 252, 504)
CONSTRAINTS = ("U", "C1")
HOLDOUT_END = np.datetime64("1971-03-11")          # day before B1 development starts
B1_DEV_START = np.datetime64("1971-03-12")
METADATA = ROOT / "reports/provenance/data/holdout_metadata_2026-11-14.json"
FIZ_SHA = "18c29af8ef5b7eb41a8d8e6c7653ac9319c9d3e7c27d88c252432fd1e08e2342"
THIN = ("Agric", "LabEq", "Toys", "MedEq", "Insur", "RlEst", "Books", "Cnstr")   # median firms < 5 (A7 item 4)
EXCLUDED = {"Soda", "FabPr", "Guns", "Gold", "Hlth", "Softw", "Rubbr", "PerSv", "Paper"}   # A7 item 3
OWN_OUTPUTS = "?? reports/runs/study_h/"


def foreign_dirty(dirty):
    """Dirty-tree lines other than this study's own untracked outputs (review: guard C1)."""
    return [line for line in dirty if not line.startswith(OWN_OUTPUTS)]


def at_hf_tag():
    tags = subprocess.run(["git", "tag", "--points-at", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout
    return tags.split(), any(re.fullmatch(r"hf-\d{4}-\d{2}-\d{2}", t) for t in tags.split())


def panel_spec(panel):
    """(columns, start date) of a Study H panel, from the metadata record only."""
    meta = json.loads(METADATA.read_text())
    if meta["source_sha256"] != FIZ_SHA:
        raise SystemExit("metadata record does not refer to the frozen FIZ file")
    h40 = list(meta["complete_columns"])
    if len(h40) != 40 or set(meta["columns"]) - set(h40) != EXCLUDED:
        raise SystemExit("H40 must be the 49 industries minus the nine listed in A7 item 3")
    h42_start = max(meta["columns"][c]["complete_after"] for c in ("PerSv", "Paper"))
    if h42_start != "1929-07-01":
        raise SystemExit(f"H42 start differs from A7: {h42_start}")
    medians = {k: v["median"] for k, v in meta["firms_per_complete_industry_1926_07_to_1971_02"].items()}
    thin = sorted(k for k, m in medians.items() if m < 5)
    if thin != sorted(THIN):
        raise SystemExit(f"thin-industry list differs from A7: {thin}")
    if panel == "H40":
        return h40, "1926-07-01"
    if panel == "H42":
        return h40 + ["PerSv", "Paper"], "1929-07-01"
    if panel == "H32":
        return [c for c in h40 if c not in THIN], "1926-07-01"
    raise SystemExit(f"unknown panel {panel}")


def load(panel):
    if run_study_b.sha(run_study_b.FRENCH) != FIZ_SHA:
        raise SystemExit("French file differs from the frozen FIZ archive")
    fr = parse_french_daily(run_study_b.FRENCH)
    cols, start = panel_spec(panel)
    idx = [fr.names.index(c) for c in cols]
    order = sorted(range(len(cols)), key=lambda k: idx[k])          # keep the file's column order
    cols, idx = [cols[k] for k in order], [idx[k] for k in order]
    keep = (fr.dates >= np.datetime64(start)) & (fr.dates <= HOLDOUT_END)
    R, dates = fr.returns[keep][:, idx], fr.dates[keep]
    if dates[-1] >= B1_DEV_START:
        raise SystemExit("holdout rows overlap B1 development")
    if np.isnan(R).any():
        raise SystemExit("missing value inside the Study H panel")
    return R, dates, cols, FIZ_SHA


def schedule(dates):
    """First month-end with a full 504-row warm-up; holdings run to the last row."""
    me = month_end_positions(dates)
    end = len(dates) - 1
    first = next(t for t in me if t - max(WINDOWS) + 1 >= 0)
    decisions = [t for t in me if first <= t < end]
    return decisions, end


def dry_run(panel):
    """Fit and solve every strategy at the first decision only; no holding return."""
    R, dates, names, data_sha = load(panel)
    decisions, end = schedule(dates)
    t, p = decisions[0], R.shape[1]
    report = {"panel": panel, "p": p, "rows": len(dates), "first_row": str(dates[0]), "last_row": str(dates[-1]),
              "decisions": len(decisions), "first_decision": str(dates[t]),
              "last_decision": str(dates[decisions[-1]]), "holding_days": int(end - t), "fits": {}}
    for n in WINDOWS:
        for est in ("S", "LW", "LWZ", "SPEC", "QIS"):
            if est == "S" and n - 1 < p:
                report["fits"][f"{n}|{est}"] = "not defined (n - 1 < p)"
                continue
            h = ESTIMATORS[est](R[t - n + 1: t + 1])
            report["fits"][f"{n}|{est}"] = " ".join(f"{c}:sum={solve(h, c, p).sum():.6f}" for c in CONSTRAINTS)
    print(json.dumps(report, indent=1))


def main(panel, run_id):
    head, dirty = run_study_b.git_state()
    if foreign_dirty(dirty):
        raise SystemExit(f"Study H runs require a clean working tree: {foreign_dirty(dirty)[:5]}")
    tags, ok = at_hf_tag()
    if not ok:
        raise SystemExit("Study H runs require HEAD to carry the hf- tag (A7 item 14)")
    for prior in (ROOT / "reports/runs/study_h").glob("*/outcomes.json"):     # one run per panel (A7 item 14)
        if json.loads(prior.read_text())["manifest"]["panel"] == panel:
            raise SystemExit(f"panel {panel} already has a run: {prior.parent.name}")
    outdir, rawdir = ROOT / "reports/runs/study_h" / run_id, ROOT / "data/runs/study_h" / run_id
    outdir.mkdir(parents=True, exist_ok=False)
    rawdir.mkdir(parents=True, exist_ok=False)
    R, dates, names, data_sha = load(panel)
    decisions, end = schedule(dates)
    code_sha = {str(p.relative_to(ROOT)): run_study_b.sha(p) for p in sorted(
        list((ROOT / "src/robust_portfolio").rglob("*.py")) + [Path(__file__), Path(run_study_b.__file__)])
        if "__pycache__" not in p.parts}
    started = time.time()
    out, _, hold = run_windows(R, decisions, end, WINDOWS, estimators=("S", "LW", "LWZ", "SPEC", "QIS"),
                               constraints=CONSTRAINTS)
    arrays, outcomes = {"hold_dates": dates[hold].astype(str), "decision_dates": dates[decisions].astype(str)}, {}
    for n, strategies in out.items():
        outcomes[str(n)] = {}
        for name, path in strategies.items():
            arrays[f"{n}|{name}|gross"] = path.gross
            arrays[f"{n}|{name}|forecast"] = path.forecast
            arrays[f"{n}|{name}|traded"] = path.traded
            if path.targets is not None:
                arrays[f"{n}|{name}|targets"] = path.targets
            if not name.startswith("EWforecast"):
                outcomes[str(n)][name] = summarize_path(path, hold, decisions, dates)
            else:
                ok = np.isfinite(path.forecast) & np.isfinite(path.gross)
                v, g = path.forecast[ok], path.gross[ok]
                outcomes[str(n)][name] = {"qlike": float(np.mean(np.log(v) + g ** 2 / v)),
                                          "ell": float(np.log(np.sum(g ** 2)) - np.log(np.sum(v))),
                                          "days": int(ok.sum()), "excluded_days": int((~ok).sum())}
    np.savez_compressed(rawdir / "paths.npz", **arrays)
    manifest = {"run_id": run_id, "panel": panel, "study": "H", "period": "holdout", "windows": list(WINDOWS),
                "constraints": list(CONSTRAINTS), "p": R.shape[1], "assets": names,
                "decisions": len(decisions), "first_decision": str(dates[decisions[0]]),
                "last_decision": str(dates[decisions[-1]]), "holding_days": len(hold),
                "first_holding_day": str(dates[hold[0]]), "last_holding_day": str(dates[hold[-1]]),
                "data_sha256": data_sha, "metadata_sha256": run_study_b.sha(METADATA),
                "git_head_at_start": head, "git_tags_at_start": tags, "dirty_files_at_start": dirty,
                "code_sha256": code_sha, "numpy": np.__version__, "scipy": __import__("scipy").__version__,
                "sklearn": __import__("sklearn").__version__,
                "protocol_sha256": run_study_b.sha(ROOT / "docs/experimental_protocol.md"),
                "started_utc": datetime.fromtimestamp(started, timezone.utc).isoformat(),
                "seconds": round(time.time() - started, 1), "python": platform.python_version(),
                "paths_npz_sha256": run_study_b.sha(rawdir / "paths.npz"), "paths_npz": str(rawdir.relative_to(ROOT))}
    (outdir / "outcomes.json").write_text(json.dumps({"manifest": manifest, "outcomes": outcomes}, indent=1) + "\n")
    print(json.dumps({k: manifest[k] for k in ("panel", "p", "decisions", "first_decision", "last_decision",
                                               "holding_days", "seconds")}))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--panel", choices=("H40", "H42", "H32"), required=True)
    ap.add_argument("--run-id")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    if a.dry_run:
        dry_run(a.panel)
    else:
        if not a.run_id:
            raise SystemExit("--run-id is required for a run")
        main(a.panel, a.run_id)
