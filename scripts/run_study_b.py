"""Run a Study B walk-forward (B1 French 49 industries or B2 multi-asset panel).

Usage: python scripts/run_study_b.py --panel B1 --period dev --run-id <id>
Saves daily strategy series to data/runs/study_b/<id>/paths.npz (local) and
descriptive outcomes to reports/runs/study_b/<id>/outcomes.json with a manifest.
Inference is run separately (scripts/infer_study_b.py) from paths.npz.
"""

import argparse
from datetime import datetime, timezone
import hashlib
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
from robust_portfolio.backtest.engine import month_end_positions, run_windows  # noqa: E402
from robust_portfolio.backtest.outcomes import summarize_path  # noqa: E402
from robust_portfolio.data.french import parse_french_daily  # noqa: E402

WINDOWS = (63, 126, 252, 504)
FRENCH = ROOT / "data/sources/french/2026-11-13/49_Industry_Portfolios_daily_CSV.zip"
B2_PANEL = ROOT / "data/work/b2/v3/b2_panel_returns.npz"
B2_RECORD = ROOT / "reports/provenance/data/b2_panel_2026-11-14_v3.json"
PERIODS = {"B1": {"dev": ("1971-03-12", "1989-12-29"), "eval": ("1990-01-02", "2024-12-31")},
           "B2": {"eval": ("2016-06-01", "2026-10-30")}}


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load(panel):
    if panel == "B1":
        fr = parse_french_daily(FRENCH)
        keep = fr.dates >= np.datetime64("1971-03-12")
        R, dates, names = fr.returns[keep], fr.dates[keep], list(fr.names)
        if np.isnan(R).any():
            raise SystemExit("missing value in the French panel after 1971-03-12")
        return R, dates, names, sha(FRENCH)
    from robust_portfolio.data.b2_returns import load_b2_panel
    record = json.loads(B2_RECORD.read_text())
    if sha(B2_PANEL) != record["panel_sha256"]:
        raise SystemExit("B2 panel file differs from its provenance record")
    dates, names, R = load_b2_panel(B2_PANEL, record["universe_sha256"])
    return R, np.asarray(dates, "datetime64[D]"), list(names), sha(B2_PANEL)


def schedule(panel, period, dates):
    start, stop = (np.datetime64(x) for x in PERIODS[panel][period])
    me = month_end_positions(dates)
    end = int(np.searchsorted(dates, stop, side="right") - 1)
    if period == "eval" and panel == "B1":
        # First decision: the last close before the evaluation period (1989-12-29).
        first = int(np.searchsorted(dates, start) - 1)
    else:
        # First month-end with a full warm-up of max(WINDOWS) rows inside the period.
        first_row = int(np.searchsorted(dates, start))
        first = next(t for t in me if t - max(WINDOWS) + 1 >= first_row)
    decisions = [t for t in me if first <= t < end]
    if panel == "B1" and period == "eval":
        # Protocol: 420 monthly decisions, the first at the 1989-12-29 close.
        if str(dates[decisions[0]]) != "1989-12-29" or len(decisions) != 420:
            raise SystemExit(f"B1 evaluation schedule mismatch: {dates[decisions[0]]}, {len(decisions)}")
    return decisions, end


def git_state():
    head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    status = subprocess.run(["git", "status", "--porcelain"], cwd=ROOT, capture_output=True, text=True).stdout
    return head, [line for line in status.splitlines() if line.strip()]


def dry_run(panel, period, windows, constraints):
    """Pre-EF check: load the panel with its hash checks, build the
    schedule and fit/solve every strategy at the first decision only. No holding
    return is computed, so no evaluation outcome is exposed."""
    from robust_portfolio.backtest.engine import ESTIMATORS, solve
    R, dates, names, data_sha = load(panel)
    decisions, end = schedule(panel, period, dates)
    t = decisions[0]
    if panel == "B2":
        # Fit on a window that ends with the warm-up (2018-05-31), so the dry run sees no
        # return after the declared exposure.
        t = int(np.searchsorted(dates, np.datetime64("2018-05-31"), side="right") - 1)
    p = R.shape[1]
    report = {"panel": panel, "p": p, "decisions": len(decisions), "first_decision": str(dates[decisions[0]]),
              "fit_date": str(dates[t]),
              "last_decision": str(dates[decisions[-1]]), "end": str(dates[end]), "data_sha256": data_sha,
              "fits": {}}
    for n in windows:
        for est in ("S", "LW", "LWZ", "SPEC", "QIS"):
            if est == "S" and n - 1 < p:
                report["fits"][f"{n}|{est}"] = "not defined (n - 1 < p)"
                continue
            tn = max(t, n - 1)   # B2 n = 504 needs one session past the warm-up (2018-06-01)
            h = ESTIMATORS[est](R[tn - n + 1: tn + 1])
            ok = []
            for c in constraints:
                w = solve(h, c, p)
                ok.append(f"{c}:sum={w.sum():.6f}")
            report["fits"][f"{n}|{est}"] = f"fit {dates[tn]}: " + " ".join(ok)
    print(json.dumps(report, indent=1))


def main(panel, period, run_id, windows, constraints):
    git_head, dirty_files = git_state()          # recorded at start, before any output is written
    if period == "eval" and dirty_files:
        raise SystemExit(f"evaluation runs require a clean working tree: {dirty_files[:5]}")
    R, dates, names, data_sha = load(panel)
    decisions, end = schedule(panel, period, dates)
    started = time.time()
    out, fits, hold = run_windows(R, decisions, end, windows, estimators=("S", "LW", "LWZ", "SPEC", "QIS"),
                                  constraints=constraints)
    outdir = ROOT / "reports/runs/study_b" / run_id
    rawdir = ROOT / "data/runs/study_b" / run_id
    outdir.mkdir(parents=True, exist_ok=False)
    rawdir.mkdir(parents=True, exist_ok=False)
    arrays, outcomes = {"hold_dates": dates[hold].astype(str), "decision_dates": dates[decisions].astype(str)}, {}
    for n, strategies in out.items():
        outcomes[str(n)] = {}
        for name, path in strategies.items():
            arrays[f"{n}|{name}|gross"] = path.gross
            arrays[f"{n}|{name}|forecast"] = path.forecast
            arrays[f"{n}|{name}|traded"] = path.traded
            if path.targets is not None:
                arrays[f"{n}|{name}|targets"] = path.targets   # K x p (bond-block diagnostic, A6 item 8)
            if not name.startswith("EWforecast"):
                outcomes[str(n)][name] = summarize_path(path, hold, decisions, dates)
            else:
                ok = np.isfinite(path.forecast) & np.isfinite(path.gross)
                v, g = path.forecast[ok], path.gross[ok]
                outcomes[str(n)][name] = {"qlike": float(np.mean(np.log(v) + g ** 2 / v)),
                                          "ell": float(np.log(np.sum(g ** 2)) - np.log(np.sum(v))),
                                          "days": int(ok.sum()), "excluded_days": int((~ok).sum())}
    np.savez_compressed(rawdir / "paths.npz", **arrays)
    manifest = {"run_id": run_id, "panel": panel, "period": period, "windows": windows,
                "constraints": constraints, "p": R.shape[1], "assets": names,
                "decisions": len(decisions), "first_decision": str(dates[decisions[0]]),
                "last_decision": str(dates[decisions[-1]]), "holding_days": len(hold),
                "first_holding_day": str(dates[hold[0]]), "last_holding_day": str(dates[hold[-1]]),
                "data_sha256": data_sha, "git_head_at_start": git_head, "git_dirty_at_start": bool(dirty_files),
                "dirty_files_at_start": dirty_files,
                "code_sha256": {str(p.relative_to(ROOT)): sha(p) for p in sorted(
                    list((ROOT / "src/robust_portfolio").rglob("*.py")) + [Path(__file__)])
                    if "__pycache__" not in p.parts},
                "protocol_sha256": sha(ROOT / "docs/experimental_protocol.md"),
                "started_utc": datetime.fromtimestamp(started, timezone.utc).isoformat(),
                "seconds": round(time.time() - started, 1), "python": platform.python_version(),
                "paths_npz_sha256": sha(rawdir / "paths.npz"), "paths_npz": str(rawdir.relative_to(ROOT))}
    (outdir / "outcomes.json").write_text(json.dumps({"manifest": manifest, "outcomes": outcomes}, indent=1) + "\n")
    print(json.dumps({k: manifest[k] for k in ("decisions", "first_decision", "last_decision",
                                               "holding_days", "seconds")}))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--panel", choices=("B1", "B2"), required=True)
    ap.add_argument("--period", choices=("dev", "eval"), required=True)
    ap.add_argument("--run-id", required=True)
    ap.add_argument("--windows", default="63,126,252,504")
    ap.add_argument("--constraints", default="U,C1,C2")
    ap.add_argument("--dry-run", action="store_true", help="pre-EF check: load, schedule, first-decision fits only")
    a = ap.parse_args()
    if a.panel == "B2" and a.period == "dev":
        raise SystemExit("B2 has no development period (protocol)")
    if a.dry_run:
        dry_run(a.panel, a.period, tuple(int(x) for x in a.windows.split(",")), tuple(a.constraints.split(",")))
        sys.exit(0)
    if a.period == "eval":
        tags = subprocess.run(["git", "tag", "--points-at", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout
        if not any(re.fullmatch(r"ef-\d{4}-\d{2}-\d{2}", t) for t in tags.split()):
            raise SystemExit("evaluation runs require HEAD to carry the EF tag (protocol: run once after EF)")
        for prior in (ROOT / "reports/runs/study_b").glob("*/outcomes.json"):
            m = json.loads(prior.read_text())["manifest"]
            if m["period"] == "eval" and m["panel"] == a.panel:
                raise SystemExit(f"an evaluation run of {a.panel} already exists: {prior.parent.name}")
    main(a.panel, a.period, a.run_id, tuple(int(x) for x in a.windows.split(",")), tuple(a.constraints.split(",")))
