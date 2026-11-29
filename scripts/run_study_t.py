"""Run Study T (protocol 1.0) and write an immutable run directory.

Usage: python scripts/run_study_t.py --reps 20000 --run-id <id>
Outputs reports/runs/study_t/<id>/results.json with the manifest (code,
protocol and environment hashes). Simulation only; no empirical data.
"""

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import platform
import subprocess
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from robust_portfolio.metrics import gmv_variance  # noqa: E402
from robust_portfolio.simulation.population import STUDY_T_STREAM, draw_sample, make_population  # noqa: E402
from robust_portfolio.simulation.study_t import (elkaroui_elliptical_limits, jagannathan_ma_check,  # noqa: E402
                                                 mean_check, sample_gmv_draws, theory_t1, theory_t2,
                                                 theory_weight_covariance, weight_covariance_check)

P = 49
NS = (55, 63, 126, 252, 504)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main(reps, run_id):
    out = ROOT / "reports/runs/study_t" / run_id
    out.mkdir(parents=True, exist_ok=False)
    started = time.time()
    results = {"T1_T3": {}, "T4": {}, "T5": {}}
    for setting in ("A1", "A3"):
        pop = make_population(setting, P)
        for n in NS:
            w, r1, r2 = sample_gmv_draws(pop, n, reps)
            cell = {"T1": mean_check(r1, theory_t1(n, P)), "T2": mean_check(r2, theory_t2(n, P)),
                    "T3": weight_covariance_check(w, theory_weight_covariance(pop.covariance, n), seed=n)}
            results["T1_T3"][f"{setting}_n{n}"] = cell
            print(setting, n, {k: v["pass"] for k, v in cell.items()}, flush=True)
    pop = make_population("A4", P)
    for n in NS:
        _, r1, r2 = sample_gmv_draws(pop, n, reps)
        rho = P / n
        ek = elkaroui_elliptical_limits(rho, 5)
        results["T4"][f"A4_n{n}"] = {
            "rho_p_over_n": rho,
            "mc_realised_over_oracle": float(r1.mean()), "mcse_realised": float(r1.std(ddof=1) / np.sqrt(reps)),
            "mc_insample_over_oracle": float(r2.mean()), "mcse_insample": float(r2.std(ddof=1) / np.sqrt(reps)),
            "gaussian_finite_T1": theory_t1(n, P), "gaussian_finite_T2": theory_t2(n, P),
            "gaussian_limit_realised": 1 / (1 - rho), "gaussian_limit_insample": 1 - rho,
            "elkaroui_t5_realised": ek["realised_over_oracle"], "elkaroui_t5_insample": ek["insample_over_oracle"]}
        print("A4", n, round(r1.mean(), 3), round(ek["realised_over_oracle"], 3), flush=True)
    pop = make_population("A3", P)
    for n in (63, 252):
        diffs = []
        for r in range(50):
            x = draw_sample(pop, n, r, STUDY_T_STREAM + 1)
            s = np.cov(x, rowvar=False, ddof=1)
            res = jagannathan_ma_check((s + s.T) / 2)
            diffs.append(res)
        ok = [d for d in diffs if d["status"] == "optimal"]
        worst = max(d["max_abs_weight_diff"] for d in ok)
        results["T5"][f"A3_n{n}"] = {"draws": 50, "solved": len(ok), "max_abs_weight_diff": worst,
                                    "mean_active_bounds": float(np.mean([d["active_bounds"] for d in ok])),
                                    "pass": len(ok) == 50 and worst <= 1e-6,
                                    "min_dual": float(min(d["min_dual"] for d in ok))}
        print("T5", n, results["T5"][f"A3_n{n}"], flush=True)
    passes = [c[k]["pass"] for c in results["T1_T3"].values() for k in ("T1", "T2", "T3")]
    passes += [v["pass"] for v in results["T5"].values()]
    git = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    dirty = bool(subprocess.run(["git", "status", "--porcelain"], cwd=ROOT, capture_output=True, text=True).stdout)
    manifest = {
        "run_id": run_id, "study": "T", "protocol": "1.0-draft (A1-A3)", "reps_per_cell": reps, "p": P,
        "n_grid": NS, "stream": STUDY_T_STREAM, "acceptance": "T1-T3 within 3 MCSE (T3: bootstrap noise rule); T5 <= 1e-6",
        "all_acceptance_pass": all(passes), "n_checks": len(passes), "n_failed": passes.count(False),
        "started_utc": datetime.fromtimestamp(started, timezone.utc).isoformat(),
        "seconds": round(time.time() - started, 1), "git_head": git, "git_dirty": dirty,
        "code_sha256": {str(p.relative_to(ROOT)): sha(p) for p in sorted(
            list((ROOT / "src/robust_portfolio").rglob("*.py")) + [Path(__file__)]) if "__pycache__" not in p.parts},
        "protocol_sha256": sha(ROOT / "docs/experimental_protocol.md"),
        "python": platform.python_version(), "numpy": np.__version__,
        "population_gmv_variance": {s: gmv_variance(make_population(s, P).covariance) for s in ("A1", "A3")},
    }
    (out / "results.json").write_text(json.dumps({"manifest": manifest, "results": results}, indent=1,
                                                 default=lambda o: bool(o) if isinstance(o, np.bool_) else float(o)) + "\n")
    print(json.dumps({k: manifest[k] for k in ("all_acceptance_pass", "n_checks", "n_failed", "seconds")}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reps", type=int, required=True)
    parser.add_argument("--run-id", required=True)
    args = parser.parse_args()
    main(args.reps, args.run_id)
