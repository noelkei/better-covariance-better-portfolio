"""Tests for Study H (amendment A7): holdout boundary, metadata-fixed panels,
schedule and the inference pipeline on synthetic paths (no 1926-1971 return
is summarised by these tests)."""

from pathlib import Path
import sys

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "src"))
import infer_study_h as ih  # noqa: E402
import run_study_h as rh  # noqa: E402
from robust_portfolio.backtest.engine import run_windows  # noqa: E402

HAVE_DATA = rh.run_study_b.FRENCH.exists() and rh.METADATA.exists()


@pytest.mark.skipif(not HAVE_DATA, reason="local frozen French file not present")
@pytest.mark.parametrize("panel,p,start", [("H40", 40, "1926-07-01"), ("H42", 42, "1929-07-01"),
                                           ("H32", 32, "1926-07-01")])
def test_panels_are_fixed_by_metadata_and_stop_before_b1(panel, p, start):
    R, dates, cols, sha = rh.load(panel)
    assert R.shape[1] == p == len(cols) == len(set(cols))
    assert str(dates[0]) == start
    assert dates[-1] < np.datetime64("1971-03-12")          # never touches B1 development rows
    assert not np.isnan(R).any()
    if panel == "H32":
        assert not set(rh.THIN) & set(cols)
    if panel == "H42":
        assert {"PerSv", "Paper"} <= set(cols)


@pytest.mark.skipif(not HAVE_DATA, reason="local frozen French file not present")
def test_schedule_has_full_warmup_and_holds_to_last_row():
    R, dates, cols, _ = rh.load("H40")
    decisions, end = rh.schedule(dates)
    assert decisions[0] - 504 + 1 >= 0
    assert end == len(dates) - 1 and decisions[-1] < end
    assert all(b > a for a, b in zip(decisions, decisions[1:]))


def test_verdict_rules():
    sig_rob = {"significant": True, "robust": True}
    sig_only = {"significant": True, "robust": False}
    none = {"significant": False, "robust": False}
    assert ih.verdict(sig_rob, -0.05, -1) == "replicated"
    assert ih.verdict(sig_only, -0.05, -1) == "not established"     # significant but not robust
    assert ih.verdict(sig_rob, 0.05, -1) == "contradicted"
    assert ih.verdict(sig_only, 0.05, -1) == "contradicted"
    assert ih.verdict(none, -0.05, -1) == "not established"


def _synthetic_paths(seed=0, T=2600, p=12):
    """Engine run on Gaussian factor returns with a calendar spanning the H crisis windows."""
    rng = np.random.default_rng(seed)
    dates = np.busday_offset("1927-01-03", np.arange(T), roll="forward").astype("datetime64[D]")
    beta = rng.uniform(0.5, 1.5, p)
    R = 0.01 * (np.outer(rng.standard_normal(T), beta) + rng.standard_normal((T, p)))
    decisions, end = rh.schedule(dates)
    out, _, hold = run_windows(R, decisions, end, (252, 504), estimators=("S", "LW", "LWZ", "SPEC", "QIS"),
                               constraints=("U", "C1"))
    paths = {"hold_dates": dates[hold].astype(str)}
    for n, strategies in out.items():
        for name, path in strategies.items():
            paths[f"{n}|{name}|gross"] = path.gross
            paths[f"{n}|{name}|forecast"] = path.forecast
    return paths


@pytest.mark.parametrize("panel", ["H40", "H32"])
def test_inference_runs_and_labels_roles(panel):
    paths = _synthetic_paths()
    res = ih.infer(paths, {"panel": panel, "windows": [252, 504]})
    key = "family_h" if panel == "H40" else "family_h_statistics_unadjusted"
    fam = res[key]
    assert set(fam) == set(ih.PREDICTED)
    if panel != "H40":
        assert not any("p_ewc" in v for v in res["descriptive_unadjusted"].values() if isinstance(v, dict))
    for k, v in fam.items():
        assert np.isfinite(v.get("delta", v.get("ell")))
        if panel == "H40":
            assert v["verdict"] in ("replicated", "contradicted", "not established")
            assert 0 <= v["p_holm"] <= 1
        else:
            assert "p_holm" not in v and "verdict" not in v
    assert res["days_excluded_crisis_echo"] > 0            # the 1929-32 window lies inside the calendar
    if panel == "H40":
        assert 0 <= res["tost_lw_s_c1"]["p_tost"] <= 1
    else:
        assert "p_tost" not in res["tost_lw_s_c1"]


def _planted(lw_scale=0.8, forecast_factor=0.5, T=3000, seed=1):
    """Hand-built paths: LW variance below S's, forecasts a fraction of the true variance."""
    rng = np.random.default_rng(seed)
    dates = np.busday_offset("1927-01-03", np.arange(T), roll="forward").astype("datetime64[D]")
    z = 0.01 * rng.standard_normal(T)
    e = 0.001 * rng.standard_normal((6, T))
    paths = {"hold_dates": dates.astype(str)}
    e = 0.001 * rng.standard_normal((8, T))
    for i, (m, s) in enumerate({"S": 1.0, "LW": lw_scale, "QIS": lw_scale, "SC": 1.0}.items()):
        for c in ("U", "C1"):
            if m == "SC" and c == "C1":
                continue
            r = s * z + e[i + (4 if c == "C1" else 0)]
            paths[f"252|{m}-{c}|gross"] = r
            paths[f"252|{m}-{c}|forecast"] = np.full(T, forecast_factor * np.mean(r ** 2))
    return paths


def test_planted_effects_drive_directions_holm_and_verdicts():
    from robust_portfolio.inference import holm
    res = ih.infer(_planted(), {"panel": "H40", "windows": [252]})
    fam = res["family_h"]
    assert fam["H-a LW-S U"]["delta"] < 0 and fam["H-a LW-S U"]["verdict"] == "replicated"
    assert fam["H-b ell LW U"]["ell"] > 0 and fam["H-b ell LW U"]["verdict"] == "replicated"
    adj = holm({k: v["p_ewc"] for k, v in fam.items()})
    for k, v in fam.items():
        assert v["p_holm"] == pytest.approx(adj[k]) and v["p_holm"] >= v["p_ewc"]
    flipped = ih.infer(_planted(lw_scale=1.25, forecast_factor=2.0), {"panel": "H40", "windows": [252]})["family_h"]
    assert flipped["H-a LW-S U"]["verdict"] == "contradicted"
    assert flipped["H-b ell LW U"]["verdict"] == "contradicted"


@pytest.mark.skipif(not HAVE_DATA, reason="local frozen French file not present")
def test_first_decision_is_the_first_eligible_month_end():
    from robust_portfolio.backtest.engine import month_end_positions
    _, dates, _, _ = rh.load("H40")
    decisions, _ = rh.schedule(dates)
    me = list(month_end_positions(dates))
    assert me[me.index(decisions[0]) - 1] < 503 <= decisions[0]


def test_reading_labels():
    sig = {"delta": -0.03, "ci_low": -0.05, "ci_high": -0.01, "crisis_share_of_estimate": 0.9,
           "tiers": {"significant": True, "label": "significant, crisis-dependent"}}
    assert ih.reading(sig, "H-a LW-S U") == "significant, crisis-dependent"
    assert ih.reading({"ell": 0.2, "ci_low": -0.1, "ci_high": 0.5, "crisis_share_of_estimate": 0.1,
                       "tiers": {"significant": False}}, "H-b ell LW U") is None
    v = {"delta": -0.01, "ci_low": -0.04, "ci_high": 0.02, "crisis_share_of_estimate": 0.2,
         "tiers": {"significant": False}}
    assert ih.reading(v, "H-a LW-S U") == "uninformative (low precision)"
    v.update(ci_low=-0.02)
    assert ih.reading(v, "H-a LW-S U") == "smaller than predicted"
    v.update(crisis_share_of_estimate=0.8)
    assert ih.reading(v, "H-a LW-S U") == "crisis-dominated (A6 cap)"
