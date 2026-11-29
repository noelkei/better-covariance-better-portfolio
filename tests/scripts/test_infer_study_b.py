"""Fixture tests for scripts/infer_study_b.py: family composition,
tiers, crisis-and-echo masks, equivalence bounds and the write-once rule."""

import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
import infer_study_b as inf  # noqa: E402


def _run(tmp_path, drop=None, period="dev", panel="B1", nan_days=0):
    rng = np.random.default_rng(0)
    n = 1500
    dates = (np.datetime64("1986-01-02") + np.arange(n)).astype(str)
    arrays = {"hold_dates": dates}
    scale = {"S": 1.3, "LW": 1.0, "QIS": 1.0, "SPEC": 1.5, "LWZ": 1.0, "SC": 1.3}
    common = rng.standard_normal(n) * 0.01
    for m, s in scale.items():
        for c in ("U", "C1"):
            if m == "SC" and c != "U":
                continue
            r = s * common + 0.001 * rng.standard_normal(n)
            arrays[f"252|{m}-{c}|gross"] = r
            level = np.mean(r**2) * (0.6 if m != "SC" else 1.0)
            wiggle = 1 + 0.01 * np.sin(np.arange(n) / 50)      # non-constant, mean ~1, for the HAC secondary
            arrays[f"252|{m}-{c}|forecast"] = level * wiggle / wiggle.mean()
    arrays["252|EW|gross"] = common
    if nan_days:
        arrays["252|LW-U|gross"][:nan_days] = np.nan        # LW-U starts late (failed first decision)
    if drop:
        del arrays[drop]
    raw = tmp_path / "raw"
    raw.mkdir()
    np.savez(raw / "paths.npz", **arrays)
    run = tmp_path / "run"
    run.mkdir()
    man = {"run_id": "fixture", "period": period, "panel": panel, "windows": [252],
           "paths_npz": str(raw), "paths_npz_sha256": hashlib.sha256((raw / "paths.npz").read_bytes()).hexdigest()}
    (run / "outcomes.json").write_text(json.dumps({"manifest": man, "outcomes": {}}))
    return run


def test_families_tiers_and_bounds(tmp_path):
    res = inf.main(_run(tmp_path), secondary_bootstrap=False)
    fam1, fam2 = res["family_variance"], res["family_r5"]
    assert len(fam1) == 6 and set(fam2) == {"SC", "LW", "SPEC", "QIS"}
    spec = fam1["SPEC-LW U"]
    assert spec["delta"] > 0.5 and spec["tiers"]["label"] == "significant, robust"
    assert spec["equivalence_bound"] >= abs(spec["delta"])
    assert spec["robust_abs_scale"]["ci_low"] < spec["robust_abs_scale"]["delta_abs"] < spec["robust_abs_scale"]["ci_high"]
    # Under-predicting forecasts (0.6 x) give ell = -log 0.6 > 0; SC is calibrated by construction.
    assert fam2["LW"]["ell"] == pytest.approx(-np.log(0.6), abs=1e-9)   # sum of forecasts unchanged by wiggle
    assert fam2["SC"]["tiers"]["label"] == "not significant"
    # Dev crisis 1987-Q4 plus 252 sessions after it.
    assert res["days_excluded_crisis_only"] == 92 and res["days_excluded_crisis_echo"] == 92 + 252
    assert "transfer_checks_r6" not in res
    assert (tmp_path / "run" / "inference.json").exists()


def test_refuses_second_write(tmp_path):
    run = _run(tmp_path)
    inf.main(run, secondary_bootstrap=False)
    with pytest.raises(SystemExit, match="exists"):
        inf.main(run, secondary_bootstrap=False)


def test_missing_primary_pair_stops_instead_of_shrinking_holm(tmp_path):
    with pytest.raises(SystemExit, match="6 tests"):
        inf.main(_run(tmp_path, drop="252|QIS-C1|gross"), secondary_bootstrap=False)


def test_missing_r5_member_stops(tmp_path):
    with pytest.raises(SystemExit, match="4 tests"):
        inf.main(_run(tmp_path, drop="252|SC-U|forecast"), secondary_bootstrap=False)


def test_report_tables_render_the_fixed_layout(tmp_path):
    import report_study_b as rep
    res = inf.main(_run(tmp_path), secondary_bootstrap=False)
    lines = "\n".join(rep.inference_tables(res))
    assert "| SPEC-LW U |" in lines and "significant, robust" in lines
    assert "equivalence bound" in lines and "Family 2 (R5)" in lines
    assert lines.count("\n| ") >= 6 + 6 + 4


def test_wiring_companions_holm_and_bound(tmp_path):
    """Mutation check: companion masks, Holm and the 90% bound are wired as A6 says."""
    from scipy import stats
    from robust_portfolio.inference import holm
    res = inf.main(_run(tmp_path), secondary_bootstrap=False)
    fam1, fam2 = res["family_variance"], res["family_r5"]
    n = 1500
    for v in fam1.values():
        assert v["crisis_echo_excluded"]["days"] == n - 92 - 252
        crit = stats.t.ppf(0.95, 4)
        assert v["equivalence_bound"] == pytest.approx(abs(v["delta"]) + crit * v["se"])
    for v in fam2.values():
        assert v["crisis_echo_excluded"]["days"] == n - 92 - 252
    for fam in (fam1, fam2):
        adj = holm({k: v["p_ewc"] for k, v in fam.items()})
        assert all(fam[k]["p_holm"] == pytest.approx(adj[k]) for k in fam)
        assert any(fam[k]["p_holm"] > fam[k]["p_ewc"] for k in fam)


def test_eval_r6_checks_and_nan_days(tmp_path):
    res = inf.main(_run(tmp_path, period="eval", nan_days=30), require_ef=False)
    checks = res["transfer_checks_r6"]
    assert set(checks) >= {"LW-S U", "SPEC-LW C1", "ell SC U"}
    assert checks["SPEC-LW U"]["same_sign"] and "prediction_inside_95ci" in checks["SPEC-LW U"]
    assert res["family_variance"]["LW-S U"]["days"] == 1500 - 30
    assert res["manifest"]["secondary_bootstrap"] is True


def test_eval_requires_full_single_inference(tmp_path):
    with pytest.raises(SystemExit, match="once"):
        inf.main(_run(tmp_path, period="eval"), secondary_bootstrap=False, require_ef=False)
