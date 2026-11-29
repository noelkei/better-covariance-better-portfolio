"""Fixture test for Study A summaries."""

import numpy as np
import pytest

from robust_portfolio.simulation.study_a import CONSTRAINTS, METHODS
from robust_portfolio.simulation.study_a_summary import summarize_cell


def test_summarize_cell_on_three_replications():
    R, m, k = 3, len(METHODS), len(CONSTRAINTS)
    rng = np.random.default_rng(0)
    a = {key: rng.uniform(0.1, 1.0, (R, m, k)) for key in ("true_var", "dl", "pred_var", "l1", "enh")}
    a["frob"] = rng.uniform(0.1, 1.0, (R, m))
    a["mvl"] = rng.uniform(0.1, 1.0, (R, m))
    a["fail"] = np.zeros((R, m, k), bool)
    a["sc_pred"] = rng.uniform(0.1, 1.0, R)
    # Replication 0: Frobenius and DL rankings identical -> tau = 1.
    idx = [METHODS.index(x) for x in ("S", "LW", "SPEC", "QIS")]
    a["frob"][0, idx] = [1, 2, 3, 4]
    a["dl"][0, idx, CONSTRAINTS.index("U")] = [10, 20, 30, 40]
    out = summarize_cell(a)
    s = out["methods"]["S"]["U"]
    x = a["dl"][:, METHODS.index("S"), 0]
    assert s["dl_mean"] == pytest.approx(x.mean())
    assert s["dl_mcse"] == pytest.approx(x.std(ddof=1) / np.sqrt(3))
    d = a["dl"][:, METHODS.index("QIS"), 0] - a["dl"][:, METHODS.index("LW"), 0]
    assert out["paired_vs_LW"]["QIS"]["U"]["mean"] == pytest.approx(d.mean())
    assert out["rank_agreement"]["U"]["share_perfect"] >= 1 / 3
    means = a["dl"][:, idx, :].mean(axis=0)
    ratio = np.ptp(means[:, 1]) / np.ptp(means[:, 0])
    assert out["attenuation"]["C1_over_U"]["ratio"] == pytest.approx(ratio)
    sc = out["r5"]["SC"]
    assert sc["ratio_of_means"] == pytest.approx(a["sc_pred"].mean() / a["true_var"][:, METHODS.index("S"), 0].mean())
