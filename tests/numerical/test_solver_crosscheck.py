"""OSQP (used by constrained_gmv) against CLARABEL, an interior-point
solver, on long-only and capped GMV problems with B2-like heterogeneous scales."""

import cvxpy as cp
import numpy as np
import pytest

from robust_portfolio.covariance.ledoit_wolf import ledoit_wolf_covariance
from robust_portfolio.optimization.allocation import constrained_gmv


def _clarabel(h, cap):
    n = h.shape[0]
    w = cp.Variable(n)
    cons = [cp.sum(w) == 1, w >= 0] + ([w <= cap] if cap is not None else [])
    cp.Problem(cp.Minimize(cp.quad_form(w, cp.psd_wrap(h))), cons).solve(solver=cp.CLARABEL)
    return np.asarray(w.value)


@pytest.mark.parametrize("p,n,cap_factor", [(49, 252, None), (200, 252, None), (200, 252, 2.0)])
def test_osqp_matches_clarabel(p, n, cap_factor):
    rng = np.random.default_rng(p + n)
    scales = np.exp(rng.uniform(np.log(0.002), np.log(0.05), p))     # variance ratio ~ 600
    beta = rng.uniform(0, 1.2, p)
    x = (rng.standard_normal((n, 1)) * 0.01 @ beta[None, :] + rng.standard_normal((n, p))) * scales
    h = ledoit_wolf_covariance(x).covariance
    h = (h + h.T) / 2
    cap = None if cap_factor is None else cap_factor / p
    res = constrained_gmv(h, upper=cap)
    assert res.weights is not None
    ref = _clarabel(h / np.diag(h).mean(), cap)
    v_osqp, v_ref = res.weights @ h @ res.weights, ref @ h @ ref
    assert v_osqp == pytest.approx(v_ref, rel=1e-6)
    assert np.max(np.abs(res.weights - ref)) < 1e-4
