"""Ordered equal-weight and constrained minimum-variance allocations."""

from dataclasses import dataclass
from numbers import Integral

import cvxpy as cp
import numpy as np
from numpy.typing import ArrayLike, NDArray
import osqp


_MATRIX_TOL = 1e-10
_CHECK_TOL = 1e-7
_OSQP_SETTINGS = dict(eps_abs=1e-9, eps_rel=1e-9, max_iter=20_000, polishing=True)


@dataclass(frozen=True)
class GMVResult:
    weights: NDArray[np.float64] | None
    status: str
    solver_status: str | None
    variance: float | None
    objective_scale: float
    scaled_min_eigenvalue: float
    primal_residual: float | None = None
    stationarity_residual: float | None = None
    complementarity_residual: float | None = None
    dual_violation: float | None = None
    iterations: int | None = None
    solve_time: float | None = None
    message: str | None = None
    lower_dual: NDArray[np.float64] | None = None   # duals of w >= 0, scaled objective
    budget_dual: float | None = None
    solver: str = "OSQP"
    solver_version: str = osqp.__version__
    frontend_version: str = cp.__version__
    solver_settings: tuple = tuple(_OSQP_SETTINGS.items())


def equal_weight(n_assets: int) -> NDArray[np.float64]:
    """Return one weight per input asset, in the caller's asset order."""
    if isinstance(n_assets, bool) or not isinstance(n_assets, Integral) or n_assets < 1:
        raise ValueError("n_assets must be a positive integer")
    return np.full(n_assets, 1.0 / n_assets)


def constrained_gmv(
    covariance: ArrayLike, *, upper: ArrayLike | None = None
) -> GMVResult:
    """Minimize variance with nonnegative weights summing to one.

    Pass upper=2/p for C2; None is C1. A scalar cap broadcasts to all assets;
    a vector is interpreted in covariance order. No output clipping or fallback.
    Invalid inputs raise; a numerical failure returns a result without weights.
    """
    matrix = np.asarray(covariance, dtype=np.float64)
    if (matrix.ndim != 2 or matrix.shape[0] < 2
            or matrix.shape[0] != matrix.shape[1] or not np.isfinite(matrix).all()):
        raise ValueError("covariance must be a finite square matrix with at least two assets")
    # Require exact symmetry at this boundary rather than choosing a triangle.
    if not np.array_equal(matrix, matrix.T):
        raise ValueError("covariance must be symmetric; no implicit symmetrization")
    n = matrix.shape[0]
    cap = None if upper is None else np.asarray(upper, dtype=np.float64)
    if cap is not None:
        if cap.ndim == 0:
            cap = np.full(n, float(cap))
        if cap.shape != (n,) or not np.isfinite(cap).all() or np.any(cap < 0):
            raise ValueError("upper must be a finite nonnegative scalar or ordered vector")
        # A bound above 1 is redundant given the long-only budget.
        if float(np.minimum(cap, 1.0).sum()) < 1.0 - 4 * np.finfo(float).eps:
            raise ValueError("infeasible upper bounds: sum below one")

    scale = float(np.diag(matrix).mean())
    if not np.any(matrix):
        # The objective is identically zero. Solve the original feasibility
        # problem and verify its residuals like any other non-unique optimum.
        scale = 1.0
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError("nonzero covariance must have positive finite mean diagonal")
    with np.errstate(over="ignore", invalid="ignore"):
        scaled = matrix / scale
    if not np.isfinite(scaled).all():
        raise ValueError("covariance is not finite after objective scaling")
    eigenvalues = np.linalg.eigvalsh(scaled)
    smallest = float(eigenvalues[0])
    if smallest < -_MATRIX_TOL * max(1.0, float(eigenvalues[-1])):
        raise ValueError("covariance is materially indefinite")
    # Report the original eigenvalue, including roundoff negatives; neither
    # this annotation nor the solver scales/repairs the input's spectrum.
    w = cp.Variable(n)
    budget = cp.sum(w) == 1
    lower = w >= 0
    limits = [budget, lower]
    if cap is not None:
        limits.append(w <= cap)
    problem = cp.Problem(cp.Minimize(cp.quad_form(w, cp.psd_wrap(scaled))), limits)
    try:
        problem.solve(solver=cp.OSQP, warm_start=False, **_OSQP_SETTINGS)
    except cp.error.SolverError as error:
        return GMVResult(None, "solver_error", problem.status, None, scale, smallest,
                         message=str(error))
    stats = problem.solver_stats
    details = dict(iterations=stats.num_iters, solve_time=stats.solve_time)
    if problem.status != cp.OPTIMAL or w.value is None:
        return GMVResult(None, "solver_not_optimal", problem.status, None, scale, smallest,
                         **details)
    if any(c.dual_value is None for c in limits):
        return GMVResult(None, "missing_duals", problem.status, None, scale, smallest,
                         **details)
    vector = np.asarray(w.value, dtype=np.float64)
    lo_dual = np.asarray(lower.dual_value)
    hi_dual = np.zeros(n) if cap is None else np.asarray(limits[-1].dual_value)
    stationarity = 2 * (scaled @ vector) + budget.dual_value - lo_dual + hi_dual
    primal = max(abs(float(vector.sum()) - 1.0), -float(vector.min()), 0.0)
    complementary = float(np.max(np.abs(lo_dual * vector)))
    if cap is not None:
        primal = max(primal, float(np.max(vector - cap)))
        complementary = max(complementary, float(np.max(np.abs(hi_dual * (cap - vector)))))
    diagnostics = dict(
        primal_residual=primal,
        stationarity_residual=float(np.max(np.abs(stationarity))),
        complementarity_residual=complementary,
        dual_violation=max(0.0, -float(lo_dual.min()), -float(hi_dual.min())),
    )
    with np.errstate(over="ignore", invalid="ignore"):
        variance = float(vector @ matrix @ vector)
    if (not np.isfinite(vector).all() or not np.isfinite(variance)
            or not np.isfinite(list(diagnostics.values())).all()
            or max(diagnostics.values()) > _CHECK_TOL
            or variance / scale < -_MATRIX_TOL):
        return GMVResult(None, "invalid_solution", problem.status, None, scale, smallest,
                         **details, **diagnostics)
    return GMVResult(vector, "optimal", problem.status, variance, scale, smallest,
                     **details, **diagnostics, lower_dual=lo_dual.copy(),
                     budget_dual=float(budget.dual_value))
