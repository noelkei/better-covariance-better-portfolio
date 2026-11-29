"""Study A (protocol 1.0, ADEMP): paired known-truth comparison of covariance
estimators in GMV decisions, with SC and R5 calibration (amendment A3).

Every method receives the same draw in each replication. Only the oracle
weights and the evaluation use the population covariance (ORC uses it by
definition and is reported as a benchmark, never a strategy).
"""

from dataclasses import dataclass

import numpy as np

from ..covariance.ledoit_wolf import ledoit_wolf_covariance
from ..covariance.oracle import rotation_equivariant_oracle
from ..covariance.qis import qis_covariance
from ..covariance.sample import fit_sample_covariance
from ..covariance.spectral import spectral_covariance
from ..metrics import kappa
from ..optimization.allocation import constrained_gmv, equal_weight
from ..optimization.budget import budget_gmv
from .population import Population, draw_sample

METHODS = ("S", "LW", "SPEC", "QIS", "ORC", "EW")
CONSTRAINTS = ("U", "C1", "C2")
STAGE_STREAMS = {"smoke": 31, "pilot": 32, "scientific": 33}


def make_a5_population(panel_returns):
    """A5: sample covariance (divisor n) of the 1971-03-12..1989-12-29 French
    49-industry daily returns, normalized to mean diagonal 1 (as A2/A3)."""
    x = np.asarray(panel_returns, float)
    xc = x - x.mean(axis=0)
    cov = xc.T @ xc / len(x)
    cov = (cov + cov.T) / 2
    return Population("A5", cov / np.diag(cov).mean())


@dataclass
class Oracles:
    weights: dict          # constraint -> oracle weights
    variance: dict         # constraint -> oracle variance


def oracles(sigma):
    p = sigma.shape[0]
    w = {"U": budget_gmv(sigma)}
    for k, upper in (("C1", None), ("C2", 2.0 / p)):
        res = constrained_gmv(sigma, upper=upper)
        if res.weights is None:
            raise RuntimeError(f"oracle {k} failed: {res.status}")
        w[k] = res.weights
    return Oracles(w, {k: float(v @ sigma @ v) for k, v in w.items()})


def _estimate(name, x, sigma):
    if name == "S":
        return fit_sample_covariance(x).covariance
    if name == "LW":
        return ledoit_wolf_covariance(x).covariance
    if name == "SPEC":
        return spectral_covariance(x).covariance
    if name == "QIS":
        return qis_covariance(x).covariance
    if name == "ORC":
        return rotation_equivariant_oracle(x, sigma).covariance
    raise ValueError(name)


def _solve(h, constraint, p):
    h = (h + h.T) / 2
    if constraint == "U":
        return budget_gmv(h)
    res = constrained_gmv(h, upper=None if constraint == "C1" else 2.0 / p)
    if res.weights is None:
        raise RuntimeError(res.status)
    return res.weights


def run_replication(population, n, rep, stream, orc, methods=METHODS):
    """One paired replication. Returns float arrays indexed [method, constraint]
    plus per-method matrix losses; NaN marks a failure or 'not defined'."""
    sigma = population.covariance
    p = sigma.shape[0]
    x = draw_sample(population, n, rep, stream)
    m, k = len(METHODS), len(CONSTRAINTS)
    out = {key: np.full((m, k), np.nan) for key in ("true_var", "dl", "pred_var", "l1", "enh")}
    out.update(frob=np.full(m, np.nan), mvl=np.full(m, np.nan), fail=np.zeros((m, k), bool),
               sc_pred=np.nan)
    s_sigma_inv = np.linalg.inv(sigma)
    norm_sigma = np.linalg.norm(sigma)
    for i, name in enumerate(METHODS):
        if name not in methods:
            continue
        if name == "EW":
            h = None
        else:
            try:
                h = _estimate(name, x, sigma)
            except Exception:
                out["fail"][i, :] = True
                continue
            if name == "S" and n - 1 < p:          # singular S: matrix losses not defined
                continue
            out["frob"][i] = np.linalg.norm(h - sigma) / norm_sigma
            try:
                hinv = np.linalg.inv(h)
                out["mvl"][i] = (np.trace(hinv @ sigma @ hinv) / p / (np.trace(hinv) / p) ** 2
                                 - 1.0 / (np.trace(s_sigma_inv) / p))
            except np.linalg.LinAlgError:
                pass
        for j, c in enumerate(CONSTRAINTS):
            if name == "S" and n - 1 < p:          # sample estimate singular: not defined
                continue
            try:
                w = equal_weight(p) if h is None else _solve(h, c, p)
            except Exception:
                out["fail"][i, j] = True
                continue
            tv = float(w @ sigma @ w)
            out["true_var"][i, j] = tv
            out["dl"][i, j] = tv / orc.variance[c] - 1.0
            out["l1"][i, j] = float(np.abs(w - orc.weights[c]).sum())
            out["enh"][i, j] = 1.0 / float(w @ w)
            if h is not None:
                out["pred_var"][i, j] = float(w @ h @ w)
            if name == "S" and c == "U":
                out["sc_pred"] = kappa(n, p) * float(w @ h @ w)   # h = S with divisor n
    return out


def stack(records):
    """List of replication dicts -> dict of arrays with a leading replication axis."""
    return {key: np.array([r[key] for r in records]) for key in records[0]}
