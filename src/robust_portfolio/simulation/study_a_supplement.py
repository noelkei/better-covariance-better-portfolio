"""Supplementary Study A designs, added after SF (tag sf-2026-11-14) following
an approach review. Descriptive; not part of the frozen
Study A run and not covered by protocol 1.0's prespecified gates.

Three designs, all on stream 34 (smoke: stream 35), reusing the Study A
estimators, constraint sets, matched-constraint oracles and metrics:

1. Rotation. A3R/A5R: Sigma -> Q Sigma Q' with Q Haar on the orthogonal
   complement of the budget vector (Q 1 = 1), so the U problem
   min w'QSigmaQ'w s.t. 1'w = 1 is the same problem in rotated coordinates.
   A3H/A5H: Q unrestricted Haar on O(p), as literally requested; there the
   budget vector becomes Q'1 in the original coordinates, which changes the
   GMV problem for every estimator. Rotated draws are the base draws times Q',
   so every rotated replication is paired with its unrotated replication.
   S, LW, QIS and ORC are rotation-equivariant, so under A3R their U decision
   loss equals the unrotated one draw by draw; SPEC (diagonal / correlation
   based), EW and the long-only sets are not.
2. A6, dynamic volatility: z_t ~ N(0, Sigma_A3) iid, r_t = sqrt(h_t) z_t,
   h_t = omega + alpha e_{t-1}^2 h_{t-1} + beta h_{t-1}, e_t = z_t'w_m / sd_m,
   w_m equal weights (market proxy), omega = 1 - alpha - beta so E h = 1 and
   E r r' = Sigma. Train on n consecutive rows after a burn-in, evaluate on the
   next 21 rows. A6-0 (h = 1, same z) is the iid control.
3. A3 at p = 200 (dimension bridge to B2), n in {126, 252, 504}; n = 126 has
   n - 1 < p, so S is 'not defined' and the cell runs LW, SPEC, QIS, EW only,
   exactly as the Study A p > n cell.
"""

import numpy as np
from scipy import stats

from ..metrics import kappa
from ..optimization.allocation import equal_weight
from .population import _DRAW_SEED, Population, draw_sample
from .study_a import CONSTRAINTS, METHODS, _estimate, _solve
from .study_a_summary import CORE, _mcse, _mean, _ratio_of_means

SUPPLEMENT_STREAM = 34
SMOKE_STREAM = 35
ROTATION_SEED = 20261114
A6_SETTING_ID = 6
GARCH_ALPHA, GARCH_BETA = 0.08, 0.90
BURN_IN = 1000
HORIZON = 21
PN_METHODS = ("LW", "SPEC", "QIS", "EW")      # Study A p > n cell


# ---------------------------------------------------------------- rotation
def haar_orthogonal(p, seed=ROTATION_SEED, fix_ones=True):
    """Haar-random orthogonal Q (fixed seed). fix_ones=True: Haar on the
    stabiliser of the budget vector, Q 1 = 1 (Haar O(p-1) acting on 1-perp)."""
    rng = np.random.default_rng(np.random.SeedSequence(seed, spawn_key=(p, int(fix_ones))))
    if not fix_ones:
        return stats.ortho_group.rvs(p, random_state=rng)
    basis, _ = np.linalg.qr(np.column_stack([np.ones(p), rng.standard_normal((p, p - 1))]))
    basis[:, 0] = np.ones(p) / np.sqrt(p)                 # exact first column (sign fixed)
    inner = stats.ortho_group.rvs(p - 1, random_state=rng)
    block = np.eye(p)
    block[1:, 1:] = inner
    return basis @ block @ basis.T


def rotate_population(population, q, label):
    cov = q @ population.covariance @ q.T
    return Population(label, (cov + cov.T) / 2, population.degrees_of_freedom)


# ---------------------------------------------------------------- evaluation
def evaluate_sample(x, sigma, orc, methods=METHODS, with_weights=False):
    """Body of study_a.run_replication on a given draw x (identical arithmetic;
    tested against run_replication). Adds the EW-portfolio forecast of each
    estimator ('ew_pred', the Study B 'EWforecast' analogue)."""
    n, p = x.shape
    m, k = len(METHODS), len(CONSTRAINTS)
    out = {key: np.full((m, k), np.nan) for key in ("true_var", "dl", "pred_var", "l1", "enh")}
    out.update(frob=np.full(m, np.nan), mvl=np.full(m, np.nan), fail=np.zeros((m, k), bool),
               sc_pred=np.nan, ew_pred=np.full(m, np.nan))
    weights = np.full((m, k, p), np.nan)
    s_sigma_inv = np.linalg.inv(sigma)
    norm_sigma = np.linalg.norm(sigma)
    w_ew = equal_weight(p)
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
            out["frob"][i] = np.linalg.norm(h - sigma) / norm_sigma
            out["ew_pred"][i] = float(w_ew @ h @ w_ew)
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
                w = w_ew if h is None else _solve(h, c, p)
            except Exception:
                out["fail"][i, j] = True
                continue
            weights[i, j] = w
            tv = float(w @ sigma @ w)
            out["true_var"][i, j] = tv
            out["dl"][i, j] = tv / orc.variance[c] - 1.0
            out["l1"][i, j] = float(np.abs(w - orc.weights[c]).sum())
            out["enh"][i, j] = 1.0 / float(w @ w)
            if h is not None:
                out["pred_var"][i, j] = float(w @ h @ w)
            if name == "S" and c == "U":
                out["sc_pred"] = kappa(n, p) * float(w @ h @ w)
    if with_weights:
        out["weights"] = weights
    return out


def rotation_replication(base, q, n, rep, stream, orc, methods=METHODS):
    """Paired rotated replication: the base draw (stream, base setting) times Q'.
    q=None gives the unrotated base replication."""
    x = draw_sample(base, n, rep, stream)
    if q is None:
        return evaluate_sample(x, base.covariance, orc, methods)
    sigma = q @ base.covariance @ q.T
    return evaluate_sample(x @ q.T, (sigma + sigma.T) / 2, orc, methods)


# ---------------------------------------------------------------- A6 (GARCH)
def a6_path(sigma, n, rep, stream, alpha=GARCH_ALPHA, beta=GARCH_BETA, burn=BURN_IN, horizon=HORIZON):
    """Training rows r_1..r_n, future rows r_{n+1..n+horizon}, h_{n+1} (known at
    n) and the mean of E[h_{n+k} | F_n], k = 1..horizon. alpha=beta=0 gives the
    iid control on the same z draws."""
    p = sigma.shape[0]
    rng = np.random.default_rng(np.random.SeedSequence(
        _DRAW_SEED, spawn_key=(stream, A6_SETTING_ID, p, n, rep)))
    total = burn + n + horizon
    z = rng.standard_normal((total, p)) @ np.linalg.cholesky(sigma).T
    w_m = np.full(p, 1.0 / p)
    e2 = (z @ w_m) ** 2 / float(w_m @ sigma @ w_m)
    omega = 1.0 - alpha - beta
    h = np.empty(total + 1)
    h[0] = 1.0                                        # start at the unconditional mean
    for t in range(total):
        h[t + 1] = omega + (alpha * e2[t] + beta) * h[t]
    r = np.sqrt(h[:total])[:, None] * z
    start = burn
    train = r[start:start + n]
    future = r[start + n:start + n + horizon]
    h_next = h[start + n]
    phi = alpha + beta
    hbar = float(np.mean(1.0 + phi ** np.arange(horizon) * (h_next - 1.0)))
    return train, future, float(h_next), hbar, h[start:start + n]


def a6_replication(population, n, rep, stream, orc, alpha=GARCH_ALPHA, beta=GARCH_BETA,
                   methods=METHODS):
    sigma = population.covariance
    x, fut, h_next, hbar, h_train = a6_path(sigma, n, rep, stream, alpha, beta)
    out = evaluate_sample(x, sigma, orc, methods, with_weights=True)
    w = out.pop("weights")
    out["rv"] = np.mean(np.einsum("tp,mkp->mkt", fut, w) ** 2, axis=2)   # realised 21-day variance
    w_ew = equal_weight(sigma.shape[0])
    out["rv_ew"] = float(np.mean((fut @ w_ew) ** 2))
    out["ew_true"] = float(w_ew @ sigma @ w_ew) * hbar      # conditional expected EW variance
    out["h_next"], out["hbar"], out["h_train_mean"] = h_next, hbar, float(h_train.mean())
    return out


def stack(records):
    return {key: np.array([r[key] for r in records]) for key in records[0]}


# ---------------------------------------------------------------- summaries
def pairwise_disagreement(a, constraint="U", loss="frob"):
    """Share of replications in which `loss` and DL order a pair of CORE
    estimators differently; ties count as agreement."""
    mi, c = METHODS.index, CONSTRAINTS.index(constraint)
    out = {}
    for i, x in enumerate(CORE):
        for y in CORE[i + 1:]:
            f = a[loss][:, mi(x)] - a[loss][:, mi(y)]
            d = a["dl"][:, mi(x), c] - a["dl"][:, mi(y), c]
            ok = ~(np.isnan(f) | np.isnan(d))
            out[f"{x}-{y}"] = float(np.mean(np.sign(f[ok]) * np.sign(d[ok]) < 0)) if ok.any() else float("nan")
    return out


def kendall_by_rep(a, constraint, loss, names=CORE):
    mi, c = METHODS.index, CONSTRAINTS.index(constraint)
    idx = [mi(m) for m in names]
    taus = []
    for r in range(a["dl"].shape[0]):
        f, d = a[loss][r, idx], a["dl"][r, idx, c]
        ok = ~(np.isnan(f) | np.isnan(d))
        if ok.sum() >= 3:
            taus.append(stats.kendalltau(f[ok], d[ok]).statistic)
    taus = np.array(taus, float)
    return {"kendall_tau_mean": _mean(taus), "mcse": _mcse(taus), "replications": int(len(taus))}


def rotation_extras(a):
    return {"disagreement_frob_dl": {c: pairwise_disagreement(a, c, "frob") for c in ("U", "C1")},
            "disagreement_mvl_dl": {c: pairwise_disagreement(a, c, "mvl") for c in ("U", "C1")},
            "tau_mvl_dl": {c: kendall_by_rep(a, c, "mvl") for c in ("U", "C1")},
            "tau_frob_dl_without_SPEC": {c: kendall_by_rep(a, c, "frob", ("S", "LW", "QIS"))
                                         for c in ("U", "C1")}}


def equivariance_check(base, rot):
    """Max |DL_rot - DL_base| over replications for S, LW, QIS, ORC (U), and the
    same for relative Frobenius error; SPEC and EW reported for contrast."""
    mi, u = METHODS.index, CONSTRAINTS.index("U")
    out = {}
    for m in ("S", "LW", "QIS", "ORC", "SPEC", "EW"):
        d = np.abs(rot["dl"][:, mi(m), u] - base["dl"][:, mi(m), u])
        f = np.abs(rot["frob"][:, mi(m)] - base["frob"][:, mi(m)])
        out[m] = {"max_abs_dl_diff_U": float(np.nanmax(d)) if np.isfinite(d).any() else float("nan"),
                  "max_abs_frob_diff": float(np.nanmax(f)) if np.isfinite(f).any() else float("nan")}
    return out


def _log_ratio_of_sums(num, den, boot=1000, seed=0):
    ok = ~(np.isnan(num) | np.isnan(den))
    num, den = num[ok], den[ok]
    if len(num) < 2:
        return float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(num), (boot, len(num)))
    reps = np.log(num[idx].sum(axis=1) / den[idx].sum(axis=1))
    return float(np.log(num.sum() / den.sum())), float(reps.std(ddof=1))


def a6_extras(a, seed=0):
    """Study B analogue ell = log(sum realised / sum forecast) over replications
    (one 21-day month each), pred / conditional expected variance, EW-forecast ell."""
    mi, ci = METHODS.index, CONSTRAINTS.index
    out = {"h_next_mean": _mean(a["h_next"]), "h_next_mcse": _mcse(a["h_next"]),
           "hbar_mean": _mean(a["hbar"]), "h_train_mean": _mean(a["h_train_mean"]),
           "ell_B": {}, "pred_over_conditional": {}, "ell_EWforecast": {}}
    for c in ("U", "C1"):
        out["ell_B"][c], out["pred_over_conditional"][c] = {}, {}
        for m in ("S", "LW", "SPEC", "QIS", "ORC", "SC"):
            if m == "SC":
                if c != "U":
                    continue
                pred, rv, tv = a["sc_pred"], a["rv"][:, mi("S"), ci("U")], a["true_var"][:, mi("S"), ci("U")]
            else:
                pred, rv, tv = (a["pred_var"][:, mi(m), ci(c)], a["rv"][:, mi(m), ci(c)],
                                a["true_var"][:, mi(m), ci(c)])
            ell, se = _log_ratio_of_sums(rv, pred, seed=seed)
            per_rep = np.log(rv / pred)
            out["ell_B"][c][m] = {"ell": ell, "bootstrap_se": se, "per_rep_log_mean": _mean(per_rep),
                                  "per_rep_log_sd": float(np.nanstd(per_rep, ddof=1))}
            rom, rse = _ratio_of_means(pred, tv * a["hbar"], seed=seed)
            out["pred_over_conditional"][c][m] = {"ratio_of_means": rom, "bootstrap_se": rse}
    for m in ("S", "LW", "SPEC", "QIS"):
        ell, se = _log_ratio_of_sums(a["rv_ew"], a["ew_pred"][:, mi(m)], seed=seed)
        out["ell_EWforecast"][m] = {"ell": ell, "bootstrap_se": se}
    ell, se = _log_ratio_of_sums(a["rv_ew"], a["ew_true"], seed=seed)
    out["ell_EWforecast"]["truth"] = {"ell": ell, "bootstrap_se": se}
    return out
