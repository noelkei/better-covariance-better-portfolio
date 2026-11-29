"""Study T: exact finite-sample GMV theory checks (protocol 1.0, Study T).

T1 E[w'Sigma w]/sigma2 = (n-2)/(n-p-1); T2 E[w'S_{n-1}w]/sigma2 = (n-p)/(n-1);
T3 Cov(w) = sigma2 Q/(n-p-1); T4 El Karoui (2013) elliptical limits;
T5 Jagannathan-Ma identity for the long-only solution.
"""

import numpy as np
from scipy import integrate, optimize, stats

from ..metrics import gmv_variance
from ..optimization.allocation import constrained_gmv
from ..optimization.budget import budget_gmv
from .population import STUDY_T_STREAM, draw_sample


def theory_t1(n, p):
    return (n - 2) / (n - p - 1)


def theory_t2(n, p):
    return (n - p) / (n - 1)


def theory_weight_covariance(sigma, n):
    p = sigma.shape[0]
    inv = np.linalg.inv(sigma)
    s2 = gmv_variance(sigma)
    one = np.ones(p)
    q = inv - np.outer(inv @ one, inv @ one) * s2
    return s2 * q / (n - p - 1)


def sample_gmv_draws(population, n, reps, stream=STUDY_T_STREAM):
    """Weights, realised ratios R1 and in-sample ratios R2 for the plug-in GMV."""
    sigma = population.covariance
    s2 = gmv_variance(sigma)
    p = sigma.shape[0]
    w = np.empty((reps, p))
    r1, r2 = np.empty(reps), np.empty(reps)
    for r in range(reps):
        x = draw_sample(population, n, r, stream)
        s = np.cov(x, rowvar=False, ddof=1)
        wr = budget_gmv((s + s.T) / 2)
        w[r] = wr
        r1[r] = wr @ sigma @ wr / s2
        r2[r] = wr @ s @ wr / s2
    return w, r1, r2


def mean_check(values, theory, k=3.0):
    mean = float(values.mean())
    mcse = float(values.std(ddof=1) / np.sqrt(len(values)))
    return {"mc_mean": mean, "mcse": mcse, "theory": float(theory),
            "z": (mean - theory) / mcse, "pass": abs(mean - theory) <= k * mcse}


def weight_covariance_check(w, theory, boot=200, seed=0, k=3.0):
    """Relative Frobenius error of the MC weight covariance against theory, compared
    with its Monte Carlo noise level from a nonparametric bootstrap over replications:
    pass if err <= mean(err*) + k sd(err*), err* = ||C* - C_mc|| / ||C_theory||."""
    c = np.cov(w, rowvar=False)
    norm = np.linalg.norm(theory)
    err = float(np.linalg.norm(c - theory) / norm)
    rng = np.random.default_rng(seed)
    reps = len(w)
    noise = np.array([np.linalg.norm(np.cov(w[rng.integers(0, reps, reps)], rowvar=False) - c) / norm
                      for _ in range(boot)])
    limit = float(noise.mean() + k * noise.std(ddof=1))
    return {"relative_frobenius_error": err, "bootstrap_noise_mean": float(noise.mean()),
            "bootstrap_noise_sd": float(noise.std(ddof=1)), "limit": limit, "pass": err <= limit}


def elkaroui_elliptical_limits(rho, nu=None):
    """El Karoui (tech. report 784, Thm 3.1 eqs. 4-5, Thm 4.1): with tau = lambda^2 ~ G,
    s solves E[1/(1+rho tau s)] = 1 - rho; xi = 1/(1/s^2 - rho E[tau^2/(1+tau rho s)^2]).
    Realised/oracle -> xi/s^2; in-sample/oracle -> 1/s. Gaussian (nu None): 1/(1-rho), 1-rho.
    For the project's t(nu) draws tau = (nu - 2)/X with X ~ chi2(nu), so E tau = 1;
    expectations integrate over X, where the integrands are bounded."""
    def expect(f):
        if nu is None:                  # Gaussian: tau = 1 almost surely
            return f(1.0)
        return integrate.quad(lambda x: f((nu - 2.0) / x) * stats.chi2.pdf(x, nu), 0, np.inf,
                              limit=400, epsabs=1e-13, epsrel=1e-12)[0]
    g = lambda s: expect(lambda t: 1.0 / (1.0 + rho * t * s)) - (1.0 - rho)
    s = optimize.brentq(g, 1e-9, 1e6, xtol=1e-14)
    xi = 1.0 / (1.0 / s ** 2 - rho * expect(lambda t: t ** 2 / (1.0 + t * rho * s) ** 2))
    return {"s": s, "xi": xi, "realised_over_oracle": xi / s ** 2, "insample_over_oracle": 1.0 / s}


def jagannathan_ma_check(sample_cov):
    """Jagannathan and Ma (2003): the C1 solution equals the budget-only GMV of
    S~ = S - (l 1' + 1 l'), with l the solver's duals of w >= 0 converted to the
    unscaled objective w'Sw (stationarity 2 S w + nu 1 - lam = 0, l = lam / 2).
    Uses the solver's own duals, so the check is not circular."""
    res = constrained_gmv(sample_cov)
    if res.weights is None:
        return {"status": res.status}
    lam = res.lower_dual * res.objective_scale / 2.0
    one = np.ones(len(res.weights))
    modified = sample_cov - (np.outer(lam, one) + np.outer(one, lam))
    x = np.linalg.solve(modified, one)
    w_jm = x / x.sum()
    return {"status": "optimal", "max_abs_weight_diff": float(np.max(np.abs(w_jm - res.weights))),
            "active_bounds": int(np.sum(res.weights < 1e-7)), "min_dual": float(lam.min())}
