"""Losses and calibration quantities shared by Studies T and A (docs/experimental_protocol.md)."""

import numpy as np


def portfolio_variance(weights, covariance):
    w = np.asarray(weights, dtype=np.float64)
    return float(w @ np.asarray(covariance, dtype=np.float64) @ w)


def decision_loss(weights, oracle_weights, population):
    """DL = w' Sigma w / w*' Sigma w* - 1 against the matched-constraint oracle."""
    return portfolio_variance(weights, population) / portfolio_variance(oracle_weights, population) - 1.0


def frobenius_loss(estimate, population):
    """Squared Frobenius distance divided by p."""
    d = np.asarray(estimate) - np.asarray(population)
    return float(np.sum(d * d) / d.shape[0])


def mv_loss(estimate, population):
    """Engle, Ledoit and Wolf (2019, Def. 1) minimum-variance loss:
    [tr(H^-1 S H^-1)/p] / [tr(H^-1)/p]^2 - 1 / [tr(S^-1)/p]."""
    h_inv = np.linalg.inv(np.asarray(estimate, dtype=np.float64))
    sigma = np.asarray(population, dtype=np.float64)
    p = sigma.shape[0]
    return float(np.trace(h_inv @ sigma @ h_inv) / p / (np.trace(h_inv) / p) ** 2
                 - 1.0 / (np.trace(np.linalg.inv(sigma)) / p))


def gmv_variance(population):
    """sigma2 = 1 / (1' Sigma^-1 1)."""
    x = np.linalg.solve(np.asarray(population, dtype=np.float64), np.ones(len(population)))
    return 1.0 / float(x.sum())


def kappa(n, p):
    """SC correction (amendment A3): E[w' Sigma w] / E[w' S_n w] for the sample
    GMV under iid Gaussian rows with unknown mean, S_n with divisor n; needs n >= p + 2."""
    if n < p + 2:
        raise ValueError("kappa requires n >= p + 2")
    return n * (n - 2) / ((n - p) * (n - p - 1))
