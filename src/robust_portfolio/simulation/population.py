"""Population covariance and paired development draw identities for Study A."""

from dataclasses import dataclass
from numbers import Integral

import numpy as np
from numpy.typing import NDArray


_STRUCTURE_SEED = 1729
_DRAW_SEED = 20260920
_DEVELOPMENT_STREAM = 11
_SETTING_ID = {"A1": 1, "A2": 2, "A3": 3, "A4": 4, "A5": 5}


@dataclass(frozen=True)
class Population:
    setting: str
    covariance: NDArray[np.float64]
    degrees_of_freedom: int | None = None


def _integer(value, minimum):
    if isinstance(value, bool) or not isinstance(value, Integral) or value < minimum:
        raise ValueError(f"expected an integer >= {minimum}")
    return int(value)


def make_population(setting: str, p: int) -> Population:
    """Fix structure by dimension and structural family, independently of n."""
    p = _integer(p, 2)
    if setting == "A1":
        return Population(setting, np.eye(p))
    if setting not in _SETTING_ID or setting == "A5":
        raise ValueError(f"unknown Study A setting: {setting} (A5 is built by study_a.make_a5_population)")
    family = 2 if setting == "A2" else 3
    rng = np.random.default_rng(np.random.SeedSequence(_STRUCTURE_SEED, spawn_key=(family, p)))
    if setting == "A2":
        q, r = np.linalg.qr(rng.standard_normal((p, 2)), mode="reduced")
        q *= np.where(np.diag(r) < 0, -1, 1)
        factors = q * np.sqrt([5., 2.])
        residual = np.ones(p)
    else:
        b = rng.standard_normal((p, 3)) / np.sqrt(3.)
        factors = b * np.sqrt([1., .5, .25])
        residual = np.linspace(.2, 1., p)
    covariance = factors @ factors.T + np.diag(residual)
    covariance /= np.diag(covariance).mean()
    return Population(setting, covariance, 5 if setting == "A4" else None)


STUDY_T_STREAM = 21


def draw_development_sample(population: Population, n: int, replication: int) -> NDArray[np.float64]:
    """Generate one ordered draw; pass the same array to every method in its cell."""
    return draw_sample(population, n, replication, _DEVELOPMENT_STREAM)


def draw_sample(population: Population, n: int, replication: int, stream: int) -> NDArray[np.float64]:
    """Ordered draw from a named stream (11 development, 21 Study T)."""
    n, replication = _integer(n, 2), _integer(replication, 0)
    p = population.covariance.shape[0]
    key = (stream, _SETTING_ID[population.setting], p, n, replication)
    rng = np.random.default_rng(np.random.SeedSequence(_DRAW_SEED, spawn_key=key))
    gaussian = rng.standard_normal((n, p)) @ np.linalg.cholesky(population.covariance).T
    nu = population.degrees_of_freedom
    if nu is None:
        return gaussian
    radial = np.sqrt((nu - 2.) / rng.chisquare(nu, size=n))
    return gaussian * radial[:, None]
