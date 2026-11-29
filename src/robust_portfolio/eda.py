"""Pre-modelling data audit and exploratory analysis (development data only).

Every statistic here is descriptive and is computed only on data that the
protocol allows before the empirical freeze (EF):

* B1: French 49 industries, development period 1971-03-12 .. 1989-12-29;
* B2: warm-up returns 2016-06-02 .. 2018-05-31 (503 rows).

The loaders truncate immediately after parsing and assert the window, so no
row after the development / warm-up end is held by any later computation. No
portfolio, strategy outcome or estimator comparison is computed in this module.
"""

from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy import stats
from scipy.cluster.hierarchy import leaves_list, linkage
from scipy.spatial.distance import squareform

B1_DEV = ("1971-03-12", "1989-12-29")
B2_WARMUP = ("2016-06-02", "2018-05-31")
B2_WARMUP_ROWS = 503
CRASH_1987 = ("1987-10-01", "1987-12-31")   # A4 item 4: development diagnostics exclude this window

ASSET_CLASS = {
    "equity_us_broad": "Equity", "equity_us_size_style": "Equity", "equity_sector_theme": "Equity",
    "equity_region": "Equity", "equity_country": "Equity",
    "bond_treasury": "Bonds", "bond_corporate": "Bonds", "bond_inflation": "Bonds", "bond_high_yield": "Bonds",
    "bond_international": "Bonds", "bond_muni": "Bonds", "bond_other": "Bonds",
    "real_estate_infra": "Real estate / infra",
    "precious_metals": "Commodities", "broad_commodities": "Commodities", "energy_commodities": "Commodities",
    "agriculture": "Commodities", "base_metals": "Commodities",
    "currencies": "Currencies", "crypto": "Crypto",
}
CLASS_ORDER = ("Equity", "Real estate / infra", "Bonds", "Commodities", "Currencies", "Crypto")


# --------------------------------------------------------------------------- holdout guards

class HoldoutViolation(ValueError):
    """A date outside the permitted development / warm-up window."""


def assert_within(dates: ArrayLike, start: str, end: str) -> None:
    """Raise HoldoutViolation unless every date lies in [start, end]."""
    dates = np.asarray(dates, dtype="datetime64[D]")
    if dates.size == 0:
        raise HoldoutViolation("empty date vector")
    lo, hi = np.datetime64(start, "D"), np.datetime64(end, "D")
    if dates.min() < lo or dates.max() > hi:
        raise HoldoutViolation(f"dates {dates.min()}..{dates.max()} leave the permitted window {lo}..{hi}")


def truncate(dates: ArrayLike, values: NDArray, start: str, end: str):
    """Rows with start <= date <= end, checked with :func:`assert_within`."""
    dates = np.asarray(dates, dtype="datetime64[D]")
    keep = (dates >= np.datetime64(start, "D")) & (dates <= np.datetime64(end, "D"))
    out_dates, out_values = dates[keep].copy(), np.asarray(values)[keep].copy()
    assert_within(out_dates, start, end)
    return out_dates, out_values


@dataclass(frozen=True)
class Panel:
    name: str
    dates: NDArray[np.datetime64]
    symbols: tuple[str, ...]
    returns: NDArray[np.float64]   # simple daily returns, decimals
    window: tuple[str, str]

    def __post_init__(self):
        assert_within(self.dates, *self.window)
        if self.returns.shape != (self.dates.size, len(self.symbols)) or not np.all(np.isfinite(self.returns)):
            raise ValueError(f"{self.name}: malformed panel")


def load_b1_development(zip_path) -> tuple[Panel, dict]:
    """B1 development panel plus a missing-value audit of rows up to the development end only."""
    from .data.french import FrenchPanel, complete_panel, first_complete_date, parse_french_daily
    full = parse_french_daily(zip_path)
    end = np.datetime64(B1_DEV[1], "D")
    upto = full.dates <= end
    head = FrenchPanel(full.dates[upto].copy(), full.names, full.returns[upto].copy(), full.header)
    del full                                     # nothing after the development end is kept
    assert head.dates.max() <= end
    missing_per_row = np.isnan(head.returns).any(axis=1)
    dev = complete_panel(head, *B1_DEV)          # raises on any missing value in the window
    audit = {
        "rows_up_to_development_end": int(head.dates.size),
        "first_row": str(head.dates[0]),
        "rows_with_missing_before_dev_start": int(missing_per_row[head.dates < np.datetime64(B1_DEV[0])].sum()),
        "missing_cells_in_development_window": int(np.isnan(dev.returns).sum()),
        "first_complete_date_within_rows_up_to_dev_end": str(first_complete_date(head)),
    }
    return Panel("B1", dev.dates, dev.names, dev.returns, B1_DEV), audit


def load_b2_warmup(npz_path, universe_sha256: str) -> Panel:
    from .data.b2_returns import load_b2_panel
    dates, symbols, returns = load_b2_panel(npz_path, universe_sha256)
    d, r = truncate(dates, returns, *B2_WARMUP)
    del dates, returns
    if d.size != B2_WARMUP_ROWS:
        raise HoldoutViolation(f"expected {B2_WARMUP_ROWS} warm-up returns, found {d.size}")
    return Panel("B2", d, tuple(symbols), r, B2_WARMUP)


def without_window(panel: Panel, start: str, end: str) -> NDArray:
    """Return rows of the panel outside [start, end] (for crisis-excluded sensitivities)."""
    drop = (panel.dates >= np.datetime64(start, "D")) & (panel.dates <= np.datetime64(end, "D"))
    return panel.returns[~drop]


# --------------------------------------------------------------------------- Q1 marginals and tails

def moments(x: NDArray) -> dict:
    """Column-wise sample skewness and excess kurtosis (biased moment estimators)."""
    return {"skewness": stats.skew(x, axis=0), "excess_kurtosis": stats.kurtosis(x, axis=0, fisher=True)}


def hill(x: ArrayLike, k: int) -> tuple[float, float]:
    """Hill (1975) tail-index estimate of |x| from the k largest values.

    alpha_hat = k / sum_{i<=k} log(X_(i) / X_(k+1)), X_(1) >= X_(2) >= ...;
    the returned standard error alpha_hat / sqrt(k) is the iid asymptotic one
    (it understates the uncertainty under volatility clustering).
    """
    a = np.sort(np.abs(np.asarray(x, float)))[::-1]
    if not 1 <= k < a.size or a[k] <= 0:
        raise ValueError("need 1 <= k < n and a positive threshold order statistic")
    alpha = k / float(np.sum(np.log(a[:k] / a[k])))
    return alpha, alpha / np.sqrt(k)


def hill_k(n: int, fraction: float) -> int:
    return max(int(np.floor(fraction * n)), 5)


def hill_reference(df: float, n: int, k: int, reps: int, rng: np.random.Generator) -> NDArray:
    """Sampling distribution of the same Hill rule on iid Student-t(df) samples of length n."""
    return np.array([hill(rng.standard_t(df, n), k)[0] for _ in range(reps)])


# --------------------------------------------------------------------------- Q2 serial dependence

def acf(x: ArrayLike, max_lag: int) -> NDArray:
    """Sample autocorrelation r_1..r_max_lag (divisor n, mean removed)."""
    x = np.asarray(x, float)
    x = x - x.mean()
    denom = float(x @ x)
    return np.array([float(x[:-h] @ x[h:]) / denom for h in range(1, max_lag + 1)])


def ljung_box(x: ArrayLike, lags: int) -> tuple[float, float]:
    n = len(x)
    r = acf(x, lags)
    q = n * (n + 2) * float(np.sum(r**2 / (n - np.arange(1, lags + 1))))
    return q, float(stats.chi2.sf(q, lags))


# --------------------------------------------------------------------------- Q3 / Q8 spectra

def correlation(x: NDArray) -> NDArray:
    c = np.corrcoef(np.asarray(x, float), rowvar=False)
    return (c + c.T) / 2


def mp_edge(p: int, n: int) -> float:
    """Marchenko-Pastur upper edge (1 + sqrt(q))^2 with the SPEC convention q = p / (n - 1)."""
    if p < 1 or n < 2:
        raise ValueError("need p >= 1 and n >= 2")
    return (1.0 + np.sqrt(p / (n - 1))) ** 2


def participation_ratio(eigenvalues: ArrayLike) -> float:
    lam = np.asarray(eigenvalues, float)
    return float(lam.sum() ** 2 / np.sum(lam**2))


def effective_rank(eigenvalues: ArrayLike) -> float:
    """Roy-Vetterli effective rank exp(Shannon entropy of the normalised spectrum)."""
    lam = np.clip(np.asarray(eigenvalues, float), 0.0, None)
    w = lam / lam.sum()
    w = w[w > 0]
    return float(np.exp(-np.sum(w * np.log(w))))


def corrected_participation_ratio(r: NDArray, n: int) -> float:
    """PR of a correlation matrix with the Gaussian first-order bias of tr(R_hat^2) removed.

    E r_ij^2 ~ rho_ij^2 + (1 - rho_ij^2)^2 / n, so tr(R^2) is estimated by
    tr(R_hat^2) - sum_{i != j} (1 - r_ij^2)^2 / n (plug-in). Heavy tails make
    the true bias larger, so this is a lower bound on the correction.
    """
    p = r.shape[0]
    off = ~np.eye(p, dtype=bool)
    tr2 = float(np.sum(r**2)) - float(np.sum((1 - r[off] ** 2) ** 2)) / n
    return p**2 / max(tr2, p)


def spectrum_summary(x: NDArray) -> dict:
    n, p = x.shape
    r = correlation(x)
    lam = np.linalg.eigvalsh(r)[::-1]
    edge = mp_edge(p, n)
    return {
        "p": p, "n": n, "q_effective": p / (n - 1), "mp_edge": edge,
        "eigenvalues": lam, "n_above_edge": int(np.sum(lam > edge)),
        "lambda1": float(lam[0]), "lambda1_share": float(lam[0] / p),
        "share_above_edge": float(lam[lam > edge].sum() / p),
        "mean_offdiag_corr": float((r.sum() - p) / (p * (p - 1))),
        "participation_ratio": participation_ratio(lam),
        "participation_ratio_bias_corrected": corrected_participation_ratio(r, n),
        "effective_rank": effective_rank(lam),
        "participation_ratio_inverse_spectrum": participation_ratio(1.0 / lam),
        "condition_number": float(lam[0] / lam[-1]),
        "mp_lower_edge": (1 - np.sqrt(p / (n - 1))) ** 2,
        "lambda_min": float(lam[-1]),
    }


def shift_gap(n: int, p: int) -> int:
    """Minimum circular lag between any two columns in :func:`circular_shift_null`."""
    if n < p:
        raise ValueError("circular-shift null needs n >= p")
    return n // p


def circular_shift_null(x: NDArray, reps: int, rng: np.random.Generator) -> NDArray:
    """Largest sample-correlation eigenvalue after circularly shifting the columns apart.

    Column j is shifted by g * pi(j), with g = n // p and pi a random permutation,
    so any two columns are at least g days apart (circularly). The shifts destroy
    contemporaneous cross-sectional dependence but keep each column's marginal
    distribution and its own serial dependence (volatility clustering); the result
    is an empirical noise edge for heavy-tailed, clustered data. Independent
    uniform shifts would not do this: with p(p-1)/2 pairs some columns would land
    within a day of each other and keep their true correlation. Cross-serial
    dependence at lags >= g remains (negligible for daily returns once g >= 2).
    """
    n, p = x.shape
    gap = shift_gap(n, p)
    out = np.empty(reps)
    idx = np.arange(n)
    cols = np.arange(p)[None, :]
    for b in range(reps):
        shifts = rng.permutation(p) * gap
        out[b] = np.linalg.eigvalsh(correlation(x[(idx[:, None] + shifts[None, :]) % n, cols]))[-1]
    return out


def iid_gaussian_lambda_max(n: int, p: int, reps: int, rng: np.random.Generator) -> NDArray:
    """Largest sample-correlation eigenvalue of iid Gaussian n x p data (finite-n reference for the MP edge)."""
    return np.array([np.linalg.eigvalsh(correlation(rng.standard_normal((n, p))))[-1] for _ in range(reps)])


def month_end_rows(dates: NDArray) -> NDArray:
    """Index of the last row of each calendar month."""
    months = dates.astype("datetime64[M]")
    return np.nonzero(np.r_[months[1:] != months[:-1], True])[0]


def rolling_spectra(panel: Panel, window: int) -> dict:
    """Correlation-spectrum statistics on trailing windows ending at each month-end."""
    ends = month_end_rows(panel.dates)
    ends = ends[ends >= window - 1]
    p = panel.returns.shape[1]
    edge = mp_edge(p, window)
    out = {"end_dates": panel.dates[ends], "lambda1_share": [], "mean_corr": [], "n_above_edge": [],
           "spectra": [], "participation_ratio": [], "edge": edge}
    for e in ends:
        r = correlation(panel.returns[e - window + 1:e + 1])
        lam = np.linalg.eigvalsh(r)[::-1]
        out["lambda1_share"].append(lam[0] / p)
        out["mean_corr"].append((r.sum() - p) / (p * (p - 1)))
        out["n_above_edge"].append(int(np.sum(lam > edge)))
        out["participation_ratio"].append(participation_ratio(lam))
        out["spectra"].append(lam)
    for key in ("lambda1_share", "mean_corr", "n_above_edge", "participation_ratio", "spectra"):
        out[key] = np.array(out[key])
    return out


# --------------------------------------------------------------------------- Q5 / Q6 structure

def annualized_vol(x: NDArray, days: int = 252) -> NDArray:
    return np.std(x, axis=0, ddof=1) * np.sqrt(days)


def family_order(symbols, families: dict, r: NDArray) -> NDArray:
    """Order by asset class, then family, then average-linkage clustering (1 - rho) within family."""
    fam = [families[s] for s in symbols]
    key_class = {c: i for i, c in enumerate(CLASS_ORDER)}
    fam_names = sorted(set(fam), key=lambda f: (key_class[ASSET_CLASS[f]], f))
    order = []
    for f in fam_names:
        idx = np.array([i for i, g in enumerate(fam) if g == f])
        if idx.size > 2:
            d = np.clip(1.0 - r[np.ix_(idx, idx)], 0.0, None)
            np.fill_diagonal(d, 0.0)
            idx = idx[leaves_list(linkage(squareform((d + d.T) / 2, checks=False), method="average"))]
        order.extend(idx.tolist())
    return np.array(order)


def family_average_correlation(r: NDArray, labels) -> tuple[list, NDArray]:
    """Mean correlation between families (diagonal: mean off-diagonal within family; NaN for singletons)."""
    labels = np.asarray(labels)
    names = list(dict.fromkeys(labels))
    m = np.full((len(names), len(names)), np.nan)
    for a, fa in enumerate(names):
        ia = labels == fa
        for b, fb in enumerate(names):
            ib = labels == fb
            block = r[np.ix_(ia, ib)]
            if a == b:
                k = int(ia.sum())
                if k > 1:
                    m[a, b] = (block.sum() - k) / (k * (k - 1))
            else:
                m[a, b] = block.mean()
    return names, m


def within_between(r: NDArray, labels) -> dict:
    labels = np.asarray(labels)
    same = labels[:, None] == labels[None, :]
    off = ~np.eye(len(labels), dtype=bool)
    return {"within_mean": float(r[same & off].mean()), "between_mean": float(r[~same].mean()),
            "within_pairs": int((same & off).sum() // 2), "between_pairs": int((~same).sum() // 2)}


def max_abs_offdiag(r: NDArray) -> tuple[float, tuple[int, int]]:
    a = np.abs(r - np.diag(np.diag(r)))
    i, j = np.unravel_index(int(np.argmax(a)), a.shape)
    return float(a[i, j]), (int(i), int(j))
