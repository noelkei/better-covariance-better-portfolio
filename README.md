# Does a better covariance estimate give a better portfolio?

Not necessarily. Covariance estimators are ranked by how close they come to
the true matrix, but an investor bears the risk of the portfolio the matrix
selects and relies on the risk it forecasts for that portfolio. Comparing
sample, shrinkage and spectral estimators for global minimum-variance (GMV)
portfolios, in simulation and on historical data from 1928 to 2026, we find
that matrix accuracy and portfolio risk can rank estimators differently, and
that in the industry data, as in a simulated population whose budget vector
is aligned with the market factor, every estimator under-predicts the risk
of the portfolio it selects.

Noel Pedrosa, independent research project, September–November 2026.

- **Two-page summary**: [`reports/summary/summary.pdf`](reports/summary/summary.pdf)
- **Full report** (35 pages): [`reports/paper/main.pdf`](reports/paper/main.pdf)

![Calibration of each estimator's own risk forecast in the industry data](reports/runs/study_b/2026-11-14-b1-eval/figure_study_b_calibration.png)

*49 US industry portfolios, 1990–2024, budget constraint: ℓ is the log
ratio of realised to forecast variance of the selected portfolio, the
aggregate statistic of a risk-model bias test (ℓ > 0: risk under-predicted). Every estimator under-predicts; an exact
finite-sample correction of the sample forecast (SC) reduces the bias but
does not remove it.*

## What is compared

Four estimators of the covariance matrix (the sample covariance S,
Ledoit–Wolf linear shrinkage LW, quadratic-inverse nonlinear shrinkage QIS,
and a simple spectral clipping rule SPEC) are judged on three separate
criteria:

- **matrix loss**, the distance to the true covariance;
- **decision loss**, the excess true variance of the selected portfolio over
  the population GMV portfolio under the same constraints (budget only, or
  long-only);
- **calibration**, how the risk forecast attached to the selected portfolio
  compares with its true or realised risk.

## Design

- **Exact theory (Study T).** The simulator reproduces exact finite-sample
  results for the sample GMV portfolio: all 30 moment checks and both identity
  checks pass.
- **Simulation with known truth (Study A).** Five populations, p = 49,
  windows of 63 to 504 days, 2,000 paired replications per cell, plus
  supplementary designs.
- **Historical walk-forward studies**, monthly rebalancing, each evaluated
  once after the method, data and inference were fixed:
  - B1: 49 US industry portfolios, 1990–2024;
  - B2: 198 exchange-traded products listed in the US in November 2026
    plus bitcoin and ether (p = 200), 2018–2026;
  - H: a holdout of B1 on the same industry file in 1928–1971, specified
    after the B results and before any return or portfolio statistic on
    those years was computed.
- **Inference.** Autocorrelation-robust fixed-b (EWC) t-tests with Holm
  adjustment within prespecified families, plus checks that repeat each test
  with a robust scale measure and without crisis periods. Measured by
  resampling, the family-wise error is 4.7–10.2% (variance family) and
  3.5–15.6% (calibration family) at a nominal 5%.

## Main findings

- **Matrix accuracy and portfolio risk can disagree.** In a population built
  from the industry covariance, the Frobenius-loss and decision-loss
  rankings of S, LW and QIS are only weakly related (mean Kendall τ ≤ 0.15). In
  a supplementary analysis with 63-day windows, choosing the estimator with
  the smallest Frobenius loss gives a true variance on average 0.80
  population GMV variances above the best of the four candidates in the same
  replication, mostly when it picks S; with 252-day windows the gap is 0.03.
- **The forecast risk of the selected portfolio is too low.** Even with
  oracle eigenvalues, the predicted variance is 54–90% of the true variance
  in that population; the shortfall is associated with the alignment of the
  budget vector with the market factor. Under iid Gaussian returns the mean
  forecast of the exact correction SC equals the mean true variance; under
  heavy tails it falls short.
- **Industry data, 1990–2024: shrinkage helps slightly; long-only makes the
  estimators equivalent.** Without constraints, LW has about 6% lower
  variance than S (Holm p = 0.005); long-only, the tested contrasts are
  equivalent within 0.05 in log variance, with about 12.4% annual
  volatility against 17.7% for equal weights. All four tested risk forecasts
  under-predict: at n = 252, the realised second moment is 1.3 to 2.5 times
  the forecast.
- **Holdout, 1928–1971: the under-prediction replicates**, including the
  part that iid Gaussian theory does not explain (ℓ = 0.373 for SC, Holm
  p = 0.003), although without the crisis years the interval includes zero.
  Long-only LW and S are again equivalent within 0.05 in log variance. The
  unconstrained shrinkage gain is not established: the test is too
  imprecise.
- **Multi-asset data, 2018–2026: scale matters.** With variances that differ
  by a factor of about 24,000, LW, whose identity target is not
  scale-equivariant, has higher variance than QIS and SPEC, while its
  standardised version does not, the known caveat of an identity target on
  assets of very different scales; a known-truth simulation with the
  panel's volatilities is consistent with this mechanism. The calibration tests are
  dominated by March 2020 and are inconclusive.

The contribution is a controlled comparison and synthesis under a stated
design, not a new estimator. Limitations are in Section 8 of the report.

## Repository

```
src/robust_portfolio/   estimators, optimisation, simulation, walk-forward engine, inference, data pipeline
scripts/                runners for each study, inference and report generation
tests/                  unit, fixture, leakage and accounting tests
reports/paper/          report source; tables and numbers generated from run artifacts
reports/summary/        two-page summary
reports/runs/           run outputs: summaries, manifests, figures (no raw data)
reports/provenance/     data provenance records and hashes
references/             bibliography, B2 universe rules and validation resolutions
docs/                   protocol and data card
```

## Reproduce

Python 3.12 with the locked environment (`uv sync --locked`):

```bash
make test           # unit, fixture, leakage and accounting tests; no data needed
make figures        # rebuild the Study T and A figures and tables from the run artifacts
make report         # rebuild the report (needs TeX)
make french-data    # download the public French archives and check their hashes
```

- **Study T and most of Study A** rerun from code alone with fixed seeds and
  named random streams, for example
  `python scripts/run_study_a.py --stage scientific --reps 2000 --run-id <id>`.
  The industry-based populations (A5 and its variants) need
  `make french-data`.
- **Studies B1 and H** rerun from the public Kenneth R. French Data Library
  (December 2024 vintage), for example
  `python scripts/run_study_b.py --panel B1 --period dev --run-id <id>` or
  `python scripts/run_study_h.py --panel H40 --dry-run`.
- **Study B2** and the scale simulation need the reader's own market-data
  access (Alpaca) and Kraken's public OHLCVT archive.

Every run writes a manifest with code, data and protocol hashes.

## Data sources and terms

- Kenneth R. French Data Library, 49 Industry Portfolios, daily and monthly,
  December 2024 vintage (Fama and French, 1997, for the industry
  definitions).
- Alpaca market data (SIP daily and minute bars, corporate actions) for the
  US-listed exchange-traded products.
- Kraken public OHLCVT archive and REST OHLC data for bitcoin and ether.
- Nasdaq Trader symbol directory for the catalogue of listed products.

Raw data are not included; the repository contains the code, aggregate
results, figures and provenance hashes.

## Status

Version 1.1.1, November 2026. No license is granted at this time; for any
reuse, contact the author through the GitHub profile that hosts this
repository. Nothing here concerns expected returns or is investment advice.
