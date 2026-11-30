# Experimental protocol

Version 1.0 (2026-11-13), with dated amendments A1–A7. Freeze points:
simulation freeze `sf-2026-11-14`, empirical freeze `ef-2026-11-14` and
Study H freeze `hf-2026-11-14`. Tags and commits cited here refer to the
working repository; the SHA-256 hashes of every code file in each run
manifest identify the code that was run.
Definitions and the inference procedures are in the
[report](../reports/paper/main.pdf) (Sections 2 and 5).
This is an internal prospective specification, not a public preregistration.
Amendment A3 (2026-11-13, before SF and EF, no study
output computed): R5 becomes a co-primary question with its own inference, and
the exact-correction forecast SC is added.

## Working title and question

*Does a better covariance estimate give a better portfolio? Estimation error,
decision loss and risk calibration in minimum-variance allocation.*

How does covariance estimation error propagate into global minimum-variance
(GMV) decisions, and when does a more accurate matrix estimate fail to give a
better decision? We separate matrix recovery, decision loss, risk calibration
and historical outcomes, and anchor the simulator to exact theory before
comparing estimators. Two questions are co-primary (amendment A3): the
decision question (R2–R4) and the forecast question R5 (how far each
estimator's risk forecast for the portfolio it selects is from the risk that
portfolio actually carries, and whether the exact finite-sample correction or
shrinkage removes the gap).

| ID | Question | Primary estimand | Prespecified expectation (not a gate) |
| --- | --- | --- | --- |
| R1 | Does the simulator reproduce exact finite-sample theory for the plug-in GMV, and how do heavy tails and long-only constraints depart from it? | MC mean of true and in-sample variance ratios; MC weight covariance | Gaussian: agreement within MC error. Multivariate t: worse than the Gaussian formula, near El Karoui's elliptical prediction |
| R2 | Does lower matrix loss imply lower decision loss across estimators? | Rank agreement between Frobenius loss and decision loss (per replication and per cell) | Agreement is imperfect; disagreements concentrate where constraints bind and in factor structures |
| R3 | How do sample, linear LW, spectral clipping and QIS compare as q=p/n varies? | Paired decision-loss differences with MCSE | Shrinkage gains grow with q; no universal ranking assumed |
| R4 | How much do long-only constraints attenuate estimator differences? | Spread of mean decision loss across estimators, C1 versus U | C1 compresses differences (Jagannathan and Ma) but has its own oracle |
| R5 (co-primary, A3) | Are estimators' risk forecasts for their chosen portfolio calibrated, and does the exact correction of the sample forecast (SC) or shrinkage remove the bias? | Study A: log of predicted over true variance of the selected portfolio. Study B: log second-moment calibration ratio, with the R5 Holm family below | Under U, S underestimates by about 1/kappa(n,p) (ratio of expectations from T1–T2; see SC); SC is calibrated under iid Gaussian rows but not necessarily under t(5) or nonstationarity; shrinkage reduces but need not remove the bias |
| R6 | Do the simulated patterns transfer to historical data, and do they depend on the correlation structure? | Out-of-sample realised variance, calibration and turnover on 49 industries (B1, one dominant factor) and on a broad multi-asset panel (B2, about 100–200 exchange-traded products plus BTC and ETH in weakly correlated asset-class blocks, p > n at short windows) | Gains may be small at low q, confounded by nonstationarity at short windows, and differ between B1 and B2; in B2's p > n cells only regularized estimators are defined |

A gate never requires a preferred estimator to win. Unexpected or negative
results are reported with the same prominence as expected ones.

## Common definitions

p assets, n training rows, effective sample size n-1 after demeaning,
q_eff = p/(n-1). Population GMV variance sigma2 = 1/(1' Sigma^-1 1).
Constraint sets: **U** (budget only, closed form `Sigma_hat^-1 1 / 1'Sigma_hat^-1 1`
via a linear solve), **C1** (budget and w >= 0, QP) and, as a secondary
ablation, **C2** (C1 plus w_i <= 2/p, feasible since p * 2/p = 2 >= 1). Decision loss DL = w_hat' Sigma w_hat / w*_C' Sigma w*_C - 1 with
the oracle w*_C solved on the true Sigma under the **same** constraint set.
Estimators and losses are defined in the [report](../reports/paper/main.pdf).

Estimators: **S** sample (divisor n, centred); **LW** linear Ledoit–Wolf (2004)
via scikit-learn; **SPEC** the project's correlation clipping baseline;
**QIS** quadratic-inverse shrinkage (Ledoit and Wolf, 2022); **ORC** the
rotation-equivariant oracle `U_S diag(u_i' Sigma u_i) U_S'` (simulation only;
Frobenius-optimal among estimators that keep the sample eigenvectors, not a
bound on their decision loss or calibration); **EW** equal weight.
No estimator is tuned on any study outcome.

**SC** (amendment A3) is not a new estimator or portfolio: it keeps the S
weights under U and replaces the S risk forecast `w_hat' S_n w_hat` by
`kappa(n,p) * w_hat' S_n w_hat`, with `kappa(n,p) = n(n-2) / ((n-p)(n-p-1))`.
Derivation: with divisor n, E[w_hat' S_n w_hat] = sigma2 (n-p)/n (T2 rescaled
by (n-1)/n) and E[w_hat' Sigma w_hat] = sigma2 (n-2)/(n-p-1) (T1), so kappa
is the ratio of expectations under iid Gaussian rows, unknown mean and
n >= p+2. It is not conditionally unbiased and it is fixed in advance, never
fitted. Values: p=49 gives 21.12, 2.670, 1.536 and 1.225 at n = 63, 126, 252
and 504; p=200 gives 23.76 at n=252 and 2.747 at n=504. SC is defined only
under U and where S is defined; under C1/C2 it is reported as not defined.
Because SC and S hold the same portfolio, SC enters only the R5 analyses, never
decision loss, realised variance or the variance tests.

## Study T — theory anchor

Purpose: validate the simulator and give the report a mathematical spine.
All sample-covariance GMV quantities below are exact under iid Gaussian rows,
unknown mean and n >= p+2 (Frahm and Memmel, 2010; Okhrin and Schmid, 2006;
El Karoui, 2010). The weights are scale-invariant; in-sample variance uses
divisor n-1 to match the formula.

| ID | Quantity | Theory |
| --- | --- | --- |
| T1 | E[w_hat' Sigma w_hat] / sigma2 | (n-2)/(n-p-1) |
| T2 | E[w_hat' S_{n-1} w_hat] / sigma2 | (n-p)/(n-1) |
| T3 | Cov(w_hat) | sigma2 Q/(n-p-1), Q = Sigma^-1 - Sigma^-1 1 1' Sigma^-1 sigma2 |
| T4 | Multivariate t(5), same Sigma: limits of T1/T2 | El Karoui (2013) elliptical result, solved numerically; compare with Gaussian 1/(1-q) and 1-q |
| T5 | C1 solution equals the budget-only GMV of the Jagannathan–Ma modified matrix | Identity checked numerically from solver duals |

Design: p=49; n in {55, 63, 126, 252, 504}; Sigma from A1 and A3 below;
20,000 replications per cell (closed form, cheap). Acceptance for T1–T3: every
cell within 3 MCSE (T3 via relative Frobenius error of the MC covariance with
a bootstrap MCSE). A failure is a simulator defect to resolve before Study A,
never a reason to change the theory. T4 is asymptotic: report the gap, do not
force agreement. T5 is a numerical identity at solver tolerance.

## Study A — known-truth simulation (ADEMP)

Aims: R2–R5. Data-generating mechanisms, p=49 (matching Study B1):

| DGP | Population | Purpose |
| --- | --- | --- |
| A1 | Identity, Gaussian | Null; identity-target shrinkage favoured (disclosed) |
| A2 | Spiked: I + U diag(5,2) U', Gaussian | Controlled spectral signal |
| A3 | Factor: B diag(1,.5,.25) B' + D, Gaussian | Heterogeneous non-identity structure |
| A4 | A3 covariance, multivariate t(5) rescaled to the same covariance | Heavy tails with common scale |
| A5 | Sample covariance of the 49 industries, 1971-03-12 to 1989-12-29, Gaussian | Market-like structure; the dates are outside the Study B1 evaluation period |

Structure seed 1729; A2/A3 normalized to mean diagonal 1 (existing
`simulation.population`). A5 is the cut-line item: drop it first if the data
loader slips.

Sample sizes n in {63, 126, 252, 504}, matching Study B windows
(q_eff = 0.790, 0.392, 0.195, 0.097). Optional p>n cell n=40 for LW, QIS and
SPEC only (sample GMV undefined), labelled as such.

Methods: S, LW, SPEC, QIS, ORC under U and C1 (primary) and C2 (secondary
ablation with its own C2 oracle); EW once per cell; SC under U for R5 only
(A3). R4 attenuation is reported for C1 and for C2 against U. Every method
receives the same draw in each replication. Draw seed 20260920 with disjoint
spawn keys for smoke, pilot and scientific stages.

Performance measures per replication: DL (primary), relative Frobenius error,
MV loss of Engle, Ledoit and Wolf (2019), calibration ratio
`w_hat' Sigma_hat w_hat / w_hat' Sigma w_hat`, L1 distance to the oracle
weights, effective number of holdings, failures. Summaries: means and medians
with MCSE; paired differences against LW; per-replication Kendall tau between
the Frobenius and DL rankings of S, LW, SPEC, QIS; attenuation ratio
(spread of mean DL across those four estimators under C1 divided by the same
under U). R5 (A3): for S, SC, LW, SPEC, QIS and ORC, the mean and median of
the log calibration ratio and the ratio of mean predicted to mean true
variance, each with MCSE, and paired differences of |log ratio| against SC.
Under A1–A3 the SC ratio of means must equal 1 within 3 MCSE (a consistency
check that follows from T1–T2, not a finding); under A4 its departure is the
heavy-tail result, compared with El Karoui's elliptical limit (T4).

Stages: smoke (10 reps), pilot (100 reps, used only for runtime and MCSE),
scientific (proposal 1,000 reps; final count fixed at SF from the pilot so
that the MCSE of the primary paired differences is below 10% of their pilot
spread). Failures are counted and reported per method; no filtering.
**SF fixed 2026-11-14 (tag `sf-2026-11-14`):** 2,000
replications per cell (MCSE 2.2% of the paired-difference spread), stream 33,
OSQP settings as in `optimization/allocation.py`, p>n cell n=40 included.

## Study B1 — historical walk-forward, 49 industries

Data: Kenneth R. French Data Library, *49 Industry Portfolios, daily,
value-weighted*, frozen FIZ archive
`ftp_202412/49_Industry_Portfolios_daily_CSV.zip` (December 2024 vintage).
The download script records URL, retrieval time, SHA-256 and the "CRSP
database" line; raw files stay in `data/` (not committed). Percent values are
divided by 100; `-99.99`/`-999` are missing. The panel is complete from
1971-03-12; any missing value after that date stops the run. These are
value-weighted, internally rebalanced, non-investable aggregates; they carry no
survivorship bias at portfolio level. They are widely used, which is prior
exposure for every researcher including this one.

Periods: **development** 1971-03-12 to 1989-12-29 (pipeline checks, accounting
tests, dependence diagnostics, block-length calibration); **evaluation**
1990-01-02 to 2024-12-31 (420 monthly decisions), run once after EF. Warm-up
data for early-1990 windows come from 1988–1989 and are historical.

Rules: at each month-end close t, fit on the last n daily returns ending at t,
with n in {63, 126, 252, 504}; hold from the first return after t; holdings drift
daily; rebalance at the next month-end. Strategies: S, LW, SPEC, QIS under U and
C1 for every n (primary) and under C2 (secondary), and EW rebalanced monthly. No expected returns, no tuning, no
risk-free asset. Costs: gross returns are primary; net of 5 bps one-way
proportional cost on traded notional is secondary (0 and 20 bps shown in an
appendix).

Outcomes: annualized realised volatility of daily gross returns; risk
calibration (realised variance over mean predicted variance of the drifted
holdings); average one-way monthly turnover; effective number of holdings;
maximum weight; failures. R5 outcomes (A3): the log second-moment
calibration ratio per strategy (SC included under U), the mean QLIKE loss of
each strategy's own forecast (descriptive, because strategies forecast
different portfolios) and, as a secondary pure-forecast comparison, every
estimator's forecast of the risk of the same EW portfolio, scored by QLIKE.
Descriptive only, without intervals or tests: net
wealth path at 5 bps from equal initial wealth and maximum drawdown of that
time-ordered path (no interval is attached to drawdown: it depends on the
ordering of returns, and a naive block interval would not respect it).

Inference: Ledoit and Wolf (2011) test of equal variances on the log-variance
difference, studentized circular block bootstrap (M=4,999), block size by
Ledoit and Wolf (2008) calibration on the development period, with the
prewhitened HAC p-value reported alongside. **Primary family** (Holm, 6 tests),
window n=252: LW−S, QIS−LW, SPEC−LW under U and under C1. **R5 family**
(amendment A3; Holm, 4 tests, separate from the primary family), window
n=252, U: H0 that the log calibration ratio is zero for S, SC, LW and QIS,
with the same studentized circular block bootstrap applied to the daily pairs
(r_p,d^2, v_hat,d) and the HAC delta-method interval alongside
(report, Section 5). All other contrasts, including R5
under C1, the other windows and the EW common-target QLIKE differences, are
secondary, reported with unadjusted intervals and labelled as such.
Decade subperiods are descriptive. Nothing outside this paragraph is called
significant.

## Study B2 — historical walk-forward, broad multi-asset panel

Purpose: a broad multi-asset universe: equities by region, size,
sector, country and style; government, inflation-linked, corporate,
high-yield, mortgage, municipal, emerging and international bonds; real
estate and infrastructure; precious and base metals, energy and agriculture;
currencies; and crypto (BTC, ETH). Its block structure and variance scales
(short Treasuries to crypto, about three orders of magnitude) contrast with
B1's single market factor, and its size puts the short windows in the p > n
regime.

Vehicles and clock. Every series is a price observed at the **official close
of each NYSE session** (16:00 New York, 13:00 on early-close days), so that
returns are synchronous; asynchronous closes would bias correlations toward
zero. Non-crypto exposures therefore enter through US-listed exchange-traded
products (ETFs, physically backed trusts and commodity pools). ETNs were
allowed for uncovered exposures, but every ETN in the catalogue duplicates an
ETF exposure, so none enters (amendment A1 below). Free spot or settlement
series for commodities, FX or yields close at other times and are not used.
Crypto trades continuously: BTC-USD and ETH-USD are sampled at each session's
close from **Kraken** candles (60-minute candles from the public OHLCVT
archive, 240-minute candles from the public REST API for October 2026, whose
20:00 UTC end equals 16:00 New York under daylight time). The price is the
close of the last non-empty candle ending at or before the session close;
flagged if older than one hour, excluded if older than four hours on more
than 1% of sessions. Weekend and holiday crypto returns accumulate into the
next session's return, like every other series. Coinbase was the first
choice; its Market Data Terms (read 2026-11-13) forbid disseminating research
or other derived works and using the data to benchmark algorithms without
written consent, so it is not used (amendment A1). Alpaca crypto history
starts in 2021 and the free Coin Metrics rate is fixed at 00:00 UTC. Kraken's
terms license its pricing data for the user's own benefit and forbid making
it available to third parties; raw data stay local, only aggregate
statistics are reported, and publication is gated on a terms check, as for
Alpaca. SOL is excluded by the history rule (USD trading from June 2021); the
earlier BTC/ETH/SOL selection and the CR1 caps stay with the deferred
annex.

Period. Data start **2016-06-01** (fixed before acquisition so that ETH-USD
has a liquid history; Alpaca stock/ETF bars exist from January 2016);
end 2026-10-30. Evaluation decisions start at the first month-end with a full
504-session warm-up (about May 2018, about 100 monthly decisions).

Universe, step 1 — **catalogue (metadata only)**: every live US-listed
product flagged as an ETF in the Nasdaq Trader symbol directory
(`nasdaqlisted.txt`, `otherlisted.txt`; NYSE Arca included), plus ETNs
from the same directory, plus BTC and ETH; joined with Alpaca bar
availability on the data start date (a coverage check, not a return). A
ticker reused by a different security can show a 2016 bar; screen (a)
removes it. For candidates that
pass, the stored fields are ticker, name, issuer, structure, underlying index
or strategy, coarse family and leverage/inverse flag, from issuer pages or
product names. Performance fields on issuer pages are not stored (see the
exposure note below). The directory lists only surviving products: closures such as the
21 iPath ETNs redeemed in 2023, Invesco DB Gold/Silver and several currency
trusts are absent. This survivor selection is disclosed; every estimator faces
the same universe, so it matters less for estimator contrasts than for return
claims.

Universe, step 2 — **eligibility and priority (metadata only, fixed in a
config file before acquisition)**. Excluded: leveraged and inverse products
(exact multiples of other series make the matrix singular), volatility
products, closed-end funds, single-stock and option-income products, and
products whose mandate changed under the same ticker without a datable,
exposure-preserving rule (for example GCC in 2020). The directory carries no
index field, so same-index duplicates are removed by screen (c). Further
metadata exclusions (amendment A1): allocation, tactical, trend-switching,
long/short, market-neutral and other alternative-strategy funds and funds of
closed-end funds (their exposure is a moving combination of other assets),
crypto exchange-traded products (crypto enters as spot), and single-stock
products. The exact patterns, manual exclusions and family assignments are in
`references/b2_universe_rules_v1.json`, implemented in
`robust_portfolio.data.universe`. Coarse families in a fixed order: the 16 asset classes of the earlier 16-product feasibility set, US
sectors and industries, single countries and regions, size and style,
Treasuries by maturity, other bonds, real estate and infrastructure,
precious metals, energy, agriculture, base metals, currencies, crypto.
Priority is a round-robin over families; within a family, the feasibility-set
products first (SPY, IJR, VEA, VWO, VSS, AGG, SHY, IEF, TIP, LQD, HYG, EMB,
BNDX, VNQ, IAU, DBC), then median daily dollar volume over the initial warm-up (descending), then
symbol (the directory has no inception date or expense ratio).
Every eligible product enters the screens: the catalogue is deliberately
larger than the target so that losses in the screens do not leave B2 short.
The rules and the resulting candidate list are fixed before any price history is requested.

Universe, step 3 — **screens before the universe freeze**, in this order,
every exclusion logged with its reason and never decided by returns:
(a) a price on every session from the data start to 2026-10-30;
(b) median daily dollar volume of at least USD 1 million over the **initial
warm-up** (the first 504 sessions, which precede every evaluation decision),
because stale prices fake low variance and attract GMV weight;
(c) near-duplicate removal on the same warm-up: a forward pass in priority
order keeps a product unless its absolute return correlation with an already
kept product exceeds 0.95 (absolute value, because a correlation near −1 is
as singular as one near +1);
(d) size: keep the highest-priority survivors up to p = 200;
(e) validation (below) in priority order. A product that fails validation is
removed and steps (c)–(d) are recomputed without it, so the next eligible
product by priority can enter. No portfolio outcome and no evaluation-period
statistic is computed before EF.

Size rule. Target **100 to 200**. The cap p <= 0.8 x (252 − 1) keeps the
primary window where the sample GMV still has moderate exact risk inflation
((n − 2)/(n − p − 1) is about 4.9 at p = 200 and n = 252, against 1.7 at
p = 100). If p lies within 3% of n − 1 for a window (bands 61–63 and 122–128),
trim by priority to the largest p below the band, because QIS is unstable
there (preliminary probe, to be documented with Study T). If fewer than 100 products
survive, B2 runs with the survivors and the shortfall is reported; the
universe is never padded with near-duplicates to reach a number.

Data: Alpaca historical SIP daily bars (the author's Basic/Paper access; keys stay
in a local private file and out of the repository), USD, both raw and
`adjustment=all`, plus corporate actions; Kraken candles for BTC-USD and
ETH-USD. **Study returns are reconstructed from raw closes and dated actions**
as simple total returns, `(P_t s_t + d_t) / P_(t-1) - 1` with split factor
`s_t` and cash `d_t` on the ex-date (amendment A1: Alpaca's adjusted closes are
rounded to cents, which adds several basis points of noise to daily returns
of low-priced funds, and use the multiplicative factor `1 - d/P_(t-1)`).
**Validation (reduced form of the feasibility-set validation):** for every exchange-traded product, compare
adjusted-close returns with the reconstruction under Alpaca's own factor
convention; a day is flagged when the difference exceeds the cent-rounding
bound of the adjusted closes (on event days, the larger of that bound and
1 bp); a flag is resolved (amendment A2) when every cash amount on the flagged
dates matches an independent issuer source, recorded in
`references/b2_validation_resolutions.json`; the AGG distribution and the IAU reverse split are mandatory fixtures
checked by hand, the rest automatically with manual review of each flagged
event; early closes count as sessions. Exclusion: a missing session, an
unresolved flagged day (a mismatch beyond the rounding bound that no dated
action explains), an unsupported action type, or a mandate change that cannot
be dated. For crypto: candle gaps and the staleness rule above.
Raw data stay local; publication of derived results requires checking Alpaca's
and Kraken's terms first.

Rules and outcomes: identical to B1 (same code path, windows, constraints,
costs, outcomes and descriptive wealth/drawdown). No currency conversion.
High-dimensional cells: when p >= n − 1, the sample covariance is singular,
the U solution does not exist and the C1 solution need not be unique, so S is
reported as **not defined** in that cell (not as a failure and not replaced);
LW, SPEC (zero eigenvalues lie below the edge and are replaced) and QIS (its
p > n branch) remain defined. With p of at least 100, the 63-day window is
always p > n and the 126-day window is p > n when p >= 126. Descriptive, not
tested: how the estimators handle the heterogeneous variance scales (LW
shrinks toward a scaled identity on the covariance scale; SPEC works on the
correlation matrix).

Periods and inference: no separate development period, because B1 and
synthetic data validate the pipeline. The evaluation runs once after EF. The
six-contrast primary family of B1 (window 252, where q = p/251 is about
0.4–0.8) is repeated as a **separate** Holm family for B2, and so is the R5
family (A3; at n=252 S and SC are defined because p <= 200 < 251); block size is
calibrated by Ledoit–Wolf (2008) on the B2 series themselves. B2 has far
fewer months than B1, so its intervals will be wider; a non-significant B2
contrast is reported as such, not as evidence of equality. Comparisons
between B1 and B2 are descriptive.

Schedule guard: data are acquired first (14–17 November), in parallel with
Study T. Validation runs in priority order, so at the end of 17 November the
universe is the validated prefix of the priority list; products not reached
are excluded with the reason "validation not completed". This reduction never
looks at returns.

## Amendment A4 — inference and B2 corrections before EF (2026-11-14)

Recorded before EF and before any evaluation-period
output. Evidence: the size studies in
[`reports/runs/size_study/`](../reports/runs/size_study/) and checks of the
code and the design. It replaces the inference
paragraphs of B1 and B2 where they conflict.

1. **Primary test procedure: EWC fixed-b t-test** (Müller, 2014; Lazarus,
   Lewis, Stock and Watson, 2018) on the scalar delta-method influence series
   of each statistic (log-variance difference Delta; log calibration ratio
   ell), with q = 4 cosine terms and Student t(4) reference, for both
   families and both panels. Reason: the specified prewhitened-HAC /
   studentized block bootstrap rejects a true null 34–62% of the time under
   persistent-volatility nulls (GARCH persistence 0.98); EWC q = 4 has
   (superseded by A6 item 1, crash-conditional figures) worst-case size 6.95% at T = 8,817 (B1) and 7.4% at T = 2,100 (B2) over
   the null grid, 2,000 simulations per cell. The worst-case size is printed
   next to each family; Holm decisions use the EWC p-values. The original
   HAC and bootstrap p-values are reported as secondary, labelled with their
   measured size. Power is low when the two portfolios have unrelated
   volatility; intervals lead the presentation.
2. **R5 family** (Holm, n = 252, U): H0 ell = 0 for **SC, LW, SPEC, QIS**.
   S is reported descriptively only, because ell_S = ell_SC + log kappa and
   its under-prediction is a theorem (T2), not a question.
3. **Equivalence.** For each primary contrast, a TOST at 5% with margin
   |Delta| < 0.05 (about 5% variance) and, for R5, |ell| < 0.10, using the
   same EWC t(4) reference; secondary, outside Holm.
4. **Crisis sensitivity (descriptive).** Every primary statistic is also
   computed excluding 2008-09-01 to 2009-06-30 and 2020-02-15 to 2020-05-31
   (B1) and 2020-02-15 to 2020-05-31 (B2); development diagnostics exclude
   1987-10-01 to 1987-12-31. No test is attached.
5. **Secondary estimator LWZ**: Ledoit–Wolf on standardized returns
   (correlation shrinkage, sample variances restored), because LW's
   scaled-identity target is not scale-equivariant and B2 variances span
   several orders of magnitude; secondary contrasts LWZ−S and QIS−LWZ.
6. **B2 data corrections**: regular-session closes from 1-minute
   bars; products without a regular-session trade on 5 consecutive sessions
   excluded (ticker reuse); cash-like products (T-bill, 0–1 year,
   ultra-short, short-maturity, floating-rate) excluded as a de facto
   risk-free asset; the v1 rules are otherwise re-applied unchanged.

## Amendment A5 — realistic size evidence and the triangulation rule (2026-11-14)

*Items 1 and 3 and the reading of the size evidence are superseded by A6
(a second check found that the excess rejections occur in resamples without
the crash, not with it). Kept as written for the record.*

Recorded before EF. Size study v5 resampled the
B1 development pairs under an imposed null (circular blocks of 21, 63 and
250 days, same indices for both series, which keeps common volatility,
tails and crashes): EWC q = 4 on Delta has size 4.3–5.7% for C1 pairs and
5.2–9.1% for U pairs at T = 8,817, but up to 15.7% for U pairs at T = 2,100
when a crash of the size of October 1987 is in the sample (7.0% without it);
the R5 statistic is liberal under crashes (11.8% and 26.1%). A fitted
separate-volatility null gave 27–31% (v4) and is regarded as pessimistic
because real strategy pairs share their volatility.
1. Delta with EWC q = 4 stays primary (it is the GMV objective); every
   family reports these realistic size ranges next to its p-values.
2. The robust scale contrast Delta_abs (log mean absolute deviation ratio,
   EWC q = 4; size 6.2% and 7.7% in the same resampling, crash included) is
   a prespecified secondary estimand for every primary pair; it is a
   different estimand and is never substituted for Delta.
3. **Triangulation rule.** A primary contrast is reported as a finding only
   if its Holm-adjusted p-value is below 0.05 and its sign agrees with
   Delta_abs and with the crisis-excluded estimate (A4 item 4); an R5 test
   only if Holm-significant and confirmed in sign by the crisis-excluded
   ell. All other results are reported as intervals with their size caveat.

## Amendment A6 — crash-conditional size, two tiers, B2 universe v3 (2026-11-14)

Recorded (B2 universe and inference) before EF and before any
evaluation-period output, after a second round of pre-freeze checks. It supersedes A5
items 1 and 3, the size figures in A4 item 1, and the crisis rule of A4
item 4 where they conflict. Evidence: size study v6
(`reports/runs/size_study/size_study_b_v6_tiers.json`, rescaling null, and
`size_study_b_v6x_exchange.json`, exchangeability null). **Revised the same
day, before EF, after a third round of pre-freeze checks:** items 1, 3, 5 and 6 were reworded, and items 11
and 12 were added.

1. **Size evidence, restated.** In the null-imposed block resampling of the
   B1 development pairs, the rejections depend on whether the resample
   contains 1987-10-19, the day that dominates the development variance
   differences. EWC q = 4 at the 5% level, T = 2,100 and 8,817, blocks of
   21, 63 and 250 days:

   | Quantity | Crash in the sample | Crash absent |
   | --- | --- | --- |
   | Delta, per test | 3.0–9.1% | 3.8–50.2% |
   | Delta_abs, per test | 1.6–10.0% | 4.1–16.2% |
   | ell, per test | 1.0–5.0% | 8.2–81.7% |
   | Variance family, Holm (tier 1) | 3.3–6.8% | 8.2–25.1% |
   | R5 family, Holm (tier 1) | 0.1–1.8% | 8.1–62.2% |

   Under this rescaling null, a sample without the crash is drawn from a
   population whose local value is not zero (a peso effect). The crash-in
   column, however, is not a clean operating characteristic either.
   Revised reading: under an exchangeability null, which holds in
   every resample, the variance-family Holm error is the other way round:
   6.9–10.7% with the crash in and 3.5–4.6% without it at T = 2,100.
   The conditional split depends on how the null is built.
   **The headline is the unconditional family-wise error**:
   - variance family, tier 1: 4.7–10.2% under the rescaling null and
     5.1–6.3% under the exchangeability null;
   - R5 family: 3.5–15.6%, rescaling null only.

   The crash-in rates (3.3–6.8% and 5.2–10.7%) are printed as conditional
   on the construction. When crisis days dominate the influence series, EWC
   q = 4 cannot reject: |t| is at most about 1.27 for one dominant cluster
   and about 2.16 for two (2008 and 2020), against a critical value of
   2.776. A significant result therefore rests on ordinary days, even when
   crisis days dominate the estimate. Each contrast reports the crisis share
   of its estimate, 1 − (crisis-and-echo-excluded estimate) / estimate,
   when |estimate| exceeds its standard error. The B2 figures are borrowed from
   B1 development pairs (no B2 development period exists), and at
   T = 8,817 each of the 4,234 population days appears about twice per
   resample. Both points are disclosed with the figures.
2. **Fourth moment.** On the development paths the daily GMV returns have
   Hill tail indices of about 3.0–3.5, and the influence series of Delta
   about 1.5–2.1 (fitted GARCH fourth-moment indices ≥ 1 for every U
   strategy). Delta stays primary because it is the GMV objective,
   but its interval is labelled approximate. Delta_abs, which needs only
   finite second moments, is reported **with its own interval and p-value
   next to every Delta**. With the evaluation output, as prespecified
   descriptive diagnostics: the Hill index (top 2.5% and 5%) of each
   primary strategy's daily returns and of each contrast's influence
   series, and the share of sum(u²) carried by the top 1% of days.
3. **Two tiers** (replaces the triangulation rule of A5 item 3). Tier 1,
   *significant*: Holm-adjusted p < 0.05 within the family. Tier 2,
   *significant and robust*: tier 1, and the same sign in every companion,
   which is Delta_abs and the crisis-and-echo-excluded estimate for the
   variance family, and the crisis-and-echo-excluded ell for R5. A tier-1
   result that is not robust is reported with the reason (for example
   "significant, crisis-dependent"), never dropped. Measured joint-null
   error with the crash in the sample: tier 2 is 1.6–4.5% for the variance
   family and 0.0–1.4% for R5. Tier 2 is a robustness label, not error
   control: it lowers the family-wise error by 0.0–2.3 points (v6, all cells). The
   code is `robust_portfolio.inference.tiers`, shared by the size study and
   `scripts/infer_study_b.py`. What "robust" checks: given the
   self-normalisation cap of item 1, the crisis companion seldom disagrees,
   so the label mostly checks agreement with Delta_abs. Delta not
   significant with a significant Delta_abs is reported as "a difference
   in scale, not established as a difference in variance".
4. **Crisis companion with echo.** The robustness companion excludes each
   crisis window of A4 item 4 **and the 252 sessions after it**, because the
   forecasts and weights of the following year come from windows that still
   contain the crisis (development: LW-C1 ell 0.180 full, −0.016 excluding
   the crisis days only, 0.130 excluding the crisis and 1988). Days-only
   exclusion stays as a descriptive table.
5. **Equivalence.** The TOST margins stay at 0.05 for Delta and 0.10 for
   ell. The substantive reason is that a log-variance difference of 0.05 is
   about 2.5% of relative volatility, 0.25 points a year on a 10% portfolio,
   below what an allocator would act on. The record says that A4 chose 0.05
   over 0.02 partly for attainability, and the margin is larger than five of
   the six predicted B1 effects (item 6). An "equivalence" at 0.05 therefore
   does not mean "no difference". The **equivalence bound** leads: it is the
   larger absolute limit of the 90% interval, the smallest margin at which
   TOST would pass, and it needs no margin. For ell, 0.10 is about 10% of
   variance, or 5% of volatility, the same order as SC's finite-sample
   correction at n = 252. TOST uses the same approximate t(4) reference
   and is labelled approximate.
6. **R6 transfer predictions** (written before EF). From Study A cell A5
   (iid Gaussian, known Σ, n = 252), the predicted Delta ≈ log((1 + DL_a) /
   (1 + DL_b)) is −0.030 (LW−S), −0.013 (QIS−LW) and +0.095 (SPEC−LW) under U,
   and +0.009, +0.022 and +0.030 under C1. For B2, Study A has no matching
   cell. A3p200 (unit scales, A3 alignment) gives the direction of QIS−LW
   only: −0.54 under U and −0.35 under C1. In B2 the direction is also
   checked on the QIS−LWZ counterpart (item 11).
   - **ell predictions under Gaussian rows**: about 0 (SC), 0.32 (LW),
     0.22 (QIS) and 0.59 (SPEC).
   - **ell predictions with t(5) tails** (A5t cell,
     `reports/runs/study_a_supplement/2026-11-14-a5t`, 2,000 replications,
     stream 36): 0.25 (SC), 0.42 (LW), 0.42 (QIS) and 0.65 (SPEC). Its
     paired Gaussian control reproduces A5.

   For each contrast the report gives the **gap** (estimate minus
   prediction) with its 95% interval and the sign agreement. The
   check "prediction inside the interval" depends on precision and is not
   the criterion. Reference row: on the development period, whose
   covariance is A5's own, the same check puts the prediction outside the
   interval for 2 of 6 Delta contrasts and for all 4 ell values. The
   gaps are read against that reference. These are the R6 transfer
   checks.
7. **q frozen at 4.** History: the rule "largest q with worst-case size
   ≤ 7%" (v3) picked the grid minimum q = 4. The size criterion was later
   read with 7.5% (v4) and then with realistic ranges (v5, v6), always on
   simulated or resampled data only. No further tuning.
8. **B2 universe v3**. De-duplication at 0.95 applies at both the
   daily and the weekly horizon (calendar-week sums of warm-up log
   returns), because asynchronous closes and tick noise hide near-duplicate
   bond funds at the daily horizon. Universe `39338b95…`, panel `fb78f27b…`.
   The no-trade rule (5 consecutive sessions) and the staleness rule (no
   trade in the last 60 minutes on more than 1% of sessions; the 60-minute
   cap of the close-clock correction) are recorded as A4 item 6 rules. They use trading activity
   over 2016–2026, never returns, like the coverage screen. On warm-up
   sessions only they would exclude 42 products instead of 72; the
   counterfactual is in the universe record. **Bond-block diagnostic**
   (warm-up only, window ending 2018-05-31): products with warm-up
   volatility below 2% a year carry a net GMV weight of 0.53–1.14 (S, LW and
   QIS; U and C1; n = 252 and the full 503-return warm-up; record `reports/provenance/data/b2_bond_block_warmup_2026-11-14.json`). B2 is reported as short-bond-block
   dominated. The same diagnostic and the GMV weight share of the
   lowest-volatility products are printed for the evaluation decisions. So
   is the share of product-sessions closed by a trade more than 10 minutes
   before the close for the ten products with the largest mean weight.
9. **Execution timing, a deliberate choice**. The covariance is
   fitted on returns up to and including the decision close, and the
   portfolio trades at that same close. The next-session lag of an earlier design is not
   used. This is harmless for covariance-only rules on B1. In B2 the closes
   are last regular-session trades (up to 60 minutes old), so a stale close
   can enter both the fit and the trade price. A one-day-lag sensitivity is
   not part of v1.0.
10. **Reporting rules**. A net-wealth path that reaches zero
    or below is reported as such, never truncated or repaired. In B2,
    LW−S under U (n = 252, p = 200, q ≈ 0.8) is described as a check
    against T1, not as a finding. Family-wise error is controlled within
    each of the four Holm families (two per panel), not across the paper,
    and the text says so.
11. **B2 reading rule**. LW is not scale-equivariant. On the warm-up
    it puts a net 0.53 weight in the low-volatility block, against
    1.14 (S), 1.06 (LWZ), 1.05 (SPEC) and 0.91 (QIS). LW is the reference
    in all three B2 primary contrasts, so each of them is read next to its
    LWZ counterpart (LWZ−S, QIS−LWZ, SPEC−LWZ; unadjusted, outside Holm).
    A B2 conclusion about shrinkage, as opposed to LW's target, needs both
    to agree in sign. SPEC−LWZ joins the secondary contrasts.
12. **Not added**: a weekly-horizon Delta for B2.
    The bid–ask bounce in the low-volatility products is disclosed
    as a limitation instead.

## Amendment A7 — backward holdout (Study H) and a scale-heterogeneity cell (2026-11-14)

**Revised before the `hf-` tag**, after pre-freeze checks: items 6, 7, 9,
10, 11, 13 and 18 were sharpened and item 19 was added. The original text is
at tag `a7-preregistered-2026-11-14`; the revision is tagged
`a7-revised-2026-11-14`. No return before 1971 had been read. For the scale
cell, a 20-replication smoke output existed when the item 18 bands were
written, and the 2,000-replication run had started (20:21:33) but not
finished (20:34:08) when the bands were committed (20:31:30); no full-run
output existed. The smoke output was seen by the separate process that runs
the cell, not at the step that wrote the bands, and the thresholds were
not changed afterwards. **Erratum (later quick check):** item 19 says SPEC is
not scale-equivariant; SPEC cleans the correlation matrix and restores the
sample standard deviations, so it is scale-equivariant. Only QIS is meant.
In `infer_study_h.py` the crisis share is reported as undefined when
|estimate| ≤ its standard error, as in B1; this rule had no effect on any
reading.
Written **before any return of 1926–1971 was summarised** and before the
scale cell was run. B1 and B2 results, families and figures are unchanged;
the additions are released as report v1.1.

### Study H — US industries before 1971, a time-disjoint holdout

1. **Purpose.** Study H is the only untouched, time-disjoint test of the
   headline B1 results. It can falsify them. It is not a new horse race.
2. **Data.** The same frozen FIZ December-2024 file as B1
   (`49_Industry_Portfolios_daily_CSV.zip`, SHA-256 `18c29af8…`),
   value-weighted daily section. Rows run from 1926-07-01 to 1971-03-11,
   the day before B1 development starts. No row used by B1, A5 or the EDA
   enters.
3. **Panel rule, fixed on metadata only**
   (`reports/provenance/data/holdout_metadata_2026-11-14.json`; missing-value
   mask, calendar and monthly firm counts, no return statistic).
   - **Primary panel H40.** Every industry with no missing value over the
     whole span: 40 of 49.
   - **Excluded industries and where their data start:** Soda, FabPr, Guns
     and Gold (1963-07); Hlth (1969-07); Softw (1965-07); Rubbr (gaps until
     1944-07); PerSv (1927-07); Paper (1929-07).
   - **Why this rule (the coverage trade-off rule).** When a few assets
     would shorten the history drastically, drop those assets rather than
     the years. Here keeping all 49 would leave less than two years.
4. **Sensitivity panels (descriptive, no tests).** Each shows the other side
   of a coverage trade-off.
   - **H42.** H40 plus PerSv and Paper, data from 1929-07-01. Two more
     assets, three fewer years.
   - **H32.** H40 without the eight industries whose median monthly firm
     count over 1926-07 to 1971-02 is below 5:
     - Agric 2, LabEq 2, Toys 3, MedEq 3, Insur 3, RlEst 3, Books 4,
       Cnstr 4.
     - Value-weighted portfolios of two to four firms behave almost like
       single stocks.
5. **Rules.** Identical to B1: same engine, estimators (S, SC, LW, LWZ,
   SPEC, QIS), windows {63, 126, 252, 504}, monthly decisions at month-end
   closes, drift and EW.
   - **Constraints:** U and C1. C2 and the cost appendix are not run.
   - **First decision:** the first month-end with a full 504-row warm-up
     inside the data.
   - **Holding:** the last holding day is 1971-03-11.
   - **Sessions:** a window is n sessions, as in B1. Before 1952 the NYSE
     traded on Saturdays (about 280–300 sessions a year), so n = 252 covers
     about ten months. Contrasts and ℓ are unaffected; annualised
     volatilities use √252 and are descriptive.
6. **Confirmatory family H** (Holm, 3 tests, n = 252, U). Directions are
   fixed by B1 and the theory.
   - **H-a.** LW−S, Δ < 0. Exact Gaussian theory (T1) gives S an excess log
     risk of log(250/211) = 0.17 at p = 40, against 0.21 at p = 49, so a
     smaller gain than B1's −0.059 is expected.
   - **H-b.** ℓ_LW > 0.
   - **H-c.** ℓ_SC > 0 (revised from ℓ_QIS before the freeze). Under Gaussian
     rows SC is calibrated whatever p is (T2), so ℓ_SC > 0 is the part of
     the B1 risk under-prediction finding (R5) that goes beyond the
     optimiser's curse (B1: 0.291, heavy tails).
     ℓ_LW > 0 is close to guaranteed by Gaussian theory (A5: 0.32); it is kept
     as the sign check of that finding. ℓ_QIS is descriptive. H tests the
     **sign** of the finding, not its A5t magnitude.
   - **Tests are two-sided**; the predicted direction enters only the verdict.
   - **Reference magnitude for H-a**: T1 scales the B1 effect by
     0.170/0.213 ≈ 0.80, giving a reference range of −0.047 (B1 result × 0.80)
     to −0.024 (A5 prediction × 0.80). The equivalence bound is reported as in
     A6 item 5.
7. **Tests and tiers.** As in B1: EWC with q = 4, and the A6 tiers. The
   companions are Δ_abs for H-a and the crisis-and-echo-excluded estimate
   for all three.
   - **Replicated:** "significant, robust" with the predicted sign.
   - **Contradicted:** significant with the opposite sign.
   - **Not established:** anything else, read with one of these labels,
     checked in this order (the first that applies):
     - a Holm-significant result that is not robust keeps its A6 tier label
       (for example "significant, crisis-dependent");
     - "crisis-dominated (A6 cap)" when the sign is the predicted one, the
       crisis share exceeds 0.5 and Holm significance fails, since EWC q = 4
       cannot reject when one cluster dominates;
     - for H-a only: "uninformative (low precision)" when the unadjusted EWC
       95 % interval still contains the reference range's nearer end
       (−0.024), and "smaller than predicted" when it excludes −0.024 but
       contains 0. H-b and H-c have no reference value and get no further
       label.
   - A "contradicted" that is not robust also carries its A6 tier label.
   - **Target-mismatch reading.** H-a is read next to the descriptive
     LWZ−S contrast. If LW−S does not replicate while LWZ−S is negative, the
     report says "target mismatch" (the B2 scale-mismatch mechanism, possible here because
     thin industries spread the variances), not "no shrinkage gain". H32 is
     the matching check.
8. **Equivalence check, outside Holm.** One TOST: LW−S under C1, with the B1
   margin 0.05.
9. **Crisis windows, fixed from the historical record before the data.**
   Each window adds 252 sessions of echo, as in A6.
   - 1929-09-01 to 1932-07-31: the crash and the decline to the July 1932
     low.
   - 1937-08-01 to 1938-03-31: the 1937–38 crash.
   - The first window deliberately ends at the July 1932 low; its echo runs to
     about mid-1933 and covers the bank-holiday return and most of the 1933
     rally. The windows remove about 13 % of sessions (about 9 % in B1).
     Single-day shocks get no window, as in B1. Their choice used general
     knowledge that 1929–33 is the most volatile period on record (Schwert
     1989).
10. **Size evidence.** Borrowed from B1 (size study v6, T = 8,817). Study H
    has about 11,800 evaluation sessions and its own tails; this is stated
    as a limitation. Size study v6 resampled a one-day crash (1987), not a
    multi-year high-variance regime, and family H mixes one variance test
    with two ℓ tests, so the borrowed rates are indicative only.
11. **Descriptive outputs.**
    - All other contrasts and windows.
    - ℓ for S, SC and SPEC.
    - The EW common-target forecasts.
    - Tail diagnostics and crisis shares.
    - The H42 and H32 point estimates of the three family statistics, with
      unadjusted intervals (no p-value, no verdict).
    - The crisis-and-echo-excluded estimates **with their EWC intervals**
      (descriptive).
    - The H40 estimates restricted to H42's holding dates (from 1931-04-01),
      so that H40 versus H42 separates "two more assets" from "no 1929–31
      crash".
    - ℓ_QIS and LWZ−S (descriptive). No decade subperiods and no subperiod
      tests.
12. **Known differences from B1, disclosed in advance.**
    - CRSP covers NYSE only before July 1962 (AMEX from 1962): fewer and
      larger firms.
    - Thin industries (point 4).
    - Saturday sessions.
    - The 12-day bank-holiday closure of March 1933. The first return after
      it spans the closure.
    - The 1968 Wednesday closures.
13. **Exposure.**
    - **This project:** before this amendment, it has computed no return
      statistic on 1926–1971. The B1 EDA starts on 1971-03-12, and so does
      A5's covariance.
    - **Metadata audit:** it read only the missing-value mask, the calendar
      and the firm counts.
    - **Vintage comparison (2026-11-14, a separate data-options check):** it compared
      the FIZ and CIZ vintages cell by cell. It reported the share of
      differing cells and the distribution of absolute differences per
      period, including 1926–1964. No portfolio, variance or covariance
      statistic was computed.
    - **General knowledge:** the 1929 crash, the Depression and the 1937
      crash. The literature has used these data; no covariance-estimator
      result on 1926–1971 daily industries is recalled.
    - The vintage differences are a function of returns, though not a
      performance statistic; the CIZ copies (temporary files) are not
      used.
    - **Author:** no known exposure to these data.
    - **Calendar (no new rule):** the 1933-03-15 return spanning the closure
      is kept as one return; the 1968 two-day returns are kept; Saturday
      half-sessions are not adjusted; the AMEX entry of July 1962 is a
      composition break, mostly in thin industries.
14. **Freeze and once-only run.**
    - The code, a dry run (fits at the first decision, no holding return)
      and a full round of code and design checks come first.
    - Then the tag `hf-<date>` on a clean tree, and one run per panel (H40,
      H42, H32) from the tagged commit.
    - If the run cannot be made by 2026-11-20, Study H is reported as "not
      run".

### Study A scale cell — known-truth check of the B2 scale-mismatch reading

15. **Purpose.** The B2 results read LW's B2 losses as a scale mismatch, not as
    shrinkage as such. The check uses known truth. It is designed after B2
    and is labelled an explanatory check, not a confirmation.
16. **Population.**
    - **Formula:** Σ_s = D R D.
    - **R:** the correlation matrix of the existing A3p200 population.
    - **D:** the B2 warm-up volatility profile, the daily standard
      deviations of the 200 B2 v3 series over 2016-06-01 to 2018-05-31
      (returns already used for screening, so no new exposure). It is
      mapped onto R's assets by one fixed random permutation (seed 1729,
      drawn once), so that the designer does not choose which assets get
      large or small scales.
    - **Baseline:** the unscaled A3p200 cell (D = I), re-run in the same run
      on the same draws.
17. **Methods.** S, LW, LWZ, SPEC, QIS and ORC; U and C1; n ∈ {126, 252,
    504}, with S undefined at 126; Gaussian rows; 2,000 replications per
    cell; a new seed stream.
    - **Outputs:** mean DL with MCSE, paired differences against LWZ, and
      the calibration ratio.
    - No Holm and no p-values.
18. **Prediction, recorded before the run.** Moving from D = I to the B2
    profile, the paired DL difference LW − LWZ grows, under U and under C1.
    - If it does not, the scale-mismatch explanation is weakened in the report.
    - QIS and SPEC are reported without a prediction.
    - **Quantitative reading (revision)**, because at D = I LW and LWZ
      nearly coincide and "grows" can hardly fail. At n = 252, the cell's
      implied contrast log((1 + DL_LW)/(1 + DL_LWZ)) at the B2 profile minus
      the same at D = I, as a share of B2's implied LW−LWZ (B2 results: 0.690 +
      0.122 = 0.81 under U, 0.400 + 0.133 = 0.53 under C1):
      - at least 50 %: "scale mismatch accounts for most of B2's LW loss";
      - 10–50 %: "part";
      - below 10 %, or not above 0 by 2 MCSE: "weakened".
19. **Scale-cell scope.** One fixed permutation: the MCSE leaves
    out permutation variability. A second fixed permutation (seed 1730) is
    run only if LW−LWZ at the B2 profile lies within 2 MCSE of 0 at any n.
    The random permutation breaks B2's correlated short-bond block, so a
    small effect does not refute a block version of the scale-mismatch reading. QIS and SPEC are
    not scale-equivariant either; the shift in QIS−LWZ is reported
    descriptively.

## Freeze points and exposure

- **SF (simulation freeze):** after the pilot and before the scientific Study A
  run. Fix replication count, solver tolerances and seeds; commit and tag.
- **EF (empirical freeze):** after the B1 development run and the B2 data
  validation, before the evaluation runs. Fix both data hashes, the B2
  catalogue, config and universe, block sizes and code; commit and tag.
- After a freeze, any change is a recorded amendment
  with the reason and exposure. Bug fixes rerun all affected methods
  symmetrically and keep old outputs.
- Exposure on 2026-11-13 (updated after data acquisition): no Study A, B1 or B2 output
  has been computed. For B2 the screens used trading volume and warm-up
  returns (2016-06-01 to 2018-05-31), and validation compared adjusted and
  reconstructed returns day by day without summarising performance. The B2
  universe (p = 200, hash in `reports/provenance/data/b2_universe_2026-11-13.json`)
  was fixed by the rules before any evaluation-period statistic. For
  B2, the earlier 16-product feasibility screen saw coverage and event counts
  for 2018–2026 but no returns, and issuer pages showed incidental
  performance fields. General literature knowledge that shrinkage tends to
  reduce GMV out-of-sample variance on US equity data was available.

- Exposure update, 2026-11-14 (A6): still no Study B evaluation output.
  The v3 universe used warm-up returns (daily and weekly) and full-period
  trading activity. The bond-block diagnostic used warm-up returns only. The
  B2 dry run fits at 2018-05-31 (2018-06-01 for n = 504). Size study v6 and
  `inference_a6.json` of the B1 development run use development paths only.
  The B2 panel records list 19 per-asset daily returns above 25% across
  2016–2026 as a data-quality check (no strategy outcome).

- **EF, 2026-11-14**: tag `ef-2026-11-14` on a clean
  tree after universe v3 and the cash-like exclusion were fixed. At
  the tag no Study B evaluation-period statistic had been computed. Each
  panel's evaluation run is executed once from the tagged commit.

## Out of scope

Dynamic covariance models, individual stocks, factor-model estimators and
(VaR, ES) forecasts of the selected portfolio.
