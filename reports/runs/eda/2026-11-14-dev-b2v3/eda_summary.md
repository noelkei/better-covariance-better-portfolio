# Pre-modelling data audit and EDA (run `2026-11-14-dev-b2v3`)

Descriptive analysis of development data only: **B1** French 49 industries 1971-03-12..1989-12-29 (4,752 daily returns, p = 49) and **B2** warm-up 2016-06-02..2018-05-31 (503 returns, p = 200). The loaders drop every later row right after parsing and assert the windows (`robust_portfolio.eda.assert_within`, recorded in `manifest.json`). No portfolio, strategy outcome or estimator comparison was computed; the equal-weight (EW) average below is a descriptive index of the cross-section, not a strategy. The flag rules were fixed in `scripts/run_eda.py` (`RULES`, copied into the manifest) before the first run; where the rule and the calibrated reading differ, both are shown.

| Q | Question | Rule verdict | Reading | Design link |
|---|---|---|---|---|
| Q1 | Heavy tails | **CONCERN** | Hill medians 3.64 (B1) / 3.70 (B2) < 4, but iid t(5) gives 3.96 with the same rule; B1 between t(4) and t(5), B2 between t(4) and t(5) | variance-test validity (amendment A4); t(5) DGP (A4) |
| Q2 | Volatility clustering | **CONCERN** | B1 median persistence 0.981 just above 0.98; covered by the v4 fitted nulls | EWC (A4.1), size-study nulls |
| Q3 | Spectrum vs MP edge | **CONCERN** | noise edge / MP edge B1 full dev 1.00, B1 rolling 252 1.15, B2 warmup 503 1.13, B2 warmup last 252 1.19 (iid-Gaussian p95 ≈ MP edge) | SPEC edge, QIS, A3/A5 |
| Q4 | Stability 1971-89 | **CONCERN** | λ1/p 0.44–0.81, Spearman with EW vol 0.80 | R5 calibration (ell) |
| Q5 | Scale heterogeneity | **CONCERN** | B2 vol ratio 155 (B1 3.8) | LW target, LWZ (A4.5) |
| Q6 | B2 block structure | **CONFIRMATORY** | within 0.56 vs between 0.30; max |ρ| 0.948 | B1 vs B2 contrast, dedup rule |
| Q7 | Data quality | **CONCERN** | B1 complete; B2 zero-return shares > 5% in low-vol bond funds (price discreteness) | amendments A1 and A4 |
| Q8 | Effective dimension | **INFORMATIVE** | PR 2.5 (B1), 5.1 (B2) | p/n regimes of Study A |

## Q1 Marginals: how heavy-tailed are daily returns?

*Why.* The Study B variance tests (amendment A4) studentize centred squared returns, whose variance is a fourth moment; Study A's heavy-tail DGP A4 is a t(5). *Method.* Per asset: sample skewness and excess kurtosis; Hill estimator of the tail index of |r| with k = floor(2.5% n) (sensitivity 5%), iid standard error alpha/sqrt(k). Because Hill is biased for Student-t tails at finite k, the same rule is applied to iid t(3), t(4), t(5) samples of the same n (400 replications for B1, 1,000 for B2); the empirical medians are read against these reference distributions, not against the nominal alpha. B1 is repeated without 1987-10-01..1987-12-31 (A4 item 4). Failure mode: Hill is sensitive to k and its iid standard error is too small under volatility clustering.

*Results.*

- B1 (n = 4,752, k = 118): excess kurtosis median 17.6 (range 3.3–47.4); without 1987Q4 median 2.8 (range 1.8–13.8). Skewness median -0.69 (without 1987Q4 0.05).
- B1 Hill alpha: median 3.64 (5–95%: 3.03–4.26); estimate < 4 for 86% of industries, iid CI upper bound < 4 for 27%; k = 5%: median 3.41. Without 1987Q4: median 4.20, < 4 for 35%.
- Same Hill rule on iid t at B1's (n, k), median [5–95%]: t(3) 2.80 [2.45–3.28], t(4) 3.43 [3.00–4.06], t(5) 3.96 [3.44–4.53].
- B2 (n = 503, k = 12): excess kurtosis median 3.3 (range 0.0–71.3); Hill median 3.70 (5–95%: 2.48–6.35), < 4 for 56%, CI upper < 4 for 6%; k = 5%: median 3.45. iid t reference at this (n, k): t(3) 2.84, t(4) 3.50, t(5) 4.06 [2.57–6.66]. With k = 12 every per-asset estimate is very noisy.
- B2 median Hill alpha by class: Equity 3.68, Real estate / infra 5.03, Bonds 3.61, Commodities 4.50, Currencies 3.70, Crypto 3.94.
- Cross-check from the GARCH fits (Q2): share of assets whose Gaussian-GARCH fourth-moment condition 3α² + 2αβ + β² < 1 fails: B1 8%, B2 14%.
- Figure: `fig_q1_tails.pdf` (grey band: 5–95% of the Hill rule on iid t(5)).

*Implication.* The pre-registered rule fires (Hill medians below 4), but the calibrated reading is milder: the same rule returns 3.96 on iid t(5) data, whose fourth moment exists, so 'Hill < 4' at this k does not show an infinite fourth moment. Against the references, B1's typical industry tail is between t(4) and t(5) (without 1987Q4 it is lighter than t(5)), and B2's is between t(4) and t(5). Study A's t(5) (A4) is therefore a reasonable heavy-tail benchmark: about as heavy as B1 outside the crash, lighter than the 1987-inclusive development data. The fourth moment is borderline rather than clearly infinite (the GARCH fourth-moment condition fails for 8% of B1 industries); that is enough to make variance-of-variance estimates unstable, and is consistent with using the EWC fixed-b reference (A4 item 1) and the size study's resampled-residual null (v4 `N4resid`, which carries the empirical tails including October 1987). Remaining concern: kurtosis-based quantities in B1 are dominated by 1987Q4 (median excess kurtosis 17.6 vs 2.8 without it), so the crisis-excluded sensitivity of A4 item 4 matters for every fourth-moment statistic.

## Q2 Volatility clustering

*Why.* Size study v3 (amendment A4) found that the specified HAC/bootstrap variance test over-rejects under persistent GARCH volatility; EWC (A4 item 1) was chosen on size studies with GARCH nulls. *Method.* ACF (lags 1–100) of r and |r| for the EW average; Ljung–Box(20) on r and r² per asset; Gaussian-QML GARCH(1,1) per asset and for the EW average (`robust_portfolio.inference.garch.fit_garch11`). Failure mode: on 503 observations GARCH persistence is weakly identified and drifts to the unit bound.

*Results.*

- B1 (n = 4,752, iid band ±0.028): EW |r| ACF at lags 1/5/20/60/100 = 0.192/0.222/0.090/0.018/0.020; first lag inside the band: 60. Ljung–Box(20) rejects at 5% for r² in 100% and for r in 98% of assets. Lag-1 autocorrelation of r: EW 0.239, per-asset median 0.189 (5–95%: 0.073–0.276).
- B1 GARCH(1,1): 49/49 converged; persistence median 0.981 (5–95%: 0.953–0.995); > 0.98 for 53%, > 0.999 for 0%; median α 0.077. EW average: α 0.088, β 0.884, persistence 0.972, half-life 24 days.
- B2 (n = 503, iid band ±0.087): EW |r| ACF at lags 1/5/20/60/100 = 0.307/0.145/0.062/-0.020/-0.043; first lag inside the band: 11. Ljung–Box(20) rejects at 5% for r² in 83% and for r in 20% of assets. Lag-1 autocorrelation of r: EW 0.007, per-asset median -0.001 (5–95%: -0.081–0.096).
- B2 GARCH(1,1): 200/200 converged; persistence median 0.901 (5–95%: 0.628–0.995); > 0.98 for 16%, > 0.999 for 2%; median α 0.168. EW average: α 0.257, β 0.691, persistence 0.948, half-life 13 days.
- Size-study nulls: the size study v3 grid used persistence 0.98; the v4 confirmation nulls (`reports/runs/size_study/size_study_b_v4_confirm.json`) use 8 GARCH fits to B1 development paths with persistence 0.977–0.990 (Gaussian fourth-moment index 0.985–1.010).

*Implication.* Clustering is strong and long-lived in both panels (|r| autocorrelation outside the iid band up to lag 60 in B1), which is the regime in which the original plug-in HAC failed: confirmatory of EWC. The rule's concern (B1 median persistence 0.981 > 0.98) is marginal and is already covered by the v4 nulls, whose fitted persistences reach 0.990; the upper tail of single industries (95th percentile 0.995) lies above that. B2's warm-up fits are lower (median 0.901) but noisy at n = 503; the B2 size cell (T = 2,100) is not informed by them. Separate observation: B1 industry returns have strong positive lag-1 autocorrelation (median 0.19; plausibly non-synchronous trading of the constituents), B2 does not. All Study B risk quantities are daily, so this does not bias them, but daily-to-monthly scaling of B1 variances would understate monthly risk.

## Q3 Cross-sectional structure: correlation spectrum vs Marchenko–Pastur

*Why.* SPEC averages every correlation eigenvalue below the fixed MP edge (1 + sqrt(q))², q = p/(n − 1); QIS shrinks the whole spectrum nonlinearly; Study A's factor DGPs (A3, A5) assume a few spikes over a bulk. *Method.* Sample correlation eigenvalues versus the MP edge, and an empirical noise edge: columns circularly shifted apart (column j by g·π(j), g = n // p, π a random permutation), which keeps marginals and each series' clustering but removes contemporaneous cross-correlation; the 95th percentile of the largest eigenvalue over 200 shifts (B1 rolling: 20 shifts in each of 50 windows). Failure mode: with g = 1 (B2 at n = 252) lag-1 cross-dependence survives the shift.

*Results.*

- B1 full development: p = 49, n = 4752, q = 0.010, MP edge 1.213; λ1 = 30.60 (λ1/p = 0.624); above the MP edge: 2 eigenvalues, 65% of the trace; mean correlation 0.600; noise edge (shift null p95, min lag 96 d) 1.218 = 1.00 × MP = 1.00 × the iid-Gaussian p95 (1.213); eigenvalues above it: 2.
- B1 without 1987Q4: p = 49, n = 4688, q = 0.010, MP edge 1.215; λ1 = 29.20 (λ1/p = 0.596); above the MP edge: 2 eigenvalues, 62% of the trace; mean correlation 0.571.
- B2 warm-up: p = 200, n = 503, q = 0.398, MP edge 2.661; λ1 = 83.33 (λ1/p = 0.417); above the MP edge: 8 eigenvalues, 70% of the trace; mean correlation 0.326; noise edge (shift null p95, min lag 2 d) 2.994 = 1.13 × MP = 1.12 × the iid-Gaussian p95 (2.664); eigenvalues above it: 7.
- B2 first 252 warm-up rows: p = 200, n = 252, q = 0.797, MP edge 3.582; λ1 = 84.85 (λ1/p = 0.424); above the MP edge: 7 eigenvalues, 71% of the trace; mean correlation 0.339.
- B2 last 252 warm-up rows: p = 200, n = 252, q = 0.797, MP edge 3.582; λ1 = 84.20 (λ1/p = 0.421); above the MP edge: 6 eigenvalues, 66% of the trace; mean correlation 0.313; noise edge (shift null p95, min lag 1 d) 4.278 = 1.19 × MP = 1.19 × the iid-Gaussian p95 (3.581); eigenvalues above it: 5.
- B1 rolling 252-day windows (214 month-ends): MP edge 2.079; eigenvalues above it median 1 (range 1–2); noise edge 2.396 = 1.15 × MP = 1.15 × the iid-Gaussian p95 (2.075).
- B2 on the covariance scale: λ1 is 30% of the trace and its eigenvector puts 28% of its squared mass on BTC and ETH; on the correlation scale the leading eigenvector has 86% of its mass on equity products.
- Figure: `fig_q3_spectra.pdf`.

*Implication.* B1 is a one-factor panel: λ1/p = 0.62, only 2 eigenvalues above the edge on the full development sample and a median of 1 at n = 252. A5 inherits this by construction (population spikes above 1 + sqrt(q) at n = 63/126/252/504: 1/1/1/2); A3 has three (3/3/3/3), so A3 is richer in factors than the real B1 data. B2 has 8 eigenvalues above the edge (asset-class blocks, Q6): SPEC and QIS face a different spectrum shape there, which is one reason B1 and B2 can rank estimators differently. Concern: the empirical noise edge is above the Gaussian MP edge by more than 10% in B1 rolling 252, B2 warmup 503, B2 warmup last 252. The 95th percentile for iid Gaussian data of the same (n, p) is essentially the MP edge (ratios 1.15, 1.12, 1.19 against it), so the excess is due to these data's heavy tails and volatility clustering, not to finite-n spread. The practical size is small: sample eigenvalues falling between the two edges number 0 in the median B1 252-day window (max 1; any in 10% of windows), 1 in B2's last 252 warm-up rows and 1 on the full warm-up. Such eigenvalues lie beyond SPEC's fixed asymptotic edge and are kept unaveraged, mostly at n = 252, the primary window. This is a property of the pre-registered method to report, not a reason to change SPEC before EF. On the covariance scale B2's leading direction is crypto (Q5), which matters for any covariance-scale method (S, LW, QIS) but not for SPEC, which works on correlations.

## Q4 Stability of the dependence structure (B1, 1972–1989)

*Why.* R5 compares predicted and realised variance with a trailing window; a drifting correlation structure produces miscalibration even without estimation error. *Method.* Trailing 252-day sample correlation at each month-end: λ1/p, mean pairwise correlation, eigenvalues above the edge; EW volatility on the same windows. Failure mode: overlapping windows make the series very smooth, so the range is not a count of independent regimes.

*Results.* 214 windows (1972-03-30..1989-12-29). λ1/p median 0.613, range 0.438 (1972-12-29) to 0.808 (1988-08-31), max/min 1.84; before October 1987 0.438–0.708. Mean pairwise correlation median 0.585 (range 0.401–0.789). Spearman(λ1/p, EW volatility) = 0.80; EW volatility 8.0%–28.9%. Figure: `fig_q4_rolling.pdf`.

*Implication.* The market-mode strength is not stationary: λ1/p varies by a factor 1.84 over all windows and by 1.62 before the 1987 crash enters, and it rises with volatility. A trailing-window forecast therefore lags regime changes, so R5's development calibration gap (ell > 0) mixes estimation error with non-stationarity; Study A, with stationary DGPs, can only isolate the first part. This is a concern for interpreting ell, not for the procedure.

## Q5 Scale heterogeneity

*Why.* LW shrinks toward μI with μ = tr(S)/p, which is not scale-equivariant; A4 item 5 added LWZ (LW on standardized returns) for this reason. *Method.* Annualized volatility (sd × sqrt 252); μ expressed as an equivalent volatility sqrt(μ); share of the trace held by BTC and ETH.

*Results.* B1: 10.3%–39.5% (max/min 3.8, variance ratio 14.7); LW target equivalent vol 19.7% vs median 18.4%. B2: 0.8% (SHY) to 127.5% (ETH); max/min 155 (variance ratio 23,885); without crypto 43. BTC + ETH hold 34% of the trace. LW target equivalent vol 18.2% vs median 12.8%; μ is 28 × the median bond-fund variance, and 26% of products have variance below μ/4. Median volatility by class: Equity 14.4%, Real estate / infra 12.4%, Bonds 3.4%, Commodities 16.5%, Currencies 7.6%, Crypto 102.9%. Figure: `fig_q5_scale.pdf`.

*Implication.* B1 is nearly homogeneous in scale, so LW's target is reasonable there. In B2 the target is pulled up by crypto and sits far above the variance of the bond block, so LW's shrinkage moves low-variance products toward a much larger common variance. This confirms the need for the secondary LWZ (A4 item 5) and the protocol's descriptive note on scale; B2 LW results must be read with it. It is a recorded property of LW, not a new defect.

## Q6 B2 block structure

*Why.* B2 mixes asset classes; the dedup rule removes pairs with |ρ| > 0.95 on the warm-up. *Method.* Correlation ordered by class and family (within family: average-linkage clustering on 1 − ρ); family- and class-average correlations.

*Results.* Within-family mean correlation 0.565 vs between-family 0.296 (2,189 vs 17,711 pairs); by class 0.532 vs 0.162. Equity–bond mean 0.103; bond families vs equity: corporate 0.02, high_yield 0.40, inflation -0.02, international 0.24, muni -0.07, other 0.16, treasury -0.19. Crypto vs the rest 0.035; BTC–ETH 0.44. Negative pairs 16%. Largest |off-diagonal| 0.9479 (VWO / EWX); top pairs VWO/EWX 0.948; SPY/VT 0.947; IWS/RPV 0.946; EZU/FEP 0.946; HEDJ/DBEF 0.946.

Class-average correlation (diagonal: within class):

| | Equity | Bonds | Real estate / infra | Commodities | Currencies | Crypto |
|---|---|---|---|---|---|---|
| Equity | 0.57 | 0.10 | 0.48 | 0.14 | 0.11 | 0.04 |
| Bonds | 0.10 | 0.33 | 0.21 | 0.15 | 0.23 | 0.03 |
| Real estate / infra | 0.48 | 0.21 | 0.54 | 0.17 | 0.17 | 0.03 |
| Commodities | 0.14 | 0.15 | 0.17 | 0.25 | 0.24 | 0.03 |
| Currencies | 0.11 | 0.23 | 0.17 | 0.24 | 0.33 | 0.02 |
| Crypto | 0.04 | 0.03 | 0.03 | 0.03 | 0.02 | 0.44 |

Figure: `fig_q6_blocks.pdf`.

*Implication.* B2 is block-structured (an equity block, bond sub-blocks with low or negative equity correlation, crypto nearly uncorrelated with everything else in the warm-up), unlike B1's single market factor; B1–B2 comparisons stay descriptive. The near-duplicate rule holds on the warm-up: the largest |ρ| sits just at the 0.95 cut, as expected when the screen was run on these rows (confirmatory). No Study A DGP combines blocks with heterogeneous scales (A7 is deferred), so Study A does not cover B2's structure.

## Q7 Data quality

*B1.* Rows up to 1989-12-29: 17,084 from 1926-07-01; rows with a missing value before 1971-03-12: 11,903; missing cells inside the development window: 0; first date after which every row is complete (rows ≤ 1989-12-29 only): 1969-07-01.

*B2 funnel* (stage counts from the provenance records; the last four rows by set arithmetic on the universe record (b2_universe_2026-11-14_v3.json) and the stage-1 priority list; the sets are disjoint: True):

| stage | products |
|---|---|
| Alpaca directory exchange-traded products | 5,802 |
| with a bar on 2016-06-01 | 1,327 |
| metadata-eligible | 1,071 |
| passed stage-1 coverage and liquidity (incl. BTC, ETH) | 584 |
| after exclusions (amendment A4: stale/no-trade, cash-like) | 503 |
| after near-duplicate removal (|rho| > 0.95; daily, and weekly in v3) | 231 |
| after validation failures | 220 |
| final universe (priority cap p = 200) | 200 |

- exclusions: stale (no trade within 60 min of close) 46, no regular-session trade >= 5 sessions 26, cash-like (amendment A4) 9; validation failures 11; near-duplicates 272; eligible but beyond the p = 200 cap 20.
- Carried sessions (record; whole panel period 2016-06-02..2026-10-30): 44 products, 302 sessions in total, max 26 (FXD 26, PWZ 25, FXC 20, PIE 19, FEP 17).
- Close staleness (record): share of sessions whose close bar is older than 10 minutes, median 0.04%, max 8.51%, 49 products above 1% (top: PWZ 8.5%, IBND 8.4%, FEP 8.2%, PIE 7.7%, NFRA 7.5%).
- |r| > 25% (record): 19 in the whole panel, 7 in the warm-up (ETH 2016-06-17, ETH 2017-03-13, ETH 2017-05-22, ETH 2017-05-30, ETH 2017-06-26, ETH 2017-07-18, ETH 2017-12-12), 0 on an action date; evaluation-period values are not reproduced here.
- Warm-up exactly-zero returns per product: median 1.4%, max 11.3%; 21 products above 5% (top: BKLN 11.3%, PGX 11.3%, SHM 10.9%, TDTT 9.9%, FPE 9.9%). Their median volatility is 1.8% against 12.8% for all products; Spearman(zero share, volatility) = -0.50. Of these, 5 also have recorded close staleness above 1% (PWZ 8.5%, SPFF 6.6%, PGHY 5.2%, TDTT 2.7%, SLQD 1.9%). Warm-up max |r| 51.6% (ETH).

*Implication.* B1 is complete in the development window (confirmatory). The pre-registered rule fires on B2 zero-return shares above 5%. For most of these products the pattern points to price discreteness rather than stale prices: zero returns concentrate in the lowest-volatility bond funds (negative rank correlation with volatility) whose recorded close staleness is small, i.e. there were trades near the close but the price did not move by a cent. For the few that also show recorded staleness above 1%, a stale-close contribution cannot be excluded from these data. Discreteness adds rounding noise of order 2 × (1 cent)²/12 / P² to the daily returns of products whose variance is already tiny, the same mechanism behind amendment A1. It slightly inflates those products' measured variance and is not a reason to exclude them; it should be named when GMV weights on short bond funds are discussed. The carried-session and staleness counts cover the whole panel period because they are taken from the records as built; they are counts, not returns.

## Q8 Effective dimension

*Why.* Study A indexes difficulty by q = p/(n − 1); the number of directions that actually carry variance, and the number that drive Σ⁻¹ (GMV weights), may be very different from p. *Method.* Participation ratio PR = (Σλ)²/Σλ² and effective rank exp(H(λ/Σλ)) of the correlation spectrum, PR with a first-order Gaussian bias correction of tr(R̂²), PR of the inverse spectrum 1/λ, condition number; Study A population correlations for comparison.

| matrix | p | n | PR | PR bias-corr. | eff. rank | PR of 1/λ | cond. no. |
|---|---|---|---|---|---|---|---|
| B1 sample, full development | 49 | 4,752 | 2.54 | 2.54 | 7.7 | 35.5 | 321 |
| B2 sample, warm-up | 200 | 503 | 5.10 | 5.13 | 18.3 | 24.0 | 76,790 |
| B2 sample, last 252 rows | 200 | 252 | 5.08 | 5.16 | 18.0 | 12.3 | 529,328 |
| Study A A1 population | 49 | – | 49.00 | – | 49.0 | 49.0 | 1 |
| Study A A2 population | 49 | – | 36.96 | – | 44.5 | 47.1 | 8 |
| Study A A3 population | 49 | – | 10.93 | – | 23.9 | 40.5 | 52 |
| Study A A5 population | 49 | – | 2.54 | – | 7.7 | 35.5 | 321 |

B1 rolling-252 median PR 2.63. A5 equals the B1 full-development correlation by construction. Study A q for n = 63/126/252/504: 0.790/0.392/0.195/0.097.

*Implication.* The variance-weighted dimension of the real panels is tiny (PR 2.5 for B1, 5.1 for B2) compared with A1 (49) or A3 (10.9), but the GMV problem lives in the inverse spectrum. For B1 the inverse spectrum is spread over many directions (PR of 1/λ 35 of 49), as in the populations. For B2 at n = 252 the sample inverse spectrum concentrates on a few tiny eigenvalues (PR of 1/λ 12.3, condition number 529,328), the regime where the sample GMV is driven by noise directions and shrinkage matters most. q alone does not describe difficulty: the DGP's spectrum shape must be named next to q in every Study A summary.

## Concerns raised

- Q1 (rule fired; calibrated reading milder): Hill medians are below 4 but in the range of iid t(4)–t(5) under the same estimator, so the fourth moment is borderline, not clearly infinite. B1 fourth-moment statistics are dominated by 1987Q4, so the A4 item 4 crisis-excluded sensitivities matter for every variance-based test.
- Q2 (rule fired, marginal): B1 median GARCH persistence 0.981 exceeds the size study v3 grid value 0.98; the v4 fitted nulls already reach 0.990, so no new size run is implied; single industries reach 0.995.
- Q3: the empirical noise edge exceeds SPEC's Gaussian MP edge by more than 10% (B1 rolling 252 1.15×, B2 warmup 503 1.13×, B2 warmup last 252 1.19×), caused by tails and clustering, not finite n; in practice at most 1 sample eigenvalue(s) per window fall between the two edges. A method property to report; no change before EF.
- Q4: the B1 market-mode strength is non-stationary over 1971–1989 and co-moves with volatility; R5's ell mixes estimation error with regime change.
- Q5: B2 volatilities span a factor 155; BTC and ETH hold 34% of the trace and LW's target variance is 28 × the median bond-fund variance (already addressed by the secondary LWZ, A4 item 5).
- Q7 (rule fired): several low-volatility B2 bond funds have > 5% zero warm-up returns; the evidence points mostly to cent discreteness; a few also show recorded close staleness.
- Not covered by Study A: B2's combination of block structure and scale heterogeneity (A7 deferred); A3 has more factors than real B1.

These are pre-modelling observations on development data. They change no frozen choice; each was considered before EF.

Files: `results.json` (all numbers), `manifest.json` (git state, hashes, windows, rules), figures `fig_q1_tails`, `fig_q3_spectra`, `fig_q4_rolling`, `fig_q5_scale`, `fig_q6_blocks` (pdf and png).
