# Data card — Studies B1, B2 and H

Pre-modelling data pipeline of the project, written as a data card: sources,
merging, cleaning, validation, exclusions and the counts at each step. Every
step is a rule fixed before any evaluation-period statistic was computed;
the record of each step is listed. Exploratory analysis is restricted to the
B1 development period (1971–1989) and the B2 warm-up (2016-06 to 2018-05);
see [`reports/runs/eda/`](../reports/runs/eda/). Study H (amendment A7, release v1.1) has
no EDA: its panel rule reads metadata only.

## B1 — 49 industry portfolios (Kenneth R. French)

| Step | Rule | Result | Record |
| --- | --- | --- | --- |
| Source | Frozen December 2024 archive `ftp_202412/49_Industry_Portfolios_daily_CSV.zip`, value-weighted daily section | 25,901 days × 49, 1926–2024 | `reports/provenance/data/french_49_daily_2026-11-13.json` (SHA-256 `18c29af8…`) |
| Parsing | Percent → decimal; `-99.99`/`-999` → missing, never filled | parser tests | `robust_portfolio.data.french` |
| Completeness | Any missing value after 1971-03-12 stops the run | complete from 1969-07-01 | same record |
| Periods | Development 1971-03-12..1989-12-29 (4,752 days); evaluation 1990-01-02..2024-12-31 (8,817 days, 420 decisions) | | protocol B1 |
| Extreme values | Reviewed: 1 day with \|r\| > 0.3 after 1971 (FabPr 2022-11-09, a thin industry); kept | | data intake check |

No survivorship at portfolio level; non-investable aggregates; widely
studied (prior exposure disclosed).

## Study H — US industries before 1971

The rows of the B1 file before B1 development starts, used as a
time-disjoint holdout (amendment A7). Every rule
below was fixed on metadata before any 1926–1971 return was summarised.

| Step | Rule | Result | Record |
| --- | --- | --- | --- |
| Source | Same frozen FIZ December 2024 daily file as B1 (SHA-256 `18c29af8…`), value-weighted daily section, rows 1926-07-01..1971-03-11 (the day before B1 development); no row used by B1, A5 or the EDA | 12,332 days × 49 | `reports/provenance/data/holdout_metadata_2026-11-14.json` |
| Firm counts | Monthly archive `ftp_202412/49_Industry_Portfolios_CSV.zip` (SHA-256 `1226aa37…`), section "Number of Firms in Portfolios" only; its returns are not read | 1926-07..1971-02 | `data/sources/french/2026-11-14/manifest.json` |
| Metadata-only rule | The audit reads the missing-value mask, the calendar and the firm counts; it computes no return statistic | | `scripts/holdout_metadata_audit.py` |
| Completeness | Keep every industry with no missing value over the whole span; when a few assets would shorten the history drastically, drop the assets, not the years (coverage rule) | 40 of 49 kept | same record |
| Excluded | Complete from: Soda, FabPr, Guns, Gold 1963-07-01; Softw 1965-07-01; Hlth 1969-07-01; Rubbr 1944-07-01 (gaps before); PerSv 1927-07-01; Paper 1929-07-01 | 9 excluded | same record |
| Thin industries | Median monthly firm count below 5 over 1926-07..1971-02: Agric 2, LabEq 2, Toys 3, MedEq 3, Insur 3, RlEst 3, Books 4, Cnstr 4. The median of the 40 medians is 13.5 (range 2–75) | 8 thin | same record |
| Calendar | Saturday sessions every year to 1952 (281–302 sessions a year in 1927–1951, 250–254 from 1953 apart from 1968); 12-day bank-holiday closure 1933-03-03..03-15, whose first return spans it and is kept; 1968 Wednesday closures (226 sessions), two-day returns kept; Saturday half-sessions not adjusted | no new rule | same record; A7 items 5, 12, 13 |
| Panels | **H40** (primary): 40 complete industries, 12,332 days, 516 decisions 1928-03-31..1971-02-26, 11,806 holding days. **H42**: H40 plus PerSv and Paper from 1929-07-01, 11,439 days, 480 decisions from 1931-03-31. **H32**: H40 without the 8 thin industries, 516 decisions | first decision after a full 504-row warm-up | `reports/runs/study_h/2026-11-14-h{40,42,32}` |
| Crisis windows | 1929-09-01..1932-07-31 and 1937-08-01..1938-03-31, each plus 252 sessions of echo, fixed from the historical record before the data | 1,568 of 11,806 H40 holding days (13%) | A7 item 9 |

Exposure: before A7 the project had computed no return statistic on
1926–1971 (B1 development, the EDA and A5 start on 1971-03-12). A separate
check compared the FIZ and CIZ vintages cell by cell (share of differing
cells and absolute differences, no portfolio or covariance statistic); the
CIZ copies are not used. The author has no known exposure (A7 item 13).

Known limitations: CRSP covers the NYSE only before July 1962 (AMEX from
1962), so the early panel has fewer and larger firms and 1962 is a
composition break, mostly in thin industries; portfolios of two to four
firms behave almost like single stocks (H32 is the check); n = 252 sessions
cover about ten months before 1952; the size evidence is borrowed from B1.

## B2 — broad multi-asset panel in USD

Three sources are merged on a common clock, the official NYSE close
(16:00, 13:00 on early-close days; rule-based calendar checked against SPY's
sessions): Nasdaq Trader symbol directory (catalogue), Alpaca SIP bars and
corporate actions (exchange-traded products), Kraken candles (BTC, ETH).

| Step | Rule | Count | Record |
| --- | --- | --- | --- |
| Catalogue | Live US-listed products flagged ETF, plus ETNs by name | 5,802 | Nasdaq Trader files, 2026-11-13 |
| Availability | Alpaca bar on 2016-06-01 | 1,327 | availability manifest |
| Metadata rules | Exclude leveraged/inverse, volatility, option-income, allocation/tactical/alternative, crypto ETPs, single-stock, all ETNs, mandate changes (amendment A1) | 1,071 | `references/b2_universe_rules_v1.json` (checkpoint before histories) |
| Coverage | A bar on every session 2016-06-01..2026-10-30 | 1,002 | stage 1 |
| Liquidity | Median daily dollar volume ≥ USD 1 m over the warm-up | 582 + BTC, ETH | stage 1 |
| Clock correction | Closes = last regular-session 1-minute bar within 60 minutes of the close; Alpaca 1Day closes are not regular-session closes on volatile days (on 2020-03-12 the two closes of SPY differ by about 3%) (A4 item 6) | 2,620 sessions × 582 products | `data/sources/alpaca/2026-11-14-close-minutes` |
| Splices and staleness | Exclude ≥ 5 consecutive sessions without a regular-session trade (ticker reuse: PINC, XONE), no trade on the first session, or no trade in the last 60 minutes on > 1% of sessions (stale prices fake low variance; same threshold as crypto) (A4 item 6) | 25 + 1 + 46 excluded | v2 universe record |
| Cash-like | Exclude T-bill, 0–1 year, ultra-short, short-maturity and floating-rate funds: a de facto risk-free asset the protocol rules out (A4 item 6) | 9 excluded | v2 universe record |
| Near-duplicates | Forward pass in priority order; drop if \|corr\| > 0.95 with a kept product at the daily **or the weekly** horizon (calendar-week log returns), warm-up returns only. The weekly horizon catches bond funds whose daily correlation is held down by asynchronous closes and tick noise (SHY–SCHO 0.89 daily, 0.97 weekly) (A6 item 8) | 272 dropped (70 daily, 202 weekly) | v3 universe record |
| Validation | Adjusted-close returns vs the reconstruction from raw closes and actions under Alpaca's factor convention; flags beyond the cent-rounding bound (1 bp on event days); issuer resolution allowed (EWT; amendment A2) | 11 failed (mostly missing early dividends in Alpaca's action records) | v3 universe record |
| Size | Cap 200, round-robin over 20 families, bands near n − 1 avoided | p = 200 (universe `39338b95…`; v2 `8e06ae98…` superseded, 31 products exchanged) | `reports/provenance/data/b2_universe_2026-11-14_v3.json` |
| Returns | Total return (P_t s_t + d_t)/P_{t−1} − 1 from regular-session closes and dated actions; isolated no-trade sessions carry the previous close; crypto from Kraken prices at the close | 2,619 days × 200 | `reports/provenance/data/b2_panel_2026-11-14_v3.json` (panel `fb78f27b…`) |
| Extreme days | \|r\| > 0.25 listed and judged (crypto, March 2020 oil crash, KWEB 2022-03-16, SLV 2026-01-30); none on an action date. Carried no-trade sessions on action dates are listed (two dividends in 2016) and a split date stops the build | 19 days | panel record |

Crypto: Kraken OHLCVT archive (hash equal to the published
value) plus REST 240-minute candles for October 2026; price = close of the
last candle ending at or before the session close; BTC 2 and ETH 1 sessions
staler than 4 hours; Coinbase rejected on its terms.

## B2 composition note (A6 item 8)

The GMV portfolio of B2 is dominated by the short-duration bond block. Over
the warm-up, 13 products have volatility below 2% a year, and the S, LW and
QIS GMV portfolios (U and C1, n = 252 and the full 503-return warm-up; `reports/provenance/data/b2_bond_block_warmup_2026-11-14.json`) put a net weight of 0.53–1.14
on them. This is a property of a multi-asset GMV with variances spanning a
factor of about 24,000, not a data fault. B2 results are read as estimator
behaviour in a very heterogeneous-scale universe (LWZ is the relevant
secondary), and the same diagnostic is printed for the evaluation decisions.
The warm-up EDA on v3 is `reports/runs/eda/2026-11-14-dev-b2v3/`.

The Study A scale cell (A7 items 15–19) uses this profile as its D vector:
the daily standard deviations (ddof 1) of the 200 v3 series over the 503
warm-up returns 2016-06-02..2018-05-31 (already used for screening, so no new
exposure), mapped onto the A3p200 assets by one fixed permutation
(`default_rng(1729)`); sd ratio max/min about 155 (run manifest
`reports/runs/study_a_scale/2026-11-14-scale/summary.json`).

The no-trade and staleness rules use trading activity over 2016–2026, never
returns. Restricted to warm-up sessions, they would exclude 42 products
instead of 72 (record: `activity_rules_on_warmup_only`).

## Known limitations

Survivor universe (products alive in November 2026; closures since 2016
absent); vendor validation not fully independent of Alpaca; carried closes on
isolated no-trade sessions; ticker reuse without a gap would not be detected; data terms restrict publication to aggregates.
