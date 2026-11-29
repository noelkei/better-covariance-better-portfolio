# Study B2 (eval), 2018-07-02 to 2026-10-30

## Primary inference (EWC q = 4, Holm per family; amendments A4 and A6)

Joint-null family-wise error at the 5% level (size study v6, T2100, resampled B1 development pairs): variance family, tier 1, 6.8–10.2% under the rescaling null and 5.3–6.3% under the exchangeability null; R5 family, tier 1, 5.5–15.6%. Conditional on a crash in the sample the rates depend on how the null is built (4.2–6.8% and 6.9–10.7%). When crisis days dominate the influence series EWC q = 4 cannot reject (|t| at most about 1.3 for one cluster), so a significant result rests on ordinary days; the crisis share of each estimate is shown. Delta's interval is approximate: the influence series of Delta has an estimated tail index near 2 on development data (A6 item 2); Delta_abs needs finite second moments only.

### Family 1: log-variance difference Delta = log var(a) − log var(b), n = 252

| contrast | Delta [95% CI] | Holm p | tier | sign Delta_abs | sign crisis+echo | crisis share | equivalence bound | R6 prediction (sign, gap [95% CI]) |
|---|---|---|---|---|---|---|---|---|
| LW-S U | 1.204 [0.279, 2.129] | 0.022 | significant, robust (T1 check) | + | + | 0.84 | 1.915 | — |
| QIS-LW U | -0.690 [-0.755, -0.624] | 0.000 | significant, robust | − | − | 0.12 | 0.740 | -0.540 (yes) |
| SPEC-LW U | -0.616 [-0.687, -0.544] | 0.000 | significant, robust | − | − | 0.07 | 0.670 | — |
| LW-S C1 | 0.539 [0.316, 0.761] | 0.008 | significant, robust | + | + | 0.41 | 0.710 | — |
| QIS-LW C1 | -0.400 [-0.541, -0.259] | 0.006 | significant, robust | − | − | 0.31 | 0.508 | -0.350 (yes) |
| SPEC-LW C1 | -0.498 [-0.725, -0.270] | 0.008 | significant, robust | − | − | 0.46 | 0.673 | — |

B2 reading rule (A6): each contrast with LW next to its scale-equivariant LWZ counterpart (unadjusted, outside Holm):

| primary | LWZ counterpart | Delta [95% CI] | p |
|---|---|---|---|
| LW-S U | LWZ-S U | 0.393 [-0.574, 1.359] | 0.322 |
| QIS-LW U | QIS-LWZ U | 0.122 [0.031, 0.213] | 0.020 |
| SPEC-LW U | SPEC-LWZ U | 0.196 [0.120, 0.272] | 0.002 |
| LW-S C1 | LWZ-S C1 | 0.005 [-0.002, 0.013] | 0.108 |
| QIS-LW C1 | QIS-LWZ C1 | 0.133 [0.050, 0.217] | 0.011 |
| SPEC-LW C1 | SPEC-LWZ C1 | 0.035 [0.015, 0.055] | 0.008 |

Robust contrast Delta_abs (log mean absolute deviation ratio, finite second moments suffice):

| contrast | Delta_abs [95% CI] | p (unadjusted) | equivalence bound |
|---|---|---|---|
| LW-S U | 0.200 [-0.146, 0.545] | 0.184 | 0.465 |
| QIS-LW U | -0.321 [-0.486, -0.157] | 0.006 | 0.448 |
| SPEC-LW U | -0.358 [-0.626, -0.091] | 0.020 | 0.564 |
| LW-S C1 | 0.276 [0.018, 0.534] | 0.041 | 0.474 |
| QIS-LW C1 | -0.234 [-0.473, 0.006] | 0.054 | 0.418 |
| SPEC-LW C1 | -0.252 [-0.501, -0.003] | 0.048 | 0.443 |

### Family 2 (R5): ell = log Σr² − log Σv̂ = 0, n = 252, U (> 0: risk under-predicted)

| method | ell [95% CI] | Holm p | tier | sign crisis+echo | crisis share | equivalence bound | R6 prediction (gap [95% CI]) |
|---|---|---|---|---|---|---|---|
| SC | 0.859 [-0.631, 2.348] | 0.185 | not significant | + | 0.78 | 2.002 | — |
| LW | 1.533 [0.026, 3.039] | 0.143 | not significant | + | 0.89 | 2.690 | — |
| SPEC | 3.138 [0.811, 5.465] | 0.080 | not significant | + | 0.52 | 4.925 | — |
| QIS | 2.195 [-0.050, 4.440] | 0.143 | not significant | + | 0.72 | 3.919 | — |

S (descriptive; ell_S = ell_SC + log kappa by construction): ell 4.026 [2.537, 5.516].

### Appendix: tail diagnostics (A6 item 2)

Hill index (top 2.5%): daily returns 1.40–1.92; influence series of Delta 0.80–1.06; of Delta_abs 1.80–2.51. Share of sum(u²) in the top 1% of days, Delta: 0.99–1.00.

### Bond-block diagnostic (B2, A6 item 8)

13 products with warm-up volatility below 2% a year.

| strategy | mean net weight in them | mean gross weight |
|---|---|---|
| n252 S-U | 1.018 | 1.943 |
| n252 S-C1 | 0.968 | 0.968 |
| n252 LW-U | 0.573 | 0.573 |
| n252 LW-C1 | 0.760 | 0.760 |
| n252 LWZ-U | 1.072 | 1.273 |
| n252 LWZ-C1 | 0.965 | 0.965 |
| n252 QIS-U | 0.875 | 1.194 |
| n252 QIS-C1 | 0.916 | 0.916 |
| n504 S-U | 1.015 | 1.474 |
| n504 S-C1 | 0.973 | 0.973 |
| n504 LW-U | 0.668 | 0.668 |
| n504 LW-C1 | 0.833 | 0.833 |
| n504 LWZ-U | 1.082 | 1.332 |
| n504 LWZ-C1 | 0.971 | 0.971 |
| n504 QIS-U | 0.966 | 1.338 |
| n504 QIS-C1 | 0.959 | 0.959 |

Crisis windows [['2020-02-15', '2020-05-31']] plus 252 sessions after each (324 days excluded in the companion).

Annualised volatility of daily gross returns (EW for reference), by window and constraint. Calibration = realised variance / mean forecast variance; ell = log second-moment ratio (> 0: risk underpredicted). Turnover = mean one-way monthly turnover.

## Constraint U

| n | metric | S | LW | SPEC | QIS | SC | EW |
|---|---|---|---|---|---|---|---|
| 63 | ann_vol | — | 0.0358 | 0.0213 | 0.0352 | — | 0.1355 |
| 63 | calibration_ratio | — | 5.651 | 26.215 | 7.467 | — | — |
| 63 | ell | — | 1.732 | 3.270 | 2.011 | — | — |
| 63 | turnover_one_way_monthly | — | 0.418 | 0.195 | 0.487 | — | 0.016 |
| 63 | enh | — | 34.0 | 7.6 | 31.3 | — | 200.0 |
| 63 | max_drawdown_5bp | — | 0.161 | 0.081 | 0.153 | — | 0.310 |
| 126 | ann_vol | — | 0.0309 | 0.0199 | 0.0270 | — | 0.1355 |
| 126 | calibration_ratio | — | 4.603 | 21.158 | 7.037 | — | — |
| 126 | ell | — | 1.528 | 3.056 | 1.953 | — | — |
| 126 | turnover_one_way_monthly | — | 0.303 | 0.122 | 0.569 | — | 0.016 |
| 126 | enh | — | 26.1 | 6.8 | 17.7 | — | 200.0 |
| 126 | max_drawdown_5bp | — | 0.124 | 0.077 | 0.127 | — | 0.310 |
| 252 | ann_vol | 0.0160 | 0.0292 | 0.0215 | 0.0207 | 0.0160 | 0.1355 |
| 252 | calibration_ratio | 55.695 | 4.626 | 22.980 | 8.959 | 2.344 | — |
| 252 | ell | 4.026 | 1.533 | 3.138 | 2.195 | 0.859 | — |
| 252 | turnover_one_way_monthly | 1.820 | 0.194 | 0.080 | 1.020 | 1.820 | 0.016 |
| 252 | enh | 1.4 | 20.4 | 6.0 | 3.8 | 1.4 | 200.0 |
| 252 | max_drawdown_5bp | 0.077 | 0.121 | 0.083 | 0.083 | 0.077 | 0.310 |
| 504 | ann_vol | 0.0127 | 0.0244 | 0.0172 | 0.0142 | 0.0127 | 0.1355 |
| 504 | calibration_ratio | 11.280 | 3.658 | 14.001 | 5.748 | 4.107 | — |
| 504 | ell | 2.433 | 1.300 | 2.645 | 1.757 | 1.423 | — |
| 504 | turnover_one_way_monthly | 0.421 | 0.120 | 0.057 | 0.375 | 0.421 | 0.016 |
| 504 | enh | 2.3 | 16.1 | 5.4 | 2.9 | 2.3 | 200.0 |
| 504 | max_drawdown_5bp | 0.041 | 0.098 | 0.058 | 0.052 | 0.041 | 0.310 |

## Constraint C1

| n | metric | S | LW | SPEC | QIS | SC | EW |
|---|---|---|---|---|---|---|---|
| 63 | ann_vol | — | 0.0312 | 0.0224 | 0.0301 | — | 0.1355 |
| 63 | calibration_ratio | — | 1.911 | 5.718 | 2.157 | — | — |
| 63 | ell | — | 0.649 | 1.745 | 0.770 | — | — |
| 63 | turnover_one_way_monthly | — | 0.125 | 0.217 | 0.126 | — | 0.016 |
| 63 | enh | — | 26.4 | 4.1 | 24.1 | — | 200.0 |
| 63 | max_drawdown_5bp | — | 0.124 | 0.077 | 0.117 | — | 0.310 |
| 126 | ann_vol | — | 0.0283 | 0.0198 | 0.0256 | — | 0.1355 |
| 126 | calibration_ratio | — | 1.763 | 3.759 | 2.178 | — | — |
| 126 | ell | — | 0.569 | 1.327 | 0.781 | — | — |
| 126 | turnover_one_way_monthly | — | 0.072 | 0.132 | 0.090 | — | 0.016 |
| 126 | enh | — | 20.2 | 3.8 | 14.3 | — | 200.0 |
| 126 | max_drawdown_5bp | — | 0.112 | 0.067 | 0.102 | — | 0.310 |
| 252 | ann_vol | 0.0219 | 0.0287 | 0.0224 | 0.0235 | — | 0.1355 |
| 252 | calibration_ratio | 3.994 | 2.024 | 4.268 | 2.790 | — | — |
| 252 | ell | 1.387 | 0.707 | 1.453 | 1.028 | — | — |
| 252 | turnover_one_way_monthly | 0.102 | 0.048 | 0.084 | 0.088 | — | 0.016 |
| 252 | enh | 3.3 | 15.5 | 3.6 | 5.5 | — | 200.0 |
| 252 | max_drawdown_5bp | 0.079 | 0.115 | 0.082 | 0.090 | — | 0.310 |
| 504 | ann_vol | 0.0196 | 0.0263 | 0.0192 | 0.0192 | — | 0.1355 |
| 504 | calibration_ratio | 2.931 | 1.865 | 2.959 | 2.229 | — | — |
| 504 | ell | 1.078 | 0.626 | 1.088 | 0.805 | — | — |
| 504 | turnover_one_way_monthly | 0.054 | 0.032 | 0.044 | 0.051 | — | 0.016 |
| 504 | enh | 3.3 | 11.9 | 3.5 | 3.8 | — | 200.0 |
| 504 | max_drawdown_5bp | 0.065 | 0.103 | 0.064 | 0.064 | — | 0.310 |

## Constraint C2

| n | metric | S | LW | SPEC | QIS | SC | EW |
|---|---|---|---|---|---|---|---|
| 63 | ann_vol | — | 0.0810 | 0.0816 | 0.0811 | — | 0.1355 |
| 63 | calibration_ratio | — | 1.324 | 1.213 | 1.238 | — | — |
| 63 | ell | — | 0.282 | 0.195 | 0.215 | — | — |
| 63 | turnover_one_way_monthly | — | 0.093 | 0.090 | 0.093 | — | 0.016 |
| 63 | enh | — | 101.2 | 101.0 | 101.2 | — | 200.0 |
| 63 | max_drawdown_5bp | — | 0.227 | 0.231 | 0.228 | — | 0.310 |
| 126 | ann_vol | — | 0.0804 | 0.0812 | 0.0805 | — | 0.1355 |
| 126 | calibration_ratio | — | 1.212 | 1.138 | 1.153 | — | — |
| 126 | ell | — | 0.195 | 0.131 | 0.144 | — | — |
| 126 | turnover_one_way_monthly | — | 0.055 | 0.054 | 0.054 | — | 0.016 |
| 126 | enh | — | 101.0 | 100.9 | 101.0 | — | 200.0 |
| 126 | max_drawdown_5bp | — | 0.225 | 0.228 | 0.226 | — | 0.310 |
| 252 | ann_vol | 0.0811 | 0.0811 | 0.0815 | 0.0811 | — | 0.1355 |
| 252 | calibration_ratio | 1.112 | 1.172 | 1.113 | 1.128 | — | — |
| 252 | ell | 0.108 | 0.161 | 0.109 | 0.123 | — | — |
| 252 | turnover_one_way_monthly | 0.033 | 0.033 | 0.034 | 0.033 | — | 0.016 |
| 252 | enh | 100.8 | 100.9 | 100.8 | 100.8 | — | 200.0 |
| 252 | max_drawdown_5bp | 0.229 | 0.229 | 0.229 | 0.228 | — | 0.310 |
| 504 | ann_vol | 0.0811 | 0.0811 | 0.0813 | 0.0811 | — | 0.1355 |
| 504 | calibration_ratio | 1.095 | 1.136 | 1.094 | 1.103 | — | — |
| 504 | ell | 0.092 | 0.129 | 0.091 | 0.099 | — | — |
| 504 | turnover_one_way_monthly | 0.025 | 0.025 | 0.024 | 0.025 | — | 0.016 |
| 504 | enh | 100.9 | 101.0 | 100.8 | 100.9 | — | 200.0 |
| 504 | max_drawdown_5bp | 0.227 | 0.227 | 0.227 | 0.227 | — | 0.310 |

## EW common-target forecasts (QLIKE, ell)

| n | S | LW | SPEC | QIS |
|---|---|---|---|---|
| 63 | — / — | -8.2148 / 0.094 | -8.3235 / 0.007 | -8.2924 / 0.009 |
| 126 | — / — | -7.9994 / 0.051 | -8.0707 / -0.008 | -8.0470 / -0.008 |
| 252 | -8.0899 / -0.022 | -8.0624 / 0.032 | -8.0718 / -0.009 | -8.0716 / -0.008 |
| 504 | -8.1496 / 0.000 | -8.1413 / 0.038 | -8.1315 / 0.003 | -8.1427 / 0.007 |
