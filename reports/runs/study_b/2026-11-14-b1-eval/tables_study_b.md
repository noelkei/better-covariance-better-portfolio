# Study B1 (eval), 1990-01-02 to 2024-12-31

## Primary inference (EWC q = 4, Holm per family; amendments A4 and A6)

Joint-null family-wise error at the 5% level (size study v6, T8817, resampled B1 development pairs): variance family, tier 1, 4.7–6.7% under the rescaling null and 5.1–5.9% under the exchangeability null; R5 family, tier 1, 3.5–8.1%. Conditional on a crash in the sample the rates depend on how the null is built (3.3–4.1% and 5.2–5.9%). When crisis days dominate the influence series EWC q = 4 cannot reject (|t| at most about 1.3 for one cluster), so a significant result rests on ordinary days; the crisis share of each estimate is shown. Delta's interval is approximate: the influence series of Delta has an estimated tail index near 2 on development data (A6 item 2); Delta_abs needs finite second moments only.

### Family 1: log-variance difference Delta = log var(a) − log var(b), n = 252

| contrast | Delta [95% CI] | Holm p | tier | sign Delta_abs | sign crisis+echo | crisis share | equivalence bound | R6 prediction (sign, gap [95% CI]) |
|---|---|---|---|---|---|---|---|---|
| LW-S U | -0.059 [-0.077, -0.041] | 0.005 | significant, robust | − | − | -0.02 | 0.073 | -0.030 (yes, -0.029 [-0.047, -0.011]) |
| QIS-LW U | 0.001 [-0.014, 0.017] | 1.000 | not significant | − | − | — | 0.013 | -0.013 (no, +0.014 [-0.001, +0.030]) |
| SPEC-LW U | 0.233 [0.088, 0.377] | 0.055 | not significant | + | + | 0.36 | 0.343 | +0.095 (yes, +0.138 [-0.007, +0.282]) |
| LW-S C1 | -0.001 [-0.010, 0.008] | 1.000 | not significant | − | + | — | 0.008 | +0.009 (no, -0.010 [-0.019, -0.001]) |
| QIS-LW C1 | -0.000 [-0.006, 0.005] | 1.000 | not significant | + | + | — | 0.004 | +0.022 (no, -0.022 [-0.028, -0.017]) |
| SPEC-LW C1 | -0.002 [-0.035, 0.030] | 1.000 | not significant | + | + | — | 0.027 | +0.030 (no, -0.032 [-0.065, -0.000]) |

Robust contrast Delta_abs (log mean absolute deviation ratio, finite second moments suffice):

| contrast | Delta_abs [95% CI] | p (unadjusted) | equivalence bound |
|---|---|---|---|
| LW-S U | -0.037 [-0.050, -0.023] | 0.002 | 0.047 |
| QIS-LW U | -0.002 [-0.012, 0.007] | 0.525 | 0.009 |
| SPEC-LW U | 0.080 [0.011, 0.150] | 0.033 | 0.134 |
| LW-S C1 | -0.000 [-0.006, 0.006] | 0.961 | 0.005 |
| QIS-LW C1 | 0.001 [-0.002, 0.004] | 0.389 | 0.004 |
| SPEC-LW C1 | 0.003 [-0.006, 0.011] | 0.434 | 0.009 |

### Family 2 (R5): ell = log Σr² − log Σv̂ = 0, n = 252, U (> 0: risk under-predicted)

| method | ell [95% CI] | Holm p | tier | sign crisis+echo | crisis share | equivalence bound | R6 prediction (gap [95% CI]) |
|---|---|---|---|---|---|---|---|
| SC | 0.291 [0.238, 0.343] | 0.000 | significant, robust | + | 0.41 | 0.331 | Gaussian 0.00 (gap +0.291); t(5) 0.25 (gap +0.045 [-0.008, +0.097]) |
| LW | 0.525 [0.457, 0.592] | 0.000 | significant, robust | + | 0.17 | 0.577 | Gaussian 0.32 (gap +0.205); t(5) 0.42 (gap +0.100 [+0.032, +0.167]) |
| SPEC | 0.908 [0.425, 1.392] | 0.006 | significant, robust | + | 0.24 | 1.279 | Gaussian 0.59 (gap +0.318); t(5) 0.65 (gap +0.259 [-0.224, +0.743]) |
| QIS | 0.537 [0.458, 0.617] | 0.000 | significant, robust | + | 0.24 | 0.598 | Gaussian 0.22 (gap +0.317); t(5) 0.42 (gap +0.118 [+0.039, +0.198]) |

S (descriptive; ell_S = ell_SC + log kappa by construction): ell 0.720 [0.668, 0.772].

### Appendix: tail diagnostics (A6 item 2)

Hill index (top 2.5%): daily returns 2.65–3.08; influence series of Delta 1.36–1.59; of Delta_abs 2.65–3.39. Share of sum(u²) in the top 1% of days, Delta: 0.75–0.79.

Crisis windows [['2008-09-01', '2009-06-30'], ['2020-02-15', '2020-05-31']] plus 252 sessions after each (785 days excluded in the companion).

Annualised volatility of daily gross returns (EW for reference), by window and constraint. Calibration = realised variance / mean forecast variance; ell = log second-moment ratio (> 0: risk underpredicted). Turnover = mean one-way monthly turnover.

## Constraint U

| n | metric | S | LW | SPEC | QIS | SC | EW |
|---|---|---|---|---|---|---|---|
| 63 | ann_vol | 0.2130 | 0.1199 | 0.1263 | 0.1189 | 0.2130 | 0.1772 |
| 63 | calibration_ratio | 26.323 | 2.724 | 3.734 | 2.609 | 1.247 | — |
| 63 | ell | 3.270 | 1.004 | 1.319 | 0.960 | 0.220 | — |
| 63 | turnover_one_way_monthly | 5.291 | 1.101 | 0.553 | 1.071 | 5.291 | 0.017 |
| 63 | enh | 0.4 | 3.9 | 4.0 | 4.6 | 0.4 | 49.0 |
| 63 | max_drawdown_5bp | 0.906 | 0.460 | 0.450 | 0.451 | 0.906 | 0.572 |
| 126 | ann_vol | 0.1269 | 0.1149 | 0.1275 | 0.1141 | 0.1269 | 0.1772 |
| 126 | calibration_ratio | 3.454 | 2.049 | 3.117 | 2.009 | 1.294 | — |
| 126 | ell | 1.241 | 0.719 | 1.138 | 0.699 | 0.259 | — |
| 126 | turnover_one_way_monthly | 1.396 | 0.739 | 0.378 | 0.670 | 1.396 | 0.017 |
| 126 | enh | 1.3 | 3.1 | 3.6 | 3.8 | 1.3 | 49.0 |
| 126 | max_drawdown_5bp | 0.459 | 0.405 | 0.415 | 0.412 | 0.459 | 0.572 |
| 252 | ann_vol | 0.1161 | 0.1127 | 0.1266 | 0.1128 | 0.1161 | 0.1772 |
| 252 | calibration_ratio | 2.051 | 1.687 | 2.476 | 1.708 | 1.335 | — |
| 252 | ell | 0.720 | 0.525 | 0.908 | 0.537 | 0.291 | — |
| 252 | turnover_one_way_monthly | 0.606 | 0.444 | 0.256 | 0.430 | 0.606 | 0.017 |
| 252 | enh | 1.8 | 2.8 | 3.2 | 3.1 | 1.8 | 49.0 |
| 252 | max_drawdown_5bp | 0.424 | 0.386 | 0.377 | 0.408 | 0.424 | 0.572 |
| 504 | ann_vol | 0.1149 | 0.1136 | 0.1286 | 0.1138 | 0.1149 | 0.1772 |
| 504 | calibration_ratio | 1.650 | 1.512 | 2.128 | 1.538 | 1.347 | — |
| 504 | ell | 0.502 | 0.415 | 0.757 | 0.432 | 0.300 | — |
| 504 | turnover_one_way_monthly | 0.308 | 0.260 | 0.212 | 0.264 | 0.308 | 0.017 |
| 504 | enh | 2.1 | 2.6 | 2.9 | 2.8 | 2.1 | 49.0 |
| 504 | max_drawdown_5bp | 0.384 | 0.360 | 0.362 | 0.370 | 0.384 | 0.572 |

## Constraint C1

| n | metric | S | LW | SPEC | QIS | SC | EW |
|---|---|---|---|---|---|---|---|
| 63 | ann_vol | 0.1258 | 0.1264 | 0.1246 | 0.1264 | — | 0.1772 |
| 63 | calibration_ratio | 1.430 | 1.415 | 1.373 | 1.391 | — | — |
| 63 | ell | 0.360 | 0.349 | 0.320 | 0.332 | — | — |
| 63 | turnover_one_way_monthly | 0.352 | 0.315 | 0.304 | 0.299 | — | 0.017 |
| 63 | enh | 4.9 | 7.7 | 5.2 | 8.4 | — | 49.0 |
| 63 | max_drawdown_5bp | 0.432 | 0.438 | 0.432 | 0.438 | — | 0.572 |
| 126 | ann_vol | 0.1241 | 0.1244 | 0.1241 | 0.1247 | — | 0.1772 |
| 126 | calibration_ratio | 1.269 | 1.262 | 1.257 | 1.254 | — | — |
| 126 | ell | 0.240 | 0.235 | 0.231 | 0.229 | — | — |
| 126 | turnover_one_way_monthly | 0.204 | 0.189 | 0.180 | 0.181 | — | 0.017 |
| 126 | enh | 4.9 | 6.5 | 5.0 | 7.0 | — | 49.0 |
| 126 | max_drawdown_5bp | 0.439 | 0.430 | 0.441 | 0.427 | — | 0.572 |
| 252 | ann_vol | 0.1239 | 0.1239 | 0.1237 | 0.1238 | — | 0.1772 |
| 252 | calibration_ratio | 1.188 | 1.181 | 1.173 | 1.172 | — | — |
| 252 | ell | 0.174 | 0.168 | 0.162 | 0.161 | — | — |
| 252 | turnover_one_way_monthly | 0.113 | 0.108 | 0.103 | 0.105 | — | 0.017 |
| 252 | enh | 4.9 | 5.8 | 4.9 | 6.0 | — | 49.0 |
| 252 | max_drawdown_5bp | 0.420 | 0.412 | 0.415 | 0.409 | — | 0.572 |
| 504 | ann_vol | 0.1255 | 0.1254 | 0.1255 | 0.1252 | — | 0.1772 |
| 504 | calibration_ratio | 1.165 | 1.162 | 1.147 | 1.152 | — | — |
| 504 | ell | 0.155 | 0.152 | 0.140 | 0.144 | — | — |
| 504 | turnover_one_way_monthly | 0.065 | 0.063 | 0.064 | 0.063 | — | 0.017 |
| 504 | enh | 4.8 | 5.3 | 4.7 | 5.4 | — | 49.0 |
| 504 | max_drawdown_5bp | 0.408 | 0.409 | 0.399 | 0.406 | — | 0.572 |

## Constraint C2

| n | metric | S | LW | SPEC | QIS | SC | EW |
|---|---|---|---|---|---|---|---|
| 63 | ann_vol | 0.1451 | 0.1450 | 0.1457 | 0.1449 | — | 0.1772 |
| 63 | calibration_ratio | 1.144 | 1.229 | 1.139 | 1.191 | — | — |
| 63 | ell | 0.137 | 0.208 | 0.132 | 0.176 | — | — |
| 63 | turnover_one_way_monthly | 0.140 | 0.139 | 0.131 | 0.136 | — | 0.017 |
| 63 | enh | 25.3 | 25.5 | 25.4 | 25.5 | — | 49.0 |
| 63 | max_drawdown_5bp | 0.527 | 0.527 | 0.532 | 0.526 | — | 0.572 |
| 126 | ann_vol | 0.1446 | 0.1446 | 0.1458 | 0.1446 | — | 0.1772 |
| 126 | calibration_ratio | 1.095 | 1.145 | 1.096 | 1.122 | — | — |
| 126 | ell | 0.092 | 0.137 | 0.094 | 0.117 | — | — |
| 126 | turnover_one_way_monthly | 0.089 | 0.088 | 0.084 | 0.087 | — | 0.017 |
| 126 | enh | 25.3 | 25.5 | 25.4 | 25.5 | — | 49.0 |
| 126 | max_drawdown_5bp | 0.512 | 0.512 | 0.520 | 0.511 | — | 0.572 |
| 252 | ann_vol | 0.1444 | 0.1444 | 0.1456 | 0.1443 | — | 0.1772 |
| 252 | calibration_ratio | 1.062 | 1.092 | 1.056 | 1.074 | — | — |
| 252 | ell | 0.062 | 0.090 | 0.057 | 0.073 | — | — |
| 252 | turnover_one_way_monthly | 0.058 | 0.058 | 0.054 | 0.057 | — | 0.017 |
| 252 | enh | 25.4 | 25.5 | 25.4 | 25.4 | — | 49.0 |
| 252 | max_drawdown_5bp | 0.510 | 0.510 | 0.517 | 0.510 | — | 0.572 |
| 504 | ann_vol | 0.1450 | 0.1450 | 0.1464 | 0.1449 | — | 0.1772 |
| 504 | calibration_ratio | 1.050 | 1.069 | 1.042 | 1.055 | — | — |
| 504 | ell | 0.051 | 0.068 | 0.043 | 0.055 | — | — |
| 504 | turnover_one_way_monthly | 0.039 | 0.038 | 0.038 | 0.038 | — | 0.017 |
| 504 | enh | 25.4 | 25.4 | 25.5 | 25.4 | — | 49.0 |
| 504 | max_drawdown_5bp | 0.513 | 0.513 | 0.512 | 0.513 | — | 0.572 |

## EW common-target forecasts (QLIKE, ell)

| n | S | LW | SPEC | QIS |
|---|---|---|---|---|
| 63 | -8.1798 / 0.007 | -8.1213 / 0.088 | -8.1767 / 0.017 | -8.1430 / 0.050 |
| 126 | -8.1356 / 0.000 | -8.1108 / 0.050 | -8.1340 / 0.008 | -8.1210 / 0.023 |
| 252 | -8.1258 / -0.003 | -8.1163 / 0.027 | -8.1237 / 0.003 | -8.1215 / 0.006 |
| 504 | -8.0733 / -0.001 | -8.0685 / 0.017 | -8.0708 / 0.004 | -8.0719 / 0.002 |
