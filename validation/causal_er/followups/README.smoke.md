# Causal exposure-response follow-ups: dynamic regimes, competing events, censoring, doubly robust estimators and the joint route (issue #338)

> **Smoke slice.** This page is the reduced run of this study at the current tree, rewritten by `just validation`. The full study is [`README.md`](README.md), regenerated on demand by `just causal-er-followups`; a smoke run never writes it.

<!-- setup:start -->
2 trials of 100 subjects per discrete arm (200 for the doubly robust arm), 10 draws per subject, a reference population of 4000; 1 trials of 60 subjects per joint design. Run at a working tree based at `16257348e9` with uncommitted changes to the code; 57 s.
<!-- setup:end -->

<!-- dynamic:start -->
| regime | rule fired (mean fraction) | MANTRA bias (RMSE) | oracle, rule after draw | mutant, rule before draw | MANTRA − oracle |
|---|---:|---:|---:|---:|---:|
| `e2_hold` | 0.57 | -2.08 (5.03) | -2.28 (4.83) | +3.04 (3.76) | +0.20 (0.39) |
| `e2_step` | 0.70 | +1.82 (1.89) | +1.82 (1.82) | +4.22 (4.33) | +0.00 (0.63) |
| `dose_hold` | 0.56 | -2.11 (5.18) | — | — | — |
| `dose_half` | 0.63 | +0.54 (3.32) | — | — | — |
<!-- dynamic:end -->

<!-- competing:start -->
| level | total effect | competing incidence | controlled direct effect | blind hazard, read as the total effect | blind hazard, read as the CDE | oracle total effect | MANTRA − oracle |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | -1.67 (2.83) | +3.31 (3.38) | +0.64 (5.66) | +13.18 (14.11) | -3.77 (6.13) | -1.72 (3.25) | +0.05 (0.47) |
| 2 | +5.61 (7.11) | -1.26 (4.16) | +9.91 (10.13) | +30.83 (30.94) | +5.73 (6.42) | +5.45 (6.78) | +0.16 (0.36) |
<!-- competing:end -->

<!-- censoring:start -->
**dropout on the biomarker (missing at random)**, 65.5 subjects dropped per trial:

| level | weighted (shift 0) | unweighted | oracle weighted | oracle unweighted | MANTRA − oracle | range brackets truth |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | -3.49 (3.93) | -3.77 (4.52) | -4.15 (4.34) | -4.44 (4.87) | +0.65 (0.84) | 1.00 |
| 2 | -3.75 (4.06) | -3.87 (4.12) | -4.29 (4.86) | -4.42 (4.91) | +0.54 (0.90) | 1.00 |

Tipping point at e = 2 (bias at each declared log-odds shift of dropout for a subject whose next interval holds the event):

| shift | -2 | -1 | +0 | +1 | +2 |
|---|---:|---:|---:|---:|---:|
| bias (pp) | -6.52 | -5.74 | -3.75 | +0.91 | +9.76 |

**dropout on the next interval's event (not at random)**, 72.5 subjects dropped per trial:

| level | weighted (shift 0) | unweighted | oracle weighted | oracle unweighted | MANTRA − oracle | range brackets truth |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | -21.34 (21.34) | -20.05 (20.05) | -21.68 (21.68) | -20.43 (20.43) | +0.34 (0.38) | 0.00 |
| 2 | -17.28 (22.44) | -16.60 (21.83) | -17.47 (22.83) | -16.82 (22.27) | +0.19 (0.43) | 0.50 |

Tipping point at e = 2 (bias at each declared log-odds shift of dropout for a subject whose next interval holds the event):

| shift | -2 | -1 | +0 | +1 | +2 |
|---|---:|---:|---:|---:|---:|
| bias (pp) | -20.41 | -19.54 | -17.28 | -11.82 | -0.73 |
<!-- censoring:end -->

<!-- doubly_robust:start -->
| estimator | bin e=1.0 | bin e=1.5 | shift up | shift down | mean IC SE / empirical SD |
|---|---:|---:|---:|---:|---:|
| `aipw_bin` | -14.15 (18.49) | -1.31 (1.44) | — | — | 1.80 |
| `tmle_bin` | -6.35 (7.43) | -1.47 (1.48) | — | — | 2.65 |
| `tmle_bin_misspecified` | -6.20 (7.17) | -1.48 (2.27) | — | — | 2.01 |
| `aipw_shift` | — | — | +0.77 (1.11) | -4.45 (6.24) | 1.53 |
| `tmle_shift` | — | — | +0.98 (1.19) | -4.06 (5.71) | 1.64 |
| `tmle_shift_crossfit` | — | — | +1.20 (1.52) | -4.17 (5.77) | 1.55 |

The independent sequential regressions on the same rows (bias (RMSE), pp):

| estimator | outcome regression | bin e=1.0 | bin e=1.5 | shift up | shift down |
|---|---|---:|---:|---:|---:|
| oracle AIPW | correct | -14.15 (18.49) | -1.31 (1.44) | +0.77 (1.11) | -4.45 (6.24) |
| oracle AIPW | misspecified | -15.50 (19.02) | -1.63 (2.71) | +1.68 (2.49) | -6.16 (7.26) |
| oracle plug-in | correct | +1.24 (2.18) | +1.06 (1.71) | +2.89 (3.17) | -2.21 (2.84) |
| oracle plug-in | misspecified | +4.42 (4.80) | -0.08 (1.15) | -0.41 (1.48) | +1.04 (2.01) |
| oracle TMLE | correct | -6.35 (7.43) | -1.47 (1.48) | +0.98 (1.19) | -4.06 (5.71) |
| oracle TMLE | misspecified | -6.20 (7.17) | -1.48 (2.27) | +1.17 (1.81) | -5.01 (6.11) |

MANTRA − oracle on the same estimator (pp): aipw_bin 1.0: -0.00; aipw_bin 1.5: -0.00; tmle_bin 1.0: -0.00; tmle_bin 1.5: -0.00; tmle_shift up: +0.00; tmle_shift down: -0.00

Fraction of reference subject-intervals the binned regime could not reach by rejection (a positivity gap of the bin): bin1: 0.000, bin15: 0.000
<!-- doubly_robust:end -->

<!-- joint:start -->
Weak PK design (one concentration per subject), 1 trials, 1 joint fits converged, 46.0 events per trial, 24 s per joint route:

| level | joint route | two-step plug-in | oracle joint (same fit) | typical-subject mutant | MANTRA − oracle | mean MC SE (pp) |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | +13.18 (13.18) | +18.18 (18.18) | +13.78 (13.78) | +17.04 (17.04) | -0.60 (0.60) | 0.68 |
| 2 | +6.04 (6.04) | +6.05 (6.05) | +6.53 (6.53) | +10.04 (10.04) | -0.49 (0.49) | 0.56 |

Rich PK design (three concentrations per interval), 1 trials: the discrete-time estimate as the grid refines. Bias against the truth, then the discrete estimate's distance from the joint route's estimate on the same trial.

| level | joint route | discrete, width 1 | width 1/2 | width 1/4 | discrete − joint, width 1 | width 1/2 | width 1/4 |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | -13.53 (13.53) | -11.91 (11.91) | -13.61 (13.61) | -15.55 (15.55) | +1.62 (1.62) | -0.08 (0.08) | -2.02 (2.02) |
| 2 | -11.16 (11.16) | -9.07 (9.07) | -11.00 (11.00) | -13.14 (13.14) | +2.09 (2.09) | +0.16 (0.16) | -1.98 (1.98) |
<!-- joint:end -->

<!-- denominators:start -->
| arm | replicates | with a failed stage | oracle failures |
|---|---:|---:|---:|
| dynamic | 2 | 0 | 0 |
| competing | 2 | 0 | 0 |
| censoring | 2 | 0 | 0 |
| doubly_robust | 2 | 0 | 0 |
| joint | 2 | 0 | 0 |
<!-- denominators:end -->

<!-- figures:start -->
![Bias by arm: dynamic regimes, competing events, censoring](assets/discrete_arms-smoke.png)

![The doubly robust estimators against the plug-in](assets/doubly_robust-smoke.png)

![The joint route, the two-step plug-in and the grid refinement](assets/joint-smoke.png)
<!-- figures:end -->

<!-- evidence-tier: smoke -->
