# Calibrated two-model discrimination (issue #238)

> **Smoke slice.** This page is the reduced run of this study at the current tree, rewritten by `just validation`. The full study is [`README.md`](README.md), regenerated on demand by `just model-discrimination-study`; a smoke run never writes it.

<!-- reference:start -->
| Reference check | Result |
|---|---:|
| closed-form level and power inside the simple pair's intervals | passes |
| nested type-I error of the empirical rule inside the binomial region of 0.05 (n12_rich 0/8 in [0, 2]; n24_rich 0/8 in [0, 2]) | passes |
| one report at 1, 2 and 8 threads and resumed from 13 of 25 checkpoint lines (8 replicates) | passes |
<!-- reference:end -->

<!-- simple:start -->
Threshold 0.9689 on `l_B - l_A` (per-subject squared distance 0.6356).

| Generator | Rate | Replicates | Closed form | Study |
|---|---|---:|---:|---:|
| under_a | type one error | 400 | 0.0500 | 0.050 [0.031, 0.076] |
| under_b | power | 400 | 0.8096 | 0.800 [0.757, 0.838] |
<!-- simple:end -->

<!-- nested:start -->
| Design | Cell | Empirical 95% critical value | Rate | Empirical rule | Chi-square rule (3.841) | Failed |
|---|---|---:|---:|---:|---:|---:|
| n12_rich | null/declared | 3.147 [1.374, ] | type one error | 0.000 [0.000, 0.369] | 0.000 [0.000, 0.369] | 0 |
| n12_rich | effect/beta_0_5 | 3.147 [1.374, ] | power | 0.250 [0.032, 0.651] | 0.250 [0.032, 0.651] | 0 |
| n12_rich | effect/beta_0_75 | 3.147 [1.374, ] | power | 0.625 [0.245, 0.915] | 0.500 [0.157, 0.843] | 0 |
| n24_rich | null/declared | 3.453 [2.170, ] | type one error | 0.000 [0.000, 0.369] | 0.000 [0.000, 0.369] | 0 |
| n24_rich | effect/beta_0_5 | 3.453 [2.170, ] | power | 0.375 [0.085, 0.755] | 0.375 [0.085, 0.755] | 0 |
| n24_rich | effect/beta_0_75 | 3.453 [2.170, ] | power | 0.750 [0.349, 0.968] | 0.625 [0.245, 0.915] | 0 |
<!-- nested:end -->

<!-- boundary:start -->
| Design | Cell | Empirical 95% critical value | Rate | Empirical rule | 5.991 (chi-square 2) | 5.138 (mixture 1:2) | 3.841 (chi-square 1) | 2.706 (mixture 0:1) | Failed |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| n12_rich | null | 1.437 [1.061, ] | type one error | 0.250 [0.032, 0.651] | 0.000 | 0.000 | 0.125 | 0.125 | 0 |
| n12_rich | variance | 1.437 [1.061, ] | power | 1.000 [0.631, 1.000] | 1.000 | 1.000 | 1.000 | 1.000 | 0 |
| n24_rich | null | 2.324 [1.888, ] | type one error | 0.250 [0.032, 0.651] | 0.000 | 0.000 | 0.125 | 0.250 | 0 |
| n24_rich | variance | 2.324 [1.888, ] | power | 1.000 [0.631, 1.000] | 1.000 | 1.000 | 1.000 | 1.000 | 0 |

The empirical rule's rejections under A against the binomial region of 0.05: n12_rich 2/8 (inside [0, 2]); n24_rich 2/8 (inside [0, 2]).
<!-- boundary:end -->

<!-- error:start -->
| Rule | Design | Generator | Replicates | Prefer A | Prefer B | Indeterminate | Failed |
|---|---|---|---:|---:|---:|---:|---:|
| vuong | n12_rich | under_a | 8 | 1.000 | 0.000 | 0.000 | 0.000 |
| vuong | n12_rich | under_b | 8 | 0.000 | 1.000 | 0.000 | 0.000 |
| vuong | n12_rich | neither | 8 | 0.000 | 0.750 | 0.250 | 0.000 |
| vuong | n24_rich | under_a | 8 | 1.000 | 0.000 | 0.000 | 0.000 |
| vuong | n24_rich | under_b | 8 | 0.000 | 1.000 | 0.000 | 0.000 |
| vuong | n24_rich | neither | 8 | 0.000 | 0.875 | 0.125 | 0.000 |
| aic | n12_rich | under_a | 8 | 1.000 | 0.000 | 0.000 | 0.000 |
| aic | n12_rich | under_b | 8 | 0.000 | 1.000 | 0.000 | 0.000 |
| aic | n12_rich | neither | 8 | 0.000 | 1.000 | 0.000 | 0.000 |
| aic | n24_rich | under_a | 8 | 1.000 | 0.000 | 0.000 | 0.000 |
| aic | n24_rich | under_b | 8 | 0.000 | 1.000 | 0.000 | 0.000 |
| aic | n24_rich | neither | 8 | 0.000 | 1.000 | 0.000 | 0.000 |
| bic | n12_rich | under_a | 8 | 1.000 | 0.000 | 0.000 | 0.000 |
| bic | n12_rich | under_b | 8 | 0.000 | 1.000 | 0.000 | 0.000 |
| bic | n12_rich | neither | 8 | 0.000 | 1.000 | 0.000 | 0.000 |
| bic | n24_rich | under_a | 8 | 1.000 | 0.000 | 0.000 | 0.000 |
| bic | n24_rich | under_b | 8 | 0.000 | 1.000 | 0.000 | 0.000 |
| bic | n24_rich | neither | 8 | 0.000 | 1.000 | 0.000 | 0.000 |
<!-- error:end -->

<!-- overlap:start -->
| Design | Generator | Replicates | Prefer A | Prefer B | Indeterminate | Failed |
|---|---|---:|---:|---:|---:|---:|
| n12_rich | same_law | 8 | 0.000 | 0.000 | 1.000 | 0.000 |
| n12_rich | clearance/beta_0_75 | 8 | 0.125 | 0.000 | 0.750 | 0.125 |
| n12_rich | volume/beta_1 | 8 | 0.000 | 0.250 | 0.750 | 0.000 |
| n24_rich | same_law | 8 | 0.000 | 0.000 | 1.000 | 0.000 |
| n24_rich | clearance/beta_0_75 | 8 | 0.000 | 0.000 | 1.000 | 0.000 |
| n24_rich | volume/beta_1 | 8 | 0.000 | 0.875 | 0.125 | 0.000 |

Under the same law, the indeterminate replicates by reason: `indistinguishable` 14, `neither_rejected` 2.
<!-- overlap:end -->

<!-- endpoint:start -->
| Policy | Replicates | Prefer A | Prefer B | Indeterminate | Failed | Failures |
|---|---:|---:|---:|---:|---:|---:|
| joint log score | 3 | 1.000 | 0.000 | 0.000 | 0.000 |  |
| weights parent only | 3 | 1.000 | 0.000 | 0.000 | 0.000 |  |
| weights parent 3 to 1 | 3 | 1.000 | 0.000 | 0.000 | 0.000 |  |
| weights equal | 3 | 1.000 | 0.000 | 0.000 | 0.000 |  |
| weights metabolite 3 to 1 | 3 | 0.000 | 1.000 | 0.000 | 0.000 |  |
| weights metabolite only | 3 | 0.000 | 1.000 | 0.000 | 0.000 |  |
| without PARENT | 2 | 0.000 | 0.000 | 0.000 | 1.000 | fit_not_converged_a 2 |
| without METABOLITE | 2 | 0.500 | 0.000 | 0.000 | 0.500 | fit_not_converged_a 1 |

Mean endpoint terms `D_A - D_B` (conditional data NLL at each fit's joint mode) in the joint analysis: `PARENT` -188.1 (lower under B in 0 of 3); `METABOLITE` +99.8 (lower under B in 3 of 3). The endpoints disagree in 3 of 3 replicates.
<!-- endpoint:end -->

<!-- site:start -->
| Design | Generator | Replicates | Prefer A | Prefer B | Indeterminate | Failed |
|---|---|---:|---:|---:|---:|---:|
| template | null | 8 | 0.000 | 0.000 | 1.000 | 0.000 |
| template | effect/beta_0_75 | 8 | 0.000 | 0.750 | 0.125 | 0.125 |

The mapped analysis of the same pair:

- `null`: a null scenario: the statistic's null law comes from refitting at the design's size, which a mapped analysis does not do
- `effect`: the independent unit is not the subject (model a has a group-level random effect): the large dataset replicates the design's subjects, never its groups, and resampling subjects would treat dependent terms as independent
<!-- site:end -->

<!-- accelerators:start -->
| Pair | Design | Cell | Method | Study | Accelerator | Error | Fits | Iterations | Not assessed |
|---|---|---|---|---:|---:|---:|---:|---:|---:|
| nested | n12_rich | effect/beta_0_5 | mapped | 0.250 [0.032, 0.651] | 0.195 (se 0.085) | -0.055 | 2 / 16 | 13 / 96 |  |
| nested | n12_rich | effect/beta_0_5 | estimated | 0.250 [0.032, 0.651] | 0.165 [0.067, 0.363] | -0.085 | 24 / 16 | 144 / 96 |  |
| nested | n12_rich | effect/beta_0_5 | local | 0.250 [0.032, 0.651] | 0.245 | -0.005 | 0 / 16 | 0 / 96 |  |
| nested | n12_rich | effect/beta_0_75 | mapped | 0.500 [0.157, 0.843] | 0.510 (se 0.133) | +0.010 | 2 / 16 | 14 / 106 |  |
| nested | n12_rich | effect/beta_0_75 | estimated | 0.500 [0.157, 0.843] | 0.417 [0.211, 0.535] | -0.083 | 24 / 16 | 159 / 106 |  |
| nested | n12_rich | effect/beta_0_75 | local | 0.500 [0.157, 0.843] | 0.476 | -0.024 | 0 / 16 | 0 / 106 |  |
| nested | n24_rich | effect/beta_0_5 | mapped | 0.375 [0.085, 0.755] | 0.740 (se 0.250) | +0.365 | 2 / 16 | 13 / 95 |  |
| nested | n24_rich | effect/beta_0_5 | estimated | 0.375 [0.085, 0.755] | 0.403 [0.218, 0.567] | +0.028 | 24 / 16 | 142 / 95 |  |
| nested | n24_rich | effect/beta_0_5 | local | 0.375 [0.085, 0.755] | 0.433 | +0.058 | 0 / 16 | 0 / 95 |  |
| nested | n24_rich | effect/beta_0_75 | mapped | 0.625 [0.245, 0.915] | 0.900 (se 0.145) | +0.275 | 2 / 16 | 16 / 106 |  |
| nested | n24_rich | effect/beta_0_75 | estimated | 0.625 [0.245, 0.915] | 0.726 [0.575, 0.835] | +0.101 | 24 / 16 | 159 / 106 |  |
| nested | n24_rich | effect/beta_0_75 | local | 0.625 [0.245, 0.915] | 0.766 | +0.141 | 0 / 16 | 0 / 106 |  |
| error | n12_rich | under_a | mapped | 1.000 [0.631, 1.000] | 0.990 (se 0.013) | -0.010 | 2 / 16 | 13 / 97 |  |
| error | n12_rich | under_a | estimated | 1.000 [0.631, 1.000] |  |  |  |  | Error: validation error: the parametric accelerators read a likelihood-ratio statistic of  |
| error | n12_rich | under_a | local | 1.000 [0.631, 1.000] |  |  | 0 / 16 |  | Error: validation error: the parametric accelerators read a likelihood-ratio statistic of  |
| error | n12_rich | under_b | mapped | 1.000 [0.631, 1.000] | 1.000 (se 0.000) | +0.000 | 2 / 16 | 15 / 151 |  |
| error | n12_rich | under_b | estimated | 1.000 [0.631, 1.000] |  |  |  |  | Error: validation error: the parametric accelerators read a likelihood-ratio statistic of  |
| error | n12_rich | under_b | local | 1.000 [0.631, 1.000] |  |  | 0 / 16 |  | Error: validation error: the parametric accelerators read a likelihood-ratio statistic of  |
| error | n24_rich | under_a | mapped | 1.000 [0.631, 1.000] | 1.000 (se 0.000) | +0.000 | 2 / 16 | 13 / 99 |  |
| error | n24_rich | under_a | estimated | 1.000 [0.631, 1.000] |  |  |  |  | Error: validation error: the parametric accelerators read a likelihood-ratio statistic of  |
| error | n24_rich | under_a | local | 1.000 [0.631, 1.000] |  |  | 0 / 16 |  | Error: validation error: the parametric accelerators read a likelihood-ratio statistic of  |
| error | n24_rich | under_b | mapped | 1.000 [0.631, 1.000] | 1.000 (se 0.000) | +0.000 | 2 / 16 | 14 / 150 |  |
| error | n24_rich | under_b | estimated | 1.000 [0.631, 1.000] |  |  |  |  | Error: validation error: the parametric accelerators read a likelihood-ratio statistic of  |
| error | n24_rich | under_b | local | 1.000 [0.631, 1.000] |  |  | 0 / 16 |  | Error: validation error: the parametric accelerators read a likelihood-ratio statistic of  |
| boundary | n12_rich | variance | mapped | 1.000 [0.631, 1.000] | 0.975 (se 0.042) | -0.025 | 2 / 16 | 13 / 99 |  |
| boundary | n12_rich | variance | estimated | 1.000 [0.631, 1.000] | 1.000 [0.998, 1.000] | -0.000 | 24 / 16 | 148 / 99 |  |
| boundary | n12_rich | variance | local | 1.000 [0.631, 1.000] |  |  | 0 / 16 |  | the full model has 0 parameters the restricted one lacks against 2 degrees of freedom: the |
| boundary | n24_rich | variance | mapped | 1.000 [0.631, 1.000] | 1.000 (se 0.000) | +0.000 | 2 / 16 | 13 / 102 |  |
| boundary | n24_rich | variance | estimated | 1.000 [0.631, 1.000] | 1.000 [1.000, 1.000] | -0.000 | 24 / 16 | 153 / 102 |  |
| boundary | n24_rich | variance | local | 1.000 [0.631, 1.000] |  |  | 0 / 16 |  | the full model has 0 parameters the restricted one lacks against 2 degrees of freedom: the |
<!-- accelerators:end -->

<!-- accelerator_gate:start -->
Gate: within 0.05 of the study in at least 90% of the easy cells it assesses, at 10 times fewer fits.

| Method | Easy cells | Assessed | Pairs | Share within | Largest error | Fit saving | Gate |
|---|---:|---:|---:|---:|---:|---:|---:|
| mapped | 4 | 4 | error, nested | 0.50 | 0.365 | 8x | does not pass |
| estimated | 4 | 2 | nested | 0.50 | 0.101 | 1x | does not pass |
| local | 4 | 2 | nested | 0.00 | 0.141 | no fit | does not pass |
<!-- accelerator_gate:end -->

<!-- geometry:start -->
Spearman's rank correlation with the study's rate across the designs (nested: 4, error/under_a: 4, error/under_b: 4); signed for a diagnostic, absolute for a baseline. Blank: the quantity is missing on at least one design of the series (an information matrix that is not positive definite on the sparse schedule, a large fit that did not converge, a tested direction of a pair that is not nested) or is the same on all of them, and so ranks nothing.

| Quantity | Kind | nested | error/under_a | error/under_b |
|---|---|---:|---:|---:|
| population under generator | diagnostic | +0.80 | +0.95 | +0.21 |
| population under candidate | diagnostic | +0.80 | +0.63 | +0.74 |
| typical under generator | diagnostic | +0.80 |  |  |
| efficient information | diagnostic | +0.80 |  |  |
| cross projection gap | diagnostic | +0.40 | +0.95 | +0.95 |
| cross projection standardized | diagnostic | +0.80 | +0.95 | +0.95 |
| raw prediction distance | baseline | 0.80 |  |  |
| condition number a | baseline |  |  |  |
| condition number b | baseline | 0.80 |  |  |
| log determinant a | baseline |  |  |  |
| log determinant b | baseline | 1.00 |  |  |
| subjects | baseline | 0.45 | 0.24 | 0.24 |
| informative records | baseline | 1.00 | 0.95 | 0.74 |

Gate: at least 0.9 on every series and 0.05 above the best baseline on one. No diagnostic meets it.
<!-- geometry:end -->

<!-- figures:start -->
![Critical values and power by design](assets/operating-characteristics-smoke.png)

![Accelerators against the study](assets/accelerators-smoke.png)

![Diagnostics against the study's power](assets/geometry-smoke.png)
<!-- figures:end -->

<!-- evidence-tier: smoke -->
