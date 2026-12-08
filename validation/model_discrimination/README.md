# Calibrated two-model discrimination (issue #238)

Research. `mantra discriminate` analyses one prespecified pair of rival models: the probability of
preferring A, preferring B or neither, under declared generators, designs, statistics and
thresholds, by simulating and refitting. The contract is
[`docs/model-discrimination.md`](../../docs/model-discrimination.md); this page is the study that
[`protocol.json`](protocol.json) froze before any full run, and the decision the protocol's rule
gives. [`README.smoke.md`](README.smoke.md) is the every-commit slice.

<!-- stamp:start -->
Computed at `7d7f81ccfe`, 58 minutes.
<!-- stamp:end -->

<!-- outcome:start -->
Outcome under the frozen protocol: **`b`**, the reference checks pass and an accelerator passes its gate: simulation and refitting plus that accelerator, within the regimes it passed and with its refusals.
<!-- outcome:end -->

## Decision

`mantra discriminate study`, simulation and refitting, is the analysis. Two narrow accelerators
stand beside it for a **regular nested pair judged by its likelihood ratio**, as planning estimates
that a study then confirms: `discriminate parametric`'s estimated noncentrality (a tenth of the
fits) and its local noncentrality from the efficient information (no fit). Both met the gate on
the easy cells and both read low at 12 subjects, where the statistic is not yet chi-square (section
2); the estimated one overstates power on the boundary pair, and both refuse every statistic but
the likelihood ratio. Mapped power did not meet the gate and stays a research command with its
refusals. No geometry diagnostic met its gate, so no design search (`design-discriminate`) was
built; `discriminate geometry` stays a report of the diagnostics, never a surrogate for power.

<!-- findings:start -->
- `mapped`: does not pass its gate; largest error on the nested pair at 12 subjects 0.160; on the boundary pair +0.006 to +0.028; not assessed in 1 of 18 cells.
- `estimated`: passes its gate; largest error on the nested pair at 12 subjects 0.048; on the boundary pair +0.008 to +0.038; not assessed in 6 of 18 cells.
- `local`: passes its gate; largest error on the nested pair at 12 subjects 0.070; not assessed in 9 of 18 cells.
- `population_under_generator`: smallest correlation over its series +0.45, best margin over a baseline +0.31.
- `population_under_candidate`: smallest correlation over its series +0.62, best margin over a baseline +0.15.
- `typical_under_generator`: smallest correlation over its series +0.96, not defined on every series, best margin over a baseline +0.00.
- `efficient_information`: smallest correlation over its series +0.94, not defined on every series, best margin over a baseline -0.02.
<!-- findings:end -->

Departures from the frozen protocol, each stated where it applies: the left-out endpoint rows ran
50 replicates, not 1000 (section 6); the boundary pair has two tested coordinates, so its
reference values are 5.991 and 5.138 beside the protocol's 3.841 and 2.706 (section 3); the
tangent principal angles became a tested-direction angle that is reported and not ranked (section
9); the BIC rule counts informative records.

## What was run

Every number is a `mantra discriminate` report on the fixtures of
[`fixtures/`](fixtures/) (`validation/scripts/model_discrimination_fixtures.py`), run by
`validation/scripts/model_discrimination_study.py`. A checkpoint holds fits, never decisions, so
where two rules are compared they judge the same fits. Designs are 12, 24 and 48 subjects under an
intravenous bolus, sampled on the protocol's `rich` schedule (seven times to 24 h) unless a design
is named otherwise. Every failed simulation, fit or statistic is in its cell's denominator.

## 1. Reference checks

<!-- reference:start -->
| Reference check | Result |
|---|---:|
| closed-form level and power inside the simple pair's intervals | passes |
| nested type-I error of the empirical rule inside the binomial region of 0.05 (n12_rich 49/1000 in [37, 64]; n24_rich 51/1000 in [37, 64]; n48_rich 46/1000 in [37, 64]) | passes |
| one report at 1, 2 and 8 threads and resumed from 76 of 151 checkpoint lines (50 replicates) | passes |
<!-- reference:end -->

Two simple hypotheses (everything held, a linear model whose Laplace term is the exact marginal)
against the closed-form Neyman-Pearson test:

<!-- simple:start -->
Threshold 0.9689 on `l_B - l_A` (per-subject squared distance 0.6356).

| Generator | Rate | Replicates | Closed form | Study |
|---|---|---:|---:|---:|
| under_a | type one error | 4000 | 0.0500 | 0.049 [0.042, 0.056] |
| under_b | power | 4000 | 0.8096 | 0.817 [0.805, 0.829] |
<!-- simple:end -->

## 2. A regular nested pair

A weight exponent on clearance (B) against none (A), one degree of freedom. The empirical critical
value is the 95% quantile of the likelihood-ratio statistic over the calibration replicates under
A; the rates are over separate evaluation replicates. A dataset that does not reject A is
indeterminate, never a preference for A.

<!-- nested:start -->
| Design | Cell | Empirical 95% critical value | Rate | Empirical rule | Chi-square rule (3.841) | Failed |
|---|---|---:|---:|---:|---:|---:|
| n12_rich | null/declared | 5.542 [5.075, 6.013] | type one error | 0.049 [0.036, 0.064] | 0.125 [0.105, 0.147] | 3 |
| n12_rich | effect/beta_0_25 | 5.542 [5.075, 6.013] | power | 0.097 [0.079, 0.117] | 0.167 [0.144, 0.192] | 2 |
| n12_rich | effect/beta_0_5 | 5.542 [5.075, 6.013] | power | 0.210 [0.185, 0.237] | 0.307 [0.279, 0.337] | 7 |
| n12_rich | effect/beta_0_75 | 5.542 [5.075, 6.013] | power | 0.363 [0.333, 0.394] | 0.481 [0.450, 0.512] | 7 |
| n24_rich | null/declared | 4.516 [4.237, 4.930] | type one error | 0.051 [0.038, 0.067] | 0.071 [0.056, 0.089] | 7 |
| n24_rich | effect/beta_0_25 | 4.516 [4.237, 4.930] | power | 0.136 [0.115, 0.159] | 0.163 [0.141, 0.187] | 5 |
| n24_rich | effect/beta_0_5 | 4.516 [4.237, 4.930] | power | 0.381 [0.351, 0.412] | 0.450 [0.419, 0.481] | 5 |
| n24_rich | effect/beta_0_75 | 4.516 [4.237, 4.930] | power | 0.714 [0.685, 0.742] | 0.748 [0.720, 0.775] | 7 |
| n48_rich | null/declared | 4.125 [3.676, 4.492] | type one error | 0.046 [0.034, 0.061] | 0.054 [0.041, 0.070] | 32 |
| n48_rich | effect/beta_0_25 | 4.125 [3.676, 4.492] | power | 0.225 [0.199, 0.252] | 0.245 [0.219, 0.273] | 13 |
| n48_rich | effect/beta_0_5 | 4.125 [3.676, 4.492] | power | 0.669 [0.639, 0.698] | 0.688 [0.658, 0.717] | 16 |
| n48_rich | effect/beta_0_75 | 4.125 [3.676, 4.492] | power | 0.938 [0.921, 0.952] | 0.931 [0.913, 0.946] | 20 |
<!-- nested:end -->

The chi-square value is too small at 12 subjects (its type-I error is more than twice the level)
and close at 48; the empirical rule holds the level at every size, and what looks like the
chi-square rule's extra power at 12 and 24 subjects is that excess level. The failures are fits
that did not converge, mostly of B at 48 subjects, and stay in every denominator.

## 3. A variance on its boundary

A has no between-subject variability of volume; B estimates it and its covariance with
clearance, two coordinates. Under A the statistic is not chi-square, and a nominal threshold is
refused by the request unless its regularity is declared; fixed values are judged here only to
show their error. The protocol named 3.841 and 2.706, the one-coordinate values; the pair's own
are chi-square(2)'s 5.991 and 5.138, the 95% point of the 50:50 mixture of chi-square 1 and 2
that the theory of a variance and its covariance on the boundary gives. All four are shown as the
rate the fixed value rejects A at.

<!-- boundary:start -->
| Design | Cell | Empirical 95% critical value | Rate | Empirical rule | 5.991 (chi-square 2) | 5.138 (mixture 1:2) | 3.841 (chi-square 1) | 2.706 (mixture 0:1) | Failed |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| n12_rich | null | 4.832 [4.457, 5.171] | type one error | 0.043 [0.031, 0.057] | 0.024 | 0.036 | 0.069 | 0.136 | 2 |
| n12_rich | variance | 4.832 [4.457, 5.171] | power | 0.968 [0.955, 0.978] | 0.961 | 0.967 | 0.980 | 0.987 | 5 |
| n24_rich | null | 4.517 [4.219, 4.931] | type one error | 0.044 [0.032, 0.059] | 0.021 | 0.029 | 0.061 | 0.128 | 3 |
| n24_rich | variance | 4.517 [4.219, 4.931] | power | 0.992 [0.984, 0.997] | 0.992 | 0.992 | 0.992 | 0.992 | 8 |
| n48_rich | null | 5.003 [4.725, 5.545] | type one error | 0.029 [0.020, 0.041] | 0.018 | 0.026 | 0.063 | 0.132 | 8 |
| n48_rich | variance | 5.003 [4.725, 5.545] | power | 0.972 [0.960, 0.981] | 0.972 | 0.972 | 0.972 | 0.972 | 28 |

The empirical rule's rejections under A against the binomial region of 0.05: n12_rich 43/1000 (inside [37, 64]); n24_rich 44/1000 (inside [37, 64]); n48_rich 29/1000 (outside [37, 64]).
<!-- boundary:end -->

Neither textbook reference matches: chi-square(2) and the 1:2 mixture are both conservative here,
and the one-coordinate values are liberal. At 48 subjects the empirical rule itself rejected less
often than its level, outside the binomial region: its calibration replicates gave a higher 95%
point than the evaluation replicates did, though the two samples do not differ as distributions
by a Kolmogorov-Smirnov test on the checkpoint's statistics. It is recorded as observed, one of
six such comparisons on this page, not explained.

## 4. Strictly non-nested models

Proportional (A) against additive (B) residual error, and a combined error neither holds
(`neither`). `vuong` is the standardized log-score difference against the normal's 2.5% points;
`aic` and `bic` are the sign of the criterion difference, judged on the same fits. No row is a
type-I error or a power: no hypothesis is declared.

<!-- error:start -->
| Rule | Design | Generator | Replicates | Prefer A | Prefer B | Indeterminate | Failed |
|---|---|---|---:|---:|---:|---:|---:|
| vuong | n12_rich | under_a | 1000 | 0.979 | 0.000 | 0.013 | 0.008 |
| vuong | n12_rich | under_b | 1000 | 0.000 | 0.983 | 0.002 | 0.015 |
| vuong | n12_rich | neither | 1000 | 0.004 | 0.615 | 0.377 | 0.004 |
| vuong | n24_rich | under_a | 1000 | 0.997 | 0.000 | 0.000 | 0.003 |
| vuong | n24_rich | under_b | 1000 | 0.000 | 0.993 | 0.000 | 0.007 |
| vuong | n24_rich | neither | 1000 | 0.000 | 0.874 | 0.123 | 0.003 |
| vuong | n48_rich | under_a | 1000 | 0.992 | 0.000 | 0.000 | 0.008 |
| vuong | n48_rich | under_b | 1000 | 0.000 | 0.985 | 0.000 | 0.015 |
| vuong | n48_rich | neither | 1000 | 0.000 | 0.991 | 0.006 | 0.003 |
| aic | n12_rich | under_a | 1000 | 0.992 | 0.000 | 0.000 | 0.008 |
| aic | n12_rich | under_b | 1000 | 0.000 | 0.985 | 0.000 | 0.015 |
| aic | n12_rich | neither | 1000 | 0.043 | 0.953 | 0.000 | 0.004 |
| aic | n24_rich | under_a | 1000 | 0.997 | 0.000 | 0.000 | 0.003 |
| aic | n24_rich | under_b | 1000 | 0.000 | 0.993 | 0.000 | 0.007 |
| aic | n24_rich | neither | 1000 | 0.008 | 0.989 | 0.000 | 0.003 |
| aic | n48_rich | under_a | 1000 | 0.992 | 0.000 | 0.000 | 0.008 |
| aic | n48_rich | under_b | 1000 | 0.000 | 0.985 | 0.000 | 0.015 |
| aic | n48_rich | neither | 1000 | 0.000 | 0.997 | 0.000 | 0.003 |
| bic | n12_rich | under_a | 1000 | 0.992 | 0.000 | 0.000 | 0.008 |
| bic | n12_rich | under_b | 1000 | 0.000 | 0.985 | 0.000 | 0.015 |
| bic | n12_rich | neither | 1000 | 0.043 | 0.953 | 0.000 | 0.004 |
| bic | n24_rich | under_a | 1000 | 0.997 | 0.000 | 0.000 | 0.003 |
| bic | n24_rich | under_b | 1000 | 0.000 | 0.993 | 0.000 | 0.007 |
| bic | n24_rich | neither | 1000 | 0.008 | 0.989 | 0.000 | 0.003 |
| bic | n48_rich | under_a | 1000 | 0.992 | 0.000 | 0.000 | 0.008 |
| bic | n48_rich | under_b | 1000 | 0.000 | 0.985 | 0.000 | 0.015 |
| bic | n48_rich | neither | 1000 | 0.000 | 0.997 | 0.000 | 0.003 |
<!-- error:end -->

Where one of the pair generated the data all three rules prefer it. Under the combined error the
rules differ in kind: AIC and BIC always decide (both models have the same number of coordinates,
so they are one rule here), for B and increasingly so, while the standardized rule is
indeterminate in a third of the datasets at 12 subjects and decides for B as the sample grows.
That is score-relative selection of the nearer wrong model, never evidence that B is true.

## 5. An overlapping pair

A weight effect on clearance (A) against one on volume (B). Under a generator with neither
(`same_law`) the two models are one law, and the rule's distinguishability pretest, calibrated on
that generator, should leave the dataset indeterminate.

<!-- overlap:start -->
| Design | Generator | Replicates | Prefer A | Prefer B | Indeterminate | Failed |
|---|---|---:|---:|---:|---:|---:|
| n12_rich | same_law | 1000 | 0.002 | 0.002 | 0.990 | 0.006 |
| n12_rich | clearance/beta_0_75 | 1000 | 0.043 | 0.000 | 0.950 | 0.007 |
| n12_rich | volume/beta_1 | 1000 | 0.001 | 0.242 | 0.745 | 0.012 |
| n24_rich | same_law | 1000 | 0.001 | 0.000 | 0.987 | 0.012 |
| n24_rich | clearance/beta_0_75 | 1000 | 0.128 | 0.000 | 0.862 | 0.010 |
| n24_rich | volume/beta_1 | 1000 | 0.000 | 0.784 | 0.198 | 0.018 |
| n48_rich | same_law | 1000 | 0.000 | 0.000 | 0.969 | 0.031 |
| n48_rich | clearance/beta_0_75 | 1000 | 0.400 | 0.000 | 0.573 | 0.027 |
| n48_rich | volume/beta_1 | 1000 | 0.000 | 0.967 | 0.002 | 0.031 |

Under the same law, the indeterminate replicates by reason: `indistinguishable` 2779, `neither_rejected` 167.
<!-- overlap:end -->

## 6. Two endpoints that disagree

A parent and a metabolite, generated by a model with tissue distribution and a delayed metabolite.
A has the first and lacks the second; B the reverse. The decision is the sign of the statistic.
The left-out rows ran 50 replicates, not the protocol's 1000: with an endpoint removed, a fit of
the model that endpoint informed walks a boundary for its whole budget (200 iterations here, about
half a minute a replicate), and the question the protocol asks of them is the direction of the
preference.

<!-- endpoint:start -->
| Policy | Replicates | Prefer A | Prefer B | Indeterminate | Failed | Failures |
|---|---:|---:|---:|---:|---:|---:|
| joint log score | 1000 | 0.999 | 0.000 | 0.000 | 0.001 | fit_not_converged_b 1 |
| weights parent only | 1000 | 0.999 | 0.000 | 0.000 | 0.001 | fit_not_converged_b 1 |
| weights parent 3 to 1 | 1000 | 0.999 | 0.000 | 0.000 | 0.001 | fit_not_converged_b 1 |
| weights equal | 1000 | 0.999 | 0.000 | 0.000 | 0.001 | fit_not_converged_b 1 |
| weights metabolite 3 to 1 | 1000 | 0.002 | 0.997 | 0.000 | 0.001 | fit_not_converged_b 1 |
| weights metabolite only | 1000 | 0.000 | 0.999 | 0.000 | 0.001 | fit_not_converged_b 1 |
| without PARENT | 50 | 0.000 | 0.660 | 0.000 | 0.340 | fit_not_converged_a 17 |
| without METABOLITE | 50 | 0.760 | 0.000 | 0.000 | 0.240 | fit_not_converged_a 5, fit_not_converged_b 7 |

Mean endpoint terms `D_A - D_B` (conditional data NLL at each fit's joint mode) in the joint analysis: `PARENT` -190.3 (lower under B in 0 of 999); `METABOLITE` +94.2 (lower under B in 999 of 999). The endpoints disagree in 999 of 999 replicates.
<!-- endpoint:end -->

## 7. A site-level pair

The nested pair under a site-level random effect: six sites of six subjects. The independent unit
is the site, so a log-score difference has six terms, and an analysis that resamples subjects is
refused.

<!-- site:start -->
| Design | Generator | Replicates | Prefer A | Prefer B | Indeterminate | Failed |
|---|---|---:|---:|---:|---:|---:|
| template | null | 1000 | 0.000 | 0.030 | 0.852 | 0.118 |
| template | effect/beta_0_75 | 1000 | 0.000 | 0.627 | 0.239 | 0.134 |

The mapped analysis of the same pair:

- `null`: a null scenario: the statistic's null law comes from refitting at the design's size, which a mapped analysis does not do
- `effect`: the independent unit is not the subject (model a has a group-level random effect): the large dataset replicates the design's subjects, never its groups, and resampling subjects would treat dependent terms as independent
<!-- site:end -->

More than a tenth of the datasets failed (a fit of the site-level model that did not converge),
and they are in the denominators above: the rates are of all datasets, not of the analysable ones.

## 8. Accelerators

Each accelerator beside the study at one supplied threshold: the chi-square rule for the nested
pair, the fixed normal thresholds for the non-nested pair, 5.991 for the boundary pair. `Fits` and
`Iterations` are the accelerator's against the study cell's. The protocol's easy cells are the
nested and the non-nested pair at 24 and 48 subjects; everything else is adversarial.

<!-- accelerator_gate:start -->
Gate: within 0.05 of the study in at least 90% of the easy cells it assesses, at 10 times fewer fits.

| Method | Easy cells | Assessed | Pairs | Share within | Largest error | Fit saving | Gate |
|---|---:|---:|---:|---:|---:|---:|---:|
| mapped | 10 | 9 | error, nested | 0.78 | 0.082 | 1000x | does not pass |
| estimated | 10 | 6 | nested | 1.00 | 0.023 | 10x | passes |
| local | 10 | 6 | nested | 1.00 | 0.036 | no fit | passes |
<!-- accelerator_gate:end -->

<!-- accelerators:start -->
| Pair | Design | Cell | Method | Study | Accelerator | Error | Fits | Iterations | Not assessed |
|---|---|---|---|---:|---:|---:|---:|---:|---:|
| nested | n12_rich | effect/beta_0_25 | mapped | 0.167 [0.144, 0.192] | 0.007 (se 0.002) | -0.160 | 2 / 2000 | 14 / 12401 |  |
| nested | n12_rich | effect/beta_0_25 | estimated | 0.167 [0.144, 0.192] | 0.119 [0.073, 0.165] | -0.048 | 200 / 2000 | 1240 / 12401 |  |
| nested | n12_rich | effect/beta_0_25 | local | 0.167 [0.144, 0.192] | 0.097 | -0.070 | 0 / 2000 | 0 / 12401 |  |
| nested | n12_rich | effect/beta_0_5 | mapped | 0.307 [0.279, 0.337] | 0.203 (se 0.040) | -0.104 | 2 / 2000 | 17 / 13197 |  |
| nested | n12_rich | effect/beta_0_5 | estimated | 0.307 [0.279, 0.337] | 0.276 [0.208, 0.348] | -0.031 | 200 / 2000 | 1320 / 13197 |  |
| nested | n12_rich | effect/beta_0_5 | local | 0.307 [0.279, 0.337] | 0.245 | -0.062 | 0 / 2000 | 0 / 13197 |  |
| nested | n12_rich | effect/beta_0_75 | mapped | 0.481 [0.450, 0.512] | 0.492 (se 0.059) | +0.011 | 2 / 2000 | 18 / 13947 |  |
| nested | n12_rich | effect/beta_0_75 | estimated | 0.481 [0.450, 0.512] | 0.472 [0.399, 0.549] | -0.009 | 200 / 2000 | 1395 / 13947 |  |
| nested | n12_rich | effect/beta_0_75 | local | 0.481 [0.450, 0.512] | 0.476 | -0.005 | 0 / 2000 | 0 / 13947 |  |
| nested | n24_rich | effect/beta_0_25 | mapped | 0.163 [0.141, 0.187] | 0.081 (se 0.006) | -0.082 | 2 / 2000 | 14 / 12009 |  |
| nested | n24_rich | effect/beta_0_25 | estimated | 0.163 [0.141, 0.187] | 0.183 [0.130, 0.239] | +0.020 | 200 / 2000 | 1201 / 12009 |  |
| nested | n24_rich | effect/beta_0_25 | local | 0.163 [0.141, 0.187] | 0.146 | -0.017 | 0 / 2000 | 0 / 12009 |  |
| nested | n24_rich | effect/beta_0_5 | mapped | 0.450 [0.419, 0.481] | 0.490 (se 0.007) | +0.040 | 2 / 2000 | 18 / 12971 |  |
| nested | n24_rich | effect/beta_0_5 | estimated | 0.450 [0.419, 0.481] | 0.431 [0.355, 0.510] | -0.019 | 200 / 2000 | 1297 / 12971 |  |
| nested | n24_rich | effect/beta_0_5 | local | 0.450 [0.419, 0.481] | 0.433 | -0.017 | 0 / 2000 | 0 / 12971 |  |
| nested | n24_rich | effect/beta_0_75 | mapped | 0.748 [0.720, 0.775] |  |  | 2 / 2000 |  | the large dataset's analysis ended as fit_not_converged_b |
| nested | n24_rich | effect/beta_0_75 | estimated | 0.748 [0.720, 0.775] | 0.727 [0.662, 0.786] | -0.021 | 200 / 2000 | 1383 / 13829 |  |
| nested | n24_rich | effect/beta_0_75 | local | 0.748 [0.720, 0.775] | 0.766 | +0.018 | 0 / 2000 | 0 / 13829 |  |
| nested | n48_rich | effect/beta_0_25 | mapped | 0.245 [0.219, 0.273] | 0.175 (se 0.082) | -0.070 | 2 / 2000 | 13 / 12456 |  |
| nested | n48_rich | effect/beta_0_25 | estimated | 0.245 [0.219, 0.273] | 0.265 [0.200, 0.335] | +0.020 | 200 / 2000 | 1246 / 12456 |  |
| nested | n48_rich | effect/beta_0_25 | local | 0.245 [0.219, 0.273] | 0.245 | -0.000 | 0 / 2000 | 0 / 12456 |  |
| nested | n48_rich | effect/beta_0_5 | mapped | 0.688 [0.658, 0.717] | 0.702 (se 0.108) | +0.014 | 2 / 2000 | 14 / 13458 |  |
| nested | n48_rich | effect/beta_0_5 | estimated | 0.688 [0.658, 0.717] | 0.711 [0.642, 0.773] | +0.023 | 200 / 2000 | 1346 / 13458 |  |
| nested | n48_rich | effect/beta_0_5 | local | 0.688 [0.658, 0.717] | 0.717 | +0.029 | 0 / 2000 | 0 / 13458 |  |
| nested | n48_rich | effect/beta_0_75 | mapped | 0.931 [0.913, 0.946] | 0.933 (se 0.056) | +0.002 | 2 / 2000 | 17 / 14458 |  |
| nested | n48_rich | effect/beta_0_75 | estimated | 0.931 [0.913, 0.946] | 0.951 [0.927, 0.968] | +0.020 | 200 / 2000 | 1446 / 14458 |  |
| nested | n48_rich | effect/beta_0_75 | local | 0.931 [0.913, 0.946] | 0.967 | +0.036 | 0 / 2000 | 0 / 14458 |  |
| error | n12_rich | under_a | mapped | 0.979 [0.968, 0.987] | 0.990 (se 0.003) | +0.011 | 2 / 2000 | 13 / 13993 |  |
| error | n12_rich | under_a | estimated | 0.979 [0.968, 0.987] |  |  |  |  | Error: validation error: the parametric accelerators read a likelihood-ratio statistic of  |
| error | n12_rich | under_a | local | 0.979 [0.968, 0.987] |  |  | 0 / 2000 |  | Error: validation error: the parametric accelerators read a likelihood-ratio statistic of  |
| error | n12_rich | under_b | mapped | 0.983 [0.973, 0.990] | 1.000 (se 0.000) | +0.017 | 2 / 2000 | 19 / 19841 |  |
| error | n12_rich | under_b | estimated | 0.983 [0.973, 0.990] |  |  |  |  | Error: validation error: the parametric accelerators read a likelihood-ratio statistic of  |
| error | n12_rich | under_b | local | 0.983 [0.973, 0.990] |  |  | 0 / 2000 |  | Error: validation error: the parametric accelerators read a likelihood-ratio statistic of  |
| error | n24_rich | under_a | mapped | 0.997 [0.991, 0.999] | 1.000 (se 0.000) | +0.003 | 2 / 2000 | 15 / 12699 |  |
| error | n24_rich | under_a | estimated | 0.997 [0.991, 0.999] |  |  |  |  | Error: validation error: the parametric accelerators read a likelihood-ratio statistic of  |
| error | n24_rich | under_a | local | 0.997 [0.991, 0.999] |  |  | 0 / 2000 |  | Error: validation error: the parametric accelerators read a likelihood-ratio statistic of  |
| error | n24_rich | under_b | mapped | 0.993 [0.986, 0.997] | 1.000 (se 0.000) | +0.007 | 2 / 2000 | 18 / 18551 |  |
| error | n24_rich | under_b | estimated | 0.993 [0.986, 0.997] |  |  |  |  | Error: validation error: the parametric accelerators read a likelihood-ratio statistic of  |
| error | n24_rich | under_b | local | 0.993 [0.986, 0.997] |  |  | 0 / 2000 |  | Error: validation error: the parametric accelerators read a likelihood-ratio statistic of  |
| error | n48_rich | under_a | mapped | 0.992 [0.984, 0.997] | 1.000 (se 0.000) | +0.008 | 2 / 2000 | 15 / 13030 |  |
| error | n48_rich | under_a | estimated | 0.992 [0.984, 0.997] |  |  |  |  | Error: validation error: the parametric accelerators read a likelihood-ratio statistic of  |
| error | n48_rich | under_a | local | 0.992 [0.984, 0.997] |  |  | 0 / 2000 |  | Error: validation error: the parametric accelerators read a likelihood-ratio statistic of  |
| error | n48_rich | under_b | mapped | 0.985 [0.975, 0.992] | 1.000 (se 0.000) | +0.015 | 2 / 2000 | 17 / 18802 |  |
| error | n48_rich | under_b | estimated | 0.985 [0.975, 0.992] |  |  |  |  | Error: validation error: the parametric accelerators read a likelihood-ratio statistic of  |
| error | n48_rich | under_b | local | 0.985 [0.975, 0.992] |  |  | 0 / 2000 |  | Error: validation error: the parametric accelerators read a likelihood-ratio statistic of  |
| boundary | n12_rich | variance | mapped | 0.961 [0.947, 0.972] | 0.967 (se 0.007) | +0.006 | 2 / 2000 | 13 / 13289 |  |
| boundary | n12_rich | variance | estimated | 0.961 [0.947, 0.972] | 0.999 [0.998, 1.000] | +0.038 | 200 / 2000 | 1329 / 13289 |  |
| boundary | n12_rich | variance | local | 0.961 [0.947, 0.972] |  |  | 0 / 2000 |  | the full model has 0 parameters the restricted one lacks against 2 degrees of freedom: the |
| boundary | n24_rich | variance | mapped | 0.992 [0.984, 0.997] | 0.999 (se 0.000) | +0.007 | 2 / 2000 | 14 / 13013 |  |
| boundary | n24_rich | variance | estimated | 0.992 [0.984, 0.997] | 1.000 [1.000, 1.000] | +0.008 | 200 / 2000 | 1301 / 13013 |  |
| boundary | n24_rich | variance | local | 0.992 [0.984, 0.997] |  |  | 0 / 2000 |  | the full model has 0 parameters the restricted one lacks against 2 degrees of freedom: the |
| boundary | n48_rich | variance | mapped | 0.972 [0.960, 0.981] | 1.000 (se 0.000) | +0.028 | 2 / 2000 | 15 / 13575 |  |
| boundary | n48_rich | variance | estimated | 0.972 [0.960, 0.981] | 1.000 [1.000, 1.000] | +0.028 | 200 / 2000 | 1358 / 13575 |  |
| boundary | n48_rich | variance | local | 0.972 [0.960, 0.981] |  |  | 0 / 2000 |  | the full model has 0 parameters the restricted one lacks against 2 degrees of freedom: the |
<!-- accelerators:end -->

## 9. Geometry audit

Across every size by every schedule (`rich`, `early`, `late`, `sparse`), the study's rate against
quantities that cost no simulation: the nested pair's power at exponent 0.5 under its empirical
rule, and the non-nested pair's rate of preferring its generator. The protocol named the tangent
principal angles of the two models; what was built is the angle between a nested pair's tested
direction and its nuisance tangent space, which does not exist for a non-nested pair and is
reported in `discriminate geometry` without being ranked here (it does not change with the
number of subjects).

<!-- geometry:start -->
Spearman's rank correlation with the study's rate across the designs (nested: 12, error/under_a: 12, error/under_b: 12); signed for a diagnostic, absolute for a baseline. Blank: the quantity is missing on at least one design of the series (an information matrix that is not positive definite on the sparse schedule, a large fit that did not converge, a tested direction of a pair that is not nested) or is the same on all of them, and so ranks nothing.

| Quantity | Kind | nested | error/under_a | error/under_b |
|---|---|---:|---:|---:|
| population under generator | diagnostic | +0.96 | +0.92 | +0.45 |
| population under candidate | diagnostic | +0.96 | +0.62 | +0.83 |
| typical under generator | diagnostic | +0.96 |  |  |
| efficient information | diagnostic | +0.94 |  |  |
| cross projection gap | diagnostic |  |  |  |
| cross projection standardized | diagnostic |  |  |  |
| raw prediction distance | baseline | 0.96 |  |  |
| condition number a | baseline |  |  |  |
| condition number b | baseline | 0.55 |  |  |
| log determinant a | baseline |  |  |  |
| log determinant b | baseline | 0.87 |  |  |
| subjects | baseline | 0.39 | 0.09 | 0.24 |
| informative records | baseline | 0.58 | 0.62 | 0.68 |

Gate: at least 0.9 on every series and 0.05 above the best baseline on one. No diagnostic meets it.
<!-- geometry:end -->

For the nested pair the first-order separation ranks the designs as well as the efficient
information does, and no better than the raw distance between typical predictions, the cheapest
baseline. For the residual-error pair, whose typical predictions are identical, the separation
under the generator ranks the designs when A generated and fails when B did (the `late` schedule
has a large separation and little power). A quantity that ranks one direction of a pair and not
the other cannot choose a design for it.

## Figures

<!-- figures:start -->
![Critical values and power by design](assets/operating-characteristics.png)

![Accelerators against the study](assets/accelerators.png)

![Diagnostics against the study's power](assets/geometry.png)
<!-- figures:end -->

## Reproducing

```sh
just model-discrimination-smoke                 # every commit, in `just validation`
just on-demand model-discrimination-study       # the frozen protocol; resumes from target/model_discrimination/full/
```

<!-- evidence-tier: full -->
