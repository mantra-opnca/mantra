# Aggregate contributions derived from an individual model (issue #207)

Research. An arm of a trial reports the mean of its `n` participants. `mantra aggregate` scores
that mean through the individual model itself, integrated over a declared law of the arm's
covariates and the model's random effects, instead of through a separate aggregate model or the
individual model evaluated at one typical participant. The objective is
`AggregateMomentGaussianNestedQuadrature`: a central-limit Gaussian law of each arm's means with
integrated moments, Gauss-Hermite rules over the study and arm effects, and any individual
records of a study inside the same integral. It is never `LaplaceContinuous` and never called a
marginal likelihood. [`docs/aggregate-integration.md`](../../docs/aggregate-integration.md) is
the decision record; [`PROTOCOL.md`](PROTOCOL.md) says what was run and
[`protocol.json`](protocol.json) was frozen before this run, after the development pilot
([`reports/pilot.json`](reports/pilot.json)).

<!-- stamp:start -->
Computed at `0295a2de46`.
<!-- stamp:end -->

<!-- outcome:start -->
Outcome under the frozen protocol: **`research_only`**. Gates not met:

- base, aggregate: failed or unconverged share: 0.125 against 0.1
- base, aggregate: E0 coverage of 95% intervals: 0.792 against 0.85 to 1.0
- base, aggregate: ED50 RMSE over the plug-in's: 1.18 against 1.1
- base, aggregate: THETA_WT RMSE over the plug-in's: 1.33 against 1.1
- base, mixed: failed or unconverged share: 0.125 against 0.1
- base, mixed: E0 coverage of 95% intervals: 0.833 against 0.85 to 1.0
- high_variability, aggregate: failed or unconverged share: 0.125 against 0.1
- high_variability, aggregate: ED50 RMSE over the plug-in's (benefit): 0.935 against 0.9
- high_variability, mixed: failed or unconverged share: 0.25 against 0.1
- high_variability, mixed: E0 coverage of 95% intervals: 0.792 against 0.85 to 1.0
- high_variability, mixed: ED50 coverage of 95% intervals: 0.833 against 0.85 to 1.0
- misdeclared_law, aggregate: failed or unconverged share: 0.125 against 0.1
- misdeclared_law, aggregate: ED50 RMSE over the plug-in's: 1.11 against 1.1
- misdeclared_law, aggregate: THETA_WT RMSE over the plug-in's: 1.13 against 1.1
- small_arms, aggregate: THETA_WT bias: -0.616 against 0.05 or 2.0 standard errors
- small_arms, mixed: E0 coverage of 95% intervals: 0.833 against 0.85 to 1.0
- small_arms, mixed: THETA_WT bias: -0.38 against 0.05 or 2.0 standard errors
<!-- outcome:end -->

## What the run shows

The numbers below are read from the tables of this page; the gates were fixed before the run and
were not adjusted to it.

**The integration is right.** Every numerical gate passed. A Gauss-Hermite rule of nine nodes per
dimension gives an arm's mean to `2e-8` and its variance to `2e-6` in the hardest cell, the nested
objective of a study agrees with the trapezoid reference to `3e-8` nats, a distributed window is
reproduced to rounding where the nominal visit taken for it is 5% off in the mean and 45% off in
the variance, and 1, 2 and 8 threads give the same bytes. The plug-in is 3% to 12% off in the
mean and misses most of the variance; second-order Taylor repairs the mean to `1e-3` to `1e-2`
and leaves 4% to 26% of the variance. Randomized QMC and the control variate are correct and
their audits are honest, but on this smooth three-dimensional integrand they are two to eight
orders of magnitude behind a deterministic rule at the same budget.

**The estimator is not ready to promote.** Seventeen estimation gates failed, of four kinds:

- *Convergence.* Three of 24 fits (0.125) stopped at the 120-iteration budget in four cells and
  six of 24 in the mixed high-variability cell, against a limit of 0.1. They stay in every count.
- *Interval coverage.* `E0`'s is 0.79 to 0.83 in four cells (and `ED50`'s 0.83 in one). The individual-record benchmark gives
  0.75 to 0.88 on the same data, so the shortfall is not the aggregate law's alone: with six
  studies, the study-effect variance behind `E0`'s interval is itself poorly known, and the
  covariance is an inverse curvature at the estimate.
- *No gain where the plug-in is nearly right.* In `base` and `misdeclared_law` the integrated fit
  of arm means removes the plug-in's bias in `ED50` (-0.015 against -0.068) and restores its
  coverage (0.96 against 0.79), but with a larger spread: its RMSE is 1.18 and 1.11 times the
  plug-in's, over the limit of 1.1.
- *The covariate coefficient.* Arm means carry little about `THETA_WT` (RMSE 0.85 to 1.5 on arm
  means against 0.19 to 0.52 from individual records) by either method, and in `small_arms` both
  are biased by about -0.6.

**Where it helps, it helps as expected.** With high between-subject variability the plug-in fit of
arm means is biased by +0.11 in `ln EMAX` and its 95% intervals cover 0.42 of the time; the
integrated fit's bias is +0.025, its coverage 0.88 and its RMSE 0.59 of the plug-in's. The
declared benefit gate for `ED50` (0.9) was missed at 0.935. Adding individual records of one
study (`mixed`) improved `THETA_WT` (RMSE 0.41 to 0.83 against 0.85 to 1.5) and little else.

**Cost.** A fit of arm means took about a minute against five seconds for the plug-in, and a
mixed fit 1.5 to 7 minutes, since every evaluation nests a study search, an arm search and each
individual's rule.

**The benchmark.** `mantra fit` on the individual records (the group-chain fitter) reported
itself unconverged in 18 to 23 of 24 runs per scenario: it ran under `mantra fit`'s default
budget of 30 iterations, as the protocol fixed it. One development replicate rerun by hand with
500 iterations converged at an objective `3.4e-5` nats below where 30 iterations left it, so the
benchmark's estimates are near its optimum. They are shown as they are and no gate reads them.

## Decision

`research_only`, by the protocol's rule: the moments, the nested objective, the window law and
the thread contract are kept as a research surface (`mantra aggregate`), and the fit is not
promoted and not wired into `mantra fit`. What would have to change before a second look is
filed as follow-up issues, named in [`docs/aggregate-integration.md`](../../docs/aggregate-integration.md).

## The gates

A gate the tier did not run is `not run`, never a pass. Time is recorded and gates nothing.

<!-- gates:start -->
| part | gate | value | limit | result |
|---|---|---:|---:|---:|
| accuracy | gauss_hermite_9: largest relative mean error | 2.15e-08 | 1e-06 | pass |
| accuracy | gauss_hermite_9: largest relative variance error | 1.57e-06 | 1e-05 | pass |
| accuracy | gauss_hermite_5: largest relative mean error | 1.87e-05 | 0.0001 | pass |
| accuracy | rqmc_4096: largest true error over its audited standard error | 2.55 | 5 | pass |
| hierarchy | centred rule of 9 nodes: error of a study's objective (nats) | 2.72e-08 | 1e-05 | pass |
| window | window: relative mean error | 7.1e-12 | 1e-06 | pass |
| window | window: relative variance error | 3.49e-10 | 1e-05 | pass |
| window | unspecified overlap of two records is refused by name | yes | yes | pass |
| threads | 1, 2 and 8 threads give the same bytes | yes | yes | pass |
| estimation | base, aggregate: failed or unconverged share | 0.125 | 0.1 | **fail** |
| estimation | base, aggregate: E0 bias | 0.0123 | 0.05 or 2.0 standard errors | pass |
| estimation | base, aggregate: E0 coverage of 95% intervals | 0.792 | 0.85 to 1.0 | **fail** |
| estimation | base, aggregate: E0 RMSE over the plug-in's | 1 | 1.1 | pass |
| estimation | base, aggregate: ED50 bias | -0.0153 | 0.05 or 2.0 standard errors | pass |
| estimation | base, aggregate: ED50 coverage of 95% intervals | 0.958 | 0.85 to 1.0 | pass |
| estimation | base, aggregate: ED50 RMSE over the plug-in's | 1.18 | 1.1 | **fail** |
| estimation | base, aggregate: EMAX bias | 0.00983 | 0.05 or 2.0 standard errors | pass |
| estimation | base, aggregate: EMAX coverage of 95% intervals | 0.917 | 0.85 to 1.0 | pass |
| estimation | base, aggregate: EMAX RMSE over the plug-in's | 0.991 | 1.1 | pass |
| estimation | base, aggregate: THETA_WT bias | -0.201 | 0.05 or 2.0 standard errors | pass |
| estimation | base, aggregate: THETA_WT coverage of 95% intervals | 0.917 | 0.85 to 1.0 | pass |
| estimation | base, aggregate: THETA_WT RMSE over the plug-in's | 1.33 | 1.1 | **fail** |
| estimation | base, mixed: failed or unconverged share | 0.125 | 0.1 | **fail** |
| estimation | base, mixed: E0 bias | 0.00999 | 0.05 or 2.0 standard errors | pass |
| estimation | base, mixed: E0 coverage of 95% intervals | 0.833 | 0.85 to 1.0 | **fail** |
| estimation | base, mixed: ED50 bias | -0.0297 | 0.05 or 2.0 standard errors | pass |
| estimation | base, mixed: ED50 coverage of 95% intervals | 0.958 | 0.85 to 1.0 | pass |
| estimation | base, mixed: EMAX bias | 0.0039 | 0.05 or 2.0 standard errors | pass |
| estimation | base, mixed: EMAX coverage of 95% intervals | 0.875 | 0.85 to 1.0 | pass |
| estimation | base, mixed: THETA_WT bias | -0.0166 | 0.05 or 2.0 standard errors | pass |
| estimation | base, mixed: THETA_WT coverage of 95% intervals | 0.958 | 0.85 to 1.0 | pass |
| estimation | high_variability, aggregate: failed or unconverged share | 0.125 | 0.1 | **fail** |
| estimation | high_variability, aggregate: E0 bias | -0.0326 | 0.05 or 2.0 standard errors | pass |
| estimation | high_variability, aggregate: E0 coverage of 95% intervals | 0.875 | 0.85 to 1.0 | pass |
| estimation | high_variability, aggregate: E0 RMSE over the plug-in's | 0.903 | 1.1 | pass |
| estimation | high_variability, aggregate: ED50 bias | 0.0503 | 0.05 or 2.0 standard errors | pass |
| estimation | high_variability, aggregate: ED50 coverage of 95% intervals | 0.917 | 0.85 to 1.0 | pass |
| estimation | high_variability, aggregate: ED50 RMSE over the plug-in's | 0.935 | 1.1 | pass |
| estimation | high_variability, aggregate: ED50 RMSE over the plug-in's (benefit) | 0.935 | 0.9 | **fail** |
| estimation | high_variability, aggregate: EMAX bias | 0.0246 | 0.05 or 2.0 standard errors | pass |
| estimation | high_variability, aggregate: EMAX coverage of 95% intervals | 0.875 | 0.85 to 1.0 | pass |
| estimation | high_variability, aggregate: EMAX RMSE over the plug-in's | 0.593 | 1.1 | pass |
| estimation | high_variability, aggregate: EMAX RMSE over the plug-in's (benefit) | 0.593 | 0.9 | pass |
| estimation | high_variability, aggregate: THETA_WT bias | 0.000186 | 0.05 or 2.0 standard errors | pass |
| estimation | high_variability, aggregate: THETA_WT coverage of 95% intervals | 0.958 | 0.85 to 1.0 | pass |
| estimation | high_variability, aggregate: THETA_WT RMSE over the plug-in's | 0.674 | 1.1 | pass |
| estimation | high_variability, mixed: failed or unconverged share | 0.25 | 0.1 | **fail** |
| estimation | high_variability, mixed: E0 bias | -0.0294 | 0.05 or 2.0 standard errors | pass |
| estimation | high_variability, mixed: E0 coverage of 95% intervals | 0.792 | 0.85 to 1.0 | **fail** |
| estimation | high_variability, mixed: ED50 bias | 0.054 | 0.05 or 2.0 standard errors | pass |
| estimation | high_variability, mixed: ED50 coverage of 95% intervals | 0.833 | 0.85 to 1.0 | **fail** |
| estimation | high_variability, mixed: EMAX bias | 0.0266 | 0.05 or 2.0 standard errors | pass |
| estimation | high_variability, mixed: EMAX coverage of 95% intervals | 0.875 | 0.85 to 1.0 | pass |
| estimation | high_variability, mixed: THETA_WT bias | 0.0924 | 0.05 or 2.0 standard errors | pass |
| estimation | high_variability, mixed: THETA_WT coverage of 95% intervals | 0.917 | 0.85 to 1.0 | pass |
| estimation | misdeclared_law, aggregate: failed or unconverged share | 0.125 | 0.1 | **fail** |
| estimation | misdeclared_law, aggregate: E0 bias | 0.0335 | 0.05 or 2.0 standard errors | pass |
| estimation | misdeclared_law, aggregate: E0 coverage of 95% intervals | 0.958 | 0.85 to 1.0 | pass |
| estimation | misdeclared_law, aggregate: E0 RMSE over the plug-in's | 0.991 | 1.1 | pass |
| estimation | misdeclared_law, aggregate: ED50 bias | 0.017 | 0.05 or 2.0 standard errors | pass |
| estimation | misdeclared_law, aggregate: ED50 coverage of 95% intervals | 0.917 | 0.85 to 1.0 | pass |
| estimation | misdeclared_law, aggregate: ED50 RMSE over the plug-in's | 1.11 | 1.1 | **fail** |
| estimation | misdeclared_law, aggregate: EMAX bias | -0.00255 | 0.05 or 2.0 standard errors | pass |
| estimation | misdeclared_law, aggregate: EMAX coverage of 95% intervals | 0.875 | 0.85 to 1.0 | pass |
| estimation | misdeclared_law, aggregate: EMAX RMSE over the plug-in's | 0.853 | 1.1 | pass |
| estimation | misdeclared_law, aggregate: THETA_WT bias | -0.0897 | 0.05 or 2.0 standard errors | pass |
| estimation | misdeclared_law, aggregate: THETA_WT coverage of 95% intervals | 0.875 | 0.85 to 1.0 | pass |
| estimation | misdeclared_law, aggregate: THETA_WT RMSE over the plug-in's | 1.13 | 1.1 | **fail** |
| estimation | misdeclared_law, mixed: failed or unconverged share | 0.0417 | 0.1 | pass |
| estimation | misdeclared_law, mixed: E0 bias | 0.0337 | 0.05 or 2.0 standard errors | pass |
| estimation | misdeclared_law, mixed: E0 coverage of 95% intervals | 0.958 | 0.85 to 1.0 | pass |
| estimation | misdeclared_law, mixed: ED50 bias | -0.00207 | 0.05 or 2.0 standard errors | pass |
| estimation | misdeclared_law, mixed: ED50 coverage of 95% intervals | 0.917 | 0.85 to 1.0 | pass |
| estimation | misdeclared_law, mixed: EMAX bias | -0.0105 | 0.05 or 2.0 standard errors | pass |
| estimation | misdeclared_law, mixed: EMAX coverage of 95% intervals | 0.917 | 0.85 to 1.0 | pass |
| estimation | misdeclared_law, mixed: THETA_WT bias | -0.0435 | 0.05 or 2.0 standard errors | pass |
| estimation | misdeclared_law, mixed: THETA_WT coverage of 95% intervals | 1 | 0.85 to 1.0 | pass |
| estimation | small_arms, aggregate: failed or unconverged share | 0.0417 | 0.1 | pass |
| estimation | small_arms, aggregate: E0 bias | 0.0181 | 0.05 or 2.0 standard errors | pass |
| estimation | small_arms, aggregate: E0 coverage of 95% intervals | 0.875 | 0.85 to 1.0 | pass |
| estimation | small_arms, aggregate: E0 RMSE over the plug-in's | 1.01 | 1.1 | pass |
| estimation | small_arms, aggregate: ED50 bias | -0.0802 | 0.05 or 2.0 standard errors | pass |
| estimation | small_arms, aggregate: ED50 coverage of 95% intervals | 0.958 | 0.85 to 1.0 | pass |
| estimation | small_arms, aggregate: ED50 RMSE over the plug-in's | 0.907 | 1.1 | pass |
| estimation | small_arms, aggregate: EMAX bias | -0.0383 | 0.05 or 2.0 standard errors | pass |
| estimation | small_arms, aggregate: EMAX coverage of 95% intervals | 0.875 | 0.85 to 1.0 | pass |
| estimation | small_arms, aggregate: EMAX RMSE over the plug-in's | 1.05 | 1.1 | pass |
| estimation | small_arms, aggregate: THETA_WT bias | -0.616 | 0.05 or 2.0 standard errors | **fail** |
| estimation | small_arms, aggregate: THETA_WT coverage of 95% intervals | 0.875 | 0.85 to 1.0 | pass |
| estimation | small_arms, aggregate: THETA_WT RMSE over the plug-in's | 1.03 | 1.1 | pass |
| estimation | small_arms, mixed: failed or unconverged share | 0.0833 | 0.1 | pass |
| estimation | small_arms, mixed: E0 bias | 0.0147 | 0.05 or 2.0 standard errors | pass |
| estimation | small_arms, mixed: E0 coverage of 95% intervals | 0.833 | 0.85 to 1.0 | **fail** |
| estimation | small_arms, mixed: ED50 bias | -0.0898 | 0.05 or 2.0 standard errors | pass |
| estimation | small_arms, mixed: ED50 coverage of 95% intervals | 0.958 | 0.85 to 1.0 | pass |
| estimation | small_arms, mixed: EMAX bias | -0.0408 | 0.05 or 2.0 standard errors | pass |
| estimation | small_arms, mixed: EMAX coverage of 95% intervals | 0.917 | 0.85 to 1.0 | pass |
| estimation | small_arms, mixed: THETA_WT bias | -0.38 | 0.05 or 2.0 standard errors | **fail** |
| estimation | small_arms, mixed: THETA_WT coverage of 95% intervals | 0.917 | 0.85 to 1.0 | pass |
<!-- gates:end -->

## Integration accuracy

<!-- accuracy:start -->
Relative error of each arm's integrated mean and individual variance against the numpy reference (the largest over the cell's arms), with the audit's own estimate of the mean's error beside it.

| cell | method | individuals evaluated | mean error | variance error | audited mean error | variance ratio | seconds | failure |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| base | `plug_in` | 1 | 3.24e-02 | 7.42e-01 |  |  | 0.07 |  |
| base | `taylor_first` | 1 | 3.24e-02 | 8.55e-02 |  |  | 0.01 |  |
| base | `taylor_second` | 1 | 8.88e-04 | 5.34e-02 |  |  | 0.01 |  |
| base | `gauss_hermite_3` | 27 | 1.93e-05 | 2.75e-03 | 1.93e-05 |  | 0.02 |  |
| base | `gauss_hermite_5` | 125 | 4.69e-08 | 1.78e-06 | 4.69e-08 |  | 0.03 |  |
| base | `gauss_hermite_9` | 729 | 1.21e-12 | 2.42e-10 | 1.21e-12 |  | 0.09 |  |
| base | `rqmc_256` | 256 | 3.65e-04 | 1.21e-02 | 1.04e-03 |  | 0.08 |  |
| base | `rqmc_1024` | 1024 | 5.60e-04 | 1.35e-02 | 2.51e-04 |  | 0.19 |  |
| base | `rqmc_4096` | 4096 | 9.99e-05 | 1.66e-03 | 5.21e-05 |  | 0.57 |  |
| base | `control_variate_256` | 257 | 3.14e-04 | 3.05e-03 | 4.24e-04 | 201 | 0.08 |  |
| base | `control_variate_1024` | 1025 | 1.05e-04 | 3.46e-03 | 8.37e-05 | 196 | 0.19 |  |
| high_variability | `plug_in` | 1 | 1.20e-01 | 9.44e-01 |  |  | 0.01 |  |
| high_variability | `taylor_first` | 1 | 1.20e-01 | 3.78e-01 |  |  | 0.01 |  |
| high_variability | `taylor_second` | 1 | 1.20e-02 | 2.61e-01 |  |  | 0.01 |  |
| high_variability | `gauss_hermite_3` | 27 | 8.07e-04 | 4.81e-02 | 8.10e-04 |  | 0.02 |  |
| high_variability | `gauss_hermite_5` | 125 | 1.87e-05 | 4.39e-04 | 1.87e-05 |  | 0.03 |  |
| high_variability | `gauss_hermite_9` | 729 | 2.15e-08 | 1.57e-06 | 2.15e-08 |  | 0.10 |  |
| high_variability | `rqmc_256` | 256 | 1.28e-03 | 7.14e-02 | 4.72e-03 |  | 0.08 |  |
| high_variability | `rqmc_1024` | 1024 | 2.42e-03 | 4.86e-02 | 1.36e-03 |  | 0.19 |  |
| high_variability | `rqmc_4096` | 4096 | 3.83e-04 | 9.58e-03 | 3.15e-04 |  | 0.57 |  |
| high_variability | `control_variate_256` | 257 | 1.92e-03 | 4.71e-02 | 3.52e-03 | 18.5 | 0.09 |  |
| high_variability | `control_variate_1024` | 1025 | 1.10e-03 | 2.96e-02 | 9.12e-04 | 15.8 | 0.23 |  |
| near_degenerate_law | `plug_in` | 1 | 3.08e-02 | 7.48e-01 |  |  | 0.01 |  |
| near_degenerate_law | `taylor_first` | 1 | 3.08e-02 | 8.81e-02 |  |  | 0.01 |  |
| near_degenerate_law | `taylor_second` | 1 | 5.47e-04 | 5.71e-02 |  |  | 0.01 |  |
| near_degenerate_law | `gauss_hermite_3` | 27 | 2.05e-05 | 2.87e-03 | 2.05e-05 |  | 0.02 |  |
| near_degenerate_law | `gauss_hermite_5` | 125 | 5.34e-08 | 1.82e-06 | 5.34e-08 |  | 0.03 |  |
| near_degenerate_law | `gauss_hermite_9` | 729 | 2.70e-12 | 3.75e-10 | 2.70e-12 |  | 0.08 |  |
| near_degenerate_law | `rqmc_256` | 256 | 6.81e-04 | 1.38e-02 | 1.10e-03 |  | 0.06 |  |
| near_degenerate_law | `rqmc_1024` | 1024 | 7.49e-04 | 3.06e-02 | 2.99e-04 |  | 0.16 |  |
| near_degenerate_law | `rqmc_4096` | 4096 | 1.43e-04 | 5.55e-03 | 5.62e-05 |  | 0.42 |  |
| near_degenerate_law | `control_variate_256` | 257 | 3.76e-04 | 2.11e-03 | 4.13e-04 | 204 | 0.06 |  |
| near_degenerate_law | `control_variate_1024` | 1025 | 2.09e-04 | 1.29e-02 | 9.85e-05 | 209 | 0.14 |  |
| two_laws_equal_moments | `plug_in` | 2 | 2.69e-02 | 5.99e-01 |  |  | 0.01 |  |
| two_laws_equal_moments | `taylor_first` | 2 | 2.69e-02 | 6.45e-02 |  |  | 0.01 |  |
| two_laws_equal_moments | `taylor_second` | 2 | 6.00e-04 | 3.59e-02 |  |  | 0.01 |  |
| two_laws_equal_moments | `gauss_hermite_3` | 54 | 3.62e-06 | 1.98e-03 | 3.62e-06 |  | 0.02 |  |
| two_laws_equal_moments | `gauss_hermite_5` | 250 | 1.16e-10 | 2.76e-06 | 1.16e-10 |  | 0.04 |  |
| two_laws_equal_moments | `gauss_hermite_9` | 1458 | 3.87e-15 | 1.52e-10 | 1.01e-14 |  | 0.10 |  |
| two_laws_equal_moments | `rqmc_256` | 512 | 2.28e-04 | 1.62e-02 | 9.36e-04 |  | 0.09 |  |
| two_laws_equal_moments | `rqmc_1024` | 2048 | 4.23e-04 | 6.46e-03 | 2.27e-04 |  | 0.23 |  |
| two_laws_equal_moments | `rqmc_4096` | 8192 | 6.62e-05 | 6.19e-04 | 4.53e-05 |  | 0.57 |  |
| two_laws_equal_moments | `control_variate_256` | 514 | 2.55e-04 | 4.44e-03 | 4.40e-04 | 336 | 0.09 |  |
| two_laws_equal_moments | `control_variate_1024` | 2050 | 5.65e-05 | 1.65e-03 | 9.34e-05 | 319 | 0.25 |  |
<!-- accuracy:end -->

## The hierarchy

<!-- hierarchy:start -->
One study of two arms: the nested objective against trapezoid rules over the study's and each arm's effect.

| shared rule | nodes | objective | reference | error (nats) | failure |
|---|---:|---:|---:|---:|---:|
| centred | 3 | 6.24857586 | 6.24675765 | 1.82e-03 |  |
| centred | 5 | 6.24677729 | 6.24675765 | 1.96e-05 |  |
| centred | 9 | 6.24675768 | 6.24675765 | 2.72e-08 |  |
| prior_centred | 5 | 6.26067293 | 6.24675765 | 1.39e-02 |  |
| prior_centred | 9 | 6.24605483 | 6.24675765 | 7.03e-04 |  |
| prior_centred | 21 | 6.24675723 | 6.24675765 | 4.22e-07 |  |
<!-- hierarchy:end -->

## A window against a nominal visit

<!-- window:start -->
An arm observed over times [3.0, 4.0, 5.0, 6.0] with weights [0.2, 0.4, 0.3, 0.1], reported at the nominal visit 4.0.

| moments | relative mean error | relative variance error |
|---|---:|---:|
| window, against the reference | 7.10e-12 | 3.49e-10 |
| fixed nominal visit, taken for the window | 5.14e-02 | 4.47e-01 |

Two records of one arm with no `repeated` declared: refused (`Error: validation error: arm 'A': it has several records and declares no `repeated`; whether they summarize the same individuals decides their covariance and is never assumed`).
<!-- window:end -->

## Thread invariance

<!-- threads:start -->
One evaluation of a mixed data set under 1, 2 and 8 threads: the same bytes.
<!-- threads:end -->

## Estimation

<!-- estimation:start -->
Errors are on each parameter's chart (the logarithm for `E0`, `EMAX` and `ED50`, the value for `THETA_WT`); a failed or unconverged fit stays in its count. `individual` is `mantra fit` on every individual's record, the benchmark.

| scenario | data | method | parameter | runs | failed | not converged | bias | RMSE | coverage | median seconds |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| base | aggregate | `gauss_hermite` | E0 | 24 | 0 | 3 | +0.012 | 0.107 | 0.79 | 62.6 |
| base | aggregate | `gauss_hermite` | ED50 | 24 | 0 | 3 | -0.015 | 0.193 | 0.96 | 62.6 |
| base | aggregate | `gauss_hermite` | EMAX | 24 | 0 | 3 | +0.010 | 0.056 | 0.92 | 62.6 |
| base | aggregate | `gauss_hermite` | THETA_WT | 24 | 0 | 3 | -0.201 | 1.367 | 0.92 | 62.6 |
| base | aggregate | `plug_in` | E0 | 24 | 0 | 6 | +0.014 | 0.107 | 0.83 | 4.7 |
| base | aggregate | `plug_in` | ED50 | 24 | 0 | 6 | -0.068 | 0.164 | 0.79 | 4.7 |
| base | aggregate | `plug_in` | EMAX | 24 | 0 | 6 | +0.029 | 0.056 | 0.67 | 4.7 |
| base | aggregate | `plug_in` | THETA_WT | 24 | 0 | 6 | -0.143 | 1.026 | 0.96 | 4.7 |
| base | individual | `mantra_fit` | E0 | 24 | 0 | 21 | +0.027 | 0.112 | 0.75 | 9.2 |
| base | individual | `mantra_fit` | ED50 | 24 | 0 | 21 | -0.037 | 0.176 | 0.83 | 9.2 |
| base | individual | `mantra_fit` | EMAX | 24 | 0 | 21 | -0.009 | 0.045 | 0.88 | 9.2 |
| base | individual | `mantra_fit` | THETA_WT | 24 | 0 | 21 | +0.071 | 0.262 | 0.96 | 9.2 |
| base | mixed | `gauss_hermite` | E0 | 24 | 0 | 3 | +0.010 | 0.110 | 0.83 | 207.2 |
| base | mixed | `gauss_hermite` | ED50 | 24 | 0 | 3 | -0.030 | 0.172 | 0.96 | 207.2 |
| base | mixed | `gauss_hermite` | EMAX | 24 | 0 | 3 | +0.004 | 0.049 | 0.88 | 207.2 |
| base | mixed | `gauss_hermite` | THETA_WT | 24 | 0 | 3 | -0.017 | 0.557 | 0.96 | 207.2 |
| high_variability | aggregate | `gauss_hermite` | E0 | 24 | 0 | 3 | -0.033 | 0.093 | 0.88 | 58.8 |
| high_variability | aggregate | `gauss_hermite` | ED50 | 24 | 0 | 3 | +0.050 | 0.282 | 0.92 | 58.8 |
| high_variability | aggregate | `gauss_hermite` | EMAX | 24 | 0 | 3 | +0.025 | 0.083 | 0.88 | 58.8 |
| high_variability | aggregate | `gauss_hermite` | THETA_WT | 24 | 0 | 3 | +0.000 | 0.850 | 0.96 | 58.8 |
| high_variability | aggregate | `plug_in` | E0 | 24 | 0 | 11 | -0.010 | 0.103 | 1.00 | 5.0 |
| high_variability | aggregate | `plug_in` | ED50 | 24 | 0 | 11 | -0.137 | 0.301 | 0.83 | 5.0 |
| high_variability | aggregate | `plug_in` | EMAX | 24 | 0 | 11 | +0.113 | 0.139 | 0.42 | 5.0 |
| high_variability | aggregate | `plug_in` | THETA_WT | 24 | 0 | 11 | -0.108 | 1.261 | 0.96 | 5.0 |
| high_variability | individual | `mantra_fit` | E0 | 24 | 0 | 23 | -0.032 | 0.095 | 0.79 | 9.3 |
| high_variability | individual | `mantra_fit` | ED50 | 24 | 0 | 23 | -0.171 | 0.340 | 0.67 | 9.3 |
| high_variability | individual | `mantra_fit` | EMAX | 24 | 0 | 23 | -0.018 | 0.075 | 0.83 | 9.3 |
| high_variability | individual | `mantra_fit` | THETA_WT | 24 | 0 | 23 | +0.100 | 0.279 | 0.92 | 9.3 |
| high_variability | mixed | `gauss_hermite` | E0 | 24 | 0 | 6 | -0.029 | 0.095 | 0.79 | 417.3 |
| high_variability | mixed | `gauss_hermite` | ED50 | 24 | 0 | 6 | +0.054 | 0.286 | 0.83 | 417.3 |
| high_variability | mixed | `gauss_hermite` | EMAX | 24 | 0 | 6 | +0.027 | 0.084 | 0.88 | 417.3 |
| high_variability | mixed | `gauss_hermite` | THETA_WT | 24 | 0 | 6 | +0.092 | 0.829 | 0.92 | 417.3 |
| misdeclared_law | aggregate | `gauss_hermite` | E0 | 24 | 0 | 3 | +0.033 | 0.081 | 0.96 | 62.8 |
| misdeclared_law | aggregate | `gauss_hermite` | ED50 | 24 | 0 | 3 | +0.017 | 0.126 | 0.92 | 62.8 |
| misdeclared_law | aggregate | `gauss_hermite` | EMAX | 24 | 0 | 3 | -0.003 | 0.033 | 0.88 | 62.8 |
| misdeclared_law | aggregate | `gauss_hermite` | THETA_WT | 24 | 0 | 3 | -0.090 | 0.956 | 0.88 | 62.8 |
| misdeclared_law | aggregate | `plug_in` | E0 | 24 | 0 | 6 | +0.032 | 0.082 | 0.96 | 4.7 |
| misdeclared_law | aggregate | `plug_in` | ED50 | 24 | 0 | 6 | -0.035 | 0.113 | 0.96 | 4.7 |
| misdeclared_law | aggregate | `plug_in` | EMAX | 24 | 0 | 6 | +0.018 | 0.039 | 0.83 | 4.7 |
| misdeclared_law | aggregate | `plug_in` | THETA_WT | 24 | 0 | 6 | -0.082 | 0.849 | 0.79 | 4.7 |
| misdeclared_law | individual | `mantra_fit` | E0 | 24 | 0 | 21 | +0.044 | 0.090 | 0.88 | 9.2 |
| misdeclared_law | individual | `mantra_fit` | ED50 | 24 | 0 | 21 | -0.015 | 0.127 | 0.92 | 9.2 |
| misdeclared_law | individual | `mantra_fit` | EMAX | 24 | 0 | 21 | -0.020 | 0.039 | 0.88 | 9.2 |
| misdeclared_law | individual | `mantra_fit` | THETA_WT | 24 | 0 | 21 | +0.021 | 0.192 | 0.92 | 9.2 |
| misdeclared_law | mixed | `gauss_hermite` | E0 | 24 | 0 | 1 | +0.034 | 0.082 | 0.96 | 186.3 |
| misdeclared_law | mixed | `gauss_hermite` | ED50 | 24 | 0 | 1 | -0.002 | 0.113 | 0.92 | 186.3 |
| misdeclared_law | mixed | `gauss_hermite` | EMAX | 24 | 0 | 1 | -0.010 | 0.035 | 0.92 | 186.3 |
| misdeclared_law | mixed | `gauss_hermite` | THETA_WT | 24 | 0 | 1 | -0.044 | 0.412 | 1.00 | 186.3 |
| small_arms | aggregate | `gauss_hermite` | E0 | 24 | 0 | 1 | +0.018 | 0.085 | 0.88 | 50.7 |
| small_arms | aggregate | `gauss_hermite` | ED50 | 24 | 0 | 1 | -0.080 | 0.248 | 0.96 | 50.7 |
| small_arms | aggregate | `gauss_hermite` | EMAX | 24 | 0 | 1 | -0.038 | 0.087 | 0.88 | 50.7 |
| small_arms | aggregate | `gauss_hermite` | THETA_WT | 24 | 0 | 1 | -0.616 | 1.505 | 0.88 | 50.7 |
| small_arms | aggregate | `plug_in` | E0 | 24 | 0 | 8 | +0.014 | 0.085 | 0.92 | 4.4 |
| small_arms | aggregate | `plug_in` | ED50 | 24 | 0 | 8 | -0.114 | 0.274 | 0.83 | 4.4 |
| small_arms | aggregate | `plug_in` | EMAX | 24 | 0 | 8 | -0.009 | 0.082 | 0.88 | 4.4 |
| small_arms | aggregate | `plug_in` | THETA_WT | 24 | 0 | 8 | -0.611 | 1.460 | 0.88 | 4.4 |
| small_arms | individual | `mantra_fit` | E0 | 24 | 0 | 18 | +0.011 | 0.085 | 0.88 | 1.3 |
| small_arms | individual | `mantra_fit` | ED50 | 24 | 0 | 18 | -0.102 | 0.255 | 0.96 | 1.3 |
| small_arms | individual | `mantra_fit` | EMAX | 24 | 0 | 18 | -0.040 | 0.084 | 0.88 | 1.3 |
| small_arms | individual | `mantra_fit` | THETA_WT | 24 | 0 | 18 | -0.164 | 0.524 | 0.92 | 1.3 |
| small_arms | mixed | `gauss_hermite` | E0 | 24 | 0 | 2 | +0.015 | 0.084 | 0.83 | 85.6 |
| small_arms | mixed | `gauss_hermite` | ED50 | 24 | 0 | 2 | -0.090 | 0.244 | 0.96 | 85.6 |
| small_arms | mixed | `gauss_hermite` | EMAX | 24 | 0 | 2 | -0.041 | 0.087 | 0.92 | 85.6 |
| small_arms | mixed | `gauss_hermite` | THETA_WT | 24 | 0 | 2 | -0.380 | 0.825 | 0.92 | 85.6 |
<!-- estimation:end -->

## multinma's integration points

multinma integrates an individual-level regression over an aggregate arm's covariate law at
Sobol' points placed through a Gaussian copula (`add_integration()`). Here it is asked only for
those points, over each arm's joint law of weight and the two subject effects, and the fixture's
Emax mean is evaluated at them in R; no model is fitted and no Stan program runs. The comparison
is of the integration alone and gates nothing: the two quasi-Monte Carlo rules err alike at equal
budgets, and both are far behind the Gauss-Hermite rule of the accuracy table on this integrand.

<!-- multinma:start -->
multinma 0.9.1, computed at `4de52bdeb3`. Relative error against the numpy reference (the largest over the cell's arms) of an arm's mean and individual variance from multinma's integration points and from `mantra aggregate moments` by `rqmc` at the same number of points; the audited error is MANTRA's own estimate for one scramble.

| cell | points | multinma mean error | `rqmc` mean error | `rqmc` audited mean error | multinma variance error | `rqmc` variance error | failure |
|---|---:|---:|---:|---:|---:|---:|---:|
| base | 64 | 2.35e-03 | 3.86e-03 | 4.40e-03 | 8.67e-02 | 6.62e-02 |  |
| base | 256 | 6.80e-04 | 3.65e-04 | 1.04e-03 | 3.35e-02 | 1.21e-02 |  |
| base | 1024 | 2.87e-04 | 5.60e-04 | 2.51e-04 | 1.29e-02 | 1.35e-02 |  |
| base | 4096 | 7.89e-05 | 9.99e-05 | 5.21e-05 | 3.65e-03 | 1.66e-03 |  |
| high_variability | 64 | 1.23e-02 | 1.37e-02 | 2.06e-02 | 1.86e-01 | 1.95e-01 |  |
| high_variability | 256 | 4.14e-03 | 1.28e-03 | 4.72e-03 | 8.62e-02 | 7.14e-02 |  |
| high_variability | 1024 | 1.68e-03 | 2.42e-03 | 1.36e-03 | 4.10e-02 | 4.86e-02 |  |
| high_variability | 4096 | 4.50e-04 | 3.83e-04 | 3.15e-04 | 1.70e-02 | 9.58e-03 |  |
<!-- multinma:end -->

<!-- figures:start -->
![Integration error of each method by the individuals it evaluates](assets/accuracy.png)

![Estimation error by data and method](assets/estimation.png)
<!-- figures:end -->

<!-- evidence-tier: full -->
