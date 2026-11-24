# Are a fitted network's intervals calibrated? (issue #103)

**Question.** Over data sets simulated again and again from one truth, do a fitted covariate
network's reported intervals cover the true values as often as they say? Three kinds of interval
are measured:

- the default uncertainty step's 90% intervals for the parameters beside the network. These hold
  the 31 weights at their estimates (`conditional_on_network_weights`, the default) and are never
  qualified;
- subject-bootstrap 90% intervals for the learned typical clearance;
- the fitted model's 90% prediction intervals for held-out subjects.

The correctly specified mechanistic model, fitted to the same data, is measured the same way
beside it.

**Protocol.** [`predeclared.json`](predeclared.json) fixes the truth, designs, seeds, measures,
budgets and gates. It was committed before the study ran.

- **Scenario.** The covariate scenario of [`validation/neural_prediction`](../neural_prediction/),
  built by the same functions. The true clearance is
  `CL (WT/70)^0.75 (0.3 + 0.7 CRCL^2 / (55^2 + CRCL^2))`, with 30% clearance IIV.
- **Data.** Each of 100 data sets has 200 training subjects and 100 held-out subjects.
- **Models.** Each data set is fitted twice by `lbfgs`. One fit is the network
  `CL * network(EFF, [WT, AGE, CRCL, ALB], EFFECT)` (one tanh hidden layer of 5, output gain 0.01,
  weight penalty `normal(0, 0.3)`, the penalty `validation/neural_prediction` chose on held-out
  subjects). The other is the truth's form with its four parameters estimated.
- **Parameter intervals.** 90% Wald intervals. They are taken in each parameter's chart and mapped
  back, except for the Omega cells, which use the natural-scale delta method.
- **Learned curve.** For the first 40 data sets, each fit is refitted on 40 subject bootstraps,
  each started from that data set's estimates. The 5% and 95% quantiles of the refits' typical
  clearance at ten grid points are the interval.
- **Prediction intervals.** Each fitted model and the truth simulate the held-out design 200
  times. A held-out observation is covered when its PIT lies in [0.05, 0.95].
- **What counts as calibrated.** A coverage count is consistent with 0.9 where it lies in the
  central 95% region of the binomial: 84 to 95 of 100, and 32 to 39 of 40.

Run with `just on-demand neural-calibration` (about two to three hours, on a clean tree). The tables are rendered from
[`reports/neural_calibration.json`](reports/neural_calibration.json) by
`validation/scripts/render_neural_calibration.py`.

## Findings

<!-- findings:start -->
<!-- findings:end -->

## Gates

<!-- gates:start -->
<!-- gates:end -->

![Coverage of the parameter intervals and of the bootstrap intervals of the learned typical clearance](assets/neural_calibration_coverage.svg)

## The parameters beside the network

<!-- parameters:start -->
<!-- parameters:end -->

## The learned clearance

![Typical clearance on two slices with each data set's bootstrap band](assets/neural_calibration_curves.svg)

<!-- curve:start -->
<!-- curve:end -->

## Held-out prediction

![Held-out observations' PIT under each model](assets/neural_calibration_pit.svg)

## Every fit

<!-- fits:start -->
<!-- fits:end -->

## What this does not show

- **No dynamics network.** The study does not measure a network inside a `generic_ode` right-hand
  side. Those fits take 33 to 50 minutes each, so a bootstrap of them is out of this budget.
- **One scenario, one network size, one penalty.** The results are not a general claim about
  network uncertainty.
- **No conditional interval for the learned function.** The weight-conditional uncertainty gives
  none, which is why the bootstrap is measured. Nothing here makes the bootstrap the production
  route.
