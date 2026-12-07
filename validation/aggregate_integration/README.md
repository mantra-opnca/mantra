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
<!-- stamp:end -->

<!-- outcome:start -->
<!-- outcome:end -->

## The gates

A gate the tier did not run is `not run`, never a pass. Time is recorded and gates nothing.

<!-- gates:start -->
<!-- gates:end -->

## Integration accuracy

<!-- accuracy:start -->
<!-- accuracy:end -->

## The hierarchy

<!-- hierarchy:start -->
<!-- hierarchy:end -->

## A window against a nominal visit

<!-- window:start -->
<!-- window:end -->

## Thread invariance

<!-- threads:start -->
<!-- threads:end -->

## Estimation

<!-- estimation:start -->
<!-- estimation:end -->

<!-- figures:start -->
<!-- figures:end -->
