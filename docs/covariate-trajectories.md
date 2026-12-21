# Fitted covariate trajectories (issue #216)

A covariate that changes over time can be read in two different ways.

- **Known data.** The covariate is a series of known values, and the model reads it as given.
  Issue #60's `smooth` imputation interpolates between the declared values along a fixed shape
  (`linear` or `log`), and nothing about that shape is estimated.
- **A trajectory.** The covariate follows a declared parametric curve, measured sparsely and with
  error. The curve's parameters are fixed and random effects estimated jointly with the
  population model, and the curve's uncertainty reaches the model's inference.

This document is the contract for the second reading, and the resolution of the open questions
issue #216 asked. The mechanism is #212's longitudinal FREM trajectory (`docs/frem.md`,
"Longitudinal FREM"); #216 added the curve form, the population curve, the authoring macro and the
pre-fit identifiability operator.

## The contract

A trajectory is a `frem.trajectories` entry. Its latent `q_i(t)` is one of:

- a `generic_ode` **state** (`state`): dynamics and an initial value, as #212 built it;
- a **curve** (`curve`): an individual parameter that is an explicit function of a clock (issue
  #303) and of the trajectory's parameters, observed through an output port that is exactly that
  parameter.

Either way:

- **Parameters.** The parameters `alpha` are ordinary population parameters. The random effects
  `b_i` are ordinary subject-level effects of the model's one subject block, possibly none.
- **Measurements.** These are the event document's `covariate_measurement` records, scored by the
  trajectory's endpoint with additive Gaussian error on a declared identity or log scale.
- **The objective.** `LaplaceContinuous` integrates `(eta_i, b_i)` together:
  `L_i = ∫ p(y_i | eta_i, q_i) Π_k p(c_ik | q_i(t_ik)) φ((eta_i, b_i); 0, Ω)`.
  It is exact where the model is linear-Gaussian in the effects.
- **The pathways.** Each pathway is declared and held to its declaration. The response depends on
  the trajectory structurally, by reading the state or the curve (`structural`), or by covariance
  (`associated_effects`). A trajectory that declares both is checked before a fit for whether
  they are identifiable apart.
- **What is refused, by name.** A response that reads a trajectory effect directly, which would
  count it twice; feedback from the response; a dose into a state; a measured covariate read as
  known data; and a trajectory with nothing to estimate.

```json
"frem": {"trajectories": [{
  "covariate": "WT", "curve": "WT_i", "endpoint": "WT_OBS",
  "scale": "identity", "domain": "positive",
  "effects": ["ETA_W0", "ETA_WMAX"], "structural": true, "structural_parameters": ["BWCL"],
  "time_origin": 0.0, "window": {"start": 0.0, "end": 168.0}
}]}
```

`mantra model add-trajectory` writes all of it from a named form (`docs/model-authoring.md`):

```sh
mantra model add-trajectory pk.json WT WT_i --unit kg --form emax --clock "time(h)" \
  --parameter W0=3.2:kg --parameter WMAX=1.5:kg --parameter T50=120:h --parameter HILL=2:1 \
  --random-effect W0=ETA_W0:0.01 --random-effect WMAX=ETA_WMAX:0.09 \
  --error SIGMA_W=0.06:kg --window 0,168 --structural BWCL --replace-covariate-reads
```

The forms are linear, exponential approach, logistic, sigmoid Emax (defined from time zero), and
a restricted cubic spline in the clock whose knots are solver stops.

## The questions, resolved

**1. The declaration boundary: a named family, or a nested structural component?** Both exist,
at different layers, and neither is a new expression op.

- **The grammar.** A curve is an ordinary individual parameter that reads a clock, so the package
  stays the typed graph it is, and any curve the expression registry can write is a curve.
- **The named family.** It is an authoring macro: `add-trajectory --form` writes the curve from
  ordinary operations, as `add_covariate_term` writes its spline, and the form is recorded as the
  operation that made it.
- **A nested component.** A compartmental trajectory is the state form, which composition (issue
  #34) builds from a child model.

The toggle-not-code boundary of #60's `SmoothCurve` holds. A curve is a typed expression with the
grammar's derivative contract, never user code.

**2. Do the trajectory's parameters live on the existing substrate?** Yes.

- `alpha` are population parameters and `b_i` subject-level random effects of the one subject
  block. The macro puts `b_i` in their own group of a block-diagonal structure, merged with the
  group of any declared associated effect.
- Holds, population priors, estimate transfer, uncertainty, simulation and `mantra frem predict`
  therefore work on a curve unchanged.
- A population curve, with no `b_i` and `alpha` estimated, is allowed. Holding every parameter it
  reads is refused when the held request is applied.

**3. Same mechanism as #212's longitudinal FREM, or a different one?** The same.

- A curve is a second source of `frem.trajectories`, beside the state.
- It has the same objective, measurement records, pathways, overlap check and prediction.
- Downstream code reads a trajectory by its endpoint, so nothing past compilation tells the two
  apart.
- On the linear trajectory, the curve and the state give the same joint likelihood to rounding
  ([`validation/covariate_trajectories/exactness/`](../validation/covariate_trajectories/exactness/README.md)).

**4. What does information look like once the covariate carries derivatives?** It is the joint
model's own, over every coordinate, with no known-covariate approximation.

- **The covariate leaf.** A `covariate` leaf is data and carries no derivative. A trajectory is
  not data, and the model is refused if it reads one as data.
- **Through the response.** The response reads the curve as it reads any individual parameter. Its
  derivatives in `alpha` and `b_i` reach the response's dynamics at the solver's own time, and the
  measurement at the record's time, at every order. The checks are
  `crates/mantra-engine/tests/frem_trajectory_curve.rs` against closed forms of orders 1-4, and
  `crates/mantra-information/tests/frem_trajectory_curve_closure.rs`, the Laplace closures
  against central differences.
- **The information.** Every information operator, fit metric and uncertainty report of the model
  therefore includes the trajectory's uncertainty.
- **Limits.** Two research primitives refuse a time-reading model by name, as they refuse any:
  the directional adjoint, and design's exact observation-time derivative, which takes
  `central_difference` instead. The checkpointed adjoint reads a smoothly interpolated covariate
  at each instant of its solve (issue #451).

**5. What shows that a fitted trajectory is recoverable rather than merely not rejected?** Two
things together.

- **Before the fit: the operator.** It must cover every coordinate. The separately named
  fixed-effect, Omega and residual blocks cannot see a null that mixes them: the measurement error
  against the variance components is the classic sparse-trajectory null. `mantra identifiability`'s
  `laplace_expected_score_information` operator averages the exact Laplace score outer product over
  virtual subjects, over every coordinate together, scaled to unit diagonal. Its Monte Carlo
  interval is grouped by template subject, and `--held-request` holds what the fit holds. On a
  random intercept and slope it finds four, one, no and no nulls with one, two, a repeated and
  three measurement times, where the Omega block calls the two-times design identified. Its report
  also carries the pathway-overlap check.
- **After the fit: recovery against an independent simulator, by design density, with controls.**
  [`validation/covariate_trajectories/`](../validation/covariate_trajectories/README.md) gives the
  bias, the coverage and the reported standard error against the estimates' spread, beside a
  frozen two-stage plug-in and interpolation of the measured values, and beside each design's
  pre-fit verdict.

A converged fit, or an overlap check passed, is neither.

What the study found, its numbers on the recovery page:

- **The counting check.** A design recovers where each subject has more measurements than the curve
  effects that act at those times.
- **What goes wrong otherwise.** Where it has no more, each subject's curve can pass through its
  measurements. The likelihood then stays finite as the measurement error goes to zero, and fits
  collapse there or inflate it.
  - A fit there can report itself converged at the collapsed point.
  - Or its default uncertainty fails after the collapse, by name. `mantra fit` keeps such a fit with
    its uncertainty unavailable and the error named (issue #323).
- **What the operator sees.** It names the confounding a sparse design brings: with only a birth
  weight, the growth's size against the coefficient that reads it. It does not single out the
  collapse, which lies away from the point it is evaluated at.
- **The two-stage control.** A two-stage plug-in fits the measurements alone first. In a design
  that cannot inform the curve, that fit leaves the curve where it started.

## Not covered

- **Treatment-driven covariates and feedback.** A dose into the trajectory, or a trajectory that
  reads the response, is refused by name.
- **Other measurement models.** Censored, non-Gaussian or bounded measurements, other than the
  declared identity and log Gaussian errors.
- **Arbitrary stochastic processes** (SDE or Gaussian-process trajectories), and occasion-level
  trajectories.
- **Form discovery.** Choosing among curve families is issue #227's question. The covariate score
  screen (issue #85) covers the known-data reading.
- **Association geometry.** What the covariance pathway's association says about the population
  was studied for baseline covariates in issue #213 (`validation/frem_geometry/`); no report
  section came of it, and trajectories were not part of that study.
