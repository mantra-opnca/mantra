# Saddle audits and curvature-guided resets (issue #286)

A gradient-based convergence test cannot tell a saddle from a minimum. This study is the evidence for
the opt-in saddle audit (`FitConfig::saddle_audit`, `mantra fit --saddle-policy audit|escape
--saddle-metric unit-reference|information`; the contract is [`docs/saddle-audit.md`](../../docs/saddle-audit.md)).
It covers four things:

- the production controller on analytic objectives with known stationary points;
- the exchange-symmetric saddle of [`uncertainty_failure`](../uncertainty_failure/README.md) S3 under every
  supported optimizer;
- that study's controls;
- a preregistered equal-budget comparison against restart and exploration baselines.

## What was preregistered

These were fixed before the full comparison ran (issue #286, first decision gate).

**Request defaults.**
- One reset.
- The stationarity gate is the plateau bound the fitters already accept.
- The curvature tolerance is `4 delta_f / r^2`.
- The initial radius is one unit-reference length, the minimum radius is `1e-6`, and there are 8 trials, each refusal
  quartering the radius.
- The acceptance ratio is the fit's own `StoppingPolicy` rule.

**Classification.** The witness is classified against the uncertainty reports' stationary reference (issue #297).
`negative_curvature_unconfirmed` keeps the optimizer's verdict when the objective rose along every trial.

**Recovery.** A run counts as a success when it reaches a reference twin:
- its objective is within `1e-6` relative of the population's best independent reference fit;
- its exchanged rates are within `1e-3` relative of a reference at that objective, in either order;
- its individual predictions are within `1e-3` relative of that reference's.

**Strata.**
- Twenty simulated populations of S3's design. Each has a constructed start (the full model at the tied
  model's optimum) and twenty natural starts (the symmetric package start, every structural fixed effect's log jittered
  with SD 0.5). These are fitted with `rtr` and `bfgs`.
- One nonlinear `generic_ode` case, `generate_fixture.py`: Michaelis-Menten elimination with two peripherals that are
  exchangeable as rate pairs. It has a constructed start and ten natural starts, fitted with `rtr`.

**Arms**, all at one budget of 200 iterations:
- **no reset**;
- **audit only**;
- **chart jitter restarts**: the incumbent's structural log coordinates jittered with SD 0.5, refitted with the budget
  left, the best kept;
- **metric-ball exploration**: uniform in the unit-reference ball of radius one over the whole chart, seeded, the best
  kept;
- **curvature escape**: `--saddle-policy escape --saddle-metric unit-reference`;
- **a NONMEM-inspired directional baseline**: after the first exit, a fixed step of one unit-reference length along the
  smallest observed eigenvector, then the fit resumed with no acceptance test, and the resumed fit is the estimate.

Every failure stays in its denominator. Each population and arm runs in its own process, which reports its peak
resident set.

## The production controller on analytic objectives

<!-- analytic:start -->
<!-- analytic:end -->

## S3: the saddle every optimizer accepts

<!-- references:start -->
<!-- references:end -->

<!-- escapes:start -->
<!-- escapes:end -->

<!-- arms:start -->
<!-- arms:end -->

The curvature the audit reads, against the objective's own second differences along its witness,
evaluated from parameter values with no saddle-audit code:

<!-- curvature:start -->
<!-- curvature:end -->

## Controls

<!-- controls:start -->
<!-- controls:end -->

## The equal-budget comparison

The reference fits per population: the saddle each constructed start sits at, and the minimum.

<!-- comparison-references:start -->
<!-- comparison-references:end -->

S3's design, 20 populations:

<!-- comparison-s3:start -->
<!-- comparison-s3:end -->

The nonlinear `generic_ode` case:

<!-- comparison-ode:start -->
<!-- comparison-ode:end -->

![The S3 profile along the witness, the traces from the saddle, the analytic chain and the comparison](assets/saddle-reset.png)

## Independent checks

<!-- checks:start -->
<!-- checks:end -->

## Reproduce

```sh
just saddle-reset        # smoke tier, README.smoke.md, every commit
just saddle-reset-full   # this page, on demand
```

## Limits

- The constructed starts are saddles by construction. How often an ordinary fit stops at one is the
  natural stratum's question, and it is reported separately, never extrapolated from the constructed one.
- A lower objective under a misspecified model is not better recovery. Success here is recovery of a reference
  fit of the same model, not of the simulation's truth.
- No global optimum is claimed, and a clear audit is not a minimum certificate.
