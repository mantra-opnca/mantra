# Longitudinal FREM: the weight/paracetamol example (issue #212, Stage 2)

Stage 2 of issue #212 models a covariate that changes over time and is measured with error, jointly
with the response it drives (`docs/frem.md`, "Longitudinal FREM"). This page is the worked example
and its recovery study. The exactness checks of the same contract run on every commit:
[`exactness/README.md`](exactness/README.md) covers the linear oracle, prediction, the coupled
solve and its derivatives, overlapping pathways, sparse-design identification and the refusals.

## The example and what it takes from the paper

Krzyzanski et al. (2019, AAPS J 21:68) model paracetamol in neonates with body weight both a
measured covariate and a dynamic process. This example follows its joint construction:

- **Weight:** `dBW/dt = KIN_i - KOUT BW`, `BW(0) = BW0_i`, with log-normal random effects on the
  birth weight and on the input rate, measured with additive error.
- **PK:** one compartment, `dA/dt = I(t) - CL(t)/V(t) A`, with
  `CL(t) = CL0 (BW(t)/3.226)^BWCL exp(eta_CL)` and `V(t) = V0 (BW(t)/3.226)^BWV exp(eta_V)`,
  proportional error.
- **Dosing:** nine 30-minute infusions of 40 mg every 8 h, the first between 24 h and 96 h after
  birth.
- **Sampling:** concentrations at 0.5 to 8 h after the first dose and at 0.5 to 24 h after the
  last.
- **Values:** CL0, V0, BWCL, BWV, the PK variances and both errors are the paper's estimates; W0
  and the birth-weight variance are its weight model's; Omega is diagonal, as in the paper.

The model is a composition (`fixtures/weight_pk/weight_pk.composition.json`, issue #34). A weight
child's output drives the PK child's weight input, and `mantra compose` flattens the two into one
`generic_ode`. Its `frem` trajectory declares the weight state, its measurement endpoint, its
random effects, its window and the structural pathway (`pk.BWCL`, `pk.BWV`). The PK child alone,
reading weight as data, is the control.

**Simplified:**

- **Constant rates.** The paper's input and loss rates vary with time (a delayed, exponentially
  growing `k_in(t)` and a saturating `k_out(t)`, giving the postnatal weight dip and regain).
  Here they are constant: the grammar has no time leaf (issue #303 adds one), and a clock state
  would be another state the trajectory reads, which a trajectory may not. `KIN` and `KOUT` are chosen for a gain of
  about 30 g a day.
- **No covariates on the weight model.** The paper's gestational age, sex and delivery mode are
  left out.
- **Time from birth.** The paper's time-since-dose with postnatal age is replaced by time from
  birth.
- **Held parameters.** `KOUT` is held, as the paper fixed most of its weight model: over a week the
  weight is nearly linear, and `KIN` and `KOUT` are hardly told apart. The reference weight is
  held.

The data are synthetic, from `validation/scripts/frem_weight_pk.py`. Weight comes from its closed
form; the concentrations come from scipy's Radau method at a relative tolerance of `1e-10`. No
code is shared with the engine.

## The arms

Every replicate is fitted four ways with the default `Rtr` and its default uncertainty:

| arm | model | weight is |
|---|---|---|
| joint (FREM) | the composition with its `frem` trajectory | a trajectory measured with error, fitted with the PK |
| baseline only | the PK child | the last weight at or before the first dose, constant |
| interpolation | the PK child, `smooth` linear imputation | the measured weights, interpolated and read as known |
| plug-in (ipp) | `mantra compose-stage ipp` | each subject's weight trajectory at its empirical Bayes modes from a weight-only fit, frozen |

Scenarios:
- **rich:** a weight every day from birth.
- **sparse:** birth and the first dose, the paper's design. With two weights per subject, the
  weight variances and the measurement error are not identified apart (the exactness page's
  identification section). The sparse scenario therefore holds the input rate's variance at its
  value, as the paper did. Its interpolation arm is its baseline arm: with no weight after the
  first dose, the interpolated weight is the first-dose weight over every concentration. The two
  arms fit the same model by different paths (a constant against a series), and their mean
  estimates agree to within `1e-5`, relative.

Tolerances were declared before the first run and apply to the joint arm: relative bias of a fixed
effect or residual within 10% (rich) or 15% (sparse), of a variance within 25% or 30%, and coverage
of the 95% interval within `[0.88, 0.99]` or `[0.85, 0.99]`. The controls are reported without a
verdict. Failed and unconverged fits stay in every denominator; a failed fit counts as a miss in
coverage.

## Verdicts

<!-- verdicts:start -->
Not yet run: `just on-demand frem-longitudinal-recovery`.
<!-- verdicts:end -->

## Recovery

<!-- recovery:start -->
<!-- recovery:end -->

## Is the uncertainty carried?

An arm that freezes or interpolates the trajectory reports the PK's standard errors as if the
weights were known. The ratio of the mean reported standard error to the empirical standard
deviation of the estimates shows whether the interval carries the trajectory's uncertainty.

<!-- uncertainty:start -->
<!-- uncertainty:end -->

## Variance intervals

The declared interval for a variance is symmetric on the natural scale. A variance estimate from 60
subjects is skewed, so the same fits' intervals on the variance's chart (the log of its Cholesky
diagonal) are reported beside it. They do not enter a verdict.

<!-- variance_coverage:start -->
<!-- variance_coverage:end -->

<!-- figures:start -->
<!-- figures:end -->

## Runtime and memory

<!-- runtime:start -->
<!-- runtime:end -->

## Failures

<!-- failures:start -->
<!-- failures:end -->

## What is not here

- No time-varying rates (above), and no treatment-driven weight change or feedback from the
  response: compilation refuses both by name.
- Not a comparison with the paper's estimates: its data are not public.
- No claim that the joint model predicts better than a control in general. The controls show
  where measured-with-error weights bias or overstate the certainty of the PK estimates on this
  design.
