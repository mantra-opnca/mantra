# Sparse-library proposals for empirical effect functions (issue #227)

Research evidence for `mantra propose-effect` (`docs/effect-discovery.md` is the decision record):
can a SINDy-style sparse search over a declared library turn a flexible estimate of a typed effect
function into a compact expression that compiles, refits under `LaplaceContinuous` and holds up
out of sample? The method is sparse symbolic regression of a static or event-scoped map. It is not
SINDy: no state derivative is regressed and no dynamics are identified.

The limits were preregistered in [`protocol.json`](protocol.json) before the engine existed and
are frozen; the renderer refuses a protocol whose content no longer matches its digest. This page
is the full tier. [`README.smoke.md`](README.smoke.md) is the every-commit slice, which runs every
experiment at a size that gates nothing.

<!-- stamp:start -->
<!-- stamp:end -->

## Outcome

<!-- outcome:start -->
<!-- outcome:end -->

<!-- gates:start -->
<!-- gates:end -->

The primary arm is the LASSO path under the `teacher_discrepancy` rule, which admits the smallest
support the teacher cannot be told apart from, given the teacher's own standard error at each
row. It was named primary in the protocol's amendment, after the smoke tier and before any
full-tier run: with the teacher taken as exact (the `one_se` rule), a search follows the teacher's
estimation error, and proposed nonconstant functions under a null truth. Where a teacher is exact
(noise 0 on analytic functions) there is no uncertainty to read and the primary rule is `one_se`.
The thresholding solver and the `one_se` rule on an uncertain teacher are reported against the
same limits and gate nothing.

## How the evidence is made

Every data set is drawn by NumPy alone (`validation/scripts/sindy_effect_*.py`); the engine sees
typed samples, models and events, never a truth. Each workflow runs through the `mantra` binary.

1. **Engine on analytic functions.** Typed samples of a known function of body weight and renal
   function, with Gaussian teacher error on the chart, searched by both solvers. Each run is
   checked against the study's own oracle (`sindy_effect_common.py`: its own term functions,
   least squares by `numpy.linalg.lstsq`, thresholding with the ridge as augmented rows,
   coordinate-descent LASSO), which shares no code with the engine or with `mantra-reference`.
2. **Populations.** A closed-form one-compartment intravenous bolus with the effect on clearance.
   The teacher is a restricted cubic spline of each covariate (a declared network in one cell),
   fitted on every subject and on each cross-fitting fold's training events. The proposals are
   refitted beside the teacher, the null, three prespecified conventional forms and the true form,
   each with held-out scores over the same folds. Cells vary one factor of the base cell at a
   time.
3. **Bioavailability from the pre-dose concentration.** Repeated intravenous doses whose
   bioavailability falls with the concentration before the dose; the teacher is a hand-written
   expansion on an event-scoped individual parameter, sampled at each dose from the state before
   it. The data's own recursion is the oracle of the engine's predictions.
4. **A time-varying driver.** Renal function is a series covariate that changes at each dose; the
   effect is sampled at each series event through the engine's own read of the series.

The thresholding solver's ridge was set to 1% of the scaled columns' unit diagonal after the first
smoke runs, where a ridge of `1e-6` left its path on these collinear libraries holding nearly every
term or none. No full-tier result was seen before that choice.

## Figures

<!-- figures:start -->
<!-- figures:end -->

## 1. The engine on analytic functions

Class support is recovered where the selected terms' equivalence classes (columns correlated at or
above 0.98 over the fitted rows) are the truth's. Error is the root mean square difference from
the truth on the chart over the fitted rows, relative to the truth's standard deviation there (to
0.1 chart units where the truth is constant).

<!-- engine:start -->
<!-- engine:end -->

<!-- invariance:start -->
<!-- invariance:end -->

## 2. Populations: propose, then refit

Held-out columns are the refitted primary proposal's score less the comparator's, in nats per
subject over the cross-fitting folds (lower is better, so a negative number favours the
proposal); the preregistered margin is 0.02.

<!-- population:start -->
<!-- population:end -->

### The teacher's uncertainty against the teacher taken as exact

<!-- sensitivity:start -->
<!-- sensitivity:end -->

### The base cell's entries

<!-- entries:start -->
<!-- entries:end -->

### The control: regression on empirical Bayes estimates

The decision record does not accept empirical Bayes estimates as a teacher. This control runs the
same search on the null model's clearance modes as though they were the function.

<!-- control:start -->
<!-- control:end -->

### Cost against enumerating the library

<!-- cost:start -->
<!-- cost:end -->

## 3. Bioavailability from the pre-dose concentration

<!-- dosing:start -->
<!-- dosing:end -->

The lowered slot reads the same pre-dose driver as the teacher. The driver has a unit and the
grammar has no literal with one, so its reference and scale are parameters in that unit which the
refit holds. A request to evaluate the target after its own dose is refused as
`circular_evaluation_context`.

## 4. A time-varying driver

<!-- series:start -->
<!-- series:end -->

## What is not claimed

- That a selected expression is causal, biologically true, identified by the observations or valid
  outside the inputs' observed range.
- That selection frequencies are probabilities, or that an interval from an exploratory refit is a
  confirmatory statement. No chi-square reference is attached to a selected expression.
- Anything about neural components beyond their use as a teacher (#56, #103 and #177 stay `gen:X`).
- Reproduction of any external tool or data set: every population here is simulated.
