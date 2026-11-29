# Covariate screening by a score test

`mantra screen-covariates` (issue #85) decides which candidate covariate–parameter terms are worth
fitting before any candidate is fitted. It takes a fitted null (a `mantra fit` result), adds each
declared candidate term to the fitted package with its coefficients at zero, and scores it there.
Nothing is fitted unless the request asks for confirmation fits, and those run after the gate.

```sh
mantra fit model.json events.json --output null-fit.json
mantra screen-covariates model.json events.json --fit-result null-fit.json \
    --request screen.json --output screen-report.json [--bundle DIR]
```

In R, `mantra_screen_covariates(model, events, fit_result =, request =)`.

## What a candidate is

A candidate is one form of one covariate on one individual parameter, written into the package by
the authoring operation `add_covariate_term` (`docs/model-authoring.md`) with new `real`
coefficients at zero. Every function a term adds is zero at its reference value, and at zero
coefficients a multiplicative entry multiplies the parameter by `exp(0) = 1` and an additive one
adds `0`, so the candidate's model *is* the null: its objective at the null point is the null's.

| form | functions | coefficients |
|---|---|---|
| `linear` | `z(c) - z(ref)` on the chart: on the log chart this is the power effect `(c/ref)^theta`, on the identity chart the exponential effect | 1 |
| `fractional_polynomial {powers}` | `x^p - 1` (`ln x` at `p = 0`) of `x = c/ref`, a repeated power times `ln x` once more | one per power |
| `restricted_cubic_spline {knots}` | the linear function and one truncated cubic per interior knot, linear beyond the boundary knots, in chart coordinates; knots at declared quantiles of the subjects' values or at declared values | knots − 1 |
| `treatment_contrasts {reference_level}` | the indicator of each other level a subject carries; declared levels no subject carries are dropped and reported | levels carried − 1 |

**The covariate's chart.** A numeric covariate's linear and spline terms are written on a chart:
`identity`, `log` (a positive covariate) or `logit {lower, upper}` (a covariate inside an interval).
A request names it; otherwise the event document's declaration decides it: the log chart for a
declared positive lower bound, the identity otherwise. Declared plausibility bounds alone never
choose a logit chart. A covariate value outside the chart's domain refuses the candidate by name,
with the number of subjects. A chart is the covariate's domain as `mantra-manifolds` describes it
(`Real`, `LogPositive`, `Bounded`): the screen reads coordinates, quantile knots and the
reference through those factors' own maps (`mantra_authoring::chart_coordinate`, `chart_value`),
and the expressions the package carries are held to them at every subject's value
(`mantra-screening`'s `covariate_score` tests).

**The entry** (`multiplicative`, `additive` or `chart`) is declared, never inferred from the
expression. A parameter whose variability a `bounded_variability` declaration owns (issue #109)
takes the `chart` entry, and only that one: the term joins the declaration's `chart_terms` and
enters on the parameter's chart beside its random effects (issue #299). A mismatch is refused as
`entry_does_not_fit_parameter`.

## The statistic

At the null point the screen evaluates the exact single-level Laplace closure of the candidate's
plan: the score `s = -grad NLL` and the declared information over every free chart coordinate.
With `psi` the candidate's coefficients and `lambda` every other free coordinate (fixed effects,
residual parameters, Omega's log-Cholesky coordinates):

$$
u = s_\psi - I_{\psi\lambda} I_{\lambda\lambda}^{-1} s_\lambda,\qquad
I_{\mathrm{eff}} = I_{\psi\psi} - I_{\psi\lambda} I_{\lambda\lambda}^{-1} I_{\lambda\psi},\qquad
T = u^\top I_{\mathrm{eff}}^{-1} u .
$$

`u` is the efficient score: the part of the coefficients' score no nuisance direction explains, so
a null fitted only to its tolerance does not leak its leftover gradient into `T`. The robust
statistic replaces `I_eff` by `V = sum_i u_i u_i'`, the outer products of the subjects' efficient
scores (uncentered: their mean is zero under the null). Both are read against the chi-square on as
many degrees of freedom as coefficients, the first-order asymptotic reference, unless the gate asks
for the weighted reference below; whether either holds at a design is what
`validation/critical_values/` measures (issue #195).

### An opt-in weighted reference (issue #195)

`gate.reference: {"kind": "weighted_chi_square", "bootstrap": {"draws": ..., "seed": ...}}` reads the
information statistic `T` against `sum_j rho_j Z_j^2` instead, `rho` the eigenvalues of
`I_eff^-1/2 V I_eff^-1/2` (`mantra-information`'s `score_calibration.rs`, the distribution
`mantra_model::weighted_chi_square`, Ruben's series with a rigorous truncation bound). `V` and `I_eff`
use the one nuisance projection above, so the adjusted scores' covariance is not an independent Schur
complement of anything. The reference fixes the *scale* of the statistic's variability where the
declared information is a misscaled curvature; it does not repair a score bias of the approximate
objective or a finite-sample departure from the first-order law, and every report states that. The
optional bootstrap resamples the subjects' efficient scores (information held at its declared
value) and reports the spread of the weights and of the critical value at `alpha`, with no refit.
A reference is withheld by name (the candidate is then not decided, as for any unqualified
statistic) when subjects are fewer than coefficients, when `V` is not of full rank against the
information, or when the weights' spread is beyond the series. The robust statistic has none (its
weights are one by construction) and is refused with it. The default is the chi-square, and a
request that does not ask is byte-identical in report. Whether the weighted reference is better than
the chi-square at a given design is the study's finding, not a claim here.

The information is declared in the request (`information`). The default is the Laplace expected
information's score outer product (`laplace_expected` with `form: score_outer_product`): twenty
virtual subjects per subject simulated at the null, seed 85, issue #271's audit at 0.3. Each virtual
subject's score comes from one implicit adjoint solve, with no observed Hessian. A virtual subject
the audit flags is counted, not failed (issue #366, `flagged_draws: {rule: counted,
max_information_share: 0.01}`): its score stays in the average, it is listed under
`flagged_information` on the null and each candidate, and a statistic is qualified only while the
flagged draws supply at most 1% of the information in every direction (`lambda_max(T^-1 F)`, `F` their
part of the total `T`). The share is the test, never the count of draws: one draw near a fold can
carry nearly all of a total (`validation/design_simest`'s draw 138). A screen does not search over its
draws, so on a large population it meets a flagged one by chance alone; under the old rule, one of
12,740 virtual subjects at eigenvalue 0.268 failed every candidate of a PMX-CovEval scenario
(`docs/postre.md` section 11). `{rule: fail}` restores it, and a draw with no Laplace term or that
could not be audited fails under either rule. A design search keeps the failing rule: it would steer
a sample onto the fold. The report writes the default out. The alternatives are the Laplace expected Hessian (`form:
expected_observed_hessian`), the exact observed Hessian of `LaplaceContinuous`
(`observed_hessian`), and the first-order Fisher-Rao information (`first_order_fisher_rao`,
`full` or `block_diagonal`). Every candidate's report states the objective, the information's kind,
expectation, chart and random-effect treatment, the nuisance treatment and the reference.

The shared pieces live where the rest of the workspace finds them: the dense Schur complement in
`mantra-information`'s `efficient_information.rs` (the design criteria and the surface explorer use
the same one), the chi-square in `mantra_model::chi_square`, the operator in `mantra-information`'s
`score_test.rs` (generic over any partition of the closure's coordinates), and the screen in
`mantra-screening`'s `covariate_score/`.

## What is refused, what fails, what is qualified

A candidate is **refused** before evaluation, by name: `covariate_not_declared`,
`covariate_admits_missing` (a model cannot read a covariate a subject may lack),
`form_does_not_fit_covariate`, `covariate_outside_chart_domain`, `covariate_constant`,
`knots_not_distinct`, `fewer_than_two_observed_levels`, `default_needs_time_invariant_covariate`,
`individual_parameter_not_declared`, `entry_does_not_fit_parameter`, `coefficient_id_collision`,
`compile_failed`. Its
**evaluation fails** when the closure errs or any subject fails at the null point (named; a
statistic is never summed over the rest). An evaluated candidate is **qualified** only where:

- the null is a regular fitted point: the fit converged, its conditional-Hessian audit names no
  block (issue #271), every mode search at the null converged and no factor was shifted (issue
  #283), and the observed Hessian at the null is positive definite with full numerical rank by the
  no-ridge rule of issue #106;
- the candidate's own evaluation names no block;
- for a gate on the information statistic, the efficient information is positive definite with
  full rank by the same rule (`withheld` says why not); for a gate on the robust statistic, `V`
  factors.

**The null's shape and objective (issue #300).** The fit result is a `mantra fit` result of any
latent structure (a single-level fit under `LaplaceContinuous` or `AdaptiveGaussHermiteContinuous`,
or the fit of an occasion-, group- or group- and occasion-level plan, read by its `latent_structure`
tag; issue #185), and every candidate is scored under the null's own objective, named in the
report. Each shape uses its own score and only the information it has:

| null | score | observed Hessian | score outer product (default) | Laplace expected Hessian, first-order |
|---|---|---|---|---|
| single level, `LaplaceContinuous` | exact closure | yes | per-subject virtual draws, adjoint scores | yes |
| single level, AGQ | exact AGQ closure | yes (the AGQ objective's own) | refused | refused |
| population mixture | exact class-marginalized closure, weights among the nuisance coordinates | yes, weights included | population replicates (`LaplaceContinuous`, fixed weights) | refused |
| occasion level | occasion closure; log-determinant gradient as the fitter's declared treatment | refused (its closure has no log-determinant curvature) | population replicates | refused |
| group, group-occasion, group chain | group closures; log-determinant gradient by central differences with the mode re-solved | refused | population replicates | refused |

A refusal names the pairing and the information that shape has; nothing is substituted. The null is
qualified by its observed Hessian where its shape has one, by the request's information otherwise.
A residual effect bound away from the subject, a policy that excludes the log-determinant's Hessian
under an observed form, or one that projects random effects is refused by name. Confirmation fits
use the fitter of the null's shape (the occasion, group, group-occasion and group-chain fitters with
their default treatments).

## The gate

`gate {statistic, alpha, multiplicity}` is declared, with no default: `information` or `robust`,
and `none`, `holm` or `bonferroni` over every declared candidate (refused and failed ones included
in the family size). A candidate the gate cannot read is `not_decided`, never `not_passed`. The
counts satisfy `refused + evaluation_failed + evaluated = declared`, `qualified + unqualified =
evaluated` and `passed + not_passed + not_decided = declared`.

## Evaluation and attribution

`evaluation: per_candidate` (the default) evaluates each candidate's package; `envelope` writes
every candidate's coefficients into one package, evaluates it once and reads each candidate with
the others excluded, which is exact because a coefficient at zero leaves the model unchanged.

For a covariate with an evaluated spline, each other form on the same parameter and entry is read
from the spline's efficient score and information with no fit. A linear term on the spline's chart
is the spline's first function, so its projection reproduces its own statistic exactly; any other
form is regressed on the spline's functions over the subjects' values and reported with that
regression's `R^2`. The spline's statistic minus the projected one, on the remaining degrees of
freedom, is what the form leaves unexplained.

## Confirmation fits

`confirm {select, optimizer, fit}` fits the candidates that passed (`passed`) or the `top {count}`
by gate p-value, from the null with the coefficients at zero, and reports `2 (NLL_null -
NLL_candidate)`, the coefficients' estimates and the fit's conditional-Hessian audit. A fit that
converges above the null's objective is `above_null`, kept and named. These fits are post-selection
and exploratory: the candidates were fitted because the screen chose them.

## Evidence

`validation/covariate_score_screening/README.md` is the study the defaults rest on, and it lists the
decision gates it informs. In short: the Laplace expected information (the default) gives a statistic of
nominal size, rich and sparse. The observed Hessian and the robust statistic reject above nominal,
and the observed statistic outgrows `2 dNLL` as the effect grows. The full first-order information
over-informs a covariate coefficient and almost never rejects. The block-diagonal first-order
information behaves close to the Laplace expected one at a fraction of its cost. The expected
screen costs about as much as fitting the candidates on a cheap model, and less as fits get dearer;
`evaluation: envelope` shares its virtual population across candidates. The independent
oracle (`mantra-reference`'s `score_test.rs`: dense jets of the exact Gaussian marginal, Gauss-Jordan
quadratic forms) holds the operator to the efficient score, the efficient information and the
statistic on a model where Laplace is exact, and holds the first-order form to the exact expected
information there.
