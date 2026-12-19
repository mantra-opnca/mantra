# Calibrated two-model discrimination

Issue #238, research. Crate `mantra-discrimination`, command group `mantra discriminate`.

A modeller has two prespecified rival models, A and B, and asks how often a declared procedure
would prefer A, prefer B, or prefer neither, under declared data-generating scenarios and designs.
This analysis answers that by simulating each scenario, fitting both models to every dataset and
applying the procedure. Its result is always of the form

> the declared procedure returned D under statistic S, thresholds c, design d and scenario s

and never "model B is true" or "model B is better". No NONMEM or FOCEI compatibility is claimed:
every fit is MANTRA's `LaplaceContinuous` (or another objective the fitter names), and the report
carries that name.

## 1. Artifacts

| Artifact | Role |
|---|---|
| `mantra.model-discrimination-request/v1alpha1` | An analysis request beside two model packages and the events. Never part of a package. |
| `mantra.model-discrimination-report/v1alpha1` | The result of `apply` (its `observed` section) or `study` (its `designs`). |
| `mantra.model-discrimination-check/v1alpha1` | What `check` resolved: coordinates, thresholds known before a study, designs, cells, dataset count. |

Paths a request names (an external generator, a design's events) are read beside the request.

## 2. The procedure

### 2.1 Fits

Each model has a frozen fit specification: the optimizer (default `rtr`), an iteration budget, held
parameters, and declared starts (`package`, `values`, or `from_fit_of_other`, which transfers the
other model's estimates by the shared estimate transfer). With several starts the converged fit of
lowest objective is kept and the report counts the datasets whose starts disagree. Nothing about a
fit is chosen after seeing a dataset.

A fit specification may declare `population_prior` (issue #383, `docs/population-priors.md`), an
inline prior document. Every fit of that model is then the posterior mode named
`map(<objective>)`. The document is resolved against its model before any dataset is simulated,
so a factor naming no parameter of the model fails the request. A hierarchical (shrinkage) factor
has no mode and is refused. `discriminate apply` refuses a prior converted from a fit of the very
events file it judges (`population_prior::refuse_reused_events`, the check `mantra fit` runs).

A model whose every coordinate is held is a simple hypothesis. Its "fit" is its objective at the
package's values: every marginal optimizer reports a plan with no estimated coordinate as one
evaluation, converged at iteration 0, with its uncertainty not applicable (issue #382), so the
model's own declared optimizer is used.

### 2.2 Statistics

Every statistic `T` is oriented so that a larger value is more evidence for B.

| `kind` | Definition | Reads |
|---|---|---|
| `likelihood_ratio` | `T = 2 (NLL_A - NLL_B)` of the two minimized objectives. The request declares which model is `restricted`; the degrees of freedom are the difference of the two models' estimated coordinates. A full fit worse than the restricted one beyond `negative_tolerance` is a statistic failure. | objectives |
| `log_score_difference` | `T = sum_u (l_B,u - l_A,u) = NLL_A - NLL_B`, each term the unit's term of its model's objective at that model's fit. `standardized: true` gives Vuong's form, `sqrt(n) mean(d) / omega`, `omega^2` the variance of the unit differences with divisor `n`. | unit terms |
| `aic_difference` | `T = AIC_A - AIC_B`. A named policy, not a test. | objectives, `k` |
| `bic_difference` | `T = BIC_A - BIC_B`, `n` the declared sample size (subjects or informative records). A named policy, not a test. | objectives, `k` |
| `weighted_endpoint_utility` | `T = sum_e w_e (D_A,e - D_B,e) + w_shared (S_A - S_B)`. A composite decision utility, never a likelihood ratio. | endpoint terms |
| `map_objective_difference` | `T = MAP_A - MAP_B`, each the minimized `-log L~(D \| psi) - log pi(psi)` of its model under its own declared prior, reported with both parts (`map_parts`: likelihood, prior, total). A difference of unnormalized log posterior densities at two modes; never a likelihood ratio, a Bayes factor or a marginal likelihood. | objectives and their parts |

The two fits must name the same objective. `map_objective_difference` needs both models to declare
`fit.population_prior`, and every other statistic refuses a fit under one, because a MAP objective is not a
likelihood. The MAP statistic has no nominal reference, so its thresholds are empirical, `never`, or
`fixed`. A fixed threshold is refused where either prior has a factor known only up to a constant (`flat`,
`network_roughness`): such a cutoff would be relative to an arbitrary constant. The prior term belongs to
no unit, so `distinguishable_above` is refused with it.

### 2.3 The rule

- A is rejected where `T > reject_a_above`.
- B is rejected where `T < reject_b_below`.
- `prefer_b` where only A is rejected, `prefer_a` where only B is.
- `indeterminate` otherwise, with a reason: `neither_rejected`, `both_rejected`,
  `indistinguishable` (the variance statistic `n omega^2` is not above `distinguishable_above`),
  `endpoint_constraint:<endpoint>` (the preferred model harms a declared endpoint by more than
  `max_harm_nll`), or `regularity_check_failed`.

A classical nested test declares `reject_b_below: never`: failing to reject the restricted model
is indeterminate, not a preference for it.

### 2.4 Thresholds

| `provider` | Value | Condition |
|---|---|---|
| `never` | none; that side is never rejected | |
| `fixed` | the declared number | |
| `nominal` | chi-square quantile for `likelihood_ratio` on the side that rejects the restricted model; standard normal for the standardized log-score | the request declares `regular: true`; a dataset where either fit reports a boundary diagnostic is `indeterminate`, never judged by the nominal value |
| `empirical` | the tail quantile of the statistic over the calibration replicates of a named scenario | reported with its order-statistic Monte Carlo interval and the replicates that gave no statistic |

An empirical threshold over a scenario with several truth points is a composite null and its
treatment is named: `plug_in` (one declared point), `worst_case` (the most conservative point in
that tail), or `weighted` (the weighted mixture of the points' samples).

Calibration and evaluation replicates run on separate keyed streams. A threshold is never judged
on the sample that set it.

## 3. Estimands

| Regime | Scenario declaration | What the report estimates |
|---|---|---|
| Nested, null declared | generator `a` (restricted) with `hypothesis: null` | `P(prefer_b)` under A: the type-I error of the procedure, with its Clopper-Pearson interval |
| Nested, alternative declared | generator `b` at declared effect sizes with `hypothesis: alternative` | `P(prefer_b)` under each: power |
| Strictly non-nested | generators `a` and `b`, with or without roles | the directional confusion matrix: `P(prefer_a)`, `P(prefer_b)`, `P(indeterminate)`, `P(failed)` under each |
| Overlapping or equivalent | a generator in the intersection | the same matrix; the procedure should return `indeterminate`, and how often it does not is the estimate |
| Neither model | an `external` generator | which candidate the procedure selects under the declared statistic. Never recovery of a true model; the report says so in a note. |

The words type-I error and power appear only for a scenario that declares a hypothesis role and
which decision counts as the rejection. Every rate's denominator is every replicate requested and
run: a failed simulation, a failed or unconverged fit of either model, and a statistic that could
not be formed are outcomes with their own rates. Rates conditional on a valid statistic are
reported beside them as diagnostics.

## 4. The independent unit

`log_score_difference` and the variance pretest need the objective to be a sum over independent
units. The unit is the block of the join of the two fits' factor partitions (issue #316): a
subject where both fits are subject-level, a group where either carries a group-level effect. The
terms come from the comparison's own loader (`mantra_project::comparison::paired_units`).

Additivity is checked on every dataset, not assumed: the unit terms of each fit must sum to its
objective within `1e-8` relative. Where they do not, the unit summary says why and a statistic
that reads units is a named statistic failure.

| Structure or record | Unit | Status |
|---|---|---|
| Single-level `LaplaceContinuous` (also AGQ, expected-curvature) | subject | additive |
| Occasion or period effects (IOV) | subject: occasion effects are nested in it | additive at the subject, never at the occasion |
| Group-level effect in either model | the coarser group | additive at the group; subject terms are not independent |
| Censored records | their unit | part of the unit's term, alike in both models |
| Aggregate records (`aggregate_observation`) | the arm's subject | one unit per arm; a unit is a summary, not an individual |
| Subject with no informative record in either fit | none | left out of the count |
| Subject failed in one fit | | no unit statistic; named |
| Models with differing endpoint factorizations | | the total statistic is formed; endpoint evidence is unavailable and named |
| First-order Gaussian laws | | the objective decomposition is unavailable by name; no endpoint evidence |
| Fits under a population prior | | refused |
| FREM packages, model-event rules | | the command refuses them by name |

## 5. Vuong's assumptions under `LaplaceContinuous`

The standardized statistic is asymptotically standard normal only under conditions the request
must declare (`regular: true`) and that MANTRA cannot verify:

1. Units are independent and identically distributed draws of the design. A template replicated to
   `N` subjects satisfies this by construction; an unbalanced observed design does not exactly.
2. Each model's estimate converges to an interior pseudo-true value with a nonsingular
   information. A variance at zero, a parameter at a bound or a non-identified direction breaks it;
   the boundary check catches only what the fit's own diagnostics name.
3. The two models are strictly non-nested and distinguishable at the pseudo-true values: `omega^2 >
   0`. Where `omega^2 = 0` (nested or overlapping models at the null) the statistic's law is a
   weighted chi-square, not a normal; the `distinguishable_above` pretest is how a request guards
   it, and its threshold is itself calibrated or fixed.
4. The unit terms are terms of the likelihood. `LaplaceContinuous` is an approximation of the
   marginal likelihood: the unit term is each subject's Laplace term, so the statistic compares
   Laplace objectives. Where the Laplace error differs between the models the comparison carries
   that difference. The empirical provider calibrates the statistic as computed, approximation
   included; the nominal provider does not.

For these reasons the simulate-and-refit study is the reference and a nominal threshold is an
opt-in that the study can audit.

## 6. Endpoint evidence

Per endpoint, the report gives `D_A,e - D_B,e`: the difference of the endpoint's conditional data
NLL at each model's own joint mode (issue #225), endpoints aligned by fingerprint. It is not the
endpoint's marginal likelihood, and the shared terms (priors, Laplace correction) are reported as
one difference, never apportioned. An `endpoint_conflict` is a dataset whose endpoints disagree in
sign. Because the terms are conditional on the modes, an endpoint's evidence can oppose the total
even with one endpoint: the shared terms carry the rest.

## 7. Designs, replicates and streams

A design is the template events, the template replicated to `N` subjects
(`mantra_data::replication::replicate_subjects`), or a named event document. Observation values in
a design are placeholders; the study simulates them.

Replicates are fixed in number, or run in declared batches until the Clopper-Pearson interval of
every decision rate of the cell is narrower than a declared width. The stop reads interval widths
only, never which side of a gate an estimate lies on.

Every stream is keyed by `(seed, "model-discrimination-v1/<phase>", replicate, subject, purpose)`.
The key omits the design, the scenario and the truth point, so cells share random numbers: two
scenarios differ by their generator, not their noise, and a design whose subjects are among
another's shares those subjects' draws. Rates of different cells are therefore positively
correlated; each cell's interval is still valid on its own.

Results are bitwise identical at any thread count and whether or not a run was resumed
(`--checkpoint`, an NDJSON under the fingerprint of every input file; another analysis's file is
refused).

## 8. Endpoint policies

The default is the joint analysis. Two declared alternatives change what is decided, never how a
statistic is read:

- `leave_out_endpoints` names endpoints whose records are removed before either model is fitted,
  on every simulated and observed dataset alike. A residual parameter only those endpoints read is
  held at its package value in each model (a note in the report lists them). What remains may no
  longer inform a model: a fit that then stops short is a counted failure of that model, not a
  preference for the other.
- `weighted_endpoint_utility` is a statistic: a weighted sum of the endpoints' terms of section 6
  and, with a declared weight, the shared remainder. It is a declared policy, calibrated as a
  whole or given fixed thresholds; it is never a likelihood ratio and takes no nominal threshold.
  An endpoint with no declared weight is a failed statistic, never a weight of zero. The rule's
  `endpoint_constraints` make a preference indeterminate while it costs a named endpoint more
  than a declared amount.

## 9. Accelerators

Each estimates the power of a rule without the study's full count of fits. None is the reference,
and each refuses by name what it cannot assess. All three (mapped, parametric and the geometry
diagnostics of section 10) refuse a model declaring `fit.population_prior`: they read likelihood
terms or a noncentral law of refitted likelihoods, and a posterior mode has neither. A MAP
comparison is calibrated by `discriminate study` alone.

**Mapped power** (`discriminate mapped`, after the Monte Carlo mapped power of Vong, Bergstrand,
Nyberg and Karlsson). Per design and alternative cell, one dataset of at least `mapped.units`
subjects (the design repeated) is simulated and both models are fitted to it once. The units'
paired terms are then resampled at the design's size, the same number from each design subject's
copies, and the rule applied to each resample's sum. It reports the rate with a finite-pool
standard error (the spread across `pools` disjoint sub-pools) apart from the resampling error.
It assumes the estimates at the design's size are those of the large fit, so it ignores the
optimism of refitting: on the nested fixture it reads low power too low. Refused: a null scenario
(the pool is drawn under an alternative), a unit that is not the subject, an objective whose
units do not add to it, a statistic that reads endpoint terms, and an empirical threshold with no
study report to read it from.

**Parametric power** (`discriminate parametric`), for a likelihood-ratio statistic of a declared
nested pair only, reading the statistic under an alternative as noncentral chi-square with the
test's degrees of freedom:

- *estimated* (after Ueckert, Karlsson and Hooker): the noncentrality fitted by maximum
  likelihood to the statistics of the study's first `parametric.replicates` evaluation replicates
  (the study's own keyed replicates, through its checkpoint), with a percentile interval over
  keyed bootstrap resamples. A replicate with no statistic is left out of the fit and counted
  (`valid` beside `replicates`).
- *local*: `delta' I_eff delta`, the tested parameters' shift in their efficient information
  within the full model's first-order Fisher-Rao information at the null (reduced variant; the
  full variant's dependence of the covariance on the fixed effects overstated the noncentrality
  about fourfold on the nested fixture). Nothing is simulated or fitted. Refused where the
  generator is not the full model, the truth point moves a parameter both models have, or a
  tested parameter is not real-domain.

Both are regular theory: neither is offered for a boundary test or a non-nested pair.

## 10. Geometry diagnostics

`discriminate geometry` simulates and fits nothing. Per design and alternative cell it reports
the first-order marginal-law and typical-subject separations of the generator from each candidate
that is not it (`mantra-screening`'s quadratic forms, never called distances); for a nested pair,
the tested direction's information with the nuisance parameters known and estimated and the angle
between the two (ninety degrees: the nuisance parameters cost the test nothing); and the
baselines a diagnostic must beat: the unweighted squared distance of typical predictions, and
each candidate's information condition number and log determinant. These are diagnostics of the
models and the design, never a power; a design chosen from them is verified by a study.

## 11. Commands

```sh
mantra discriminate check A.model.json B.model.json events.json request.json
mantra discriminate study A.model.json B.model.json events.json request.json --checkpoint run.ndjson
mantra discriminate apply A.model.json B.model.json observed.events.json request.json \
    --calibration study.report.json --design n24
```

```sh
mantra discriminate mapped A.model.json B.model.json events.json request.json
mantra discriminate parametric A.model.json B.model.json events.json request.json --checkpoint run.ndjson
mantra discriminate geometry A.model.json B.model.json events.json request.json
```

`apply` judges one observed dataset. An empirical threshold is read from a study report of the
same request (checked by digest); without one the dataset has a statistic and no decision.

## 12. Evidence

`validation/model_discrimination/`. The oracle is `mantra-reference`'s `discrimination.rs`: the
closed-form Neyman-Pearson test of two simple linear-Gaussian hypotheses, the exact log density
of that model, a plain-loop Vuong statistic and a summed binomial tail.

The preregistered study (`protocol.json`, `just on-demand model-discrimination-study`) gave
outcome `b`: simulation and refitting is the analysis, and `discriminate parametric`'s two
estimates are planning accelerators for a regular nested pair judged by its likelihood ratio.
They read low at 12 subjects, the estimated one overstates power for a variance on its boundary,
and a study confirms what they suggest. Mapped power did not meet its gate. No geometry
diagnostic ranked the designs of both pairs, so there is no design search: `discriminate
geometry` reports the diagnostics and is never a surrogate for power.
