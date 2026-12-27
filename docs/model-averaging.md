# Model averaging

`mantra average-models EVENTS REQUEST` (issue #322) answers one question with every model of a
frozen set and combines the answers. The request (`mantra.model-averaging-request/v1alpha1`) names
the candidates, the rule that weights them, the target, how the answers are combined, the decision
and what a failure does. Paths in it are read beside it. The report
(`mantra.model-averaging-report/v1alpha1`) keeps every candidate, every failure and each model's own
answer beside the combined one.

A weight or a frequency says something about the declared set only. It does not say that any model
in it is true, and none is a posterior model probability.

## Three procedures

| `weights.method` | What it is | What its intervals carry |
|---|---|---|
| `fixed` | Declared weights, one per candidate, summing to one, with a source and a rationale. No inferential meaning. | Each model's parameter uncertainty where asked for, and the models' disagreement, at those weights |
| `aic_relative` | `exp(-(AIC_m - AIC_min) / 2)`, normalized by a log-sum-exp | The same, conditional on the weights: that they were estimated from the same data is not in the interval |
| `bootstrap_selection` | Every candidate refitted to every bootstrap sample, one selected by the criterion, the target computed from that fit | Sampling, estimation and selection together |

`bootstrap_selection` refuses `parameter_uncertainty`: its refits are the parameter uncertainty, and
drawing it again would count it twice.

**When AIC weights are refused.** Every candidate must have a converged `LaplaceContinuous` (or
`FixedEffectsLikelihood`) fit of the command's events, under one treatment of the records, with no
population prior and no penalty. The fit's objective is evaluated again on those events. One that
does not come back within `1e-5` of its size was fitted to other records or under another policy,
and the candidate is not eligible. `k` is the number of estimated coordinates, listed by name.

**Bootstrap samples.** The unit is a subject, or every subject sharing a time-invariant covariate's
value (`{"kind": "cluster", "covariate": "STUDY"}`), drawn with replacement within each declared
stratum to that stratum's size. The lowest criterion wins. An exact tie goes to the model with fewer
coordinates, then to the first in the request. `failed_fit` says what a replicate with an
unconverged candidate is: a failed replicate (the default), or a selection among the rest.
`--checkpoint FILE` keeps finished replicates.

## Eligibility

A fit that did not converge, reports a boundary diagnostic or names a nearly singular Laplace block
gives no result, and neither does a plan that cannot answer the target. Two candidates that differ
only in their numbers are one model: the request is refused unless it declares
`duplicates: separate_units`, and the report then names them. `--dry-run` prints the candidates with
these checks and combines nothing.

A candidate with weight and no result leaves the report `incomplete`, with no combined value.
`failures.failed_candidate: exploratory_survivors` renormalizes the others instead. That result
states the weight removed, is never qualified, and its decision is `indeterminate`.

## The target

- **`derived_metric`**: one metric of the residual-free trajectory of one endpoint
  ([derived metrics](derived-metrics.md)) in each of several scenarios, reduced over virtual
  subjects by a mean, geometric mean, quantile or the fraction beyond a threshold. Each model is run
  through its own plan with its own random effects, and no parameter crosses models. `contrast`
  compares each virtual subject with itself in a reference scenario. A model that does not declare
  the endpoint's unit is noted. One that declares another unit is refused, never converted.
- **`mie_bioequivalence`**: the geometric mean ratios of [`mantra mie-be`](mie-bioequivalence.md),
  each candidate analysed by the same bioequivalence request.

Mixture plans and group-level effects are refused by name.

## The combination

With `K_m` equally weighted values from model `m`, each value has probability `w_m / K_m`.

- `statistic_distribution` (default) mixes the models' distributions of the statistic.
- `subject_distribution` mixes the distributions of the virtual subjects' own values: a prediction
  for a new subject.

Every quantile is the inverse of the mixture's distribution function, never an average of the
models' quantiles. The variance is reported as its two parts, `sum w_m Var_m` within the models and
`sum w_m (mean_m - mean)^2` between them, with the Monte Carlo error of the mean at held weights.
`sensitivity` repeats the result with the highest-weighted model alone, equal weights and each
model left out.

## Decisions

`first_scenario` takes the first scenario, by `value`, whose combined mean meets the threshold, or
whose combined probability of meeting it is at least `minimum_probability`. A scenario within
`monte_carlo_multiplier` Monte Carlo standard errors (2 by default) of its bound makes the decision
`indeterminate`. A bioequivalence target is decided by its own request's limits on the mixture's
interval. In both, each model's own decision stands beside the combined one and is never averaged
into it. No operating characteristic is claimed for a decision that a study has not measured.

## What departs from the published procedures

Bjugård Nyberg et al. (2024) and Aoki et al. (2017) describe both the weighted average and bootstrap
selection. MANTRA differs from them in four ways:

- no model below a 5% weight is dropped, and no nested model is excluded by a likelihood-ratio test;
- draws are not allocated in proportion to the weights: every model gives all of its draws and each
  carries its weight;
- the practical-identifiability test by saddle reset is replaced by the fit's own diagnostics;
- the objective is `LaplaceContinuous`, and no agreement with NONMEM or PsN is claimed.

Bayesian model averaging, stacking and weights that vary with the scenario are not implemented.

## What a study shows

[`validation/model_averaging`](../validation/model_averaging/README.md) puts 600 simulated studies
through every procedure: a dose choice with the true shape in the candidate set and left out of it,
and a 2x2 bioequivalence crossover.

- **With the true shape in the set, AIC weights did about as well as the lowest-AIC model alone**
  (56% against 57%, 30% against 29%, 85% against 84% and 59% against 61% of studies chose the right
  dose), and bootstrap selection about as well as both. The intervals overlap everywhere, so the
  study does not rank them.
- **Equal weights did worse there**: 1% against 57% in one design. A model the data reject keeps a
  third of the weight.
- **No procedure made up for a missing shape.** With the true one left out, the 90% intervals
  covered the true effect 22% to 49% of the time, whatever the weights.
- **Bioequivalence**: 5% to 7% of studies were accepted at the limit (nominal 5%; 100 studies, so
  the intervals reach 11% to 14%) and 96% to 100% well inside it, and the procedures hardly differed.

Results are the same bits at any thread count. The oracles are `mantra-reference`'s
`model_averaging.rs`; `crates/mantra-averaging/tests/` holds the checks.
