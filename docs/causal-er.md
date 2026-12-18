# `mantra causal-er`: causal exposure-response curves by the parametric g-formula (issue #281)

```sh
mantra causal-er MODEL EVENTS REQUEST --fit FIT --output REPORT
```

What fraction of the target population would have had the event by the horizon, had every
interval's exposure been held at `e`? The command estimates that **average causal exposure-response
curve** (ACERC, Braniff 2026) and declared risk differences between levels by the discrete-time
parametric g-formula. Interval exposure comes from a fitted popPK model. A time-varying
mediator/confounder (a biomarker that both responds to exposure and drives later exposure and the
event) is simulated from its own declared transition model, and the event from a declared
discrete-time hazard.

The result is **identified under the declared assumptions**: exchangeability, positivity,
consistency and no multiple versions of treatment, measurement error, censoring, and model
correctness. They are provenance written into the report. None is verified from the data. The
analysis is discrete-time on the declared grids. No continuous-time causal validity is claimed, and
nothing here bears on NONMEM/FOCEI compatibility.

## What is separate

| Artifact | Carries |
|---|---|
| `MODEL` | the popPK model package, an ordinary executable model with no causal semantics |
| `--fit` | a single-level fit of `MODEL` (`estimates.json` or its run bundle), refused by name if it is of another package |
| `EVENTS` | the bound events: doses, concentrations, the mediator and outcome as declared numeric **series**, baseline covariates |
| `REQUEST` | `mantra.causal-er-request/v1alpha1`: estimand, exposure construction, factorization, identification declarations, numerics, uncertainty, positivity |
| runtime flags | `--threads`, `--numerical-mode`, ... as for `mantra fit`; they never change a strict-mode result |

The mediator transition and the hazard are **nuisance models of the analysis**, declared in the
request and fit there. They are never part of the model package. A model package cannot hold them:
it executes one structural kernel with subject-level random effects, while these are fixed-effect
regressions on a person-interval table.

## The estimand

* `target_population: empirical_baseline`: the analysed subjects' own baseline attributes and first
  interval mediator values, each subject weighted equally.
* `grids`: one or more interval grids. Interval `k` is `[b_{k-1}, b_k)` and the horizon is the last
  boundary. The first grid is the primary analysis. Every further grid repeats it on another
  discretization (the interval-grid / NMVT sensitivity), and the report's `grid_sensitivity` gives
  how the curve and contrasts move.
* `outcome`: an interval holds an event when an outcome-series record timed in it carries
  `event_value`. Follow-up ends with the last interval holding an outcome record. A subject followed
  to fewer intervals than the grid without an event is censored, and refused unless the request
  declares administrative, non-informative censoring.
* `interventions`: `constant_static` levels, the histories `(e, ..., e)`. Dynamic interventions are
  not provided (a G3 follow-on).
* `contrasts`: `psi(to) - psi(from)` at the horizon, in the declared direction.

## Exposure construction

Each followed interval's exposure is the time-weighted average of the popPK endpoint's prediction
over the interval, at the subject's conditional mode (EBE) of the fitted model. The integral is the
engine's `endpoint_window_integral`, the one `mantra metrics` runs. Its segments are cut at every
dose, reset and series-covariate change, a dose at the interval's start lies inside the interval and
one at its end does not. The bridge reads the compiled plan only. A biomarker-dependent clearance is
an ordinary step-forward series covariate of the popPK model.

## The factorization

```json
"factorization": {
  "baseline": ["B0"],
  "mediators": [{"id": "B", "series": "B", "read": "exact_at_start", "transition": { ... }}],
  "hazard": { ... },
  "markov_order": 1
}
```

A nuisance model declares its `parameters` (each on a `real` or `log_positive` chart, with a start),
a `family` and a `predictor`. The predictor is a typed `mantra_model::Expression` reading parameters
through `fixed` leaves and row features through `covariate` leaves. A family is either:

* `bernoulli_logit`: the distribution library's `bernoulli` with its probability bound to the
  predictor through the logit link (for the hazard), or
* `normal` with any of the endpoint likelihoods' normal-family error kinds (`additive_normal`,
  `proportional_normal`, `combined_normal`, `power_normal`, `combined_sd_normal`), for a
  transition. The variance and density are those kinds' own expressions.

Row features are `exposure`, `exposure_lag1`, each mediator `id` and `id_lag1`, `interval`,
`interval_start`, `interval_length` and the baseline covariates.

* A **transition** may read the previous interval's exposure and mediators, the baseline and the
  interval features. It may not read the current interval's exposure: a mediator is measured before
  its interval's dose, and reading it is refused by name.
* The **hazard** may read the current interval's exposure and mediators, the baseline and the
  interval features.
* `markov_order` other than 1 is refused.

Only a whitelist of expression nodes is admitted (arithmetic, `exp`, `log`, `sqrt`, `pow`, `logit`,
`expit`, `softplus`, `tanh`, `atan`, `abs`, `negate`, `min`, `max`, and `select` on data). No unit
check applies to the features.

A nuisance model is fit by maximum likelihood on its eligible rows. The transition uses rows from
interval 2 with a present response, the hazard every at-risk row. A row missing a feature its
model reads is left out of that fit and counted by reason. The optimizer is `mantra-fit`'s
Riemannian trust region, stepped in the model's expected (Fisher) information, with the population
fits' default stopping tolerances. Each fit reports its metric spectrum before any ridge
(`spectrum_without_ridge`). Where that spectrum has full rank it also reports the model-based
covariance (inverse expected information) and a subject-clustered sandwich. Elsewhere it reports
no covariance and takes no ridge. `source: supplied` uses declared values instead.

`numerics.nuisance_metric` names the metric the trust region steps in. The default is
`expected_information`; `observed_hessian` is refused by the trust region wherever it is indefinite,
and `euclidean` is the chart's identity. The choice is an optimizer setting, recorded in each fit's
report, and never causal evidence (`validation/causal_er` gate 1).

A `simulation_floor` floors simulated mediator draws, as the paper's `pmax(., 0.001)` does. It is an
approximation the fit does not make, and the report counts the floored draws.

## The Monte Carlo approximation

For each target subject and each of `draws_per_subject` draws `k`, the mediators of intervals
`2..n` are drawn from the fitted transitions with every exposure set to `e`. The cumulative risk
`1 - prod_i (1 - q_i)` is then accumulated analytically, so events are never sampled. The
innovations are `KeyedRng(seed, run_id, k, subject, "causal_er/mediator_history/<grid>")`, one
normal per mediator per interval. The level is not in the key, so every level reuses the same
innovations (common random numbers) and contrasts are paired.

The Monte Carlo standard error `sqrt(sum_s var_k(r_sk) / K) / N` is conditional on the fitted
nuisance models and the target baselines. It is the error of the integration alone and needs
`K >= 2`. Population sums go through `mantra_exec::reduce::Accumulator`. The report is bit-identical
at every thread count.

## Statistical uncertainty

`subject_bootstrap` resamples subjects with replacement within the levels of a declared baseline
covariate (`strata`). It draws and materializes the resample with `mantra_data::replication`, the
same code a project's bootstrap view uses, then on each resample it re-runs every stage:

* `pop_pk: refit` refits the popPK model from the original estimates (`fit_with_optimizer`, the
  default trust region) and re-imputes exposure. The refit, re-imputation, nuisance fits and
  g-computation together propagate the two-step uncertainty.
* `pop_pk: fixed_imputation` keeps the original exposures as data, as the paper's own bootstrap did.
  The report says popPK uncertainty is not propagated.

Intervals are percentile (type 7) intervals over the successful replicates. A failed replicate
stays in the denominator with the stage it failed in.

## Positivity

For each level and interval, the first mediator's values as the g-formula simulates them under that
level are cut into `mediator_strata` quantile strata. The observed at-risk rows of that interval
with an exposure within `bandwidth` of the level are then counted in each stratum. A level outside
the interval's observed exposure range is `extrapolation_dominated`, an empty stratum `unsupported`,
and one below `min_rows` `sparse`. The level's verdict is the worst over its intervals. This is an
ordinary support count, never an information matrix.

## The report

`mantra.causal-er-report/v1alpha1` names three things apart:

* `identifying_functional`: the functional, the factorization, the declarations, and the status
  "identified under the declared assumptions".
* `monte_carlo_approximation`: the estimator, key layout, and what the Monte Carlo error is
  conditional on.
* `statistical_uncertainty`: method, resampling unit, refit stages, interval kind and denominators.

With `outputs.person_interval_rows`, each grid also carries its person-interval table: every
followed interval's exposure (or why it failed), mediators, event and baseline. These are the data the
nuisance models were fit to, for diagnostics and independent re-analysis.

Per grid it carries the table summary (subjects, rows, events, censoring, exposure imputations and
rows excluded by reason), the nuisance fits, the curve per level (hazard, cumulative risk, survival,
ACERC, Monte Carlo error, interval and pointwise band), the contrasts and the positivity
diagnostics. Every failure is kept with its stage.

## Not provided

Continuous-time identification, dynamic interventions, joint hierarchical fitting of PK, mediator
and event with latent exposure, doubly robust estimators, informative censoring and competing
events, and DAG-based identification are G3 follow-ons. Occasion- and group-level popPK fits are
refused by name. [`validation/causal_er/`](../validation/causal_er/) is the evidence.

## References

- Braniff N. Causal exposure-response analysis: estimands, time-varying confounding, and the
  parametric g-formula. *CPT Pharmacometrics Syst Pharmacol* 2026;15(10):e70346.
  doi:10.1002/psp4.70346.
