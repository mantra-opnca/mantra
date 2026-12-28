# `mantra causal-er`: causal exposure-response curves by the parametric g-formula (issue #281)

```sh
mantra causal-er MODEL EVENTS REQUEST --fit FIT --output REPORT
```

Issue #338 added the follow-ons of #281, each declared in the request and named in the report:
[dynamic regimes](#dynamic-regimes-issue-338), [competing events](#competing-events-issue-338),
[informative censoring and its tipping point](#informative-censoring-issue-338), the
[doubly robust estimators](#doubly-robust-estimators-issue-338) and the
[joint-model route in continuous time](#the-joint-model-route-and-continuous-time-issue-338).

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
analysis is discrete-time on the declared grids, except under the declared joint-model route, whose
hazard is integrated along the solve and whose continuous-time assumptions are declared in the
request. Nothing here bears on NONMEM/FOCEI compatibility.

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
* `interventions`: `constant_static` levels, the histories `(e, ..., e)`; or a `kind` of
  `dynamic_exposure_rule` or `dynamic_dose_rule` with `regimes` (below). Under a doubly robust
  estimator the levels are binned regimes, or the estimator's `shifts` are the arms.
* `contrasts`: `psi(to) - psi(from)` at the horizon, in the declared direction; an arm is a level or
  a regime id.
* `estimator` (default `parametric_g_formula`): which estimator the request asks for. Every result
  names its estimator (`report.estimator`), and a result of one is never called an estimate of
  another.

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

## Dynamic regimes (issue #338)

```json
"interventions": {"kind": "dynamic_exposure_rule", "regimes": [
  {"kind": "exposure_rule", "id": "e2_hold", "baseline_level": 2.0, "mediator": "B",
   "comparison": "less_than", "threshold": 0.9, "then": {"action": "hold_zero"}}]}
```

A regime is a rule on a **declared mediator**, read on the interval's mediator value **after it is
drawn** from its transition, so the rule sees the mediator the way a clinician would at the
interval's visit. Two kinds:

* `exposure_rule`: exposure is `baseline_level` unless `mediator <comparison> threshold`, when
  `then` is `set_level` (a level) or `hold_zero`. The assigned exposure is what the hazard reads and
  what the next interval's transition reads as `exposure_lag1`.
* `dose_rule`: the interval's dose is `dose` (a constant `amount` or a baseline `covariate`) unless
  the rule fires, when it is held (`hold`) or reduced (`reduce`, a `fraction` kept). The dose is
  given at the interval's start through the fitted popPK plan at each subject's conditional mode,
  and the exposure is the plan's own interval integral (`endpoint_window_integral`) of the
  trajectory with every grid-interior dose and mediator series record replaced per draw, so
  carryover from earlier intervals is kept. The dose takes the administration of the subject's first
  observed dose inside the grid; a subject without one fails by name and stays in the denominator.

A rule on a series that is not a declared mediator, a regime kind that does not match
`interventions.kind`, a duplicate id, `levels` beside regimes, a reduce fraction outside `[0, 1)`
or an undeclared dose covariate is refused by name. Contrasts, `InterventionResult` (`regime` in
place of `level`), the grid sensitivity (`regime_acerc_shift`) and positivity (observed rows
compared against the 2.5-97.5% range of the exposure assigned per draw, `assigned_exposure_range`)
follow. Each grid reports per regime how often the rule fired per interval and the mean assigned
exposure (`regimes`). The draw keys are unchanged, so a regime reuses a level's innovations. The
identifying functional is named `g_formula_dynamic_regime_markov1_discrete_time`.

## Competing events (issue #338)

```json
"competing_events": {"treatment": "cause_specific", "series": "D", "event_value": 1.0,
  "order": "competing_first", "estimand": "total_effect", "hazard": { ... }}
```

A second declared series whose event ends follow-up, with its own cause-specific
`bernoulli_logit` hazard on the hazard's features. `order` declares which event is decided first
within an interval (`competing_first` or `primary_first`), and decides the rows each hazard is fit to:
the hazard decided second is fit to the rows the first did not end. The estimand is declared:

* `total_effect` (Young et al. 2020): the primary event's cumulative incidence with the competing
  event in force. With the competing event first, per interval `CI_D += S r`, `CI_R += S (1 - r) q`,
  `S *= (1 - r)(1 - q)`; `primary_first` is the mirror image.
* `controlled_direct_effect`: the competing hazard set to zero, `1 - prod (1 - q)`.

`IntervalRow.event` is typed (`None | Primary | Competing`); survival is what neither cause has taken,
never `1 - risk`; `competing_cumulative_incidence` is reported per arm and interval beside the
primary risk, and the table counts `competing_events`. A competing event under a doubly robust
estimator or the joint route is refused by name. The functional is named
`g_formula_cause_specific_markov1_discrete_time`, with the order and estimand in its formula.

## Informative censoring (issue #338)

```json
"censoring": {"treatment": "informative_modelled", "note": "...",
  "model": {"family": {"kind": "bernoulli_logit"}, ...},
  "dropout_sensitivity": {"log_odds_shifts": [-2, -1, 0, 1, 2]}}
```

Dropout (follow-up ending before the horizon without an event) is modelled by a declared logistic
model on the hazard's features: each at-risk row's probability of being the subject's last. The
weights are stabilized, `prod_{j<k} (1 - pbar_j) / (1 - p_j)` with `pbar_j` the marginal dropout
proportion of interval `j`, written into every row (`censoring_weight` in the person-interval
table) and entering every nuisance fit through `NuisanceRow.weight`. The report states, in
`WeightSummary.statement`, that the weights are estimated and then held: their estimation error is
not in the nuisance fits' sandwich covariances; only the subject bootstrap carries it. A request
declaring informative censoring on data with no dropout is refused by name.

`dropout_sensitivity` is a tipping-point analysis for dropout that depends on the unobserved next
interval: for each declared log-odds shift `delta`, the dropout probability of a row whose next
interval holds the primary event is `expit(logit p + delta)` (a selection model), the weights are
recomputed, every nuisance model refit and the g-formula rerun. The report gives the curve and the
contrasts at every shift (`dropout_sensitivity`), never a point claim; zero is the declared model
itself. Informative censoring under a doubly robust estimator or the joint route is refused by name.

## Doubly robust estimators (issue #338)

```json
"estimator": {"kind": "longitudinal_tmle",
  "regime": {"kind": "shift", "shifts": [{"id": "up", "delta": 0.3}]},
  "exposure_model": {"family": {"kind": "normal", ...}, ...},
  "outcome_model": {"family": {"kind": "quasi_binomial_logit"}, ...},
  "propensity_floor": 0.05, "cross_fitting": {"folds": 3}}
```

`longitudinal_aipw` and `longitudinal_tmle` are separately named estimators over a **regular**
estimand of a continuous exposure, with no mediator transition and no hazard model:

* `binned` (`half_width`): each declared level `e` stands for the stochastic intervention that
  draws every interval's exposure from its natural conditional law restricted to
  `[e - h, e + h]`; the outcome regression is fit among the rows in the bin and may not read
  `exposure` (refused by name).
* `shift` (`shifts`): the modified treatment policy `a -> a + delta` (Díaz et al. 2023) in every
  interval; the outcome regression must read `exposure` (refused by name otherwise), and its
  prediction at the shifted exposure is the regime's outcome. A constant level of a continuous
  exposure under these estimators is refused by name: it is an irregular estimand whose density
  ratio is not defined.

The exposure density `g(a | h)` is a `normal` family on the history (the hazard's features without
`exposure`; `exposure_lag1` is read as zero in the first interval, where no exposure precedes the
row, so a density on what carries over is defined there too). The iterated outcome regressions
`m_k(a, h) = E[m_{k+1}(A^d_{k+1}, H_{k+1}) | A_k = a, H_k = h]` are one `quasi_binomial_logit` fit
per interval from the horizon back, among the rows in the regime (constant where every target is 0
or 1); the next pseudo-outcome is the regression at the regime's exposure (`a + delta`, or `a` for a
bin). The clever weight at `k` is the product of the density ratios through `k` (binned:
`1{a in bin} / g(bin | h)`, the probability held at `propensity_floor`; shift: `g(a - delta | h) /
g(a | h)`, held at `1 / floor`) and of the inverse marginal uncensored proportions through `k`
(administrative censoring, declared non-informative). The efficient influence curve of the modified
treatment policy (Díaz et al. 2023) is `sum_k prod_{j<=k} r_j (m_{k+1}(A^d_{k+1}, H_{k+1}) -
m_k(A_k, H_k)) + m_1(A^d_1, H_1) - psi`: the residual at `k` reads the regression at the **observed**
exposure, and so does the fluctuation's score. AIPW (Bang and Robins 2005) adds the weighted
residuals to the plug-in; TMLE (van der Laan and Rubin 2006) fluctuates each `m_k` on the logit scale
by one weighted intercept found by Newton's method, the same intercept applied to the observed and
the regime's prediction, before it is regressed on. The curve is the estimate at every horizon
`m = 1..n`. A shift regime's ratios compound over the intervals, as `exp(delta^2 / sigma^2)` per
interval in mean square under a normal density: declare a `delta` of about half the exposure's
conditional standard deviation or less over ten intervals, and read `truncations`. A binned
regime is "always within the bin", a product of in-bin probabilities, so a bin off the bulk of the
exposures has a wide influence curve; the evidence shows one (`validation/causal_er/followups`).
There the two estimators part: TMLE's estimate is a plug-in of fluctuated regressions and stays a
risk in `[0, 1]`, while AIPW's one-step correction is unbounded and can leave the unit interval,
which its influence-curve standard error says. The influence curve gives a standard error and a Wald interval
(`influence_curve`) beside the subject bootstrap's; the bootstrap wraps these estimators as it does
the g-formula (its refit stages are `exposure_density` and `sequential_regressions`), and their
coverage is the on-demand `just causal-er-followups-coverage-pilot` (`standard` after the pilot): on
the recorded standard arm the influence-curve intervals are nominal or conservative (TMLE's lower bin
over-covers) and the subject bootstrap under-covers by five to eight points, so the influence-curve
interval is the one to read.
With `cross_fitting`, subjects are dealt into
`folds` keyed folds (`leave_subjects_out_folds`, stream `causal_er/cross_fitting/<grid>`) and every
nuisance prediction for a subject comes from models fit without its fold. No Monte Carlo runs
(`monte_carlo_approximation.estimator` is `none`), positivity is reported through the truncation
count (`doubly_robust.truncations`), and the functional is named
`regular_regime_sequential_regression_discrete_time`. The report never calls these g-formula
estimates, nor the g-formula's theirs.

## The joint-model route and continuous time (issue #338)

```json
"joint_model": {"intervention_model": "intervention.model.json", "exposure_covariate": "E",
  "event_endpoint": "EVT", "assumptions": {
    "exchangeability_given_latent_process_and_history": "...", "positivity": "...",
    "consistency": "...", "non_informative_visit_process": "..."}}
```

Under the joint route, PK, biomarker and event are endpoints of **one package** (`MODEL`: continuous
endpoints and a `time_to_event` endpoint, issue #387), fitted by an existing named population
objective (`--fit`, `LaplaceContinuous` through `mantra fit`'s one fit; no new objective). The
events hold one scored record of the event endpoint per subject: the event as an `observation` at
its time, or a right `censored_observation` at the end of follow-up (`docs/likelihood-library.md`,
"time_to_event"); a subject with neither scores no survival and the hazard is read too high, which
the fit cannot tell from a short follow-up. The
g-formula is simulation under each constant level: the fitted estimates are written by id into the
declared **intervention package** (the same model with the exposure the biomarker and hazard read
replaced by the covariate `exposure_covariate`; a target the fit does not hold is refused), the
package is compiled, and per subject, draw and level the random effects are `L z` with `L` the
fitted covariance's factor and `z` from `KeyedRng(seed, run_id, draw, subject,
"causal_er/joint_latent/<grid>")`, the same `z` under every level. The event endpoint's hazard is
integrated **along the solve** over each grid interval (`endpoint_window_integral` of the hazard
output), and the cumulative risk is `1 - exp(-H)`; the grid only chooses where the risk is read. No
discrete-time nuisance model is fit and no conditional mode is plugged in: the latent exposure
follows from the drawn random effects through the fitted model. The estimator is named
`JointModelGFormula`, the functional `g_formula_joint_model_continuous_time`, and the report carries
a `continuous_time` statement (hazard, latent, assumptions, fitted objective).

Refused by name: an event endpoint that is not `time_to_event` (no other likelihood kind is taken as
the event), a package with an occasion level, declared mediators (the route reads none), a hazard
or transition model, dynamic regimes, a doubly robust estimator, informative censoring and
competing events under the route, and a request that declares the route without an intervention
package.

**Continuous-time identification.** The route's estimate is identified under the declared
assumptions, none verified from the data: exchangeability of the exposure process with the
potential event times given the subject's latent process and observed history (the random effects
and the observed records carry every shared cause); positivity of every level under the natural
exposure process; consistency (setting the exposure covariate to `e` is the intervention the hazard
responds to); and a **non-informative visit process**: observations are taken on a schedule
independent of the latent process. Irregular or informative visit processes are not modelled and
are declared absent; they are refused by name where the grammar can see them (a visit-process model
has no place in the request). The discrete-time g-formula on a grid of width `w` approximates the
continuous-time estimate, and the grid-refinement arm of `validation/causal_er/followups` measures
the distance between the two at widths 1, 1/2 and 1/4 of the sampling on the same trial: within
1.5 pp at every width over six 200-subject trials, and no closer at the finer grids, whose
per-interval nuisance fits see fewer events. The weak-PK arm compares the two-step plug-in with the
joint route against the truth: at `e = 2` the joint route's mean bias is 2.8 pp, the plug-in's 4.1
and the typical-subject mutant's 5.2 (standard error about 1.9 pp on six trials). Each is a
measured comparison, read from that study's tables, never a property claimed of every design.

## Not provided

DAG-based identification, visit-process models, left or interval censoring of the event, repeated
events, and the joint route with mediators simulated from discrete transitions are not provided.
Occasion- and group-level popPK fits are refused by name.
[`validation/causal_er/`](../validation/causal_er/) and
[`validation/causal_er/followups/`](../validation/causal_er/followups/) are the evidence.

## References

- Braniff N. Causal exposure-response analysis: estimands, time-varying confounding, and the
  parametric g-formula. *CPT Pharmacometrics Syst Pharmacol* 2026;15(10):e70346.
  doi:10.1002/psp4.70346.
- Bang H, Robins JM. Doubly robust estimation in missing data and causal inference models.
  *Biometrics* 2005;61(4):962-973. doi:10.1111/j.1541-0420.2005.00377.x.
- van der Laan MJ, Rubin D. Targeted maximum likelihood learning. *Int J Biostat* 2006;2(1):11.
  doi:10.2202/1557-4679.1043.
- Díaz I, Williams N, Hoffman KL, Schenck EJ. Nonparametric causal effects based on longitudinal
  modified treatment policies. *J Am Stat Assoc* 2023;118(542):846-857.
  doi:10.1080/01621459.2021.1955691.
- Young JG, Stensrud MJ, Tchetgen Tchetgen EJ, Hernán MA. A causal framework for classical
  statistical estimands in failure-time settings with competing events. *Stat Med*
  2020;39(8):1199-1236. doi:10.1002/sim.8471.
