# Derived metrics

`mantra metrics MODEL EVENTS REQUEST` applies a derived-metric request to the endpoint trajectory
of every subject's scenario (issues #64 and #255). The request is an analysis artifact: it never
changes the model hash, and the scenario is the event document's doses, resets and covariates (its
observation records are ignored). The same request type is what `mantra design` criteria
(`docs/decision-analysis.md`), surface exploration and experimental-design estimands read.

This page is the reference for the contract. The evidence is in `validation/derived_metrics/`
(#64) and `validation/derived_events/` (#255).

The metric vocabulary (`MetricKind` and the types it names) is `mantra_model::metric_contract`,
shared with a model's processed values (issue #317): a processed value is reduced by the same
algorithm (`trajectory::reduce_metric`) over its own window, and a metric added here is classified
there (`processed_values::metric_class`) before a model can select it.

## Versions

| request | report | status |
|---|---|---|
| `mantra.derived-metric-request/v1alpha1` | answered by v1alpha2 | read losslessly; may not use a v1alpha2 field |
| `mantra.derived-metric-request/v1alpha2` | `mantra.derived-metric-report/v1alpha2` | read losslessly; may not use a v1alpha3 field |
| `mantra.derived-metric-request/v1alpha3` | `mantra.derived-metric-report/v1alpha2` | current: adds a composite-score target (issue #422) |

A v1alpha3 request may name `"target": {"composite": DEFINITION}` (a `mantra.score-definition/v1alpha1`,
with an optional `enumeration_limit` and a declared `monte_carlo {draws, seed}`) in place of an
endpoint. The metrics are then those of the score: its expectation, its exact tails and the exact
law of a change from baseline, from its items' laws. Every rule that applies to a composite target
is stated in `docs/composite-scores.md`, and the report's `endpoint_id` is the score's id.

Every request produces the v1alpha2 report. A result's `output` is a tagged payload. A scalar or
time result also keeps the v1alpha1 `value`/`time` fields, as a compatibility view; indicators,
counts, event times, series and episodes are carried by `output` alone. A v1alpha2 request's
report also lists every metric as it was resolved (`provenance.metrics`), with every default filled
in, its output type, its unit when the endpoint declares one, and its estimand.

## Trajectories (estimands)

- `continuous_prediction`: the residual-free trajectory over a closed window, read through the
  kernels' own forward loop and partitioned at every dose, infusion edge, reset and covariate
  change. A window edge on such a time names its `event_side`.
- `sampled_prediction`: only the declared sample times, with a declared interpolation rule.
- `observed_outcome`: the same schedule with every sample drawn through the endpoint's compiled
  observation law, by the sampler `mantra simulate` uses. It refuses, by name, a target endpoint
  whose draw needs data a schedule does not carry: an observed-lag chain, a hidden-Markov chain,
  an aggregate record, or a density that reads the record's clock.

Population layers are `typical`, `individual` (an explicit vector, or an `ebe` source, below),
`population` (keyed draws) and `parameter_uncertainty` (outer parameter draws, inner variability
draws, kept apart). Every metric is computed per realisation and only then summarised, never on
a mean curve.

## Metrics of a trajectory (#64)

`integral`, `maximum`, `minimum`, `time_of_maximum`, `time_of_minimum`, `value_at_time`,
`first_crossing`, `duration_above`, `duration_below`, `time_weighted_average`, and (#237, a
v1alpha2 kind) `integral_to_infinity`.

**`integral_to_infinity` (#237) is the window's integral plus a certified tail.** The tail after
the window end `T` is `c' (-A)^-1 x(T)`, where `A` is the generator of the linear system the kernel
propagates there, `c` is the endpoint's read-out and `x(T)` is the complete state. It is exact for
the model. It is not a terminal-slope (NCA) extrapolation and never a finite horizon.

- **Supported kernels:** one compartment, mammillary without an absorption model, matrix
  exponential, and a `generic_ode` on the matrix-exponential backend because compilation proved it
  affine.
- **Refused by name:** every other kernel, a sampled or observed trajectory, a declared series, a
  regimen and a decision-seeded plan.
- **Per realisation:** the tail is `tail_not_certified` (no value, the reason in
  `termination_reason`) when any of these holds:
  - a state action or covariate change follows the window end;
  - an input is active there;
  - the read-out is not linear in the state;
  - an eigenvalue of `A` is not negative.

  It is never the finite integral.
- **Certificate:** each result's `certificate.tail` holds the finite part, the tail, the tail
  fraction, the slowest decay rate and the eigenvalues' real parts.

**`time_weighted_average` is the fixed-window interval average**
`integral_a^b y(t) dt / (b - a)` of the trajectory itself. It is not a mean of grid points.
On a sampled schedule it is the declared interpolation rule's integral over the schedule,
which is a different estimand and is reported as one.

## Declared series (#255)

`series` declares closed transforms that metrics and conditions name by id. A series' `source`
is the endpoint trajectory, or a series declared before it. This is not an expression language:

| transform | value | unit |
|---|---|---|
| `absolute_change_from_reference` | `y - r` (`increase`) or `r - y` (`decrease`) | the source's |
| `relative_change_from_reference` | `(y - r) / r` or `(r - y) / r` | `1` |
| `percent_change_from_reference` | `100 (y - r) / r` or `100 (r - y) / r` | `%` |
| `cumulative_time_average` | `integral_origin^t y / (t - origin)`, its limit at the origin | the source's |
| `moving_time_average` | `integral_{t-width}^t y / width` (`trailing` only) | the source's |

A reference is always explicit and per realisation:

- `trajectory_value { time, event_side }`: the residual-free source at a time.
- `observed_schedule_value { time }`: `observed_outcome` only. It is the drawn sample at that
  visit, the same draw the follow-up is compared with.
- `declared_covariate { id }`: a numeric covariate the event document declares.
- `declared_series { id }`: a numeric event series, read as a step function, so the reference
  changes at its records.

A declared value's unit must be the source's: nothing is converted, and a source with no declared
unit cannot be checked, so it is refused. A reference of zero, a non-finite one, a missing one or
one removed at a reporting limit is a typed status (`reference_zero`, `reference_non_finite`,
`reference_missing`, `reference_censored`), never infinity or NaN.

A moving window that is not fully inside the trajectory window is unavailable. Under
`non_evaluable` the series is defined only from `window.start + width`: a reduction over the window
reduces that domain, which the certificate states, and a reading before it is
`incomplete_window`. Under `shorten_and_report` the available part is averaged and every such
point is marked `shortened`. No padding rule exists. Averages are read off prefix sums of one
adaptive integral over every window edge, the same integral `integral` uses.

## Conditions and event definitions

A condition is `{series?, comparison, threshold, unit?}`. The comparison is the equality
convention: `greater_than_or_equal` admits equality, `greater_than` does not. A tangential touch,
and any truth of measure zero, is contact: never a crossing, an attainment or an episode. It is
counted in the certificate's `detection.tangential_contacts`.

An event definition delimits episodes. Its rules apply in this order:

1. Hysteresis (`exit_threshold`, on the condition's false side) delimits raw episodes.
2. `minimum_dwell` discards raw episodes shorter than it. An episode still in progress at the end
   and still too short is listed as unconfirmed, not counted.
3. `refractory { duration, from: entry | exit }` merges an episode into the previous counted one.

A condition that already holds at the origin is `already_met_at_start` (`prevalent: already_met`,
the default) unless `count_as_incident` is declared.

A continuous search reads a grid of every segment plus refined interior extrema. A stretch on
which the condition holds that is at least the certificate's `resolution` long is never missed.
When `minimum_dwell` or `sustained_for` is declared, the grid is refined until `resolution` is at
most that duration, so every counted stretch is certified to be seen.

## Metrics of #255

| kind | output | notes |
|---|---|---|
| `condition_at_time` | indicator | with its margin `value - threshold` |
| `any_condition`, `all_condition` | indicator | three-valued over declared assessments |
| `condition_fraction` | fraction | held assessments over their number |
| `condition_duration_fraction` | fraction | time held over the window |
| `first_attainment`, `first_sustained_attainment` | event time | from the series' domain start to its end |
| `time_to_condition` | event time | explicit origin and horizon (each with an event side at a discontinuity) |
| `restricted_event_free_time` | scalar | `min(T, censoring time) - origin` |
| `crossing_count`, `time_of_nth_crossing`, `last_crossing` | count, time | `rising`, `falling` or `either` |
| `episode_count`, `episodes` | count, episode list | under the event definition |
| `excess_integral`, `deficit_integral` | scalar | `integral max(+-(y - c), 0)`: burden with magnitude |
| `change_from_reference_at_time`, `percent_change_from_reference_at_time` | scalar | sugar for the change transforms |
| `slope_at_time`, `maximum_rate_of_change`, `minimum_rate_of_change` | scalar | one-sided, inside a segment (continuous only) |
| `series_values` | time series | pointwise status, error and `shortened` |
| `probability_of_condition` | scalar | exact tail of the observation law (below) |

### Event times are censoring-aware

An event-time output is `{observation, origin, horizon}`, every time measured from the origin:

- `exact_event`: a bracketed root, a jump at a dose, or the start of a stretch at the threshold
  (continuous trajectories).
- `detected_at_visit`, `interval_censored { lower, upper }` or `interpolated`: on a sampled
  schedule, by its declared `detection` (`visit_time`, `interval` or `linear_interpolation`). It
  has no default: nothing is known between visits, and interpolation is an imputation that is
  labelled as one. The origin and horizon must be visits.
- `right_censored { time }`: no event by the end of follow-up. For `sustained_for d` that end is
  `horizon - d`, the last start a confirmation could still be seen for.
- `already_met_at_start`, and `left_censored { upper }` when the origin's state is unknown.

A sampled visit removed at a reporting limit is known to lie beyond it. That settles a condition
whose threshold is on the right side of the limit, and leaves it unknown otherwise. An unknown
visit widens an interval and moves the end of follow-up to the last visit known not to qualify.
Reporting-limit censoring of a sample and censoring of the event time are separate states, and
both stay visible.

A time to a condition is not a hazard. No hazard is estimated here.

### `probability_of_condition`

`P[Y <comparison> c | prediction]` from the endpoint's own compiled law, evaluated exactly:

- Gaussian error kinds: in closed form.
- Log-normal: through the log scale.
- A discrete law: by its enumerated mass, with the inclusive or exclusive bound the comparison
  states (`P[Y >= k]` includes `k`, `P[Y > k]` does not).
- A continuous law: through its own left-censoring CDF.

A law with no CDF is refused by name, as is a continuous mixture with a point mass. The result's
basis is `exact_conditional_tail`. Its population summary's mean is the population average of the
exact probabilities, a different quantity from a Monte Carlo frequency of simulated observations.

## Population summaries

Every summary keeps `requested`, `evaluated`, `failed` and `status_counts`. By output type:

- **Scalar, time, fraction:** quantiles, mean and standard deviation of the `ok` values.
- **Indicator:** the true, false, unknown, not-ok and failed counts; the rate among known
  outcomes with its Monte Carlo standard error; bounds over every requested realisation (unknown,
  not-ok and failed taken as false, then as true); and an interval only when declared
  (`summary.indicator_interval`: `wilson` or `clopper_pearson` at a level).
- **Count and episode list:** a histogram, the variance and the zero-event fraction, beside the
  quantiles and mean.
- **Event time:** counts by observation state, and `P[T <= t]` at the horizon and at
  `summary.event_time_points` (as lower and upper bounds where censoring straddles a point). Also
  the restricted mean `mean min(T, horizon)`, where a non-event contributes its follow-up. There
  is never a mean of event times. Under one declared horizon no censoring is random, so the
  empirical event-free curve is the Kaplan–Meier estimate.
- **Series:** pointwise quantiles over the same realisations.

## Empirical Bayes sources

`individual { source: { kind: ebe, artifact, subject } }` reads a subject's conditional mode from a
`mantra diagnostics` report, a `mantra evaluate-population` evaluation, or a fit's estimates. For a
model with occasion, period or group effects, give the evaluation or an occasion-level fit: they
hold the subject's effects at every level (a group fit does not list them, and the run says so).
The path is relative to the request file. The run checks that:

- the artifact records the semantic hash of the model the metrics run on (for a fit, pass the
  fitted package);
- the effects are the model's, in order and dimension;
- the subject is named;
- the mode converged and is not a mixture class's.

The metrics run on that subject only. The report records the artifact's kind, SHA-256, model
hash, labels, the vector and, where present, the objective. EBEs are never reconstructed from
observations.

## Decision gradients

On a decision-seeded plan (`mantra design --sensitivities`), every #255 metric reports a
certificate. It is differentiable where the derivative exists:

- `excess_integral`/`deficit_integral`: the integrand vanishes at the crossings, so moving them
  adds nothing.
- `condition_duration_fraction`.
- A transversal exact event time, by the implicit-function rule at its root, or a moving jump's
  own gradient.
- `restricted_event_free_time`: a right-censored one has gradient zero while the trajectory keeps
  its distance from the threshold.
- `time_of_nth_crossing` and `last_crossing`.
- The change metrics, by the reference chain rule.
- `value_at_time` of a running average.
- `probability_of_condition` for the Gaussian kinds and the log-normal.

Indicators, counts, episodes, visit-detected event times and hysteresis branches are
`non_differentiable`, each with a reason. They are searched by enumeration or scan, never smoothed.

## Decision criteria

A criterion's metric may declare `series` and `metric_series`. The new outputs are reduced
explicitly:

- an indicator by `indicator_rate`;
- a count by `expected_count`, `zero_event_probability` or `count_quantile`;
- an event time by `event_probability { time }` or `restricted_mean_event_time`.

A mean, loss or attainment of an indicator, count or event time is refused by name. An
experimental-design estimand and an exploration surface read only real-valued outputs (scalar,
time, fraction): an indicator is not an information-criterion contrast.

## Models with event rules (#512)

A model whose rules give doses or resets (`docs/model-events.md`) is read with the events they
generate up to the window's end, past the last record too. Every generated instant is a boundary of
the trajectory, listed in the certificate. What is refused, and why, is in `docs/model-events.md`
("Reading past the last record").

## Models with occasion, period, lumped and group effects (#512)

`mantra metrics` and `outputs`' `cumulative_integral` read these models. The occasions are the ones
the subject's own events make, as in every other command, and the value between two times is read
under the effects in force there. Those change at the first record of an occasion that a kernel
executes (`docs/model-ir.md`, "Occasion-level random effects"): a dose, a reset or an observation,
missing ones included. That time is a boundary of the trajectory even where no dose is given. A time
a metric reads is no record, so it never brings an occasion's effects in early.

| `population` | Effects |
| --- | --- |
| `typical` | every effect zero, at every level |
| `population` | fresh draws for each subject, occasion and period; members of a group share its draw |
| `parameter_uncertainty` | the same, under each draw of the structure's own uncertainty report |
| `individual`, `explicit` | `eta`, and `occasion`, `period` (one vector per group of the schedule) and `group` (every tier, in the model's order); one that is missing is refused, never zero |
| `individual`, `ebe` | the subject's modes at every level |

The report's `rng.level_purposes` names the streams of the other levels; the subject's own stream is
unchanged. Refused, with the reason:

- a periodic `regimen` on a model with occasions: nothing says which occasion a generated cycle is;
- `ode_output_integral`, which integrates one solve with one set of effects (`adaptive_probe` reads
  the same integral);
- decision gradients;
- an observed value whose residual error has an occasion or period effect: a sample schedule names
  times, not records;
- `integral_to_infinity` where another occasion or dose starts after the window.

## FREM models (#512)

A FREM model's covariates are random variables, so a drawn subject answers one of two questions, and
the request's `frem_experiment` says which: `joint` draws the effects and the covariates together and
does not read the recorded ones; `conditional_on_recorded_covariates` draws the effects given them.
It is required where subjects are drawn (`population`, `parameter_uncertainty`) and refused
everywhere else. Each result's `frem` holds the covariates drawn and the subject's cell.

`typical` is every effect at zero, and `individual` the effects given. Both read a subject in the cell
its recorded categories give; a subject with a category missing is refused by name.

## Metrics at a supplied latent vector (#237)

`derived_metrics::evaluate_subject_metrics(model, subject, latent, request, policy)` is the
per-realisation reducer for a library caller that draws or fixes the latent effects itself. A
paired counterfactual reads one subject's effects under two scenarios (`mantra-evidence`'s MIE
kernel). `SubjectLatent` holds:

- the subject's `eta`;
- one kappa vector per occasion group of the scenario's own schedule;
- one vector per period group;
- the effects of the subject's group at every tier.

On an occasion- or period-level plan, the occasion-aware loop answers every read under the
(occasion, period) pair in force there, as it answers an observation. The vector counts must match
the scenario's schedules. The request's `population` layer is not read. Refused by name:

- `observed_outcome` (it is not residual-free);
- a `regimen`;
- what the section above refuses for the model.

The occasions here are those of the scenario supplied, its observations counted.

A model whose doses are resolved at execution (`dose_values`) is accepted wherever its dose values
move no event time: a model amount or bioavailability scales a dose at its data time. A model lag,
rate, duration or lag spread, or a mammillary absorption model resolved at execution, is still
refused, because the discontinuities would depend on the parameters.

## Not supported

These are refused by name, never approximated:

- arbitrary callbacks, or expressions in a request;
- implicit baselines, unit conversion, threshold directions, visit interpolation, smoothing or
  hazards;
- a residual-noise path between independent scheduled draws;
- `observed_outcome` endpoints whose draw needs record history or state;
- a `population_mixture` model: a subject has a curve in each class and none of its own (issue #512);
- dose values that move an event time;
- on a composite-score target (`docs/composite-scores.md`): a `continuous_prediction`, a periodic
  regimen, decision seeds, an item whose law is a hidden Markov chain, an observed lag, an
  aggregate or a clock reading, and an `observed_outcome` with censoring.
