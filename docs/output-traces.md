# Output traces (issue #100)

An **output trace** answers "what were this model's internal and derived values at these records
or times?" without changing the model, manufacturing observations, or widening the diagnostics
schema. It is a detachable request/report pair:

- request: `mantra.output-trace-request/v1alpha1` (schedule, quantities, evaluation context);
- report: `mantra.output-trace-report/v1alpha1` (typed rows, subject/run values, failures,
  provenance);
- CLI: `mantra outputs MODEL EVENTS REQUEST [--evaluation EVAL.json] [--threads N] [--output OUT]`;
- library: `mantra_api::engine::output_trace::compute_output_traces`; R: `mantra_outputs()`.

Changing only the request never changes the model hash or the event fingerprint; both are echoed in
the report beside the request hash, the solver policy and the context.

## Schedule

| kind | rows | side |
| --- | --- | --- |
| `events` | one per matching source record; repeats and equal timestamps are kept | `record_side` is relative to that record in the total event order |
| `times` | one per explicit finite time, including times between source events | `event_side` is before/after a coincident boundary as a whole |
| `grid` | one per `start + i * step` up to `end` (issue #327): each time computed from `i`, never summed, an `end` within rounding of the grid reached exactly, at most 100 000 times, a non-positive step or a reversed range refused | `event_side`, as for `times` |
| `union` | stable concatenation; every requested row identity is kept | as declared by each member |

An `events` selector filters by `record_classes` (`dose`, `infusion_start`, `infusion_stop`,
`reset`, `series_event`, `covariate_value`, and the observation states `observed`, `censored`,
`aggregate`, `missing`, `excluded`; `observation` means all five), `series` ids and `endpoints`.
Observation-class rows are never reduced to observed-only, and a missing or excluded record is a row,
not a probe to be skipped. Arbitrary times are runtime-only probes: they are not observations and
never enter a likelihood.

## Row quantities

`state` (a readable amount, never silently converted to a concentration; transit and mammillary
absorption stages and `unabsorbed` are addressable), `endpoint_prediction` (residual-free, through
the endpoint's own accessor), `population_parameter`, `random_effect`, `individual_parameter`
(evaluated freshly at each row in its covariate/series context, including event-scoped #99
parameters that read state, `has_covariate_occurred` markers and series-backed categorical
covariates), `record_log_likelihood` (event rows on an observation-class record, only where the
likelihood factorizes per record; rejected for a hidden-Markov endpoint) and `expression` (a closed
DAG over earlier quantity ids, constants and `time`, with cycle, unknown-id, domain and unit checks).

## Opt-in derived sources

These are computed only when a request names them, so a request that does not pays nothing for
them. None widens the model, the events or any other report.

| `source.kind` | value | defined for |
| --- | --- | --- |
| `component_flow` with `flow: transfer {from,to}` | amount per time moving between two compartments | kernels that declare flows (below) |
| `component_flow` with `flow: elimination {from}` | amount per time leaving through the elimination sink | the same |
| `component_flow` with `flow: net_internal_rate {compartment}` | `dA/dt` from the component's own dynamics, **excluding** dose and infusion input | the same, and `generic_ode` |
| `residual_scale {endpoint, form}` | the endpoint's residual SD or variance at the row's residual-free prediction and latents (`standard_deviation` or `variance`, never defaulted) | the built-in normal-family error models (`additive`, `proportional`, `combined`, `power`, `combined_sd`, `lognormal`, the last on its log scale) |
| `residual_parameter {parameter, form}` | a declared residual parameter as `scale` or `variance` (the `sigma` leaf's contract) | any residual parameter |
| `covariance_cell {block,row,col,form}` | a cell of a declared random-effect block's Omega, `variance` (covariance off the diagonal) or `sd` (correlation off it), the `omega` leaf's contract | any declared block |
| `cumulative_integral {endpoint, from?}` | the integral of the endpoint's residual-free prediction from `from` (default the subject's first dose) to the row time, an AUC for a concentration endpoint | every model but one with a population mixture, FREM or model-triggered events |

**Component flows** are the dynamics' own rate laws read off the compiled component, in amount per
time, at the row's state, covariates and latents (so under an occasion draw each row carries its own
occasion's parameters). They are declared for the one-compartment analytical kernel (elimination
`CL/V * A`, depot absorption `Ka * A`), `mammillary_linear` with direct or depot dosing (elimination,
central/peripheral transfers, depot absorption), Michaelis-Menten (`Vmax A / (Km + A)`), zero-order
elimination (`K0` while the compartment holds an amount, else zero) and `matrix_exponential` (each
declared transfer and elimination). A `generic_ode` component writes one expression per compartment
and does not separate flows, so it answers `net_internal_rate` only, by evaluating its compiled
derivative tape at the row's state. `transit_absorption_linear` and `mammillary_linear` with an
absorption-model dosing declare none: their absorption stages are dose history, not compartments
with a rate law (the stage amounts stay readable as `state`). A kernel whose probe read exposes no
component state (transit-dosed `generic_ode`) answers a flow `unavailable`, as it answers the state.

**Cumulative integrals** reach the trajectory evaluator of derived metrics (issue #64) through the
same scenario reduction, event-boundary segmentation and adaptive quadrature `mantra metrics`
applies to an `integral`, not a second evaluator; a row before `from` is `unavailable` and a row at
it is exactly zero. On an occasion, period, group or `iov_lumped` model the integral is cut where the
effects in force change, and each piece is read under its own. The model carries no time unit, so no
unit is inferred for the result.

A `population_mixture` model is refused by name (issue #512): a subject has a curve in each class and
none of its own. A FREM model's cells are recorded, so each subject is read in its own; a subject with
a category missing is refused by name.

Units follow the source: a residual SD carries the endpoint's unit and a variance its square, a
residual parameter its declared unit (squared for `variance`), and a covariance cell none.

## Fit-time traces

`mantra fit MODEL EVENTS --bundle DIR --output-trace-request REQUEST.json` evaluates the request
on the **fitted** model: the fitted estimates, and this fit's own conditional modes as the
`conditional_modes` context (so `conditional_nll`, `population_objective` and the like read the fit's
evaluation, which is the evaluation the trace stamps against). The request is read before the fit
starts, so a malformed one fails at once. The bundle gains two hash-verified artifacts,
`output-trace-request.json` and `output-traces.json`; the report echoes the request hash and records
the **fitted** package's model hash, which is what the estimates were produced from. Without
`--bundle` the flag is rejected. Library: `mantra_fit::fitted_output_trace`. The flag is repeatable
(issue #327): the n-th request and report are `output-trace-request-n.json` and `output-traces-n.json`,
so one fit carries an individual (`conditional_modes`) and a typical (`typical_for_subject`) trace.

`mantra outputs MODEL EVENTS REQUEST --fit FIT` (issue #327) evaluates a request at a finished
single-level fit (a fit result or its verified bundle, fitted from MODEL; another package is refused by
name) through the same `fitted_output_trace`, with that fit's held set and its modes as the
`conditional_modes` context: nothing is refitted. The report names the fit in `provenance.fit` (the
estimates' digest, the bundle id and the objective); `--evaluation` and `--held-request` are refused
beside it. `mantra plot observations --curve-source trace` draws these reports
(`docs/plotting.md`, "Observation–prediction profiles").

## Subject and run quantities

`conditional_nll`, `laplace_nll`, `hessian_log_determinant`, `convergence_status` and
`iteration_count` (subject), and `population_objective`, `population_status` and
`failed_subject_count` (run) are **copied** from a supplied evaluation, never recomputed. They need
the `conditional_modes` context and `--evaluation`; without one the request is an error. The
evaluation JSON written by `evaluate-population` (and `mantra_evaluate_population()` in R) carries
a `source` block with the model hash and event fingerprint; `mantra outputs` refuses an evaluation
whose stamp disagrees. An evaluation without a stamp (older JSON) is accepted unchecked.

## Contexts

- `typical_for_subject`: every random effect, at every level, is exactly zero; the subject's own
  covariates and series still apply. "Without covariates" is not a context: supply a separate
  reference scenario.
- `explicit_latents`: typed values per subject, each with its level and semantic id. An `occasion`
  value carries the subject's occasion group in `index` (the pooled draw, numbered as the subject's
  occasion schedule numbers its groups), a `period` value the subject-global period group, and a
  `group` value the group effect of the subject's own group (group-only models, and group with an
  occasion block, are both executable). A value the model reads that the
  context does not supply is an error, never a silent zero. For an `iov_lumped` model the lumped
  etas are ordinary subject-level values.
- `conditional_modes`: the conditional modes of the supplied evaluation. A plain model takes the
  `evaluate-population` JSON; an occasion-level model takes the occasion-aware evaluation that
  `evaluate-population` writes for it (`[eta; kappa per occasion group; period kappa per period
  group]`; its `hessian_log_determinant` is the log-determinant inside that evaluation's own
  `laplace_nll` — the carrier's, so the arrow form of the truncated Hessian under block elimination — and
  reads as `unavailable` only for a group evaluation or a file written before it was reported).
  A model with nested group tiers takes the evaluation with each outermost group's modes: `group`
  holds its own effects, `nested_groups` those of every group inside it, once each, named by the
  tier's covariate and the label, and each member lists the groups it belongs to (issue #512). A
  subject reads its own group at every tier.

Residual noise is out of scope: an endpoint prediction is the residual-free value.

## Occasion, period, group and lumped draws

A row is read under the draw in force at its own position in the total event order, so a
`before` read at a boundary that opens an occasion sees the outgoing draw and an `after` read the
incoming one. Each row reports `occasion_group`, `occasion` (the chronological instance) and
`period_group` where they exist. Occasion-aware execution already assigns records that precede the
first boundary to their own occasion under `before_first_boundary: own_occasion`; a trace builds
the schedule from the same records and so numbers groups identically. `iov_lumped` etas act only in
their own group: a row in group `g` reads every other group's eta as zero, and the individual
parameter is evaluated with the same masking as execution.

## Explicit rejections

Occasion-level effects on `transit_absorption_linear` with a fitted continuous shape or more than 16
stages (no finite absorption state to carry across a boundary), and `iov_lumped` on `generic_ode`.
Occasion-aware execution otherwise covers the
one-compartment analytical, Michaelis-Menten, zero-order, `mammillary_linear` (direct and depot
dosing and absorption models, whose doses keep their own kinetics across a boundary), `matrix_exponential`,
`generic_ode` and integer-stage `transit_absorption_linear` kernels
(`iov_lumped` all but `generic_ode`; a transit carries its in-flight dose as explicit stage amounts,
which `state` reads as `transit_1..N`), for values and for the full-scope
second-order pass (so Laplace, information, fit and fitted `conditional_modes` from a
likelihood-based evaluation work on all of them); the truncated derivative scopes remain limited to
the one-compartment analytical and `generic_ode` kernels. Series-backed (time-varying) covariates
are executed under occasion draws on the kernels that read a series at all (one-compartment,
`mammillary_linear` and `generic_ode`, `iov_lumped` included; issue #245): a covariate breakpoint is
a second kind of boundary that reseeds the (occasion, period) pair in force under the new value,
with state and its derivatives continuous across it. Step, backward-step and categorical covariates
reseed at their breakpoints; a smooth covariate is resampled at each record by the closed-form
kernels (as it is without occasions) and read continuously by `generic_ode`. The other kernels
still reject a series-backed covariate at binding time (`series_scoped_parameters_for`).

Smooth-imputed covariates are supported: an `individual_parameter` row reads the interpolator at
the row time. A closed-form kernel has no continuously-varying-coefficient solution, so its state
and prediction reads resample the covariate at the event times of the stream actually executed
(ordinary execution: the subject's own events; a trace: those plus every requested probe), which
converges to the exact value as probes are added. The report names this in
`provenance.approximations` (`smooth_covariate_resampled_at_executed_event_times`); `generic_ode`
evaluates the covariate continuously and reports none.

## Sensitivities of endpoint predictions

`compute_output_trace_sensitivities` (used by `mantra explore-sensitivity`, issue #65) takes the same context and schedule
and returns, per (row, endpoint), the residual-free prediction with its exact first-order derivative with respect to each
declared population parameter's chart coordinate and each subject-level random effect
(`mantra.output-trace-sensitivity-report/v1alpha1`). The probe is answered by the kernel's own first-order
sensitivity pass, so a `times` row that is not an event reads exactly what an observation there would. It differentiates
nothing but the prediction (quantities in the request are an error).

Occasion, period, group and `iov_lumped` models are differentiated too, through the pass that already produces their
likelihood derivatives (the occasion-aware global-width pass, the group-aware joint pass, the masked-eta lumped pass),
never a second implementation. The derivative is taken **at the context's own latent values** (the typical zeros, the
caller's `explicit_latents`, or the supplied conditional modes), which an occasion model needs because a kappa belongs to
an occasion: each row reports the `occasion_group`, `occasion` and `period_group` in force, and
`latent_derivatives` lists one self-describing entry per occasion / period / group effect of the subject
(`level`, `effect`, `index`; a group-level effect has no `index`, being one value per subject). Coordinates follow the
declared order, occasion groups first, then period groups, then group effects. A kappa of an earlier occasion keeps its
effect on a later read through the state carried across the occasion switch; a later occasion's kappa is exactly 0 on an
earlier read. For `iov_lumped` the derivatives are the subject's own (masked) etas, listed in `eta_derivatives`: group
`g`'s eta acts only in its own occasion group and reaches later groups through carried state. A subject whose latent
values the context does not supply is a typed failed subject, never a read at zero.

## Determinism

Subjects run on `--threads` worker threads; rows, failures and counts are collected in population
order, so a report is byte-identical for every thread count. Failed subjects and failed rows stay in
the report counts and keep typed reasons.

Evidence: [`validation/output_traces/`](../validation/output_traces/README.md).

## Generated events (issue #194)

The events a model's rules generate are traced by `mantra model-events`, not by an output-trace
request: `mantra.model-event-trace/v1alpha1` lists, per subject, each generated event in the total
order with its time, its first derivative with respect to every coordinate, the kind and payload, the
rule and ordinal, the trigger's identity, its rank and status (`applied` or `beyond_horizon`), with
per-subject and population counts in which a refused subject stays (`docs/model-events.md`). An
output trace reads the trajectory those events made (issue #512), `before` or `after` one at a row on
it, and does not list them. A rate at such a row reads the clocks in force on the row's side, so a rate
`before` an event that switches the dynamics is the rate before it.
