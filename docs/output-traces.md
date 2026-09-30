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

Occasion-level effects on `transit_absorption_linear` and on `mammillary_linear` with
absorption-model dosing (their state is a dose history evaluated by superposition under one
parameter set, with no carry-over across an occasion's parameter switch), and `iov_lumped` on any
kernel but the one-compartment analytical one. Occasion-aware *value* execution otherwise covers the
one-compartment analytical, Michaelis-Menten, zero-order, `mammillary_linear` (direct and depot
dosing), `matrix_exponential` and `generic_ode` kernels; the derivative orders (and so fitted
`conditional_modes` from a likelihood-based evaluation) remain limited to the one-compartment analytical and `generic_ode` kernels.
Occasion execution on a kernel with series-backed covariates is rejected rather than ignored.

Smooth-imputed covariates are supported: an `individual_parameter` row reads the interpolator at
the row time. A closed-form kernel has no continuously-varying-coefficient solution, so its state
and prediction reads resample the covariate at the event times of the stream actually executed
(ordinary execution: the subject's own events; a trace: those plus every requested probe), which
converges to the exact value as probes are added. The report names this in
`provenance.approximations` (`smooth_covariate_resampled_at_executed_event_times`); `generic_ode`
evaluates the covariate continuously and reports none.

## Determinism

Subjects run on `--threads` worker threads; rows, failures and counts are collected in population
order, so a report is byte-identical for every thread count. Failed subjects and failed rows stay in
the report counts and keep typed reasons.

Evidence: [`validation/output_traces/`](../validation/output_traces/README.md).
