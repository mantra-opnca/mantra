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

- `typical_for_subject`: every random effect is zero; the subject's own covariates and series still
  apply. "Without covariates" is not a context: supply a separate reference scenario.
- `explicit_latents`: typed subject-level values per subject.
- `conditional_modes`: the conditional modes of the supplied evaluation.

Residual noise is out of scope: an endpoint prediction is the residual-free value.

## Explicit rejections

Occasion-, group- and period-level random effects, `iov_lumped` models and smooth-imputed series
covariates are rejected with `Unsupported`, never approximated. The closed-form kernels cannot
follow a smooth covariate between events (ordinary execution resamples it at event times, a named
approximation), so a between-event read would not be the exact value a trace promises.

## Determinism

Subjects run on `--threads` worker threads; rows, failures and counts are collected in population
order, so a report is byte-identical for every thread count. Failed subjects and failed rows stay in
the report counts and keep typed reasons.

Evidence: [`validation/output_traces/`](../validation/output_traces/README.md).
