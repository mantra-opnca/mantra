# `mantra benchmark-fit`: a short strong-scaling probe of a declared fit (issue #86)

```sh
mantra benchmark-fit MODEL EVENTS REQUEST --output REPORT
```

On this machine, for this model, these data and this fit configuration, how long did each of the
first few **attempted outer optimizer iterations** take at each requested thread count? The numbers
are a *first-iteration planning estimate*. They do not predict convergence or total fit time, and a
later iteration may cost more or less than an early one. Nothing here extrapolates a total.

This is a user tool. It is distinct from the on-demand regression evidence in
[`validation/parallel/`](../validation/parallel/), [`validation/optimizer_scaling/`](../validation/optimizer_scaling/)
and [`validation/large_scale/`](../validation/large_scale/), which time fixed fixtures to track the
engine itself. Those studies are untouched by this command.

## What is separate

| Artifact | Carries |
|---|---|
| `MODEL` | the model package |
| `EVENTS` | the bound events; for a synthetic request, a design template |
| `REQUEST` | `mantra.fit-benchmark-request/v1alpha1`: the declared fit, budget, data source, thread counts, repeats, seed |
| runtime flags | `--lanes`, `--numerical-mode`, `--eta-optimizer`, ... as for `mantra fit` |

The benchmark changes **only `RuntimePolicy.num_threads`** between arms. Lanes, numerical mode and
every other setting are held fixed and recorded in the report. `--threads` is refused: the thread
counts are the request's `threads`.

## The request

```json
{
  "schema_version": "mantra.fit-benchmark-request/v1alpha1",
  "fit": {"schema_version": "mantra.fit-stage-request/v1alpha1", "stage_id": "benchmark", "optimizer": "rtr"},
  "budget": {"attempted_iterations": 3},
  "threads": [1, 2, 4],
  "repeats": 1,
  "arm_order": "as_listed",
  "warmup": "prewarm_pool",
  "seed": 20261105,
  "data": {"mode": "actual"}
}
```

* `fit` is an existing fit-stage request (optimizer and `FitConfig`, and a structured fitter's
  `latent_structure` settings). Its `max_iterations` is **replaced** by the budget, and both are
  recorded (`configured_max_iterations`, `attempted_iteration_budget`).
* `budget.attempted_iterations` defaults to **3**; two is the short preset.
* `threads` is an explicit ordered list of distinct positive counts. Absent, every integer from 1
  through the logical parallelism available to this process. A count above that availability is
  not run: its slot stays in the report as `refused`, with the detected limit.
* `repeats` defaults to 1. `arm_order` is `as_listed` or `rotated_by_repeat`, and `warmup` is
  `none`, `prewarm_pool` (the default: build the arm's worker pool before the fit starts, no fit
  work) or `discard_first_attempt` (the attempt is kept in the report, marked
  `excluded_from_summary`). Both are written to the report.
* Every arm and repeat starts afresh from the same declared initial model and the same bound
  population, with its own fit run context. No conditional-mode cache, optimizer state or warm
  start is carried across arms or repeats, and a `latent_start` is refused.

## The timing boundary

An *attempted outer iteration* is timed from the start of the production fit driver's loop body to
the point it finalizes its trace entry. It therefore includes the conditional-mode searches,
derivatives, metric assembly, trial evaluations, rejected trials and the step decision. The driver
reports both ends (`mantra_exec::progress::attempt_started` and the existing finalized-iteration
report), so no per-iteration time is inferred by dividing a whole-process time by `max_iterations`.

Timed **apart** from the attempts, and reported apart:

* the preparation before the first arm (compilation, synthetic generation, the identifiability
  check): `preparation_seconds`;
* each arm's own preparation (policy, resolution, pool warm-up): `preparation_seconds` of the arm;
* the fit's setup before its first attempt (binding, the initial evaluation and derivatives):
  `setup_seconds`;
* the finish after its last attempt: `finish_seconds`;
* writing the report.

The loop's own zero-work entry that says the fit was *already converged* is not an attempt. An arm
that stops early reports the attempts it made and its `stop_reason` (`converged`, `noise_floor`,
`budget`, or the last attempt's outcome); missing iterations are never invented. A fit that starts
converged reports zero attempts and gives no comparison.

Each attempt's `status` is `accepted` or the trace's own name for why no step was accepted
(`poor-model-agreement`, `trust-region-collapsed`, ...). A rejected attempt is a row with its own
time.

## Supported fits, and what is refused before timing

Single-level, occasion-level, group-level, group-chain and group+occasion plans are timed through
the same fit driver `mantra fit` uses (`AnyFitConfig::resolve` and `fit_resolved`), by any optimizer
the plan's structure lists. Refusals are by name, before anything is timed, and the report
(`status: refused`) keeps them with a stable `code`:

| code | what is refused |
|---|---|
| `unsupported_population_search` | `gage`, `cma-es`, `multistart`, a search request: their iteration is a generation or a start |
| `unsupported_recovery_stage` | `iterative-two-stage`, `full-fisher-rao-trust-region`: an EM cycle or a first-order step |
| `unsupported_population_objective` | a non-default `population_objective` (first-order, prior-moment) |
| `unsupported_saddle_audit` | `saddle_audit` other than `off`: audit work between attempts belongs to no attempt |
| `unsupported_latent_start` | a latent seed carried into the fit |
| `unsupported_for_structure` | an optimizer the plan's latent structure does not list, with `mantra fit`'s own reason |
| `thread_count_exceeds_available_parallelism` | (a slot, not a refusal of the request) a count above the detected logical parallelism |

The objective is always printed by its own name: `LaplaceContinuous`, an
`AdaptiveGaussHermiteContinuous` objective with its `marginal_approximation` declaration, or
`map(<objective>)` under a population prior.

## Data modes

### Actual

The supplied `MODEL` and `EVENTS` go through the normal compilation, unit and binding checks. Every
subject and every record state (observed, censored, missing, excluded, dose) is kept, and the event
fingerprint is recorded. This mode makes no identifiability claim.

```sh
mantra benchmark-fit validation/basic/fixtures/simple_initial.model.json \
  validation/basic/fixtures/simple_population.events.json \
  validation/benchmark_fit/fixtures/actual.request.json --output report.json
```

### Synthetic

`EVENTS` is an explicit **design template** (doses, sampling times, subject covariates and the other
typed declarations), never a source of observations. The request declares the subject count, a seed,
whether random effects are drawn and whether residual noise is added.

```json
"data": {
  "mode": "synthetic", "subjects": 200, "random_effects": true, "residual_noise": true,
  "residual_noise_multiplier": 1.5,
  "start": {"source": "perturbation", "seed": 3,
            "magnitudes": {"fixed": 0.2, "residual": 0.1, "omega": 0.05}}
}
```

```sh
mantra benchmark-fit validation/basic/fixtures/simple_initial.model.json \
  validation/basic/fixtures/simple_population.events.json \
  validation/benchmark_fit/fixtures/synthetic.request.json --output report.json
```

* The template's subjects are replicated round-robin, in canonical subject order, under new unique
  ids (`<id>#<pass>`), keeping each scenario's event ordering and typed values
  (`mantra_data::replication`). The replication lineage is in the report.
* Observed values are generated once by MANTRA's production stochastic simulator under a recorded
  *generating* copy of the model. The cohort is frozen for the whole sweep and does not depend on
  the thread count or the arm order. The same seed gives the same cohort (its fingerprint is in
  the report).
* `residual_noise_multiplier` scales the **generating copy's** residual parameters and nothing
  else. The fitted model and its starting estimates are never changed by it, and both sets of
  residual parameters are recorded.
* A simulation task that fails is kept in the report (`simulation.failures`), makes every arm of
  the benchmark unusable and is never dropped from the cohort. No fit runs.
* Group-level plans are refused for synthetic data by name (`synthetic_group_level_not_supported`):
  their subjects belong to groups replication cannot extend without changing what they mean, and
  no production stochastic simulator generates one. Actual-data mode times them.

**Starting estimates** are a separate choice: `model` (the supplied model's values, also the
truth), `package` (a start package given as `--start-package`), or a seeded `perturbation` declared
in the fitted chart (a log coordinate for a positive parameter, a log-Cholesky coordinate for
Omega) with one magnitude per coordinate label or per class (`fixed`, `residual`, `omega`). A
coordinate with no declared scale, an unknown key, or a plan with coordinates outside those classes
is refused by name; nothing is perturbed silently. The report records truth, start, seed and every
coordinate's displacement, which is never confused with observation noise.

### The identifiability check

Before any timing, a synthetic cohort is checked for **local numerical estimability of every free
fitted coordinate at the generating truth, in its declared chart**, by an explicitly named
**unridged** information operator: the Laplace expected score information
(`laplace_expected_score_information`, scaled to unit diagonal, Monte Carlo over `virtual_subjects`
virtual subjects with a declared seed), at the null cutoff `1e-10` of the largest eigenvalue. The
record carries the operator's declaration (expectation, random-effect treatment, chart, censoring
and missing treatment, regularization 0, draws and seed), the spectrum, every free coordinate, the
held-parameter request (listed, excluded from the rank test), failed draws and the verdict.

| verdict | effect |
|---|---|
| `locally_full_rank`, `locally_full_rank_with_weak_directions` | timed, labelled locally full rank |
| `rank_deficient` | **refused before timing**, `synthetic_design_rank_deficient`, the check attached |
| `indeterminate`, `unsupported` (no operator for this objective, a structured plan, a failed check) | refused, `synthetic_identifiability_unverified`, unless `allow_unverified_identifiability` is set; then timed and never labelled identifiable |

This is a local information check at the truth. It is **not** a guarantee of global or practical
identifiability or of successful recovery. A richer design comes from a changed template or a
separately declared sampling-design request; the benchmark never optimizes the design.

## The report

`mantra.fit-benchmark-report/v1alpha1` carries the model, event and request digests; the data mode
and its synthetic details; hardware, OS and the detected logical parallelism; the objective,
optimizer, fit configuration and runtime policy; the schedule; and one record per requested
arm/repeat with preparation, setup and finish durations, **every attempted iteration's raw time and
outcome**, the attempt count, the stop reason, the subject denominator, failed subjects, the
conditional-Hessian audit and the Laplace-block diagnostics.

A failed or refused slot keeps its place with its reason and the time it took, and its per-attempt
measurements are `null`, never zero. A failed subject or simulation task stays in the denominator.

The summary is labelled *first-iteration planning estimate* and gives, per thread count, the median
over repeats of each repeat's median attempt time, the spread across attempts and repeats, the
speedup against the one-thread arm (`t(1) / t(n)`, the one-thread row being exactly 1) and the
parallel efficiency (`speedup / n`). A thread count is `not_comparable`, with the reason, when its
attempts, outcomes or work counts differ from the one-thread arm's, when no usable one-thread arm
exists, or when no repeat was usable. Strict mode promises bitwise agreement across thread counts
and the report records whether it held; a relaxed run is named, with its declared tolerance
(`1e-8` relative on the objective).

The command prints a concise table and exits nonzero, **after writing the report**, when no usable
comparison exists (a refused request, every arm failed, or nothing but a one-thread arm of a sweep).

## Reading it

Use the median per-attempt time to size a run on this machine and to choose a thread count; use the
spread to see whether the machine was quiet. Efficiency under 1 is expected (Amdahl; see
`validation/parallel/`). A thread count above the number of subjects, or of physical cores, will not
help. Ask for more repeats on a noisy machine, and `rotated_by_repeat` to keep one count from always
running first.
