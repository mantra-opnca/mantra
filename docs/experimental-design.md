# Experimental design over observation times (issue #45)

`mantra design-sampling` chooses **when to observe**: `K` movable observation times
`0 < t_1 < … < t_K < T_max` for one group of identical-design subjects under one compiled model,
maximizing the D-criterion `Φ_D = log det G(ξ, Θ)`. It is the narrow first slice of experimental
design; multi-group allocation, robust and Bayesian criteria, clinical windows and the PopED/PFIM
adapters are #49.

It is distinct from a [#66 decision](decision-analysis.md). A decision chooses an intervention
(dose, interval) against exposure targets; a design chooses observation times against an
information criterion. Both are detachable analysis artifacts — the scientific model's hash never
changes — but they have separate request and report contracts:

| artifact | schema |
|---|---|
| request | `mantra.experimental-design-request/v1alpha1` |
| report | `mantra.experimental-design-report/v1alpha1` |

The library entry point is `mantra_design::sampling::run_experimental_design`; the CLI is
`mantra design-sampling MODEL EVENTS REQUEST [--threads N] [--output F] [--bundle DIR]`, whose report is
that function's report, verbatim. `--bundle` writes the request, report and selected event document as a
hash-verified run bundle. In R it is `mantra_design_sampling(model, events, request, bundle =)`, which
runs this command in process and writes the same bundle (issue #43).

## What is optimized

* **The information object is declared, never "the FIM".** Only `individual_expected_fim_at_eta_zero` is
  supported: the expected FIM at `η = 0` over the log fixed effects, summed over subjects. It does
  **not** marginalize random effects, so it is a conditional design approximation; the report states the
  expectation, chart, random-effect, censoring and missing treatment on every information matrix it
  carries. Any other kind is an explicit error.
* **Slots.** The k-th *ordinary* observation of every subject (optionally of one endpoint) moves; each
  subject must have the same `K`, and the request's `baseline` must equal the template's schedule.
  Censored, missing, excluded and aggregate observations are distinct states and are rejected, not moved
  or dropped. A moved time may not coincide with a retained record. Only the selected `time` fields are
  rewritten, and the result goes through `compile_event_document` like any other document.
* **Chart.** Times live on the ordered simplex (`ξ_k = ln(Δ_k/Δ_{K+1})`, `Δ` the increments to `T_max`), so
  strict ordering and the horizon hold by construction. The search is `rtr_core::minimize_on_manifold`
  with an `OrderedSimplex` factor; the core applies the chart's exact Jacobian and exact curvature term.
* **Derivatives.** The criterion's gradient and Hessian model in *time* are central finite differences
  over materialized documents — a named approximation whose step is shrunk near close times and whose
  convergence in the step is reported (`gradient_step_study`) and checked against an independent analytic
  gradient at the non-stationary baseline in the validation evidence.
* **Report traceability.** Every trace row carries the trial schedule it evaluated (`trial_natural`, natural
  time coordinates); the baseline, each start's start/final schedule, the comparator's best and the selected
  schedule carry the fingerprint of the event scenario they materialize into.
* **Singularity.** A schedule whose information is not positive definite, or is numerically rank
  deficient (reciprocal condition below a floor, default 1e-12 — a Cholesky factorization is not a rank
  test: at any pivot threshold near rounding it accepts about one rank-deficient matrix in ten,
  `validation/positive_definiteness/README.md`), is *not evaluable*: counted and reported, never `-inf`. A ridge is an explicit opt-in named
  policy, echoed on every value it touches. If no start is evaluable the run is an error naming why.
* **Evidence of a global optimum** is agreement across starts (the baseline, equal spacing and keyed
  random starts, every one reported with its trace and status), a separate exhaustive grid comparator on
  the same criterion, and an independent reference declared in the request (`analytical`, `poped` or
  `pfim`; exactly one). This is not a proof.
* **Simulation-estimation** (optional in the request) simulates keyed replicates from the model, fits
  each with the default `Rtr` from a displaced start, for the baseline, selected and reference schedules
  on common random numbers. Failed simulations, fit errors and non-converged fits stay in the
  denominators; coverage counts a replicate without a converged estimate as a miss.

## Slot identity and the declared local point

A movable observation is a *slot*: `observation_times.slots` names the `K` slots (default
`slot_1 ... slot_K`), and the report lists each slot with the `(subject, source_row)` template row
it rewrites, so a schedule's `k`-th time is tied to a declared scientific opportunity and its
template lineage rather than to a bare position.

`information.local_point` declares the chart and the ordered coordinates (`label`, `natural_value`)
the criterion is evaluated at. It is checked against the compiled model and the information
object's own chart before anything is evaluated; a wrong value, a swapped order or a wrong chart is
an explicit error, never a silent override of either side. The verified point is echoed in the
report's `criterion.local_point`.

## Simulation-estimation metrics

Every replicate stays in its denominator (simulation failure, fit error, not converged). Each
converged fit is also asked for its own covariance (`mantra_fit::uncertainty`, the full observed
Laplace Hessian in the model-declared chart); covariance successes/failures are counted, and the
report gives fit-reported SE, SD/SE, mean interval width, fit-SE coverage over all requested
replicates and conditional on covariance success, mean and median relative bias, fit iterations and
wall time (measured, so excluded from the thread-invariance comparison). The design-predicted SE
ignores IIV; the fit-reported one does not. An independent numpy generator draws replicate
datasets that mantra fits and compares with the mantra-simulated recovery (heavy test).

## Boundary diagnostics, provenance and runtime

`selected.boundary` (and each start's `boundary`) lists the K + 1 chart constraints with their gaps, which are
active (gap below `active_gap_fraction` of `max_time`, recorded in the report), and the criterion's derivative
toward closing each one. An active constraint with a positive closing derivative is *pressing*: the value is a
boundary supremum (as for IV bolus), not a certified interior optimum. `provenance` records engine version, git
commit when the build sets `GIT_HASH`, OS, architecture and rustc; it is independent of the thread count.
`runtime` holds measured stage wall-clock and is the only part of the report allowed to differ between runs.

## Evidence

[`validation/design_sampling/README.md`](../validation/design_sampling/README.md) — regenerate with
`just design-sampling`. Quick tests: `cargo test -p mantra-design --test sampling_design`,
`cargo test -p mantra-cli --test design_sampling_cli`; the 400-replicate recovery test is
`#[ignore]`d and runs under `just check-heavy`.
