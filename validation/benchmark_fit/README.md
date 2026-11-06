# `mantra benchmark-fit` (issue #86)

Evidence for the user-facing strong-scaling probe of a declared population fit. The tool is
documented in [`docs/benchmark-fit.md`](../../docs/benchmark-fit.md). This directory is **not** the
regression evidence for the engine's parallel scaling: that is
[`validation/parallel/`](../parallel/), [`validation/optimizer_scaling/`](../optimizer_scaling/) and
[`validation/large_scale/`](../large_scale/), which time fixed fixtures and are untouched by this
command. Nothing here asserts a speed; a wall-clock number is a property of the machine, so the
checks below assert **structure, counts and agreement** and never a time.

## What each claim of the issue rests on

Every check runs under `cargo test` (so under `just check`), and none depends on timing.

| Acceptance item | Test |
|---|---|
| The timed attempt count equals the production optimizer's attempts, and every single-level optimizer reports the boundary | `mantra-benchmark/tests/actual_data.rs`: `the_timed_attempts_are_the_production_optimizers_attempts`, `every_single_level_optimizer_reports_the_boundary_it_is_timed_at` |
| The occasion, group+occasion fits are timed the same way; an optimizer a structure does not list is refused by name | `tests/structured.rs` |
| An early-converged fit and a rejected step each produce an honest row; a fit that starts converged has no attempt | `actual_data.rs`: `a_fit_that_converges_early_...`, `a_rejected_attempt_is_a_row_...`, `a_fit_that_starts_converged_...` |
| Preparation, setup, the gaps between attempts and output time are not in an attempt's time | `src/timer.rs` unit tests (injected sleeps) |
| Strict arms at one and several threads are bitwise identical; a relaxed run is named with its tolerance | `actual_data.rs`: `strict_arms_...`, `a_relaxed_run_...` |
| Synthetic data and its fingerprint are independent of the thread count and the arm order for a fixed seed | `tests/synthetic.rs`: `the_cohort_is_a_function_of_the_seed_alone`, `the_cohort_does_not_depend_on_threads_or_arm_order` |
| A residual-noise multiplier never mutates the fitted model or its start | `synthetic.rs`: `a_residual_noise_multiplier_changes_the_generating_copy_and_never_the_fitted_model` |
| A deliberately rank-deficient design fails the unridged check by name; a full-rank one reports operator, chart, rank rule and every free coordinate; a held coordinate is listed and excluded | `synthetic.rs`: `a_rank_deficient_design_...`, `a_full_rank_design_...`, `a_held_coordinate_...` (and `mantra-cli/tests/benchmark_fit_cli.rs`) |
| Failed fit, failed simulation task, unsupported objective/optimizer and an out-of-range thread count each stay visible with a stable reason and give no speedup | `structured.rs`, `synthetic.rs`, `actual_data.rs`, `benchmark_fit_cli.rs` |
| The observer hook changes no fit | the arm's objective equals the same fit run unobserved (`actual_data.rs`), and `mantra-exec` `progress` tests |

## Fixtures

[`fixtures/`](fixtures/) holds the two documented request examples and one report the schema check
validates (`just schemas-check`). The report fixture is an example of the *shape*; its times are
whatever machine wrote it.

```sh
mantra benchmark-fit validation/basic/fixtures/simple_initial.model.json \
  validation/basic/fixtures/simple_population.events.json \
  validation/benchmark_fit/fixtures/actual.request.json --output /tmp/actual.report.json

mantra benchmark-fit validation/basic/fixtures/simple_initial.model.json \
  validation/basic/fixtures/simple_population.events.json \
  validation/benchmark_fit/fixtures/synthetic.request.json --output /tmp/synthetic.report.json
```
