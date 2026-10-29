# Occasion-aware `mantra simulate` (issue #184)

Before this round, `mantra simulate` had no IOV support at all: `engine::simulate_subject`,
`engine::simulate_population_stochastic`, and `fit::simulate_population_with_uncertainty_report`
all unconditionally rejected or mishandled a model with an `occasion_block`, even though the
occasion-aware kernels they'd need (`occasion_execution::simulate_subject_occasion_aware`,
`simulate::simulate_subject_occasion_aware_stochastic`, issue #52) already existed and were
exercised only by internal callers (`mantra-information`'s Monte Carlo score information, various
fitting/uncertainty tests) — never from a CLI-facing population simulate entry point. This matters
beyond the standalone-model case: issue #34 (model composition) needs to be able to treat one
component of a composed model as simulation-only, including an IOV component, without forcing the
whole composition through occasion-aware *fitting*; decoupling occasion-aware simulation from
the occasion fitter is a prerequisite for #34 handling that case correctly.

## What this round built

`mantra simulate` now branches on `plan.occasion_block.is_some()` inline (mirroring how
`mantra diagnostics` already detects occasion-block models internally, rather than a new
`simulate-occasion` subcommand — `simulate`'s existing args all apply unchanged to an occasion
block, unlike `fit`/`fit-occasion` at the time, which had different arg surfaces until issue #185
merged them) across all
three of its modes:

- **Deterministic default** (no flags): `engine::occasion_execution::simulate_subject_occasion_aware`
  at a zero `[eta; kappa_group_0; ...; kappa_group_{K-1}]` latent, replacing the eta-only
  `engine::simulate_subject` call that used to reject the model outright.
- **Stochastic** (`--with-variability`/`--seed`/`--replicates`): a new population-level loop,
  `engine::simulate_population_occasion_aware_stochastic[_with_replicate_models]`
  (`crates/mantra-engine/src/simulate.rs`), the occasion-aware sibling of
  `simulate_population_stochastic[_with_replicate_models]` — same Rayon task scheduling,
  `SimulationReport`/`SimulationFailure` shape, and `capture_failures` behavior, but requiring
  (rather than rejecting) an occasion block and drawing each subject's full
  `[eta; kappa...]` latent via `simulate_subject_occasion_aware_stochastic` instead of eta alone.
- **`--parameter-uncertainty-report`**: a new
  `fit::simulate_occasion_population_with_uncertainty_report`
  (`crates/mantra-fit/src/simulate_occasion_uncertainty.rs`), the occasion-aware sibling of
  `simulate_population_with_uncertainty_report`, consuming an `OccasionParameterUncertaintyReport`
  (issue #52 Stage 4's occasion fit output) instead of the eta-only `ParameterUncertaintyReport`.
  The actual gap this closes: the eta-only function's local `apply_uncertainty_coordinates` helper
  only knows the `[fixed; residual; omega]` split and would silently reject (or worse, on a naive
  reimplementation, silently drop) any draw carrying a nonempty `Pi` block. The occasion-aware
  sibling instead reuses `mantra-fit`'s own pi-aware `JointCoordinates`/`read_coordinates`/
  `apply_coordinates` machinery — the same chart `estimate_occasion_parameter_uncertainty` already
  reads draws from — so the `parameter-uncertainty.json` of an occasion-level `mantra fit --bundle` round-trips
  directly into `simulate --parameter-uncertainty-report --bundle <out>` with no reshaping.

This is mostly plumbing: every occasion-aware kernel and every coordinate/chart primitive it wires
together was already built and validated (occasion-aware value/stochastic simulation: issue #52
Stage 2; the pi-aware `JointCoordinates` chart and `estimate_occasion_parameter_uncertainty`:
issue #52 Stage 4, `validation/iov_uncertainty/`). No new *scientific* machinery is introduced, so
there is no new Monte Carlo recovery spike re-deriving statistical properties
`validation/iov_uncertainty/` and issue #52's own validation already cover — but the wiring itself
does carry a real, checkable claim: **simulated IOV from a fit should match the fitted IOV**, not
just "some" IOV. The evidence below targets that directly, alongside the subject/schedule
misalignment and dropped-`Pi` risks the new code introduces.

## Evidence

**`mantra-engine`** (`crates/mantra-engine/src/simulate.rs`, `tests::occasion_aware`):

- `population_records_match_direct_per_subject_calls_and_are_thread_count_invariant` — the new
  population loop's records, run at 1 and 4 threads, are identical to each other and match calling
  `simulate_subject_occasion_aware_stochastic` directly per subject with that subject's own
  schedule. This is what would catch a subject/schedule misalignment bug specific to the new
  population loop (e.g. indexing the pre-built `schedules` vector by task order instead of by
  subject index) that a "doesn't panic" check would miss, mirroring
  `parallel_simulation_is_bitwise_identical_across_thread_counts`'s existing role for the eta-only
  loop.
- `occasion_aware_population_loop_rejects_a_model_without_an_occasion_block` — the mirror image of
  `reject_occasion_level_random_effects`'s eta-only guard: the new loop requires, rather than
  rejects, an occasion block.

**`mantra-fit`** (`crates/mantra-fit/src/simulate_occasion_uncertainty.rs`, `tests`):

- `consumes_one_draw_per_replicate_and_guards_qualification` — adapts
  `simulate_uncertainty.rs::supported_report_consumption_is_one_draw_per_replicate_and_guards_qualification`'s
  shape to a real `OccasionParameterUncertaintyReport` (fit via
  `fit_trust_region_occasion_experimental` + `estimate_occasion_parameter_uncertainty` on the
  shared issue #52 IOV fixture, `crate::occasion_fit::tests::{iov_plan, synthetic_cohort}`): one
  draw consumed per replicate, and the unqualified-report gate (rejected by default, accepted with
  `allow_unqualified_parameter_uncertainty`).
- `draws_with_different_pi_coordinates_produce_materially_different_kappa_driven_predictions` — the
  regression guard for the actual gap this issue is about. A wrong implementation that silently
  drops the `Pi` block (e.g. reusing the eta-only `[fixed; residual; omega]` splitter, or applying
  every replicate's `Pi` from the base model instead of the draw) would still pass the
  qualification/draw-count test above, but would make every replicate's kappa-driven prediction
  variation identical up to the shared eta/residual streams. This test fits with materially
  different Pi draws across replicates and asserts the simulated predictions for one subject are
  *not* identical across replicates.
- `simulated_kappa_variance_recovers_the_fitted_pi` — answers "does the simulated IOV from a fit
  match the fitted IOV?" directly for the plain stochastic path (`mantra simulate
  --with-variability` on a freshly fitted occasion model, no uncertainty report involved). Fits the
  IOV fixture from a starting Pi (`START.3 = 0.01`) deliberately far from the truth (`TRUTH.3 =
  0.04`), asserts the fit actually moved Pi away from `START.3` (so the test can't pass by
  accident against the unfit value), then draws 4000 stochastic kappa samples from the *fitted*
  model and checks their empirical variance matches the fitted Pi to within 12% relative error
  (the same tolerance `latent_draws_match_omega_and_independent_pi_blocks` uses at `n = 4000` for a
  hand-specified Pi). Draws through `simulate_subject_occasion_aware_stochastic` directly rather
  than the population loop only because `SimulationReport` records carry `eta`, not `kappa`
  (mirroring the eta-only report's own convention); `population_records_match_direct_per_subject_
  calls_and_are_thread_count_invariant` above already establishes the population loop is
  bit-for-bit identical to this same per-subject call, so this is transitively evidence about the
  population loop too.
- `applied_replicate_model_pi_matches_the_reported_draws_natural_pi_value` — the same question for
  the `--parameter-uncertainty-report` path: for every draw in a real
  `OccasionParameterUncertaintyReport`, the `ExecutableModelPlan` the coordinate machinery actually
  builds for that replicate carries *exactly* that draw's reported natural Pi value — an exact
  equality check (the transform under test is a pure, deterministic coordinate map, so a
  statistical recovery would be the wrong-strength test here), which would catch e.g. an
  off-by-one applying draw `i`'s coordinates to replicate `i+1`.

Both crates' new tests run under `just check`'s ordinary `cargo test --workspace`, every commit —
no separate `just`-recipe evidence pipeline was added for this round.

## Manual end-to-end check

```sh
cargo run -p mantra-cli -- simulate validation/iov_lumped_eta/fixtures/initial_occasion.model.json validation/iov_lumped_eta/fixtures/population.events.json
cargo run -p mantra-cli -- simulate validation/iov_lumped_eta/fixtures/initial_occasion.model.json validation/iov_lumped_eta/fixtures/population.events.json --with-variability --replicates 3 --seed 1
cargo run -p mantra-cli -- fit validation/iov_lumped_eta/fixtures/initial_occasion.model.json validation/iov_lumped_eta/fixtures/population.events.json --max-iterations 40 --uncertainty-draws 5 --bundle /tmp/fit-occasion-bundle
cargo run -p mantra-cli -- simulate validation/iov_lumped_eta/fixtures/initial_occasion.model.json validation/iov_lumped_eta/fixtures/population.events.json --parameter-uncertainty-report /tmp/fit-occasion-bundle/parameter-uncertainty.json --replicates 5 --bundle /tmp/simulate-occasion-bundle
cargo run -p mantra-cli -- verify-bundle /tmp/simulate-occasion-bundle
```

All four succeed; the last produces artifact kinds `occasion_uncertainty_simulation_configuration`,
`occasion_parameter_uncertainty_report`, and `occasion_parameter_uncertainty_simulation_report`,
and `verify-bundle` confirms every hash. The eta-only fixtures used throughout the rest of the test
suite (e.g. `fixtures/one_compartment_oral.model.json`) are unaffected — the occasion branches are
strictly additive and gated on `plan.occasion_block.is_some()`.
