# Handoff: issue #332, model-triggered events on closed-form kernels (Stream E)

Worktree `/Users/jprybylski/mantra-wt-events`, branch `batch-26-events` (off `main` at `0c42dddb3`).
Work only here, with this worktree's own `target/`. Paused at the owner's request (machine
overloaded): ask before heavy builds, and run one cargo command at a time.

## Done and committed

- `a35d278e4` items 1 and 2: zero-order elimination; mammillary split depots and release windows.
- `629fdd124` item 3: `transit_absorption_linear` with an integer stage count (1..=16) on its stage
  chain. native 15/15, occasion_kernel_derivatives 14, multi_route_transit 8, kernel_program 4,
  model_events_lowered 2, model_events_compile 14; clippy clean on mantra-model + mantra-engine
  (all targets), which also covers a35d278e4.
- Item 4: see "State of item 4" at the end of this file for its commit id or uncommitted state.

## Item 4 (`iov_lumped` with events), what the source does

- `mantra-model/src/model_events.rs`: `iov_lumped` no longer lowers; `compile` refuses it by name
  only on a `GenericOde` kernel (which has no lumped loop).
- `occasions.rs`: `OccasionFeed::for_lumped` + `LumpedContexts` queue the generated events;
  `OccasionFeed::new` keeps its refusal. A generated step has `GENERATED_SOURCE_ROW` and belongs to
  the last popped step's group (`current`).
- `dose_events.rs`: `generated_schedule(model, source, context_at)`, shared by the plain scheduler,
  the lumped feed and the trace; a reset's baseline is that of the group in force.
- `model_events.rs` (engine): `resolve_schedule_by_root` takes a plan per root (transform-masked);
  `trace_population` uses `iov_lumped::generated_schedule`.
- `mantra-fit/.../occasion_replicas.rs`: solver tolerance when either plan is integrated. NEVER
  COMPILED OR TESTED; its test is the draft `item4c.py`.

## A defect found and fixed (older than this stream)

On occasion-level `generic_ode` plans a GENERATED reset returned to the FIRST occasion's baseline
where the baseline reads an occasion effect; a supplied reset uses the occasion in force. Seen as
176.164 against 169.377 nats. Fix in `switch_jumps.rs` (`resets_in_force`, `framed_jump`). Tests:
`a_lumped_plan_scores_as_the_occasion_plan_with_the_same_rules` (value, gradient, Hessian) and the
reset case of `a_truncated_window_carries_a_generated_event_rooted_in_an_earlier_occasion`
(`occasion_execution.rs`, lib test). No issue filed (not allowed); tell the coordinator.

## What remains, in order

1. Owed checks for item 4 and the reset fix: the commands in `target/handoff-drafts/item4.sh`
   (engine lib occasion tests, all model_event/occasion/lumped engine tests, model_events_compile,
   mantra-fit EM/stage tests, clippy on mantra-model, mantra-engine, mantra-fit).
2. Apply `python3 target/handoff-drafts/item4c.py` (a mantra-fit test), run
   `cargo test -p mantra-fit --test occasion_em_stages`, commit it with `occasion_replicas.rs`.
3. Item 5, first part, DRAFTED, NEVER APPLIED OR COMPILED: `item5.py` (source) then `item5t.py`
   (tests, reads `history_tests.rs`), all in `target/handoff-drafts/`. It runs rules natively on
   mammillary absorption submodels and complex administration: a generated dose is a history entry
   whose lag carries the instant (`shift_lags`), a full reset empties the history, a named reset is
   refused at compile, as is a dose slot only a record could fill. Docs to update with it:
   docs/model-events.md, docs/model-ir.md, docs/agent-context/grammar-boundary.md.
4. Item 5, not started: continuous-shape or >16-stage `transit_absorption_linear` and `generic_ode`
   transit dosing with rules; lanes and the other fast paths for plans with rules (all gate on
   `model_events.is_empty()`).
5. Byte identity for plans without rules, NOT DONE for any commit: `cargo build -p mantra-cli`, then
   `evaluate-population` and `simulate` against `target/handoff-drafts/before/` (copied from the
   scratchpad; names zero_order, oral, multi_depot, mamm2, transit = one_compartment_transit_fixed_n +
   transit_multi_dose.events, transit_savic, iov_lumped, complex_iv, late_depot, dual_abs).

Refusals that stay today: "a closed-form absorption submodel has no ODE form here"; "a complex
administration (depots plus a closed-form absorption submodel sharing each dose) has no ODE form
here"; "a transit route's dose values have no generic_ode transit form"; "transit dosing"; "lumped
interoccasion variability (`iov_lumped`)" on a `generic_ode`; a transit rule reset that names
compartments ("cannot be partially reset").

## Decisions

- A chain reads the effects of its root's group; the event acts in the group in force and opens none.
- Partial resets are refused where absorption state is not addressable.
- No registry changes needed (justfile, dag.json, on_demand.json, CLAUDE.md, CLI lib).

## Tests that pass

- `cargo test -p mantra-engine --test model_events_native`: 21/21 (74 s under load) before the reset
  fix; after it only `scores_as` was rerun (passes, with gradient and Hessian). Rerun the whole file.

## Traps

- Read AGENTS.md, scientific-constraints.md, grammar-boundary.md and repo-map.md (docs/agent-context)
  whole with the Read tool before any edit under crates/, again after a compaction. Scripted edits
  bypass the hook: the first agent here did that twice, then read the files and rechecked the edits.
- Transit: a two-point difference at h = 1e-4 is short by 1e-4 at order 2 (truncation, it falls as
  h^2). Use the five-point stencil; it is not a kernel defect.
- Zero-order: an effect that moves only a dose already eliminated has an exact zero derivative.
- Commit trailers: the session's own reminder (Opus 5.6 here, not the Fable line of the old prompt).
- Do not push, file or close issues, or edit the shared registries.

## State of item 4

- `4d9052ccd` the generated-reset fix; `80bf4d000` item 4. Engine lib filter (a_truncated_window, occasion,
  lumped, switch_jumps, model_event): 171/171. The rest of step 1 above is OWED on both commits,
  clippy included.
- Uncommitted: `crates/mantra-fit/src/expectation_maximization/occasion_replicas.rs` alone (never
  compiled; step 2). Without it, an EM stage on an occasion plan of a closed form with rules may be
  refused by the 1e-9 closed-form agreement check.
