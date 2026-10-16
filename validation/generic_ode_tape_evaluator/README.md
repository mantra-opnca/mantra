# `generic_ode` evaluation tape: where a Tier 6 fit spends its time (issues #136, #123)

## Question

Issue #136 proposed compiling `generic_ode` right-hand-side expressions into an indexed,
allocation-free evaluation tape, on the theory that per-call `BTreeMap` rebuilds and tree-walk
expression evaluation are a material fraction of solver cost. Issue #123 is the cautionary
precedent: theta-graded jets (#119) did what they were designed to do, shrinking the augmented ODE
state, and still made Tier 6 slower, because the per-access cost of graded tensor offsets outweighed
the saving; a follow-up lookup-table attempt was far slower still. Both were written before being
profiled. This directory is the profile-first record: where a Tier 6 `generic_ode` fit spends its
time, what each change to the evaluator did to that, and what is left.

## Method

Two on-demand (`just generic-ode-tape-evaluator-profile`) measurements of one fit, the **Tier 6
`tier6_mm_oral_sparse` fixture** (a two-state physical model whose augmented derivative systems are
wide):

1. **`crates/mantra-fit/examples/profile_generic_ode_tape.rs`** — a single-threaded `Rtr` fit (10
   iterations, `cargo run --profile profiling`) wrapped in a `pprof::ProfilerGuard` at 1000 Hz.
   Writes a leaf-frame self-time ranking and the share of samples in frames that are `generic_ode`
   map or tree-walk code (`ode_derivative_forward`, `evaluate_expression_forward`,
   `evaluate_individual_forward`, `BTreeMap`/`BTreeSet` construction and teardown).
2. **`crates/mantra-fit/examples/generic_ode_tape_evaluator_allocations.rs`** — the identical fit
   with a counting `#[global_allocator]` instead of pprof. Allocator instrumentation and sampling
   are never combined in one process (`examples/support/heap.rs`): counting every allocation is
   itself far slower than the thing measured and would skew both.

Both read `mantra_engine::telemetry`'s counters and sum `newton_iterations` (one RHS residual
evaluation each, at least) and `linear_solver_setups` (one Jacobian/LU factorization each) across
derivative orders into a **lower bound** on the number of RHS/Jacobian-shaped calls. Dividing a
time share or an allocation count by that bound gives an **upper bound** on the per-call cost (the
true count is higher: diffsol's divided-difference and sensitivity machinery calls the RHS closure
more often than the bound counts). The allocation count covers every allocation in the fit
(optimizer and population bookkeeping included), not only the map and tree-walk path.

Both fit a *simulated* dataset (`simulate_population_stochastic`, seed `20260910`, the calibration
ladder's convention), not the checked-in `tier6_mm_oral_sparse.events.json`, whose observation values
are simulated-observation placeholders (`DV=0.0`). The fit runs **10 iterations, not to
convergence**: the point is representative call volume across derivative orders, not a converged fit.

## Results

![Profiling chart](assets/generic_ode_tape_evaluator_decision_gate.svg)

The current code (`reports/generic_ode_tape_evaluator_profile.json` and
`reports/generic_ode_tape_evaluator_allocations.json`; flamegraph
`validation/profiling/assets/generic_ode_tape_tier6_fit.svg`):

<!-- run:start -->
| metric | value |
|---|---:|
| fit wall time (pprof run) | 3.99 s |
| pprof samples | 806 |
| map and tree-walk self-time share | 2.0% |
| RHS/Jacobian calls, lower bound (pprof run) | 2,665,586 |
| ns per call attributable to map and tree-walk, upper bound | 29.7 |
| total allocations (allocation-counting run) | 68,591,224 |
| total allocated bytes | 3,039,720,751 |
| RHS/Jacobian calls, lower bound (allocation-counting run) | 1,052,369 |
| allocations per call, upper bound | 65.2 |
| bytes per call, upper bound | 2,888 |
<!-- run:end -->

Per-order solver telemetry of the profile run:

<!-- telemetry:start -->
| order | solves | steps | Newton iterations | LU setups | mean augmented width |
|---|---:|---:|---:|---:|---:|
| value | 4,961 | 1,378,552 | 1,571,171 | 111,288 | 2.0 |
| first | 224 | 78,406 | 514,105 | 5,754 | 12.0 |
| second | 959 | 333,516 | 391,390 | 23,139 | 10.2 |
| higher | 72 | 38,627 | 46,108 | 2,631 | 102.0 |
<!-- telemetry:end -->

The ten leaf frames with the most self-time samples:

<!-- frames:start -->
| leaf frame | samples | share of all samples |
|---|---:|---:|
| `alloc::alloc::alloc` | 131 | 16.3% |
| `alloc::alloc::dealloc_nonnull` | 81 | 10.0% |
| `mantra_model::tensor::multiset_len` | 77 | 9.6% |
| `mantra_model::higher_order_dual::leibniz_sum` | 71 | 8.8% |
| `mantra_model::tensor::colex_rank::{closure#0}` | 47 | 5.8% |
| `<u8 as core::slice::cmp::SliceOrd>::compare` | 38 | 4.7% |
| `__pthread_atfork_parent_handlers` | 29 | 3.6% |
| `<mantra_model::ExecutableModelPlan>::ode_tape_forward::<mantra_model::ForwardValue>` | 28 | 3.5% |
| `mantra_model::tensor::colex_rank_offset::{closure#0}` | 28 | 3.5% |
| `<mantra_model::tensor::Tensor3>::offset` | 25 | 3.1% |
<!-- frames:end -->

The graded-jet offset arithmetic (`multiset_len`, `leibniz_sum`, `colex_rank*`,
`Tensor3`/`Tensor4::offset`) and the global allocator (`alloc`, `dealloc_nonnull`) are the named
costs; the map and tree-walk share is the smaller figure in the table above.

## The evaluator changes, and their effect

Three revisions of the reports are kept, because the page's claim is the comparison between them.
`reports/*_d69d9be6.json` is the state after increments 1-3, `reports/*_a9e0ca24.json` after
increments 4/5 and the unsuffixed reports after increments 6/7:

<!-- revisions:start -->
| revision | state | fit wall time | pprof samples | map and tree-walk share | ns per call (upper bound) | allocations | allocated bytes | allocations per call | bytes per call |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `d69d9be6` | after increments 1-3 | 6.84 s | 1,387 | 23.8% | 610 | 111,153,546 | 7,195,317,057 | 105.6 | 6,837 |
| `a9e0ca24` | after increments 4/5 (the tape) | 5.12 s | 1,217 | 1.9% | 36 | 78,345,062 | 3,392,842,303 | 74.4 | 3,224 |
| `e45ab35d` (current) | after increments 6/7 | 3.99 s | 806 | 2.0% | 30 | 68,591,224 | 3,039,720,751 | 65.2 | 2,888 |

From `d69d9be6` to the current code the fit wall time falls 42%, the allocation count 38% and the allocated bytes 58%.
<!-- revisions:end -->

<!-- identical:start -->
All three revisions return the same fit. The profile run's final objective is `32.460690146012666` and its total Newton iterations 2,522,774; the allocation-counting run's final objective is `32.539208392794364` and its total Newton iterations 1,012,476. Every per-order solve, step, error-test, Newton-iteration and LU-setup count in the telemetry table is also the same in all three, so the changes are pure performance changes.
<!-- identical:end -->

What each increment did:

- **Increment 1** (`ExecutableModelPlan::compile()`): the individual-parameter `definitions` map is
  built once, and the nine evaluation entry points that rebuilt an equivalent
  `BTreeMap<SemanticId, &Expression>` on every call borrow it instead.
- **Increment 2** (`crates/mantra-engine/src/ode.rs`): the call-invariant `fixed_map`/`random_map`
  construction is hoisted out of the 16 `rhs`/`jac` closures that rebuilt them per call, so it is built once per
  segment-solve setup. `state_map`, which changes every call, is still built per call.
- **Increment 3**: the two maps of `rhs_adjoint`/`rhs_sens_adjoint` that never depended on `x`/`v` are hoisted
  the same way; the four maps with a fixed key set but one varying field (the `sens` closures' tangent scalar
  seeded from `v[idx]`, the adjoint closures' `state_map` value) are `RefCell`-held templates mutated in
  place. `RefCell` is required because diffsol's adjoint/sensitivity builders take `Fn`, not `FnMut`; each
  subject solve builds its own, so nothing is shared across threads.
- **Increments 4/5**: every `generic_ode` derivative expression is lowered at compile time
  (`ScientificModel::compile()`, after `validate_ode_component_references` has proven every reference
  resolves and every individual-parameter definition is acyclic) into one shared, dependency-first
  `Vec<TapeOp>` (`mantra-model::{TapeOp, GenericOdeTape, build_generic_ode_tape, execute_tape_op}`,
  `ExecutableModelPlan::{ode_tape_forward, ode_tape_compartment}`). Operands are integer slot indices;
  `Individual`/`Fixed`/`RandomEffect`/`State` leaves are deduplicated by slot across the *whole*
  component, which gives cross-compartment common-subexpression sharing (Tier 6's `Ka_i`, read by both
  `Depot` and `Central`, is evaluated once). One implementation, generic over `T: DualNumber`, serves
  all four derivative orders. Each composed-operator arm is a verbatim port of
  `evaluate_expression_forward`'s, so nonsmooth conventions and domain errors carry over by
  construction. The tape attaches only to `CompiledOdeComponent`: the analytical kernels and
  likelihood evaluation keep the tree-walk evaluator. Every `ode.rs` solver closure calls
  `ode_tape_forward` once per evaluation instead of looping `ode_derivative_forward` per compartment;
  on a domain violation every compartment is set to NaN together (a superset of the old per-compartment
  NaN set, never a subset), which cannot make diffsol accept a step it rejected before.
- **Increment 6** (issue #123, `crates/mantra-model/src/lib.rs` and `higher_order_dual.rs`): every
  `TapeOp::Add`/`TapeOp::Multiply` fold seeded itself with a manufactured `T::constant(0.0/1.0, dimension)`
  (and `Acos`/`Asinh`/`Acosh`/`Atanh`/`Logit`/`Expit`/`Softplus` and the shared `negate` did the same to
  combine a scalar literal with a graded operand); for `HigherOrderDual` that always builds full
  dense-width `Tensor3`/`Tensor4` buffers, nearly all discarded by the next arithmetic call. `negate` is now
  `x.clone().scale_owned(-1.0)`; `Add`/`Multiply` fold from the first real operand (`0.0 + a == a` and
  `1.0 * a == a` exactly under IEEE-754); a new `DualNumber::add_scalar_owned` replaces the
  `T::constant(c, dim).add_owned/subtract_owned(&x)` patterns, and `HigherOrderDual`'s override touches only
  `self.value`. `Expit`'s reciprocal division and `Relu`'s `max` against a literal 0 are untouched (a
  reciprocal of a graded quantity has real derivatives at every order). The same changes are mirrored in
  `evaluate_expression_forward`, keeping the two evaluators aligned as the compile-time cross-check requires.
- **Increment 7** (issue #123): `Grading::is_dense()` short-circuits `offset()` and `packed_len()` for a
  dense grading (`theta_count == 0`), where the theta-degree is always 0 and the general two-part rank
  degenerates exactly to the plain colexicographic rank (`offset` returns `colex_rank(sorted_idx)` and
  `packed_len` returns `multiset_len(dim, order)`; the module doc already asserts the equivalence). It
  changes which code computes a number, never the number.

**Correctness gates.** A compile-time cross-check (`ScientificModel::compile()`) evaluates every
`generic_ode` component through both `ode_derivative_forward` (tree-walk) and `ode_tape_forward` (tape) at a
zero state/eta point and errors if they disagree, so every `generic_ode` fixture and every CLI model load
is a permanent regression gate for the tape (`cargo test --workspace`, `just check`). The independent
closed-form oracles (matrix-exponential for linear `generic_ode`, Lambert-W for Michaelis-Menten) are
compared in [`validation/ode/README.md`](../ode/README.md) and
[`validation/michaelis_menten/README.md`](../michaelis_menten/README.md).

**Not attempted: hoisting state-independent subgraphs.** Every `Individual`-rooted subgraph is provably
state-independent (`Expression::State` cannot appear inside an `individual_parameters` definition), so
evaluating those ops once per segment-solve instead of once per RHS call is structurally available. It is
only safe in closures whose `fixed`/`random` are segment-invariant (`rhs`/`jac`/`rhs_adjoint`/
`rhs_sens_adjoint`), not in `sens`, whose maps carry a per-call tangent direction, and the tape does not
distinguish a node's value from its derivative when deciding what to cache. With the map and tree-walk
share as small as the table shows, the added correctness surface is not worth it.

## What is left

Issue #123's remaining cost is `Grading::offset`'s per-element arithmetic on *genuine* graded reads
(real `Fixed`/`RandomEffect`/`State` operands, which are not dense after increment 7), inherent to the
theta-graded jet design (#119) and not removable by a mechanical rewrite. Its remaining deferred
candidates (a small multi-slot cache for `retained_indices_order3`/`_order4`; threading a per-solve
layout plan through `execute_tape_op` instead of `T::constant`/`T::add_owned`'s generic dispatch)
are unimplemented, and worth revisiting only against a fresh flamegraph.

The end-to-end Tier 6 timing, which the issue named as its criterion, is the calibration ladder's:
see [`validation/calibration_ladder/README.md`](../calibration_ladder/README.md).

## Reproducing

```sh
just generic-ode-tape-evaluator-profile
```

Runs both examples and regenerates the chart. Individually:

```sh
cargo run -q --profile profiling -p mantra-fit --example profile_generic_ode_tape
cargo run -q --release -p mantra-fit --example generic_ode_tape_evaluator_allocations
python3 validation/scripts/plot_generic_ode_tape_evaluator.py .
python3 validation/scripts/render_generic_ode_tape_evaluator.py .
```

The `_d69d9be6` and `_a9e0ca24` reports are earlier revisions kept for the comparison above; the recipe
does not rewrite them.

## History

- 2026-09-13 (`d69d9be6`, #136 round 1): the decision-gate profile and increments 1-3. The original
  baseline (before increment 1) had `generic_ode` map and tree-walk code at about a quarter of leaf
  self-time, the graded-jet offset arithmetic and the global allocator each at about a quarter,
  and diffsol's own stepping and linear algebra at about 2%; the recommendation was to implement #136
  incrementally, re-measuring after each step. No report holds the baseline run (only the `d69d9be6`
  state after it); superseded by the increments above; see git history at `d69d9be6`.
- 2026-09-14 (`a9e0ca24`, #136 round 2): increments 4/5, the tape; the kept `_a9e0ca24` reports.
- 2026-09-14 (`e45ab35d`, #123): increments 6 and 7; the current reports. The calibration ladder's Tier 6
  mean ms/iteration was compared before and after increment 6 with `just calibration-ladder-smoke`
  (same seed, same session) and the full ladder was rerun; those timings are the ladder's, in its
  README, and the smoke before/after run is not kept.
