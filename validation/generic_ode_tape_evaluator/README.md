# Issue #136 decision-gate profiling: does a `generic_ode` tape evaluator still have benefit?

## Context

Issue #136 proposes compiling `generic_ode` RHS expressions into an indexed, allocation-free
evaluation tape, on the theory that per-call `BTreeMap` rebuilds and tree-walk expression
evaluation are a material fraction of solver cost. Issues #126 ("batch value-only observation-run
solves") and #135 ("fuse value/derivative passes and reuse same-coordinate subject evaluations")
have since landed, both operating one layer up (eliminating redundant *whole solves*), neither
touching `ExecutableModelPlan::ode_derivative_forward`'s per-call `definitions`/`cache`/`visiting`
construction or `crates/mantra-engine/src/ode.rs`'s per-closure `state_map`/`fixed_map`/
`random_map` rebuilds. Reading the current code confirms #136's motivating pattern is still
exactly as described: every RHS/Jacobian/JVP closure diffsol calls rebuilds three fresh
`BTreeMap`s from scratch, then `ode_derivative_forward` rebuilds a `definitions` map plus a fresh
memoization cache and cycle-detection set *per compartment* (so a shared subexpression like Tier
6's `Ka_i`, referenced by both `Depot` and `Central` derivatives, is recomputed independently
every time).

That does not automatically mean implementing #136 is worthwhile. This repository has a directly
relevant cautionary precedent: **issue #123** found that theta-graded jets (#119) — a similarly
paper-plausible reduction of per-access overhead — measured **1.24x slower** at Tier 6 despite
doing exactly what it was designed to do (shrinking the augmented ODE state width), and a
follow-up lookup-table attempt was **>15x slower** (catastrophic cache-thrashing), specifically
because neither attempt was profiled before being written. #136's own "Decision gate" section
already demands measured end-to-end improvement before landing, for exactly this reason.

This directory is that profiling step, done *before* any tape-compiler code is written, per the
user's explicit direction to profile first and pause for review rather than auto-implementing.

## Method

Two on-demand (`just generic-ode-tape-evaluator-profile`), non-production-code-touching spikes,
against the **Tier 6 `tier6_mm_oral_sparse` fixture** — the exact fixture #136's own motivation
section names ("It can therefore matter substantially on Tier 6 despite its two-state physical
model"):

1. **`crates/mantra-fit/examples/profile_generic_ode_tape.rs`** — a single-threaded `Rtr` fit (10
   iterations, `cargo run --profile profiling`, matching `profile_large_scale.rs`'s existing
   pattern) wrapped in a `pprof::ProfilerGuard` at 1000 Hz. Produces a checked-in flamegraph
   (`validation/profiling/assets/generic_ode_tape_tier6_fit.svg`) and a top-40 leaf-frame
   self-time ranking. Leaf frames are bucketed by substring match against the function name into:
   `generic_ode` map/tree-walk (`ode_derivative_forward`, `evaluate_expression_forward`,
   `evaluate_individual_forward`, `BTreeMap`/`BTreeSet` construction and teardown — #136's exact
   target), graded-jet tensor offset arithmetic (`Grading::offset`, `leibniz_sum`, `Tensor3`/
   `Tensor4` — issue #123's separate, still-open cost driver), the generic global allocator
   (`alloc::alloc`/`dealloc`, not attributable to a specific caller from a leaf-only ranking), and
   diffsol's own stepping/linear-algebra frames.
2. **`crates/mantra-fit/examples/generic_ode_tape_evaluator_allocations.rs`** — the identical fit
   call (same fixture, same seed, same config), `cargo run --release`, with a `CountingAllocator`
   `#[global_allocator]` (mirroring `crates/mantra-model/examples/higher_order_dual_scaling.rs`'s
   pattern) instead of pprof. Per `examples/support/heap.rs`'s standing convention, allocator
   instrumentation and wall-clock/pprof sampling are never combined in one process — counting
   every allocation is itself far slower than the thing being measured and would skew both.

Both examples read `mantra_engine::telemetry`'s existing (zero-new-code) counters —
`newton_iterations` (one RHS residual evaluation each, at minimum) and `linear_solver_setups`
(one Jacobian/LU factorization each) — and sum them across derivative orders to get a **lower
bound** on the number of RHS/Jacobian-shaped calls the run made. Dividing the flamegraph's
map/tree-walk self-time share (and the allocation count) by this lower bound gives an **upper
bound** on true ns/call and allocations/call — the true multiplicity is higher, since diffsol's
own divided-difference/sensitivity machinery calls the RHS closure additional times per Jacobian
build that this lower bound does not count.

**Both fixtures fit a *simulated* dataset, not the checked-in `tier6_mm_oral_sparse.events.json`
directly.** That file's own observation values are simulated-observation placeholders (`DV=0.0`),
not real data — confirmed by fitting against it directly, which diverges every subject
immediately. Both examples instead simulate one replicate from the truth model
(`simulate_population_stochastic`, seed `20260910`, matching `calibration_ladder.rs`'s own
convention) and fit the initial model against that, exactly like the real calibration-ladder
harness does.

**No production code was changed to produce this evidence** — no new telemetry counters, no
edits to `ode.rs`/`lib.rs`. Given #123's precedent, and that ~40 near-identical
`BTreeMap`-construction call sites would need touching to add manual per-call timers, sampling
profiling plus the existing telemetry's call counts answers the same question with zero risk to
the numerical hot path.

**10 fit iterations, not to convergence.** The point of this run is representative RHS/Jacobian
call volume across derivative orders (value/first/second/higher), not a converged fit — the run
does not converge in 10 iterations, which is expected and irrelevant to the profiling question.

## Results

**These are the original baseline numbers, before Increment 1 below.** The checked-in chart/JSON
were regenerated after Increment 1 landed (`just generic-ode-tape-evaluator-profile` always
profiles the current code), so their exact figures now read a few points better than this table —
see Increment 1's own before/after table for the precise delta that fix produced. This table is
kept as the original decision-gate evidence.

![Decision-gate profiling chart](assets/generic_ode_tape_evaluator_decision_gate.svg)

Single-threaded `Rtr` fit on `tier6_mm_oral_sparse`, 10 iterations, wall time ~8.15s (pprof run;
sampling profiler numbers vary a few points run-to-run, both runs during this investigation
agreed to within that noise):

| Category | Self-time share (pprof leaf samples) |
|---|---|
| `generic_ode` map/tree-walk (issue #136 target) | **25.6%** |
| Graded-jet tensor offset (issue #123, separate/already tracked) | 24.9% |
| Generic allocator (`alloc::alloc`/`dealloc`, unattributed leaf) | 24.1% |
| Other named frames (incl. `SemanticId::clone`, JSON/optimizer bookkeeping) | 23.3% |
| **diffsol's own stepping/linear algebra** | **2.0%** |

Per-order telemetry (pprof run, 10 non-converged iterations):

| Order | Solves | Steps | Newton iterations | LU setups | Mean augmented width |
|---|---|---|---|---|---|
| value | 4,961 | 1,378,552 | 1,571,171 | 111,288 | 2.0 |
| first | 224 | 78,406 | 514,105 | 5,754 | 12.0 |
| second | 959 | 333,516 | 391,390 | 23,139 | 10.2 |
| higher | 72 | 38,627 | 46,108 | 2,631 | 102.0 |

Derived call-count/cost figures (upper bounds — see Method):

| Metric | Value |
|---|---|
| RHS/Jacobian calls, lower bound (pprof run) | 2,665,586 |
| ns/call attributable to map+tree-walk share, upper bound | **~783 ns** |
| Total allocations (release/allocation-counting run) | 139,498,870 |
| Allocations/call, upper bound | **~133** |
| Bytes/call, upper bound | **~9,486 bytes** |

Full numbers: `reports/generic_ode_tape_evaluator_profile.json`,
`reports/generic_ode_tape_evaluator_allocations.json`. Full flamegraph:
`validation/profiling/assets/generic_ode_tape_tier6_fit.svg`.

## Decision gate

**Recommendation: proceed to a scoped, incremental implementation of #136, re-measuring after
each increment** — but this is a recommendation for a separate go-ahead, not something this
session auto-executed, per #123's precedent of unprofiled hot-path rewrites making things worse.

Why this reads differently from #123's cautionary case, not as a repeat of it:

- **diffsol's own numerical work is a rounding error here (~2% self time).** Almost the entire
  cost of a Tier 6 `generic_ode` fit is paid inside MANTRA's own model-evaluation machinery, not
  inside the ODE solver it is calling. #123's optimization *replaced* one already-necessary cost
  (dense tensor indexing) with another (graded rank arithmetic) and lost; #136 proposes
  *eliminating* a wholly avoidable one (rebuilding the same three maps and re-walking the same
  expression tree, with zero cross-call caching and zero cross-compartment sharing, on every
  single RHS/Jacobian/JVP invocation) — categorically more likely to pay off than a cost-shifting
  trade.
- **~130 allocations and ~9.5 KB per call is large in absolute terms**, not just relative terms —
  at ~2.7 million RHS/Jacobian-shaped calls in a 10-iteration, non-converged run of an 8-subject
  fixture, a real (250-iteration, or population-scale) fit multiplies this by another order of
  magnitude or more.
- **~26% self-time share is a conservative floor, not the ceiling.** It counts only frames whose
  name is directly recognizable as map/tree-walk code; a material fraction of the unattributed
  ~24% generic-allocator leaf time is plausibly also `BTreeMap`-construction-driven (the
  dominant allocation source in this exact code path), meaning the true addressable share is
  likely higher than 26%, not lower.

Caveats that should shape *how* #136 is implemented, not whether:

- **Issue #123 is a live, comparably-sized cost driver (~25%) and remains open and unresolved.**
  A tape rewrite that only removes map/tree-walk cost leaves roughly a quarter of Tier 6's wall
  time untouched; #123's own profiling-before-fixing recommendation still applies to that
  separate issue.
- Per #123's own lesson, **implement incrementally and re-measure after each step** (e.g.: first
  replace the per-call `BTreeMap` construction with slot-indexed slices without touching
  cross-compartment CSE/hoisting; measure; then add cross-compartment sharing; measure again)
  rather than landing the full 8-point architecture from #136's proposal in one commit.
- The ~40 near-identical closure sites in `ode.rs` and the single `ode_derivative_forward` entry
  point in `mantra-model/src/lib.rs` are exactly where a tape would need to attach
  (`CompiledOdeComponent`, already built once at model-compile time) — a natural, low-blast-radius
  attachment point, but the closure sites themselves would all need updating to pass slices
  instead of maps, which is the invasive part of the eventual implementation.

## Increment 1: cache the individual-parameter `definitions` map (implemented)

The first incremental fix, per the decision gate above: `ExecutableModelPlan::compile()` now
builds `individual_parameter_definitions: BTreeMap<SemanticId, Expression>` **once**, and all nine
evaluation entry points that used to rebuild an equivalent `BTreeMap<SemanticId, &Expression>` from
`model.individual_parameters` on every single call (`individual_values` and its five
analytical-kernel siblings, `ode_derivative_forward`, `matrix_exponential_values_forward`, plus
`joint_higher_order_individual_values`'s own copy) now borrow the cached field instead. Compiled
once per model load; every other change is confined to `crates/mantra-model/src/lib.rs` — no
public API outside that file changed shape (`evaluate_likelihood_expression`'s `definitions`
parameter did change type, but its only external caller, `mantra-engine`'s
`custom_likelihood.rs`, always passes an empty, type-inferred `BTreeMap::new()`, so nothing there
needed updating — confirmed by a clean `cargo check --workspace`).

Re-running the identical profiling harness (same fixture, same seed, same 10-iteration config):

| Metric | Before | After | Change |
|---|---|---|---|
| Total allocations (release run) | 139,498,870 | 121,515,200 | **-12.9%** |
| Total allocated bytes | 9,982,611,777 | 8,444,552,241 | **-15.4%** |
| Allocations/call, upper bound | 132.6 | 115.5 | -12.9% |
| Bytes/call, upper bound | 9,486 | 8,024 | -15.4% |
| Fit wall time (pprof run, 10 iterations) | ~8.15s | ~7.45s | -8.6% |

**Correctness verified bit-identical**: both the pprof run's `final_objective`
(`32.460690146012666`) and `total_newton_iterations` (`2,522,774`) match the pre-change run
exactly — confirming this is a pure data-structure change with zero effect on the numerical
trajectory, as expected for a change that only alters *how* an already-existing, already-correct
value is looked up, never *what* value is computed.

This captures a real slice of the map/tree-walk cost but not most of it — the larger remaining
piece is `crates/mantra-engine/src/ode.rs`'s ~40 near-identical closures that still rebuild
`state_map`/`fixed_map`/`random_map` as fresh `BTreeMap`s from diffsol's raw solver vectors on
every RHS/Jacobian/JVP call, which is a substantially larger and riskier change (it touches the
live solver hot path across many call sites, versus this increment's single, easily-audited
compile-time cache). That is Increment 2, below.

## Increment 2: hoist call-invariant `fixed_map`/`random_map` construction out of the closures (implemented)

Reading every `rhs`/`jac` closure `solve_ode_segment`, `solve_ode_run`,
`solve_ode_segment_value_only`, `solve_ode_run_value_only`, `solve_ode_segment_directional`,
`solve_ode_run_directional`, the second-order and higher-order segment solvers, and the adjoint
forward pass build (16 closures total: 5 `rhs` + 11 `jac`, out of 11 `rhs`/11 `jac` closures in the
file — the rest already pass fixed/random straight through without rebuilding, or are the
genuinely call-varying `sens`/`radj`/`rsadj` closures noted below) found that in every one of them,
`fixed_map`/`random_map` depend **only** on the closure's captured fixed/random effect values
(constant for the entire segment solve), never on the closure's own per-call `x`/`v`/`t`
arguments — diffsol invokes the same closure many times per step (Newton residual/Jacobian
evaluations) and many steps per solve, and every one of those calls was rebuilding an identical
`BTreeMap` from scratch. `state_map` (which genuinely changes every call, since `x`/`v` do) still
gets rebuilt per call — untouched.

The fix: move `fixed_map`/`random_map`'s construction from inside each closure body to
immediately before the closure is defined, so it is built once per segment-solve setup instead of
once per RHS/Jacobian/JVP evaluation. `sens`/`radj`/`rsadj` closures (native diffsol sensitivity
and adjoint paths) were deliberately **not** touched in this increment — their fixed/random maps
seed a per-call direction (`v[idx]`-dependent tangents), so they are genuinely call-varying and
not safe to hoist without further work.

Re-running the identical profiling harness again:

| Metric | Baseline | After Increment 1 | After Increment 2 | Cumulative change |
|---|---|---|---|---|
| Total allocations | 139,498,870 | 121,515,200 | 111,153,546 | **-20.3%** |
| Total allocated bytes | 9,982,611,777 | 8,444,552,241 | 7,195,317,057 | **-27.9%** |
| Allocations/call, upper bound | 132.6 | 115.5 | 105.6 | -20.4% |
| Bytes/call, upper bound | 9,486 | 8,024 | 6,837 | -27.9% |
| ns/call attributable to map+tree-walk, upper bound | 783 | 778 | 610 | -22.1% |
| map+tree-walk self-time share (pprof) | 25.6% | 27.8% | 23.8% | — (noisy; net down) |
| Fit wall time (pprof run, 10 iterations) | ~8.15s | ~7.45s | ~6.84s | **-16.1%** |

**Correctness verified bit-identical again**: the pprof run's `final_objective`
(`32.460690146012666`) and `total_newton_iterations` (`2,522,774`) are exactly unchanged from
both the baseline and post-Increment-1 runs.

What's left, in decreasing order of expected size: (1) the `sens`/`radj`/`rsadj` closures' own
per-call fixed/random construction (smaller call volume than value-order's `rhs`/`jac`, per the
telemetry table above, but not zero); (2) `evaluate_expression_forward`'s recursive tree-walk
dispatch itself, which the flamegraph's own top self-time frames show is a materially larger cost
than any single map-construction site (`evaluate_expression_forward::<ForwardValue>` alone was
~14% of total wall time in the original baseline) — eliminating *that* is what actually requires
the tape/SSA compilation #136 originally proposed, since it means replacing recursive
enum-dispatch with a flat, precompiled instruction sequence, not just changing what container
holds the leaf values; (3) cross-compartment common-subexpression sharing (e.g. Tier 6's `Ka_i`,
read by both `Depot` and `Central` derivatives, is still evaluated independently by each).

## Increment 3: hoist the remaining sens/radj/rsadj map construction (implemented)

Round 1 deferred the `sens`/`radj`/`rsadj` closures (diffsol's native forward-sensitivity and
adjoint paths) as "genuinely call-varying," since they seed a per-call direction from `v`. Closer
reading this round found that framing was only half right:

- `rhs_adjoint`'s and `rhs_sens_adjoint`'s `fixed_map`/`random_map` (in
  `simulate_subject_ode_forward_adjoint`) never actually depend on `x`/`v` — they were mis-scoped
  in round 1. These are plain hoists, exactly like increments 1-2.
- `sens`'s `fixed_map`/`random_map` (in `solve_ode_segment`/`solve_ode_run`) do genuinely vary:
  each id's `value` is invariant for the segment, but the single `derivatives[0]` tangent scalar is
  recomputed from `v[idx]` every call. Likewise `rhs_adjoint`'s/`rhs_sens_adjoint`'s `state_map`
  has a fixed derivative structure (a one-hot row / all-zero vector) with only `value = x[i]`
  varying per call.

The fix: hoist the two pure-invariant maps verbatim (same pattern as increments 1-2); for the four
maps that have a fixed key set/structure but one varying field, build a `RefCell`-held template
once per segment-solve and mutate only the varying field in place (`entry.value = x[i]` or
`entry.derivatives[0] = ...`) instead of `.collect()`-ing a fresh `BTreeMap` every call. `RefCell`
is required (not a captured `mut` binding) because diffsol's adjoint/sensitivity builders require
these closures to be `Fn`, not `FnMut`; each subject solve builds its own closures/`RefCell`s and
never shares them across threads, so this is sound under the existing `rayon`-per-subject
parallelization.

Re-running the identical profiling harness:

| Metric | After Increment 2 | After Increment 3 | Increment 3 delta | Cumulative from baseline |
|---|---|---|---|---|
| Total allocations | 111,153,546 | 105,066,169 | -5.5% | **-24.7%** |
| Total allocated bytes | 7,195,317,057 | 6,558,423,271 | -8.8% | **-34.3%** |
| Allocations/call, upper bound | 105.6 | 99.8 | -5.5% | -24.7% |
| Bytes/call, upper bound | 6,837 | 6,232 | -8.8% | -34.3% |
| ns/call attributable to map+tree-walk, upper bound | 610 | 622 | +2.0% (noise) | -20.6% |
| Fit wall time (pprof run, 10 iterations) | ~6.84s | ~6.70s | **-2.1%** | **-17.8%** |

As expected from this increment's own analysis, the win is smaller than increments 1-2: the four
scratch-mutated maps avoid `.collect()`'s tree-node/`Vec` allocations but still do O(entries) work
per call, so the allocation-count reduction is real but not proportional to a pure hoist.

**Correctness verified bit-identical again**: the pprof run's `final_objective`
(`32.460690146012666`) and `total_newton_iterations` (`2,522,774`) are exactly unchanged from the
baseline and every prior increment.

## Increment 4/5: compile derivatives into a shared indexed evaluation tape (implemented)

The remaining two items from the round-1 write-up: (2) replace `evaluate_expression_forward`'s
recursive tree-walk dispatch (the largest single cost site, ~14% of baseline wall time on its own)
with a precompiled instruction sequence, and (3) cross-compartment common-subexpression sharing
(Tier 6's `Ka_i`, read by both `Depot` and `Central`, was recomputed independently by each).

**Scope, deliberately bounded**: `evaluate_expression_forward` is shared by `generic_ode`, all 5
analytical structural kernels, and likelihood evaluation (~80 call sites total). The tape attaches
*only* to `CompiledOdeComponent` — the analytical kernels and likelihood evaluation keep using the
tree-walk evaluator unchanged. This keeps the blast radius to `generic_ode`'s own evaluation path
(the `mantra-model::{TapeOp, GenericOdeTape, build_generic_ode_tape, execute_tape_op}` machinery,
plus `ExecutableModelPlan::{ode_tape_forward, ode_tape_compartment}`) and `ode.rs`'s ~28
`ode_derivative_forward` call sites, exactly the code this issue's motivation section targets.

**Design**: at compile time (`ScientificModel::compile()`, right after
`validate_ode_component_references` has already proven every reference resolves and every
individual-parameter definition is acyclic), `build_generic_ode_tape` lowers *every*
`derivatives[i]` expression into one shared, dependency-first-ordered `Vec<TapeOp>` — one variant
per `Expression` operator, operands as integer slot indices instead of `SemanticId` map lookups.
`Individual`/`Fixed`/`RandomEffect`/`State` leaf references are deduplicated via per-kind slot
maps threaded across the *entire* component (not reset per compartment) — this single choice is
what gives cross-compartment CSE (item 3) for free: a second compartment's reference to an
already-lowered `Individual{id}` hits the existing slot immediately, emitting no new ops.
`ExecutableModelPlan::ode_tape_forward` then executes the whole tape in one linear pass into a
reusable `scratch: Vec<T>` buffer (generic over `T: DualNumber`, so one implementation serves all
four derivative orders — `ForwardValue`, `SecondOrderDual`, `HigherOrderDual`), reading each op's
operands from `scratch[..slot]` (dependency-first order guarantees every operand index is `<
slot`, so a lowering bug would panic on out-of-bounds rather than silently reading a stale value).
Every composed-operator executor arm (`Tan`, `Sinh`/`Cosh`/`Tanh`, `Asinh`/`Acosh`/`Atanh`,
`Logit`/`Expit`/`Softplus`/`Relu`, `Min`/`Max`'s documented tie convention) is a verbatim port of
`evaluate_expression_forward`'s corresponding match arm, so nonsmooth conventions and domain-error
contracts carry over unchanged by construction, not by re-derivation.

Every `ode.rs` solver closure (`rhs`, `jac`, `sens`, `rhs_adjoint`, `rhs_sens_adjoint`, and their
second-order/higher-order/directional-JVP counterparts, 10 functions, ~28 sites) now calls
`ode_tape_forward` once per RHS/Jacobian/JVP evaluation instead of looping
`ode_derivative_forward` once per compartment; `rhs_adjoint`/`rhs_sens_adjoint` specifically
collapse from `n` tape-shaped evaluations per call (one per row) to 1. On a tape evaluation
failure (a domain violation), every compartment is set to NaN together rather than only the one
that actually failed — a superset of the old per-compartment NaN set, never a subset, since a
`scratch` buffer left partially overwritten by an aborted tape pass cannot be trusted for slots the
failure didn't reach. This cannot make diffsol accept a step it previously rejected (any NaN
anywhere in the residual triggers the same rejection/retry either way).

**Correctness gates, in addition to profiling**:
- A new compile-time cross-check (`ScientificModel::compile()`) evaluates every `generic_ode`
  component through *both* `ode_derivative_forward` (tree-walk) and `ode_tape_forward` (tape) at a
  zero state/eta point and errors if they disagree — turning every existing generic_ode fixture and
  every CLI model load into a permanent, automated bit-identical regression gate (`cargo test
  --workspace`/`just check`), not just this profiling harness's manual reruns.
- All 13 existing `generic_ode` tests in `mantra-engine::ode` (bolus/infusion closed-form,
  finite-difference sensitivities, damped-Newton/Fisher-scoring, eta-Hessian, second-/higher-order
  joint duals, and the three run-batching tests) pass unchanged.
- The two independent `mantra-reference` closed-form oracles (matrix-exponential for linear
  `generic_ode`, Lambert-W for Michaelis-Menten) were re-run
  (`ode_independent_oracle_validation` and its second-/higher-order/nonlinear siblings,
  `michaelis_menten_independent_oracle_validation`): every checked-in report JSON under
  `validation/ode/reports/` and `validation/michaelis_menten/reports/` came back **byte-identical**
  to the pre-migration checked-in version (`git status` shows no diff) — not just within tolerance.

Re-running the identical profiling harness:

| Metric | After Increment 3 | After Increment 4/5 | Increment 4/5 delta | Cumulative from baseline |
|---|---|---|---|---|
| Total allocations | 105,066,169 | 78,345,062 | -25.4% | **-43.8%** |
| Total allocated bytes | 6,558,423,271 | 3,392,842,303 | -48.3% | **-66.0%** |
| Allocations/call, upper bound | 99.8 | 74.4 | -25.4% | -43.9% |
| Bytes/call, upper bound | 6,232 | 3,224 | -48.3% | -66.0% |
| ns/call attributable to map+tree-walk, upper bound | 622 | 36 | **-94.2%** | -95.4% |
| map+tree-walk self-time share (pprof) | 24.7% | **1.9%** | — | — |
| Fit wall time (pprof run, 10 iterations) | ~6.70s | ~5.12s | **-23.5%** | **-37.1%** |

**Correctness verified bit-identical again**: the pprof run's `final_objective`
(`32.460690146012666`) and `total_newton_iterations` (`2,522,774`) are exactly unchanged from the
baseline and every prior increment.

**Deliberately not attempted this round**: the original issue's item 4 ("hoist state-independent
individual-parameter and covariate subgraphs outside the time-step callback") is *structurally*
free once the tape exists — every `Individual`-rooted subgraph is provably state-independent, since
`Expression::State` can never appear inside an `individual_parameters` definition — but actually
exploiting it (evaluating those ops once per segment-solve instead of once per RHS call) is only
*safe* for closures where `fixed`/`random` are themselves segment-invariant (`rhs`/`jac`/
`rhs_adjoint`/`rhs_sens_adjoint`, all true after Increment 3). It is not safe for `sens`, whose
`fixed`/`random` maps carry a per-call tangent direction — caching an `Individual`-rooted op's
*value* across calls there would be fine, but the tape does not currently distinguish a node's
value from its derivative when deciding what to cache, so a naive per-closure split risked silently
serving a stale derivative from a previous call's seed direction. Given the map+tree-walk cost is
already down to 1.9% self-time, this residual optimization was judged not worth the added
correctness surface for this round; a future increment could revisit it scoped to only the
provably-safe closures.

**What's left after Increment 4/5**: issue #123's graded-jet tensor-offset cost (`leibniz_sum`,
`Tensor3`/`Tensor4` offset arithmetic, `multiset_len`/`colex_rank*`) is now the dominant named cost
in the flamegraph — unsurprising, since it was already comparable in size to the map/tree-walk
cost this round removed. All three items #136 itself named (sens/radj/rsadj hoisting, the tape/SSA
compiler, cross-compartment CSE) are now implemented and measured. See Increment 6 below for
issue #123's own fix.

## Increment 6: eliminate avoidable dense-identity construction in `execute_tape_op` (issue #123, implemented)

Issue #123 tracked its own regression separately: theta-graded jets (#119) shrank the augmented ODE
state exactly as designed (mean augmented width 420→230 at Tier 6) but Tier 6 wall time got *worse*
(467.4ms/iter → 579.7ms/iter, ~1.24x slower), because `Grading::offset`'s per-access cost on every
`Tensor3`/`Tensor4` read/write outweighed the win from touching fewer elements. A follow-on lookup-table
attempt regressed catastrophically (>15x) and was reverted, unprofiled. Per that same lesson, this
increment started from profiling, not a rewrite: the `top_self_time_frames` in
`reports/generic_ode_tape_evaluator_profile.json` (captured *before* this increment, against the tape
built by Increment 4/5) already showed the actual mechanism directly — `multiset_len`, `leibniz_sum`,
`colex_rank`/`colex_rank_offset`, and `Tensor3`/`Tensor4::offset` together were ~44% of self-time
samples, and `alloc::alloc`/`dealloc_nonnull`/`alloc_zeroed` another ~22%.

Reading `execute_tape_op` (`crates/mantra-model/src/lib.rs`) against that evidence found the concrete
waste: every `TapeOp::Add`/`TapeOp::Multiply` seeds its fold with a manufactured
`T::constant(0.0/1.0, dimension)` before combining it with the real operand via `add_owned`/
`multiply_owned`, and every `Acos`/`Asinh`/`Acosh`/`Atanh`/`Logit`/`Expit`/`Softplus` composition (plus
the shared `negate` helper used by `Sinh`/`Cosh`/`Tanh`/`Negate`) does the same to combine a scalar
literal with a graded operand. For `HigherOrderDual`, `T::constant` always builds full dense-width
`Tensor3`/`Tensor4` buffers (`Grading::dense()`) — nearly all of that allocation is discarded or reduced
away by the very next arithmetic call, existing purely to represent a value with no derivatives.

The fix, entirely in `crates/mantra-model/src/lib.rs` and `higher_order_dual.rs`, no changes to
`Grading`/`Tensor3`/`Tensor4`/`SymmetricIndex`:
- `negate` now does `x.clone().scale_owned(-1.0)` instead of `T::constant(0.0, dim).subtract_owned(x)` —
  `scale_owned` mutates existing derivative storage in place, no dense allocation at all.
- `Add`/`Multiply` fold from the first real operand instead of a manufactured identity element
  (`0.0 + a == a` / `1.0 * a == a` exactly under IEEE-754, so bit-identical for the non-empty case; the
  empty-args case, unreachable in practice but not provably so from the grammar, keeps the old
  identity-seed fallback).
- A new `DualNumber::add_scalar_owned(self, c: f64)` trait method (default preserves current behavior
  exactly) replaces every `T::constant(c, dim).add_owned/subtract_owned(&x)` pattern that's really just
  "add/subtract a scalar literal." `HigherOrderDual`'s override touches only `self.value` — a constant's
  derivative is zero at every order, so `d1`..`d4`/grading are provably unchanged.
- `Expit`'s final `1 / (1 + exp(-x))` reciprocal division, and `Relu`'s `max` against a literal 0, are
  left untouched: a genuine reciprocal of a graded quantity has real nonzero derivatives at every order
  in general (not avoidable waste), and no exercised model currently uses `Relu`/`Min`/`Max`.
- Every change was mirrored in `evaluate_expression_forward` (the tree-walk evaluator `negate` already
  serves both), keeping the two evaluators aligned exactly as the compile-time tape/tree-walk
  cross-check (`ScientificModel::compile()`) requires.

Re-running the identical profiling harness (same fixture, same seed, same 10-iteration config):

| Metric | Before Increment 6 | After Increment 6 | Change |
|---|---|---|---|
| Fit wall time (pprof run, 10 iterations) | 5.175s | 4.072s | **-21.3%** |
| pprof total samples | 2,113 | 834 | -60.5% |
| Total allocations (release run) | 78,345,061 | 68,591,226 | **-12.4%** |
| Total allocated bytes | 3,392,842,255 | 3,039,720,863 | **-10.4%** |
| Allocations/call, upper bound | 74.4 | 65.2 | -12.4% |
| Bytes/call, upper bound | 3,224 | 2,888 | -10.4% |
| Graded-jet offset bucket (`leibniz_sum`/`multiset_len`/`colex_rank*`/`Tensor3`/`Tensor4::offset`) self-time samples | 940 (44.5% of total) | 280 (33.6% of total) | -70.2% in absolute samples |

**Correctness verified bit-identical**: the pprof run's `final_objective` (`32.460690146012666`) and
every per-order telemetry figure (BDF `steps`, `newton_iterations`, `linear_solver_setups`,
`mean_augmented_state_width` — all four derivative orders) are exactly unchanged from the pre-Increment-6
run; the allocation-counting run's `final_objective` (`32.539208392794364`) likewise matches exactly.
`cargo test --workspace` (`just check`) passes unchanged, including the tape/tree-walk cross-check and
every `higher_order_dual`/`tensor` finite-difference test.

**Tier 6 end-to-end decision-gate metric** (`just calibration-ladder-smoke`, the issue's own stated
criterion, seed 20260910, 5 Tier-6 replicates): mean ms/iteration dropped from **211.7 → 192.5
(-9.0%)**, with every replicate's `objective` and `iterations` count bit-identical to the pre-fix run
(same optimizer trajectory, same convergence path — a pure performance change).

## Increment 7: `Grading::is_dense()` fast path in `offset()`/`packed_len()` (issue #123, implemented)

Increment 6's own post-fix flamegraph still showed the graded-jet offset bucket
(`leibniz_sum`/`multiset_len`/`colex_rank*`/`Tensor3`/`Tensor4::offset`) as the largest single named
bucket (280 of 834 samples, 33.6%) — a meaningful residual by this investigation's own stated
threshold for attempting the plan's deferred candidate (b), so it was implemented and re-measured
rather than left on the table speculatively.

For a dense grading (`theta_count == 0`, `Grading::dense()`), `offset`'s theta-degree `g` is
provably always `0` (see the module doc comment), which makes its general two-part-rank formula
degenerate exactly to the plain colexicographic rank — but the existing code still computed the
general formula's now-always-zero terms, including one wasted `multiset_len` (`binomial`) call per
read that gets multiplied by zero and discarded. Added `Grading::is_dense()` and a short-circuit at
the top of both `offset()` (returns `colex_rank(sorted_idx)` directly) and `packed_len()` (returns
`multiset_len(dim, order)` directly) — both already asserted algebraically equivalent by this
module's own doc comment (`tensor.rs:57-61`), so this changes only which code path computes the same
number, never the number itself.

Re-running the identical profiling harness:

| Metric | After Increment 6 | After Increment 7 | Change |
|---|---|---|---|
| Fit wall time (pprof run, 10 iterations) | 4.072s | 3.991s | **-2.0%** |
| pprof total samples | 834 | 806 | -3.4% |
| Total allocations (release run) | 68,591,226 | 68,591,224 | ~0% (expected — this changes arithmetic, not allocation counts) |

**Correctness verified bit-identical**: `final_objective` (`32.460690146012666`) is exactly unchanged.

**Tier 6 end-to-end decision-gate metric**: mean ms/iteration was 192.5 (Increment 6) → 193.1
(Increment 6+7) on `just calibration-ladder-smoke` — a small *increase*, within this metric's
run-to-run noise band (individual replicate ms/iteration varies by ~5-10% run to run; every
replicate's `objective`/`iterations` stayed bit-identical across all three runs). **Reported
honestly rather than rounded away**: Increment 7 is a real, zero-risk, algebraically-proven-exact
win on the fixed-iteration profiling harness, but its marginal contribution to *this specific* Tier
6 model's end-to-end wall time is not distinguishable from noise — because Increment 6 already
removed nearly every `T::constant`/dense-grading call this model's expression graph reaches (it uses
only `add`/`multiply`/`divide`/`subtract`/`negate`/`exp`, none of the `Acos`/`Asinh`/`Atanh`/`Logit`/
`Expit`/`Softplus`/`Relu` arms Increment 6 also fixed), leaving little dense-grading traffic left for
Increment 7 to speed up *at Tier 6 specifically*. It remains a strict correctness-preserving
improvement for any model that does exercise those arms, or any other `Tensor3`/`Tensor4` consumer
that constructs dense gradings more often (e.g. `DualNumber::constant` call sites outside the tape).

Full 500/30-replicate `just calibration-ladder` results (both increments applied): see below.

**Full 500/30-replicate `just calibration-ladder` run** (both increments applied, seed 20260910):
Tier 6 mean ms/iteration **196.3** (pooled `total_runtime_ms/total_iterations`: **193.0**), consistent
with the smoke sample's post-fix figures above (192.5-193.1) — confirming the 5-replicate smoke sample
was representative of the full 30. All 17 Tier 6 verification checks pass
(`tier6_*` in `reports/calibration_ladder_verification_full.json`).

The checked-in pre-fix full-scale report (`git show HEAD~:...calibration_ladder_full.json` before this
change, mean **516.6 ms/iter**) is **not** used as the before/after comparison here — that report was
regenerated in a different session on this same machine, and every `objective`/`iterations` value in it
matches this run's replicates exactly (bit-identical optimizer trajectory), so the ~2.7x absolute gap
is session/load noise on a shared laptop, not something this fix caused; the smoke run's back-to-back,
same-session A/B (Increment 6/7 above) is the reliable same-environment comparison.

**Verification status**: `verify_calibration_ladder.py --mode full` reports 69/74 passing, the same
5 failures (all in Tiers 0-2, all coverage-Wilson-CI checks) present byte-for-byte in the last
committed baseline (`observed_coverage`/`wilson_95_ci` identical to the last decimal) — confirming
Tiers 0-2 behavior is completely unaffected by this fix, as expected (their expression graphs don't
reach `generic_ode`'s graded-jet arithmetic, and the `Add`/`Multiply`/`negate` changes are bit-identical
for every `DualNumber` implementor regardless). These 5 failures are the already-investigated,
already-closed residual from issue #162 (a documented finite-sample `LaplaceContinuous` SE-scaling
effect, literature-consistent, not a code defect) — pre-existing and unrelated to #123, not touched by
this fix. In fact `calibration_ladder_verification_full.json` (the aggregate bias/coverage statistics
derived from all 500+500+500+30 replicates' final parameter estimates) came back **byte-identical**
to the committed baseline (`git diff` shows no change) — every replicate's converged fit across all
four tiers is bit-identical to the pre-fix run, not just Tier 6's.

**What's left**: the remaining graded-jet-offset cost is `Grading::offset`'s per-element arithmetic on
*genuine* graded reads (real `Fixed`/`RandomEffect`/`State` operands, not manufactured dense literals,
and not a dense grading either after Increment 7) — inherent to the theta-graded jet design (#119),
not avoidable by this kind of mechanical rewrite. Issue #123's remaining deferred candidates (a small
multi-slot cache for `retained_indices_order3`/`_order4`; threading a per-solve layout plan explicitly
through `execute_tape_op` instead of via `T::constant`/`T::add_owned`'s generic dispatch) remain
unimplemented — worth revisiting only against a fresh flamegraph if a future profiling pass shows them
still worthwhile, per the same profile-before-implementing discipline these two increments followed.

## Reproducing

```sh
just generic-ode-tape-evaluator-profile
```

Runs both examples and regenerates the chart. Individually:

```sh
cargo run -q --profile profiling -p mantra-fit --example profile_generic_ode_tape
cargo run -q --release -p mantra-fit --example generic_ode_tape_evaluator_allocations
python3 validation/scripts/plot_generic_ode_tape_evaluator.py .
```
