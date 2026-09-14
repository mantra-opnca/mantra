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
