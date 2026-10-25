# Checkpointed discrete adjoint for `generic_ode` (issue #129, research question 1)

## Question

Issue #128 provides a matrix-free **forward** Jacobian-vector product for `generic_ode`:
`d(prediction)/dv` (or `d(conditional_nll)/dv`) for a caller-chosen direction `v`, one augmented
solve per batch of directions (`validation/directional_sensitivity_spike/`). A **full** gradient
that way still costs one solve whose augmented width grows with the number of directions: cheap
for a few directions, but not the "O(1) regardless of parameter count" property an exact adjoint
promises. Issue #129 asks whether a checkpointed discrete adjoint can deliver the full gradient in
one backward solve, as the first of several matrix-free derivative primitives (research questions
2-5: conditional-mode `Hηη·Dη̂[v]` solves, population-objective Hessian-vector products,
log-determinant traces, and the uncertainty boundary). This study answers research question 1: a
concrete, validated vector-Jacobian-product (VJP) API, the reverse-mode counterpart to #128's JVP,
which also resolves the composability check both issues' decision gates name. Per #129's decision
gate, "production integration should be a follow-up, not part of this research issue."

This is a research spike, not a scientific-invariant gate, and is not part of `just validation`.

## Decision and status

- **Positive, scope- and performance-limited.** A validated, composable adjoint API exists:
  `conditional_nll_adjoint_gradient` (`mantra-engine`), `bdf` only, over arbitrary interleaved
  boluses and infusions.
<!-- decision:start -->
- **Against the dense joint gradient/Hessian path** (the path production calls for a per-subject Newton step): the
  adjoint wins decisively as dimension grows, 2x at `n_fixed=24`.
- **Against #128's batched forward JVP**: the adjoint still loses in absolute wall time at every measured point,
  3.4-5.8x.
- **Composability with #128**: the adjoint gradient dotted with `v` agrees with
  `conditional_nll_directional_derivative` to 5.3e-5 / 4.1e-6 rel.
<!-- decision:end -->
- **Research questions 2-5** are answered elsewhere: RQ2 in
  `validation/conditional_mode_directional_spike/`; RQ3-RQ5 in
  `validation/laplace_hessian_vector_spike/` (and its joint-coordinate extension,
  `validation/laplace_joint_hessian_vector_spike/`). #129 is closed.
<!-- open:start -->
- **Open, not tracked by an open issue:** whether the remaining 3.4-5.8x gap against the batched JVP
  is implementation overhead or intrinsic to a full backward diffsol solve; and whether
  `rtol=1e-10`/`atol=1e-12` is necessary for a production adjoint path or a cheaper intermediate
  tolerance suffices.
<!-- open:end -->

## Architecture

`crates/mantra-engine/src/ode.rs`'s second/third/fourth-order and directional paths bypass
diffsol's native `_sens` API and drive diffsol as a plain implicit integrator over a hand-packed
**forward**-mode augmented state. The adjoint needs the opposite direction. diffsol ships a native
discrete-adjoint solver with built-in trajectory checkpointing (`rhs_adjoint_implicit`/
`init_adjoint`/`out_adjoint_implicit`, `solve_dense_with_checkpointing`, `bdf_solver_adjoint`,
`solve_adjoint_backwards_pass`, in diffsol `0.16.2`, the version in the workspace `Cargo.toml`),
previously exercised on a single-segment fixture in `spikes/diffsol-solver-spike/src/adjoint_demo.rs`;
this study wires it into `mantra-engine`.

The forward pass of an adjoint solve is **value-only** (plain `f64` compartments, no
`ForwardValue`/dual augmentation), because diffsol's adjoint machinery does its own sensitivity
bookkeeping during the backward pass. The transpose actions diffsol's callbacks need,
`(∂f/∂y)^T v` (`rhs_adjoint`) and `(∂f/∂θ)^T v` (`rhs_sens_adjoint`), are built the way the
module's Newton `jac` preconditioners are: forward-mode `ForwardValue` unit-tangent probes of
`ExecutableModelPlan::ode_derivative_forward`, assembled into the (small, state-count-sized)
transpose product directly. No reverse-mode AD infrastructure is needed and no dense
trajectory-length Jacobian is built. Each closure builds one `n`-wide (respectively `(p+q)`-wide)
simultaneous unit-tangent probe per callback, the same batching `solve_ode_segment_directional`
uses for the forward JVP: O(n) calls to `ode_derivative_forward` and one map build per callback.

Production code (additive, `generic_ode` only):

- `crates/mantra-engine/src/ode.rs`: `simulate_subject_ode_forward_adjoint`,
  `value_only_prediction`, `plain_fixed_and_random`.
- `crates/mantra-engine/src/lib.rs`: `conditional_nll_adjoint_gradient`.
- `crates/mantra-engine/src/telemetry.rs`: a `SolveOrder::Adjoint` bucket.

**Events.** `simulate_subject_ode_forward_adjoint` splits a subject at every dose boundary after
`t=0` (a bolus, an infusion start or stop) and at every reset, into chunks that are each one
continuous solve, chained by their end states (issues #105, #261). diffsol itself is given no
event: no root and no reset.

- A boundary opens its chunk at the chunk's `t=0`, where it is folded into the initial condition
  (`y0` for a bolus, the chunk's constant inflow rates for an infusion). Infusions in force across
  a split carry into the next chunk, each into its own route's compartment, and so do the transit
  doses given since the last reset, which go on absorbing.
- A chunk is chained to the next through the compartments that survive the boundary between them
  (all of them for a dose): a forward-only pass collects each chunk's end state, and the backward
  passes seed the cotangent of the next chunk's initial state on that end state.
- The forward pass is the engine's own loop (`drive_checkpointed_forward_run`), which records
  diffsol's checkpoints and reads a target at a stop time the solver reached a rounding short of
  where it stopped (the rule the engine's other loops follow); the backward pass is given that
  time. The backward solver is built as diffsol builds it (`bdf_adjoint_solver`), except on a chunk
  too short for diffsol's first-step estimate, which reads the forward solution before the chunk's
  start; there it starts from the forward pass's last step.
- Rejected as `MantraError::Unsupported`: `ExtravascularDose` (unsupported for `generic_ode`
  regardless) and every solver method except `bdf` (diffsol's adjoint machinery is not available
  for `esdirk34`/`tsit45`, and `rodas4` is the repository's own integrator with no adjoint
  capability).

**Residual parameters and the eta prior** are handled as in
`conditional_nll_directional_derivative`: residual parameters never enter the `generic_ode` RHS,
so their gradient contribution is accumulated post hoc from the same per-record
`record_nll_joint_derivatives` call that supplies the adjoint's `dgdu` seed, rather than routed
through the ODE adjoint; the eta prior's exact closed-form gradient (`Omega^-1 eta`) is added
after.

## Evidence

### Correctness

Independent evaluations, per AGENTS.md's production/reference separation. Single-bolus-at-`t0`
fixtures:

<!-- correctness:start -->
| Check | Fixtures | Reference | Max error |
|---|---|---|---|
| `ode_adjoint_gradient_oracle_validation` | `two_compartment_iv_bolus` (linear), `one_compartment_iv_bolus_michaelis_menten` (nonlinear MM) | `conditional_nll_joint_gradient_hessian`'s already-validated dense gradient, component by component (not just a dot product: the adjoint recovers the *whole* gradient in one solve) | 4.0e-6 / 5.5e-6 rel. (gate: 1e-4) |
| `ode_adjoint_finite_difference_cross_check` | `one_compartment_iv_bolus_michaelis_menten` | independent central-FD re-solve of the plain value-only `conditional_nll` path at `theta +/- h*e_k` for every standard-basis coordinate (`h = 0.0001`) | 9.5e-4 rel. (gate: 3e-3, this fixture/likelihood's own measured FD plateau; see `ode_directional_finite_difference_cross_check.rs`'s module doc) |
<!-- correctness:end -->

<!-- composability:start -->
**Composability with #128**, folded into `ode_adjoint_gradient_oracle_validation`: for a battery
of directions `v` (standard basis plus two mixed directions, in the joint
`[fixed_log; residual_log; eta]` coordinate), the adjoint gradient dotted with `v` must agree with
`conditional_nll_directional_derivative(.., &[v], ..)[0]`, the same directional derivative
computed by opposite AD sweeps (forward JVP vs. reverse VJP). Measured 5.3e-5 rel. (MM fixture)
and 4.1e-6 rel. (linear fixture), inside the 1e-4 gate.
<!-- composability:end -->

Multi-segment fixtures, `checkpointed_adjoint_multisegment_oracle_validation`
(`crates/mantra-fit/examples/`, since the fixtures are built programmatically from #128's
`synthetic_generic_ode` family), against the same two checks:

<!-- multisegment:start -->
| Fixture | Shape | Max rel. error | Max composability rel. error |
|---|---|---|---|
| `synthetic_chain_multibolus` | 3 boluses, interleaved observations | 2.8e-6 | 2.9e-6 |
| `synthetic_chain_infusion` | `InfusionStart`/`InfusionStop` pair at `t=0`/`t=2`, observations during and after | 3.4e-6 | 3.5e-6 |

Both are inside the 1e-4 gate, comparable to the single-segment fixtures.
<!-- multisegment:end -->

The single-segment examples reproduce their numbers exactly with multi-segment support in place, confirming that a
subject with no boundary after `t=0` is the single-segment solve; they also reproduce them exactly
with the batched-probe closures, confirming that change is a pure algorithmic restructuring.

**Tolerance.** All examples run at diffsol tolerances `rtol=1e-10`/`atol=1e-12`, tighter than the
module's usual `1e-8`/`1e-10` (`solve_ode_segment`'s choice). The accuracy gap between the two
tolerances is diffsol's adjoint-checkpointing accuracy (History, `7b5e7016`; consistent with
`adjoint_demo.rs`'s test needing a loose 1e-3 tolerance at its tolerances), not a defect in the new
code; the committed reports are at the tighter tolerance only. The tighter tolerance is more
expensive than the module's other solves.

### Benchmark

`checkpointed_adjoint_benchmark` measures wall time for the **full gradient** three ways, on
`support::synthetic_generic_ode`'s chain family, single-bolus-at-`t0` `synthetic_chain_subject`:

- `conditional_nll_adjoint_gradient`: one backward adjoint solve.
- `conditional_nll_directional_derivative` at the full standard basis (`k = p + r + q`), batched
  into one augmented forward solve: #128's primitive at its full-gradient width.
- `conditional_nll_joint_gradient_hessian`: the dense joint gradient/Hessian path
  (forward-over-forward second order), which is what production calls for a per-subject Newton step.

<!-- axes:start -->
Two independent axes, following #128's sweep shape: `n_states` 1-8 at fixed dimension
(`n_fixed=4`, `n_eta=1`), and `n_fixed` 2-24 at fixed `n_states=3` (`REPEATS=5`, lower than #128's
benchmarks because the dense comparator's cost at the top of this range makes a larger repeat count
prohibitively slow). Full numbers: `reports/checkpointed_adjoint_benchmark.json`.
<!-- axes:end -->

Two opposite-direction findings:

<!-- benchmark:start -->
- **Against the batched forward JVP, the adjoint loses in absolute wall time at every point**, by
  a factor that does not shrink monotonically as dimension grows (`n_fixed=4`, `n_states=1..8`: 4.7x down to 3.4x;
  `n_fixed=2..24` at `n_states=3`: 4.9x down to 3.5x). The remaining gap is consistent with real
  structural cost: the adjoint pays for a full backward diffsol solve (its own Newton iterations,
  its own checkpointed forward pass) on top of the O(n) probe cost per callback, where the batched
  JVP is exactly one augmented forward solve.
- **Against the dense joint gradient/Hessian path, the adjoint wins decisively** as dimension
  grows: at `n_fixed=2` (`n=4`) it is 7.2x slower (1.8ms vs. 0.2ms); by `n_fixed=16` (`n=18`) it is
  faster (0.79x); at `n_fixed=24` (`n=26`) the dense path costs **0.0 seconds** per call against
  the adjoint's **5.1ms**, a 2x win.
<!-- benchmark:end -->

The crossover evidence #129's decision gate and #128's "Benchmark design" section ask for exists
and favors the adjoint at realistic-to-large parameter counts, though it remains slower than #128's
primitive in absolute terms at these fixture scales.

## Regenerating

```sh
just checkpointed-adjoint-spike
```

runs

```sh
cargo run --release -p mantra-engine --example ode_adjoint_gradient_oracle_validation
cargo run --release -p mantra-engine --example ode_adjoint_finite_difference_cross_check
cargo run --release -p mantra-fit --example checkpointed_adjoint_multisegment_oracle_validation
cargo run --release -p mantra-fit --example checkpointed_adjoint_benchmark
```

On demand; not part of `just validation`.

## History

- 2026-10-25: infusion boundaries after `t=0` split the subject as boluses do, and diffsol is given
  no root or reset. Three faults went with that: diffsol's own forward loop panicked where BDF
  stopped a rounding short of its stop time and its root finder panicked on a transit design with
  an infusion after `t=0`; a chunk did not carry the transit doses given before it (the gradient
  after an iv bolus following a transit dose was off by about fifteen times its own size); and
  diffsol's own constructor of the backward pass panicked on a short chunk starting with drug on
  board (boluses 0.01 apart). The engine tests
  `the_checkpointed_adjoint_carries_transit_absorption_and_infusion_boundaries_across_its_splits`
  and `the_checkpointed_forward_pass_reads_a_stop_reached_short_by_rounding` hold them.

- 2026-09-12 (`7b5e7016`): adjoint VJP primitive, single continuous segment (at most one bolus at
  `t=0`), oracle/FD/composability checks, and a benchmark with per-(row, column) probe closures;
  superseded by the batched-probe rerun at `1a936ce6`; see git history at `7b5e7016`.
- 2026-09-12 (`1a936ce6`): one batched probe per callback replaced the per-(row, column)
  `BTreeMap` rebuild and `ode_derivative_forward` calls (O(n²) for `rhs_adjoint`, O(n·(p+q)) for
  `rhs_sens_adjoint`); multi-bolus/infusion support via diffsol root/reset events; the committed
  benchmark report is this run.
- 2026-09-12 (`bfac63eb`): research question 2 (conditional-mode `Dη̂[v]`) landed in
  `validation/conditional_mode_directional_spike/`; RQ3-RQ5 follow in
  `validation/laplace_hessian_vector_spike/`.
- 2026-09-12 (`1a936ce6`): a root registered exactly at `t=0` broke both single-segment fixtures'
  agreement with their oracles, which is why a boundary at `t=0` is folded into the initial
  condition; see git history at `1a936ce6`.
- 2026-09-12 (`7b5e7016`): at the module's usual tolerance the linear fixture passed the oracle
  gate and the nonlinear Michaelis-Menten fixture did not; tightening the tolerance reduced both
  fixtures' errors by about two orders of magnitude; see git history at `7b5e7016`.
