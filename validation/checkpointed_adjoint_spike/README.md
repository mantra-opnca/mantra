# Checkpointed discrete adjoint for `generic_ode` — issue #129

This is a research spike, not a scientific-invariant gate: it is not wired into `just validation`.
Per issue #129's own decision gate, "production integration should be a follow-up, not part of
this research issue." Its job for round 1 is narrower than the full issue: land a concrete,
validated vector-Jacobian-product (VJP) API — the transpose/reverse-mode counterpart to issue
#128's forward directional JVP — so that both issues' explicitly-flagged blocker ("composability
against #129 — #129 has no comments and no concrete API yet") is resolved.

## Motivation

Issue #128 landed two rounds of a matrix-free **forward** Jacobian-vector product for
`generic_ode`: `d(prediction)/dv` (or `d(conditional_nll)/dv`) for a caller-chosen direction `v`,
costing one augmented solve per batch of directions. Getting a **full** gradient that way still
costs one solve whose augmented width grows with the number of directions requested — cheap when
only a few directions are needed, but not the "O(1) regardless of parameter count" property an
exact adjoint promises. Issue #129 asks whether a checkpointed discrete adjoint can deliver that
full gradient in one backward solve instead, as the first of several matrix-free derivative
primitives (research questions 2-5: conditional-mode `Hηη·Dη̂[v]` solves, population-objective
Hessian-vector products, log-determinant traces, and the uncertainty boundary — all deferred to a
later round, see Follow-ups).

## Architecture

`crates/mantra-engine/src/ode.rs`'s existing second/third/fourth-order and directional paths all
bypass diffsol's native `_sens` API and drive diffsol as a plain implicit integrator over a
hand-packed **forward**-mode augmented state. The adjoint needs the opposite direction: diffsol
already ships a native discrete-adjoint solver with its own built-in trajectory checkpointing
(`rhs_adjoint_implicit`/`init_adjoint`/`out_adjoint_implicit`, `solve_dense_with_checkpointing`,
`bdf_solver_adjoint`, `solve_adjoint_backwards_pass` — same diffsol version, `0.16.2`, already in
the workspace `Cargo.toml`), proven once already in this repo on a single-segment fixture in
`spikes/diffsol-solver-spike/src/adjoint_demo.rs` but never wired into `mantra-engine` itself. This
round does that wiring.

The forward pass for an adjoint solve is genuinely **value-only** — plain `f64` compartments, no
`ForwardValue`/dual augmentation at all — because diffsol's adjoint machinery does its own
sensitivity bookkeeping during the backward pass. The transpose actions diffsol's callbacks need,
`(∂f/∂y)^T v` (`rhs_adjoint`) and `(∂f/∂θ)^T v` (`rhs_sens_adjoint`), are built the same way this
module's other Newton `jac` preconditioners already are: one forward-mode `ForwardValue`
unit-tangent probe of `ExecutableModelPlan::ode_derivative_forward` per state/parameter column,
assembled into the (small, state-count-sized) transpose product directly — no reverse-mode AD
infrastructure needed, no dense trajectory-length Jacobian ever built.

New production code (all additive, `generic_ode`-only, zero changes to existing paths):

- `crates/mantra-engine/src/ode.rs`: `simulate_subject_ode_forward_adjoint`,
  `value_only_prediction`, `plain_fixed_and_random`.
- `crates/mantra-engine/src/lib.rs`: `conditional_nll_adjoint_gradient`.
- `crates/mantra-engine/src/telemetry.rs`: new `SolveOrder::Adjoint` bucket.

**Scope (round 1): a single continuous integration span only.** After
`mantra_data::lower_doses_for_execution`, a subject had to reduce to at most one `BolusDose` at time
`0.0` followed only by observation-like records — no infusion start/stop, no extravascular dosing,
no dose after the first record. Anything else returned `MantraError::Unsupported` rather than
attempting a partial/approximate checkpoint scheme across event boundaries. This restriction was
what made the forward pass's initial state exactly parameter-independent (`dy0/dtheta = 0`, since
a dose amount is subject data, never a model parameter), which is what let `init_sens_adjoint` be
the zero closure rather than needing to thread `dy0/dtheta` through the way `solve_ode_segment`'s
native-sensitivity path does. **Round 2 lifts this to multiple boluses and infusions** (see "Round
2" below) — only the `bdf` `generic_ode` solver method remains restricted (diffsol's adjoint
machinery is not available for `esdirk34`/`tsit45`, and `rodas4` is this repo's own hand-rolled
integrator with no adjoint capability at all), along with `ExtravascularDose` (unsupported for
`generic_ode` regardless of round) and two boundary events at the same timestamp.

Residual parameters and the eta prior are handled exactly like
`conditional_nll_directional_derivative`: residual parameters never enter the `generic_ode` RHS, so
their gradient contribution is accumulated post hoc from the same per-record
`record_nll_joint_derivatives` call that supplies the adjoint's own `dgdu` seed, rather than routed
through the ODE adjoint itself; the eta prior's exact closed-form gradient (`Omega^-1 eta`) is
added after.

## Method

```sh
cargo run --release -p mantra-engine --example ode_adjoint_gradient_oracle_validation
cargo run --release -p mantra-engine --example ode_adjoint_finite_difference_cross_check
cargo run --release -p mantra-fit --example checkpointed_adjoint_multisegment_oracle_validation
cargo run --release -p mantra-fit --example checkpointed_adjoint_benchmark
```

or `just checkpointed-adjoint-spike`.

## Correctness check

Two independent evaluations, per AGENTS.md's production/reference separation, both on
single-bolus-at-t0 fixtures (round 1's scope):

| Check | Fixtures | Reference | Max error |
|---|---|---|---|
| `ode_adjoint_gradient_oracle_validation` | `two_compartment_iv_bolus` (linear), `one_compartment_iv_bolus_michaelis_menten` (nonlinear MM) | `conditional_nll_joint_gradient_hessian`'s already-validated dense gradient, component-by-component (not just a dot product — the adjoint recovers the *whole* gradient in one solve) | 9.5e-7 / 1.5e-5 rel. (gate: 1e-4) |
| `ode_adjoint_finite_difference_cross_check` | `one_compartment_iv_bolus_michaelis_menten` | independent central-FD re-solve of the plain value-only `conditional_nll` path at `theta +/- h*e_k` for every standard-basis coordinate | 9.3e-4 rel. (gate: 3e-3, this fixture/likelihood's own measured FD plateau — see `ode_directional_finite_difference_cross_check.rs`'s module doc) |

**The composability check both issues' round comments flagged as blocked** is folded into
`ode_adjoint_gradient_oracle_validation`: for a battery of directions `v` (standard basis plus two
mixed directions, in the joint `[fixed_log; residual_log; eta]` coordinate), the adjoint gradient
dotted with `v` must agree with `conditional_nll_directional_derivative(.., &[v], ..)[0]` — the
same directional derivative computed by opposite AD sweeps (forward JVP vs. reverse VJP). Measured
8.1e-5 rel. (MM fixture) and 9.4e-7 rel. (linear fixture), both well inside the 1e-4 gate.

Both examples run at diffsol tolerances `rtol=1e-10`/`atol=1e-12` — tighter than this module's
usual `1e-8`/`1e-10` (`solve_ode_segment`'s own choice). At the default tolerance the two oracle
checks above still passed on the linear fixture (1.8e-5 rel.) but the nonlinear MM fixture initially
failed the 1e-4 gate at ~9.2e-4 rel.; tightening to `1e-10`/`1e-12` dropped both fixtures' error by
roughly two orders of magnitude, confirming the initial gap was diffsol's own adjoint-checkpointing
accuracy at that tolerance (consistent with `adjoint_demo.rs`'s own test needing a loose 1e-3
tolerance at its tolerances) rather than a defect in this round's new code. Round 2 should revisit
whether `1e-10`/`1e-12` is the right default for a production (non-spike) adjoint path, since it is
more expensive than this module's other solves.

## Benchmark

`checkpointed_adjoint_benchmark` measures wall time for the **full gradient** three ways, on
`support::synthetic_generic_ode`'s chain family (issue #128 round 2) restricted to its plain
single-bolus-at-t0 `synthetic_chain_subject` (round 1's scope):

- `conditional_nll_adjoint_gradient` — one backward adjoint solve.
- `conditional_nll_directional_derivative` at the full standard basis (`k = p + r + q`), batched
  into one augmented forward solve — issue #128's own primitive at its full-gradient width.
- `conditional_nll_joint_gradient_hessian` — the existing dense joint gradient/Hessian path
  (forward-over-forward second order), which is what production actually calls today for a
  per-subject Newton step.

Two independent axes, matching issue #128 round 2's own sweep shape: `n_states` 1-8 at fixed
dimension (`n_fixed=4`, `n_eta=1`), and `n_fixed` 2-24 at fixed `n_states=3` — the crossover-point
measurement (`REPEATS=5`, deliberately lower than issue #128's own benchmarks, since the dense
comparator's cost at the top of this range makes a larger repeat count prohibitively slow — see
`reports/checkpointed_adjoint_benchmark.json` for the full numbers).

**Two honest, opposite-direction findings, not one clean win:**

- **Against the batched forward JVP, the adjoint still loses in absolute wall time at every point
  measured, but the gap has narrowed sharply since round 1** — round 2's `BTreeMap`-elimination fix
  (see "Round 2" below) turned round 1's 17-34x loss, *worsening* with dimension, into a 4.4-10.4x
  loss that now *shrinks* as dimension grows (`n_fixed=4`, `n_states=1..8`: 10.4x down to 4.4x;
  `n_fixed=2..24` at `n_states=3`: 9.1x down to 5.1x). The remaining gap is consistent with real,
  structural cost the batching fix cannot remove — the adjoint still pays for a full backward
  diffsol solve (its own Newton iterations, its own checkpointed forward pass) on top of the now
  O(n) probe cost per callback, where the batched JVP is exactly one augmented forward solve.
- **Against the existing dense joint gradient/Hessian path, the adjoint's already-decisive win
  widened further** — at `n_fixed=2` (`n=4`) the adjoint is now only ~2.6x slower (7.7ms vs.
  3.0ms, down from ~5x); by `n_fixed=6` (`n=8`) it is already faster (0.54x); by `n_fixed=24`
  (`n=26`) the dense path costs **15.4 seconds** per call against the adjoint's **25.6ms** — a
  ~600x win (up from round 1's 90x, since the adjoint side alone got ~6-7x faster while the dense
  comparator is unchanged).

Both are real measurements, now against an optimized adjoint baseline: the crossover-point evidence
issue #129's decision gate and issue #128's "Benchmark design" section ask for exists and favors
the adjoint even more strongly at realistic-to-large parameter counts than round 1 found, though it
remains slower than issue #128's own primitive in absolute terms at these fixture scales.

## Round 2: `BTreeMap` elimination + multi-segment dose/infusion generalization

**`BTreeMap` elimination** (`rhs_adjoint`/`rhs_sens_adjoint`, `crates/mantra-engine/src/ode.rs`):
round 1's per-column loop rebuilt a fresh `BTreeMap<SemanticId, ForwardValue>` and called
`ExecutableModelPlan::ode_derivative_forward` once per (row, column) pair — O(n²) calls for
`rhs_adjoint`, O(n·(p+q)) for `rhs_sens_adjoint`, on every Newton iteration of every accepted step
of both the forward and backward diffsol passes. Both closures now build one `n`-wide (respectively
`(p+q)`-wide) simultaneous unit-tangent probe per callback — the same batching
`solve_ode_segment_directional` (issue #128) already uses for the forward JVP — dropping both to
O(n) calls and one map build each. Zero change to the computed result: both existing oracle
examples (`ode_adjoint_gradient_oracle_validation`, `ode_adjoint_finite_difference_cross_check`)
reproduce round 1's exact error numbers unchanged, confirming this is a pure algorithmic
restructuring. Benchmark numbers above are post-fix.

**Multi-segment dose/infusion generalization** (`simulate_subject_ode_forward_adjoint`,
`crates/mantra-engine/src/ode.rs`): lifts round 1's single-continuous-segment restriction using
diffsol's own `root_adjoint_implicit`/`reset_adjoint_implicit` builder API rather than hand-rolled
segment chaining — confirmed against diffsol 0.16.2's source and its own test suite
(`exponential_decay_with_single_reset_root_problem_adjoint`) that `solve_dense_with_checkpointing`
already splits checkpoints at registered reset events and `solve_adjoint_backwards_pass` already
carries the costate across each boundary via `apply_reset_with_adjoint`. Every boundary this
codebase executes (`BolusDose`, `InfusionStart`, `InfusionStop`) is an affine jump with identity
state-Jacobian and zero parameter-Jacobian (`apply_ode_boundary_effect`'s own semantics — a dose
amount or infusion rate is subject data, never a model parameter), so every boundary strictly after
`t=0` becomes one time-only root (`y[k] = t - t_event_k`, zero root Jacobian/adjoint/sens-adjoint)
paired with one shared reset (identity/negated-identity/zero for `reset_jac`/`reset_adjoint`/
`reset_sens_adjoint`, matching diffsol's own `exponential_decay_reset_y_plus_2r_*` precedent for an
identity-shaped reset). A boundary at exactly `t=0` is folded directly into the initial condition
(`y0` for a bolus, `initial_infusion_rate` for an infusion start/stop) instead of becoming a root —
registering a root exactly at the start of integration was tried and empirically broke diffsol's
own root detection (both round-1 fixtures' errors jumped from ~1e-6 to O(1)-O(1e4)), so this is a
genuine restriction on where a root may be placed, not just an optimization. The active infusion
rate is computed as a piecewise-constant function of `t` inside `rhs`/`jac` (`initial_infusion_rate`
plus every `InfusionStart`/`InfusionStop` delta at or before `t`) rather than a per-segment captured
constant, since one diffsol solve now spans every segment; `rhs_adjoint`/`rhs_sens_adjoint` need no
equivalent change, since an additive state-/parameter-independent term contributes exactly zero to
any Jacobian-transpose action. Two boundary events within `1e-9` (relative to the subject's own time
scale) of each other are rejected as `MantraError::Unsupported` — simultaneous root firing is a
deliberate non-goal, not a silently-approximated case.

Validated in `checkpointed_adjoint_multisegment_oracle_validation`
(`crates/mantra-fit/examples/`, since the fixtures are built programmatically from issue #128
round 2's `synthetic_generic_ode` family rather than loaded from a static `fixtures/*.json` file)
against the same two checks round 1's own oracle validation uses — component-by-component agreement
with `conditional_nll_joint_gradient_hessian`'s dense gradient, plus the forward/backward
composability identity against `conditional_nll_directional_derivative`:

| Fixture | Shape | Max rel. error | Max composability rel. error |
|---|---|---|---|
| `synthetic_chain_multibolus` | 3 boluses, interleaved observations | 3.3e-6 | 3.3e-6 |
| `synthetic_chain_infusion` | `InfusionStart`/`InfusionStop` pair at `t=0`/`t=2`, observations during and after | 1.5e-6 | 1.5e-6 |

Both well inside the 1e-4 gate — comparable in magnitude to round 1's own single-segment fixtures.
Round 1's two existing oracle/FD examples were re-run unmodified after this change and reproduce
round 1's exact numbers, confirming the `nroots=0` (no boundary after `t=0`) case degenerates
correctly to round 1's original behavior.

## Decision: positive, scope- and performance-limited

Round 1's own scope (single continuous segment, `bdf` only) was enough evidence to answer the
question issue #128 and #129 both needed answered — a concrete, validated, composable adjoint API
exists, and it decisively beats the existing dense joint gradient/Hessian path as dimension grows.
Round 2 closes most of the gap against issue #128's own primitive (10.4x-4.4x loss, down from
17-34x), widens the win against the dense path further (~600x at `n_fixed=24`, up from ~90x), and
lifts the single-segment restriction to arbitrary interleaved boluses/infusions — the actual
generalization research question 1 asked for — validated to the same 1e-6-level accuracy round 1's
own fixtures achieved. It does not yet answer issue #129's harder research questions 2-5, and is
not yet fully competitive with issue #128's primitive in absolute terms (see Benchmark above).

## Follow-ups (round 3+)

- **Close the remaining 4-10x gap against the batched forward JVP**, if further investigation shows
  it is implementation overhead rather than an intrinsic cost of a full backward diffsol solve.
- **Conditional-mode directional differentiation** (`Hηη·Dη̂[v] = -Qηθ·v`) — research question 2.
  **Done** — see `validation/conditional_mode_directional_spike/`.
- **Population-objective Hessian-vector products**, wired into `mantra-fit`'s RTR Steihaug-Toint
  dense matvec (`crates/mantra-fit/src/rtr.rs`'s `steihaug_toint_tcg`) — research question 3.
- **Log-determinant directional trace** — research question 4.
- **Uncertainty boundary documentation** — research question 5.
- Revisit whether `rtol=1e-10`/`atol=1e-12` is necessary for a production path, or whether a
  cheaper intermediate tolerance suffices once the nonlinear-fixture accuracy gap is understood in
  more depth than "diffsol's adjoint checkpointing needs a tighter tolerance than this module's
  other solves."
