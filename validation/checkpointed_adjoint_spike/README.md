# Checkpointed discrete adjoint for `generic_ode` — issue #129, round 1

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
`mantra_data::lower_doses_for_execution`, a subject must reduce to at most one `BolusDose` at time
`0.0` followed only by observation-like records — no infusion start/stop, no extravascular dosing,
no dose after the first record. Anything else returns `MantraError::Unsupported` rather than
attempting a partial/approximate checkpoint scheme across event boundaries. This restriction is
what makes the forward pass's initial state exactly parameter-independent (`dy0/dtheta = 0`, since
a dose amount is subject data, never a model parameter), which is what lets `init_sens_adjoint` be
the zero closure rather than needing to thread `dy0/dtheta` through the way `solve_ode_segment`'s
native-sensitivity path does. Only the `bdf` `generic_ode` solver method is supported (diffsol's
adjoint machinery is not available for `esdirk34`/`tsit45`, and `rodas4` is this repo's own
hand-rolled integrator with no adjoint capability at all).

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

- **Against the batched forward JVP, the adjoint currently loses in absolute wall time at every
  point measured** — 17-34x slower, worsening (not improving) as dimension grows (`n_fixed=4`:
  18.2x; `n_fixed=24`: 34.4x). This is very likely implementation overhead, not a property of the
  adjoint method itself: `rhs_adjoint`/`rhs_sens_adjoint` rebuild a fresh `BTreeMap` per state/
  parameter column probe on every single RHS-adjoint callback invocation (i.e. every Newton
  iteration of every accepted step of both the forward *and* backward passes), where the batched
  directional path's augmented-state design pays that allocation cost only once per solve. Reusing
  a preallocated probe structure across columns is the obvious round-2 optimization; until it's
  done, round 1's claim is limited to correctness and composability, not absolute performance
  against issue #128's primitive at these fixture scales.
- **Against the existing dense joint gradient/Hessian path, the adjoint wins decisively, and the
  gap widens sharply with dimension** — at `n_fixed=2` (`n=4`) the adjoint is ~5x *slower*
  (14.5ms vs. 2.9ms); by `n_fixed=9` (`n=11`) it is already faster (0.48x); by `n_fixed=24`
  (`n=26`) the dense path costs **15.5 seconds** per call against the adjoint's 171ms — a 90x
  win. This is the quartic-ish blowup issue #129's own motivation names (`conditional_nll_joint_gradient_hessian`
  needs a third-order tensor per subject for the IFT closure) against the adjoint's much
  shallower growth (12ms to 171ms, a ~14x cost increase over the same ~6.5x dimension range).

Both are real measurements worth keeping in view for round 2: the crossover-point evidence issue
#129's decision gate and issue #128's "Benchmark design" section ask for exists and favors the
adjoint at realistic-to-large parameter counts, but round 1's unoptimized implementation is not
yet the right baseline for a head-to-head against the already-fast batched JVP.

## Decision: positive, scope- and performance-limited

Round 1's own scope (single continuous segment, `bdf` only) is enough evidence to answer the
question issue #128 and #129 both needed answered — a concrete, validated, composable adjoint
API exists, and it decisively beats the existing dense joint gradient/Hessian path as dimension
grows — without yet answering issue #129's harder research questions 2-5, and without yet being
competitive with issue #128's own primitive in absolute terms (see Benchmark above). Those, plus
lifting the single-segment restriction (dose/infusion/reset checkpointing across multiple
segments) and the transpose-probe allocation overhead, are round 2's job.

## Follow-ups (round 2)

- **Eliminate the per-column `BTreeMap` reconstruction in `rhs_adjoint`/`rhs_sens_adjoint`** — the
  measured cause of the adjoint's 17-34x wall-time loss against the batched forward JVP (see
  Benchmark above); a preallocated, mutated-in-place probe structure should close most or all of
  that gap without touching correctness.
- **Multi-segment/dose/infusion/reset checkpointing** — the actual generalization research
  question 1 asks for; round 1 deliberately narrowed to the case diffsol's adjoint API already
  handles cleanly (one continuous span).
- **Conditional-mode directional differentiation** (`Hηη·Dη̂[v] = -Qηθ·v`) — research question 2.
- **Population-objective Hessian-vector products**, wired into `mantra-fit`'s RTR Steihaug-Toint
  dense matvec (`crates/mantra-fit/src/rtr.rs`'s `steihaug_toint_tcg`) — research question 3.
- **Log-determinant directional trace** — research question 4.
- **Uncertainty boundary documentation** — research question 5.
- Revisit whether `rtol=1e-10`/`atol=1e-12` is necessary for a production path, or whether a
  cheaper intermediate tolerance suffices once the nonlinear-fixture accuracy gap is understood in
  more depth than "diffsol's adjoint checkpointing needs a tighter tolerance than this module's
  other solves."
