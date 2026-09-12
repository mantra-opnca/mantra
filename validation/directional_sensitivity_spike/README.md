# Directional (matrix-free) sensitivities for `generic_ode` — issue #128, round 1

This is a research spike, not a scientific-invariant gate: it is not wired into `just validation`,
and per issue #128's own decision gate, "it is not necessary to replace existing exact paths in
this issue." Its job is to decide whether a `k`-direction first-order forward Jacobian-vector
product (JVP) — avoiding materialization of the full state-by-parameter sensitivity matrix — is
worth developing into a supported internal primitive, ahead of #129 (checkpointed adjoints/HVPs)
and #130 (matrix-free stiff integration).

## Motivation

Two independent prior rounds of research (issue #89's adjoint-gradient/optimizer pairing study,
and the chart-scale tensor-magnitude work) found that trimming around the edges of the current
dense forward-mode-jet architecture for `generic_ode` has real but dimension-shrinking payoffs —
wins vanish as the differentiated-parameter count grows (D ~ 13-19). Issue #128 asks whether
directional sensitivities can instead become the basic derivative operation for large-parameter and
hyperdimensional models, framed as "the first and lowest-risk step in a matrix-free roadmap."

## Architecture

`crates/mantra-engine/src/ode.rs`'s existing second/third/fourth-order paths
(`solve_ode_segment_second_order`) already bypass diffsol's native `_sens` API entirely: they
pre-seed `fixed`/`random` once as dual numbers carrying the *full* joint derivative structure, pack
each compartment's dual into diffsol's *plain* (non-`_sens`) state vector, and use a block-diagonal,
order-broadcast state-Jacobian Newton preconditioner (legitimate because the residual handed to
diffsol's implicit solver is always the exact RHS, evaluated via
`ExecutableModelPlan::ode_derivative_forward` — an approximate Jacobian only changes Newton's
convergence rate, not the root it converges to).

Round 1's core finding: **this same pattern generalizes directly to a `k`-direction first-order
JVP**, for `k` smaller than `fixed_parameter_ids.len() + eta_ids.len()`. Seed `fixed`/`random` with
a plain `ForwardValue` of `derivatives: Vec<f64>` of length `k` — one entry per caller-chosen
direction, each direction's fixed-effect components contracted through the same
`ParameterDomain::coordinate_derivatives` chart factor `seed_fixed_and_random` already uses — and
drive the identical plain-diffsol augmented-state machinery. Diffsol's own native `_sens` API
(`solve_ode_segment`'s `bdf_sens`) always integrates one sensitivity vector *per parameter*; there
is no evidence it accepts fewer directions than parameters, so bypassing it (not bending it) is
what makes `k < dimension` possible.

New production code (all additive, `generic_ode`-only, zero changes to existing paths):

- `crates/mantra-engine/src/ode.rs`: `seed_fixed_and_random_directional`,
  `solve_ode_segment_directional`, `solve_ode_run_directional`,
  `simulate_subject_ode_forward_directional`.
- `crates/mantra-engine/src/lib.rs`: `PredictionDirectionalSensitivity`,
  `simulate_subject_with_directional_sensitivities`, `conditional_nll_directional_derivative`.
- `crates/mantra-engine/src/telemetry.rs`: new `SolveOrder::Directional` bucket (a different cost
  profile from `First` even when `k` happens to equal `dimension`, since `First` always pays for
  the full dense sensitivity augmentation — the same reasoning that already split `Value` from
  `First`).

Bolus/infusion boundaries (`apply_ode_boundary_effect`) needed no changes: they are already
dimension-generic (read `dimension` from the seeded `ForwardValue`s' own length), and a dose amount
carries a zero tangent regardless of how many directions are being tracked.

**Residual/error-model-parameter directions are out of scope for this round.** Residual parameters
never enter the `generic_ode` RHS, so a residual-aware directional likelihood derivative needs the
joint `[fixed_log; residual_log; eta]` chain instead of `conditional_nll_directional_derivative`'s
current eta-prior-only one. See Follow-ups.

## Method

```sh
cargo run --release -p mantra-engine --example ode_directional_independent_oracle_validation
cargo run --release -p mantra-engine --example ode_nonlinear_directional_independent_oracle_validation
cargo run --release -p mantra-engine --example ode_directional_finite_difference_cross_check
cargo run --release -p mantra-fit --example directional_sensitivity_benchmark
python3 validation/scripts/verify_directional_sensitivity_scaling.py
```

or `just directional-sensitivity-spike`.

## Correctness check

Three independent evaluations, per AGENTS.md's production/reference separation:

| Check | Fixture | Oracle | Directions | Max error |
|---|---|---|---|---|
| `ode_directional_independent_oracle_validation` | `two_compartment_iv_bolus` (linear, bolus dose) | `mantra_reference::ode`'s closed-form matrix-exponential sensitivity, projected onto each direction | 5 standard-basis + 2 mixed | 2.0e-6 abs (gate: 1e-5) |
| `ode_nonlinear_directional_independent_oracle_validation` | `one_compartment_iv_bolus_michaelis_menten` (nonlinear RHS, bolus dose) | `mantra_reference::nonlinear_ode`'s closed-form Lambert-W sensitivity, projected onto each direction | 3 standard-basis + 2 mixed | 2.1e-6 abs (gate: 1e-5) |
| `ode_directional_finite_difference_cross_check` | `one_compartment_iv_bolus_michaelis_menten` | central-FD re-solve of the plain value-only path at `theta +/- h*v` (no dual numbers, no diffsol `_sens`/`jac` at all) | 4 mixed fixed+eta | prediction: 1.3e-7 rel (gate: 1e-4); likelihood (nll): 1.9e-3 rel (gate: 3e-3, see below) |

The mixed (non-basis) directions are the decisive check: they confirm the augmented-state JVP
construction itself is correct, not just that diffsol can recover a one-hot probe.

**A calibration note on the likelihood-level FD gate.** The FD cross-check's nll-level comparison
plateaus at a fixture-specific ~1e-3 relative gap against raw central-FD, independent of step size
`h` from `1e-3` down to `1e-6` (measured directly — ruling out ordinary truncation/roundoff). This
was traced and is **not** specific to the new code: the existing, separately-validated
`conditional_nll_gradient_hessian` shows the identical ~9e-4 plateau against the same raw eta-only
FD on this fixture, while agreeing with the new `conditional_nll_directional_derivative`'s
pure-eta-direction output to 1.3e-5 relative (asserted in the harness) — an existing property of
this fixture/likelihood's curvature interacting with plain central differencing, not a defect in
the new primitive. The tighter, apples-to-apples cross-check against
`conditional_nll_gradient_hessian` is the real correctness gate for the likelihood chain; the raw-FD
bound is a looser sanity check on top of it.

Event boundaries: both oracle fixtures dose via bolus; the FD fixture's re-solve exercises the same
event-lowering/boundary code path production uses at plain `f64` precision, independently confirming
`apply_ode_boundary_effect`'s zero-tangent-dose accumulation is correct for a mixed fixed+eta
tangent, not just the standard basis.

## Results: does a single direction beat the dense path?

`directional_sensitivity_benchmark` measured wall time (mean over 50 repeated calls) and
`mantra_engine::telemetry` counters for the existing dense sensitivity path
(`simulate_subject_with_sensitivities`, diffsol-native `bdf_sens`) against a single (`k=1`)
directional JVP, at three existing `generic_ode` fixtures' own fixed joint dimensions:

| Fixture | n states | dimension | dense mean time (µs) | directional (k=1) mean time (µs) | ratio | dense augmented width | directional augmented width | dense mean steps | directional mean steps |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `two_compartment_iv_bolus` | 2 | 5 | 7047.8 | 522.4 | **0.074** | 12 | 4 | 290 | 238 |
| `one_compartment_iv_bolus_michaelis_menten` | 1 | 3 | 1119.4 | 164.4 | **0.147** | 4 | 2 | 171 | 168 |
| `tier6_mm_oral_sparse` (calibration ladder) | 2 | 5 | 9468.3 | 774.9 | **0.082** | 12 | 4 | 493 | 383 |

A single direction is **7-13x faster** than materializing the full dense sensitivity matrix, even
at these modest joint dimensions (3-5). The augmented state width shrinks exactly as the
architecture predicts (`n*(1+dimension)` for dense vs. `n*2` for `k=1`), and the smaller augmented
Newton system also converges in somewhat fewer steps.

**Scope disclosed up front**: this does *not* independently sweep state count and parameter count
the way issue #128's "Benchmark design" section asks for — that needs a dedicated synthetic
`generic_ode` fixture family this round does not build (see Follow-ups). It also does not yet
measure batched/block directions (`k > 1`) or a stiffness/event-density axis.

## Decision

**Positive — directional sensitivities are worth developing further as an internal primitive.**
Against issue #128's stated decision-gate criteria:

- *Agrees with current derivatives within declared tolerances*: yes, to oracle/FD precision (see
  Correctness check above; the one FD-gate calibration is a pre-existing fixture property, not a
  new-code defect, and is cross-checked tightly against existing production code instead).
- *Approximately direction-count rather than parameter-count scaling when few directions are
  requested*: strongly suggested by the augmented-state-width and wall-time results (a single
  direction integrates `n*2` instead of `n*(1+dimension)`, and costs 7-13x less), but not yet
  *measured* as a scaling law across dimension — round 1 has three data points, not a sweep.
- *Composes cleanly with the adjoint/Hessian-vector research tracked separately (#129)*: not yet
  assessed; the architecture (a small operator boundary seeding a caller-chosen tangent) looks
  compatible on inspection, but this needs its own check once #129 has a concrete API.

This is not yet enough evidence for a production proposal (the issue does not ask for one at this
stage), but is enough to justify Round 2's investment.

## Follow-ups (Round 2 — post as a comment/commit on #128 itself, not a new issue)

- A dedicated synthetic `generic_ode` fixture family that independently varies ODE state count and
  parameter count (the existing `validation/optimizer_scaling/fixtures/` dimension tiers are
  analytical-kernel, not `generic_ode`, and conflate the two axes) — the concrete prerequisite for
  the actual crossover-point sweep issue #128 asks for.
- Batched/block directions (`k > 1` in one augmented solve) vs. `k` separate `k=1` solves — per the
  issue's own phasing ("one direction per solve initially, followed by a measured assessment of
  batched/block directions").
- A stiffness/event-density axis (the fourth dimension issue #128's benchmark design names).
- Residual-parameter directions in `conditional_nll_directional_derivative`'s likelihood chain (the
  joint `[fixed_log; residual_log; eta]` coordinate), currently out of scope.
- Composability check against #129's checkpointed-adjoint/HVP design once it exists.
