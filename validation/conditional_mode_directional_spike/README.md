# Matrix-free conditional-mode directional differentiation — issue #129 research question 2

This is a research spike for issue #129 (closed), not a scientific-invariant gate: it runs on
demand (`just conditional-mode-directional-spike`), not in `just validation`. Per issue #129's
decision gate, "production integration should be a follow-up, not part of this research issue."
The spike adds and validates a new primitive; it does not replace `mantra-information`'s existing
production consumer.

#128 provides the directional/JVP seeding trick this spike generalizes to second order (seed `k`
arbitrary directions through one augmented solve instead of the full parameter basis); #129's
earlier research questions established the composability/independent-oracle validation convention
(multiple independent checks: an exact algebraic identity, a production-path cross-check, and a
finite-difference oracle) this spike follows.

## Motivation

Research question 2 asks: for a population/theta direction `v`, solve

```
Hηη · Dη̂[v] = -Qηθ · v
```

matrix-free in the growing theta dimension, keeping `Hηη` dense (eta dimension `q` is small — "the
matrix-free boundary should be on the growing population/ODE dimensions"). `Dη̂[v]` is the
sensitivity of the per-subject conditional mode `η̂` to a population-parameter direction, via the
implicit function theorem.

`mantra-information`'s existing production consumer,
`subject_implicit_function_theorem_closure_with_precomputed_cached`, already computes exactly this
quantity — but only by first forming the **full** dense joint Hessian
(`conditional_nll_joint_gradient_hessian`, `O(theta_dim)` cost) and slicing `Qηθ`'s cross block out
of it one standard-basis column at a time. That is the cost this issue's matrix-free ask wants to
avoid for hyperdimensional theta.

### Scope: only the fixed-effect sub-block

The production consumer's own assembly shows that `Qηθ`'s residual-parameter and
Omega-log-Cholesky sub-blocks are already cheap: the residual cross term needs only the
first-order eta-gradient of the prediction (already available from
`simulate_subject_with_second_order_sensitivities`'s eta-only seeding), and the Omega cross term is
closed-form (predictions never depend on Omega at all — it only enters through the eta prior).
Only the **fixed-effect** sub-block genuinely needs a second-order mixed partial through the
nonlinear ODE, and it is the one sub-block whose dimension can grow hyperdimensional. This spike's
primitive therefore covers `Qηθ_fixed · v` only; a caller composes it with the existing cheap
residual/Omega terms.

## Math

`Qηθ_fixed · v = ∂/∂θ_fixed[∇_η NLL(θ,η)] · v` at fixed η — a mixed second-derivative directional
product. Forward-mode AD's chain rule is entrywise-independent across Hessian index pairs, so
seeding a dense `(q+1)`-wide `SecondOrderDual` — the existing `q` standard eta-basis columns
(`seed_eta_second_order`'s own seeding) plus exactly one extra column carrying a single
caller-chosen fixed-effect direction `v` (eta's own tangent along that column held at 0) — and
running it through the *existing*, unmodified `simulate_subject_ode_forward_second_order` machinery
yields `hessian[k][q] = (Qηθ_fixed · v)_k` directly, for every eta index `k`. This is issue #128's
"seed k directions instead of the full parameter basis" trick generalized one order up: `q+1`
replaces `k`, and the cost stays independent of `p` (the fixed-effect count).

## Architecture

New, additive-only code in `crates/mantra-engine`:

- `telemetry::SolveOrder::ConditionalModeDirectional` — a new telemetry bucket, since this solve's
  augmented width (`q+1`, independent of `p`) has a materially different cost profile from `Second`
  (eta-only, width `q`) or the joint second-order path (width `p+q`). Threading this through
  required adding an explicit `order` parameter to the previously-hardcoded-to-`Second` internal
  functions `simulate_subject_ode_forward_second_order`/`solve_ode_run_second_order`/
  `solve_ode_segment_second_order` — private/`pub(crate)` functions only, so this is a non-breaking
  internal change; the two existing `lib.rs` call sites now pass `SolveOrder::Second` explicitly.
- `ode::seed_eta_second_order_theta_directional` — the new `(q+1)`-wide seed function, next to
  `seed_eta_second_order`/`seed_joint_second_order`. Needs **zero new ODE-solving code**: the
  existing `simulate_subject_ode_forward_second_order` machinery is already dimension-generic,
  reading its augmented width off the seeded maps.
- `simulate_subject_with_conditional_mode_directional_sensitivities` — the one `(q+1)`-wide
  augmented solve, returning per-record `eta_gradient`, `eta_theta_directional_cross` (the raw
  `Qηθ_fixed · v` ingredient), and `theta_directional_derivative` (the same first-order quantity
  issue #128's primitive computes, free as a byproduct of the same solve). `GenericOde`-only,
  mirroring `conditional_nll_adjoint_gradient`'s dispatch/rejection.
- `conditional_nll_eta_theta_fixed_cross_directional` — chain-rules the above into
  `Qηθ_fixed · v` (length `q`) via `record_nll_joint_derivatives`. No eta-prior term: the prior
  never depends on the fixed-effect direction `v`, so its contribution here is exactly zero.
- `conditional_mode_eta_theta_directional_sensitivity[_with_precomputed_cholesky]` — solves
  `Hηη · Dη̂[v] = -Qηθ_fixed · v` via the existing `conditional_nll_gradient_hessian` (already the
  cheap eta-only Hessian, no new "cheap Hηη" primitive needed) and `solve_cholesky`. Naming follows
  the `_with_precomputed_cached` convention `population_conditional_nll_closure.rs` already uses
  for this kind of Cholesky-factor reuse across many directions.

All new public surface is additive; `mantra-information`'s
`subject_implicit_function_theorem_closure_with_precomputed_cached` is untouched.

## Method

```sh
cargo run --release -p mantra-fit --example conditional_mode_directional_oracle_validation
```

using the shared `support/synthetic_generic_ode.rs` fixture family issues #128/#129's own
benchmarks already use (`n_states=2, n_fixed=4, n_eta=1` for the three correctness checks; a
dimension sweep for the benchmark).

## Results

### Check 1 — algebraic identity against the dense joint Hessian (exact-vs-exact)

`conditional_nll_eta_theta_fixed_cross_directional`'s output, for a battery of directions (standard
basis plus two mixed directions), against `conditional_nll_joint_gradient_hessian`'s dense
`joint_hessian[j][p+r+k]` block dotted with the same direction:

<!-- check-1:start -->
**max relative error: 3.5e-8** (gate `1e-6`).
<!-- check-1:end -->

### Check 2 — against the production IFT closure

`conditional_mode_eta_theta_directional_sensitivity` at every standard-basis fixed-effect
direction, against `subject_implicit_function_theorem_closure_with_precomputed_cached`'s own
`eta_theta_sensitivity` columns, at the same `eta_hat`:

<!-- check-2:start -->
**max relative error: 2.6e-8** (gate `1e-6`).
<!-- check-2:end -->

### Check 3 — independent finite-difference oracle

Perturbs the fixed-effect coordinates via `ExecutableModelPlan::with_fixed_coordinates`, re-runs
the full production conditional-mode Newton search (`evaluate_subject_seeded`, seeded from the same
`eta_hat` at every perturbed point), and central-differences the resulting `η̂` — the only check
that never calls the new primitive internally to produce its own answer.

<!-- check-3:start -->
Swept `h ∈ {1e-3, 1e-4, 1e-5}`:

**best max relative error: 5.3e-9** (gate `1e-4`).
<!-- check-3:end -->

### Benchmark — dimension-sweep crossover

Sweeping `p` (fixed-effect count) at fixed `q=1`, comparing one
`conditional_mode_eta_theta_directional_sensitivity_with_precomputed_cholesky` call (one direction)
against one `conditional_nll_joint_gradient_hessian` call (the dominant cost inside the production
IFT closure, amortized over up to `p` directions):

<!-- benchmark:start -->
| p | directional (µs, per direction) | dense joint Hessian (µs) | dense repeats | crossover directions |
|---:|---:|---:|---:|---:|
| 4 | 1136 | 2988 | 30 | 2.6 |
| 8 | 1434 | 17953 | 27 | 12.5 |
| 16 | 2118 | 328893 | 2 | 155.3 |
| 24 | 2753 | 3529742 | 1 | 1282.1 |

The directional primitive's cost grows slowly with `p` (1.1 ms to 2.8 ms from `p=4` to `p=24`,
roughly the fixed augmented-solve overhead plus a small per-parameter chart contraction), while
the dense joint Hessian's cost explodes (3.0 ms to 3.5 **seconds** across the same range),
consistent with the "quartic-ish blowup" issue #129 recorded for the same function. "Crossover
directions" is how many directions would need to be requested before the dense joint Hessian's
amortized per-direction cost beats calling the directional primitive that many times
separately; at `p=24` that is about 1282 directions, far beyond any realistic
Krylov/quasi-Newton use case (which typically needs a handful of directions per outer
iteration, not `O(p)`). This is the measured runtime crossover research question 2's decision
gate asks for. The dense timing is time-budgeted (the `dense repeats` column; the directional
timing is the mean of 30 calls), so its top points rest on one or two calls.
<!-- benchmark:end -->

Full report:
`validation/conditional_mode_directional_spike/reports/conditional_mode_directional_oracle_validation.json`.

## Decision: positive

<!-- decision:start -->
A concrete, validated, matrix-free primitive for `Qηθ_fixed · v` exists, agrees with the dense
joint Hessian and the production IFT closure to within 3.5e-8 relative and with an
independent finite-difference oracle to 5.3e-9 relative (best step), and decisively beats the
dense approach's amortized cost at realistic direction counts. Consistent with the issue's
decision gate: it generalizes issue #128's seeding trick to second order and measures the
runtime crossover the research question asked for.
<!-- decision:end -->

**Not done** (explicitly out of scope, per the issue's decision gate that production integration
is a follow-up):

- Wiring this primitive into `subject_implicit_function_theorem_closure_with_precomputed_cached` in
  place of its per-column dense-Hessian slicing — that is production-integration work for when a
  caller (e.g. a Krylov solve needing only a handful of directions per outer
  iteration) actually needs it.
- Research questions 3 (population-objective Hessian-vector products, `mantra-fit`'s
  `steihaug_toint_tcg`), 4 (log-determinant directional trace), and 5 (uncertainty boundary
  documentation) are outside this spike. Research question 3 built a fixed-effect-block prototype
  directly on this spike's `(q+1)`-wide seeding pattern, generalized to a
  fourth-order jet across every structural kernel — see
  `validation/laplace_hessian_vector_spike/README.md`.
