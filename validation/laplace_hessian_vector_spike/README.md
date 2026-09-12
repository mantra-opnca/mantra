# Issue #129 research question 3: exact matrix-free Laplace Hessian-vector product

Q3 asks for `v ↦ H v` on the profiled `LaplaceContinuous` population objective, so a Krylov
trust-region solver (RTR's own Steihaug-Toint tCG) can operate without assembling the full
population Hessian, and asks which second-order adjoint / forward-over-adjoint formulation best
matches the existing derivative semantics.

## What this round delivers

1. **A directional (Hessian-vector-product) fourth-order jet, generalized to every structural
   kernel.** `GradingPolicy::HessianVector` (retains at most one *theta*-typed index at both order
   3 **and** order 4 — the adjoint-gradient path's own cap, extended one order) plus one trailing
   **eta-typed** direction column `t`, seeded as `x_j(theta_j + t·v_j)` for each fixed effect `j`.
   Every mixed partial along `t` is then exactly the ordinary mixed partial contracted against `v`
   — proved once (`mantra_model::HigherOrderDual::seeded_coordinate_through_order`'s doc comment)
   and reused by every kernel: `OneCompartmentLinear`, `MammillaryLinear`,
   `OneCompartmentMichaelisMenten`, `OneCompartmentZeroOrderElimination`,
   `TransitAbsorptionLinear`, `MatrixExponential`, and `GenericOde`.
   New production entry point: `mantra_engine::conditional_nll_joint_hessian_vector_jet`.
2. **`SubjectLaplaceHessianVectorOperator` / `PopulationLaplaceHessianVectorOperator`**
   (`mantra-information`), implementing the existing `MatrixFreeOperator` trait
   (`matrix_free.rs`): the exact action of the fixed-effect block of the observed `laplace_nll`
   population Hessian, via one directional jet per `apply()` call.
3. **`HessianAction` trait in `mantra-fit::rtr`**, with `DenseHessianAction` as the sole
   implementation wired into `fit_rtr` — an architecture-only change, bit-for-bit identical to the
   prior dense loop (every existing `steihaug_toint_tcg`/`curvature_disagreement_ratio` reference-
   match test passes unmodified after wrapping its `h_euc` fixture in `DenseHessianAction`).

## What this round does *not* deliver (see "Decision" below for why)

- **A matrix-free `RtrHessianAction` variant** actually wired into `fit_rtr_with_hessian_action`.
  RTR's own trust-region subproblem is posed over the *full* joint `[fixed; omega; residual]`
  coordinate; this round's operator only covers the fixed-effect sub-block (see "Scope").
- **O(1)-in-`p` cost.** See "Cost analysis" below — this is the header finding of the round.
- Residual-parameter and Omega directions/rows (deferred, same restriction issue #129 research
  question 2's own primitive already chose — see "Scope").

## Scope: fixed-effect block only

`SubjectLaplaceHessianVectorOperator::apply` takes and returns a vector of length `p` (estimated
fixed effects only) — the same restriction `mantra-information`'s pre-existing
`MatrixFreeObservedHessian`/`subject_laplace_hessian` (`matrix_free.rs`) already draw for this
exact family of curvature operators, and the same restriction issue #129 research question 2's own
primitive (`conditional_nll_eta_theta_fixed_cross_directional`) chose, for the same stated reason:
residual parameters and Omega are small, closed-form-adjacent blocks by design (AGENTS.md: "which
small-dimensional dense operations should deliberately remain dense"), never the hyperdimensional
axis. Composing this operator's action with the residual/Omega blocks is left to a caller — at
small `r + omega_dimension`, the existing dense closure already computes those blocks cheaply.

## Derivation

Write the per-subject adjoint gradient (`SubjectLaplaceAdjointGradient`,
`population_conditional_nll_closure.rs`) as

```text
g_c = Q_c + 0.5·tr(H⁻¹·Hθ_c) − λ·Qηc
```

where `H` is the eta-eta block of the joint Hessian at `eta_hat`, `Hθ_c = ∂H/∂θ_c`,
`Qηc = ∂²Q/∂η∂θ_c`, and `λ = H⁻¹·φ` solves the adjoint equation against
`φ_a = 0.5·tr(H⁻¹·∂H/∂η_a)`. `(H_theta_fixed · v)_c` is the total directional derivative of `g_c`
along a fixed-effect direction `v`, treating `eta_hat` implicitly through
`u = Dη̂[v] = −H⁻¹·(Qηθ_fixed·v)` — issue #129 research question 2's own quantity, recovered here
as a byproduct rather than a separate call. Every second-order-and-above term this needs is exactly
one slot of the widened jet (module doc of `laplace_hessian_vector.rs` spells out every slot used).

## Validation (`crates/mantra-information/src/laplace_hessian_vector.rs::tests`)

Four checks, on the `two_compartment_iv_bolus` `GenericOde` fixture (`p=4`, `r=1`, `q=1`) unless
noted:

| Check | Result |
|---|---|
| Exact vs. exact: `operator.apply(v)` vs. dense `subject_laplace_implicit_function_theorem_closure`'s fixed-fixed block, at every standard-basis direction plus one mixed direction | max abs error < 1e-5 (relative) |
| Symmetry `uᵀHv == vᵀHu`, computed without ever assembling `H` | agree to 1e-6 relative |
| `to_explicit_matrix()` (the `MatrixFreeOperator` trait's own basis-vector reconstruction) vs. the dense closure | agree to 1e-5 relative |
| **Independent** finite-difference oracle: central-difference `subject_laplace_implicit_adjoint_gradient`'s fixed-effect sub-vector, **re-solving the conditional mode from scratch** at each perturbed `theta` (shares no derivative machinery with either the operator or the dense closure) | agree to 1e-2 relative (FD-appropriate gate) |
| Bitwise thread-count invariance (1 vs. 4 threads, 6-subject population) | exact equality |

All five pass. Full test names: `matches_dense_closure_fixed_fixed_block_at_every_standard_basis_direction`,
`satisfies_the_symmetry_identity_without_assembling_the_dense_matrix`,
`population_operator_to_explicit_matrix_matches_dense_closure`,
`matches_an_independent_finite_difference_reoptimization_oracle`,
`population_operator_is_bitwise_identical_across_thread_counts`.

## Cost analysis — the header finding

**This primitive does not achieve O(1)-in-`p` cost**, unlike issue #129 research question 2's
`(q+1)`-wide trick. The reason is structural, not an implementation gap:

- Q2's primitive computes a *contracted cross term* (`Qηθ_fixed·v`, a `q`-vector) — collapsing all
  `p` fixed-effect directions into **one** combined tangent from the moment of seeding is valid
  because the desired output never needs to be resolved back into `p` separate coordinates.
- A Hessian-vector product's *output* is itself `p`-indexed (one entry of `Hv` per fixed effect),
  so the seeding **cannot** collapse the `p` fixed-effect coordinates into a single tangent and
  still recover a `p`-length output vector — this jet keeps all `p` original coordinates *plus* one
  extra direction column, at dimension `p+q+1`.
- The ODE-level second-order sensitivity (`Tensor2`/`d2`, dense by construction —
  `mantra_model::tensor::Tensor2` carries no `Grading` at all, unlike `Tensor3`/`Tensor4`) is
  therefore carried through diffsol's augmented state at width `p+q+1` regardless of grading
  policy — an inherently `O((p+q)²)` cost, the *same order* the existing dense
  `ImplicitAdjoint`/`LaplaceGradientBackend` production gradient already pays (confirmed by its own
  scaling study, `validation/adjoint_laplace/README.md`).

What this jet **does** avoid is the dense closure's `Hessian`-graded (theta-degree ≤ 2) third- and
fourth-order tensor, which is what actually drives the "quartic-ish blowup" issue #129's own round
1/2 and research-question-2 benchmarks named (`validation/checkpointed_adjoint_spike/README.md`,
`validation/conditional_mode_directional_spike/README.md`): a `HessianVector`-graded (theta-degree
≤ 1) tensor is asymptotically smaller in `p` than a `Hessian`-graded one, even though both share the
same `O((p+q)²)` second-order ODE-augmentation floor. This primitive therefore genuinely improves
on the dense closure's worst-case scaling (bounded now by the shared second-order term, not by a
`p²`–`p⁴`-ish dense tensor), without reaching the theoretically optimal `O(1)`-per-direction cost a
genuine **forward-over-adjoint** construction would need — i.e. differentiating the checkpointed
discrete adjoint (`conditional_nll_adjoint_gradient`, issue #129 round 1) itself along `v`, rather
than seeding a direction into the forward jet. That is a materially larger, separate research effort
(the adjoint machinery would itself need to become a dual-number-valued or otherwise
directionally-differentiable solve) and is named here as the natural next round, not attempted.

No benchmark numbers are published this round (a follow-up should measure actual wall-clock
crossover against the dense closure and the plain adjoint gradient, per the decision gate below);
the cost-scaling argument above is structural/asymptotic, verifiable directly from the shared
`p+q`-wide second-order augmentation both paths carry.

## Decision gate

- **Exact vs. approximate guarantees**: exact (forward-mode AD throughout); the finite-difference
  check above is an independent oracle only, never the production path.
- **Lowest derivative order/operator actions actually required**: a fourth-order jet at
  `HessianVector` grading (theta-degree ≤ 1), one per requested direction — lower tensor cost than
  the dense closure's theta-degree-≤2 fourth-order tensor, but not lower than the shared
  second-order ODE augmentation both share.
- **Memory/runtime crossover against the existing closure**: not yet measured (follow-up).
- **What stays dense**: the `q×q` eta-eta Hessian `H` and its Cholesky factor (small, `q` is never
  hyperdimensional by design); the Omega/residual blocks (small, closed-form-adjacent, composed
  from the existing dense closure rather than re-derived here).

## Follow-ups (not opened as separate issues — commented on #129 instead, per this repo's issue-
## filing-granularity convention)

1. Extend the operator to the residual and Omega sub-blocks (needs new closed-form
   eta-Omega third-order derivatives beyond `eta_prior_omega_natural_derivatives`/`_hessian`) so it
   can be a full drop-in `HessianAction` for `fit_rtr_with_hessian_action`.
2. A genuine forward-over-adjoint construction, to close the O(1)-per-direction gap identified
   above.
3. Wall-clock/peak-memory benchmarks against the dense closure and the plain adjoint gradient,
   across a fixed-effect-count sweep, mirroring `validation/conditional_mode_directional_spike/`'s
   own dimension-sweep benchmark table.
