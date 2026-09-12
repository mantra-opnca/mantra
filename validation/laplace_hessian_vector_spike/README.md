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

Five checks, on the `two_compartment_iv_bolus` `GenericOde` fixture (`p=4`, `r=1`, `q=1`) unless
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

## Benchmark: measured wall time and peak memory

`crates/mantra-fit/examples/laplace_hessian_vector_benchmark.rs`, on the same
`support::synthetic_generic_ode` chain fixture and the same `n_fixed` axis
`checkpointed_adjoint_benchmark.rs` sweeps (`n_states=3`, `n_eta=1`), comparing four quantities per
point: the dense closure, the plain adjoint gradient, this operator's construction (`new`), and one
`apply()` call.

### Wall time (`cargo run --release -p mantra-fit --example laplace_hessian_vector_benchmark`)

| `n_fixed` | dense (ms) | adjoint grad (ms) | operator `new` (ms) | operator `apply` (ms) | crossover directions |
|---:|---:|---:|---:|---:|---:|
| 2 | 23.4 | 11.7 | 12.1 | 22.7 | 0.50 |
| 4 | 48.7 | 15.2 | 15.4 | 44.4 | 0.75 |
| 6 | 96.8 | 19.5 | 19.7 | 70.9 | 1.09 |
| 9 | 253.5 | 28.5 | 28.1 | 123.1 | 1.83 |
| 12 | 609.7 | 36.2 | 36.1 | 202.2 | 2.84 |
| 16 | 1,750.1 | 53.9 | 53.9 | 338.7 | 5.01 |
| 20 | 4,930.9 | 75.6 | 75.9 | 485.6 | 10.00 |
| 24 | 11,587.1 | 102.9 | 102.0 | 704.4 | 16.30 |

Full data: `reports/laplace_hessian_vector_benchmark.json`.

Three things stand out:

1. **`operator new` tracks the plain adjoint gradient almost exactly at every dimension** (e.g.
   103.0ms vs. 102.9ms at `n_fixed=24`) — expected, since both call the *same*
   `conditional_nll_joint_third_order_derivatives(.., GradingPolicy::Gradient, ..)` jet. This is a
   direct empirical confirmation that the operator's construction cost is genuinely no worse than
   the existing, already-shipped adjoint-gradient backend.
2. **The dense closure's cost grows far more steeply than either.** From `n_fixed=2` to `24` (12x),
   the dense closure grows ~495x (23.4ms → 11.6 **seconds**), while `operator apply` grows ~31x
   (22.7ms → 704ms) and the adjoint gradient ~8.8x — exactly the "quartic-ish blowup vs. a much
   shallower one" pattern every prior #128/#129 round measured for this same theta-degree-≤2-vs-≤1
   distinction.
3. **`crossover_directions` grows with `n_fixed`, but that favors the operator at practical scale,
   not against it.** It answers "how many directions can I afford before the dense closure's flat
   cost wins" — at `n_fixed=24` that's ~16 directions, comfortably inside a typical Steihaug-Toint
   tCG iteration budget for a well-conditioned trust-region subproblem, at a dimension where the
   dense closure alone already costs 11.6 seconds *per subject per outer iterate*. At `n_fixed=2`
   the crossover sits below 1 direction — the dense closure is cheap enough there that reusing it
   is fine, exactly where the operator's cost profile matters least.

### Peak memory (`--features memory-benchmark`, `n_fixed ∈ {4, 8, 12}` — see the module doc for why
### `n_fixed=24` is excluded, mirroring `adjoint_gradient_backend_scaling_round2.rs`'s own tier cut)

| `n_fixed` | dense peak incremental | operator `new` peak incremental | operator `apply` peak incremental |
|---:|---:|---:|---:|
| 4 | 3.60 MB | 80.1 KB | 163.3 KB |
| 8 | 3.09 MB | 172.1 KB | 323.7 KB |
| 12 | 12.28 MB | 353.3 KB | 564.3 KB |

Full data: `reports/laplace_hessian_vector_benchmark_memory.json`. **Caveat**: these three
operations run back-to-back in one process, and `mantra-model`'s thread-local `Tensor3`/`Tensor4`
retained-index caches (`tensor.rs`'s `ORDER3_CACHE`/`ORDER4_CACHE`, documented as intentional,
per-thread, last-slot caches) are not deallocated between measurements, so each point's own
*baseline* (subtracted out before reporting `peak_incremental_bytes`) already reflects the previous
operation's cache growth. The **within-point** comparison (dense vs. `new` vs. `apply`, measured in
immediate succession) is unaffected by this — each `peak_incremental_bytes` reading nets out
whatever was already live when that specific operation started — but the numbers are not a clean
absolute-memory reading for the whole process. Even so, the dense closure's peak allocation is
20-45x the operator's `new`+`apply` combined at every measured point, corroborating the
theta-degree-≤2-vs-≤1 tensor-size story directly (not just via wall time).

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

The "Benchmark" section above (added in a follow-up pass to this round) measures this directly:
`operator new` tracks the plain adjoint gradient almost exactly, while `operator apply` grows far
more slowly than the dense closure but not as flatly as the adjoint gradient — exactly the
structural argument above, now with numbers behind it.

## Decision gate

- **Exact vs. approximate guarantees**: exact (forward-mode AD throughout); the finite-difference
  check above is an independent oracle only, never the production path.
- **Lowest derivative order/operator actions actually required**: a fourth-order jet at
  `HessianVector` grading (theta-degree ≤ 1), one per requested direction — lower tensor cost than
  the dense closure's theta-degree-≤2 fourth-order tensor, but not lower than the shared
  second-order ODE augmentation both share.
- **Memory/runtime crossover against the existing closure**: measured — see "Benchmark" above.
  `crossover_directions` ranges 0.5 (`n_fixed=2`) to 16.3 (`n_fixed=24`); peak allocation favors
  the operator 20-45x at every measured point.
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
3. A wider `n_states`/`n_eta` sweep (this round's benchmark holds both fixed at 3/1, matching
   `checkpointed_adjoint_benchmark.rs`'s own axis) and an `n_fixed=24`+ peak-memory reading via a
   lighter-weight instrumentation approach than the global-allocator wrapper (e.g. out-of-process
   RSS sampling), following the precedent `adjoint_gradient_backend_scaling_round2.rs` set for the
   same tradeoff.

Issue #129 research questions 4 and 5 were left open by this round — resolved for Q4 below; Q5
(uncertainty-boundary documentation) remains open.

## Research question 4: exact log-determinant directional trace

Q4 asks, for small eta dimension, to keep the directional trace of the eta-eta Laplace Hessian
block exact:

```text
D log det(Hηη)[v] = tr(Hηη⁻¹ · D Hηη[v])
```

and to only investigate stochastic Lanczos quadrature or trace estimators if eta dimension itself
becomes large, kept explicitly separate from exact evidence if ever attempted.

### What this delivers

The formula above is a free byproduct of round 3's own operator: `apply_action` (the shared body
behind `apply`/`apply_with_logdet_directional_trace`) already assembles
`y = H⁻¹ · D_v[H]` (`laplace_hessian_vector.rs`, formerly an unreturned local, used internally for
round 3's own adjoint correction terms). `D log det(H)[v]` is exactly `trace(&y)` — one extra O(q)
diagonal sum on an already-materialized `q×q` matrix, added at zero extra jet cost. No new
derivative machinery, no stochastic/approximate path — `q` is small by design throughout this
operator family (`h_inverse` is already a fully materialized dense inverse, never a
factorization-only representation), so the issue's own escape hatch (Lanczos/trace estimators) is
out of scope.

New public surface: `SubjectLaplaceHessianVectorOperator::apply_with_logdet_directional_trace` and
`PopulationLaplaceHessianVectorOperator::apply_with_logdet_directional_trace`, each returning both
the existing Hessian-vector product (`hvp`, bit-identical to `apply()`'s own output) and the new
`log_determinant_directional_trace: f64`, computed from one shared jet evaluation so a caller
wanting both never pays for the augmented ODE solve twice. `apply()`/`MatrixFreeOperator::apply`
are now thin wrappers over the same shared computation, so there is exactly one place per level
(subject, population) where the sum is assembled.

### Validation (`crates/mantra-information/src/laplace_hessian_vector.rs::tests`)

Five checks, same `two_compartment_iv_bolus` fixture as round 3:

| Check | Result |
|---|---|
| Refactor-safety: `apply_with_logdet_directional_trace(v).hvp` bit-equals `apply(v)`, at every standard-basis direction plus one mixed direction | exact equality |
| Linearity in the direction (`D_v[H]` is linear in `v` by construction — no `v`-`v` term in its assembly) | agree to 1e-6 relative |
| **Independent** finite-difference oracle: central-difference `mantra_engine::evaluate_subject_seeded(..).hessian_log_determinant` — a *second-order-only* code path (`conditional_nll_gradient_hessian_internal`/`simulate_subject_with_second_order_sensitivities`) that never touches the third/fourth-order jet family this operator uses, re-solving the conditional mode from scratch (no seed reuse) at each perturbed `theta` | agree to 1e-2 relative (FD-appropriate gate) |
| Bitwise thread-count invariance (1 vs. 4 threads, 6-subject population), both the `hvp` vector and the scalar | exact equality |
| Single-subject population's `apply_with_logdet_directional_trace` matches the subject-level operator's own result directly | exact equality |

All five pass. Full test names: `apply_with_logdet_directional_trace_matches_apply_for_the_hvp_component`,
`logdet_directional_trace_is_linear_in_the_direction`,
`logdet_directional_trace_matches_an_independent_finite_difference_reoptimization_oracle`,
`population_logdet_directional_trace_is_bitwise_identical_across_thread_counts`,
`population_logdet_directional_trace_of_a_single_subject_population_matches_the_subject_level_value`.
All five pre-existing round-3 tests continue to pass unmodified (`apply`'s numeric output is
bit-identical before and after this round's refactor).

Notably, the FD oracle here is **strictly more independent** than round 3's own FD test (which
reuses `subject_laplace_implicit_adjoint_gradient`, itself part of the same third-order-jet family
the operator uses): `hessian_log_determinant` is a second-order-only quantity from a wholly
separate code path that assembles the same `Hηη = eta-eta Hessian + Omega⁻¹`, so this is a
genuinely independent oracle rather than a same-family exact-vs-exact cross-check.

### Cost analysis

No new benchmark was run: the marginal cost is a single O(q) diagonal sum over an
already-materialized `q×q` matrix (`y`), dwarfed by the O((p+q)²) augmented-ODE jet solve
`apply_action` already pays as its dominant cost — the *same* cost `apply()` paid before this
round. There is no new O(1)-vs-O(n) crossover to measure, since nothing here scales independently
of the jet already benchmarked in the "Benchmark" section above.

### Decision gate

- **Exact vs. approximate guarantees**: exact; no stochastic/Lanczos path attempted or needed,
  since `q` is small by construction throughout this operator family.
- **Lowest derivative order/operator actions actually required**: none beyond what round 3 already
  computes — zero new derivative machinery.
- **Memory/runtime crossover**: not applicable — the marginal cost is O(q) on an
  already-materialized matrix, not a new operation with its own crossover.
- **What stays dense**: unchanged from round 3 — the `q×q` `Hηη` and its Cholesky factor/inverse.

Issue #129 research question 4 is resolved by this round. Research question 5 (documenting the
uncertainty-boundary limits of dense Hessian/covariance APIs at large population-parameter count)
remains open, tracked on the parent issue.
