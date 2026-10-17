# Exact matrix-free Laplace Hessian-vector product (issue #129, research questions 3-5)

## Questions

Issue #129 (checkpointed adjoints and Hessian-vector products for matrix-free fitting) poses three
research questions this study answers:

- **RQ3.** An exact `v ↦ H v` on the profiled `LaplaceContinuous` population objective, so a
  Krylov trust-region solver (RTR's Steihaug-Toint tCG) can operate without assembling the full
  population Hessian; and which second-order adjoint / forward-over-adjoint formulation best
  matches the existing derivative semantics.
- **RQ4.** For small eta dimension, keep the directional trace of the eta-eta Laplace Hessian block
  exact, `D log det(Hηη)[v] = tr(Hηη⁻¹ · D Hηη[v])`, and investigate stochastic Lanczos quadrature
  or trace estimators only if eta dimension itself becomes large, kept explicitly separate from
  exact evidence.
- **RQ5.** Document that a complete observed Hessian or covariance matrix is intrinsically quadratic
  in population-parameter count, and that a hyperdimensional API may need selected blocks,
  projections, solves, or an operator form rather than a dense matrix.

RQ1 is `validation/checkpointed_adjoint_spike/`; RQ2 is
`validation/conditional_mode_directional_spike/`.

## Decision and status

- **RQ3: exact operator shipped; not O(1) in `p`.** `SubjectLaplaceHessianVectorOperator` /
  `PopulationLaplaceHessianVectorOperator` (`mantra-information`) give the exact fixed-effect-block
  action of the observed `laplace_nll` population Hessian via one directional fourth-order jet per
  `apply()`. Construction costs the same as the plain adjoint gradient; one `apply` grows far more
  slowly with `p` than the dense closure but is bounded below by the `O((p+q)²)` second-order ODE
  augmentation the dense path also pays. The O(1)-per-direction cost needs a forward-over-adjoint
  construction, which is not attempted.
- **RQ4: resolved, exact, zero extra jet cost.** `apply_with_logdet_directional_trace` returns
  `D log det(H)[v]` alongside `Hv` from the same jet; no stochastic path is needed or attempted.
- **RQ5: resolved; the matrix-free path does not avoid dense assembly for uncertainty.**
  `matrix_free_conjugate_gradient_solve` and `FixedEffectSchurComplementOperator` are exact, but the
  Schur complement reads its nuisance cross block from the mandatory dense joint closure, so
  matrix-free fixed-effect uncertainty is always at least as expensive as the dense closure.
  Fixed-effect uncertainty stays on the dense joint closure (`mantra_fit::uncertainty`).
- **Later work on this operator, all closed:** issue #153 extends it to the full joint
  `[fixed; residual; omega]` coordinate (`apply_joint`, `HessianVectorScope::JointRtrOrder`; see
  `validation/laplace_joint_hessian_vector_spike/README.md`); issue #152 wires a matrix-free
  `RtrHessianAction` into `fit_rtr`, selected from `policy.laplace_gradient_backend`; issue #166
  consolidates the RTR Hessian-action abstraction into `mantra_manifolds::MatrixFreeOperator`.
- **Open, recorded on #129 rather than as separate issues** (the repository's issue-filing
  convention): a forward-over-adjoint construction; a wider `n_states`/`n_eta` sweep and an
  `n_fixed=24`+ peak-memory reading; a nuisance-direction Hessian-vector primitive; a block or
  incomplete-Cholesky preconditioner for correlated fixed-effect blocks. See
  [Open items](#open-items).

## RQ3: the fixed-effect Hessian-vector operator

### What is built

1. **A directional (Hessian-vector-product) fourth-order jet, for every structural kernel.**
   `GradingPolicy::HessianVector` (retains at most one *theta*-typed index at both order 3 **and**
   order 4, the adjoint-gradient path's cap extended one order) plus one trailing **eta-typed**
   direction column `t`, seeded as `x_j(theta_j + t·v_j)` for each fixed effect `j`. Every mixed
   partial along `t` is then exactly the ordinary mixed partial contracted against `v`, proved once
   (`mantra_model::HigherOrderDual::seeded_coordinate_through_order`'s doc comment) and reused by
   every kernel: `OneCompartmentLinear`, `MammillaryLinear`, `OneCompartmentMichaelisMenten`,
   `OneCompartmentZeroOrderElimination`, `TransitAbsorptionLinear`, `MatrixExponential`, and
   `GenericOde`. Production entry point: `mantra_engine::conditional_nll_joint_hessian_vector_jet`.
2. **`SubjectLaplaceHessianVectorOperator` / `PopulationLaplaceHessianVectorOperator`**
   (`mantra-information`), implementing `MatrixFreeOperator`: the exact action of the fixed-effect
   block of the observed `laplace_nll` population Hessian, via one directional jet per `apply()`.
3. **A Hessian-action abstraction for RTR**, with a dense implementation (`DenseHessianAction`,
   `crates/mantra-fit/src/rtr.rs`) bit-for-bit identical to the prior dense loop (every
   `steihaug_toint_tcg`/`curvature_disagreement_ratio` reference-match test passes unmodified with
   its `h_euc` fixture wrapped in it). It is now an implementation of
   `mantra_manifolds::MatrixFreeOperator` (#166), beside `RtrHessianAction` (#152).

### Scope: fixed-effect block

`SubjectLaplaceHessianVectorOperator::apply` takes and returns a vector of length `p` (estimated
fixed effects only), the restriction `mantra-information`'s `MatrixFreeObservedHessian`/
`subject_laplace_hessian` (`matrix_free.rs`) draw for this family of curvature operators, and the
one RQ2's primitive (`conditional_nll_eta_theta_fixed_cross_directional`) chose, for the same
reason: residual parameters and Omega are small, closed-form-adjacent blocks by design (AGENTS.md:
"which small-dimensional dense operations should deliberately remain dense"), never the
hyperdimensional axis. RTR's trust-region subproblem is posed over the *full* joint
`[fixed; omega; residual]` coordinate, so `apply` alone is not a drop-in RTR Hessian action;
issue #153's `apply_joint` covers the joint coordinate at no extra ODE cost, with `apply`
unchanged.

### Derivation

Write the per-subject adjoint gradient (`SubjectLaplaceAdjointGradient`,
`population_conditional_nll_closure.rs`) as

```text
g_c = Q_c + 0.5·tr(H⁻¹·Hθ_c) − λ·Qηc
```

where `H` is the eta-eta block of the joint Hessian at `eta_hat`, `Hθ_c = ∂H/∂θ_c`,
`Qηc = ∂²Q/∂η∂θ_c`, and `λ = H⁻¹·φ` solves the adjoint equation against
`φ_a = 0.5·tr(H⁻¹·∂H/∂η_a)`. `(H_theta_fixed · v)_c` is the total directional derivative of `g_c`
along a fixed-effect direction `v`, treating `eta_hat` implicitly through
`u = Dη̂[v] = −H⁻¹·(Qηθ_fixed·v)` (RQ2's quantity, recovered here as a byproduct rather than a
separate call). Every second-order-and-above term this needs is exactly one slot of the widened
jet (the module doc of `laplace_hessian_vector.rs` lists every slot used).

### Validation (`crates/mantra-information/src/laplace_hessian_vector.rs::tests`)

On the `two_compartment_iv_bolus` `GenericOde` fixture (`p=4`, `r=1`, `q=1`) unless noted:

| Check | Result |
|---|---|
| Exact vs. exact: `operator.apply(v)` vs. dense `subject_laplace_implicit_function_theorem_closure`'s fixed-fixed block, at every standard-basis direction plus one mixed direction | max abs error < 1e-5 (relative) |
| Symmetry `uᵀHv == vᵀHu`, computed without ever assembling `H` | agree to 1e-6 relative |
| `to_explicit_matrix()` (the `MatrixFreeOperator` trait's basis-vector reconstruction) vs. the dense closure | agree to 1e-5 relative |
| **Independent** finite-difference oracle: central-difference `subject_laplace_implicit_adjoint_gradient`'s fixed-effect sub-vector, **re-solving the conditional mode from scratch** at each perturbed `theta` (shares no derivative machinery with either the operator or the dense closure) | agree to 1e-2 relative (FD-appropriate gate) |
| Bitwise thread-count invariance (1 vs. 4 threads, 6-subject population) | exact equality |

All five pass: `matches_dense_closure_fixed_fixed_block_at_every_standard_basis_direction`,
`satisfies_the_symmetry_identity_without_assembling_the_dense_matrix`,
`population_operator_to_explicit_matrix_matches_dense_closure`,
`matches_an_independent_finite_difference_reoptimization_oracle`,
`population_operator_is_bitwise_identical_across_thread_counts`.

### Benchmark: wall time and peak memory

`crates/mantra-fit/examples/laplace_hessian_vector_benchmark.rs`, on the
`support::synthetic_generic_ode` chain fixture and the `n_fixed` axis
`checkpointed_adjoint_benchmark.rs` sweeps (`n_states=3`, `n_eta=1`), comparing four quantities per
point: the dense closure, the plain adjoint gradient, the operator's construction (`new`), and one
`apply()` call.

**Wall time:**

<!-- rq3-wall-time:start -->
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
<!-- rq3-wall-time:end -->

Full data: `reports/laplace_hessian_vector_benchmark.json`.

<!-- rq3-findings:start -->
1. **`operator new` tracks the plain adjoint gradient at every dimension** (`new` / adjoint gradient between 0.99 and 1.04; 102.0 ms vs. 102.9 ms at `n_fixed=24`), as expected,
   since both call the *same* `conditional_nll_joint_third_order_derivatives(.., GradingPolicy::Gradient, ..)` jet: the
   operator's construction cost is no worse than the shipped adjoint-gradient backend.
2. **The dense closure's cost grows far more steeply than either.** From `n_fixed=2` to `24` (12x),
   the dense closure grows ~496x (23.4 ms → 11.6 **seconds**), `operator apply` ~31x
   (22.7 ms → 704 ms) and the adjoint gradient ~8.8x: the "quartic-ish blowup vs. a much shallower
   one" pattern every #128/#129 study measures for this theta-degree-≤2-vs-≤1 distinction.
3. **`crossover_directions` grows with `n_fixed`, which favors the operator at practical scale.**
   It answers "how many directions can I afford before the dense closure's flat cost wins": at
   `n_fixed=24`, ~16 directions, inside a typical Steihaug-Toint tCG iteration budget
   for a well-conditioned trust-region subproblem, at a dimension where the dense closure alone
   costs 11.6 seconds *per subject per outer iterate*. At `n_fixed=2` the crossover is below 1 direction (0.50): the dense closure is cheap enough to reuse there, where the operator's cost profile matters least.
<!-- rq3-findings:end -->

**Peak memory** (`--features memory-benchmark`, `n_fixed ∈ {4, 8, 12}`; `n_fixed=24` is excluded,
following `adjoint_gradient_backend_scaling_round2.rs`'s tier cut, for the reason in the
benchmark's module doc):

<!-- rq3-memory:start -->
| `n_fixed` | dense peak incremental | operator `new` peak incremental | operator `apply` peak incremental |
|---:|---:|---:|---:|
| 4 | 3.60 MB | 80.1 KB | 163.3 KB |
| 8 | 3.09 MB | 172.1 KB | 323.7 KB |
| 12 | 12.28 MB | 353.3 KB | 564.3 KB |
<!-- rq3-memory:end -->

Full data: `reports/laplace_hessian_vector_benchmark_memory.json`. **Caveat**: the three
operations run back to back in one process, and `mantra-model`'s thread-local `Tensor3`/`Tensor4`
retained-index caches (`tensor.rs`'s `ORDER3_CACHE`/`ORDER4_CACHE`, intentional per-thread
last-slot caches) are not deallocated between measurements, so each point's *baseline* (subtracted
before reporting `peak_incremental_bytes`) already reflects the previous operation's cache growth.
The **within-point** comparison (dense vs. `new` vs. `apply`, measured in immediate succession) is
unaffected, since each reading nets out whatever was live when that operation started, but the
numbers are not a clean absolute-memory reading for the whole process.

<!-- rq3-memory-ratio:start -->
The dense closure's peak allocation is 6.2-14.8x the operator's `new`+`apply` combined (14.8x at `n_fixed=4`, 6.2x at `n_fixed=8`, 13.4x at `n_fixed=12`) and 18.0-44.9x `new` alone, corroborating the theta-degree-≤2-vs-≤1 tensor-size story directly (not just via wall time).
<!-- rq3-memory-ratio:end -->

### Cost analysis: not O(1) in `p`

**This primitive does not achieve O(1)-in-`p` cost**, unlike RQ2's `(q+1)`-wide construction. The
reason is structural, not an implementation gap:

- RQ2's primitive computes a *contracted cross term* (`Qηθ_fixed·v`, a `q`-vector): collapsing all
  `p` fixed-effect directions into **one** combined tangent from the moment of seeding is valid
  because the output never needs to be resolved back into `p` separate coordinates.
- A Hessian-vector product's *output* is itself `p`-indexed (one entry of `Hv` per fixed effect),
  so the seeding **cannot** collapse the `p` fixed-effect coordinates into a single tangent and
  still recover a `p`-length output: this jet keeps all `p` original coordinates *plus* one extra
  direction column, at dimension `p+q+1`.
- The ODE-level second-order sensitivity (`Tensor2`/`d2`, dense by construction:
  `mantra_model::tensor::Tensor2` carries no `Grading`, unlike `Tensor3`/`Tensor4`) is therefore
  carried through diffsol's augmented state at width `p+q+1` regardless of grading policy, an
  inherently `O((p+q)²)` cost, the *same order* the dense `ImplicitAdjoint`/`LaplaceGradientBackend`
  production gradient pays (its scaling study, `validation/adjoint_laplace/README.md`).

What this jet **does** avoid is the dense closure's `Hessian`-graded (theta-degree ≤ 2) third- and
fourth-order tensor, which drives the "quartic-ish blowup" the RQ1 and RQ2 benchmarks name
(`validation/checkpointed_adjoint_spike/README.md`,
`validation/conditional_mode_directional_spike/README.md`): a `HessianVector`-graded
(theta-degree ≤ 1) tensor is asymptotically smaller in `p` than a `Hessian`-graded one, although
both share the same `O((p+q)²)` second-order ODE-augmentation floor. The operator improves on the
dense closure's worst-case scaling (bounded by the shared second-order term, not by a
`p²`–`p⁴`-ish dense tensor) without reaching the `O(1)`-per-direction cost a genuine
**forward-over-adjoint** construction would need: differentiating the checkpointed discrete
adjoint (`conditional_nll_adjoint_gradient`, RQ1) itself along `v`, rather than seeding a direction
into the forward jet. That is a materially larger, separate research effort (the adjoint machinery
would itself need to become a dual-number-valued or otherwise directionally differentiable solve).
The benchmark bears out the argument: `operator new` tracks the plain adjoint gradient, while
`operator apply` grows far more slowly than the dense closure but not as flatly as the adjoint
gradient.

### Decision gate

- **Exact vs. approximate guarantees**: exact (forward-mode AD throughout); the finite-difference
  check is an independent oracle only, never the production path.
- **Lowest derivative order/operator actions required**: a fourth-order jet at `HessianVector`
  grading (theta-degree ≤ 1), one per requested direction: lower tensor cost than the dense
  closure's theta-degree-≤2 fourth-order tensor, but not lower than the second-order ODE
  augmentation both share.
- **Memory/runtime crossover against the existing closure**: measured above, as
  `crossover_directions` in the wall-time table and as the dense-to-operator peak-allocation ratio
  under the memory table.
- **What stays dense**: the `q×q` eta-eta Hessian `H` and its Cholesky factor (small; `q` is never
  hyperdimensional by design); the Omega/residual blocks (small, closed-form-adjacent, composed from
  the dense closure rather than re-derived here, until #153's joint extension).

## RQ4: exact log-determinant directional trace

### What is built

The trace is a byproduct of the RQ3 operator: `apply_action` (the shared body behind
`apply`/`apply_with_logdet_directional_trace`) assembles `y = H⁻¹ · D_v[H]`
(`laplace_hessian_vector.rs`, used internally for the RQ3 adjoint correction terms).
`D log det(H)[v]` is exactly `trace(&y)`: one O(q) diagonal sum on an already-materialized `q×q`
matrix, at zero extra jet cost. No new derivative machinery and no stochastic/approximate path:
`q` is small by design throughout this operator family (`h_inverse` is a fully materialized dense
inverse, never a factorization-only representation), so the issue's escape hatch (Lanczos/trace
estimators) is out of scope.

Public surface: `SubjectLaplaceHessianVectorOperator::apply_with_logdet_directional_trace` and
`PopulationLaplaceHessianVectorOperator::apply_with_logdet_directional_trace`, each returning both
the Hessian-vector product (`hvp`, bit-identical to `apply()`'s output) and
`log_determinant_directional_trace: f64` from one shared jet evaluation, so a caller wanting both
never pays for the augmented ODE solve twice. `apply()`/`MatrixFreeOperator::apply` are thin
wrappers over the same computation, so there is exactly one place per level (subject, population)
where the sum is assembled.

### Validation (`crates/mantra-information/src/laplace_hessian_vector.rs::tests`)

Same `two_compartment_iv_bolus` fixture as RQ3:

| Check | Result |
|---|---|
| Refactor-safety: `apply_with_logdet_directional_trace(v).hvp` bit-equals `apply(v)`, at every standard-basis direction plus one mixed direction | exact equality |
| Linearity in the direction (`D_v[H]` is linear in `v` by construction — no `v`-`v` term in its assembly) | agree to 1e-6 relative |
| **Independent** finite-difference oracle: central-difference `mantra_engine::evaluate_subject_seeded(..).hessian_log_determinant` — a *second-order-only* code path (`conditional_nll_gradient_hessian_internal`/`simulate_subject_with_second_order_sensitivities`) that never touches the third/fourth-order jet family this operator uses, re-solving the conditional mode from scratch (no seed reuse) at each perturbed `theta` | agree to 1e-2 relative (FD-appropriate gate) |
| Bitwise thread-count invariance (1 vs. 4 threads, 6-subject population), both the `hvp` vector and the scalar | exact equality |
| Single-subject population's `apply_with_logdet_directional_trace` matches the subject-level operator's own result directly | exact equality |

All five pass: `apply_with_logdet_directional_trace_matches_apply_for_the_hvp_component`,
`logdet_directional_trace_is_linear_in_the_direction`,
`logdet_directional_trace_matches_an_independent_finite_difference_reoptimization_oracle`,
`population_logdet_directional_trace_is_bitwise_identical_across_thread_counts`,
`population_logdet_directional_trace_of_a_single_subject_population_matches_the_subject_level_value`.
The five RQ3 tests pass unmodified (`apply`'s numeric output is bit-identical across the refactor).

The FD oracle here is **more independent** than RQ3's (which reuses
`subject_laplace_implicit_adjoint_gradient`, part of the same third-order-jet family the operator
uses): `hessian_log_determinant` is a second-order-only quantity from a separate code path that
assembles the same `Hηη = eta-eta Hessian + Omega⁻¹`.

### Cost and decision gate

No benchmark is run: the marginal cost is a single O(q) diagonal sum over the already-materialized
`y`, dwarfed by the O((p+q)²) augmented-ODE jet solve `apply_action` already pays, the same cost
`apply()` pays. There is no new crossover to measure.

- **Exact vs. approximate guarantees**: exact; no stochastic/Lanczos path attempted or needed.
- **Lowest derivative order/operator actions required**: nothing beyond RQ3's jet.
- **Memory/runtime crossover**: not applicable (O(q) on an already-materialized matrix).
- **What stays dense**: as in RQ3, the `q×q` `Hηη` and its Cholesky factor/inverse.

## RQ5: the uncertainty boundary

### What is built

Two tested primitives in `crates/mantra-information/src/laplace_hessian_vector.rs`:

- `matrix_free_conjugate_gradient_solve`: a (P)CG solve against any `MatrixFreeOperator`, for
  recovering selected entries of a symmetric-positive-definite operator's inverse without
  assembling it densely. It accepts an optional Jacobi (diagonal) preconditioner and an optional
  trust-region radius.
- `FixedEffectSchurComplementOperator`: composes the RQ3 operator with the small residual/Omega
  ("nuisance") block into the *exact* Schur-complement action
  `S·v = H_ff·v − H_fn·H_nn⁻¹·(H_nf·v)`. `S⁻¹`, not `H_ff⁻¹`, is the correct marginal curvature for
  fixed effects in the full joint `[fixed; residual; omega_log_cholesky]` Hessian, the quantity
  `mantra-fit`'s uncertainty path needs, so a caller after fixed-effect standard errors cannot use
  the RQ3 operator alone (as its module doc anticipates: "composing with the residual/Omega
  blocks... is left to the caller").

Both are exact: no stochastic/Lanczos trace estimator, no low-rank shortcut.

**The trust-region radius is a numerical-safety requirement for this operator, not a tuning
knob.** Unlike a dense matrix-vector product, `apply()` is a nonlinear-ODE-based Hessian-vector
evaluation. Plain and Jacobi-preconditioned CG both drive intermediate search directions to
extreme magnitudes on a realistically correlated fixed-effect block before converging: harmless
for an abstract linear solve, but able to hand `apply()` an aphysical direction large enough to
collapse the ODE integrator outright (`OdeSolverFailure::MinimumStepSizeReached`). The
`two_compartment_iv_bolus` fixture's fixed-effect block (`p=4`) is such a block: two of its
parameters (inter-compartmental clearance and peripheral volume, indices 1 and 2) are nearly
collinear, a structural near-non-identifiability and not a data-density problem. Plain CG on it
drove an intermediate iterate far past the true solution's magnitude before crashing the ODE
solver, and a Jacobi preconditioner alone still crashed it (the probes behind this are recorded
under [History](#history); no harness keeps them); only bounding the trust region (following `mantra-fit`'s
`steihaug_toint_tcg` boundary-intersection formula in `rtr.rs`) keeps every intermediate direction
at a physically sane scale.

### Validation (`crates/mantra-information/src/laplace_hessian_vector.rs::tests`)

| Check | Result |
|---|---|
| `matrix_free_conjugate_gradient_solve` vs. direct dense Cholesky, on a hand-built 3×3 SPD system (independent of any Laplace machinery) | exact to 1e-8 |
| `FixedEffectSchurComplementOperator` satisfies the symmetry identity `uᵀSv == vᵀSu` without assembling `S` | agree to 1e-6 relative |
| `matrix_free_conjugate_gradient_solve` against the Schur-complement operator recovers `S⁻¹`'s diagonal, matched against an independently, fully-densely-assembled Schur complement's own Cholesky-based inverse | agree to 1e-4 relative, every fixed-effect index |

Tests: `conjugate_gradient_solve_matches_dense_cholesky_on_a_hand_built_spd_system`,
`schur_complement_satisfies_the_symmetry_identity`,
`conjugate_gradient_against_schur_complement_matches_dense_joint_inverse_diagonal`.

The third check uses a minimal one-fixed-effect `generic_ode` fixture
(`well_identified_one_compartment_model`, `p=1`) rather than `generic_ode_fixture`'s
two-compartment model: it proves the Schur-complement/CG *composition* exact, which needs a
well-conditioned system to show cleanly, and is a separate claim from the correlated-block
numerical-safety finding above (measured without running CG to convergence, since a dense-vs-
operator column comparison does not need a well-conditioned system; only Cholesky-factoring the
*dense reference* does). Both `well_identified_one_compartment_model` and the correlated
two-compartment fixture are confirmed positive definite before use. Both fixtures' data are
self-consistent (the model's noiseless prediction at a small nonzero per-subject eta, plus a small
deterministic perturbation): an arbitrary dataset's observed Hessian, or even its Schur
complement, is not guaranteed positive definite away from a genuine mode. The module's
`six_subject_population` fixture (hand-picked observation values, fine for the bitwise and
exact-vs-dense checks, which never invert a joint Hessian) gives a full joint Hessian, and even a
Schur complement, that is *not* PD at either model's default parameters.

### Benchmark

`crates/mantra-fit/examples/laplace_hessian_vector_uncertainty_boundary.rs` sweeps `n_fixed` on the
same `synthetic_chain` axis (`n_states=3`, `n_eta=1`), timing
`FixedEffectSchurComplementOperator::new`'s setup cost and one `apply()` call against the mandatory
dense joint closure (`population_laplace_nll_implicit_function_theorem_closure`) both are built
from. It never runs CG to convergence, so it does not need the fixture's (by design, perfectly
confounded) decoy fixed effects to be well identified. Full data:
`reports/laplace_hessian_vector_uncertainty_boundary.json`.

<!-- rq5-wall-time:start -->
| `n_fixed` | dense closure (ms) | operator `new` (ms) | schur setup (ms) | schur `apply` (ms) | extra / dense |
|---|---|---|---|---|---|
| 2 | 36.5 | 12.7 | 0.0003 | 40.5 | 1.109 |
| 4 | 82.1 | 17.1 | 0.0003 | 88.0 | 1.071 |
| 6 | 173.2 | 23.6 | 0.0004 | 141.8 | 0.819 |
| 9 | 444.6 | 36.5 | 0.0004 | 248.8 | 0.560 |
| 12 | 1061.3 | 52.7 | 0.0005 | 390.5 | 0.368 |
| 16 | 2835.5 | 80.8 | 0.0005 | 643.3 | 0.227 |
| 20 | 6961.5 | 118.7 | 0.0005 | 909.1 | 0.131 |
| 24 | 16886.6 | 168.1 | 0.0006 | 1343.3 | 0.080 |
<!-- rq5-wall-time:end -->

<!-- rq5-extra-cost:start -->
`schur setup` is negligible at every scale (at most 8e-06 of the dense closure; it reads the dense closure's small nuisance rows:
`O(p·m)` dense arithmetic plus one `m×m` Cholesky factorization, `m` fixed at 2 throughout).
`extra / dense`, `(schur setup + one schur apply) / dense closure`, is the fraction the *first* CG
iteration adds on top of the mandatory dense closure; it falls from ~111% at `n_fixed=2` to ~8% at
`n_fixed=24`, mirroring RQ3's finding that this operator's per-direction cost grows far more slowly
than the dense closure's.
<!-- rq5-extra-cost:end -->

### Cost analysis: dense assembly is not avoided

`FixedEffectSchurComplementOperator::new` takes the dense joint closure's output
(`hessian_decomp.information.values`) as an input, to read `H_fn` (the `p×m` fixed/nuisance cross
block) and `H_nn` (the `m×m` nuisance block). There is no cheaper, `p`-independent route to those
cross terms: it would need a nuisance-direction analogue of RQ2's
`mantra_engine::conditional_nll_eta_theta_fixed_cross_directional` (which accepts only
fixed-effect directions). The realistic total cost of matrix-free fixed-effect uncertainty
recovery is therefore

```text
dense_closure_construction (mandatory)  +  schur_setup  +  k · iterations · apply_cost
```

which is **always at least as expensive as the dense closure alone**, for any number of selected
quantities `k`. The falling `extra / dense` column says the *marginal* cost of each CG iteration
shrinks relative to the dense cost as `p` grows (useful if the dense closure must be computed
anyway), but it is never a reason on its own to prefer the matrix-free path for uncertainty.

### Decision gate

- **Exact vs. approximate guarantees**: exact. The trust-region radius trades exactness for
  numerical safety only when it binds, a disclosed, measured trade-off, not a silent approximation.
- **Lowest derivative order/operator actions required**: nothing beyond RQ3's jet;
  `FixedEffectSchurComplementOperator` composes the RQ3 operator with plain dense arithmetic on the
  small nuisance block.
- **Memory/runtime crossover against the existing closure**: none in the matrix-free path's favor.
  The measured crossover (schur setup+apply as a *fraction* of the mandatory dense cost) shrinks
  with `p`, but the dense cost is never avoided.
- **What stays dense**: fixed-effect uncertainty/covariance stays on the dense joint closure
  (`mantra_fit::uncertainty`) as the right default. The operator's demonstrated value is
  optimization-time curvature actions (matrix-free RTR/Newton-CG steps, where a trust region is the
  natural safeguard and already part of the algorithm), not standalone post-fit inference.

The boundary: with these primitives, a hyperdimensional uncertainty API needs the dense joint
closure's nuisance cross block as an input, so it cannot yet be purely "selected blocks,
projections, solves, or operator form"; promoting it to that needs the nuisance-direction
primitive below first.

## Open items

Recorded on #129 rather than filed as separate issues:

1. A **forward-over-adjoint** construction, to close the O(1)-per-direction gap (RQ3 cost analysis).
2. A wider `n_states`/`n_eta` sweep (the RQ3 benchmark holds both at 3/1, following
   `checkpointed_adjoint_benchmark.rs`'s axis), and an `n_fixed=24`+ peak-memory reading via a
   lighter-weight instrumentation approach than the global-allocator wrapper (e.g. out-of-process
   RSS sampling), following `adjoint_gradient_backend_scaling_round2.rs`'s precedent for the same
   tradeoff.
3. A **nuisance-direction Hessian-vector primitive** (`H_fn·v` / `H_nf·v` for a nuisance-typed
   `v`), which would let `FixedEffectSchurComplementOperator::new` skip the dense closure and give
   the matrix-free path a real cost advantage for uncertainty.
4. A **block or incomplete-Cholesky preconditioner** for the correlated-pair case (Jacobi alone is
   insufficient), which would reduce reliance on the trust-region fallback, at the cost of its own
   setup complexity.

## Regenerating

The correctness checks are ordinary unit tests in `mantra-information`'s `laplace_hessian_vector`
module (part of `cargo test --workspace`, hence `just check`):

```sh
cargo test -p mantra-information laplace_hessian_vector
```

The benchmarks:

```sh
just laplace-hessian-vector-spike              # RQ3 wall time and peak memory
just laplace-hessian-vector-uncertainty-spike  # RQ5 Schur-complement cost
```

which run

```sh
cargo run --release -p mantra-fit --example laplace_hessian_vector_benchmark
cargo run --release -p mantra-fit --features memory-benchmark --example laplace_hessian_vector_benchmark
cargo run --release -p mantra-fit --example laplace_hessian_vector_uncertainty_boundary
```

On demand; not part of `just validation`.

## History

- 2026-09-12 (`5b10740a`): RQ3 operator, directional fourth-order jet for every kernel, and the
  dense RTR Hessian-action abstraction.
- 2026-09-12 (`19e97a75`): RQ3 wall-time and peak-memory benchmark.
- 2026-09-12 (`9d3d6352`): RQ4 exact log-determinant directional trace.
- 2026-09-12 (`9f52430c`): RQ5 CG solve and Schur-complement operator; uncertainty boundary
  documented; the last open #129 research question closed. The correlated-block observations in the
  RQ5 section came from probes with no kept harness: the Schur complement's correlation between
  the two nearly collinear parameters was close to one at a sparse schedule, a denser schedule, and
  the denser schedule at three times the subjects; plain CG's intermediate iterate was orders of
  magnitude past the solution before the ODE solver failed with `MinimumStepSizeReached`; a Jacobi
  preconditioner alone still failed. Nothing reproduces them from the tree; the code keeps the
  trust region that the observation required.
- 2026-09-12 (`bcfa9878`, #153): joint `[fixed; residual; omega]` extension, documented in
  `validation/laplace_joint_hessian_vector_spike/`. Matrix-free RTR wiring followed in #152 and the
  operator-trait consolidation in #166.
