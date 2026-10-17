# Issue #153: extending the matrix-free Laplace Hessian-vector product to the Omega and residual blocks

#152 needs an RTR `HessianAction` over the full joint `[fixed; omega; residual]` trust-region
coordinate. Issue #129 research question 3's `SubjectLaplaceHessianVectorOperator` covered only the
`p x p` fixed-effect block, and the only source of the nuisance and cross blocks was the dense joint
closure. That meant one `Hessian`-graded assembly per outer iterate, which is exactly what the
matrix-free operator exists to avoid. This study asks whether the matrix-free machinery itself
extends to those blocks.

<!-- header-finding:start -->
**Header finding: yes, exactly, at no extra ODE cost.** One joint Hessian-vector product over the
full `d = p + r + m` coordinate (`m = q(q+1)/2` Omega log-Cholesky coordinates) costs the same as
research question 3's fixed-block product: measured `apply_joint / apply` = 0.99–1.01 at every point of every sweep. No derivative assembly on the joint-coordinate
optimization path needs the dense closure anymore. The fixed-effect count `p` is the only dimension
that moves the crossover against dense assembly; `q` and `r` leave it flat.
<!-- header-finding:end -->

## What is built

1. **`SubjectLaplaceHessianVectorOperator::apply_joint` /
   `apply_joint_with_logdet_directional_trace`** (`crates/mantra-information/src/laplace_hessian_vector.rs`),
   extended in place. The action and output are in the crate's closure order
   `[fixed_log; residual_log; omega_log_cholesky]`, the same order
   `subject_laplace_implicit_function_theorem_closure` returns. `apply` keeps its `p`-dimensional
   contract, and its output is bit-identical to the leading `p` rows of `apply_joint`
   (tested). A new `new_with_precomputed` constructor lets the population build
   `OmegaPrecomputedDerivatives` once.
2. **`HessianVectorScope`** on `PopulationLaplaceHessianVectorOperator::new_with_scope`:
   - `FixedEffects`: the default, and `new`'s behavior.
   - `JointClosureOrder`.
   - `JointRtrOrder`: `[fixed; omega; residual]`, the permutation `rtr.rs`'s
     `full_gradient_and_hessian` applies to the dense closure. This is the scope #152 wires into
     `HessianAction`.
3. **`FixedEffectSchurComplementOperator::new_matrix_free`**: research question 5's Schur
   complement, with its `H_fn`/`H_nn` nuisance blocks read from `r + m` joint products instead of
   the dense closure. This is RQ5's own disclosed follow-up 1.
4. **`SyntheticResidual::PowerSumVariance(r)`** in `crates/mantra-fit/examples/support/synthetic_generic_ode.rs`.
   It is a typed custom normal likelihood with variance `V = Σ_i SIGMA_i² f^i`. It exists only so
   the residual count can be swept past the built-in likelihoods' `r ≤ 2`; it is a
   benchmark-design choice, not a realistic residual model.
5. **Benchmark** `crates/mantra-fit/examples/laplace_joint_hessian_vector_benchmark.rs`
   (`just laplace-joint-hessian-vector-spike`), with reports under `reports/`.

## Why Omega and residual are cheap (research questions 1–3)

The per-subject objective splits as `Q = D(η, θ_f, θ_r) + P(η, Ω)`. The only place Omega enters is
the eta prior `P = ½ηᵀΩ⁻¹η + ½ log det Ω`. The data term never depends on Omega, and the prior never
depends on fixed or residual parameters. So every mixed fixed/residual–Omega *partial* derivative
is exactly zero. This fact was already stated and relied on in
`population_conditional_nll_closure.rs`. The blocks couple only through the implicit mode
sensitivity `u = Dη̂[w] = −H⁻¹(Qηθ·w)`.

- **Residual (RQ2).** Residual parameters enter only through the likelihood, but they are *not*
  structurally simpler in the sense the issue hoped. They still couple through the conditional mode
  (`Qηθ_r ≠ 0` whenever the residual scale weights the eta-gradient). They turned out to be free for
  a different reason: `conditional_nll_joint_hessian_vector_jet` already accepted a
  `[fixed; residual]` direction and seeded the residual part into its trailing direction column
  `t`. RQ3's operator zero-padded that part and read only rows `c < p`. Residual rows read the same
  theta-degree-1 slots (`jet.d2[c][t]`, `jet.d3[[η,c,t]]`, `jet.d4[[η,η,c,t]]`) that
  `GradingPolicy::HessianVector` already retains. No new engine primitive was needed.
- **Omega (RQ1).** Every Omega quantity is closed form:
  - `Hθ_j = dΩ⁻¹_j`, constant in η and in every data-term coordinate.
  - `Qηj = dΩ⁻¹_j η̂`.
  - `D_w[Hθ_j] = Σ_e w_ω,e d²Ω⁻¹_je`.
  - `D_w[Qηj] = dΩ⁻¹_j u + Σ_e w_ω,e d²Ω⁻¹_je η̂`.
  - `D_w[Q_j] = Σ_e w_ω,e P_ωω[j][e] + u·Qηj`, where `P_ωω` is the prior's own `m x m`
    log-Cholesky-chart Hessian, cached per subject.

  The Omega direction contributes to the shared `D_w[H]` as `Σ_e w_ω,e dΩ⁻¹_e`, and the prior has
  no third eta derivative, so `D_w[φ]` is unchanged. None of this touches the ODE.
- **Cross terms (RQ3).** No pairwise primitive is needed. Every cross block falls out of the single
  total-derivative formula `D_w[g_c]`, because `u` carries each block's direction into every row.
  The module doc of `laplace_hessian_vector.rs` lists every term.

Per call, the cost is one augmented jet solve along `(w_f, w_r)`, at the same width RQ3 already
pays, plus `O((p+r) q³ + m² q²)` dense algebra.

<!-- pure-direction-cost:start -->
**What is not free.** A pure-Omega or pure-residual direction still pays a jet solve: the η-only and
theta-degree-1 slots come from the same jet. Measured cost is 0.74–0.90x of a mixed direction,
because the direction column is zero, not skipped. Caching those slots once per subject would need
an extra zero-direction `HessianVector` jet at construction. That costs roughly one apply, and
Krylov directions are generically mixed, so it would not pay back. It was not built.
<!-- pure-direction-cost:end -->

## Validation (`crates/mantra-information/src/laplace_hessian_vector.rs::tests`)

Two fixtures:

- `two_compartment_iv_bolus` (`generic_ode`, `p=4, r=1, q=1`).
- `one_compartment_oral` (analytical, `p=3`, `r=2` combined error, `q=3` with a correlated
  off-diagonal Omega, `m=6`). This one exercises the off-diagonal log-Cholesky coordinates,
  `d²Ω⁻¹`, and multiple residual directions.

| Check | Result |
|---|---|
| `apply_joint(e_i)` vs. **every** block of the dense closure (fixed, residual, Omega, all cross blocks), every basis direction plus a mixed direction | analytical: < 1e-10 relative; `generic_ode`: < 1e-5 relative (see below) |
| Symmetry `uᵀHw == wᵀHu` for directions mixing all three blocks | same per-fixture tolerances |
| `apply` bit-equals the leading `p` rows of `apply_joint` (and the logdet trace) | exact equality |
| **Independent FD re-solve oracle**: central-difference the full adjoint gradient along pure-residual, pure-Omega, and mixed directions, rebuilding the model via `with_residual_log_coordinates`/`with_omega(SpdPoint::from_coordinates)` and re-solving the mode at each point | < 1e-2 relative, both fixtures |
| **RQ5, logdet trace**: FD of `evaluate_subject_seeded(..).hessian_log_determinant` (second-order-only path) along the same three directions | < 1e-2 relative, both fixtures |
| Population `JointRtrOrder` / `JointClosureOrder` `to_explicit_matrix()` vs. the dense population closure, permuted exactly as `rtr.rs` permutes it | < 1e-5 relative |
| Bitwise thread-count invariance, joint scope (1 vs. 4 threads) | exact equality |
| `FixedEffectSchurComplementOperator::new_matrix_free` vs. the dense-closure-built one, plus the scope guard | < 1e-6 relative; joint-scoped operator rejected |

About the `generic_ode` tolerance: the adaptive solver integrates the directional jet and the dense
closure's augmentation on different step sequences, so the two agree to solver tolerance and not to
rounding; the asymmetry of the operator's own `H[i][j]` and `H[j][i]` that shows this is recorded
under [History](#history). The analytical fixture, with no such error source, is held to the tighter
tolerance in the table, and that is the check that pins the derivation. The benchmark re-asserts the mixed action against the dense closure
at every sweep point before timing it.

## Benchmark (research question 4)

<!-- setup:start -->
Setup: `cargo run --release -p mantra-fit --example laplace_joint_hessian_vector_benchmark`, single
subject, `n_states=3`, 5 repeats. Each axis is swept independently. Full data:
`reports/laplace_joint_hessian_vector_benchmark.json`.
<!-- setup:end -->

Column definitions:

- `crossover k` = `(dense − new) / apply_joint`. It is the number of joint products that fit in one
  dense closure's cost.
- `joint/fixed` = `apply_joint / apply`.
- `MF Schur / dense` = `(new + (r+m)·apply_joint) / dense`. It is the matrix-free Schur setup cost as
  a fraction of the dense closure.

### `p` axis (`q=1`, `r=1` additive)

<!-- p-axis:start -->
| `p` | `q` (`m`) | `r` | `d` | dense (ms) | `new` (ms) | `apply` fixed (ms) | `apply_joint` mixed (ms) | Ω-only (ms) | resid-only (ms) | crossover k | joint/fixed | MF Schur / dense |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 2 | 1 (1) | 1 | 4 | 23.2 | 12.0 | 24.4 | 24.7 | 18.2 | 18.2 | 0.45 | 1.01 | 2.64 |
| 4 | 1 (1) | 1 | 6 | 51.6 | 15.7 | 49.0 | 48.4 | 37.9 | 37.9 | 0.74 | 0.99 | 2.18 |
| 6 | 1 (1) | 1 | 8 | 104.5 | 20.3 | 77.6 | 77.9 | 64.7 | 64.9 | 1.08 | 1.00 | 1.69 |
| 9 | 1 (1) | 1 | 11 | 267.9 | 29.1 | 132.8 | 132.7 | 114.6 | 113.6 | 1.80 | 1.00 | 1.10 |
| 12 | 1 (1) | 1 | 14 | 643.2 | 37.6 | 219.9 | 220.1 | 178.6 | 178.1 | 2.75 | 1.00 | 0.74 |
| 16 | 1 (1) | 1 | 18 | 1,833.7 | 56.6 | 355.3 | 355.6 | 284.0 | 280.2 | 5.00 | 1.00 | 0.42 |
| 20 | 1 (1) | 1 | 22 | 5,193.3 | 76.5 | 508.1 | 511.4 | 420.4 | 420.7 | 10.01 | 1.01 | 0.21 |
| 24 | 1 (1) | 1 | 26 | 11,857.2 | 102.2 | 730.8 | 732.7 | 566.7 | 563.9 | 16.04 | 1.00 | 0.13 |
<!-- p-axis:end -->

This axis repeats RQ3's `n_fixed` sweep on the same fixture; compare its fixed-block `apply` column
with RQ3's
([RQ3 wall time](../laplace_hessian_vector_spike/README.md#benchmark-wall-time-and-peak-memory)).

### `q` axis (`p=8`, `r=1` additive)

<!-- q-axis:start -->
| `p` | `q` (`m`) | `r` | `d` | dense (ms) | `new` (ms) | `apply` fixed (ms) | `apply_joint` mixed (ms) | Ω-only (ms) | resid-only (ms) | crossover k | joint/fixed | MF Schur / dense |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 8 | 1 (1) | 1 | 10 | 191.6 | 24.8 | 112.0 | 113.5 | 93.5 | 93.9 | 1.47 | 1.01 | 1.31 |
| 8 | 2 (3) | 1 | 12 | 539.4 | 44.7 | 292.6 | 294.1 | 247.6 | 246.6 | 1.68 | 1.01 | 2.26 |
| 8 | 3 (6) | 1 | 15 | 1,070.6 | 77.3 | 605.5 | 604.7 | 511.2 | 508.1 | 1.64 | 1.00 | 4.03 |
| 8 | 4 (10) | 1 | 19 | 2,001.6 | 125.3 | 1,125.9 | 1,120.4 | 947.6 | 944.2 | 1.67 | 1.00 | 6.22 |
| 8 | 6 (21) | 1 | 30 | 4,961.7 | 294.7 | 2,896.5 | 2,882.2 | 2,536.7 | 2,541.2 | 1.62 | 1.00 | 12.84 |
<!-- q-axis:end -->

The synthetic chain's decoy etas are exchangeable (all multiplied, `ETA_0` included, into one
carrier), which is what this axis stresses in the conditional-mode search; the table is the run after
issue #154's `damped_newton_direction` fix (regression test
`damped_newton_converges_on_exchangeable_decoy_etas` in `crates/mantra-engine/src/ode.rs`; the
eta-eta spectrum at the mode is in
[`damped_newton_exchangeable_decoys_spike`](../damped_newton_exchangeable_decoys_spike/README.md)).
The dense closure and the matrix-free operator both carry a `converged` field (or
`unconverged_subjects` at the population level), so an unconverged mode is flagged rather than
silently trusted (`crates/mantra-information/src/population_conditional_nll_closure.rs`,
`laplace_hessian_vector.rs`).

### `r` axis (`p=8`, `q=1`, custom power-sum-variance likelihood)

<!-- r-axis:start -->
| `p` | `q` (`m`) | `r` | `d` | dense (ms) | `new` (ms) | `apply` fixed (ms) | `apply_joint` mixed (ms) | Ω-only (ms) | resid-only (ms) | crossover k | joint/fixed | MF Schur / dense |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 8 | 1 (1) | 1 | 10 | 199.0 | 27.6 | 119.1 | 119.1 | 98.9 | 99.5 | 1.44 | 1.00 | 1.34 |
| 8 | 1 (1) | 2 | 11 | 230.4 | 27.5 | 133.5 | 133.6 | 118.6 | 119.6 | 1.52 | 1.00 | 1.86 |
| 8 | 1 (1) | 4 | 13 | 344.4 | 33.7 | 227.7 | 227.0 | 188.2 | 190.4 | 1.37 | 1.00 | 3.39 |
| 8 | 1 (1) | 8 | 17 | 358.8 | 46.4 | 223.3 | 223.5 | 186.1 | 185.3 | 1.40 | 1.00 | 5.74 |
<!-- r-axis:end -->

### Combined corner

<!-- corner:start -->
| `p` | `q` (`m`) | `r` | `d` | dense (ms) | `new` (ms) | `apply` fixed (ms) | `apply_joint` mixed (ms) | Ω-only (ms) | resid-only (ms) | crossover k | joint/fixed | MF Schur / dense |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 24 | 4 (10) | 4 | 38 | 73,416.0 | 1,051.8 | 12,683.1 | 12,804.5 | 11,088.3 | 11,077.1 | 5.65 | 1.01 | 2.46 |
<!-- corner:end -->

### Peak memory (`--features memory-benchmark`)

The same allocator-cache caveat as RQ3's README applies: per-thread `Tensor3`/`Tensor4` caches are
not freed between measurements. The within-point comparison is still valid. Full data:
`reports/laplace_joint_hessian_vector_benchmark_memory.json`.

<!-- memory:start -->
| axis | point (`p`, `q`, `r`) | residual | dense peak incremental | `new` peak incremental | `apply_joint` peak incremental |
|---|---|---|---:|---:|---:|
| `p` | 4, 1, 1 | `additive_normal` | 0.39 MB | 80.4 KB | 162.5 KB |
| `p` | 8, 1, 1 | `additive_normal` | 3.09 MB | 172.4 KB | 323.7 KB |
| `p` | 12, 1, 1 | `additive_normal` | 12.28 MB | 353.6 KB | 564.6 KB |
| `q` | 8, 1, 1 | `additive_normal` | 3.09 MB | 172.4 KB | 323.7 KB |
| `q` | 8, 2, 1 | `additive_normal` | 4.57 MB | 244.9 KB | 561.8 KB |
| `q` | 8, 3, 1 | `additive_normal` | 6.54 MB | 353.2 KB | 893.5 KB |
| `r` | 8, 1, 1 | `custom_power_sum_variance` | 3.82 MB | 173.7 KB | 325.0 KB |
| `r` | 8, 1, 4 | `custom_power_sum_variance` | 3.11 MB | 190.9 KB | 412.6 KB |
<!-- memory:end -->

<!-- memory-note:start -->
At `p=8` the joint apply peaks at 323.7 KB incremental; compare RQ3's fixed-block apply at
the same point ([RQ3 peak memory](../laplace_hessian_vector_spike/README.md#benchmark-wall-time-and-peak-memory)).
<!-- memory-note:end -->

## Cost analysis

<!-- cost-analysis:start -->
1. **Omega and residual rows and directions are free at the margin.** `joint/fixed` stays within
   0.99–1.01 everywhere, including `m=21` and `r=8`. The added closed-form algebra is invisible next
   to the jet solve.
2. **`p` is the only dimension that moves the crossover.** Along `q` (1→6) and `r` (1→8) at `p=8`,
   the crossover stays pinned at 1.37–1.68. The dense closure and the directional jet both grow with
   the eta width and the residual seeding in lockstep. Along `p` it climbs from 0.45 to 16.04, the
   same theta-degree-≤2-vs-≤1 separation RQ3 measured. The corner (`p=24` with `q=4, r=4`) keeps a
   5.65 crossover, so the `p`-driven advantage survives realistic nuisance dimensions but is diluted
   by `q`.
3. **Unlike RQ5's uncertainty case, this path never needs the dense closure.** RQ5 found the
   Schur-complement composition "always at least as expensive as the dense closure alone", because
   its nuisance blocks came *from* that closure. With `new_matrix_free`, that no longer transfers:
   - The last column of the `p` axis falls below 1 from `p=12` (0.74) and reaches 0.13 at `p=24`.
     There, matrix-free fixed-effect Schur setup is 7.6x cheaper than the dense closure.
   - It stays above 1 whenever `m + r` is large relative to the `p`-driven dense cost: the whole `q` and `r` axes at `p=8`, and the corner at 2.46.
   - For uncertainty, the matrix-free path therefore wins in the high-`p`, small-nuisance regime and
     loses otherwise. The CG conditioning caveats from RQ5 still apply to the subsequent solves.
<!-- cost-analysis:end -->

## Decision gate

- **Exact vs. approximate**: exact. The derivation is pinned to rounding on an analytical kernel
  (see [Validation](#validation-cratesmantra-informationsrclaplace_hessian_vectorrstests)), and
  independent FD re-solve oracles agree along every block.
- **Lowest derivative order or operator actions required**: none beyond RQ3's `HessianVector`
  jet. Omega adds only closed-form matrix calculus already present in `OmegaPrecomputedDerivatives`.
- **When the extended operator beats dense assembly for joint-coordinate optimization**: RTR's
  `fit_rtr` spends `2 + (tCG iterations)` actions per outer iterate (the curvature-disagreement
  check, the predicted reduction, and tCG), so the matrix-free action wins when tCG iterations are
  below `crossover k − 2`; the table after this list gives it per point of this fixture family.
  These are single-subject ratios. Both paths are per-subject sums, so population ratios match
  given similar subjects.
- **What would still be dense in a fully matrix-free RTR iterate**:
  - The gradient: already the adjoint path, and it costs the same as `new`, whose setup it shares.
    #152 can reuse one for the other.
  - The metric `G`: block-diagonal expected FIMs built from first-order sensitivities, then a
    `d x d` Cholesky. That is pure small linear algebra, not higher-order derivative assembly.

  No `Hessian`-graded assembly remains.
- **Production wiring**: issue #152's (closed), a `HessianAction` backed by
  `PopulationLaplaceHessianVectorOperator::new_with_scope(.., JointRtrOrder)` in `fit_rtr`, selected
  from `policy.laplace_gradient_backend`.

<!-- gate-crossovers:start -->
| point | crossover k | tCG iterations before dense wins (`crossover k − 2`) | matrix-free wins for |
|---|---:|---:|---|
| `p=2` | 0.45 | -1.55 | never (crossover below 2): dense |
| `p=4` | 0.74 | -1.26 | never (crossover below 2): dense |
| `p=6` | 1.08 | -0.92 | never (crossover below 2): dense |
| `p=9` | 1.80 | -0.20 | never (crossover below 2): dense |
| `p=12` | 2.75 | 0.75 | only a sub-1-iteration tCG: effectively dense |
| `p=16` | 5.00 | 3.00 | up to ~3.0 tCG iterations |
| `p=20` | 10.01 | 8.01 | up to ~8 tCG iterations |
| `p=24` | 16.04 | 14.04 | up to ~14 tCG iterations |
| `p=24`, `q=4`, `r=4` | 5.65 | 3.65 | up to ~3.7 tCG iterations |

On the `p` axis the matrix-free action never wins up to `p=9`, so `DenseHessianAction` should stay the default there.
<!-- gate-crossovers:end -->

## Follow-ups (noted here, not filed separately, per this repo's issue-filing-granularity convention)

1. **Share the operator's per-subject setup with the gradient.** `new` already computes everything
   `subject_laplace_implicit_adjoint_gradient` needs (`λ`, `Qηθ`, `X_c`). A matrix-free RTR iterate
   could get gradient and operator from one pass instead of two jet solves.
2. **Batched directions within one jet.** The per-direction jet solve dominates. #128's batched-`k`
   jet could make block-Krylov tCG variants cheaper per direction, but plain Steihaug–Toint tCG is
   sequential, so this would change the subproblem solver.

## History

- 2026-09-12 (`bcfa9878`): first run of the four sweeps; in it `new` and the plain adjoint gradient
  jumped about tenfold at `q >= 3` because `damped_newton_direction` applied its Gershgorin damping
  floor unconditionally, stalling the conditional-mode search on the exchangeable decoy etas.
  Superseded by the post-fix rerun of all four sweeps (`0e9ca46e`, issue #154) that the tables
  render; see git history at `bcfa9878`.
- 2026-09-12 (`bcfa9878`): the `generic_ode` fixture's operator had `H[i][j]` and `H[j][i]` differing
  by about as much as it differed from the dense closure, which is why its looser tolerance is
  attributed to solver tolerance and not to the derivation; the analytical fixture agreed to
  rounding. Probe output with no kept harness.
