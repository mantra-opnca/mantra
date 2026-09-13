# Issue #153: extending the matrix-free Laplace Hessian-vector product to the Omega and residual blocks

#152 needs an RTR `HessianAction` over the full joint `[fixed; omega; residual]` trust-region
coordinate. Issue #129 research question 3's `SubjectLaplaceHessianVectorOperator` covered only the
`p x p` fixed-effect block, and the only source of the nuisance and cross blocks was the dense joint
closure. That meant one `Hessian`-graded assembly per outer iterate, which is exactly what the
matrix-free operator exists to avoid. This round asks whether the matrix-free machinery itself
extends to those blocks.

**Header finding: yes, exactly, at no extra ODE cost.** One joint Hessian-vector product over the
full `d = p + r + m` coordinate (`m = q(q+1)/2` Omega log-Cholesky coordinates) costs the same as
research question 3's fixed-block product: measured `apply_joint / apply` = 0.95–1.01 at every
point of every sweep. No derivative assembly on the joint-coordinate optimization path needs the
dense closure anymore. The fixed-effect count `p` is the only dimension that moves the crossover
against dense assembly; `q` and `r` leave it flat.

## What this round delivers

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

**What is not free.** A pure-Omega or pure-residual direction still pays a jet solve: the η-only and
theta-degree-1 slots come from the same jet. Measured cost is 0.77–0.87x of a mixed direction,
because the direction column is zero, not skipped. Caching those slots once per subject would need
an extra zero-direction `HessianVector` jet at construction. That costs roughly one apply, and
Krylov directions are generically mixed, so it would not pay back. It was not built.

## Validation (`crates/mantra-information/src/laplace_hessian_vector.rs::tests`)

Two fixtures:

- `two_compartment_iv_bolus` (`generic_ode`, `p=4, r=1, q=1`).
- `one_compartment_oral` (analytical, `p=3`, `r=2` combined error, `q=3` with a correlated
  off-diagonal Omega, `m=6`). This one exercises the off-diagonal log-Cholesky coordinates,
  `d²Ω⁻¹`, and multiple residual directions.

| Check | Result |
|---|---|
| `apply_joint(e_i)` vs. **every** block of the dense closure (fixed, residual, Omega, all cross blocks), every basis direction plus a mixed direction | analytical: < 1e-10 relative (measured ~1e-14); `generic_ode`: < 1e-5 relative (measured ~4e-6, see below) |
| Symmetry `uᵀHw == wᵀHu` for directions mixing all three blocks | same per-fixture tolerances |
| `apply` bit-equals the leading `p` rows of `apply_joint` (and the logdet trace) | exact equality |
| **Independent FD re-solve oracle**: central-difference the full adjoint gradient along pure-residual, pure-Omega, and mixed directions, rebuilding the model via `with_residual_log_coordinates`/`with_omega(SpdPoint::from_coordinates)` and re-solving the mode at each point | < 1e-2 relative, both fixtures |
| **RQ5, logdet trace**: FD of `evaluate_subject_seeded(..).hessian_log_determinant` (second-order-only path) along the same three directions | < 1e-2 relative, both fixtures |
| Population `JointRtrOrder` / `JointClosureOrder` `to_explicit_matrix()` vs. the dense population closure, permuted exactly as `rtr.rs` permutes it | < 1e-5 relative |
| Bitwise thread-count invariance, joint scope (1 vs. 4 threads) | exact equality |
| `FixedEffectSchurComplementOperator::new_matrix_free` vs. the dense-closure-built one, plus the scope guard | < 1e-6 relative; joint-scoped operator rejected |

About the `generic_ode` tolerance: the adaptive solver integrates the directional jet and the dense
closure's augmentation on different step sequences. The operator's own `H[i][j]` and `H[j][i]`
differ by the same ~4e-6 as it differs from the dense closure, so this is solver tolerance, not
derivation error. The analytical fixture, with no such error source, agrees to ~1e-14. That is the
check that pins the derivation. The benchmark re-asserts the mixed action against the dense closure
at every sweep point before timing it.

## Benchmark (research question 4)

Setup: `cargo run --release -p mantra-fit --example laplace_joint_hessian_vector_benchmark`, single
subject, `n_states=3`, 5 repeats. Each axis is swept independently. Full data:
`reports/laplace_joint_hessian_vector_benchmark.json`.

Column definitions:

- `crossover k` = `(dense − new) / apply_joint`. It is the number of joint products that fit in one
  dense closure's cost.
- `joint/fixed` = `apply_joint / apply`.
- `MF Schur / dense` = `(new + (r+m)·apply_joint) / dense`. It is the matrix-free Schur setup cost as
  a fraction of the dense closure.

### `p` axis (`q=1`, `r=1` additive)

| `p` | `q` (`m`) | `r` | `d` | dense (ms) | `new` (ms) | `apply` fixed (ms) | `apply_joint` mixed (ms) | Ω-only (ms) | resid-only (ms) | crossover k | joint/fixed | MF Schur / dense |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 2 | 1 (1) | 1 | 4 | 22.3 | 11.9 | 23.0 | 23.1 | 17.0 | 17.2 | 0.45 | 1.01 | 2.61 |
| 4 | 1 (1) | 1 | 6 | 49.2 | 14.9 | 44.3 | 44.8 | 35.1 | 35.1 | 0.76 | 1.01 | 2.12 |
| 6 | 1 (1) | 1 | 8 | 98.3 | 19.9 | 71.5 | 72.5 | 60.1 | 60.5 | 1.08 | 1.01 | 1.68 |
| 9 | 1 (1) | 1 | 11 | 254.1 | 28.4 | 123.4 | 124.3 | 107.6 | 107.2 | 1.82 | 1.01 | 1.09 |
| 12 | 1 (1) | 1 | 14 | 610.8 | 36.6 | 202.8 | 202.9 | 163.2 | 164.8 | 2.83 | 1.00 | 0.72 |
| 16 | 1 (1) | 1 | 18 | 1,740.2 | 54.1 | 340.6 | 338.9 | 389.1 | 283.5 | 4.98 | 0.99 | 0.42 |
| 20 | 1 (1) | 1 | 22 | 4,931.8 | 75.3 | 481.1 | 479.2 | 396.7 | 395.4 | 10.13 | 1.00 | 0.21 |
| 24 | 1 (1) | 1 | 26 | 11,419.3 | 101.6 | 695.9 | 697.7 | 539.0 | 542.0 | 16.22 | 1.00 | 0.13 |

This axis reproduces RQ3's `laplace_hessian_vector_benchmark.json` to within run-to-run noise. At
`p=24` the fixed-block apply was 704.4 ms then and is 695.9 ms now.

### `q` axis (`p=8`, `r=1` additive)

| `p` | `q` (`m`) | `r` | `d` | dense (ms) | `new` (ms) | `apply` fixed (ms) | `apply_joint` mixed (ms) | Ω-only (ms) | resid-only (ms) | crossover k | joint/fixed | MF Schur / dense |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 8 | 1 (1) | 1 | 10 | 191.6 | 24.8 | 112.0 | 113.5 | 93.5 | 93.9 | 1.47 | 1.01 | 1.31 |
| 8 | 2 (3) | 1 | 12 | 539.4 | 44.7 | 292.6 | 294.1 | 247.6 | 246.6 | 1.68 | 1.01 | 2.27 |
| 8 | 3 (6) | 1 | 15 | 1,070.6 | 77.3 | 605.5 | 604.7 | 511.2 | 508.1 | 1.64 | 1.00 | 4.03 |
| 8 | 4 (10) | 1 | 19 | 2,001.6 | 125.3 | 1,125.9 | 1,120.4 | 947.6 | 944.2 | 1.67 | 1.00 | 6.22 |
| 8 | 6 (21) | 1 | 30 | 4,961.7 | 294.8 | 2,896.5 | 2,882.2 | 2,536.7 | 2,541.2 | 1.62 | 0.99 | 12.84 |

**Resolved (#154).** An earlier run of this table showed `new` and the plain adjoint gradient
jumping ~10x at `q>=3` (471.0/880.0/2,019.6 ms, marked `†`) while the jet itself grew smoothly —
traced to `evaluate_subject_seeded`'s conditional-mode search: the synthetic chain's decoy etas
are exchangeable (all multiplied, `ETA_0` included, into one carrier), making the data term's
eta-eta Hessian exactly rank-one, regularized only by the diagonal `Omega^-1` prior.
`damped_newton_direction`'s Gershgorin-bound damping floor was being applied *unconditionally*
every outer iteration, before ever checking whether the caller's current (already-adequate)
damping already gave a PD matrix — on this dense, non-diagonally-dominant curvature the
Gershgorin bound is far more pessimistic than the true minimum eigenvalue (confirmed
independently: `validation/damped_newton_exchangeable_decoys_spike/reports/spike.json` shows the
eta-eta Hessian at the true mode has `q-1` eigenvalues at exactly `1/0.04 = 25` — the prior alone —
and one larger eigenvalue from the data term, a condition number under 8 at every `q` tested, not
remotely singular). Forcing damping up to that floor regardless turned every Newton step into a
near-steepest-descent one, stalling `DampedNewton` at 108/164 iterations with `converged=false`
just above the `1e-5` tolerance instead of the 7-8 iterations `q=1,2` take. Fixed by trying the
persistent damping first and only computing/applying the Gershgorin floor as a fallback when that
fails; `q=3,4,6` now converge in 8 iterations too (regression test:
`damped_newton_converges_on_exchangeable_decoy_etas` in `crates/mantra-engine/src/ode.rs`). The
table above is the post-fix rerun — no more `†` marks, and `new`/`apply_joint`/`crossover k` now
track `q` smoothly, matching the growth this section originally expected. Separately, neither the
dense closure nor the matrix-free operator checked `evaluation.converged` before this fix's
companion change: both now carry a `converged` field (or `unconverged_subjects` at the population
level) so an unconverged mode is flagged rather than silently trusted — see the closure/operator
types in `crates/mantra-information/src/population_conditional_nll_closure.rs` and
`laplace_hessian_vector.rs`.

### `r` axis (`p=8`, `q=1`, custom power-sum-variance likelihood)

| `p` | `q` (`m`) | `r` | `d` | dense (ms) | `new` (ms) | `apply` fixed (ms) | `apply_joint` mixed (ms) | Ω-only (ms) | resid-only (ms) | crossover k | joint/fixed | MF Schur / dense |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 8 | 1 (1) | 1 | 10 | 187.1 | 26.6 | 109.9 | 110.2 | 92.6 | 92.4 | 1.46 | 1.00 | 1.32 |
| 8 | 1 (1) | 2 | 11 | 216.0 | 24.0 | 124.2 | 123.7 | 110.1 | 110.2 | 1.55 | 1.00 | 1.83 |
| 8 | 1 (1) | 4 | 13 | 327.5 | 31.8 | 197.9 | 199.4 | 173.8 | 172.2 | 1.48 | 1.01 | 3.14 |
| 8 | 1 (1) | 8 | 17 | 340.1 | 45.2 | 199.1 | 201.4 | 170.7 | 171.6 | 1.46 | 1.01 | 5.46 |

### Combined corner

| `p` | `q` (`m`) | `r` | `d` | dense (ms) | `new` (ms) | `apply` fixed (ms) | `apply_joint` mixed (ms) | Ω-only (ms) | resid-only (ms) | crossover k | joint/fixed | MF Schur / dense |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 24 | 4 (10) | 4 | 38 | 74,282.4 | 1,049.0† | 12,599.0 | 12,676.5 | 10,700.0 | 10,710.8 | 5.78 | 1.01 | 2.40 |

### Peak memory (`--features memory-benchmark`)

The same allocator-cache caveat as RQ3's README applies: per-thread `Tensor3`/`Tensor4` caches are
not freed between measurements. The within-point comparison is still valid. Full data:
`reports/laplace_joint_hessian_vector_benchmark_memory.json`.

| axis point (`p`, `q`, `r`) | dense peak incremental | `new` peak incremental | `apply_joint` peak incremental |
|---|---:|---:|---:|
| 4, 1, 1 | 0.39 MB | 80.4 KB | 162.5 KB |
| 8, 1, 1 | 3.09 MB | 172.4 KB | 323.7 KB |
| 12, 1, 1 | 12.28 MB | 353.6 KB | 564.6 KB |
| 8, 2, 1 | 4.57 MB | 244.9 KB | 561.8 KB |
| 8, 3, 1 | 6.54 MB | 353.2 KB | 893.5 KB |
| 8, 1, 4 | 3.11 MB | 190.9 KB | 412.6 KB |

The extension adds no measurable memory over RQ3's fixed-block apply: 323.7 KB at `p=8` in both
reports.

## Cost analysis

1. **Omega and residual rows and directions are free at the margin.** `joint/fixed` stays within
   0.95–1.01 everywhere, including `m=21` and `r=8`. The added closed-form algebra is invisible next
   to the jet solve.
2. **`p` is the only dimension that moves the crossover.** Along `q` (1→6) and `r` (1→8) at `p=8`,
   the crossover stays pinned at 1.46–1.71. The dense closure and the directional jet both grow with
   the eta width and the residual seeding in lockstep. Along `p` it climbs from 0.45 to 16.2, the
   same theta-degree-≤2-vs-≤1 separation RQ3 measured. The corner (`p=24` with `q=4, r=4`) keeps a
   5.8 crossover, so the `p`-driven advantage survives realistic nuisance dimensions but is diluted
   by `q`.
3. **Unlike RQ5's uncertainty case, this path never needs the dense closure.** RQ5 found the
   Schur-complement composition "always at least as expensive as the dense closure alone", because
   its nuisance blocks came *from* that closure. With `new_matrix_free`, that no longer transfers:
   - The last column of the `p` axis falls below 1 from `p=12` (0.72) and reaches 0.13 at `p=24`.
     There, matrix-free fixed-effect Schur setup is 7.7x cheaper than the dense closure.
   - It stays above 1 whenever `m + r` is large relative to the `p`-driven dense cost: the whole
     `q` and `r` axes at `p=8`, and the corner at 2.40.
   - For uncertainty, the matrix-free path therefore wins in the high-`p`, small-nuisance regime and
     loses otherwise. The CG conditioning caveats from RQ5 still apply to the subsequent solves.

## Decision gate

- **Exact vs. approximate**: exact. The derivation is pinned to ~1e-14 on an analytical kernel,
  and independent FD re-solve oracles agree along every block.
- **Lowest derivative order or operator actions required**: none beyond RQ3's `HessianVector`
  jet. Omega adds only closed-form matrix calculus already present in `OmegaPrecomputedDerivatives`.
- **When the extended operator beats dense assembly for joint-coordinate optimization**: RTR's
  `fit_rtr` spends `2 + (tCG iterations)` actions per outer iterate (the curvature-disagreement
  check, the predicted reduction, and tCG), so the matrix-free action wins when tCG iterations are
  below `crossover k − 2`. On this fixture family that is:
  - `p ≤ 9` (crossover < 2): **never**. `DenseHessianAction` should stay the default.
  - `p = 12` (2.8): only for a sub-1-iteration tCG, so effectively dense.
  - `p = 16` (5.0): up to ~3 tCG iterations.
  - `p = 20` (10.1): up to ~8.
  - `p = 24` (16.2): up to ~14.
  - `p = 24, q = 4, r = 4` (5.8): up to ~3.8.

  These are single-subject ratios. Both paths are per-subject sums, so population ratios match
  given similar subjects.
- **What would still be dense in a fully matrix-free RTR iterate**:
  - The gradient: already the adjoint path, and it costs the same as `new`, whose setup it shares.
    #152 can reuse one for the other.
  - The metric `G`: block-diagonal expected FIMs built from first-order sensitivities, then a
    `d x d` Cholesky. That is pure small linear algebra, not higher-order derivative assembly.

  No `Hessian`-graded assembly remains.
- **Production wiring**: out of scope and tracked in #152. It covers a `HessianAction` backed by
  `PopulationLaplaceHessianVectorOperator::new_with_scope(.., JointRtrOrder)`, a `p`-driven
  selector with a crossover rule per the gate above, and the `calibration_ladder`/`large_scale`/
  `parallel` reruns.

## Follow-ups (noted here, not filed separately, per this repo's issue-filing-granularity convention)

1. **Share the operator's per-subject setup with the gradient.** `new` already computes everything
   `subject_laplace_implicit_adjoint_gradient` needs (`λ`, `Qηθ`, `X_c`). A matrix-free RTR iterate
   could get gradient and operator from one pass instead of two jet solves.
2. **Batched directions within one jet.** The per-direction jet solve dominates. #128's batched-`k`
   jet could make block-Krylov tCG variants cheaper per direction, but plain Steihaug–Toint tCG is
   sequential, so this would change the subproblem solver.
