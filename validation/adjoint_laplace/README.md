# Exact implicit-adjoint differentiation of `LaplaceContinuous`

This layer validates the gradient-only implicit-adjoint backend of issue #36: an exact
reorganization of the **same** `LaplaceContinuous` gradient that the full implicit-function-theorem
(IFT) closure computes, through one adjoint solve per subject instead of a fourth-order pass. It is
not a different objective and not an ODE continuous adjoint. The construction follows the
`FULL-implicit`, `FULL-unroll` and STOP comparison of the 2026 Jajamovich paper and Margossian et
al.'s adjoint-differentiated Laplace approximation. The layer shows that the adjoint reproduces the
full IFT gradient to rounding, measures what it saves, shows why holding the modes fixed (STOP) or
differentiating a solver trace (unrolling) is not an estimator, and records at the fit level where
the gradient-only backend pays.

## Status and decisions

- **Backends.** `RuntimePolicy.laplace_gradient_backend` is `full_implicit_closure`,
  `implicit_adjoint` or `auto`, the default (CLI `--laplace-gradient-backend
  full-implicit-closure|implicit-adjoint|auto`). `auto` (issue #253) picks `implicit_adjoint` for a
  `generic_ode` plan under `bfgs`, `lbfgs` or `rbfgs` (measured faster there in
  [`validation/generic_ode_speed/`](../generic_ode_speed/README.md)) and `full_implicit_closure`
  everywhere else, `rtr` included; the choice is written to the fit result's
  `laplace_gradient_backend`, and an explicit value is never overridden. Every other consumer
  (information, uncertainty, geometry) treats `auto` as the full closure, which is also what returns
  the population Hessian.
- **STOP is a diagnostic, never an estimator backend; unrolling is validation-only** (§§4-5).
<!-- status-fit:start -->
- **Fit-level evidence on the closed-form fixtures (issue #89, §§6a-6b): positive, and larger at higher joint dimension.** Paired with `Fisher`, `Euclidean`, `Bfgs`,
  `Lbfgs` or `Rbfgs`, the adjoint is 1.0-1.7x faster in wall time up to `D = 11` (at equal
  iteration counts; several of those runs stop at the iteration budget on both backends, §6a), and the
  ratio is 0.22-0.71 by `D = 19`. `NaturalGradient` should not be paired with it: its
  Omega/residual curvature always calls the full closure, so the adjoint adds work.
<!-- status-fit:end -->
- **Open, carried on issue #89:** whether `fit_natural_gradient`'s Omega/residual curvature can be
  made backend-aware; the stiff `mm_stiff` fixture, which neither study ran; the `D = 19`
  peak-memory number; the exact directional implicit-adjoint
  Hessian-vector product, which exists as a fixed-effect-block prototype (issue #129 research
  question 3) without `O(1)`-in-`p` cost and without its residual/Omega blocks or full RTR wiring.

## 1. Declared estimand and derivative organizations

For subject $i$, let $Q_i(\eta, \theta)$ be the declared conditional negative log likelihood plus
the random-effect prior, with

$$
\widehat\eta_i(\theta)=\operatorname*{argmin}_{\eta}Q_i(\eta,\theta),\qquad
H_i=\partial^2_{\eta\eta}Q_i(\widehat\eta_i,\theta).
$$

Ignoring only constants independent of $\theta$, the implemented subject contribution is

$$
\ell_i^{\mathrm{Lap}}(\theta)=Q_i(\widehat\eta_i,\theta)
  +\tfrac12\log\det H_i.
$$

The coordinate vector $\theta$ concatenates the declared fixed-parameter charts, the residual
log-positive chart, and the Omega log-Cholesky chart.
The data are realized rather than averaged, conditional modes are profiled and differentiated,
and the Laplace log-determinant is included.

| Organization | Mode treatment | Highest derivative order | Returned quantity | Status |
|---|---|---:|---|---|
| Full IFT closure | Exact derivative of converged mode equation | 4 | gradient and Hessian | production; what `auto` resolves to outside the case above |
| Implicit adjoint | Exact derivative of converged mode equation | 3 | gradient | production backend, selected explicitly or by `auto` |
| STOP | Holds `eta_hat` fixed | 3 | approximate gradient diagnostic | never an estimator backend |
| Full unroll | Differentiates a frozen optimizer trace | depends on trace | path-dependent gradient | validation-only scalar fixture |

The adjoint construction solves one $q \times q$ system per subject,

$$
H_i\lambda_i=\partial_\eta\ell_i^{\mathrm{Lap}},\qquad
\frac{d\ell_i^{\mathrm{Lap}}}{d\theta}
=\partial_\theta\ell_i^{\mathrm{Lap}}-
\lambda_i^\mathsf{T}\partial^2_{\eta\theta}Q_i.
$$

The STOP vector is $\partial_\theta\ell$; the second term is reported separately as the EBE
sensitivity correction. Their elementwise sum is the exact adjoint gradient.

## 2. Machine-readable evidence and reproduction

The primary artifact is
[`reports/analytical_benchmark.json`](reports/analytical_benchmark.json), the full tier of this
benchmark: ten repeats, regenerated on demand, with the PNG and SVG figures and the table below, by

```sh
just adjoint-laplace-benchmark-full
```

`just validation` runs a two-repeat smoke slice of the same benchmark into
[`README.smoke.md`](README.smoke.md), `reports/analytical_benchmark_smoke.json` and
`assets/adjoint-laplace-evidence-smoke.*`, and never rewrites the full tier's files. It also
regenerates [`reports/oral_ebe_sensitivity_geometry.json`](reports/oral_ebe_sensitivity_geometry.json)
(§5). The fit-level studies of §§6a-6b are on demand:

```sh
just adjoint-gradient-backend-benchmark       # §6a: D = 5, 8, 11, 13 at 30 iterations
just adjoint-gradient-backend-scaling-round2  # §6b: D = 13 and 19 at 100 iterations, peak memory at D = 13
```

The equality tests of §3 are `mantra-information` unit tests, run by `just check`
(`cargo test -p mantra-information implicit_adjoint_matches_full_ift_and_exposes_exact_stop_decomposition`,
`cargo test -p mantra-information subject_implicit_function_theorem_closure_supports_generic_ode`).

The fixture is the checked-in one-compartment oral model with two subjects. Its joint AD
dimension is eight. Timings are fixture evidence from the machine that generated the artifact, not
a universal performance claim.

<!-- benchmark:start -->
![Four-panel evidence: runtime, numerical equivalence, unrolled-Newton convergence, and the information-geometric STOP diagnostic](assets/adjoint-laplace-evidence.png)

Timings are the mean of 10 release-mode population evaluations (`full` tier).

| Quantity | Full IFT gradient + Hessian | Implicit-adjoint gradient | Comparison |
|---|---:|---:|---:|
| Mean population evaluation | 0.682 ms | 0.209 ms | 3.3x faster |
| Highest required order | 4 | 3 | fourth-order tensor avoided |
| Canonical highest-order scalars at joint dimension 8 | 120 third + 330 fourth | 120 third | 3.75x ratio |
| Maximum absolute gradient difference | — | — | `2.44e-15` |
| Maximum adjoint-solve relative residual | — | `1.73e-16` | near machine precision |
<!-- benchmark:end -->

<!-- storage-ratio:start -->
For a symmetric order-`k` derivative tensor in `n` variables, canonical storage is
`binomial(n+k-1, k)`. The reported 3.75 ratio therefore describes highest-order scalar storage,
not total process memory. The timing comparison also includes the useful distinction that the full
API computes a Hessian while the adjoint API intentionally does not.
<!-- storage-ratio:end -->

## 3. Independent and structural checks

The analytical production test
`implicit_adjoint_matches_full_ift_and_exposes_exact_stop_decomposition` checks all parameter
blocks: fixed effects, residual parameters, and Omega log-Cholesky coordinates. It asserts both
adjoint/full-IFT equality and the structural identity

$$
g_{\mathrm{full}}=g_{\mathrm{STOP}}+g_{\mathrm{EBE\ correction}}.
$$

`subject_implicit_function_theorem_closure_supports_generic_ode` repeats the equality through the
`GenericOde` executor and diffsol's augmented sensitivity system. The shared public model/event
types do not make this an independent oracle: independent finite-difference/re-optimization
evidence for the full IFT result remains in
[`validation/derivatives/`](../derivatives/README.md). This layer validates that the new algebraic
organization reproduces that already independently validated result.

| Evidence | Analytical executor | `GenericOde` executor | Algorithmically independent of adjoint? |
|---|:---:|:---:|:---:|
| Adjoint vs. full IFT equality | yes | yes | different contraction, shared exact derivatives |
| Adjoint solve residual | yes | yes | direct residual of `H lambda = rhs` |
| Full IFT vs. re-optimization finite differences | yes | covered by derivative/ODE layers | yes |
| STOP decomposition identity | yes | yes | structural equality |

Captured subject failures are retained explicitly as `total_subjects`, `evaluated_subjects`, and
`failed_subjects`; failed subjects are not silently removed from the reported denominator.
`failed_subjects` (here, and the analogous field on every `mantra-information`
population-decomposition function) is read downstream (issue #157): `mantra-fit`'s
`FullImplicitClosure` and `ImplicitAdjoint` gradient backends both record it into
`FitResult.boundary_diagnostics` when an intermediate outer-iteration evaluation hard-fails a
strict subset of subjects.

## 4. Validation-only unrolling experiment

The checked-in unroll comparator uses the independent scalar conditional objective

$$
Q(\eta,\theta)=\tfrac12(\eta-\theta)^2+\tfrac1{10}\eta^4,
$$

<!-- unroll-gradient:start -->
starts at `eta_0 = 0.25`, and exactly forward-differentiates each realized Newton update. It calls
neither MANTRA's conditional-mode optimizer nor the production adjoint. At `theta = 0.8`, the
converged implicit gradient is `0.4620205393563044`.
<!-- unroll-gradient:end -->

<!-- unroll-iterations:start -->
| Frozen Newton steps | Mode stationarity residual | Absolute gradient error vs. implicit |
|---:|---:|---:|
| 1 | `1.285e-1` | `2.023e-1` |
| 2 | `5.096e-3` | `1.318e-2` |
| 4 | `2.592e-11` | `2.657e-10` |
| 8 | `4.163e-17` | `0.0` at binary64 precision |
| 16 | `4.163e-17` | `0.0` at binary64 precision |
<!-- unroll-iterations:end -->

<!-- unroll-tolerance:start -->
| Requested mode tolerance | Realized steps | Stationarity residual | Absolute gradient error |
|---:|---:|---:|---:|
| `1e-1` | 2 | `5.096e-3` | `1.318e-2` |
| `1e-3` | 3 | `8.753e-6` | `4.487e-5` |
| `1e-6` | 4 | `2.592e-11` | `2.657e-10` |
| `1e-10` | 4 | `2.592e-11` | `2.657e-10` |
<!-- unroll-tolerance:end -->

The error contracts with mode stationarity, while the requested tolerance changes the discrete
iteration count. This is why unrolling remains validation-only: it differentiates realized solver
decisions, whereas the implicit methods differentiate the converged mode equation.

## 5. Information-geometric STOP diagnostic

[`reports/oral_ebe_sensitivity_geometry.json`](reports/oral_ebe_sensitivity_geometry.json) is
generated from the explicit request
[`oral.geometry-request.ebe-sensitivity.json`](../geometry/fixtures/oral.geometry-request.ebe-sensitivity.json).
It uses the declared **individual expected information at `eta = 0`**, in the fixed-effect
log-positive chart, solely as a local positive-semidefinite metric for comparing covectors. It is
not called an unspecified information matrix and is not used to change the estimator.

If $I$ is that declared operator and $I^+$ its pseudoinverse on the numerically resolved positive
eigenspace, the reported dual norm is $\lVert g\rVert_{I^+}=\sqrt{g^\mathsf{T}I^+g}$.

<!-- ebe-geometry:start -->
| Geometry quantity | Value |
|---|---:|
| Resolved metric rank | 3 of 3 |
| Exact full-gradient dual norm | `0.08020` |
| STOP dual norm | `0.35297` |
| EBE-correction dual norm | `0.39315` |
| Correction/full dual-norm ratio | `4.902` |
| Full/STOP dual-metric cosine | `-0.4160` |
| Maximum adjoint-solve relative residual | `1.73e-16` |
<!-- ebe-geometry:end -->

<!-- ebe-reading:start -->
On this fixture, holding the modes fixed is not a small perturbation: the omitted correction is
about 4.9 times the exact gradient in the declared dual metric, and STOP forms an obtuse angle with
the exact gradient. That is local, model- and operator-specific evidence against silently adopting
STOP—not a general theorem about all models or datasets.
<!-- ebe-reading:end -->

## 6. When a gradient-only adjoint is useful

The backend is useful when an algorithm requests the exact objective gradient repeatedly but does
not require the realized-data observed Hessian at every iteration: natural-gradient and
Fisher-scoring directions built from separately declared information operators, Euclidean steepest
descent, BFGS/L-BFGS/Riemannian BFGS secant methods, and objective line searches around those
directions. The expected benefit grows with joint derivative dimension, because fourth-order
canonical storage grows as $\binom{n+3}{4}$, and with expensive structural execution when many
population gradients are evaluated.

It is not a drop-in acceleration for a request whose scientific result is the observed Hessian,
for observed-Hessian uncertainty, or for an optimizer step that consumes that exact curvature.
Small models may also see little end-to-end benefit, and final fit reporting still computes its
separately declared uncertainty result. The relevant promotion benchmark is therefore wall time to
a fixed objective and gradient tolerance—not the microbenchmark speedup alone.

There are three legitimate ways to obtain curvature-like guidance while preserving these
distinctions:

| Companion to exact adjoint gradient | What it is | What it is not | Present status |
|---|---|---|---|
| Declared expected/observed information operator | Riemannian metric or preconditioner used to raise the gradient covector | the realized-data observed Hessian unless explicitly requested as that operator | existing capability; fit-level pairing with `ImplicitAdjoint` in §§6a-6b |
| BFGS, L-BFGS, or Riemannian BFGS | Secant approximation accumulated from exact gradients | an information operator or exact curvature report | existing capability; fit-level pairing with `ImplicitAdjoint` in §§6a-6b |
| Directional implicit-adjoint HVP | Potential exact action $v\mapsto \nabla^2\ell^{\mathrm{Lap}}v$ without a dense matrix | a full-joint RTR-ready operator | fixed-effect-block prototype ([issue #89](https://github.com/jprybylski/mantra/issues/89), issue #129 research question 3, [`validation/laplace_hessian_vector_spike/README.md`](../laplace_hessian_vector_spike/README.md)): exact for the fixed-effect block, but not `O(1)`-in-`p` in cost, and the residual/Omega blocks and full RTR wiring are not built |

Using an information operator as a metric can yield a Hessian-like *step direction*, but the report
must retain that operator's expectation, chart, random-effect treatment, approximation, rank, and
regularization. It cannot be substituted into observed-curvature or uncertainty output under the
name “Hessian.” Issue #89 (`gen:G1`/`type:research`) asks whether metric-preconditioned adjoint
optimization or an exact matrix-free HVP gives a defensible speed/convergence gain on analytical
and `GenericOde` fixtures. `matrix_free.rs`'s `directional_laplace_hessian_vector_product` is a
different, already validated capability (a central-finite-difference HVP through the *full*
closure), not this candidate. Issue #146's chart-informed diagonal reparametrization
(`validation/logdet_chart_curvature_spike/README.md`) is complementary: it shrinks the same
third-order tensor the adjoint depends on, with a modest (single-digit to low-double-digit
percent), solver-dependent ODE-solve payoff, while §§6a-6b compare which curvature companion to
pair with the unmodified adjoint gradient.

## 6a. Fit-level benchmark at D = 5 to 13 (issue #89, study 1)

`NaturalGradient`, `Fisher`, `Euclidean`, `Bfgs`, `Lbfgs` and `Rbfgs` compute their gradient
through `mantra-fit`'s `full_gradient`, which follows `RuntimePolicy.laplace_gradient_backend`,
while their curvature or metric objects are computed independently of that choice, so each is a
switchable pairing. `Rtr` ran once per tier as a full-closure reference: when this study ran it
called the full IFT closure for its trust-region Hessian and refused `implicit_adjoint` by name.

**Method.** `just adjoint-gradient-backend-benchmark`
(`cargo run --release -p mantra-fit --example adjoint_gradient_backend_benchmark`) runs each of the
six switchable optimizers under both backends, plus `Rtr`, across the four dimension-scaled
fixtures of issues #75/#84 (`validation/optimizer_scaling/fixtures/`, `D = 5, 8, 11, 13`), at
`gradient_tolerance = objective_tolerance = 1e-4` and `max_iterations = 30`, as
`optimizer_ablation_benchmark.rs`. Results:
[`reports/gradient_backend_optimizer_scaling_benchmark.json`](reports/gradient_backend_optimizer_scaling_benchmark.json).

<!-- round1-iterations:start -->
Iteration counts are identical between backends at every tier.
<!-- round1-iterations:end -->

<!-- round1-ratios:start -->
| Optimizer | Tier 1 (D=5) | Tier 2 (D=8) | Tier 3 (D=11) | Tier 4 (D=13) |
|---|---:|---:|---:|---:|
| `fisher` | 0.86 | 0.80 | 0.68 | 0.67 |
| `lbfgs` | 0.86 | 0.73 | 0.57 | 0.33 |
| `rbfgs` | 0.90 | 0.82 | 0.79 | 0.55 |
| `bfgs` | 0.93 | 0.86 | 0.67 | 0.46 |
| `euclidean` | 1.05 | 0.87 | 0.73 | 0.50 |
| `natural-gradient` | 0.72 | 1.38 | 1.24 | 1.19 |
<!-- round1-ratios:end -->

<!-- round1-reading:start -->
- **Tiers 1-3: a 1.0-1.7x win for every switchable optimizer but `natural-gradient`**, consistent in
  direction, at the iteration counts both backends reached. Not every one of those runs reached
  tolerance within 30 iterations (tier 1: `fisher`, `lbfgs`, `euclidean` and `natural-gradient`; tier 2: `fisher`, `euclidean` and `natural-gradient`; tier 3: `fisher`, `lbfgs`, `bfgs`, `euclidean` and `natural-gradient` report
  `converged: false` on at least one backend), so the ratio compares equal work, not time to
  tolerance. At Tier 4 the same holds for `fisher`, `lbfgs`, `bfgs`, `euclidean` and `natural-gradient`, and single runs of several
  seconds are exposed to machine-load noise. §6b removes that confound at Tier 4.
<!-- round1-reading:end -->
- **`natural-gradient` is not a good `ImplicitAdjoint` pairing, because of an implementation gap,
  not adjoint overhead.** Its Omega/residual blocks use observed diagonal curvature
  (`omega_and_residual_diagonal_curvature`), which calls `evaluate_cached_closure`, and that always
  calls the full closure (`population_laplace_nll_implicit_function_theorem_closure_cached`)
  whatever `policy.laplace_gradient_backend` says. Under `ImplicitAdjoint` it pays for a full
  closure and a separate adjoint gradient, where `FullImplicitClosure` reuses one closure call for
  both through `CLOSURE_CACHE`. The policy is honoured, so this is a benchmark finding and not a
  silent no-op.
- **Decision.** The five other pairings give a real, mechanism-explained wall-time reduction per
  iteration up to `D = 11`. That did not justify changing `RuntimePolicy`'s default backend: the
  larger-dimension evidence was confounded, and, per issue #123's precedent, four fixtures do not establish a
  default across the model space `mantra-fit` supports.

## 6b. To tolerance at D = 13, a D = 19 tier, and peak memory (issue #89, study 2)

**Method.** `just adjoint-gradient-backend-scaling-round2`
(`cargo run --release -p mantra-fit --example adjoint_gradient_backend_scaling_round2`) re-runs
tier 4 and a fifth tier (`tier5_3cmt_mammillary`: a three-compartment mammillary model with IIV on
4 of 7 fixed effects, `p = 7, q = 4, dim(Omega) = 10, r = 2, D = 19`, generated by
`validation/scripts/generate_optimizer_scaling_study.py`) at `max_iterations = 100`, with the
tolerances of §6a, so only the budget moves. Tiers 1-3 are not re-run: there both backends take
the same number of iterations or nearly so (§6a), so their ratios compare equal work even where a
run stops at the iteration budget. Each cell reports a `stop_reason` (`gradient_or_objective_tolerance_met`,
`iteration_budget_exhausted` or `line_search_stalled`) derived from logged data (`converged`,
`iterations_count`, `max_iterations`). Results:
[`reports/gradient_backend_optimizer_scaling_round2.json`](reports/gradient_backend_optimizer_scaling_round2.json).

<!-- round2-limits:start -->
**What limited §6a's tier 4.** `fisher`, `lbfgs`, `bfgs`, `euclidean` and `natural-gradient` hit the 30-iteration cap there.
At 100 `lbfgs` and `bfgs` converge (94 and 32 iterations).
`fisher`, `euclidean` and `natural-gradient` still exhaust the 100 iterations without converging (`stop_reason: iteration_budget_exhausted`): a larger budget than this one is what they would need, and that is not measured here.
<!-- round2-limits:end -->

**Result.** Tiers 1-3 are §6a's
numbers, tier 4 is the re-run at the larger budget, tier 5 is new:

<!-- round2-ratios:start -->
| Optimizer | D=5 | D=8 | D=11 | D=13 (round 2) | D=19 (new) |
|---|---:|---:|---:|---:|---:|
| `fisher` | 0.86 | 0.80 | 0.68 | 0.68 | 0.71 |
| `lbfgs` | 0.86 | 0.73 | 0.57 | 0.33 | 0.22 |
| `rbfgs` | 0.90 | 0.82 | 0.79 | 0.56 | 0.36 |
| `bfgs` | 0.93 | 0.86 | 0.67 | 0.46 | 0.27 |
| `euclidean` | 1.05 | 0.87 | 0.73 | 0.51 | 0.31 |
| `natural-gradient` | 0.72 | 1.38 | 1.24 | 1.13 | 1.11 |
<!-- round2-ratios:end -->

<!-- round2-trends:start -->
- The adjoint's wall-time ratio falls by more than 10% from `D = 11` to `D = 19` for `lbfgs`, `rbfgs`, `bfgs` and `euclidean` and stays within 10% for `fisher`:
  `fisher` 0.68 → 0.71, `lbfgs` 0.57 → 0.22, `rbfgs` 0.79 → 0.36, `bfgs` 0.67 → 0.27, `euclidean` 0.73 → 0.31.
- `natural-gradient` is slower under the adjoint from `D = 8` on (0.72 → 1.38 → 1.24 → 1.13 → 1.11), as §6a's
  mechanism predicts (its Omega/residual curvature calls the full closure whatever the backend, so the adjoint adds work); in this run it does not grow with `D`.
- At tier 5, `rtr` (the full-closure reference) converges in 37 iterations.
<!-- round2-trends:end -->

**Peak memory at tier 4 (`D = 13`).** A 2-iteration `memory-benchmark` pass. Peak memory is set by
per-iteration closure tensor allocations, which are the same size on the first iteration as on the
hundredth (`SubjectModeCache` is bounded by the subject count), so a short run shows the peak a
full run would.

<!-- round2-memory:start -->
| Optimizer | `full-implicit-closure` peak live bytes | `implicit-adjoint` peak live bytes | Reduction |
|---|---:|---:|---:|
| `fisher` | 4,907,719 | 3,778,964 | 23.0% |
| `lbfgs` | 5,055,000 | 3,906,520 | 22.7% |
| `rbfgs` | 5,080,827 | 3,946,537 | 22.3% |
| `bfgs` | 5,021,199 | 3,908,686 | 22.2% |
| `euclidean` | 4,992,664 | 3,892,636 | 22.0% |
| `natural-gradient` | 4,865,304 | 4,892,283 | -0.6% (no reduction) |

Every switchable optimizer but `natural-gradient` holds 22.0-23.0% less peak live heap under
`ImplicitAdjoint`: megabytes at this scale, in the direction avoiding a fourth-order tensor should
give, across five optimizer implementations. `natural-gradient` shows no reduction, because it
calls the full closure for its own curvature whatever the backend: the memory axis corroborates the
wall-time mechanism through an independent signal.
<!-- round2-memory:end -->

**Tier 5's peak memory is not measured.** The allocator-tracking instrumentation is far slower than
plain timing at these tiers, and its allocation volume at `D = 19` risked exhausting host memory
(one run was killed by the host's low-memory protection). The example instruments tier 4 only,
taken as representative of the mechanism; lighter-weight out-of-process RSS sampling would be the
way to get tier 5's number if it becomes load-bearing.

<!-- round2-decision:start -->
**Decision.** With the budget confound removed, the adjoint's advantage does not shrink with dimension: `lbfgs`, `rbfgs`, `bfgs` and `euclidean` have a lower ratio at `D = 19` than at `D = 11` (down to `lbfgs` at 0.22), `fisher` stays within 10%. The absolute saving at `D <= 11` is at most 38 ms per fit. `natural-gradient` should not be paired with it. This does not by itself change a default: the fixtures are closed-form, the ratios are wall times of one run each, and the `generic_ode` case, which these studies did not run, was measured under issue #253 and is the case `auto` selects the adjoint for.
<!-- round2-decision:end -->

## 7. Production boundary

The runtime policy serializes `full_implicit_closure`, `implicit_adjoint` or `auto`; the matching
CLI values are `full-implicit-closure`, `implicit-adjoint` and `auto`. Curvature requests continue
through the full fourth-order IFT closure. Every result retains the objective, chart, random-effect
treatment, observation model, censoring, missingness, and failure provenance. Neither backend
changes model grammar execution or claims NONMEM/FOCEI compatibility.

## History

- 2026-09-06 (`6c8d1945`, #36): optional implicit-adjoint Laplace gradients and this layer.
- 2026-09-11 (`1e119e22`, #89 study 1): fit-level benchmark at `D = 5` to 13; the guard that
  refused `implicit_adjoint` under `Rtr` was added with it.
- 2026-09-11 (`d9c8665e`, #89 study 2): tier 4 to 100 iterations, the `D = 19` tier and the memory
  axis; the study 1 reading that tier 4's confound was budget-wide is corrected in §6b.
- 2026-10-17 (#174): the tier 4 and 5 re-runs on the current engine reverse §6b's earlier reading that the win
  shrinks with dimension and is gone by `D = 19`: it now holds or widens with `D` for every switchable
  optimizer but `fisher`, and the page's tables and readings render from that run.
- 2026-09-12 (`d121881e`, #150): `DampedNewton` no longer stalls on the stiff `mm_stiff` surface
  (#149 had found its conditional-mode Hessian positive definite), unblocking that fixture for a
  fit-level run that has not been made.
- 2026-09-12 (`5b10740a`, #129 research question 3): exact fixed-effect-block Hessian-vector product
  prototype.
- 2026-09-13 (`f03e76ed`, #157): hard-failed-subject accounting surfaced into fit boundary
  diagnostics.
- 2026-09-13 (`ef3b2c18`, #152): `Rtr` gained an `ImplicitAdjoint` path through a matrix-free
  Hessian action, superseding the study 1 guard that refused it.
- 2026-10-02 (`d9cbc059`, #253): `auto` became the default backend. The page's earlier statement
  that the policy default is `full_implicit_closure` is superseded by §7 and the status above.
- 2026-10-09 (`8efc5e5f`, #273): the smoke slice writes `README.smoke.md` and smoke-marked files.
- 2026-10-16 (#174): page rewritten as the current record; the round-by-round narrative is in git
  history at `8efc5e5f`.

<!-- evidence-tier: full -->
