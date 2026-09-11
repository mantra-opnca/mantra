# Exact implicit-adjoint differentiation of `LaplaceContinuous`

This layer validates the gradient-only implicit-adjoint backend introduced for issue #36. It is
motivated by the `FULL-implicit`, `FULL-unroll`, and STOP comparison in the supplied 2026
Jajamovich paper and by Margossian et al.'s adjoint-differentiated Laplace construction. MANTRA's
pre-existing full implicit-function-theorem (IFT) closure remains the default because it also
returns the population Hessian. The optional adjoint backend reorganizes the **same**
`LaplaceContinuous` gradient calculation; it does not introduce a different objective and is not
an ODE continuous adjoint.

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
| Full IFT closure | Exact derivative of converged mode equation | 4 | gradient and Hessian | production default |
| Implicit adjoint | Exact derivative of converged mode equation | 3 | gradient | optional production backend |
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

![Four-panel evidence: runtime, numerical equivalence, unrolled-Newton convergence, and the information-geometric STOP diagnostic](assets/adjoint-laplace-evidence.png)

The primary artifact is
[`reports/analytical_benchmark.json`](reports/analytical_benchmark.json). It is regenerated, along
with PNG and SVG figures, by `just validation`, or directly with:

```sh
cargo run --release -p mantra-information --example adjoint_laplace_benchmark \
  > validation/adjoint_laplace/reports/analytical_benchmark.json
python3 validation/scripts/plot_adjoint_laplace.py .
```

The fixture is the checked-in one-compartment oral model with two subjects. Its joint AD
dimension is eight. Timings are the mean of ten release-mode population evaluations on the
machine that generated the artifact; they are fixture evidence, not a universal performance
claim.

| Quantity | Full IFT gradient + Hessian | Implicit-adjoint gradient | Comparison |
|---|---:|---:|---:|
| Mean population evaluation | 156 ms | 18 ms | approximately 9x faster |
| Highest required order | 4 | 3 | fourth-order tensor avoided |
| Canonical highest-order scalars at joint dimension 8 | 120 third + 330 fourth | 120 third | 3.75x ratio |
| Maximum absolute gradient difference | — | — | `6.66e-16` |
| Maximum adjoint-solve relative residual | — | `1.15e-16` | near machine precision |

For a symmetric order-`k` derivative tensor in `n` variables, canonical storage is
`binomial(n+k-1, k)`. The reported 3.75 ratio therefore describes highest-order scalar storage,
not total process memory. The timing comparison also includes the useful distinction that the full
API computes a Hessian while the adjoint API intentionally does not.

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

## 4. Validation-only unrolling experiment

The checked-in unroll comparator uses the independent scalar conditional objective

$$
Q(\eta,\theta)=\tfrac12(\eta-\theta)^2+\tfrac1{10}\eta^4,
$$

starts at `eta_0 = 0.25`, and exactly forward-differentiates each realized Newton update. It calls
neither MANTRA's conditional-mode optimizer nor the production adjoint. At `theta = 0.8`, the
converged implicit gradient is `0.4620205393563044`.

| Frozen Newton steps | Mode stationarity residual | Absolute gradient error vs. implicit |
|---:|---:|---:|
| 1 | `1.285e-1` | `2.023e-1` |
| 2 | `5.096e-3` | `1.318e-2` |
| 4 | `2.592e-11` | `2.657e-10` |
| 8 | `4.163e-17` | `0.0` at binary64 precision |
| 16 | `4.163e-17` | `0.0` at binary64 precision |

| Requested mode tolerance | Realized steps | Stationarity residual | Absolute gradient error |
|---:|---:|---:|---:|
| `1e-1` | 2 | `5.096e-3` | `1.318e-2` |
| `1e-3` | 3 | `8.753e-6` | `4.487e-5` |
| `1e-6` | 4 | `2.592e-11` | `2.657e-10` |
| `1e-10` | 4 | `2.592e-11` | `2.657e-10` |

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

| Geometry quantity | Value |
|---|---:|
| Resolved metric rank | 3 of 3 |
| Exact full-gradient dual norm | `0.08020` |
| STOP dual norm | `0.35297` |
| EBE-correction dual norm | `0.39315` |
| Correction/full dual-norm ratio | `4.902` |
| Full/STOP dual-metric cosine | `-0.4160` |
| Maximum adjoint-solve relative residual | `1.15e-16` |

On this fixture, holding the modes fixed is not a small perturbation: the omitted correction is
about 4.9 times the exact gradient in the declared dual metric, and STOP forms an obtuse angle with
the exact gradient. That is local, model- and operator-specific evidence against silently adopting
STOP—not a general theorem about all models or datasets.

## 6. When a gradient-only adjoint is useful

The backend is useful when an algorithm requests the exact objective gradient repeatedly but does
not require the realized-data observed Hessian at every iteration. In the current fitter that
includes natural-gradient and Fisher-scoring directions built from separately declared information
operators, Euclidean steepest descent, BFGS/L-BFGS/Riemannian BFGS secant methods, and objective
line searches around those directions. The expected benefit grows with joint derivative dimension,
because fourth-order canonical storage grows as $\binom{n+3}{4}$, and with expensive structural
execution when many population gradients are evaluated.

It is not a drop-in acceleration for a request whose scientific result is the observed Hessian,
for observed-Hessian uncertainty, or for an optimizer step that consumes that exact curvature.
Small models may also see little end-to-end benefit, and final fit reporting still computes its
separately declared uncertainty result. The relevant promotion benchmark is therefore wall time to
a fixed objective and gradient tolerance—not the microbenchmark speedup alone.

There are three legitimate ways to obtain curvature-like guidance while preserving these
distinctions:

| Companion to exact adjoint gradient | What it is | What it is not | Present status |
|---|---|---|---|
| Declared expected/observed information operator | Riemannian metric or preconditioner used to raise the gradient covector | the realized-data observed Hessian unless explicitly requested as that operator | existing capability; round-1-benchmarked pairing with `ImplicitAdjoint`, see §6a |
| BFGS, L-BFGS, or Riemannian BFGS | Secant approximation accumulated from exact gradients | an information operator or exact curvature report | existing capability; round-1-benchmarked pairing with `ImplicitAdjoint`, see §6a |
| Directional implicit-adjoint HVP | Potential exact action $v\mapsto \nabla^2\ell^{\mathrm{Lap}}v$ without a dense matrix | implemented or validated today | scoped research in [issue #89](https://github.com/jprybylski/mantra/issues/89); deferred by round 1, see §6a |

Using an information operator as a metric can yield a Hessian-like *step direction*, but the report
must retain that operator's expectation, chart, random-effect treatment, approximation, rank, and
regularization. It cannot be substituted into observed-curvature or uncertainty output under the
name “Hessian.” Issue #89 is tagged `gen:G1`/`type:research` and asks whether metric-preconditioned
adjoint optimization or an exact matrix-free HVP provides a defensible speed/convergence gain on
analytical and `GenericOde` fixtures.

## 6a. Round 1: benchmarking the two already-wired companions

Round 1 of issue #89 tests the first two candidates from §6's table, since both were already fully
wired end to end and simply never benchmarked at the fit level: `NaturalGradient`, `Fisher`,
`Euclidean`, `Bfgs`, `Lbfgs`, and `Rbfgs` all compute their gradient through `mantra-fit`'s
`full_gradient`, which is already switchable on `RuntimePolicy.laplace_gradient_backend`, while their
curvature/metric objects are computed independently of that choice. `Rtr` is the sole exception — it
calls the full IFT closure directly for its mandatory trust-region Hessian and, as of this round,
explicitly rejects `laplace_gradient_backend = implicit_adjoint`
(`validate_laplace_gradient_backend_optimizer_compatibility`, `mantra-fit/src/lib.rs`) rather than
silently ignoring it.

**Method.** `cargo run --release -p mantra-fit --example adjoint_gradient_backend_benchmark` (`just
adjoint-gradient-backend-benchmark`) runs each of the six switchable optimizers under both backends,
plus `Rtr` once as a `full_implicit_closure`-only reference, across the four dimension-scaled
fixtures from issues #75/#84 (`validation/optimizer_scaling/fixtures/`, `D = 5, 8, 11, 13`), at the
same `gradient_tolerance = objective_tolerance = 1e-4`, `max_iterations = 30` used by
`optimizer_ablation_benchmark.rs`. Full results:
[`reports/gradient_backend_optimizer_scaling_benchmark.json`](reports/gradient_backend_optimizer_scaling_benchmark.json).

**Result: a real, substantial, dimension-persistent wall-time win for every switchable optimizer
except `NaturalGradient` — which shows no win, and a growing regression.**

`ImplicitAdjoint` / `FullImplicitClosure` wall-time ratio per optimizer (lower is faster under the
adjoint backend; iteration counts were bit-identical between backends for every row except `rbfgs`
at tiers 3-4 and `fisher` at tier 4, where they differ by 1-2 iterations — floating-point-level
path divergence once curvature/gradient values differ at the last decimal, not a correctness gap;
see §3's independent equality checks):

| Optimizer | Tier 1 (D=5) | Tier 2 (D=8) | Tier 3 (D=11) | Tier 4 (D=13) |
|---|---:|---:|---:|---:|
| `fisher` | 0.44 | 0.24 | 0.23 | 0.53 |
| `lbfgs` | 0.33 | 0.24 | 0.25 | 0.85 |
| `rbfgs` | 0.35 | 0.23 | 0.83 | 1.01 |
| `bfgs` | 0.39 | 0.39 | 0.53 | 0.95 |
| `euclidean` | 0.47 | 0.27 | 0.37 | 0.94 |
| `natural-gradient` | 0.92 | 1.16 | 1.12 | 1.52 |

Tier 1-3 wins are large (2-4x faster) and consistent in direction across every switchable optimizer
but `natural-gradient`. Tier 4's ratios move back toward parity (and past it for several
optimizers) for two compounding reasons disclosed rather than smoothed over: several tier-4 runs
did not converge within the shared 30-iteration budget on *either* backend (so the comparison is
"wall time for a fixed iteration count," not "wall time to a fixed tolerance," for those rows —
`fisher`, `natural-gradient`, `euclidean`, `lbfgs`, `rbfgs` all show `converged: false` on at least
one backend at tier 4), and single-run wall-clock timings at this fixture's largest, slowest tier
(multi-second per run) are more exposed to ordinary machine load noise than the sub-second tiers
1-3. The `bfgs`/`rtr` rows that do converge at tier 4 still finish in comparable or fewer iterations
under `ImplicitAdjoint`, consistent with tiers 1-3's direction, just with a smaller wall-time margin.

**`natural-gradient` is not a good `ImplicitAdjoint` pairing today, and the cause is a genuine,
disclosed implementation gap, not adjoint-gradient overhead.** `fit_natural_gradient`'s Omega/residual
blocks use *observed* diagonal curvature (`omega_and_residual_diagonal_curvature`,
`mantra-fit/src/lib.rs`), which calls `evaluate_cached_closure` — and that helper always calls
`population_laplace_nll_implicit_function_theorem_closure_cached`, the full closure, **regardless of
`policy.laplace_gradient_backend`**. So under `ImplicitAdjoint`, `fit_natural_gradient` pays for both
a full closure evaluation (for its own curvature) and a separate adjoint gradient evaluation (for
`full_gradient`'s gradient) — strictly more work than `FullImplicitClosure` alone, which reuses one
closure call for both via `CLOSURE_CACHE`. This is not the silent-no-op class of bug the `Rtr` guard
closes (the policy *is* honored — `full_gradient`'s branch genuinely uses the adjoint path — it's
simply redundant with a curvature call this optimizer independently needs), so it is disclosed here
as a benchmark finding rather than fixed as a validation guard in this round.

**Decision: positive, not yet a production default.** `Fisher`, `Euclidean`, `Bfgs`, `Lbfgs`, and
`Rbfgs` paired with `ImplicitAdjoint` give a real, mechanism-explained (not noise) fit-level
wall-time reduction at small-to-moderate joint dimension (tiers 1-3, `D` up to 11); `NaturalGradient`
should not be paired with `ImplicitAdjoint` under the current implementation. This does not yet
justify changing `RuntimePolicy::default()`'s `laplace_gradient_backend`, both because tier 4's
larger-dimension evidence is confounded by non-convergence within the shared iteration budget (so
the dimension-scaling claim is only cleanly confirmed through `D = 11`) and because — per issue
#123's precedent — a wall-time result on four fixtures does not by itself establish a new default
is correct across the broader model space `mantra-fit` supports.

**Follow-ups (not resolved by round 1):**

1. Re-run tier 4 (and higher-dimension fixtures generally) with a larger iteration budget or a
   looser tolerance so the comparison is genuinely wall-time-to-convergence rather than
   wall-time-for-a-fixed-budget, to confirm whether the win keeps growing with `D` past 11 or
   plateaus/reverses the way tier 4's raw numbers suggest.
2. A memory-footprint axis (peak RSS, matching `optimizer_scaling_benchmark.rs`'s
   `memory-benchmark` feature, deliberately not built in round 1) — fourth-order tensor avoidance
   should show up there even where wall time doesn't move much (tier 4).
3. Whether any win compounds at `GenericOde`/`mm_stiff` fixture scale once #149 (the non-PD
   conditional-mode Hessian blocking that fixture's Laplace-objective truth point) is fixed.
4. Whether `fit_natural_gradient`'s Omega/residual curvature could be made backend-aware (e.g. an
   expected-information alternative to the observed diagonal it uses today) so it, too, benefits
   from `ImplicitAdjoint` — a genuine follow-up capability, not scoped into round 1.
5. The exact directional implicit-adjoint HVP (§6's third candidate) remains explicitly deferred,
   contingent on a future round showing a convergence-quality or robustness gap that only
   trust-region/Newton-CG-grade curvature could close — not scoped merely because candidates 1-2
   are now benchmarked. `matrix_free.rs`'s existing `directional_laplace_hessian_vector_product` is
   a different, already-validated capability (a central-finite-difference HVP through the *full*
   closure), not this candidate.

This is complementary to, not overlapping with, issue #146's chart-informed diagonal reparametrization
(`validation/logdet_chart_curvature_spike/README.md`): #146 shrinks the same 3rd-order tensor
`ImplicitAdjoint` depends on via a curvature-informed chart change, with a modest (single-digit to
low-double-digit percent), solver-dependent ODE-solve-cost payoff; this round instead measures the
already-existing choice of which curvature companion to pair with the (unmodified) adjoint gradient
at the optimizer level. Neither depends on the other.

## 7. Production boundary

The runtime policy serializes `full_implicit_closure` (default) or `implicit_adjoint`; the matching
CLI values are `full-implicit-closure` and `implicit-adjoint`. Curvature requests continue through
the full fourth-order IFT closure. Every
result retains the objective, chart, random-effect treatment, observation model, censoring,
missingness, and failure provenance. Neither backend changes model grammar execution or claims
NONMEM/FOCEI compatibility.
