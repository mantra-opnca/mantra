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
| Declared expected/observed information operator | Riemannian metric or preconditioner used to raise the gradient covector | the realized-data observed Hessian unless explicitly requested as that operator | existing geometry/optimizer capability |
| BFGS, L-BFGS, or Riemannian BFGS | Secant approximation accumulated from exact gradients | an information operator or exact curvature report | existing optimizer capability |
| Directional implicit-adjoint HVP | Potential exact action $v\mapsto \nabla^2\ell^{\mathrm{Lap}}v$ without a dense matrix | implemented or validated today | scoped research in [issue #89](https://github.com/jprybylski/mantra/issues/89) |

Using an information operator as a metric can yield a Hessian-like *step direction*, but the report
must retain that operator's expectation, chart, random-effect treatment, approximation, rank, and
regularization. It cannot be substituted into observed-curvature or uncertainty output under the
name “Hessian.” Issue #89 is tagged `gen:G1`/`type:research` and asks whether metric-preconditioned
adjoint optimization or an exact matrix-free HVP provides a defensible speed/convergence gain on
analytical and `GenericOde` fixtures.

## 7. Production boundary

The runtime policy serializes `full_implicit_closure` (default) or `implicit_adjoint`; the matching
CLI values are `full-implicit-closure` and `implicit-adjoint`. Curvature requests continue through
the full fourth-order IFT closure. Every
result retains the objective, chart, random-effect treatment, observation model, censoring,
missingness, and failure provenance. Neither backend changes model grammar execution or claims
NONMEM/FOCEI compatibility.
