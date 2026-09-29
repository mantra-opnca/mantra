# `omega` and `sigma` expression leaves (issue #97)

Two numeric leaves let an expression read the model's own variability: `omega` a covariance cell of
the subject-level block, `sigma` a residual parameter, each with a **mandatory** `form`
(`variance`/`sd` for `omega`, where off the diagonal that is covariance/correlation;
`scale`/`variance` for `sigma`) so the two scales are never conflated. The grammar and the
derivative contract are in [`docs/model-ir.md`](../../docs/model-ir.md); this directory is the
evidence that the leaves are *differentiated*, not merely evaluated.

Regenerate: `just omega-sigma-leaves` (the smoke run committed here) or
`just omega-sigma-leaves-full` (24 seeds). Every-commit tests:
`cargo test -p mantra-engine --test sigma_leaf_derivatives`, `-p mantra-information --lib omega`,
`-p mantra-reference --test omega_sigma_leaves`, `-p mantra-cli --test omega_sigma_leaf_cli`,
`-p mantra-fit --test omega_sigma_recovery` (the multi-seed ones under `just check-heavy`), and the
PharmPy adapter's `test_roundtrip.py`.

## Why a differentiable leaf, and how it is differentiated

A lognormal individual parameter `P exp(eta)` has median `P` and mean `P exp(Omega/2)`. A modeler who
wants the population **mean** as the estimated parameter has to write the variance into the
expression; with correlated etas the mean of a rate constant `k = CL / V` reads a covariance. A
lognormal residual likewise has median-scale prediction `f` and mean `f exp(sigma^2/2)`. Without the
leaves that expression cannot be written, and a plain `fixed` read of a residual parameter compiled
but was silently a constant in every gradient.

Both leaves have to be differentiable, because the fit moves the covariance and the residual scale.
The structural kernels seed `[fixed; eta]`, and the Laplace closures assume `Omega` enters only
through the eta prior. Rather than widen every kernel, a leaf read is promoted to a coordinate the
unchanged machinery already differentiates and folded back exactly:

- **`sigma`.** Each read gets a shadow `fixed` coordinate seeded through the residual coordinate's own
  chart; the engine's joint derivative functions run on that plan and fold every shadow axis onto the
  residual coordinate at orders 2, 3 and 4 (`HigherOrderDual::fold`, a sum over the local index tuples
  that land on one slot).
- **`omega`.** Each free cell becomes a fixed coordinate on the identity chart; the Laplace closures
  return the exact partial gradient `g` and Hessian `H` in `[fixed; cells; residual; omega]`, and
  `grad F = T' g`, `Hess F = T' H T + sum_k g[cell k] Hess c_k`, where `c_k` are the cell functions of
  the log-Cholesky chart. Only first and second chart derivatives are needed. `same` replicas alias
  their source through the chart's expansion; a cell in a held group is a constant.

## Derivative checks

The exact Laplace gradient and Hessian of a model that reads the leaf, against central differences of
the objective that re-optimizes every subject's conditional mode at each perturbed point, and the
engine's dense third and fourth order joint tensors through a `sigma` read against central differences
of the next-lower order. Measured at the start plans, away from any optimum.

| quantity | model | coordinates | max relative error |
|---|---|---|---|
| Laplace gradient | `omega_variance_form` | 7 | 4.22e-08 |
| Laplace hessian | `omega_variance_form` | 7 | 6.67e-07 |
| Laplace gradient | `omega_sd_form` | 7 | 4.22e-08 |
| Laplace hessian | `omega_sd_form` | 7 | 6.67e-07 |
| Laplace gradient | `sigma_variance_form` | 6 | 1.33e-08 |
| Laplace hessian | `sigma_variance_form` | 6 | 2.55e-07 |
| joint order-3 tensor | `sigma_variance_form` | 6 | 9.65e-09 |
| joint order-4 tensor | `sigma_variance_form` | 6 | 1.00e-08 |

![Derivative checks](assets/derivative_checks.png)

The same checks run every commit on a replicated ("same") covariance, on the simultaneous optimizer's
joint blocks and log-determinant jet at a carried `eta`, and on the matrix-free Hessian-vector product
against the dense Hessian, column by column.

## Parameter recovery (primary evidence)

Cohorts of 80 subjects are drawn by a generator that owes nothing to the engine (its own
xorshift, closed-form truth), then fitted through the default `Rtr` from a start perturbed off the truth on every parameter. Truth:
omega scenario `K_MEAN = 0.2`, `Omega = [[0.25, 0.04], [0.04, 0.16]]` (so the median-scale rate constant is
`0.1696`, -15.2% from the mean); sigma scenario `V_mean = 20.0`, lognormal
`sigma = 0.5` (median-scale volume 22.66, +13.3% from the mean). Each
scenario is fitted with the leaf model, a **naive control** that omits the correction, and a
**wrong-form control** that reads the other form of the same cell/parameter.

### `omega`: mean-scale rate constant `K_MEAN`

| model | median K_MEAN bias | IQR | converged | max gradient norm |
|---|---|---|---|---|
| leaf, variance form | -2.7% | -5.9% to +7.0% | 8/8 | 1.6e-05 |
| leaf, SD/correlation form | -2.7% | -5.9% to +7.0% | 8/8 | 1.6e-05 |
| naive (no leaf) | -18.3% | -21.5% to -11.0% | 8/8 | 8.8e-07 |
| wrong form | +8.2% | +3.5% to +36.6% | 8/8 | 8.9e-06 |

### `sigma`: mean-scale volume `V`

| model | median V bias | IQR | converged | max gradient norm |
|---|---|---|---|---|
| leaf, variance form | -0.1% | -1.6% to +1.9% | 7/8 | 1.6e-04 |
| naive (no leaf) | +13.7% | +12.8% to +16.8% | 8/8 | 1.3e-04 |
| wrong form | -11.8% | -13.2% to -10.1% | 7/8 | 1.4e-05 |

![Recovery](assets/recovery.png)

The leaf recovers the mean-scale parameter; the naive control estimates the median-scale one, off by
exactly the factor the leaf supplies; and reading the wrong form of the same cell or parameter is a
different, wrong model (the reason `form` has no default). The variance form and the SD/correlation
form of the same quantity are one model and give identical fits.

## The leaf fit is the naive fit, reparametrized

Written correctly, the leaf is a reparametrization of the naive model: `K_mean = K_median exp(Var/2)`
at the fitted covariance (`Var = Omega_CC + Omega_VV - 2 Omega_CV`), `V_mean = V_median exp(-sigma^2/2)`
at the fitted residual, and the maximized Laplace objective is unchanged. A gradient that missed
`d(prediction)/d(omega, sigma)` would stop somewhere else and fail one of the two, on every seed.

| leaf | seeds | max estimate relation error | max objective difference |
|---|---|---|---|
| `omega` (variance vs naive) | 8 | 7.0e-06 | 1.9e-06 |
| `sigma` (variance vs naive) | 8 | 7.8e-06 | 6.1e-06 |
| `omega` (variance form vs SD/correlation form) | 8 | 8.5e-15 | - |
| `sigma` (scale form vs `V exp(-sigma/2)`) | 8 | 2.1e-06 | - |

![Equivalence](assets/equivalence.png)

## What is and is not differentiated

Differentiated: the plain single-level Laplace chain, through every optimizer built on it (dense
exact-Hessian `Rtr`, `Rtr` with the matrix-free Hessian-vector operator, the simultaneous optimizer,
BFGS/L-BFGS/RBFGS and the first-order optimizers). Rejected by name rather than treated as a constant:
every information *report*, the directional/adjoint sensitivity primitives, and a read next to an
occasion/period/group tier, `iov_lumped`, a `population_mixture` or a `hidden_markov_likelihood`
endpoint.

Two honest limits of what is differentiated. The trust-region **metric** (`Rtr`'s block-diagonal
Fisher-type norm) accepts a read but omits `d(prediction)/d(omega, sigma)`, exactly as it already omits
every cross-block term; it shapes the step, not where a fit stops, and the gradient and Hessian that
decide that are exact. Where the read couples a fixed and a residual parameter strongly the metric can
leave a fit a hair over the gradient tolerance at the right optimum, which is why the wrong-form
control's convergence count above can fall below its fit count while its objective matches the naive
model's. And the expected-information reports assume the mean is free of `omega` and `sigma`, so they
refuse a model that reads either instead of reporting an information that omits the term.
