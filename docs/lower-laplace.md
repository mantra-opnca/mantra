# First-order and lower-Laplace objectives (issue #222)

MANTRA's default population objective is `LaplaceContinuous`. Issue #222 adds the lower-order
objectives an NLME tool is expected to offer, each as a separately named, declared approximation:
a choice in the analysis request, never in the model package, and never a claim of compatibility
with another tool's FO, FOCE or FOCE-I.

| objective | what it is | latent treatment | optimized by |
|---|---|---|---|
| `FirstOrderGaussianContinuous` (issue #305) | Gaussian law of the records linearized at `eta = 0` | none: no mode search | `full-fisher-rao-trust-region` |
| `FirstOrderConditionalGaussianContinuous` | Gaussian law linearized at each subject's exact conditional mode | the `LaplaceContinuous` mode search, differentiated through | `full-fisher-rao-trust-region` |

## The linearized laws

Both laws come from one builder (`mantra-information/src/linearization.rs`). Linearizing the
observation model in the random effects at a point `eta_0` gives, over a subject's observed
records,

$$
y \sim N\left(f(\theta, \eta_0) - J \eta_0,\; J \Omega J^T + R\right), \qquad J = \partial f / \partial \eta \text{ at } \eta_0 .
$$

The caller declares the point and the residual term. The two objectives read the observation
variance `R = diag(Var(y | mu))` at the population prediction `f(theta, 0)`. A fit's metric blocks
read the working variance `1 / fisher_weight` at the conditional modes. These are different
quantities wherever the variance depends on the mean, and neither is read for the other.

- At `eta_0 = 0` the law is the first-order (FO) law (`docs/first-order-recovery.md`).
- At `eta_0 = eta_hat(theta)`, the subject's exact conditional mode, the residual variance stays at
  the population prediction: it does not move with the random effects (the no-interaction
  convention).

Every derivative of the conditional law is total. The mode moves with every coordinate, so with
`S = d eta_hat / d theta` from the implicit function theorem (the shared Laplace closure, in the
basis that moves with Omega's chart):

$$
\partial_a J = J_{\theta_a} + J_\eta S_a, \qquad \partial_a \mu = f_{\theta_a} - (\partial_a J)\, \hat\eta ,
$$

The `J S_a` of `f`'s own total derivative cancels the one of `J eta_hat`. The score and the full
Fisher information of the same law come from one differentiated-law assembly. Holding the mode
fixed in the score is the plausible wrong form; the finite-difference test of the score fails on
it (`crates/mantra-information/tests/first_order_conditional_gaussian.rs`).

A subject fails by name and stays in the denominator when its mode search did not converge, or when
its conditional Hessian had no factor at the mode (no exact `S`). Censored and aggregate records fail
their subject as under FO, and the plan-level refusals are FO's.

Evaluate either law with:

```sh
mantra evaluate-population MODEL EVENTS --population-objective first-order-conditional-gaussian-continuous
```

## Fits are final estimates of the named law

```sh
mantra fit MODEL EVENTS --optimizer full-fisher-rao-trust-region \
  --population-objective first-order-conditional-gaussian-continuous
```

A fit of either law writes a `mantra.stage-result`. It is a final estimate of that named law, and a
pipeline stage may start from it.

- **Uncertainty.** The covariance is the inverse of the same law's Fisher information at the fitted
  point (`mantra-fit/src/first_order/uncertainty.rs`). It is not the step's metric, which lifts an
  uninformed covariance coordinate so that a step exists. The information is factored first with no
  ridge and reported (issue #106). Only full numerical rank gives a qualified report; any other
  metric takes the uncertainty pipeline's ridge schedule and says so. Natural-scale standard errors
  come from the delta method through the chart the Laplace reports use.
- **Conditional law only.** Its result also carries each subject's conditional mode and the audit
  of their conditional Hessians (issue #271), under the objective's name.
- **Refusals.** A reader of a marginal fit refuses either result by name: it is not an estimate of
  a marginal objective. `mantra fit` refuses a marginal fit's uncertainty options (request, draws,
  dOFV) for these objectives.
