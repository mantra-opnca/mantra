# First-order and lower-Laplace objectives (issue #222)

MANTRA's default population objective is `LaplaceContinuous`. Issue #222 adds the lower-order
objectives an NLME tool is expected to offer, each as a separately named, declared approximation:
a choice in the analysis request, never in the model package, and never a claim of compatibility
with another tool's FO, FOCE or FOCE-I.

| objective | what it is | latent treatment | optimized by |
|---|---|---|---|
| `FirstOrderGaussianContinuous` (issue #305) | Gaussian law of the records linearized at `eta = 0` | none: no mode search | `full-fisher-rao-trust-region` |
| `FirstOrderConditionalGaussianContinuous` | Gaussian law linearized at each subject's exact conditional mode | the `LaplaceContinuous` mode search, differentiated through | `full-fisher-rao-trust-region` |
| `LaplaceExpectedCurvatureContinuous` | one-node Laplace term with the expected-information curvature | the `LaplaceContinuous` mode search; its exact Hessian defines the mode's sensitivity | every optimizer that takes a marginal approximation (`rtr` the default) |
| `PriorMomentGaussianContinuous` (research pilot) | Gaussian with the records' prior moments under a fixed Gauss-Hermite rule | none: a fixed rule in the prior's whitened coordinates | `full-fisher-rao-trust-region` |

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

**What the conditional law is.** Its expansion point `eta_hat` depends on the subject's own data,
so the Gaussian expression evaluated at it is not a density normalized as a function of `y`: it is a
local working criterion, like every conditional-mode linearization (Wolfinger and Lin 1997). Its
Fisher information is the information of the Gaussian law *with the expansion point held where the
data put it*, differentiated through that point's dependence on the parameters. It is not the
information of a normalized model of `y`. Read its covariance as the curvature of that criterion
under that law's own expectation. The law at `eta = 0` has a fixed expansion point and is a
normalized density of `y`.

A subject fails by name and stays in the denominator when its mode search did not converge, or when
its conditional Hessian had no factor at the mode (no exact `S`). Censored and aggregate records fail
their subject as under FO, and the plan-level refusals are FO's.

Evaluate either law with:

```sh
mantra evaluate-population MODEL EVENTS --population-objective first-order-conditional-gaussian-continuous
```

A linearized law's covariance couples each subject's records across endpoints, so it has no
endpoint terms: its objective decomposition (issue #225, `docs/objective-decomposition.md`) is
`unavailable` by name (`joint_gaussian_law`).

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
  dOFV) for these objectives, and honours `--no-uncertainty` (`docs/first-order-recovery.md`).

## The expected-curvature Laplace term

`LaplaceExpectedCurvatureContinuous` is a `MarginalApproximation`, an analysis request beside
`AdaptiveGaussHermiteContinuous` (`--expected-curvature` on `mantra fit`). Per subject:

$$
\ell_i = Q_i(\hat\eta_i) + \tfrac12 \ln\left|\Omega^{-1} + \sum_j w_j g_j g_j^T\right| - \tfrac{q}{2}\ln 2\pi ,
$$

- `eta_hat` is the exact conditional mode, from the `LaplaceContinuous` search unchanged.
- `g_j = d f_j / d eta` is the record's prediction gradient.
- `w_j` is its Fisher weight (`ResidualError::fisher_weight_for_record`). For the built-in normal
  family that is `1/V + 1/2 (V'/V)^2`, so the residual variance's own dependence on the prediction
  is included. For a log-normal record it is `1/(sigma f)^2`.

The engine reads `ln|H_E|` in the prior's whitened basis, as it reads the Laplace term's
(`mantra-engine/src/expected_curvature.rs`). The exact conditional Hessian still defines the mode's
sensitivity, so a subject whose exact Hessian has no factor at the mode fails as under
`LaplaceContinuous` (issue #276). The result keeps that Hessian's log-determinant in
`hessian_log_determinant` and records `ln|H_E|` beside it.

**Derivatives.** The gradient and the observed Hessian are exact
(`mantra-information/src/expected_curvature_closure.rs`). In the basis that moves with Omega's chart
the term is the profiled conditional objective plus `psi = 1/2 ln|I + sum_j w_j G_j G_j^T|`, with
`G_j = d p_j / d w`.

- The profiled part is the shared Laplace closure's.
- `psi` is differentiated through the mode with its first sensitivity and its second derivative
  (`mode_second_derivative`, shared with the Laplace closure).
- `M`'s partials come from each record's prediction jet, composed through the same
  `MovingBasis::compose`, and from a closed-form weight in the prediction and the residual scales.
- The gradient reads second-order prediction jets and the Hessian third-order ones: one order below
  the exact Laplace closure.
- **One kernel pass per order.** The gradient takes the observation value from the shared closure
  and runs no third-order pass. The Hessian runs one third-order pass (graded `Hessian`), whose
  records give both the curvature term's partials and the conditional objective's jet. Before, it
  simulated each subject at third order twice. On the FeRx timing cases a single-core `rtr` fit is
  now 15–27% faster on `two_cpt_iv` and `warfarin_ode_laplace`, and faster than `LaplaceContinuous`
  there. The small analytical cases still take about 1.4× Laplace's time
  (`validation/ferx/README.md`, timing section).

**Scope.** Every scope other than single-level subject random effects, the built-in normal family
and log-normal residuals, and observed records is refused by name:

- occasion and group hierarchy, `iov_lumped`, population mixtures and residual-effect bindings;
- FREM covariates, held-zero variances and `shrink_to_prior_mean`;
- observed lags and custom likelihoods;
- free omega-cell reads;
- the implicit-adjoint gradient backend and `rtr_curvature: adaptive`.

Censored and aggregate records fail their subject by name.

On a linear model with an additive residual the expected curvature is the exact one, so the objective
is `LaplaceContinuous`'s there.


Its objective decomposition (issue #225) carries an `expected_curvature_correction`,
`1/2 ln|H_E| - q/2 ln 2 pi`, in place of the observed Laplace correction; the endpoint terms and the
prior are the exact mode's.
## The prior-moment Gaussian law (research pilot)

`PriorMomentGaussianContinuous` is the pilot proposed on issue #222 (2026-10-28). It is a Gaussian
projection of each subject's marginal observation law, and a separately named law: not an
approximation of the Laplace term, nor of the marginal likelihood, and not a relabelled FO law.

With `eta = B(c) w`, where `B B^T = Omega` is the basis that moves with Omega's chart, and
`w ~ N(0, I)`:

$$
m_i = \sum_k \omega_k f_i(B w_k), \qquad
V_i = \sum_k \omega_k (f_i(B w_k) - m_i)(f_i(B w_k) - m_i)^T + R, \qquad
y_i \sim N(m_i, V_i).
$$

**The rule.** `(w_k, omega_k)` is a fixed product Gauss-Hermite rule in the prior's whitened
coordinates, written in closed form with positive weights:

- three points per dimension, `{-sqrt 3, 0, sqrt 3}` with `{1/6, 2/3, 1/6}` (the default);
- or five (`--prior-moment-nodes 5`).

The rule defines the objective and never changes as the parameters move. The declaration records
the rule, the factor and its orientation, the eta order, the observation scale and the reduction
order (node order, the strict reduction).

**What exact moments buy.** With exact moments, `N(m, V)` is the Gaussian closest to the marginal
law in `KL(p || q)`. Matching two moments says nothing about tails, censoring probabilities or
held-out log score: that is what the pilot's comparison measures.

**Derivatives.** They are exact for the finite rule (`mantra-information/src/prior_moment_gaussian.rs`).
The nodes are fixed in `w`, so each coordinate moves the moments differently:

- a fixed effect moves `f(B w_k)` through its own sensitivity;
- an Omega chart coordinate moves it through `d eta_k / d c_a = (dB/dc_a) w_k`;
- an additive scale moves only `R`.

The score and the full expected Fisher information of `N(m, V)` come from the first-order laws' own
assembly (`law_value_and_score`, `law_information`). A fit is a final estimate of this law, with
the law's own Fisher information as its covariance, as for the first-order laws above.

**Scope.** The plan must be single-level, with at most three random effects, no `same` replica and
no held group, and an `additive_normal` residual on every endpoint. Anything else is refused by
name. A mean-dependent residual would have to enter as `E_w[R(w)]`, never `R(0)` or a working
variance, and is not built. Censored and aggregate records fail their subject. A node whose
predictions fail fails its subject by name (`node_evaluation`). A failed subject stays in the
denominator, and no partial objective is reported.

**Gates.** They are in `crates/mantra-information/tests/prior_moment_gaussian.rs`:

- On a linear model with an additive residual, the law is the FO law (value, score and Fisher, to
  rounding).
- The value matches the independent reference (`mantra-reference/src/prior_moment.rs`: its own
  Newton-iterated rule, factor and solve). The plausible wrong law, the zero-centred mean, misses it
  by more than 0.01 nats.
- The score matches central differences on every block, Omega included, also at a nearly singular
  Omega.
- The Fisher matches the law's information assembled from the reference's moments by central
  differences.
- The three-point value is the closed form for an exponential effect, and five points are closer to
  the exact moments.
- The evaluation is bitwise thread-invariant, and the refusals hold.

The preregistered comparison with the other objectives is `validation/prior_moment_gaussian/`.

## Which consumers accept each objective

| consumer | `FirstOrderGaussianContinuous` / `FirstOrderConditionalGaussianContinuous` / `PriorMomentGaussianContinuous` | `LaplaceExpectedCurvatureContinuous` |
|---|---|---|
| `mantra evaluate-population` | `--population-objective` (`--prior-moment-nodes` for the pilot) | no |
| `mantra fit` | `full-fisher-rao-trust-region` | `rtr`, `bfgs`, `lbfgs`, `rbfgs`, `natural-gradient`, `fisher`, `euclidean`, and the population searches `gage`, `cma-es`, `multistart`, `ess` by ranking (`--expected-curvature`) |
| uncertainty | the law's own Fisher information, in the result | the observed Hessian of the objective (`ObservedExpectedCurvatureHessian`); SIR through the same field |
| conditional-Hessian audit | conditional law only | yes (the exact Hessian, which defines the mode) |
| `fit-pipeline` stage | yes | yes |
| geometry, identifiability, surface exploration, covariate score screening, saddle audit | refused by name | refused by name |

## Evidence

- `crates/mantra-information/tests/first_order_conditional_gaussian.rs`: the conditional law's
  value against a dense density built from plain predictions; the score against central differences
  that re-solve every mode (a score holding the mode fixed fails); the linear model; mode failures;
  thread invariance.
- `crates/mantra-information/tests/expected_curvature_closure.rs`: value, gradient and Hessian
  against central differences of the engine's value; the linear model; a mean-dependent variance;
  refusals; thread invariance.
- `crates/mantra-information/tests/lower_laplace_reference.rs`: both terms against the independent
  reference (`mantra-reference/src/lower_laplace.rs`), with each plausible wrong variant (no
  variance information in the weight, the residual variance at the mode, an unshifted mean) far
  from production.
- `crates/mantra-fit/tests/expected_curvature_fit.rs`: every routed optimizer stationarizes the
  expected-curvature gradient while the Laplace gradient there stays visibly nonzero.
- `crates/mantra-fit/tests/first_order_estimates.rs`: a first-order fit's covariance is the inverse
  of the law's own Fisher information.
- `validation/ferx/`: the fixed-point, fit and recovery comparison with FeRx's FO-type methods.
