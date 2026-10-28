# Lower-Laplace objectives (issue #222)

Issue #222 adds two objectives beside `FirstOrderGaussianContinuous` (issue #305):

- `FirstOrderConditionalGaussianContinuous`: the Gaussian law of each subject's records linearized at
  its exact conditional mode, differentiated through it, with the residual variance at the population
  prediction.
- `LaplaceExpectedCurvatureContinuous`: the one-node Laplace term at the exact mode with the
  conditional Hessian replaced by the expected information
  $\Omega^{-1} + \sum_j w_j g_j g_j^T$.

They are named approximations, defined in `docs/lower-laplace.md`. Neither is a claim of
compatibility with another tool's FOCE or FOCE-I. The comparison with FeRx's own methods is in
`validation/ferx/README.md`.

Everything here comes from one report, `reports/lower_laplace_evidence.json`, written by
`crates/mantra-fit/examples/lower_laplace_evidence.rs` (`just lower-laplace`, on demand, about 15 s
after the release build). The tables are rendered by `validation/scripts/render_lower_laplace.py`,
which fails when a bound stated here no longer holds. The fixtures are
`validation/design_information/fixtures`: a linear mixed model and a one-compartment oral model
with combined, proportional and log-normal residuals.

## Accuracy

![Accuracy](assets/lower_laplace_accuracy.png)

**Derivatives.** Each exact derivative is compared with central differences (step `1e-5` in chart
coordinates) of the same objective's own value, with every conditional mode re-solved:

- the conditional law's score;
- the expected-curvature closure's gradient;
- its observed Hessian, differenced from the closure's own gradient.

A score that held the mode fixed (the plausible wrong form) is off by a factor of about two on the
combined fixture. The test suite holds it to failing
(`crates/mantra-information/tests/first_order_conditional_gaussian.rs`), as it does a Hessian
without the mode's second derivative (`tests/expected_curvature_closure.rs`).

<!-- derivatives:start -->
| fixture | objective | quantity | coordinates | worst relative error |
|---|---|---|---:|---:|
| `combined` | expected-curvature Laplace | gradient | 11 | 3.9e-10 |
| `combined` | expected-curvature Laplace | observed Hessian | 11 | 4.5e-9 |
| `combined` | conditional FO law | score | 11 | 3.4e-10 |
| `proportional` | expected-curvature Laplace | gradient | 10 | 3.0e-10 |
| `proportional` | expected-curvature Laplace | observed Hessian | 10 | 1.4e-8 |
| `proportional` | conditional FO law | score | 10 | 2.6e-10 |
| `lognormal` | expected-curvature Laplace | gradient | 10 | 2.8e-10 |
| `lognormal` | expected-curvature Laplace | observed Hessian | 10 | 1.1e-8 |
| `lognormal` | conditional FO law | score | 10 | 3.0e-10 |
<!-- derivatives:end -->

**The independent reference.** Each subject's term is compared with `mantra-reference`'s
`lower_laplace`, which shares no algorithm with production. It takes the predictions as a plain
function of the random effects. Its mode comes from damped Newton on differences, its Jacobian and
the variance's slope from differences, and its determinants from Gauss-Jordan. Each plausible wrong
implementation is far from production on every subject:

- a Fisher weight without the variance's own information `1/2 (V'/V)^2`;
- the conditional law's residual variance at the mode instead of the population prediction;
- its mean without the `- J eta_hat` shift.

<!-- reference:start -->
| objective | subjects | worst difference to the reference (nats) | wrong variant | closest that variant comes (nats) |
|---|---:|---:|---|---:|
| expected-curvature Laplace | 6 | 1.3e-8 | weight without the variance's information | 2.8e-2 |
| conditional FO law | 6 | 1.6e-7 | mean without - J eta_hat | 2.0e-3 |
| conditional FO law | 6 | 1.6e-7 | residual variance at the mode | 6.7e-3 |
<!-- reference:end -->

## How the objectives differ

![Objectives](assets/lower_laplace_objectives.png)

The four population objectives at each fixture's own point:

<!-- objectives:start -->
| fixture | Laplace | expected-curvature Laplace | conditional FO law | FO law |
|---|---:|---:|---:|---:|
| `lmm` | 4.615606 | 4.615606 | 4.615606 | 4.615606 |
| `combined` | 2.876799 | 2.848898 | 2.743750 | 2.839296 |
| `proportional` | 3.225186 | 3.178378 | 2.938701 | 3.103343 |
| `lognormal` | 3.103335 | 3.103335 | 3.103335 | 3.103332 |
<!-- objectives:end -->

On the linear mixed model, with an additive residual, every linearization is exact and the expected
curvature is the observed one, so all four are the exact marginal and agree to rounding. On the
log-normal fixture the observations sit at the typical individual's prediction on the log scale.
Every conditional mode is zero to four decimals, so the four expansions nearly coincide, and the
values agree to the size of the modes. Where the variance depends on the mean (combined,
proportional) they separate:

- the expected curvature carries the variance's own information, which the exact Hessian reads from
  the realized residuals;
- the conditional law keeps the residual variance at the population prediction.

The left panel follows the four along one Omega coordinate of the proportional fixture.

## Fitting

The right panel above, and the table below, show every optimizer that takes a marginal approximation
fitting `LaplaceExpectedCurvatureContinuous` on the sparse, noisy population of
`crates/mantra-fit/tests/agq_fit.rs` (14 subjects, two samples each). For each fit:

- the exact gradient of the fitted objective at the fit;
- the exact gradient of `LaplaceContinuous` at the same point.

A fit that had optimized Laplace under the other name would show the reverse.

<!-- optimizers:start -->
| optimizer | iterations | objective | \|gradient\| of the fitted objective | \|gradient\| of LaplaceContinuous |
|---|---:|---:|---:|---:|
| `rtr` | 6 | 124.912742 | 1.2e-6 | 7.0e-1 |
| `bfgs` | 9 | 124.912742 | 6.5e-7 | 7.0e-1 |
| `lbfgs` | 9 | 124.912742 | 3.3e-5 | 7.0e-1 |
| `rbfgs` | 11 | 124.912742 | 3.1e-6 | 7.0e-1 |
| `natural-gradient` | 62 | 124.912742 | 7.5e-5 | 7.0e-1 |
| `fisher` | 62 | 124.912742 | 7.2e-5 | 7.0e-1 |
| `euclidean` | 14 | 124.912742 | 7.9e-5 | 7.0e-1 |
<!-- optimizers:end -->

## Estimates and uncertainty

![Estimates](assets/lower_laplace_estimates.png)

The same population fitted under each objective:

- the two marginal approximations by `rtr`, with the uncertainty report's covariance from the
  objective's own observed Hessian;
- the two first-order laws by `full-fisher-rao-trust-region`, with the covariance from the inverse
  of the law's own Fisher information (`docs/lower-laplace.md`).

<!-- estimates:start -->
| objective | optimizer | parameter | estimate | standard error |
|---|---|---|---:|---:|
| Laplace | `rtr` | KE | 0.3169 | 0.0839 |
| Laplace | `rtr` | SIGMA | 14.8296 | 2.6169 |
| Laplace | `rtr` | omega_variance[ETA_KE] | 0.5954 | 0.3252 |
| expected-curvature Laplace | `rtr` | KE | 0.3040 | 0.0764 |
| expected-curvature Laplace | `rtr` | SIGMA | 14.7245 | 2.5424 |
| expected-curvature Laplace | `rtr` | omega_variance[ETA_KE] | 0.6024 | 0.3189 |
| FO law | `full-fisher-rao-trust-region` | KE | 0.2646 | 0.0430 |
| FO law | `full-fisher-rao-trust-region` | SIGMA | 14.9071 | 2.8138 |
| FO law | `full-fisher-rao-trust-region` | omega_variance[ETA_KE] | 0.5157 | 0.2656 |
| conditional FO law | `full-fisher-rao-trust-region` | KE | 0.3040 | 0.0669 |
| conditional FO law | `full-fisher-rao-trust-region` | SIGMA | 14.7245 | 2.6127 |
| conditional FO law | `full-fisher-rao-trust-region` | omega_variance[ETA_KE] | 0.6024 | 0.3295 |
<!-- estimates:end -->

With an additive residual the conditional law at the mode is the Laplace term with the Gauss-Newton
curvature. So `FirstOrderConditionalGaussianContinuous` and `LaplaceExpectedCurvatureContinuous`
have the same optimum here, and their estimates agree. Their standard errors differ because their
covariances are read from different matrices:

- the conditional law's from the expected information of its law, with the expansion point held
  where the data put it;
- the expected-curvature term's from its observed Hessian.

The FO law, with no conditional modes, sits furthest from Laplace on the fixed effect.
