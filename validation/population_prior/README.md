# Population priors (issue #202)

A fit under a declared population prior minimizes the objective's negative log-likelihood plus the
prior's negative log density: a maximum a posteriori (MAP) estimate, reported as `map(<objective>)`
with both parts (`docs/population-priors.md`). This page is the every-commit evidence that the prior
is the density it declares, that NONMEM's NWPRI reading is the one its own guide's arithmetic gives,
that every estimator minimizes the same function, that the uncertainty under a prior is the
posterior's, and that a prior made from a fit moves a second study toward the pooled analysis.
`just population-prior` regenerates it: the release example `population_prior_evidence` writes
`reports/evidence.json`, `verify_population_prior.py` recomputes every number below that has an
independent oracle with SciPy and asserts every bound the page states, and
`render_population_prior.py` writes the tables.

The preregistered simulation study of how a prior behaves (consistent, conflicting, sparse,
prior-dominated, misspecified and boundary cases) is `PROTOCOL.md` and its reports.

![The shrinkage path and every estimator on the Gaussian update](assets/population_prior.png)

## 1. The densities

Each factor alone, at the oral model's own point (`fixtures/one_compartment_oral.model.json`). The
verifier recomputes each value from the factor's declaration with `scipy.stats` (`truncnorm`,
`norm`, `lognorm`, `t`, `invgamma`, `multivariate_normal`, `invwishart`), to `1e-9` relative. A
natural-measure factor on a log-charted parameter is the density of the value itself: no Jacobian
of the chart is added (the unit test `a_natural_measure_factor_adds_no_jacobian_of_the_fit_chart`
fails if one is). Derivatives are checked against central differences, factor by factor, in
`mantra-fit`'s `population_prior/tests.rs`, and the inverse-Wishart against `mantra-reference`'s
`reference_inverse_wishart_nll`, which works on the covariance matrix with its own determinant and
inverse.

<!-- densities:start -->
| factor | chart coordinates | -log pi at the model's point |
|---|---|---:|
| normal on CL, natural, truncated | `log_CL` | 1.546197 |
| normal on log CL, chart | `log_CL` | -0.385691 |
| lognormal on V, natural | `log_V` | 2.657283 |
| student_t on log Ka, chart | `log_Ka` | 0.369434 |
| half student_t on SIGMA_ADD, natural, truncated | `log_SIGMA_ADD` | -1.729753 |
| inverse_gamma on SIGMA_PROP, natural | `log_SIGMA_PROP` | -1.858310 |
| multivariate_normal on log CL, log V, chart | `log_CL`, `log_V` | -1.570683 |
| multivariate_normal on log CL, log V, by precision x 0.5 | `log_CL`, `log_V` | -1.014284 |
| inverse_wishart on Omega, nwpri | `log_cholesky_diagonal[ETA_CL]`, `cholesky[ETA_V,ETA_CL]`, `log_cholesky_diagonal[ETA_V]`, `cholesky[ETA_KA,ETA_CL]`, `cholesky[ETA_KA,ETA_V]`, `log_cholesky_diagonal[ETA_KA]` | -12.694394 |
| inverse_wishart on Omega, mode, declared out of order | `log_cholesky_diagonal[ETA_CL]`, `cholesky[ETA_V,ETA_CL]`, `log_cholesky_diagonal[ETA_V]`, `cholesky[ETA_KA,ETA_CL]`, `cholesky[ETA_KA,ETA_V]`, `log_cholesky_diagonal[ETA_KA]` | -10.166620 |
<!-- densities:end -->

## 2. NONMEM's NWPRI reading

NONMEM's help calls `$OMEGAP` the mode of the inverse-Wishart, but its 7.5.1 guide (section I.41)
declares an inverse-gamma `(alpha, beta)` prior on a variance as `$SIGMAPD = 2 alpha` and
`$SIGMAP = beta / alpha`. That is exactly a `1 x 1` inverse-Wishart with scale `Psi = df * omega_p`,
the `nwpri` reading. The engine's `nwpri` factor equals SciPy's inverse-gamma at every point:

<!-- nwpri-identity:start -->
| alpha | beta | variance | -log pi (nwpri, df = 2 alpha, omega_p = beta / alpha) |
|---:|---:|---:|---:|
| 2.5 | 0.3 | 0.05 | -1.190448 |
| 2.5 | 0.3 | 0.16 | -1.244420 |
| 2.5 | 0.3 | 0.6 | 2.006725 |
| 6 | 1.2 | 0.05 | 6.723436 |
| 6 | 1.2 | 0.16 | -1.634508 |
| 6 | 1.2 | 0.6 | 2.117783 |
| 15 | 0.9 | 0.05 | -3.160087 |
| 15 | 0.9 | 0.16 | 3.075325 |
| 15 | 0.9 | 0.6 | 20.098419 |
<!-- nwpri-identity:end -->

The two readings of one declared matrix (the oral model's Omega, `df = 12`, `q = 3`). Under `nwpri`
the declared matrix is `E[Omega^-1]^-1`, not the mode; under `mode` it is the mode. The verifier
takes the mode and mean from `scipy.stats.invwishart` and `E[Omega^-1]^-1` from the inverse of
SciPy's Wishart mean of `Omega^-1`. No NONMEM run was available to compare against, and no
compatibility is claimed.

<!-- nwpri-readings:start -->
| reading | df | declared [0][0] | Psi [0][0] | mode [0][0] | mean [0][0] | E[Omega^-1]^-1 [0][0] |
|---|---:|---:|---:|---:|---:|---:|
| `nwpri` | 12 | 0.09 | 1.0800 | 0.0675 | 0.1350 | 0.0900 |
| `mode` | 12 | 0.09 | 1.4400 | 0.0900 | 0.1800 | 0.1200 |
<!-- nwpri-readings:end -->

## 3. Every estimator on the Gaussian update

On the linear mixed model `y = A_i + B_i t + e` (30 subjects), every subject's marginal is exactly
Gaussian in `(A, B)` at any Omega and sigma, so under a Gaussian prior `N(mu, C)` on `(A, B)` the
posterior mode has `(A, B) = (H_D + C^-1)^-1 (H_D x_hat + C^-1 mu)` with the GLS precision `H_D` and
estimate `x_hat` at the fit's own Omega and sigma. Each estimator's fit is compared with that update,
computed independently of the engine; its objective is checked to be the likelihood plus the prior.
The bound is `2e-4` relative (the Fisher and natural-gradient fits stop on their objective plateau).

<!-- estimators:start -->
| estimator | A | B | update A | update B | largest relative distance | objective = likelihood + prior |
|---|---:|---:|---:|---:|---:|---|
| `rtr` | 8.427986 | 0.864420 | 8.427986 | 0.864420 | 4.1e-14 | yes |
| `rbfgs` | 8.427986 | 0.864420 | 8.427986 | 0.864420 | 8.1e-10 | yes |
| `fisher` | 8.425731 | 0.863925 | 8.426569 | 0.864126 | 1.1e-04 | yes |
| `natural-gradient` | 8.425721 | 0.863924 | 8.426566 | 0.864127 | 1.1e-04 | yes |
| `bfgs` | 8.427986 | 0.864420 | 8.427986 | 0.864420 | 2.2e-09 | yes |
| `lbfgs` | 8.427986 | 0.864420 | 8.427986 | 0.864420 | 1.5e-09 | yes |
| `euclidean` | 8.427986 | 0.864420 | 8.427986 | 0.864420 | 1.4e-08 | yes |
| `joint-simultaneous (Centered)` | 8.427986 | 0.864420 | 8.427986 | 0.864420 | 1.5e-15 | yes |
| `joint-simultaneous (NonCentered)` | 8.427986 | 0.864420 | 8.427986 | 0.864420 | 8.3e-10 | yes |
| `full-fisher-rao-trust-region (FirstOrderGaussianContinuous)` | 8.427986 | 0.864420 | 8.427986 | 0.864420 | 6.6e-08 | yes |
| `iterative-two-stage (MAP-EM)` | 8.427985 | 0.864420 | 8.427985 | 0.864420 | 4.7e-08 | yes |
<!-- estimators:end -->

The left panel of the figure is the path as the prior's precision grows by a multiplier `w`
(covariance `C / w`): from the data's estimate to the prior's mean, every point a fit and an
analytic update. An inverse-Wishart on Omega and a natural-measure prior on sigma, which have no
closed form, are checked instead by the gradient of the posterior vanishing where the likelihood's
does not (`a_population_prior...` tests in `crates/mantra-fit/tests/population_prior.rs`, including
the MAP-EM of the iterative two-stage stage against the trust region).

## 4. The posterior's local covariance

`posterior_local` is the inverse of the likelihood metric plus the prior's exact Hessian. On the
linear model the `(A, B)` block of its inverse is `H_D + C^-1` exactly. The likelihood-only block of
the same report is the likelihood's curvature at the posterior mode, where the likelihood is not
stationary: here it is not positive definite and takes a ridge, which is why it does not qualify a
prior-informed report and `posterior_local` does.

<!-- posterior:start -->
| entry | posterior_local precision | H_D + C^-1 |
|---|---:|---:|
| [0][0] | 52.882481 | 52.882481 |
| [0][1] | 65.679672 | 65.679672 |
| [1][0] | 65.679672 | 65.679672 |
| [1][1] | 886.619313 | 886.619313 |
| likelihood block at the posterior mode | RegularizedIndefinite | ridge 0.1 |
| posterior_local | PositiveDefinite | ridge 0 |
<!-- posterior:end -->

## 5. A prior from a fit

Study A (40 subjects) is fitted and turned into a prior for `(A, B)` by `prior_from_fit` (the
marginal covariance of its uncertainty report); study B (40 other subjects) is fitted under it and
compared with the pooled fit of both. Under the prior, study B moves toward the pooled estimate; carrying Omega as
well (an inverse-Wishart centred on study A's estimate with `df` its subject count, which under the
`nwpri` reading is "as if study A's subjects were added") moves it closer, Omega included. The rest
of the gap is what a Gaussian summary of study A's likelihood leaves out. The preregistered study
measures this over replicates.

<!-- sequential:start -->
| study B fitted with | A minus pooled (pooled SE) | B minus pooled (pooled SE) | Omega[A][A] |
|---|---:|---:|---:|
| study B alone (no prior) | +1.843 | +1.369 | 1.463 |
| chart (a, b) | -0.627 | -0.606 | 1.563 |
| natural (a, b) | -0.627 | -0.606 | 1.563 |
| chart (a, b) + inverse-wishart on omega, nwpri, df 40 | -0.344 | -0.336 | 1.198 |
| chart (a, b) + inverse-wishart on omega, mode, df 40 | -0.367 | -0.350 | 1.235 |
| pooled fit of A and B | 0 | 0 | 1.260 |
<!-- sequential:end -->

## 6. The refusals

Every declaration the decision record refuses is refused by name. The bundle-level refusals
(a bundle that does not verify, a source without an uncertainty report, an unqualified source, a
fit of the events a prior was made from) are `crates/mantra-cli/tests/population_prior_cli.rs`.

<!-- refusals:start -->
| declaration | refused by name | message |
|---|---|---|
| an unknown parameter | yes | validation error: population prior: `NOPE` is not a parameter of the compiled model (factor 0, scalar over ["NOPE"]) |
| a chart that is not the fit's | yes | validation error: population prior: `CL` is fitted on the `log_positive` chart; a chart-measure factor on it must name that chart, not `identity_euclidean` (factor 0, scalar over ["CL"]) |
| a natural normal on a bounded domain, undeclared truncation | yes | validation error: population prior: `CL`'s domain Positive is not the real line: a natural-measure normal factor on it must declare `support: truncate_to_parameter_domain` (factor 0, scalar over ["CL"]) |
| two factors on one coordinate | yes | validation error: population prior: factors 0 and 1 both cover the fixed coordinate 0: one coordinate, at most one factor (a scalar and a block, or two overlapping blocks, are refused rather than multiplied) |
| a singular covariance | yes | validation error: population prior: factor 0: validation error: population prior: covariance is not numerically positive definite (numerical failure: matrix is not numerically positive definite); a singular prior is an exact constraint, which is a held parameter or a model rewrite, never a prior |
| covariance and precision both | yes | validation error: population prior: factor 0: validation error: population prior: give exactly one of `covariance` and `precision`; which one a matrix is, is never inferred from its numbers |
| an incomplete covariance table | yes | validation error: population prior: factor 0: validation error: population prior: covariance must be a complete 2 x 2 matrix (no cell is left to a completion rule) |
| a zero precision multiplier | yes | validation error: population prior: factor 0: validation error: population prior: precision_multiplier must be finite and positive, got 0; no factor is the declared form of no information |
| a support that does not contain the domain | yes | validation error: population prior: a beta factor's support is (0, 1); the values `SIGMA_ADD` can take on its fit chart (Positive) are not within it (factor 0, scalar over ["SIGMA_ADD"]) |
| lognormal natural moments | yes | validation error: population prior: factor 0: validation error: population prior: a lognormal declares either `mu` and `sigma` (log scale) or `median` and `gsd`, never natural-scale moments |
| a Student-t SD at nu <= 2 | yes | validation error: population prior: factor 0: validation error: population prior: a Student-t with nu = 2 <= 2 has no standard deviation; declare its `scale` |
| an interval not centred on the mean | yes | validation error: population prior: factor 0: validation error: population prior: an interval must be central about the factor's centre 1; [0, 3] is centred at 1.5 |
| an inverse-Wishart on a sub-block of a dense unit | yes | validation error: population prior: effects ["ETA_CL", "ETA_V"] are not one covariance unit of Omega: an inverse-Wishart covers exactly the free effects of a block or one group of its block-diagonal structure, because the inverse-Wishart on a sub-block of a dense unit is a different prior from the sub-block of the unit's (its marginal has df - (q - p) degrees of freedom) (factor 0, inverse_wishart over ["ETA_CL", "ETA_V"]) |
| NONMEM's flat sentinel df = -(q + 1) | yes | validation error: population prior: factor 0: validation error: population prior: an inverse-Wishart on a 3 x 3 unit is proper only for df > 2; got -4. NONMEM's flat sentinel df = -(q + 1) is not a distribution: declare a `flat` factor for an improper uniform prior |
| a block id the model does not have | yes | validation error: population prior: `OTHER` is not a random-effect block of the model (factor 0, inverse_wishart over ["ETA_CL", "ETA_V", "ETA_KA"]) |
<!-- refusals:end -->
