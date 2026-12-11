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
| `bfgs` | 8.427986 | 0.864420 | 8.427986 | 0.864420 | 1.3e-09 | yes |
| `lbfgs` | 8.427986 | 0.864420 | 8.427986 | 0.864420 | 2.4e-08 | yes |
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

## 7. The preregistered study

`PROTOCOL.md` and `protocol.json`: seven scenarios (prior-calibrated, conflicting, sparse,
prior-dominated, misspecified family, boundary, sequential) on data NumPy generates from a
one-compartment oral model in closed form, the unpenalized fit, the MAP fit and the control of
holding the fixed effects at the prior's centre, every failure and unconverged fit in its arm's
denominator. Coverage is of the 95% Wald interval from the covariance an arm is qualified by
(`posterior_local` under a prior), every replicate counted (a failed fit is a miss). The pilot runs
on development seeds and sets the thresholds; the held-out phase runs only under the frozen protocol.

### Pilot

<!-- study-pilot:start -->
pilot phase, 20 replicates per scenario, protocol frozen (sha256 5a39ff4fc642), 16.1 s.

| scenario | arm | converged of replicates | log CL: bias / RMSE / coverage | log V: bias / RMSE / coverage | log Ka: bias / RMSE / coverage | Ka variance: bias / RMSE | mean abs difference from pooled (log CL, log V, log Ka, three variances) |
|---|---|---|---:|---:|---:|---:|---|
| S1_calibrated | `map` | 20/20 (0 failed, 0 unconverged) | -0.020 / 0.051 / 0.95 | +0.005 / 0.036 / 0.95 | -0.004 / 0.068 / 0.90 | -0.0102 / 0.0447 | - |
| S1_calibrated | `mle` | 20/20 (0 failed, 0 unconverged) | -0.020 / 0.057 / 0.90 | +0.004 / 0.034 / 0.95 | -0.010 / 0.070 / 0.95 | -0.0113 / 0.0440 | - |
| S1_calibrated | `naive_held` | 20/20 (0 failed, 0 unconverged) | -0.024 / 0.172 / 0.00 | +0.035 / 0.178 / 0.00 | +0.007 / 0.151 / 0.00 | +0.0151 / 0.0539 | - |
| S2_conflicting | `map` | 20/20 (0 failed, 0 unconverged) | +0.072 / 0.089 / 0.75 | -0.008 / 0.036 / 0.90 | +0.006 / 0.066 / 0.95 | -0.0031 / 0.0500 | - |
| S2_conflicting | `mle` | 20/20 (0 failed, 0 unconverged) | +0.018 / 0.063 / 0.85 | -0.011 / 0.039 / 0.90 | +0.006 / 0.084 / 0.95 | -0.0035 / 0.0500 | - |
| S2_conflicting | `naive_held` | 20/20 (0 failed, 0 unconverged) | +0.450 / 0.450 / 0.00 | +0.000 / 0.000 / 0.00 | +0.000 / 0.000 / 0.00 | +0.0034 / 0.0523 | - |
| S3_sparse | `map` | 7/20 (8 failed, 5 unconverged) | -0.074 / 0.101 / 0.30 | -0.002 / 0.052 / 0.35 | -0.013 / 0.041 / 0.35 | -0.0756 / 0.0973 | - |
| S3_sparse | `map_full` | 20/20 (0 failed, 0 unconverged) | +0.000 / 0.088 / 0.90 | +0.007 / 0.061 / 1.00 | +0.001 / 0.044 / 1.00 | -0.0095 / 0.0173 | - |
| S3_sparse | `mle` | 4/20 (8 failed, 8 unconverged) | -0.045 / 0.084 / 0.15 | -0.261 / 0.441 / 0.10 | -0.490 / 0.683 / 0.10 | -0.0088 / 0.1157 | - |
| S3_sparse | `naive_held` | 16/20 (0 failed, 4 unconverged) | +0.000 / 0.000 / 0.00 | +0.000 / 0.000 / 0.00 | +0.000 / 0.000 / 0.00 | -0.0669 / 0.1276 | - |
| S4_prior_dominated | `map` | 19/20 (0 failed, 1 unconverged) | -0.010 / 0.051 / 0.95 | -0.021 / 0.043 / 0.85 | +0.005 / 0.025 / 0.95 | -0.0402 / 0.1183 | - |
| S4_prior_dominated | `map_full` | 18/20 (0 failed, 2 unconverged) | -0.009 / 0.050 / 0.90 | -0.017 / 0.041 / 0.85 | +0.020 / 0.032 / 0.90 | -0.0054 / 0.0133 | - |
| S4_prior_dominated | `mle` | 5/20 (0 failed, 15 unconverged) | -0.008 / 0.100 / 0.20 | +0.019 / 0.096 / 0.20 | +3.059 / 7.376 / 0.20 | -0.1600 / 0.1600 | - |
| S4_prior_dominated | `naive_held` | 19/20 (1 failed, 0 unconverged) | +0.000 / 0.000 / 0.00 | +0.000 / 0.000 / 0.00 | +0.000 / 0.000 / 0.00 | -0.0367 / 0.0988 | - |
| S5_misspecified | `map` | 20/20 (0 failed, 0 unconverged) | -0.015 / 0.055 / 0.95 | -0.009 / 0.028 / 1.00 | -0.008 / 0.067 / 1.00 | -0.0027 / 0.0488 | - |
| S5_misspecified | `mle` | 20/20 (0 failed, 0 unconverged) | -0.017 / 0.060 / 0.95 | -0.010 / 0.030 / 0.95 | -0.012 / 0.085 / 0.95 | -0.0031 / 0.0485 | - |
| S5_misspecified | `naive_held` | 20/20 (0 failed, 0 unconverged) | -0.006 / 0.156 / 0.00 | +0.000 / 0.000 / 0.00 | +0.000 / 0.000 / 0.00 | +0.0042 / 0.0502 | - |
| S6_boundary | `map` | 20/20 (0 failed, 0 unconverged) | +0.003 / 0.039 / 1.00 | +0.003 / 0.037 / 0.95 | +0.003 / 0.028 / 1.00 | +0.0269 / 0.0270 | - |
| S6_boundary | `mle` | 20/20 (0 failed, 0 unconverged) | +0.003 / 0.044 / 1.00 | +0.004 / 0.039 / 0.95 | +0.000 / 0.030 / 0.95 | +0.0012 / 0.0042 | - |
| S6_boundary | `naive_held` | 20/20 (0 failed, 0 unconverged) | +0.000 / 0.000 / 0.00 | +0.000 / 0.000 / 0.00 | +0.000 / 0.000 / 0.00 | +0.0012 / 0.0041 | - |
| S7_sequential | `map_chart` | 7/20 (3 failed, 10 unconverged) | -0.003 / 0.032 / 0.25 | +0.010 / 0.037 / 0.25 | +0.021 / 0.054 / 0.20 | -0.0799 / 0.1056 | 0.011 0.005 0.009 0.042 0.036 0.095 |
| S7_sequential | `map_chart_omega_karlsson` | 16/20 (0 failed, 4 unconverged) | -0.000 / 0.037 / 0.80 | -0.003 / 0.043 / 0.60 | +0.017 / 0.062 / 0.75 | -0.0269 / 0.0451 | 0.005 0.003 0.009 0.008 0.004 0.013 |
| S7_sequential | `map_chart_omega_n` | 15/20 (2 failed, 3 unconverged) | +0.002 / 0.037 / 0.70 | -0.002 / 0.044 / 0.55 | +0.024 / 0.060 / 0.70 | -0.0226 / 0.0439 | 0.006 0.003 0.010 0.008 0.004 0.010 |
| S7_sequential | `map_full` | 20/20 (0 failed, 0 unconverged) | +0.005 / 0.034 / 1.00 | -0.003 / 0.039 / 0.80 | +0.012 / 0.058 / 1.00 | -0.0148 / 0.0423 | 0.002 0.001 0.002 0.004 0.002 0.005 |
| S7_sequential | `map_natural` | 6/20 (2 failed, 12 unconverged) | -0.004 / 0.033 / 0.30 | -0.012 / 0.039 / 0.20 | +0.004 / 0.056 / 0.25 | -0.1207 / 0.1249 | 0.011 0.003 0.006 0.045 0.051 0.098 |
| S7_sequential | `mle` | 1/20 (11 failed, 8 unconverged) | -0.000 / 0.000 / 0.05 | -0.002 / 0.002 / 0.05 | +0.005 / 0.005 / 0.05 | -0.1600 / 0.1600 | 0.035 0.023 0.089 0.053 0.059 0.119 |
| S7_sequential | `pooled` | 20/20 (0 failed, 0 unconverged) | +0.005 / 0.034 / 1.00 | -0.002 / 0.039 / 0.90 | +0.013 / 0.058 / 1.00 | -0.0096 / 0.0426 | - |
<!-- study-pilot:end -->

### Held out

<!-- study-held-out:start -->
held_out phase, 200 replicates per scenario, protocol frozen (sha256 5a39ff4fc642), 138.0 s.

| scenario | arm | converged of replicates | log CL: bias / RMSE / coverage | log V: bias / RMSE / coverage | log Ka: bias / RMSE / coverage | Ka variance: bias / RMSE | mean abs difference from pooled (log CL, log V, log Ka, three variances) |
|---|---|---|---:|---:|---:|---:|---|
| S1_calibrated | `map` | 200/200 (0 failed, 0 unconverged) | -0.001 / 0.053 / 0.94 | -0.003 / 0.038 / 0.93 | +0.005 / 0.073 / 0.94 | -0.0133 / 0.0486 | - |
| S1_calibrated | `mle` | 200/200 (0 failed, 0 unconverged) | -0.000 / 0.057 / 0.92 | -0.004 / 0.040 / 0.89 | +0.003 / 0.082 / 0.94 | -0.0142 / 0.0486 | - |
| S1_calibrated | `naive_held` | 200/200 (0 failed, 0 unconverged) | -0.007 / 0.139 / 0.00 | -0.000 / 0.160 / 0.00 | +0.015 / 0.145 / 0.00 | +0.0128 / 0.0565 | - |
| S2_conflicting | `map` | 200/200 (0 failed, 0 unconverged) | +0.051 / 0.072 / 0.86 | +0.002 / 0.035 / 0.96 | +0.003 / 0.061 / 0.97 | -0.0063 / 0.0481 | - |
| S2_conflicting | `mle` | 200/200 (0 failed, 0 unconverged) | -0.004 / 0.058 / 0.93 | -0.000 / 0.037 / 0.96 | +0.001 / 0.077 / 0.94 | -0.0067 / 0.0480 | - |
| S2_conflicting | `naive_held` | 200/200 (0 failed, 0 unconverged) | +0.450 / 0.450 / 0.00 | +0.000 / 0.000 / 0.00 | +0.000 / 0.000 / 0.00 | -0.0002 / 0.0487 | - |
| S3_sparse | `map` | 85/200 (76 failed, 39 unconverged) | -0.002 / 0.066 / 0.40 | +0.008 / 0.055 / 0.41 | -0.001 / 0.034 / 0.42 | -0.1116 / 0.1334 | - |
| S3_sparse | `map_full` | 200/200 (0 failed, 0 unconverged) | -0.003 / 0.070 / 0.96 | +0.011 / 0.062 / 0.99 | +0.009 / 0.042 / 1.00 | -0.0119 / 0.0253 | - |
| S3_sparse | `mle` | 33/200 (84 failed, 83 unconverged) | -0.006 / 0.054 / 0.14 | -0.091 / 0.276 / 0.12 | +0.404 / 3.051 / 0.12 | -0.1283 / 0.1400 | - |
| S3_sparse | `naive_held` | 171/200 (3 failed, 26 unconverged) | +0.000 / 0.000 / 0.00 | +0.000 / 0.000 / 0.00 | +0.000 / 0.000 / 0.00 | -0.0759 / 0.1439 | - |
| S4_prior_dominated | `map` | 173/200 (5 failed, 22 unconverged) | -0.005 / 0.045 / 0.85 | -0.002 / 0.040 / 0.85 | +0.002 / 0.035 / 0.86 | -0.0806 / 0.1136 | - |
| S4_prior_dominated | `map_full` | 196/200 (0 failed, 4 unconverged) | -0.007 / 0.046 / 0.96 | +0.001 / 0.041 / 0.96 | +0.018 / 0.044 / 0.98 | -0.0063 / 0.0141 | - |
| S4_prior_dominated | `mle` | 94/200 (4 failed, 102 unconverged) | +0.045 / 0.117 / 0.38 | +0.041 / 0.103 / 0.34 | +1.412 / 5.449 / 0.34 | -0.1304 / 0.2100 | - |
| S4_prior_dominated | `naive_held` | 186/200 (0 failed, 14 unconverged) | +0.000 / 0.000 / 0.00 | +0.000 / 0.000 / 0.00 | +0.000 / 0.000 / 0.00 | -0.0707 / 0.1119 | - |
| S5_misspecified | `map` | 200/200 (0 failed, 0 unconverged) | -0.000 / 0.051 / 0.94 | +0.001 / 0.041 / 0.90 | -0.006 / 0.065 / 0.93 | -0.0124 / 0.0468 | - |
| S5_misspecified | `mle` | 200/200 (0 failed, 0 unconverged) | -0.002 / 0.055 / 0.93 | +0.001 / 0.045 / 0.90 | -0.007 / 0.082 / 0.89 | -0.0127 / 0.0468 | - |
| S5_misspecified | `naive_held` | 200/200 (0 failed, 0 unconverged) | +0.008 / 0.159 / 0.00 | +0.000 / 0.000 / 0.00 | +0.000 / 0.000 / 0.00 | -0.0063 / 0.0460 | - |
| S6_boundary | `map` | 200/200 (0 failed, 0 unconverged) | -0.004 / 0.050 / 0.94 | -0.000 / 0.038 / 0.95 | +0.002 / 0.023 / 1.00 | +0.0271 / 0.0272 | - |
| S6_boundary | `mle` | 200/200 (0 failed, 0 unconverged) | -0.005 / 0.057 / 0.94 | +0.000 / 0.041 / 0.95 | -0.001 / 0.025 / 0.97 | +0.0017 / 0.0044 | - |
| S6_boundary | `naive_held` | 200/200 (0 failed, 0 unconverged) | +0.000 / 0.000 / 0.00 | +0.000 / 0.000 / 0.00 | +0.000 / 0.000 / 0.00 | +0.0020 / 0.0048 | - |
| S7_sequential | `map_chart` | 88/200 (69 failed, 43 unconverged) | -0.005 / 0.036 / 0.40 | +0.008 / 0.029 / 0.40 | -0.004 / 0.063 / 0.39 | -0.0972 / 0.1309 | 0.009 0.004 0.009 0.036 0.036 0.112 |
| S7_sequential | `map_chart_omega_karlsson` | 139/200 (14 failed, 47 unconverged) | -0.006 / 0.041 / 0.62 | +0.005 / 0.032 / 0.65 | +0.002 / 0.061 / 0.63 | -0.0233 / 0.0406 | 0.003 0.003 0.006 0.007 0.004 0.012 |
| S7_sequential | `map_chart_omega_n` | 134/200 (17 failed, 49 unconverged) | -0.005 / 0.043 / 0.59 | +0.006 / 0.032 / 0.62 | +0.010 / 0.061 / 0.62 | -0.0205 / 0.0391 | 0.003 0.003 0.006 0.007 0.003 0.009 |
| S7_sequential | `map_full` | 194/200 (6 failed, 0 unconverged) | -0.002 / 0.041 / 0.89 | +0.004 / 0.031 / 0.94 | +0.000 / 0.062 / 0.93 | -0.0169 / 0.0387 | 0.001 0.001 0.002 0.003 0.002 0.005 |
| S7_sequential | `map_natural` | 91/200 (65 failed, 44 unconverged) | -0.007 / 0.038 / 0.42 | +0.004 / 0.029 / 0.42 | -0.005 / 0.056 / 0.42 | -0.0937 / 0.1302 | 0.010 0.004 0.009 0.037 0.033 0.111 |
| S7_sequential | `mle` | 33/200 (71 failed, 96 unconverged) | -0.023 / 0.060 / 0.14 | -0.307 / 0.502 / 0.10 | -0.445 / 0.665 / 0.10 | -0.1347 / 0.1496 | 0.041 0.348 0.489 0.033 0.058 0.140 |
| S7_sequential | `pooled` | 200/200 (0 failed, 0 unconverged) | -0.002 / 0.040 / 0.94 | +0.004 / 0.031 / 0.96 | +0.000 / 0.061 / 0.94 | -0.0117 / 0.0384 | - |
<!-- study-held-out:end -->

### Decisions

<!-- study-decisions:start -->
| rule | frozen threshold | held-out measurement | outcome |
|---|---|---|---|
| D1 | S1 MAP coverage of log CL, log V, log Ka each in [0.92, 0.975] | 0.935 / 0.925 / 0.935 | met |
| D2 | S7 Karlsson df within 10% of df = N_A on every variance, no worse on the fixed effects | variance ratios 1.04 / 1.16 / 1.31; fixed effects no worse | not met |
| D3 | S7 natural transport closer to pooled than chart by at least 0.05 on each log fixed effect | chart minus natural -0.0011 / -0.0004 / -0.0007 | not met |
<!-- study-decisions:end -->

- **D1 met.** Where the prior is the distribution the truth is drawn from (S1), `posterior_local`'s
  95% intervals cover each log fixed effect at the nominal rate, every replicate in the denominator,
  and the report stays qualified by it.
- **D2 not met.** On the sequential study (S7) Karlsson's `2 (omega/SE)^2` degrees of freedom left
  two of the three variances further from the pooled fit than the source's subject count did, by more
  than the margin. `prior from-fit` keeps the caller's degrees of freedom as its only input, and still
  reports Karlsson's value as a reference. One design, and no comparison with Karlsson's own (NONMEM)
  results: with a standard error near `omega^2 sqrt(2/N)` the rule gives about `N` on average, so the
  two arms carry nearly the same prior and differ by the rule's estimation noise.
- **D3 not met.** Chart and natural transport left study B's log fixed effects at distances from the
  pooled fit that differ by less than 0.002; nothing favours natural. `--transport` stays required, and the
  documentation recommends `chart` as the lossless one where the charts agree.

What the held-out run shows beside the decisions:

- A prior on the fixed effects alone does not rescue a design that cannot identify the variances. In
  the sparse design (S3) the MAP fit converged in fewer than half the replicates, and the unpenalized
  fit in under a fifth. A prior on every population parameter (`map_full`) converged in every one;
  its intervals over-cover there because its centre is the truth.
- The same holds for the sequential study: study B alone and with a fixed-effect prior from study A
  failed or did not converge in most replicates; carrying Omega converged in about two thirds, and
  carrying Omega and sigma (`map_full`) in nearly all, closest to the pooled fit on every quantity.
- Holding the fixed effects at the prior's centre (the naive control) never covers the truth: it has
  no interval to give.
- A conflicting prior (S2, centre three prior SDs off on CL) biases log CL (+0.05 against the
  unpenalized fit's 0.00) and costs its coverage (0.86), as it should. Heavy-tailed truths under a
  normal prior (S5) leave the MAP fit's coverage as the unpenalized fit's, or better.
- At a near-zero variance (S6, Ka variance 0.001) an inverse-Wishart whose mode is 0.05 holds the
  estimate off the boundary, biased upward (+0.027 against the unpenalized fit's +0.002): the prior
  says the variance is not near zero, and the fit believes it.

