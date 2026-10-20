# Uncertainty that cannot be estimated (issue #106)

> **Smoke slice.** This page is the reduced run of this study at the current tree, rewritten by `just validation`. The full study is [`README.md`](README.md), regenerated on demand by `just uncertainty-failure-full`; a smoke run never writes it.

<!-- fits:start -->
| Scenario | What it is | Converged | Objective | Iterations | Subjects evaluated | Boundary diagnostics | Conditional-Hessian audit |
|---|---|---|---:|---:|---:|---:|---|
| S0 | positive control: the well-characterized 48-subject oral population | yes | 18.1781 | 6 | 48 / 48 | 0 | — |
| S1 | absolute bioavailability from oral data only (exact structural null) | yes | 18.1781 | 37 | 48 / 48 | 1 | — |
| S3 | a converged fit at the exchange-symmetry saddle of a flip-flop parameterization | yes | 639.7079 | 1 | 48 / 48 | 1 | — |
<!-- fits:end -->

<!-- outcomes:start -->
| Scenario | Method | Covariance | Metric before any ridge | Ridge taken | Not qualified because | Named failure | Failed / requested |
|---|---|---|---|---:|---|---|---:|
| S0 | geometry, full observed Laplace Hessian | **estimated** | `positive_definite` | 0 | — | — | 0 / 64 draws |
| S0 | geometry, expected block-product information | **estimated** | `positive_definite` | 0 | — | — | 0 / 64 draws |
| S0 | SIR from the fitted block covariance | **estimated** | `positive_definite` | 0 | — | — | 0 / 400 candidates |
| S0 | SIR from the full observed geometry | **estimated** | `positive_definite` | 0 | — | — | 0 / 400 candidates |
| S0 | SIR from the expected-product geometry | **unqualified** | `positive_definite` | 0 | `sir_proposal_under_dispersed` | — | 0 / 400 candidates |
| S1 | geometry, full observed Laplace Hessian | **regularized** | `regularized_rank_deficient` | 1.00e-06 | `fit_boundary_diagnostics`, `metric_regularized_rank_deficient`, `d_ofv_cdf_above_chi_square` | — | 0 / 64 draws |
| S1 | geometry, expected block-product information | **regularized** | `regularized_rank_deficient` | 1.00e-06 | `fit_boundary_diagnostics`, `metric_regularized_rank_deficient`, `d_ofv_cdf_above_chi_square` | — | 0 / 64 draws |
| S1 | SIR from the fitted block covariance | **regularized** | `regularized_rank_deficient` | 1.00e-06 | `fit_boundary_diagnostics`, `metric_regularized_rank_deficient` | — | 385 / 400 candidates |
| S1 | SIR from the full observed geometry | **regularized** | `regularized_rank_deficient` | 1.00e-06 | `fit_boundary_diagnostics`, `metric_regularized_rank_deficient` | — | 385 / 400 candidates |
| S1 | SIR from the expected-product geometry | **regularized** | `regularized_rank_deficient` | 1.00e-06 | `fit_boundary_diagnostics`, `metric_regularized_rank_deficient`, `sir_proposal_under_dispersed` | — | 310 / 400 candidates |
| S3 | geometry, full observed Laplace Hessian | **regularized** | `regularized_indefinite` | 1 | `fit_boundary_diagnostics`, `metric_regularized_indefinite`, `d_ofv_below_fitted_objective` | — | 0 / 64 draws |
| S3 | geometry, expected block-product information | **regularized** | `regularized_rank_deficient` | 1.00e-06 | `fit_boundary_diagnostics`, `metric_regularized_rank_deficient`, `d_ofv_cdf_above_chi_square`, `d_ofv_below_fitted_objective` | — | 0 / 64 draws |
| S3 | SIR from the fitted block covariance | **regularized** | `regularized_indefinite` | 1 | `fit_boundary_diagnostics`, `metric_regularized_indefinite`, `d_ofv_below_fitted_objective`, `sir_proposal_under_dispersed` | — | 0 / 400 candidates |
| S3 | SIR from the full observed geometry | **regularized** | `regularized_indefinite` | 1 | `fit_boundary_diagnostics`, `metric_regularized_indefinite`, `sir_proposal_under_dispersed` | — | 0 / 400 candidates |
| S3 | SIR from the expected-product geometry | **regularized** | `regularized_rank_deficient` | 1.00e-06 | `fit_boundary_diagnostics`, `metric_regularized_rank_deficient`, `d_ofv_below_fitted_objective` | — | 375 / 400 candidates |
<!-- outcomes:end -->

<!-- spectra:start -->
| Scenario | Metric | Smallest eigenvalue | Its reference | Largest | Rank tolerance | + / − / 0 | Condition | Factors unregularized | Weakest direction (chart units) |
|---|---|---:|---:|---:|---:|---:|---:|---|---|
| S0 | full observed Laplace Hessian | 45.73 | 45.73 | 5402 | 5.40e-07 | 8 / 0 / 0 | 118 | yes | +0.990 `omega_log_cholesky_1_0`, +0.139 `omega_log_cholesky_0_0` |
| S0 | expected block-product information | 45.83 | — | 8.424e+04 | 8.42e-06 | 8 / 0 / 0 | 1.84e+03 | yes | +0.990 `omega_log_cholesky_1_0`, +0.141 `omega_log_cholesky_0_0` |
| S0 | block-decoupled full observed Laplace Hessian (dense fixed-effect block, diagonal elsewhere) | 46.74 | 46.74 | 5401 | 5.40e-07 | 8 / 0 / 0 | 116 | yes | +1.000 `omega_log_cholesky_1_0` |
| S1 | full observed Laplace Hessian | 1.686e-05 | -8.058e-14 | 5421 | 5.42e-07 | 8 / 0 / 1 | 3.21e+08 | yes | +0.881 `logit_F`, +0.334 `log_CL`, +0.334 `log_V` |
| S1 | expected block-product information | -8.367e-14 | — | 7.718e+04 | 7.72e-06 | 8 / 0 / 1 | — | no | +0.881 `logit_F`, +0.334 `log_CL`, +0.334 `log_V` |
| S1 | block-decoupled full observed Laplace Hessian (dense fixed-effect block, diagonal elsewhere) | 1.686e-05 | -7.158e-14 | 5420 | 5.42e-07 | 8 / 0 / 1 | 3.21e+08 | yes | +0.881 `logit_F`, +0.334 `log_CL`, +0.334 `log_V` |
| S3 | full observed Laplace Hessian | -270.2 | -270.2 | 4046 | 4.05e-07 | 5 / 1 / 0 | — | no | +0.707 `log_KA`, -0.707 `log_KE` |
| S3 | expected block-product information | 2.327e-13 | — | 1.643e+04 | 1.64e-06 | 5 / 0 / 1 | — | no | +0.707 `log_KA`, -0.707 `log_KE` |
| S3 | block-decoupled full observed Laplace Hessian (dense fixed-effect block, diagonal elsewhere) | -270.2 | -270.2 | 4022 | 4.02e-07 | 5 / 1 / 0 | — | no | +0.707 `log_KA`, -0.707 `log_KE` |
<!-- spectra:end -->

<!-- profiles:start -->
| Objective-profile check | Value | Expected |  |
|---|---:|---:|---|
| S0: objective along the weakest direction has the reported curvature (2 dObj / s^2 at s = +-0.01 vs lambda) | 0.00276 | 0.02 | pass |
| S1: along the straight weakest line the objective grows as step^4 (order from s = 0.01 to 0.1) | 3.99 | 4.0 | pass |
| S1: objective is constant along the exact null curve (F, CL, V scaled together; max \|dObj\| up to step 0.3) | 5.68e-14 | 1e-09 | pass |
| S3: objective along the weakest direction has the reported curvature (2 dObj / s^2 at s = +-0.01 vs lambda) | 3.37e-05 | 0.02 | pass |
| S3: objective falls on both sides of the fitted point along the negative direction (a saddle) | yes | True | pass |
<!-- profiles:end -->

<!-- checks:start -->
| Independent check (NumPy, no mantra code) | Pass |
|---|---:|
| objective along the weakest direction has the reported curvature | 2 / 2 |
| category follows from spectrum and qualification | 15 / 15 |
| a qualified report has a positive definite metric of full rank | 4 / 4 |
| eigenvalues agree with numpy.linalg.eigh | 15 / 15 |
| inertia by the declared tolerance | 6 / 6 |
| the smallest ridge leaves the weakest direction's variance where the unregularized metric puts it | 2 / 2 |
| inertia by its reference | 9 / 9 |
| along the straight weakest line the objective grows as step^4 | 1 / 1 |
| objective is constant along the exact null curve | 1 / 1 |
| coordinate covariance is the inverse of the metric at its ridge | 4 / 4 |
| the previous ridge of the schedule leaves the metric not positive definite | 7 / 7 |
| weakest direction is the analytic null direction | 10 / 10 |
| the unregularized metric annihilates the analytic direction | 7 / 7 |
| variance along the null direction scales as 1/ridge | 3 / 3 |
| variances along the identified directions the ridge barely touches do not move with it | 3 / 3 |
| a metric that factors as it is took the ridge for a direction it does not resolve | 3 / 3 |
| the reference's value along the analytic direction is within the rank tolerance | 3 / 3 |
| objective falls on both sides of the fitted point along the negative direction | 1 / 1 |
| the analytic direction is an eigenvector of the unregularized metric | 3 / 3 |
| the metric is negative along the analytic direction | 3 / 3 |
<!-- checks:end -->

<!-- symmetric-start:start -->
Not run in this tier (the full tier records it).
<!-- symmetric-start:end -->

<!-- evidence-tier: smoke -->
