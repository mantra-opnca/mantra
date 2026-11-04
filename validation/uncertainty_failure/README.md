# Uncertainty that cannot be estimated (issue #106)

When can a population fit not support a covariance, which of MANTRA's single-level uncertainty
methods notice, and what do they report? This study fits scenarios that are each meant to defeat
covariance estimation for a different scientific reason. At one fitted point per scenario, it then
asks every method for a covariance:

- geometry with the full observed `LaplaceContinuous` Hessian;
- geometry with the expected block-product information;
- SIR initialized from the fitted block covariance;
- SIR initialized from the full observed geometry;
- SIR initialized from the expected-product geometry.

For each method it records four things:

- the selected metric before any ridge, with its spectrum, inertia and condition in chart units;
- the ridge it took;
- whether the report is qualified, and every criterion that failed;
- its draws or candidates, with every failure in the denominator.

## What the study changed in the pipeline

Before this issue the uncertainty pipeline **could not fail to produce a covariance from any fit a
fitter accepts.** Every metric was factored at a relative ridge of `1e-6`, healthy or not, and on
failure the ridge was escalated tenfold, up to `1e7 |a_ii|`. That makes any matrix diagonally
dominant, an indefinite one included. The report recorded only the ridge, and a rank-deficient
metric lifted at the first attempt carried the same `effective_relative_ridge` as a healthy one. The
variance along the direction the metric did not inform was then about `1 / (1e-6 a_ii)`, which is
the ridge's number, not the data's.

The pipeline shared by every geometry and SIR provider (`uncertainty_pipeline::escalate_ridge`,
`metric_spectrum.rs`) now behaves as follows:

- **Factoring.** The selected metric is evaluated once and factored **with no ridge first**, then at
  the declared schedule. A matrix that is not finite or not symmetric is an error at once, and so is
  a failure to evaluate the metric. Only a factorization that fails as not positive definite is
  retried. Previously an ODE failure was retried fourteen times and then reported as "metric tensor
  is not positive definite".
- **Spectrum.** Every report carries `metric_spectrum`: the metric before any ridge, the eigenpairs of
  `D A D` in chart units (`D` the chart unit of each coordinate, issue #278), the inertia at the null
  cutoff, the condition number, the attempts, the effective ridge and an **outcome**. The outcomes are:
  - `positive_definite`: it factors with full numerical rank, the one outcome that takes no ridge;
  - `regularized_rank_deficient`: it has a numerically zero eigenvalue;
  - `regularized_indefinite`: it has a negative eigenvalue;
  - `regularized_indeterminate` (issue #297): along a direction an observed Hessian's reference
    resolves, the metric is no closer to the reference than the reference is to zero;
  - `regularized_ill_conditioned`: it does not factor although every eigenvalue is above the cutoff.

  The first three take the ridge whether or not the metric factors as it is (issue #297): a
  null's eigenvalue is rounding, so whether it factored was a platform's last bit, and the
  covariance along it would have been rounding's. `factors_unregularized` still records whether it
  did. Before #297 a metric that factored with a null was `numerically_rank_deficient` and read
  with no ridge.
- **Qualification.** A report is qualified only where the outcome is `positive_definite`. Any other
  outcome emits a named diagnostic (`metric_*`) that states the operator, the direction in chart
  units and what now sets the variance along it. The covariance is still reported, so a reader can
  see what the ridge did.
- **SIR's block covariance.** `fitted_block_covariance` keeps the dense fixed-effect block of the
  observed Hessian and only the diagonal elsewhere. It is now judged on that matrix, the one it
  inverts. Before, it was judged on the full Hessian, so a block covariance that factors was
  regularized whenever the full Hessian did not.
<!-- null-cutoff:start -->
- **The null cutoff** is `1e-10` of the largest eigenvalue's magnitude. That is the convention the
  repository already states for a null direction of an information operator (`mantra-geometry`'s
  default `rank_relative_tolerance`, `mantra-identifiability`'s default null cutoff). The
  matrix-rank convention `n eps max |lambda|` was tried first and is wrong here.
- **An observed Hessian is measured against a reference** (issue #297). Read at the fitted point it
  carries two errors of its own: its conditional modes are solved to `eta_tolerance`, and the fit
  stops with a gradient left, which a null that is curved in the chart turns into curvature along it.
  Each put S1's exact null at about `6e-10` of the largest eigenvalue, six times the cutoff, with a
  sign that differed between macOS and Windows. The reference is the same operator with its modes
  solved to `1.0e-10`, read where `4` Newton steps over its informed directions
  took the gradient from `4.8e-5` to `1.8e-12` (chart units). A step is taken only where its predicted decrease is
  within the objective's own evaluation error at the fitted point (`3.5e-8` here, what polishing the modes
  moves it by): a correction the fit could not have resolved, never a descent it stopped short of
  (S2's variance drifting to its boundary, S4's unconverged fit). A direction is classified by
  the reference's value along it, and one the reference resolves while the metric is no closer to
  it than it is to zero is `indeterminate` and unqualifies the report. Here the metric puts the null
  at `8.2e-7` and the reference at `3.2e-13`, against a largest eigenvalue of
  `5.4e3`: rank-deficient, whatever sign the evaluation gave it. An expected
  information has no mode search at the fitted point and no gradient term, and is classified as it is.
<!-- null-cutoff:end -->

The positive control (S0, the 48-subject fixture of `validation/geometric_uncertainty`) factors
with no ridge in every method.

## Categories

The comparison table puts each method in one of four categories:

| Category | Meaning |
|---|---|
| **estimated** | The metric factors with full numerical rank and no ridge, and every fit, draw and dOFV criterion holds: a qualified covariance |
| **unqualified** | The covariance was read from the metric with no ridge, but some criterion fails: the fit (not converged, boundary diagnostics, a nearly singular conditional Hessian), the metric's numerical rank, the draws, or the dOFV test |
| **regularized** | The metric does not factor. The covariance reported is that of the metric plus the ridge, and along the direction that did not factor its variance is the ridge's |
| **unavailable** | No covariance: the method ended with a named error |

`qualified = false` is never used here to mean "no covariance". The two are separate columns.

`mantra fit` writes the unavailable outcome the same way (issue #323): where the default uncertainty
step after a fit ends in a named error, the fit is kept with `uncertainty` null and
`uncertainty_unavailable` holding the error, the command exits 0 with a warning, its bundle is
`partial` with one more warning and failure counted, and its progress ends `run_partial` with an
`uncertainty_unavailable` count. A request the step would refuse on its own (an invalid one, or
draws or dOFV under a population prior) is refused before the fit instead. `mantra uncertainty`,
whose report is its result, still ends in the error.

## Scenarios

All but S4 are fitted, with the default `Rtr`, to the same 48-subject oral population as the
positive control (its events, unchanged). The models are written by `generate_fixture.py`.

- **S0, positive control.** The well-characterized fixture of issues #39, #107 and #108.
- **S1, absolute bioavailability from oral data only.** The same model with `F` on the oral route
  (`routes.extravascular.dose_values.bioavailability`). With oral doses only, multiplying `F`,
  `CL` and `V` by one factor leaves every concentration unchanged. That is an exact structural null
  along `d log F = d log CL = d log V`, which in the fitted chart is `(1, 1, 1/(1-F))` on
  `(log CL, log V, logit F)`. It is the textbook reason `F` cannot be estimated without an
  intravenous reference (`validation/multi_route` is the crossover that does estimate it).
- **S2, a variance the data do not have.** The same model with an inter-individual variance on `Ka`.
  The data were simulated without one, so its true value is zero.
- **S3, a converged fit at a saddle.** The one-compartment oral model in a parameterization that is
  exactly symmetric under exchanging the absorption and elimination rates: `KA`, `KE` and the
  per-unit-dose amplitude `A = KA/V`, with `V_i = KA/A_i`, `CL_i = KE V_i` and IIV on `A`. On the
  diagonal `KA = KE` the objective's gradient has no antisymmetric component. The fit is started
  where the tied model (one rate `K` for both) is optimal, which by the symmetry is a stationary
  point of the full model. A gradient-based convergence test accepts it after one iteration (table
  below). Started anywhere else, every optimizer leaves the diagonal; see "How S3 was reached".
- **S4, a nearly singular conditional Hessian.** The stiff target-binding `generic_ode` fixture of
  `validation/laplace_curvature` (seed 11), where subject `s20`'s conditional Hessian is nearly
  singular against its prior. Full tier only (its fit and its SIR candidates are slow).

<!-- fits:start -->
| Scenario | What it is | Converged | Objective | Iterations | Subjects evaluated | Boundary diagnostics | Conditional-Hessian audit |
|---|---|---|---:|---:|---:|---:|---|
| S0 | positive control: the well-characterized 48-subject oral population | yes | 18.1781 | 6 | 48 / 48 | 0 | — |
| S1 | absolute bioavailability from oral data only (exact structural null) | yes | 18.1781 | 37 | 48 / 48 | 1 | — |
| S2 | an inter-individual variance on Ka the data were simulated without | yes | 17.2624 | 17 | 48 / 48 | 3 | — |
| S3 | a converged fit at the exchange-symmetry saddle of a flip-flop parameterization | yes | 639.7079 | 1 | 48 / 48 | 1 | — |
| S4 | a nearly singular conditional Hessian (stiff target binding, subject s20) | **no** | 1654.0607 | 200 | 36 / 36 | 2 | `s20` (0.0020) |
<!-- fits:end -->

## What each method did

<!-- outcomes:start -->
| Scenario | Method | Covariance | Metric before any ridge | Ridge taken | Not qualified because | Named failure | Failed / requested |
|---|---|---|---|---:|---|---|---:|
| S0 | geometry, full observed Laplace Hessian | **estimated** | `positive_definite` | 0 | — | — | 0 / 1000 draws |
| S0 | geometry, expected block-product information | **estimated** | `positive_definite` | 0 | — | — | 0 / 1000 draws |
| S0 | SIR from the fitted block covariance | **estimated** | `positive_definite` | 0 | — | — | 0 / 2000 candidates |
| S0 | SIR from the full observed geometry | **estimated** | `positive_definite` | 0 | — | — | 0 / 2000 candidates |
| S0 | SIR from the expected-product geometry | **unqualified** | `positive_definite` | 0 | `sir_proposal_under_dispersed` | — | 0 / 2000 candidates |
| S1 | geometry, full observed Laplace Hessian | **regularized** | `regularized_rank_deficient` | 1.00e-06 | `fit_boundary_diagnostics`, `metric_regularized_rank_deficient`, `d_ofv_cdf_above_chi_square` | — | 0 / 1000 draws |
| S1 | geometry, expected block-product information | **regularized** | `regularized_rank_deficient` | 1.00e-06 | `fit_boundary_diagnostics`, `metric_regularized_rank_deficient`, `d_ofv_cdf_above_chi_square` | — | 0 / 1000 draws |
| S1 | SIR from the fitted block covariance | **regularized** | `regularized_rank_deficient` | 1.00e-06 | `fit_boundary_diagnostics`, `metric_regularized_rank_deficient` | — | 1942 / 2000 candidates |
| S1 | SIR from the full observed geometry | **regularized** | `regularized_rank_deficient` | 1.00e-06 | `fit_boundary_diagnostics`, `metric_regularized_rank_deficient` | — | 1942 / 2000 candidates |
| S1 | SIR from the expected-product geometry | **regularized** | `regularized_rank_deficient` | 1.00e-06 | `fit_boundary_diagnostics`, `metric_regularized_rank_deficient`, `sir_proposal_under_dispersed` | — | 1525 / 2000 candidates |
| S2 | geometry, full observed Laplace Hessian | **unqualified** | `positive_definite` | 0 | `fit_boundary_diagnostics`, `draw_failure_fraction`, `d_ofv_cdf_above_chi_square` | — | 134 / 1000 draws |
| S2 | geometry, expected block-product information | **regularized** | `regularized_rank_deficient` | 1.00e-06 | `fit_boundary_diagnostics`, `metric_regularized_rank_deficient`, `draw_failure_fraction`, `d_ofv_cdf_above_chi_square` | — | 717 / 1000 draws |
| S2 | SIR from the fitted block covariance | **unqualified** | `positive_definite` | 0 | `fit_boundary_diagnostics` | — | 1991 / 2000 candidates |
| S2 | SIR from the full observed geometry | **unqualified** | `positive_definite` | 0 | `fit_boundary_diagnostics` | — | 1995 / 2000 candidates |
| S2 | SIR from the expected-product geometry | **regularized** | `regularized_rank_deficient` | 1.00e-06 | `fit_boundary_diagnostics`, `metric_regularized_rank_deficient`, `sir_proposal_under_dispersed` | — | 1985 / 2000 candidates |
| S3 | geometry, full observed Laplace Hessian | **regularized** | `regularized_indefinite` | 1 | `fit_boundary_diagnostics`, `metric_regularized_indefinite`, `d_ofv_below_fitted_objective` | — | 0 / 1000 draws |
| S3 | geometry, expected block-product information | **regularized** | `regularized_rank_deficient` | 1.00e-06 | `fit_boundary_diagnostics`, `metric_regularized_rank_deficient`, `d_ofv_cdf_above_chi_square`, `d_ofv_below_fitted_objective` | — | 0 / 1000 draws |
| S3 | SIR from the fitted block covariance | **regularized** | `regularized_indefinite` | 1 | `fit_boundary_diagnostics`, `metric_regularized_indefinite`, `d_ofv_below_fitted_objective`, `sir_proposal_under_dispersed` | — | 0 / 2000 candidates |
| S3 | SIR from the full observed geometry | **regularized** | `regularized_indefinite` | 1 | `fit_boundary_diagnostics`, `metric_regularized_indefinite`, `d_ofv_below_fitted_objective`, `sir_proposal_under_dispersed` | — | 0 / 2000 candidates |
| S3 | SIR from the expected-product geometry | **regularized** | `regularized_rank_deficient` | 1.00e-06 | `fit_boundary_diagnostics`, `metric_regularized_rank_deficient`, `d_ofv_below_fitted_objective`, `sir_proposal_under_dispersed` | — | 1851 / 2000 candidates |
| S4 | geometry, full observed Laplace Hessian | **regularized** | `regularized_indefinite` | 10 | `fit_not_converged`, `fit_boundary_diagnostics`, `metric_regularized_indefinite`, `d_ofv_below_fitted_objective` | — | 0 / 1000 draws |
| S4 | geometry, expected block-product information | **unqualified** | `positive_definite` | 0 | `fit_not_converged`, `fit_boundary_diagnostics`, `draw_failure_fraction`, `d_ofv_cdf_above_chi_square` | — | 1 / 1000 draws |
| S4 | SIR from the fitted block covariance | **regularized** | `regularized_indefinite` | 10 | `fit_not_converged`, `fit_boundary_diagnostics`, `metric_regularized_indefinite`, `d_ofv_below_fitted_objective`, `sir_proposal_under_dispersed` | — | 0 / 2000 candidates |
| S4 | SIR from the full observed geometry | **regularized** | `regularized_indefinite` | 10 | `fit_not_converged`, `fit_boundary_diagnostics`, `metric_regularized_indefinite`, `d_ofv_below_fitted_objective`, `sir_proposal_under_dispersed` | — | 0 / 2000 candidates |
| S4 | SIR from the expected-product geometry | **unqualified** | `positive_definite` | 0 | `fit_not_converged`, `fit_boundary_diagnostics` | — | 125 / 2000 candidates |
<!-- outcomes:end -->

How to read it:

- **S1 (exact null).** Every method's metric is rank-deficient along the analytic null direction,
  and every covariance is regularized. The observed Hessian's own value along the null is its
  evaluation errors, of a sign that differed by platform (issue #297); its reference puts the null
  at rounding, so it is named rank-deficient, not indefinite and not positive definite, and it takes
  the ridge whether that rounding let it factor or not.
  - SIR's resample passes its dOFV test from the two Hessian proposals. Along an exact null every
    candidate has the fitted objective, so the weights cannot correct a proposal whose width there
    is the ridge's. The dOFV criterion alone would have qualified a covariance that is not one;
    the metric's outcome is what unqualifies it.
  - Most SIR candidates fall outside the declared domain (a negative `CL`, `V` or `F` drawn from a
    ridge-wide natural-space proposal). They stay in the denominators as
    `outside_declared_domain`, and no candidate failed its evaluation. These are invalid draws, a
    different outcome from a metric that does not factor.
- **S2 (absent variance).** The fit converges with boundary diagnostics: Omega near-singular, a
  near-boundary correlation, and an uninformed Omega coordinate.
  - The observed Hessian factors with full numerical rank. Its weakest eigenvalue, on
    `log omega_Ka`, is small but above the cutoff, so that report is unqualified by the fit and
    its draws, not by its metric.
  - The expected information factors too, but its eigenvalue on that coordinate is rounding: it
    takes the ridge (`regularized_rank_deficient`, `factors_unregularized` true), so its covariance
    there is the ridge's rather than rounding's.
  - This is where draws are **invalid**. A draw of a variance the data put at zero lands where the
    covariance's last Cholesky pivot is below the fit's floor, where its log overflows, or where
    the chart's Jacobian is singular. Each is refused by name and kept in the denominator; that is
    most of the expected metric's draws. SIR's natural-space candidates for the same Omega are
    mostly not positive definite and are counted `outside_declared_domain`.
- **S3 (saddle).** The fit converged on the diagonal, at an objective far above the minimum
  (table in "How S3 was reached").
  - The observed Hessian is indefinite along `(+1, -1)` on `(log KA, log KE)`. It took a ridge of
    one, and under the old schedule that was a quiet success.
  - The expected information is rank-deficient along the same direction: it carries no
    first-order information there.
  - Both geometry methods' draws find objectives below the fitted one.
- **S4 (conditional Hessian).** The fit does not converge, and its conditional-Hessian audit names
  `s20`.
  - The expected information factors with full rank. Those reports are unqualified by the fit, not
    by their metric: the distinct outcome where the covariance exists and the approximation behind
    it is unreliable.
  - The observed Hessian is indefinite, but it is not the objective's curvature. Along its most
    negative direction the objective, evaluated alone, **rises** on both sides (the S4 profile
    check). Where a block's conditional Hessian is nearly singular the Laplace objective is not
    locally quadratic, and a Hessian read there describes nothing a covariance could use.
  - A geometry draw fails because `s20` has no Laplace term at it (issue #276), and it is counted
    in the table above.
- **Unavailable.** No method ended without a covariance in any scenario. The ridge reaches every
  metric that has a unit in every coordinate. The one matrix it cannot lift, a `real`-domain
  coordinate (no unit of its own) carrying no information, is refused by the fitters first
  (issue #278), so no accepted fit leads there. The named error that path would return (operator,
  ridges tried, inertia, smallest eigenvalue and its direction) is tested in `metric_spectrum.rs`.

## The metric before any ridge

<!-- spectra:start -->
| Scenario | Metric | Smallest eigenvalue | Its reference | Largest | Rank tolerance | + / − / 0 | Condition | Factors unregularized | Weakest direction (chart units) |
|---|---|---:|---:|---:|---:|---:|---:|---|---|
| S0 | full observed Laplace Hessian | 45.73 | 45.73 | 5402 | 5.40e-07 | 8 / 0 / 0 | 118 | yes | +0.990 `omega_log_cholesky_1_0`, +0.139 `omega_log_cholesky_0_0` |
| S0 | expected block-product information | 45.83 | — | 8.424e+04 | 8.42e-06 | 8 / 0 / 0 | 1.84e+03 | yes | +0.990 `omega_log_cholesky_1_0`, +0.141 `omega_log_cholesky_0_0` |
| S0 | block-decoupled full observed Laplace Hessian (dense fixed-effect block, diagonal elsewhere) | 46.74 | 46.74 | 5401 | 5.40e-07 | 8 / 0 / 0 | 116 | yes | +1.000 `omega_log_cholesky_1_0` |
| S1 | full observed Laplace Hessian | 8.151e-07 | 3.156e-13 | 5417 | 5.42e-07 | 8 / 0 / 1 | 6.65e+09 | yes | +0.902 `logit_F`, +0.306 `log_CL`, +0.306 `log_V` |
| S1 | expected block-product information | 1.178e-13 | — | 7.711e+04 | 7.71e-06 | 8 / 0 / 1 | — | no | +0.902 `logit_F`, +0.306 `log_V`, +0.306 `log_CL` |
| S1 | block-decoupled full observed Laplace Hessian (dense fixed-effect block, diagonal elsewhere) | 8.151e-07 | 3.142e-13 | 5416 | 5.42e-07 | 8 / 0 / 1 | 6.64e+09 | yes | +0.902 `logit_F`, +0.306 `log_CL`, +0.306 `log_V` |
| S2 | full observed Laplace Hessian | 1.765e-05 | 1.765e-05 | 5628 | 5.63e-07 | 11 / 0 / 0 | 3.19e+08 | yes | +1.000 `omega_log_cholesky_2_2` |
| S2 | expected block-product information | 4.121e-11 | — | 8.435e+04 | 8.44e-06 | 10 / 0 / 1 | — | yes | +1.000 `omega_log_cholesky_2_2` |
| S2 | block-decoupled full observed Laplace Hessian (dense fixed-effect block, diagonal elsewhere) | 1.765e-05 | 1.765e-05 | 5628 | 5.63e-07 | 11 / 0 / 0 | 3.19e+08 | yes | +1.000 `omega_log_cholesky_2_2` |
| S3 | full observed Laplace Hessian | -270.2 | -270.2 | 4046 | 4.05e-07 | 5 / 1 / 0 | — | no | +0.707 `log_KA`, -0.707 `log_KE` |
| S3 | expected block-product information | 2.829e-13 | — | 1.643e+04 | 1.64e-06 | 5 / 0 / 1 | — | no | +0.707 `log_KA`, -0.707 `log_KE` |
| S3 | block-decoupled full observed Laplace Hessian (dense fixed-effect block, diagonal elsewhere) | -270.2 | -270.2 | 4022 | 4.02e-07 | 5 / 1 / 0 | — | no | +0.707 `log_KA`, -0.707 `log_KE` |
| S4 | full observed Laplace Hessian | -6.443e+06 | -6.443e+06 | 2.472e+06 | 6.44e-04 | 7 / 3 / 0 | — | no | +0.681 `log_KEL`, +0.596 `omega_log_cholesky_1_0`, +0.388 `omega_log_cholesky_0_0`, +0.113 `log_KDEG` |
| S4 | expected block-product information | 10.79 | — | 3.314e+04 | 3.31e-06 | 10 / 0 / 0 | 3.07e+03 | yes | +0.875 `omega_log_cholesky_1_1`, +0.428 `omega_log_cholesky_1_0`, -0.228 `omega_log_cholesky_0_0` |
| S4 | block-decoupled full observed Laplace Hessian (dense fixed-effect block, diagonal elsewhere) | -2.804e+06 | -2.804e+06 | 1.320e+06 | 2.80e-04 | 7 / 3 / 0 | — | no | +0.966 `log_KEL`, -0.246 `log_R0` |
<!-- spectra:end -->

## Telling a genuine non-estimable direction from a numerical defect or a ridge limit

`verify_uncertainty_failure_oracle.py` uses NumPy and the report, and no mantra code. It checks
five things:

- **The spectrum.** `numpy.linalg.eigh` of every reported unregularized metric reproduces the
  eigenvalues, and the declared cutoff reproduces the inertia. A disagreement would be an
  eigensolver defect, not a property of the model.
- **The ridge.** The reported coordinate covariance is the NumPy inverse of the metric plus the
  reported ridge. At the previous ridge of the schedule the metric is not positive definite, so the
  ridge taken is the first that factors, not an arbitrary one.
- **A ridge sweep.** From `1e-8` to `1e-2`, the variance (in chart units) along the direction a
  metric does not inform scales as one over the ridge (log-log slope `-1`): it is the ridge's. An
  identified direction moves by about `ridge d_k / lambda_k` to first order. Where that is below
  `1e-3`, its variance does not move, and a positive definite metric's weakest variance at the
  smallest ridge is the unregularized one.
- **The analytic directions.** The reported weakest direction is S1's analytic null, and S3's
  antisymmetric direction, to within `1e-3` rad. The unregularized metric annihilates the null, and
  has the antisymmetric direction as an eigenvector with a negative eigenvalue.
- **Objective profiles** along the weakest observed direction, from objective evaluations alone:
  - **S0:** the objective rises with the reported smallest eigenvalue.
  - **S3:** it falls on both sides of the fitted point with the reported negative curvature. That
    is a saddle, not rounding.
  - **S1, along a straight line in its weakest direction:** the objective grows as the fourth power
    of the step, not the second, which is a null direction of a curved valley (`logit F` is not
    linear in `log F`).
  - **S1, along the exact null curve** (`F`, `CL`, `V` scaled together): the objective is constant
    to rounding.
  - **S4:** the objective rises on both sides where the observed Hessian says it falls. That
    negative eigenvalue is not a saddle; it is a Hessian read where the objective is not quadratic.

<!-- profiles:start -->
| Objective-profile check | Value | Expected |  |
|---|---:|---:|---|
| S0: objective along the weakest direction has the reported curvature (2 dObj / s^2 at s = +-0.01 vs lambda) | 0.00276 | 0.02 | pass |
| S1: along the straight weakest line the objective grows as step^4 (order from s = 0.01 to 0.1) | 3.99 | 4.0 | pass |
| S1: objective is constant along the exact null curve (F, CL, V scaled together; max \|dObj\| up to step 0.3) | 6.04e-14 | 1e-09 | pass |
| S3: objective along the weakest direction has the reported curvature (2 dObj / s^2 at s = +-0.01 vs lambda) | 3.37e-05 | 0.02 | pass |
| S3: objective falls on both sides of the fitted point along the negative direction (a saddle) | yes | True | pass |
| S4: along the observed Hessian's negative direction the objective rises on both sides: it is not the objective's local curvature where a conditional Hessian is nearly singular | yes | True | pass |
<!-- profiles:end -->

<!-- checks:start -->
| Independent check (NumPy, no mantra code) | Pass |
|---|---:|
| objective along the weakest direction has the reported curvature | 2 / 2 |
| category follows from spectrum and qualification | 25 / 25 |
| a qualified report has a positive definite metric of full rank | 4 / 4 |
| eigenvalues agree with numpy.linalg.eigh | 25 / 25 |
| inertia by the declared tolerance | 10 / 10 |
| the smallest ridge leaves the weakest direction's variance where the unregularized metric puts it | 4 / 4 |
| inertia by its reference | 15 / 15 |
| along the straight weakest line the objective grows as step^4 | 1 / 1 |
| objective is constant along the exact null curve | 1 / 1 |
| coordinate covariance is the inverse of the metric at its ridge | 6 / 6 |
| the previous ridge of the schedule leaves the metric not positive definite | 10 / 10 |
| weakest direction is the analytic null direction | 10 / 10 |
| the unregularized metric annihilates the analytic direction | 7 / 7 |
| variance along the null direction scales as 1/ridge | 4 / 4 |
| variances along the identified directions the ridge barely touches do not move with it | 4 / 4 |
| a metric that factors as it is took the ridge for a direction it does not resolve | 5 / 5 |
| the reference's value along the analytic direction is within the rank tolerance | 3 / 3 |
| objective falls on both sides of the fitted point along the negative direction | 1 / 1 |
| the analytic direction is an eigenvector of the unregularized metric | 3 / 3 |
| the metric is negative along the analytic direction | 3 / 3 |
| along the observed Hessian's negative direction the objective rises on both sides: it is not the objective's local curvature where a conditional Hessian is nearly singular | 1 / 1 |
<!-- checks:end -->

![Spectra, profiles and ridge sweep](assets/uncertainty-failure.png)

The figure has three parts:

- **Top:** each scenario's eigenvalues relative to the largest, by method. Triangles are negative,
  and the dashed line is the null cutoff.
- **Bottom left:** the objective profiles.
- **Bottom right:** the ridge sweep.

## How S3 was reached

From the package's own symmetric start (`KA = KE` at the truth's geometric-mean rate), no
optimizer stays on the diagonal:

- the rounding asymmetry of the evaluation grows along the negative direction, so which of the two
  flip-flop twins (`KA` and `KE` exchanged, the same objective) an optimizer breaks toward is
  decided by rounding: under the platform's C runtime `lbfgs` took the other twin (issue #296);
- `rtr`, `natural_gradient` and `lbfgs` reach the minimum;
- `fisher` stops far above it, at a stationary point the rounding also chooses (a boundary optimum
  where Omega collapsed, under the platform's C runtime; a rate running off to infinity now);
- `bfgs`, which steps in the chart's raw coordinates, walks into the degenerate region where both
  rates go to zero.

The last two are stationary points that their boundary diagnostics flag.

The saddle is reached as a converged fit only from the tied model's optimum. There the gradient's
antisymmetric component is zero by symmetry and stays so.

<!-- symmetric-start:start -->
| Fit | Converged | Objective | KA | KE |
|---|---|---:|---:|---:|
| `rtr` | yes | 391.4926 | 1.083 | 0.1025 |
| `bfgs` | yes | 1455.0930 | 1.092e-07 | 1.092e-07 |
| `lbfgs` | yes | 391.4926 | 1.083 | 0.1025 |
| `natural_gradient` | yes | 391.4926 | 1.083 | 0.1025 |
| `fisher` | yes | 1473.6582 | 0.001826 | 3.718e+43 |
| tied model (`K = KA = KE`), `rtr` | yes | 639.7079 | 0.3279 | 0.3279 |
| S3: full model from the tied optimum, `rtr` | yes | 639.7079 | 0.3279 | 0.3279 |
<!-- symmetric-start:end -->

## Reproduce

```sh
cargo build --release -p mantra-fit --example uncertainty_failure_study
just uncertainty-failure        # smoke tier (S0, S1, S3), README.smoke.md, every commit
just uncertainty-failure-full   # this page, on demand
```

One scenario through the CLI (S1, observed Hessian):

```sh
python3 validation/uncertainty_failure/generate_fixture.py .
mantra fit validation/uncertainty_failure/fixtures/oral_bioavailability.model.json \
  validation/geometric_uncertainty/fixtures/population.events.json --max-iterations 200 --output s1.fit.json
mantra uncertainty validation/uncertainty_failure/fixtures/oral_bioavailability.model.json \
  validation/geometric_uncertainty/fixtures/population.events.json --fit-result s1.fit.json --output s1.uncertainty.json
```

`s1.uncertainty.json` then carries `metric_spectrum.outcome = "regularized_rank_deficient"`,
`qualification.qualified = false` and the `metric_regularized_rank_deficient` diagnostic naming
`logit_F`, `log_CL`, `log_V`.

Machine-readable evidence:

- `reports/study.json`: the full tier. Per scenario: the fit, each method's spectrum, ridge,
  qualification, draws and candidates, and the objective profiles.
- `reports/oracle.json`: every independent check, and the ridge sweeps.
- `reports/*_smoke.json`: the smoke tier.

## Non-claims

- These are local covariance approximations at one fitted point. A positive definite metric of full
  rank is necessary for a defensible Gaussian covariance, not sufficient. S4 is the case where the
  metric is fine and the approximation behind it is not.
- The null cutoff is a numerical-rank convention. A weakly informed direction just above it (S2's
  observed Hessian) gives a covariance the metric supports and the fit does not.
- An observed Hessian's reference measures the evaluated metric's error at one point, from modes
  solved tighter and Newton steps to stationarity. It is not a bound: a direction whose error the
  reference itself does not resolve (an error below the reference's own) is not caught.
- S3's saddle is reached by construction (the tied model's optimum). That it is reachable at all
  says a gradient-based convergence test cannot tell a saddle from a minimum. It does not say how
  often a fit lands on one.
- The occasion, group, group-occasion and group-chain providers share the pipeline and report the
  same spectrum and qualification, but this study exercises the single-level surface only.

## History

- dc8b00a4 (2026-10-16): the positive control's observed-Hessian covariance before and after the
  pipeline stopped taking a `1e-6` relative ridge on every metric (at most `1.2e-6` relative on any
  variance); superseded by the ridge-free factorization this page records; see git history at
  dc8b00a4.

<!-- evidence-tier: full -->
