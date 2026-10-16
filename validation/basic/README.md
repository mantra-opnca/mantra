# Basic one-compartment validation

This case exercises MANTRA's built-in oral one-compartment population model end to
end. Eight subjects' etas and residual noise are drawn (with a fixed seed, so the
fixture stays reproducible) from known `CL`, `V`, `Ka`, `Omega`, and residual scales,
then the fixed effects, the dense Omega block, and the residual scales are all
jointly fit from displaced initial values on the product manifold — nothing is held
fixed at truth.

![Multiple-subject profiles, DV versus IPRED, DV versus PRED, fixed-effect recovery, residual-error recovery, and Omega diagonal recovery](assets/simple-model-diagnostics.svg)

The dashboard is generated from the checked-in
[fit result](reports/simple_population_fit.json) and its default geometric
[parameter-uncertainty report](reports/simple_parameter_uncertainty.json). `PRED`
is the fitted population prediction at eta zero; `IPRED` uses each subject's
fitted conditional eta mode. The same covariance-only report is embedded in the fit
result and run bundle by default; `--no-uncertainty` is the explicit opt-out.

## Parameter recovery

<!-- recovery:start -->
| Parameter | Ground truth | Estimate | SE | RSE |
|---|---:|---:|---:|---:|
| CL (L/h) | 4.000 | 4.027 | 0.168 | 4.17% |
| V (L) | 20.000 | 17.931 | 0.979 | 5.46% |
| Ka (1/h) | 1.200 | 1.051 | 0.108 | 10.31% |
| SIGMA_ADD (mg/L) | 0.030 | 0.0258 | 0.0064 | 24.74% |
| SIGMA_PROP (unitless) | 0.060 | 0.0516 | 0.0071 | 13.74% |
<!-- recovery:end -->

The default declares the full dense observed Hessian of the `LaplaceContinuous`
objective, with conditional eta modes profiled per subject and the Laplace
log-determinant included exactly, in the model-declared product chart. Coordinate
covariance is the inverse metric; natural covariance and SE use its first-order
Jacobian delta-method pushforward. RSE is reported only for meaningful ratio-scale
parameters. No draws or per-draw objective evaluations are performed in this default
path. Full-precision values and relative bias are in the
[parameter-recovery report](reports/simple_parameter_recovery.json).

Omega is fit in a row-major log-Cholesky chart and its covariance is transformed
through the full Jacobian of `Omega = L L^T`; the declared dense metric retains
cross-coordinate and cross-block curvature.
Relative SE is `null` for covariance entries because percent RSE is not meaningful on
that signed scale. With only eight subjects identifying a 3x3 covariance matrix,
diagonal recovery is visibly noisier than fixed-effect recovery. That is expected
small-sample behavior for a covariance-component MLE, not an estimator-calibration
claim.

<!-- fit-summary:start -->
The fit met its convergence criterion in 7 outer iterations, had `0 / 8` conditional eta-mode failures, and had no fitted-point boundary diagnostics.
<!-- fit-summary:end -->
Draw and dOFV qualification are `null` because neither optional layer was requested.
This compact case is a regression fixture, not a claim about estimator calibration;
broader stochastic coverage belongs in the population validation ladder.

Regenerate the fixtures, fit, reports, and visual with `just validation`.
