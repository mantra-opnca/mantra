# Basic one-compartment validation

This case exercises MANTRA's built-in oral one-compartment population model end to
end. Eight subjects' etas and residual noise are drawn (with a fixed seed, so the
fixture stays reproducible) from known `CL`, `V`, `Ka`, `Omega`, and residual scales,
then the fixed effects, the dense Omega block, and the residual scales are all
jointly fit from displaced initial values on the product manifold — nothing is held
fixed at truth.

![Multiple-subject profiles, DV versus IPRED, DV versus PRED, fixed-effect recovery, residual-error recovery, and Omega diagonal recovery](assets/simple-model-diagnostics.svg)

The dashboard is generated directly from the checked-in
[fit result](reports/simple_population_fit.json). `PRED` is the fitted population
prediction at eta zero; `IPRED` uses each subject's fitted conditional eta mode.

## Parameter recovery

| Parameter | Ground truth | Estimate | SE | RSE |
|---|---:|---:|---:|---:|
| CL (L/h) | 4.000 | 4.072 | 0.171 | 4.19% |
| V (L) | 20.000 | 18.107 | 0.990 | 5.47% |
| Ka (1/h) | 1.200 | 1.041 | 0.107 | 10.33% |
| SIGMA_ADD (mg/L) | 0.030 | 0.0258 | 0.0064 | 24.67% |
| SIGMA_PROP (unitless) | 0.060 | 0.0516 | 0.0069 | 13.36% |

Fixed-effect RSE is computed from the inverse dense observed Hessian in the
log-positive parameter chart, then transformed to the natural parameter scale with
the delta method. Residual-scale RSE uses the same delta method but a per-coordinate
diagonal observed curvature rather than the dense Hessian (cross terms between
`SIGMA_ADD` and `SIGMA_PROP` are approximated as zero). Full-precision values and
relative bias are in the [parameter-recovery report](reports/simple_parameter_recovery.json).

Omega is fit in a log-Cholesky chart and reported on its natural variance/covariance
scale. Its standard errors propagate the inverse per-coordinate diagonal observed
curvature through the full closed-form Jacobian of `Omega = L L^T`; cross-coordinate
Omega curvature is still omitted and declared in every uncertainty record. Relative
SE is `null` when a fitted covariance is exactly zero rather than being serialized as
an infinity. With only eight subjects identifying a 3x3 covariance matrix, diagonal
recovery is visibly noisier (-66% to +29% relative bias) than the fixed effects — that
is expected small-sample behavior for a covariance-component MLE, not an estimator
bug; a larger population belongs in the stochastic validation ladder, not this fast
regression fixture.

The fit met its objective-change convergence criterion in 31 outer iterations, with
`0 / 8` conditional eta-mode failures and no boundary diagnostics (near-singular
Omega, near-1 IIV correlation, or a collapsed residual scale) triggered at the
fitted point. This compact case is a regression fixture, not a claim about
estimator calibration; broader stochastic coverage belongs in the population
validation ladder.

Regenerate the fixtures, fit, reports, and visual with `just validation`.
