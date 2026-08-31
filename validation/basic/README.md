# Basic one-compartment validation

This case exercises MANTRA's built-in oral one-compartment population model end to
end. Eight deterministic synthetic subjects are generated from known `CL`, `V`, and
`Ka`, then fitted from displaced initial values with the population variability and
residual model held fixed.

![Multiple-subject profiles, DV versus IPRED, DV versus PRED, and parameter recovery](assets/simple-model-diagnostics.svg)

The dashboard is generated directly from the checked-in
[fit result](reports/simple_population_fit.json). `PRED` is the fitted population
prediction at eta zero; `IPRED` uses each subject's fitted conditional eta mode.

## Parameter recovery

| Parameter | Ground truth | Estimate | SE | RSE |
|---|---:|---:|---:|---:|
| CL (L/h) | 4.000 | 4.140 | 0.298 | 7.19% |
| V (L) | 20.000 | 19.990 | 1.477 | 7.39% |
| Ka (1/h) | 1.200 | 1.204 | 0.112 | 9.34% |

RSE is computed from the inverse observed fixed-effect Hessian in the log-positive
parameter chart, then transformed to the natural parameter scale with the delta
method. Full-precision values and relative bias are in the
[parameter-recovery report](reports/simple_parameter_recovery.json).

The fit met its objective-change convergence criterion in 29 outer iterations,
with `0 / 8` conditional eta-mode failures. This compact deterministic case is a
regression fixture, not a claim about estimator calibration; broader stochastic
coverage belongs in the population validation ladder.

Regenerate the fixtures, fit, reports, and visual with `just validation`.
