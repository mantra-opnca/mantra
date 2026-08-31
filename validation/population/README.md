# Population objective fixtures

The initial population target is `LaplaceContinuous`, not a generic FOCEI claim.
Reports retain each eta mode, gradient norm, iteration count, Hessian log determinant,
convergence status, and contribution to the population objective.

An executable reduction fixture reverses the supplied subject sequence and requires
bitwise-identical `LaplaceContinuous` objective values, failure counts, and
subject-level results. Population evaluation uses canonical subject-identifier order.

`RuntimePolicy.eta_optimizer` selects between a damped-Newton (observed Hessian) and a
Fisher-scoring (expected information) conditional-mode search; `mantra-fit` offers a matching
pair of population fitters, `fit_natural_gradient` (fixed effects only Fisher-preconditioned)
and `fit_fisher` (fixed effects, Omega, and residual scale all Fisher-preconditioned). See
[`optimizer_runtime.md`](optimizer_runtime.md) for wall-clock/iteration-count evidence of the
tradeoff between them.
