# Variational EM (issues #55, #177), research

`--optimizer variational --population-objective gaussian-variational-bound
--variational-request RULES.json` (`mantra_fit::fit_variational`, `FitConfig::variational`,
`mantra fit-pipeline`). A research stage: opt-in, never the production estimator, never
authoritative in a pipeline, with no uncertainty of its own.

## The objective

Each subject has a Gaussian posterior `q_i = N(m_i, S_i)` on the latent vector `w`, whose prior is
`N(0, I)` (`eta = B(c) w`, the moving basis every single-level closure uses). The stage minimizes

```text
F(theta, q) = sum_i { E_q[ -ln p(y_i | theta, B(c) w) ] + KL(q_i || N(0, I)) }
```

the negative evidence lower bound, named `GaussianVariationalBound`. Every normalizing constant is
kept, so `F` is an upper bound on the marginal negative log-likelihood, and `F` minus that value is
the summed divergence of the posteriors from the conditional distributions. It is never called a
marginal likelihood, and it is not compared with a `LaplaceContinuous` value: score both points
with one `importance-sampling` evaluation.

Under a population prior ([`population-priors.md`](population-priors.md)) the stage minimizes
`map(GaussianVariationalBound)`: the prior's negative log density is added once, and
`population_prior` holds both parts. The closed-form Omega and mean update does not read the prior,
so it is kept only where it also lowers the sum.

The divergence is exact. The expectation is taken over reparameterized draws, `w = m + A e`.

## Five separate choices

| Choice | Field | Values |
| --- | --- | --- |
| Target | `population_objective` | `gaussian-variational-bound` |
| Posterior family | `family` | `mean_field`; `low_rank` with a `rank`; `structured` (full covariance by its Cholesky factor) |
| Schedule | `schedule` | `joint`; `alternating`; `profiled` |
| Optimizer and geometry | `schedule.optimizer`, `posterior_optimizer`, `population_optimizer` | L-BFGS, Adam, natural gradient |
| Gradient route | runtime policy | `forward`, `network_reverse`, `checkpointed_adjoint` (`--ode-gradient`); reported as `gradient_route` |

- **`joint`** moves the shared parameters and every posterior at once: `lbfgs`, `adam` or
  `natural_gradient_adam`.
- **`alternating`** refreshes every posterior by at most `posterior_steps` steps, then takes
  `population_steps` steps of the shared parameters. With `closed_form` the M-step of
  [`iterative-two-stage.md`](iterative-two-stage.md) first moves Omega and the mu-referenced
  parameters to their conditional optimum. The posteriors move with it, so the law of every
  individual parameter stays as it was. The step is kept only where it lowers the bound.
- **`profiled`** (the default) descends `min_q F(theta, q)`: every trial point's posteriors are
  optimized first, so the gradient is the profile's by the envelope theorem.

`draw_rule: fixed` (the default) uses the same noise at every iteration, in antithetic pairs whose
second moment is the identity exactly. The bound is then a smooth function with a gradient test,
and exact where the observation term is quadratic in `w`. It needs `draws` of at least twice the
noise dimension. `fresh` draws new noise at every iteration and is read only by Adam.

The natural gradient is the exact Fisher step in the posterior's own moving chart (`m + C d`,
`C (I + Y)`), so its stationary points are the ordinary gradient's. It is not defined here for
`low_rank`, which is refused by name.

## What it reports

`objective` is the bound at the reported point on `evaluation_draws` draws no step read, with its
standard error; `training_objective` is the bound on the run's own draws. Each subject's posterior,
its term and that term's error are in `posteriors`, and `iterations` has both gradient norms and
the refused trial points.

`converged` is true only for `stationary`: both gradients below `gradient_tolerance` on fixed
draws. `budget`, `no_decrease` and `failed_evaluation` are not convergence, and an Adam run on
fresh draws always ends on its budget. A trial point where any draw cannot be evaluated is refused
and counted, never averaged without that draw. With `fresh` draws the accepted point is also
evaluated on each iteration's new set, and a set with a draw that cannot be evaluated is counted in
`failed_draw_sets` and replaced whole, up to ten sets, before the run stops on `failed_evaluation`
(at the start, before it is refused). The steps then follow the bound over the draws that can be
evaluated, which a boundary diagnostic says. The closing estimate replaces nothing: where one of its
draws fails, the fit is kept with no `objective`, and `closing_failures` names each subject and how
many of its draws failed. A subject with no conditional Gaussian to start from
starts at the prior and is named in `prior_started_subjects`.

## What a posterior step costs

A posterior's own steps hold the shared parameters, so they need the gradient over the random
effects alone. Where a `generic_ode` is integrated and that pass carries fewer derivative columns
than the joint gradient (`q (q + 3) / 2` for `q` random effects, against `q` plus the fixed effects),
the steps take it, and the joint gradient is evaluated once at the posterior they end on. The choice
is made from the plan and the solver policy, never from a solve. The two agree to the solver's
tolerance, not to their bits. `gradient_route` names the pass that gave the shared parameters'
gradient.

## What to expect of a schedule

With rich data a subject's posterior is much narrower than the prior, and in `w` its mean moves
whenever a population mean does. At fixed posteriors a population mean can move by about a posterior
standard deviation, as in EM. On the linear-Gaussian test model (12 subjects) `profiled` was
stationary in under 30 iterations and `alternating` with the closed form in 57, while `joint` with
L-BFGS took 903 and `alternating` by gradient alone 1380. All reach the same point.

## Refused

Occasion, group and period effects, covariance blocks shared by `same`, FREM,
model-triggered events, likelihoods that are not continuous, a plan with no random effect, and
uncertainty options. Each is refused by name.

## Evidence

`crates/mantra-fit/tests/variational.rs`: on a linear-Gaussian model the structured bound's minimum
is the exact maximum-likelihood estimate, its value the exact marginal value and its posteriors the
exact conditional distributions (oracles in `mantra-reference`); the mean-field gap is its closed
form; every schedule reaches one point; the result is the same bits at 1, 2 and 8 threads.
