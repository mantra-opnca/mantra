# Optimizers on occasion- and group-level plans (issue #314)

Since issue #185 one `mantra fit` fits every latent structure, each by its structure's fitter. Issue
#314 asked which optimizers besides `rtr` may step those fitters. The rule is the issue's acceptance:
an optimizer is listed for a structure (`OptimizerSpec::latent_structures`, `mantra optimizers`)
exactly where it reaches `rtr`'s optimum on that structure's acceptance cohort, and is refused by
name, with the measured reason, everywhere else.

<!-- stamp:start -->
<!-- stamp:end -->

<!-- outcome:start -->
<!-- outcome:end -->

## What runs

- **Line-search optimizers** (`euclidean`, `fisher`, `natural-gradient`, `bfgs`, `lbfgs`, `rbfgs`)
  step the structure's own problem (`crates/mantra-fit/src/structured_line_search.rs`): the exact
  `LaplaceContinuous` of the structure's joint latent effects accepts every step, as it does for
  `rtr`'s trust region, through the single-level optimizers' own Armijo search
  (`line_search::armijo_search`) and quasi-Newton states (`bfgs::QuasiNewton`,
  `rbfgs::RiemannianBfgs`). `fisher`, `natural-gradient` and `rbfgs` step in the structure's
  expected-information metric: the occasion fitter's own, and on the group levels a dense metric
  from the group expected-information blocks, an uninformed variance given the information its
  effects would carry if observed (issue #278), as in the occasion metric.
- **Population searches** (`gage`, `cma-es`, `multistart`) search the structure's closure chart,
  every candidate scored cold by the structure's own objective, polished by a fit of the
  structure's fitter (`crates/mantra-fit/src/global_search/structured.rs`). Here each is polished
  by `rtr` over a box of the fixed effects and the structure's own variance coordinate.
- `joint-simultaneous` is not built for a structured plan: the mode searches it would replace are
  12% of an occasion fit's iteration at K = 181 (issue #193). Its refusal says so.

The cohorts are the synthetic cohorts the structured fitters' recovery tests use
(`crates/mantra-fit/tests/support/structured_cohorts.rs`), every variance well inside its cone, and
every fit starts from the same point away from the truth in every block. An optimizer the catalog
does not list runs through `mantra_fit::any_fit::research_fit_any`, which `mantra fit` never reaches.
`crates/mantra-fit/tests/structured_optimizers.rs` and `tests/global_search_structured.rs` hold the
listed pairs to the same rule on every commit.

## The catalog

<!-- catalog:start -->
<!-- catalog:end -->

![objective gap to rtr by optimizer and structure](assets/structured-optimizers.svg)

The dashed line is the objective agreement; a bar edged pink is an optimizer the catalog refuses on
that structure, and a bar at 10 is a fit that failed outright.

## Why an optimizer is refused

- **`euclidean`**: steepest descent, with a unit step that the line search only shortens, has not
  converged after the budget on any structure. On the single-level basic fixture it needs 278
  iterations where `rtr` needs 7, so this is the algorithm, not the structure.
- **`fisher`, `natural-gradient` on the group levels**: their unit-length expected-information steps
  creep along the variance directions and have not converged after the budget. Single-level
  `fisher` and `natural-gradient` on the basic fixture do not meet their convergence test in 600
  iterations either.
- **`fisher`, `rbfgs` where an occasion variance is fitted**: from the acceptance start their
  expected-information steps carry the occasion variance Pi to zero, where the gradient in its log
  chart vanishes, and they stop there, converged, at a worse point than `rtr`'s interior optimum.
  `natural-gradient`, whose covariance steps read the model Hessian's diagonal instead, does reach
  the optimum on the occasion cohort.

<!-- collapse:start -->
<!-- collapse:end -->

## Every fit

<!-- runs:start -->
<!-- runs:end -->

## Reproduce

```sh
just on-demand structured-optimizers
```
