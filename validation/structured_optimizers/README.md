# Optimizers on occasion- and group-level plans (issue #314)

Since issue #185 one `mantra fit` fits every latent structure, each by its structure's fitter. Issue
#314 asked which optimizers besides `rtr` may step those fitters. The rule is the issue's acceptance:
an optimizer is listed for a structure (`OptimizerSpec::latent_structures`, `mantra optimizers`)
exactly where it reaches `rtr`'s optimum on that structure's acceptance cohort, and is refused by
name, with the measured reason, everywhere else.

<!-- stamp:start -->
Computed at `dfc0496c6a` (clean tree), 14 threads, a budget of 600 iterations, objective agreement 0.0001 nats.
<!-- stamp:end -->

<!-- outcome:start -->
**23 of 36** optimizer-structure pairs reach `rtr`'s optimum and are listed; the catalog the study ran with lists exactly those.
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
| optimizer | `occasion` | `group` | `group_occasion` | `group_chain` |
|---|---|---|---|---|
| `natural-gradient` | listed | refused | refused | refused |
| `fisher` | refused | refused | refused | refused |
| `euclidean` | refused | refused | refused | refused |
| `bfgs` | listed | listed | listed | listed |
| `lbfgs` | listed | listed | listed | listed |
| `rbfgs` | refused | listed | refused | listed |
| `gage` | listed | listed | listed | listed |
| `cma-es` | listed | listed | listed | listed |
| `multistart` | listed | listed | listed | listed |
<!-- catalog:end -->

![objective gap to rtr by optimizer and structure](assets/structured-optimizers.svg)

The dashed line is the objective agreement; a hatched bar is an optimizer the catalog refuses on that
structure, and a bar at 10 is a fit that failed outright.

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
Converged at a worse point: `fisher` on `occasion` (+0.94 nats, `IOV_CL[0]` 13 chart units from rtr's); `rbfgs` on `occasion` (+0.94 nats, `IOV_CL[0]` 128 chart units from rtr's); `rbfgs` on `group_occasion` (+0.98 nats, `IOV_CL[0]` 32 chart units from rtr's).
<!-- collapse:end -->

## Every fit

<!-- runs:start -->
| structure | optimizer | listed | converged | objective − rtr | largest chart difference | iterations | final gradient norm | wall (s) |
|---|---|---|---|---:|---:|---:|---:|---:|
| `occasion` | `rtr` | reference | yes | +0.00e+00 | 0.00e+00 | 15 | 2.98e-07 | 0.09 |
| `occasion` | `natural-gradient` | yes | yes | +1.45e-08 | 3.34e-05 | 548 | 9.85e-04 | 1.81 |
| `occasion` | `fisher` | **no** | yes | +9.37e-01 | 1.34e+01 | 440 | 9.89e-04 | 1.43 |
| `occasion` | `euclidean` | **no** | **no** | +1.97e-04 | 1.69e-02 | 600 | 1.78e-01 | 3.69 |
| `occasion` | `bfgs` | yes | yes | +4.92e-12 | 2.61e-07 | 22 | 5.09e-05 | 0.08 |
| `occasion` | `lbfgs` | yes | yes | +1.69e-10 | 1.39e-05 | 27 | 4.27e-04 | 0.09 |
| `occasion` | `rbfgs` | **no** | yes | +9.37e-01 | 1.28e+02 | 16 | 1.55e-04 | 0.07 |
| `occasion` | `gage` | yes | yes | +6.03e-12 | 2.33e-07 | 22 | 2.57e-08 | 0.07 |
| `occasion` | `cma-es` | yes | yes | +2.74e-12 | 4.05e-07 | 17 | 1.90e-06 | 0.05 |
| `occasion` | `multistart` | yes | yes | -7.11e-15 | 2.64e-12 | 15 | 2.98e-07 | 0.21 |
| `group` | `rtr` | reference | yes | +0.00e+00 | 0.00e+00 | 9 | 4.14e-06 | 0.03 |
| `group` | `natural-gradient` | **no** | **no** | +4.79e-04 | 1.01e-02 | 600 | 1.29e-01 | 2.02 |
| `group` | `fisher` | **no** | **no** | +4.72e-04 | 1.00e-02 | 600 | 1.28e-01 | 2.03 |
| `group` | `euclidean` | **no** | **no** | +2.97e-04 | 1.45e-02 | 600 | 2.42e-01 | 18.62 |
| `group` | `bfgs` | yes | yes | +2.69e-12 | 7.39e-08 | 17 | 1.58e-04 | 0.16 |
| `group` | `lbfgs` | yes | yes | +1.61e-11 | 4.89e-07 | 23 | 9.91e-05 | 0.11 |
| `group` | `rbfgs` | yes | yes | +1.46e-09 | 1.12e-05 | 18 | 4.54e-04 | 0.07 |
| `group` | `gage` | yes | yes | -7.32e-12 | 2.09e-08 | 10 | 1.00e-07 | 0.04 |
| `group` | `cma-es` | yes | yes | -6.32e-12 | 1.08e-07 | 9 | 8.70e-06 | 0.04 |
| `group` | `multistart` | yes | yes | -6.93e-12 | 2.16e-08 | 9 | 1.96e-08 | 0.14 |
| `group_occasion` | `rtr` | reference | yes | +0.00e+00 | 0.00e+00 | 9 | 3.70e-06 | 0.07 |
| `group_occasion` | `natural-gradient` | **no** | **no** | +2.22e-03 | 2.75e-02 | 600 | 1.80e-01 | 4.09 |
| `group_occasion` | `fisher` | **no** | **no** | +2.12e-03 | 2.69e-02 | 600 | 1.76e-01 | 4.12 |
| `group_occasion` | `euclidean` | **no** | **no** | +2.14e-02 | 1.23e-01 | 600 | 4.71e+00 | 34.88 |
| `group_occasion` | `bfgs` | yes | yes | -5.03e-12 | 7.91e-08 | 36 | 2.40e-04 | 0.42 |
| `group_occasion` | `lbfgs` | yes | yes | +4.18e-11 | 5.75e-06 | 31 | 7.27e-04 | 0.27 |
| `group_occasion` | `rbfgs` | **no** | yes | +9.81e-01 | 3.21e+01 | 19 | 9.36e-04 | 0.14 |
| `group_occasion` | `gage` | yes | yes | +5.68e-13 | 1.45e-07 | 11 | 7.74e-07 | 0.11 |
| `group_occasion` | `cma-es` | yes | yes | -1.63e-12 | 8.20e-08 | 18 | 1.00e-06 | 0.15 |
| `group_occasion` | `multistart` | yes | yes | -5.07e-12 | 7.15e-08 | 10 | 1.35e-06 | 0.29 |
| `group_chain` | `rtr` | reference | yes | +0.00e+00 | 0.00e+00 | 12 | 1.56e-07 | 0.09 |
| `group_chain` | `natural-gradient` | **no** | **no** | +3.88e-01 | 6.18e+01 | 600 | 6.54e-01 | 4.55 |
| `group_chain` | `fisher` | **no** | **no** | +1.51e-02 | 7.33e-02 | 600 | 6.39e-01 | 4.52 |
| `group_chain` | `euclidean` | **no** | **no** | +8.54e-02 | 4.72e-01 | 600 | 4.08e+00 | 35.95 |
| `group_chain` | `bfgs` | yes | yes | -5.26e-13 | 9.64e-08 | 25 | 1.48e-04 | 0.38 |
| `group_chain` | `lbfgs` | yes | yes | +9.31e-10 | 1.66e-05 | 35 | 3.91e-04 | 0.37 |
| `group_chain` | `rbfgs` | yes | yes | +8.47e-09 | 3.55e-05 | 18 | 5.29e-04 | 0.15 |
| `group_chain` | `gage` | yes | yes | +4.16e-11 | 2.25e-07 | 12 | 6.62e-06 | 0.10 |
| `group_chain` | `cma-es` | yes | yes | +2.29e-12 | 6.11e-08 | 13 | 1.16e-06 | 0.10 |
| `group_chain` | `multistart` | yes | yes | +1.42e-14 | 7.72e-11 | 12 | 1.56e-07 | 0.41 |
<!-- runs:end -->

## Reproduce

```sh
just on-demand structured-optimizers
```
