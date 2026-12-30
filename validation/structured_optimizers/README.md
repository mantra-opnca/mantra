# Optimizers on occasion- and group-level plans (issue #314)

Since issue #185 one `mantra fit` fits every latent structure, each by its structure's fitter. Issue
#314 asked which optimizers besides `rtr` may step those fitters, and at first listed only those that
reached `rtr`'s optimum. Issue #494 changed the rule: being slow is no reason to refuse. Every
optimizer here runs on every structure (`OptimizerSpec::latent_structures`, `mantra optimizers`), and
this study shows which of them reach `rtr`'s optimum in the budget. What it holds them to is that none
claims convergence at a worse point.

<!-- stamp:start -->
Computed at `f1dfe50ac8` (clean tree), 14 threads, a budget of 600 iterations, objective agreement 0.0001 nats.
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
every fit starts from the same point away from the truth in every block.
`crates/mantra-fit/tests/structured_optimizers.rs` and `tests/global_search_structured.rs` hold the
pairs that reach the optimum to it on every commit, and the others to never claiming a worse point.

## Who reaches the optimum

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

The dashed line is the objective agreement; a hatched bar is a fit that stopped short of `rtr`'s
optimum.

## The weak ones

An optimizer that is slow on a structure runs there and says that it has not converged (issue #494).

- **`euclidean`** is steepest descent, with a unit step that the line search only shortens. On the
  single-level basic fixture it needs 278 iterations where `rtr` needs 7, so its cost here is the
  algorithm's, not the structure's.
- **`fisher`, and `natural-gradient` on the group levels**, take unit-length expected-information
  steps that creep along the variance directions. On the single-level basic fixture they do not meet
  their convergence test in 600 iterations either.
- **`fisher` and `rbfgs` where an occasion variance is fitted** can carry the variance Pi to zero.
  The gradient in its log chart vanishes there, so the convergence test passes at a point worse than
  the interior optimum. Before issue #494 three of these fits claimed convergence there.

A fit no longer accepts such a point on its gradient alone
(`crates/mantra-fit/src/collapsed_variance.rs`). Where a line search converges with a logged variance
or residual scale at least three chart units below its start, the exact objective is evaluated with
that coordinate raised, to the start and one, two, three and five units below it. Where one of those
is resolvably lower, the fit moves there and goes on with the budget it has left, at most three
times. If the collapse comes back after that, the fit is not converged and names the coordinate. A
variance whose best value is zero stays there, converged. A fit with no such coordinate is unchanged
to the bit, and `rtr` is never asked.

<!-- collapse:start -->
Converged at a worse point: `fisher` on `occasion` (+0.94 nats, `IOV_CL[0]` 13 chart units from rtr's); `rbfgs` on `occasion` (+0.94 nats, `IOV_CL[0]` 128 chart units from rtr's); `rbfgs` on `group_occasion` (+0.98 nats, `IOV_CL[0]` 32 chart units from rtr's).
<!-- collapse:end -->

## Every fit

<!-- runs:start -->
| structure | optimizer | listed | converged | objective − rtr | largest chart difference | iterations | final gradient norm | wall (s) |
|---|---|---|---|---:|---:|---:|---:|---:|
| `occasion` | `rtr` | reference | yes | +0.00e+00 | 0.00e+00 | 15 | 2.98e-07 | 0.12 |
| `occasion` | `natural-gradient` | yes | yes | +1.45e-08 | 3.34e-05 | 548 | 9.85e-04 | 2.94 |
| `occasion` | `fisher` | **no** | yes | +9.37e-01 | 1.34e+01 | 440 | 9.89e-04 | 2.37 |
| `occasion` | `euclidean` | **no** | **no** | +1.97e-04 | 1.69e-02 | 600 | 1.78e-01 | 5.87 |
| `occasion` | `bfgs` | yes | yes | +1.54e-12 | 3.16e-07 | 30 | 1.04e-04 | 0.15 |
| `occasion` | `lbfgs` | yes | yes | +6.60e-12 | 6.90e-07 | 28 | 5.65e-05 | 0.15 |
| `occasion` | `rbfgs` | **no** | yes | +9.37e-01 | 1.28e+02 | 16 | 1.55e-04 | 0.10 |
| `occasion` | `gage` | yes | yes | +6.03e-12 | 2.33e-07 | 22 | 2.57e-08 | 0.12 |
| `occasion` | `cma-es` | yes | yes | +2.74e-12 | 4.05e-07 | 17 | 1.90e-06 | 0.08 |
| `occasion` | `multistart` | yes | yes | -7.11e-15 | 2.64e-12 | 15 | 2.98e-07 | 0.35 |
| `group` | `rtr` | reference | yes | +0.00e+00 | 0.00e+00 | 9 | 4.14e-06 | 0.06 |
| `group` | `natural-gradient` | **no** | **no** | +4.79e-04 | 1.01e-02 | 600 | 1.29e-01 | 3.35 |
| `group` | `fisher` | **no** | **no** | +4.72e-04 | 1.00e-02 | 600 | 1.28e-01 | 3.34 |
| `group` | `euclidean` | **no** | **no** | +2.97e-04 | 1.45e-02 | 600 | 2.42e-01 | 31.68 |
| `group` | `bfgs` | yes | yes | +1.86e-11 | 1.89e-06 | 34 | 3.96e-04 | 0.19 |
| `group` | `lbfgs` | yes | yes | +5.08e-11 | 1.28e-06 | 32 | 2.56e-04 | 0.21 |
| `group` | `rbfgs` | yes | yes | +1.46e-09 | 1.12e-05 | 18 | 4.54e-04 | 0.11 |
| `group` | `gage` | yes | yes | -7.32e-12 | 2.09e-08 | 10 | 1.00e-07 | 0.07 |
| `group` | `cma-es` | yes | yes | -6.32e-12 | 1.08e-07 | 9 | 8.70e-06 | 0.06 |
| `group` | `multistart` | yes | yes | -6.93e-12 | 2.16e-08 | 9 | 1.96e-08 | 0.23 |
| `group_occasion` | `rtr` | reference | yes | +0.00e+00 | 0.00e+00 | 9 | 3.70e-06 | 0.10 |
| `group_occasion` | `natural-gradient` | **no** | **no** | +2.22e-03 | 2.75e-02 | 600 | 1.80e-01 | 6.47 |
| `group_occasion` | `fisher` | **no** | **no** | +2.12e-03 | 2.69e-02 | 600 | 1.76e-01 | 6.54 |
| `group_occasion` | `euclidean` | **no** | **no** | +2.14e-02 | 1.23e-01 | 600 | 4.71e+00 | 56.87 |
| `group_occasion` | `bfgs` | yes | yes | +1.52e-09 | 2.07e-05 | 41 | 8.51e-04 | 0.43 |
| `group_occasion` | `lbfgs` | yes | yes | +3.07e-09 | 2.64e-05 | 27 | 6.12e-04 | 0.38 |
| `group_occasion` | `rbfgs` | **no** | yes | +9.81e-01 | 3.21e+01 | 19 | 9.36e-04 | 0.24 |
| `group_occasion` | `gage` | yes | yes | +5.68e-13 | 1.45e-07 | 11 | 7.74e-07 | 0.18 |
| `group_occasion` | `cma-es` | yes | yes | -1.63e-12 | 8.20e-08 | 18 | 1.00e-06 | 0.24 |
| `group_occasion` | `multistart` | yes | yes | -5.07e-12 | 7.15e-08 | 10 | 1.35e-06 | 0.46 |
| `group_chain` | `rtr` | reference | yes | +0.00e+00 | 0.00e+00 | 12 | 1.56e-07 | 0.13 |
| `group_chain` | `natural-gradient` | **no** | **no** | +3.88e-01 | 6.18e+01 | 600 | 6.54e-01 | 6.71 |
| `group_chain` | `fisher` | **no** | **no** | +1.51e-02 | 7.33e-02 | 600 | 6.39e-01 | 6.71 |
| `group_chain` | `euclidean` | **no** | **no** | +8.54e-02 | 4.72e-01 | 600 | 4.08e+00 | 55.36 |
| `group_chain` | `bfgs` | yes | yes | +3.79e-12 | 8.72e-07 | 49 | 2.51e-04 | 0.54 |
| `group_chain` | `lbfgs` | yes | yes | +1.01e-09 | 1.27e-05 | 38 | 6.83e-04 | 0.51 |
| `group_chain` | `rbfgs` | yes | yes | +8.47e-09 | 3.55e-05 | 18 | 5.29e-04 | 0.22 |
| `group_chain` | `gage` | yes | yes | +4.16e-11 | 2.25e-07 | 12 | 6.62e-06 | 0.15 |
| `group_chain` | `cma-es` | yes | yes | +2.29e-12 | 6.11e-08 | 13 | 1.16e-06 | 0.16 |
| `group_chain` | `multistart` | yes | yes | +1.42e-14 | 7.72e-11 | 12 | 1.56e-07 | 0.63 |
<!-- runs:end -->

## Reproduce

```sh
just on-demand structured-optimizers
```
