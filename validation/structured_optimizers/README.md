# Optimizers on occasion- and group-level plans (issue #314)

Since issue #185 one `mantra fit` fits every latent structure, each by its structure's fitter. Issue
#314 asked which optimizers besides `rtr` may step those fitters, and at first listed only those that
reached `rtr`'s optimum. Issue #494 changed the rule: being slow is no reason to refuse. Every
optimizer here runs on every structure (`OptimizerSpec::latent_structures`, `mantra optimizers`), and
this study shows which of them reach `rtr`'s optimum in the budget. What it holds them to is that none
claims convergence at a worse point.

<!-- stamp:start -->
Computed at `a412a52501` (clean tree), 14 threads, a budget of 600 iterations, objective agreement 0.0001 nats.
<!-- stamp:end -->

<!-- outcome:start -->
**32 of 44** optimizer-structure pairs reach `rtr`'s optimum; `joint-simultaneous` converges at its own stationary point on 1 more, at most 1.4e-03 nats above; the other 11 stop short of it and none of them reports convergence.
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
- **`joint-simultaneous`** steps the plan's single-level form, a subject with an effect per occasion
  and a group as one unit (`crates/mantra-fit/src/joint_structured.rs`, issue #494). The point it ends
  at is reported by the structure's own fitter. Its stationary point is its own, near the marginal
  optimum and not on it, as on a single-level plan.
- **`ess`** runs the structure's own fitter as its local fit.
- `group-lasso` runs on every structure too, but minimizes another objective, so it is not compared
  here: `crates/mantra-fit/tests/group_lasso_structured.rs`.

The cohorts are the synthetic cohorts the structured fitters' recovery tests use
(`crates/mantra-fit/tests/support/structured_cohorts.rs`), every variance well inside its cone, and
every fit starts from the same point away from the truth in every block.
`crates/mantra-fit/tests/structured_optimizers.rs` and `tests/global_search_structured.rs` hold the
pairs that reach the optimum to it on every commit, and the others to never claiming a worse point.

## Who reaches the optimum

<!-- catalog:start -->
| optimizer | `occasion` | `group` | `group_occasion` | `group_chain` |
|---|---|---|---|---|
| `natural-gradient` | reaches it | stops short | stops short | stops short |
| `fisher` | stops short | stops short | stops short | stops short |
| `euclidean` | stops short | stops short | stops short | stops short |
| `bfgs` | reaches it | reaches it | reaches it | reaches it |
| `lbfgs` | reaches it | reaches it | reaches it | reaches it |
| `rbfgs` | reaches it | reaches it | reaches it | reaches it |
| `joint-simultaneous` | reaches it | reaches it | reaches it | its own point |
| `gage` | reaches it | reaches it | reaches it | reaches it |
| `cma-es` | reaches it | reaches it | reaches it | reaches it |
| `multistart` | reaches it | reaches it | reaches it | reaches it |
| `ess` | reaches it | reaches it | reaches it | reaches it |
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
`fisher` on `occasion` went on from a raised variance 1 time and stopped short of rtr's optimum (+3.9e-08 nats); `rbfgs` on `occasion` went on from a raised variance 1 time and converged at rtr's optimum (+4.5e-06 nats); `rbfgs` on `group_occasion` went on from a raised variance 1 time and converged at rtr's optimum (+4.6e-08 nats).
<!-- collapse:end -->

## Every fit

<!-- runs:start -->
| structure | optimizer | converged | objective − rtr | largest chart difference | iterations | final gradient norm | wall (s) |
|---|---|---|---:|---:|---:|---:|---:|
| `occasion` | `rtr` | yes | +0.00e+00 | 0.00e+00 | 15 | 2.98e-07 | 0.14 |
| `occasion` | `natural-gradient` | yes | +1.45e-08 | 3.34e-05 | 548 | 9.85e-04 | 3.33 |
| `occasion` | `fisher` | **no** | +3.91e-08 | 5.48e-05 | 600 | 1.62e-03 | 3.61 |
| `occasion` | `euclidean` | **no** | +1.97e-04 | 1.69e-02 | 600 | 1.78e-01 | 6.57 |
| `occasion` | `bfgs` | yes | +1.54e-12 | 3.16e-07 | 30 | 1.04e-04 | 0.17 |
| `occasion` | `lbfgs` | yes | +6.60e-12 | 6.90e-07 | 28 | 5.65e-05 | 0.16 |
| `occasion` | `rbfgs` | yes | +4.55e-06 | 5.91e-04 | 22 | 5.01e-04 | 0.15 |
| `occasion` | `joint-simultaneous` | yes | +1.31e-05 | 3.61e-03 | 16 | 6.21e-05 | 0.04 |
| `occasion` | `gage` | yes | +6.03e-12 | 2.33e-07 | 22 | 2.57e-08 | 0.13 |
| `occasion` | `cma-es` | yes | +2.74e-12 | 4.05e-07 | 17 | 1.90e-06 | 0.10 |
| `occasion` | `multistart` | yes | -7.11e-15 | 2.64e-12 | 15 | 2.98e-07 | 0.41 |
| `occasion` | `ess` | yes | +2.27e-11 | 2.64e-06 | 16 | 5.07e-06 | 0.10 |
| `group` | `rtr` | yes | +0.00e+00 | 0.00e+00 | 9 | 4.14e-06 | 0.07 |
| `group` | `natural-gradient` | **no** | +4.79e-04 | 1.01e-02 | 600 | 1.29e-01 | 4.19 |
| `group` | `fisher` | **no** | +4.72e-04 | 1.00e-02 | 600 | 1.28e-01 | 3.79 |
| `group` | `euclidean` | **no** | +2.97e-04 | 1.45e-02 | 600 | 2.42e-01 | 38.20 |
| `group` | `bfgs` | yes | +1.86e-11 | 1.89e-06 | 34 | 3.96e-04 | 0.29 |
| `group` | `lbfgs` | yes | +5.08e-11 | 1.28e-06 | 32 | 2.56e-04 | 0.38 |
| `group` | `rbfgs` | yes | +1.46e-09 | 1.12e-05 | 18 | 4.54e-04 | 0.26 |
| `group` | `joint-simultaneous` | yes | +3.58e-05 | 2.09e-03 | 11 | 7.70e-04 | 0.06 |
| `group` | `gage` | yes | -7.32e-12 | 2.09e-08 | 10 | 1.00e-07 | 0.14 |
| `group` | `cma-es` | yes | -6.28e-12 | 1.08e-07 | 9 | 8.70e-06 | 0.07 |
| `group` | `multistart` | yes | -6.92e-12 | 2.16e-08 | 9 | 1.97e-08 | 0.44 |
| `group` | `ess` | yes | -7.21e-12 | 2.18e-08 | 9 | 1.79e-09 | 0.13 |
| `group_occasion` | `rtr` | yes | +0.00e+00 | 0.00e+00 | 9 | 3.70e-06 | 0.17 |
| `group_occasion` | `natural-gradient` | **no** | +2.22e-03 | 2.75e-02 | 600 | 1.80e-01 | 8.18 |
| `group_occasion` | `fisher` | **no** | +2.12e-03 | 2.69e-02 | 600 | 1.76e-01 | 6.77 |
| `group_occasion` | `euclidean` | **no** | +2.14e-02 | 1.23e-01 | 600 | 4.71e+00 | 59.89 |
| `group_occasion` | `bfgs` | yes | +1.52e-09 | 2.07e-05 | 41 | 8.51e-04 | 0.46 |
| `group_occasion` | `lbfgs` | yes | +3.07e-09 | 2.64e-05 | 27 | 6.12e-04 | 0.40 |
| `group_occasion` | `rbfgs` | yes | +4.64e-08 | 1.26e-04 | 25 | 5.75e-05 | 0.37 |
| `group_occasion` | `joint-simultaneous` | yes | +9.18e-06 | 3.19e-03 | 12 | 6.82e-04 | 0.05 |
| `group_occasion` | `gage` | yes | +5.68e-13 | 1.45e-07 | 11 | 7.74e-07 | 0.19 |
| `group_occasion` | `cma-es` | yes | -1.63e-12 | 8.20e-08 | 18 | 1.00e-06 | 0.26 |
| `group_occasion` | `multistart` | yes | -5.07e-12 | 7.15e-08 | 10 | 1.35e-06 | 0.52 |
| `group_occasion` | `ess` | yes | -5.04e-12 | 3.04e-07 | 10 | 4.71e-06 | 0.18 |
| `group_chain` | `rtr` | yes | +0.00e+00 | 0.00e+00 | 12 | 1.56e-07 | 0.16 |
| `group_chain` | `natural-gradient` | **no** | +3.88e-01 | 6.18e+01 | 600 | 6.54e-01 | 7.05 |
| `group_chain` | `fisher` | **no** | +1.51e-02 | 7.33e-02 | 600 | 6.39e-01 | 7.01 |
| `group_chain` | `euclidean` | **no** | +8.54e-02 | 4.72e-01 | 600 | 4.08e+00 | 75.03 |
| `group_chain` | `bfgs` | yes | +3.79e-12 | 8.72e-07 | 49 | 2.51e-04 | 0.59 |
| `group_chain` | `lbfgs` | yes | +1.01e-09 | 1.27e-05 | 38 | 6.83e-04 | 0.57 |
| `group_chain` | `rbfgs` | yes | +8.47e-09 | 3.55e-05 | 18 | 5.29e-04 | 0.44 |
| `group_chain` | `joint-simultaneous` | yes | +1.42e-03 | 1.78e-02 | 21 | 6.56e-06 | 0.13 |
| `group_chain` | `gage` | yes | +4.16e-11 | 2.25e-07 | 12 | 6.62e-06 | 0.29 |
| `group_chain` | `cma-es` | yes | +2.29e-12 | 6.11e-08 | 13 | 1.16e-06 | 0.19 |
| `group_chain` | `multistart` | yes | +1.42e-14 | 7.72e-11 | 12 | 1.56e-07 | 1.31 |
| `group_chain` | `ess` | yes | -3.13e-13 | 2.38e-07 | 13 | 3.83e-06 | 0.23 |
<!-- runs:end -->

## Reproduce

```sh
just on-demand structured-optimizers
```
