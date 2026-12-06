# Sparse-library effect search on the PostRe draw bank (issue #377)

Research. Issue #227's `propose-effect` selects a sparse expression for an empirical effect
function by least squares on samples of a fitted teacher, so its search is judged against an
estimate and only the refit touches a population objective. Issue #318's draw bank reweights each
subject's individual-parameter draws at any locations, Omega and covariate map with no refit.
`mantra postre library` puts the two together: the library, heredity rule, equivalence classes and
lowering of issue #227, with every support scored on the bank's recycled objective
(`ImportanceRecycledMarginalContinuous`) and no teacher. It is never `LaplaceContinuous`; every
selection is refitted exactly (`propose-effect refit`), and no selection carries a chi-square
claim. [`docs/effect-discovery.md`](../../docs/effect-discovery.md) ("Search on a draw bank") is
the decision record; [`protocol.json`](protocol.json) was frozen before this run.

<!-- stamp:start -->
<!-- stamp:end -->

<!-- outcome:start -->
<!-- outcome:end -->

## The limits

Each limit of the protocol, pooled over the replicates of the well-specified cells that have a
recorded teacher route unless its name says otherwise. A replicate whose search or refit failed
counts against the limit.

<!-- gates:start -->
<!-- gates:end -->

## What is compared

- **The bank arm.** Per replicate: the null-slot model's fit, one draw bank, the search under
  `one_se` (the primary rule: the smallest support whose held-out recycled objective over subject
  folds is within one standard error of the path's best) and under `bic`, and the exact refit of
  the primary rule's proposals, the null and issue #227's conventional and true forms, with
  held-out scores over the recorded run's own folds.
- **The teacher route.** Issue #227's LASSO arm under `teacher_discrepancy`, the primary arm of its
  amended protocol, read from
  [`sindy_effect_functions/reports/population.json`](../sindy_effect_functions/reports/population.json)
  and never rerun. Each replicate's population is regenerated from its seed; the null model's
  objective must be the recorded null comparator's (the first limit). The `strong_saturating`
  cell has no recorded run, so its teacher route runs here on the same populations.
- **The truth.** Class support (the equivalence classes of the selected terms against the
  truth's), the relative function error on the log chart, and the true form refitted as a
  comparator.

## Population cells

"nonconstant" counts selections with at least one term. "class support" is the share of searched
replicates whose selection has exactly the truth's classes (a null truth: no term). The errors are
medians of the relative function error against the truth after the exact refit. The held-out
columns are medians of the bank's refitted selection less the named comparator, in nats per
held-out subject (negative: the bank's selection predicts better).

<!-- population:start -->
<!-- population:end -->

## The complexity rule

There is no teacher, so `teacher_discrepancy` has no counterpart. The primary rule is `one_se` on
the recycled objective; `bic` is proposed only.

<!-- rules:start -->
<!-- rules:end -->

## Support of the bank

A fit that leaves the draws' coverage, or ends with a subject above the Pareto threshold, names the
subjects for one redraw round, after which the search runs again. A path entry or a resample with
no fit stays in its denominator.

<!-- support:start -->
<!-- support:end -->

## Many covariates, linear truths

Clearance's axis of PostRe's many-covariate scenarios, with a library of a linear and two
exponential terms per covariate. The truths are linear, so an exponential term selected alone for a
covariate is a wrong form for a right covariate; the rates count covariates. The draw LASSO, draw
stepwise and exact stepwise rows are the recorded run's selections on clearance. A replicate whose
bank was refused (a base fit that is not qualified) selects nothing.

<!-- many:start -->
<!-- many:end -->

## Cost

Median seconds per replicate on a machine that is not quiet. The bank arm is the null fit, the
bank, both searches and the refits; the teacher route is its teacher fits (one and one per fold),
sampling, proposal and refits.

<!-- cost:start -->
<!-- cost:end -->

## Failures

<!-- failures:start -->
<!-- failures:end -->

## Figures

<!-- figures:start -->
<!-- figures:end -->
