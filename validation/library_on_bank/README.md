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
Computed at `d17e46635a`, 125 minutes; the teacher route read from `validation/sindy_effect_functions/reports/population.json` (computed at `d3ac51c068`).
<!-- stamp:end -->

<!-- outcome:start -->
Outcome under the frozen protocol: **`research_only`**. Limits not met:

- class support recovered (share), against the teacher route's less the margin
- function error against the truth after the exact refit within the limit (share)
- exact refits of the selection converged (share)
<!-- outcome:end -->

## The limits

Each limit of the protocol, pooled over the replicates of the well-specified cells that have a
recorded teacher route unless its name says otherwise. A replicate whose search or refit failed
counts against the limit. The last column is the recorded teacher route's value of the same
quantity on the same replicates, where it has one; it is not part of any limit but the class
support's.

<!-- gates:start -->
| limit | value | limit's number | outcome | teacher route's value |
|---|---:|---:|---:|---:|
| regenerated populations are the recorded ones (largest null objective difference, nats) | 1.08e-05 | 0.0001 | met |  |
| searches completed (share of planned replicates, every cell) | 0.953 | 0.95 | met |  |
| null cell: nonconstant selections (share) | 0 | 0.1 | met |  |
| class support recovered (share), against the teacher route's less the margin | 0.491 | 0.586 | not met | 0.636 |
| function error against the truth after the exact refit within the limit (share) | 0.336 | 0.8 | not met | 0.364 |
| exact refits of the selection converged (share) | 0.927 | 0.95 | not met | 0.982 |
| held-out score less the teacher route's refit's (median, nats per subject) | 9.89e-08 | 0.02 | met |  |
| held-out score less the true form's (median, nats per subject) | 7.16e-08 | 0.02 | met |  |
| held-out score less the best conventional form's (median, nats per subject) | 0.00153 | 0.02 | met |  |
| selected class support's frequency over resamples (median) | 0.967 | 0.6 | met |  |
| strong saturating cell: searches completed (share) | 1 | 0.9 | met |  |
<!-- gates:end -->

## Reading

- **No gain in recovery.** The bank search recovers the truth's class support less often than the
  teacher route in eight of the ten well-specified cells with a recorded route and more often in
  none, and its refitted function error is the larger in eight. Its `bic` rule recovers the support
  at least as often as `one_se` in nine of those ten cells, at the price of 2 nonconstant selections in
  the 20 null replicates.
- **The error limit is beyond both routes.** The teacher route meets the 0.2 limit on the refitted
  function error about as rarely as the bank search does (the limits table's last column): the
  populations, not the search's objective, bound it.
- **The null control is what the bank buys.** No nonconstant selection in the 20 null replicates,
  against the teacher route's 6 under `teacher_discrepancy` and 20 under its own `one_se`. The
  same caution costs recovery where the signal is weak (`few_subjects`, `high_iiv`: a constant in
  4 and 6 of 10).
- **A misspecified teacher.** In `teacher_misspecified` the teacher route never recovers the
  support and the bank search does in 8 of 10, with a held-out score better by 0.06 nats per
  subject. This is the one cell where having no teacher is an advantage.
- **Held-out scores are the same.** Elsewhere the two refitted selections predict held-out
  subjects alike (medians within 0.015 nats per subject either way).
- **Saturating terms did not need redraws.** `strong_saturating` took no redraw round; redraws
  were common only in `high_residual` (5 of 10 replicates).
- **The refit limit failed on refusals alone.** Every searched replicate's refit converged; the
  eight `sparse_sampling` replicates whose base fit was not qualified have no bank, so no search
  and no refit, and they count against the limit.
- **Many covariates.** On linear truths the search finds fewer true covariates than the draw
  stepwise at the same false positive rate (`rich`), and most of what it selects is an
  exponential term standing in for the linear one.
- **Not a faster alternative.** See "The bank as a stand-in for the teacher route" below.
- **Cost.** Four to nine times the teacher route's wall time per replicate, nearly all of it the
  fold rule's refits of the path.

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
| cell | teacher route | searched | nonconstant, bank | nonconstant, teacher | class support, bank | class support, teacher | error after refit, bank | error after refit, teacher | refits converged | held-out less teacher route's | held-out less true form's | selection frequency |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| base | recorded | 20/20 | 20/20 | 20/20 | 0.70 | 0.75 | 0.32 | 0.277 | 20/20 | +0.0020 | +0.0015 | 1.00 |
| null | recorded | 20/20 | 0/20 | 6/20 | 1.00 | 0.70 | 0 | 0 | 20/20 | +0.0000 |  | 0.07 |
| few_subjects | recorded | 10/10 | 6/10 | 9/10 | 0.30 | 0.40 | 0.808 | 0.629 | 10/10 | -0.0029 | +0.0023 | 0.52 |
| many_subjects | recorded | 10/10 | 10/10 | 10/10 | 0.80 | 1.00 | 0.177 | 0.169 | 10/10 | -0.0000 | -0.0000 | 1.00 |
| sparse_sampling | recorded | 2/10 | 2/10 | 8/10 | 0.50 | 0.62 | 0.351 | 0.269 | 2/10 | +0.0067 | -0.0018 | 0.67 |
| high_iiv | recorded | 10/10 | 4/10 | 8/10 | 0.10 | 0.20 | 1 | 0.604 | 10/10 | +0.0030 | +0.0051 | 0.07 |
| high_residual | recorded | 10/10 | 10/10 | 10/10 | 0.50 | 0.50 | 0.324 | 0.378 | 10/10 | -0.0007 | -0.0015 | 1.00 |
| correlated_inputs | recorded | 10/10 | 10/10 | 10/10 | 0.80 | 0.90 | 0.178 | 0.15 | 10/10 | -0.0011 | -0.0017 | 0.93 |
| narrow_coverage | recorded | 10/10 | 10/10 | 10/10 | 0.20 | 0.20 | 0.355 | 0.347 | 10/10 | +0.0000 | -0.0017 | 1.00 |
| linear_and_exponential | recorded | 10/10 | 10/10 | 10/10 | 0.50 | 0.90 | 0.116 | 0.163 | 10/10 | +0.0072 | +0.0060 | 0.93 |
| teacher_misspecified | recorded | 10/10 | 10/10 | 10/10 | 0.80 | 0.00 | 0.222 | 0.553 | 10/10 | -0.0616 | +0.0033 | 1.00 |
| library_misspecified | recorded | 10/10 | 10/10 | 10/10 |  |  | 0.315 | 0.294 | 10/10 | -0.0000 | +0.0158 | 1.00 |
| confirmation_split | recorded | 10/10 | 10/10 | 10/10 | 0.70 | 0.90 | 0.302 | 0.197 | 10/10 | +0.0133 | +0.0147 | 0.40 |
| realistic | recorded | 10/10 | 10/10 | 10/10 |  |  | 0.214 | 0.227 | 10/10 | -0.0005 | +0.0063 | 1.00 |
| strong_saturating | run here | 10/10 | 10/10 | 10/10 | 0.80 | 0.90 | 0.125 | 0.125 | 10/10 | +0.0001 | +0.0001 | 0.97 |
<!-- population:end -->

## The complexity rule

There is no teacher, so `teacher_discrepancy` has no counterpart. The primary rule is `one_se` on
the recycled objective; `bic` is proposed only.

<!-- rules:start -->
| cell | nonconstant: bank one_se | bank bic | teacher, teacher_discrepancy | teacher, one_se | class support: bank one_se | bank bic |
|---|---:|---:|---:|---:|---:|---:|
| base | 20/20 | 20/20 | 20/20 | 20/20 | 0.70 | 0.75 |
| null | 0/20 | 2/20 | 6/20 | 20/20 | 1.00 | 0.90 |
| few_subjects | 6/10 | 10/10 | 9/10 | 10/10 | 0.30 | 0.40 |
| many_subjects | 10/10 | 10/10 | 10/10 | 10/10 | 0.80 | 0.90 |
| sparse_sampling | 2/10 | 2/10 | 8/10 | 8/10 | 0.50 | 0.50 |
| high_iiv | 4/10 | 9/10 | 8/10 | 10/10 | 0.10 | 0.40 |
| high_residual | 10/10 | 10/10 | 10/10 | 10/10 | 0.50 | 0.50 |
| correlated_inputs | 10/10 | 10/10 | 10/10 | 10/10 | 0.80 | 0.80 |
| narrow_coverage | 10/10 | 10/10 | 10/10 | 10/10 | 0.20 | 0.30 |
| linear_and_exponential | 10/10 | 10/10 | 10/10 | 10/10 | 0.50 | 0.60 |
| teacher_misspecified | 10/10 | 10/10 | 10/10 | 10/10 | 0.80 | 0.90 |
| library_misspecified | 10/10 | 10/10 | 10/10 | 10/10 |  |  |
| confirmation_split | 10/10 | 10/10 | 10/10 | 10/10 | 0.70 | 0.60 |
| realistic | 10/10 | 10/10 | 10/10 | 10/10 |  |  |
| strong_saturating | 10/10 | 10/10 | 10/10 | 10/10 | 0.80 | 1.00 |
<!-- rules:end -->

## Support of the bank

A fit that leaves the draws' coverage, or ends with a subject above the Pareto threshold, names the
subjects for one redraw round, after which the search runs again. A path entry or a resample with
no fit stays in its denominator.

<!-- support:start -->
| cell | searched | path entries with no fit | failed resamples | replicates with a redraw round | subjects redrawn | replicates with tails after the last round |
|---|---:|---:|---:|---:|---:|---:|
| base | 20/20 | 23/620 | 0/600 | 1/20 | 1 | 1/20 |
| null | 20/20 | 74/620 | 0/600 | 0/20 | 0 | 0/20 |
| few_subjects | 10/10 | 27/310 | 0/300 | 1/10 | 1 | 1/10 |
| many_subjects | 10/10 | 18/310 | 0/300 | 0/10 | 0 | 0/10 |
| sparse_sampling | 2/10 | 0/62 | 0/60 | 1/10 | 1 | 1/10 |
| high_iiv | 10/10 | 21/310 | 0/300 | 0/10 | 0 | 0/10 |
| high_residual | 10/10 | 4/310 | 0/300 | 5/10 | 13 | 3/10 |
| correlated_inputs | 10/10 | 9/310 | 0/300 | 1/10 | 1 | 0/10 |
| narrow_coverage | 10/10 | 42/310 | 0/300 | 0/10 | 0 | 0/10 |
| linear_and_exponential | 10/10 | 18/310 | 0/300 | 0/10 | 0 | 0/10 |
| teacher_misspecified | 10/10 | 10/310 | 0/300 | 0/10 | 0 | 0/10 |
| library_misspecified | 10/10 | 8/310 | 0/300 | 0/10 | 0 | 0/10 |
| confirmation_split | 10/10 | 5/310 | 0/300 | 0/10 | 0 | 0/10 |
| realistic | 10/10 | 0/310 | 0/300 | 0/10 | 0 | 0/10 |
| strong_saturating | 10/10 | 9/310 | 0/300 | 0/10 | 0 | 0/10 |
<!-- support:end -->

## Many covariates, linear truths

Clearance's axis of PostRe's many-covariate scenarios, with a library of a linear and two
exponential terms per covariate. The truths are linear, so an exponential term selected alone for a
covariate is a wrong form for a right covariate; the rates count covariates. The draw LASSO, draw
stepwise and exact stepwise rows are the recorded run's selections on clearance. A replicate whose
bank was refused (a base fit that is not qualified) selects nothing.

<!-- many:start -->
| scenario | method | replicates | true positive rate | false positive rate | exact set |
|---|---|---:|---:|---:|---:|
| rich | bank library one se | 10/10 | 0.50 | 0.01 | 0/10 |
| rich | bank library bic | 10/10 | 0.64 | 0.01 | 1/10 |
| rich | draw lasso | 10/10 | 0.86 | 0.26 | 1/10 |
| rich | draw stepwise | 10/10 | 0.68 | 0.01 | 1/10 |
| rich | exact stepwise | 10/10 | 0.68 | 0.01 | 1/10 |
| sparse | bank library one se | 9/10 | 0.67 | 0.11 | 0/10 |
| sparse | bank library bic | 9/10 | 0.71 | 0.06 | 1/10 |
| sparse | draw lasso | 9/10 | 0.93 | 0.29 | 0/10 |
| sparse | draw stepwise | 9/10 | 0.71 | 0.03 | 3/10 |
| sparse | exact stepwise | 9/10 | 0.71 | 0.03 | 3/10 |

`rich`: 16 of the 26 covariates the primary rule selected were selected by an exponential term alone, on a linear truth.
`sparse`: 24 of the 37 covariates the primary rule selected were selected by an exponential term alone, on a linear truth.
<!-- many:end -->

## Cost

Median seconds per replicate on a machine that is not quiet. The bank arm is the null fit, the
bank, both searches and the refits; the teacher route is its teacher fits (one and one per fold),
sampling, proposal and refits.

<!-- cost:start -->
| cell | bank arm, seconds | of which the one_se search | teacher route, seconds |
|---|---:|---:|---:|
| base | 35.0 | 28.9 | 5.3 |
| null | 43.1 | 36.6 | 5.9 |
| few_subjects | 21.8 | 17.9 | 4.7 |
| many_subjects | 84.0 | 70.5 | 10.2 |
| sparse_sampling | 56.7 | 49.4 | 7.9 |
| high_iiv | 37.2 | 30.6 | 5.9 |
| high_residual | 45.8 | 38.8 | 5.8 |
| correlated_inputs | 34.0 | 28.3 | 5.8 |
| narrow_coverage | 24.5 | 19.0 | 5.8 |
| linear_and_exponential | 41.6 | 32.0 | 5.9 |
| teacher_misspecified | 37.3 | 30.2 | 4.1 |
| library_misspecified | 26.0 | 20.3 | 4.9 |
| confirmation_split | 37.0 | 29.6 | 7.0 |
| realistic | 37.2 | 30.9 | 5.9 |
| strong_saturating | 33.8 | 26.0 | 5.6 |

| scenario | bank library search, seconds | draw LASSO (recorded) | draw stepwise (recorded) | exact stepwise (recorded) |
|---|---:|---:|---:|---:|
| rich | 33.7 | 26.4 | 56.9 | 191.8 |
| sparse | 35.9 | 24.7 | 40.7 | 164.5 |
<!-- cost:end -->

## The bank as a stand-in for the teacher route

The owner's question, asked after the run and not a limit of the protocol: can the bank stand in
for the teacher route's steps, finding the form the teacher route finds, or sparing its exact
refits? Over every searched replicate that has a teacher route's selection:

<!-- stand_in:start -->
| quantity | value |
|---|---:|
| `one_se` selects exactly the teacher route's terms | 34/162 |
| `bic` selects exactly the teacher route's terms | 35/162 |
| function error, bank's fit of the selected support less its exact refit's: median | 0.00036 |
| the same, 90th percentile | 0.0016 |
| the same, largest | 0.23 |
| seconds, search under `one_se` (median) | 29.9 |
| seconds, search under `bic` (median) | 4.5 |
| seconds, the exact refits (median) | 1.3 |
<!-- stand_in:end -->

- **The form is not reproduced.** The bank selects the teacher route's exact terms in about one
  replicate in five under either rule (a stricter count than class support).
- **A support's fit is.** Given a support, the bank's fit is close to the exact refit's in all but
  a few replicates, so the recycled objective is a fair stand-in for one refit.
- **No time is saved here.** The exact refits it could spare are the cheapest step on these
  populations, cheaper than either search. A saving would need a model whose single refit is
  slow, which this study does not contain.

## Failures

<!-- failures:start -->
- `sparse_sampling` replicate 0: bank: Error: validation error: a bank needs a qualified base fit (docs/postre.md section 5): its uncertainty report is not qualified
- `sparse_sampling` replicate 1: bank: Error: validation error: a bank needs a qualified base fit (docs/postre.md section 5): it did not converge; 19 subject(s) failed at its estimate; it has no uncertainty report
- `sparse_sampling` replicate 2: bank: Error: validation error: a bank needs a qualified base fit (docs/postre.md section 5): its uncertainty report is not qualified
- `sparse_sampling` replicate 3: bank: Error: validation error: a bank needs a qualified base fit (docs/postre.md section 5): its uncertainty report is not qualified
- `sparse_sampling` replicate 4: bank: Error: validation error: a bank needs a qualified base fit (docs/postre.md section 5): it did not converge; its uncertainty report is not qualified
- `sparse_sampling` replicate 7: bank: Error: validation error: a bank needs a qualified base fit (docs/postre.md section 5): its uncertainty report is not qualified
- `sparse_sampling` replicate 8: bank: Error: validation error: a bank needs a qualified base fit (docs/postre.md section 5): its uncertainty report is not qualified
- `sparse_sampling` replicate 9: bank: Error: validation error: a bank needs a qualified base fit (docs/postre.md section 5): its uncertainty report is not qualified
- many `sparse` replicate 0: bank: Error: validation error: a bank needs a qualified base fit (docs/postre.md section 5): its uncertainty report is not qualified
<!-- failures:end -->

## Figures

<!-- figures:start -->
![selection](assets/selection.png)

![error](assets/error.png)

![held_out](assets/held_out.png)

![cost](assets/cost.png)
<!-- figures:end -->

<!-- evidence-tier: full -->
