# Covariate structure search

`mantra-screening`'s `covariate_search` holds what every covariate structure search shares,
whatever fits the structures (issues #318 and #365):

- the **candidate dictionary** (`dictionary.rs`): covariate–parameter groups in the score screen's
  vocabulary, each with its forms from simplest to richest and its subject design columns;
- the **missing-covariate rule** (`missing.rs`: refuse, impute at a reference, or marginalize);
- the **backend contract** (`fitter.rs`, `StructureFitter`): fit a structure on a named objective,
  and draw samples of the subjects' individual parameters at a fit;
- the **drivers**: stepwise selection and SCM+ (`stepwise.rs`, `scm_plus.rs`), COSSAC-like and
  SAMBA-like selection (`search.rs`), with their statistics (`statistics.rs`);
- the **reports**: `mantra.postre-stepwise/v1alpha1` for the stepwise searches on a bank, and
  `mantra.covariate-search/v1alpha1` for the sample-based ones.

A driver reads only the contract. A search therefore runs unchanged on either backend, and its
report has one shape.

## Backends

| backend | objective | fits | conditional samples |
|---|---|---|---|
| PostRe marginal bank (`mantra-postre`) | `SurfaceRecycledLaplaceContinuous` | recycled, no model evaluation | none: the bank holds marginal terms |
| PostRe draw bank (`mantra-postre`) | `ImportanceRecycledMarginalContinuous` | recycled, no model evaluation | the banked draws resampled at their weights at the fit |
| exact (`direct.rs`, `DirectFitter`) | `LaplaceContinuous` | a model refit per structure | not wired yet (issue #365: `mantra_engine::conditional_sampler`) |

- The bank backends are reached through `mantra postre stepwise` and `mantra postre search`
  (`docs/postre.md` section 7).
- The exact backend is a library type. It is what a bank's fits are compared with: on the test
  fixture the same stepwise driver gives candidate changes of 2.18 (bank) against 2.30 (exact) and
  3.29 against 3.27 on twice the objective. A command for it comes with issue #365.
- A sample-based search on a backend with no conditional samples is refused by name.

## Stepwise selection (SCM)

Forward addition, then backward elimination, by the change in twice the backend's objective.

- A group is added where the decrease is above the chi-square quantile at `1 - forward_alpha`
  (default 0.05) on the degrees of freedom it adds. The largest such decrease is taken.
- A group is removed where the increase is below the quantile at `1 - backward_alpha` (default
  0.01). The smallest such increase is taken.
- A structure whose fit fails is a named failure and is never chosen. A structure is fitted once.

## SCM+

Stepwise selection with PsN `scmplus`'s search changes (Svensson and Jonsson 2022; PsN's
`scmplus` user guide). It is a method of its own, requested as `stepwise.scm_plus`.

- **Adaptive scope reduction.** After each forward step named by `reduce_after` (`first` by
  default, as PsN's `scope_reduction_steps=1`; `all`; or `{"steps": [...]}`), a group none of whose
  forms reached `p_cutoff` at that step is stashed. Later forward steps do not test it.
  - `p_cutoff` defaults to the forward `alpha`.
  - A group with a failed fit is kept, as PsN's `keep_local_min` keeps a local minimum.
- **Retest.** When the reduced forward search ends, the stashed groups are tested again (`retest`,
  set by default). The forward search then continues over the whole scope with no more reduction.
  Those steps are reported with phase `forward_retest`.
- **Stages.** `stages` lists group ids per stage. A later stage's groups enter the forward search
  only when no group of the earlier stages is added any more. A group in no stage belongs to a
  last one.
- The backward phase is the stepwise search's.
- PsN's other changes concern NONMEM's estimation (its termination criterion and evaluation cap,
  the dropped covariance and table steps) and have no counterpart here.

## COSSAC-like selection

After Ayral, Si Abdallah, Magnard and Chauvin (CPT Pharmacometrics Syst Pharmacol
2021;10:318–329). At the current model's fit, `replicates` samples of each subject's individual
parameters are drawn and averaged.

- **Forward.** Each group not in the model is tested by the regression of its parameter's mean
  random effect on the group's columns.
  - For one continuous column this is the Pearson correlation test on `N - 2` degrees of freedom.
  - For a categorical covariate's contrasts it is the one-way analysis of variance.
  - Groups with `p < forward_p` (0.3) are fitted in order of increasing `p`. The first whose
    decrease in twice the objective is above the quantile at `1 - forward_alpha` (0.05) is added.
- **Backward.** Each group in the model is tested by its columns' partial test in the regression of
  the mean individual parameter on every included group of that parameter.
  - Groups with `p > backward_p` (0.01) are removed in order of decreasing `p`. The first whose
    increase is below the quantile at `1 - backward_alpha` (0.01) stays out.
- **Order and stop.** The first iteration starts backward. Each later one starts with the other
  direction. The search stops when a forward and a backward pass in a row accept nothing.
- A structure fitted once is never fitted again.
- **No return.** The search never moves to a model it has already stood at. A group added at the
  forward threshold (3.84) and removed at the stricter backward one (6.63) would otherwise be added
  again without end; the refused move is recorded as not tested.

What is MANTRA's reading, where the paper's main text leaves a choice:

- `replicates` defaults to 10. The number is in the paper's appendix, which was not read.
- The backward regression is on the individual parameter (location plus effect), since the effect
  alone no longer carries an included covariate.
- A group rejected under one model is tested again under another, unless the move would return to
  a model the search has left.
- The paper runs a stepwise search afterwards on parameters with no random effect. A draw bank
  has none.

## SAMBA-like selection

After Prague and Lavielle (CPT Pharmacometrics Syst Pharmacol 2022;11:161–172), its covariate
component.

- At the current model's fit, samples of each subject's individual parameters are drawn
  (`replicates`, one in the paper's base case) and averaged.
- For each parameter, the groups of the Gaussian linear model of its mean individual parameter are
  chosen to minimize `N ln(RSS / N) + pen k`, with `k` the coefficients.
  - `pen` is `ln N` (`criterion: bic`, the default) or `2` (`aic`).
  - Every subset is scored for a parameter with fewer than `exhaustive_below` candidate groups
    (11, as the paper's R implementation). From there on one group at a time is added or removed,
    the best change first, starting from the current model's groups.
- The parameters' choices make the next model, which is fitted on the backend.
- The iteration stops when the selection returns the model it started from or an earlier one, or
  after `max_models` models (reported as not settled).
- The paper's correlation-model and error-model components are not searched.

## What the names mean

"COSSAC-like" and "SAMBA-like" are MANTRA's readings of the published algorithms. Neither is
Monolix's implementation, no compatibility with it is claimed, and covSAMBA is not built (its
description is issue #365's to establish). On a draw bank the estimator is the bank's importance
estimate of the exact marginal likelihood, not SAEM.

Both read each group at its simplest form. No selected structure carries a post-selection
p-value.

## Reproducibility

- Every conditional sample is on a stream keyed by the request's seed, the search's iteration and
  the subject. A draw bank resamples each subject's banked draws by systematic resampling.
- Structures are fitted through `mantra_exec::map_outer` and read in canonical structure order.
  Tests and queues are built serially in group order, ties by group.
- Reports are byte-identical at one and eight threads (`crates/mantra-postre/tests/search.rs`,
  `tests/methods.rs`).

## Tests

- The F test reproduces scipy's Pearson test and one-way analysis of variance, and a coefficient's
  partial test.
- One stepwise driver gives agreeing candidate changes on the draw bank and on exact refits.
- SCM+ stashes the groups with no promise, retests them before the backward phase, fits fewer
  structures without the retest, and searches stages in order.
- COSSAC-like tests equal Pearson's test recomputed from the samples, its queue starts at the
  smallest p-value, and its accepted change is the stepwise one, from fewer fits.
- SAMBA-like choices equal the criterion's minimum recomputed over every subset.
- A draw bank's conditional samples repeat on one key, differ on another, and average to the
  importance-weighted posterior mean.
