# Covariate structure search

`mantra-screening`'s `covariate_search` holds what every covariate structure search shares,
whatever fits the structures (issues #318 and #365):

- the **candidate dictionary** (`dictionary.rs`): covariate–parameter groups in the score screen's
  vocabulary, each with its forms from simplest to richest and its subject design columns;
- the **missing-covariate rule** (`missing.rs`: refuse, impute at a reference, or marginalize);
- the **backend contract** (`fitter.rs`, `StructureFitter`): fit a structure on a named objective,
  and draw samples of the subjects' individual parameters at a fit;
- the **drivers**: stepwise selection and SCM+ (`stepwise.rs`, `scm_plus.rs`), the sample-based
  searches (`search.rs`: COSSAC-like and SAMBA-like on a bank; the conventional COSSAC, SAMBA and
  covSAMBA on exact fits), with their statistics (`statistics.rs`);
- the **exact backends** (issue #365): the locations a plan proves (`axes.rs`), the chains that
  sample the conditional distributions at a fit (`conditional.rs`), `LaplaceContinuous` refits
  (`direct.rs`), SAEM fits scored by importance sampling (`saem_backend.rs`), and the request of
  `mantra search-covariates` (`request.rs`);
- the **reports**: `mantra.postre-stepwise/v1alpha1` for the stepwise searches on a bank, and
  `mantra.covariate-search/v1alpha1` for the sample-based ones.

A driver reads only the contract. A search therefore runs unchanged on either backend, and its
report has one shape.

## Backends

| backend | objective | fits | conditional samples |
|---|---|---|---|
| PostRe marginal bank (`mantra-postre`) | `SurfaceRecycledLaplaceContinuous` | recycled, no model evaluation | none: the bank holds marginal terms |
| PostRe draw bank (`mantra-postre`) | `ImportanceRecycledMarginalContinuous` | recycled, no model evaluation | the banked draws resampled at their weights at the fit |
| exact, `laplace` (`direct.rs`, `DirectFitter`) | `LaplaceContinuous` | a model refit per structure by the default optimizer | Metropolis-Hastings chains at the fit (`conditional.rs`) |
| exact, `saem_importance` (`saem_backend.rs`, `SaemFitter`) | `ImportanceSamplingContinuous`, at a `StochasticApproximationEm` estimate | a SAEM fit per structure, then one importance-sampling evaluation | the same chains at the SAEM estimate |

- The bank backends are reached through `mantra postre stepwise` and `mantra postre search`
  (`docs/postre.md` section 7).
- The exact backends are reached through `mantra search-covariates` (below). The `laplace` one
  is also what a bank's fits are compared with: on the test fixture the same stepwise driver gives
  candidate changes of 2.18 (bank) against 2.30 (exact) and 3.29 against 3.27 on twice the
  objective.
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
- **Stages.** Stage-wise filtering is Svensson and Jonsson's (2022), not a PsN `scmplus` option:
  `stages` lists group ids per stage. A later stage's groups enter the forward search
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

- `replicates` defaults to 10 on a bank. The conventional `cossac` takes the appendix's rule
  (below).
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

## The conventional methods: `mantra search-covariates`

Issue #365. The same two procedures, with the published settings, on exact fits: each structure
the search visits is fitted, every subject's individual parameters are sampled from their
conditional distributions at that fit, and the samples rank or choose the next candidates.

```sh
mantra search-covariates MODEL EVENTS --fit-result FIT --request REQUEST [--threads N] [--output FILE]
```

The base fit is a converged single-level fit. The request is
`mantra.covariate-search-request/v1alpha1`:

- `candidates`: the groups, in the score screen's vocabulary, over every location the fitted plan
  proves (a mu-referenced parameter, or one with no random effect that is `theta` on its chart).
  The `marginalize` missing rule is refused: an exact fit writes each term into the model.
  Under `reference` the dictionary's columns are imputed, but the events are not: a structure whose
  term reads a covariate some subject lacks cannot be fitted (a model cannot yet branch on a missing
  covariate, issue #187), so that fit fails by name and is counted. COSSAC then never accepts such a
  term; SAMBA and covSAMBA, which fit the structure their regression chose, end as failed searches.
- `backend`: the estimator, never defaulted in a report (`objective` names it).
  - `{"estimator": "laplace"}`: a `LaplaceContinuous` refit by the default optimizer under the
    base fit's held parameters.
  - `{"estimator": "saem_importance", "saem": ..., "importance": ...}`: a fit by the SAEM
    reference stage (`docs/saem.md`), scored by the importance-sampling evaluation at its
    estimate. Each objective is then a Monte Carlo estimate. A fit carries its standard error, a
    candidate the standard error of its change (`delta_standard_error`), and the decision reads
    the change alone, as Monolix's does. A SAEM stage that ended its schedule without reaching its
    stationarity test, and an importance estimate its own rule does not qualify, are noted on the
    fit.
  - **Cost.** The SAEM estimator is far the dearer. On a PMX-CovEval phase-1 scenario (83
    subjects, a two-compartment oral model, twelve cores) one SAEM fit at the stage's default
    schedule took 176 s, and COSSAC fitted 19 structures: about an hour, against 41 s under
    `laplace` and 498 s for the direct stepwise search. The recorded studies therefore run the
    `laplace` arms; `saem_importance` is held by tests and by the every-commit smoke runs on a
    short declared schedule (owner's decision, 2026-12-05).
- `sampler`: the chains (`mantra_engine::conditional_sampler`, one per subject, started at the
  fit's conditional mode): `burn_in_sweeps` (50) with the walk scales adapted, then one draw
  every `thinning` sweeps (5). A proposal that fails numerically is counted in the report's
  `samplers`, never a draw; a subject whose chain cannot start fails the samples by name.
- `search`: `{"method": "cossac" | "samba" | "covsamba", "seed": ...}` (the bank's `-like`
  methods also run here).

What each setting is read from. "Paper" is the method's article with its supplement; "Monolix" is
the 2024R1 documentation; "Rsmlx" is the R package's source (`buildmlx`, `covariateSearch`).

### `cossac` (Ayral et al. 2021 and its Appendix S1)

| step | MANTRA | source |
|---|---|---|
| samples | random effects sampled from each conditional distribution and averaged over replicates | paper |
| replicates | `min(10, max(500 / subjects, 5000 / observations))`, rounded up | paper, appendix; the rounding is MANTRA's |
| chain | 50 sweeps, one sample kept in five | paper, appendix (Monolix's convergence interval) |
| forward test | Pearson test of the mean random effect, `N - 2` degrees of freedom; one-way analysis of variance for a categorical covariate | paper |
| backward test | the group's coefficients in the regression of the mean individual parameter on every included covariate of the parameter | paper (a `t` test per coefficient; MANTRA tests a categorical covariate's contrasts jointly) |
| thresholds on the tests | 0.3 forward, 0.01 backward | paper; Monolix 2024R1 documents 0.5 forward, Rsmlx gates at 0.4 |
| acceptance | likelihood-ratio test, 0.05 forward and 0.01 backward | paper; Monolix 2024R1 defaults to BICc with 0.01 forward, Rsmlx to 0.1 and 0.05. BICc is not built |
| candidates per pass | the first 10 by their tests (`candidates_per_pass`) | paper, appendix (fixed in Monolix) |
| starting values | the base fit's, every coefficient at zero (`start: base`) | paper, appendix |
| order | backward first, then the direction the last accepted step did not take | paper |
| a model already run | never fitted again; the search does not return to a model it has left | paper ("already tested") |
| samples per model | one set: a pass that accepts nothing does not redraw | paper (a run samples once) |
| parameters without a random effect | no test exists; their groups are selected stepwise afterwards at the same two thresholds (`without_variability: stepwise`) | paper |
| stop | a forward and a backward pass in a row accept nothing | paper |
| likelihood | the backend's | the paper's default is linearization, with importance sampling as the alternative |

### `samba` (Prague and Lavielle 2022), the covariate step

| step | MANTRA | source |
|---|---|---|
| samples | one realization per subject of the individual parameters (`replicates: 1`); with more, their mean | paper (its Remark) |
| model per parameter | Gaussian linear model of the parameter on its chart | paper, equation 5 |
| criterion | `-2 ln L + pen n_beta`, `pen = ln N` (BIC and BICc) or 2 (AIC) | paper |
| search | every subset below 11 candidate covariates, one at a time added or removed from there on | paper (Rsmlx: `stepAIC`) |
| stop | the selection returns the model it started from, or one already fitted | paper; Monolix |
| selected model | the last one | paper; Rsmlx keeps the best criterion over iterations instead |
| parameters without a random effect | nothing is chosen for them | their samples carry no variability |

Not read from the paper because it is not there: Rsmlx stacks the replicates of every iteration,
pre-screens candidates at `p.max` (0.1) and, by default, adds and removes covariates afterwards by
tests at `p.min`. Those are Rsmlx's and are not built. The paper's correlation and error model
steps are not searched: this is a covariate model search.

### `covsamba`

"covSAMBA" has no published description. The COSSAC paper names "covSAMBA-COSSAC" as a Monolix
method and cites Monolix's documentation; the PMX-CovEval paper, its supplements, its repository
and its withdrawn `benchmark.csv` only name it. Monolix's documentation (2024R1) describes "SAMBA
applied only to the covariate effects": at each iteration the model is run and the proposal is
applied "taking into account only the covariates and not the error model or correlations".

MANTRA therefore reads covSAMBA as SAMBA's covariate step alone, which is what `samba` already
is, with Monolix's replicate rule (the one COSSAC's appendix gives for its conditional
distribution task) in place of the paper's single realization. That reading is an inference, said
in every `covsamba` report. Whether upstream's covSAMBA results came from this procedure, or from
a covSAMBA start followed by COSSAC, is not known.

## What the names mean

"COSSAC-like" and "SAMBA-like" are the procedures on a draw bank, where the estimator is the
bank's importance estimate of the exact marginal likelihood. `cossac`, `samba` and `covsamba` are
the same procedures with the published settings on exact fits. All are MANTRA's readings of the
published algorithms: none is Monolix's implementation, and no compatibility with it is claimed.

Both read each group at its simplest form. No selected structure carries a post-selection
p-value.

## Dictionary rules worth knowing

- A group whose covariate lies outside a form's domain for some subject is refused, with the
  number of such subjects (each counted once, whatever the number of forms).
- Under the `marginalize` rule, two continuous covariates that are collinear on every subject
  having both are refused by name before the covariate model is fitted
  (`covariates_collinear`). EM approaches that singular estimate geometrically, so stopped at a
  working tolerance it would otherwise hand a subject lacking both a quadrature rule over a
  covariance that is singular but for the iterations not run.
- A coefficient's id carries the position of its form among every declared form, refused and
  duplicate ones included (`SCR<index>_<k>`). An accepted coefficient's id therefore depends on
  the refused groups declared before it. This is left as it is: the ids are in every recorded
  report, and they are labels, never read as positions.

## Reports as project runs, and their figures

`mantra search-covariates --bundle DIR`, `mantra screen-covariates --bundle DIR` and every PostRe
report leaf (`postre stepwise|search|lasso|projpred|select|full-model|frem --bundle DIR`) write the
report as a run bundle beside its request and the base fit (issue #380), so a project can record it
(`mantra project record-attempt --bundle DIR`) and a plotset can read it.
`mantra plot covariate-search` draws a search's path and candidates, and
`mantra project starter-plotset --kind covariate-search` writes a plotset of the search, the selected
model's effects, the base and refitted models' estimates and their matched, stratified VPC
(`docs/plotting.md`, "Covariate analyses" and section 6; `validation/covariate_plotset/README.md`).
A search reports the selected structure, not a package: the selected terms are written into the base
model with `mantra model add-covariate-term` and fitted, as that page's script does.

## Reproducibility

- Every conditional sample is on a stream keyed by the request's seed, the search's iteration and
  the subject. A draw bank resamples each subject's banked draws by systematic resampling; an
  exact backend's chains add the sweep and the kernel to the key.
- Structures are fitted through `mantra_exec::map_outer` and read in canonical structure order.
  Tests and queues are built serially in group order, ties by group.
- Reports are byte-identical at one and eight threads (`crates/mantra-postre/tests/search.rs`,
  `tests/methods.rs`), and the conventional methods' at one, two and eight on both exact backends
  (`tests/conventional_search.rs`, `crates/mantra-cli/tests/covariate_search_cli.rs`).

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
