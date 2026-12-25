# Model-integrated-evidence bioequivalence

Issue #237 adds two related pieces:

- **`mantra mie-be`** analyses one observed two-treatment, two-period, two-sequence (2x2)
  crossover from its prespecified fit and a qualified parameter-uncertainty ensemble. It ends in an
  all-metrics bioequivalence (BE) decision.
- **`mantra design-mie-be`** evaluates candidate designs for that procedure. It simulates complete
  studies, fits each one, and runs the same analysis on each. From those runs it reports type-I
  error, power and failure rates for each candidate.

The two are one procedure in two modes. The design evaluator freezes the analysis (model, fit
settings, uncertainty provider, estimand, metrics, limits, rule) and calls exactly the kernel that
`mie-be` runs on observed data. It never uses an information proxy or a power formula in its place.

The initial scientific target is the single-model workflow of Chen et al. (2024, CPT:PSP 13:1734).
Its four steps are:

1. fit an NLME model with treatment, period and sequence effects on the absorption parameters;
2. draw from a qualified uncertainty of the population parameters;
3. simulate paired residual-free test and reference trajectories under each draw;
4. require the 90% empirical interval of each metric's geometric mean ratio (GMR) to lie within
   0.80-1.25.

The fit uses MANTRA's `LaplaceContinuous` objective. No NONMEM/FOCEI or PsN compatibility is
claimed.

## The estimand and the order of operations

For metric `m`, parameter draw `r` and virtual subject `j`, `M^T_mrj` and `M^R_mrj` are the
residual-free model metrics under the test and reference counterfactuals. Each draw's GMR is

```text
G_mr = exp( (1/N) sum_j [ ln M^T_mrj - ln M^R_mrj ] )
```

and the interval is the empirical `[Q_alpha, Q_{1-alpha}]` of `G_mr` across the draws that have
one, by the request's Hyndman-Fan `quantile_type`. The order is part of the estimand, so a draw
never reduces in any other way:

1. Each virtual subject's test and reference metric is computed under the same between-subject
   effects.
2. The log ratios are averaged within the draw.
3. Only then is the distribution taken across draws.

These are excluded: a metric of the mean curve, a ratio of means, a pool of subjects across draws,
and a GMR built from a one-sided pair.

- **`typical` target:** one virtual subject, every random effect at zero. It gives the
  typical-subject ratio (the paper's experiment) and is never called a population GMR.
- **`population` target:** `virtual_subjects` virtual subjects per draw. Their effects are drawn
  from that draw's own covariance tiers.
- **`iov_pairing`:** says how occasion-level (and period-level) effects enter the two
  counterfactuals. It is required for a population target on an occasion plan and has no default.
  - `zero`: none.
  - `shared`: one draw per virtual subject and occasion group, used under both formulations.
  - `independent`: separate draws under test and reference.

  The paper's main text does not state its population convention, so no policy is named after
  it.

## The design roles

`mantra.mie-bioequivalence-request/v1alpha1` binds every role explicitly and infers nothing from a
name:

| role | how it is declared |
|---|---|
| formulation | a numeric event series, with its test and reference levels |
| period | a numeric event series, with its two levels in time order and the counterfactuals' reference level |
| sequence | a time-invariant numeric covariate, with each level's order of formulations and a reference level |
| effects | the treatment, period and sequence effect parameters |
| absorption parameters | the individual parameters the effects may reach |

### Static validation

Each of these is refused by name when it fails:

- **The data form a 2x2 crossover.** Every subject is in one declared sequence and has two doses,
  in the period levels' order, with its sequence's formulations. Parallel, replicate,
  incomplete-washout, steady-state and scaled designs are refused, never coerced.
- **The model reads the roles.** The formulation and period covariates are series-backed covariates
  of the plan.
- **The effects reach only absorption.** Every effect parameter and role covariate reaches, in the
  model, only declared absorption parameters. An absorption parameter is read only by a dose's
  bioavailability, lag, rate or duration, or by an absorption rate.

### Effects on F

A per-period effect on the relative bioavailability reads the period's formulation through the
dose's `bioavailability` source. The dose scheduler evaluates it with the series values in force at
the dose's time (issue #237's Stage 0a, `docs/model-ir.md`).

### Independent between-subject effects

An occasion-level plan takes one dense subject block, so independent between-subject effects are a
held-parameter request on the covariances (issues #209, #325). They are never a model structure.

## Counterfactuals

One template event document gives both scenarios. In it:

- every record of the formulation series is set to the test or the reference level;
- the period and sequence records are set to their reference levels;
- nothing else changes.

The period and sequence effects are therefore neutral in the estimand, while their fitted
uncertainty stays in each draw. Metrics are of the latent trajectory: observation records are
dropped and no residual error is drawn.

## Metrics

Each metric is a complete derived-metric definition (`docs/derived-metrics.md`) of the continuous
residual-free trajectory. A sampled or observed schedule is refused: it is an observed-sample
estimand.

| metric kind | what it is |
|---|---|
| `maximum` | the model Cmax over its window |
| `integral` | the AUC over its window |
| `integral_to_infinity` | the window's AUC plus a certified tail |

The certified tail is `c' (-A)^-1 x(T)` from the kernel's own linear generator. It is defined for
linear kernels only and is never a terminal-slope extrapolation or a finite horizon. A tail that
cannot be certified is a typed `tail_not_certified` status.

A metric that is not positive and finite is a typed failure. A pair with a failure on either side
fails, and so does every draw with a failed pair. Each failure stays in its denominator and is
never replaced.

## Uncertainty: a provider-neutral ensemble

`mantra_fit::UncertaintyEnsemble` reads an uncertainty report of any supported provider and latent
structure. It gives one complete executable plan per draw: the draw's fixed effects, every
covariance tier and the residual parameters, applied to the fit's own plan with its held parameters
re-applied.

- **Providers:**
  - the fit's recorded geometric report, or one written by `mantra uncertainty`;
  - a `mantra sir` report. SIR now also runs on occasion-level fits, on held parameters, which it
    samples over the estimated ones, and (issue #353) on values the coordinates determine: a `same`
    replica, a relation's dependent, a held correlation. Those are completed from each candidate's
    coordinates, so NONMEM's form of inter-occasion variability (one eta per period, the variances
    tied by `SAME`, `iov_lumped` with `same` here) has SIR too.
- **Weights:** draws are uniform. Neither provider's draws are posterior samples.
- **Qualification:** an unqualified report is refused unless the request opts in
  (`allow_unqualified_uncertainty`), and the report records the opt-in.
- **Provider metadata:** the provider's own records (dOFV, ESS, candidate counts, metric) are
  carried verbatim and never read by the decision.

## The decision

For each metric:

- **The interval:** `[Q_alpha, Q_{1-alpha}]` across draws.
- **Its Monte Carlo uncertainty:** each endpoint has a distribution-free order-statistic interval
  (binomial ranks, `monte_carlo.level`).
- **The verdict:**
  - pass when both endpoints lie within the limits under the declared boundary rule (`exclusive`:
    `L < lower` and `upper < U`);
  - fail otherwise;
  - indeterminate when more draws failed than `max_failed_draw_fraction`;
  - indeterminate under `monte_carlo.resolution: required` when an endpoint's Monte Carlo interval
    leaves its side of the limit undecided.

The overall decision (`all_primary`):

- fail when any primary metric fails;
- otherwise indeterminate when any primary metric is indeterminate;
- otherwise pass.

A fit gate that is not met (no convergence, a boundary diagnostic, a nearly singular Laplace block)
makes the decision indeterminate by name. The report states the log-scale hypotheses and the
containment rule. It forms no p-value.

## The report

`mantra.mie-bioequivalence-report/v1alpha1` carries:

- every input hash and the role validation (each effect's reach);
- the fit gate and the random-effect disposition;
- the ensemble's provenance;
- the estimand;
- every draw, with its pair counts, failures and GMRs. Per-subject pairs are included on request
  (`report_subject_metrics`) and otherwise reproducible from the stream keys;
- each metric's interval, Monte Carlo intervals and verdict;
- the overall decision;
- denominators at the draw, pair and metric levels;
- the stream keys;
- the fixed non-claim.

Every draw names its model (one prespecified model, weight one). That is the boundary a future
model-averaged analysis (issue #322) extends. Model averaging is not in this release.

## The design evaluator

`mantra.mie-bioequivalence-design-request/v1alpha1` declares the following.

### The frozen analysis template

- the analysis package's hash (checked);
- the held request;
- the optimizer and its iteration budget;
- the MIE request;
- the counterfactual template.

### The rest of the request

- **Provider arms:** each run over the whole surface separately. Arms are never pooled and never
  chosen after the fact.
- **Truths:** each a package beside the request, with its role (`null_lower`, `null_upper`,
  `alternative`) and declared true GMR.
- **Design template and candidates:**
  - the design template holds one subject per sequence;
  - each candidate has its subjects per sequence and a sampling schedule after each dose.
- **Run settings:** studies per cell, the seed, an optional pre-fit identifiability screen, the
  gates and the selection rule.

### Each study

1. Materialize the candidate.
2. Simulate the study under the truth.
3. Fit the analysis model.
4. Under each arm, compute its uncertainty and run `mie_be::analyse`.

A failed simulation, fit, uncertainty or analysis is an outcome in its place. Every study stays in
its cell's unconditional denominator.

### Common random numbers, and each study's own analysis streams

Subjects are named `seq<k>/<index>`. The same subject draws the same random effects in every
candidate, under every truth and for every arm. A smaller candidate's subjects are the first of a
larger one's. The report records this coupling.

Every random number a study's analysis draws is the study's own. The seed each provider declares
(the geometric draws', SIR's) and the MIE request's seed are replaced, per replicate, by one derived
from the design seed, the replicate and the declared seed (`mie_be::replicate_seed`). Like the data,
these streams omit the candidate, the truth and the arm.

Before this, every study reused the declared seeds, so every study drew the same uncertainty
normals. The Monte Carlo error of one set of draws was then the same in every study and did not
average out over the replicates. Under SIR, whose final resample rests on few effective candidates
(about 50-150 of 2000 per iteration here), it moved every study's interval up by about half a
standard error: type-I error near 0.14 at GMR 0.80 and near zero at 1.25, with the profile
likelihood and the geometric arm symmetric on the same studies.

### Unqualified uncertainty

A study whose provider's draws are not qualified, under a request that does not accept that, is
`uncertainty_unqualified`, and its outcome carries the provider's qualification record verbatim:
which rule failed (the draws' failure fraction, the dOFV test, the fit's checks). For SIR the record
also holds SIR's stopping record (`sir_stopping`), since SIR's qualification adds one condition the
resample's record does not hold: the final proposal was not under-dispersed.

By default the study counts as not bioequivalent and stays in the denominator. The design request
may declare `gates.unqualified_studies: excluded` instead. The studies whose uncertainty was
unqualified then leave each rate's denominator, and the binomial region of the type-I gate is taken
at that smaller denominator. Each characteristic records how many it left out
(`excluded_from_rate`), and the uncertainty-failure gate still reads them. The rate is then
conditional on qualification, and it is never the unconditional one.

SIR's own rule on failed candidate evaluations is part of the SIR request:
`maximum_failure_fraction` (default 1%) of all candidates, or `failed_evaluations: excluded`. Under
`excluded` the failures are reported but not tested. Either way a failed candidate has no weight
and stays in SIR's candidate counts. The calibration's SIR arm declares the strictest rule, 0 with
the failures tested.

The SIR request also declares where the conditional-mode searches start: `mode_search_start`,
`cold` by default, or `fitted_modes`, which takes fewer search steps from each study's own fitted
modes (`validation/sir/README.md`, "Where the mode searches start").

### The pre-fit screen

The screen classifies each candidate at each truth by a named `mantra-identifiability` operator:

- `latent_zero_expected_fim` for an occasion-level plan (the fixed effects' information at zero
  latent effects);
- `laplace_expected_score_information` for a single-level plan.

A resolved null direction can prune the candidate.

### Operating characteristics

For each arm, candidate and truth:

- the BE rate with its Clopper-Pearson interval: unconditional by default, or with the
  unqualified studies left out where the request declares it;
- the status counts;
- the conditional rate among analysed studies, as a diagnostic only;
- each metric's coverage of the true GMR, mean log width and mean log bias;
- the mean fitted effects.

### Gates

| gate | met when |
|---|---|
| type-I error | the rate at each null truth is not above the binomial prediction region of the nominal rate (Chen et al.'s 3.2%-7.0% for 500 studies). Calibration within the region is reported. |
| power | the Clopper-Pearson interval's lower bound is at least the target. An interval that contains the target is indeterminate (more studies required). |
| failures | fit and uncertainty failure rates are within their maxima. |

The selection is made only among adequate candidates. Every rejected and indeterminate candidate is
kept, and power falling with more subjects on one schedule is flagged.

### Checkpoint and resume

`--checkpoint` appends each study's outcome as NDJSON. A run given an existing checkpoint reads its
outcomes back and reports exactly what a fresh run would.

### The simulated studies

`--studies DIR` writes each study the run simulates as an event document,
`<candidate>.<truth>.<replicate>.events.json`. These are the very datasets the evaluator fitted and
analysed, so an external comparator can analyse the same data. A study read back from a checkpoint
is not simulated again and is not written.

## Parallel invariance

Every stream is keyed by `(seed, run, index, subject, purpose)`:

- `mie-be-v1` with the draw position, a virtual subject and `mie_be/iiv`, `mie_be/iov...`;
- `mie-be-design-v1` with the replicate and the study subject;
- `mie-be-design-v1` with the replicate, `__analysis__` and the provider's purpose for each study's
  analysis seeds (above).

No key names a thread, lane or chunk.

- **Fan-out:** draws and studies run through `mantra_exec::map_outer` and subjects through
  `map_indexed`. Each draw's log ratios are summed by `reduce::Accumulator` in subject order.
- **Equality:** reports are bitwise equal on 1, 2, 4 and 8 threads, apart from the recorded thread
  count (`crates/mantra-evidence/tests/mie_be.rs`, `crates/mantra-design/tests/mie_be_design.rs`,
  `validation/mie_bioequivalence`).

## Not supported, and not claimed

- **Refused by name:**
  - any design other than the 2x2 crossover;
  - a group-level fit;
  - a sampled or observed-schedule metric;
  - a nonlinear kernel's AUC to infinity;
  - a weighted uncertainty ensemble.
- **Not part of this release:** model averaging and bootstrap model selection (issue #322).
- **Not claimed:**
  - The MIE metrics are model-derived from the residual-free trajectory. They are not NCA or
    observed-sample estimates, and MIE and NCA are not required to agree.
  - The interval is an empirical percentile interval across frequentist parameter draws. It is not
    an exact confidence region and not a posterior credible interval.
  - Prespecification is caller-declared provenance and is not verified.
  - A design report is model-based study-design evidence. It is not evidence that a product is
    bioequivalent, and nothing here is an automatic regulatory determination.

## Evidence

`validation/mie_bioequivalence/`:

- **Every commit:** the smoke tier, with
  - the kernel against a NumPy closed form for every draw;
  - the adversarial table;
  - the design evaluator's invariance and resume.
- **On demand:**
  - the repeated-study calibration of each arm;
  - the same simulated studies by observed-sample NCA (PKNCA) with average bioequivalence (nlme),
    beside MIE's decision on each (`just mie-be-nca`). The comparator checks the pipeline and
    characterizes the two procedures; it does not redefine MIE as NCA.
