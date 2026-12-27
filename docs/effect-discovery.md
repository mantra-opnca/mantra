# Sparse-library proposals for empirical effect functions

Issue #227 (`gen:G3`, research). This page is the decision record: it fixes the artifacts, the
adapters, the library contract, the solvers, the resampling unit, the complexity rule, the
post-selection semantics and the exclusions before any of them is tuned. The thresholds are
preregistered in `validation/sindy_effect_functions/protocol.json`.

**Maturity: research.** Nothing here is promoted. The study's outcome, a go or a no-go for a
separate capability issue, is recorded in `validation/sindy_effect_functions/README.md`; a negative
result is a valid one.

**What it is called.** SINDy identifies a dynamical right-hand side by sparse regression of state
derivatives on a library of candidate functions. A covariate map `log CL_typ = f(z)` has no time
derivative, and neither has an event-scoped map `logit F_d = g(C_pre,d)`. What is reused is the
library and the sparsity, so the method is **SINDy-style sparse symbolic regression** in every
report and never SINDy. A state-derived input makes the sampling context part of the contract; it
does not make the target a dynamical right-hand side. Discovery of unknown ODE dynamics is not in
scope (section 12).

## Commands

```sh
mantra fit teacher.model.json events.json --output teacher-fit.json
# A cross-fitted teacher: the same model fitted on each fold's training events.
mantra propose-effect folds events.json --folds 5 --seed 1 --output-dir folds --output folds.json
mantra fit teacher.model.json folds/fold_0.train.events.json --output folds/fit_0.json   # and 1..4
mantra propose-effect sample teacher.model.json events.json sample.request.json \
    --fit teacher-fit.json [--fold-fit 0=folds/fit_0.json ...] --output samples.json
mantra propose-effect propose samples.json proposal.request.json --output proposal.json
mantra propose-effect lower teacher.model.json proposal.json --proposal 0 --shape held \
    --fit teacher-fit.json --output proposed.model.json \
    [--operations ops.json] [--held-request held.json]
mantra propose-effect refit teacher.model.json events.json proposal.json refit.request.json \
    --fit teacher-fit.json [--fold-fit ...] --output refits.json [--models DIR]
```

`sample` is the only step that knows what the target is. `propose` reads typed samples and a
request and nothing else: no model, no events, no fit. `lower` and `refit` return to the model
through the authoring operations. The requests are `mantra.effect-sample-request/v1alpha1`,
`mantra.effect-proposal-request/v1alpha1` and `mantra.effect-refit-request/v1alpha1`.

## 1. The question

Given a flexible estimate of a typed effect function, can a sparse search over a declared library
propose a compact expression that MANTRA compiles, refits under `LaplaceContinuous` and validates,
without enumerating every candidate model, and does what it gains survive the refit?

## 2. Names

| Name | What it is |
|:---|:---|
| teacher | The flexible fitted function that is sampled: a declared network (#56), a spline term, or a hand-written expansion in ordinary expressions. It is an estimate, and its samples carry its standard error where one was computed. |
| typed samples | Rows pairing declared inputs with the teacher's output on a declared chart at declared evaluation contexts (`mantra.effect-samples/v1alpha1`). |
| library | The request's list of candidate terms, each a function of the inputs with a reference, a domain and a scale. |
| `SparseLibraryLeastSquares` | The surrogate the proposal step minimizes: weighted squared error of `Theta(z) xi` against the teacher's output on the target chart. It is a distillation loss, never a population objective, and no likelihood claim is made from it. |
| proposal | One support with its coefficients, expression and diagnostics (`mantra.effect-proposal/v1alpha1`). Not a model. |
| refit | A lowered proposal estimated under `LaplaceContinuous`; the only place a population claim is made. |

## 3. Typed samples

A samples document declares:

- **Inputs**, each with its provenance: `baseline_covariate`; `series_covariate` (read at a
  declared event context under the model's own imputation rule, through a named individual
  parameter of the teacher model whose expression is exactly that covariate, so the engine and no
  second interpolator reads it); `pre_event_state` (a named event-scoped individual parameter of
  the teacher model, evaluated from the state before the event it belongs to); or `prediction`,
  which samples may carry and which no adapter produces and no slot expression can read, so a
  proposal over it is refused at lowering. Each carries its unit and its declared domain.
- **The target**: the slot the function fills (an individual parameter, by id), its chart
  (`identity`, `log`, `logit {lower, upper}`) and its unit. The output is stored on the chart.
- **The evaluation contexts**: `subject_baseline` (one row per subject), `design_point` (a declared
  grid, marked as not observed), or `event` (one row per record of the named classes of a subject,
  with its time, its record and the side of the record it was evaluated on).
- **The resampling unit** of every row (the subject, or a declared group).
- **The teacher**: its kind, the model and fit digests, the events digest, whether each row's
  output was cross-fitted and from which fold, and the teacher's uncertainty at the row where one
  was computed (the spread across cross-fitting folds or subject-bootstrap teacher fits).

A row is a value or a named state: `missing_input`, `unavailable_context` (for example the first
dose, which has no pre-dose concentration history under the declared driver) or `out_of_bounds`.
A state is never a number. Rows in a state are counted by reason and take no part in a regression.

**Cross-fitting.** A request for a cross-fitted teacher declares the folds and the seed; the
subjects are dealt by `mantra_engine::rng::leave_subjects_out_folds` on a stream keyed by the
seed and the events' fingerprint. The fold fits are ordinary fits of the same model on each
fold's training events (`propose-effect folds` writes them), made with whatever optimizer, prior
and flags the teacher needs, and supplied beside the request: no fit setting hides in it. Each
subject's rows take the output of the teacher fitted without that subject's fold, and the spread
of the fold teachers at a row gives its `teacher_sd`, their delete-a-fold jackknife standard
error. A fold fit that was made on other subjects is refused. One that is missing is recorded, and its fold's rows are `unavailable_context` with the
reason; they stay in the denominators. What becomes of a fold fit that did not meet its
convergence test is declared (`unconverged: refuse | accept`): refused, its rows are
`unavailable_context`; accepted, its function is read as it stopped and the samples record that it
did not converge. A flexible teacher often stops short of its optimizer's test (a network's fits
do, #103), and its function is still an estimate. A cross-fitted teacher is
evaluated with every random effect at zero, since its fit has no conditional mode for a subject it
never saw.

**Not accepted as samples.** Empirical Bayes estimates and per-subject parameter estimates are not
a teacher: they are shrunken toward the population value, correlated with the observation design
and uncertain. The study runs regression on them only as the named control
`ebe_regression_control`.

## 4. Adapters

An adapter obtains typed samples from artifacts and lowers a proposal into a slot. Everything else
is shared.

**Covariate effect.** The teacher model exposes the effect as its own individual parameter (for
example `EFF_i = network(EFF, [covariate(WT), covariate(CRCL)], EFFECT)`, read by `CL_i`). The
adapter evaluates it at each subject's covariates with every random effect at zero, or at a
declared design. A covariate whose declaration admits missing states is refused, as the score
screen refuses it.

**Dose value.** The target is an event-scoped individual parameter that a `dose_values` slot reads
(#99), and the input is another event-scoped individual parameter (for example
`CPRE_i = state(central) / V_i`). Both are evaluated by the engine at each dose, from the state
after every earlier event and before this one, at the subject's conditional mode. The causal order
is the grammar's own: a proposal is lowered into the same event-scoped slot and reads the same
pre-event driver. An event-scoped target evaluated on the `after` side of its own event is refused
as `circular_evaluation_context`, at the sample request and again in any samples document, so a
hand-made one cannot carry such a row either.

A network cannot be this teacher (a call that reads the state is legal only in `generic_ode`
dynamics), so the flexible function is a hand-written expansion in ordinary expressions. A model
normalizes such a driver by a parameter in its unit, held by the fit, for the reason lowering
does (section 9).

A third target is a follow-up issue if it needs a model semantic, a likelihood, a derivative
carrier or an optimizer that does not exist.

## 5. The library

The library is a scientific prior. It is part of the request, and there is no default.

Each input enters a term through a declared reference `r` and, on the identity chart, a declared
scale `s`. Terms are functions of `x = z / r` (positive inputs) or `u = (z - r) / s`, so every term
is dimensionless and zero at the reference:

| Term | Function | Needs |
|:---|:---|:---|
| `linear` | `u`, or `ln x` on the log chart | |
| `power {p}` | `x^p - 1` | `z > 0` |
| `log` | `ln x` | `z > 0` |
| `sqrt` | `sqrt(x) - 1` | `z >= 0` |
| `exp {rate}` | `exp(rate u) - 1` | |
| `saturating {kappa}` | `x / (kappa + x) - 1 / (kappa + 1)` | `z >= 0`, declared `kappa > 0` |
| `log_saturating {kappa}` | `ln(x / (kappa + x)) + ln(kappa + 1)` | `z > 0`, declared `kappa > 0` |
| `interaction` | the product of two terms' functions | declared order and heredity |
| `contrasts` | one indicator per non-reference level | categorical input |

- A change of units moves `z`, `r` and `s` together and leaves every column unchanged up to the
  rounding of one division, and so the search unchanged. A change of an input's chart (identity
  to log) is a different library and is reported as a different search.
- A row outside the domain of any library term is `out_of_bounds`, counted under that term's name,
  and takes no part: every support is fitted on the same rows.
- Interactions are bounded by `max_order` (two in this study) and a heredity rule (`strong`: both
  parents in the support; `weak`: one; `none`), which the solvers enforce on the support.
- `saturating` and `log_saturating` take declared `kappa` values. In the regression each is a
  column; in the lowered model `kappa` is a literal, or an estimated positive parameter where the
  refit request declares `shape: estimated`.
- `log_saturating` is the logarithm of a saturating factor. On a log chart it multiplies the
  target by `x / (kappa + x)` raised to its coefficient, which goes to zero with the input: a
  maturation in age, where `kappa` is the half-maturation age over the reference. `saturating`
  added on a log chart stays bounded there and cannot stand in for it.
- The constant is always a column. A target slot declares whether it is `lowered` (a parameter of
  the expression, as for `logit F`) or `absorbed` (not lowered: the slot multiplies a typical value
  that the refit estimates, so a second constant would not be identified).

**Equivalence classes.** Terms whose columns' absolute correlation over the fitted rows is at or
above the request's `collinearity` threshold are one class, by single linkage. Selection
frequencies are reported per term and per class, and recovery is judged per class. The classes do
not change the search, with one exception: a term whose column repeats an earlier term's to
rounding (correlation at or above `1 - 1e-12`, as `log` and `linear` on the log chart) is named
`duplicate_of` that term and is not searched, since these samples cannot tell the two apart and a
support holding both has no unpenalized fit. The library's order decides which is read.

## 6. Solvers

Columns are scaled as the request declares (`per_column_sd` over the rows in use, or `none`), and
thresholds and penalties act on the scaled coefficients.

- **Sequentially thresholded least squares** (`stlsq`): least squares, coefficients below the
  threshold removed, repeated to a fixed support, over a declared grid of thresholds.
- **LASSO** (`lasso`), the convex comparator: the path over a declared penalty grid by
  `mantra_fit::group_lasso`'s proximal Newton solver on the least-squares loss, one block per term.

Every support either solver visits is then refitted without penalty, and only unpenalized
coefficients are reported or lowered. That fit solves the centred, scaled normal equations and
corrects the solution twice by its own residual taken from the columns, so a nearly collinear
support keeps the digits its columns determine (the Gram matrix alone squares their condition
number; the full tier's first run missed the oracle limit of `1e-8` by that). Thresholds, penalties and the criterion are settings of the
analysis request, never of a model.

**Complexity rule**, declared:

- `teacher_discrepancy {factor}`: the smallest support the teacher cannot be told apart from. A
  support is admitted where its weighted mean squared residual against the teacher is at most
  `factor` times the fitted rows' mean teacher variance (`teacher_sd^2`), the discrepancy
  principle. Every fitted row needs a `teacher_sd`. Where no support of the path is that close,
  the closest is chosen and the report says the rule was not met (`rule_met: false`), which is
  what a library that does not hold the function looks like.
- `teacher_discrepancy_at_design {factor, design_factor}` (issue #378, opt-in): the rule above,
  and a second score. Where inputs move together in the subjects, a support can load one input's
  effect onto the other and stay level on their rows. The support, still fitted on the subjects'
  rows alone, must also have a mean squared residual at the samples' design points of at most
  `design_factor` times those points' mean teacher variance. Only design points inside every
  numeric input's fitted range are read, so no extrapolated value of the teacher counts; the
  others are counted (`design_score.outside_range`). That range is each input's own: a point
  inside it can still be a combination no subject has, where the teacher's larger `teacher_sd`
  loosens the limit. The two scores are reported apart (`criterion`, `design_criterion`).
  `rows` must be `observed`, and every scored point needs a `teacher_sd`. Where no support meets
  both, the one whose worse score, as a multiple of its limit, is smallest is chosen and
  `rule_met` is false. Evidence: `validation/sindy_effect_functions/DESIGN_RULE.md`.
- `one_se`: the smallest support whose held-out squared error over resampling-unit folds is
  within one standard error of the path's minimum, the standard error that of the paired
  difference. It reads no teacher uncertainty: the teacher is taken as exact, and a support that
  follows the teacher's own estimation error is admitted.
- `bic`: the Gaussian criterion on the unpenalized fit, the teacher again taken as exact.

A fitted teacher is an estimate, so `teacher_discrepancy` is the rule the study treats as primary
wherever the samples carry the teacher's standard error, and `one_se` is its sensitivity arm.

## 7. Resampling and stability

The resampling unit is the samples' own (the subject, unless a group is declared); rows are never
resampled singly. For each of the declared number of bootstrap resamples of the units, the whole
selection (path, complexity rule, unpenalized refit) is repeated. The report gives every term's and
class's selection frequency, each distinct support with its frequency, and the supports retained as
proposals: the full-sample selection and every support at or above `retain_min_frequency`, up to
`max_proposals`. Correlated columns therefore show as competing supports, never as one equation.

A resample whose regression fails (a singular design after its rows are drawn, a path with no
admissible support) is counted by reason and stays in the denominator.

Draws are keyed by `(seed, resample)` and the resamples run through `mantra_exec::map_outer`; a
report is bitwise identical at any thread count.

## 8. The proposal artifact

`mantra.effect-proposal/v1alpha1` holds, per proposal: the expression as the typed graph and as
text, the active terms with unpenalized coefficients and their least-squares standard errors on
the surrogate (labelled as such), the library and transforms, selection frequency, approximation
error against the teacher (root mean square on the chart, relative to the teacher's own spread,
over the observed rows and apart over design rows outside the observed range), the inputs'
observed ranges, and the count of rows by state. The document carries the samples' digest and
through it the model, fit and events digests, the request, and every failed resample.

It is labelled `exploratory` unless the request declared a discovery and confirmation split of the
units, in which case only discovery units were read and the label is `discovery_split`.

## 9. Lowering and refit

**Lowering.** A proposal becomes authoring operations (#59): an `add_parameter` per coefficient
(named `<prefix>_<k>`, real, dimensionless, started at the surrogate's estimate) and one
`set_expression` on the target slot, applied under the compile gate. The expression must print and
parse back to the same graph, and a term with no grammar form is refused: there is no lossy
lowering. The output is a new package, the operations and the diff; the source is never changed.

- **What the old expression alone read is removed.** A network the old expression called and
  nothing calls any longer goes with its weights, and so does every population parameter the old
  expression read that the new model names nowhere. Left declared and unread they would carry no
  information, and a refit would refuse them.
- **A typed input's reference is a held parameter.** The grammar has no literal with a unit. A
  covariate's reference is the literal the grammar's covariate terms already write; a
  state-derived driver has a unit the model checks, so its reference (and its scale, where a term
  reads one) is a parameter in that unit, `<prefix>_REF_<input>` and `<prefix>_SCALE_<input>`,
  which a fit holds at the declared value. `lower --held-request` writes the held-parameter
  request such a model is fitted under, and `refit` applies it.
- **A term must have a value wherever the slot is evaluated.** The regression leaves out a row
  outside a term's domain; the slot is evaluated at every context. Each term's report counts the
  sampled contexts it has no value at (`undefined_rows`: a logarithm of a pre-dose concentration at
  a first dose), and a proposal holding such a term is not lowered.

**Refit.** Each retained proposal is lowered into the teacher's model at the teacher fit's
estimates and estimated under `LaplaceContinuous` by `rtr`, so every other parameter starts where
the teacher left it. The surrogate's coefficients are a start and nothing more. The report gives, per proposal, the fit (objective,
convergence, conditional-Hessian audit, Omega, residual parameters, uncertainty), the held-out
score where folds are declared (each fold's training fit, then the held-out subjects' Laplace
terms at the training fit's estimates), and the same for the comparators the request names: the
teacher (not refitted; its held-out score reads its own cross-fitting fold fits where the request's
folds and seed are theirs, and is unavailable by name otherwise), the null (the slot at its
reference value) and declared conventional forms, each an expression as text with the parameters
it adds. A refit that fails or does not converge is kept, named and counted. The report carries
the natural covariance of the parameters each lowering added, from the refit's own uncertainty
report, and `--models` writes every entry's package and fit.

**Post-selection semantics.** The same observations chose the expression and estimated it, so an
interval or a likelihood-ratio statement from an `exploratory` refit is not a confirmatory claim,
and no chi-square reference is attached to a selected expression (#195 is the place for
hypothesis-specific critical values). With a declared split the refit reads only the confirmation
units and is labelled `confirmation_split`.

## 10. Stage C, the alternating method

Not built unless triggered. The trigger is preregistered: Stages A and B pass their gates and the
held-out deficit of propose-then-refit against the refitted true form exceeds the protocol's
`stage_c_trigger` in more than its declared share of cells. A prototype would alternate a support
update, a coefficient and population update, a refresh of the conditional modes and an evaluation
of the refreshed objective, with the surrogate of each block named, an unpenalized refit before any
objective comparison, and promotion only on a measured advantage at matched validation quality.

## 11. Assessment and gates

`validation/sindy_effect_functions/protocol.json` is committed before any run, with the digest of
its content; a later change is a dated amendment. The experiments:

1. **Engine on analytic samples.** Linear, power, exponential, saturating, rational, an interaction
   beside an irrelevant input, correlated inputs, support near a domain boundary, extrapolation,
   null and weak effects, rows in each named state; and the adversarial set: collinear terms, a
   truth absent from the library, an overcomplete library, a nonsmooth truth, input measurement
   error, units and chart changes.
2. **Population covariate study.** A closed-form one-compartment generator independent of the
   engine; teachers a cross-fitted network and a restricted cubic spline; subject count,
   observation richness, IIV, residual noise, input correlation and coverage, teacher and library
   misspecification varied. Arms: the sparse library under both solvers, prespecified conventional
   forms, the covariate score screen (#85), the teacher undistilled, the null, and
   `ebe_regression_control`.
3. **Realistic example.** A synthetic nonlinear clearance model (allometric weight, saturating
   renal function), stated as synthetic; the symbolic-regression network of Wahlquist, Sundell and
   Soltesz as a NumPy re-implementation labelled as one; PySINDy on demand as a comparator, never
   an oracle.
4. **Bioavailability from a pre-dose concentration.** Repeated dosing, a constant-F null, an
   independent oracle, and the circular proposal refused.
5. **A time-varying driver**, sampled at declared event contexts.

**Gates.** A: the engine reproduces its oracle and planted supports; approximation error; class
stability under resampling and exact invariance under a change of units; the null control. B:
refit convergence; held-out score against the true form, the conventional forms and the teacher;
function recovery; cost against enumeration, discovery and every refit and teacher fit counted;
interval coverage under a confirmation split. Every failed fit, resample and replicate is in its
denominator.

**Decision.** `promote` (every gate passes; a capability issue is opened), `research_only` (the A
gates pass and a B gate fails), or `no_go`: the support changes under a change of units or
materially under resampling, the gain over the conventional forms is gone after the refit, a
failure is not accounted for, or the confirmation-split coverage fails.

**Outcome (full tier at `d3ac51c0`): `research_only`.** The A gates pass apart from the
teacher-distance limit, which the primary rule fails by construction and which was kept as
preregistered. Refitted proposals score out of sample within the margin of the true form, the
best conventional form and the teacher, but two B limits fail: the refitted function is further
from the truth than the limit allows (as the true form refitted on the same data is), and three
replicates did not complete. A declared network was not a usable teacher. Stage C was not
triggered and not built, and no capability issue is opened. The evidence page's "Reading the
outcome" has the numbers.

**A rule that also reads design points (#378): `research_only`, not recommended.**
`validation/sindy_effect_functions/DESIGN_RULE.md` compares `teacher_discrepancy_at_design` with
`teacher_discrepancy` on 20 populations in each of seven cells and on the propofol example.

- It changes few selections and never the median held-out score. It finds the right terms more often
  where inputs cover a narrow range (0.45 of replicates against 0.15). In the cell built for it,
  two inputs correlated at 0.95, it finds them in 0.15 against 0.10, and the error at the design
  points stays large (0.82 of the truth's spread against 0.89).
- On propofol it selects an expression close to the teacher along each covariate (0.08 to 0.17 in
  log clearance against 0.53 to 0.70), as intended. The refit then undoes it: the data do not hold
  the two effects apart, and the refitted distances are 0.59 to 0.85. The faithful refit in that
  table came from the rows-alone rule with a maturation term offered (0.10 and 0.11).
- So closeness to the teacher at selection does not survive an unpenalized refit to correlated
  inputs. A rule that scored the refitted expression, or a refit that keeps the design-point
  information, is a different procedure and is not built.
- Fits are now counted by stage. The five lost replicates of 140 (all `sparse_sampling`) were lost
  because the teacher's fits on the folds did not converge, never at a refit.

## 12. What is not claimed

- That a selected expression is causal, biologically true, identified by the observations, or valid
  outside the inputs' observed range. "Interpretable" means a compact declared expression.
- That symbolic discovery is calibrated. Selection frequencies are stability summaries, not
  posterior probabilities.
- Anything about neural components beyond their use as a teacher: #56, #103 and #177 stay `gen:X`.
- Discovery of ODE right-hand sides. `validation/sindy_effect_functions/dynamic_note.md` is a short
  feasibility note on weak-form identification and makes no production claim.
- Compatibility with, or reproduction of, any external tool or data set. The realistic example is
  synthetic; the on-demand propofol example fits one slot of a published data set and reproduces
  no published model.

## 13. Rejected alternatives

| Alternative | Why not |
|:---|:---|
| Regress on EBEs or per-subject estimates as truth | Shrunken, design-correlated, uncertain; kept only as a named control. |
| A global default library | The library is a prior on the answer; a hidden one is an undeclared analysis choice. |
| A generic untyped column regressor | Loses provenance, domain, chart, context and the resampling unit, which the refit and the refusals need. |
| Lowering through generated source or a second expression language | The grammar is the only model boundary; lowering is authoring operations. |
| Reporting penalized coefficients | A penalty biases them; every support is refitted without one. |
| A proposal that is an `ExecutableModelPlan` | A proposal is evidence about a function, not a model; the model is made by a recorded, reviewable lowering. |
| Stage C by default | A support-changing step is not a step on `LaplaceContinuous`; it needs a measured advantage first. |

## 14. Search on a draw bank (#377)

Research. Sections 3 to 8 search on samples of a fitted teacher, so the selection is judged
against an estimate. Issue #318's draw bank (`docs/postre.md` section 5b) reweights each subject's
individual-parameter draws at any locations, Omega and covariate map with no model refit, and on it
the covariate map is linear in its coefficients. A library term evaluated at a subject's baseline
inputs is then one more column of that map, with every shape (`kappa`, `rate`, `p`) held at its
declared literal. `mantra postre library` searches the library of section 5 this way.

```sh
mantra postre library model.json events.json --fit-result base-fit.json --bank bank.json \
    --request postre.json --output library-search.json
mantra propose-effect lower model.json library-search.json --proposal 0 --shape held ...
mantra propose-effect refit model.json events.json library-search.json refit.request.json \
    --fit base-fit.json ...
```

**Names.** The objective is the bank's, `ImportanceRecycledMarginalContinuous`, never
`LaplaceContinuous` and never `SparseLibraryLeastSquares`; the method keeps section 2's name. The
report is `mantra.postre-library-search/v1alpha1`, and `propose-effect lower|refit` read it through
the same view of a proposal they read an effect proposal through (`ProposalView`).

**The request** (the `library` section of a PostRe request; nothing is defaulted): the target slot
with its chart and `constant: absorbed`, the bank axis the slot acts on, the inputs, the library
and column scale of section 5, the penalty path, the complexity rule, the resampling and an
optional split.

**The search.**

1. *Slot check.* The slot is written to a probe value by the lowering's own operations, and the
   individual parameters at zero random effects must move by the probe on the declared axis' chart
   and on no other axis.
2. *Columns.* Each term at each subject's baseline inputs; a term with no value at some subject is
   counted and left out, as in section 5. Equivalence classes and duplicates come from the same
   code as `propose`.
3. *Path.* A LASSO path on the recycled objective by the shared proximal Newton solver
   (`mantra_fit::group_lasso`), every term one group of unit weight, the locations and Omega
   unpenalized. A support is the nonzero terms closed under the heredity rule. The constant-only
   support is always on the path.
4. *Unpenalized fits.* Every support is fitted with no penalty before any comparison; a support
   whose fit fails stays on the path as a failed entry.
5. *The complexity rule.* There is no teacher, so `teacher_discrepancy` has no counterpart.
   `one_se` takes the smallest support whose held-out recycled objective over subject folds is
   within one standard error (of the paired per-subject differences) of the path's best; `bic`
   reads the unpenalized recycled values with `k` the support's size and `n` the subjects. Both
   take the recycled objective as exact.
6. *Stability.* The penalized fit at the chosen penalty on bootstrap resamples of the subjects.
   The frequencies are conditional on that penalty and say so; a failed resample stays in the
   denominator.
7. *Support of the bank.* The whole search runs under the bank's redraw rounds; the report counts
   the rounds, the subjects redrawn, the tails left and every path, fold and resample fit that had
   no result.

The report is bitwise the same at every thread count.

**Refused by name:** an input that is not a baseline covariate; an event-scoped target; a slot that
does not act additively on exactly one bank axis; a bank that is not a draw bank; `--exact`; a
missing input value; a categorical or FREM bank; a teacher comparator in the refit (there is no
teacher). A bank needs a qualified base fit, as every bank does.

**What stays as it was.** Every selection is refitted exactly by `propose-effect refit` and is
`exploratory` unless a split was declared; no chi-square reference is attached to a selection; the
grammar gains nothing; the search is never Stage C (section 10), since no step of it is a step on
`LaplaceContinuous` and nothing alternates.

**Two things the prototype showed.**

- The null fit can be a saddle of the recycled objective in the coefficients and Omega together,
  so the solution at the path's largest penalty is not always the constant-only support. The
  constant-only support is put on the path explicitly.
- On a few subjects with a covariate that explains most of a parameter's variability, a penalized
  fit drives that variance toward zero and the fit leaves the draws' coverage. That is the bank's
  support exit, reported as a failed path entry, not a property of the library.

**Assessment.** `validation/library_on_bank/` holds a protocol frozen before the run and its
evidence: the population cells of section 11's study regenerated from their seeds (anchored on the
recorded null fit's objective), the recorded teacher route as the comparator, one added cell with a
strong saturating effect, and PostRe's many-covariate scenarios on clearance. Every refused bank
and failed fit is in its denominator.

**Outcome (full tier at `d17e4663`): `research_only`.** Three limits fail.

- *Recovery.* The search recovers the truth's class support in 0.49 of the well-specified
  replicates against the teacher route's 0.64, and in no cell more often than the teacher route.
- *Function error.* The refitted function is within the 0.2 limit in 0.34 of them; the teacher
  route's is in 0.36. As in section 11, the limit is beyond what these populations hold.
- *Refits.* Every searched replicate's refit converged, but eight of ten sparse-sampling
  replicates had no qualified base fit, hence no bank, and count against the limit.

What it does buy: no nonconstant selection in 20 null replicates (the teacher route: 6), and where
the teacher is misspecified it recovers the support in 8 of 10 replicates where the teacher route
recovers none, with a held-out score better by 0.06 nats per subject. Elsewhere the refitted
selections of the two routes predict held-out subjects alike. A strong saturating effect needed no
redraw. On many covariates with linear truths it finds fewer true covariates than the draw
stepwise and mostly through an exponential term standing in for the linear one. It costs four to
nine times the teacher route's wall time, nearly all in the fold rule.

**As a stand-in for the teacher route's steps** (the owner's reading of the question; the evidence
page's section of that name): the bank selects the teacher route's exact terms in about one
replicate in five, so it does not reproduce the form that route finds. Given a support, its fit is
close to the exact refit's (function error within 0.002 in nine replicates of ten), so the
recycled objective can stand in for one refit. It saves no time on these populations: the exact
refits are the cheapest step, about a second, against 4.5 seconds for the search under `bic` and
30 under `one_se`. A saving would need a model whose single refit is slow, which was not studied.

**Decision.** Not promoted and no capability issue opened. The teacher route stays the documented
way to propose an effect function; `postre library` stays a research command, of use where no
trustworthy teacher exists or a null control matters more than recovery. Stage C is still not
triggered: the held-out deficit against the refitted true form is within the margin here too.

## References

- Brunton SL, Proctor JL, Kutz JN. Discovering governing equations from data by sparse
  identification of nonlinear dynamical systems. *PNAS*. 2016;113(15):3932-3937.
- Fasel U, Kutz JN, Brunton BW, Brunton SL. Ensemble-SINDy. *Proc R Soc A*. 2022;478:20210904.
- Messenger DA, Bortz DM. Weak SINDy: Galerkin-based data-driven model selection. *Multiscale
  Model Simul*. 2021;19(3):1474-1497.
- Mangan NM, Brunton SL, Proctor JL, Kutz JN. Inferring biological networks by sparse
  identification of nonlinear dynamics. *IEEE Trans Mol Biol Multi-Scale Commun*. 2016;2(1):52-63.
- Wahlquist Y, Sundell J, Soltesz K. Learning pharmacometric covariate model structures with
  symbolic regression networks. *J Pharmacokinet Pharmacodyn*. 2024;51:155-167.
- Kaptanoglu AA, et al. PySINDy. *J Open Source Softw*. 2022;7(69):3994.
- Meinshausen N, Bühlmann P. Stability selection. *J R Stat Soc B*. 2010;72(4):417-473.
