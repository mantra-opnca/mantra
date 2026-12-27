# Likelihood-surface covariate identification (PostRe)

Issue #318 (`gen:G3`). This page is the decision record: it fixes the estimand, the names, the bank
coordinates, the covariance treatment, the candidate scope, the regularizers, the projection loss,
the selection rule and the exclusions before any of them is tuned.

**Maturity (owner, 2026-12-01, at Gate 2).** Promoted out of research on the evidence in
`validation/pmx_coveval/` and `validation/postre/many/`:

- the draw bank (`importance_draws`, `ImportanceRecycledMarginalContinuous`) read by draw stepwise
  and draw SCM+, which selected direct stepwise fitting's sets at a fraction of its run time;
- the full model and FREM on the draw bank (`postre full-model`, `postre frem`), which reproduce
  the refitted models' effect sizes.

Still research: the surface bank and `postre select`, the LASSO family (draw LASSO, AALASSO,
ALASSO), the COSSAC-like and SAMBA-like searches, `postre projpred` and `postre refit`. They are
built and tested, and did not recover the benchmark's sets as stepwise did, or are not the route
past a handful of axes. The promotion is the owner's decision on MANTRA's own runs; no independent
reproduction has been made, and a negative result on any arm is reported as one.

The method follows the local PostRe projects (an R optimisation and selection package, a Python
bank builder, and an assessment project with a PMX-CovEval runner) and their specification and
assessment protocol. Those projects are design inputs. Nothing they computed is evidence for the
native workflow, and no number from them is reused as a reference.

## Commands

```sh
mantra fit model.json events.json --output base-fit.json
mantra postre bank model.json events.json --fit-result base-fit.json \
    --request postre.json --output bank.json [--parent parent-bank.json]
mantra postre check bank.json [--parent parent-bank.json]
mantra postre surface bank.json --request postre.json --output surface-report.json
mantra postre select model.json events.json --fit-result base-fit.json --bank bank.json \
    --request postre.json [--bank-output extended-bank.json] --output selection.json
mantra postre stepwise model.json events.json --fit-result base-fit.json --bank bank.json \
    --request postre.json --output stepwise.json
mantra postre lasso model.json events.json --fit-result base-fit.json --bank bank.json \
    --request postre.json --output lasso.json
mantra postre refit model.json events.json --fit-result base-fit.json --bank bank.json \
    --request postre.json --selection selection.json --output refits.json
# On a draw bank, each with the same arguments as `stepwise`:
mantra postre search | full-model | frem | projpred ...
# Research (issue #377, docs/effect-discovery.md section 14): a sparse library of effect-function
# terms searched on a draw bank, lowered and refitted by `propose-effect`:
mantra postre library model.json events.json --fit-result base-fit.json --bank bank.json \
    --request postre.json --output library-search.json
```

Each report leaf but `refit` and `library` takes `--bundle DIR` (issue #380): the report as a run
bundle with its request and the base fit, which a project records and `mantra plot covariate-effects`
(a full model, a selection's reference draws) and `covariate-search` (stepwise, search, LASSO,
projection) draw (`docs/plotting.md`, "Covariate analyses"). A full model's contrasts carry their
covariate, reference, unit and level, read from the bank's dictionary.

In R, `mantra_postre_bank()`, `mantra_postre_check()`, `mantra_postre_surface()`,
`mantra_postre_select()`, `mantra_postre_stepwise()`, `mantra_postre_lasso()` and
`mantra_postre_refit()`. `fixtures/postre/simple.request.json`
is a complete request over `fixtures/postre/simple_covariates.events.json`.

**The bank** (`mantra.postre-bank/v1alpha1`) records, per design point:

- the axes' chart coordinates;
- each subject's Laplace negative log-likelihood (the term is `D_i = 2 nll_i`), or `null` with a
  named failure;
- the subjects whose search stopped short;
- the subjects the conditional-Hessian audit flags;
- the population evaluator's own objective where every subject was evaluated.

The bank's checks (anchor reproduction, reconciliation of every point's canonical sum, the
cold-start control) are recomputed from the file by `mantra postre check`. That command also
checks the digest, one entry per design point and subject, and an augmented bank's parent prefix.
The digest leaves out only `cost`, which holds machine fields.

**The surface report** (`mantra.postre-surface-report/v1alpha1`) covers the primary surface and
each comparator:

- the tuning table: one row per width and ridge, or per bandwidth, with its
  leave-one-scramble-out error over the subjects whose training rows are all usable;
- the chosen row: the lowest error, the first in grid order on a tie;
- the errors at the diagnostic points: absolute and relative, pooled, and each subject's mean;
- anchor reproduction;
- the certificate's verdicts at the diagnostic points.

A subject with an unusable training row (a failure, or a search that stopped short) is fitted on
its usable rows alone. The surfaces are recomputed from the bank wherever they are read, so the
report carries no coefficients.

**The request's sections:**

- `candidates` takes the covariate score screen's vocabulary (`CandidateSpec`). Each spec is a
  group, its forms ordered from the simplest to the richest. A spec on a parameter that is not a
  bank axis, an entry that does not move the axis's chart additively, a series covariate and a
  value outside a form's domain are each refused by name, in the selection's
  `dictionary.refused`. A missing value follows the section's `missing` rule (below).
- `reference` declares `gaussian_map {scale, starts}` or
  `horseshoe {global_scale, slab_scale, chains, warmup, samples_per_chain, nuts, support}`, with a
  seed and the number of draws the projection reads. The horseshoe's `nuts` defaults to a target
  acceptance of 0.99 and its `support` to `draws` (§7). `coefficient_scale` says what unit the
  prior scales are in:
  - `per_unit` (the default): per unit of each coefficient's function.
  - `per_column_sd`: per standard deviation of its column over the bank's subjects. The prior then
    applies to `beta_k sd_k`, so it means the same whatever unit a covariate is recorded in. A
    column with no spread is refused by name. The columns are covariate values, never an outcome.
    The folds' refits read the same rule.
- `selection` declares the curvature floor, the exhaustive limit and beam width, the loss
  tolerance (in nats), its rule (`absolute`, or `chi_square_scaled {quantile}`, which adds half the
  chi-square quantile of the coefficients a structure drops), the probability, the folds and their seed, the held-out tolerance, the fold fits'
  prior scale, optional per-axis effect tolerances and the equivalence correlation.

**The selection report** (`mantra.postre-selection/v1alpha1`) holds:

- the dictionary with its design columns;
- the reference (its surrogate and prior parts, starts and modes or chain diagnostics, draws);
- the subject folds;
- every structure searched, with its mean relative projection loss, the fraction of draws within
  tolerance, failed draws, the point projection, the held-out score, its standard error and the
  standard error of its paired difference from the reference, the
  largest location change and why it is not adequate;
- the reference's held-out score (`reference_held_out`);
- the selected, best-predictive, full-reference and tied structures;
- the near-equivalence sets;
- the floored eigenvalues;
- every data-derived term choice made outside the folds.

**The refit report** (`mantra.postre-refit/v1alpha1`) holds, per named structure:

- its package with the start written in;
- the recycled and frozen-nuisance objectives at the start;
- the frozen-nuisance fit and the `LaplaceContinuous` refit, each with its coefficients, Omega
  diagonal and residual parameters;
- whether the refit is authoritative (converged with a qualified uncertainty report);
- the refit ranking, and whether a structure with no more coefficients refitted lower than the
  selected one.

## 1. The question

Can covariate–parameter relations be identified from **subject-level likelihood surfaces** banked
once around one qualified base fit, a compact model then chosen by a simultaneous regularized
reference fit followed by projection, and enough evidence kept to know when that recycled ranking
agrees with full NLME refits?

## 2. Estimand and names

For subject `i`, eligible population-location chart coordinates `z` (§3), and the **fixed** base
structural model, random-effect covariance `Omega_0`, residual parameters `Sigma_0` and marginal
approximation `A`:

$$
D_i^A(z) = 2\,\mathrm{NLL}_i^A(z;\Omega_0,\Sigma_0),
$$

up to a constant that does not depend on `z`. The first implementation fixes
`A = LaplaceContinuous`, evaluated by the production per-subject evaluator: its conditional-mode
search, its Laplace term, and the conditional-Hessian audit (#271).

A **bank** records `D_i^A(z_b)` for every subject and design point `b`. A fitted **surface**
`\hat D_i` then gives, for a candidate covariate map `z_i = g_M(x_i; beta_M)`:

$$
\widetilde{\mathrm{NLL}}_M(\beta_M) = \tfrac12 \sum_i \hat D_i\{g_M(x_i;\beta_M)\}.
$$

| quantity | name | what it is not |
|---|---|---|
| `\tilde{NLL}_M` | `SurfaceRecycledLaplaceContinuous` | never `LaplaceContinuous`. Interpolation and frozen nuisance parameters change the target. |
| the same sum evaluated exactly at each subject's own `z_i` | `FrozenNuisanceLaplaceContinuous` | the candidate's `LaplaceContinuous` with Omega and Sigma held at the base fit, not its fitted objective |
| surrogate plus a declared prior | `recycled_map(<prior>)` (arm G), `recycled_posterior(<prior>)` (arm H) | not a population MAP or posterior of the NLME model |
| a difference of two recycled objectives | recycled delta | not a likelihood-ratio statistic. No p-value is attached to it or to any selected model. |

Every sum over subjects is taken in the execution contract's canonical subject order through
`mantra_exec::reduce::Accumulator` in the declared numerical mode. Threads and lanes never change
a bit of a result (§9).

### Error decomposition

Because a bank axis is a population location (§3), a candidate map moves each subject's location
and nothing else. The candidate package's single-level `LaplaceContinuous` with Omega and Sigma
held at the base fit is then exactly `sum_i D_i(g(x_i; beta))`. That quantity can be evaluated
through the production evaluator for any `beta`, with no surface. It splits every comparison into
two parts, reported apart:

- **surface error**: `SurfaceRecycledLaplaceContinuous` minus `FrozenNuisanceLaplaceContinuous`,
  at the same `beta`;
- **frozen-nuisance error**: `FrozenNuisanceLaplaceContinuous` at its own optimum minus the
  candidate's refitted `LaplaceContinuous`, with Omega, Sigma and the population parameters free.

The first is the method's numerical fidelity and the second its modelling limitation. A selection
disagreement with full refits is attributed to one or the other, or to both.

## 3. Bank coordinates

A bank axis is a **free fixed-effect chart coordinate that the plan's mu-reference analysis
(`plan.mu_reference`) proves is the population location of one individual parameter**, read on
that parameter's chart (the log chart for a positive parameter). That is the coordinate an
additive covariate predictor `sum beta_g f_g(x)` enters on. A coordinate that is not provably
mu-referenced is refused by name (`axis_not_population_location`). An axis held by the fit, an
axis in a parameter relation, and an axis on a `bounded_variability` parameter whose form is not
additive on its chart are refused too.

**A parameter with no random effect** is an axis too. Covariates may act on parameters that carry
no random effect, as in a model fitted by gradient descent with few effects. Such a parameter is
proved a **fixed location** (`mantra_model::mu_reference::fixed_location`): its expression is
`theta`, `theta * F` or `theta + F`, where `F` is data-only and `theta` is a structural parameter
read nowhere else. The chart is the log chart for a positive domain and the identity for a real one.
Every subject's value moves with the coordinate, so a candidate map is exactly that subject's term,
as for a mu-referenced axis. Its bank axis records no effect.

The axes are named in the request, never inferred. Their number has no declared limit. A design is
limited only in two ways:
- by its point sequence: Sobol' covers at most 20 axes, the size of its direction-number table,
  past which a Latin hypercube is declared;
- by the surfaces' full quadratic trend, which needs at least `(d + 1)(d + 2) / 2` training
  points. Fewer are refused by name.

## 4. What is held, and the covariance treatment

This section describes the marginal bank (sections 5 and 6). An individual-likelihood bank
(section 5b) holds none of Omega, the locations or its shared axes: it estimates them.

- **Held at the base fit (marginal bank):** Omega, Sigma, every fixed effect that is not an axis,
  and the structural model, unless the bank declares them shared axes (`bank.shared`): those are
  moved for every subject at once at each point and re-estimated with the coefficients by every
  method on the bank. On the 8-subject fixture that is exact to 0.03 nats. On PMX-CovEval phase 1
  (covm_2, 9 axes, 1,025 points) the surfaces were 73 nats off at the anchor, so a few named shared
  axes are the supported use.
- **Stated on every recycled estimate:** Omega_0 and Sigma_0 cannot represent a candidate's reduced
  unexplained variability. A variance-consistency measure (the base variance of the targeted
  effect against the explained share of its location's spread) is reported as a diagnostic and
  never enters the objective. An approximate penalty, if one is studied, is named as such and is
  not a default.
- **Reference covariance** (the inverse Hessian of `recycled_map`, the draws of
  `recycled_posterior`) is local to its own objective. It is never presented as frequentist
  uncertainty for the final NLME fit.

## 5. The bank

**Pins.** A bank records:

- the base package's semantic hash;
- the event document's fingerprint;
- the base fit's digest;
- the axis charts;
- the approximation;
- Omega_0 and Sigma_0;
- the design and its seed;
- the runtime policy's fingerprint.

**Refusals.** A bank is refused, by name, for:

- a base fit that is not qualified (converged, no conditional-Hessian flag, no block evaluation,
  no failed subject, and a coordinate covariance that factors with full rank without a ridge,
  which is the same rule the covariate score screen applies to its null);
- a mismatched package or events;
- a group-level or segmented latent structure, or a FREM plan (below);
- on a population mixture or an occasion-level fit, shared axes, a draw bank and the exact backend
  (below);
- a prior-informed fit;
- an unsupported axis.

**Population mixtures** (issue #367). A surface bank reads a base fit with a `population_mixture`.

- **The term.** Each subject's term is the mixture's own: `-ln sum_k w_k exp(-nll_ik)` over its
  classes, each class with its own mode search, seeded from that class's mode at the base fit. The
  bank keeps every class's term (`class_nll`) beside it, and `mantra postre check` recombines them.
- **The axis.** A covariate map moves an individual parameter whichever class the subject is in. So
  where the classes have their own typical values (`CL_SLOW`, `CL_FAST`), the axis names one of them,
  moves the others by the same step on the chart and lists them as `moves_with`. Each class's
  location is proved with that class's choices made in the model. An individual parameter that some
  class does not locate on the same effect and chart is refused (`axis_not_in_every_class`), and so
  is a second axis that moves the same one (`axis_moves_another`).
- **Held.** The mixing weights are held at the base fit like Omega and Sigma, by the bank and by the
  frozen-nuisance fit. A covariate that explains part of the classes themselves is therefore not
  represented until the refit, which estimates the weights again where the model does.
- **Audit and searches.** A flag names its class. A subject counts as stopped short where any of its
  classes' searches did, since its term reads them all.
- **The mode box** spans each subject's mode in its most probable class.
- **Refused by name:** shared axes; a draw bank, whose draws are of one conditional distribution a
  subject; `--exact`; and a Gauss-Hermite cohort, whose classes are quadrature nodes of a random
  effect, not subpopulations.

`crates/mantra-postre/tests/mixture.rs` is the evidence: on 40 subjects with a clearance of 2 or
8 L/h by class and a planted weight effect, selection keeps weight and leaves age out, and the
exact refit recovers the effect.

**Occasion effects** (issue #367). A surface bank reads a base fit with occasion-level (and
period-level) effects.

- **The term.** Each subject's term is its `LaplaceContinuous` term over its own effects and every
  occasion's together, searched from its joint mode at the base fit by the production occasion
  evaluator. The stopped-short searches, the failures and the audit are that evaluator's.
- **The axis.** It moves the individual parameter on every occasion of a subject alike, as a
  covariate constant within a subject does. Its location is proved with the occasion effects set to
  zero in a copy of the model: the proof reads other terms only to say that they do not hold the
  population parameter or its subject-level effect, so it holds with the effects there. A parameter
  whose only effect is occasion-level is a fixed location, and a mode box needs its
  `fixed_axis_half_widths` entry.
- **Held.** The occasion covariance is held at the base fit like Omega and Sigma, by the bank and by
  the frozen-nuisance fit. The refit is the occasion fitter's, by `rtr`, with everything free.
- **A covariate that changes between occasions** has no axis. It would move each occasion's location
  apart, and the term at one common location says nothing of that. It is a series covariate and
  refused as one (`covariate_time_varying`).
- **Which commands read it:** `bank`, `check`, `surface`, `select`, `stepwise`, `lasso` and `refit`.
- **Refused by name:** shared axes (the chart they are placed on holds no occasion covariance), and a
  draw bank, `--exact` and every method on them, which read one conditional distribution of a
  subject's own effects.

`crates/mantra-postre/tests/occasion.rs` is the evidence: on 40 subjects with two doses, each its own
occasion, and a planted weight effect on clearance, selection keeps weight and leaves age out, the
exact refit recovers the effect, a banked point is the same model evaluated cold, and the bank is
the same bytes at 1, 2 and 8 threads.

**Structures a bank refuses, and why:**

- **Group effects** (`Group`, `GroupChain`, `GroupOccasion`). The subjects of a group share its
  effects, so the likelihood has one term a group and none a subject. A covariate map moves the
  subjects of a group to different locations, so the group's term would be needed at every
  combination of them, a surface over the axes times the group's size. Measured
  (`crates/mantra-postre/tests/group_terms.rs`): with two subjects at one site, a shift of 0.5 in
  both subjects' log clearance leaves 1.75 nats that no sum of a term a subject can hold. With the
  same two at a site each, nothing is left.
- **Segmented occasions.** A subject's term is a sum over the segmentations its request admits, each
  with its own number of occasion effects.
- **FREM.** Its covariates already move the individual parameters through the joint covariance. A
  covariate map beside it would count them twice.

**Design.**

- **Default:** scrambled Sobol' points (`mantra-engine`'s `ScrambledSobol`), mapped through the
  normal quantile and scaled by the Cholesky factor of the fit's own coordinate covariance
  restricted to the axes, times a declared inflation. The scaling is covariance-informed, not
  diagonal.
- **Other declared options:** a box design over declared chart limits (`sobol_box`), and the
  **mode box** (`sobol_mode_box {margin}`, added for the PMX-CovEval port): the box holding every
  subject's location at the base fit's conditional mode (`base + eta_i` on each axis), each side
  widened by `margin` times its width, resolved once from the fit and recorded as the bank's
  `design_box`. The coordinate covariance measures the population location's own uncertainty
  (about `Omega^1/2 / sqrt(N)`), while a covariate map moves each subject by what its mode
  absorbed. On PMX-CovEval (637 subjects, CLCR to 7.7 and bilirubin to 8.7 column standard
  deviations above their medians) the default design with inflation 4 spanned about ±0.08 in
  `log CL`, the true model moved the extreme subjects by about 0.8 and the modes spanned ±1.2.
  A box design's region is its box joined with the hull of its training points, so an
  augmentation round widens it.
- **Sequence:** every design takes `sequence: sobol` (the default: scrambled Sobol' points, at most
  20 axes) or `sequence: latin_hypercube`. In a Latin hypercube each axis's points fall one per
  stratum, the strata permuted per axis and each point uniform within its stratum, on streams keyed
  `(seed, scramble, axis)`. An augmentation round draws from the bank's own sequence.
- **Mode box on an axis with no random effect:** such an axis has no modes to span. Its side is the
  base value plus and minus the declared `fixed_axis_half_widths` entry (chart units), and a mode
  box missing that entry is refused by name.
- **Anchor:** the base estimate is always point 0.
- **Scrambles:** independent scrambles are replicate keys. One declared scramble is a **diagnostic
  holdout** that no surface is tuned on.
- **Augmentation:** append-only. Design ids continue from the parent, and the parent bank's
  digest is recorded.

**Evaluation.** Each point is one compiled plan with the axes moved, evaluated through the
production population evaluator.

- Every subject's mode search is seeded from the **base fit's mode**, never from a neighbouring
  point, so no row depends on evaluation order. A seed only starts a search; it is never a
  replacement for one.
- Every `(design_id, subject)` gets exactly one row:
  - a success, with `D_i`, the audit verdict and the search's iterations and status;
  - or a named failure.
- A failed row stays in every denominator and is never interpolated as if observed.
- The bank reports, per point and in total:
  - conditional-Hessian flags, refusals of non-positive-definite Hessians, stopped-short searches,
    record-state counts, evaluations, wall time and peak memory;
  - two checks, each within a declared tolerance: the canonical sum of the subject terms against
    the point's population objective, and the anchor's population objective against the base
    fit's objective.

## 5b. The draw bank

PostRe is meant to be to covariate selection what SIR is to the bootstrap: the bank samples the
likelihood once, and every method reads it without refitting. That includes its dependence on
Omega, so that adding a covariate that explains a parameter's spread shows as that parameter's
variance falling. The marginal bank cannot show this, because each subject's Laplace term at its
points has Omega held. The draw bank (`design: importance_draws`, `mantra.postre-draw-bank/v1alpha1`,
`individual.rs`) takes SIR's and MCMP's two ideas:
- from SIR, evaluate the exact objective at draws and let weights do the rest, never a surrogate;
- from MCMP, bank per-subject terms once and recombine them, with common random numbers.

- **What is banked:** for each subject, `K` draws `phi_ik` of its individual parameters, on the
  chart where each random effect enters (`phi = mu_i + eta`).
  - The draws come from MANTRA's `ProposalSampler`: a Student's t (default 4 degrees of freedom) or
    a normal at the base fit's conditional mode, with its conditional covariance (the inverse of the
    production Hessian) times `proposal_scale`.
  - Each draw carries its exact observation term `l_ik = ln p(y_i | phi_ik)`
    (`observation_nll_at_eta`, no mode search) and `ln q_i(phi_ik)`.
  - A failed draw has an unknown weight, and its subject has no term. An infinite observation term
    is a zero weight that stays in the denominator.
  - A draw where a record's residual variance is zero and its observation lies outside that point
    mass (a proportional error far in the proposal's tail, where the prediction underflows to 0)
    has density zero. It takes the posterior samplers' rule (`zero_variance::is_zero_density`,
    issue #304 gate GB): a zero weight counted in the checks' `zero_integrand_draws`, never a
    failure. PMX-CovEval strm_1 pooled had 8 such draws, out about 38 conditional standard
    deviations in CL; each had left its subject with no term.
- **Axes and refusals:** every random effect's location must be an axis, mu-referenced, and Omega
  must be wholly free on its log-Cholesky chart. Either refusal is by name.
- **The objective,** `ImportanceRecycledMarginalContinuous`, is
  `-sum_i ln (1/K) sum_k exp(l_ik - ln q_ik) N(phi_ik; mu_i(theta, beta), Omega)`.
  - It is an importance estimate of the exact marginal likelihood, never `LaplaceContinuous`.
  - The argument is `x = [coefficients; every location; Omega's free coordinates]`. Fixed effects
    without a random effect and residual parameters are held at the base fit.
  - Its value, gradient and Hessian are closed form: the normalized weights' moments of the
    Gaussian log density's derivatives in the locations and the log-Cholesky coordinates.
  - Every candidate reads the same draws, so Monte Carlo error largely cancels in the difference
    between two candidates.
- **Support:** a subject leaves support at `x` where its effective sample size falls below 20.
  - Pareto `k` is not read on a trial point. It is estimated from the largest weights, so it moves
    in steps as the point moves. As a cut-off on trial points it carved the objective's domain into
    pieces: on PMX-CovEval's pooled scenarios (637 subjects) subjects with effective sample sizes
    of 700 to 1,500 crossed `k = 0.697` back and forth within `5e-4` of a step, every trust-region
    trial was refused, and the base structure stopped 0.44 nats short of its optimum.
  - It is read once at each fitted point (`pareto_check`, on every fit and LASSO solution), against
    `min(1 - 1/log10 K, 0.7)`.
- **On a device:** the draws and the redraws of a value-only `generic_ode` model are batches
  `--device cuda` takes ([`execution-contract.md`](execution-contract.md)), and so are a surface
  bank's points, whose mode searches run together; the bank is the same bytes. The base modes and
  Hessians, the curvature audit and `--exact` stay on the threads.
- **Redraws:** a subject above that threshold at any fit is redrawn, IMP-like.
  - It gets `K` more draws from the same family centred at its importance-weighted posterior mean
    and covariance there, on its own stream (round `r` is the stream's iteration).
  - Every draw of that subject is reweighted against the mixture of its proposals,
    `ln q = ln sum_j (n_j / N) q_j(phi)` (the balance heuristic), so the estimate stays unbiased.
  - The method then runs again on the redrawn bank, for up to `redraw_rounds` rounds (default 1).
    Its report lists the rounds and any subject still above the threshold (`tails`).
  - Within a round every candidate reads the same draws.
- **Following a fit** (`crate::follow`, `follow_rounds`, default 8). A structure with many
  coefficients, the full model above all, moves subjects' locations to where the draws made at the
  base modes no longer cover their posteriors. A trial point at which a subject's effective sample
  size falls below the rule is refused, and the trust region stops short of a stationary point.
  - Where the fit stops, the subjects whose support its refused trials left are redrawn at their
    weighted posteriors at that point, with every subject whose effective sample size there is
    below four times the rule's minimum. The fit then continues from where it stopped.
  - The redraws are the tails' redraws: `K` more draws on a new keyed stream, every draw of the
    subject reweighted against the balance-heuristic mixture.
  - Each round is recorded with the method's other redraw rounds. A fit still not stationary after
    `follow_rounds` rounds, or one that stops with no subject near the rule (a Hessian that is not
    positive definite there), is a named failure.
  - On PMX-CovEval phase 1 the 54-group full model had no fit on the banks as drawn (each of
    covm_2, covm_3 and covm_4 stopped with the radius collapsed). Followed, covm_3's fitted after
    four rounds of 1 to 5 subjects.
- **The bank's checks** compare the importance estimate at the base fit with the Laplace objective.
  The two are different estimands, and the difference is reported, not failed. A failed draw, or a
  Pareto `k` above the threshold at the base fit, fails the check.
- **Methods:** each method's fit on the bank (stepwise, or the LASSO with every coordinate after the
  coefficients unpenalized) is the recycled analogue of a refit. It reports every location and
  Omega beside the coefficients.
- **Exact counterpart:** the structure's package with every coordinate written in, evaluated as
  `LaplaceContinuous` (`individual::exact_at`).
- **First evidence, PMX-CovEval phase 1, 2,000 draws per subject:**
  - Each bank took 0.6 s.
  - **covm_2:** the CL~CLCR fit gave a change in twice the objective of 22.98, the exact refit's
    22.98. ω²_CL went from 0.243 to 0.184, where the refit goes from 0.240 to 0.182.
  - **Recycled stepwise** selected the truth on covm_2 (CL~CLCR, 26 s) and on covm_3 (CL~CLCR and
    CL~BILIRUBIN, 42 s), where SCM takes about 500 s.
  - **The estimand difference:** at the base structure the exact-marginal optimum moves ω²_KA (the
    sparsely informed effect) from Laplace's 0.169 to 0.238.

## 6. Surfaces and the support certificate

**Surfaces.**

- **Default:** a shared-basis radial surface. A Gaussian kernel on the axes is whitened by the
  design's Cholesky factor, plus a full quadratic trend (cross terms included). It is one ridge
  solve shared by all subjects (one right-hand side per subject).
- **Tuning:** the kernel width and the ridge are tuned by leave-one-scramble-out on training
  points only. The diagnostic scramble and every candidate-derived location are held out of
  tuning.
- **Comparator:** an independent weighted full-quadratic least-squares surface about the anchor.
- **Derivatives:** both surfaces give exact values, gradients and full Hessians.

**Support.** For each subject and query point the certificate reports:

- the whitened distance to the nearest successful design point;
- the margin to the region the design covers;
- the leave-out error of the nearest points.

The certificate's verdict is `qualified`, `augmentation_required` (inside the design's region but
too far from a successful point, or near failed points) or `refit_required` (outside the region,
or where the leave-out error exceeds the declared tolerance). A query that is not `qualified`
never enters a ranking. The thresholds are declared in the request and recorded.

**Fidelity.** Surface fidelity is measured on held-out design points **and** on candidate-derived
locations evaluated exactly (the frozen-nuisance evaluation, §2). The measures are:

- by-subject and aggregate absolute and relative iOFV error;
- candidate delta error;
- gradient and Hessian error;
- anchor reproduction;
- scramble sensitivity;
- nearest distance and boundary margin.

## 7. Candidates, reference fits, projection and selection

### Candidates

Candidate maps are valid transformations of declared **time-invariant** subject values. They are
built from the covariate vocabulary that `add_covariate_term` already writes:

- centred linear on the identity or log chart (the exponential and power effects);
- fractional polynomials;
- restricted cubic splines;
- treatment contrasts.

Every function is zero at its reference. A **group** is one (parameter, covariate) pair.
Hierarchy: a nonlinear deviation needs its linear parent, and an interaction needs its main
effects. Forced groups are declared.

**Value states.** A series covariate is refused by name (`covariate_time_varying`). A value
outside a form's domain is refused by name (`covariate_out_of_domain`), with the subject count.

**Missing covariate values.** `candidates.missing` declares what a value a subject lacks does
(`crates/mantra-postre/src/missing.rs`):

- **`{"rule": "refuse"}`** (the default; every output is byte-identical to a request that does not
  declare it). The group is refused by name. If the covariate's declaration admits missing
  states, the refusal is the score screen's `covariate_admits_missing`; otherwise it is
  `covariate_missing`.
- **`{"rule": "reference", "values": {...}}`**. A subject lacking the covariate takes one value of
  it: the declared one, or by default the reference every form of the covariate shares, where
  every column is zero. A covariate whose forms share no reference and that has no declared value
  is refused by name (`covariate_reference_ambiguous`).
  - This is an imputation. The dictionary's `missing` record names each imputed covariate, its
    value and its subject count, and the refit report repeats it.
  - The refits read the population with the value written in.
  - Because the bank's anchor is frozen, an imputed subject's column is zero and its term does not
    depend on the coefficient. On the recycled objective this rule is therefore the complete-case
    fit for that group: it drops the subjects' covariate information. It does not shrink the
    estimate toward zero, as imputation would with a free intercept.
- **`{"rule": "marginalize", "transforms": {...}, "nodes_per_dimension": 5, "max_nodes": 625,
  "em_tolerance": 1e-10, "em_max_iterations": 1000}`**, FREM-like.
  - **The covariate model.** One joint model of every covariate the groups name. The continuous
    covariates are jointly Gaussian on their declared scales (`identity` by default, or `log`).
    Their mean and covariance are fitted to the observed values by EM for the multivariate normal
    with missing data. The categorical covariates take their observed level frequencies,
    independently of the continuous block. That is a simplification of FREM's general location
    model (`docs/frem.md`), in which a level shifts the continuous means.
  - **The nodes.** A subject lacking covariates gets the product Gauss–Hermite nodes of the
    conditional Gaussian of its missing continuous covariates given its observed ones, whitened by
    that covariance's Cholesky factor. These are multiplied by the levels of its missing
    categorical covariates, and the weights are normalized. A subject needing more than
    `max_nodes` nodes is refused by name (`missing_too_many_nodes`), as is a node outside a form's
    domain (`covariate_node_out_of_domain`).
  - **The objective.** Under a structure that reads a covariate the subject lacks, its recycled term
    is `-ln sum_q w_q exp(-nll_i(z_iq))`, with its exact gradient `sum_q pi_q a_q` and Hessian
    `sum_q pi_q J_q' H_q J_q - (sum_q pi_q a_q a_q' - abar abar')`. Here `pi_q` is the node's
    posterior weight and `a_q = J_q' grad nll_i(z_iq)`. A structure that reads none of them keeps
    the subject's ordinary term.
  - **Support.** A subject is in support where every node is.
  - **The other readers.** The projection reads each node as a row, weighted by its posterior at
    the draw (the subject's expected loss over its nodes). The held-out scores, the LASSO's
    cross-validation and the augmentation box read the nodes too. Column standard deviations and
    design-column correlations read the subjects that have the covariate.
  - **Exact paths.** `FrozenNuisanceLaplaceContinuous` at a structure's start is evaluated exactly
    per node: each lacking subject is evaluated alone at each node with its covariates set to the
    node's values, then the nodes are combined by log-sum-exp with their weights. That is the same
    estimand as the recycled objective. Its frozen-nuisance fit needs this marginal inside a fit,
    which no fitter evaluates, so it is a named failure (`marginalized_frozen_fit_unavailable`).
    Its full refit is MANTRA's FREM model of the structure's covariates over the base fit, fitted
    under `LaplaceContinuous`. It is reported as
    `LaplaceContinuous(frem_joint_outcomes_and_observed_covariates)`, the joint likelihood of the
    outcomes and the observed covariates, and is never ranked against a candidate's objective.
  - Values are taken as missing at random.

The evidence (`crates/mantra-postre/tests/missing.rs`, on the simple population with the weight of
its two most extreme subjects missing given their ages):
- The marginal value matches an independent recomputation from the nodes' covariate values.
- The gradient and Hessian match finite differences.
- At 20 nodes, the marginal matches a 20,000-point trapezoid quadrature of the conditional normal
  to 1e-8.
- EM reaches Anderson's closed-form estimate under monotone missingness.
- The exact per-node frozen-nuisance objective agrees with the recycled marginal to 1.3e-8 nats on
  the real bank.
- Under weights missing at random given age, with noisy subject terms:
  - the complete-data fit of the weight effect is 0.739;
  - the complete-case fit, and the `reference` fit (identical to it), is 0.827;
  - the marginalizing fit is 0.718.
- Selection and stepwise reports are byte-identical at one and eight threads.

**Out of scope here.** Effects on residual error, the structural equations, latent structure or a
covariance parameter need a different bank and are refused by name.

### Reference fits

The objective is `SurfaceRecycledLaplaceContinuous`, with exact gradient and Hessian through the
surface. A coefficient vector at which any subject's query leaves support has no density: each
reference is the posterior (or MAP) truncated to support. The reference is built two ways, and the
default is chosen at Gate 1 from the evidence (§10):

- **Arm H, `recycled_posterior(grouped_regularized_horseshoe)`.**
  - Per-group local scales and a global scale on the log scale, with a regularizing slab.
  - Non-centred coefficients.
  - A nonlinear deviation is shrunk through its parent's scale.
  - Sampled by MANTRA's NUTS on keyed chains, with R-hat, bulk and tail ESS, divergences and a
    declared qualification rule. The target acceptance defaults to 0.99.
  - Support is certified on the retained draws (`support: draws`, the default):
    - The chains move on the surfaces' own continuation outside support: each subject's quadratic
      trend plus kernel terms that decay. The potential is smooth, with no wall.
    - Each retained draw outside support is dropped, counted (`draws_out_of_support`) and kept
      (`draws_outside`).
    - The truncated target is the continued one times the support's indicator, so the draws
      kept are exact rejection sampling of it. The continuation only moves the chains.
    - The continuation must be a proper potential. Its curvature in the coefficients (the
      subjects' trend Hessians through the design, `Recycled::continuation_hessian`) must be
      positive definite, since the kernel terms are bounded. Otherwise the arm is refused by
      name.
    - The chains' R-hat and ESS are read on every retained draw. The ESS rule is applied to the
      draws kept: the chain's ESS times the fraction kept must be at least 100.
    - Leapfrog evaluations outside support are counted as `trajectory_exits`, a diagnostic.
  - Under `support: trajectory` every leapfrog point outside support is an infinite potential, a
    NUTS divergence.
  - Its point summary is the mean of the draws kept, named a posterior summary, never a MAP.
- **Arm G, `recycled_map(gaussian_group)`.**
  - A declared Gaussian prior on each group's coefficients, with a fixed declared scale.
  - Minimized by the shared trust-region core from keyed multistarts. Every materially distinct
    qualified mode and every failed start is kept.
  - A start counts as converged when the trust region converged, or when the Newton decrement left
    at its stop is at most `1e-6` nats, the rule of "Other methods on the bank" below. With 637
    subjects the radius collapses on the surfaces' rounding at the mode itself (PMX-CovEval,
    2026-11-29), and every start used to be failed there. A start that stops elsewhere names its
    decrement.
  - Its draws are the Gaussian at the MAP under the objective's own Hessian (Laplace draws, named
    as such). The Hessian's spectrum is reported before any ridge.

Each reference reports its surrogate part and its prior part separately. Correlated covariates
that the data do not resolve are reported as **near-equivalence sets**, from the correlation of
their design columns and of their reference draws.

### Projection

Each reference draw's subject-level location map `z_R,i` is projected onto admissible reduced
structures `S`. The loss is a **local surface-curvature loss**:

$$
L(S) = \tfrac12 \sum_i (z_{S,i}-z_{R,i})^\top W_i (z_{S,i}-z_{R,i}),
$$

where `W_i` is the full surface Hessian at `z_R,i`, made positive semidefinite by an eigenvalue
floor that is recorded per subject. `L(S)` is minimized over the structure's coefficients by
weighted least squares over whole groups.

The bank holds likelihoods of **observed** outcomes, so this is not an exact predictive KL
projection, and it is not called one. Projecting the point summary only is named
`point_projection`, and it cannot satisfy a rule stated over draws.

### Search

Search is exhaustive where the dictionary is small; exhaustive search is the oracle. A larger
dictionary takes a bounded deterministic grouped beam with exchange moves. The search records
every structure visited, pruned, infeasible or failed.

### Adequacy and selection

Adequacy is checked separately from the projection loss:

- a subject-level **held-out recycled log score**: each held-out subject's surface value at its own
  mapped location, under a structure fitted on the training subjects;
- clinically scaled effect-curve tolerances.

Preprocessing, priors, knots, surface tuning and the reference are all refitted inside each
training fold.

A structure is adequate where its projection loss, in nats of the negative log-likelihood, is
within the declared tolerance in at least the declared share of the draws. The tolerance is
absolute, never relative to the base structure's loss, since a relative loss cannot tell a reference
made of noise from one made of signal; the smoke tier found the relative rule keeping four of five
noise pairs. Dropping a coefficient that is truly zero still costs about `1/2 chi-square_1` nats
per draw of an unshrunk reference, so the tolerance's calibration against the number of groups
dropped is a Gate 1 question.

A structure is also **predictively adequate** only where its held-out score is no worse than the
reference's by more than `max(se_d, cv_tolerance)` nats. This is projpred's rule:
- The reference's held-out score comes from the reference refitted on each fold's training subjects.
  That refit is the full structure under the reference's own Gaussian prior scale and starts. A
  horseshoe reference is refitted at `fold_prior_scale`.
- `se_d` is the standard error of the summed paired difference, subject by subject.
- The comparison is never with a score's own standard error. Two structures scored on the same
  subjects share the subjects' own spread, and that spread is most of a score's standard error.
- The comparison is never with the best structure's score either. The best of thousands of noisy
  scores is an optimistic yardstick.
- Where the reference has no held-out score, no structure is adequate, and the reason is named.

The rule was changed by amendment, after Gate 1. The earlier rule compared each structure with the
best structure's score, within that score's own standard error. On PMX-CovEval's 83 subjects that
standard error was about 250 nats, so every scored structure passed: 6,977 of the 20,677 the beam
visited. All selections up to that point were therefore made on projection loss alone.

When the reference predicts poorly the rule is lenient. On the first phase-1 scenario the
reference's held-out score was 6 nats worse than the base model's, and 5,378 structures passed it.

The selected structure is the smallest adequate one, the lowest mean loss deciding among equals. Its
**ties** (`near_equivalent`) are the other adequate structures with as many coefficients. The
selected, the best-predictive, the full-reference and the tied structures are reported separately.

### Other methods on the bank

PostRe exists so that a selection method needs no model refit: once the bank is built, every
candidate's objective is the recycled one. Two classical methods run on it beside the projection.
Each reads only the request's `candidates` and `surface` sections, plus its own section:

- **Recycled stepwise** (`mantra postre stepwise`, request section `stepwise`,
  `mantra.postre-stepwise/v1alpha1`). Forward addition, then backward elimination, by the change
  in `2 x SurfaceRecycledLaplaceContinuous`.
  - Thresholds are the chi-square quantiles at `1 - forward_alpha` and `1 - backward_alpha` (0.05
    and 0.01 by default) on the degrees of freedom a change adds or removes. For one degree of
    freedom these are the direct SCM's 3.84 and 6.63.
  - Each structure's coefficients are fitted on the surfaces by `rtr_core` with no prior, starting
    from the structure it came from.
  - The trust region's metric is the objective's Hessian where that is positive definite, and
    the Hessian with its eigenvalues floored where it is not (the importance objective is not
    convex along a sparsely informed variance). A failed fit names the direction of its smallest
    eigenvalue.
  - A fit counts as stationary when the trust region converged, or when its remaining Newton
    decrement is at most `1e-6` nats. A fit whose trust region collapsed on the surfaces' rounding
    therefore still counts. A fit that leaves support or is not stationary is a named failure and
    is never chosen.
  - The report gives every step, every structure tried with its change, degrees of freedom and
    threshold, and the number of fits and failed fits.
- **Recycled group LASSO** (`mantra postre lasso`, request section `lasso`,
  `mantra.postre-lasso/v1alpha1`). The path of
  `SurfaceRecycledLaplaceContinuous(beta) + lambda sum_g sqrt(p_g) |u_g beta_g|` over the full
  structure.
  - `u` is each column's standard deviation by default (`coefficient_scale`). A forced group is not
    penalized.
  - The grid runs down from the smallest penalty that keeps every penalized group out, over `lambdas`
    values to `min_ratio` of it, equally spaced in the logarithm.
  - Each penalty is solved by proximal Newton: block coordinate descent on the quadratic model,
    with the Hessian's eigenvalues floored at `1e-8` of the largest, and a sufficient-decrease line
    search at `1e-2`. Each solve starts from the previous penalty's solution.
  - The penalty is chosen by subject-fold cross-validation. Surfaces are tuned on each fold's
    training subjects, the path is refitted there, and each held-out subject is scored at its own
    mapped location.
  - `rule: one_se` (default) takes the largest penalty whose held-out score is within the standard
    error of its paired difference from the lowest. `min` takes the lowest.
  - `grid` chooses the penalties solved. `fixed` (the default) is the grid above. `adaptive` is
    NPAG's adaptive grid on `ln lambda`:
    - the coarse grid is walked from the largest penalty down and left once the held-out score has
      risen `patience` times in a row (2), or a penalty has no score. The small-penalty end costs
      the most, is where a draw bank's fits leave support, and is never chosen;
    - then, in cycles, the grid is condensed to its best penalty and expanded by one penalty at
      `eps` either side of it. `eps` starts at half the coarse spacing and is halved whenever a
      cycle leaves the best penalty where it was;
    - it stops by name: `eps_below_minimum` (`min_eps`, 0.05) or `budget` (`max_penalties`, 40).
      The report's `grid` records the walk and every cycle.
    - Each new penalty starts from the solution at the nearest larger one, on every subject and in
      every fold. The same grid serves AALASSO and the exact backend.
  - The coefficients are shrunk, so the selected structure is refitted for its estimates.

- **Draw AALASSO** (`crate::aalasso`; request `lasso.weights: adaptive_adjusted`, the report's
  `aalasso` section). The adjusted adaptive LASSO of Haem et al. (2017), as PsN's
  `lasso -adjusted` runs it. It is a method of its own beside the group LASSO: it calls the
  LASSO's path, cross-validation and rule with other group weights, and changes none of them.
  - The full model, every group at its richest form, is fitted on every subject with no penalty.
    On a draw bank that fit is followed (section 5b, "Following a fit").
  - A group's weight is `sqrt(p_g) / sqrt(b_g' C_gg^-1 b_g)`, with `C` the coefficients' covariance
    from the objective's Hessian at the full fit. For one column this is the paper's
    `SE(b) / |b|` (its equation 11). The group form is MANTRA's: one over the root of the group's
    Wald statistic per column, which does not depend on the columns' units.
  - As in PsN, the weights are computed once, on every subject, and held in every fold.
  - **Its default rule departs from PsN's.** PsN walks its constraint `t` upward from `start_t`
    and takes the value before the cross-validated prediction OFV first increases (or `stop_t`),
    then drops a coefficient whose |theta| times its adaptive coefficient is at or below 0.005
    (PsN 5.7.2 lasso user guide, algorithm step 6). MANTRA's
    undeclared rule for AALASSO is `one_se`, with no cutoff (owner's decision, 2026-12-01).
    `rule: min` is PsN's procedure, cutoff included. Both were arms of the recorded runs:
    - PMX-CovEval, eleven scenarios: the minimum was never exact (mean PPV 0.37, four pairs
      selected on the null scenario); one-SE was exact twice (mean PPV 0.68), for a mean TPR of
      0.78 against 0.85.
    - Many-covariate study: one-SE selected 8% to 18% of the null pairs against 16% to 29%, for
      79% to 89% of the true pairs against 84% to 96%.
  - A full model with no stationary fit in support, or whose Hessian there is not positive
    definite, gives no weights. The method is then refused by name; no ridge is added.
  - The paper's evidence is prediction error in small data sets (20 to 120 subjects, covariates on
    CL only); it reports no notable difference between LASSO variants in large ones.
- **Draw ALASSO** (`lasso.weights: adaptive`). The same paper's adaptive LASSO, as PsN's
  `lasso -adaptive`: the group LASSO runs first with its own cross-validation, a group's weight
  is `sqrt(p_g) / ||u_g b_g||` at the solution it chose, and a group it left out stays out. It
  needs no full-model fit.
- The exact counterparts, a LASSO and an AALASSO on the production objective, are in
  `mantra-fit` (section "Exact LASSO").
- **Draw SCM+** (`stepwise.scm_plus`). The stepwise search with PsN `scmplus`'s adaptive scope
  reduction, retest of the stashed groups, and stages (`docs/covariate-search.md`, "SCM+").
- **Draw COSSAC-like and draw SAMBA-like selection** (`mantra postre search`, request section
  `search` with its `method`, `mantra.covariate-search/v1alpha1`). Both read samples of the
  subjects' individual parameters at each model's fit, which on a draw bank are the banked draws
  resampled at their weights there, and fit far fewer structures than a stepwise search
  (`docs/covariate-search.md`). A marginal bank holds no individual parameters and is refused by
  name.
- The drivers, their statistics and their reports are `mantra-screening`'s `covariate_search`,
  shared with exact refits (issue #365's conventional versions): a bank is one backend of them.
- **A fit that leaves support is redrawn.** Where a structure's fit on a draw bank stops because
  its trial points left a subject's support, that subject is reported with the method's tails, at
  its posterior where the fit stopped. The next redraw round covers it, and the method's rerun
  fits the structure. The rounds are the design's `redraw_rounds`.

Neither change in the recycled objective is a likelihood-ratio test of the exact likelihood, and no
selected structure carries a post-selection p-value. On a marginal bank Omega and Sigma are held at
the base fit. On a draw bank every location and Omega are re-estimated in each fit, unpenalized,
and residual parameters and fixed effects with no random effect are held.

The tests:
- The stepwise fit and its decrease match the closed-form least-squares slope on a bank of exact
  quadratic subject terms.
- Every LASSO solution meets the group LASSO's optimality conditions.
- The proximal Newton direction reproduces the closed-form group soft threshold.
- Both reports are byte-identical at one and eight threads.
- AALASSO's weight for an informed group equals the closed-form `SE / |b|` on the quadratic bank,
  its path meets the group LASSO's conditions under those weights, and the group LASSO's own
  report carries nothing of it. ALASSO's weights are its first LASSO's solution, and a group that
  LASSO left out is at zero on the whole path.
- A full model whose fit leaves support has no fit on the bank as drawn and has one once followed;
  the followed bank and fit are the same at one and eight threads.

### Exact LASSO

`mantra postre lasso --exact` and `mantra postre stepwise --exact` run the bank's method on the
production objective (`crate::exact`): the conventional fit-and-refit counterpart, which a bank
method is compared with.

- **Objective.** `LaplaceContinuous` of the full structure's package at any coefficients and any
  value of every other free parameter. Nothing is held that the base fit did not hold. Each
  evaluation is a population evaluation seeded from the base fit's modes, with the exact gradient
  and Hessian of `mantra_information`'s implicit-function-theorem closure.
- **Same code.** The exact objective implements the interface the bank objectives do, so the
  **exact LASSO**, **exact AALASSO** and exact ALASSO are the bank LASSO's code with the same
  penalty, grid, folds and rule, and the exact stepwise search is the shared driver. Only the
  objective differs.
  - The closure's per-subject contributions give a fold's training objective and each held-out
    subject's term from one evaluation.
  - A fit is stationary at a Newton decrement of `1e-4` nats, the size of the evaluation error
    the modes' tolerance leaves, where a bank's fixed objective takes `1e-6`.
- **In `mantra-fit`.** The solver (`mantra_fit::group_lasso::solver`: `proximal_newton`,
  `GroupPenalty`) and the objective (`ProductionObjective`, each subject's term, gradient and
  Hessian at any free chart coordinates) are `mantra-fit`'s, shared with the bank's LASSO.
  `mantra_fit::group_lasso::fit_group_lasso` is the library's fit at one penalty, a penalized
  estimate named `lasso(LaplaceContinuous)` with its own result type; `mantra fit --optimizer
  group-lasso` (issue #368, `docs/group-lasso.md`) is the same fit as a catalog optimizer, whose
  result is a fit result that marginal-fit readers refuse.
- **What the bank gives.** The dictionary's axes and subjects. Its draws or surfaces are not read.
- **Limits.** One form per candidate group. The sample-based searches on exact fits need no bank
  and are `mantra search-covariates` (issue #365, `docs/covariate-search.md`).
- The tests: the exact objective at the base point with no coefficient is the base fit's
  objective; its gradient and Hessian are its value's derivatives; a fold's objective and its
  held-out terms sum to the whole; on the fixture the exact path starts at a penalty of 27.13
  against the draw LASSO's 26.82, and every exact solution meets the group LASSO's conditions.

### The full model

`mantra postre full-model` (request section `full_model`, `mantra.postre-full-model/v1alpha1`,
`crate::full_model`) fits every candidate group at its richest form at once on the recycled
objective and reads it as an effect-size estimator: the full fixed-effects model's reading of the
covariates. Nothing is selected by default.

- **Fit.** On a draw bank the fit is followed through redraws (section 5b), since the full model
  moves subjects furthest from the base fit. Every location and Omega are re-estimated with the
  coefficients.
- **Coefficients.** Each is reported with its standard error and interval at the declared `level`
  (0.95 by default), from the coefficients' block of the inverse Hessian of the recycled objective
  at the fit.
  - That covariance carries the locations' and Omega's uncertainty. It does not carry that of what
    the bank holds (residual parameters; on a marginal bank, Omega), nor the importance estimate's
    Monte Carlo error.
  - It is this objective's uncertainty. The exact full model's refit is the comparison.
- **Groups.** Each group's Wald statistic `b_g' C_gg^-1 b_g` and its chi-square tail.
- **Contrasts.** For a numeric covariate, the group's effect at the declared quantiles of its
  observed values (type 7; the 5th and 95th percentiles by default, as `mantra frem report`),
  against its reference. For a categorical one, each level against the reference level. On a log
  chart a contrast is also given as a ratio.
- **Clinical relevance** (`clinical_relevance {lower, upper}`, opt-in). A contrast whose ratio
  interval lies wholly outside the band is `relevant`, wholly inside `not_relevant`, and
  `inconclusive` otherwise. The groups with a relevant contrast are listed as `relevant_groups`.
  A group on another chart has no ratio and no verdict.
- The test holds every number to its closed form on the quadratic bank: the least-squares
  coefficients, their covariance `(h X'X)^-1`, the Wald statistic, and the contrasts at the
  type-7 quantiles.

### FREM on the bank

`mantra postre frem` (request section `frem`, `mantra.postre-frem-bank/v1alpha1`,
`crate::frem_bank`) is the full random-effects reading of the covariates on a draw bank, with no
model refit. It is the bank counterpart of `mantra frem construct`, `fit` and `report`
(`docs/frem.md`), and shares their arithmetic and report shape.

- **Model.** Each subject's individual parameters and covariate coordinates are jointly Gaussian,
  `(phi_i, z_i) ~ N((theta, mu_z), Sigma)`. The covariates are declared as for
  `mantra frem construct` (an `identity` or `log` transform with its reference).
- **Objective** (`ImportanceRecycledFremJointContinuous`). For subject `i` with observed
  covariates `O`:
  `-ln N(z_O; mu_O, Sigma_OO) - ln (1/K) sum_k a_k N(phi_k; m_i, V_O)`, with
  `m_i = theta + B_O (z_i,O - mu_O)`, `B_O = Sigma_phi,O Sigma_OO^-1` and
  `V_O = Sigma_phi,phi - B_O Sigma_O,phi`.
  - The second term is the draw objective's subject term at the location `m_i` and covariance
    `V_O`. The banked draws integrate the individual parameters out as they do for a covariate map.
  - A missing covariate is left out of `O`. It is marginalized exactly, never imputed.
  - The argument is `[theta; mu_z; c]`, `c` the joint factor's free log-Cholesky coordinates,
    response rows first as in the native block.
- **Derivatives.** `B_O` and `V_O` are `mantra_frem::coefficients::conditional_coefficients`, the
  function the native report reads, evaluated on second-order duals once per missingness pattern.
  Each subject's term is differentiated in `(m_i, c(V_O))` by the draw objective's closed forms
  and carried through that map. Value, gradient and Hessian are exact.
- **Fit.** By the trust region in the objective's Hessian. Where it leaves a subject's support
  the fit is followed through redraws at the subject's posterior under the joint model there
  (`follow_rounds`).
- **Report.** In the native report's shape (`FremSubsetReport`): for no covariate, each alone, and
  all, each effect's conditional coefficients, marginal and remaining variance and fraction
  explained, with delta-method standard errors from the objective's Hessian. Also the joint
  covariance, the covariate means and the missingness patterns.
- **What it is not.** It is the joint observed-data likelihood by importance sampling, where the
  native model reads `LaplaceContinuous`. It is never ranked against a response-only objective.
  The standard errors carry neither the held parameters' uncertainty nor the importance
  estimate's Monte Carlo error.
- **Categorical covariates** (`frem.categorical`, declared as for `mantra frem construct`) take
  the native model's general location model.
  - Each occupied cell of their levels has a probability (logits against the reference cell) and
    shifts the means of the individual parameters and of the numeric covariates. The covariance
    is shared.
  - A subject's cell is read: the cells' term is the multinomial likelihood of the counts, and
    each subject's Gaussian is its cell's.
  - The report gives each cell's probability, and its shift of every individual parameter given no
    numeric covariate and given all of them, `delta_phi - B_S delta_z,S`: the contrast a full
    fixed-effects model estimates.
  - Refused by name: a subject with no value of a categorical covariate (the native model's
    mixture over its cells is not on the bank), a cell with fewer than `minimum_cell_subjects`
    subjects (5, never pooled), an unoccupied reference cell, the threshold model and a `shifts`
    list.
- **Cost.** The duals have one derivative per coordinate, and the coordinates grow with the
  square of the number of covariates (252 for three parameters and 18 covariates).

The tests (`tests/frem_bank.rs`):
- The gradient and Hessian are the value's derivatives, on complete data and with three
  missingness patterns.
- With no covariate on any subject, the objective is the draw objective of the base structure.
- On complete data the coefficients given the covariate are the bank's full fixed-effects
  model's (to `2e-4`), the covariate's mean and variance are its sample moments, and the joint
  value is the two parts' sum.
- With a categorical covariate: the derivatives are the value's (with a numeric value missing
  too); at any point the joint objective equals the bank's full fixed-effects draw objective (the
  numeric coefficient `B`, each cell's contrast, Omega the remaining covariance) plus the
  covariate's density and the cells' multinomial term, to `1e-9`; and each refusal is named.
- Against the native model fitted under `LaplaceContinuous` (`frem_bank::native_frem`): the three
  coefficients are -0.0372, -0.4531 and -0.0582 on the bank against -0.0372, -0.4547 and
  -0.0592, each within 0.05 standard errors, and the standard errors agree within 5%.

### Projection predictive selection on the draw bank

`mantra postre projpred` (request section `projpred`, `mantra.postre-projpred/v1alpha1`,
`projpred.rs`) is projpred's procedure (Piironen, Paasiniemi and Vehtari 2020) on a draw bank,
with no model refit. The marginal bank keeps `mantra postre select`: a projection of the
individual parameters' law needs a bank that holds them.

**Reference.** The full structure's posterior under a declared prior on the coefficients, with
every location and Omega free beside them. A draw is the objective's whole argument: coefficients,
locations, Omega's log-Cholesky coordinates.

| `reference.kind` | prior on `beta_k u_k` | point and draws |
|---|---|---|
| `gaussian {scale}` | `N(0, scale^2)` | the mode, Laplace draws under the Hessian there |
| `ard {initial_scale}` | one scale per group, by type-II maximum Laplace evidence | the same |
| `cv_gaussian {scales}` | the grid's scale with the lowest subject-fold held-out score | the same |
| `horseshoe {global_scale, slab_scale, ...}` | grouped regularized horseshoe | the posterior mean, NUTS draws |

- `u_k` is the coefficient's unit under `coefficient_scale` (`per_column_sd` by default).
- **ARD** iterates MacKay's fixed point: `alpha_g = gamma_g / sum_k (u_k beta_k)^2`, with
  `gamma_g = sum_k (1 - alpha_g u_k^2 Sigma_kk)` and `Sigma` the coefficients' block of the
  inverse Hessian at the mode. A group whose precision passes `1e10` is pruned. The report gives
  each group's scale and `gamma_g` (`determined`). Scales that have not settled in `max_rounds`
  leave the reference unqualified.
- **Omega's prior.** Omega's log-Cholesky coordinates carry a Gaussian prior about the base
  fit's, with standard deviation `omega_scale` (1 by default; `null` for none). It is declared
  because it changes the reference: without it, a variance that a fold's subjects do not inform
  has no mode. On the 8-subject test fixture, three of four folds then had no reference fit.
- A Laplace draw outside the draws' coverage is dropped and counted. The horseshoe treats a point
  outside coverage as zero density (a rejection), and its chains start at the followed full
  model's fit.
- The full model's fit is followed through redraws before the reference is fitted (§5b). A
  reference mode is searched from that fit and, where that search has no stationary point, from
  the base fit with every coefficient at zero: a tightly penalized mode is far from the full
  model's, and the trust region can leave the draws' coverage on the way.
- On PMX-CovEval's phase-1 `covm_2` (83 subjects, 54 groups) the ARD reference's scales had not
  settled after 100 rounds and an hour, and two folds had no reference. It is not an arm of the
  recorded run.

**Projection.** A reference draw says each subject's individual parameters are
`N(mu_R,i, Omega_R)`; a structure `S` says `N(theta + X_S,i beta, Omega_S)`. The observation
model given the individual parameters is the same under both. The Kullback-Leibler divergence
between their joint laws of individual parameters and outcomes is therefore the divergence
between the two Gaussians, summed over the subjects.

- Its minimizer is found by alternating two closed forms: generalized least squares of the
  reference's locations on `S`'s columns and intercepts under `Omega_S^-1`, and
  `Omega_S = Omega_R + mean residual outer product`, restricted to Omega's blocks.
- At the minimum the divergence is `(N / 2) (ln det Omega_S - ln det Omega_R)` nats.
- No objective is evaluated: the projection reads the design's second moments once per subject
  set.
- A subject averaged over nodes (a marginalized missing covariate) enters as its nodes at their
  weights.
- An Omega whose free entries are not whole blocks has no closed form and is refused by name.

**Search.** One forward path from the forced-only structure. Each step raises by one form the
group whose projection has the smallest mean divergence over `search_draws` thinned reference
draws (20). A structure some draw cannot be projected onto is never taken.

**Size.** Subject folds (`folds`, 5):

1. The reference is refitted on the fold's training subjects, from the full-data reference's
   point. ARD and the horseshoe are run again in full; a cross-validated Gaussian keeps the scale
   chosen on every subject, which the report lists under `fold_leakage`.
2. The path is searched again from the fold's own draws.
3. Each size's projected draws (`prediction_draws`, 100) score the held-out subjects by the
   bank's own terms, as a mixture over the draws. A draw with no term for a subject is a zero
   density kept in the denominator and counted.

The selected size is the smallest whose held-out score is within `se_multiplier` (1) standard
errors of the reference's, by their paired subject-by-subject difference. The selected structure
is the full-data path's at that size; the report says how many folds' paths hold the same
structure there.

**Reference gate.** Where the reference does not predict better than the forced-only structure
by the same margin, the forced-only structure is selected (`reference_gate`, on by default).

**Baseline.** `baseline: reference` (the default) is the rule above. `baseline: best` holds each
size against the path's lowest held-out score instead, and takes the smallest size within the
margin of it; the forced-only structure is on the path, so no gate is read. The report gives
both sizes (`size_by_reference`, `size_by_best`) and each step's difference from the best,
whichever is declared. On phase-1 `covm_2` a Gaussian reference at 0.1 predicted 9.6 nats worse
than the base model, so the gate selected the base, while the path's first step, the true
`CL~CLCR`, scored 8.5 nats better than the base.

**Failures.** A reference with no fit, a fold with no reference and a size with no score are
named in `failures` and the path; there is then no selection. No selected structure carries a
post-selection p-value.

**Tests** (`tests/projpred.rs`, `projpred.rs`):

- The projection is the minimizer of the divergence recomputed row by row, under a full and a
  diagonal Omega: its reported value is that sum, every perturbed argument is further away, and
  the full structure's projection is the draw itself.
- On the fixture whose weights carry clearance's effect, the path adds `CL_i~WT` first, the
  divergence falls to zero at the full structure, and that structure's held-out score is the
  reference's.
- ARD's scales satisfy the fixed point (`scale^2 gamma` is the squared standardized coefficient).
- The cross-validated scale is the grid's minimum.
- The horseshoe potential's gradient matches finite differences.
- The size rule and the gate are tested on declared scores.
- The report is byte-identical at 1 and 8 threads.

## 7b. Declared shrinkage references, export and decision (issue #379)

`docs/bayesian-covariate-search.md` is the description; in short:

- `projpred`'s `reference` takes `{"kind": "shrinkage", "prior": {...}}`: a regularized horseshoe
  or a Bayesian group LASSO with every scale's law declared, sampled by NUTS on the draw bank's
  objective. The record adds the hyperparameters' diagnostics, each group's shrinkage, a `nuisance`
  statement of what was held, and (with `retain_reference_draws`) the reference's draws. The
  `horseshoe` arm above is unchanged.
- `postre export` writes a selected structure (or the full dictionary) as a model package with a
  population prior and a held request, and a record of the digests it came from. Only the structure
  and starting values transfer; a recycled posterior is never written as a prior.
- `postre decide` applies a declared interval rule and contrast probabilities to draws, as a
  selection decision apart from the posterior.

## 8. Final refit

Selected and prespecified alternative structures are written as packages by `add_covariate_term`.
Each is refitted from the recycled estimate (estimate transfer) under `LaplaceContinuous`, with
the population parameters, Omega and Sigma free, and with the fit's own convergence and
uncertainty rules. The frozen-nuisance fit is the decomposition arm.

The selected structure, its ties, the best-predictive structure and the full reference are refitted.
That is the top model and the alternatives the data do not separate from it, plus the two structures
the study needs. The best-predictive one shows whether exact refits agree with the recycled ranking.
The full reference separates surface error from frozen-nuisance error. In ordinary use only the
selected structure and its ties need a refit.

A declared cap, `refit.max_near_equivalent` (default 8), bounds the ties refitted. Ties that could
reverse the selection go first, then the closest by mean projection loss. `near_equivalent` in the
report counts the ties found, the ties refitted and those left out that could have reversed the
selection. A reversal is judged only against the structures that were refitted.

The report gives:

- recycled, frozen-nuisance and refitted estimates;
- objective rankings, each under its own name;
- Omega and Sigma shifts;
- effect curves;
- predictive checks and diagnostics;
- every reversal of the recycled selection.

The recycled fit is never the authoritative final fit. Under the fit-pipeline contract only a
qualified final marginal-integral stage is.

## 9. Parallel invariance

Every result in this workflow is bitwise identical at every thread count and lane width:

- **Bank:**
  - Points run through `mantra_exec::map_outer` and subjects through `map`.
  - A row depends only on its point and the base modes, and design points are keyed
    `(seed, scramble, design id)`.
  - Sums go through `Accumulator` in canonical order.
- **Surface solves:** one fixed operation order.
- **Reference:**
  - NUTS chains are keyed and share nothing.
  - Multistarts are keyed and run through `map_outer`.
- **Projection and search:** candidates are collected in canonical structure order.
- **Projpred on the draw bank:** folds run through `map_outer` and are read in fold order; every
  Laplace draw and chain start is keyed by seed, draw and fold; the path's candidates are scored
  serially in group order.
- **Folds:** subject folds come from `mantra_data::replication`.

Byte-identity tests run at 1, 2 and 8 threads. Each run includes a failed subject, a failed point,
a NUTS divergence and a failed start.

## 10. Assessment, gates and promotion

The staged protocol is preregistered in `validation/postre/protocol.json` before anything is tuned
against PMX-CovEval results. It was frozen at Gate 1 (owner, 2026-11-28, after the fourth Layer B run)
with every limit as preregistered; a later change is a dated amendment, and `render_postre.py`
refuses a protocol whose content no longer matches its `frozen_digest`.

1. **Component oracles.** Independent linear-Gaussian subject surfaces with closed-form gradients
   and projection, and non-quadratic and boundary cases where a quadratic or an EBE reduction
   fails. Production and reference paths share types, never the algorithm.
2. **Controlled simulation.**
   - Null, weak and strong effects.
   - Sparse and dense observations.
   - 1, 2, 4 and 6 axes, and several bank sizes.
   - Correlated and near-equivalent covariates.
   - Functional-form truth and misspecification.
   - Large Omega changes after covariate addition.
   - Missing and time-varying cases.
   - Failed modes and support gaps.

   Fidelity and selection are reported apart.
3. **Ablation on identical dictionaries and subject splits.**
   - Surfaces with projection (arms H and G).
   - Surfaces with a declared stepwise comparator.
   - EBE regression.
   - Direct candidate fitting.
   - The covariate score screen (#85).

   Comparators that are not executable here are named unavailable: SAMBA, COSSAC and covSAMBA
   (Monolix), and the posterior-summary method of Ooka et al. unless it can be reproduced from its
   paper, which is decided at Gate 1. (Issue #365 has since built MANTRA's readings of COSSAC, SAMBA
   and covSAMBA, `mantra search-covariates`; they are arms of the studies below, with no agreement
   with Monolix claimed.)
4. **Locked PMX-CovEval run** (§11).
   - Primary outcomes: pair recovery, prediction, calibration and runtime.
   - Stratified by model family, observation richness, effect size, covariate correlation, support
     status and objective comparability.
   - Failed attempts stay in denominators.
   - A full-cost break-even: base fit, bank, surface, search, folds, augmentation and refits
     against direct fitting.
5. **Independent reproduction** from the pinned bundle and declared thresholds.

**Gate 1 decisions (owner, 2026-11-28, after the first Layer B run):** arm H is the default
reference; arm G is kept and reworked with a chi-square-scaled projection tolerance
(`selection.tolerance_rule: chi_square_scaled`); the chain qualification rule is kept and the
horseshoe samples more (`samples_per_chain`, every retained draw read by the diagnostics, the
projection reading `draws` of them, thinned evenly); the posterior-summary method of Ooka et al. is
built as a comparator, and SAMBA, COSSAC and covSAMBA were named unavailable (issue #365 has since
built MANTRA's readings of them, `docs/covariate-search.md`).

**The augmentation loop (owner, 2026-11-28, after the second Layer B run).** The horseshoe's
divergences were mostly trajectories leaving support along a collinear ridge. A request may now
declare `augmentation_loop {max_rounds, points_per_round, margin}`. While the reference leaves
support (its out-of-support evaluations, refused trust-region trials and out-of-support draws are
counted as `support_exits` and kept, sorted, as `exit_coefficients`), each round:
1. appends keyed Sobol' points over the widened box of every subject's location under its draws,
   kept or dropped for leaving support (under its exits only where there is no draw, since a
   divergent trajectory's exit lies far past the mass). A round set by exits alone grows the
   bank's training hull by at most its own width on each side: on PMX-CovEval (strm_2, pooled)
   the unbounded box of a Gaussian MAP's refused trials placed points so far out that no tuning
   candidate of the surface could be scored after the first round; bounded, all three rounds ran;
2. refits the surfaces;
3. refits the reference.

The selection reads the last round's reference, and `mantra postre select --bank-output` writes
the extended bank. The certificate's nearest-point rule reads the design's local spacing (the
nearest point's own nearest-neighbour distance, never below the median), so a sparser augmented
region certifies itself.

**Draw certification (owner, 2026-11-28, after the third Layer B run).** With the loop, arm H
qualified in 8 of 140 replicates. Its support exits fell from 200–7,000 per replicate to about
100–200 in the first round, then held there. They were leapfrog points in the horseshoe's tails,
which a box built from draws never covers. The owner chose to fix arm H, then decide the default
between arms H and G on the rerun.

Two changes made the fix:
- Draw certification (§7) removes the wall. On four replicates divergences remained (11 to 31),
  with no retained draw outside support, so the wall had not been their only cause.
- A target acceptance of 0.99 then left none on the two of them tried, and none on 6 of 8
  others (1 and 3 on the remaining two). At 0.99 with the wall, almost nothing had changed.

The augmentation box takes every draw's location, kept or dropped, and an exit that is not a draw
only when there is no draw.

**The rerun (fourth Layer B run, at `5a546309`).**

Arm H qualified in 112 of 140 replicates:
- Of the 26 unqualified, 24 have 1 to 17 divergences after warm-up, and two have an R-hat of
  1.012 and 1.013.
- One more is refused by name: its continuation is not convex in the coefficients on its
  augmented bank.
- The 140th has no qualified base fit.
- At least 97% of every replicate's retained draws were kept, although almost every replicate's
  trajectories left support.

Selection by arm H and by arm Gs was close:
- Arm H found a little more of the weak and step effects.
- Arm Gs had the lower false-positive rate wherever WT and its correlated decoy BSA share the
  signal.
- Arm H's selection costs about 14 times arm Gs's (a median of 62 s against 4.5 s).

The largest recycled-against-exact error rose to 1.1e-3 nats, in the replicate whose bank took a
second round. That is within the preregistered fidelity limits.

**Default (owner, 2026-11-28): arm Gs is the likely default, decided after PMX-CovEval and the
many-covariate stage.** On one-pair scenarios it does as well as the other options at a fraction
of arm H's cost, and PostRe's point is to reduce cost. Arm H stays a candidate only if one of these
holds:
- In many-covariate (FREM/FFEM-like) settings, its shrinkage gives better effect sizes (bias,
  RMSE, coverage).
- Its cost, as a share of direct stepwise fitting, falls on the ODE models PMX-CovEval needs.

Both are measured there.

**Gate 1** follows step 3 and fixes:

- the reference default (arm H or arm G);
- whether the Ooka comparator is built;
- the frozen tolerances;
- go or no-go for the locked run.

**Gate 2** follows step 4: the outcome, stage by stage, reported plainly, and whether a separate
capability issue is warranted. A stage may pass mathematical correctness while the method fails
selection or runtime gates.

## 11. PMX-CovEval

The benchmark (Karlsen et al. 2026, CPT:PSP 15:e70278) is ported as a **benchmark contract**: its
127 scenario ids, datasets, truth table and named metrics are kept as they are.

**Upstream state at the pin** (`sanofi-public/PMX-CovEval`, commit `4ace651b`, MIT):

- Present: the datasets, the NONMEM and Monolix base-model assets, the EBE tables, the scenario
  truth table and the true individual parameters.
- Withdrawn: the reference results (`benchmark.csv`, COSSAC and covSAMBA on every scenario), which
  upstream deleted as corrupted at `b7e52e80` (2026-06-19) with "the fixed initial benchmark will be
  uploaded on Monday, June 22nd"; it never was, and `main` is still the pinned commit. The two
  versions earlier commits held (`580a70e6`, 2026-04-17; `5b624c49`, 2026-04-23) are fetched from
  the same clone under their own SHA-256. They agree row for row on `TPR_pair`, `TNR_pair`,
  `PPV_pair`, `correct_model`, `iRSE50` and the time, and differ in every row's concentration
  `rMPE`/`rRMSE` (up to `2.5e6`% in the later one), in 9 rows' BIC and in up to 50 rows' AUC metrics.
  MANTRA reads only the columns that agree, always named as a withdrawn file, never as upstream's
  benchmark. On them, across the 127 scenarios: COSSAC TPR 0.42, PPV 0.88, the true model in 14,
  391 h in all; covSAMBA TPR 0.63, PPV 0.83, the true model in 36, 52.5 h (5 cores of a Xeon
  W9-3475X; their search space also held each continuous covariate's logarithm).
- Missing: every NONMEM run output. The paper prints no method results; its one number to compare
  with is the power its SSEs (PsN, 1000 samples, a likelihood ratio test of the true against the
  base model at 5%) gave for the true covariate set on the phase-1 population: 99.0% (covm 2), 69.6%
  (covm 3) and 34.4% (covm 4).
- The metrics are defined in the paper's Supplementary File S4, with an mrgsolve script for the
  steady-state AUC.

**Handling.** The upstream files are fetched on demand into a git-ignored cache and verified
against committed hashes, and they are never modified. MANTRA's bindings, packages and results
live in a separate tree, `validation/pmx_coveval/`.

**What the port decided (Stage 8, 2026-11-28).** `validation/pmx_coveval/README.md` has the detail.

- **The pin.** `pin.json` records the commit, the licence and the SHA-256 of all 1,021 files read.
  `fetch_pmx_coveval.py` makes a sparse checkout of them; the Monolix projects are not fetched.
- **The derived dataset.** It changes two things.
  - NONMEM's `.` becomes an empty cell, which the binding reads as zero ADDL repeats.
  - A file-order `ORDER` column is added, because NONMEM takes records at one time in file order and
    the data put pre-dose observations before their dose.
- **The base models.** Each is upstream's `BM_NONMEM` model transcribed:
  - Upstream's `$OMEGA` records become a block-diagonal structure, so a diagonal record keeps its
    covariances at zero, as NONMEM does. A dense block would estimate them.
  - The proportional error is `sqrt(SIGMA)`.
  - strm_3 and strm_4 are `generic_ode`s observed through a concentration output.
- **The truth.** It is read from `scenario_table.csv`, and `emax` is kept as a form no candidate
  matches.
- **The ledger.** It puts 118 scenarios in PostRe's scope. The other 9 have a true pair on
  `TIMEVARCLCR`, a series covariate, and are unsupported by name.
- **Fixed-parameter commutability.** At upstream's true individual parameters, MANTRA agrees with an
  independent SciPy oracle:
  - to 3e-10 on the closed forms;
  - to 1.4e-7 on the ODE families, which is the integrator's default tolerance (2e-8 at
    `--generic-ode-rtol 1e-11`).

  Upstream's simulated observations scatter around both with its sigma (robust spread 0.20–0.21,
  median about 0.01). The exceptions are three strm_1 records predicted near 1e-11 mg/L, which are
  listed in the report.

**The pilot (2026-11-28) and the amendment it led to.** Three scenarios (strm_1 and strm_2 pooled,
strm_2 phase 1, covm 3) ran every arm as first declared; on the pooled population (637 subjects, 54
pairs) PostRe did not complete:

- The covariance design spanned about ±0.08 in `log CL`, a fraction of where the covariate maps put
  the subjects (section 5); the mode box replaced it.
- Arm Gs at 0.5 per column standard deviation never converged: the MAP drifted along KA
  coefficients, which the data barely inform (the modes' spread along `ETA_KA` was 0.13 against
  `Omega^1/2` 0.48), until one subject's location left support and every trial was refused. At 0.25
  it converged and selected 12 pairs (both true, 10 false) in 31.6 min; at 0.1, 4 pairs (both true,
  and `CL~HISP` and `V~BMI`, whose exact `LaplaceContinuous` likelihood-ratio gains over the truth
  were 1.3 and 2.4) in 33.1 min. The base fit took 8 s and an exact fit of a candidate about 8 s.
- Arm H sampled for about an hour per pooled scenario.
- Upstream's withdrawn results put covSAMBA at the true model in 732 s on the same scenario.
- The covariate score screen (issue #85) failed every candidate on both pooled scenarios: its
  default Laplace expected information fails when any virtual subject's conditional Hessian is
  flagged by the audit (issue #271, threshold 0.3), and one of 12,740 (subject 51, draw 7) sat at
  0.268. Issue #366, resolved here, lets a reader count a flagged draw instead: it stays in the
  average and the information is qualified only while the flagged draws supply at most a declared
  share of it in every direction (`lambda_max(T^-1 F)`, never a count of draws, since one draw near a
  fold can carry nearly all of a total). The screen's default is now counted at 1%
  (`docs/covariate-screening.md`), and the run uses that default. On three pooled scenarios of the
  stratified run one or two of 12,740 flagged draws still supplied more than 1% of the information in
  one direction (1.2% on strm_1 covm_3, 10.7% on covm_12, 15.8% on covm_24), so every candidate was
  unqualified and the screen decided
  none; the runner records that as the screen's failure, never as an empty selection.

The owner chose a stratified run of 11 scenarios with arm Gs at 0.1 on the mode box, beside EBE
regression, the score screen and stepwise fitting, scored against the withdrawn COSSAC and covSAMBA
columns; `protocol.json` records it as an amendment that changes no limit. Its cost verdict is the
preregistered one: a core-hour reduction of at least 5 against direct fitting.

**Metric definitions (Supplementary File S4).** Each metric is reported only where its inputs are
comparable.

- `TPR_pair`, `TNR_pair` and `PPV_pair` count (covariate, PK parameter) pairs against the truth;
  `correct_model` is the selected set equal to the true one. The dictionary is every dataset
  covariate on each parameter with an effect: 18 covariates (the paper's 17 and the datasets' `HISP`)
  on three parameters, 54 pairs.
- `rRMSE = 100 sqrt(mean(((y_pred - y_true) / y_true)^2))` and `rMPE = 100 mean(|y_pred - y_true| /
  y_true)` on population predictions of the concentrations and on the steady-state AUC, `y_true`
  the true model's. S4's `rMPE` takes the absolute value, though the paper's text calls it a
  relative bias; it is reported as S4 writes it, and the signed mean is reported apart as
  `relative_bias`.
- The steady-state AUC is each subject's AUC over the last dosing interval. S4's script builds its
  doses from the `EVID == 1` rows alone, so an `ADDL` series is one dose there and its "last dose"
  is the series' first; MANTRA reads the last dose with every `ADDL` repeat expanded and names the
  difference as a comparability stratum on the studies that use `ADDL`.
- `BIC = -2 LL + n_param log(n_patients)`, with MANTRA's `LaplaceContinuous` objective as `-2 LL`.
- `iRSE50`: whether every estimate's relative standard error is below 50%, from the refit's
  uncertainty report.

**Strata.** Differences in estimation approximation (FOCEI against `LaplaceContinuous`), residual
model (NONMEM's `IPREDADJ` floor at a zero prediction) and event semantics are named comparability
strata, never silent tolerances. No NONMEM or FOCEI compatibility is claimed.

**Integrity.** Scenarios are never altered to favour the method. Method-specific stress tests live
in the simulation layer.

## 12. Notes on the PostRe R package

The survey for this record found that the R package's reference fit and its cross-validated
recycled score centre every subject's quadratic on the **same** bank anchor and never use the
fitted gradient. On a real bank the data term is then minimized with every subject at the anchor,
and covariate effects cannot be identified. Its tests pass because their synthetic fixtures build a
per-subject anchor by hand. The native workflow evaluates each subject's surface at its own mapped
location and never uses an anchor-centred quadratic. A mutation test holds that.

Other limits of the R surfaces that the native engine does not inherit:

- diagonal-only curvature;
- box-only support;
- a coverage gate that triggered in none of the insufficient-coverage cells of its pilot;
- a pairwise-distance loop that capped banks near a thousand points.

## References

- Prague M, Lavielle M. SAMBA: a novel method for fast automatic model building in nonlinear
  mixed-effects models. CPT Pharmacometrics Syst Pharmacol 2022;11:161–172.
- Ooka J et al. Variance-consistent covariate modeling from posterior summaries in population
  pharmacokinetics. Pharm Res 2026;43:2711–2720.
- Piironen J, Paasiniemi M, Vehtari A. Projective inference in high-dimensional problems:
  prediction and feature selection. Electron J Stat 2020;14:2155–2197.
- Piironen J, Vehtari A. Comparison of Bayesian predictive methods for model selection. Stat Comput
  2017;27:711–735. Sparsity information and regularization in the horseshoe and other shrinkage
  priors. Electron J Stat 2017;11:5018–5051.
- Karlsen M et al. PMX-CovEval: a framework including a simulated pharmacokinetic database for
  covariate model building methods benchmarking. CPT Pharmacometrics Syst Pharmacol
  2026;15:e70278.
