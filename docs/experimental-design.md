# Experimental design (issues #45, #49)

`mantra design-sampling` chooses **how to observe**:
* when each subject is sampled;
* which optional samples are taken;
* how many subjects each group of a study gets.

It maximizes a declared criterion of a declared population information. Issue #45 shipped the first
slice: one group, movable samples, and the D-criterion on the individual expected FIM at `eta = 0`.
Issue #49 is the population design layer described here.

A design is distinct from a [#66 decision](decision-analysis.md). A decision chooses an intervention
(dose, interval) against exposure targets. A design chooses an observation schedule and an allocation
against an information criterion. Both are detachable analysis artifacts, so the scientific model's
hash never changes, but their contracts are separate:

| artifact | schema |
|---|---|
| request | `mantra.experimental-design-request/v1alpha3` |
| report | `mantra.experimental-design-report/v1alpha2` |
| comparison certificate | `mantra.design-comparison-certificate/v1alpha1` |

The library entry point is `mantra_design::sampling::run_experimental_design`. The CLI is
`mantra design-sampling MODEL EVENTS REQUEST [--threads N] [--output F] [--bundle DIR] [--certificate C]...`,
and its report is that function's report, verbatim. In R it is `mantra_design_sampling()`, which runs
the same command in process.

## The information is declared, never "the FIM"

`information.operator` names what `G` is. Every operator is a sum over independent subjects. A
design's information is `G = sum_g n_g M_g` over its groups, where `M_g` is a group's mean per-subject
information. A plan whose subjects are coupled (group-level random effects) is refused.

* **`laplace_expected`** (the default): the exact Laplace expected information, by Monte Carlo.
  - Each virtual subject's random effects and residuals are drawn from the model at the local point,
    on keyed streams.
  - The residual draws are keyed by template record, so the draws are common to every candidate
    design. The search's criterion is therefore a sample-average approximation.
  - Each draw's score and Hessian come from the exact implicit-function closure of the Laplace
    objective.
  - `form` declares what the criterion reads:
    - `score_outer_product` (default): `E[s s^T]`;
    - `expected_observed_hessian`: `E[H]`;
    - `sandwich`: `H S^-1 H`.

    All three are reported with their Monte Carlo standard errors.
  - A draw whose mode search fails or stops short makes the evaluation not evaluable. It is never
    averaged away.
  - `fresh_draws` re-evaluates the selected design on independent draws; the difference estimates the
    approximation's optimism.
* **`laplace_expected_under_declared_limits`** (issue #51): the same operator for records an assay
  reports only above a sample's declared `lloq`. The expected fraction below the limit and the loss
  against every value reported are in the report's `reporting_limits`
  ([`observation-limits.md`](observation-limits.md)).
* **`adaptive_gauss_hermite_expected_under_declared_limits`** (issue #51): the same expectation with
  each virtual subject's marginal likelihood by quadrature at a declared `nodes_per_dimension`.
  Under a limit the Laplace scores can have a mean, and a search is drawn to the designs where their
  outer product overstates the information; `reporting_limits.score_shifts` measures it
  ([observation-limits.md](observation-limits.md), "What it approximates").
* **`first_order_fisher_rao`** (`full` or `block_diagonal`, named separately): the Fisher information
  of the Gaussian law the first-order linearization gives the observations,
  `N(f(theta, 0), J Omega J^T + diag Var(y))`, over the fixed effects, residual scales and the
  log-Cholesky coordinates of Omega.
  - `block_diagonal` zeroes the fixed-variance cross block and drops `dV/dtheta` from the
    fixed-effect block. This is PopED's reduced FIM and PFIM's population FIM.
  - It is deterministic, and it serves as comparator, warm start, Hessian model and the object of the
    PopED/PFIM comparison.
  - It is a reusable `mantra-information` operator (`first_order_marginal.rs`), shared with
    `mantra-screening`'s law.
* **`individual_expected_fim_at_eta_zero`**: #45's object, over the fixed effects only. It does not
  marginalize the random effects.

`information.comparators` evaluates the same criterion on other operators at the baseline, selected
and reference designs. A design's derivative in time is exact for the FO and eta-zero operators: the
engine's observation-rate plan seeds a dual number through the information formula. For the Laplace
operator it is a declared central difference on common draws.

## Parameters and criteria

* **`parameters.chart`**: `operator` (log and log-Cholesky coordinates) or `natural`.
  - In the natural chart the information is `J^-T G J^-1`.
  - An A-criterion weight is a matrix on the inverse information, so it transforms dually; a weight
    that is not transformed moves the A-optimum.
* **`parameters.treatment`**: the full information, a principal block (the nuisance coordinates
  known), or the Schur complement (the nuisance estimated).
* **`criterion`**:
  - **D**: `ln det`.
  - **A**: `-tr(W G^-1)`, with `W` declared positive semidefinite in the criterion chart.
  - **c**: `-c^T G^-1 c`. The contrast is explicit, a parameter, or the gradient of a #64 derived
    metric (for example an AUC) at the local point, with its provenance.
  - **Ds**: D after the Schur complement.
  - **Compound**: `sum_k lambda_k ln Eff_k`. Each component's efficiency is against the baseline, its
    own optimum or a declared value, and every component is kept.
* **`singularity`**: `non_evaluable` (default: a reciprocal condition number below the floor is
  counted and reported, never `-inf`), `ridge`, or `pseudo_inverse` (with its rank). Each is named on
  every value it touches.

## Uncertainty about the parameters

`uncertainty` is `local`, `bayesian` or `robust`, over worlds. A world source is one of:
* finite scenarios;
* a tensor Gauss-Hermite rule on a normal prior over chart coordinates;
* a versioned draw set (for example a #24 uncertainty report's draws).

The rules:
* **Bayesian**: the expected utility `E[Phi]`, or, named as a different formulation, the criterion of
  the expected information `Phi(E[G])`.
* **Robust**: minimax efficiency against each world's reference optimum (computed by the same search
  and stored with its design, or declared), or CVaR of the worst `alpha` weight share with a
  fractional boundary weight.

Weights must sum to one and are never renormalized. A world that cannot be evaluated makes the
aggregate not evaluable.

Minimax and CVaR are not smooth where the worst world changes. The search climbs a surrogate: a soft
minimum, or a softplus-smoothed tail in the Rockafellar-Uryasev form. Its bound below the exact rule
is stated, and the report's value is the exact rule.

## The design space

`design.groups[]` are elementary designs. Each has template subjects, a size, and samples with roles:
* `fixed`: the sample stays;
* `movable`: the sample moves;
* `optional`: the sample moves and may be left out. That is a discrete decision, never inferred from
  a missing value.

Samples have open windows: one, or a disjoint union searched as branches. Consecutive samples keep a
strict minimum spacing. Sample counts, costs and a budget are hard constraints. A sample on another
record's time needs a declared order (`tie_orders`). A clinical grid makes the exact times a discrete
search around the continuous optimum.

Every branch (the optional samples taken, the window of each multi-window sample) is searched by
`rtr_core` on a product chart:
* an ordered simplex on each run of movable samples between fixed ones;
* a windowed sequential-logit chart where a window is tighter than its run;
* a probability simplex for the allocation.

Each chart's exact Jacobian and curvature are applied. Because windows and the horizon are open, a
design pressing a constraint is a **supremum**: approached and reported as active and pressing, never
attained.

**Allocation**: `design.allocation` searches the relaxed weights `w_g = n_g / N`, floored by minimum
group sizes and jointly with the times. The exact allocation is:
1. a named rounding (efficient rounding or largest remainder);
2. an exchange search moving one subject at a time;
3. every integer allocation enumerated where there are few.

Every candidate is re-checked for feasibility and re-evaluated. The report keeps the relaxed bound,
the gap, the rounding, the exchange path and every tie.

The exact design is materialized as the event document a study would run: resized groups get cloned
subjects, and every record's lineage is kept. That document is compiled before it is reported.

## Search and its evidence

The evidence of a global optimum is several things together:
* agreement across starts (the baseline, its projection into a branch, the chart centre, keyed random
  starts), every start reported with its trace;
* a grid and a Euclidean comparator on the same criterion (`comparators.retain_grid` keeps every
  grid candidate with its criterion or the reason it has none, `GridComparison::grid`, which
  `mantra plot surface` draws over two searched times, issue #372);
* declared references (`analytical`, `poped`, `pfim`), each re-evaluated by mantra with the gap to its
  declared value.

A kept grid can also be kept at several doses (issue #429): `comparators.dose_axis` declares the
amounts and their unit (`{"amounts": [50, 100, 200], "unit": "mg"}`). Each amount sets every dose
record of the design groups' template subjects to that amount and reruns the design at it, without
its dose axis or simulation-estimation; `GridComparison::dose_grid` keeps each dose's grid, or the
reason it has none. `mantra plot surface REPORT --x dose --y SAMPLE --hold ...` draws the criterion
over dose and one searched time. The dose axis is a design input, never a decision or a model
parameter: the selected design, the references and every other result stay those of the template's
own doses. It is refused by name, before any design runs, without `retain_grid`, in another unit than
the template's amounts (never converted), with amounts that are not positive and strictly
increasing, or over a template dose given by rate or with no amount.

None of this is a proof.

The trust region's Hessian model is a gradient difference, the FO criterion's (a named model for the
Laplace search, never the reported curvature), or the identity. A start that ends infeasible is never
a branch's best.

## Simulation-estimation

`simulation_estimation` simulates keyed replicates for the baseline, rounded, selected and reference
designs on common random numbers: the same random effects per subject id and the same residual per
record. It fits each replicate with the default `Rtr` from a displaced start.

* **Denominators.** Every replicate stays in its denominator: simulation failures, fit errors,
  non-converged fits, failed covariances and boundary or runaway fits.
* **Recovery**, on each parameter's chart coordinate:
  - bias conditional and unconditional on convergence, and RMSE;
  - the empirical SD against **each operator's** predicted SE;
  - Wald coverage with its Monte Carlo error;
  - the fits' own SEs.
* **Gains.** Per design, the gain over the baseline each operator predicted
  (`ln det` of the inverse information's block) against the gain the replicates realized.
* **`truth`** simulates away from the design's local point (a misspecified design point). Its
  `structure` (issue #383) declares a data-generating package other than the analysis model, such
  as a maturation function the analysis declares wrongly. It must have the analysis model's
  parameters (id, role, domain), random-effect blocks and endpoints, or it is refused by name. The
  replicates are simulated from it, and every fit is still of the analysis model. Recovery is
  measured against the shared parameters' generating values, which under a misspecified structure
  are not the analysis model's pseudo-true values.
* **`timing`** takes each sample at a keyed perturbed time (execution error), which the fit is given.
* **`generating_prior`** (issue #383) draws each replicate's truth from a proper population prior,
  on the stream keyed `(seed, replicate, "population_prior", factor)`, so a replicate has the same
  truth in every design. Coordinates the prior does not cover stay at `truth` or the local point.
  Each replicate records its truth, and bias, RMSE, coverage and the empirical covariance are of
  the errors against it. That is averaged over the generating distribution, never a fixed-truth
  property. An improper or undrawable generating prior is refused before any replicate.

## Under an analysis prior

`analysis_prior` (issue #383, `docs/population-priors.md`) declares the population prior the study's
analysis will read. It is distinct from the generating distribution (`worlds` and
`simulation_estimation.generating_prior`); declaring the same document for both is the declaration
that they are equal. Absent, nothing changes and nothing is reported.

* **The criterion** reads the approximate posterior precision $Q = I_L + P_A$: the operator's
  likelihood information plus the prior's exact Hessian of $-\ln\pi$ at each world's point
  (`mantra_fit::population_prior::population_prior_theta_hessian`, in the measure each factor
  declares, with no Jacobian: the MAP convention). Both are in the operator's coordinates, and the sum is
  formed **before** any nuisance is eliminated. A Schur complement or a c-criterion is taken of
  $Q$, so a prior correlation between interest and nuisance reaches the result, as it must. The criterion of the
  expected information adds the weighted mean of the worlds' $P_A$ to the averaged information. No
  design moves $P_A$, so the time and allocation derivatives are those of the likelihood part.
* **Names.** Each world reports `information` (the likelihood's alone) and
  `approximate_posterior_precision` ($Q$). The predicted standard errors simest compares against are
  named `approximate_posterior_precision(<operator>)`. $Q$ is never called expected likelihood
  information.
* **Indefinite curvature.** A world where $P_A$ is not positive semidefinite (eigenvalue below
  $-10^{-10}$ of the largest magnitude), for example a natural-measure normal on a log-charted
  parameter below half its mean, is not evaluable there, and says why. It is never ridged into an
  information.
* **Refusals.** The eta-zero FIM conditions on the random effects and carries the fixed effects
  only, so it refuses a prior by name. So does any operator that lacks a coordinate the prior curves.
* **Diagnostics** (`analysis_prior` in the report): the digest and each world's $P_A$; at the
  baseline and the selected design, the criterion of $I_L$ alone beside that of $Q$, and at each
  world the information share of `docs/population-priors.md` section 6, with this design's subjects
  as its reference design. A direction whose share exceeds one half is held by the prior more than
  the design's data identify it. A proper prior gives a rank-deficient likelihood a finite
  posterior precision without making the data identify those directions.
* **Simulation-estimation** fits each replicate under the analysis prior. The estimate is the MAP
  of `map(LaplaceContinuous)`, and `fit_se` is `posterior_local`'s, never the likelihood block
  relabelled (`inference`, `analysis_prior_digest`). Coverage of those intervals at a fixed truth is
  a frequentist property of a local posterior interval. A shrinkage prior, which reports no point,
  is refused before any replicate.

* **Structural redundancy.** Under an analysis prior, some pairs of estimated fixed effects enter
  every template subject's individual parameters identically
  (`population_prior::structural_redundancies`, `docs/population-priors.md` section 17). Examples
  are two exponents on one predictor, a product `CL * CL2`, or a target-population shift when every
  subject is in the target population. The data identify only their sum.
  - If no curved factor of the prior restricts either coefficient (none, or only a flat one),
    nothing identifies the split, and the pair is refused by name.
  - If one is restricted, the split is the prior's by declaration, and the pair is evaluated. An
    example is an established relationship's prior beside a skeptical deviation, or an external
    typical value beside a shift. The pair is listed in the analysis prior's `prior_split`, with
    the coefficients that restrict it, so that what the precision says about either alone is never
    read as the data's.
* **A posterior decision** (`simulation_estimation.decision`, needs `analysis_prior`) acts on a
  replicate where $P(|h - h_0| > \Delta \mid y) > q$. Its target $h$ is a function of the fixed
  effects:
  - `coordinate`: one fixed-effect chart coordinate;
  - `parameter_contrast`: $\ln(p(\text{profile}) / p(\text{reference}))$ of an individual
    parameter at zero random effects at two declared covariate profiles. A profile value outside
    the template subjects' range is listed in `extrapolated`;
  - `metric_contrast`: the log ratio of a typical-subject derived metric (an AUC or a Cmax under
    each subject's regimen) of two template subjects.

  The probability is read from the local Gaussian at the replicate's MAP with `posterior_local`'s
  fixed-effect block. That is the Gaussian's marginal, named `LOCAL_GAUSSIAN_APPROXIMATION` and
  never called a sampled posterior. It is drawn `draws` times (at least 100) on streams keyed by
  seed, run, replicate, decision id and draw, so results are bitwise thread-invariant. A draw whose
  target cannot be evaluated is an unknown, never dropped: the probability is the interval it
  leaves. Each replicate's outcome is one of:
  - `act`;
  - `no_act`;
  - `unresolved`, where the interval widened by `DECISION_RESOLUTION_MCSE` (2) Monte Carlo
    standard errors holds $q$;
  - `no_posterior`, where the fit did not converge, or `posterior_local` failed or is not qualified.
    A covariance read through a ridge is no posterior.

  All four stay in the unconditional denominator. Each replicate also records $h$ at its own truth
  and whether $|h - h_0| > \Delta$ there.

  Rates are named by the truth, with Clopper-Pearson 95% intervals:
  - under a fixed truth, `power` where the truth's condition holds and `false_action_rate` where it
    does not;
  - under a generating prior, `assurance` (P(act)), `false_action_probability` (P(act and not the
    condition)) and `correct_decision_probability`.
* **A fixed-design posterior study** (`simulation_estimation.posterior_sampling`, a
  `PosteriorSamplingPolicy`, needs `analysis_prior`) samples each replicate's posterior under the
  analysis prior (`BayesianJointContinuous`, `docs/posterior-sampling.md`) with the sampler that
  `simulation_estimation.posterior_sampler` declares: `nuts` or `metropolis-gibbs`. The sampler is
  required with the rules and never defaulted, and each reads only its own settings (`nuts` or
  `metropolis_gibbs`), the other's refused by name. The study's summary and the decision's
  approximation name the sampler. The seed is derived from the declared seed, the run, the
  replicate and the sampler, so a replicate's chains are its own at every thread count, and the
  two samplers never share a stream. The sampler's target is built once before any replicate, so a prior that
  leaves a coordinate without a density is refused by name and not once per replicate. Each
  replicate's `posterior_sample` ledger records:
  - the sample's qualification and its reasons;
  - the largest R-hat, the smallest bulk and tail ESS and the largest MCSE of a coordinate's mean;
  - divergences, failed transitions, saturations and retained draws;
  - the sampler's error.

  The design's `posterior_study` counts qualified, not qualified and failed samples over the
  requested replicates. A declared decision then reads the qualified sample's draws, not the local
  Gaussian. Its `approximation` names `SAMPLED_POSTERIOR_APPROXIMATION`, a draw's target is read
  from its fixed-effect coordinates by label, and the Monte Carlo error is the exceedance
  indicator's MCSE over the chains. A sample that is not qualified, or a sampler that failed, is
  `no_posterior` and stays in the denominator. A search over designs by a sampled utility is not
  offered: these studies are the reliability check that would come first (Milestone 3).
* **A likelihood the prior rescues.** Where the replicates' likelihood metric factors at no ridge
  (a covariate coefficient the template's covariates do not inform), each replicate's
  `posterior_local` still stands, and the likelihood's covariance is named unavailable
  (`docs/population-priors.md` section 12).

Not here: a sampled posterior utility, a Bayes factor, expected information gain, robust or dynamic
borrowing. Each needs its own provider (#383 Milestone 3).

## Run bundle

`--bundle DIR` writes a hash-verified run bundle containing:
* the request and the report (with every seed, version, failure count and simulation-estimation
  replicate);
* the selected event document;
* the event document of every exact design the report evaluates (`design.<label>.events.json`);
* each `--certificate`, checked against its type.

## Evidence

* [`validation/design_information`](../validation/design_information/README.md): the operators
  against a sympy oracle, and the exact information of a linear mixed model.
* [`validation/design_criteria`](../validation/design_criteria/README.md): criteria, treatments,
  charts and singularity.
* [`validation/design_constraints`](../validation/design_constraints/README.md): the design space.
* [`validation/design_allocation`](../validation/design_allocation/README.md): allocation and the
  equivalence theorem.
* [`validation/design_worlds`](../validation/design_worlds/README.md): the Bayesian, robust and
  compound rules.
* [`validation/design_comparison`](../validation/design_comparison/README.md): PopED and PFIM (on
  demand).
* [`validation/design_simest`](../validation/design_simest/README.md): simulation-estimation
  scenarios (smoke every commit, full on demand).
* [`validation/design_sampling`](../validation/design_sampling/README.md): the #45 slice on the
  v1alpha2 contract, with an independent generator.
