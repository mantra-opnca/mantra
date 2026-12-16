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
| request | `mantra.experimental-design-request/v1alpha2` |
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
* **`truth`** simulates away from the design's local point (a misspecified design point).
* **`timing`** takes each sample at a keyed perturbed time (execution error), which the fit is given.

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
