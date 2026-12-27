# Decision analysis (issue #66)

`mantra design MODEL EVENTS REQUEST` chooses an intervention — dose amount, interval, lag, or a
banded dosing policy — against declared exposure/response criteria. It is a downstream layer over
the derived-metric substrate (issues #64 and #255, `docs/derived-metrics.md`).

## The contract: choose a decision, do not refit the model

Four artifacts stay separate:

1. the scientific model (`mantra.model-package/v1alpha5`, compiled to an `ExecutableModelPlan`);
2. the **scenario template**: an ordinary canonical event document (subjects, covariates, dose
   tags, dose records);
3. the **decision request** (`mantra.decision-request/v1alpha1`): decision variables and their
   bindings, criteria, population treatment, strategy;
4. the runtime policy and the **decision report** (`mantra.decision-report/v1alpha1`).

A decision is *applied to an event scenario*. It is never inserted into the model's parameters,
`Omega` or the population likelihood, and it is not a random effect (an eta is a latent deviation
with a population distribution; a decision is chosen). The model hash in the report never depends
on the request. Each candidate is materialised into an ordinary event document, validated by the
existing `mantra-data` rules, and fingerprinted (`scenario_fingerprint`).

## Comparing dose routes

The route of a dose is a property of the event, so a model that declares a dose-route set
(`docs/model-ir.md`, "Dose routes") serves intravenous and extravascular scenarios alike, and
comparing routes is comparing two event scenarios on one model. A route is deliberately not a
decision kind: it is categorical, so it has no derivative, unlike the continuous `event_amount`,
`event_time`, `event_lag` and `dose_interval` fields whose decision gradients the sensitivity
stage computes. Write one scenario template per route and compare the reports (the scenario
fingerprint differs, the model hash does not). A route the model does not declare is an explicit
evaluation error for that scenario, never a silent coercion to a declared route.

## What is implemented (stages 1-6 and the band-DP extension)

* Decision kinds: `event_amount`, `event_time`, `event_lag`, `dose_interval` with **discrete**
  domains. A discrete choice is never relaxed and rounded.
* Selectors by stable semantics — `dose_tag`, `subjects`, `all_doses` — never by array position;
  a selector matching nothing is an error; two decisions binding the same field of a record are an
  error. Source-row lineage is reported per candidate.
* `bands`: an `ordered_bands` policy — one value per band of a declared numeric covariate.
* Criteria: `target_loss` (absolute/relative/log-ratio error; `rmse`, mean squared, mean absolute),
  `metric_summary` (mean/median/min/max), `attainment` (the fraction of realisations for which
  *every* listed condition holds — a joint rate is evaluated per realisation, never inferred from
  marginals). Roles: `objective`, `hard_constraint`, `soft_constraint` (explicit penalty weight and
  scale), `report`. Combination: `constrained_objective`, `weighted`, `lexicographic`. `pareto` (stage 6, below).
* Issue #255 outputs are reduced explicitly: `indicator_rate` (a responder rate; failed, non-ok and
  unknown realisations count as not holding, as for `attainment`), `expected_count`,
  `zero_event_probability`, `count_quantile`, `event_probability { time }` (not evaluable where
  censoring leaves it undecided, never dropped) and `restricted_mean_event_time` (a non-event
  contributes its follow-up). `target_loss`, `metric_summary` and `attainment` read only real-valued
  outputs, so a mean of event times is refused by name. A criterion's metric may declare derived
  `series` and the `metric_series` a #64 primitive reduces. These rates and counts are piecewise
  constant: `--sensitivities` reports them `non_differentiable` and `optimize` stops at its start
  with `reason: not_differentiable` (unconverged, named), while enumeration and scans search them. `metric_summary` of `probability_of_condition`,
  `excess_integral` or `restricted_event_free_time` carries an exact gradient.
* A criterion's metric may take a composite-score target (issue #422, `docs/composite-scores.md`):
  under `observed_outcome` a criterion reduces realised scores, `E[L(T)]`, never the loss of the
  expected score; `metric_summary` of `probability_of_condition` is the exact tail of the score's
  law, and `indicator_rate` of a `condition_at_time` on expected scores is a different number,
  the rate of subjects whose expected score clears the threshold. Decision gradients are refused by
  name for a composite target; enumeration and scans search it.
* Every metric is a #64 primitive on the candidate's own scenario; criteria sharing a trajectory
  share one evaluation. Population reduction is applied to per-realisation errors — never to a
  mean curve. Failed and not-ok realisations stay in the denominators; a loss or summary that
  would silently drop them makes the candidate `failed` with the reason. Each criterion names its
  first 50 not-ok realisations in `not_ok_realisations` (issue #420): subject, draws, world, the
  metric, its status and its own error estimate against its tolerance, or why the statistic cannot
  read an `ok` value (a log-ratio loss at zero), so they can be found and rerun alone.
* Infeasibility is an explicit result: least-infeasible candidates and every constraint's value,
  margin and satisfaction. `tightest_constraint` names the smallest relative margin (a discrete
  grid rarely lands exactly on a bound); `active_constraints` lists margins within 1e-6.
* Strategies: `enumerate` (Cartesian product, `max_candidates` guard, never truncates);
  `enumerate` with `separable` (per-band argmin from one pass per value, valid only for a single
  additive `target_loss` objective); `ordered_band_dp` (exact dynamic programming over contiguous
  bands for cutpoints and values, minimum group size, optional monotone doses; a request that is
  not an additive per-subject loss is rejected, or — with `fallback_max_candidates` — searched by
  brute force through the full evaluator).

## Decision sensitivities (stage 3)

`mantra design MODEL EVENTS REQUEST --sensitivities [--point POINT.json]` reports, instead of a
search, the gradient of every criterion with respect to the **decision coordinates** at a point
(`mantra.decision-sensitivity-report/v1alpha1`), with a differentiability certificate.

* Coordinates are analysis-only: `[model; latent; decision]` where the compiled model consumes only
  the first two. The model hash never changes; each bound dose field carries the explicit chain-rule
  gradient from the coordinates into a `DecisionSeedLayout`, and the kernels' own event-boundary
  machinery (issue #99) propagates it - a moved bolus time contributes a jump term, a moved infusion
  its constant forcing derivative, a moved nominal time the total-derivative correction
  `(f- - f+) t'`. No kernel formula is duplicated in `mantra-design`.
* Decision kinds: `event_amount`, `event_time`, `event_lag`, `dose_interval`, `infusion_rate`,
  `infusion_duration` with continuous or discrete domains, per-band values, or a typed covariate
  `policy` (`linear`: `a + b (x - ref)`; `power`: `c (x/ref)^e`) whose two coefficients are the
  coordinates.
* Amount/rate/duration consistency: an amount decision on a record with rate and duration keeps the
  duration and derives the rate; a rate decision on a record with amount and duration drops the
  amount (`rate x duration`); a duration decision keeps the amount (or, for a rate-only record, the
  rate). One field is decided; the others are derived, never independently free.
* Metric gradients: `integral`/`time_weighted_average` (adaptive quadrature of each gradient
  component plus the Dirac mass of a moving jump), `value_at_time`, unique interior/edge
  `maximum`/`minimum` (envelope theorem), transversal `first_crossing` (implicit function theorem),
  `duration_above`/`duration_below` (each crossing of the threshold moves the region boundary by
  its own implicit-function time gradient; a jump across a moving event moves with that event), and
  the time of an interior stationary extremum (`-(d(dy/dt)/d delta)/(d2y/dt2)` from a degree-4
  interpolant whose spacing is halved until successive estimates agree).
  Sampled trajectories support trapezoid integrals, sample extrema, `value_at_time`, linear
  crossings and linearly interpolated durations.
* Certificate: ties, plateaus, tangential crossings, an extremum or crossing on a decision-moved
  event, a moving jump on a window edge, a time of extremum that sits on an event or window edge or
  on a flat curvature, a sampled extremum time, a crossing on a window edge or a run of samples on
  the threshold, an indicator-based attainment rate, a near-collision of events (`sensitivity.event_order_margin`),
  and any metric whose gradient quadrature does not converge are `non_differentiable` with a
  reason. Nothing is smoothed and no branch of a tie is chosen.
* Criterion gradients apply the declared statistic's chain rule to each realisation
  (`E[loss(metric_i)]`); `median`/`minimum`/`maximum` summaries need a strict, tie-free order.

Evidence: `validation/decision_sensitivity/README.md` (closed-form reference to 1e-8, refusals) and the
engine tests `decision_sensitivity*.rs` (finite differences of the event document on every kernel).
Absorption-model `mammillary_linear` dosing (first-order, zero-order, parallel and both sequential
models) is decision-seeded: event-supplied amount, rate, duration and lag carry their seeds into the
dose history, and a moved dose time enters as an extra lag. The response is continuous at each lag
and zero-order phase end but a moved dose's sensitivity jumps there, so those times are quadrature
cuts and reads at one are taken as one-sided limits. An event-scoped (state-dependent) absorption
source has no known phase times and is refused.
An `observed_outcome` (residual-noise) trajectory is differentiated pathwise: the keyed standard-
normal draws are held fixed, so a sample moves with its prediction by `dy/d prediction` (`1` for
additive error, `1 + sigma z` for proportional and combined, the power/SD-additive noise-scale terms,
`y/p` for lognormal) and the decision reaches it through the prediction's own gradient. This is the
gradient of the realisation, at that draw; the population expectation is the mean over draws. A
discrete or rejection-sampled family (Poisson, Bernoulli, library distributions) has no pathwise
derivative, and reporting-limit censoring makes the retained sample set piecewise in the decision
(a pathwise derivative would miss the boundary mass): both are explicit refusals.
Decisions bind into a **periodic regimen** through the `regimen_action {index}` and
`regimen_period` selectors (a regimen replaces the scenario's dosing, so there is no dose record to
select): `event_amount`, `event_time` (the action's offset), `event_lag`, `infusion_rate` and
`infusion_duration` write a field of one cycle action, and `dose_interval` writes the period. It is
one value for the whole population (no `bands`, no `policy`), every metric of the request must
declare a regimen, and a decided action index a regimen does not have is refused when the request
is built. Metrics are read in the analysed cycle's frame, so the earlier cycles' doses move by
`(k - analysed) x` the period's gradient while the analysed cycle's actions move only by their own;
the analysed window is fixed, not tied to the period. Under `periodic_convergence` the gradient is
not taken on trust from the state-converged cycle: state convergence does not imply gradient
convergence (a sensitivity carries a `k exp(-k t)` factor the state does not), so each metric's
gradient is taken from the first cycle whose gradient agrees with the previous cycle's under the
burn-in's own scaled tolerances, and is refused when none does by `maximum_cycles`. `fixed_cycles`
differentiates exactly that finite scenario. A near-collision inside the regimen disables every
subject's gradient (reported under the subject `regimen`), and a time-varying series covariate
(not translation invariant) is refused.
A `Transit`-dosed `generic_ode` (issue #93) is decision-seeded too: every dose (bolus or
extravascular) appends to the input-rate history, and the decision tangent of the resulting forcing,
`(dA/A) r - dtau rho` with `rho = r ((n - 1)/e - ktr)` at elapsed time `e`, is a time-varying term
inside the tangent columns' own right-hand side. Its time derivative is bounded only for shape
`n >= 2` (unbounded for `n < 2`, a jump at `n = 1`), so a decision that moves a dose time or lag
through a smaller shape is refused; an amount decision needs no time derivative and is exact at
any shape. There is no finite infusion into transit dosing to differentiate: the engine itself has
no continuous-infusion input there (#93), for values as for gradients.
`integration_method: ode_output_integral` changes the quadrature of an integral's *value* only (diffsol's
own output integration on a `generic_ode` kernel); the decision gradient of the same integral is the
adaptive quadrature of each gradient component, so a decision-seeded request reports the value of the
unseeded run (the value run strips the seeds and is bitwise the unseeded value) with that gradient.
Still refused, each with a typed reason and never approximated: ties, plateaus, tangential
crossings and indicator (attainment) rates; a read, extremum, or **sample** sitting on an event a
decision moves (a sample there reads the state before or after the event depending on where the
moved event lands, so the sampled value is not continuous in the decision); a near-collision of
events; the time of a boundary extremum and of a sampled-schedule extremum; the zero-order-elimination
AUC (its dose-dependent depletion kink stops the gradient quadrature converging); a censored
`observed_outcome` and a discrete residual family; a moved transit-dose time or lag below shape 2; a
periodic regimen with a series covariate, a near-collision inside the regimen, or a gradient that is
never periodic; and a generic_ode with series-backed covariates. The sampled `linear_up_log_down`
integral is differentiated with the exact partials of its log mean.

## Geometry-aware optimization and the scan comparator (stage 4)

`strategy: {"kind": "optimize", ...}` optimizes **continuous** decisions (a discrete decision is an
explicit rejection until the mixed search of stage 6).

* Manifold: a product of a bounded (logit) chart per continuous coordinate - one per band for a
  banded decision - and a real chart per covariate-policy coefficient. A retraction is the chart's
  own `from_coordinates`, so every iterate is inside the declared domain. A policy's *resolved event
  value* must stay inside the decision's domain: a trial that leaves it is rejected.
* Solver: `mantra-fit::rtr_core` - the population fitter's own tCG, agreement ratio, radius rule
  and plateau rule stated over any objective on a product manifold (real, log-positive and
  bounded factors, whose diagonal charts have exact curvature; other factors are rejected). The
  population fitter is unchanged.
* Metric, named by construction (`metric.kind`): `euclidean_chart` (`G = I` in the chart),
  `target_jacobian_pullback` (`E[J_m^T W J_m] + ridge`, one row per realisation, `W = 1/scale^2`) and
  `objective_gauss_newton` (the PSD Gauss-Newton curvature of the least-squares loss). None is "the
  FIM": these are decision-space metrics and record their scaling and ridge.
* Hessian model (`hessian`): `gauss_newton` (a named approximation; a criterion without one falls
  back to the metric, and the report says so) or `finite_difference_of_gradient` (exact Newton).
* Objective: `constrained_objective` and `weighted` (objectives with their declared sign, weight and
  scale, plus soft penalties). A hard constraint is a **trial-acceptance condition**, never a hidden
  penalty: an infeasible or non-evaluable trial is rejected and the radius shrinks; the start must be
  feasible. A criterion without a certified gradient stops the run with `not_differentiable`.
* Report (`optimization`): per start, the trace (radius, `rho`, subproblem, notes), the reason, the
  final point re-evaluated by the ordinary value-only candidate evaluator (`recheck_cost`), the domain
  bounds the final point sits on with the natural-gradient KKT sign, hard constraints within 1e-6 of
  their bound, and whether the run was constraint-limited.
* `strategy: {"kind": "scan", "points_per_axis": n}` is a tensor grid of the continuous box through
  the same candidate evaluator, and `optimize.verify_scan` checks the optimum against one. This is the
  decision-space comparator, not issue #65's general surface.
* `strategy: {"kind": "scan", "scrambled_sobol": {"log2_points": m, "seed": s}}` (issue #65, stage 5) scans the
  continuous box with the Owen-scrambled Sobol' generator `mantra-explore` ships, `2^m` points per discrete
  assignment, evaluated in parallel and collected by stable candidate index, so a report does not depend on the
  thread count. It reuses only the point generator and the indexed-point scheduling pattern: the points are
  decision-vector coordinates assembled by this crate's own `assemble`, and nothing from `mantra-explore`'s
  parameter-space request or report types enters a decision (a decision still never becomes a model parameter).
  A scan names exactly one of `points_per_axis` and `scrambled_sobol`; at most 20 continuous coordinates.
* `declare_grid: true` on a `points_per_axis` scan (issue #372) writes `DecisionReport::grid` as an
  `enumerate` request's does: the discrete decisions' slots (the scan's outer product), then each
  continuous slot at its nodes, endpoints included, row-major with the last axis fastest, each node
  the scan's own value to the bit. A Sobol' scan refuses it by name (its points are not a grid); a
  covariate policy's coefficients never appear, since a scan refuses them for want of a box.

Evidence: `validation/decision_optimize/README.md`.

## Uncertainty-aware decisions (stage 5)

Aleatory variability and epistemic uncertainty are separate axes. The `population` layer is the
variability: subjects and keyed latent draws, identical in every world and for every candidate
(common random numbers; a candidate id never enters a key), and bitwise thread-count invariant.
`parameter_treatment` declares the epistemic *worlds*:

* `conditional_point_estimate` - one world (default).
* `expected_over_parameter_draws` / `worst_case_over_draws` - the outer draws of a #24 report
  (`mantra design ... --parameter-uncertainty-report R [--allow-unqualified-parameter-uncertainty]`).
  A `parameter_uncertainty` population's variability draws become the inner population of each
  draw. `robustness.tail_fraction` turns the worst case into a CVaR (mean of the worst
  `ceil(f n)` draws).
* `scenario_set` - structural alternatives (`--scenario ID=MODEL.json`, weights and
  `scenario_rule` weighted_mean / minimax declared in `robustness`).

A criterion is reduced within a world (`E[loss(metric_i)]` as before) and the per-world values
are aggregated; "worse" is the criterion's own direction, so a hard constraint under a worst-case
treatment must hold in the worst world. `by_world` lists every world's value, weight and whether it
entered the aggregate. A world that failed (a draw the provider could not evaluate) stays in the
denominator and makes the criterion not evaluable - never dropped. Inputs the treatment does not
use are an error. The separable and DP strategies need exactly one world.

`robustness.reoptimize_per_world` re-runs the request's strategy (`enumerate`, `optimize`, `scan`)
separately in every world and reports the optimizer's uncertainty: selection frequencies (discrete),
the weighted distribution of each selected coordinate (continuous), the regret of the main selection
in each world, and how often it violates a hard constraint. That empirical spread is the uncertainty
of the optimizer for every decision kind.

`robustness.decision_covariance` adds an implicit-function (delta) covariance where one is valid: at
the **fitted-point** optimum (the request's own plan, found by the same `optimize` strategy) it
solves `g(z*, theta) = 0` for `z*`, so `dz*/dtheta = -H^-1 dg/dtheta` and
`Sigma_z = J Sigma_theta J^T`. `g` is the optimizer's natural-coordinate combined-cost gradient,
`H` its central difference in the decision and `dg/dtheta` its central difference under a perturbed
fixed-effect coordinate (step 1e-3 in each coordinate's own chart); `Sigma_theta` is the covariance
of the draws' fixed-effect coordinates about their weighted mean (divisor = number of draws), with
omega and the residual scales held at the fitted point. It is **refused, with the reasons and no
matrix**, for a discrete decision or tablet grid, a non-`optimize` strategy, a lexicographic or
Pareto combination, fitted cutpoints, a treatment without parameter draws, any failed draw (which
stays in the denominator rather than being dropped), an optimum that did not converge, a decision
bound or constraint active at the optimum, tied optima among the starts, a criterion that is not
differentiable at (or near) the optimum, and a decision Hessian that is not positive definite or is
more ill-conditioned than 1e10. Evidence: `validation/decision_uncertainty/README.md` section B2
(MANTRA's `J` and variance against a reference that differentiates the closed-form AUC written
independently, and the delta SD against the empirical SD of the re-optimized optima).

Under an epistemic treatment the decision gradient is the aggregate's gradient (the weighted mean of
the members' gradients; a worst-case tie is `non_differentiable`), and the Gauss-Newton curvature
and pullback metric use the realisation rows of all worlds pooled - a named approximation.

Evidence: `validation/decision_uncertainty/README.md`.

## Multi-objective and mixed decisions (stage 6)

* `combination: pareto` returns the **non-dominated set** of the feasible candidates over the
  declared objectives (direction folded in; exact ties stay on the front) instead of a winner:
  `selection.status = pareto_front`, `selection.front`, and a `pareto` block with every dominated
  candidate's dominator count. Infeasible and failed candidates are excluded from the comparison but
  stay in `candidates`. At least two objectives; soft constraints are rejected (their penalty would
  need an undeclared allocation); searched by `enumerate` or `scan`, or approximated over continuous
  decisions by `pareto_optimize` (next section). `optimize` does not trace a front and says so.
* `combination: lexicographic` under `optimize` runs the priority levels in order: each level
  minimises its objective subject to the earlier levels' cost plus `tie_tolerance` as a feasibility cap
  (a trial acceptance condition, like a hard constraint). Every non-final objective needs a positive
  `tie_tolerance`. Per-level results are in `optimization.starts[*].levels`.
* **Mixed decisions**: with `optimize` (or `scan`), every discrete decision is an outer branch
  (guarded by `max_branches`) and the continuous ones are optimised inside it. Every branch is
  attempted and reported (`starts[*].branch`); the selection compares the branches' final candidates
  through the ordinary evaluator.
* **Fitted thresholds**: `optimize.fit_cutpoints` makes every admissible cutpoint subset of a banded
  decision an outer branch (`min_group_size`, candidate cutpoints as for `ordered_band_dp`) with the
  band values optimised inside it. For discrete band values, `ordered_band_dp` remains the exact
  method.

Evidence: `validation/decision_multiobjective/README.md`.

## A nondominated archive over continuous decisions (issue #350)

`strategy: pareto_optimize` with `combination: pareto` approximates the front where a decision is
continuous. What it returns is a **nondominated archive**: feasible regimens none of which another
candidate dominates. It is an approximation of the front and certifies nothing about it.

```json
{
  "combination": { "kind": "pareto" },
  "strategy": {
    "kind": "pareto_optimize",
    "algorithm": {
      "kind": "epsilon_constraint",
      "primary_objective": "light",
      "caps_per_objective": 8
    },
    "archive": { "dominance_tolerance": 1e-6, "deduplication_tolerance": 1e-6 },
    "verification": { "seeds": [11, 22, 33], "draws": 500 },
    "selection": { "kind": "no_worse_than_reference", "reference": { "dose": [60.0] } }
  }
}
```

**The traversal.** Each discrete assignment is an outer branch (guarded by `max_branches`); a
discrete value is never rounded to. Inside a branch each objective is first minimized alone. Their
values give every objective's best (*ideal*) and worst (*nadir*) among those optima, and
`caps_per_objective` caps are spaced equally from the ideal, left out, to the nadir. One
subproblem per combination of caps then minimizes `primary_objective` under them, from the
`starts_per_subproblem` best of the declared starts and the single-objective optima. For three or
more objectives the nadir read this way can lie on either side of the front's own. An
objective whose ideal and nadir agree within 100 tolerances of its size (a hard constraint can
decide every objective at once) has no range the solves resolve: it is given no cap and named in
`without_range`, and where no capped objective is left the anchors are the branch's front.

**The solver.** A subproblem is an augmented Lagrangian around the ordinary trust-region core
(`epsilon_constraint_augmented_lagrangian/v1`). `optimize` treats a hard constraint as a test on
each trial, which can stop against a boundary that crosses the descent direction at an angle, short
of the constrained optimum. A solve is `converged` only on its own optimality test at the point it
reports (`certificate`: the excess over a cap, complementarity and stationarity, each under
`tolerance`). It otherwise ends as `budget`, `infeasible`, `not_differentiable` or `failed`, and is
kept with its reason. A hard constraint is held `constraint_margin` inside its bound during a
solve. The archive then tests the bound itself, exactly.

**The archive.** Every solve's last point is an ordinary candidate, scored by the ordinary
evaluator whatever its solve's status. Failed and infeasible candidates stay in `candidates` and in
`counts` and never enter the comparison. Points within `deduplication_tolerance` of an earlier one
(a share of each decision's box) are listed as `duplicates`. A candidate dominates another when, in
units of each objective's range over the feasible candidates, it is worse by no more than
`dominance_tolerance` anywhere, better by more than it somewhere, and better in sum. Every
candidate keeps its raw objective values, and `origins` names the solve it came from.

**Fresh draws.** The search reads one frozen population: `population_digest` covers the model, the
template scenario, the population layer with its seed and the numerics. `verification` scores every
archive member again on independent populations, one per seed; the search's own seed is refused.
Each set reports every member's costs, the hard constraints it violates, the member that dominates
it there and its regret, with failed and infeasible members counted. Nothing is removed from the
archive for it.

**A choice.** `selection` picks one member and reports it apart, in `pareto_search.choice`;
`selection.selected` stays empty. `weights` takes the lowest weighted sum of the objectives scaled
over the archive. `no_worse_than_reference` takes the best on the primary objective among the
members that are exactly no worse than a declared regimen on every objective, and none where no
member qualifies. A penalty that only discourages being worse than a reference (the soft gate of
Tandar et al. 2026) is not offered: it can choose a regimen that is worse on an objective.

**What it does not cover.** A criterion with no gradient (an attained share, a quantile, the time of
a maximum) is named by the solve that met it and never smoothed; use `scan` or `enumerate`. Soft
constraints, a purely discrete request, and a population with no draws under `verification` are
refused by name. No covariate-policy regimen type is added.

`mantra plot decision` draws the archive from the report. Evidence:
`crates/mantra-design/tests/pareto_optimize.rs`, `crates/mantra-fit/tests/pareto_traversal.rs` and
`validation/decision_multiobjective/README.md`.

## A prevalence-weighted virtual population (issue #452)

A decision can be taken over a prevalence-weighted virtual population (VPop) instead of the
request's `population` layer. The VPop comes from `mantra qsp cohort` and `mantra qsp vpop`
(`docs/qsp-vpop.md`). The request names both artifacts by digest in `virtual_population`:
`ledger_sha256` is the SHA-256 of the cohort ledger's bytes, and `vpop_digest` is the SHA-256 of
the VPop report's JSON. The CLI reads them with `mantra design MODEL EVENTS REQUEST --vpop VPOP
--ledger LEDGER`. The library entry points are `run_decision_over_virtual_population` and
`decision_sensitivities_over_virtual_population`.

Each weighted virtual patient (VP) is a point over the package's population parameters. It is
applied to the plan as its fixed coordinates (`ExecutableModelPlan::with_fixed_coordinates`), with
no latent effect, which is the route `qsp simulate --vpop` takes. A realisation is one VP under one
subject of the scenario template. It is keyed by the VP's cohort candidate index, which is the same
in every candidate, so the candidates are compared over the same VPs. A candidate id never enters
a key.

Every criterion is the weighted statistic of its per-VP metrics. With $w_i$ the VP's prevalence
weight, a target loss is $\sum_i w_i \ell(m_i) / \sum_i w_i$, never $\ell$ of a weighted mean. An
attainment or indicator rate is the weight of the VPs that attain over the weight requested. A
metric mean, a count mean and a restricted mean are weighted means, and a zero fraction is a
weighted fraction. A median and a count quantile are the inverse of the weighted empirical
distribution function (`mantra_types::quantile::weighted_inverse_cdf`, type 1 at equal weights).
The report names that definition in `virtual_population.quantile_definition`.

The sums use each weight relative to the largest, $r_i = w_i / \max_j w_j$, named in
`virtual_population.weight_scale` as `relative_to_largest`. At equal weights every $r_i$ is exactly
one, so a mean, a loss and a rate are the unweighted reduction to the bit. A median and a count
quantile are not: the unweighted reduction takes the midpoint median and the type 7 quantile, and a
VPop takes `weighted_inverse_cdf`. A weighted mean agrees with `qsp simulate --vpop --metrics` on
the same protocol to a few units in the last place, because `qsp simulate` sums $w_i$ and the
decision sums $r_i$. A weighted median agrees with it to the bit.

Denominators keep every VP. A VP whose plan cannot be built at its point is failed in every
candidate and keeps its weight. A VP whose metric is not ok is not attaining. A criterion that would
otherwise drop such a VP is not evaluable, and the candidate is `failed` with the reason. The
reason names the failed VPs by candidate index. Each criterion's `denominators.weights` gives the
requested, failed, not-ok and summarised prevalence weight, and each named not-ok realisation
carries its `virtual_patient`.

A decision gradient (`--sensitivities`, and the `optimize` strategy's gradient, Gauss-Newton
curvature and pullback metric) is the weighted sum of the VPs' gradients,
$\sum_i r_i \nabla \ell(m_i) / \sum_i r_i$, with every weight held fixed. A weighted median's
gradient is the gradient of the VP that the weights place at one half. It is `non_differentiable` when another VP ties it.

The report's `virtual_population` block names the estimand `prevalence_weighted_virtual_population`,
the two digests, the VPop's effective sample size and declared floor, the axes, and every VP's
candidate index, weight and point, with a failure where one occurred. The VPop is population
variability. It is never parameter uncertainty and never a posterior predictive.

The following are refused by name before any candidate runs:

- a ledger or VPop whose digest is not the one the request names, or a VPop supplied to a request
  that declares none;
- a request that declares a VPop when no VPop is supplied;
- a VPop whose weighting is `degenerate` or `not_converged`, or whose effective sample size is
  below its declared floor;
- a VPop or ledger drawn on another model;
- a model with random effects;
- a `parameter_treatment` other than `conditional_point_estimate`, including
  `expected_over_parameter_draws`, because the VPop and the epistemic worlds are separate axes with
  no defined composition;
- a `population` other than `typical`;
- an `observed_outcome` trajectory, because residual draws are keyed by subject and draw and every
  VP would read the same noise stream;
- the `separable` enumeration and `ordered_band_dp`, which assume an unweighted per-subject loss;
- a VP axis that is not a fixed coordinate of the plan.

Evidence: `crates/mantra-design/tests/virtual_population.rs`. The tests cover:

- a closed form of the binding toy (`fixtures/reactions/binding.model.json`) for the weighted loss,
  attainment, mean and median, the optimized dose and the gradient;
- agreement with `qsp simulate --vpop --metrics`;
- equal weights reproducing the unweighted report;
- one, two and eight threads;
- a not-ok VP keeping its weight;
- each refusal.

## Explicit rejections

Continuous domains under the exact enumeration strategies, a purely discrete request under
`optimize`/`scan`, `pareto` under `optimize`, `pareto` with soft constraints, any `parameter_treatment` but
`conditional_point_estimate` without supplied draws, a regimen decision with `bands` or `policy`, and a regimen
decision in a request whose metrics do not all declare a regimen.

A candidate that moves event times must not land on another dose/reset without explicit `order`:
that candidate fails, it is never silently reordered.

Evidence: `validation/decision/README.md` (enumeration, multi-target, joint attainment, bands) and
`validation/pediatric_ads/README.md` (the pediatric accurate-dose-selection workflow: an openly authored analogue
of Zou et al. 2025, six fixed weight groups, simulated-trial re-estimation and the 60-140 % accuracy rule).
