# Population searches: `gage`, `cma-es`, `multistart` and `ess`

Issue #306. Three optimizers in `mantra-fit`'s catalog, `gage`, `cma-es` and `multistart`, all opt-in.
Each searches a declared box of a population model's chart coordinates. `gage` and `cma-es` search it
with a population of candidates, ranked by the fit's own declared objective. `multistart` fits a local
optimizer from points spread through it. Each returns an ordinary `FitResult`. A request
(`mantra.global-search-request/v1alpha2`) declares everything scientific: the searched coordinates
and their boxes, the algorithm and its operators, the budget, the seed, the stop tests, and
optionally a basin inventory and a local polish. The request is an analysis request, carried in
`FitConfig::global_search` and passed to `mantra fit` with `--search-request`. It is never model
grammar and never runtime policy. Every other optimizer refuses a request by name, and the three
refuse to run without one. A fit that names none of the three is unchanged, bit for bit.

```sh
mantra fit model.json events.json --optimizer cma-es --search-request search.json --bundle run/
```

## What a search is, and what it is not

A search is an estimator in its own right. Like any of the tool's estimators, its result can be
reported as it stands or used to start another fit (#180's staged pipelines, NONMEM's chained
`$ESTIMATION` records). What it does not do is test a gradient.

- **Unpolished.** The result is the best candidate the search evaluated. Its `converged` is true when
  the search ended on one of its declared stop tests, `objective_flat` or `sigma_collapsed`, or ran
  out of restarts right after one. It is false on `budget_exhausted`, `insufficient_finite_candidates`
  or a failure. The first boundary diagnostic and `global_search.convergence` both say that no
  gradient or stationarity test was applied. The fit's uncertainty report is computed as for any
  fit. Its stationary reference (#297) states what the point is, and at a point that is not
  stationary the report is unqualified.
- **Polished.** The inventory's best `representatives` basins are each fitted afresh by a local
  optimizer (`rtr` unless the request names another). Each polish fit recomputes modes, metric,
  audits and finalization from scratch. Nothing of the search (its covariance, step, archive) is
  carried as optimizer state. The result is the polish fit with the lowest objective among those
  that returned, converged or not, ties to the better basin, and its convergence is that fit's own: a
  fit that met its stop test is never preferred to a lower one that did not (#329, where a polish met
  its test on a plateau far above another that ran out of iterations). It is that very fit: the tests
  hold it bit for bit to a direct fit from the same representative. Its `optimizer` names the
  search, and its `global_search.polish` keeps every polish fit, converged or not, and where it
  polished to. A converged fit from another basin is an `alternative_optimum` when its objective
  agrees with the reported one within the declared tolerance and its point lies more than the
  inventory's cluster radius away. It is reported, never merged. A fit that reached the reported
  point itself is listed under `same_optimum`: two basins of the search, one optimum. Alternative
  optima are read only where the reported fit converged. When every polish fit failed, the search's
  own best candidate is reported, unconverged.

Neither form claims global optimality, guaranteed basin entry, or that a basin found is the MLE.

## The objective

Candidates are ranked by the fit's `marginal_approximation`: `LaplaceContinuous` by default, or
`AdaptiveGaussHermiteContinuous { n }`. Values from different objectives never share a trace. Every
candidate is evaluated cold, each subject's conditional mode searched from the prior mean. No warm
start crosses candidates, so a value does not depend on what was evaluated before it or on which
thread evaluated it. Under `WeightedResidualCost` (`mantra qsp fit`) `--device cuda` can score a
generation as one batch, and so it can under `LaplaceContinuous` on a single-level `generic_ode`
plan (`gage`, `cma-es`, `multistart`, `ess`; their local fits stay on the threads), with the same
archive ([`execution-contract.md`](execution-contract.md)).

A candidate is **failed**, never given a value, when:

- its prior covariance is at or below `covariance_pivot_floor` (`covariance_pivot_floor`; never
  clamped);
- a subject's mode search stopped short (`mode_search_stopped_short`, with the subjects as blocks,
  reported through the `GlobalSearch` block reader of #283);
- a subject failed (`subject_failure`; a candidate is never scored on fewer subjects than the
  population has);
- the point could not be built or evaluated (`evaluation_error`);
- the value is not finite (`nonfinite_value`);
- it is still outside its box after the declared redraws (`outside_box_after_redraws`; not
  evaluated, not charged).

A failed candidate ranks below every finite one, ties by candidate id. It stays in its generation's
denominator with its reason, and never enters an elite set, a diversity sample, the archive or a
centroid.

## The search space

A searched coordinate is named by its `target`: `{"kind": "parameter", "id": "CL"}`,
`{"kind": "variance", "effect": "ETA_CL"}`, or a `covariance_factor` entry by its two effects, each by
the id the model declares (`docs/surface-exploration.md` lists the kinds, which every request shares).
Every one needs a `range` that states its scale: `natural` or `natural_offset` in the model's own
units, `chart` or `chart_offset` in the coordinate the fit steps; an offset is from the package's
value. There is no default box, and a one-sided range is refused: a search draws from the box. Every coordinate not named is held at the package's value and listed as held.

Distances and steps are in chart units (#278). A logged, logit or log-Cholesky diagonal coordinate
has unit one. A strict-lower log-Cholesky entry has its row effect's prior standard deviation at the
package's start. A `real`-domain fixed effect on the identity chart has no unit of its own and needs
a declared `scale`, or the request is refused (`unitless_real_coordinate`). A scale on any other
coordinate is refused too.

A box no admissible covariance lies in is refused before any evaluation
(`covariance_box_inadmissible`). A row's relative Cholesky pivot grows with its logged diagonal,
shrinks with each strict-lower entry's magnitude, and depends on that row alone. So the point with
every searched diagonal at the top of its box and every strict-lower entry nearest zero is every
row's best case at once, and the box is decided there, with no sampling.

`box_policy` is `reflect` (mirror into the box) or `resample { max_redraws }`, counted either way.

## `gage`

The owner's R prototype (`GABranch` and its helpers `BreedVects`, `MutationCoef` and `TestCoefs`)
is a genetic algorithm with population-management ("genetic engineering") operators. `gage` is that
algorithm, each operator named by its standard term and declared in the request.

A generation is `population` candidates, and every injection is charged inside it.

1. Evaluate, archive every candidate, and keep the best-ever archive (`archive_size` distinct finite
   candidates).
2. The elite set is the best `ceil(elite_fraction * population)` finite candidates.
3. **Fitness-diversity weighted parent selection** (optional). `sample` draws are made without
   replacement from the finite candidates outside the elite set. Weights are
   `exp(-(f - mean f) / (T sd f)) * Phi(mean_j |z_j|)` (`prototype_product`); the mean runs over the
   coordinates with a spread, as the prototype's `rowMeans(abs(scale(.SD)), na.rm = TRUE)` does.
   The alternative, `sharing`, uses the fitness term over the niche count `sum_k sh(d_ik)`
   (Goldberg & Richardson 1987, radius in chart units).
4. The pool `E ∪ S` is culled uniformly to `max_parents`. Fewer than two distinct parents refuses the
   update (`insufficient_finite_candidates`), and the last pool is kept.
5. **Diversity-triggered hypermutation** (optional). When `d` parents equal an earlier one, the
   per-gene rate rises to `1 - (1 - p)^(1 + d)`.
6. Offspring. Two distinct parents are drawn uniformly. Crossover is either:
   - `fixed_fraction`, the prototype's: genes at or below the `split` quantile (type 7) of the
     child's uniforms come from the first parent; or
   - `uniform`: an independent draw per gene.

   Then random-reset mutation in the box.
7. **Spread-adaptive mutation** (optional, the prototype's `stadj`). Once a declared share of the
   budget is spent:
   - each coordinate's variance over the run's distinct finite candidates after its first
     generation is standardized across the coordinates;
   - a coordinate with `Prob = 1 - Phi(z) < 1/2` keeps the multiplier `multiplier / Prob`;
   - a selected coordinate gets a second mutation pass at `1 - (1 - p)^multiplier`.

   A coordinate scale profiling replaces is left out, as the prototype leaves out a volume `vadj`
   adjusts.
8. Injections for the next generation, in the prototype's order, each optional and counted:
   - **random immigrants** (uniform or Sobol');
   - **seeded injection**, never clipped;
   - **elitist archive reinsertion**, periodic and on regression, each trigger recorded;
   - **fitness-weighted centroids**, at log-uniform temperatures in objective units, over the run's
     distinct finite candidates. These are not invariant to rescaling the objective, and that is
     stated rather than hidden.
9. **Pilot-run initialization** (optional, the prototype's `bootboost`). Short core-GA runs (no
   population-management operator) at their own size produce winners. The initial population is
   those winners plus `N(mean, sd)` draws from them.
10. **Proven scale profiling** (optional, stage 6; `scale_profile`). Every sampled candidate's value
    of a coordinate the compiler proves a pure output scale is replaced before scoring, with
    `median_ratio` (the prototype's `vadj`) or the likelihood's closed-form `eta = 0` profile. It is
    refused by name where the separation is not proven. Of the study's fixtures, only the
    one-compartment (k, V) fixture's `V` is proven; no mechanistic fixture has a pure scale.

The step `sigma_collapsed` reads is the largest standard deviation of a coordinate over the pool's
distinct points. Random-reset mutation and crossover find basins well and refine within one poorly.
That matches the published experience (Pillai et al. 2017) and is why a polish exists.

### The prototype's arguments

| Prototype | Request |
|---|---|
| `gsize`, plus `fpg`, `recm`, seed copies and `ttnum` | `population` (injections are charged inside it) |
| `reprate` | `elite_fraction` (of `population`) |
| `strat`, `stratm` | `diversity_selection { rule: prototype_product { temperature: 1 }, sample: floor(elite / stratm) }` |
| the cull to `floor(reprate * gsize)` | `max_parents` = the elite's size |
| `split` | `crossover: fixed_fraction { split }` |
| `mrate`, `rnge` | `mutation: random_reset { per_gene_probability }`, the box |
| `unstag` | `hypermutation_on_duplicates` |
| `fpg` | `random_immigrants { per_generation, source: uniform }` |
| `injval`, `injm`, `injgen` (current generation, 1-based) | `seeded_injection { generations: injgen, copies }` (the generation entered, 0-based) |
| `recy`, `recm`, `recw`, `recyovr` | `archive_reinsertion { copies: recm, every_generations: floor(gens * recw), on_regression: recyovr, source: best_ever }` |
| `trythis`, `ttnum` (`r = 10^U(-0.3, 0.3)`) | `centroid_injection { per_generation: ttnum, temperature_range: [0.5, 2.0] }` |
| `stadj`, `stchk`, `stmut` | `spread_adaptive_mutation { after_budget_fraction: stchk, multiplier: stmut }` |
| `bootboost` (5 runs of 100 × 10) | `pilot_runs { runs: 5, population: 100, generations: 10 }` |
| `vadj` | `scale_profile { coordinate, rule: median_ratio }`, only where the separation is proven |
| `fixed` | the coordinates the request does not name, held at the package's values |
| `gens` | `budget.evaluations` |

### Deliberate deviations, from the issue's contract

- **Injections.** They are charged inside `population` rather than added to `gsize`, so a
  generation's size is fixed and its offspring count varies.
- **Failures.** A failed candidate has no value and ranks below every finite one. The prototype
  gives it `failrun = 1e10`.
- **No sole parents.** A generation with fewer than two distinct parents is refused and the last
  pool kept. The prototype restarts the whole run once (`redo`) when every non-elite candidate
  fails.
- **Pilot draws.** They stay in the box (the declared box policy). The prototype's `rnorm` draws
  can leave it, and the prototype puts the winners at random positions rather than first.
- **Fitness.** It is the fit's own declared objective, not the prototype's AICc on a naive pooled
  residual sum of squares.
- **Centroid overflow.** The centroid weights are shifted by the best value. The prototype's
  unshifted `exp(-aicc * r)` overflows at large negative AICc.

## `cma-es`

Hansen's tutorial (2016) with positive recombination weights (no active update): `lambda` defaulting
to `4 + floor(3 ln n)`, `mu = lambda / 2`, cumulative step-size adaptation, and rank-one plus rank-mu
covariance updates with the `h_sigma` stall. It runs in chart units. Every constant is echoed, and
an override is a recorded request. IPOP restarts (Auger & Hansen 2005) double `lambda` from a mean
drawn in the box and share the one budget. Optional injections follow Hansen (2011): an injected
point replaces a sample, and its step enters the update clipped to Mahalanobis length
`sqrt(n) + 2n/(n+2)`. That covers archive reinsertion (periodic, on regression), seeds, and the mean
evaluated as a candidate. A sample the box policy moved is clipped the same way. Fewer than `mu`
finite candidates refuses the update, and the state is unchanged.

## `multistart`

The practice of refitting from several starting points, declared. `starts` points of the
Owen-scrambled Sobol' sequence (Joe & Kuo's direction numbers, keyed by the request's seed) are spread
through the box, and the package's own point joins them where `include_package_start`. Each start is
scored once, cold, by the fit's objective, as a search candidate is: a start that cannot be scored is
a failed candidate, counted by its reason, and is never fitted. The request's `polish` names the local
optimizer, and it fits from the best `representatives` starts by that score, every start where
`representatives` is their number. The fits run one after another; each is parallel over subjects
as any fit is. The result is selected as a polish's is: the lowest objective among the fits that
returned, with its own convergence, every fit kept. Two converged fits within the polish's tolerance are one
optimum reached twice when their points lie within `same_optimum_radius` (chart units), and
alternative optima, never merged, when they lie farther apart.

A `multistart` request declares no `stops` (it ends when every start is scored) and no `inventory`
(it fits from its starts directly). Its `budget.evaluations` is the number of starts it scores, and
the local fits are bounded by their own iteration limit.

```json
{"schema_version": "mantra.global-search-request/v1alpha2",
 "algorithm": {"kind": "multistart", "starts": 8, "include_package_start": true,
               "same_optimum_radius": 0.05},
 "coordinates": [{"target": {"kind": "parameter", "id": "CL"}, "range": {"chart_offset": [-2.3, 2.3]}}],
 "held": "package_values", "box_policy": {"kind": "reflect"},
 "budget": {"evaluations": 9}, "seed": 306,
 "polish": {"optimizer": "rtr", "representatives": 9, "alternative_optimum_tolerance": 0.01}}
```

## `ess` (experimental)

Enhanced scatter search (Egea, Martí and Banga 2010), issue #418, as pyscat 0.1.0 implements it
(the implementation pyPESTO runs). It is **experimental**: the catalog lists it as `experimental`,
never a default, and no study has shown it reaching what `multistart` reaches at lower cost on
MANTRA's models. `diverse_points` scrambled Sobol' points (and the package start, where declared)
are scored, and the reference set of `refset_size` members is the best half of them and a keyed
draw from the rest. Each iteration then runs as generations of the loop:

1. a member within `proximity` of a better one (each coordinate's difference over the box's width)
   is replaced by a random point;
2. every ordered pair `(i, j)` of the sorted reference set gives one child, a uniform point of the
   hyper-rectangle with corners `x_i - d (1 + alpha beta)` and `x_i + d (1 - alpha beta)`, where
   `d = (x_j - x_i) / 2`, `alpha = 1` where `i` is the better and `-1` otherwise, and
   `beta = (|j - i| - 1) / (b - 2)` (Egea et al. 2009), clipped to the box; each member keeps
   its best child;
3. where `go_beyond`, a child lower than its member is followed: a point is drawn between the child
   and `factor` steps past it, away from its parent, and the walk continues while it improves,
   the factor doubling after every second draw;
4. a local fit by `local.optimizer` (at most `local.max_iterations` iterations) starts from the
   best point so far at iteration `local.first_after`, and later, at least `local.every` iterations
   apart, from the best children ranked by `(1 - balance)` times their value's rank plus
   `balance` times their distance's rank (farther from earlier local solutions first); the end
   point is scored cold like any candidate (`local_solution`), and at most `local.max_fits` run;
5. a member whose best child is lower is replaced by it; a member not improved for more than
   `stagnation` iterations is replaced by a random point.

Every candidate is scored cold by the fit's objective. A failed candidate never becomes a member,
a child or a local start. A random replacement that fails is not redrawn: the member it would
replace stays, and its count is reset. eSS declares no `stops`: it ends on `budget.evaluations`
(the cold scores; local fits are bounded by `max_fits`). Its result is always a polish fit of its
best basin, so it needs `inventory` and `polish`. It runs on single-level plans, which include
plans with no random effect such as a QSP calibration; a structured plan is refused by name. The
report lists every local fit (`local_searches`) with its start, end, the fit's own objective and
the archive id of the cold score. Results are bitwise thread-invariant.

```json
{"schema_version": "mantra.global-search-request/v1alpha2",
 "algorithm": {"kind": "ess", "refset_size": 10, "diverse_points": 100,
               "include_package_start": true, "go_beyond": true, "stagnation": 20,
               "proximity": 0.001,
               "local": {"optimizer": "rtr", "first_after": 1, "every": 10, "balance": 0.5,
                         "max_fits": 20, "max_iterations": 200}},
 "coordinates": [{"target": {"kind": "parameter", "id": "CL"}, "range": {"chart_offset": [-2.3, 2.3]}}],
 "held": "package_values", "box_policy": {"kind": "reflect"},
 "budget": {"evaluations": 5000}, "seed": 418,
 "inventory": {"cluster_radius": 0.05, "value_quantile": 0.05},
 "polish": {"optimizer": "rtr", "representatives": 1, "alternative_optimum_tolerance": 0.01}}
```

`crates/mantra-fit/tests/global_search_ess.rs` recomputes every child and every go-beyond point
from the recorded reference set and uniforms (`SearchOptions::record_steps`), and the independent
NumPy oracle (`validation/scripts/verify_global_start_oracle.py`, four single searches of
`just global-start`) replays the whole state machine from the archive's values: the prunes, the
sorted reference set, every child, each member's best child, every walk and its factor, the update
and the stagnation replacements, with each surface value computed again. Under
`WeightedResidualCost` the local fits are the cost's own (`docs/qsp.md`).

A local fit under the conventional trust-region step (`docs/conventional-trust-region.md`) may end
on a face of the box: on Fujita several rates stop at their `1e-8` bound. The polish under that
step starts only strictly inside the box and refuses such a start by name (`start_outside_box`),
so a best basin found on a face is reported unpolished, never moved inside to be polished. The
rule is the step's own (issue #413) and is unchanged here.

### Cooperative workers (`cooperation`)

An `ess` request may declare a `cooperation` (issue #453, experimental, opt-in): several eSS
searches of the same box, each a whole `ess` with its own settings, that share their best solutions.
The rules are those of saCeSS (Penas, González, Egea, Doallo and Banga 2017), run at synchronization
points. Without the field, an `ess` search is what it was, byte for byte.

```json
"cooperation": {
  "other_workers": [{"refset_size": 5, "diverse_points": 50, "local_every": 2, "balance": 0.0},
                    {"refset_size": 20, "diverse_points": 200, "local_every": 20, "balance": 0.5}],
  "exchange_every": 5, "threshold": 2.0, "cooperative_stagnation": 60,
  "adapt_after_evaluations": 5000}
```

The enclosing request is worker 0. Each other worker declares its reference set size, its diverse
points and, where the search has local fits, its `local_every` and `balance`; everything else is
worker 0's. Two workers with the same reference set size, local frequency and balance are refused.
Nothing here has a default. `local.max_fits` holds for each worker, and the evaluation budget is
shared, so more workers mean fewer iterations of each.

When every worker has completed `exchange_every` more iterations, the workers exchange:

1. Each worker, in index order, offers the best point it has scored itself. An offer lower than the
   best known solution by more than `threshold` becomes the best known solution. Where some offers
   were lower but none by enough, the threshold is halved.
2. A best known solution that changed is given to every worker without a lower point of its own. It
   takes the place of one labelled member of that worker's reference set: the worst member the first
   time, the labelled one after. That member is replaced as stagnant only after
   `cooperative_stagnation` iterations. No solution is scored again.
3. With `adapt_after_evaluations`, a worker that received solutions and has scored more than that
   many candidates since its last accepted offer takes the settings of the worker with the highest
   score: the number of its accepted offers times the exchange of the last one, ties to the lower
   index. A smaller reference set keeps its best members; a larger one is filled with random points.

**Departures from saCeSS.** saCeSS is asynchronous so that no island waits for another, and what
arrives when depends on the machine. Here a worker that reaches the exchange waits for the others,
because a result may not depend on timing or arrival order; workers with slow local fits hold the
others back, which is the cost of that choice. The exchange's number stands where the paper reads a
time. The threshold is in the objective's own units, not a percentage, because a likelihood has no
zero to take a percentage of. The paper offers "too many evaluations since the last cooperation" and
"received more than it sent" as alternative conditions for a reconfiguration, and summarizes them as
a process that "is not improving while it is receiving"; here both must hold. The evaluations limit
is declared, where the paper uses 5000 per parameter. A result of this search is never called saCeSS.

It keeps `ess`'s contract: no stop test, no convergence claim of its own, always polished, refused
on a structured plan. Every draw is keyed by the worker, the archived generation and the slot,
so a worker's search up to the first exchange does not depend on which workers run beside it.
Results are bitwise thread-invariant. In the archive and in `local_searches` each entry names its
`worker`, every failure stays in the denominator, and `exchanges` lists every exchange: the offers
and what became of each, the threshold, who received, and who was reconfigured. The NumPy oracle
replays three cooperative searches, every worker's state machine and every exchange. It has not been
compared with `multistart`, `ess` or pyPESTO's saCeSS on any model.

## Determinism

Every draw comes from the engine's keyed generator, one stream per
`(seed, run, restart, generation, operator, index)`. Turning an operator on or off leaves every other
operator's draws as they were, which is what makes a per-operator ablation a controlled comparison.
Candidates are evaluated with `mantra_exec::map_outer` and collected by index. Results, archive and
generations are bitwise the same on any thread count under the strict numerical mode. The budget
counts evaluations only; wall time is recorded, never a stop.

## The report

`FitResult::global_search` holds:

- the algorithm, objective and request hash;
- the resolved constants, coordinates (box, unit, start) and held coordinates;
- the stop and each run's stop, with what `converged` means for it;
- totals by origin and failure reason;
- per-generation accounting (requested, evaluated, finite, failed by reason, box handling, refusal,
  best, step, diversity, each operator's count);
- the best candidate, the basin inventory and the origin attribution;
- `search_spread`, labelled the distribution of a stochastic search, not information, not a Hessian,
  not identifiability, and read by no production rule;
- the polish;
- the archive's hash.

Every candidate records its origin: `initial`, `package_start`, `pilot`, `pilot_initial`,
`offspring`, `immigrant`, `archive_reinsertion` (with trigger), `seed` (with provenance), `centroid`
(with temperature), `sampled`, `restart`, `mean` or `sobol_start`. The bundle carries the request and every
candidate (`search-archive.ndjson`, header first, hashed in the report).

## Refusals, before any evaluation

- a search without a request, a request on a local optimizer, a request whose algorithm is not the
  named optimizer;
- an unknown, duplicate or missing coordinate, a unitless real coordinate without a scale, an
  inadmissible covariance box;
- a seed outside the box or missing a coordinate;
- a polish optimizer that is a search (any local optimizer may polish, `joint-simultaneous`
  included);
- a polish without an inventory (`gage`, `cma-es`);
- `gage` or `cma-es` without `stops`; `multistart` with `stops`, with an `inventory`, without a
  polish, with a budget other than its number of starts, or with more representatives than starts;
- on an unpolished search, any local-step knob (`stopping`, `saddle_audit`, `latent_coordinates`,
  `fixed_effect_metric`), which it would drop;
- on an occasion- or group-level plan (issue #314), a polish optimizer that is not built for the structure
  (`joint-simultaneous`; `mantra optimizers`, `latent_structures`) and `gage`'s `scale_profile`, whose closed-form
  profile is an `eta = 0` construction of a single-level plan;
- `gage`'s `scale_profile` on a population mixture, whose records have one prediction for each class.

A population mixture and a FREM model are searched as any single-level plan is (issue #308): class
weights (`mixture_weight_phi_a`), joint covariance rows and covariate means are chart coordinates,
and a candidate is the fit's own objective at its point. A mixture's classes may exchange names
between two optima of one value: the search does not choose a labelling, and only a polish of more
than one representative can report the other as an `alternative_optimum`.

On an occasion- or group-level plan (issue #314) the search runs unchanged over the structure's
chart: its closure's theta order, labelled as the closures label it (`pi_log_cholesky_a_b`,
`rho_log_cholesky_a_b`, `sigma_group_log_cholesky_a_b`, a chain's `sigma_tier{k}_log_cholesky_a_b`),
each coordinate in its chart unit. Every candidate is the structure's `LaplaceContinuous` with every
latent mode searched cold, read through the structure's uncertainty field's own evaluation; a polish
is a fit of the structure's own fitter with the polish optimizer; an unpolished search reports at its
best candidate through that fitter with no step. The result is the structure's own fit, tagged, with
the search's report (`global_search`) and, in the bundle, the request and archive.
`crates/mantra-fit/tests/global_search_structured.rs` holds every polished search to `rtr`'s optimum
on each structure.

## Prior art (no methodological novelty is claimed)

Neither a genetic algorithm or other population metaheuristic in pharmacometrics, nor global search
followed by local refinement, is new. This work's contribution is narrower: specifying such a search
inside MANTRA's contracts (a declared objective, failures in the denominator, determinism, chart
units, a typed result), measuring the prototype's population-management operators one at a time, and
testing both algorithms against an equal-work multistart control (`validation/global_start`).

- **Lee & Lin 2026** (*CPT Pharmacometrics Syst Pharmacol* 15:e70301) is the closest prior work: 19
  population metaheuristics on a cheap fixed-effects objective, then a standard local NLME fit.
- **Pillai, Sherer, Sale & Bies, PAGE 2017** is the direct precedent for a GA in NLME *parameter*
  space. Their hybrid GA/Nelder–Mead was robust to local minima but poor at pinpointing the optimum.
- **Bies et al. 2006, Sherer et al. 2012, Sale & Sherer 2015, Ismail et al. 2022** and **pyDarwin**
  (Li et al. 2024) applied GA-driven search to model selection, which is `mantra-screening`'s job
  (#50) and out of scope here.
- **Kim & Li 2014** and **Kim, Hooker, Shi, Kim & Wong 2021** cover PSO and metaheuristics in
  pharmacometrics. **Huang et al. 2025** (`nlmixr2autoinit`) is the deterministic state of the art
  for initial estimates.
- **Bjugård Nyberg et al. 2020** (NONMEM `SADDLE_RESET`) is #286.
- The GA operators come from Goldberg & Richardson 1987 (sharing), Grefenstette 1992 (random
  immigrants), Cobb & Grefenstette 1993 (triggered hypermutation), Yang 2008 (elitism-based
  immigrants) and Squillero & Tonda 2016 (the taxonomy). CMA-ES comes from Hansen & Ostermeier 2001,
  Hansen 2016, Auger & Hansen 2005 and Hansen 2011.
- The memetic pattern is Krasnogor & Smith 2005. The case for hybrids and well-run multistart is
  Moles et al. 2003, Raue et al. 2013 and Villaverde et al. 2019.

Issue #306 carries the full reference list.

## Which to use

Start with `multistart`. In the held-out wide-box confirmation (`validation/global_start`,
`PROTOCOL.md` amendment 4), it reached the reference minimum on 25 of 41 truth-blind boxes. Held to
about the same work, `gage` reached 13 and `cma-es` 14, each worse by an interval wholly below zero.
`gage` and `cma-es` stay opt-in research optimizers. Neither was shown better on these models.
`ess` is experimental (issue #418). Its measurement against pyPESTO's eSS and saCeSS on the Fujita
benchmark is recorded on that issue. Its cooperative form (issue #453) has not been measured.

## Evidence

`validation/global_start/README.md`: the independent NumPy oracle of every update, the analytic
surfaces, S3, the mechanistic fixtures with their identifiability gates, the visual pilot, and the
preregistered equal-work wide-box confirmation against Sobol' multistart. The population-management
ablation and stage 6 were not run, because no gage arm passed (amendment 3). Stage 6's prover was,
over every fixture.
