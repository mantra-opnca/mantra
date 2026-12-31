# Adding or changing a population optimizer

`mantra-fit` keeps the parts every optimizer shares in one place each (issue #231). This page says
where those places are and what a change has to touch. Paths are under `crates/mantra-fit/src/`
unless a crate is named.

## Where things live

| Concern | Module | What it owns |
|---|---|---|
| Names, status, capabilities | `catalog.rs` | `OptimizerKind`, one `OptimizerSpec` per optimizer, name parsing, `ALL`, `require_accounted_for` |
| Policy checks that depend on the optimizer | `capabilities.rs`, `catalog.rs::validate_plan_structure` | eta predictor, RTR curvature, plan-structure rejections |
| Entry point | `dispatch.rs` | `fit_with_optimizer`: backend resolution, checks, the match on `OptimizerKind` |
| Run bookkeeping | `run_context.rs` | `FitRunContext`: caches, active population and permanent exclusions, trial evaluation, the trace, the closing `FitResult` |
| Line search | `line_search.rs`, `acceptance.rs` | `armijo_backtrack`, `LineSearchPolicy` (and `declared`, which lays a caller's Armijo rules over an optimizer's), the Armijo test, the noise-floor stop, `LineSearchOutcome::stopped_without_step` (a search that accepted nothing ends the fit under the plateau gradient bound, issue #268) |
| Trust region | `trust_region.rs`, `rtr.rs` | `run_trust_region`, `TrustRegionProblem`, the secant estimate of curvature a closure leaves out; tCG, Cauchy point and radius update |
| Chart | `coordinates.rs`, `chart.rs` | block layout and order; reading and applying coordinates |
| Gradient | `derivatives.rs` | the joint gradient under either backend, mode sensitivities |
| Metric | `metric_blocks.rs`, `metric_assembly.rs`, `chart_units.rs` | the per-block Fisher-type metrics; block placement and ridge-Cholesky; the unit of each chart coordinate, which every rule that compares a metric entry with a constant is applied in (the ridge floor, the uninformed-coordinate rule; issue #278) |
| Stopping policy | `stopping_policy.rs` | `StoppingPolicy`: the caller's declared plateau form, step gate, acceptance ratio, radius bounds and Armijo constants, their defaults, and the check that rejects a rule an optimizer family never reads |
| Result | `result.rs`, `finalize.rs` | `FitResult`, `FitIteration`; the closing evaluation and diagnostics |
| Conditional-Hessian audit | `conditional_hessian_audit.rs` | the audit of a fit's Laplace blocks at its final point (`audit_blocks`, one function for every fitter), its threshold, and the opt-in stop on a nearly singular block (`stop_detail`) |
| Episodes | `episode.rs` | `EpisodeDriver`, `EpisodeEnd`, `EpisodeStop`: a fitter's loop as an episode over its run, from the run's current point with fresh optimizer state, within a budget; a fit is one episode unless a saddle audit resumes it (issue #286) |
| Saddle audit | `saddle_audit/` | the opt-in audit of every converged exit for negative observed curvature in a declared metric, the bounded eigenstep that escapes it and the resumed episodes (`drive`, `finish`, one controller for every single-level fitter; `docs/saddle-audit.md`) |
| Block evaluations | `block_evaluations.rs` | what every evaluation a structured fit used said of its Laplace blocks (a mode search that stopped short, an elimination through a shifted factor): the per-fit collector, and `report`, one function for the four fitters |

`joint_simultaneous.rs` and `rtr_core.rs` run different state machines (random effects as
iteration state; a manifold-generic minimizer) and share only the step primitives in `rtr.rs`.
The joint step is the one optimizer whose state includes the random effects, so it is the one
that reads `FitConfig::latent_coordinates` (issue #282): `centered` carries `eta`, `non-centered`
carries `w` with `eta = B(c) w`. `FitConfig::validate_for` refuses a non-default value for every
other family, the same way `StoppingPolicy::validate_for` refuses a rule a family never reads; a
new optimizer that carries the random effects must decide which states it supports and stop on
the gradient over `(theta, w)`, not on one with respect to `eta` at fixed `eta`.

## Adding an optimizer

1. **Catalog.** Add the `OptimizerKind` variant and its `OptimizerSpec` in `catalog.rs`, in
   declaration order. The spec states the public name, every accepted spelling and whether it is
   advertised, the status, the family, the entry-point name error messages use, and each
   capability. Name parsing, its error text, `mantra fit --optimizer`, its default and
   `mantra optimizers` all read the catalog; none needs editing.
2. **The fitter.** Write the entry point. Start from `FitRunContext::start`, read the chart with
   `read_coordinates`, take gradients from `run.gradient`, and return `run.finish(...)`.
   - A line-search method supplies a direction and calls `armijo_backtrack` with a
     `LineSearchPolicy` (add a named constant if it differs from the existing ones).
   - A trust-region method implements `TrustRegionProblem` and calls `run_trust_region`; every
     trust-region fitter stops on the same rule.
   - Every point the fitter adopts must go through `FitRunContext::set_point`/`adopt` (and an
     undone step through `restore`), or a structured problem's `commit`, so the objective
     decomposition records it (issue #225, `docs/objective-decomposition.md`);
     `crates/mantra-fit/tests/objective_decomposition_trace.rs` fails for a catalog optimizer whose
     accepted steps it does not see. `IdentityMetricProblem` covers a fitter whose
     closure returns the objective, gradient and conditional-term Hessian together and steps
     under the identity metric; it adds the secant estimate of the log-determinant curvature.
   - Call `catalog::validate_plan_structure` first, so a direct call rejects what the dispatcher
     rejects, by the fitter's own name.
3. **Dispatch.** Add the arm in `dispatch.rs`. The match is exhaustive, so the compiler asks.
4. **Evidence.** These fail or flag until the new optimizer is accounted for:
   - `tests/optimizer_conformance.rs` (dispatch equals the direct call, thread invariance, failures
     stay in the denominator, trace fields, trial counts, counter reset): add the direct entry
     point to its table.
   - Every benchmark table and scaling verifier calls `require_accounted_for`: add the optimizer
     or exclude it by name with the reason (`examples/optimizer_*`, `validation/scripts/
     verify_optimizer_scaling.py`, `verify_parallel_scaling.py`).
   - `examples/fit_characterization.rs`: add its cases, so `just consolidation-invariance` covers
     it from then on.
   - Per `CLAUDE.md`, re-run the parallel, large-scale and optimizer-scaling evidence.

A new optimizer must work with the default objective on every likelihood the default `Rtr`
handles, or reject the combination explicitly; do not leave a silent fallback.

**The conditional-Hessian audit (issue #271).** A fitter that returns through `run.finish` is
audited by `finalize_result` and needs nothing. A fitter with its own result type and its own
Laplace blocks must do three things, or a fit of it can follow a block toward a singular Hessian
and say nothing:

- list its blocks: a function beside its carrier that recomputes each block's undamped Hessian at
  the reported mode against the block's own prior (`mantra_engine::prior_whitened_curvature`,
  `mantra_information::laplace_block_curvature`), with the log-determinant the fit reported;
- call `conditional_hessian_audit::audit_blocks` on them with `config.conditional_hessian_flag_below()`
  and pass the finding through `attach`, which also makes it a boundary diagnostic; and
- carry the result's `conditional_hessian_audit` field.

A loop must also honour the opt-in stop. `run_trust_region` does it for every
`TrustRegionProblem` (implement `block_curvatures`), `FitRunContext::stops_on_a_nearly_singular_block`
does it for a line-search loop, and a loop of its own calls `conditional_hessian_audit::stop_detail`
at the top of each iteration. `tests/conditional_hessian_audit.rs` runs every `OptimizerKind`
through the stop, so a new one that skips it fails there.

**What an evaluation said of its blocks (issue #276).** The audit reads the point a fit reports.
A block whose Hessian has no Cholesky factor where its mode search ended has no Laplace term:
the engine fails that evaluation by name, so at the start it is the fit's error and at a trial
it is a refused trial, and a fitter has nothing to add but the block's name where the evaluation
does not already give it. What a fit can still use short of an exact evaluation is a block whose
search stopped short, or whose latent vector a closure eliminated through a shifted factor. A
fitter that returns through `run.finish` reports both through `finalize_result`. A fitter with
its own result type must:

- say what each population evaluation says of each block: a `BlockEvaluation` per block, from the
  engine evaluation's `converged`, or from a closure's `BlockRegularization`
  (`BlockEvaluation::of_closure`). A fitter on `IdentityMetricProblem` implements
  `LatentClosure::blocks` and the problem does the rest;
- feed a `BlockEvaluations` it owns after every evaluation whose value it uses, the trials it
  then refuses on that value included, and never from a thread-local;
- call `block_evaluations::report` with the reported point's blocks before
  `conditional_hessian_audit::attach`, whose finding stays the last boundary diagnostic; and
- carry the result's `block_evaluations` field, omitted when there is nothing to report.

A carrier that computes a Laplace term reads it through `ModeLinearAlgebra::curvature_terms`,
which returns the matrix's own terms or `None`, and turns `None` into `no_laplace_term`; it never
factors a shifted matrix for a result. `tests/block_evaluations.rs` holds each of the four
fitters to a block built to have no factor where a capped search stops.

## Population objective

Every optimizer states the population objective it optimizes (`OptimizerSpec::objective`, issue
#305). The marginal-integral optimizers run through `fit_with_optimizer` and return a `FitResult`;
`full-fisher-rao-trust-region` optimizes `FirstOrderGaussianContinuous`
(`docs/first-order-recovery.md`), runs through `fit_first_order_gaussian` or
`stage::fit_stage`, and returns a `FirstOrderFitResult` inside a `StageResult`.
`first_order::validate_population_objective` refuses, by name, an optimizer with the other
objective and every request the first-order fitter would ignore. A loop over
`OptimizerKind::ALL` that fits the marginal objective skips `!fits_marginal_objective()`, and a
benchmark excludes the first-order step with its reason (`optimizer_catalog.py`'s
`objective_exclusions`).

A population objective has one identity (issue #343). Its name comes from its owner:
`ApproximationKind::declared_objective_name()` for a marginal approximation (the AGQ objective
names its node count) and `PopulationObjective::declared_name` for the Gaussian laws and the stages,
wrapped as `map(...)` by `population_prior::map_objective_name` under a prior. Write no literal; the
census refuses one outside its owning constant. The CLI's `--population-objective` values
(`FIT_POPULATION_OBJECTIVES`, `POPULATION_OBJECTIVES`) and `population_objective_of` are generated from
`PopulationObjectiveChoice` (`ALL`, `flag()`, `from_flag()`, `evaluable()`), which matches
exhaustively. A new objective is therefore one variant there plus its arm in
`PopulationObjective::support()`. `validate_population_objective` reads its predicates from
`support()`.

`iterative-two-stage` (issue #307, `docs/iterative-two-stage.md`) runs the
`IterativeTwoStageGaussian` stage through `fit_iterative_two_stage` or `stage::fit_stage` and
returns an `IterativeTwoStageFitResult` inside a `StageResult`. It is an episode over the shared
`FitRunContext` (`EpisodeDriver`), so its E-step evaluations reuse the run's warm modes, pivot-floor
refusal and trial path (`FitRunContext::try_plan`). A new EM-type method (SAEM, importance EM)
adds an E-step provider that fills `expectation_maximization::SubjectLatentSet`s and calls the
same `closed_form_m_step` and `ConditionalSurrogate`; it does not write a second M-step. Benchmarks
exclude it with the first-order step, as a recovery stage.

`saem` (issue #54, `docs/saem.md`) is that pattern's second instance: the
`StochasticApproximationEm` stage through `fit_saem` or `stage::fit_stage`, a `SaemFitResult`
inside a `StageResult`. Its E-step provider is the conditional sampler
(`mantra_engine::conditional_sampler`); it calls `SufficientStatistics::{accumulate, blend,
shifted}`, `closed_form_m_step_with_prior` and `surrogate::conditional_maximization`, the step the
iterative two-stage stage takes. It evaluates the declared evaluator once, at its last iterate,
through `FitRunContext::try_plan`. What the two drivers refuse is one list
(`expectation_maximization::refuse_unsupported`).

`importance-sampling` (issue #54) is the catalog's one evaluation (`OptimizerFamily::Evaluation`):
the `ImportanceSamplingContinuous` objective at the point given, through
`evaluate_importance_sampling` or `stage::fit_stage`, an `ImportanceEvaluationResult` inside a
`StageResult`. It takes no step, so every list of optimizers that times or compares steps
excludes it with the recovery stages.

`nuts` and `metropolis-gibbs` (issue #304, `docs/posterior-sampling.md`) are the catalog's
posterior samplers (`OptimizerFamily::PosteriorSampling`): both sample the
`BayesianJointContinuous` posterior through `fit_posterior_sampling` or `stage::fit_stage`, a
`PosteriorSampleResult` inside a `StageResult`. They return draws, not a point: a benchmark that
times per-iteration steps excludes them, and `validation/large_scale` runs them as rows whose
objective is the posterior mean of the observation term, compared bit for bit across thread
counts.

`npag` (issue #304, `docs/nonparametric.md`) is the catalog's nonparametric stage
(`OptimizerFamily::Nonparametric`): it estimates the `DiscreteMixingContinuous` support
distribution through `fit_support_distribution` or `stage::fit_stage`, a
`SupportDistributionResult` inside a `StageResult`. It takes no per-iteration step, so a benchmark
that times steps excludes it, and `validation/large_scale` runs it as a row whose objective is the
negative log-likelihood at its support, compared bit for bit across thread counts.

`group-lasso` (issue #368, `docs/group-lasso.md`) is the catalog's penalized fit
(`OptimizerFamily::PenalizedProximalNewton`, `OptimizerKind::is_penalized`): proximal Newton on
`LaplaceContinuous` plus a declared group-LASSO penalty, through `fit_with_optimizer`, on
single-level plans. It needs `FitConfig::group_lasso` and every other optimizer refuses one. Its
result is a `FitResult` with a `group_lasso` record, which `FitResult::penalized()` names and every
reader of a marginal fit refuses through `group_lasso::refuse_penalized`. A loop over the catalog
that fits a model without real-domain coefficients skips it by `is_penalized`, and a benchmark
table excludes it by name with that reason.

## Episodes and the saddle audit

A single-level fitter opens its `FitRunContext`, runs its loop as an episode and finishes the run
once, through `saddle_audit::drive` and `saddle_audit::finish` (issue #286). An episode starts from
the run's current point with fresh optimizer state and at most the iterations the budget has left;
it never resets the run's caches, exclusions, diagnostics or trace numbering (`FitRunContext::push`
numbers an entry in the run). It returns an `EpisodeEnd`, which says why it stopped
(`EpisodeStop`): the saddle audit reads only the stops a fit reports as converged. A new
single-level loop therefore:

- takes `&mut FitRunContext` and a budget, and returns `EpisodeEnd` instead of calling `finish`;
- treats a derivative it cannot compute at its first point as `stop_at_accepted_point` when
  `run.is_resumed()` (the audit moved the run to a point it accepted), never as the caller's error;
- implements `EpisodeDriver` (`LineSearchDriver` wraps a closure; a trust-region problem implements
  it, with `adopted` refreshing what it holds about the current point).

A fitter with no audit refuses a non-default `saddle_audit` by name
(`saddle_audit::reject_for_entry_point`, beside the marginal-approximation refusal).

## Adding a capability restriction

State it as a field of `OptimizerSpec`, set it for every optimizer, and read it in one validator
in `capabilities.rs` that the dispatcher calls. Generate any list of optimizer names in the error
text from the catalog (see `catalog::fisher_metric_optimizer_names`). A hand-written list of
optimizers anywhere else is the thing the catalog replaced.

`OptimizerSpec::latent_structures` (issue #185) states which latent structures an optimizer fits.
On an occasion-, group-, group-chain- or group-and-occasion-level plan the structure's fitter runs
it (`mantra_fit::any_fit`): `rtr` steps its trust region; a line-search optimizer steps the same
exact objective through `structured_line_search.rs`, sharing `line_search::armijo_search` and the
quasi-Newton states (`bfgs::QuasiNewton`, `rbfgs::RiemannianBfgs`) with the single-level loops; a
population search runs through `global_search::structured`. A structure is listed for an optimizer
wherever the optimizer's steps are built for it. Being slow there is no reason to leave it off
(issue #494): the fit runs and says that it has not converged. Which optimizers reach `rtr`'s
optimum on each structure's acceptance cohort is measured by `tests/structured_optimizers.rs`,
`tests/global_search_structured.rs` and `validation/structured_optimizers/README.md`, which also
hold every other pair to never reporting convergence at a worse point. A line search's gradient test,
and the group LASSO's proximal condition, pass at a variance carried to zero, where the log chart is
flat, whether or not zero is the estimate; `collapsed_variance.rs` puts that to the objective, goes
on from a raised variance that lowers it, and otherwise reports the fit as not converged. `AnyFitConfig::resolve` refuses an
unlisted pair by name (`structured_line_search::structure_refusal`), and so does the structure's own
entry point (`fit_occasion`, `fit_group`, ...). The recovery stages are refused there too even where
they list a structure: they run as stages. A new optimizer lists `SingleLevel` until its steps are
built for a structure.

## Marginal approximation

`FitConfig::marginal_approximation` (issue #252, [`agq.md`](agq.md)) selects the objective an optimizer
minimizes: the default `LaplaceContinuous`, or `AdaptiveGaussHermiteContinuous { n }`. An optimizer
supports it only if its objective, its gradient and its curvature all come from the same finite-`n`
function, and a Laplace gradient must never drive an adaptive line search. The capability is the
`marginal_approximation` field of its `OptimizerSpec`; `validate_marginal_approximation`
(`marginal_approximation.rs`) reads it and rejects a request, by name, wherever it is `false`.

A new optimizer routes through `FitRunContext` (`evaluate_trial`, `gradient`) and the
`derivatives.rs`/`rtr.rs` entry points, each of which takes the `MarginalApproximation` and
dispatches to the adaptive closure (`mantra_information::population_agq_nll_*`). The test that must
exist before the field is flipped is `crates/mantra-fit/tests/agq_fit.rs`'s
`every_routed_optimizer_stationarizes_the_agq_gradient_and_not_the_laplace_one`: the AGQ gradient
vanishes at the fit and the Laplace gradient there does not. Anything that hard-codes a Laplace
evaluation (a finite-difference metric fallback, a closing evaluation, a cache keyed on coordinates
alone) is a silent objective mix; `CLOSURE_CACHE` is keyed on the approximation for this reason.

The choice between the single-class and the class-marginalized adaptive closure (a `population_mixture`
plan: quadrature inside each class marginal, fitted-weight block included) is made once, in
`adaptive_closure.rs` (`adaptive_closure`, with `ClosureNeeds` saying whether the Hessian, the mode
sensitivities and the weight coordinates are wanted). `derivatives.rs` and `rtr.rs` call it from their one
adaptive branch each; do not branch on the plan shape again in an optimizer.
`crates/mantra-fit/tests/agq_mixture_fit.rs` is the stationarity gate for the mixture case.

The request is a node count *and* a grid factor (`AgqSpec`, `GridFactor`: the lower Cholesky factor of `H^-1`, or FeRx's `L_H^-T`). Take it from the request with
`MarginalApproximation::agq_spec()` and pass the `AgqSpec` on; there is deliberately no accessor that returns the node count alone for a request, so a call site cannot drop the
factor. The closures take `impl Into<AgqSpec>` (a bare count is the default factor, for tests and examples that hold only a count). The factor lives in one place on the derivative side,
`NodeMap` in `agq_closure.rs` (the matrix and its first and second theta-differentials from `dH`, `d2H`); a new factor is a new `GridFactor` variant and a new `NodeMapKind`, nothing else.
`crates/mantra-fit/tests/agq_grid_factor_fit.rs` is the fit-level gate for the non-default factor.

## Stopping and acceptance policy

How a fit decides it is done and which steps it takes is the caller's to declare
(`FitConfig::stopping`, `StoppingPolicy`; issue #263). Every field defaults to "the fitter's own
rule", so an unspecified policy runs each fitter's defaults and serializes to
nothing; a result states the policy only when one was declared (`stopping_policy`). A rule an
optimizer family never reads is an error from `StoppingPolicy::validate_for`, never ignored.

A default is a named constant beside the field, and changing one is a change to every fit that
does not declare the rule. One has changed: the Armijo sufficient-decrease constant
(`DEFAULT_ARMIJO_C1`) is `1e-2`, where it was the textbook `1e-4` (issue #278). Sufficient decrease
is the test that refuses a step that is too long, and at `1e-4` a full natural-gradient step that
multiplied a variance by `e^44` and delivered `0.03%` of the predicted decrease passed it, leaving
`Rbfgs` and `Fisher` where the information matrix is numerically singular
(`crates/mantra-fit/tests/line_search_sufficient_decrease.rs`;
`validation/random_effect_transforms/metric_degeneracy/README.md`, section 6). `--armijo-c1 1e-4`
is the old rule exactly.

The trial a line search starts from is the direction's own length times `initial_step`, so a
direction that knows nothing of the objective's scale must not be longer than a chart unit. The
`euclidean` direction is `-g / max(|g|, 1)`, and since issue #331 so is a quasi-Newton state's
until it holds a curvature pair (`bfgs::QuasiNewton`, shared by the single-level and structured
loops); dense BFGS's first pair then scales its identity, `H0 = (s'y / y'y) I` (Nocedal and Wright,
eq. 6.20), as L-BFGS's two-loop recursion always did. Before it, a first trial was the unscaled
gradient, 245 chart units long on a group-level `generic_ode` plan with events, where a halved trial
was solved rather than refused and one evaluation did not return in 7 minutes
(`crates/mantra-fit/src/tests/quasi_newton_first_step.rs`, `validation/model_events/structured`).

A new rule goes in five places, and a literal in a fitter is not one of them:

1. A field on `StoppingPolicy`, with its historical value as a named constant beside it, an
   accessor that resolves "unset" to the fitter's own value, and a range check in
   `validate_values`.
2. The fitter that reads it, through that accessor (`trust_region.rs`, `rtr.rs`,
   `line_search.rs`, or the plateau test of a line-search fitter). A new fitter calls
   `validate_for` at its entry point.
3. `validate_for`, if some optimizer family cannot honor it.
4. A flag in `StoppingArgs` (`mantra-cli`), which every `fit*` command flattens in.
5. A test that fails if the field is ignored (`tests/stopping_policy.rs`, `stopping_policy_cli.rs`).

The plateau tests of the line-search fitters and the joint step stay separate on purpose
(`validation/optimizer_consolidation/README.md`, "Divergences"): `plateau_objective` chooses only
whether the objective change is absolute or relative, and each family keeps its own comparator and
gradient norm. `rtr_core` takes no `FitConfig` policy: it declares its own radius bounds and runs
the historical rules.

## Changing shared mechanics

A change to the run context, the Armijo search, the trust-region controller or the metric
assembly changes every optimizer on it. `just consolidation-invariance <baseline-rev>` compares
every fit path byte for byte between two builds; a refactor must come back all-identical, and an
intended change names the cases it alters with `--expect`
(`validation/optimizer_consolidation/README.md`). Differences between optimizers that are
behavior, not accident, are recorded there and expressed as named policy values, not as a second
copy of a loop.
