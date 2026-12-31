//! Population search optimizers (issue #306): `gage`, a real-coded genetic algorithm with
//! population-management operators, `cma_es`, and `multistart`, local fits from scrambled Sobol'
//! points, over a declared box of a population model's chart coordinates, ranking candidates by
//! the fit's own declared objective.
//!
//! A search is an estimator in its own right: its result is an ordinary [`crate::FitResult`] at the
//! best candidate, or, when the request declares a polish, the best of fresh local fits from the
//! basin representatives the search found. On an occasion- or group-level plan the result is that
//! structure's own fit (`structured`, issue #314). A search never tests a gradient. An unpolished search
//! is `converged` when it ended on a declared stop test (`objective_flat` or `sigma_collapsed`),
//! and its result says that no stationarity test was applied; a polished one is converged when
//! the polish fit it reports met its own rule. `docs/global-start.md` is the contract and
//! `validation/global_start/README.md` the evidence.

mod box_policy;
mod candidate;
mod cluster;
mod cma_es;
mod cooperative;
mod driver;
mod ess;
mod gage;
mod multistart;
mod objective;
mod report;
mod request;
mod space;
mod streams;
pub(crate) mod structured;

use std::collections::{BTreeMap, BTreeSet};

use mantra_data::SegmentedPopulation;
use mantra_model::chart_coordinate::{find_coordinate, ChartCoordinate, ChartLaw};
use mantra_model::ExecutableModelPlan;
use mantra_model::RuntimePolicy;
use mantra_types::{MantraError, Result};
use sha2::{Digest, Sha256};

pub use box_policy::reflect;
pub use candidate::{
    rank_order, Candidate, FailureReason, Origin, Outcome, ReinsertionTrigger, Work,
};
pub use objective::{Evaluation, SearchObjective};
pub use report::*;
pub use request::*;
pub use space::{SearchChart, SearchSpace};

use crate::{FitConfig, FitResult, OptimizerKind};
use cma_es::{CmaEs, ResolvedSeed};
use cooperative::Cooperative;
pub use cooperative::{ExchangeRecord, OfferOutcome, WorkerOffer, WorkerReconfiguration};
use driver::{drive, RunEnd, SearchContext};
use ess::Ess;
pub use ess::{LocalSearchRecord, LocalSolve, LocalSolver};
use gage::Gage;
use multistart::Multistart;
use streams::Streams;

/// How a search is executed: runtime policy, never part of the request or its hash.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct SearchOptions {
    pub threads: Option<usize>,
    /// Records each update's inputs and outputs for the independent oracle.
    pub record_steps: bool,
}

/// A search's report before any polish, and whether it ended as a converged fit.
#[derive(Debug, Clone, PartialEq)]
pub struct SearchOutcome {
    pub report: GlobalSearchReport,
    pub converged: bool,
}

/// The canonical (JCS) SHA-256 of a request.
pub fn request_sha256(request: &GlobalSearchRequest) -> Result<String> {
    let value = serde_json::to_value(request)
        .map_err(|error| MantraError::Validation(error.to_string()))?;
    let bytes = serde_json_canonicalizer::to_vec(&value)
        .map_err(|error| MantraError::Validation(error.to_string()))?;
    Ok(format!("{:x}", Sha256::digest(&bytes)))
}

fn resolve_seeds(space: &SearchSpace, injections: &[SeedInjection]) -> Result<Vec<ResolvedSeed>> {
    injections
        .iter()
        .map(|injection| {
            Ok(ResolvedSeed {
                point: space.seed_point(&injection.seed)?,
                label: injection.seed.provenance.label(),
                generations: injection.generations.clone(),
                copies: injection.copies,
            })
        })
        .collect()
}

/// The archive file a run bundle carries.
pub const ARCHIVE_FILENAME: &str = "search-archive.ndjson";

/// Runs the search `request` declares on `objective` over `space`. Public for the analytic
/// surfaces of the validation study; a fit runs it through [`crate::fit_with_optimizer`].
#[doc(hidden)]
pub fn search(
    objective: &dyn SearchObjective,
    space: &SearchSpace,
    request: &GlobalSearchRequest,
    options: SearchOptions,
) -> Result<SearchOutcome> {
    search_with_local(objective, space, request, options, None)
}

/// [`search`] with the local optimizer an `ess` request's `local` fits run (issue #418).
#[doc(hidden)]
pub fn search_with_local(
    objective: &dyn SearchObjective,
    space: &SearchSpace,
    request: &GlobalSearchRequest,
    options: SearchOptions,
    local: Option<&dyn LocalSolver>,
) -> Result<SearchOutcome> {
    request.validate()?;
    let algorithm_label = request.algorithm.label();
    let base_streams = Streams::new(request.seed, algorithm_label);
    let mut context = SearchContext {
        space,
        streams: base_streams.clone(),
        archive: Vec::new(),
        best_ever: None,
        spent: 0,
        total_budget: request.budget.evaluations,
        pilot: None,
        restart: 0,
        generations: Vec::new(),
        record_steps: options.record_steps,
        steps: Vec::new(),
        threads: options.threads,
    };
    let mut local_searches = Vec::new();
    let mut exchanges = Vec::new();
    let (end, constants, spread) = match &request.algorithm {
        SearchAlgorithm::Gage(spec) => {
            let seeds = resolve_seeds(space, &spec.engineering.seeded_injection)?;
            let mut winners = Vec::new();
            let mut pilot_stops = Vec::new();
            if let Some(pilot) = spec.engineering.pilot_runs {
                // The prototype's `bootboost`: a core GA, no population-management operator, at
                // its own size.
                let pilot_spec = GageSpec {
                    population: pilot.population,
                    max_parents: pilot.population,
                    engineering: Engineering::default(),
                    ..spec.clone()
                };
                for run in 0..pilot.runs {
                    context.pilot = Some(run);
                    context.streams = base_streams.pilot(run);
                    let first = context.archive.len();
                    let mut algorithm =
                        Gage::new(&pilot_spec, space, request.box_policy, Vec::new(), true)?;
                    let end = drive(
                        &mut algorithm,
                        objective,
                        &mut context,
                        request
                            .stops
                            .as_ref()
                            .expect("validated: gage declares its stops"),
                        pilot.population * pilot.generations,
                    )?;
                    pilot_stops.push(end.stop);
                    if let Some(winner) = context.archive[first..]
                        .iter()
                        .filter(|c| c.value().is_some())
                        .min_by(|a, b| rank_order(a, b))
                    {
                        winners.push(winner.point.clone());
                    }
                }
                context.pilot = None;
                context.streams = base_streams.clone();
            }
            let profiled = spec.engineering.scale_profile.as_ref().and_then(|profile| {
                space
                    .coordinates
                    .iter()
                    .position(|c| c.is_named_by(&profile.target))
            });
            let mut algorithm = Gage::new(spec, space, request.box_policy, seeds, false)?
                .without_spread_on(profiled);
            if spec.engineering.pilot_runs.is_some() {
                algorithm = algorithm.with_pilot_winners(winners.clone());
            }
            let remaining = request.budget.evaluations - context.spent;
            let end = drive(
                &mut algorithm,
                objective,
                &mut context,
                request
                    .stops
                    .as_ref()
                    .expect("validated: gage declares its stops"),
                remaining,
            )?;
            let elite = ((spec.elite_fraction * spec.population as f64).ceil() as usize).max(1);
            let constants = serde_json::json!({
                "population": spec.population,
                "elite": elite,
                "max_parents": spec.max_parents,
                "archive_size": spec.archive_size,
                "max_injections_per_generation": spec.max_injections(),
                "pilot_stops": pilot_stops.iter().map(|s| s.label()).collect::<Vec<_>>(),
                "pilot_winners": winners.len(),
            });
            let points = match request.inventory {
                Some(inventory) => cluster::clustered(&context.archive, inventory.value_quantile)
                    .into_iter()
                    .map(|c| c.point.clone())
                    .collect(),
                None => algorithm.archive_points(),
            };
            let spread = cluster::spread_of(
                space,
                &points,
                "the sample covariance of the search's best candidates, in chart units: the \
                 distribution of a stochastic search, not information, not a Hessian, not an \
                 identifiability result",
            )?;
            (end, constants, spread)
        }
        SearchAlgorithm::CmaEs(spec) => {
            let seeds = resolve_seeds(space, &spec.injection.seeded)?;
            let mut algorithm = CmaEs::new(spec, space, request.box_policy, seeds, &context)?;
            let end = drive(
                &mut algorithm,
                objective,
                &mut context,
                request
                    .stops
                    .as_ref()
                    .expect("validated: cma-es declares its stops"),
                request.budget.evaluations,
            )?;
            let constants = serde_json::json!({
                "runs": algorithm.run_constants,
                "initial_step": spec.initial_step,
            });
            let spread = cluster::covariance_spread(
                algorithm.spread(),
                "sigma^2 C of the final CMA-ES distribution, in chart units: the distribution of \
                 a stochastic search, not information, not a Hessian, not an identifiability \
                 result",
            )?;
            (end, constants, spread)
        }
        SearchAlgorithm::Multistart(spec) => {
            let mut algorithm = Multistart::new(spec, space, request.seed)?;
            // Multistart declares no stop test: one generation, every start, then its budget
            // (validated to be the number of starts) ends it. No test below can fire first.
            let none = SearchStops {
                sigma_tolerance: f64::MIN_POSITIVE,
                flat_window: usize::MAX,
                flat_resolution: 0.0,
                max_consecutive_refusals: usize::MAX,
            };
            let end = drive(
                &mut algorithm,
                objective,
                &mut context,
                &none,
                request.budget.evaluations,
            )?;
            let constants = serde_json::json!({
                "starts": spec.starts,
                "include_package_start": spec.include_package_start,
                "same_optimum_radius": spec.same_optimum_radius,
            });
            (end, constants, None)
        }
        SearchAlgorithm::Ess(spec) => {
            // eSS declares no stop test: it ends on its evaluation budget.
            let none = SearchStops {
                sigma_tolerance: f64::MIN_POSITIVE,
                flat_window: usize::MAX,
                flat_resolution: 0.0,
                max_consecutive_refusals: usize::MAX,
            };
            if let Some(cooperation) = &spec.cooperation {
                let mut algorithm = Cooperative::new(
                    spec,
                    cooperation,
                    space,
                    request.seed,
                    &base_streams,
                    options.threads,
                    local,
                )?;
                let end = drive(
                    &mut algorithm,
                    objective,
                    &mut context,
                    &none,
                    request.budget.evaluations,
                )?;
                let constants = serde_json::json!({
                    "worker_0": spec,
                    "workers": algorithm.summary(),
                });
                local_searches = algorithm.take_local_records();
                exchanges = std::mem::take(&mut algorithm.exchanges);
                (end, constants, None)
            } else {
                let mut algorithm = Ess::new(spec, space, request.seed, local)?;
                let end = drive(
                    &mut algorithm,
                    objective,
                    &mut context,
                    &none,
                    request.budget.evaluations,
                )?;
                let constants = serde_json::json!({
                    "refset_size": spec.refset_size,
                    "diverse_points": spec.diverse_points,
                    "include_package_start": spec.include_package_start,
                    "go_beyond": spec.go_beyond,
                    "stagnation": spec.stagnation,
                    "proximity": spec.proximity,
                    "local": spec.local,
                    "iterations_completed": algorithm.iterations_completed,
                });
                local_searches = std::mem::take(&mut algorithm.local_records);
                (end, constants, None)
            }
        }
    };
    let converged = end.converged();
    let mut report = assemble(objective, space, request, context, end, constants, spread)?;
    report.local_searches = local_searches;
    report.exchanges = exchanges;
    Ok(SearchOutcome { report, converged })
}

#[allow(clippy::too_many_arguments)]
fn assemble(
    objective: &dyn SearchObjective,
    space: &SearchSpace,
    request: &GlobalSearchRequest,
    context: SearchContext<'_>,
    end: RunEnd,
    constants: serde_json::Value,
    search_spread: Option<SearchSpread>,
) -> Result<GlobalSearchReport> {
    let Some(best_index) = context.best_ever else {
        return Err(MantraError::Numerical(format!(
            "global search: evaluation_failure: none of the {} candidates had a value ({})",
            context.archive.len(),
            failure_summary(&context.archive)
        )));
    };
    let best = NamedCandidate::of(&context.archive[best_index]).expect("the best is finite");
    let mut totals = SearchTotals::default();
    for candidate in &context.archive {
        totals.requested += 1;
        totals.evaluated += usize::from(candidate.work.evaluated);
        totals.subject_evaluations += candidate.work.subject_evaluations;
        totals.mode_iterations += candidate.work.mode_iterations;
        *totals
            .by_origin
            .entry(candidate.origin.kind().to_string())
            .or_default() += 1;
        match candidate.outcome.failure() {
            None => {
                totals.finite += 1;
                *totals
                    .finite_by_origin
                    .entry(candidate.origin.kind().to_string())
                    .or_default() += 1;
            }
            Some(reason) => *totals.failed.entry(reason.label().to_string()).or_default() += 1,
        }
    }
    totals.refused_generations = context
        .generations
        .iter()
        .filter(|g| g.refused.is_some())
        .count();
    let inventory = request
        .inventory
        .map(|spec| cluster::inventory(space, &context.archive, spec))
        .unwrap_or_default();
    let request_sha256 = request_sha256(request)?;
    let header = StreamHeader {
        schema_version: GLOBAL_SEARCH_STREAM_SCHEMA.into(),
        request_sha256: request_sha256.clone(),
        algorithm: request.algorithm.label().into(),
        objective: objective.name(),
        labels: space.labels.clone(),
    };
    let archive_text = archive_ndjson(&header, &context.archive)?;
    let convergence = if let SearchAlgorithm::Multistart(spec) = &request.algorithm {
        format!(
            "multistart scored each of its {} starts once; its result is the local fit the \
             polish selects from them, converged by that fit's own rule",
            spec.total_starts()
        )
    } else if let SearchAlgorithm::Ess(EssSpec {
        cooperation: Some(cooperation),
        ..
    }) = &request.algorithm
    {
        format!(
            "cooperative ess (experimental, {} workers that exchange solutions at synchronization \
             points fixed by iteration count, where saCeSS is asynchronous) ends on its evaluation \
             budget and applies no stationarity test; its result is the polish fit from the inventory's best basin, \
             converged by that fit's own rule",
            cooperation.other_workers.len() + 1
        )
    } else if matches!(request.algorithm, SearchAlgorithm::Ess(_)) {
        "ess (experimental) ends on its evaluation budget and applies no stationarity test; its \
         result is the polish fit from the inventory's best basin, converged by that fit's own \
         rule"
            .to_string()
    } else if end.converged() {
        format!(
            "converged: the search ended on its declared stop test ({}); no gradient or \
             stationarity test was applied, so the point is the best candidate the search \
             evaluated, not a certified stationary point",
            end.run_stops.last().copied().unwrap_or(end.stop).label()
        )
    } else {
        format!(
            "not converged: the search ended on {}, which is not one of its declared stop tests \
             (objective_flat, sigma_collapsed); the point is the best candidate the search \
             evaluated",
            end.stop.label()
        )
    };
    Ok(GlobalSearchReport {
        algorithm: request.algorithm.label().into(),
        objective: objective.name(),
        request_sha256,
        constants,
        coordinates: (0..space.dimension())
            .map(|j| ResolvedCoordinate {
                label: space.labels[j].clone(),
                low: space.low[j],
                high: space.high[j],
                unit: space.unit[j],
                start: space.start[j],
            })
            .collect(),
        held: space.held.clone(),
        stop: end.stop,
        run_stops: end.run_stops,
        convergence,
        totals,
        origin_attribution: OriginAttribution {
            best_ever: best.origin.clone(),
            representatives: inventory
                .iter()
                .map(|basin| basin.representative.origin.clone())
                .collect(),
            polished: Vec::new(),
        },
        best,
        inventory,
        search_spread,
        generations: context.generations,
        polish: None,
        block_evaluations: None,
        archive: ArchiveRecord {
            filename: ARCHIVE_FILENAME.into(),
            candidate_schema: GLOBAL_SEARCH_CANDIDATE_SCHEMA.into(),
            rows: context.archive.len(),
            sha256: format!("{:x}", Sha256::digest(archive_text.as_bytes())),
        },
        archive_rows: context.archive,
        archive_header: Some(header),
        steps: context.steps,
        local_searches: Vec::new(),
        exchanges: Vec::new(),
    })
}

fn failure_summary(archive: &[Candidate]) -> String {
    let mut counts: BTreeMap<&str, usize> = BTreeMap::new();
    for candidate in archive {
        if let Some(reason) = candidate.outcome.failure() {
            *counts.entry(reason.label()).or_default() += 1;
        }
    }
    counts
        .iter()
        .map(|(reason, count)| format!("{count} {reason}"))
        .collect::<Vec<_>>()
        .join(", ")
}

/// Proven scale profiling's setup (issue #306, stage 6): the coordinate must be searched, and its
/// parameter a proven pure output scale of one endpoint; refused by name otherwise.
fn scale_profiler(
    plan: &ExecutableModelPlan,
    space: &SearchSpace,
    profile: &ScaleProfileSpec,
) -> Result<objective::ScaleProfiler> {
    let coordinate = find_coordinate(
        "global search: scale_profile, among the searched coordinates",
        &space.coordinates,
        Some(plan),
        &profile.target,
    )?;
    let parameter = match &space.coordinates[coordinate] {
        ChartCoordinate {
            target: CoordinateTarget::Parameter { id },
            law: ChartLaw::Domain(mantra_model::ParameterDomain::Positive),
            ..
        } => id.0.as_str(),
        other => {
            return Err(MantraError::Validation(format!(
                "global search: scale_profile names {}, which is not a positive parameter",
                other.target
            )))
        }
    };
    let separation = mantra_model::scale_separation::prove_scale_separation(&plan.model, parameter)
        .map_err(|reason| {
            MantraError::Validation(format!(
                "global search: scale_profile_not_proven: {parameter} is not a proven pure output \
                 scale of one endpoint ({reason:?})"
            ))
        })?;
    let endpoint =
        plan.endpoint_index(Some(&mantra_types::SemanticId(separation.endpoint.clone())))?;
    let sigma_parameter = match &plan.model.endpoints[endpoint].likelihood {
        mantra_model::ObservationLikelihood::ProportionalNormal { sigma_prop } => {
            Some(sigma_prop.clone())
        }
        _ => None,
    };
    Ok(objective::ScaleProfiler {
        coordinate,
        separation,
        endpoint,
        sigma_parameter,
        rule: profile.rule,
    })
}

/// A mixture and a FREM model are searched as any single-level plan is: their class weights, joint
/// covariance rows and covariate means are coordinates of the same chart, and a candidate is
/// scored by the same evaluation (issue #308). A mixture alone has no closed-form scale profile
/// (`gage`): its records have one prediction a class.
fn refuse_scale_profile(plan: &ExecutableModelPlan, request: &GlobalSearchRequest) -> Result<()> {
    let declared = match &request.algorithm {
        SearchAlgorithm::Gage(spec) => spec.engineering.scale_profile.is_some(),
        SearchAlgorithm::CmaEs(_) | SearchAlgorithm::Multistart(_) | SearchAlgorithm::Ess(_) => {
            false
        }
    };
    if declared && plan.population_mixture.is_some() {
        return Err(MantraError::Unsupported(
            "global search: scale_profile solves for the scale from one eta = 0 prediction a \
             record, and a population mixture has one for each class, weighted by class \
             probabilities that depend on the scale; search the coordinate without a profile"
                .into(),
        ));
    }
    Ok(())
}

/// Runs a population search as a fit: `fit_with_optimizer`'s arm for `gage` and `cma-es`.
/// `caller_policy` is the policy the caller gave, which a polish fit resolves for itself.
pub(crate) fn run(
    optimizer: OptimizerKind,
    initial: &ExecutableModelPlan,
    population: &SegmentedPopulation,
    caller_policy: &RuntimePolicy,
    policy: &RuntimePolicy,
    config: &FitConfig,
) -> Result<FitResult> {
    let name = optimizer.spec().name;
    let Some(request) = config.global_search.as_deref() else {
        return Err(MantraError::Validation(format!(
            "the {name} optimizer is a population search and needs a search request \
             (FitConfig::global_search; `mantra fit --search-request`)"
        )));
    };
    request.validate()?;
    if request.algorithm.optimizer() != optimizer {
        return Err(MantraError::Validation(format!(
            "the fit names the {name} optimizer but its search request declares the {} \
             algorithm",
            request.algorithm.label()
        )));
    }
    refuse_scale_profile(initial, request)?;
    mantra_engine::eval_counts::reset();
    crate::metric_blocks::clear_closure_cache();
    let field = crate::geometric_uncertainty::PopulationMetricField::new_with_approximation(
        initial,
        population,
        policy,
        config.marginal_approximation,
        crate::geometric_uncertainty::ExperimentalMetricKind::ObservedLaplaceHessian,
        config.finite_difference_step,
        0.0,
    )?;
    let floor = config.covariance_pivot_floor()?;
    let space = SearchSpace::resolve(&field, initial, request, floor)?;
    let scale = match &request.algorithm {
        SearchAlgorithm::Gage(spec) => spec
            .engineering
            .scale_profile
            .as_ref()
            .map(|profile| scale_profiler(initial, &space, profile))
            .transpose()?,
        SearchAlgorithm::CmaEs(_) | SearchAlgorithm::Multistart(_) | SearchAlgorithm::Ess(_) => {
            None
        }
    };
    let population_prior = config
        .population_prior
        .as_deref()
        .map(|document| {
            crate::population_prior::ResolvedPopulationPrior::resolve(document, initial)
                .map(std::sync::Arc::new)
        })
        .transpose()?;
    let objective = objective::PopulationObjective {
        field: &field,
        space: &space,
        population,
        policy,
        approximation: config.marginal_approximation,
        covariance_pivot_floor: floor,
        scale,
        population_prior: population_prior.clone(),
    };
    // eSS's local fits (issue #418): fresh fits from points of the search, as a polish fit is.
    let local_config = FitConfig {
        global_search: None,
        trust_region_step: crate::conventional_trust_region::anchored_at(
            &config.trust_region_step,
            &field,
        )?,
        ..config.clone()
    };
    let local_solver = match &request.algorithm {
        SearchAlgorithm::Ess(EssSpec {
            local: Some(local), ..
        }) => Some(FitLocalSolver {
            optimizer: local.optimizer,
            config: FitConfig {
                max_iterations: local.max_iterations,
                ..local_config.clone()
            },
            field: &field,
            space: &space,
            population,
            policy: caller_policy,
        }),
        _ => None,
    };
    let outcome = search_with_local(
        &objective,
        &space,
        request,
        SearchOptions {
            threads: policy.num_threads,
            record_steps: false,
        },
        local_solver
            .as_ref()
            .map(|solver| solver as &dyn LocalSolver),
    )?;
    let mut report = outcome.report;
    let mut collector = crate::block_evaluations::BlockEvaluations::default();
    for candidate in &report.archive_rows {
        if let Outcome::Failed {
            reason: FailureReason::ModeSearchStoppedShort,
            unconverged_blocks,
            ..
        } = &candidate.outcome
        {
            collector.record_unconverged(population.subjects.len(), unconverged_blocks);
        }
    }
    let statement = |report: &GlobalSearchReport| {
        format!(
            "population_search: {} ({}) ranked {} candidates by {} and stopped on {}; {}",
            name,
            report.algorithm,
            report.totals.evaluated,
            report.objective,
            report.stop.label(),
            report.convergence
        )
    };
    let Some(polish) = request.polish.clone() else {
        let plan = field.apply_coordinates(&space.full(&report.best.point))?;
        let mut result = crate::finalize::finalize_result(
            (name, "none (population search)"),
            plan,
            population,
            policy,
            config,
            outcome.converged,
            Vec::new(),
            &BTreeMap::new(),
            None,
            None,
            population_prior.as_ref(),
            None,
        )?;
        // A population search accepts no steps from a point: its path is its start and its
        // reported point (issue #225).
        crate::objective_trace::close_without_steps(
            crate::objective_trace::initial_point_of(initial, population, policy, config),
            &mut result,
            crate::objective_trace::TraceKind::PopulationSearch,
        );
        report.block_evaluations = mantra_information::block_evaluations::report(
            &collector,
            mantra_information::BlockKind::Subject,
            population.subjects.len(),
            &mantra_information::block_evaluations::of_population_evaluation(
                &result.population_evaluation,
            ),
            mantra_information::BlockReader::GlobalSearch,
        );
        if let Some(record) = &report.block_evaluations {
            result
                .boundary_diagnostics
                .extend(record.messages.iter().cloned());
        }
        result.boundary_diagnostics.insert(0, statement(&report));
        result.global_search = Some(Box::new(report));
        return Ok(result);
    };
    // Polish: fresh local fits from the best basins' representatives. Nothing of the search is
    // carried as optimizer state; each fit recomputes modes, metric, audits from scratch.
    let polish_config = FitConfig {
        global_search: None,
        trust_region_step: crate::conventional_trust_region::anchored_at(
            &config.trust_region_step,
            &field,
        )?,
        ..config.clone()
    };
    let representatives = polish_representatives(request, &report, &polish);
    let of = representatives.len();
    let mut fits = Vec::new();
    for (basin, representative) in representatives.into_iter().enumerate() {
        // Live status only (issue #417).
        mantra_exec::progress::search(&mantra_exec::progress::SearchEvent::Polish {
            index: basin,
            of,
        });
        let start = field.apply_coordinates(&space.full(&representative.point))?;
        let fitted = crate::fit_with_optimizer(
            polish.optimizer,
            &start,
            population,
            caller_policy,
            &polish_config,
        );
        fits.push(match fitted {
            Ok(fit) => PolishedFit {
                basin,
                representative: representative.clone(),
                point: fit
                    .model
                    .compile()
                    .and_then(|plan| point_at(&plan, population, &space.coordinates))
                    .ok(),
                result: Some(Box::new(fit)),
                structured_result: None,
                failure: None,
            },
            Err(error) => PolishedFit {
                basin,
                representative: representative.clone(),
                point: None,
                result: None,
                structured_result: None,
                failure: Some(error.to_string()),
            },
        });
    }
    let PolishSelection {
        selected,
        reported,
        alternative_optima,
        same_optimum,
    } = select_polished(
        &fits
            .iter()
            .map(|fit| PolishSummary {
                fit: fit
                    .result
                    .as_ref()
                    .map(|result| (result.converged, result.objective)),
                point: fit.point.as_deref(),
            })
            .collect::<Vec<_>>(),
        request,
        &polish,
        &space,
    );
    report.origin_attribution.polished = fits
        .iter()
        .map(|fit| fit.representative.origin.clone())
        .collect();
    let Some(reported) = reported else {
        // Every polish fit failed: the search's own point is reported, unconverged.
        let plan = field.apply_coordinates(&space.full(&report.best.point))?;
        let mut result = crate::finalize::finalize_result(
            (name, "none (population search)"),
            plan,
            population,
            policy,
            config,
            false,
            Vec::new(),
            &BTreeMap::new(),
            None,
            None,
            population_prior.as_ref(),
            None,
        )?;
        // A population search accepts no steps from a point: its path is its start and its
        // reported point (issue #225).
        crate::objective_trace::close_without_steps(
            crate::objective_trace::initial_point_of(initial, population, policy, config),
            &mut result,
            crate::objective_trace::TraceKind::PopulationSearch,
        );
        result.boundary_diagnostics.insert(
            0,
            format!(
                "{}; every one of the {} polish fits ({}) failed, so the search's best candidate \
                 is reported and the fit is not converged",
                statement(&report),
                fits.len(),
                polish.optimizer.spec().name
            ),
        );
        report.polish = Some(PolishReport {
            optimizer: polish.optimizer.spec().name.into(),
            fits,
            selected: None,
            alternative_optima: Vec::new(),
            same_optimum: Vec::new(),
            alternative_optimum_tolerance: polish.alternative_optimum_tolerance,
        });
        result.global_search = Some(Box::new(report));
        return Ok(result);
    };
    let mut result = *fits[reported]
        .result
        .take()
        .expect("a reported fit returned");
    let polished_by = format!(
        "{}; the result is the {} polish fit from {} {} (representative {}, origin {}){}",
        statement(&report),
        polish.optimizer.spec().name,
        if matches!(request.algorithm, SearchAlgorithm::Multistart(_)) {
            "ranked start"
        } else {
            "basin"
        },
        fits[reported].basin,
        fits[reported].representative.id,
        fits[reported].representative.origin.kind(),
        if selected.is_some() {
            String::new()
        } else {
            "; it is the lowest objective among the polish fits that returned and did not meet \
             its own convergence rule, so it is reported unconverged"
                .to_string()
        }
    );
    if !alternative_optima.is_empty() {
        let basins: BTreeSet<usize> = alternative_optima.iter().map(|&i| fits[i].basin).collect();
        result.boundary_diagnostics.push(format!(
            "alternative_optimum: converged polish fits from {} other basin(s) ({:?}) reach an \
             objective within {} of the reported one; they are reported, not merged",
            basins.len(),
            basins,
            polish.alternative_optimum_tolerance
        ));
    }
    result.boundary_diagnostics.insert(0, polished_by);
    result.optimizer = name.into();
    report.polish = Some(PolishReport {
        optimizer: polish.optimizer.spec().name.into(),
        fits,
        selected: selected.is_some().then_some(reported),
        alternative_optima,
        same_optimum,
        alternative_optimum_tolerance: polish.alternative_optimum_tolerance,
    });
    result.global_search = Some(Box::new(report));
    Ok(result)
}

/// A local fit from a point of the search (issue #418): `fit_with_optimizer` from the plan at the
/// point, its end point read back in the search's coordinates.
struct FitLocalSolver<'a> {
    optimizer: OptimizerKind,
    config: FitConfig,
    field: &'a crate::geometric_uncertainty::PopulationMetricField<'a>,
    space: &'a SearchSpace,
    population: &'a SegmentedPopulation,
    policy: &'a RuntimePolicy,
}

impl LocalSolver for FitLocalSolver<'_> {
    fn name(&self) -> String {
        self.optimizer.spec().name.into()
    }

    fn solve(&self, start: &[f64]) -> LocalSolve {
        let failed = |failure: String| LocalSolve {
            point: None,
            objective: None,
            converged: false,
            iterations: 0,
            failure: Some(objective::truncate(failure)),
        };
        let plan = match self.field.apply_coordinates(&self.space.full(start)) {
            Ok(plan) => plan,
            Err(error) => return failed(error.to_string()),
        };
        let fit = match crate::fit_with_optimizer(
            self.optimizer,
            &plan,
            self.population,
            self.policy,
            &self.config,
        ) {
            Ok(fit) => fit,
            Err(error) => return failed(error.to_string()),
        };
        let point = fit
            .model
            .compile()
            .and_then(|plan| point_at(&plan, self.population, &self.space.coordinates));
        match point {
            Ok(point) => LocalSolve {
                point: Some(point),
                objective: Some(fit.objective),
                converged: fit.converged,
                iterations: fit.iterations.len(),
                failure: None,
            },
            Err(error) => failed(error.to_string()),
        }
    }
}

/// The polish's starts: multistart fits from its best starts by their score, a failed start
/// never; the others from their inventory's basin representatives.
/// The candidates a declared polish fits from: multistart's best-scored starts (a failed start is
/// never one), or a search's basin representatives, best first.
pub fn polish_representatives(
    request: &GlobalSearchRequest,
    report: &GlobalSearchReport,
    polish: &PolishSpec,
) -> Vec<NamedCandidate> {
    match &request.algorithm {
        SearchAlgorithm::Multistart(_) => {
            let mut finite: Vec<&Candidate> = report
                .archive_rows
                .iter()
                .filter(|c| c.value().is_some())
                .collect();
            finite.sort_by(|a, b| rank_order(a, b));
            finite
                .into_iter()
                .take(polish.representatives)
                .filter_map(NamedCandidate::of)
                .collect()
        }
        _ => report
            .inventory
            .iter()
            .take(polish.representatives)
            .map(|entry| entry.representative.clone())
            .collect(),
    }
}

/// One polish fit as the selection reads it: `(converged, objective)` where it returned, and its
/// point in the searched coordinates where that could be read.
pub struct PolishSummary<'a> {
    pub fit: Option<(bool, f64)>,
    pub point: Option<&'a [f64]>,
}

/// Which polish fit the result is, and what the others are to it.
pub struct PolishSelection {
    /// The reported fit, where it met its own convergence rule.
    pub selected: Option<usize>,
    /// The fit reported: the lowest objective among those that returned, converged or not.
    pub reported: Option<usize>,
    pub alternative_optima: Vec<usize>,
    pub same_optimum: Vec<usize>,
}

pub fn select_polished(
    fits: &[PolishSummary<'_>],
    request: &GlobalSearchRequest,
    polish: &PolishSpec,
    space: &SearchSpace,
) -> PolishSelection {
    let converged_fits: Vec<(usize, f64)> = fits
        .iter()
        .enumerate()
        .filter_map(|(i, fit)| {
            let (converged, objective) = fit.fit?;
            converged.then_some((i, objective))
        })
        .collect();
    // The lowest objective among the fits that returned is reported, converged or not: a fit
    // that met its own stop test is never preferred to a lower one that did not (#329: on the
    // Fujita benchmark one polish met its test on a plateau at a cost of 10262 while another
    // reached 650 on its iteration budget). Its convergence is its own.
    let reported = fits
        .iter()
        .enumerate()
        .filter_map(|(i, fit)| Some((i, fit.fit?.1)))
        .min_by(|a, b| a.1.total_cmp(&b.1).then(a.0.cmp(&b.0)))
        .map(|(i, _)| i);
    let selected = reported.filter(|&i| fits[i].fit.is_some_and(|(converged, _)| converged));
    // A converged fit from another basin at the selected objective is an alternative optimum
    // only where it is somewhere else: within the cluster radius it is the same optimum, reached
    // from two basins.
    let radius = match &request.algorithm {
        SearchAlgorithm::Multistart(spec) => spec.same_optimum_radius,
        _ => request
            .inventory
            .map_or(0.0, |inventory| inventory.cluster_radius),
    };
    let (alternative_optima, same_optimum): (Vec<usize>, Vec<usize>) = match selected {
        Some(chosen) => {
            let value = fits[chosen].fit.expect("a selected fit returned").1;
            let agreeing: Vec<usize> = converged_fits
                .iter()
                .filter(|(i, objective)| {
                    *i != chosen
                        && (objective - value).abs() <= polish.alternative_optimum_tolerance
                })
                .map(|(i, _)| *i)
                .collect();
            agreeing
                .into_iter()
                .partition(|&i| match (fits[i].point, fits[chosen].point) {
                    (Some(a), Some(b)) => space.distance(a, b) > radius,
                    // A point that could not be read is not merged.
                    _ => true,
                })
        }
        None => (Vec::new(), Vec::new()),
    };
    PolishSelection {
        selected,
        reported,
        alternative_optima,
        same_optimum,
    }
}

/// `config` with, for a population search, a small request over the plan's free fixed-effect
/// coordinates (each within 0.05 of the package's value, two generations of four), so that a
/// harness running every optimizer runs the searches too; unchanged for any other optimizer.
/// Not a recommended configuration: a request is always declared for the model it searches.
#[doc(hidden)]
pub fn probe_config(
    optimizer: OptimizerKind,
    plan: &ExecutableModelPlan,
    config: &FitConfig,
) -> FitConfig {
    if optimizer == OptimizerKind::GroupLasso {
        // A penalized fit needs its request (issue #368): one group of the plan's first free
        // real-domain fixed effect at a small penalty. A plan with none has no penalized fit,
        // and the fitter says so.
        let coefficient = plan
            .free_fixed_parameter_ids()
            .iter()
            .find(|id| {
                plan.model.parameters.iter().any(|parameter| {
                    parameter.id == **id && parameter.domain == mantra_model::ParameterDomain::Real
                })
            })
            .map(|id| id.0.clone())
            .unwrap_or_else(|| "no_real_domain_fixed_effect".into());
        return FitConfig {
            group_lasso: Some(Box::new(crate::group_lasso::GroupLassoRequest {
                groups: vec![crate::group_lasso::GroupLassoGroup {
                    id: "probe".into(),
                    parameters: vec![coefficient],
                    weight: None,
                }],
                lambda: 1e-3,
                units: Default::default(),
                max_iterations: 100,
            })),
            ..config.clone()
        };
    }
    if !optimizer.is_population_search() {
        return config.clone();
    }
    let coordinates = plan
        .chart_coordinates(&[mantra_model::chart_coordinate::ChartBlock::Fixed])
        .into_iter()
        .zip(crate::chart_units::fixed_chart_units(plan))
        .map(|(coordinate, unit)| CoordinateBox {
            target: coordinate.target,
            range: CoordinateRange::chart_offset(-0.05, 0.05),
            // A search asks for the unit of a coordinate that has none of its own.
            scale: (unit == crate::chart_units::ChartUnit::OwnEntry).then_some(1.0),
        })
        .collect();
    let algorithm = match optimizer {
        OptimizerKind::Gage => SearchAlgorithm::Gage(GageSpec {
            population: 4,
            elite_fraction: 0.5,
            max_parents: 4,
            archive_size: 2,
            initial_population: InitialPopulation::Uniform,
            include_package_start: true,
            crossover: Crossover::Uniform { split: 0.5 },
            mutation: Mutation::RandomReset {
                per_gene_probability: 0.1,
            },
            engineering: Engineering::default(),
        }),
        OptimizerKind::Multistart => SearchAlgorithm::Multistart(MultistartSpec {
            starts: 3,
            include_package_start: true,
            same_optimum_radius: 0.01,
        }),
        OptimizerKind::CmaEs => SearchAlgorithm::CmaEs(CmaEsSpec {
            population: Some(4),
            initial_step: 0.02,
            initial_mean: InitialMean::PackageStart,
            constants: None,
            restarts: Restarts::None,
            injection: CmaInjection::default(),
        }),
        OptimizerKind::Ess => SearchAlgorithm::Ess(EssSpec {
            refset_size: 3,
            diverse_points: 3,
            include_package_start: true,
            go_beyond: true,
            stagnation: 20,
            proximity: 1e-3,
            local: None,
            cooperation: None,
        }),
        other => unreachable!(
            "{} is not a population search (returned above)",
            other.name()
        ),
    };
    // Multistart's local fits are its polish: four starts, each fitted by `rtr`.
    let multistart = optimizer == OptimizerKind::Multistart;
    // eSS ends on its budget, so its result is always a polish fit of its best basin.
    let ess = optimizer == OptimizerKind::Ess;
    FitConfig {
        global_search: Some(Box::new(GlobalSearchRequest {
            schema_version: GLOBAL_SEARCH_REQUEST_SCHEMA.into(),
            algorithm,
            coordinates,
            held: HeldCoordinates::PackageValues,
            box_policy: BoxPolicy::Reflect,
            budget: SearchBudget {
                evaluations: if multistart { 4 } else { 8 },
            },
            seed: 306,
            stops: (!multistart && !ess).then_some(SearchStops {
                sigma_tolerance: 1e-12,
                flat_window: 2,
                flat_resolution: 0.0,
                max_consecutive_refusals: 1,
            }),
            inventory: ess.then_some(InventorySpec {
                cluster_radius: 0.01,
                value_quantile: 1.0,
            }),
            polish: (multistart || ess).then_some(PolishSpec {
                optimizer: OptimizerKind::Rtr,
                representatives: if multistart { 4 } else { 1 },
                alternative_optimum_tolerance: 0.0,
            }),
        })),
        ..config.clone()
    }
}

/// [`probe_config`] with an inventory and an `rtr` polish of the best basin, for a harness whose
/// assertion is about the fitted estimate.
#[doc(hidden)]
pub fn polished_probe_config(
    optimizer: OptimizerKind,
    plan: &ExecutableModelPlan,
    config: &FitConfig,
) -> FitConfig {
    let mut probe = probe_config(optimizer, plan, config);
    if optimizer == OptimizerKind::Multistart {
        return probe;
    }
    if let Some(request) = probe.global_search.as_deref_mut() {
        request.inventory = Some(InventorySpec {
            cluster_radius: 0.01,
            value_quantile: 1.0,
        });
        request.polish = Some(PolishSpec {
            optimizer: OptimizerKind::Rtr,
            representatives: 1,
            alternative_optimum_tolerance: 0.0,
        });
    }
    probe
}

/// The values of `targets` at `plan`'s own point: a seed taken from a fitted model (an attempt's
/// estimates, issue #306), on a single-level plan or a structured one (issue #314). A target the
/// plan has no coordinate for is refused.
pub fn seed_values_at(
    plan: &ExecutableModelPlan,
    population: &SegmentedPopulation,
    targets: &[CoordinateTarget],
) -> Result<Vec<SeedValue>> {
    let (coordinates, values) = chart_at(plan, population)?;
    targets
        .iter()
        .map(|target| {
            let index = find_coordinate(
                "global search: the seed's model",
                &coordinates,
                Some(plan),
                target,
            )?;
            Ok(SeedValue {
                target: target.clone(),
                value: ScaledValue::Chart(values[index]),
            })
        })
        .collect()
}

/// `plan`'s own point in the coordinates of another plan of the same model.
fn point_at(
    plan: &ExecutableModelPlan,
    population: &SegmentedPopulation,
    coordinates: &[ChartCoordinate],
) -> Result<Vec<f64>> {
    let (own, values) = chart_at(plan, population)?;
    values_in(&own, &values, coordinates)
}

/// The values of `coordinates` at `chart`'s own point.
fn values_of(chart: &dyn SearchChart, coordinates: &[ChartCoordinate]) -> Result<Vec<f64>> {
    values_in(
        &chart.chart_coordinates()?,
        &chart.coordinates()?,
        coordinates,
    )
}

fn values_in(
    own: &[ChartCoordinate],
    values: &[f64],
    coordinates: &[ChartCoordinate],
) -> Result<Vec<f64>> {
    coordinates
        .iter()
        .map(|coordinate| {
            own.iter()
                .position(|c| c.is_same_place(&coordinate.target))
                .map(|index| values[index])
                .ok_or_else(|| {
                    MantraError::Validation(format!(
                        "global search: the fitted model has no coordinate for {}",
                        coordinate.target
                    ))
                })
        })
        .collect()
}

/// `plan`'s chart and its point there, in the order of its latent structure's closure.
fn chart_at(
    plan: &ExecutableModelPlan,
    population: &SegmentedPopulation,
) -> Result<(Vec<ChartCoordinate>, Vec<f64>)> {
    let structure = mantra_engine::latent_structure(plan, "seed_values_at")?;
    if structure == mantra_engine::LatentStructure::SingleLevel {
        let policy = RuntimePolicy::default();
        let field = crate::geometric_uncertainty::PopulationMetricField::new(
            plan,
            population,
            &policy,
            crate::geometric_uncertainty::ExperimentalMetricKind::ObservedLaplaceHessian,
            1e-4,
            0.0,
        )?;
        return Ok((field.chart_coordinates(), field.coordinates()?));
    }
    // An occasion- or group-level plan's chart (issue #314).
    let chart = structured::StructuredChart {
        structure,
        base: plan,
    };
    Ok((
        SearchChart::chart_coordinates(&chart)?,
        SearchChart::coordinates(&chart)?,
    ))
}
