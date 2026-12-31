//! Population searches on occasion- and group-level plans (issue #314).
//!
//! The search is the single-level one (`super::search`, its operators, streams, stops and
//! archive unchanged); what differs is what it searches and how a candidate is scored:
//!
//! - the chart is the structure's closure's theta order (`[fixed; residual; omega; pi; rho;
//!   sigma_group]`, a group chain's `[fixed; residual; omega; sigma_tier_0; ...]`), labelled as
//!   the closures label it (`pi_log_cholesky_a_b`, `sigma_group_log_cholesky_a_b`,
//!   `sigma_tier{k}_log_cholesky_a_b`), each coordinate in its chart unit
//!   (`chart_units::laplace_closure_chart_units`);
//! - a candidate is the structure's `LaplaceContinuous` at its point, every latent mode searched
//!   cold, read through the structure's uncertainty field's own evaluation
//!   (`laplace_evaluation_at`), plus the fit's population prior; a candidate whose evaluation
//!   names a block whose search stopped short is failed with it, as on a single-level plan;
//! - a polish is a fit of the structure's own fitter with the polish optimizer, which the
//!   structure must list (`OptimizerSpec::latent_structures`), and an unpolished search reports
//!   at its best candidate through the structure's fitter with no step
//!   (`StructuredDriver::AtPoint`);
//! - an `ess` search's local fits (issue #494) are fits of the structure's own fitter too, by an
//!   optimizer the structure lists.
//!
//! Scale profiling (a gage engineering option) is refused by name: its closed-form profile and its
//! proof are an `eta = 0` construction of a single-level plan.

use std::sync::Arc;

use mantra_data::SegmentedPopulation;
use mantra_engine::LatentStructure;
use mantra_model::chart_coordinate::ChartCoordinate;
use mantra_model::{ExecutableModelPlan, RuntimePolicy};
use mantra_types::{MantraError, Result};

use super::candidate::{FailureReason, Outcome, Work};
use super::objective::{Evaluation, SearchObjective};
use super::space::{SearchChart, SearchSpace};
use super::{
    polish_representatives, search_with_local, select_polished, EssSpec, GlobalSearchReport,
    LocalSolve, LocalSolver, PolishReport, PolishSelection, PolishSummary, PolishedFit,
    SearchAlgorithm, SearchOptions,
};
use crate::any_fit::{AnyFitConfig, AnyFitResult};
use crate::chart_units::ChartUnit;
use crate::structured_line_search::StructuredDriver;
use crate::{FitConfig, OptimizerKind};

/// A structured plan's chart in its closure's theta order.
pub(crate) struct StructuredChart<'a> {
    pub(crate) structure: LatentStructure,
    pub(crate) base: &'a ExecutableModelPlan,
}

impl SearchChart for StructuredChart<'_> {
    fn chart_coordinates(&self) -> Result<Vec<ChartCoordinate>> {
        Ok(match self.structure {
            LatentStructure::GroupChain => {
                mantra_information::group_chain_theta_coordinate_targets(self.base)
            }
            LatentStructure::SegmentedOccasion => unreachable!(
                "a segmented occasion-level plan is refused before this point (issue #293)"
            ),
            LatentStructure::SingleLevel
            | LatentStructure::Occasion
            | LatentStructure::Group
            | LatentStructure::GroupOccasion => {
                self.base.chart_coordinates(&self.base.theta_blocks())
            }
        })
    }
    fn coordinates(&self) -> Result<Vec<f64>> {
        match self.structure {
            LatentStructure::GroupChain => {
                mantra_information::group_chain_theta_coordinates(self.base)
            }
            LatentStructure::SegmentedOccasion => unreachable!(
                "a segmented occasion-level plan is refused before this point (issue #293)"
            ),
            LatentStructure::SingleLevel
            | LatentStructure::Occasion
            | LatentStructure::Group
            | LatentStructure::GroupOccasion => {
                Ok(crate::read_coordinates(self.base)?.to_theta_order_vec())
            }
        }
    }
    fn apply_coordinates(&self, coordinates: &[f64]) -> Result<ExecutableModelPlan> {
        match self.structure {
            LatentStructure::GroupChain => {
                mantra_information::group_chain_model_at_theta(self.base, coordinates)
            }
            LatentStructure::SegmentedOccasion => {
                unreachable!(
                    "a segmented occasion-level plan is refused before this point (issue #293)"
                )
            }
            LatentStructure::SingleLevel
            | LatentStructure::Occasion
            | LatentStructure::Group
            | LatentStructure::GroupOccasion => crate::apply_coordinates(
                self.base,
                &crate::read_coordinates(self.base)?.with_theta_order_vec(coordinates),
            ),
        }
    }
    fn chart_units(&self, plan: &ExecutableModelPlan) -> Result<Vec<ChartUnit>> {
        crate::chart_units::laplace_closure_chart_units(plan)
    }
}

/// What one of `structure`'s Laplace blocks is.
fn block_kind(structure: LatentStructure) -> mantra_information::BlockKind {
    match structure {
        LatentStructure::SingleLevel => mantra_information::BlockKind::Subject,
        LatentStructure::Occasion => mantra_information::BlockKind::SubjectWithOccasions,
        LatentStructure::Group => mantra_information::BlockKind::Group,
        LatentStructure::GroupChain => mantra_information::BlockKind::GroupChainUnit,
        LatentStructure::GroupOccasion => mantra_information::BlockKind::GroupWithOccasions,
        LatentStructure::SegmentedOccasion => unreachable!(
            "a segmented occasion-level plan is refused before this point (issue #293)"
        ),
    }
}

/// How many Laplace blocks one evaluation of `structure` at `plan` has: a subject each on an
/// occasion-level plan, a group each on a group-level one, a top-level unit each on a chain.
fn block_total(
    structure: LatentStructure,
    plan: &ExecutableModelPlan,
    population: &SegmentedPopulation,
) -> Result<usize> {
    Ok(match structure {
        LatentStructure::SingleLevel | LatentStructure::Occasion => population.subjects.len(),
        LatentStructure::SegmentedOccasion => unreachable!(
            "a segmented occasion-level plan is refused before this point (issue #293)"
        ),
        LatentStructure::Group | LatentStructure::GroupOccasion => {
            crate::metric_blocks::group_tier_counts(plan, population)?[0]
        }
        LatentStructure::GroupChain => {
            let membership =
                mantra_engine::group_membership::resolve_group_membership(plan, population)?;
            mantra_engine::group_membership::group_chain_units(plan, &membership).len()
        }
    })
}

/// `structure`'s `LaplaceContinuous` at `plan`, every latent mode searched cold, with what the
/// evaluation says of each block: the structure's uncertainty field's own evaluation.
fn evaluate_cold(
    structure: LatentStructure,
    plan: &ExecutableModelPlan,
    population: &SegmentedPopulation,
    policy: &RuntimePolicy,
) -> Result<mantra_information::ObjectiveEvaluation> {
    use crate::any_fit::DEFAULT_LOGDET_STEP;
    const STEP: f64 = 1e-4;
    match structure {
        LatentStructure::SingleLevel => Err(MantraError::Validation(
            "a structured search scores occasion- and group-level plans".into(),
        )),
        LatentStructure::SegmentedOccasion => unreachable!(
            "a segmented occasion-level plan is refused before this point (issue #293)"
        ),
        LatentStructure::Occasion => {
            let field = crate::geometric_uncertainty_occasion::OccasionMetricField::new(
                plan,
                population,
                policy,
                crate::geometric_uncertainty_occasion::OccasionExperimentalMetricKind::ExpectedBlockProductWithVarianceComponentCrossTerms,
                STEP,
                0.0,
            )?;
            field.laplace_evaluation_at(&field.coordinates()?)
        }
        LatentStructure::Group => {
            let field = crate::geometric_uncertainty_group::GroupMetricField::new(
                plan,
                population,
                policy,
                crate::geometric_uncertainty_group::GroupExperimentalMetricKind::ExpectedBlockProductWithVarianceComponentCrossTerms,
                STEP,
                DEFAULT_LOGDET_STEP,
                0.0,
            )?;
            field.laplace_evaluation_at(&field.coordinates()?)
        }
        LatentStructure::GroupChain => {
            let field = crate::geometric_uncertainty_group_chain::GroupChainMetricField::new(
                plan,
                population,
                policy,
                crate::geometric_uncertainty_group_chain::GroupChainExperimentalMetricKind::ExpectedBlockProductWithVarianceComponentCrossTerms,
                STEP,
                DEFAULT_LOGDET_STEP,
                0.0,
            )?;
            field.laplace_evaluation_at(&field.coordinates()?)
        }
        LatentStructure::GroupOccasion => {
            let field = crate::geometric_uncertainty_group_occasion::GroupOccasionMetricField::new(
                plan,
                population,
                policy,
                crate::geometric_uncertainty_group_occasion::GroupOccasionExperimentalMetricKind::ExpectedBlockProductWithVarianceComponentCrossTerms,
                STEP,
                DEFAULT_LOGDET_STEP,
                0.0,
            )?;
            field.laplace_evaluation_at(&field.coordinates()?)
        }
    }
}

/// A structured plan's population objective under `LaplaceContinuous`, every candidate cold.
struct StructuredObjective<'a> {
    chart: &'a StructuredChart<'a>,
    space: &'a SearchSpace,
    population: &'a SegmentedPopulation,
    policy: &'a RuntimePolicy,
    covariance_pivot_floor: f64,
    population_prior: Option<Arc<crate::population_prior::ResolvedPopulationPrior>>,
}

fn failed(reason: FailureReason, detail: String) -> Outcome {
    Outcome::Failed {
        reason,
        detail: super::objective::truncate(detail),
        unconverged_blocks: Vec::new(),
    }
}

impl SearchObjective for StructuredObjective<'_> {
    fn name(&self) -> String {
        let objective = mantra_model::LAPLACE_CONTINUOUS_NAME;
        match &self.population_prior {
            None => objective.to_string(),
            Some(prior) => format!("{objective} + population prior sha256:{}", prior.digest),
        }
    }

    fn evaluates_together(&self) -> bool {
        mantra_engine::ode_batch::is_installed()
    }

    fn evaluate_together(&self, _: &[Vec<f64>]) -> Result<Vec<Evaluation>> {
        Err(MantraError::Unsupported(
            "a device takes the candidates of a single-level plan alone: this structure's blocks \
             are searched on this machine's threads"
                .into(),
        ))
    }

    fn evaluate(&self, point: &[f64]) -> Evaluation {
        let work = Work {
            evaluated: true,
            subject_evaluations: self.population.subjects.len() as u64,
            mode_iterations: 0,
        };
        let plan = match self.chart.apply_coordinates(&self.space.full(point)) {
            Ok(plan) => plan,
            Err(error) => {
                return Evaluation {
                    outcome: failed(FailureReason::EvaluationError, error.to_string()),
                    work: Work {
                        evaluated: true,
                        ..Work::default()
                    },
                }
            }
        };
        match crate::chart::covariance_pivot_refusal(&plan, self.covariance_pivot_floor) {
            Ok(None) => {}
            Ok(Some(refusal)) => {
                return Evaluation {
                    outcome: failed(FailureReason::CovariancePivotFloor, refusal),
                    work: Work {
                        evaluated: true,
                        ..Work::default()
                    },
                }
            }
            Err(error) => {
                return Evaluation {
                    outcome: failed(FailureReason::EvaluationError, error.to_string()),
                    work: Work {
                        evaluated: true,
                        ..Work::default()
                    },
                }
            }
        }
        let evaluation =
            match evaluate_cold(self.chart.structure, &plan, self.population, self.policy) {
                Ok(evaluation) => evaluation,
                Err(error) => {
                    return Evaluation {
                        outcome: failed(FailureReason::EvaluationError, error.to_string()),
                        work,
                    }
                }
            };
        let unconverged = evaluation.unconverged_blocks();
        let outcome = if !unconverged.is_empty() {
            // A biased value is not ranked: the candidate fails, carrying the blocks whose search
            // stopped short.
            Outcome::Failed {
                reason: FailureReason::ModeSearchStoppedShort,
                detail: format!(
                    "{} of {} blocks' conditional-mode searches stopped short",
                    unconverged.len(),
                    evaluation.blocks.len()
                ),
                unconverged_blocks: unconverged,
            }
        } else if !evaluation.objective.is_finite() {
            failed(
                FailureReason::NonfiniteValue,
                format!("the objective is {}", evaluation.objective),
            )
        } else {
            match &self.population_prior {
                None => Outcome::Finite {
                    value: evaluation.objective,
                },
                Some(prior) => match prior.value_at_plan(&plan) {
                    Ok(prior) => Outcome::Finite {
                        value: evaluation.objective + prior,
                    },
                    Err(error) => failed(FailureReason::EvaluationError, error.to_string()),
                },
            }
        };
        Evaluation { outcome, work }
    }
}

/// Refuses, by name, a search request a structured plan cannot run: scale profiling, and a polish
/// optimizer the structure does not list.
pub(crate) fn validate_structured_request(
    structure: LatentStructure,
    config: &FitConfig,
) -> Result<()> {
    let Some(request) = config.global_search.as_deref() else {
        return Ok(());
    };
    let lists = |optimizer: OptimizerKind| {
        if optimizer.spec().latent_structures.contains(&structure) {
            Ok(())
        } else {
            Err(crate::structured_line_search::structure_refusal(
                optimizer, structure,
            ))
        }
    };
    if let SearchAlgorithm::Ess(spec) = &request.algorithm {
        if let Some(local) = &spec.local {
            lists(local.optimizer)?;
        }
    }
    if let SearchAlgorithm::Gage(spec) = &request.algorithm {
        if spec.engineering.scale_profile.is_some() {
            return Err(MantraError::Unsupported(format!(
                "global search: scale_profile is not read on a {} plan: its closed-form profile \
                 and its proof are an eta = 0 construction of a single-level plan (issue #314)",
                structure.name()
            )));
        }
    }
    if let Some(polish) = &request.polish {
        lists(polish.optimizer)?;
        if polish.optimizer.is_population_search() || !polish.optimizer.fits_marginal_objective() {
            return Err(MantraError::Validation(format!(
                "global search: the polish optimizer {} does not fit a marginal objective by \
                 local steps",
                polish.optimizer.name()
            )));
        }
    }
    Ok(())
}

/// A population search on the structured plan `resolved` resolves `initial` to (issue #314; see
/// the module doc). The result is the structure's own fit, tagged, with the search's report.
pub(crate) fn run_structured(
    resolved: &AnyFitConfig,
    initial: &ExecutableModelPlan,
    population: &SegmentedPopulation,
    policy: &RuntimePolicy,
) -> Result<AnyFitResult> {
    let optimizer = resolved.optimizer();
    let structure = resolved.latent_structure();
    let config = resolved.fit_config();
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
    validate_structured_request(structure, config)?;
    config.validate_for(optimizer.spec().family, optimizer.spec().entry_point)?;
    mantra_engine::eval_counts::reset();
    crate::metric_blocks::clear_closure_cache();
    let chart = StructuredChart {
        structure,
        base: initial,
    };
    let floor = config.covariance_pivot_floor()?;
    let space = SearchSpace::resolve(&chart, initial, request, floor)?;
    let population_prior = config
        .population_prior
        .as_deref()
        .map(|document| {
            crate::population_prior::ResolvedPopulationPrior::resolve(document, initial)
                .map(Arc::new)
        })
        .transpose()?;
    let objective = StructuredObjective {
        chart: &chart,
        space: &space,
        population,
        policy,
        covariance_pivot_floor: floor,
        population_prior,
    };
    // A fit from a point of the search: nothing of the search is carried as optimizer state.
    let local_config = FitConfig {
        global_search: None,
        trust_region_step: crate::conventional_trust_region::anchored_at(
            &config.trust_region_step,
            &chart,
        )?,
        ..config.clone()
    };
    // eSS's local fits (issue #418), by the structure's own fitter (issue #494).
    let local_solver = match &request.algorithm {
        SearchAlgorithm::Ess(EssSpec {
            local: Some(local), ..
        }) => Some(StructuredLocalSolver {
            optimizer: local.optimizer,
            resolved: resolved.with_optimizer(
                local.optimizer,
                FitConfig {
                    max_iterations: local.max_iterations,
                    ..local_config.clone()
                },
            ),
            chart: &chart,
            space: &space,
            population,
            policy,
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
    let blocks_per_evaluation = block_total(structure, initial, population)?;
    for candidate in &report.archive_rows {
        if let Outcome::Failed {
            reason: FailureReason::ModeSearchStoppedShort,
            unconverged_blocks,
            ..
        } = &candidate.outcome
        {
            collector.record_unconverged(blocks_per_evaluation, unconverged_blocks);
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
    // The search's best candidate, reported by the structure's fitter with no step.
    let at_best = |report: &GlobalSearchReport, converged: bool| -> Result<AnyFitResult> {
        let plan = chart.apply_coordinates(&space.full(&report.best.point))?;
        crate::any_fit::fit_resolved_driven(
            &plan,
            population,
            policy,
            resolved,
            StructuredDriver::AtPoint {
                optimizer,
                converged,
            },
        )
    };
    let Some(polish) = request.polish.clone() else {
        let mut result = at_best(&report, outcome.converged)?;
        // The structure's fitter took no step from the best candidate: a population search's
        // path is the point it reports (issue #225).
        if let Some(d) = result.objective_decomposition_mut() {
            d.trace_kind = crate::objective_trace::TraceKind::PopulationSearch;
        }
        report.block_evaluations = mantra_information::block_evaluations::report(
            &collector,
            block_kind(structure),
            blocks_per_evaluation,
            &[],
            mantra_information::BlockReader::GlobalSearch,
        );
        if let Some(record) = &report.block_evaluations {
            for message in &record.messages {
                result.push_diagnostic(message.clone());
            }
        }
        let text = statement(&report);
        result.attach_search(name, text, report);
        return Ok(result);
    };
    // Polish: fresh structured fits from the best basins' representatives, each with nothing of
    // the search carried as optimizer state.
    let polish_resolved = resolved.with_optimizer(polish.optimizer, local_config);
    let mut fits = Vec::new();
    let representatives = polish_representatives(request, &report, &polish);
    let of = representatives.len();
    for (basin, representative) in representatives.into_iter().enumerate() {
        // Live status only (issue #417).
        mantra_exec::progress::search(&mantra_exec::progress::SearchEvent::Polish {
            index: basin,
            of,
        });
        let start = chart.apply_coordinates(&space.full(&representative.point))?;
        let fitted = crate::any_fit::fit_resolved(&start, population, policy, &polish_resolved);
        fits.push(match fitted {
            Ok(fit) => PolishedFit {
                basin,
                representative: representative.clone(),
                point: polished_point(structure, &fit, &space),
                result: None,
                structured_result: Some(Box::new(fit)),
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
                    .structured_result
                    .as_ref()
                    .map(|result| (result.converged(), result.objective())),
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
    let polish_report = |fits: Vec<PolishedFit>, selected: Option<usize>| PolishReport {
        optimizer: polish.optimizer.spec().name.into(),
        fits,
        selected,
        alternative_optima: alternative_optima.clone(),
        same_optimum: same_optimum.clone(),
        alternative_optimum_tolerance: polish.alternative_optimum_tolerance,
    };
    let Some(reported) = reported else {
        // Every polish fit failed: the search's own point is reported, unconverged.
        let mut result = at_best(&report, false)?;
        if let Some(d) = result.objective_decomposition_mut() {
            d.trace_kind = crate::objective_trace::TraceKind::PopulationSearch;
        }
        let text = format!(
            "{}; every one of the {} polish fits ({}) failed, so the search's best candidate is \
             reported and the fit is not converged",
            statement(&report),
            fits.len(),
            polish.optimizer.spec().name
        );
        report.polish = Some(polish_report(fits, None));
        result.attach_search(name, text, report);
        return Ok(result);
    };
    let mut result = *fits[reported]
        .structured_result
        .take()
        .expect("a reported fit returned");
    let text = format!(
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
        let basins: std::collections::BTreeSet<usize> =
            alternative_optima.iter().map(|&i| fits[i].basin).collect();
        result.push_diagnostic(format!(
            "alternative_optimum: converged polish fits from {} other basin(s) ({:?}) reach an \
             objective within {} of the reported one; they are reported, not merged",
            basins.len(),
            basins,
            polish.alternative_optimum_tolerance
        ));
    }
    report.polish = Some(polish_report(fits, selected.is_some().then_some(reported)));
    result.attach_search(name, text, report);
    Ok(result)
}

/// A local fit of an `ess` search from one of its points, by the structure's own fitter
/// (issue #494), its end point read back in the search's coordinates.
struct StructuredLocalSolver<'a> {
    optimizer: OptimizerKind,
    resolved: AnyFitConfig,
    chart: &'a StructuredChart<'a>,
    space: &'a SearchSpace,
    population: &'a SegmentedPopulation,
    policy: &'a RuntimePolicy,
}

impl LocalSolver for StructuredLocalSolver<'_> {
    fn name(&self) -> String {
        self.optimizer.spec().name.into()
    }

    fn solve(&self, start: &[f64]) -> LocalSolve {
        let fitted = self
            .chart
            .apply_coordinates(&self.space.full(start))
            .and_then(|plan| {
                crate::any_fit::fit_resolved(&plan, self.population, self.policy, &self.resolved)
            });
        let fit = match fitted {
            Ok(fit) => fit,
            Err(error) => return LocalSolve::failed(error.to_string()),
        };
        match polished_point(self.chart.structure, &fit, self.space) {
            Some(point) => LocalSolve {
                point: Some(point),
                objective: Some(fit.objective()),
                converged: fit.converged(),
                iterations: fit.iterations().len(),
                failure: None,
            },
            None => LocalSolve::failed(
                "the fitted model's coordinates could not be read back".to_string(),
            ),
        }
    }
}

/// A polished fit's point in the searched coordinates, where its model can be read back.
fn polished_point(
    structure: LatentStructure,
    fit: &AnyFitResult,
    space: &SearchSpace,
) -> Option<Vec<f64>> {
    let plan = fit.model().compile().ok()?;
    let chart = StructuredChart {
        structure,
        base: &plan,
    };
    super::values_of(&chart, &space.coordinates).ok()
}
