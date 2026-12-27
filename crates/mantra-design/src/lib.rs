//! Decision analysis over a fitted model (issue #66): choose an intervention (dose amount,
//! interval, lag, a banded dosing policy) that meets declared exposure/response targets.
//!
//! A decision is *applied to an event scenario*; it is not a model parameter and not a random
//! effect, so the scientific model's hash is unchanged by any decision request. Candidates are
//! materialised into ordinary event documents, scored with the #64 derived-metric layer, and
//! reported with their own fingerprints, every criterion value, its margin, and structured
//! failures.

mod bind;
mod covariance;
mod evaluate;
mod factor;
pub mod mie_be;
mod optimize;
mod pareto_search;
mod reoptimize;
pub mod report;
pub mod request;
pub mod sampling;
pub mod sensitivity;
mod units;
pub mod virtual_population;
mod worlds;

pub use report::{
    ActiveDecisionBound, Assignment, BandDpResult, BindingSummary, CandidateResult,
    CandidateStatus, CriterionResult, DecisionGrid, DecisionGridAxis, DecisionProvenance,
    DecisionReport, Denominators, GroupTable, NotOkRealisation, OptimizationResult, ScanCheck,
    Selection, SelectionStatus, StartResult, DECISION_GRID_ORDER, DECISION_REPORT_SCHEMA,
    NOT_OK_REALISATIONS_NAMED,
};
pub use request::{
    BandDpSpec, Combination, Condition, Criterion, DecisionDomain, DecisionKind, DecisionPolicy,
    DecisionRequest, DecisionVariable, Direction, DoseSelector, ErrorKind, ErrorReduction,
    MetricRef, OrderedBands, ParameterTreatment, Relation, Role, Scope, SensitivitySpec, Statistic,
    Strategy, Summary, DECISION_REQUEST_SCHEMA,
};

pub use sensitivity::{
    Coordinate, CriterionSensitivity, DecisionSensitivityReport, TopologyFinding,
    DECISION_SENSITIVITY_REPORT_SCHEMA,
};

pub use evaluate::UncertaintyInputs;
use evaluate::{enumerate_assignments, select, Context};
use mantra_data::{
    canonical_hash, compile_event_document, scenario_fingerprint, CanonicalEventDocument,
};
use mantra_model::{ExecutableModelPlan, RuntimePolicy};
use mantra_types::{MantraError, Result};
pub use virtual_population::{
    VirtualPatientEntry, VirtualPopulationReport, VirtualPopulationSource, VPOP_WEIGHT_SCALE,
};

/// The gradient of every criterion of `request` with respect to its decision coordinates at
/// `point` (default: the `initial` of a single continuous decision), with a differentiability
/// certificate per criterion (issue #66 stage 3).
pub fn decision_sensitivities(
    plan: &ExecutableModelPlan,
    template: &CanonicalEventDocument,
    request: &DecisionRequest,
    point: Option<&Assignment>,
    policy: &RuntimePolicy,
    model_hash: &str,
) -> Result<DecisionSensitivityReport> {
    decision_sensitivities_with(
        plan,
        template,
        request,
        point,
        policy,
        model_hash,
        &UncertaintyInputs::default(),
    )
}

/// [`decision_sensitivities`] under an epistemic treatment: the criterion and its gradient are
/// aggregated over the supplied worlds.
pub fn decision_sensitivities_with(
    plan: &ExecutableModelPlan,
    template: &CanonicalEventDocument,
    request: &DecisionRequest,
    point: Option<&Assignment>,
    policy: &RuntimePolicy,
    model_hash: &str,
    inputs: &UncertaintyInputs,
) -> Result<DecisionSensitivityReport> {
    Context::build_with(plan, template, request, policy, model_hash, true, inputs)?
        .sensitivities(point)
}

/// Runs a decision request against a compiled plan and a template event scenario.
///
/// `model_hash` is the package's semantic hash; it is echoed, never recomputed from the request.
pub fn run_decision(
    plan: &ExecutableModelPlan,
    template: &CanonicalEventDocument,
    request: &DecisionRequest,
    policy: &RuntimePolicy,
    model_hash: &str,
) -> Result<DecisionReport> {
    run_decision_with(
        plan,
        template,
        request,
        policy,
        model_hash,
        &UncertaintyInputs::default(),
    )
}

/// [`run_decision`] with the epistemic inputs of a non-point `parameter_treatment`: the outer
/// parameter draws of a #24 uncertainty report and/or structural scenario models (issue #66 stage
/// 5). Inputs the treatment does not use are an error.
pub fn run_decision_with(
    plan: &ExecutableModelPlan,
    template: &CanonicalEventDocument,
    request: &DecisionRequest,
    policy: &RuntimePolicy,
    model_hash: &str,
    inputs: &UncertaintyInputs,
) -> Result<DecisionReport> {
    policy.validate()?;
    let ctx = Context::build_with(plan, template, request, policy, model_hash, false, inputs)?;
    run_in(&ctx, plan, template, request, policy, model_hash)
}

/// [`run_decision`] over a prevalence-weighted virtual population (issue #452): the VPop report
/// and the cohort ledger's bytes the request's `virtual_population` names by digest. Every
/// candidate is evaluated over the same virtual patients, each applied to the plan as its fixed
/// coordinates with no latent effect, and every criterion is reduced by their prevalence weights.
pub fn run_decision_over_virtual_population(
    plan: &ExecutableModelPlan,
    template: &CanonicalEventDocument,
    request: &DecisionRequest,
    policy: &RuntimePolicy,
    model_hash: &str,
    vpop: &mantra_qsp::vpop::VpopReport,
    ledger: &[u8],
) -> Result<DecisionReport> {
    policy.validate()?;
    let layer = virtual_population::prepare(plan, request, model_hash, vpop, ledger)?;
    let ctx = Context::build_over_virtual_population(
        plan, template, request, policy, model_hash, false, layer,
    )?;
    run_in(&ctx, plan, template, request, policy, model_hash)
}

/// [`decision_sensitivities`] over a prevalence-weighted virtual population (issue #452): each
/// criterion's gradient is the weighted sum of the virtual patients' gradients, every weight held
/// fixed.
#[allow(clippy::too_many_arguments)]
pub fn decision_sensitivities_over_virtual_population(
    plan: &ExecutableModelPlan,
    template: &CanonicalEventDocument,
    request: &DecisionRequest,
    point: Option<&Assignment>,
    policy: &RuntimePolicy,
    model_hash: &str,
    vpop: &mantra_qsp::vpop::VpopReport,
    ledger: &[u8],
) -> Result<DecisionSensitivityReport> {
    let layer = virtual_population::prepare(plan, request, model_hash, vpop, ledger)?;
    Context::build_over_virtual_population(
        plan, template, request, policy, model_hash, true, layer,
    )?
    .sensitivities(point)
}

fn run_in(
    ctx: &Context,
    plan: &ExecutableModelPlan,
    template: &CanonicalEventDocument,
    request: &DecisionRequest,
    policy: &RuntimePolicy,
    model_hash: &str,
) -> Result<DecisionReport> {
    let template_fingerprint = scenario_fingerprint(&compile_event_document(template)?)?;

    let mut group_tables = Vec::new();
    let mut band_dp = None;
    let mut optimization = None;
    let mut grid = None;
    let mut searched = None;
    let (candidates, selection, strategy_name) = match &request.strategy {
        Strategy::Enumerate {
            max_candidates,
            separable,
            declare_grid,
        } => {
            if *separable && *declare_grid {
                return Err(MantraError::Validation(
                    "`declare_grid` writes the candidates' grid, and a `separable` enumeration has per-band tables instead: declare one or the other".into(),
                ));
            }
            if *declare_grid {
                let arities = ctx.assignment_arities();
                grid = Some(report::DecisionGrid {
                    order: report::DECISION_GRID_ORDER.to_string(),
                    axes: arities
                        .iter()
                        .flat_map(|(id, arity, values)| {
                            let declared = request.decisions.iter().find(|d| &d.id == id);
                            (0..*arity).map(move |slot| report::DecisionGridAxis {
                                decision: id.clone(),
                                slot,
                                kind: declared
                                    .map(|d| d.kind)
                                    .expect("an arity is of a declared decision"),
                                unit: declared.map(|d| d.unit.clone()),
                                values: values.clone(),
                            })
                        })
                        .collect(),
                });
            }
            if *separable {
                let (candidates, selection, tables) = factor::separable_enumeration(ctx)?;
                group_tables = tables;
                (candidates, selection, "enumerate_separable")
            } else {
                let assignments =
                    enumerate_assignments(&ctx.assignment_arities(), *max_candidates)?;
                let candidates: Vec<CandidateResult> = assignments
                    .into_iter()
                    .enumerate()
                    .map(|(index, assignment)| ctx.evaluate_candidate(index, assignment))
                    .collect();
                let selection = select(ctx, &candidates);
                (candidates, selection, "enumerate")
            }
        }
        Strategy::OrderedBandDp(spec) => {
            let (candidates, selection, result) = factor::ordered_band_dp(ctx, spec)?;
            band_dp = Some(result);
            (candidates, selection, "ordered_band_dp")
        }
        Strategy::Optimize(spec) => {
            let (candidates, selection, result) = ctx.optimize(spec)?;
            optimization = Some(result);
            (candidates, selection, "optimize")
        }
        Strategy::Scan(spec) => {
            // Refused before any candidate runs (a Sobol' scan's points are not a grid).
            let declared = spec.declare_grid.then(|| ctx.scan_grid(spec)).transpose()?;
            let (candidates, selection) = ctx.scan(spec)?;
            grid = declared;
            (candidates, selection, "scan")
        }
        Strategy::ParetoOptimize(spec) => {
            let (candidates, selection, dominated, result) = ctx.pareto_optimize(spec)?;
            searched = Some((dominated, result));
            (candidates, selection, "pareto_optimize")
        }
    };

    let reoptimization = if request.robustness.reoptimize_per_world {
        Some(ctx.reoptimize_per_world(&candidates, &selection)?)
    } else {
        None
    };
    let decision_covariance = request
        .robustness
        .decision_covariance
        .then(|| ctx.decision_covariance());
    let mut pareto = pareto_report(ctx, &candidates, &selection);
    let mut pareto_search = None;
    if let Some((dominated, result)) = searched {
        // The archive's own dominance and duplicates, declared in the request.
        if let Some(front) = pareto.as_mut() {
            front.front = selection.front.clone();
            front.dominated = dominated;
            front.note = "The nondominated archive of the traversal in `pareto_search`: an \
approximation of the front. Costs are the objectives with their direction folded in; dominance and \
repeats are judged at the request's `archive` tolerances. Infeasible and failed candidates are \
excluded from the comparison but stay in `candidates`."
                .into();
        }
        pareto_search = Some(result);
    }
    let failed = candidates
        .iter()
        .filter(|c| c.status == CandidateStatus::Failed)
        .count();
    Ok(DecisionReport {
        schema_version: DECISION_REPORT_SCHEMA.to_string(),
        model_id: plan.model.id.clone(),
        model_hash: model_hash.to_string(),
        template_fingerprint,
        request_hash: canonical_hash(request)?,
        request: request.clone(),
        provenance: DecisionProvenance {
            strategy: strategy_name.to_string(),
            parameter_treatment: "conditional_point_estimate".into(),
            combination: format!("{:?}", request.combination),
            population: format!("{:?}", request.population),
            candidates_attempted: candidates.len(),
            candidates_failed: failed,
            worlds: ctx.worlds.len(),
            aggregation: ctx.aggregation.name(),
            threads: policy.num_threads.unwrap_or(0),
            note: "Model-informed decision evidence conditional on the fitted point estimate, the \
declared scenario and the declared population treatment; not a prescribing recommendation."
                .into(),
        },
        candidates,
        selection,
        group_tables,
        band_dp,
        optimization,
        reoptimization,
        decision_covariance,
        pareto,
        pareto_search,
        grid,
        virtual_population: ctx.vpop.as_ref().map(|layer| layer.report.clone()),
    })
}

fn pareto_report(
    ctx: &Context,
    candidates: &[CandidateResult],
    selection: &Selection,
) -> Option<report::ParetoFront> {
    if !matches!(ctx.request.combination, Combination::Pareto) {
        return None;
    }
    let feasible: Vec<&CandidateResult> = candidates
        .iter()
        .filter(|c| c.status == CandidateStatus::Evaluated && c.feasible)
        .collect();
    let (front, dominated) = evaluate::pareto_front(&feasible);
    let objectives = ctx
        .request
        .criteria
        .iter()
        .filter(|c| c.role == Role::Objective)
        .map(|c| report::ParetoObjective {
            criterion: c.id.clone(),
            direction: format!("{:?}", evaluate::objective_direction(c)).to_lowercase(),
        })
        .collect();
    let _ = selection;
    Some(report::ParetoFront {
        objectives,
        front,
        dominated,
        feasible_candidates: feasible.len(),
        note: "Candidates are compared on the declared objectives with their direction folded in \
(lower is better for every one); a candidate is dominated when another is no worse on every \
objective and strictly better on one. Exact ties stay on the front. Infeasible and failed \
candidates are excluded from the comparison but stay in `candidates`."
            .into(),
    })
}
