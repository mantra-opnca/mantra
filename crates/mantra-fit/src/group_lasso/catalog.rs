//! The group LASSO as a catalog optimizer (issue #368, `docs/group-lasso.md`): `mantra fit
//! --optimizer group-lasso --group-lasso-request FILE`. The library fit's solver and objective,
//! returned as a `FitResult` whose record names the estimate `lasso(<objective>)` with the
//! likelihood and the penalty apart, each group's norm and the proximal condition's residual.
//!
//! The result is a penalized estimate: every reader of a marginal fit refuses it by name
//! ([`crate::FitResult::penalized`]), and it carries no uncertainty.

use std::collections::BTreeMap;

use mantra_data::SegmentedPopulation;
use mantra_engine::SubjectModeCache;
use mantra_model::{ExecutableModelPlan, RuntimePolicy};
use mantra_types::{MantraError, Result};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

use super::fit::{lasso_objective_name, GroupLassoRequest, Layout, Whole};
use super::objective::ProductionObjective;
use super::solver::{norm, proximal_newton_traced};
use crate::geometric_uncertainty::apply_coordinates_of;
use crate::{FitConfig, FitResult, OptimizerKind};

/// The proximal condition's residual at or below which a fit that settled is converged, in the
/// penalized coordinates' units, relative to one plus the penalized objective.
pub const KKT_TOLERANCE: f64 = 1e-4;

/// The likelihood and the penalty of a penalized fit, apart.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct GroupLassoComponents {
    /// The declared objective's negative log-likelihood at the estimate.
    pub likelihood: f64,
    /// `lambda sum_g w_g ||u_g theta_g||`.
    pub penalty: f64,
    pub total: f64,
}

/// One penalized group at the estimate.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct GroupLassoGroupRecord {
    pub id: String,
    pub parameters: Vec<String>,
    pub weight: f64,
    /// `||u_g theta_g||`; exactly zero where the penalty holds the group out.
    pub norm: f64,
    pub zeroed: bool,
    /// The group's residual of the proximal condition: `||g_g + lambda w_g gamma_g /
    /// ||gamma_g|| ||` where the group is in, the excess of `||g_g||` over `lambda w_g` where it
    /// is out; `g` the likelihood's gradient in the penalized coordinates `gamma = u theta`.
    pub kkt_residual: f64,
}

/// A penalized fit's record (`FitResult::group_lasso`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct GroupLassoRecord {
    /// `lasso(<objective>)`: what the fit minimized.
    pub objective: String,
    pub components: GroupLassoComponents,
    pub lambda: f64,
    pub groups: Vec<GroupLassoGroupRecord>,
    /// Each declared unit `u`; a parameter not listed is penalized as it is.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub units: BTreeMap<String, f64>,
    /// The largest residual of the proximal condition over the groups and over every
    /// unpenalized coordinate (whose residual is its gradient).
    pub kkt_residual: f64,
    pub kkt_tolerance: f64,
    /// The proximal Newton iterations taken, and whether the iteration settled: not where the
    /// request's budget ran out, nor where no step decreased the penalized objective.
    pub iterations: usize,
    pub settled: bool,
    /// The likelihood and the penalty at every point adopted, the start first.
    pub path: Vec<[f64; 2]>,
    pub note: String,
}

const NOTE: &str = "A penalized estimate at one declared penalty: not a maximum-likelihood \
                    estimate, with no standard error, interval or information criterion. \
                    Choosing the penalty is a separate, declared procedure.";

impl FitResult {
    /// The objective a penalized fit minimized, `lasso(<objective>)` (issue #368); `None` for
    /// every other fit. A penalized estimate is not a marginal fit: what reads one refuses this
    /// by name through [`refuse_penalized`].
    pub fn penalized(&self) -> Option<&str> {
        self.group_lasso
            .as_deref()
            .map(|record| record.objective.as_str())
    }
}

/// Refuses a penalized fit on behalf of `reader`, which reads a marginal fit.
pub fn refuse_penalized(fit: &FitResult, reader: &str) -> Result<()> {
    match fit.penalized() {
        Some(objective) => Err(MantraError::Validation(penalized_refusal(
            objective, reader,
        ))),
        None => Ok(()),
    }
}

/// The one wording of that refusal.
pub fn penalized_refusal(objective: &str, reader: &str) -> String {
    format!(
        "{reader}: the fit is a penalized estimate, {objective}, not a marginal fit: its \
         coefficients are shrunk and its objective carries the penalty, so it has no standard \
         error, likelihood-ratio statistic or information criterion (issue #368); refit the \
         structure it selected without the penalty"
    )
}

pub(crate) fn fit(
    initial: &ExecutableModelPlan,
    population: &SegmentedPopulation,
    policy: &RuntimePolicy,
    config: &FitConfig,
) -> Result<FitResult> {
    let request: &GroupLassoRequest = config
        .group_lasso
        .as_deref()
        .expect("validate_for requires the request");
    request.check()?;
    if initial.frem().is_some() {
        return Err(MantraError::Unsupported(
            "the group-lasso optimizer (issue #368) shrinks covariate coefficients to zero, and a \
             FREM section has none: its covariate effects are covariances of the joint block, \
             read off by conditioning, so removing one is not a coordinate at zero"
                .into(),
        ));
    }
    if initial.population_mixture.is_some() {
        return Err(MantraError::Unsupported(
            "the group-lasso optimizer (issue #368) follows one class's Laplace term, and a \
             population mixture's objective is a weighted sum over its classes; `rtr` fits the \
             sum without the penalty"
                .into(),
        ));
    }
    let objective = ProductionObjective::new(
        initial.clone(),
        population,
        policy,
        SubjectModeCache::default(),
    )?;
    let labels = objective.labels().to_vec();
    let Layout { penalty, units } = request.layout(&labels)?;
    let (solution, stop) = proximal_newton_traced(
        &Whole(super::FollowedObjective::new(&objective)),
        &units,
        &penalty,
        request.lambda,
        objective.base(),
        request.max_iterations,
    )
    .map_err(|failure| MantraError::Numerical(format!("the group LASSO has no fit: {failure}")))?;

    // The proximal condition at the point, in the penalized coordinates.
    let gradient: Vec<f64> = stop
        .gradient
        .iter()
        .zip(&units)
        .map(|(g, u)| g / u)
        .collect();
    let residual_of = |block: &[usize], weight: f64| -> (f64, f64) {
        let size = norm(block.iter().map(|&k| units[k] * solution.x[k]));
        let threshold = request.lambda * weight;
        let residual = if size > 0.0 && threshold > 0.0 {
            norm(
                block
                    .iter()
                    .map(|&k| gradient[k] + threshold * units[k] * solution.x[k] / size),
            )
        } else if threshold > 0.0 {
            (norm(block.iter().map(|&k| gradient[k])) - threshold).max(0.0)
        } else {
            norm(block.iter().map(|&k| gradient[k]))
        };
        (size, residual)
    };
    let mut kkt_residual: f64 = 0.0;
    let mut groups = Vec::new();
    for (index, (block, &weight)) in penalty.blocks.iter().zip(&penalty.weights).enumerate() {
        let (size, residual) = residual_of(block, weight);
        kkt_residual = kkt_residual.max(residual);
        if let Some(group) = request.groups.get(index) {
            groups.push(GroupLassoGroupRecord {
                id: group.id.clone(),
                parameters: group.parameters.clone(),
                weight,
                norm: size,
                zeroed: size == 0.0,
                kkt_residual: residual,
            });
        }
    }
    let total = solution.value + solution.penalty;
    let converged = stop.settled && kkt_residual <= KKT_TOLERANCE * (1.0 + total.abs());

    let plan = apply_coordinates_of(initial, &solution.x)?;
    let name = OptimizerKind::GroupLasso.name();
    let mut result = crate::finalize::finalize_result(
        (name, "none (proximal Newton on the exact Hessian)"),
        plan,
        population,
        policy,
        config,
        converged,
        Vec::new(),
        &BTreeMap::new(),
        None,
        None,
        None,
        None,
    )?;
    crate::objective_trace::close_without_steps(
        crate::objective_trace::initial_point_of(initial, population, policy, config),
        &mut result,
        crate::objective_trace::TraceKind::PenalizedProximal,
    );
    // The fit minimized the likelihood plus the penalty; the result says so with both parts.
    let likelihood = result.objective;
    let record = GroupLassoRecord {
        objective: lasso_objective_name(&result.population_evaluation.objective_name),
        components: GroupLassoComponents {
            likelihood,
            penalty: solution.penalty,
            total: likelihood + solution.penalty,
        },
        lambda: request.lambda,
        groups,
        units: request.units.clone(),
        kkt_residual,
        kkt_tolerance: KKT_TOLERANCE,
        iterations: solution.iterations,
        settled: stop.settled,
        path: stop
            .path
            .iter()
            .map(|&(value, penalty)| [value, penalty])
            .collect(),
        note: NOTE.into(),
    };
    result.objective = record.components.total;
    result.boundary_diagnostics.insert(
        0,
        format!(
            "penalized_fit: {} at lambda {}: {} of {} group(s) held at zero; the proximal \
             condition's residual is {:.3e}{}",
            record.objective,
            record.lambda,
            record.groups.iter().filter(|group| group.zeroed).count(),
            record.groups.len(),
            record.kkt_residual,
            match &stop.no_step {
                _ if stop.settled => String::new(),
                Some(failure) => format!("; not converged: {failure}"),
                None => "; the iteration did not settle inside its budget".into(),
            }
        ),
    );
    result.group_lasso = Some(Box::new(record));
    Ok(result)
}
