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
use super::solver::{norm, proximal_newton_traced, ProximalFailure};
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
    refuse_penalized_record(fit.group_lasso.as_deref(), reader)
}

/// [`refuse_penalized`] of a fit of any structure, by its record.
pub fn refuse_penalized_record(record: Option<&GroupLassoRecord>, reader: &str) -> Result<()> {
    match record {
        Some(record) => Err(MantraError::Validation(penalized_refusal(
            &record.objective,
            reader,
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

/// Each group at the point `x`, and the largest residual of the proximal condition over the
/// groups and every unpenalized coordinate; `gradient` is the likelihood's at `x`.
pub(super) fn proximal_condition(
    request: &GroupLassoRequest,
    layout: &Layout,
    x: &[f64],
    gradient: &[f64],
) -> (Vec<GroupLassoGroupRecord>, f64) {
    let Layout { penalty, units } = layout;
    let gradient: Vec<f64> = gradient.iter().zip(units).map(|(g, u)| g / u).collect();
    let residual_of = |block: &[usize], weight: f64| -> (f64, f64) {
        let size = norm(block.iter().map(|&k| units[k] * x[k]));
        let threshold = request.lambda * weight;
        let residual = if size > 0.0 && threshold > 0.0 {
            norm(
                block
                    .iter()
                    .map(|&k| gradient[k] + threshold * units[k] * x[k] / size),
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
    (groups, kkt_residual)
}

/// Where a penalized iteration ended.
pub(super) struct Reached<'a> {
    pub x: &'a [f64],
    /// The likelihood's gradient at `x`.
    pub gradient: &'a [f64],
    pub likelihood: f64,
    pub penalty: f64,
    pub iterations: usize,
    pub settled: bool,
    pub path: &'a [(f64, f64)],
}

impl Reached<'_> {
    /// The record of a penalized fit of the marginal objective `objective`.
    pub(super) fn record(
        &self,
        request: &GroupLassoRequest,
        layout: &Layout,
        objective: &str,
    ) -> GroupLassoRecord {
        let (groups, kkt_residual) = proximal_condition(request, layout, self.x, self.gradient);
        GroupLassoRecord {
            objective: lasso_objective_name(objective),
            components: GroupLassoComponents {
                likelihood: self.likelihood,
                penalty: self.penalty,
                total: self.likelihood + self.penalty,
            },
            lambda: request.lambda,
            groups,
            units: request.units.clone(),
            kkt_residual,
            kkt_tolerance: KKT_TOLERANCE,
            iterations: self.iterations,
            settled: self.settled,
            path: self
                .path
                .iter()
                .map(|&(value, penalty)| [value, penalty])
                .collect(),
            note: NOTE.into(),
        }
    }
}

/// Whether a fit that ended at `kkt_residual` with the penalized objective `total` is converged.
pub(super) fn meets_the_condition(settled: bool, kkt_residual: f64, total: f64) -> bool {
    settled && kkt_residual <= KKT_TOLERANCE * (1.0 + total.abs())
}

impl GroupLassoRecord {
    /// The boundary line that says what the estimate is.
    pub(super) fn statement(&self, no_step: Option<&ProximalFailure>) -> String {
        format!(
            "penalized_fit: {} at lambda {}: {} of {} group(s) held at zero; the proximal \
             condition's residual is {:.3e}{}",
            self.objective,
            self.lambda,
            self.groups.iter().filter(|group| group.zeroed).count(),
            self.groups.len(),
            self.kkt_residual,
            match no_step {
                _ if self.settled => String::new(),
                Some(failure) => format!("; not converged: {failure}"),
                None => "; the iteration did not settle inside its budget".into(),
            }
        )
    }
}

/// A FREM section's means, thresholds and cell logits describe the covariates' own distribution:
/// zero is one of their values, not the absence of an effect. A level shift is a coefficient.
fn refuse_covariate_law(plan: &ExecutableModelPlan, request: &GroupLassoRequest) -> Result<()> {
    let Some(block) = plan.frem() else {
        return Ok(());
    };
    let of_covariates = block.covariates.iter().flat_map(|covariate| {
        let thresholds = covariate.ordinal.iter().flat_map(|o| &o.thresholds);
        std::iter::once(&covariate.mean).chain(thresholds)
    });
    let logits = block.categories.iter().flat_map(|c| &c.logits);
    let law: std::collections::BTreeSet<&str> = of_covariates
        .chain(logits)
        .map(|id| id.0.as_str())
        .collect();
    for group in &request.groups {
        if let Some(id) = group.parameters.iter().find(|id| law.contains(id.as_str())) {
            return Err(MantraError::Unsupported(format!(
                "group `{}` of the group-lasso request penalizes `{id}`, which describes the \
                 distribution of a FREM covariate: at zero it is one more value of that \
                 distribution, not an effect left out. A coefficient of an individual parameter \
                 or a category's level shift can be penalized; a FREM covariate's effect is a \
                 covariance, read by `mantra frem report`",
                group.id
            )));
        }
    }
    Ok(())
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
    refuse_covariate_law(initial, request)?;
    let objective = ProductionObjective::new(
        initial.clone(),
        population,
        policy,
        SubjectModeCache::default(),
    )?;
    let layout = request.layout(objective.coordinates())?;
    let (solution, stop) = proximal_newton_traced(
        &Whole(super::FollowedObjective::new(&objective)),
        &layout.units,
        &layout.penalty,
        request.lambda,
        objective.base(),
        request.max_iterations,
    )
    .map_err(|failure| MantraError::Numerical(format!("the group LASSO has no fit: {failure}")))?;

    let (_, kkt_residual) = proximal_condition(request, &layout, &solution.x, &stop.gradient);
    let converged = meets_the_condition(
        stop.settled,
        kkt_residual,
        solution.value + solution.penalty,
    );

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
    let record = Reached {
        x: &solution.x,
        gradient: &stop.gradient,
        likelihood: result.objective,
        penalty: solution.penalty,
        iterations: solution.iterations,
        settled: stop.settled,
        path: &stop.path,
    }
    .record(
        request,
        &layout,
        &result.population_evaluation.objective_name,
    );
    result.objective = record.components.total;
    result
        .boundary_diagnostics
        .insert(0, record.statement(stop.no_step.as_ref()));
    result.group_lasso = Some(Box::new(record));
    Ok(result)
}
