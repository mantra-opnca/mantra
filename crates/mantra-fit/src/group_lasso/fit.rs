//! A group-LASSO fit of the production objective at one penalty (issue #318): every free
//! parameter of the plan is estimated, and the named groups of real-domain fixed effects carry
//! `lambda sum_g w_g ||u_g theta_g||`. The estimate is a penalized one, named
//! `lasso(<objective>)`, with its own result type: it is not a `FitResult`, and nothing that
//! reads a marginal fit reads it. Choosing the penalty (a path, cross-validation, AALASSO's
//! weights) is `mantra-postre`'s LASSO on its exact backend, which calls the same solver and
//! the same objective.

use std::collections::BTreeMap;

use mantra_data::SegmentedPopulation;
use mantra_engine::SubjectModeCache;
use mantra_model::chart_coordinate::{ChartCoordinate, ChartLaw, CoordinateTarget};
use mantra_model::{ExecutableModelPlan, ParameterDomain, RuntimePolicy};
use mantra_types::{MantraError, Result};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

use super::objective::{FollowedObjective, ProductionObjective};
use super::solver::{proximal_newton, GroupPenalty, SmoothEvaluation, SmoothObjective};

/// One penalized group: fixed-effect parameters shrunk together. The declaration the Bayesian
/// shrinkage priors share (issue #379).
pub type GroupLassoGroup = crate::population_prior::CoefficientGroup;

/// The identifier of the request's JSON schema (`schemas/group-lasso-request.schema.json`). The
/// document itself carries no `schema_version`: it is the library request, read as it was.
pub const GROUP_LASSO_REQUEST_SCHEMA: &str = "mantra.group-lasso-request/v1alpha1";

/// A group-LASSO fit at one penalty.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct GroupLassoRequest {
    pub groups: Vec<GroupLassoGroup>,
    pub lambda: f64,
    /// The unit each parameter is penalized in (`u`); omitted, one.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub units: BTreeMap<String, f64>,
    #[serde(default = "default_iterations")]
    pub max_iterations: usize,
}

fn default_iterations() -> usize {
    100
}

/// One group at the solution.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct GroupLassoGroupResult {
    pub id: String,
    pub weight: f64,
    /// `||u_g theta_g||`; zero where the penalty holds the group out.
    pub norm: f64,
}

/// A penalized estimate of the production objective.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct GroupLassoResult {
    /// `lasso(<objective>)`.
    pub objective: String,
    pub lambda: f64,
    /// The production objective and the penalty at the solution.
    pub value: f64,
    pub penalty: f64,
    pub iterations: usize,
    /// Every free chart coordinate at the solution, by label.
    pub labels: Vec<String>,
    pub coordinates: Vec<f64>,
    pub groups: Vec<GroupLassoGroupResult>,
}

/// The one spelling of a group-LASSO estimate's objective.
pub fn lasso_objective_name(objective: &str) -> String {
    format!("lasso({objective})")
}

pub(super) struct Whole<'a>(pub(super) FollowedObjective<'a>);

impl SmoothObjective for Whole<'_> {
    fn evaluate(&self, x: &[f64]) -> std::result::Result<SmoothEvaluation, String> {
        let terms = self.0.terms(x, true)?;
        let n = x.len();
        let mut gradient = vec![0.0; n];
        let mut hessian = vec![vec![0.0; n]; n];
        for (subject_gradient, subject_hessian) in terms.gradients.iter().zip(&terms.hessians) {
            for (a, row) in hessian.iter_mut().enumerate() {
                gradient[a] += subject_gradient[a];
                for (entry, value) in row.iter_mut().zip(&subject_hessian[a]) {
                    *entry += value;
                }
            }
        }
        Ok(SmoothEvaluation {
            value: terms.values.iter().sum(),
            gradient,
            hessian,
        })
    }

    fn value(&self, x: &[f64]) -> std::result::Result<f64, String> {
        Ok(self.0.terms(x, false)?.values.iter().sum())
    }
}

/// The request resolved against an objective's coordinates: the penalty's blocks (the declared
/// groups first, then every other coordinate as its own unpenalized block) and each
/// coordinate's unit.
pub(super) struct Layout {
    pub penalty: GroupPenalty,
    pub units: Vec<f64>,
}

impl GroupLassoRequest {
    /// The refusals that need no plan: the penalty, a group and a budget.
    pub fn check(&self) -> Result<()> {
        let refuse = |message: String| Err(MantraError::Validation(message));
        if !(self.lambda >= 0.0 && self.lambda.is_finite()) {
            return refuse(format!(
                "a group LASSO's lambda is nonnegative, not {}",
                self.lambda
            ));
        }
        if self.groups.is_empty() || self.max_iterations == 0 {
            return refuse("a group LASSO needs a group and at least one iteration".into());
        }
        Ok(())
    }

    pub(super) fn layout(&self, coordinates: &[ChartCoordinate]) -> Result<Layout> {
        let request = self;
        let of = |parameter: &str| {
            let target = CoordinateTarget::parameter(parameter);
            coordinates.iter().position(|c| c.target == target)
        };
        let is_its_value =
            |k: &usize| matches!(coordinates[*k].law, ChartLaw::Domain(ParameterDomain::Real));
        let refuse = |message: String| Err(MantraError::Validation(message));
        request.check()?;
        let mut blocks = Vec::new();
        let mut weights = Vec::new();
        let mut seen = std::collections::BTreeSet::new();
        for group in &request.groups {
            if group.parameters.is_empty() {
                return refuse(format!("group `{}` names no parameter", group.id));
            }
            let mut block = Vec::new();
            for parameter in &group.parameters {
                let Some(k) = of(parameter).filter(is_its_value) else {
                    return refuse(format!(
                        "group `{}`: `{parameter}` is not a free real-domain fixed effect of the \
                         plan (a penalized coefficient's chart coordinate is its value)",
                        group.id
                    ));
                };
                if !seen.insert(k) {
                    return refuse(format!("`{parameter}` is in two groups"));
                }
                block.push(k);
            }
            let weight = group.weight.unwrap_or((block.len() as f64).sqrt());
            if weight.is_nan() || weight < 0.0 {
                return refuse(format!("group `{}` has a negative weight", group.id));
            }
            blocks.push(block);
            weights.push(weight);
        }
        // Every other coordinate is its own unpenalized block.
        for k in 0..coordinates.len() {
            if !seen.contains(&k) {
                blocks.push(vec![k]);
                weights.push(0.0);
            }
        }
        let mut units = vec![1.0; coordinates.len()];
        for (parameter, unit) in &request.units {
            let Some(k) = of(parameter) else {
                return refuse(format!(
                    "a unit is declared for `{parameter}`, which is no coordinate"
                ));
            };
            if !(*unit > 0.0 && unit.is_finite()) {
                return refuse(format!("`{parameter}`'s unit is positive, not {unit}"));
            }
            units[k] = *unit;
        }
        Ok(Layout {
            penalty: GroupPenalty { blocks, weights },
            units,
        })
    }
}

/// Fits `plan` on `population` under the request's group penalty, from the plan's own values,
/// each subject's mode search seeded from `seeds`.
pub fn fit_group_lasso(
    plan: &ExecutableModelPlan,
    population: &SegmentedPopulation,
    policy: &RuntimePolicy,
    request: &GroupLassoRequest,
    seeds: SubjectModeCache,
) -> Result<GroupLassoResult> {
    request.check()?;
    let objective = ProductionObjective::new(plan.clone(), population, policy, seeds)?;
    let labels = objective.labels().to_vec();
    let Layout { penalty, units } = request.layout(objective.coordinates())?;
    let fit = proximal_newton(
        &Whole(FollowedObjective::new(&objective)),
        &units,
        &penalty,
        request.lambda,
        objective.base(),
        request.max_iterations,
    )
    .map_err(|failure| MantraError::Numerical(format!("the group LASSO has no fit: {failure}")))?;
    let groups = request
        .groups
        .iter()
        .zip(penalty.blocks.iter().zip(&penalty.weights))
        .map(|(group, (block, &weight))| GroupLassoGroupResult {
            id: group.id.clone(),
            weight,
            norm: super::solver::norm(block.iter().map(|&k| units[k] * fit.x[k])),
        })
        .collect();
    Ok(GroupLassoResult {
        objective: lasso_objective_name(mantra_model::quadrature::LAPLACE_CONTINUOUS_NAME),
        lambda: request.lambda,
        value: fit.value,
        penalty: fit.penalty,
        iterations: fit.iterations,
        labels,
        coordinates: fit.x,
        groups,
    })
}
