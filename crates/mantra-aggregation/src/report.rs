//! What `mantra aggregate` writes.

use crate::coordinates::Point;
use crate::moments::Moments;
use crate::objective::Problem;
use crate::request::Method;
use crate::OBJECTIVE_NAME;
use mantra_types::{math, Result};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

pub const MOMENTS_REPORT_SCHEMA: &str = "mantra.aggregation-moments/v1alpha1";
pub const EVALUATION_REPORT_SCHEMA: &str = "mantra.aggregation-evaluation/v1alpha1";
pub const FIT_REPORT_SCHEMA: &str = "mantra.aggregation-fit/v1alpha1";

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum GradientKind {
    Exact,
    /// Central differences of the value: the method's exact gradient would need the model's
    /// third derivatives.
    CentralDifferences,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct RecordMoments {
    pub source_row: usize,
    pub time: f64,
    pub endpoint: String,
    pub reported_mean: f64,
    /// `E[m]`: the model's mean of one individual of the arm.
    pub mean: f64,
    /// `E[v] + Var[m]`: the variance of one individual of the arm.
    pub individual_variance: f64,
    /// `sqrt(individual_variance / n)`.
    pub standard_error_of_mean: f64,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct ArmMoments {
    pub subject: String,
    pub n: f64,
    /// Individuals the method evaluated. Never a sample size.
    pub particles: usize,
    pub records: Vec<RecordMoments>,
    /// The covariance of one individual's records, in record order.
    pub covariance: Vec<Vec<f64>>,
    /// `control_variate` only: the variance of the plain mean over the same points, over the
    /// controlled one's, for the first record.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub variance_ratio: Option<f64>,
    /// The audit's estimate of the integration error of each record's mean.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mean_integration_error: Option<Vec<f64>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub variance_integration_error: Option<Vec<f64>>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct MomentsReport {
    pub schema_version: String,
    pub method: String,
    /// Under a group tier the moments are conditional on the shared effects, reported here at
    /// zero: the typical study and arm, not the population average over studies.
    pub conditional_on_shared_effects_at_zero: bool,
    /// How the integration errors were read, where an audit was asked for.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub audit: Option<String>,
    pub arms: Vec<ArmMoments>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct EvaluationReport {
    pub schema_version: String,
    pub objective: String,
    pub method: String,
    pub gradient_kind: GradientKind,
    /// The negative log-likelihood, not doubled.
    pub value: f64,
    pub coordinates: Vec<String>,
    pub gradient: Vec<f64>,
    pub arms: usize,
    pub individuals: usize,
    pub particles: usize,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub audit: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub value_integration_error: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub gradient_integration_error: Option<Vec<f64>>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct CoordinateEstimate {
    pub name: String,
    pub start: f64,
    pub estimate: f64,
    pub gradient: f64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub standard_error: Option<f64>,
    /// Held at its start by the request: not estimated, and no standard error.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub held: bool,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct LawEstimate {
    pub arm: String,
    pub covariates: Vec<String>,
    /// On each covariate's declared scale.
    pub mean: Vec<f64>,
    pub covariance: Vec<Vec<f64>>,
}

/// The estimates in natural values.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct NaturalEstimates {
    pub parameters: BTreeMap<String, f64>,
    pub omega: Vec<Vec<f64>>,
    /// Each group tier's covariance, by the tier's covariate.
    pub groups: BTreeMap<String, Vec<Vec<f64>>>,
    pub laws: Vec<LawEstimate>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct FitReport {
    pub schema_version: String,
    pub objective: String,
    pub method: String,
    pub gradient: GradientKind,
    /// The trust region's own stopping rule was met, or the Newton decrement at its stop is
    /// within the request's `decrement_tolerance`. Never a claim about the exact marginal
    /// likelihood.
    pub converged: bool,
    pub stop: String,
    pub iterations: usize,
    pub evaluations: usize,
    pub gradient_norm: f64,
    /// `g' H^-1 g / 2` at the estimate, where the observed Hessian has an inverse.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub newton_decrement: Option<f64>,
    /// The largest difference, over the coordinates, between the gradient (each rule over
    /// shared or individual effects held where it was centred) and central differences of the
    /// objective with the rules re-centred, at the estimate. Absent where there is no such rule.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub gradient_consistency: Option<f64>,
    pub start_value: f64,
    pub value: f64,
    pub coordinates: Vec<CoordinateEstimate>,
    pub estimates: NaturalEstimates,
    /// Over the coordinates that are not held, in their order.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub covariance: Option<Vec<Vec<f64>>>,
    pub covariance_kind: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub covariance_note: Option<String>,
    pub arms: usize,
    pub individuals: usize,
    pub particles_per_evaluation: usize,
}

fn product(lower: &[Vec<f64>]) -> Vec<Vec<f64>> {
    let n = lower.len();
    (0..n)
        .map(|a| {
            (0..n)
                .map(|b| (0..=a.min(b)).map(|k| lower[a][k] * lower[b][k]).sum())
                .collect()
        })
        .collect()
}

pub fn natural_estimates(problem: &Problem<'_>, point: &Point) -> NaturalEstimates {
    let plan = &point.plan;
    let parameters = plan
        .fixed_parameter_ids
        .iter()
        .chain(plan.residual_parameter_ids().iter())
        .filter_map(|id| {
            plan.model
                .parameters
                .iter()
                .find(|parameter| parameter.id == *id)
                .map(|parameter| (id.0.clone(), parameter.value))
        })
        .collect();
    let groups = plan
        .group_chain
        .iter()
        .zip(&point.group_lower)
        .map(|(tier, lower)| (tier.covariate.0.clone(), product(lower)))
        .collect();
    let laws = point
        .laws
        .iter()
        .map(|(arm, mean, lower)| {
            let described = &problem.data.arms[*arm];
            LawEstimate {
                arm: described.subject.clone(),
                covariates: described
                    .continuous()
                    .iter()
                    .map(|id| id.0.clone())
                    .collect(),
                mean: mean.clone(),
                covariance: product(lower),
            }
        })
        .collect();
    NaturalEstimates {
        parameters,
        omega: product(&point.omega_lower),
        groups,
        laws,
    }
}

/// How an audit reads its errors, in words, and the problems it compares: `(description,
/// replicate, order_factor)` for each.
fn audit_plan(problem: &Problem<'_>) -> Option<(String, Vec<(usize, usize)>)> {
    let audit = problem.request.audit?;
    match problem.request.method {
        Method::GaussHermite { .. } if audit.doubled_order => Some((
            "the absolute difference from the rule of twice the order".into(),
            vec![(0, 2)],
        )),
        Method::Rqmc { .. } | Method::ControlVariate { .. } if audit.replicates >= 2 => Some((
            format!(
                "the standard deviation over {} independent scrambles: the error of one \
                 scramble, which the reported value is (the first)",
                audit.replicates
            ),
            (0..audit.replicates).map(|r| (r, 1)).collect(),
        )),
        _ => None,
    }
}

fn spread(values: &[f64], doubled: bool, reference: f64) -> f64 {
    if doubled {
        return (values[0] - reference).abs();
    }
    let count = values.len() as f64;
    let mean = values.iter().sum::<f64>() / count;
    let variance = values.iter().map(|v| (v - mean) * (v - mean)).sum::<f64>() / (count - 1.0);
    // The reported value is one scramble's, so its error is the spread of one, not of their
    // mean.
    math::powf(variance, 0.5)
}

fn variants<'a>(problem: &Problem<'a>, plan: &[(usize, usize)]) -> Result<Vec<Problem<'a>>> {
    plan.iter()
        .map(|&(replicate, factor)| {
            Problem::new(
                problem.plan,
                problem.data,
                problem.request,
                problem.policy,
                replicate,
                factor,
            )
        })
        .collect()
}

pub fn moments_report(problem: &Problem<'_>, phi: &[f64]) -> Result<MomentsReport> {
    let moments = problem.moments(phi)?;
    let audit = audit_plan(problem);
    let audited: Vec<Vec<Moments>> = match &audit {
        Some((_, plan)) => variants(problem, plan)?
            .iter()
            .map(|variant| variant.moments(phi))
            .collect::<Result<_>>()?,
        None => Vec::new(),
    };
    let doubled = audit
        .as_ref()
        .is_some_and(|(_, plan)| plan.len() == 1 && plan[0].1 == 2);
    let arms = problem
        .data
        .arms
        .iter()
        .zip(&moments)
        .enumerate()
        .map(|(index, (arm, own))| {
            let error = |of: &dyn Fn(&Moments, usize) -> f64| -> Option<Vec<f64>> {
                audit.as_ref().map(|_| {
                    (0..arm.records.len())
                        .map(|t| {
                            let values: Vec<f64> =
                                audited.iter().map(|run| of(&run[index], t)).collect();
                            spread(&values, doubled, of(own, t))
                        })
                        .collect()
                })
            };
            ArmMoments {
                subject: arm.subject.clone(),
                n: arm.n,
                particles: own.particles,
                records: arm
                    .records
                    .iter()
                    .enumerate()
                    .map(|(t, record)| RecordMoments {
                        source_row: record.source_row,
                        time: record.time,
                        endpoint: problem.plan.endpoints[record.endpoint].id.0.clone(),
                        reported_mean: record.mean,
                        mean: own.mean[t],
                        individual_variance: own.covariance[t][t],
                        standard_error_of_mean: math::powf(own.covariance[t][t] / arm.n, 0.5),
                    })
                    .collect(),
                covariance: own.covariance.clone(),
                variance_ratio: own.variance_ratio,
                mean_integration_error: error(&|m, t| m.mean[t]),
                variance_integration_error: error(&|m, t| m.covariance[t][t]),
            }
        })
        .collect();
    Ok(MomentsReport {
        schema_version: MOMENTS_REPORT_SCHEMA.into(),
        method: problem.request.method.name().into(),
        conditional_on_shared_effects_at_zero: !problem.plan.group_chain.is_empty(),
        audit: audit.map(|(description, _)| description),
        arms,
    })
}

pub fn evaluation_report(problem: &Problem<'_>, phi: &[f64]) -> Result<EvaluationReport> {
    let (evaluation, _) = problem.refresh(phi)?;
    let gradient = if problem.has_exact_gradient() {
        evaluation.gradient.clone()
    } else {
        crate::fit::gradient(problem, phi)?
    };
    let audit = audit_plan(problem);
    let (value_error, gradient_error) = match &audit {
        None => (None, None),
        Some((_, plan)) => {
            let doubled = plan.len() == 1 && plan[0].1 == 2;
            let mut values = Vec::new();
            let mut gradients: Vec<Vec<f64>> = Vec::new();
            for variant in variants(problem, plan)? {
                values.push(variant.refresh(phi)?.0.value);
                gradients.push(crate::fit::gradient(&variant, phi)?);
            }
            (
                Some(spread(&values, doubled, evaluation.value)),
                Some(
                    (0..phi.len())
                        .map(|d| {
                            let column: Vec<f64> = gradients.iter().map(|g| g[d]).collect();
                            spread(&column, doubled, gradient[d])
                        })
                        .collect(),
                ),
            )
        }
    };
    Ok(EvaluationReport {
        schema_version: EVALUATION_REPORT_SCHEMA.into(),
        objective: OBJECTIVE_NAME.into(),
        method: problem.request.method.name().into(),
        gradient_kind: if problem.has_exact_gradient() {
            GradientKind::Exact
        } else {
            GradientKind::CentralDifferences
        },
        value: evaluation.value,
        coordinates: problem.layout.names.clone(),
        gradient,
        arms: problem.data.arms.len(),
        individuals: problem.data.individuals.len(),
        particles: evaluation.particles,
        audit: audit.map(|(description, _)| description),
        value_integration_error: value_error,
        gradient_integration_error: gradient_error,
    })
}
