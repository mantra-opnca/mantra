//! A declared limit's child: the rewritten package with its dropped effects marginalized out, the
//! approach of the parent's law to the child's, the child's calibration by the forward
//! divergence on the discovery templates, and the held-out gates on the frozen child.

use std::collections::BTreeMap;

use mantra_data::SegmentedPopulation;
use mantra_fit::rtr_core::{
    minimize_on_manifold, ManifoldObjective, ObjectiveEvaluation, RtrCoreConfig, RtrCoreReason,
};
use mantra_information::FirstOrderWhitenedTangents;
use mantra_manifolds::{ManifoldFactor, ProductManifold, ProductPoint};
use mantra_model::{
    cholesky,
    held::{HeldParameterRequest, HeldTarget},
    ExecutableModelPlan, ModelPackage, ParameterDomain, RandomEffectBlock, RuntimePolicy,
};
use mantra_types::{math, MantraError, Result};
use serde::{Deserialize, Serialize};

use super::law::{
    compile, covariance_of, design_divergence, divergence, gram, laws, select, Chart,
};
use super::request::{EffectMerge, PopulationGates, PopulationLimit, PopulationReductionRequest};
use super::trace::{LawField, MovementDirection, PopulationTrace};
use crate::reduction::limit::{
    counts, rewrite_with_effects, set_values, ApproachDirection, Counts, MergedEffect, NamedValue,
    QualificationStatus, RowStatus,
};
use crate::reduction::trace::{decompose, BranchOutcome};

/// The child of a declared limit, frozen: compiled, calibrated on the discovery templates and
/// not yet read on anything held out.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PopulationReduction {
    pub declaration: PopulationLimit,
    pub parent_semantic_hash: String,
    pub candidate: PopulationCandidate,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub approach: Option<LawApproach>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub projection: Option<Projection>,
    /// The calibrated package, where the candidate is valid and its projection converged.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub child: Option<ModelPackage>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub child_semantic_hash: Option<String>,
    /// The chart units of the child's free real-domain parameters.
    pub child_real_scales: BTreeMap<String, f64>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PopulationCandidate {
    pub valid: bool,
    pub refusals: Vec<String>,
    pub parent: Counts,
    pub parent_random_effects: usize,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub child: Option<Counts>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub child_random_effects: Option<usize>,
}

/// `sqrt(2 KL)` of the weighted design from the moved parent's law to the uncalibrated child's.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct LawApproach {
    pub points: Vec<LawApproachPoint>,
    /// No distance rises and the last is within the approach tolerance.
    pub converges: bool,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct LawApproachPoint {
    pub factor: f64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub law_distance: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub failure: Option<String>,
}

/// The child's calibration: the least weighted `KL(parent at the anchor || child)` over the
/// discovery templates, both the first-order Gaussian laws. A projection of one law on another;
/// no record's value is read, and it is never a fit.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Projection {
    pub converged: bool,
    pub reason: RtrCoreReason,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub detail: Option<String>,
    pub iterations: usize,
    /// The metric norm of the divergence's gradient at the end.
    pub gradient_norm: f64,
    /// The weighted divergence at the limit's own values, and at the calibrated ones.
    pub divergence_at_start: f64,
    pub divergence: f64,
    pub coordinates: Vec<NamedValue>,
    /// Smallest over largest singular value of the child's own weighted tangents.
    pub child_rank_ratio: f64,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PopulationGateReport {
    pub child_semantic_hash: String,
    pub gates: PopulationGates,
    pub contexts: Vec<ContextGate>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ContextGate {
    pub name: String,
    pub status: QualificationStatus,
    pub requested: usize,
    pub passed: usize,
    pub failed: usize,
    pub templates: Vec<TemplateGate>,
}

/// One held-out template: the two first-order laws compared.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TemplateGate {
    pub subject: String,
    pub status: RowStatus,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub kl: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mean_error: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub log_sd_ratio: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub correlation_error: Option<f64>,
    /// The gates it missed, or why it has no comparison (which fails it).
    pub reasons: Vec<String>,
}

impl PopulationLimit {
    fn removes(&self, effect: &str) -> bool {
        self.dropped_effects.iter().any(|e| e == effect)
            || self.merged_effects.iter().any(|m| m.effect == effect)
    }
}

/// The two-effect block that declares `merge.into` first and `merge.effect` second, and the lower
/// factor of its covariance.
fn merged_factor(package: &ModelPackage, merge: &EffectMerge) -> Result<Vec<Vec<f64>>> {
    let block = package
        .scientific_model
        .random_effects
        .iter()
        .find(|block| {
            block.effects.len() == 2
                && block.effects[0].0 == merge.into
                && block.effects[1].0 == merge.effect
        })
        .ok_or_else(|| {
            MantraError::Unsupported(format!(
                "{} is merged into {} only where a block declares exactly those two effects, {} \
                 first",
                merge.effect, merge.into, merge.into
            ))
        })?;
    factor_of(block)
}

fn factor_of(block: &RandomEffectBlock) -> Result<Vec<Vec<f64>>> {
    match &block.covariance_cholesky {
        Some(lower) => Ok(lower.clone()),
        None => cholesky(&block.covariance),
    }
}

/// The held request without what the limit removed.
fn child_held(
    held: Option<&HeldParameterRequest>,
    limit: &PopulationLimit,
) -> Result<Option<HeldParameterRequest>> {
    let Some(request) = held else {
        return Ok(None);
    };
    let gone = |effects: &[mantra_types::SemanticId]| {
        effects.iter().filter(|e| limit.removes(&e.0)).count()
    };
    let mut kept = Vec::new();
    for target in &request.held {
        match target {
            HeldTarget::Parameter { id } => {
                if !limit.substitutions.iter().any(|s| s.parameter == id.0) {
                    kept.push(target.clone());
                }
            }
            HeldTarget::RandomEffectGroup { block, effects } => {
                let effects: Vec<_> = effects
                    .iter()
                    .filter(|e| !limit.removes(&e.0))
                    .cloned()
                    .collect();
                if !effects.is_empty() {
                    kept.push(HeldTarget::RandomEffectGroup {
                        block: block.clone(),
                        effects,
                    });
                }
            }
            HeldTarget::CovarianceCell { effects, .. }
            | HeldTarget::CorrelationCell { effects, .. } => {
                if gone(effects) == 0 {
                    kept.push(target.clone());
                }
            }
        }
    }
    Ok((!kept.is_empty()).then(|| HeldParameterRequest::new(kept)))
}

/// Compiles the limit's child, reads the parent's approach to it and calibrates it. A child that
/// does not compile, does not remove anything, or whose branch gives the limit no support is an
/// invalid candidate with its reasons, never an error.
pub fn reduce_population(
    package: &ModelPackage,
    discovery: &SegmentedPopulation,
    request: &PopulationReductionRequest,
    trace: &PopulationTrace,
    limit: &PopulationLimit,
    policy: &RuntimePolicy,
) -> Result<PopulationReduction> {
    policy.validate()?;
    request.validate()?;
    let hash = package.semantic_hash()?;
    if hash != trace.model_semantic_hash {
        return Err(MantraError::Validation(
            "the trace is of another model than the parent".into(),
        ));
    }
    if limit.substitutions.is_empty()
        && limit.dropped_effects.is_empty()
        && limit.merged_effects.is_empty()
    {
        return Err(MantraError::Validation(
            "a limit substitutes a parameter or removes a random effect".into(),
        ));
    }
    let increasing = limit.approach.factors.windows(2).all(|w| w[1] > w[0]);
    if limit.approach.parameters.is_empty()
        || limit.approach.factors.is_empty()
        || !increasing
        || limit
            .approach
            .factors
            .iter()
            .any(|f| !(f.is_finite() && *f > 1.0))
    {
        return Err(MantraError::Validation(
            "a limit's approach names what moves, and its factors are finite, above one and \
             increasing"
                .into(),
        ));
    }
    let plan = compile(package, request.held.as_ref())?;
    let chart = Chart::of(&plan, &request.real_scales)?;
    if !trace.chart.iter().map(|c| &c.label).eq(&chart.labels) {
        return Err(MantraError::Validation(
            "the trace is over other coordinates than the request leaves free".into(),
        ));
    }
    let templates = select(discovery, request.discovery.iter().map(|t| &t.subject))?;
    let weights: Vec<f64> = request.discovery.iter().map(|t| t.weight).collect();
    let mut candidate = PopulationCandidate {
        valid: false,
        refusals: branch_refusals(trace, &chart, request, limit),
        parent: counts(package, chart.labels.len())?,
        parent_random_effects: plan.eta_dimension(),
        child: None,
        child_random_effects: None,
    };
    let child_real_scales: BTreeMap<String, f64> = request
        .real_scales
        .iter()
        .filter(|(name, _)| !limit.substitutions.iter().any(|s| &s.parameter == *name))
        .map(|(name, scale)| (name.clone(), *scale))
        .chain(
            limit
                .merged_effects
                .iter()
                .map(|m| (m.loading.clone(), m.scale)),
        )
        .collect();
    let compiled = (|| -> Result<(ModelPackage, ExecutableModelPlan, Chart)> {
        let mut merged = Vec::new();
        for merge in &limit.merged_effects {
            let lower = merged_factor(package, merge)?;
            merged.push(MergedEffect {
                effect: &merge.effect,
                into: &merge.into,
                loading: serde_json::json!({
                    "id": merge.loading, "value": lower[1][0] / lower[0][0],
                    "unit": {"symbol": merge.unit}, "domain": "real", "role": "structural"}),
            });
        }
        let child = rewrite_with_effects(
            package,
            &limit.substitutions,
            &limit.dropped_effects,
            &merged,
        )?;
        let held = child_held(request.held.as_ref(), limit)?;
        let child_plan = compile(&child, held.as_ref())?;
        let child_chart = Chart::of(&child_plan, &child_real_scales)?;
        Ok((child, child_plan, child_chart))
    })();
    let report = |candidate, approach, projection, child: Option<ModelPackage>| -> Result<_> {
        Ok(PopulationReduction {
            declaration: limit.clone(),
            parent_semantic_hash: hash.clone(),
            candidate,
            approach,
            projection,
            child_semantic_hash: child
                .as_ref()
                .map(ModelPackage::semantic_hash)
                .transpose()?,
            child,
            child_real_scales: child_real_scales.clone(),
        })
    };
    let (child, child_plan, child_chart) = match compiled {
        Ok(compiled) => compiled,
        Err(error) => {
            candidate.refusals.push(error.to_string());
            return report(candidate, None, None, None);
        }
    };
    candidate.child = Some(counts(&child, child_chart.labels.len())?);
    candidate.child_random_effects = Some(child_plan.eta_dimension());
    if child_chart.labels.len() >= chart.labels.len() {
        candidate
            .refusals
            .push("the child has no fewer free coordinates than the parent".into());
    }
    candidate.valid = candidate.refusals.is_empty();
    if !candidate.valid {
        return report(candidate, None, None, None);
    }
    mantra_exec::scope(policy.num_threads, || {
        let parent = laws(&plan, &templates, policy)?;
        let start = laws(&child_plan, &templates, policy)?;
        let approach = approach(
            package, request, limit, &templates, &weights, &start, policy,
        )?;
        let field = LawField {
            plan: &child_plan,
            templates: &templates,
            weights: &weights,
            chart: &child_chart,
            policy,
        };
        let (projection, coordinates) =
            project(&field, &parent, &request.projection, &start, &weights)?;
        let calibrated = if projection.converged && approach.converges {
            let mut calibrated = child.clone();
            calibrated.scientific_model = child_chart
                .plan_at(&child_plan, &coordinates)?
                .model
                .clone();
            Some(calibrated)
        } else {
            None
        };
        report(candidate, Some(approach), Some(projection), calibrated)
    })?
}

/// Why a declared branch gives the limit no support: no boundary there, or something the limit
/// sends to zero or infinity did not go there. A removed effect is read by what removes it: a
/// dropped one by its whole standard deviation, a merged one by its standard deviation given the
/// other. `ln L_22` alone cannot tell them apart.
fn branch_refusals(
    trace: &PopulationTrace,
    chart: &Chart,
    request: &PopulationReductionRequest,
    limit: &PopulationLimit,
) -> Vec<String> {
    let Some(sign) = limit.branch else {
        return Vec::new();
    };
    let Some(branch) = trace.branches.iter().find(|b| b.branch.sign == sign) else {
        return vec!["the trace has no such branch".into()];
    };
    let mut refusals = Vec::new();
    if branch.branch.outcome != BranchOutcome::BoundaryCandidate {
        refusals.push(format!(
            "the branch ended {:?} ({:?}), not at a boundary candidate",
            branch.branch.outcome, branch.stop
        ));
        return refusals;
    }
    // What is removed and not moved would be removed unread.
    let taken = limit
        .substitutions
        .iter()
        .map(|s| &s.parameter)
        .chain(&limit.dropped_effects)
        .chain(limit.merged_effects.iter().map(|m| &m.effect));
    for name in taken {
        if !limit
            .approach
            .parameters
            .iter()
            .any(|e| &e.parameter == name)
        {
            refusals.push(format!(
                "the limit removes {name} and its approach does not name it: nothing says the \
                 branch takes it there"
            ));
        }
    }
    for entry in &limit.approach.parameters {
        let expected = match entry.direction {
            ApproachDirection::Vanishing => MovementDirection::Vanishing,
            ApproachDirection::Diverging => MovementDirection::Diverging,
        };
        if limit.dropped_effects.contains(&entry.parameter) {
            let end = branch.branch.points.last().map(|p| &p.coordinates);
            let change = end.map_or(0.0, |end| {
                math::ln(chart.effect_sd(end, &entry.parameter))
                    - math::ln(chart.effect_sd(&chart.anchor, &entry.parameter))
            });
            if change > -request.field.minimum_movement {
                refusals.push(format!(
                    "the limit drops {} and on the branch the logarithm of its standard deviation \
                     moved by {change:.3}: it does not vanish there (an effect whose variance \
                     vanishes only given another is merged into it, not dropped)",
                    entry.parameter
                ));
            }
            continue;
        }
        let labels = [
            format!("log_{}", entry.parameter),
            format!("log_L[{}]", entry.parameter),
        ];
        let went = branch
            .movement
            .iter()
            .find(|m| labels.contains(&m.label))
            .map(|m| m.direction);
        if went != Some(expected) {
            refusals.push(format!(
                "the limit sends {} {expected:?} and on the branch it went {went:?}",
                entry.parameter
            ));
        }
    }
    refusals
}

/// The parent's package with every approach entry scaled by `factor` toward its limit.
fn moved(package: &ModelPackage, limit: &PopulationLimit, factor: f64) -> Result<ModelPackage> {
    let mut out = package.clone();
    for entry in &limit.approach.parameters {
        let scale = match entry.direction {
            ApproachDirection::Vanishing => 1.0 / factor,
            ApproachDirection::Diverging => factor,
        };
        let parameter = package
            .scientific_model
            .parameters
            .iter()
            .find(|p| p.id.0 == entry.parameter);
        if let Some(parameter) = parameter {
            if parameter.domain != ParameterDomain::Positive {
                return Err(MantraError::Validation(format!(
                    "the approach scales {}, which is not a positive parameter",
                    entry.parameter
                )));
            }
            let values = BTreeMap::from([(entry.parameter.clone(), parameter.value * scale)]);
            out = set_values(&out, &values);
            continue;
        }
        let block = out
            .scientific_model
            .random_effects
            .iter_mut()
            .find_map(|block| {
                let i = block.effects.iter().position(|e| e.0 == entry.parameter)?;
                Some((block, i))
            });
        let Some((block, i)) = block.filter(|_| entry.direction == ApproachDirection::Vanishing)
        else {
            return Err(MantraError::Validation(format!(
                "the approach moves {}, which is neither a parameter nor a random effect whose \
                 variance vanishes",
                entry.parameter
            )));
        };
        // The factor's row carries the whole standard deviation, its last entry the one given the
        // effects before it.
        let mut lower = factor_of(block)?;
        if limit
            .merged_effects
            .iter()
            .any(|m| m.effect == entry.parameter)
        {
            lower[i][i] *= scale;
        } else {
            lower[i].iter_mut().for_each(|value| *value *= scale);
        }
        block.covariance = Vec::new();
        block.covariance_cholesky = Some(lower);
    }
    Ok(out)
}

fn approach(
    package: &ModelPackage,
    request: &PopulationReductionRequest,
    limit: &PopulationLimit,
    templates: &SegmentedPopulation,
    weights: &[f64],
    child: &[FirstOrderWhitenedTangents],
    policy: &RuntimePolicy,
) -> Result<LawApproach> {
    // A declaration that names nothing movable is the request's error, not a failed point.
    moved(package, limit, limit.approach.factors[0])?;
    let points: Vec<LawApproachPoint> = limit
        .approach
        .factors
        .iter()
        .map(|&factor| {
            let distance = (|| -> Result<f64> {
                let plan = compile(&moved(package, limit, factor)?, request.held.as_ref())?;
                let parent = laws(&plan, templates, policy)?;
                Ok((2.0 * design_divergence(&parent, child, weights)?.max(0.0)).sqrt())
            })();
            match distance {
                Ok(distance) => LawApproachPoint {
                    factor,
                    law_distance: Some(distance),
                    failure: None,
                },
                Err(error) => LawApproachPoint {
                    factor,
                    law_distance: None,
                    failure: Some(error.to_string()),
                },
            }
        })
        .collect();
    let distances: Option<Vec<f64>> = points.iter().map(|p| p.law_distance).collect();
    let converges = distances.is_some_and(|d| {
        d.windows(2).all(|w| w[1] <= w[0])
            && d.last().is_some_and(|x| *x <= request.approach_tolerance)
    });
    Ok(LawApproach { points, converges })
}

/// The forward divergence over the child's scaled chart, its gradient and the child's own
/// information, all read from one whitened-tangent evaluation.
struct DivergenceObjective<'a> {
    field: &'a LawField<'a>,
    parent: &'a [FirstOrderWhitenedTangents],
}

impl DivergenceObjective<'_> {
    fn at(&self, x: &[f64]) -> Result<(f64, Vec<f64>, Vec<Vec<f64>>)> {
        let p = x.len();
        let (rows, laws) = self.field.at(x)?;
        let mut value = 0.0;
        // The gradient is `T' r`, `r` the whitened residual of the two laws in the rows' layout:
        // `-e` over the means and `B` over the covariance rows, weighted as the rows are.
        let mut residual = Vec::with_capacity(rows.len());
        for ((from, to), weight) in self.parent.iter().zip(&laws).zip(self.field.weights) {
            let d = divergence(from, to)?;
            value += weight * d.value;
            let root = weight.sqrt();
            residual.extend(d.shift.iter().map(|e| -root * e));
            for (i, row) in d.excess.iter().enumerate() {
                for (j, b) in row.iter().enumerate().skip(i) {
                    residual.push(if i == j {
                        root * b * std::f64::consts::FRAC_1_SQRT_2
                    } else {
                        root * b
                    });
                }
            }
        }
        let gradient = (0..p)
            .map(|a| rows.iter().zip(&residual).map(|(row, r)| row[a] * r).sum())
            .collect();
        Ok((value, gradient, rows))
    }
}

impl ManifoldObjective for DivergenceObjective<'_> {
    fn evaluate(&mut self, x: &[f64]) -> Result<ObjectiveEvaluation> {
        Ok(match self.at(x) {
            Ok((value, gradient, rows)) => {
                let information = gram(&rows, x.len());
                ObjectiveEvaluation {
                    value: Some(value),
                    feasible: true,
                    gradient,
                    // The divergence's expected curvature, exact where the laws agree.
                    hessian: Some(information.clone()),
                    metric: Some(information),
                    note: None,
                }
            }
            Err(error) => ObjectiveEvaluation {
                value: None,
                feasible: false,
                gradient: Vec::new(),
                hessian: None,
                metric: None,
                note: Some(error.to_string()),
            },
        })
    }
}

fn project(
    field: &LawField<'_>,
    parent: &[FirstOrderWhitenedTangents],
    settings: &super::request::ProjectionSettings,
    start: &[FirstOrderWhitenedTangents],
    weights: &[f64],
) -> Result<(Projection, Vec<f64>)> {
    let chart = field.chart;
    let p = chart.labels.len();
    let manifold = ProductManifold::new(vec![ManifoldFactor::Real { dimension: p }]);
    let point = ProductPoint::from_coordinates(&manifold, &chart.anchor)?;
    let config = RtrCoreConfig {
        max_iterations: settings.max_iterations,
        gradient_tolerance: settings.gradient_tolerance,
        // A divergence is known to rounding: only the gradient says it is stationary.
        objective_tolerance: 0.0,
        ..RtrCoreConfig::default()
    };
    let mut objective = DivergenceObjective { field, parent };
    let result = minimize_on_manifold(&manifold, &mut objective, &point, &config)?;
    let (_, _, rows) = objective.at(&result.natural)?;
    let (values, _) = decompose(&rows, p);
    let natural = chart.natural(&result.natural);
    Ok((
        Projection {
            converged: result.converged,
            reason: result.reason,
            detail: result.detail,
            iterations: result.iterations.len(),
            gradient_norm: result.gradient_norm,
            divergence_at_start: design_divergence(parent, start, weights)?,
            divergence: result.value,
            coordinates: chart
                .labels
                .iter()
                .zip(natural)
                .map(|(name, value)| NamedValue {
                    name: name.clone(),
                    value,
                })
                .collect(),
            child_rank_ratio: if values[0] > 0.0 {
                values[p - 1] / values[0]
            } else {
                0.0
            },
        },
        result.natural,
    ))
}

/// Compares the parent's and the frozen child's laws on every held-out template. A template the
/// events do not hold, or that either package cannot evaluate, fails its context with its reason.
pub fn gate_population(
    package: &ModelPackage,
    child: &ModelPackage,
    validation: &SegmentedPopulation,
    gates: &PopulationGates,
    policy: &RuntimePolicy,
) -> Result<PopulationGateReport> {
    policy.validate()?;
    gates.validate()?;
    let parent_plan = compile(package, None)?;
    let child_plan = compile(child, None)?;
    let contexts = mantra_exec::scope(policy.num_threads, || {
        gates
            .contexts
            .iter()
            .map(|context| {
                let templates: Vec<TemplateGate> = context
                    .subjects
                    .iter()
                    .map(|subject| {
                        gate_template(
                            &parent_plan,
                            &child_plan,
                            validation,
                            subject,
                            gates,
                            policy,
                        )
                    })
                    .collect();
                let passed = templates
                    .iter()
                    .filter(|t| t.status == RowStatus::Passed)
                    .count();
                ContextGate {
                    name: context.name.clone(),
                    status: if passed == templates.len() {
                        QualificationStatus::Accepted
                    } else {
                        QualificationStatus::Rejected
                    },
                    requested: templates.len(),
                    passed,
                    failed: templates.len() - passed,
                    templates,
                }
            })
            .collect()
    })?;
    Ok(PopulationGateReport {
        child_semantic_hash: child.semantic_hash()?,
        gates: gates.clone(),
        contexts,
    })
}

fn gate_template(
    parent: &ExecutableModelPlan,
    child: &ExecutableModelPlan,
    validation: &SegmentedPopulation,
    subject: &str,
    gates: &PopulationGates,
    policy: &RuntimePolicy,
) -> TemplateGate {
    let compared = (|| -> Result<[f64; 4]> {
        let template = select(validation, std::iter::once(subject))?;
        let full = laws(parent, &template, policy)?;
        let reduced = laws(child, &template, policy)?;
        let (full, reduced) = (&full[0], &reduced[0]);
        let kl = divergence(full, reduced)?.value;
        let (v, w) = (covariance_of(&full.lower), covariance_of(&reduced.lower));
        let n = full.mean.len();
        let mut errors = [kl, 0.0, 0.0, 0.0];
        for i in 0..n {
            let sd = v[i][i].sqrt();
            errors[1] = errors[1].max((reduced.mean[i] - full.mean[i]).abs() / sd);
            errors[2] = errors[2].max((0.5 * math::ln(w[i][i] / v[i][i])).abs());
            for j in 0..i {
                let rho = |m: &[Vec<f64>]| m[i][j] / (m[i][i] * m[j][j]).sqrt();
                errors[3] = errors[3].max((rho(&w) - rho(&v)).abs());
            }
        }
        Ok(errors)
    })();
    let [kl, mean, sd, correlation] = match compared {
        Ok(errors) => errors,
        Err(error) => {
            return TemplateGate {
                subject: subject.into(),
                status: RowStatus::Failed,
                kl: None,
                mean_error: None,
                log_sd_ratio: None,
                correlation_error: None,
                reasons: vec![error.to_string()],
            }
        }
    };
    let reasons: Vec<String> = [
        ("joint divergence", kl, gates.max_kl),
        ("standardized mean error", mean, gates.max_mean_error),
        ("log SD ratio", sd, gates.max_log_sd_ratio),
        (
            "correlation error",
            correlation,
            gates.max_correlation_error,
        ),
    ]
    .into_iter()
    .filter(|(_, value, limit)| value.is_nan() || value > limit)
    .map(|(name, value, limit)| format!("{name} {value:.4e} above {limit:.4e}"))
    .collect();
    TemplateGate {
        subject: subject.into(),
        status: if reasons.is_empty() {
            RowStatus::Passed
        } else {
            RowStatus::Failed
        },
        kl: Some(kl),
        mean_error: Some(mean),
        log_sd_ratio: Some(sd),
        correlation_error: Some(correlation),
        reasons,
    }
}
