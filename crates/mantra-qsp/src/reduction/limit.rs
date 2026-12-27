//! A declared limit, compiled and qualified (issue #445): the child package (a scoped rewrite of
//! the parent through the authoring operations, or the caller's own package with its parameter
//! and object maps), its structural checks, an approach sequence of the parent toward the limit,
//! the child's calibration to the parent's anchor predictions on the design QoIs by the existing
//! `WeightedResidualCost` fit, and the validation gates on the held-out experiments. Candidate
//! validity, the approach, the calibration's convergence and the gates are reported apart; only a
//! child that passes all of them on a non-empty validation set is accepted and written.

use std::collections::{BTreeMap, BTreeSet};

use mantra_authoring::{apply_operations, Gate, TransformOperation};
use mantra_model::{
    held::HeldParameterRequest, load_model_package, ModelPackage, ParameterDomain, RuntimePolicy,
};
use mantra_types::{MantraError, Result};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};

use super::qoi::{Order, QoiKey, QoiModel};
use super::request::ReductionRequest;
use super::trace::{
    check_splits, design_keys, refuse_unsupported, BranchOutcome, BranchSign, ReductionInputs,
    ReductionTrace,
};
use crate::measurements::{MeasuredRecord, MeasurementRow, QspMeasurements, MEASUREMENTS_SCHEMA};
use crate::protocol::QspProtocol;
use crate::request::{
    Dependence, FailurePolicy, ObjectiveDeclaration, QspCalibrationRequest, ResidualTransform,
    VarianceMeaning, CALIBRATION_REQUEST_SCHEMA,
};

pub const REDUCTION_LIMIT_SCHEMA: &str = "mantra.reduction-limit/v1alpha1";
pub const REDUCTION_REPORT_SCHEMA: &str = "mantra.reduction-report/v1alpha1";

/// The limit a caller reads from a branch, anchored to the trace by digest.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct LimitDeclaration {
    pub schema_version: String,
    /// SHA-256 of the trace file the limit interprets.
    pub trace_sha256: String,
    pub branch: BranchSign,
    /// The analytic limit in words: what diverges or vanishes, what stays finite.
    pub description: String,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub assumptions: Vec<String>,
    pub limit: Limit,
    pub approach: Approach,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum Limit {
    /// Each parameter replaced by a constant wherever an expression reads it, then removed.
    Rewrite { substitutions: Vec<Substitution> },
    /// The child is the caller's package (`--reduced-package`); each of its free parameters
    /// starts from a monomial of the parent's values, or from the parent parameter of the same
    /// id.
    Supplied {
        #[serde(default)]
        map: Vec<ParameterMap>,
        /// The parent's states, inputs, endpoints and reactions and what became of each.
        #[serde(default)]
        objects: Vec<ObjectMap>,
    },
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Substitution {
    pub parameter: String,
    /// In the parameter's own unit.
    pub value: f64,
}

/// `child = coefficient * prod parent^power`, in the parents' natural values.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ParameterMap {
    pub parameter: String,
    pub coefficient: f64,
    #[serde(default)]
    pub powers: BTreeMap<String, f64>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ObjectMap {
    pub kind: ObjectKind,
    pub parent: String,
    /// Absent: removed.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub child: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub note: Option<String>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum ObjectKind {
    State,
    Input,
    Endpoint,
    Reaction,
}

/// The parent moved toward the limit: each named parameter scaled by each factor (vanishing:
/// divided, diverging: multiplied), the others at the anchor.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Approach {
    pub parameters: Vec<ApproachParameter>,
    /// Increasing, each above one.
    pub factors: Vec<f64>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ApproachParameter {
    pub parameter: String,
    pub direction: ApproachDirection,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum ApproachDirection {
    Vanishing,
    Diverging,
}

impl LimitDeclaration {
    pub fn validate(&self) -> Result<()> {
        if self.schema_version != REDUCTION_LIMIT_SCHEMA {
            return Err(MantraError::Validation(format!(
                "unsupported reduction limit schema {} (expected {REDUCTION_LIMIT_SCHEMA})",
                self.schema_version
            )));
        }
        if self.approach.parameters.is_empty() || self.approach.factors.is_empty() {
            return Err(MantraError::Validation(
                "a limit's approach names at least one parameter and one factor".into(),
            ));
        }
        if self
            .approach
            .factors
            .windows(2)
            .any(|w| w[1].partial_cmp(&w[0]) != Some(std::cmp::Ordering::Greater))
            || self
                .approach
                .factors
                .iter()
                .any(|f| !(f.is_finite() && *f > 1.0))
        {
            return Err(MantraError::Validation(
                "the approach factors are finite, above one and increasing".into(),
            ));
        }
        match &self.limit {
            Limit::Rewrite { substitutions } => {
                if substitutions.is_empty() || substitutions.iter().any(|s| !s.value.is_finite()) {
                    return Err(MantraError::Validation(
                        "a rewrite substitutes at least one parameter, each by a finite value"
                            .into(),
                    ));
                }
            }
            Limit::Supplied { map, .. } => {
                if map.iter().any(|m| {
                    !m.coefficient.is_finite() || m.powers.values().any(|p| !p.is_finite())
                }) {
                    return Err(MantraError::Validation(
                        "a parameter map's coefficient and powers are finite".into(),
                    ));
                }
            }
        }
        Ok(())
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ReductionReport {
    pub schema_version: String,
    pub inputs: ReductionInputs,
    pub trace_sha256: String,
    pub branch: BranchSign,
    pub declaration: LimitDeclaration,
    pub parent_semantic_hash: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub child_semantic_hash: Option<String>,
    pub candidate: Candidate,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub approach: Option<ApproachLedger>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub calibration: Option<CalibrationLedger>,
    pub validation: ValidationLedger,
    pub qualification: Qualification,
}

/// Whether the compiled child is a valid reduction of the parent, with the counts that show it.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Candidate {
    pub valid: bool,
    pub refusals: Vec<String>,
    pub parent: Counts,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub child: Option<Counts>,
    /// Each free child parameter's start, from the map at the parent's anchor.
    pub starts: Vec<NamedValue>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Counts {
    pub free_parameters: usize,
    pub states: usize,
    pub reactions: usize,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct NamedValue {
    pub name: String,
    pub value: f64,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ApproachLedger {
    pub points: Vec<ApproachPoint>,
    /// The distances fall strictly and the last is within the approach tolerance.
    pub converges: bool,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ApproachPoint {
    pub factor: f64,
    /// Root-mean-square of `(h_child - h_parent) / s` over the design QoIs.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub rms_scaled_distance: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub failure: Option<String>,
}

/// The child's calibration: `0.5 sum ((h_child - h_full(c_0)) / s)^2` over the design QoIs, the
/// existing `WeightedResidualCost` fit with the parent's anchor predictions as its targets and
/// weights `1 / s^2`. The targets are predictions, never observations.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct CalibrationLedger {
    pub objective: String,
    pub optimizer: String,
    pub converged: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub detail: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub prediction_matching_cost: Option<f64>,
    pub estimates: Vec<NamedValue>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub design_rms_scaled_error: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub design_max_scaled_error: Option<f64>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ValidationLedger {
    pub rows: Vec<ValidationResult>,
    pub by_experiment: Vec<GroupError>,
    pub by_endpoint: Vec<GroupError>,
    pub requested: usize,
    pub passed: usize,
    pub failed: usize,
    pub unavailable: usize,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_scaled_error: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub first_failure: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ValidationResult {
    pub experiment: String,
    pub endpoint: String,
    pub time: f64,
    pub scale: f64,
    pub tolerance: f64,
    pub protected: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub full: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub child: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub scaled_error: Option<f64>,
    pub status: RowStatus,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub detail: Option<String>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum RowStatus {
    Passed,
    Failed,
    /// An unprotected row whose endpoint the child does not have.
    Unavailable,
    /// The candidate was not valid or not calibrated: the row was not evaluated.
    NotEvaluated,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct GroupError {
    pub group: String,
    pub rows: usize,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub rms_scaled_error: Option<f64>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum QualificationStatus {
    Accepted,
    Rejected,
    /// Everything else held but no validation QoI was declared.
    Exploratory,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Qualification {
    pub status: QualificationStatus,
    pub reasons: Vec<String>,
}

/// The report, and the child only when it was accepted.
#[derive(Debug)]
pub struct LimitOutcome {
    pub report: ReductionReport,
    pub child: Option<ModelPackage>,
}

/// Every id the scientific model declares (parameters, states, inputs, endpoints, reactions,
/// outputs): what an object map may name.
fn declared_ids(package: &ModelPackage) -> Result<BTreeSet<String>> {
    fn walk(value: &Value, ids: &mut BTreeSet<String>) {
        match value {
            Value::Object(map) => {
                if let Some(Value::String(id)) = map.get("id") {
                    ids.insert(id.clone());
                }
                if let Some(Value::Array(names)) = map.get("compartments") {
                    ids.extend(names.iter().filter_map(|n| n.as_str().map(str::to_string)));
                }
                map.values().for_each(|v| walk(v, ids));
            }
            Value::Array(items) => items.iter().for_each(|v| walk(v, ids)),
            _ => {}
        }
    }
    let value = serde_json::to_value(&package.scientific_model)
        .map_err(|e| MantraError::Serialization(e.to_string()))?;
    let mut ids = BTreeSet::new();
    walk(&value, &mut ids);
    Ok(ids)
}

pub(super) fn counts(package: &ModelPackage, free: usize) -> Result<Counts> {
    let value = serde_json::to_value(&package.scientific_model)
        .map_err(|e| MantraError::Serialization(e.to_string()))?;
    let components = value["components"].as_array().cloned().unwrap_or_default();
    let length = |key: &str| -> usize {
        components
            .iter()
            .map(|c| c[key].as_array().map_or(0, Vec::len))
            .sum()
    };
    Ok(Counts {
        free_parameters: free,
        states: length("compartments"),
        reactions: length("reactions"),
    })
}

/// `package`'s random-effect blocks with the `dropped` effects marginalized out.
fn blocks_without(
    package: &ModelPackage,
    dropped: &[String],
) -> Result<Vec<mantra_model::RandomEffectBlock>> {
    let declared = &package.scientific_model.random_effects;
    if let Some(unknown) = dropped.iter().find(|id| {
        !declared
            .iter()
            .any(|b| b.effects.iter().any(|e| &e.0 == *id))
    }) {
        return Err(MantraError::Validation(format!(
            "the limit removes random effect {unknown}, which the parent does not declare"
        )));
    }
    let mut blocks = Vec::new();
    for block in declared {
        let kept: Vec<usize> = (0..block.effects.len())
            .filter(|&i| !dropped.contains(&block.effects[i].0))
            .collect();
        if kept.len() == block.effects.len() {
            blocks.push(block.clone());
            continue;
        }
        if !block.same.is_empty() || block.structure.is_some() {
            return Err(MantraError::Unsupported(format!(
                "random-effect block {} declares `same` replicas or a covariance structure: an \
                 effect is not dropped from it",
                block.id.0
            )));
        }
        if kept.is_empty() {
            continue;
        }
        let mut reduced = block.clone();
        reduced.effects = kept.iter().map(|&i| block.effects[i].clone()).collect();
        if !block.covariance.is_empty() {
            reduced.covariance = kept
                .iter()
                .map(|&i| kept.iter().map(|&j| block.covariance[i][j]).collect())
                .collect();
        }
        if let Some(lower) = &block.covariance_cholesky {
            let factor = mantra_model::principal_sub_block_factor(lower, &kept)?;
            // The matrix is the factor's own product, which the declaration requires.
            reduced.covariance = Vec::new();
            reduced.covariance_cholesky = Some(factor);
        }
        blocks.push(reduced);
    }
    Ok(blocks)
}

/// The parent with each substituted parameter written as a constant wherever an expression reads
/// it and removed, through the authoring operations under the compile gate. A zero is carried
/// through what it annihilates (a product, a quotient's numerator, a negation, a sum's term), so a
/// vanishing rate removes its term rather than leave a dimensionless literal where a rate was.
fn rewrite(package: &ModelPackage, substitutions: &[Substitution]) -> Result<ModelPackage> {
    rewrite_with_effects(package, substitutions, &[], &[])
}

/// A random effect written as a loading times another effect of its block (issue #446): the law
/// it has where its variance given that effect is zero.
pub(super) struct MergedEffect<'a> {
    pub effect: &'a str,
    pub into: &'a str,
    /// The loading's parameter, added to the child.
    pub loading: Value,
}

/// [`rewrite`], with each of the `dropped` random effects also written as zero wherever an
/// expression reads it, each `merged` one as its loading times the effect it follows, and both
/// removed from their block by marginalization (issue #446): the retained effects keep the
/// principal sub-block of their covariance, never the law conditional on a removed one being
/// zero, and a block left empty is removed.
pub(super) fn rewrite_with_effects(
    package: &ModelPackage,
    substitutions: &[Substitution],
    dropped: &[String],
    merged: &[MergedEffect<'_>],
) -> Result<ModelPackage> {
    fn is_zero(value: &Value) -> bool {
        value.get("op").and_then(Value::as_str) == Some("constant")
            && value.get("value").and_then(Value::as_f64) == Some(0.0)
    }
    fn zero() -> Value {
        json!({"op": "constant", "value": 0.0})
    }
    fn substitute(value: &Value, targets: &BTreeMap<(&str, &str), Value>) -> Value {
        match value {
            Value::Object(map) => {
                if let (Some(op), Some(id)) = (
                    map.get("op").and_then(Value::as_str),
                    map.get("id").and_then(Value::as_str),
                ) {
                    if let Some(replacement) = targets.get(&(op, id)) {
                        return replacement.clone();
                    }
                }
                let mut out: serde_json::Map<String, Value> = map
                    .iter()
                    .map(|(key, child)| (key.clone(), substitute(child, targets)))
                    .collect();
                match out.get("op").and_then(Value::as_str) {
                    Some("multiply") => {
                        if out["args"]
                            .as_array()
                            .is_some_and(|a| a.iter().any(is_zero))
                        {
                            return zero();
                        }
                    }
                    Some("divide") => {
                        if out.get("numerator").is_some_and(is_zero) {
                            return zero();
                        }
                    }
                    Some("negate") => {
                        if out.get("arg").is_some_and(is_zero) {
                            return zero();
                        }
                    }
                    Some("add") => {
                        let kept: Vec<Value> = out["args"]
                            .as_array()
                            .map(|a| a.iter().filter(|x| !is_zero(x)).cloned().collect())
                            .unwrap_or_default();
                        match kept.len() {
                            0 => return zero(),
                            1 => return kept.into_iter().next().expect("one"),
                            _ => {
                                out.insert("args".into(), Value::Array(kept));
                            }
                        }
                    }
                    Some("subtract") => {
                        let left = out.get("left").cloned().unwrap_or(Value::Null);
                        let right = out.get("right").cloned().unwrap_or(Value::Null);
                        match (is_zero(&left), is_zero(&right)) {
                            (true, true) => return zero(),
                            (false, true) => return left,
                            (true, false) => return json!({"op": "negate", "arg": right}),
                            (false, false) => {}
                        }
                    }
                    _ => {}
                }
                Value::Object(out)
            }
            Value::Array(items) => {
                Value::Array(items.iter().map(|v| substitute(v, targets)).collect())
            }
            other => other.clone(),
        }
    }
    let source =
        serde_json::to_vec(package).map_err(|e| MantraError::Serialization(e.to_string()))?;
    let document: Value =
        serde_json::from_slice(&source).map_err(|e| MantraError::Serialization(e.to_string()))?;
    let targets: BTreeMap<(&str, &str), Value> = substitutions
        .iter()
        .map(|s| {
            (
                ("fixed", s.parameter.as_str()),
                json!({"op": "constant", "value": s.value}),
            )
        })
        .chain(
            dropped
                .iter()
                .map(|id| (("random_effect", id.as_str()), zero())),
        )
        .chain(merged.iter().map(|m| {
            (
                ("random_effect", m.effect),
                json!({"op": "multiply", "args": [
                    {"op": "fixed", "id": m.loading["id"]},
                    {"op": "random_effect", "id": m.into}]}),
            )
        }))
        .collect();
    let mut model = substitute(&document["scientific_model"], &targets);
    let removed: Vec<String> = dropped
        .iter()
        .cloned()
        .chain(merged.iter().map(|m| m.effect.to_string()))
        .collect();
    if !removed.is_empty() {
        let blocks = blocks_without(package, &removed)?;
        model["random_effects"] =
            serde_json::to_value(blocks).map_err(|e| MantraError::Serialization(e.to_string()))?;
    }
    let parameters = model["parameters"]
        .as_array_mut()
        .ok_or_else(|| MantraError::Validation("the parent declares no parameter list".into()))?;
    for substitution in substitutions {
        let index = parameters
            .iter()
            .position(|p| p["id"] == substitution.parameter.as_str())
            .ok_or_else(|| {
                MantraError::Validation(format!(
                    "the rewrite substitutes parameter {}, which the parent does not declare",
                    substitution.parameter
                ))
            })?;
        parameters.remove(index);
    }
    parameters.extend(merged.iter().map(|m| m.loading.clone()));
    let patch = vec![json!({"op": "replace", "path": "/scientific_model", "value": model})];
    let transformed = apply_operations(
        &source,
        &[TransformOperation::JsonPatch { patch }],
        Gate::Compile,
    )
    .map_err(|e| MantraError::Validation(format!("the rewritten child does not compile: {e}")))?;
    Ok(load_model_package(&transformed.bytes)?.package)
}

pub(super) fn set_values(package: &ModelPackage, values: &BTreeMap<String, f64>) -> ModelPackage {
    let mut out = package.clone();
    for parameter in &mut out.scientific_model.parameters {
        if let Some(value) = values.get(&parameter.id.0) {
            parameter.value = *value;
        }
    }
    out
}

/// The child's free parameter values at a parent point, by the declared map.
fn child_values(
    limit: &Limit,
    child: &ModelPackage,
    parent_values: &BTreeMap<String, f64>,
) -> Result<BTreeMap<String, f64>> {
    let mut values = BTreeMap::new();
    for parameter in &child.scientific_model.parameters {
        let id = &parameter.id.0;
        let mapped = match limit {
            Limit::Rewrite { .. } => None,
            Limit::Supplied { map, .. } => map.iter().find(|m| &m.parameter == id),
        };
        let value = match mapped {
            Some(entry) => {
                let mut value = entry.coefficient;
                for (name, power) in &entry.powers {
                    let base = parent_values.get(name).ok_or_else(|| {
                        MantraError::Validation(format!(
                            "the map of {id} reads parent parameter {name}, which the parent does \
                             not declare"
                        ))
                    })?;
                    value *= mantra_types::math::powf(*base, *power);
                }
                value
            }
            None => match parent_values.get(id) {
                Some(value) => *value,
                None if parameter.role != mantra_model::ParameterRole::Structural => {
                    parameter.value
                }
                None => {
                    return Err(MantraError::Validation(format!(
                        "child parameter {id} is neither a parent parameter nor mapped"
                    )))
                }
            },
        };
        values.insert(id.clone(), value);
    }
    Ok(values)
}

fn rms(errors: &[f64]) -> Option<f64> {
    (!errors.is_empty())
        .then(|| (errors.iter().map(|e| e * e).sum::<f64>() / errors.len() as f64).sqrt())
}

/// Compiles, checks, calibrates and gates the declared limit.
#[allow(clippy::too_many_arguments)]
pub fn apply_limit(
    package: &ModelPackage,
    protocol: &QspProtocol,
    request: &ReductionRequest,
    trace: &ReductionTrace,
    trace_sha256: &str,
    declaration: &LimitDeclaration,
    supplied: Option<&ModelPackage>,
    inputs: ReductionInputs,
    policy: &RuntimePolicy,
) -> Result<LimitOutcome> {
    policy.validate()?;
    request.validate()?;
    declaration.validate()?;
    refuse_unsupported(package)?;
    check_splits(protocol, request)?;
    if declaration.trace_sha256 != trace_sha256 {
        return Err(MantraError::Validation(
            "the limit declaration names another trace (its trace_sha256 differs from the trace \
             file's)"
                .into(),
        ));
    }
    if trace.inputs.model_sha256 != inputs.model_sha256
        || trace.inputs.protocol_sha256 != inputs.protocol_sha256
        || trace.inputs.request_sha256 != inputs.request_sha256
        || trace.model_semantic_hash != package.semantic_hash()?
    {
        return Err(MantraError::Validation(
            "the trace was made from other inputs: its model, protocol or request digest differs \
             from these"
                .into(),
        ));
    }
    let branch = trace
        .branches
        .iter()
        .find(|b| b.sign == declaration.branch)
        .ok_or_else(|| MantraError::Validation("the trace has no such branch".into()))?;
    if branch.outcome != BranchOutcome::BoundaryCandidate {
        return Err(MantraError::Validation(format!(
            "the {:?} branch ended {:?}, not at a boundary candidate: there is no boundary for a \
             limit to interpret",
            declaration.branch, branch.outcome
        )));
    }
    let child_package = match (&declaration.limit, supplied) {
        (Limit::Rewrite { .. }, Some(_)) => {
            return Err(MantraError::Validation(
                "a rewrite limit builds its own child: a supplied package is refused".into(),
            ))
        }
        (Limit::Supplied { .. }, None) => {
            return Err(MantraError::Validation(
                "a supplied limit needs the reduced package (`--reduced-package`)".into(),
            ))
        }
        (Limit::Rewrite { substitutions }, None) => rewrite(package, substitutions),
        (Limit::Supplied { .. }, Some(child)) => Ok(child.clone()),
    };
    let solver = policy.generic_ode_solver;
    mantra_exec::scope(policy.num_threads, || {
        qualify(
            package,
            protocol,
            request,
            trace_sha256,
            declaration,
            child_package,
            inputs,
            policy,
            solver,
        )
    })?
}

#[allow(clippy::too_many_arguments)]
fn qualify(
    package: &ModelPackage,
    protocol: &QspProtocol,
    request: &ReductionRequest,
    trace_sha256: &str,
    declaration: &LimitDeclaration,
    child_package: Result<ModelPackage>,
    inputs: ReductionInputs,
    policy: &RuntimePolicy,
    solver: mantra_model::GenericOdeSolverPolicy,
) -> Result<LimitOutcome> {
    let keys = design_keys(request);
    let parent = QoiModel::compile(package, protocol, request.held.as_ref(), keys.clone())?;
    let parent_free = parent.compiled.plan.fixed_parameter_ids.len();
    let mut refusals: Vec<String> = Vec::new();
    let parent_counts = counts(package, parent_free)?;
    let parent_values: BTreeMap<String, f64> = package
        .scientific_model
        .parameters
        .iter()
        .map(|p| (p.id.0.clone(), p.value))
        .collect();
    let mut child_counts = None;
    let mut starts = Vec::new();
    let mut child_init: Option<ModelPackage> = None;
    let mut child_held: Option<HeldParameterRequest> = None;
    match child_package {
        Err(error) => refusals.push(error.to_string()),
        Ok(child) => {
            let checked = (|| -> Result<()> {
                refuse_unsupported(&child)?;
                let values = child_values(&declaration.limit, &child, &parent_values)?;
                let init = set_values(&child, &values);
                let held = request.held.clone();
                let child_model = QoiModel::compile(&init, protocol, held.as_ref(), keys.clone())
                    .map_err(|e| {
                    MantraError::Validation(format!(
                        "the child cannot predict the design QoIs under the protocol: {e}"
                    ))
                })?;
                let free = child_model.compiled.plan.fixed_parameter_ids.len();
                child_counts = Some(counts(&init, free)?);
                starts = child_model
                    .compiled
                    .plan
                    .fixed_parameter_values()
                    .into_iter()
                    .map(|(name, value)| NamedValue { name, value })
                    .collect();
                if free + 1 != parent_free {
                    refusals.push(format!(
                        "the child has {free} free coordinates and the parent {parent_free}: an \
                         MBAM step removes exactly one combination"
                    ));
                }
                let child_ids = declared_ids(&init)?;
                let parent_ids = declared_ids(package)?;
                for row in request.validation.iter().filter(|r| r.protected) {
                    if !child_ids.contains(&row.endpoint) {
                        refusals.push(format!(
                            "protected endpoint {} (experiment {}) is not in the child",
                            row.endpoint, row.experiment
                        ));
                    }
                }
                if let Limit::Supplied { objects, map } = &declaration.limit {
                    for object in objects {
                        if !parent_ids.contains(&object.parent) {
                            refusals.push(format!(
                                "the object map names {:?} {}, which the parent does not declare",
                                object.kind, object.parent
                            ));
                        }
                        if let Some(child) = &object.child {
                            if !child_ids.contains(child) {
                                refusals.push(format!(
                                    "the object map sends {:?} {} to {child}, which the child \
                                     does not declare",
                                    object.kind, object.parent
                                ));
                            }
                        }
                    }
                    for entry in map {
                        if !child_ids.contains(&entry.parameter) {
                            refusals.push(format!(
                                "the parameter map starts {}, which the child does not declare",
                                entry.parameter
                            ));
                        }
                    }
                }
                child_init = Some(init);
                child_held = held;
                Ok(())
            })();
            if let Err(error) = checked {
                refusals.push(error.to_string());
            }
        }
    }
    let valid = refusals.is_empty();
    // The approach: the parent moved toward the limit against the child mapped from it.
    let approach = match (&child_init, valid) {
        (Some(child), true) => Some(approach_ledger(
            package,
            child,
            &parent,
            protocol,
            request,
            declaration,
            &parent_values,
            solver,
        )?),
        _ => None,
    };
    let anchor_eval = parent
        .evaluate(&parent.anchor(), Order::Values, solver)?
        .complete()?;
    let targets: Vec<f64> = anchor_eval
        .values
        .iter()
        .map(|v| v.expect("complete"))
        .collect();
    let calibration = match (&child_init, valid) {
        (Some(child), true) => Some(calibrate(
            child,
            protocol,
            request,
            child_held.as_ref(),
            &keys,
            &targets,
            policy,
        )?),
        _ => None,
    };
    let (calibration_ledger, fitted) = match calibration {
        Some((ledger, fitted)) => (Some(ledger), fitted),
        None => (None, None),
    };
    let mut calibration_ledger = calibration_ledger;
    if let (Some(ledger), Some(child)) = (calibration_ledger.as_mut(), fitted.as_ref()) {
        let child_model = QoiModel::compile(child, protocol, child_held.as_ref(), keys.clone())?;
        let evaluation = child_model.evaluate(&child_model.anchor(), Order::Values, solver)?;
        let errors: Vec<f64> = evaluation
            .values
            .iter()
            .zip(&targets)
            .zip(&keys)
            .filter_map(|((value, target), key)| value.map(|v| (v - target) / key.scale))
            .collect();
        if errors.len() == keys.len() {
            ledger.design_rms_scaled_error = rms(&errors);
            ledger.design_max_scaled_error =
                Some(errors.iter().fold(0.0_f64, |m, e| m.max(e.abs())));
        }
    }
    let validation = validate(
        package,
        fitted
            .as_ref()
            .filter(|_| calibration_ledger.as_ref().is_some_and(|c| c.converged)),
        protocol,
        request,
        child_held.as_ref(),
        solver,
    )?;
    let mut reasons = refusals.clone();
    if let Some(approach) = &approach {
        if !approach.converges {
            reasons.push(
                "the parent's approach sequence does not converge to the child within the \
                 approach tolerance"
                    .into(),
            );
        }
    }
    if let Some(ledger) = &calibration_ledger {
        if !ledger.converged {
            reasons.push(format!(
                "the child's calibration did not converge{}",
                ledger
                    .detail
                    .as_ref()
                    .map_or(String::new(), |d| format!(": {d}"))
            ));
        }
    }
    if validation.failed > 0 {
        reasons.push(format!(
            "{} of {} validation QoIs failed their gates{}",
            validation.failed,
            validation.requested,
            validation
                .first_failure
                .as_ref()
                .map_or(String::new(), |f| format!("; first: {f}"))
        ));
    }
    let status = if !reasons.is_empty() {
        QualificationStatus::Rejected
    } else if request.validation.is_empty() {
        reasons.push("no validation QoI was declared: the child is exploratory".into());
        QualificationStatus::Exploratory
    } else {
        QualificationStatus::Accepted
    };
    let accepted = status == QualificationStatus::Accepted;
    let child_semantic_hash = match &fitted {
        Some(child) => Some(child.semantic_hash()?),
        None => match &child_init {
            Some(child) => Some(child.semantic_hash()?),
            None => None,
        },
    };
    Ok(LimitOutcome {
        report: ReductionReport {
            schema_version: REDUCTION_REPORT_SCHEMA.into(),
            inputs,
            trace_sha256: trace_sha256.into(),
            branch: declaration.branch,
            declaration: declaration.clone(),
            parent_semantic_hash: package.semantic_hash()?,
            child_semantic_hash,
            candidate: Candidate {
                valid,
                refusals,
                parent: parent_counts,
                child: child_counts,
                starts,
            },
            approach,
            calibration: calibration_ledger,
            validation,
            qualification: Qualification { status, reasons },
        },
        child: if accepted { fitted } else { None },
    })
}

#[allow(clippy::too_many_arguments)]
fn approach_ledger(
    package: &ModelPackage,
    child: &ModelPackage,
    parent: &QoiModel,
    protocol: &QspProtocol,
    request: &ReductionRequest,
    declaration: &LimitDeclaration,
    parent_values: &BTreeMap<String, f64>,
    solver: mantra_model::GenericOdeSolverPolicy,
) -> Result<ApproachLedger> {
    let plan = &parent.compiled.plan;
    let anchor = parent.anchor();
    let mut moves: Vec<(usize, String, ApproachDirection)> = Vec::new();
    for entry in &declaration.approach.parameters {
        let index = plan
            .fixed_parameter_ids
            .iter()
            .position(|id| id.0 == entry.parameter)
            .ok_or_else(|| {
                MantraError::Validation(format!(
                    "the approach moves {}, which is not a free coordinate of the parent",
                    entry.parameter
                ))
            })?;
        let positive = package
            .scientific_model
            .parameters
            .iter()
            .any(|p| p.id.0 == entry.parameter && p.domain == ParameterDomain::Positive);
        if !positive {
            return Err(MantraError::Validation(format!(
                "the approach scales {}, which is not a positive parameter on the log chart",
                entry.parameter
            )));
        }
        moves.push((index, entry.parameter.clone(), entry.direction));
    }
    let mut points = Vec::new();
    for &factor in &declaration.approach.factors {
        let log_factor = mantra_types::math::ln(factor);
        let mut coordinates = anchor.clone();
        let mut values = parent_values.clone();
        for (index, name, direction) in &moves {
            let sign = match direction {
                ApproachDirection::Vanishing => -1.0,
                ApproachDirection::Diverging => 1.0,
            };
            coordinates[*index] += sign * log_factor;
            if let Some(value) = values.get_mut(name) {
                *value *= mantra_types::math::exp(sign * log_factor);
            }
        }
        let outcome = (|| -> Result<f64> {
            let full = parent
                .evaluate(&coordinates, Order::Values, solver)?
                .complete()?;
            let mapped = child_values(&declaration.limit, child, &values)?;
            let moved = set_values(child, &mapped);
            let child_model =
                QoiModel::compile(&moved, protocol, request.held.as_ref(), parent.keys.clone())?;
            let reduced = child_model
                .evaluate(&child_model.anchor(), Order::Values, solver)?
                .complete()?;
            let errors: Vec<f64> = full
                .values
                .iter()
                .zip(&reduced.values)
                .zip(&parent.keys)
                .map(|((a, b), key)| (b.expect("complete") - a.expect("complete")) / key.scale)
                .collect();
            Ok(rms(&errors).unwrap_or(0.0))
        })();
        points.push(match outcome {
            Ok(distance) => ApproachPoint {
                factor,
                rms_scaled_distance: Some(distance),
                failure: None,
            },
            Err(error) => ApproachPoint {
                factor,
                rms_scaled_distance: None,
                failure: Some(error.to_string()),
            },
        });
    }
    let distances: Vec<Option<f64>> = points.iter().map(|p| p.rms_scaled_distance).collect();
    let converges = distances.iter().all(Option::is_some)
        && distances
            .windows(2)
            .all(|w| w[1].unwrap_or(f64::INFINITY) < w[0].unwrap_or(f64::INFINITY))
        && distances
            .last()
            .copied()
            .flatten()
            .is_some_and(|d| d <= request.gates.approach_tolerance);
    Ok(ApproachLedger { points, converges })
}

fn calibrate(
    child: &ModelPackage,
    protocol: &QspProtocol,
    request: &ReductionRequest,
    held: Option<&HeldParameterRequest>,
    keys: &[QoiKey],
    targets: &[f64],
    policy: &RuntimePolicy,
) -> Result<(CalibrationLedger, Option<ModelPackage>)> {
    let measurements = QspMeasurements {
        schema_version: MEASUREMENTS_SCHEMA.into(),
        protocol: protocol.id.clone(),
        record_values: Vec::new(),
        rows: keys
            .iter()
            .zip(targets)
            .map(|(key, target)| MeasurementRow {
                experiment: key.experiment.clone(),
                replicate: None,
                endpoint: key.endpoint.clone(),
                time: key.time,
                order: None,
                weight: Some(1.0 / (key.scale * key.scale)),
                record_values: Default::default(),
                record: MeasuredRecord::Observation { value: *target },
            })
            .collect(),
    };
    let calibration_request = QspCalibrationRequest {
        schema_version: CALIBRATION_REQUEST_SCHEMA.into(),
        digests: None,
        objective: ObjectiveDeclaration::WeightedResidualCost {
            transform: ResidualTransform::Identity,
            variance_meaning: VarianceMeaning::Uninterpreted,
            weights: Vec::new(),
        },
        held: held.cloned(),
        dependence: Dependence::IndependentRecords,
        failure_policy: FailurePolicy::RefuseTrial,
        optimizer: request.calibration.optimizer.clone(),
        max_iterations: request.calibration.max_iterations,
        predicted_decrease_tolerance: request.calibration.predicted_decrease_tolerance,
        trust_region_step: Default::default(),
        global_search: None,
    };
    let fit = crate::fit::fit(child, protocol, &measurements, &calibration_request, policy)?;
    let (converged, detail) = match (&fit.wrc, &fit.outcome) {
        (Some(wrc), _) => (wrc.converged, wrc.detail.clone()),
        (None, outcome) => (false, Some(format!("no fit ran: {outcome:?}"))),
    };
    let estimates = fit
        .estimates
        .iter()
        .filter(|e| !e.held)
        .map(|e| NamedValue {
            name: e.parameter.clone(),
            value: e.value,
        })
        .collect();
    let compiled = crate::compile::compile(
        child,
        protocol,
        Some(&measurements),
        Some(&calibration_request),
    )?;
    let fitted = crate::profile::fitted_package(child, &compiled, &calibration_request, &fit).ok();
    Ok((
        CalibrationLedger {
            objective: calibration_request.objective.name().into(),
            optimizer: request.calibration.optimizer.clone(),
            converged,
            detail,
            prediction_matching_cost: fit.total,
            estimates,
            design_rms_scaled_error: None,
            design_max_scaled_error: None,
        },
        fitted,
    ))
}

fn validate(
    package: &ModelPackage,
    child: Option<&ModelPackage>,
    protocol: &QspProtocol,
    request: &ReductionRequest,
    held: Option<&HeldParameterRequest>,
    solver: mantra_model::GenericOdeSolverPolicy,
) -> Result<ValidationLedger> {
    let rows = &request.validation;
    let mut results: Vec<ValidationResult> = rows
        .iter()
        .map(|row| ValidationResult {
            experiment: row.experiment.clone(),
            endpoint: row.endpoint.clone(),
            time: row.time,
            scale: row.scale,
            tolerance: row.tolerance,
            protected: row.protected,
            full: None,
            child: None,
            scaled_error: None,
            status: RowStatus::NotEvaluated,
            detail: None,
        })
        .collect();
    let key = |row: &super::request::ValidationRow| QoiKey {
        experiment: row.experiment.clone(),
        endpoint: row.endpoint.clone(),
        time: row.time,
        scale: row.scale,
    };
    let mut gate_failures: Vec<String> = Vec::new();
    if let (Some(child), false) = (child, rows.is_empty()) {
        let parent = QoiModel::compile(
            package,
            protocol,
            request.held.as_ref(),
            rows.iter().map(key).collect(),
        )?;
        let full = parent.evaluate(&parent.anchor(), Order::Values, solver)?;
        let child_ids = declared_ids(child)?;
        let available: Vec<usize> = (0..rows.len())
            .filter(|&k| child_ids.contains(&rows[k].endpoint))
            .collect();
        let reduced = if available.is_empty() {
            None
        } else {
            let model = QoiModel::compile(
                child,
                protocol,
                held,
                available.iter().map(|&k| key(&rows[k])).collect(),
            )?;
            Some((
                model.evaluate(&model.anchor(), Order::Values, solver)?,
                model,
            ))
        };
        for (k, result) in results.iter_mut().enumerate() {
            result.full = full.values[k];
            if let Some((experiment, message)) =
                full.failures.iter().find(|(e, _)| *e == rows[k].experiment)
            {
                result.status = RowStatus::Failed;
                result.detail = Some(format!("the parent failed on {experiment}: {message}"));
                continue;
            }
            let Some(position) = available.iter().position(|&a| a == k) else {
                result.status = if rows[k].protected {
                    RowStatus::Failed
                } else {
                    RowStatus::Unavailable
                };
                result.detail = Some(format!("the child has no endpoint {}", rows[k].endpoint));
                continue;
            };
            let (evaluation, _) = reduced.as_ref().expect("an available row");
            if let Some((_, message)) = evaluation
                .failures
                .iter()
                .find(|(e, _)| *e == rows[k].experiment)
            {
                result.status = RowStatus::Failed;
                result.detail = Some(format!("the child failed: {message}"));
                continue;
            }
            let child_value = evaluation.values[position];
            result.child = child_value;
            let (Some(a), Some(b)) = (result.full, child_value) else {
                result.status = RowStatus::Failed;
                result.detail = Some("no prediction".into());
                continue;
            };
            let scaled = (b - a) / rows[k].scale;
            result.scaled_error = Some(scaled);
            let within = (b - a).abs() <= rows[k].tolerance
                && scaled.abs() <= request.gates.max_scaled_error;
            result.status = if within {
                RowStatus::Passed
            } else {
                RowStatus::Failed
            };
            if !within {
                result.detail = Some(format!(
                    "|child - full| = {:.4e} against tolerance {:.4e}; scaled {:.4e} against \
                     {:.4e}",
                    (b - a).abs(),
                    rows[k].tolerance,
                    scaled.abs(),
                    request.gates.max_scaled_error
                ));
            }
        }
    }
    for result in &results {
        if result.status == RowStatus::Failed {
            gate_failures.push(format!(
                "{} {} at {}: {}",
                result.experiment,
                result.endpoint,
                result.time,
                result.detail.clone().unwrap_or_default()
            ));
        }
    }
    let group = |name: &dyn Fn(&ValidationResult) -> String| -> Vec<GroupError> {
        let mut groups: BTreeMap<String, (usize, Vec<f64>)> = BTreeMap::new();
        for result in &results {
            let entry = groups.entry(name(result)).or_default();
            entry.0 += 1;
            if let Some(e) = result.scaled_error {
                entry.1.push(e);
            }
        }
        groups
            .into_iter()
            .map(|(group, (rows, errors))| GroupError {
                group,
                rows,
                rms_scaled_error: if errors.len() == rows {
                    rms(&errors)
                } else {
                    None
                },
            })
            .collect()
    };
    let by_experiment = group(&|r| r.experiment.clone());
    let by_endpoint = group(&|r| r.endpoint.clone());
    let count = |status: RowStatus| results.iter().filter(|r| r.status == status).count();
    let evaluated: Vec<f64> = results.iter().filter_map(|r| r.scaled_error).collect();
    Ok(ValidationLedger {
        requested: results.len(),
        passed: count(RowStatus::Passed),
        failed: count(RowStatus::Failed),
        unavailable: count(RowStatus::Unavailable),
        max_scaled_error: (!evaluated.is_empty())
            .then(|| evaluated.iter().fold(0.0_f64, |m, e| m.max(e.abs()))),
        first_failure: gate_failures.into_iter().next(),
        by_experiment,
        by_endpoint,
        rows: results,
    })
}
