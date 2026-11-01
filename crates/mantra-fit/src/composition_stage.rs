//! Sequential use of a composition (issue #34): fitting a downstream model with an upstream model
//! frozen, or its trajectory replayed, from a previous fit.
//!
//! A sequential stage is an analysis artifact, never a change to either child. It is built from
//! the composition, its children, the event document, and the upstream child's own fit (a
//! [`FitResult`] on its own data). It yields an ordinary package, a held-parameter request and an
//! event document that `mantra fit` then fits like any other, plus a record of what the stage means.
//! The modes are the sequential methods of Zhang, Beal and Sheiner (J Pharmacokinet Pharmacodyn,
//! 2003), against the simultaneous fit of the flattened composition:
//!
//! - `simultaneous`: the flattened composition, every parameter estimated on all the data.
//! - `ppp_and_d`: the upstream child's population parameters frozen at its fit, its data kept, so
//!   its subjects' random effects are still estimated, now from both endpoints.
//! - `ppp`: the same, with the upstream observations marked excluded (never dropped): its random
//!   effects are integrated over their frozen prior and informed by the downstream data alone.
//! - `ipp`: each subject's upstream random effects fixed at the upstream fit's conditional modes
//!   (empirical Bayes estimates), carried as subject covariates; the upstream data excluded.
//! - `ippse`: as `ipp`, with each subject's upstream effects `eta = eta_hat + L z`, `L L^T` the
//!   inverse of the conditional Hessian at the mode and `z` a standard normal effect held at the
//!   identity: the mode's uncertainty integrated rather than ignored. Gaussian in the effects'
//!   chart, which the record says.
//! - `replay`: the downstream child alone, its input reading the upstream output at the upstream
//!   fit's modes as a declared smooth series: a stored trajectory, constant with respect to the
//!   fit's coordinates. Its objective is conditional on that path and is not comparable with the
//!   others' values.
//!
//! A sequential mode needs the upstream child not to read any downstream signal: with feedback the
//! upstream fit alone is not the upstream model, and the mode is refused.

use std::collections::{BTreeMap, BTreeSet};

use mantra_model::composition::document::ModelComposition;
use mantra_model::composition::flatten::{flatten, CompositionRecord};
use mantra_model::composition::lower::lower_package;
use mantra_model::held::{HeldParameterRequest, HeldTarget};
use mantra_model::{
    CovarianceStructure, CovariateDeclaration, Endpoint, Expression, ModelPackage,
    PredictionSource, SeriesImputation, SmoothCurve, StructuralComponent,
};
use mantra_types::{MantraError, Result, SemanticId};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};

use crate::FitResult;

pub const COMPOSITION_STAGE_SCHEMA: &str = "mantra.composition-stage/v1alpha1";

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum SequentialMode {
    Simultaneous,
    PppAndD,
    Ppp,
    Ipp,
    Ippse,
    Replay,
}

impl SequentialMode {
    pub const ALL: [SequentialMode; 6] = [
        Self::Simultaneous,
        Self::PppAndD,
        Self::Ppp,
        Self::Ipp,
        Self::Ippse,
        Self::Replay,
    ];

    pub fn label(self) -> &'static str {
        match self {
            Self::Simultaneous => "simultaneous",
            Self::PppAndD => "ppp_and_d",
            Self::Ppp => "ppp",
            Self::Ipp => "ipp",
            Self::Ippse => "ippse",
            Self::Replay => "replay",
        }
    }
}

/// The stage document, `mantra.composition-stage/v1alpha1`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct CompositionStageRequest {
    pub schema_version: String,
    pub mode: SequentialMode,
    /// The child fitted first, whose fit the stage freezes or replays. Not used by
    /// `simultaneous`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub upstream: Option<String>,
    /// The replayed trajectory's grid spacing, in the events' time unit (`replay` only).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub replay_every: Option<f64>,
}

/// What a stage is, beside its package, held request and events.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct StageRecord {
    pub schema_version: String,
    pub mode: SequentialMode,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub upstream: Option<String>,
    /// What the stage's objective is: the population objective it fits, and conditional on what.
    pub objective: String,
    /// The parameters and random-effect groups the stage holds at the upstream fit.
    pub held: Vec<String>,
    /// Observation records marked excluded, never dropped.
    pub excluded_observations: usize,
    /// Dose records the stage's model does not receive (`replay`: the downstream child is not
    /// dosed), removed from its events and counted here.
    pub doses_removed: usize,
    /// Observations of a child the stage's model does not contain (`replay`: the upstream's),
    /// removed from its events and counted here.
    pub observations_removed: usize,
    /// Subject covariates the stage adds (`ipp`, `ippse`) or series it adds (`replay`).
    pub covariates_added: Vec<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub replay_points: Option<usize>,
    /// The upstream fit's objective, converged flag and the semantic hash of its fitted model.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub upstream_fit: Option<Value>,
}

/// A stage ready to fit.
#[derive(Debug, Clone)]
pub struct CompositionStage {
    pub package: ModelPackage,
    pub held: Option<HeldParameterRequest>,
    pub events: Value,
    pub record: StageRecord,
}

fn error(message: String) -> MantraError {
    MantraError::Validation(message)
}

fn repin(
    composition: &ModelComposition,
    packages: &BTreeMap<String, ModelPackage>,
) -> Result<ModelComposition> {
    let mut out = composition.clone();
    for child in &mut out.children {
        child.semantic_hash = packages[&child.namespace].semantic_hash()?;
    }
    Ok(out)
}

/// Every observation-like record of `endpoints` marked excluded with `reason`.
fn exclude(events: &mut Value, endpoints: &BTreeSet<String>, reason: &str) -> usize {
    let mut count = 0;
    for record in events["records"].as_array_mut().into_iter().flatten() {
        let endpoint = record
            .get("endpoint")
            .and_then(|e| e.as_str())
            .map(String::from);
        if record["kind"] == json!("observation")
            && endpoint.as_ref().is_some_and(|e| endpoints.contains(e))
        {
            let value = record["value"].clone();
            record["kind"] = json!("excluded_observation");
            record["value"] = value;
            record["reason"] = json!(reason);
            count += 1;
        }
    }
    count
}

/// Every observation's endpoint rewritten to the flattened name a unique child declares.
fn rebind(events: &mut Value, endpoints: &[String]) -> Result<()> {
    for record in events["records"].as_array_mut().into_iter().flatten() {
        if let Some(endpoint) = record.get("endpoint").and_then(|e| e.as_str()) {
            if endpoints.iter().any(|e| e == endpoint) {
                continue;
            }
            let matches: Vec<&String> = endpoints
                .iter()
                .filter(|e| e.split_once('.').map(|(_, id)| id) == Some(endpoint))
                .collect();
            match matches.as_slice() {
                [one] => record["endpoint"] = json!(one),
                _ => {
                    return Err(error(format!(
                        "endpoint {endpoint} does not name one child's endpoint"
                    )))
                }
            }
        }
    }
    Ok(())
}

fn subject_order(events: &Value) -> Vec<String> {
    let mut seen = Vec::new();
    for record in events["records"].as_array().into_iter().flatten() {
        if let Some(subject) = record["subject"].as_str() {
            if !seen.iter().any(|s: &String| s == subject) {
                seen.push(subject.to_string());
            }
        }
    }
    seen
}

fn renumber(events: &mut Value) {
    if let Some(records) = events["records"].as_array_mut() {
        records.sort_by(|a, b| {
            let key = |r: &Value| {
                (
                    r["subject"].as_str().unwrap_or("").to_string(),
                    r["time"].as_f64().unwrap_or(0.0),
                )
            };
            let (ka, kb) = (key(a), key(b));
            ka.0.cmp(&kb.0)
                .then(ka.1.partial_cmp(&kb.1).unwrap_or(std::cmp::Ordering::Equal))
        });
        for (row, record) in records.iter_mut().enumerate() {
            record["source_row"] = json!(row);
        }
    }
}

/// `expression` with every random effect in `values` replaced by its expression.
fn replace_random_effects(
    expression: &Expression,
    values: &BTreeMap<String, Value>,
) -> Result<Expression> {
    fn walk(value: &mut Value, values: &BTreeMap<String, Value>) {
        match value {
            Value::Object(map) => {
                if map.get("op").and_then(|op| op.as_str()) == Some("random_effect") {
                    if let Some(id) = map.get("id").and_then(|id| id.as_str()) {
                        if let Some(replacement) = values.get(id) {
                            *value = replacement.clone();
                            return;
                        }
                    }
                }
                map.values_mut().for_each(|child| walk(child, values));
            }
            Value::Array(items) => items.iter_mut().for_each(|item| walk(item, values)),
            _ => {}
        }
    }
    let mut value =
        serde_json::to_value(expression).map_err(|e| MantraError::Serialization(e.to_string()))?;
    walk(&mut value, values);
    serde_json::from_value(value).map_err(|e| MantraError::Serialization(e.to_string()))
}

fn covariate(id: &str) -> Value {
    json!({"op": "covariate", "id": id})
}

/// The upstream child's random effects, in the flattened model's names.
fn upstream_effects(
    record: &CompositionRecord,
    upstream: &str,
    upstream_effect_ids: &[SemanticId],
) -> Vec<String> {
    let child = record
        .children
        .iter()
        .find(|c| c.namespace == upstream)
        .expect("upstream child");
    upstream_effect_ids
        .iter()
        .map(|id| child.ids[&id.0].clone())
        .collect()
}

/// The upstream child's own data, by its own names: every record but another child's observations
/// (the doses, and since issue #303 also the subjects' state starts, the anchors and series it may
/// read as clocks or covariates), and its own endpoints' observations.
fn upstream_population(
    events: &Value,
    upstream: &ModelPackage,
) -> Result<mantra_data::SegmentedPopulation> {
    let endpoints: Vec<String> = upstream
        .scientific_model
        .endpoints
        .iter()
        .map(|e| e.id.0.clone())
        .collect();
    let mut document = events.clone();
    let records: Vec<Value> = events["records"]
        .as_array()
        .into_iter()
        .flatten()
        .filter(|record| {
            let endpoint = record.get("endpoint").and_then(|e| e.as_str());
            match record["kind"].as_str() {
                Some(kind) if kind.contains("observation") => {
                    endpoint.is_some_and(|e| endpoints.iter().any(|own| own == e))
                }
                _ => true,
            }
        })
        .map(|record| {
            let mut record = record.clone();
            if endpoints.len() == 1 {
                if let Some(map) = record.as_object_mut() {
                    map.remove("endpoint");
                }
            }
            record
        })
        .collect();
    document["records"] = json!(records);
    renumber(&mut document);
    let bytes =
        serde_json::to_vec(&document).map_err(|e| MantraError::Serialization(e.to_string()))?;
    mantra_data::compile_event_document(&mantra_data::load_event_document(&bytes)?.document)
}

/// Per subject: the upstream fit's mode, and for `ippse` the lower factor of the inverse of the
/// conditional Hessian there.
struct UpstreamModes {
    eta: BTreeMap<String, Vec<f64>>,
    factor: BTreeMap<String, Vec<Vec<f64>>>,
}

#[allow(clippy::needless_range_loop)]
fn upstream_modes(
    fit: &FitResult,
    upstream: &ModelPackage,
    population: &mantra_data::SegmentedPopulation,
    with_factor: bool,
) -> Result<UpstreamModes> {
    let mut eta = BTreeMap::new();
    for subject in &fit.population_evaluation.subjects {
        eta.insert(subject.subject.0.clone(), subject.eta.clone());
    }
    let mut factor = BTreeMap::new();
    if with_factor {
        let mut package = upstream.clone();
        package.scientific_model = fit.model.clone();
        let plan = package.compile()?;
        let p = plan.fixed_parameter_ids.len() + plan.residual_parameter_ids().len();
        for subject in &population.subjects {
            let mode = eta.get(&subject.subject.0).ok_or_else(|| {
                error(format!(
                    "the upstream fit has no mode for subject {}",
                    subject.subject.0
                ))
            })?;
            let (_, _, hessian) = mantra_engine::conditional_nll_joint_gradient_hessian(
                &plan,
                subject,
                mode,
                Default::default(),
            )?;
            let q = mode.len();
            let block: Vec<Vec<f64>> = (0..q)
                .map(|i| (0..q).map(|j| hessian[p + i][p + j]).collect())
                .collect();
            // The conditional covariance of the effects at the mode, H^-1, by its factor.
            let lower = mantra_model::cholesky(&block)?;
            let mut inverse = vec![vec![0.0; q]; q];
            for column in 0..q {
                let mut basis = vec![0.0; q];
                basis[column] = 1.0;
                let x = mantra_engine::solve_cholesky(&lower, &basis)?;
                for (row, value) in x.into_iter().enumerate() {
                    inverse[row][column] = value;
                }
            }
            for i in 0..q {
                for j in 0..i {
                    let mean = 0.5 * (inverse[i][j] + inverse[j][i]);
                    inverse[i][j] = mean;
                    inverse[j][i] = mean;
                }
            }
            factor.insert(subject.subject.0.clone(), mantra_model::cholesky(&inverse)?);
        }
    }
    Ok(UpstreamModes { eta, factor })
}

/// Builds the stage `request` asks for.
#[allow(clippy::needless_range_loop)]
pub fn build_stage(
    request: &CompositionStageRequest,
    composition: &ModelComposition,
    packages: &BTreeMap<String, ModelPackage>,
    events: &Value,
    upstream_fit: Option<&FitResult>,
) -> Result<CompositionStage> {
    if request.schema_version != COMPOSITION_STAGE_SCHEMA {
        return Err(error(format!(
            "unsupported composition-stage schema {}; expected {COMPOSITION_STAGE_SCHEMA}",
            request.schema_version
        )));
    }
    let mode = request.mode;
    let input_events = events.clone();
    let mut events = events.clone();
    if mode == SequentialMode::Simultaneous {
        let flattened = flatten(composition, packages)?;
        let endpoints: Vec<String> = flattened
            .package
            .scientific_model
            .endpoints
            .iter()
            .map(|e| e.id.0.clone())
            .collect();
        rebind(&mut events, &endpoints)?;
        return Ok(CompositionStage {
            package: flattened.package,
            held: None,
            events,
            record: StageRecord {
                schema_version: COMPOSITION_STAGE_SCHEMA.into(),
                mode,
                upstream: None,
                objective: "LaplaceContinuous of the flattened composition on every endpoint"
                    .into(),
                held: Vec::new(),
                excluded_observations: 0,
                doses_removed: 0,
                observations_removed: 0,
                covariates_added: Vec::new(),
                replay_points: None,
                upstream_fit: None,
            },
        });
    }
    let upstream = request
        .upstream
        .clone()
        .ok_or_else(|| error(format!("a {} stage names its upstream child", mode.label())))?;
    let fit = upstream_fit.ok_or_else(|| {
        error(format!(
            "a {} stage needs the upstream child's fit",
            mode.label()
        ))
    })?;
    if !packages.contains_key(&upstream) {
        return Err(error(format!(
            "the upstream child {upstream} is not a child of the composition"
        )));
    }
    if composition
        .links
        .iter()
        .any(|link| link.to.child == upstream)
    {
        return Err(MantraError::Unsupported(format!(
            "child {upstream} reads a signal another child computes (feedback): its own fit is not \
             the model the composition describes, so a sequential stage on it is refused (issue #34)"
        )));
    }
    // The upstream child at its fit.
    let mut fitted = packages.clone();
    let mut upstream_package = packages[&upstream].clone();
    upstream_package.scientific_model = fit.model.clone();
    fitted.insert(upstream.clone(), upstream_package.clone());
    let upstream_fit_record = json!({
        "objective": fit.objective, "converged": fit.converged,
        "fitted_model_hash": upstream_package.semantic_hash()?,
    });
    let reason = format!(
        "composition stage {}: the {upstream} data are the upstream fit's",
        mode.label()
    );

    if mode == SequentialMode::Replay {
        return replay_stage(
            request,
            composition,
            &fitted,
            &upstream,
            &upstream_package,
            fit,
            events,
            upstream_fit_record,
        );
    }

    let composition = repin(composition, &fitted)?;
    let flattened = flatten(&composition, &fitted)?;
    let mut package = flattened.package;
    let record = flattened.record;
    let endpoints: Vec<String> = package
        .scientific_model
        .endpoints
        .iter()
        .map(|e| e.id.0.clone())
        .collect();
    rebind(&mut events, &endpoints)?;
    let upstream_endpoints: BTreeSet<String> = endpoints
        .iter()
        .filter(|e| e.starts_with(&format!("{upstream}.")))
        .cloned()
        .collect();
    let child_record = record
        .children
        .iter()
        .find(|c| c.namespace == upstream)
        .expect("upstream");
    let upstream_parameters: Vec<String> = upstream_package
        .scientific_model
        .parameters
        .iter()
        .map(|p| child_record.ids[&p.id.0].clone())
        .collect();
    let upstream_effect_ids = upstream_package.scientific_model.random_effects[0]
        .effects
        .clone();
    let effects = upstream_effects(&record, &upstream, &upstream_effect_ids);
    let mut held_targets: Vec<HeldTarget> = upstream_parameters
        .iter()
        .map(|id| HeldTarget::Parameter {
            id: SemanticId(id.clone()),
        })
        .collect();
    let mut held_labels: Vec<String> = upstream_parameters.clone();
    let mut excluded = 0;
    let mut covariates_added = Vec::new();
    match mode {
        SequentialMode::PppAndD | SequentialMode::Ppp => {
            held_targets.push(HeldTarget::RandomEffectGroup {
                block: package.scientific_model.random_effects[0].id.clone(),
                effects: effects.iter().map(|e| SemanticId(e.clone())).collect(),
            });
            held_labels.push(format!("Omega group {}", effects.join(", ")));
            if mode == SequentialMode::Ppp {
                excluded = exclude(&mut events, &upstream_endpoints, &reason);
            }
        }
        SequentialMode::Ipp | SequentialMode::Ippse => {
            let population = upstream_population(&input_events, &packages[&upstream])?;
            let modes = upstream_modes(
                fit,
                &packages[&upstream],
                &population,
                mode == SequentialMode::Ippse,
            )?;
            let q = effects.len();
            // Each upstream effect becomes its mode, a covariate, plus for `ippse` L z.
            let mut replacement = BTreeMap::new();
            let mut z_effects = Vec::new();
            for (k, effect) in effects.iter().enumerate() {
                let mode_id = format!("ipp.{effect}");
                covariates_added.push(mode_id.clone());
                let mut value = covariate(&mode_id);
                if mode == SequentialMode::Ippse {
                    let mut terms = vec![value];
                    for j in 0..=k {
                        let factor_id = format!("ippse.{effect}.L{j}");
                        covariates_added.push(factor_id.clone());
                        terms.push(json!({"op": "multiply", "args": [
                            covariate(&factor_id),
                            {"op": "random_effect", "id": format!("ippse.Z{j}")}]}));
                    }
                    value = json!({"op": "add", "args": terms});
                }
                replacement.insert(effect.clone(), value);
            }
            if mode == SequentialMode::Ippse {
                z_effects = (0..q).map(|j| format!("ippse.Z{j}")).collect();
            }
            let model = &mut package.scientific_model;
            for parameter in &mut model.individual_parameters {
                parameter.expression = replace_random_effects(&parameter.expression, &replacement)?;
            }
            if let StructuralComponent::GenericOde { derivatives, .. } = &mut model.components[0] {
                for derivative in derivatives.iter_mut() {
                    *derivative = replace_random_effects(derivative, &replacement)?;
                }
            }
            if let Some(interface) = &mut model.interface {
                for output in &mut interface.outputs {
                    output.expression = replace_random_effects(&output.expression, &replacement)?;
                }
            }
            // The upstream effects leave Omega; `ippse`'s z join it as their own group.
            let block = &mut model.random_effects[0];
            let keep: Vec<usize> = (0..block.effects.len())
                .filter(|&i| !effects.contains(&block.effects[i].0))
                .collect();
            let n = keep.len() + z_effects.len();
            let mut covariance = vec![vec![0.0; n]; n];
            for (a, &i) in keep.iter().enumerate() {
                for (b, &j) in keep.iter().enumerate() {
                    covariance[a][b] = block.covariance[i][j];
                }
            }
            for k in 0..z_effects.len() {
                covariance[keep.len() + k][keep.len() + k] = 1.0;
            }
            let mut groups: Vec<Vec<SemanticId>> = match &block.structure {
                Some(CovarianceStructure::BlockDiagonal { blocks }) => blocks
                    .iter()
                    .map(|g| {
                        g.iter()
                            .filter(|e| !effects.contains(&e.0))
                            .cloned()
                            .collect::<Vec<_>>()
                    })
                    .filter(|g| !g.is_empty())
                    .collect(),
                None => vec![keep.iter().map(|&i| block.effects[i].clone()).collect()],
            };
            block.effects = keep
                .iter()
                .map(|&i| block.effects[i].clone())
                .chain(z_effects.iter().map(|z| SemanticId(z.clone())))
                .collect();
            block.covariance = covariance;
            block.covariance_cholesky = None;
            if !z_effects.is_empty() {
                groups.push(z_effects.iter().map(|z| SemanticId(z.clone())).collect());
                held_targets.push(HeldTarget::RandomEffectGroup {
                    block: block.id.clone(),
                    effects: z_effects.iter().map(|z| SemanticId(z.clone())).collect(),
                });
                held_labels.push(format!(
                    "Omega group {} at the identity",
                    z_effects.join(", ")
                ));
            }
            block.structure =
                (groups.len() > 1).then_some(CovarianceStructure::BlockDiagonal { blocks: groups });
            if block.effects.is_empty() {
                return Err(error(
                    "an ipp stage leaves no random effect estimated: the downstream children \
                     declare none"
                        .into(),
                ));
            }
            excluded = exclude(&mut events, &upstream_endpoints, &reason);
            // The modes (and factors) as subject covariates.
            let declarations = events
                .as_object_mut()
                .expect("an event document")
                .entry("covariates")
                .or_insert(json!([]));
            for id in &covariates_added {
                declarations.as_array_mut().unwrap().push(json!({
                    "id": id, "value": {"type": "numeric", "unit": "1"},
                    "missingness": {"policy": "forbidden"}}));
            }
            let mut records = Vec::new();
            for subject in subject_order(&events) {
                let eta = modes.eta.get(&subject).ok_or_else(|| {
                    error(format!(
                        "the upstream fit has no mode for subject {subject}"
                    ))
                })?;
                for (k, effect) in effects.iter().enumerate() {
                    records.push(json!({"subject": subject, "time": 0.0, "order": null,
                        "kind": "covariate_value", "covariate": format!("ipp.{effect}"), "value": eta[k]}));
                    if mode == SequentialMode::Ippse {
                        let lower = &modes.factor[&subject];
                        for j in 0..=k {
                            records.push(json!({"subject": subject, "time": 0.0, "order": null,
                                "kind": "covariate_value", "covariate": format!("ippse.{effect}.L{j}"),
                                "value": lower[k][j]}));
                        }
                    }
                }
            }
            events["records"].as_array_mut().unwrap().extend(records);
            renumber(&mut events);
        }
        SequentialMode::Simultaneous | SequentialMode::Replay => unreachable!(),
    }
    let objective = match mode {
        SequentialMode::PppAndD => format!(
            "LaplaceContinuous of the flattened composition on every endpoint, {upstream}'s population parameters held at its fit"
        ),
        SequentialMode::Ppp => format!(
            "LaplaceContinuous of the flattened composition on the downstream endpoints, {upstream}'s population parameters held at its fit and its random effects integrated over their held prior"
        ),
        SequentialMode::Ipp => format!(
            "LaplaceContinuous of the flattened composition on the downstream endpoints, conditional on {upstream}'s individual parameters at its fit's modes"
        ),
        SequentialMode::Ippse => format!(
            "LaplaceContinuous of the flattened composition on the downstream endpoints, {upstream}'s random effects Gaussian about its fit's modes with the conditional covariance there (in the effects' chart)"
        ),
        _ => unreachable!(),
    };
    Ok(CompositionStage {
        package,
        held: Some(HeldParameterRequest::new(held_targets)),
        events,
        record: StageRecord {
            schema_version: COMPOSITION_STAGE_SCHEMA.into(),
            mode,
            upstream: Some(upstream),
            objective,
            held: held_labels,
            excluded_observations: excluded,
            doses_removed: 0,
            observations_removed: 0,
            covariates_added,
            replay_points: None,
            upstream_fit: Some(upstream_fit_record),
        },
    })
}

#[allow(clippy::too_many_arguments)]
fn replay_stage(
    request: &CompositionStageRequest,
    composition: &ModelComposition,
    fitted: &BTreeMap<String, ModelPackage>,
    upstream: &str,
    upstream_package: &ModelPackage,
    fit: &FitResult,
    mut events: Value,
    upstream_fit_record: Value,
) -> Result<CompositionStage> {
    if let Some(node) = composition.processing.first() {
        return Err(MantraError::Unsupported(format!(
            "a replay stage replaces the upstream child by a stored trajectory of its output, so \
             processing node {} has no upstream solve to reduce; use a mode that keeps the \
             upstream child (simultaneous, ppp_and_d, ppp, ipp or ippse) (issues #34 and #317)",
            node.id().0
        )));
    }
    let downstream: Vec<&String> = fitted.keys().filter(|ns| *ns != upstream).collect();
    let [target] = downstream.as_slice() else {
        return Err(MantraError::Unsupported(
            "a replay stage replays into one downstream child (issue #34)".into(),
        ));
    };
    let links: Vec<_> = composition
        .links
        .iter()
        .filter(|l| l.from.child == upstream && l.to.child == **target)
        .collect();
    if links.is_empty() || links.len() != composition.links.len() {
        return Err(MantraError::Unsupported(
            "a replay stage needs every link to run from the upstream child to the downstream one"
                .into(),
        ));
    }
    let every = request.replay_every.unwrap_or(0.25);
    if !(every.is_finite() && every > 0.0) {
        return Err(error(format!("replay_every must be positive, not {every}")));
    }
    let mut package = fitted[*target].clone();
    let interface = package
        .scientific_model
        .interface
        .clone()
        .unwrap_or_default();
    // The upstream outputs the links read, evaluated at the upstream fit's modes on a grid.
    let lowered = lower_package(upstream_package)?.package;
    let mut covariates_added = Vec::new();
    let mut series_records = Vec::new();
    let subjects = subject_order(&events);
    let horizon = events["records"]
        .as_array()
        .into_iter()
        .flatten()
        .filter_map(|r| r["time"].as_f64())
        .fold(0.0_f64, f64::max);
    let mut points = 0;
    // The document as the data gave it, before this stage declares its replayed series: each
    // probe reads its timeline, declarations and records (issue #303).
    let original = events.clone();
    let modes: BTreeMap<String, Vec<f64>> = fit
        .population_evaluation
        .subjects
        .iter()
        .map(|s| (s.subject.0.clone(), s.eta.clone()))
        .collect();
    for link in &links {
        let input = interface
            .inputs
            .iter()
            .find(|p| p.id == link.to.port)
            .ok_or_else(|| {
                error(format!(
                    "child {target} declares no input {}",
                    link.to.port.0
                ))
            })?;
        let scale = link.scale.as_ref().map_or(1.0, |s| s.value);
        // A plan of the upstream child observing the linked output.
        let mut probe = lowered.clone();
        let template: Endpoint = probe.scientific_model.endpoints[0].clone();
        probe.scientific_model.endpoints = vec![Endpoint {
            id: SemanticId("REPLAY".into()),
            prediction: PredictionSource::Output {
                id: link.from.port.clone(),
            },
            unit: None,
            ..template
        }];
        let plan = probe.compile()?;
        let id = input.covariate.0.clone();
        covariates_added.push(id.clone());
        for subject in &subjects {
            let eta = modes.get(subject).ok_or_else(|| {
                error(format!(
                    "the upstream fit has no mode for subject {subject}"
                ))
            })?;
            // From the subject's state start (issue #303: zero unless the document declares one).
            let start = original["records"]
                .as_array()
                .into_iter()
                .flatten()
                .find(|r| r["subject"] == json!(subject) && r["kind"] == json!("state_start"))
                .and_then(|r| r["time"].as_f64())
                .unwrap_or(0.0);
            let mut grid: Vec<f64> = (0..)
                .map(|k| start + k as f64 * every)
                .take_while(|t| *t <= horizon + 1e-12)
                .collect();
            for record in events["records"].as_array().into_iter().flatten() {
                if record["subject"] == json!(subject) && record["kind"] == json!("observation") {
                    grid.push(record["time"].as_f64().unwrap_or(0.0));
                }
            }
            grid.sort_by(|a, b| a.partial_cmp(b).unwrap());
            grid.dedup();
            let doses: Vec<Value> = events["records"]
                .as_array()
                .into_iter()
                .flatten()
                .filter(|r| r["subject"] == json!(subject) && r["kind"] == json!("dose"))
                .cloned()
                .collect();
            // At a dose time the series takes the value just before the dose: the probe is
            // ordered before it. An output that jumps at a dose (an intravenous bolus) is then
            // carried across the jump by the linear interpolation over one grid interval, which
            // the record's objective names as a replayed path.
            // Every other record of the subject the upstream child may read (its state start, the
            // anchors, series and covariates; issue #303) comes first, in its own order, then
            // the probe, then a dose at the same time.
            let mut probe_records: Vec<Value> = original["records"]
                .as_array()
                .into_iter()
                .flatten()
                .filter(|r| {
                    r["subject"] == json!(subject)
                        && r["kind"] != json!("dose")
                        && !r["kind"].as_str().unwrap_or("").contains("observation")
                })
                .cloned()
                .collect();
            let others = probe_records.len();
            for (k, record) in probe_records.iter_mut().enumerate() {
                record["order"] = json!(k as i64 - others as i64);
            }
            for dose in &doses {
                let mut dose = dose.clone();
                dose["order"] = json!(1);
                probe_records.push(dose);
            }
            for t in &grid {
                probe_records.push(json!({"subject": subject, "time": t, "order": 0,
                    "kind": "observation", "value": 1.0}));
            }
            let mut document = original.clone();
            document["records"] = json!(probe_records);
            renumber(&mut document);
            let bytes = serde_json::to_vec(&document)
                .map_err(|e| MantraError::Serialization(e.to_string()))?;
            let population = mantra_data::compile_event_document(
                &mantra_data::load_event_document(&bytes)?.document,
            )?;
            let predictions = mantra_engine::simulate_subject_predictions(
                &plan,
                &population.subjects[0],
                eta,
                Default::default(),
            )?;
            for prediction in predictions {
                series_records.push(json!({"subject": subject, "time": prediction.time,
                    "order": null, "kind": "series_event", "series": id,
                    "value": scale * prediction.prediction}));
                points += 1;
            }
        }
        // The input covariate reads the replayed series, linearly interpolated.
        let declarations = &mut package.scientific_model.covariates;
        declarations.retain(|d| d.id != input.covariate);
        declarations.push(CovariateDeclaration {
            id: input.covariate.clone(),
            imputation: SeriesImputation::Smooth {
                curve: SmoothCurve::Linear,
            },
        });
        let series = events
            .as_object_mut()
            .expect("an event document")
            .entry("series")
            .or_insert(json!([]));
        series.as_array_mut().unwrap().push(json!({"id": id,
            "value": {"type": "numeric", "unit": input.unit.symbol},
            "missingness": {"policy": "forbidden"}}));
    }
    // The downstream child's own observations; the upstream's are not its data, and it is not
    // dosed.
    let target_endpoints: BTreeSet<String> = package
        .scientific_model
        .endpoints
        .iter()
        .map(|e| e.id.0.clone())
        .collect();
    let mut doses_removed = 0;
    let mut removed = 0;
    let mut kept = Vec::new();
    for record in events["records"].as_array().cloned().unwrap_or_default() {
        if record["kind"] == json!("dose") {
            doses_removed += 1;
            continue;
        }
        let endpoint = record
            .get("endpoint")
            .and_then(|e| e.as_str())
            .map(String::from);
        let mut record = record;
        if record["kind"] == json!("observation") {
            match endpoint {
                Some(e) if target_endpoints.contains(&e) => {
                    if target_endpoints.len() == 1 {
                        record.as_object_mut().unwrap().remove("endpoint");
                    }
                }
                _ => {
                    removed += 1;
                    continue;
                }
            }
        }
        kept.push(record);
    }
    kept.extend(series_records);
    // A series value and an observation at one time: the series value first, so the observation
    // reads it (an explicit order, as simultaneous records require).
    let mut by_time: BTreeMap<(String, u64), Vec<usize>> = BTreeMap::new();
    for (i, record) in kept.iter().enumerate() {
        let key = (
            record["subject"].as_str().unwrap_or("").to_string(),
            record["time"].as_f64().unwrap_or(0.0).to_bits(),
        );
        by_time.entry(key).or_default().push(i);
    }
    for indices in by_time.values().filter(|v| v.len() > 1) {
        let (series, others): (Vec<usize>, Vec<usize>) = indices
            .iter()
            .partition(|&&i| kept[i]["kind"] == json!("series_event"));
        for (order, i) in series.into_iter().chain(others).enumerate() {
            kept[i]["order"] = json!(order);
        }
    }
    events["records"] = json!(kept);
    renumber(&mut events);
    Ok(CompositionStage {
        package,
        held: None,
        events,
        record: StageRecord {
            schema_version: COMPOSITION_STAGE_SCHEMA.into(),
            mode: SequentialMode::Replay,
            upstream: Some(upstream.to_string()),
            objective: format!(
                "LaplaceContinuous of child {target} alone on its own endpoints, conditional on {upstream}'s output at its fit's modes replayed as a linearly interpolated series (zero derivative with respect to the fit); not comparable in value with a stage that includes {upstream}"
            ),
            held: Vec::new(),
            excluded_observations: 0,
            doses_removed,
            observations_removed: removed,
            covariates_added,
            replay_points: Some(points),
            upstream_fit: Some(upstream_fit_record),
        },
    })
}
