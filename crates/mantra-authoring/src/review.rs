//! An intent review of a model (issues #336, #407): the choices an author made, gathered so that
//! what the model means can be read against what was meant before anything is fit.
//!
//! A package that passes its schema and compiles is a model, not necessarily the intended one: a
//! standard deviation typed where a variance is stored, an effect that enters additively, a
//! residual scale read as its square, a covariate nothing binds. The review states each such
//! choice in the terms the compiler reads it: every variance labelled a variance with its
//! standard deviation beside it, how each random effect enters (recognized by structure, never by
//! a name), each endpoint's law with every parameter's meaning taken from the family or kind that
//! owns it, the structural equations and outputs, each route and where its dose quantities come
//! from, who reads every declaration, and every covariate the model reads with whether anything
//! has shown it is bound.
//!
//! Version 2 (issue #407) adds a coverage ledger: every declared field is `interpreted` by a
//! section, `generic` (shown as declared) or `unavailable`, so nothing the review did not restate
//! hides behind a section's name. It is an audit aid. It verifies nothing about the science and
//! says so in its own report.

use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::collections::{BTreeMap, BTreeSet};

use mantra_model::chart_coordinate::ChartCoordinate;
use mantra_model::{ModelPackage, SemanticId};

use crate::expression_text::{parse, print_value, Declarations};
use crate::macros::Mapping;
use crate::model_map::{self, NodeRole, Profile, RelationKind};
use crate::rename::{id_positions, IdClass};
use crate::render::compilation;
use crate::status::{package_status, DraftStatus};

pub mod law;
pub mod ledger;
pub mod references;
pub mod v1alpha1;

use law::{EndpointLaw, Values};
use ledger::{Claims, Coverage, FieldState};
use references::{Readers, ReferenceIndex};

pub const MODEL_REVIEW_SCHEMA: &str = "mantra.model-review/v1alpha2";

/// What the review is, in its own report.
pub const REVIEW_NOTICE: &str =
    "An audit aid: it restates the model's declarations in the terms the compiler reads them. \
     It does not verify that the model is the intended one, that its data are bound as \
     intended, or any scientific claim. Stored values are starting values, not estimates.";

/// How many readers a text line lists before it abridges.
const READERS_SHOWN: usize = 6;
/// How many generic fields of one section the text lists before it abridges.
const GENERIC_SHOWN: usize = 12;

/// A section the compiled plan supplies, or why it is absent.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(tag = "state", rename_all = "snake_case", deny_unknown_fields)]
pub enum FromPlan<T> {
    Available {
        value: T,
    },
    /// The model does not compile, so the plan-derived section cannot be read.
    Unavailable {
        reason: String,
    },
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ParameterReview {
    pub id: String,
    pub value: f64,
    pub unit: String,
    pub domain: Value,
    /// The scale a fit steps it on, read from its domain (`log scale`), and its start there;
    /// absent for a parameter a relation determines, and in reviews written before issue #507.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub estimated_on: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub start_on_that_scale: Option<f64>,
    /// The parameter relation that determines it, so that no fit estimates it.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub determined_by: Option<String>,
    pub role: String,
    /// Every declaration that reads it, directly or through individual parameters, outputs and
    /// networks.
    pub readers: Readers,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct IndividualReview {
    pub id: String,
    pub unit: String,
    /// The expression as text.
    pub expression: String,
    pub parameters: Vec<String>,
    pub random_effects: Vec<String>,
    pub covariates: Vec<String>,
    /// How the random effect enters, where the expression is exactly one of the named forms
    /// over one parameter and at most one effect (`none`, `exponential`, `additive`,
    /// `proportional`); `other` for every other expression. Read from the expression's
    /// structure, never from an id.
    pub mapping: String,
    pub readers: Readers,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct EffectReview {
    pub id: String,
    /// The variance: the number the package stores, or the product of its declared factor.
    pub variance: Option<f64>,
    /// Its square root, for reading against an intended standard deviation.
    pub sd: Option<f64>,
    pub readers: Readers,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct CorrelationReview {
    pub row: String,
    pub column: String,
    pub covariance: f64,
    pub correlation: f64,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct BlockReview {
    pub id: String,
    /// `subject` unless the block declares another level.
    pub level: Value,
    /// `covariance` or `covariance_cholesky`: which the package declares the block by. A
    /// factor-declared block's variances are its factor's product.
    pub declared_by: String,
    pub effects: Vec<EffectReview>,
    /// Every nonzero off-diagonal cell, once.
    pub correlations: Vec<CorrelationReview>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub structure: Option<Value>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct SlotReview {
    /// The path of the slot within the component.
    pub slot: String,
    pub individual: String,
    /// The individual parameter's expression, where it is declared.
    pub expression: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct RouteReview {
    pub route: String,
    /// Where a dose of this route lands.
    pub lands_in: Vec<String>,
    /// What the compiled route table says of it (the dose shapes it accepts).
    pub details: Vec<String>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct DoseQuantityReview {
    pub quantity: String,
    /// `model_supplied`, `dose_record`, `depot_release` or `lag_spread`.
    pub source: String,
    pub equation: Option<String>,
    pub routes: Vec<String>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct RoutesReview {
    pub routes: Vec<RouteReview>,
    pub dose_quantities: Vec<DoseQuantityReview>,
}

/// One equation: `d(A)/dt = ...`, `A(start) = ...`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct EquationReview {
    pub left: String,
    pub right: String,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ComponentReview {
    pub id: String,
    pub kind: String,
    /// A `generic_ode`'s states, in order.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub states: Vec<String>,
    /// Each state's derivative.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub derivatives: Vec<EquationReview>,
    /// Each declared initial state (an undeclared state starts at zero).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub initial_state: Vec<EquationReview>,
    /// Each algebraic variable's constraint, `0 = g` (issue #22).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub constraints: Vec<EquationReview>,
    /// Every slot that names an individual parameter.
    pub slots: Vec<SlotReview>,
    /// The words the component sets (`administration`, a dosing `mode`).
    pub settings: BTreeMap<String, String>,
    pub routes: FromPlan<RoutesReview>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct InputPortReview {
    pub id: String,
    pub covariate: String,
    pub unit: String,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct OutputPortReview {
    pub id: String,
    pub expression: String,
    pub unit: Option<String>,
    /// The endpoints (and anything else) that read it.
    pub readers: Readers,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct InterfaceReview {
    pub inputs: Vec<InputPortReview>,
    pub outputs: Vec<OutputPortReview>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct EndpointReview {
    pub id: String,
    pub component: String,
    /// What the endpoint observes, in the form `add-endpoint --prediction` takes.
    pub prediction: String,
    /// An observed output port's definition, `CP = A / V [mg/L]`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub prediction_definition: Option<String>,
    pub unit: Option<String>,
    /// The likelihood's kind.
    pub likelihood: String,
    pub law: EndpointLaw,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ChainReview {
    pub id: String,
    /// The endpoints that are members of it.
    pub members: Vec<String>,
    pub law: EndpointLaw,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct NetworkReview {
    pub id: String,
    /// Each input, `WT [kg] as (x - 70) / 15`.
    pub inputs: Vec<String>,
    /// Each layer, `4 x tanh + bias`.
    pub layers: Vec<String>,
    /// Each output, `EFFECT [1] = 0 + 1 * positive(h)`.
    pub outputs: Vec<String>,
    /// The parameters in its weight and bias slots.
    pub weight_parameters: Vec<String>,
    pub initialization: Option<String>,
    /// The expressions that call it.
    pub readers: Readers,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct FremCovariateReview {
    pub covariate: String,
    /// The fixed transform and its reference (`log, reference 70`).
    pub transform: String,
    pub unit: String,
    /// The effect that is its Gaussian coordinate in the subject block.
    pub effect: String,
    /// The parameter that is its mean, with its stored value.
    pub mean: String,
    pub mean_value: Option<f64>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct FremReview {
    /// What the section makes of the objective.
    pub role: String,
    pub covariates: Vec<FremCovariateReview>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct MixtureReview {
    pub id: String,
    pub classes: Vec<String>,
    /// The class weights as declared.
    pub weights: Value,
    /// The individual parameters whose expression selects by class.
    pub class_dependent: Vec<String>,
}

/// Whether anything has shown a covariate to be bound.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(tag = "state", rename_all = "snake_case", deny_unknown_fields)]
pub enum Binding {
    /// No events were given: the model reads the covariate, and nothing here says what
    /// supplies it. Never assumed bound, never carried forward.
    RequiresBinding,
    /// The events given declare it.
    Declared { detail: String },
    /// The events given do not supply it as the model reads it.
    Refused { reason: String },
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct CovariateReview {
    pub id: String,
    /// Every declaration that reads it (an equation, a likelihood, a chain, FREM, a port).
    pub readers: Readers,
    /// Its declared imputation between measurements, where the model declares one.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub imputation: Option<String>,
    pub binding: Binding,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ModelReview {
    pub schema_version: String,
    pub notice: String,
    pub scientific_model: String,
    pub semantic_hash: Option<String>,
    pub status: DraftStatus,
    pub parameters: Vec<ParameterReview>,
    pub individual_parameters: Vec<IndividualReview>,
    pub random_effects: Vec<BlockReview>,
    pub components: Vec<ComponentReview>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub interface: Option<InterfaceReview>,
    pub endpoints: Vec<EndpointReview>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub hidden_chains: Vec<ChainReview>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub networks: Vec<NetworkReview>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub frem: Option<FremReview>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub population_mixture: Option<MixtureReview>,
    /// Each declared parameter relation, as `show` prints it.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub parameter_relations: Vec<String>,
    pub covariates: Vec<CovariateReview>,
    /// Every declared field, and how this review accounts for it.
    pub coverage: Coverage,
    pub compilation_notices: Vec<String>,
    /// What a front end adds from outside the package: the events it was given, the unit
    /// boundary, a representative evaluation.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub data: Option<Value>,
}

fn strings(value: &Value) -> Vec<String> {
    value
        .as_array()
        .into_iter()
        .flatten()
        .filter_map(|v| v.as_str().map(String::from))
        .collect()
}

/// The ids of each class an expression (or any value) reads.
fn reads(value: &Value) -> BTreeMap<&'static str, BTreeSet<String>> {
    let wrapped = serde_json::json!({ "scientific_model": { "individual_parameters": [
        { "expression": value }
    ]}});
    let mut out: BTreeMap<&'static str, BTreeSet<String>> = BTreeMap::new();
    for position in id_positions(&wrapped) {
        let class = match position.class {
            IdClass::Parameter => "parameter",
            IdClass::RandomEffect => "random_effect",
            IdClass::Covariate => "covariate",
            IdClass::Individual => "individual",
            _ => continue,
        };
        out.entry(class).or_default().insert(position.id);
    }
    out
}

fn of(reads: &BTreeMap<&'static str, BTreeSet<String>>, class: &str) -> Vec<String> {
    reads
        .get(class)
        .map(|s| s.iter().cloned().collect())
        .unwrap_or_default()
}

/// The named form an individual parameter's expression is exactly, or `other`.
fn mapping_of(expression: &Value, parameters: &[String], effects: &[String]) -> String {
    let ([parameter], effect) = (parameters, effects) else {
        return "other".into();
    };
    if effect.len() > 1 {
        return "other".into();
    }
    let mut declarations = Declarations::default();
    declarations.parameters.insert(parameter.clone());
    declarations.random_effects.extend(effect.iter().cloned());
    let candidates: &[Mapping] = match effect.first() {
        None => &[Mapping::None],
        Some(_) => &[
            Mapping::Exponential,
            Mapping::Additive,
            Mapping::Proportional,
        ],
    };
    for mapping in candidates {
        let text = mapping.text(parameter, effect.first().map(String::as_str));
        let parsed = parse(&text, &declarations)
            .ok()
            .and_then(|e| serde_json::to_value(e).ok());
        if parsed.as_ref() == Some(expression) {
            return serde_json::to_value(mapping)
                .ok()
                .and_then(|v| v.as_str().map(String::from))
                .unwrap_or_else(|| "other".into());
        }
    }
    "other".into()
}

fn routes_of(package: &ModelPackage) -> FromPlan<RoutesReview> {
    let map = match model_map::project_with(package, Profile::Structural) {
        Ok(map) => map,
        Err(e) => {
            return FromPlan::Unavailable {
                reason: e.to_string(),
            }
        }
    };
    let label = |id: &str| -> String {
        map.nodes
            .iter()
            .find(|n| n.id == id)
            .map(|n| n.label.clone())
            .unwrap_or_else(|| id.to_string())
    };
    let routes = map
        .nodes
        .iter()
        .filter(|n| n.role == NodeRole::Input)
        .map(|n| RouteReview {
            route: n.label.clone(),
            lands_in: map
                .relations
                .iter()
                .filter(|r| r.kind == RelationKind::Input && r.source == n.id)
                .map(|r| label(&r.target))
                .collect(),
            details: n.details.clone(),
        })
        .collect();
    let dose_quantities = map
        .nodes
        .iter()
        .filter(|n| n.role == NodeRole::DoseModifier)
        .map(|n| DoseQuantityReview {
            quantity: n.label.clone(),
            source: n.provenance.clone().unwrap_or_default(),
            equation: n.equation.clone(),
            routes: map
                .relations
                .iter()
                .filter(|r| r.kind == RelationKind::Modify && r.source == n.id)
                .map(|r| label(&r.target))
                .collect(),
        })
        .collect();
    FromPlan::Available {
        value: RoutesReview {
            routes,
            dose_quantities,
        },
    }
}

/// Claim each of `keys` the object at `pointer` holds.
fn claim_keys(claims: &mut Claims, object: &Value, pointer: &str, keys: &[&str], by: &str) {
    for key in keys {
        if object.get(*key).is_some() {
            claims.claim(format!("{pointer}/{key}"), by);
        }
    }
}

/// Whether the field at `pointer` (within the model) sits inside an expression.
fn inside_expression(model: &Value, pointer: &str) -> bool {
    let mut at = 0;
    while let Some(next) = pointer[at + 1..].find('/') {
        at += next + 1;
        if model
            .pointer(&pointer[..at])
            .is_some_and(references::is_expression)
        {
            return true;
        }
    }
    false
}

/// Whether an expression selects by a class of `mixture`.
fn selects_by(value: &Value, mixture: &str) -> bool {
    match value {
        Value::Object(map) => {
            (map.get("op").and_then(Value::as_str) == Some("mixture_select")
                && map.get("mixture").and_then(Value::as_str) == Some(mixture))
                || map.values().any(|v| selects_by(v, mixture))
        }
        Value::Array(items) => items.iter().any(|v| selects_by(v, mixture)),
        _ => false,
    }
}

fn number_text(value: &Value) -> String {
    match value {
        Value::Null => "-".into(),
        Value::String(s) => s.clone(),
        // A number as Rust writes it (`70`, not the JSON `70.0`), as every other value here.
        Value::Number(n) => match (n.as_i64(), n.as_f64()) {
            (Some(i), _) => i.to_string(),
            (None, Some(f)) => f.to_string(),
            (None, None) => n.to_string(),
        },
        other => other.to_string(),
    }
}

/// The review of a loaded package. `data` is left empty: a front end that is given events
/// fills the covariates' bindings and the data section.
pub fn review(package: &ModelPackage) -> ModelReview {
    project(package).0
}

/// The review and the claims its sections made, which the coverage ledger read.
pub(crate) fn project(package: &ModelPackage) -> (ModelReview, Claims) {
    let compiled = compilation(package);
    let document = serde_json::to_value(package).expect("a package serializes");
    let model = &document["scientific_model"];
    let declarations = Declarations::of_value(model);
    let index = ReferenceIndex::new(&document);
    let mut claims = Claims::default();
    let list = |key: &str| -> Vec<Value> { model[key].as_array().cloned().unwrap_or_default() };
    let unit = |v: &Value| v["unit"]["symbol"].as_str().map(String::from);
    let values: Values = list("parameters")
        .iter()
        .filter_map(|p| {
            Some((
                p["id"].as_str()?.to_string(),
                (p["value"].as_f64()?, unit(p).unwrap_or_default()),
            ))
        })
        .collect();
    claims.claim("/id", "model");

    let parameters: Vec<ParameterReview> = list("parameters")
        .iter()
        .enumerate()
        .map(|(i, p)| {
            claim_keys(
                &mut claims,
                p,
                &format!("/parameters/{i}"),
                &["id", "value", "unit", "domain", "role"],
                "parameters",
            );
            let id = p["id"].as_str().unwrap_or_default().to_string();
            let value = p["value"].as_f64().unwrap_or(f64::NAN);
            let determined_by = package
                .scientific_model
                .parameter_relations
                .iter()
                .find(|relation| relation.dependent.iter().any(|dependent| dependent.0 == id))
                .map(|relation| relation.id.0.clone());
            let coordinate = serde_json::from_value(p["domain"].clone())
                .ok()
                .filter(|_| determined_by.is_none())
                .map(|domain| ChartCoordinate::of_parameter(&SemanticId(id.clone()), domain));
            ParameterReview {
                value,
                unit: unit(p).unwrap_or_default(),
                domain: p["domain"].clone(),
                estimated_on: coordinate.as_ref().map(|c| c.scale_name().to_string()),
                start_on_that_scale: coordinate
                    .as_ref()
                    .and_then(|c| c.chart_of_natural(value).ok())
                    .filter(|start| start.is_finite()),
                determined_by,
                role: p["role"].as_str().unwrap_or_default().to_string(),
                readers: index.readers(IdClass::Parameter, &id),
                id,
            }
        })
        .collect();

    let mut expressions: BTreeMap<String, String> = BTreeMap::new();
    let individual_parameters: Vec<IndividualReview> = list("individual_parameters")
        .iter()
        .enumerate()
        .map(|(i, individual)| {
            claim_keys(
                &mut claims,
                individual,
                &format!("/individual_parameters/{i}"),
                &["id", "unit", "expression"],
                "individual parameters",
            );
            let id = individual["id"].as_str().unwrap_or_default().to_string();
            let expression = &individual["expression"];
            let read = reads(expression);
            let (parameters, effects, covariates) = (
                of(&read, "parameter"),
                of(&read, "random_effect"),
                of(&read, "covariate"),
            );
            let text = print_value(expression, &declarations);
            expressions.insert(id.clone(), text.clone());
            IndividualReview {
                mapping: if covariates.is_empty() {
                    mapping_of(expression, &parameters, &effects)
                } else {
                    "other".into()
                },
                readers: index.readers(IdClass::Individual, &id),
                id,
                unit: unit(individual).unwrap_or_default(),
                expression: text,
                parameters,
                random_effects: effects,
                covariates,
            }
        })
        .collect();

    // A factor-declared block's covariance is its factor's product, as the compiler reads it.
    let effective = package.scientific_model.with_declared_factor_covariances();
    let random_effects: Vec<BlockReview> = list("random_effects")
        .iter()
        .enumerate()
        .map(|(b, block)| {
            claim_keys(
                &mut claims,
                block,
                &format!("/random_effects/{b}"),
                &[
                    "id",
                    "effects",
                    "covariance",
                    "covariance_cholesky",
                    "level",
                    "structure",
                ],
                "random effects",
            );
            let effects = strings(&block["effects"]);
            let covariance: Vec<Vec<f64>> = match &effective {
                Ok(model) => model.random_effects[b].covariance.clone(),
                Err(_) => serde_json::from_value(block["covariance"].clone()).unwrap_or_default(),
            };
            let variance = |i: usize| covariance.get(i).and_then(|row| row.get(i)).copied();
            let mut correlations = Vec::new();
            for i in 0..effects.len() {
                for j in 0..i {
                    let cell = covariance
                        .get(i)
                        .and_then(|row| row.get(j))
                        .copied()
                        .unwrap_or(0.0);
                    if let (true, Some(vi), Some(vj)) = (cell != 0.0, variance(i), variance(j)) {
                        correlations.push(CorrelationReview {
                            row: effects[i].clone(),
                            column: effects[j].clone(),
                            covariance: cell,
                            correlation: cell / (vi * vj).sqrt(),
                        });
                    }
                }
            }
            BlockReview {
                id: block["id"].as_str().unwrap_or_default().to_string(),
                level: match &block["level"] {
                    Value::Null => Value::String("subject".into()),
                    level => level.clone(),
                },
                declared_by: if block["covariance_cholesky"].is_array() {
                    "covariance_cholesky".into()
                } else {
                    "covariance".into()
                },
                effects: effects
                    .iter()
                    .enumerate()
                    .map(|(i, id)| EffectReview {
                        variance: variance(i),
                        sd: variance(i).map(f64::sqrt),
                        readers: index.readers(IdClass::RandomEffect, id),
                        id: id.clone(),
                    })
                    .collect(),
                correlations,
                structure: block.get("structure").filter(|s| !s.is_null()).cloned(),
            }
        })
        .collect();

    // Components: the equations, every slot naming an individual parameter, the words it sets.
    let positions = id_positions(&document);
    let mut components = Vec::new();
    for (index_c, component) in list("components").iter().enumerate() {
        let pointer = format!("/components/{index_c}");
        claim_keys(
            &mut claims,
            component,
            &pointer,
            &[
                "id",
                "kind",
                "compartments",
                "derivatives",
                "initial_state",
                "administration",
                "algebraic",
            ],
            "structure",
        );
        let id = component["id"].as_str().unwrap_or_default().to_string();
        let prefix = format!("$.scientific_model.components[{index_c}].");
        let slots: Vec<SlotReview> = positions
            .iter()
            .filter(|p| p.class == IdClass::Individual && p.path.starts_with(&prefix))
            .filter_map(|p| {
                let at = ledger::pointer_of(model, &p.path)?;
                if inside_expression(model, &at) {
                    return None;
                }
                claims.claim(at, "structure");
                Some(SlotReview {
                    slot: p.path.trim_start_matches(&prefix).to_string(),
                    expression: expressions.get(&p.id).cloned(),
                    individual: p.id.clone(),
                })
            })
            .collect();
        let states = strings(&component["compartments"]);
        let derivatives = states
            .iter()
            .zip(component["derivatives"].as_array().into_iter().flatten())
            .map(|(state, derivative)| EquationReview {
                left: format!("d({state})/dt"),
                right: print_value(derivative, &declarations),
            })
            .collect();
        let initial_state = component["initial_state"]
            .as_object()
            .into_iter()
            .flatten()
            .map(|(state, value)| EquationReview {
                left: format!("{state}(start)"),
                right: if references::is_expression(value) {
                    print_value(value, &declarations)
                } else {
                    number_text(value)
                },
            })
            .collect();
        let constraints = component["algebraic"]
            .as_array()
            .into_iter()
            .flatten()
            .map(|variable| EquationReview {
                left: format!("0 (solved for {})", number_text(&variable["id"])),
                right: print_value(&variable["constraint"], &declarations),
            })
            .collect();
        let mut settings = BTreeMap::new();
        if let Some(word) = component["administration"].as_str() {
            settings.insert("administration".to_string(), word.to_string());
        }
        if let Some(word) = component["dosing"]["mode"].as_str() {
            claims.claim(format!("{pointer}/dosing/mode"), "structure");
            settings.insert("dosing.mode".to_string(), word.to_string());
        }
        components.push(ComponentReview {
            kind: component["kind"].as_str().unwrap_or_default().to_string(),
            states,
            derivatives,
            initial_state,
            constraints,
            slots,
            settings,
            // The map draws the model's one component.
            routes: if index_c == 0 {
                routes_of(package)
            } else {
                FromPlan::Unavailable {
                    reason: "the compiler accepts one structural component".into(),
                }
            },
            id,
        });
    }

    // The interface: each port, and each output with who reads it.
    let interface = model
        .get("interface")
        .filter(|i| !i.is_null())
        .map(|ports| {
            let entries = |side: &str| ports[side].as_array().cloned().unwrap_or_default();
            InterfaceReview {
                inputs: entries("inputs")
                    .iter()
                    .enumerate()
                    .map(|(k, port)| {
                        claim_keys(
                            &mut claims,
                            port,
                            &format!("/interface/inputs/{k}"),
                            &["id", "covariate", "unit"],
                            "interface",
                        );
                        InputPortReview {
                            id: number_text(&port["id"]),
                            covariate: number_text(&port["covariate"]),
                            unit: unit(port).unwrap_or_default(),
                        }
                    })
                    .collect(),
                outputs: entries("outputs")
                    .iter()
                    .enumerate()
                    .map(|(k, port)| {
                        claim_keys(
                            &mut claims,
                            port,
                            &format!("/interface/outputs/{k}"),
                            &["id", "expression", "unit"],
                            "interface",
                        );
                        let id = number_text(&port["id"]);
                        OutputPortReview {
                            expression: print_value(&port["expression"], &declarations),
                            unit: unit(port),
                            readers: index.output_readers(&id),
                            id,
                        }
                    })
                    .collect(),
            }
        });

    // Endpoints: the law each likelihood states, composed from its parts.
    let chains = &package.scientific_model.hidden_markov_chains;
    let mut endpoints = Vec::new();
    for (i, (endpoint, typed)) in list("endpoints")
        .iter()
        .zip(&package.scientific_model.endpoints)
        .enumerate()
    {
        let pointer = format!("/endpoints/{i}");
        claim_keys(
            &mut claims,
            endpoint,
            &pointer,
            &["id", "component", "prediction", "unit"],
            "endpoints",
        );
        let (law, law_claims) = law::law(
            &typed.id.0,
            &typed.likelihood,
            &format!("{pointer}/likelihood"),
            chains,
            &values,
            &declarations,
        );
        claims.extend(law_claims, "endpoint law");
        let prediction_definition = endpoint["prediction"]["output"]["id"]
            .as_str()
            .and_then(|output| interface.as_ref()?.outputs.iter().find(|o| o.id == output))
            .map(|o| {
                format!(
                    "{} = {}{}",
                    o.id,
                    o.expression,
                    o.unit
                        .as_ref()
                        .map(|u| format!("  [{u}]"))
                        .unwrap_or_default()
                )
            });
        endpoints.push(EndpointReview {
            id: typed.id.0.clone(),
            component: typed.component.0.clone(),
            prediction: crate::render::prediction(&endpoint["prediction"]),
            prediction_definition,
            unit: unit(endpoint),
            likelihood: endpoint["likelihood"]["kind"]
                .as_str()
                .unwrap_or_default()
                .to_string(),
            law,
        });
    }

    let hidden_chains = chains
        .iter()
        .enumerate()
        .map(|(i, chain)| {
            let (law, law_claims) = law::chain_law(
                chain,
                &format!("/hidden_markov_chains/{i}"),
                &values,
                &declarations,
            );
            claims.extend(law_claims, "hidden chains");
            ChainReview {
                id: chain.id.0.clone(),
                members: package
                    .scientific_model
                    .endpoints
                    .iter()
                    .filter(|e| {
                        matches!(&e.likelihood,
                            mantra_model::ObservationLikelihood::HiddenMarkovMember { chain: c, .. }
                                if *c == chain.id)
                    })
                    .map(|e| e.id.0.clone())
                    .collect(),
                law,
            }
        })
        .collect();

    let networks = list("networks")
        .iter()
        .enumerate()
        .map(|(n, network)| {
            let pointer = format!("/networks/{n}");
            claim_keys(&mut claims, network, &pointer, &["id"], "networks");
            let id = number_text(&network["id"]);
            let entries = |key: &str| network[key].as_array().cloned().unwrap_or_default();
            let inputs = entries("inputs")
                .iter()
                .enumerate()
                .map(|(k, input)| {
                    claim_keys(
                        &mut claims,
                        input,
                        &format!("{pointer}/inputs/{k}"),
                        &["id", "unit", "center", "scale"],
                        "networks",
                    );
                    format!(
                        "{} [{}] as (x - {}) / {}",
                        number_text(&input["id"]),
                        unit(input).unwrap_or_default(),
                        number_text(&input["center"]),
                        number_text(&input["scale"])
                    )
                })
                .collect();
            let layers = entries("layers")
                .iter()
                .enumerate()
                .map(|(k, layer)| {
                    claim_keys(
                        &mut claims,
                        layer,
                        &format!("{pointer}/layers/{k}"),
                        &[
                            "kind",
                            "width",
                            "activation",
                            "weights",
                            "bias",
                            "skip_from",
                        ],
                        "networks",
                    );
                    let bias = layer["bias"].as_array().is_some_and(|b| !b.is_empty());
                    let skip = layer["skip_from"]
                        .as_u64()
                        .map(|from| format!(", skip from {from}"))
                        .unwrap_or_default();
                    format!(
                        "{} x {}{}{skip}",
                        number_text(&layer["width"]),
                        number_text(&layer["activation"]),
                        if bias { " + bias" } else { "" }
                    )
                })
                .collect();
            let outputs = entries("outputs")
                .iter()
                .enumerate()
                .map(|(k, output)| {
                    claim_keys(
                        &mut claims,
                        output,
                        &format!("{pointer}/outputs/{k}"),
                        &["id", "unit", "transform", "offset", "scale"],
                        "networks",
                    );
                    format!(
                        "{} [{}] = {} + {} * {}(h)",
                        number_text(&output["id"]),
                        unit(output).unwrap_or_default(),
                        number_text(&output["offset"]),
                        number_text(&output["scale"]),
                        number_text(&output["transform"])
                    )
                })
                .collect();
            let initialization = network.get("initialization").map(|recipe| {
                claim_keys(
                    &mut claims,
                    recipe,
                    &format!("{pointer}/initialization"),
                    &["method", "seed"],
                    "networks",
                );
                format!(
                    "{} seed {}",
                    number_text(&recipe["method"]),
                    number_text(&recipe["seed"])
                )
            });
            let prefix = format!("$.scientific_model.networks[{n}].");
            let weight_parameters = positions
                .iter()
                .filter(|p| p.class == IdClass::Parameter && p.path.starts_with(&prefix))
                .map(|p| p.id.clone())
                .collect();
            NetworkReview {
                inputs,
                layers,
                outputs,
                weight_parameters,
                initialization,
                readers: index.network_readers(&id),
                id,
            }
        })
        .collect();

    let frem = model.get("frem").filter(|f| !f.is_null()).map(|section| {
        let covariates = section["covariates"]
            .as_array()
            .into_iter()
            .flatten()
            .enumerate()
            .map(|(k, entry)| {
                claim_keys(
                    &mut claims,
                    entry,
                    &format!("/frem/covariates/{k}"),
                    &["covariate", "effect", "mean", "transform", "unit"],
                    "FREM",
                );
                let mean = number_text(&entry["mean"]);
                FremCovariateReview {
                    covariate: number_text(&entry["covariate"]),
                    transform: format!(
                        "{}, reference {}",
                        number_text(&entry["transform"]["kind"]),
                        number_text(&entry["transform"]["reference"])
                    ),
                    unit: unit(entry).unwrap_or_default(),
                    effect: number_text(&entry["effect"]),
                    mean_value: values.get(&mean).map(|(v, _)| *v),
                    mean,
                }
            })
            .collect();
        FremReview {
            role: "each covariate is a Gaussian coordinate of the subject block, modelled jointly \
                   with the response effects: the objective is the joint likelihood p(y, c_O) of \
                   the records and the observed covariates, a missing covariate marginalized, \
                   never imputed"
                .into(),
            covariates,
        }
    });

    let population_mixture = model
        .get("population_mixture")
        .filter(|m| !m.is_null())
        .map(|mixture| {
            claim_keys(
                &mut claims,
                mixture,
                "/population_mixture",
                &["id", "weights"],
                "population mixture",
            );
            let id = number_text(&mixture["id"]);
            let classes = mixture["classes"]
                .as_array()
                .into_iter()
                .flatten()
                .enumerate()
                .map(|(k, class)| {
                    claims.claim(
                        format!("/population_mixture/classes/{k}/id"),
                        "population mixture",
                    );
                    number_text(&class["id"])
                })
                .collect();
            MixtureReview {
                class_dependent: list("individual_parameters")
                    .iter()
                    .filter(|i| selects_by(&i["expression"], &id))
                    .map(|i| number_text(&i["id"]))
                    .collect(),
                weights: mixture["weights"].clone(),
                classes,
                id,
            }
        });

    let parameter_relations = list("parameter_relations")
        .iter()
        .enumerate()
        .map(|(k, relation)| {
            claim_keys(
                &mut claims,
                relation,
                &format!("/parameter_relations/{k}"),
                &[
                    "id",
                    "kind",
                    "dependent",
                    "source",
                    "block",
                    "auxiliary",
                    "form",
                ],
                "parameter relations",
            );
            let ids = |value: &Value| strings(value).join(", ");
            let mut line = format!(
                "{}: [{}] {} [{}]",
                number_text(&relation["id"]),
                ids(&relation["dependent"]),
                number_text(&relation["kind"]),
                ids(&relation["source"])
            );
            if !relation["block"].is_null() {
                line.push_str(&format!(" in block {}", number_text(&relation["block"])));
            }
            if !relation["auxiliary"].is_null() {
                line.push_str(&format!(" by {}", number_text(&relation["auxiliary"])));
            }
            if !relation["form"].is_null() {
                line.push_str(&format!(" ({})", number_text(&relation["form"])));
            }
            line
        })
        .collect();

    // Every covariate the model reads or declares, wherever it reads it (FREM, a chain, a port).
    let mut covariate_ids: BTreeSet<String> = declarations.covariates.clone();
    covariate_ids.extend(
        positions
            .iter()
            .filter(|p| p.class == IdClass::Covariate)
            .map(|p| p.id.clone()),
    );
    let covariates = covariate_ids
        .into_iter()
        .map(|id| {
            let declared = package
                .scientific_model
                .covariates
                .iter()
                .position(|c| c.id.0 == id);
            if let Some(k) = declared {
                claims.claim(format!("/covariates/{k}/id"), "covariates");
                claims.claim(format!("/covariates/{k}/imputation"), "covariates");
            }
            CovariateReview {
                readers: index.readers(IdClass::Covariate, &id),
                imputation: declared.map(|k| {
                    crate::spec_text::print_imputation(
                        &package.scientific_model.covariates[k].imputation,
                    )
                }),
                binding: Binding::RequiresBinding,
                id,
            }
        })
        .collect();

    let coverage = ledger::coverage(model, &claims, index.coverage.clone());

    let review = ModelReview {
        schema_version: MODEL_REVIEW_SCHEMA.into(),
        notice: REVIEW_NOTICE.into(),
        scientific_model: package.scientific_model.id.0.clone(),
        semantic_hash: compiled.semantic_hash.clone(),
        status: package_status(package),
        parameters,
        individual_parameters,
        random_effects,
        components,
        interface,
        endpoints,
        hidden_chains,
        networks,
        frem,
        population_mixture,
        parameter_relations,
        covariates,
        coverage,
        compilation_notices: compiled.notices,
        data: None,
    };
    (review, claims)
}

/// The review as text: the same projection as the JSON, abridged where a list is long, each
/// abridgement saying so.
pub fn render(review: &ModelReview) -> String {
    use std::fmt::Write as _;
    let mut out = format!(
        "review of model {}\n  {}\n",
        review.scientific_model, review.notice
    );
    let _ = writeln!(
        out,
        "\nstatus\n  {}",
        review.status.summary().replace('\n', "\n  ")
    );
    let coverage = &review.coverage;
    let _ = writeln!(
        out,
        "\ncoverage\n  {} declared fields: {} interpreted, {} shown as declared (listed at the end), {} unavailable",
        coverage.fields, coverage.interpreted, coverage.generic, coverage.unavailable
    );
    let references = &coverage.references;
    if references.complete {
        out.push_str(
            "  every reference position is classified: an empty reader list means unused\n",
        );
    } else {
        let _ = writeln!(
            out,
            "  {} string(s) the reference walk does not classify: reader lists may be incomplete",
            references.unclassified_positions.len()
        );
    }
    for cycle in &references.cycles {
        let _ = writeln!(out, "  CYCLE: {} read each other", cycle.join(" > "));
    }
    for unresolved in &references.unresolved {
        let _ = writeln!(
            out,
            "  UNRESOLVED: {} `{}` is read at {} but not declared",
            unresolved.class, unresolved.id, unresolved.path
        );
    }

    // Network weights are many: listed with their network, not one per line.
    let weights: BTreeSet<&str> = review
        .networks
        .iter()
        .flat_map(|n| n.weight_parameters.iter().map(String::as_str))
        .collect();
    out.push_str("\npopulation parameters (stored values)\n");
    for p in review
        .parameters
        .iter()
        .filter(|p| !weights.contains(p.id.as_str()))
    {
        let estimated = match (&p.determined_by, &p.estimated_on, p.start_on_that_scale) {
            (Some(relation), ..) => format!("; determined by relation {relation}"),
            (None, Some(scale), Some(start)) if start != p.value => {
                format!("; estimated on the {scale}, from {start}")
            }
            (None, Some(scale), _) => format!("; estimated on the {scale}"),
            (None, None, _) => String::new(),
        };
        let _ = writeln!(
            out,
            "  {} = {} [{}]  role: {}{estimated}; read by {}",
            p.id,
            p.value,
            p.unit,
            p.role,
            p.readers.text(READERS_SHOWN)
        );
    }
    for network in &review.networks {
        let _ = writeln!(
            out,
            "  {} weight and bias parameters of network {} (see networks; --format json lists each)",
            network.weight_parameters.len(),
            network.id
        );
    }
    if !review.individual_parameters.is_empty() {
        out.push_str("\nindividual parameters (how each random effect enters)\n");
    }
    for i in &review.individual_parameters {
        let _ = writeln!(
            out,
            "  {} = {} [{}]  mapping: {}; read by {}",
            i.id,
            i.expression,
            i.unit,
            i.mapping,
            i.readers.text(READERS_SHOWN)
        );
    }
    if !review.random_effects.is_empty() {
        out.push_str("\nrandom effects (variances and covariances)\n");
    }
    for block in &review.random_effects {
        let _ = writeln!(
            out,
            "  block {} (level: {}, declared by {})",
            block.id,
            block
                .level
                .as_str()
                .map(String::from)
                .unwrap_or_else(|| block.level.to_string()),
            block.declared_by
        );
        for e in &block.effects {
            match (e.variance, e.sd) {
                (Some(variance), Some(sd)) => {
                    let _ = writeln!(
                        out,
                        "    {}: variance {variance} (sd {sd:.6}); read by {}",
                        e.id,
                        e.readers.text(READERS_SHOWN)
                    );
                }
                _ => {
                    let _ = writeln!(out, "    {}: variance not available", e.id);
                }
            }
        }
        for c in &block.correlations {
            let _ = writeln!(
                out,
                "    cov({}, {}) = {} (correlation {:.6})",
                c.row, c.column, c.covariance, c.correlation
            );
        }
    }
    out.push_str("\nstructure\n");
    for component in &review.components {
        let _ = writeln!(out, "  {} ({})", component.id, component.kind);
        if !component.states.is_empty() {
            let _ = writeln!(out, "    states: {}", component.states.join(" "));
        }
        for equation in component
            .derivatives
            .iter()
            .chain(&component.initial_state)
            .chain(&component.constraints)
        {
            let _ = writeln!(out, "    {} = {}", equation.left, equation.right);
        }
        for (key, word) in &component.settings {
            let _ = writeln!(out, "    {key}: {word}");
        }
        for slot in &component.slots {
            let _ = writeln!(
                out,
                "    {} <- {}{}",
                slot.slot,
                slot.individual,
                slot.expression
                    .as_ref()
                    .map(|e| format!(" = {e}"))
                    .unwrap_or_else(|| " (not declared)".into())
            );
        }
        match &component.routes {
            FromPlan::Available { value } => {
                for route in &value.routes {
                    let _ = writeln!(
                        out,
                        "    route {} -> {}{}",
                        route.route,
                        route.lands_in.join(", "),
                        if route.details.is_empty() {
                            String::new()
                        } else {
                            format!(" ({})", route.details.join("; "))
                        }
                    );
                }
                for q in &value.dose_quantities {
                    let _ = writeln!(
                        out,
                        "    dose {}: {}{}",
                        q.quantity,
                        q.source,
                        q.equation
                            .as_ref()
                            .map(|e| format!(", {e}"))
                            .unwrap_or_default()
                    );
                }
            }
            FromPlan::Unavailable { reason } => {
                let _ = writeln!(out, "    routes: unavailable ({reason})");
            }
        }
    }
    if let Some(interface) = &review.interface {
        out.push_str("\ninterface\n");
        for port in &interface.inputs {
            let _ = writeln!(
                out,
                "  input {} <- covariate {}  [{}]",
                port.id, port.covariate, port.unit
            );
        }
        for port in &interface.outputs {
            let _ = writeln!(
                out,
                "  output {} = {}{}; read by {}",
                port.id,
                port.expression,
                port.unit
                    .as_ref()
                    .map(|u| format!("  [{u}]"))
                    .unwrap_or_default(),
                port.readers.text(READERS_SHOWN)
            );
        }
    }
    out.push_str("\nendpoints\n");
    for e in &review.endpoints {
        let _ = writeln!(
            out,
            "  {}: {} of {} under {}",
            e.id,
            e.prediction_definition
                .as_ref()
                .map(|d| format!("output {d}"))
                .unwrap_or_else(|| e.prediction.clone()),
            e.component,
            e.likelihood
        );
        for line in &e.law.lines {
            let _ = writeln!(out, "    {line}");
        }
        for parameter in &e.law.parameters {
            let _ = writeln!(out, "    {}", parameter.text());
        }
    }
    for chain in &review.hidden_chains {
        let _ = writeln!(
            out,
            "\nshared hidden chain {} (members: {})",
            chain.id,
            chain.members.join(", ")
        );
        for line in &chain.law.lines {
            let _ = writeln!(out, "  {line}");
        }
        for parameter in &chain.law.parameters {
            let _ = writeln!(out, "  {}", parameter.text());
        }
    }
    for network in &review.networks {
        let _ = writeln!(
            out,
            "\nnetwork {}: ({}) -> ({})",
            network.id,
            network.inputs.join(", "),
            network.outputs.join(", ")
        );
        for (k, layer) in network.layers.iter().enumerate() {
            let _ = writeln!(out, "  layer {}: {layer}", k + 1);
        }
        if let Some(recipe) = &network.initialization {
            let _ = writeln!(out, "  initialization: {recipe}");
        }
        let _ = writeln!(
            out,
            "  {} weight and bias parameters; called by {}",
            network.weight_parameters.len(),
            network.readers.text(READERS_SHOWN)
        );
    }
    if let Some(frem) = &review.frem {
        let _ = writeln!(out, "\nFREM covariates\n  {}", frem.role);
        for c in &frem.covariates {
            let _ = writeln!(
                out,
                "  {} [{}]: {}; coordinate {}, mean {}{}",
                c.covariate,
                c.unit,
                c.transform,
                c.effect,
                c.mean,
                c.mean_value.map(|v| format!(" = {v}")).unwrap_or_default()
            );
        }
    }
    if let Some(mixture) = &review.population_mixture {
        let _ = writeln!(
            out,
            "\npopulation mixture {}: classes {}; weights {}\n  class-dependent: {}",
            mixture.id,
            mixture.classes.join(", "),
            mixture.weights,
            if mixture.class_dependent.is_empty() {
                "none".to_string()
            } else {
                mixture.class_dependent.join(", ")
            }
        );
    }
    if !review.parameter_relations.is_empty() {
        out.push_str("\nparameter relations\n");
        for line in &review.parameter_relations {
            let _ = writeln!(out, "  {line}");
        }
    }
    out.push_str("\ncovariates\n");
    if review.covariates.is_empty() {
        out.push_str("  none read\n");
    }
    for c in &review.covariates {
        let binding = match &c.binding {
            Binding::RequiresBinding => "requires binding (no events given)".to_string(),
            Binding::Declared { detail } => format!("declared by the events ({detail})"),
            Binding::Refused { reason } => format!("REFUSED: {reason}"),
        };
        let _ = writeln!(
            out,
            "  {}: read by {}{}; {binding}",
            c.id,
            c.readers.text(READERS_SHOWN),
            c.imputation
                .as_ref()
                .map(|i| format!("; imputed {i}"))
                .unwrap_or_default()
        );
    }
    // Every field no section restated, shown as declared, by section.
    let mut generic: BTreeMap<String, Vec<&ledger::FieldCoverage>> = BTreeMap::new();
    let mut unavailable = Vec::new();
    for entry in &coverage.entries {
        match &entry.state {
            FieldState::Generic => {
                let section = entry.path.split('/').nth(1).unwrap_or_default().to_string();
                generic.entry(section).or_default().push(entry);
            }
            FieldState::Unavailable { .. } => unavailable.push(entry),
            FieldState::Interpreted { .. } => {}
        }
    }
    if !generic.is_empty() {
        out.push_str("\ndeclared, not interpreted here (shown as declared)\n");
        for (section, entries) in &generic {
            let _ = writeln!(out, "  {section}");
            for entry in entries.iter().take(GENERIC_SHOWN) {
                let _ = writeln!(out, "    {} = {}", entry.path, entry.value);
            }
            if entries.len() > GENERIC_SHOWN {
                let _ = writeln!(
                    out,
                    "    +{} more fields (--format json lists every one)",
                    entries.len() - GENERIC_SHOWN
                );
            }
        }
    }
    if !unavailable.is_empty() {
        out.push_str("\nunavailable (role not stated)\n");
        for entry in unavailable {
            let _ = writeln!(out, "  {} = {}", entry.path, entry.value);
        }
    }
    if !review.compilation_notices.is_empty() {
        out.push_str("\ncompilation notices\n");
        for notice in &review.compilation_notices {
            let _ = writeln!(out, "  {notice}");
        }
    }
    if let Some(data) = &review.data {
        let _ = writeln!(
            out,
            "\ndata\n  {}",
            serde_json::to_string_pretty(data)
                .unwrap_or_default()
                .replace('\n', "\n  ")
        );
    }
    out
}

#[cfg(test)]
mod tests;
