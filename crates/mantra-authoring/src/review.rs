//! An intent review of a model (issue #336): the choices an author made, gathered so that what
//! the model means can be read against what was meant before anything is fit.
//!
//! A package that passes its schema and compiles is a model, not necessarily the intended one: a
//! standard deviation typed where a variance is stored, an effect that enters additively, a
//! residual scale read as its square, a covariate nothing binds. The review states each such
//! choice in the terms the compiler reads it: every variance labelled a variance with its
//! standard deviation beside it, how each random effect enters (recognized by structure, never by
//! a name), each residual parameter's scale, each route and where its dose quantities come from,
//! and every covariate the model reads with whether anything has shown it is bound.
//!
//! It is an audit aid. It verifies nothing about the science and says so in its own report.

use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::collections::{BTreeMap, BTreeSet};

use mantra_model::ModelPackage;

use crate::explain::{Grammar, Topic};
use crate::expression_text::{parse, print_value, Declarations};
use crate::macros::Mapping;
use crate::model_map::{self, NodeRole, Profile, RelationKind};
use crate::rename::{id_positions, IdClass};
use crate::render::compilation;
use crate::status::{package_status, DraftStatus};

pub const MODEL_REVIEW_SCHEMA: &str = "mantra.model-review/v1alpha1";

/// What the review is, in its own report.
pub const REVIEW_NOTICE: &str =
    "An audit aid: it restates the model's declarations in the terms the compiler reads them. \
     It does not verify that the model is the intended one, that its data are bound as \
     intended, or any scientific claim.";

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
    pub role: String,
    /// The individual parameters and endpoints that read it.
    pub read_by: Vec<String>,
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
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct EffectReview {
    pub id: String,
    /// The number the package stores: a variance.
    pub variance: Option<f64>,
    /// Its square root, for reading against an intended standard deviation.
    pub sd: Option<f64>,
    /// The individual parameters that read the effect.
    pub read_by: Vec<String>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct CorrelationReview {
    pub row: String,
    pub column: String,
    /// The number the package stores: a covariance.
    pub covariance: f64,
    pub correlation: f64,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct BlockReview {
    pub id: String,
    /// `subject` unless the block declares another level.
    pub level: Value,
    /// `covariance` or `covariance_cholesky`: which the package declares the block by.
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

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ComponentReview {
    pub id: String,
    pub kind: String,
    /// Every slot that names an individual parameter.
    pub slots: Vec<SlotReview>,
    /// The words the component sets (`administration`, a dosing `mode`).
    pub settings: BTreeMap<String, String>,
    pub routes: FromPlan<RoutesReview>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ResidualReview {
    pub field: String,
    pub parameter: String,
    pub value: Option<f64>,
    pub unit: Option<String>,
    /// The scale the likelihood kind reads the parameter on (`sd`, ...), where the kind fixes it.
    pub scale: Option<String>,
    pub unit_role: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct EndpointReview {
    pub id: String,
    pub component: String,
    pub prediction: Value,
    pub unit: Option<String>,
    pub likelihood: String,
    /// What the kind computes, where `explain` holds its definition.
    pub definition: Option<String>,
    pub residual_parameters: Vec<ResidualReview>,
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
    /// The individual parameters, derivatives and likelihoods that read it.
    pub read_by: Vec<String>,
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
    pub endpoints: Vec<EndpointReview>,
    pub covariates: Vec<CovariateReview>,
    /// The optional sections the model declares beyond those reviewed above, by name: read them
    /// with `mantra model show`.
    pub other_declarations: Vec<String>,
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

/// The review of a loaded package. `data` is left empty: a front end that is given events
/// fills the covariates' bindings and the data section.
pub fn review(package: &ModelPackage) -> ModelReview {
    let compiled = compilation(package);
    let document = serde_json::to_value(package).expect("a package serializes");
    let model = &document["scientific_model"];
    let declarations = Declarations::of_value(model);
    let grammar = Grammar::new();
    let list = |key: &str| -> Vec<Value> { model[key].as_array().cloned().unwrap_or_default() };
    let unit = |v: &Value| v["unit"]["symbol"].as_str().map(String::from);

    // Individual parameters, and through them who reads each parameter, effect and covariate.
    let mut read_by: BTreeMap<(&'static str, String), Vec<String>> = BTreeMap::new();
    let mut note = |class: &'static str, ids: &[String], reader: &str| {
        for id in ids {
            let readers = read_by.entry((class, id.clone())).or_default();
            if !readers.iter().any(|r| r == reader) {
                readers.push(reader.to_string());
            }
        }
    };
    let mut individuals = Vec::new();
    let mut expressions: BTreeMap<String, String> = BTreeMap::new();
    for individual in list("individual_parameters") {
        let id = individual["id"].as_str().unwrap_or_default().to_string();
        let expression = &individual["expression"];
        let read = reads(expression);
        let (parameters, effects, covariates) = (
            of(&read, "parameter"),
            of(&read, "random_effect"),
            of(&read, "covariate"),
        );
        note("parameter", &parameters, &id);
        note("random_effect", &effects, &id);
        note("covariate", &covariates, &id);
        let text = print_value(expression, &declarations);
        expressions.insert(id.clone(), text.clone());
        individuals.push(IndividualReview {
            mapping: if covariates.is_empty() {
                mapping_of(expression, &parameters, &effects)
            } else {
                "other".into()
            },
            id,
            unit: unit(&individual).unwrap_or_default(),
            expression: text,
            parameters,
            random_effects: effects,
            covariates,
        });
    }

    // Components: every slot that names an individual parameter, and the words it sets.
    let mut components = Vec::new();
    for (index, component) in list("components").into_iter().enumerate() {
        let id = component["id"].as_str().unwrap_or_default().to_string();
        let wrapped = serde_json::json!({ "scientific_model": { "components": [component] } });
        let prefix = "$.scientific_model.components[0].";
        let slots = id_positions(&wrapped)
            .into_iter()
            .filter(|p| p.class == IdClass::Individual)
            .map(|p| SlotReview {
                slot: p.path.trim_start_matches(prefix).to_string(),
                expression: expressions.get(&p.id).cloned(),
                individual: p.id,
            })
            .collect();
        let read = reads(&component["derivatives"]);
        note("covariate", &of(&read, "covariate"), &id);
        let mut settings = BTreeMap::new();
        if let Some(word) = component["administration"].as_str() {
            settings.insert("administration".to_string(), word.to_string());
        }
        if let Some(word) = component["dosing"]["mode"].as_str() {
            settings.insert("dosing.mode".to_string(), word.to_string());
        }
        components.push(ComponentReview {
            kind: component["kind"].as_str().unwrap_or_default().to_string(),
            slots,
            settings,
            // The map draws the model's one component.
            routes: if index == 0 {
                routes_of(package)
            } else {
                FromPlan::Unavailable {
                    reason: "the compiler accepts one structural component".into(),
                }
            },
            id,
        });
    }

    // Endpoints: the likelihood's residual parameters with the scale the kind reads them on.
    let parameter_of = |id: &str| -> Option<Value> {
        list("parameters")
            .into_iter()
            .find(|p| p["id"].as_str() == Some(id))
    };
    let mut endpoints = Vec::new();
    for endpoint in list("endpoints") {
        let id = endpoint["id"].as_str().unwrap_or_default().to_string();
        let likelihood = &endpoint["likelihood"];
        let kind = likelihood["kind"].as_str().unwrap_or_default().to_string();
        let explanation = grammar.explain(Topic::Likelihood, &kind);
        let wrapped = serde_json::json!({ "scientific_model": { "endpoints": [
            { "likelihood": likelihood }
        ]}});
        let prefix = "$.scientific_model.endpoints[0].likelihood.";
        let mut residual_parameters = Vec::new();
        for position in id_positions(&wrapped) {
            if position.class != IdClass::Parameter {
                continue;
            }
            let field = position.path.trim_start_matches(prefix).to_string();
            let notes = explanation
                .as_ref()
                .and_then(|e| e.fields.iter().find(|f| f.name == field));
            let declared = parameter_of(&position.id);
            residual_parameters.push(ResidualReview {
                field,
                value: declared.as_ref().and_then(|p| p["value"].as_f64()),
                unit: declared.as_ref().and_then(unit),
                scale: notes.and_then(|f| f.scale.clone()),
                unit_role: notes.and_then(|f| f.unit_role.clone()),
                parameter: position.id,
            });
        }
        let named: Vec<String> = residual_parameters
            .iter()
            .map(|r| r.parameter.clone())
            .collect();
        note("parameter", &named, &id);
        note("covariate", &of(&reads(likelihood), "covariate"), &id);
        endpoints.push(EndpointReview {
            component: endpoint["component"]
                .as_str()
                .unwrap_or_default()
                .to_string(),
            prediction: endpoint["prediction"].clone(),
            unit: unit(&endpoint),
            definition: explanation.and_then(|e| e.definition),
            likelihood: kind,
            residual_parameters,
            id,
        });
    }

    let parameters = list("parameters")
        .into_iter()
        .map(|p| {
            let id = p["id"].as_str().unwrap_or_default().to_string();
            ParameterReview {
                value: p["value"].as_f64().unwrap_or(f64::NAN),
                unit: unit(&p).unwrap_or_default(),
                domain: p["domain"].clone(),
                role: p["role"].as_str().unwrap_or_default().to_string(),
                read_by: read_by
                    .get(&("parameter", id.clone()))
                    .cloned()
                    .unwrap_or_default(),
                id,
            }
        })
        .collect();

    let random_effects = list("random_effects")
        .into_iter()
        .map(|block| {
            let effects = strings(&block["effects"]);
            let covariance = &block["covariance"];
            let by_covariance = covariance.is_array();
            let variance = |i: usize| covariance[i][i].as_f64();
            let mut correlations = Vec::new();
            for i in 0..effects.len() {
                for j in 0..i {
                    let cell = covariance[i][j].as_f64().unwrap_or(0.0);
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
                declared_by: if by_covariance {
                    "covariance".into()
                } else {
                    "covariance_cholesky".into()
                },
                effects: effects
                    .iter()
                    .enumerate()
                    .map(|(i, id)| EffectReview {
                        variance: variance(i),
                        sd: variance(i).map(f64::sqrt),
                        read_by: read_by
                            .get(&("random_effect", id.clone()))
                            .cloned()
                            .unwrap_or_default(),
                        id: id.clone(),
                    })
                    .collect(),
                correlations,
                structure: block.get("structure").filter(|s| !s.is_null()).cloned(),
            }
        })
        .collect();

    let covariates = declarations
        .covariates
        .iter()
        .map(|id| CovariateReview {
            read_by: read_by
                .get(&("covariate", id.clone()))
                .cloned()
                .unwrap_or_default(),
            binding: Binding::RequiresBinding,
            id: id.clone(),
        })
        .collect();

    const REVIEWED: [&str; 6] = [
        "id",
        "parameters",
        "random_effects",
        "individual_parameters",
        "components",
        "endpoints",
    ];
    let other_declarations = model
        .as_object()
        .into_iter()
        .flatten()
        .filter(|(key, value)| {
            !REVIEWED.contains(&key.as_str())
                && !value.is_null()
                && value.as_array().is_none_or(|a| !a.is_empty())
                && value.as_object().is_none_or(|o| !o.is_empty())
        })
        .map(|(key, _)| key.clone())
        .collect();

    ModelReview {
        schema_version: MODEL_REVIEW_SCHEMA.into(),
        notice: REVIEW_NOTICE.into(),
        scientific_model: package.scientific_model.id.0.clone(),
        semantic_hash: compiled.semantic_hash.clone(),
        status: package_status(package),
        parameters,
        individual_parameters: individuals,
        random_effects,
        components,
        endpoints,
        covariates,
        other_declarations,
        compilation_notices: compiled.notices,
        data: None,
    }
}

/// The review as text.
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
    out.push_str("\npopulation parameters (stored values)\n");
    for p in &review.parameters {
        let _ = writeln!(
            out,
            "  {} = {} [{}]  role: {}, read by {}",
            p.id,
            p.value,
            p.unit,
            p.role,
            if p.read_by.is_empty() {
                "nothing reviewed here".to_string()
            } else {
                p.read_by.join(", ")
            }
        );
    }
    out.push_str("\nindividual parameters (how each random effect enters)\n");
    for i in &review.individual_parameters {
        let _ = writeln!(
            out,
            "  {} = {} [{}]  mapping: {}",
            i.id, i.expression, i.unit, i.mapping
        );
    }
    out.push_str("\nrandom effects (the package stores variances and covariances)\n");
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
                        "    {}: variance {variance} (sd {sd:.6}), read by {}",
                        e.id,
                        if e.read_by.is_empty() {
                            "nothing".to_string()
                        } else {
                            e.read_by.join(", ")
                        }
                    );
                }
                _ => {
                    let _ = writeln!(out, "    {}: read from the block's factor", e.id);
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
    out.push_str("\nendpoints\n");
    for e in &review.endpoints {
        let _ = writeln!(
            out,
            "  {}: {} of {} under {}",
            e.id,
            e.prediction
                .as_str()
                .map(String::from)
                .unwrap_or_else(|| e.prediction.to_string()),
            e.component,
            e.likelihood
        );
        if let Some(definition) = &e.definition {
            let _ = writeln!(out, "    {definition}");
        }
        for r in &e.residual_parameters {
            let _ = writeln!(
                out,
                "    {} = {}: {} {} (scale: {})",
                r.field,
                r.parameter,
                r.value
                    .map(|v| v.to_string())
                    .unwrap_or_else(|| "not declared".into()),
                r.unit.clone().unwrap_or_default(),
                r.scale
                    .clone()
                    .unwrap_or_else(|| "not fixed by the kind".into())
            );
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
            "  {}: read by {}; {binding}",
            c.id,
            c.read_by.join(", ")
        );
    }
    if !review.other_declarations.is_empty() {
        let _ = writeln!(
            out,
            "\nalso declared (see `mantra model show`): {}",
            review.other_declarations.join(", ")
        );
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
