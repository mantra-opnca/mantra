//! Lowering a proposal into a model package: recorded authoring operations on the target slot,
//! applied under the compile gate. The source is never changed, and nothing is lowered lossily:
//! an expression that does not print and parse back to the same graph, or a term the grammar has
//! no form for, is refused by name.

use crate::library::{CompiledLibrary, Factor, Function};
use crate::proposal::{
    declarations, slot_expression, typed_reference, EffectProposal, ProposalView, ViewedProposal,
};
use crate::samples::{InputProvenance, SlotScope};
use mantra_authoring::expression_text::{self, Declarations};
use mantra_authoring::{apply_operations, Gate, ModelDiff, TransformOperation};
use mantra_model::{Expression, ParameterDomain, ParameterRole};
use mantra_types::{MantraError, Result};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

/// What becomes of a saturating term's `kappa` in the lowered model.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum ShapeTreatment {
    /// The literal the library declared.
    Held,
    /// A positive parameter started at the declared value, which the refit estimates.
    Estimated,
}

/// A parameter a lowering adds.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct LoweredParameter {
    pub id: String,
    /// The start: the surrogate's estimate, or a shape's declared value.
    pub value: f64,
    /// `constant`, `coefficient` or `shape`.
    pub role: String,
    /// The library term the parameter belongs to; none for the constant, a reference or a scale.
    pub term: Option<String>,
    pub unit: String,
    /// Whether a fit holds the parameter at its value: a typed input's reference and scale are
    /// constants of the analysis, written as parameters because the grammar has no literal with
    /// a unit.
    pub held: bool,
}

/// A lowered proposal: the new package and how it was made.
#[derive(Debug, Clone)]
pub struct Lowered {
    pub bytes: Vec<u8>,
    pub operations: Vec<TransformOperation>,
    pub diff: ModelDiff,
    pub semantic_hash: String,
    pub expression: Expression,
    pub expression_text: String,
    pub parameters: Vec<LoweredParameter>,
}

impl Lowered {
    /// The parameters a fit of the lowered model holds.
    pub fn held(&self) -> Vec<String> {
        held_ids(&self.parameters)
    }
}

/// The ids of the lowered parameters a fit holds.
pub fn held_ids(parameters: &[LoweredParameter]) -> Vec<String> {
    parameters
        .iter()
        .filter(|p| p.held)
        .map(|p| p.id.clone())
        .collect()
}

/// The held-parameter request a fit of a lowered `package` runs under: `base`'s targets that
/// the package still declares (a parameter the lowering removed is no longer there to hold),
/// and `ids` held as well.
pub fn held_request(
    package: Option<&mantra_model::ModelPackage>,
    base: Option<&mantra_model::held::HeldParameterRequest>,
    ids: &[String],
) -> Option<mantra_model::held::HeldParameterRequest> {
    use mantra_model::held::{HeldParameterRequest, HeldTarget};
    let declared = |id: &mantra_types::SemanticId| {
        package.is_none_or(|p| p.scientific_model.parameters.iter().any(|q| &q.id == id))
    };
    let mut held: Vec<HeldTarget> = base
        .map(|b| b.held.clone())
        .unwrap_or_default()
        .into_iter()
        .filter(|target| match target {
            HeldTarget::Parameter { id } => declared(id),
            _ => true,
        })
        .collect();
    held.extend(ids.iter().map(|id| HeldTarget::Parameter {
        id: mantra_types::SemanticId(id.clone()),
    }));
    (!held.is_empty()).then(|| HeldParameterRequest::new(held))
}

fn invalid(message: String) -> MantraError {
    MantraError::Validation(message)
}

/// The expression and parameters of proposal `index` under a shape treatment.
pub fn lowered_expression(
    document: &EffectProposal,
    index: usize,
    shape: ShapeTreatment,
) -> Result<(Expression, Vec<LoweredParameter>)> {
    lowered_expression_of(&document.into(), index, shape)
}

/// [`lowered_expression`] of a view.
pub fn lowered_expression_of(
    document: &ProposalView,
    index: usize,
    shape: ShapeTreatment,
) -> Result<(Expression, Vec<LoweredParameter>)> {
    let proposal: &ViewedProposal = document.proposals.get(index).ok_or_else(|| {
        invalid(format!(
            "the document holds {} proposals and none at index {index}",
            document.proposals.len()
        ))
    })?;
    if let Some(refusal) = &proposal.lowering_refusal {
        return Err(invalid(format!(
            "proposal {index} cannot be lowered: {refusal}"
        )));
    }
    for input in &document.inputs {
        if matches!(input.provenance, InputProvenance::PreEventState { .. })
            && document.target.scope != SlotScope::EventScoped
        {
            return Err(invalid(format!(
                "input {:?} is read from the state before an event, which only an event-scoped slot may read; the target {:?} is not one",
                input.id, document.target.individual_parameter
            )));
        }
    }
    for label in &proposal.terms {
        let undefined = document.undefined.get(label).copied().unwrap_or(0);
        if undefined > 0 {
            return Err(invalid(format!(
                "proposal {index} holds term {label:?}, which has no value at {undefined} sampled contexts; the regression left them out, and the lowered slot would have no value there"
            )));
        }
    }
    let library = CompiledLibrary::of(&document.inputs, &document.library)?;
    let support: Vec<usize> = proposal
        .terms
        .iter()
        .map(|label| {
            library
                .terms
                .iter()
                .position(|t| &t.label == label)
                .ok_or_else(|| {
                    invalid(format!(
                        "proposal {index} names term {label:?}, which the document's library does not declare"
                    ))
                })
        })
        .collect::<Result<_>>()?;
    let prefix = &document.coefficient_prefix;
    let mut parameters = Vec::new();
    if let Some(id) = &proposal.constant_parameter {
        parameters.push(LoweredParameter {
            id: id.clone(),
            value: proposal.constant,
            role: "constant".into(),
            term: None,
            unit: "1".into(),
            held: false,
        });
    }
    for coefficient in &proposal.coefficients {
        parameters.push(LoweredParameter {
            id: coefficient.parameter.clone(),
            value: coefficient.value,
            role: "coefficient".into(),
            term: Some(coefficient.term.clone()),
            unit: "1".into(),
            held: false,
        });
    }
    // One shape parameter per distinct saturating function of an input the support reads.
    let mut shapes: Vec<(usize, Function, String)> = Vec::new();
    if shape == ShapeTreatment::Estimated {
        for &term in &support {
            for factor in &library.terms[term].factors {
                if let Function::Saturating(kappa) | Function::LogSaturating(kappa) =
                    factor.function
                {
                    if !shapes
                        .iter()
                        .any(|(i, f, _)| *i == factor.input && *f == factor.function)
                    {
                        let id = format!("{prefix}_K{}", shapes.len() + 1);
                        parameters.push(LoweredParameter {
                            id: id.clone(),
                            value: kappa,
                            role: "shape".into(),
                            term: Some(library.terms[term].label.clone()),
                            unit: "1".into(),
                            held: false,
                        });
                        shapes.push((factor.input, factor.function.clone(), id));
                    }
                }
            }
        }
    }
    // A typed input's reference, and its scale where a term of the support reads one.
    for (input, declaration) in document.inputs.iter().enumerate() {
        let Some(typed) = typed_reference(&document.inputs, prefix, input) else {
            continue;
        };
        let factors: Vec<&Factor> = support
            .iter()
            .flat_map(|&term| library.terms[term].factors.iter())
            .filter(|factor| factor.input == input)
            .collect();
        let Some(first) = factors.first() else {
            continue;
        };
        parameters.push(LoweredParameter {
            id: typed.reference,
            value: first.reference,
            role: "reference".into(),
            term: None,
            unit: declaration.unit.clone(),
            held: true,
        });
        if factors
            .iter()
            .any(|f| matches!(f.function, Function::Scaled | Function::Exp(_)))
        {
            parameters.push(LoweredParameter {
                id: typed.scale,
                value: first.scale,
                role: "scale".into(),
                term: None,
                unit: declaration.unit.clone(),
                held: true,
            });
        }
    }
    let shape_of = |factor: &Factor| match factor.function {
        Function::Saturating(_) | Function::LogSaturating(_) => shapes
            .iter()
            .find(|(i, f, _)| *i == factor.input && *f == factor.function)
            .map(|(_, _, id)| id.clone()),
        _ => None,
    };
    let coefficient_ids: Vec<String> = proposal
        .coefficients
        .iter()
        .map(|c| c.parameter.clone())
        .collect();
    let expression = slot_expression(
        &library,
        &document.inputs,
        document.target.chart,
        &support,
        proposal.constant_parameter.as_deref(),
        &coefficient_ids,
        &shape_of,
        &|input| typed_reference(&document.inputs, prefix, input),
    )?;
    Ok((expression, parameters))
}

/// A parameter a slot's new expression declares.
pub struct SlotParameter<'a> {
    pub id: &'a str,
    pub value: f64,
    pub unit: &'a str,
    pub domain: ParameterDomain,
}

fn walk(value: &serde_json::Value, visit: &mut dyn FnMut(&serde_json::Value)) {
    visit(value);
    match value {
        serde_json::Value::Array(items) => items.iter().for_each(|v| walk(v, visit)),
        serde_json::Value::Object(map) => map.values().for_each(|v| walk(v, visit)),
        _ => {}
    }
}

/// The operations that give `slot` a new expression in the package `source`: one
/// `add_parameter` per declared parameter, the slot's `set_expression`, and the removal of what
/// only the old expression read. A network the old expression called and nothing calls any
/// longer is removed with its weights, and so are an individual parameter the old expression
/// read that nothing names any longer and every population parameter it read that the new model
/// names nowhere; a parameter left declared and unread would have no information in a refit.
pub fn slot_operations(
    source: &[u8],
    slot: &str,
    expression: &Expression,
    parameters: &[SlotParameter],
) -> Result<Vec<TransformOperation>> {
    let serialization = |e: serde_json::Error| MantraError::Serialization(e.to_string());
    let mut document: serde_json::Value = serde_json::from_slice(source).map_err(serialization)?;
    let model = &mut document["scientific_model"];
    let position = model["individual_parameters"]
        .as_array()
        .and_then(|list| list.iter().position(|p| p["id"] == slot))
        .ok_or_else(|| {
            invalid(format!(
                "the target {slot:?} is not an individual parameter of the model"
            ))
        })?;
    let old = model["individual_parameters"][position]["expression"].take();
    model["individual_parameters"][position]["expression"] =
        serde_json::to_value(expression).map_err(serialization)?;

    // What the old expression read: population parameters and networks.
    let mut read: Vec<String> = Vec::new();
    let mut called: Vec<String> = Vec::new();
    walk(&old, &mut |node| {
        if node["op"] == "fixed" {
            read.extend(node["id"].as_str().map(String::from));
        }
        if node["op"] == "network" {
            called.extend(node["network"].as_str().map(String::from));
        }
    });
    // A network nothing calls any longer goes, and its weights become candidates.
    let mut still_called: Vec<String> = Vec::new();
    {
        let mut without = model.clone();
        without["networks"] = serde_json::Value::Null;
        walk(&without, &mut |node| {
            if node["op"] == "network" {
                still_called.extend(node["network"].as_str().map(String::from));
            }
        });
    }
    let mut removed_networks: Vec<usize> = Vec::new();
    if let Some(networks) = model["networks"].as_array() {
        for (index, network) in networks.iter().enumerate() {
            let id = network["id"].as_str().unwrap_or_default();
            if called.iter().any(|c| c == id) && !still_called.iter().any(|c| c == id) {
                removed_networks.push(index);
                walk(network, &mut |node| {
                    read.extend(node["parameter"].as_str().map(String::from));
                });
            }
        }
    }
    if let Some(networks) = model["networks"].as_array_mut() {
        for &index in removed_networks.iter().rev() {
            networks.remove(index);
        }
    }
    // An individual parameter the old expression read, and nothing names any longer, goes too
    // (an event-scoped driver no dose value reaches would not compile), and what it read becomes
    // a candidate in turn.
    let mut drivers: Vec<String> = Vec::new();
    walk(&old, &mut |node| {
        if node["op"] == "individual" {
            drivers.extend(node["id"].as_str().map(String::from));
        }
    });
    let mut removed_individuals: Vec<String> = Vec::new();
    while let Some(id) = drivers.pop() {
        let Some(position) = model["individual_parameters"]
            .as_array()
            .and_then(|list| list.iter().position(|p| p["id"] == id.as_str()))
        else {
            continue;
        };
        let mut without = model.clone();
        let entry = without["individual_parameters"]
            .as_array_mut()
            .expect("an array")
            .remove(position);
        let mut still_named = false;
        walk(&without, &mut |node| {
            still_named |= node.as_str() == Some(id.as_str());
        });
        if still_named || id == slot {
            continue;
        }
        walk(&entry["expression"], &mut |node| {
            if node["op"] == "fixed" {
                read.extend(node["id"].as_str().map(String::from));
            }
            if node["op"] == "individual" {
                drivers.extend(node["id"].as_str().map(String::from));
            }
        });
        *model = without;
        removed_individuals.push(id);
    }
    // A candidate is unread where no string of the new model names it outside its declaration.
    let declared: Vec<String> = model["parameters"]
        .as_array()
        .into_iter()
        .flatten()
        .filter_map(|p| p["id"].as_str().map(String::from))
        .collect();
    let mut named: std::collections::BTreeSet<String> = std::collections::BTreeSet::new();
    {
        let mut without = model.clone();
        without["parameters"] = serde_json::Value::Null;
        walk(&without, &mut |node| {
            named.extend(node.as_str().map(String::from));
        });
    }
    read.sort();
    read.dedup();
    let orphans = read
        .into_iter()
        .filter(|id| declared.contains(id) && !named.contains(id));

    let mut operations: Vec<TransformOperation> = parameters
        .iter()
        .map(|parameter| TransformOperation::AddParameter {
            id: parameter.id.to_string(),
            value: parameter.value,
            unit: parameter.unit.to_string(),
            domain: parameter.domain,
            role: ParameterRole::Structural,
        })
        .collect();
    operations.push(TransformOperation::SetExpression {
        individual: slot.to_string(),
        expression: expression.clone(),
    });
    if !removed_networks.is_empty() {
        operations.push(TransformOperation::JsonPatch {
            patch: removed_networks
                .iter()
                .rev()
                .map(|index| {
                    serde_json::json!({
                        "op": "remove",
                        "path": format!("/scientific_model/networks/{index}"),
                    })
                })
                .collect(),
        });
    }
    operations.extend(
        removed_individuals
            .into_iter()
            .map(|id| TransformOperation::RemoveIndividual { id }),
    );
    operations.extend(orphans.map(|id| TransformOperation::RemoveParameter { id }));
    Ok(operations)
}

/// The operations that lower proposal `index` into the package `source`.
pub fn operations(
    source: &[u8],
    document: &EffectProposal,
    index: usize,
    shape: ShapeTreatment,
) -> Result<(Vec<TransformOperation>, Expression, Vec<LoweredParameter>)> {
    operations_of(source, &document.into(), index, shape)
}

/// [`operations`] of a view.
pub fn operations_of(
    source: &[u8],
    document: &ProposalView,
    index: usize,
    shape: ShapeTreatment,
) -> Result<(Vec<TransformOperation>, Expression, Vec<LoweredParameter>)> {
    let (expression, parameters) = lowered_expression_of(document, index, shape)?;
    let declared: Vec<SlotParameter> = parameters
        .iter()
        .map(|parameter| SlotParameter {
            id: &parameter.id,
            value: parameter.value,
            unit: &parameter.unit,
            domain: if matches!(parameter.role.as_str(), "shape" | "scale")
                || (parameter.role == "reference" && parameter.value > 0.0)
            {
                ParameterDomain::Positive
            } else {
                ParameterDomain::Real
            },
        })
        .collect();
    let operations = slot_operations(
        source,
        &document.target.individual_parameter,
        &expression,
        &declared,
    )?;
    Ok((operations, expression, parameters))
}

/// The expression printed over `names` must parse back to the same graph.
fn round_trip(expression: &Expression, names: &Declarations) -> Result<String> {
    let text = expression_text::print(expression, names);
    let parsed = expression_text::parse(&text, names).map_err(|error| {
        invalid(format!(
            "the lowered expression `{text}` does not parse back: {error:?}"
        ))
    })?;
    if &parsed != expression {
        return Err(invalid(format!(
            "the lowered expression `{text}` parses back to a different graph; nothing is lowered lossily"
        )));
    }
    Ok(text)
}

/// Proposal `index` lowered into `source` (a model package's bytes): the new package, compiled.
pub fn lower(
    source: &[u8],
    document: &EffectProposal,
    index: usize,
    shape: ShapeTreatment,
) -> Result<Lowered> {
    lower_of(source, &document.into(), index, shape)
}

/// [`lower`] of a view.
pub fn lower_of(
    source: &[u8],
    document: &ProposalView,
    index: usize,
    shape: ShapeTreatment,
) -> Result<Lowered> {
    let (operations, expression, parameters) = operations_of(source, document, index, shape)?;
    let ids: Vec<String> = parameters.iter().map(|p| p.id.clone()).collect();
    let expression_text = round_trip(&expression, &declarations(&document.inputs, &ids))?;
    let transformed = apply_operations(source, &operations, Gate::Compile).map_err(|error| {
        invalid(format!(
            "proposal {index} does not lower into the model: {error:?}"
        ))
    })?;
    let semantic_hash = transformed.semantic_hash.clone().ok_or_else(|| {
        invalid("the lowered package compiled and carries no semantic hash".into())
    })?;
    Ok(Lowered {
        bytes: transformed.bytes,
        operations,
        diff: transformed.diff,
        semantic_hash,
        expression,
        expression_text,
        parameters,
    })
}
