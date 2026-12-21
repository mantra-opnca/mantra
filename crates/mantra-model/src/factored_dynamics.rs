//! A `generic_ode` plan's dynamics over the individual values they read (issue #434).
//!
//! The factored joint pass (`mantra-engine`'s `factored_joint`) runs a kernel over its individual
//! values as coordinates of their own and composes the subject's sum into the joint coordinate
//! once. A closed-form kernel takes a list of values; a `generic_ode` reads the plan's leaves,
//! through its derivatives' tape and its declared outputs, with every individual parameter's
//! definition inlined. Its factored dynamics is the same model with each individual parameter
//! the dynamics read defined as a leaf of its own, a synthetic parameter: compiled once per plan
//! body, it is the component's own execution (the tape, the affine proof, the backend, the event
//! loop and the read-out) with those leaves where the definitions were. Seeded at the individual
//! values, it gives the original plan's predictions: the same operations on the same numbers.
//!
//! A plan whose dynamics read the joint coordinate other than through individual parameters (a
//! population parameter, a random effect or a covariance cell read directly) has no such form,
//! and neither has one whose dynamics this rewrite does not reach (model events, clock switches,
//! a transit input, a component lowered from another kind, decision seeds, a network's lowered
//! definitions); [`build`] names why.

use std::collections::{BTreeMap, BTreeSet};

use mantra_types::SemanticId;

use crate::{
    evaluate_individual_forward, CompiledComponent, CompiledGenericOdeDosing, ExecutableModelPlan,
    Expression, ForwardValue, ParameterDomain, ParameterRole, PopulationParameter,
};

/// The prefix of a factored leaf's id; [`build`] refuses a model that already uses it.
const LEAF_PREFIX: &str = "__factored_individual::";

/// A `generic_ode` plan's dynamics with the individual parameters they read as leaves; see the
/// module documentation.
#[derive(Debug)]
pub struct FactoredDynamics {
    /// The rewritten model, compiled, with no subject bound.
    pub plan: ExecutableModelPlan,
    /// The individual parameters the dynamics read, in coordinate order.
    pub values: Vec<SemanticId>,
    /// The leaf of `plan`'s fixed map each of `values` is read from, in the same order.
    pub leaves: Vec<SemanticId>,
}

/// `plan`'s factored dynamics, or why it has none.
pub(crate) fn build(plan: &ExecutableModelPlan) -> std::result::Result<FactoredDynamics, String> {
    let CompiledComponent::GenericOde(ode) = &plan.kernel else {
        return Err("the kernel is not a generic_ode".into());
    };
    if ode.lowered_from.is_some() {
        return Err("the generic_ode is lowered from another component kind".into());
    }
    if !plan.spatial_fields.is_empty() {
        return Err("the generic_ode is lowered from a spatial field (issue #22)".into());
    }
    if matches!(ode.dosing, CompiledGenericOdeDosing::Transit { .. }) {
        return Err("a transit input reads its rate and bioavailability from the plan".into());
    }
    if !ode.clock_switches.is_empty() || !plan.model_events.rules.is_empty() {
        return Err("model events or clock switches act on the dynamics".into());
    }
    if plan.decision_seeds.is_some() {
        return Err("decision seeds widen the plan's leaves".into());
    }
    // What the dynamics read: the derivatives and every output an endpoint observes.
    let parameters: BTreeSet<&str> = plan
        .model
        .parameters
        .iter()
        .map(|parameter| parameter.id.0.as_str())
        .collect();
    let mut values = BTreeSet::new();
    let outputs = plan
        .endpoints
        .iter()
        .filter_map(|endpoint| endpoint.output)
        .map(|index| &plan.outputs[index].expression);
    for expression in ode.derivatives.iter().chain(outputs) {
        let json = serde_json::to_value(expression)
            .map_err(|error| format!("a derivative does not serialize: {error}"))?;
        reads(&json, &parameters, &mut values)?;
    }
    let values: Vec<SemanticId> = values.into_iter().collect();
    if values.is_empty() {
        return Err("the dynamics read no individual parameter".into());
    }
    let mut model = plan.model.clone();
    if model
        .parameters
        .iter()
        .any(|parameter| parameter.id.0.starts_with(LEAF_PREFIX))
    {
        return Err(format!(
            "a parameter id already starts with `{LEAF_PREFIX}`"
        ));
    }
    // Each leaf's stored value is its individual parameter's value at the typical subject, only
    // so that compilation's self-check evaluates the dynamics where they are defined; a run seeds
    // every leaf.
    let typical = typical_values(plan, &values);
    let mut leaves = Vec::with_capacity(values.len());
    for (id, value) in values.iter().zip(typical) {
        let leaf = SemanticId(format!("{LEAF_PREFIX}{}", id.0));
        let Some(definition) = model
            .individual_parameters
            .iter_mut()
            .find(|parameter| parameter.id == *id)
        else {
            return Err(format!(
                "the dynamics read `{}`, which is not an individual parameter the model declares",
                id.0
            ));
        };
        definition.expression = Expression::Fixed { id: leaf.clone() };
        model.parameters.push(PopulationParameter {
            id: leaf.clone(),
            value,
            unit: definition.unit.clone(),
            domain: ParameterDomain::Real,
            role: ParameterRole::Structural,
        });
        leaves.push(leaf);
    }
    let factored = model
        .compile()
        .map_err(|error| format!("the rewritten model does not compile: {error}"))?;
    let CompiledComponent::GenericOde(rewritten) = &factored.kernel else {
        return Err("the rewritten model compiles to another kernel".into());
    };
    if rewritten.backend != ode.backend {
        return Err(format!(
            "the rewritten model executes on the {} backend, the plan on the {}",
            rewritten.backend.name(),
            ode.backend.name()
        ));
    }
    Ok(FactoredDynamics {
        plan: factored,
        values,
        leaves,
    })
}

/// Every individual parameter `json` reads, into `values`; an error where it reads a population
/// parameter, a random effect or a covariance cell directly.
fn reads(
    json: &serde_json::Value,
    parameters: &BTreeSet<&str>,
    values: &mut BTreeSet<SemanticId>,
) -> std::result::Result<(), String> {
    match json {
        serde_json::Value::Object(map) => {
            let id = map.get("id").and_then(serde_json::Value::as_str);
            match (map.get("op").and_then(serde_json::Value::as_str), id) {
                (Some("individual"), Some(id)) => {
                    values.insert(SemanticId(id.to_owned()));
                }
                (Some("fixed"), Some(id)) if parameters.contains(id) => {
                    return Err(format!("the dynamics read the parameter `{id}` directly"));
                }
                (Some(op @ ("random_effect" | "omega" | "sigma")), _) => {
                    return Err(format!("the dynamics read a `{op}` leaf directly"));
                }
                _ => {}
            }
            map.values()
                .try_for_each(|child| reads(child, parameters, values))
        }
        serde_json::Value::Array(items) => items
            .iter()
            .try_for_each(|child| reads(child, parameters, values)),
        _ => Ok(()),
    }
}

/// Each of `values` at the typical subject (every random effect at zero), or `1` where it does
/// not evaluate to a finite number there.
fn typical_values(plan: &ExecutableModelPlan, values: &[SemanticId]) -> Vec<f64> {
    let (fixed, random) = plan.seed_value(&vec![0.0; plan.eta_ids.len()], None, None, None, &[]);
    let state = BTreeMap::new();
    let mut cache = BTreeMap::new();
    values
        .iter()
        .map(|id| {
            evaluate_individual_forward::<ForwardValue>(
                id,
                &plan.individual_parameter_definitions,
                &fixed,
                &random,
                &state,
                &mut cache,
                &mut BTreeSet::new(),
            )
            .ok()
            .map(|value| value.value)
            .filter(|value| value.is_finite())
            .unwrap_or(1.0)
        })
        .collect()
}
