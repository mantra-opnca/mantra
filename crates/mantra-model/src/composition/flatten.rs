//! Flattening a composition into one ordinary model package (issue #34).
//!
//! Each child is checked against its pinned semantic hash, lowered to a `generic_ode`
//! (`lower`), and namespaced (`rename`). A link replaces every read of the target child's input
//! covariate with the source child's output expression, resolved through any links that output
//! itself reads; a chain of links with no state between them that returns to where it started is
//! an algebraic loop and is refused, while a cycle that passes through a state (an output that
//! depends on a state the target's derivatives drive) is feedback, allowed and recorded. The
//! children's states, derivatives, endpoints and parameters are concatenated, their random
//! effects are one block whose `structure` keeps each child (or joint block) its own group, and
//! the dose owner's route is the composite's. The result is compiled before it is returned, so a
//! flattening that does not describe a model is an error here, never later.

use std::collections::{BTreeMap, BTreeSet};

use mantra_types::unit_definitions::ResolvedUnitDefinitions;
use mantra_types::units::UnitSignature;
use mantra_types::{MantraError, Result, SemanticId, Unit};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

use super::document::{
    LinkConversion, LinkScale, ModelComposition, PortReference, ProcessingNode,
    PROCESSING_NAMESPACE,
};
use super::lower::{lower_package_except, LoweringRecord};
use super::rename::{
    inline_individuals, reads, rename_declaration, rename_expression, substitute_covariates, Namer,
};
use crate::clocks::{ResetCompartments, TimeAnchor};
use crate::processed_values::{
    Availability, BeforeAvailable, ProcessedSource, ProcessedValue, ProcessedWindow, ReferenceDose,
};
use crate::routes::{CompartmentRouteDeclaration, GenericOdeExtravascularRoute};
use crate::{
    likelihood_residual_parameter_ids, CovarianceReplicationGroup, CovarianceStructure,
    CovariateDeclaration, DoseValueSource, DoseValueSources, Endpoint, Expression,
    GenericOdeDosing, IndividualParameter, InitialValueSource, InputPort, ModelInterface,
    ModelPackage, OutputPort, PopulationParameter, PredictionSource, RandomEffectBlock,
    ScientificModel, StructuralComponent, TransitShape, MODEL_PACKAGE_SCHEMA,
};

pub const COMPOSITION_RECORD_SCHEMA: &str = "mantra.composition-record/v1alpha2";

/// What flattening a composition did, beside the flattened package: enough to map every id back
/// to the child it came from and to see each decision the flattening made.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct CompositionRecord {
    pub schema_version: String,
    pub composition: SemanticId,
    pub composition_hash: String,
    pub flattened_hash: String,
    pub children: Vec<ChildRecord>,
    pub links: Vec<LinkRecord>,
    /// The child that receives the doses; every other child's dose route is dropped.
    pub dose_owner: String,
    /// Children that no link enters or leaves.
    pub disconnected: Vec<String>,
    /// Cycles of children through links: feedback through a state, which is allowed.
    pub feedback: Vec<Vec<String>>,
    /// Every processing node, as the flattened model carries it (issues #34 and #317).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub processing: Vec<ProcessingRecord>,
}

/// One processing node as flattening wrote it: what it reads, what it computes and when a reader
/// has it, with every unit resolved.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ProcessingRecord {
    /// Its id in the flattened model (`processing.AUC`): a state for a `v1alpha1` `integral`, a
    /// processed value for a `processed` node.
    pub id: String,
    pub kind: String,
    pub from: PortReference,
    /// The unit the source output declares.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub source_unit: Option<Unit>,
    pub unit: Unit,
    /// What the value is, in words: a cumulative integral from the state start, or the metric
    /// over its window.
    pub meaning: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub metric: Option<crate::metric_contract::MetricKind>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub window: Option<crate::processed_values::ProcessedWindow>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub availability: Option<crate::processed_values::Availability>,
    /// The inputs that read it.
    pub consumers: Vec<PortReference>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ChildRecord {
    pub namespace: String,
    pub semantic_hash: String,
    pub lowering: LoweringRecord,
    /// Every id of the child, by its own name, with its name in the flattened model.
    pub ids: BTreeMap<String, String>,
    /// Individual parameters that read a state once a link fed them, written into the
    /// right-hand sides and outputs that used them rather than kept as parameters.
    pub inlined_individual_parameters: Vec<String>,
    /// Whether the child's own dose route was dropped (it is not the dose owner).
    pub dosing_dropped: bool,
    /// Data-binding profiles the child carried; a flattened package carries none.
    pub data_bindings_dropped: usize,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct LinkRecord {
    pub from: PortReference,
    pub to: PortReference,
    /// The covariate the target child read, now replaced by the signal. Its unit was checked
    /// against the output's by the unit engine: a link that could not be is refused.
    pub covariate: SemanticId,
}

/// A flattened composition and its record.
#[derive(Debug, Clone)]
pub struct FlattenedComposition {
    pub package: ModelPackage,
    pub record: CompositionRecord,
}

fn error(message: String) -> MantraError {
    MantraError::Validation(message)
}

fn refuse(namespace: &str, what: &str) -> MantraError {
    MantraError::Unsupported(format!(
        "child {namespace} declares {what}, which a composition does not yet carry (issue #34)"
    ))
}

const REFUSED_LIKELIHOODS: [&str; 6] = [
    "mixed_likelihood",
    "hidden_markov_likelihood",
    "aggregate_likelihood",
    "observed_lag_likelihood",
    "mbma_truncated_summary",
    "mbma_order_statistic_summary",
];

/// What a composed child may not declare yet, refused by name before anything is renamed.
pub(crate) fn check_supported(namespace: &str, model: &ScientificModel) -> Result<()> {
    if !model.random_effect_transforms.is_empty() {
        return Err(refuse(namespace, "random_effect_transforms"));
    }
    if !model.bounded_variability.is_empty() {
        return Err(refuse(namespace, "bounded_variability"));
    }
    if !model.residual_effects.is_empty() {
        return Err(refuse(namespace, "residual_effects"));
    }
    if !model.iov_lumped.is_empty() {
        return Err(refuse(namespace, "iov_lumped"));
    }
    if !model.parameter_relations.is_empty() {
        return Err(refuse(namespace, "parameter_relations"));
    }
    if !model.model_events.is_empty() {
        return Err(refuse(namespace, "model_events (issue #194)"));
    }
    if !model.hidden_markov_chains.is_empty() {
        return Err(refuse(namespace, "hidden_markov_chains (issue #386)"));
    }
    if !model.networks.is_empty() {
        return Err(refuse(namespace, "networks (issue #56)"));
    }
    if !model.spatial_fields.is_empty() {
        return Err(refuse(namespace, "spatial_fields (issue #22)"));
    }
    if model.population_mixture.is_some() {
        return Err(refuse(namespace, "a population mixture"));
    }
    if model.gauss_hermite_cohort.is_some() {
        return Err(refuse(namespace, "a gauss_hermite_cohort"));
    }
    if model.frem.is_some() {
        return Err(refuse(namespace, "a frem section"));
    }
    if model.random_effects.len() != 1 || !model.random_effects[0].level.is_subject() {
        return Err(refuse(
            namespace,
            "a random-effect block other than one subject-level block",
        ));
    }
    for endpoint in &model.endpoints {
        let kind = serde_json::to_value(&endpoint.likelihood)
            .ok()
            .and_then(|v| v.get("kind").and_then(|k| k.as_str()).map(String::from))
            .unwrap_or_default();
        if REFUSED_LIKELIHOODS.contains(&kind.as_str()) {
            return Err(refuse(namespace, &format!("a {kind} likelihood")));
        }
    }
    Ok(())
}

/// One child after lowering and renaming.
struct Child {
    namespace: String,
    hash: String,
    lowering: LoweringRecord,
    ids: BTreeMap<String, String>,
    parameters: Vec<PopulationParameter>,
    block: RandomEffectBlock,
    individuals: Vec<IndividualParameter>,
    compartments: Vec<SemanticId>,
    derivatives: Vec<Expression>,
    dosing: GenericOdeDosing,
    initial_state: BTreeMap<SemanticId, InitialValueSource>,
    state_units: BTreeMap<SemanticId, Unit>,
    endpoints: Vec<Endpoint>,
    inputs: Vec<InputPort>,
    outputs: Vec<OutputPort>,
    covariates: Vec<CovariateDeclaration>,
    dose_values: Option<DoseValueSources>,
    capability_requirements: Vec<String>,
    data_bindings: usize,
    inlined: Vec<String>,
    /// The child's own processed values (a previously flattened composition's), renamed.
    processed: Vec<ProcessedValue>,
}

/// A child's processed value under its namespace: its id, its source and any compartment a reset
/// anchor names; data names (dose tags, series) keep theirs.
fn rename_processed(value: &ProcessedValue, namer: &Namer) -> Result<ProcessedValue> {
    let rename_anchor = |anchor: &mut TimeAnchor| {
        if let TimeAnchor::Reset {
            compartments: ResetCompartments::Named(named),
        } = anchor
        {
            for id in named.iter_mut() {
                *id = namer.qualified(id);
            }
        }
    };
    let mut renamed = value.clone();
    renamed.id = namer.qualified(&value.id);
    renamed.source.expression = rename_expression(&value.source.expression, namer)?;
    renamed.source.label = Some(format!(
        "{}.{}",
        namer.namespace,
        value.source.label.as_deref().unwrap_or(&value.id.0)
    ));
    match &mut renamed.window {
        ProcessedWindow::Anchored { anchor, .. }
        | ProcessedWindow::AnchorInterval { anchor, .. } => rename_anchor(anchor),
        ProcessedWindow::Literal { .. } | ProcessedWindow::RegimenCycle { .. } => {}
    }
    if let Availability::Reference { regimen } = &mut renamed.availability {
        for dose in &mut regimen.cycle {
            if let ReferenceDose::FromDose { anchor, .. } = dose {
                rename_anchor(anchor);
            }
        }
    }
    Ok(renamed)
}

fn rename_dose_values(values: &DoseValueSources, namer: &Namer) -> Result<DoseValueSources> {
    let source = |source: &Option<DoseValueSource>| -> Result<Option<DoseValueSource>> {
        Ok(match source {
            Some(DoseValueSource::Individual { id }) => Some(DoseValueSource::Individual {
                id: namer.value_reference(id)?,
            }),
            other => other.clone(),
        })
    };
    Ok(DoseValueSources {
        amount: source(&values.amount)?,
        rate: source(&values.rate)?,
        duration: source(&values.duration)?,
        lag: source(&values.lag)?,
        bioavailability: source(&values.bioavailability)?,
        lag_spread: values.lag_spread.clone(),
    })
}

fn rename_dosing(dosing: &GenericOdeDosing, namer: &Namer) -> Result<GenericOdeDosing> {
    let compartment = |id: &SemanticId| namer.qualified(id);
    let shape = |n: &TransitShape| -> Result<TransitShape> {
        Ok(match n {
            TransitShape::Parameter(id) => TransitShape::Parameter(namer.value_reference(id)?),
            fixed => fixed.clone(),
        })
    };
    let optional =
        |id: &Option<SemanticId>| id.as_ref().map(|id| namer.value_reference(id)).transpose();
    let values = |values: &Option<DoseValueSources>| {
        values
            .as_ref()
            .map(|v| rename_dose_values(v, namer))
            .transpose()
    };
    Ok(match dosing {
        GenericOdeDosing::Direct { dose_compartment } => GenericOdeDosing::Direct {
            dose_compartment: compartment(dose_compartment),
        },
        GenericOdeDosing::Transit {
            target_compartment,
            rate,
            n,
            bioavailability,
        } => GenericOdeDosing::Transit {
            target_compartment: compartment(target_compartment),
            rate: namer.value_reference(rate)?,
            n: shape(n)?,
            bioavailability: optional(bioavailability)?,
        },
        GenericOdeDosing::Routes { iv, extravascular } => GenericOdeDosing::Routes {
            iv: iv
                .as_ref()
                .map(|route| -> Result<CompartmentRouteDeclaration> {
                    Ok(CompartmentRouteDeclaration {
                        compartment: compartment(&route.compartment),
                        dose_values: values(&route.dose_values)?,
                        shapes: route.shapes,
                    })
                })
                .transpose()?,
            extravascular: extravascular
                .as_ref()
                .map(|route| -> Result<GenericOdeExtravascularRoute> {
                    Ok(match route {
                        GenericOdeExtravascularRoute::Direct {
                            compartment: id,
                            dose_values,
                            shapes,
                        } => GenericOdeExtravascularRoute::Direct {
                            compartment: compartment(id),
                            dose_values: values(dose_values)?,
                            shapes: *shapes,
                        },
                        GenericOdeExtravascularRoute::Transit {
                            target_compartment,
                            rate,
                            n,
                            bioavailability,
                        } => GenericOdeExtravascularRoute::Transit {
                            target_compartment: compartment(target_compartment),
                            rate: namer.value_reference(rate)?,
                            n: shape(n)?,
                            bioavailability: optional(bioavailability)?,
                        },
                    })
                })
                .transpose()?,
        },
    })
}

fn dosing_has_dose_values(dosing: &GenericOdeDosing) -> bool {
    match dosing {
        GenericOdeDosing::Routes { iv, extravascular } => {
            iv.as_ref().is_some_and(|route| route.dose_values.is_some())
                || matches!(
                    extravascular,
                    Some(GenericOdeExtravascularRoute::Direct {
                        dose_values: Some(_),
                        ..
                    })
                )
        }
        _ => false,
    }
}

fn prepare_child(
    namespace: &str,
    package: &ModelPackage,
    composition: &ModelComposition,
) -> Result<Child> {
    let hash = package.semantic_hash()?;
    check_supported(namespace, &package.scientific_model)?;
    let linked_ports: BTreeSet<&SemanticId> = composition
        .links
        .iter()
        .filter(|link| link.to.child == namespace)
        .map(|link| &link.to.port)
        .collect();
    let linked: BTreeSet<SemanticId> = package
        .scientific_model
        .interface
        .iter()
        .flat_map(|interface| interface.inputs.iter())
        .filter(|port| linked_ports.contains(&port.id))
        .map(|port| port.covariate.clone())
        .collect();
    let lowered = lower_package_except(package, &linked)?;
    let model = &lowered.package.scientific_model;
    let StructuralComponent::GenericOde {
        compartments,
        derivatives,
        dosing,
        initial_state,
        state_units,
        reactions,
        assignments,
        algebraic,
        process_noise,
        ..
    } = &model.components[0]
    else {
        return Err(error(format!(
            "child {namespace} did not lower to a generic_ode"
        )));
    };
    if !algebraic.is_empty() {
        return Err(error(format!(
            "child {namespace} declares algebraic variables; a composition does not carry them \
             in the index-1 DAE slice (issue #22): compose the child's model without them"
        )));
    }
    // Issue #22: a child's Wiener drivers and diffusion are not carried through the flattening;
    // dropping them would compose a deterministic model in the stochastic one's place.
    if process_noise.is_some() {
        return Err(error(format!(
            "child {namespace} declares process_noise; a composition does not carry process \
             noise (issue #22, slice 1), and composing without it would change the model"
        )));
    }
    if !reactions.is_empty() {
        return Err(error(format!(
            "child {namespace} declares reactions; a composition does not carry a reaction \
             declaration, whose proof against the derivatives a link's input terms would break \
             (issue #329): compose the child's model without its reactions"
        )));
    }
    if !assignments.is_empty() {
        return Err(error(format!(
            "child {namespace} declares state assignments; a composition does not carry them \
             (issue #329): declare the assignment on the composed model"
        )));
    }
    if crate::delays::declares_delays(model) {
        return Err(error(format!(
            "child {namespace} reads a delayed state or declares a state history; a composition \
             does not carry delays (issue #22, DDE slice 1): a link's input would enter the \
             delayed dynamics with no history of its own"
        )));
    }
    let shared: BTreeMap<SemanticId, SemanticId> = composition
        .shared_parameters
        .iter()
        .flat_map(|shared| {
            shared
                .members
                .iter()
                .filter(|member| member.child == namespace)
                .map(|member| (member.parameter.clone(), shared.id.clone()))
        })
        .collect();
    let namer = Namer {
        namespace: namespace.to_string(),
        shared: shared.clone(),
        parameters: model.parameters.iter().map(|p| p.id.clone()).collect(),
        individuals: model
            .individual_parameters
            .iter()
            .map(|p| p.id.clone())
            .collect(),
    };
    for id in shared.keys() {
        if !namer.parameters.contains(id) {
            return Err(error(format!(
                "the composition shares parameter {} of child {namespace}, which declares no such \
                 parameter",
                id.0
            )));
        }
    }
    let mut ids = BTreeMap::new();
    let mut record = |from: &SemanticId, to: &SemanticId| {
        ids.insert(from.0.clone(), to.0.clone());
    };
    let parameters: Vec<PopulationParameter> = model
        .parameters
        .iter()
        .map(|p| {
            let id = namer.parameter(&p.id);
            record(&p.id, &id);
            PopulationParameter { id, ..p.clone() }
        })
        .collect();
    let source = &model.random_effects[0];
    let block = RandomEffectBlock {
        id: namer.qualified(&source.id),
        effects: source.effects.iter().map(|e| namer.qualified(e)).collect(),
        covariance: if source.covariance.is_empty() {
            source
                .covariance_cholesky
                .as_ref()
                .map(|lower| crate::covariance_from_lower(lower))
                .unwrap_or_default()
        } else {
            source.covariance.clone()
        },
        covariance_cholesky: source.covariance_cholesky.clone(),
        level: source.level.clone(),
        same: source
            .same
            .iter()
            .map(|group| CovarianceReplicationGroup {
                source: group.source.iter().map(|e| namer.qualified(e)).collect(),
                replicas: group
                    .replicas
                    .iter()
                    .map(|replica| replica.iter().map(|e| namer.qualified(e)).collect())
                    .collect(),
            })
            .collect(),
        structure: source.structure.as_ref().map(|structure| {
            let CovarianceStructure::BlockDiagonal { blocks } = structure;
            CovarianceStructure::BlockDiagonal {
                blocks: blocks
                    .iter()
                    .map(|group| group.iter().map(|e| namer.qualified(e)).collect())
                    .collect(),
            }
        }),
    };
    record(&source.id, &block.id);
    for effect in &source.effects {
        record(effect, &namer.qualified(effect));
    }
    let individuals = model
        .individual_parameters
        .iter()
        .map(|p| {
            record(&p.id, &namer.qualified(&p.id));
            Ok(IndividualParameter {
                id: namer.qualified(&p.id),
                unit: p.unit.clone(),
                expression: rename_expression(&p.expression, &namer)?,
            })
        })
        .collect::<Result<Vec<_>>>()?;
    for compartment in compartments {
        record(compartment, &namer.qualified(compartment));
    }
    let endpoints = model
        .endpoints
        .iter()
        .map(|endpoint| {
            let likelihood = rename_declaration(&endpoint.likelihood, &namer)?;
            let expected: BTreeSet<SemanticId> =
                likelihood_residual_parameter_ids(&endpoint.likelihood)
                    .iter()
                    .map(|id| namer.parameter(id))
                    .collect();
            let renamed: BTreeSet<SemanticId> = likelihood_residual_parameter_ids(&likelihood)
                .into_iter()
                .collect();
            if expected != renamed {
                return Err(error(format!(
                    "child {namespace} endpoint {}: its likelihood's residual parameters did not \
                     rename consistently",
                    endpoint.id.0
                )));
            }
            let id = namer.qualified(&endpoint.id);
            record(&endpoint.id, &id);
            Ok(Endpoint {
                id,
                component: composition.id.clone(),
                prediction: match &endpoint.prediction {
                    PredictionSource::Compartment { id } => PredictionSource::Compartment {
                        id: namer.qualified(id),
                    },
                    PredictionSource::Output { id } => PredictionSource::Output {
                        id: namer.qualified(id),
                    },
                    PredictionSource::CentralConcentration => {
                        return Err(error(format!(
                            "child {namespace} endpoint {} still reads central_concentration",
                            endpoint.id.0
                        )))
                    }
                },
                likelihood,
                unit: endpoint.unit.clone(),
            })
        })
        .collect::<Result<Vec<_>>>()?;
    let interface = model.interface.clone().unwrap_or_default();
    let inputs = interface
        .inputs
        .iter()
        .map(|port| {
            record(&port.id, &namer.qualified(&port.id));
            InputPort {
                id: namer.qualified(&port.id),
                ..port.clone()
            }
        })
        .collect();
    let outputs = interface
        .outputs
        .iter()
        .map(|port| {
            record(&port.id, &namer.qualified(&port.id));
            Ok(OutputPort {
                id: namer.qualified(&port.id),
                unit: port.unit.clone(),
                expression: rename_expression(&port.expression, &namer)?,
            })
        })
        .collect::<Result<Vec<_>>>()?;
    Ok(Child {
        namespace: namespace.to_string(),
        hash,
        lowering: lowered.record,
        ids,
        parameters,
        block,
        individuals,
        compartments: compartments.iter().map(|c| namer.qualified(c)).collect(),
        derivatives: derivatives
            .iter()
            .map(|d| rename_expression(d, &namer))
            .collect::<Result<_>>()?,
        dosing: rename_dosing(dosing, &namer)?,
        initial_state: initial_state
            .iter()
            .map(|(compartment, source)| {
                Ok((
                    namer.qualified(compartment),
                    match source {
                        InitialValueSource::Individual { id } => InitialValueSource::Individual {
                            id: namer.value_reference(id)?,
                        },
                        literal => literal.clone(),
                    },
                ))
            })
            .collect::<Result<_>>()?,
        state_units: state_units
            .iter()
            .map(|(compartment, unit)| (namer.qualified(compartment), unit.clone()))
            .collect(),
        endpoints,
        inputs,
        outputs,
        covariates: model.covariates.clone(),
        dose_values: model
            .dose_values
            .as_ref()
            .map(|values| rename_dose_values(values, &namer))
            .transpose()?,
        capability_requirements: lowered.package.capability_requirements.clone(),
        data_bindings: package.data_bindings.len(),
        inlined: Vec::new(),
        processed: model
            .processed_values
            .iter()
            .map(|value| rename_processed(value, &namer))
            .collect::<Result<_>>()?,
    })
}

/// Two units are one where the unit engine gives them the same dimension and scale, whatever
/// their spelling (`mg/L` and `ug/mL`).
fn same_unit(a: &UnitSignature, b: &UnitSignature) -> bool {
    a.agrees(b, 1e-12)
}

fn signature(
    definitions: &ResolvedUnitDefinitions,
    unit: &Unit,
    label: &str,
) -> Result<UnitSignature> {
    definitions
        .signature(&unit.symbol)
        .map_err(|e| error(format!("{label}: {e}")))
}

/// The unit definitions a composition's units are read under (issue #240): its own and every
/// child's, merged in the order the children are declared; one substance or equivalence declared
/// differently by two of them is refused by name.
fn composition_definitions(
    composition: &ModelComposition,
    packages: &BTreeMap<String, ModelPackage>,
) -> Result<ResolvedUnitDefinitions> {
    let mut merged =
        ResolvedUnitDefinitions::from_optional(composition.unit_definitions.as_deref())
            .map_err(|e| error(format!("the composition's unit definitions: {e}")))?;
    for reference in &composition.children {
        let child = ResolvedUnitDefinitions::from_optional(
            packages[&reference.namespace]
                .scientific_model
                .unit_definitions
                .as_ref(),
        )
        .map_err(|e| {
            error(format!(
                "child {}'s unit definitions: {e}",
                reference.namespace
            ))
        })?;
        merged = merged.merge(&child).map_err(|e| {
            error(format!(
                "child {}'s unit definitions disagree with the others in scope: {e}",
                reference.namespace
            ))
        })?;
    }
    Ok(merged)
}

/// The unit check of one link, through the unit engine. The source's unit must be the input's,
/// or the link's scale must be the conversion between them: the quantity `value unit` is exactly
/// one (`1000 ug/mg`) and the source's unit times the scale's is the input's. A linked output
/// declares its unit; without one the link could not be checked.
fn check_link_units(
    definitions: &ResolvedUnitDefinitions,
    source: Option<&Unit>,
    scale: Option<&LinkScale>,
    conversion: Option<&LinkConversion>,
    target: &Unit,
    label: &str,
) -> Result<()> {
    let source = source.ok_or_else(|| {
        error(format!(
            "{label}: the output declares no unit, so the link cannot be unit-checked; declare \
             the output port's unit"
        ))
    })?;
    let from = signature(definitions, source, label)?;
    let to = signature(definitions, target, label)?;
    let hint = || match definitions.conversion(&source.symbol, &target.symbol) {
        Ok(found) => format!(
            "; from {} to {} the factor is {}",
            source.symbol, target.symbol, found.factor
        ),
        Err(_) => String::new(),
    };
    let arrives = match (scale, conversion) {
        (None, None) => from.clone(),
        (_, Some(conversion)) => {
            // The declared factor exists, and the signal arrives in `source * to / from`.
            definitions
                .conversion(&conversion.from.symbol, &conversion.to.symbol)
                .map_err(|e| error(format!("{label}: {e}")))?;
            let per = signature(definitions, &conversion.to, label)?
                .div(&signature(definitions, &conversion.from, label)?)
                .map_err(|e| error(format!("{label}: {e}")))?;
            from.mul(&per).map_err(|e| error(format!("{label}: {e}")))?
        }
        (Some(scale), None) => {
            let unit = signature(definitions, &scale.unit, label)?;
            let quantity = scale.value * unit.scale();
            if !unit.is_dimensionless() || (quantity - 1.0).abs() > 1e-12 {
                return Err(error(format!(
                    "{label}: the scale {} {} is not a unit conversion, which is exactly one \
                     (`1000 ug/mg`){}",
                    scale.value,
                    scale.unit.symbol,
                    hint()
                )));
            }
            from.mul(&unit)
                .map_err(|e| error(format!("{label}: {e}")))?
        }
    };
    if !same_unit(&arrives, &to) {
        return Err(error(format!(
            "{label}: the signal arrives in a unit that is not the input's ({} against {}); give \
             the link a scale or a conversion{}",
            source.symbol,
            target.symbol,
            hint()
        )));
    }
    Ok(())
}

/// The unit check of an integral: its unit is its source's times a time. Which time unit is the
/// events' to say; the flattened model gives the state this unit, so the model/data boundary
/// compares the time unit it implies with theirs wherever the source's unit is known.
fn check_integral_unit(
    definitions: &ResolvedUnitDefinitions,
    label: &str,
    source: Option<&Unit>,
    unit: &Unit,
) -> Result<()> {
    let source = source.ok_or_else(|| {
        error(format!(
            "{label}: the output declares no unit, so the integral cannot be unit-checked; \
             declare the output port's unit"
        ))
    })?;
    let per = signature(definitions, unit, label)?
        .div(&signature(definitions, source, label)?)
        .map_err(|e| error(format!("{label}: {e}")))?;
    let time = signature(definitions, &Unit { symbol: "s".into() }, label)?;
    if !per.is_commensurable(&time) {
        return Err(error(format!(
            "{label}: declared in {}, which is not its source's unit ({}) times a time",
            unit.symbol, source.symbol
        )));
    }
    Ok(())
}

/// Flattens `composition` over `packages` (by namespace) into one model package.
pub fn flatten(
    composition: &ModelComposition,
    packages: &BTreeMap<String, ModelPackage>,
) -> Result<FlattenedComposition> {
    composition.validate()?;
    let declared: BTreeSet<&String> = composition.children.iter().map(|c| &c.namespace).collect();
    let supplied: BTreeSet<&String> = packages.keys().collect();
    if declared != supplied {
        return Err(error(format!(
            "the composition declares children {declared:?} but packages were supplied for \
             {supplied:?}"
        )));
    }
    let mut children = Vec::with_capacity(composition.children.len());
    for reference in &composition.children {
        let package = &packages[&reference.namespace];
        let hash = package.semantic_hash()?;
        if hash != reference.semantic_hash {
            return Err(error(format!(
                "child {} is pinned to semantic hash {} but the package supplied has {hash}",
                reference.namespace, reference.semantic_hash
            )));
        }
        children.push(prepare_child(&reference.namespace, package, composition)?);
    }
    let unit_definitions = composition_definitions(composition, packages)?;
    let index: BTreeMap<String, usize> = children
        .iter()
        .enumerate()
        .map(|(i, c)| (c.namespace.clone(), i))
        .collect();

    // A processed node's own unit first: it says more than a link's mismatch would.
    for node in &composition.processing {
        if let ProcessingNode::Processed {
            id,
            from,
            metric,
            unit,
            ..
        } = node
        {
            let port = SemanticId(format!("{}.{}", from.child, from.port.0));
            if let Some(source) = children[index[&from.child]]
                .outputs
                .iter()
                .find(|o| o.id == port)
                .and_then(|o| o.unit.as_ref())
            {
                crate::processed_values::check_unit(
                    &format!(
                        "processing node {} (of {}.{})",
                        id.0, from.child, from.port.0
                    ),
                    metric,
                    source,
                    unit,
                    &unit_definitions,
                )?;
            }
        }
    }

    // Links: one per input at most, between ports that exist, with agreeing units.
    let qualified = |port: &PortReference| SemanticId(format!("{}.{}", port.child, port.port.0));
    let mut incoming: BTreeMap<(usize, SemanticId), (PortReference, Option<Expression>)> =
        BTreeMap::new();
    let mut link_records = Vec::new();
    let processing_units: BTreeMap<SemanticId, Unit> = composition
        .processing
        .iter()
        .map(|node| (node.id().clone(), node.unit().clone()))
        .collect();
    for link in &composition.links {
        let target = &children[index[&link.to.child]];
        let source_unit = if link.from.child == PROCESSING_NAMESPACE {
            processing_units.get(&link.from.port).cloned()
        } else {
            let source = &children[index[&link.from.child]];
            source
                .outputs
                .iter()
                .find(|o| o.id == qualified(&link.from))
                .ok_or_else(|| {
                    error(format!(
                        "a link reads output {}.{}, which child {} does not declare",
                        link.from.child, link.from.port.0, link.from.child
                    ))
                })?
                .unit
                .clone()
        };
        let input = target
            .inputs
            .iter()
            .find(|i| i.id == qualified(&link.to))
            .ok_or_else(|| {
                error(format!(
                    "a link feeds input {}.{}, which child {} does not declare",
                    link.to.child, link.to.port.0, link.to.child
                ))
            })?;
        let label = format!(
            "the link {}.{} -> {}.{}",
            link.from.child, link.from.port.0, link.to.child, link.to.port.0
        );
        check_link_units(
            &unit_definitions,
            source_unit.as_ref(),
            link.scale.as_ref(),
            link.conversion.as_ref(),
            &input.unit,
            &label,
        )?;
        let key = (index[&link.to.child], input.covariate.clone());
        let factor = match (&link.scale, &link.conversion) {
            (_, Some(conversion)) => Some(Expression::ConversionFactor {
                from: conversion.from.clone(),
                to: conversion.to.clone(),
            }),
            (Some(scale), None) => Some(Expression::Constant { value: scale.value }),
            (None, None) => None,
        };
        if incoming.insert(key, (link.from.clone(), factor)).is_some() {
            return Err(error(format!(
                "input {}.{} is fed by more than one link",
                link.to.child, link.to.port.0
            )));
        }
        link_records.push(super::flatten::LinkRecord {
            from: link.from.clone(),
            to: link.to.clone(),
            covariate: input.covariate.clone(),
        });
    }

    // Each child's individual parameters by id, for reading through them.
    let definitions: Vec<BTreeMap<SemanticId, Expression>> = children
        .iter()
        .map(|c| {
            c.individuals
                .iter()
                .map(|p| (p.id.clone(), p.expression.clone()))
                .collect()
        })
        .collect();

    // The value of every output, resolved through the links its own inputs read; a chain that
    // returns to itself without a state between is an algebraic loop.
    #[allow(clippy::too_many_arguments)]
    fn resolve(
        child: usize,
        port: &SemanticId,
        children: &[Child],
        definitions: &[BTreeMap<SemanticId, Expression>],
        incoming: &BTreeMap<(usize, SemanticId), (PortReference, Option<Expression>)>,
        index: &BTreeMap<String, usize>,
        nodes: &[ProcessingNode],
        visiting: &mut Vec<String>,
        memo: &mut BTreeMap<(usize, SemanticId), Expression>,
    ) -> Result<Expression> {
        if let Some(value) = memo.get(&(child, port.clone())) {
            return Ok(value.clone());
        }
        if visiting.contains(&port.0) {
            visiting.push(port.0.clone());
            return Err(error(format!(
                "the links form an algebraic loop with no state between them: {} (a cycle must \
                 pass through a state, as feedback through a right-hand side does)",
                visiting.join(" -> ")
            )));
        }
        visiting.push(port.0.clone());
        let output = children[child]
            .outputs
            .iter()
            .find(|o| o.id == *port)
            .expect("a resolved port exists");
        // Read through the child's individual parameters, so an output that reads an input via
        // a parameter is seen to read it.
        let expression = inline_individuals(&output.expression, &definitions[child])?;
        let mut values = BTreeMap::new();
        for covariate in reads(&expression, "covariate") {
            if let Some((from, scale)) = incoming.get(&(child, covariate.clone())) {
                if from.child == PROCESSING_NAMESPACE {
                    values.insert(
                        covariate,
                        scaled(processing_read(nodes, &from.port), scale.clone()),
                    );
                    continue;
                }
                let source = index[&from.child];
                let signal = resolve(
                    source,
                    &SemanticId(format!("{}.{}", from.child, from.port.0)),
                    children,
                    definitions,
                    incoming,
                    index,
                    nodes,
                    visiting,
                    memo,
                )?;
                values.insert(covariate, scaled(signal, scale.clone()));
            }
        }
        let value = substitute_covariates(&expression, &values)?;
        visiting.pop();
        memo.insert((child, port.clone()), value.clone());
        Ok(value)
    }
    fn scaled(signal: Expression, factor: Option<Expression>) -> Expression {
        match factor {
            Some(factor) => Expression::Multiply {
                args: vec![factor, signal],
            },
            None => signal,
        }
    }

    let mut memo = BTreeMap::new();
    let mut signals: Vec<BTreeMap<SemanticId, Expression>> = vec![BTreeMap::new(); children.len()];
    for ((target, covariate), (from, scale)) in &incoming {
        if from.child == PROCESSING_NAMESPACE {
            signals[*target].insert(
                covariate.clone(),
                scaled(
                    processing_read(&composition.processing, &from.port),
                    scale.clone(),
                ),
            );
            continue;
        }
        let source = index[&from.child];
        let mut visiting = vec![format!("{}.{}", children[*target].namespace, covariate.0)];
        let signal = resolve(
            source,
            &SemanticId(format!("{}.{}", from.child, from.port.0)),
            &children,
            &definitions,
            &incoming,
            &index,
            &composition.processing,
            &mut visiting,
            &mut memo,
        )?;
        signals[*target].insert(covariate.clone(), scaled(signal, scale.clone()));
    }

    // Substitute each child's linked inputs, and write the individual parameters a link made read
    // a state into the right-hand sides and outputs that use them.
    for (i, child) in children.iter_mut().enumerate() {
        let values = &signals[i];
        if values.is_empty() {
            continue;
        }
        for endpoint in &child.endpoints {
            let json = serde_json::to_value(&endpoint.likelihood).unwrap_or_default();
            for covariate in values.keys() {
                if json
                    .to_string()
                    .contains(&format!("\"op\":\"covariate\",\"id\":\"{}\"", covariate.0))
                    || json
                        .to_string()
                        .contains(&format!("\"id\":\"{}\",\"op\":\"covariate\"", covariate.0))
                {
                    return Err(error(format!(
                        "child {} endpoint {} reads linked input covariate {} in its likelihood, \
                         where no state is in scope",
                        child.namespace, endpoint.id.0, covariate.0
                    )));
                }
            }
        }
        let before: BTreeSet<SemanticId> = state_reading(&child.individuals);
        for parameter in &mut child.individuals {
            parameter.expression = substitute_covariates(&parameter.expression, values)?;
        }
        let after = state_reading(&child.individuals);
        let inline: BTreeMap<SemanticId, Expression> = child
            .individuals
            .iter()
            .filter(|p| after.contains(&p.id) && !before.contains(&p.id))
            .map(|p| (p.id.clone(), p.expression.clone()))
            .collect();
        child.derivatives = child
            .derivatives
            .iter()
            .map(|d| inline_individuals(&substitute_covariates(d, values)?, &inline))
            .collect::<Result<_>>()?;
        for output in &mut child.outputs {
            output.expression =
                inline_individuals(&substitute_covariates(&output.expression, values)?, &inline)?;
        }
        if !inline.is_empty() {
            let remaining = serde_json::to_string(&(
                &child.endpoints,
                &child.dosing,
                &child.initial_state,
                &child.dose_values,
            ))
            .unwrap_or_default();
            for id in inline.keys() {
                if remaining.contains(&format!("\"{}\"", id.0)) {
                    return Err(error(format!(
                        "individual parameter {} reads a linked signal, a state, and is used where \
                         no state is in scope (a likelihood, a dose value or an initial state)",
                        id.0
                    )));
                }
            }
            child.individuals.retain(|p| !inline.contains_key(&p.id));
            child.inlined = inline.keys().map(|id| id.0.clone()).collect();
            // A parameter still kept may read an inlined one; write it in there too.
            for parameter in &mut child.individuals {
                parameter.expression = inline_individuals(&parameter.expression, &inline)?;
            }
        }
    }

    // Processing nodes: a `v1alpha1` integral of an output is a state of its own (stage S5); a
    // `processed` node is a processed value of the flattened model (issue #317).
    let mut processing_states = Vec::new();
    let mut processing_outputs = Vec::new();
    let mut processed_values = Vec::new();
    let mut processing_records = Vec::new();
    for node in &composition.processing {
        let consumers: Vec<PortReference> = composition
            .links
            .iter()
            .filter(|link| link.from.child == PROCESSING_NAMESPACE && link.from.port == *node.id())
            .map(|link| link.to.clone())
            .collect();
        if let ProcessingNode::Processed {
            id,
            from,
            metric,
            window,
            availability,
            unit,
            source: estimand,
        } = node
        {
            let port = qualified(from);
            let output = children[index[&from.child]]
                .outputs
                .iter()
                .find(|o| o.id == port)
                .ok_or_else(|| {
                    error(format!(
                        "processing node {} reads output {}.{}, which child {} does not declare",
                        id.0, from.child, from.port.0, from.child
                    ))
                })?;
            let label = format!(
                "processing node {} (of {}.{})",
                id.0, from.child, from.port.0
            );
            let source_unit = output.unit.clone().ok_or_else(|| {
                error(format!(
                    "{label}: the output declares no unit, so the metric's unit and threshold \
                     cannot be checked; declare the output port's unit"
                ))
            })?;
            crate::processed_values::check_unit(
                &label,
                metric,
                &source_unit,
                unit,
                &unit_definitions,
            )?;
            let flattened = SemanticId(format!("{PROCESSING_NAMESPACE}.{}", id.0));
            processed_values.push(ProcessedValue {
                id: flattened.clone(),
                source: ProcessedSource {
                    expression: output.expression.clone(),
                    unit: source_unit.clone(),
                    estimand: *estimand,
                    label: Some(port.0.clone()),
                },
                metric: (**metric).clone(),
                window: (**window).clone(),
                availability: (**availability).clone(),
                unit: unit.clone(),
            });
            processing_outputs.push(OutputPort {
                id: flattened.clone(),
                unit: Some(unit.clone()),
                expression: Expression::Processed {
                    id: flattened.clone(),
                },
            });
            processing_records.push(ProcessingRecord {
                id: flattened.0.clone(),
                kind: node.kind().into(),
                from: from.clone(),
                source_unit: Some(source_unit),
                unit: unit.clone(),
                meaning: format!(
                    "the {} of {}.{} over its window, {}",
                    crate::processed_values::metric_name(metric),
                    from.child,
                    from.port.0,
                    match &**availability {
                        Availability::AfterWindow { .. } =>
                            "available from the instant the window closes",
                        Availability::Reference { .. } =>
                            "a model-based reference predictor from the source alone under the \
                             declared regimen, available from the state start",
                    }
                ),
                metric: Some((**metric).clone()),
                window: Some((**window).clone()),
                availability: Some((**availability).clone()),
                consumers,
            });
            continue;
        }
        let ProcessingNode::Integral { id, from, unit } = node else {
            continue;
        };
        processing_records.push(ProcessingRecord {
            id: format!("{PROCESSING_NAMESPACE}.{}", id.0),
            kind: node.kind().into(),
            from: from.clone(),
            source_unit: children[index[&from.child]]
                .outputs
                .iter()
                .find(|o| o.id == qualified(from))
                .and_then(|o| o.unit.clone()),
            unit: unit.clone(),
            meaning: "the cumulative integral from the state start, a state that grows with every \
                      dose (model-composition/v1alpha1)"
                .into(),
            metric: None,
            window: None,
            availability: None,
            consumers,
        });
        let source = index[&from.child];
        let port = qualified(from);
        let output = children[source]
            .outputs
            .iter()
            .find(|o| o.id == port)
            .ok_or_else(|| {
                error(format!(
                    "processing node {} integrates output {}.{}, which child {} does not declare",
                    id.0, from.child, from.port.0, from.child
                ))
            })?;
        check_integral_unit(
            &unit_definitions,
            &format!(
                "processing node {} (the integral of {}.{})",
                id.0, from.child, from.port.0
            ),
            output.unit.as_ref(),
            unit,
        )?;
        let signal = output.expression.clone();
        let state = match processing_state(id) {
            Expression::State { id } => id,
            _ => unreachable!("a processing node is a state"),
        };
        processing_states.push((state.clone(), signal, unit.clone()));
        processing_outputs.push(OutputPort {
            id: state.clone(),
            unit: Some(unit.clone()),
            expression: Expression::State { id: state },
        });
    }

    // The dose owner.
    let owner = match (&composition.dosing, children.len()) {
        (Some(dosing), _) => dosing.child.clone(),
        (None, 1) => children[0].namespace.clone(),
        (None, _) => {
            return Err(error(
                "a composition of more than one child must name the child that receives the \
                 doses (`dosing.child`)"
                    .into(),
            ))
        }
    };
    for child in &children {
        if child.namespace != owner
            && (child.dose_values.is_some() || dosing_has_dose_values(&child.dosing))
        {
            return Err(error(format!(
                "child {} declares dose values, but child {owner} receives the doses",
                child.namespace
            )));
        }
    }

    // Random effects: one block, each child (or joint block) its own group.
    let mut groups: Vec<Vec<SemanticId>> = Vec::new();
    let mut group_of_child: BTreeMap<String, Vec<usize>> = BTreeMap::new();
    for child in &children {
        let own: Vec<Vec<SemanticId>> = match &child.block.structure {
            Some(CovarianceStructure::BlockDiagonal { blocks }) => blocks.clone(),
            None => vec![child.block.effects.clone()],
        };
        for group in own {
            group_of_child
                .entry(child.namespace.clone())
                .or_default()
                .push(groups.len());
            groups.push(group);
        }
    }
    for joint in &composition.joint_blocks {
        let members: BTreeSet<usize> = joint
            .children
            .iter()
            .flat_map(|c| group_of_child[c].iter().copied())
            .collect();
        let merged: Vec<SemanticId> = members.iter().flat_map(|g| groups[*g].clone()).collect();
        for g in &members {
            groups[*g].clear();
        }
        groups.push(merged);
    }
    groups.retain(|g| !g.is_empty());
    let effects: Vec<SemanticId> = children
        .iter()
        .flat_map(|c| c.block.effects.clone())
        .collect();
    let n = effects.len();
    let mut covariance = vec![vec![0.0; n]; n];
    let mut factor = Some(vec![vec![0.0; n]; n]);
    let mut offset = 0;
    for child in &children {
        let size = child.block.effects.len();
        for i in 0..size {
            for j in 0..size {
                covariance[offset + i][offset + j] = child.block.covariance[i][j];
            }
        }
        match (&mut factor, &child.block.covariance_cholesky) {
            (Some(lower), Some(own)) => {
                for i in 0..size {
                    for j in 0..size {
                        lower[offset + i][offset + j] = own[i][j];
                    }
                }
            }
            _ => factor = None,
        }
        offset += size;
    }
    let block = RandomEffectBlock {
        id: SemanticId("IIV".into()),
        effects,
        covariance,
        covariance_cholesky: factor,
        level: Default::default(),
        same: children.iter().flat_map(|c| c.block.same.clone()).collect(),
        structure: (groups.len() > 1)
            .then_some(CovarianceStructure::BlockDiagonal { blocks: groups }),
    };

    // Shared parameters: once, with the composition's value, from members that agree.
    let mut parameters: Vec<PopulationParameter> = Vec::new();
    for shared in &composition.shared_parameters {
        let mut definition: Option<PopulationParameter> = None;
        for member in &shared.members {
            let child = &children[index[&member.child]];
            let found = child
                .parameters
                .iter()
                .find(|p| p.id == shared.id)
                .ok_or_else(|| {
                    error(format!(
                        "shared parameter {} names {}.{}, which is not a parameter",
                        shared.id.0, member.child, member.parameter.0
                    ))
                })?;
            match &definition {
                None => definition = Some(found.clone()),
                Some(first) => {
                    // Units are compared by the unit engine, not by spelling.
                    let label = format!("shared parameter {}", shared.id.0);
                    let differs = if !same_unit(
                        &signature(&unit_definitions, &first.unit, &label)?,
                        &signature(&unit_definitions, &found.unit, &label)?,
                    ) {
                        Some(format!(
                            "unit ({} against {})",
                            first.unit.symbol, found.unit.symbol
                        ))
                    } else if first.domain != found.domain {
                        Some("domain".to_string())
                    } else if first.role != found.role {
                        Some("role".to_string())
                    } else {
                        None
                    };
                    if let Some(differs) = differs {
                        return Err(error(format!(
                            "{label} joins members that differ in {differs}"
                        )));
                    }
                }
            }
        }
        let mut definition = definition.expect("a shared parameter has members");
        definition.value = shared.value;
        parameters.push(definition);
    }
    let shared_ids: BTreeSet<SemanticId> = composition
        .shared_parameters
        .iter()
        .map(|s| s.id.clone())
        .collect();
    for child in &children {
        for parameter in &child.parameters {
            if !shared_ids.contains(&parameter.id) {
                parameters.push(parameter.clone());
            }
        }
    }

    // Covariates still read as data, with agreeing imputations.
    let mut covariates: BTreeMap<SemanticId, CovariateDeclaration> = BTreeMap::new();
    for (i, child) in children.iter().enumerate() {
        for declaration in &child.covariates {
            if signals[i].contains_key(&declaration.id) {
                continue;
            }
            if let Some(existing) = covariates.get(&declaration.id) {
                if existing.imputation != declaration.imputation {
                    return Err(error(format!(
                        "covariate {} is imputed differently by two children",
                        declaration.id.0
                    )));
                }
            }
            covariates.insert(declaration.id.clone(), declaration.clone());
        }
    }

    let mut compartments = Vec::new();
    let mut derivatives = Vec::new();
    let mut initial_state = BTreeMap::new();
    let mut state_units = BTreeMap::new();
    for child in &children {
        compartments.extend(child.compartments.clone());
        derivatives.extend(child.derivatives.clone());
        initial_state.extend(child.initial_state.clone());
        state_units.extend(child.state_units.clone());
    }
    for (state, signal, unit) in &processing_states {
        compartments.push(state.clone());
        derivatives.push(signal.clone());
        // The state's unit lets the flattened model's unit check read the time unit its
        // derivative implies, which the model/data boundary compares with the events'.
        state_units.insert(state.clone(), unit.clone());
    }
    let owner_child = &children[index[&owner]];
    let mut outputs: Vec<OutputPort> = children.iter().flat_map(|c| c.outputs.clone()).collect();
    outputs.extend(processing_outputs);
    // An input no link feeds stays a covariate read from the data. Several children may read
    // one covariate: the flattened model has one port for it, in a unit they all agree on.
    let mut inputs: Vec<InputPort> = Vec::new();
    for (i, child) in children.iter().enumerate() {
        for port in &child.inputs {
            if signals[i].contains_key(&port.covariate) {
                continue;
            }
            match inputs.iter().find(|p| p.covariate == port.covariate) {
                None => inputs.push(port.clone()),
                Some(first) => {
                    let label = format!("covariate {}", port.covariate.0);
                    if !same_unit(
                        &signature(&unit_definitions, &first.unit, &label)?,
                        &signature(&unit_definitions, &port.unit, &label)?,
                    ) {
                        return Err(error(format!(
                            "{label} is read from the data by input ports {} in {} and {} in \
                             {}, which must agree on its unit",
                            first.id.0, first.unit.symbol, port.id.0, port.unit.symbol
                        )));
                    }
                }
            }
        }
    }
    let mut capability_requirements: BTreeSet<String> = children
        .iter()
        .flat_map(|c| c.capability_requirements.clone())
        .collect();
    capability_requirements.insert("pk.generic_ode".into());
    let scientific_model = ScientificModel {
        id: composition.id.clone(),
        parameters,
        random_effects: vec![block],
        individual_parameters: children
            .iter()
            .flat_map(|c| c.individuals.clone())
            .collect(),
        components: vec![StructuralComponent::GenericOde {
            id: composition.id.clone(),
            compartments,
            derivatives,
            dosing: owner_child.dosing.clone(),
            initial_state,
            state_units,
            reactions: Vec::new(),
            assignments: Vec::new(),
            history: Default::default(),
            algebraic: Vec::new(),
            process_noise: None,
        }],
        endpoints: children.iter().flat_map(|c| c.endpoints.clone()).collect(),
        covariates: covariates.into_values().collect(),
        iov_lumped: Vec::new(),
        random_effect_transforms: Vec::new(),
        dose_values: owner_child.dose_values.clone(),
        population_mixture: None,
        gauss_hermite_cohort: None,
        residual_effects: Vec::new(),
        bounded_variability: Vec::new(),
        frem: None,
        processed_values: children
            .iter()
            .flat_map(|c| c.processed.clone())
            .chain(processed_values)
            .collect(),
        interface: (!outputs.is_empty() || !inputs.is_empty())
            .then_some(ModelInterface { inputs, outputs }),
        unit_definitions: unit_definitions.document().cloned(),
        parameter_relations: Vec::new(),
        model_events: Vec::new(),
        model_event_registers: Vec::new(),
        hidden_markov_chains: Vec::new(),
        networks: Vec::new(),
        spatial_fields: Vec::new(),
    };
    let package = ModelPackage {
        schema_version: MODEL_PACKAGE_SCHEMA.into(),
        scientific_model,
        data_bindings: Vec::new(),
        capability_requirements: capability_requirements.into_iter().collect(),
        extensions: Default::default(),
    };
    package.compile().map_err(|e| {
        error(format!(
            "the flattened composition {} does not compile: {e}",
            composition.id.0
        ))
    })?;

    // Children no link touches, and cycles of children through links (feedback). A link from a
    // processing node starts at the child the node reads.
    let linked: BTreeSet<String> = child_edges(composition)
        .into_iter()
        .flat_map(|(from, to)| [from, to])
        .collect();
    let disconnected = children
        .iter()
        .filter(|c| !linked.contains(&c.namespace))
        .map(|c| c.namespace.clone())
        .collect();
    let feedback = child_cycles(composition);

    let record = CompositionRecord {
        schema_version: COMPOSITION_RECORD_SCHEMA.into(),
        composition: composition.id.clone(),
        composition_hash: composition.semantic_hash()?,
        flattened_hash: package.semantic_hash()?,
        children: children
            .iter()
            .map(|c| ChildRecord {
                namespace: c.namespace.clone(),
                semantic_hash: c.hash.clone(),
                lowering: c.lowering.clone(),
                ids: c.ids.clone(),
                inlined_individual_parameters: c.inlined.clone(),
                dosing_dropped: c.namespace != owner,
                data_bindings_dropped: c.data_bindings,
            })
            .collect(),
        links: link_records,
        dose_owner: owner,
        disconnected,
        feedback,
        processing: processing_records,
    };
    Ok(FlattenedComposition { package, record })
}

/// What a link from processing node `id` reads in the flattened model: a `v1alpha1` integral's
/// state, or a processed value, behind its own availability where the node declares the value
/// read before its window closes.
fn processing_read(nodes: &[ProcessingNode], id: &SemanticId) -> Expression {
    let flattened = SemanticId(format!("{PROCESSING_NAMESPACE}.{}", id.0));
    match nodes.iter().find(|node| node.id() == id) {
        Some(ProcessingNode::Processed { availability, .. }) => {
            let value = Expression::Processed {
                id: flattened.clone(),
            };
            match &**availability {
                Availability::AfterWindow {
                    before: BeforeAvailable::Value { value: before },
                } => Expression::Select {
                    cmp: crate::SelectComparison::Gt,
                    lhs: Box::new(Expression::HasProcessed { id: flattened }),
                    rhs: Box::new(Expression::Constant { value: 0.5 }),
                    then: Box::new(value),
                    otherwise: Box::new(Expression::Constant { value: *before }),
                    smoothing: None,
                },
                _ => value,
            }
        }
        _ => processing_state(id),
    }
}

/// Each link as an edge between children; a link from a processing node starts at the child
/// whose output the node reads.
fn child_edges(composition: &ModelComposition) -> Vec<(String, String)> {
    composition
        .links
        .iter()
        .map(|link| {
            let from = if link.from.child == PROCESSING_NAMESPACE {
                composition
                    .processing
                    .iter()
                    .find(|node| *node.id() == link.from.port)
                    .map_or_else(|| link.from.child.clone(), |node| node.from().child.clone())
            } else {
                link.from.child.clone()
            };
            (from, link.to.child.clone())
        })
        .collect()
}

/// The state of processing node `id` in the flattened model.
fn processing_state(id: &SemanticId) -> Expression {
    Expression::State {
        id: SemanticId(format!("{PROCESSING_NAMESPACE}.{}", id.0)),
    }
}

/// The individual parameters that read a state, directly or through another.
fn state_reading(parameters: &[IndividualParameter]) -> BTreeSet<SemanticId> {
    let mut reading: BTreeSet<SemanticId> = parameters
        .iter()
        .filter(|p| !reads(&p.expression, "state").is_empty())
        .map(|p| p.id.clone())
        .collect();
    loop {
        let before = reading.len();
        for parameter in parameters {
            if !reading.contains(&parameter.id)
                && reads(&parameter.expression, "individual")
                    .iter()
                    .any(|id| reading.contains(id))
            {
                reading.insert(parameter.id.clone());
            }
        }
        if reading.len() == before {
            return reading;
        }
    }
}

/// Every strongly connected set of more than one child in the graph of links.
fn child_cycles(composition: &ModelComposition) -> Vec<Vec<String>> {
    let names: Vec<String> = composition
        .children
        .iter()
        .map(|c| c.namespace.clone())
        .collect();
    let edges = child_edges(composition);
    let reach = |from: &str| -> BTreeSet<String> {
        let mut seen = BTreeSet::new();
        let mut stack = vec![from.to_string()];
        while let Some(node) = stack.pop() {
            for (source, target) in &edges {
                if *source == node && seen.insert(target.clone()) {
                    stack.push(target.clone());
                }
            }
        }
        seen
    };
    let reachable: BTreeMap<String, BTreeSet<String>> =
        names.iter().map(|n| (n.clone(), reach(n))).collect();
    let mut cycles: Vec<Vec<String>> = Vec::new();
    let mut placed = BTreeSet::new();
    for name in &names {
        if placed.contains(name) || !reachable[name].contains(name) {
            continue;
        }
        let members: Vec<String> = names
            .iter()
            .filter(|other| reachable[name].contains(*other) && reachable[*other].contains(name))
            .cloned()
            .collect();
        placed.extend(members.iter().cloned());
        cycles.push(members);
    }
    cycles
}
