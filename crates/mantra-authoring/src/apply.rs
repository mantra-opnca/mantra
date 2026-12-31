//! Applying operations to a package document under a gate.

use serde_json::{json, Map, Value};
use std::collections::BTreeSet;
use std::fmt;

use mantra_types::SemanticId;

use crate::diff::{diff, ModelDiff};
use crate::operations::{CovariateForm, NewParameter, TransformOperation};
use crate::patch::json_patch;
use crate::{covariate_term, mixture, network, network_edit, rename, trajectory, typed};

/// Why a transformation was refused.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TransformError {
    /// The operation's index in the list, where one operation was at fault.
    pub operation: Option<usize>,
    pub message: String,
}

impl fmt::Display for TransformError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self.operation {
            Some(index) => write!(f, "operation {index}: {}", self.message),
            None => write!(f, "{}", self.message),
        }
    }
}

impl std::error::Error for TransformError {}

/// The start of the message of a refused no-op: a list of operations that changes nothing.
pub const NO_OP_MESSAGE_PREFIX: &str = "the operations change nothing";

impl TransformError {
    /// Whether the refusal was that the operations changed nothing (issue #50: a screening
    /// records such a derivation as a named candidate outcome, never as an error).
    pub fn is_no_op(&self) -> bool {
        self.operation.is_none() && self.message.starts_with(NO_OP_MESSAGE_PREFIX)
    }
}

/// What a result must pass before it is returned.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Gate {
    /// The result loads against the grammar; whether it compiles is reported in
    /// [`Transformed::compiles`]. A model under construction passes this gate.
    Load,
    /// The result loads and compiles; one that does not is refused by name. A project revision
    /// passes this gate (issue #274).
    Compile,
}

/// The output of a transformation: the package's bytes, the diff from the source, and whether
/// the result compiles (always `true` under [`Gate::Compile`]).
#[derive(Debug, Clone)]
pub struct Transformed {
    pub bytes: Vec<u8>,
    pub diff: ModelDiff,
    pub compiles: bool,
    /// The compiler's own message where the result does not compile.
    pub compile_error: Option<String>,
    /// The scientific model's semantic hash, where it compiles.
    pub semantic_hash: Option<String>,
    /// What the result still lacks where it does not compile (issue #336).
    pub status: crate::status::DraftStatus,
}

pub(crate) type Step<T> = std::result::Result<T, String>;

/// The package document as MANTRA writes it: loaded through `mantra-model` under `gate`, then
/// serialized. Both sides of a diff are in this form.
///
/// Under [`Gate::Load`] a current-version package is deserialized against the grammar (every
/// type refuses an unknown field) without being compiled; a legacy version is migrated through
/// `load_model_package`, which compiles it, since a legacy package is complete.
pub fn package_document(bytes: &[u8], gate: Gate) -> std::result::Result<Value, TransformError> {
    let package = load(bytes, gate).map_err(|e| whole(format!("source package: {e}")))?;
    serde_json::to_value(&package).map_err(|e| whole(e.to_string()))
}

fn load(bytes: &[u8], gate: Gate) -> mantra_types::Result<mantra_model::ModelPackage> {
    match gate {
        Gate::Compile => Ok(mantra_model::load_model_package(bytes)?.package),
        Gate::Load => {
            let value: Value = serde_json::from_slice(bytes)
                .map_err(|e| mantra_types::MantraError::Serialization(e.to_string()))?;
            if value.get("schema_version").and_then(Value::as_str)
                == Some(mantra_model::MODEL_PACKAGE_SCHEMA)
            {
                serde_json::from_value(value)
                    .map_err(|e| mantra_types::MantraError::Serialization(e.to_string()))
            } else {
                Ok(mantra_model::load_model_package(bytes)?.package)
            }
        }
    }
}

fn whole(message: String) -> TransformError {
    TransformError {
        operation: None,
        message,
    }
}

/// Applies `operations` in order to the package `source`, then loads the result under `gate`.
/// A list that changes nothing is refused: a no-op is not a revision, and not an edit.
pub fn apply_operations(
    source: &[u8],
    operations: &[TransformOperation],
    gate: Gate,
) -> std::result::Result<Transformed, TransformError> {
    if operations.is_empty() {
        return Err(whole(
            "a transformation names at least one operation".into(),
        ));
    }
    let before = package_document(source, gate)?;
    let mut document = before.clone();
    for (index, operation) in operations.iter().enumerate() {
        apply(&mut document, operation).map_err(|message| TransformError {
            operation: Some(index),
            message: format!("{}: {message}", operation.word()),
        })?;
    }
    let bytes = serde_json::to_vec(&document).map_err(|e| whole(e.to_string()))?;
    let package = load(&bytes, gate)
        .map_err(|e| whole(format!("the transformed package does not load: {e}")))?;
    let compiled = package.compile().map(|_| ());
    if let (Gate::Compile, Err(e)) = (gate, &compiled) {
        return Err(whole(format!(
            "the transformed package does not compile: {e}"
        )));
    }
    let after = serde_json::to_value(&package).map_err(|e| whole(e.to_string()))?;
    if after == before {
        return Err(whole(match gate {
            Gate::Compile => format!("{NO_OP_MESSAGE_PREFIX}; a no-op is not a revision"),
            Gate::Load => format!("{NO_OP_MESSAGE_PREFIX}; a no-op is not an edit"),
        }));
    }
    let mut bytes = serde_json::to_vec_pretty(&after).map_err(|e| whole(e.to_string()))?;
    bytes.push(b'\n');
    let semantic_hash = match &compiled {
        Ok(()) => Some(package.semantic_hash().map_err(|e| whole(e.to_string()))?),
        Err(_) => None,
    };
    let compile_error = compiled.err().map(|e| e.to_string());
    let status = crate::status::draft_status(
        &after,
        &crate::render::Compilation {
            compile_error: compile_error.clone(),
            semantic_hash: semantic_hash.clone(),
            notices: Vec::new(),
        },
    );
    Ok(Transformed {
        bytes,
        diff: diff(&before, &after),
        compiles: compile_error.is_none(),
        compile_error,
        semantic_hash,
        status,
    })
}

/// What one operation of a list did to the draft's status (issue #336).
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize, schemars::JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct TraceStep {
    pub index: usize,
    /// The operation's word.
    pub operation: String,
    /// Whether the package loads against the grammar after this operation. A list may pass
    /// through a state that does not; its result must.
    pub loadable: bool,
    pub compiles: bool,
    /// What this operation left missing or invalid that was not before it.
    pub introduced: Vec<crate::status::Finding>,
    /// The paths of what it repaired.
    pub resolved: Vec<String>,
}

/// The status of the draft after each operation of `operations`, applied in order to `source`
/// under [`Gate::Load`]: which operation introduced each finding and which repaired it. The
/// trace reads the same applications [`apply_operations`] makes and changes nothing.
pub fn trace_operations(
    source: &[u8],
    operations: &[TransformOperation],
) -> std::result::Result<Vec<TraceStep>, TransformError> {
    let mut document = package_document(source, Gate::Load)?;
    let status_of = |document: &Value| -> Option<crate::status::DraftStatus> {
        let package: mantra_model::ModelPackage = serde_json::from_value(document.clone()).ok()?;
        Some(crate::status::package_status(&package))
    };
    let key = |f: &crate::status::Finding| (f.code.clone(), f.path.clone());
    let mut before: Vec<crate::status::Finding> = status_of(&document)
        .map(|s| s.blocking().cloned().collect())
        .unwrap_or_default();
    let mut steps = Vec::new();
    for (index, operation) in operations.iter().enumerate() {
        apply(&mut document, operation).map_err(|message| TransformError {
            operation: Some(index),
            message: format!("{}: {message}", operation.word()),
        })?;
        let status = status_of(&document);
        let after: Vec<crate::status::Finding> = status
            .as_ref()
            .map(|s| s.blocking().cloned().collect())
            .unwrap_or_default();
        let had: BTreeSet<(String, String)> = before.iter().map(key).collect();
        let has: BTreeSet<(String, String)> = after.iter().map(key).collect();
        steps.push(TraceStep {
            index,
            operation: operation.word().to_string(),
            loadable: status.is_some(),
            compiles: status.as_ref().is_some_and(|s| s.compiles),
            introduced: after
                .iter()
                .filter(|f| !had.contains(&key(f)))
                .cloned()
                .map(|mut f| {
                    f.operation = Some(index);
                    f
                })
                .collect(),
            resolved: before
                .iter()
                .filter(|f| !has.contains(&key(f)))
                .map(|f| f.path.clone())
                .collect(),
        });
        // A state that does not load says nothing of what is missing: the comparison carries on
        // from the last state that did.
        if status.is_some() {
            before = after;
        }
    }
    Ok(steps)
}

/// The findings of `status` with the operation that introduced each, from a trace of the list
/// that produced it.
pub fn attribute(status: &mut crate::status::DraftStatus, steps: &[TraceStep]) {
    for finding in status.missing.iter_mut().chain(&mut status.invalid) {
        finding.operation = steps
            .iter()
            .rev()
            .find(|s| {
                s.introduced
                    .iter()
                    .any(|f| f.code == finding.code && f.path == finding.path)
            })
            .map(|s| s.index);
    }
}

fn apply(document: &mut Value, operation: &TransformOperation) -> Step<()> {
    match operation {
        TransformOperation::SetInitial { parameter, value } => {
            let entry = parameter_mut(document, parameter)?;
            entry["value"] = json!(value);
            typed::complete_relations(document, parameter)
        }
        TransformOperation::SetCovariance { row, column, value } => {
            set_covariance(document, row, column, *value)
        }
        TransformOperation::AddPeripheral {
            clearance,
            volume,
            individuals,
        } => add_peripheral(document, clearance, volume, individuals.as_ref()),
        TransformOperation::SetResidualError {
            endpoint,
            likelihood,
            new_parameters,
        } => set_residual_error(document, endpoint, likelihood, new_parameters),
        TransformOperation::AddCovariateEffect {
            individual_parameter,
            covariate,
            form,
            reference,
            coefficient,
        } => add_covariate_effect(
            document,
            individual_parameter,
            covariate,
            *form,
            *reference,
            coefficient,
        ),
        TransformOperation::AddCovariateTerm {
            individual_parameter,
            covariate,
            term,
            entry,
            coefficients,
        } => covariate_term::add_covariate_term(
            document,
            individual_parameter,
            covariate,
            term,
            *entry,
            coefficients,
        ),
        TransformOperation::JsonPatch { patch } => json_patch(document, patch),
        TransformOperation::AddParameter {
            id,
            value,
            unit,
            domain,
            role,
        } => typed::add_parameter(document, id, *value, unit, domain, role),
        TransformOperation::SetParameter {
            id,
            value,
            unit,
            domain,
        } => {
            typed::set_parameter(document, id, *value, unit.as_deref(), domain.as_ref())?;
            if value.is_some() {
                typed::complete_relations(document, id)?;
            }
            Ok(())
        }
        TransformOperation::RelateParameters {
            id,
            relation,
            dependent,
            source,
            block,
            auxiliary,
            form,
        } => typed::relate_parameters(
            document,
            mantra_model::parameter_relations::ParameterRelation {
                id: SemanticId(id.clone()),
                kind: *relation,
                dependent: dependent.iter().map(|d| SemanticId(d.clone())).collect(),
                source: source.iter().map(|s| SemanticId(s.clone())).collect(),
                block: block.clone().map(SemanticId),
                auxiliary: auxiliary.clone().map(SemanticId),
                form: *form,
            },
        ),
        TransformOperation::RemoveRelation { id } => typed::remove_relation(document, id),
        TransformOperation::RemoveParameter { id } => typed::remove_parameter(document, id),
        TransformOperation::AddRandomEffect {
            effect,
            block,
            variance,
        } => typed::add_random_effect(document, effect, block, *variance),
        TransformOperation::RemoveRandomEffect { effect } => {
            typed::remove_random_effect(document, effect)
        }
        TransformOperation::AddIndividual {
            id,
            unit,
            expression,
        } => typed::add_individual(document, id, unit, expression),
        TransformOperation::SetExpression {
            individual,
            expression,
        } => typed::set_expression(document, individual, expression),
        TransformOperation::RemoveIndividual { id } => typed::remove_individual(document, id),
        TransformOperation::SetComponent { component } => typed::set_component(document, component),
        TransformOperation::AddEndpoint { endpoint } => typed::add_endpoint(document, endpoint),
        TransformOperation::RemoveEndpoint { id } => typed::remove_endpoint(document, id),
        TransformOperation::AddOutput {
            id,
            unit,
            expression,
        } => typed::add_output(document, id, unit.as_deref(), expression),
        TransformOperation::RemoveOutput { id } => typed::remove_output(document, id),
        TransformOperation::AddInput {
            id,
            covariate,
            unit,
        } => typed::add_input(document, id, covariate, unit),
        TransformOperation::RemoveInput { id } => typed::remove_input(document, id),
        TransformOperation::AddReaction {
            reaction,
            declare_only,
        } => typed::add_reaction(document, reaction, *declare_only),
        TransformOperation::AddAssignment { assignment } => {
            typed::add_assignment(document, assignment)
        }
        TransformOperation::RemoveAssignment { id } => typed::remove_assignment(document, id),
        TransformOperation::AddProcessNoise { process_noise } => {
            typed::add_process_noise(document, process_noise)
        }
        TransformOperation::RemoveProcessNoise => typed::remove_process_noise(document),
        TransformOperation::RemoveReaction { id, declare_only } => {
            typed::remove_reaction(document, id, *declare_only)
        }
        TransformOperation::DeriveDerivatives => typed::derive_derivatives(document),
        TransformOperation::AddHiddenChain { chain } => typed::add_hidden_chain(document, chain),
        TransformOperation::RemoveHiddenChain { id } => typed::remove_hidden_chain(document, id),
        TransformOperation::AddSpatialField { field } => typed::add_spatial_field(document, field),
        TransformOperation::RemoveSpatialField { id } => typed::remove_spatial_field(document, id),
        TransformOperation::AddModelEventRule { rule } => {
            typed::add_model_event_rule(document, rule)
        }
        TransformOperation::RemoveModelEventRule { id } => {
            typed::remove_model_event_rule(document, id)
        }
        TransformOperation::AddModelEventRegister { register } => {
            typed::add_model_event_register(document, register)
        }
        TransformOperation::RemoveModelEventRegister { id } => {
            typed::remove_model_event_register(document, id)
        }
        TransformOperation::SetBlockStructure { block, structure } => {
            typed::set_block_structure(document, block, structure.as_ref())
        }
        TransformOperation::SetCovariateImputation {
            covariate,
            imputation,
        } => typed::set_covariate_imputation(document, covariate, *imputation),
        TransformOperation::SetBlockLevel { block, level } => {
            typed::set_block_level(document, block, level)
        }
        TransformOperation::Rename { class, from, to } => {
            rename::rename(document, *class, from, to)
        }
        TransformOperation::SetDoseValue { slot, source } => {
            typed::set_dose_value(document, *slot, source)
        }
        TransformOperation::AddIovLumped {
            id,
            individual_parameter,
            block,
            rule,
            max_groups,
            variance,
            effects,
        } => add_iov_lumped(
            document,
            id,
            individual_parameter,
            block,
            rule,
            *max_groups,
            *variance,
            effects.as_deref(),
        ),
        TransformOperation::AddOccasionEffect {
            effect,
            block,
            individual_parameter,
            rule,
            variance,
        } => add_occasion_effect(
            document,
            effect,
            block,
            individual_parameter,
            rule,
            *variance,
        ),
        TransformOperation::AddPopulationMixture {
            id,
            classes,
            weights,
            split,
        } => mixture::add_population_mixture(document, id, classes, weights, split),
        TransformOperation::RemovePopulationMixture { keep } => {
            mixture::remove_population_mixture(document, keep)
        }
        TransformOperation::AddNetwork {
            id,
            inputs,
            hidden,
            outputs,
            bias,
            method,
            seed,
            output_gain,
        } => network::add_network(
            document,
            &network::NetworkRequest {
                id,
                inputs,
                hidden,
                outputs,
                bias: *bias,
                method: *method,
                seed: *seed,
                output_gain: *output_gain,
            },
        ),
        TransformOperation::ApplyNetwork { edit } => network_edit::apply_network(document, edit),
        TransformOperation::AddTrajectory {
            covariate,
            curve,
            unit,
            clock,
            form,
            parameters,
            random_effects,
            block,
            measurement,
            output,
            endpoint,
            domain,
            window,
            time_origin,
            associated_effects,
            structural_parameters,
            replace_covariate_reads,
        } => trajectory::add_trajectory(
            document,
            &trajectory::TrajectoryRequest {
                covariate,
                curve,
                unit,
                clock,
                form,
                parameters,
                random_effects,
                block: block.as_deref(),
                measurement,
                output,
                endpoint,
                domain: *domain,
                window: *window,
                time_origin: *time_origin,
                associated_effects,
                structural_parameters,
                replace_covariate_reads: *replace_covariate_reads,
            },
        ),
    }
}

/// Multiplies an individual parameter's expression by `exp` of `argument`.
fn multiply_by_exp(document: &mut Value, individual: &str, argument: Value) -> Step<()> {
    let factor = json!({"op": "exp", "arg": argument});
    let model = model_mut(document)?;
    let entry = array_mut(model, "individual_parameters")
        .iter_mut()
        .find(|p| id_of(p) == Some(individual))
        .ok_or_else(|| format!("the model has no individual parameter `{individual}`"))?;
    let expression = entry
        .get_mut("expression")
        .ok_or_else(|| format!("`{individual}` has no expression"))?;
    if expression["op"].as_str() == Some("multiply") && expression["args"].is_array() {
        expression["args"]
            .as_array_mut()
            .expect("an array")
            .push(factor);
    } else {
        let inner = expression.take();
        *expression = json!({"op": "multiply", "args": [inner, factor]});
    }
    Ok(())
}

fn add_occasion_effect(
    document: &mut Value,
    effect: &str,
    block: &str,
    individual: &str,
    rule: &mantra_model::OccasionRule,
    variance: f64,
) -> Step<()> {
    let level = mantra_model::RandomEffectLevel::Occasion(rule.clone());
    let mut existing_level = None;
    typed::with_package(document, |package| {
        let blocks = &package.scientific_model.random_effects;
        if let Some(other) = blocks
            .iter()
            .find(|b| b.id.0 != block && b.level.is_occasion_tier())
        {
            return Err(format!(
                "the model already declares the occasion-level block `{}`; add `{effect}` to it",
                other.id.0
            ));
        }
        existing_level = blocks
            .iter()
            .find(|b| b.id.0 == block)
            .map(|b| b.level.clone());
        Ok(())
    })?;
    match &existing_level {
        Some(found) if *found != level => {
            return Err(format!(
                "block `{block}` is not an occasion-level block under the given rule"
            ))
        }
        _ => {}
    }
    typed::add_random_effect(document, effect, block, variance)?;
    if existing_level.is_none() {
        typed::with_package(document, |package| {
            let owner = package
                .scientific_model
                .random_effects
                .iter_mut()
                .find(|b| b.id.0 == block)
                .expect("the block the effect was added to");
            owner.level = level.clone();
            Ok(())
        })?;
    }
    multiply_by_exp(
        document,
        individual,
        json!({"op": "random_effect", "id": effect}),
    )?;
    typed::with_package(document, |_| Ok(()))
}

#[allow(clippy::too_many_arguments)]
fn add_iov_lumped(
    document: &mut Value,
    declaration: &str,
    individual: &str,
    block: &str,
    rule: &mantra_model::OccasionRule,
    max_groups: usize,
    variance: f64,
    effects: Option<&[String]>,
) -> Step<()> {
    if max_groups < 2 {
        return Err(format!(
            "lumped inter-occasion variability needs at least two occasion groups, not {max_groups}"
        ));
    }
    let etas: Vec<String> = match effects {
        Some(named) if named.len() != max_groups => {
            return Err(format!(
                "{} effects are named for {max_groups} occasion groups; name one for each",
                named.len()
            ))
        }
        Some(named) => named.to_vec(),
        None => (1..=max_groups)
            .map(|k| format!("{declaration}_OCC{k}"))
            .collect(),
    };
    for eta in &etas {
        typed::add_random_effect(document, eta, block, variance)?;
    }
    typed::with_package(document, |package| {
        if package
            .scientific_model
            .iov_lumped
            .iter()
            .any(|d| d.id.0 == declaration)
        {
            return Err(format!(
                "`{declaration}` is already an iov_lumped declaration"
            ));
        }
        let owner = package
            .scientific_model
            .random_effects
            .iter_mut()
            .find(|b| b.id.0 == block)
            .expect("the block the etas were added to");
        if owner.level != mantra_model::RandomEffectLevel::default() {
            return Err(format!(
                "block `{block}` is not subject-level; lumped occasion etas live in a subject block"
            ));
        }
        // A block with no structure estimates every covariance, and the tie frees only the first
        // occasion's: it would covary with the subject effects and the later ones not (#506). A
        // declared structure has already taken each new effect as a group of its own.
        if owner.structure.is_none() {
            let (occasions, subject): (Vec<_>, Vec<_>) = owner
                .effects
                .iter()
                .cloned()
                .partition(|effect| etas.contains(&effect.0));
            let mut blocks = vec![subject];
            blocks.extend(occasions.into_iter().map(|effect| vec![effect]));
            blocks.retain(|group| !group.is_empty());
            owner.structure = Some(mantra_model::CovarianceStructure::BlockDiagonal { blocks });
        }
        owner.same.push(mantra_model::CovarianceReplicationGroup {
            source: vec![mantra_model::SemanticId(etas[0].clone())],
            replicas: etas[1..]
                .iter()
                .map(|e| vec![mantra_model::SemanticId(e.clone())])
                .collect(),
        });
        package
            .scientific_model
            .iov_lumped
            .push(mantra_model::IovLumpedDeclaration {
                id: mantra_model::SemanticId(declaration.into()),
                parameter: mantra_model::SemanticId(individual.into()),
                rule: rule.clone(),
                max_groups,
                group_etas: etas
                    .iter()
                    .map(|e| mantra_model::SemanticId(e.clone()))
                    .collect(),
            });
        Ok(())
    })?;
    multiply_by_exp(
        document,
        individual,
        json!({
            "op": "add",
            "args": etas.iter().map(|e| json!({"op": "random_effect", "id": e})).collect::<Vec<_>>(),
        }),
    )?;
    // Re-derive the capability list over the finished package.
    typed::with_package(document, |_| Ok(()))
}

// ---- helpers over the package document --------------------------------------------------------

pub(crate) fn model_mut(document: &mut Value) -> Step<&mut Map<String, Value>> {
    document
        .get_mut("scientific_model")
        .and_then(Value::as_object_mut)
        .ok_or_else(|| "the package has no scientific_model object".to_string())
}

fn array_mut<'a>(model: &'a mut Map<String, Value>, key: &str) -> &'a mut Vec<Value> {
    let entry = model.entry(key).or_insert_with(|| json!([]));
    if !entry.is_array() {
        *entry = json!([]);
    }
    entry.as_array_mut().expect("an array")
}

pub(crate) fn id_of(value: &Value) -> Option<&str> {
    value.get("id").and_then(Value::as_str)
}

fn parameter_mut<'a>(document: &'a mut Value, id: &str) -> Step<&'a mut Value> {
    let model = model_mut(document)?;
    array_mut(model, "parameters")
        .iter_mut()
        .find(|p| id_of(p) == Some(id))
        .ok_or_else(|| format!("the model has no population parameter `{id}`"))
}

/// Every id the model declares: parameters, individual parameters, random effects and blocks,
/// components and endpoints. A new id may be none of them.
pub(crate) fn declared_ids(document: &Value) -> BTreeSet<String> {
    let mut ids = BTreeSet::new();
    let model = &document["scientific_model"];
    for key in [
        "parameters",
        "individual_parameters",
        "components",
        "endpoints",
        "random_effects",
    ] {
        for entry in model[key].as_array().into_iter().flatten() {
            if let Some(id) = id_of(entry) {
                ids.insert(id.to_string());
            }
            for effect in entry["effects"].as_array().into_iter().flatten() {
                if let Some(effect) = effect.as_str() {
                    ids.insert(effect.to_string());
                }
            }
        }
    }
    ids
}

pub(crate) fn add_parameter(
    document: &mut Value,
    parameter: &NewParameter,
    role: &str,
) -> Step<()> {
    if declared_ids(document).contains(&parameter.id) {
        return Err(format!(
            "`{}` is already declared in the model",
            parameter.id
        ));
    }
    let entry = json!({
        "id": parameter.id,
        "value": parameter.value,
        "unit": {"symbol": parameter.unit},
        "domain": parameter.domain,
        "role": role,
    });
    array_mut(model_mut(document)?, "parameters").push(entry);
    Ok(())
}

fn add_plain_individual(
    document: &mut Value,
    parameter: &NewParameter,
    named: Option<&String>,
) -> Step<String> {
    let id = named
        .cloned()
        .unwrap_or_else(|| format!("{}_i", parameter.id));
    if declared_ids(document).contains(&id) {
        return Err(format!("`{id}` is already declared in the model"));
    }
    let entry = json!({
        "id": id,
        "unit": {"symbol": parameter.unit},
        "expression": {"op": "fixed", "id": parameter.id},
    });
    array_mut(model_mut(document)?, "individual_parameters").push(entry);
    Ok(id)
}

fn capabilities_mut(document: &mut Value) -> Step<&mut Vec<Value>> {
    let object = document
        .as_object_mut()
        .ok_or_else(|| "the package is not an object".to_string())?;
    Ok(array_mut(object, "capability_requirements"))
}

pub(crate) fn replace_capability(document: &mut Value, remove: &[&str], add: &[&str]) -> Step<()> {
    let capabilities = capabilities_mut(document)?;
    capabilities.retain(|c| !remove.iter().any(|r| c.as_str() == Some(r)));
    for word in add {
        if !capabilities.iter().any(|c| c.as_str() == Some(word)) {
            capabilities.push(json!(word));
        }
    }
    Ok(())
}

// ---- the operations ------------------------------------------------------------------------

fn set_covariance(document: &mut Value, row: &str, column: &str, value: f64) -> Step<()> {
    let model = model_mut(document)?;
    let blocks = array_mut(model, "random_effects");
    let block = blocks
        .iter_mut()
        .find(|b| {
            let effects: Vec<&str> = b["effects"]
                .as_array()
                .into_iter()
                .flatten()
                .filter_map(Value::as_str)
                .collect();
            effects.contains(&row) && effects.contains(&column)
        })
        .ok_or_else(|| format!("no random-effect block holds both `{row}` and `{column}`"))?;
    let effects: Vec<String> = block["effects"]
        .as_array()
        .into_iter()
        .flatten()
        .filter_map(Value::as_str)
        .map(String::from)
        .collect();
    let i = effects.iter().position(|e| e == row).expect("present");
    let j = effects.iter().position(|e| e == column).expect("present");
    let block_id = id_of(block).unwrap_or("?").to_string();
    // A block declared by its factor still carries an empty `covariance` list when written back,
    // so the factor, not the list's absence, is what says the block is not declared by its matrix.
    let by_factor = block
        .get("covariance_cholesky")
        .is_some_and(|f| !f.is_null());
    let matrix = block
        .get_mut("covariance")
        .filter(|_| !by_factor)
        .and_then(Value::as_array_mut)
        .ok_or_else(|| {
            format!("block `{block_id}` is not declared by `covariance`; set its factor with json_patch")
        })?;
    for (a, b) in [(i, j), (j, i)] {
        let cell = matrix
            .get_mut(a)
            .and_then(Value::as_array_mut)
            .and_then(|r| r.get_mut(b))
            .ok_or_else(|| format!("covariance cell ({a}, {b}) is not in the matrix"))?;
        *cell = json!(value);
    }
    Ok(())
}

fn add_peripheral(
    document: &mut Value,
    clearance: &NewParameter,
    volume: &NewParameter,
    individuals: Option<&[String; 2]>,
) -> Step<()> {
    add_parameter(document, clearance, "structural")?;
    add_parameter(document, volume, "structural")?;
    let q = add_plain_individual(document, clearance, individuals.map(|ids| &ids[0]))?;
    let vp = add_plain_individual(document, volume, individuals.map(|ids| &ids[1]))?;
    let peripheral = json!({"clearance": q, "volume": vp});
    let model = model_mut(document)?;
    let components = array_mut(model, "components");
    if components.len() != 1 {
        return Err(format!(
            "the model has {} structural components; a peripheral is added to exactly one",
            components.len()
        ));
    }
    let component = components[0]
        .as_object_mut()
        .ok_or_else(|| "the component is not an object".to_string())?;
    let kind = component
        .get("kind")
        .and_then(Value::as_str)
        .unwrap_or("")
        .to_string();
    match kind.as_str() {
        "mammillary_linear" => {
            component
                .entry("peripherals")
                .or_insert_with(|| json!([]))
                .as_array_mut()
                .ok_or_else(|| "peripherals is not an array".to_string())?
                .push(peripheral);
            Ok(())
        }
        "one_compartment_linear" => {
            let known: BTreeSet<&str> = [
                "kind",
                "id",
                "administration",
                "clearance",
                "volume",
                "absorption_rate",
            ]
            .into_iter()
            .collect();
            let other: Vec<&String> = component
                .keys()
                .filter(|k| !known.contains(k.as_str()) && !component[*k].is_null())
                .collect();
            if !other.is_empty() {
                return Err(format!(
                    "the one-compartment component declares {other:?}, which this operation \
                     does not carry into a mammillary component; author the two-compartment \
                     model with json_patch"
                ));
            }
            let administration = component
                .get("administration")
                .and_then(Value::as_str)
                .ok_or_else(|| {
                    "the one-compartment component declares a route set; add_peripheral \
                     carries only the single-route `administration` form"
                        .to_string()
                })?
                .to_string();
            let (dosing, remove, add): (Value, Vec<&str>, Vec<&str>) = match administration.as_str()
            {
                "extravascular_first_order" => {
                    let rate = component
                        .get("absorption_rate")
                        .and_then(Value::as_str)
                        .ok_or_else(|| {
                            "an extravascular_first_order component names its \
                                 absorption_rate"
                                .to_string()
                        })?;
                    (
                        json!({"mode": "depot", "depots": [
                            {"rate_constant": rate, "dosing": "bolus", "dose_fraction": null}
                        ]}),
                        vec!["pk.one_compartment", "route.extravascular_first_order"],
                        vec!["pk.mammillary_n_compartment", "pk.depot_absorption"],
                    )
                }
                "iv_bolus" | "infusion" => (
                    json!({"mode": "direct", "route": administration}),
                    vec!["pk.one_compartment"],
                    vec!["pk.mammillary_n_compartment"],
                ),
                other => return Err(format!("administration `{other}` is not known here")),
            };
            let id = component.get("id").cloned().unwrap_or(json!("PK"));
            let central_clearance = component.get("clearance").cloned().unwrap_or(Value::Null);
            let central_volume = component.get("volume").cloned().unwrap_or(Value::Null);
            *component = json!({
                "kind": "mammillary_linear",
                "id": id,
                "dosing": dosing,
                "central_clearance": central_clearance,
                "central_volume": central_volume,
                "peripherals": [peripheral],
            })
            .as_object()
            .expect("an object")
            .clone();
            replace_capability(document, &remove, &add)
        }
        other => Err(format!(
            "component kind `{other}` has no peripheral compartments to add to"
        )),
    }
}

const NORMAL_KINDS: [&str; 5] = [
    "additive_normal",
    "proportional_normal",
    "combined_normal",
    "power_normal",
    "combined_sd_normal",
];

fn set_residual_error(
    document: &mut Value,
    endpoint: &str,
    likelihood: &Value,
    new_parameters: &[NewParameter],
) -> Step<()> {
    let kind = likelihood
        .get("kind")
        .and_then(Value::as_str)
        .ok_or_else(|| "the likelihood names its kind".to_string())?;
    if !NORMAL_KINDS.contains(&kind) {
        return Err(format!(
            "`{kind}` is not one of the built-in normal kinds {NORMAL_KINDS:?}; write any other \
             likelihood with json_patch"
        ));
    }
    for parameter in new_parameters {
        add_parameter(document, parameter, "residual")?;
    }
    let model = model_mut(document)?;
    let endpoints = array_mut(model, "endpoints");
    let entry = endpoints
        .iter_mut()
        .find(|e| id_of(e) == Some(endpoint))
        .ok_or_else(|| format!("the model has no endpoint `{endpoint}`"))?;
    entry["likelihood"] = likelihood.clone();
    // A residual parameter no likelihood reads afterwards is removed.
    let read: BTreeSet<String> = endpoints
        .iter()
        .flat_map(|e| strings(&e["likelihood"]))
        .collect();
    let parameters = array_mut(model, "parameters");
    parameters.retain(|p| {
        p["role"].as_str() != Some("residual") || id_of(p).is_some_and(|id| read.contains(id))
    });
    Ok(())
}

pub(crate) fn strings(value: &Value) -> Vec<String> {
    match value {
        Value::String(s) => vec![s.clone()],
        Value::Array(items) => items.iter().flat_map(strings).collect(),
        Value::Object(map) => map.values().flat_map(strings).collect(),
        _ => Vec::new(),
    }
}

fn add_covariate_effect(
    document: &mut Value,
    individual: &str,
    covariate: &str,
    form: CovariateForm,
    reference: f64,
    coefficient: &NewParameter,
) -> Step<()> {
    if form == CovariateForm::Power && reference <= 0.0 {
        return Err(format!(
            "a power effect divides by its reference, which is {reference}"
        ));
    }
    add_parameter(document, coefficient, "structural")?;
    let theta = json!({"op": "fixed", "id": coefficient.id});
    let cov = json!({"op": "covariate", "id": covariate});
    let reference = json!({"op": "constant", "value": reference});
    let factor = match form {
        CovariateForm::Power => json!({
            "op": "pow",
            "base": {"op": "divide", "numerator": cov, "denominator": reference},
            "exponent": theta,
        }),
        CovariateForm::Linear => json!({
            "op": "add",
            "args": [
                {"op": "constant", "value": 1.0},
                {"op": "multiply", "args": [theta, {"op": "subtract", "left": cov, "right": reference}]},
            ],
        }),
        CovariateForm::Exponential => json!({
            "op": "exp",
            "arg": {"op": "multiply", "args": [theta, {"op": "subtract", "left": cov, "right": reference}]},
        }),
    };
    combine_individual(document, individual, factor, "multiply")?;
    replace_capability(document, &[], &["covariate.time_invariant"])
}

/// Combines an individual parameter's expression with `term` under `op` (`multiply` or `add`):
/// appended to a top-level node of that op, or the expression wrapped in a new one. The one
/// place a covariate effect is attached to a parameter (`add_covariate_effect`,
/// `add_covariate_term`).
pub(crate) fn combine_individual(
    document: &mut Value,
    individual: &str,
    term: Value,
    op: &str,
) -> Step<()> {
    let model = model_mut(document)?;
    let entry = array_mut(model, "individual_parameters")
        .iter_mut()
        .find(|p| id_of(p) == Some(individual))
        .ok_or_else(|| format!("the model has no individual parameter `{individual}`"))?;
    let expression = entry
        .get_mut("expression")
        .ok_or_else(|| format!("`{individual}` has no expression"))?;
    if expression["op"].as_str() == Some(op) && expression["args"].is_array() {
        expression["args"]
            .as_array_mut()
            .expect("an array")
            .push(term);
    } else {
        let inner = expression.take();
        *expression = json!({"op": op, "args": [inner, term]});
    }
    Ok(())
}
