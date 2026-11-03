//! Longitudinal FREM (issue #212, Stage 2): a covariate process described by a declared
//! parametric trajectory, measured with error, jointly with the response.
//!
//! A trajectory `q(t)` is one of two things (issue #216 added the second):
//!
//! - a **state**: a `generic_ode` compartment whose dynamics and initial value carry the
//!   trajectory's own parameters;
//! - a **curve**: an individual parameter that is an explicit function of a clock, such as
//!   `q_i(t) = q0_i + Emax_i t^h / (t50^h + t^h)`, observed through an output port that is exactly
//!   that parameter. Its parameters are ordinary fixed effects and random effects, and the
//!   response reads it as it reads any individual parameter, at every time the solver needs it.
//!
//! Either way the trajectory's parameters `alpha` (fixed effects) and `b_i` (subject-level random
//! effects, possibly none) are estimated jointly with the response. Its measurements are the event
//! document's
//! `covariate_measurement` records, which compiling the document lowers to observations of the
//! endpoint named by the covariate's id; [`ExecutableModelPlan::endpoint_index`] resolves that id
//! to the endpoint the trajectory declares, whose likelihood is the declared Gaussian
//! measurement error on an identity (`additive_normal`) or log (`log_normal`) scale. The joint
//! likelihood is then the ordinary Laplace integral over `(eta_i, b_i)` with the joint Omega: the
//! trajectory is evaluated by the same solver at every time the response needs it, with its
//! derivatives, and no trajectory is ever fitted alone and frozen.
//!
//! The section declares both ways the response may depend on the trajectory, and compilation
//! holds the model to them:
//!
//! - **structural dependence**: the response's dynamics or predictions read the trajectory
//!   state (`structural: true`), as clearance reading body weight does;
//! - **covariance-mediated association**: the response effects named in `associated_effects`
//!   share free Omega cells with the trajectory effects; every other cell between a trajectory
//!   effect and a response effect is a structural zero.
//!
//! The trajectory is one-way: its dynamics read no other state and no dose reaches it, and the
//! response reads its effects only through the state. A trajectory that declares both pathways
//! overlaps, which the fit checks for identifiability before it runs.

use std::collections::{BTreeMap, BTreeSet};

use mantra_types::{MantraError, Result, SemanticId};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

use crate::frem::{collect_reads, effect_groups};
use crate::{
    ExecutableModelPlan, InitialValueSource, ObservationLikelihood, PredictionSource,
    ScientificModel, StructuralComponent,
};

/// One covariate process the model describes by a trajectory measured with error.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct FremTrajectory {
    /// The event document's measured covariate (`measured_covariates`).
    pub covariate: SemanticId,
    /// The `generic_ode` state that is the latent trajectory `q(t)`, in the measured
    /// covariate's unit. Exactly one of `state` and `curve` is declared.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub state: Option<SemanticId>,
    /// The individual parameter that is the latent trajectory `q(t)` as an explicit function of a
    /// clock (issue #216), in the measured covariate's unit. Exactly one of `state` and `curve` is
    /// declared.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub curve: Option<SemanticId>,
    /// The endpoint the measurements are observations of: its prediction is the state itself
    /// (`compartment`), or an output port that is exactly the curve, and its likelihood is the
    /// measurement error on `scale`.
    pub endpoint: SemanticId,
    pub scale: FremMeasurementScale,
    pub domain: FremTrajectoryDomain,
    /// The trajectory's subject-level random effects `b_i`: exactly the effects it reads (a
    /// state's dynamics and initial value, or a curve's expression). Empty for a population curve
    /// whose fixed effects are estimated (issue #216); a trajectory that reads neither an effect
    /// nor a fixed effect is a known function of time, and refused.
    pub effects: Vec<SemanticId>,
    /// The response effects whose covariance with `effects` is estimated. Every other cell
    /// between a trajectory effect and a response effect must be a structural zero.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub associated_effects: Vec<SemanticId>,
    /// Whether the response reads the trajectory (its state, or its curve).
    pub structural: bool,
    /// The population parameters through which the response reads the trajectory (an exponent
    /// on weight, a slope): the structural coefficients the overlap check tests. Required with
    /// `structural`, empty without it; each must be a parameter the response reads.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub structural_parameters: Vec<SemanticId>,
    /// Where the trajectory starts (issue #303): the subject's state start, where a `generic_ode`
    /// takes its declared `initial_state`. Either that anchor, named, or an event time every
    /// subject's state start must equal. A curve's own clock is whatever its expression reads.
    pub time_origin: FremTimeOrigin,
    /// The interval the measurements may lie in; a measurement outside it is refused.
    pub window: FremObservationWindow,
}

/// Where a trajectory starts (issue #303): a declared event time, or the subject's own state start.
/// A number is checked against each subject's state start when the subject is evaluated; it never
/// moves the start.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, JsonSchema)]
#[serde(untagged)]
pub enum FremTimeOrigin {
    At(f64),
    Anchor { anchor: FremTimeAnchor },
}

impl<'de> Deserialize<'de> for FremTimeOrigin {
    fn deserialize<D: serde::Deserializer<'de>>(
        deserializer: D,
    ) -> std::result::Result<Self, D::Error> {
        let value = serde_json::Value::deserialize(deserializer)?;
        if let Some(time) = value.as_f64() {
            return Ok(Self::At(time));
        }
        #[derive(Deserialize)]
        #[serde(deny_unknown_fields)]
        struct Anchored {
            anchor: FremTimeAnchor,
        }
        serde_json::from_value::<Anchored>(value)
            .map(|anchored| Self::Anchor {
                anchor: anchored.anchor,
            })
            .map_err(|error| {
                serde::de::Error::custom(format!(
                    "a trajectory's time_origin is an event time or {{\"anchor\": \"state_start\"}} \
                     (issue #303): {error}"
                ))
            })
    }
}

/// The anchors a trajectory's time origin may name.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum FremTimeAnchor {
    /// The subject's `state_start` record, or event time zero where it declares none.
    StateStart,
}

/// The scale the measurement error is Gaussian on.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum FremMeasurementScale {
    /// `c = q(t) + delta`: an `additive_normal` endpoint.
    Identity,
    /// `ln c = ln q(t) + delta`: a `log_normal` endpoint, for a positive trajectory.
    Log,
}

/// The values the trajectory may take.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum FremTrajectoryDomain {
    Real,
    Positive,
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct FremObservationWindow {
    pub start: f64,
    pub end: f64,
}

/// What a compiled trajectory is in the plan.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum TrajectorySource {
    /// A `generic_ode` compartment.
    State(SemanticId),
    /// An individual parameter that is an explicit function of a clock (issue #216), and the
    /// output port the measurement endpoint observes it through.
    Curve {
        parameter: SemanticId,
        output: SemanticId,
    },
}

/// A compiled trajectory: indices into the plan's endpoints and random effects.
#[derive(Debug, Clone, PartialEq)]
pub struct CompiledFremTrajectory {
    pub covariate: SemanticId,
    pub source: TrajectorySource,
    pub endpoint: usize,
    pub endpoint_id: SemanticId,
    pub scale: FremMeasurementScale,
    pub domain: FremTrajectoryDomain,
    /// Indices into the plan's `eta_ids`.
    pub effects: Vec<usize>,
    pub associated_effects: Vec<usize>,
    pub structural: bool,
    pub structural_parameters: Vec<SemanticId>,
    /// The population parameters the trajectory itself reads (its `alpha`), whether estimated or
    /// held: a trajectory without random effects needs one of them estimated (issue #216).
    pub parameters: Vec<SemanticId>,
    pub window: FremObservationWindow,
    pub time_origin: FremTimeOrigin,
}

impl CompiledFremTrajectory {
    /// The trajectory's state, for a state trajectory.
    pub fn state(&self) -> Option<&SemanticId> {
        match &self.source {
            TrajectorySource::State(state) => Some(state),
            TrajectorySource::Curve { .. } => None,
        }
    }

    /// The trajectory's curve parameter, for a curve trajectory.
    pub fn curve(&self) -> Option<&SemanticId> {
        match &self.source {
            TrajectorySource::State(_) => None,
            TrajectorySource::Curve { parameter, .. } => Some(parameter),
        }
    }

    /// What the trajectory is, in words, for messages.
    pub fn describe(&self) -> String {
        match &self.source {
            TrajectorySource::State(state) => format!("state {}", state.0),
            TrajectorySource::Curve { parameter, .. } => format!("curve {}", parameter.0),
        }
    }

    /// Both pathways declared: the fit checks that they are identifiable apart.
    pub fn overlapping(&self) -> bool {
        self.structural && !self.associated_effects.is_empty()
    }
}

fn unsupported(message: String) -> MantraError {
    MantraError::Unsupported(message)
}

fn invalid(message: String) -> MantraError {
    MantraError::Validation(message)
}

type Read = (String, String);

/// The `(op, id)` pairs a value reads.
fn reads_of(value: &impl Serialize) -> Result<BTreeSet<Read>> {
    let value = serde_json::to_value(value)
        .map_err(|error| MantraError::Serialization(error.to_string()))?;
    let mut out = Vec::new();
    collect_reads(&value, &mut out);
    Ok(out
        .into_iter()
        .filter(|(_, field, _)| *field == "id")
        .map(|(op, _, id)| (op.to_owned(), id.to_owned()))
        .collect())
}

/// `reads` closed over the individual parameters it reads.
fn closed(reads: BTreeSet<Read>, individuals: &BTreeMap<String, BTreeSet<Read>>) -> BTreeSet<Read> {
    closed_stopping_at(reads, individuals, &BTreeSet::new())
}

/// `reads` closed over the individual parameters it reads, except those in `opaque`, which are
/// kept as reads and not expanded: a response that reads a trajectory curve reads the curve, not
/// the curve's own parameters and effects (issue #216).
fn closed_stopping_at(
    reads: BTreeSet<Read>,
    individuals: &BTreeMap<String, BTreeSet<Read>>,
    opaque: &BTreeSet<String>,
) -> BTreeSet<Read> {
    let mut all = reads.clone();
    let mut pending: Vec<Read> = reads.into_iter().collect();
    while let Some((op, id)) = pending.pop() {
        if op != "individual" || opaque.contains(&id) {
            continue;
        }
        if let Some(inner) = individuals.get(&id) {
            for read in inner {
                if all.insert(read.clone()) {
                    pending.push(read.clone());
                }
            }
        }
    }
    all
}

fn ids<'a>(reads: &'a BTreeSet<Read>, op: &'a str) -> impl Iterator<Item = &'a str> + 'a {
    reads
        .iter()
        .filter(move |(o, _)| o == op)
        .map(|(_, id)| id.as_str())
}

/// Compiles a model's trajectories against its desugared form (plain expressions only) and the
/// plan compiled from it.
pub(crate) fn compile_frem_trajectories(
    model: &ScientificModel,
    plan: &ExecutableModelPlan,
    declared: &[FremTrajectory],
    baseline_covariates: &BTreeSet<SemanticId>,
) -> Result<Vec<CompiledFremTrajectory>> {
    if declared.is_empty() {
        return Ok(Vec::new());
    }
    let [component] = &model.components[..] else {
        return Err(unsupported(
            "a FREM trajectory is a state or a curve of the model's one structural component"
                .into(),
        ));
    };
    let StructuralComponent::GenericOde {
        compartments,
        derivatives,
        dosing,
        initial_state,
        ..
    } = component
    else {
        return Err(unsupported(
            "a FREM trajectory is a `generic_ode` state or a curve read by a `generic_ode`; \
             compose the trajectory model with the response model (`mantra compose`) to put both \
             in one `generic_ode`"
                .into(),
        ));
    };
    let individuals: BTreeMap<String, BTreeSet<Read>> = model
        .individual_parameters
        .iter()
        .map(|p| Ok((p.id.0.clone(), reads_of(&p.expression)?)))
        .collect::<Result<_>>()?;
    let initial_reads = |state: &SemanticId| -> BTreeSet<Read> {
        match initial_state.get(state) {
            Some(InitialValueSource::Individual { id }) => {
                BTreeSet::from([("individual".to_owned(), id.0.clone())])
            }
            _ => BTreeSet::new(),
        }
    };
    let output_expression = |id: &SemanticId| {
        model
            .interface
            .as_ref()
            .and_then(|interface| interface.outputs.iter().find(|o| o.id == *id))
            .map(|output| &output.expression)
    };
    let subject_effects: BTreeSet<&SemanticId> = model
        .random_effects
        .iter()
        .filter(|block| block.level.is_subject())
        .flat_map(|block| block.effects.iter())
        .collect();
    let all_trajectory_effects: BTreeSet<&SemanticId> =
        declared.iter().flat_map(|t| t.effects.iter()).collect();
    let trajectory_states: BTreeSet<&SemanticId> =
        declared.iter().filter_map(|t| t.state.as_ref()).collect();
    let trajectory_curves: BTreeSet<String> = declared
        .iter()
        .filter_map(|t| t.curve.as_ref().map(|c| c.0.clone()))
        .collect();
    let measurement_endpoints: BTreeSet<&SemanticId> =
        declared.iter().map(|t| &t.endpoint).collect();
    let dosing_reads = serde_json::to_value(dosing)
        .map_err(|error| MantraError::Serialization(error.to_string()))?;
    let model_reads = reads_of(model)?;

    // What the response reads: every other state's dynamics and initial value, every other
    // endpoint's prediction and likelihood (with the output it reads), and the model-level
    // dose values; each closed over the individual parameters it reads, a trajectory curve
    // kept as a read of the curve itself.
    let mut response_roots = BTreeSet::new();
    for (compartment, derivative) in compartments.iter().zip(derivatives) {
        if trajectory_states.contains(compartment) {
            continue;
        }
        response_roots.extend(reads_of(derivative)?);
        response_roots.extend(initial_reads(compartment));
    }
    for endpoint in &model.endpoints {
        if measurement_endpoints.contains(&endpoint.id) {
            continue;
        }
        match &endpoint.prediction {
            PredictionSource::Compartment { id } => {
                response_roots.insert(("state".to_owned(), id.0.clone()));
            }
            PredictionSource::Output { id } => {
                if let Some(expression) = output_expression(id) {
                    response_roots.extend(reads_of(expression)?);
                }
            }
            PredictionSource::CentralConcentration => {}
        }
        response_roots.extend(reads_of(&endpoint.likelihood)?);
    }
    if let Some(values) = &model.dose_values {
        response_roots.extend(reads_of(values)?);
    }
    let response_reads = closed_stopping_at(response_roots, &individuals, &trajectory_curves);

    let mut seen_covariates = BTreeSet::new();
    let mut compiled = Vec::with_capacity(declared.len());
    for trajectory in declared {
        let name = &trajectory.covariate.0;
        let context = format!("FREM trajectory of {name}");
        if !seen_covariates.insert(&trajectory.covariate) {
            return Err(invalid(format!("{context} is declared more than once")));
        }
        if baseline_covariates.contains(&trajectory.covariate) {
            return Err(invalid(format!(
                "{context}: {name} is also a baseline FREM covariate; a covariate is either a \
                 baseline value or a process measured over time"
            )));
        }
        let origin = match trajectory.time_origin {
            FremTimeOrigin::At(time) if !time.is_finite() => {
                return Err(invalid(format!(
                    "{context} declares a time origin {time} that is not finite"
                )));
            }
            FremTimeOrigin::At(time) => time,
            // Each subject's own start; the window is checked against it per subject.
            FremTimeOrigin::Anchor { .. } => f64::NEG_INFINITY,
        };
        let window = trajectory.window;
        if !(window.start.is_finite()
            && window.end.is_finite()
            && window.start >= origin
            && window.end > window.start)
        {
            return Err(invalid(format!(
                "{context}'s observation window [{}, {}] must be finite, start at or after the \
                 time origin and end after it starts",
                window.start, window.end
            )));
        }
        if trajectory.scale == FremMeasurementScale::Log
            && trajectory.domain != FremTrajectoryDomain::Positive
        {
            return Err(invalid(format!(
                "{context} is measured on the log scale, so its domain must be `positive`"
            )));
        }
        // The endpoint observes the trajectory through the declared measurement error.
        let endpoint_index = plan
            .endpoints
            .iter()
            .position(|e| e.id == trajectory.endpoint)
            .ok_or_else(|| {
                invalid(format!(
                    "{context} names endpoint {}, which the model does not declare",
                    trajectory.endpoint.0
                ))
            })?;
        let endpoint = model
            .endpoints
            .iter()
            .find(|e| e.id == trajectory.endpoint)
            .expect("compiled endpoint is declared");
        let (source, own) = match (&trajectory.state, &trajectory.curve) {
            (Some(state), None) => {
                let own = compile_state_source(
                    &context,
                    state,
                    endpoint,
                    model,
                    compartments,
                    derivatives,
                    &dosing_reads,
                    &initial_reads,
                    &individuals,
                    &measurement_endpoints,
                )?;
                (TrajectorySource::State(state.clone()), own)
            }
            (None, Some(curve)) => {
                let (output, own) = compile_curve_source(
                    &context,
                    curve,
                    endpoint,
                    model,
                    &output_expression,
                    &individuals,
                    &measurement_endpoints,
                )?;
                (
                    TrajectorySource::Curve {
                        parameter: curve.clone(),
                        output,
                    },
                    own,
                )
            }
            (Some(_), Some(_)) | (None, None) => {
                return Err(invalid(format!(
                    "{context} declares {}; a trajectory is exactly one of a `state` and a \
                     `curve`",
                    if trajectory.state.is_some() {
                        "both a `state` and a `curve`"
                    } else {
                        "neither a `state` nor a `curve`"
                    }
                )));
            }
        };
        match (trajectory.scale, &endpoint.likelihood) {
            (FremMeasurementScale::Identity, ObservationLikelihood::AdditiveNormal { .. })
            | (FremMeasurementScale::Log, ObservationLikelihood::LogNormal { .. }) => {}
            (scale, _) => {
                return Err(unsupported(format!(
                    "{context}: the measurement error is additive Gaussian on the {} scale, so \
                     endpoint {} must be `{}` (issue #212 declares no other measurement model)",
                    match scale {
                        FremMeasurementScale::Identity => "identity",
                        FremMeasurementScale::Log => "log",
                    },
                    endpoint.id.0,
                    match scale {
                        FremMeasurementScale::Identity => "additive_normal",
                        FremMeasurementScale::Log => "log_normal",
                    }
                )))
            }
        }
        for other in &model.endpoints {
            if other.id == trajectory.covariate && other.id != trajectory.endpoint {
                return Err(invalid(format!(
                    "{context}: endpoint {} has the measured covariate's id, which resolves to \
                     the trajectory's endpoint {}; rename one",
                    other.id.0, trajectory.endpoint.0
                )));
            }
        }
        // A measured covariate is never known data.
        if ids(&model_reads, "covariate").any(|id| id == name.as_str()) {
            return Err(unsupported(format!(
                "the model reads measured covariate {name} as known data (a `covariate` \
                 expression); its values are measurements of the trajectory {}, which is what \
                 the model reads",
                match &source {
                    TrajectorySource::State(state) => format!("state {}", state.0),
                    TrajectorySource::Curve { parameter, .. } => format!("curve {}", parameter.0),
                }
            )));
        }
        let read_effects: BTreeSet<&str> = ids(&own, "random_effect").collect();
        let declared_effects: BTreeSet<&str> =
            trajectory.effects.iter().map(|e| e.0.as_str()).collect();
        let parameters: Vec<SemanticId> = ids(&own, "fixed")
            .map(|id| SemanticId(id.to_owned()))
            .collect();
        if trajectory.effects.is_empty() && read_effects.is_empty() && parameters.is_empty() {
            return Err(invalid(format!(
                "{context} reads no random effect and no population parameter; a trajectory \
                 with nothing to estimate is a known function of time"
            )));
        }
        if read_effects != declared_effects {
            return Err(invalid(format!(
                "{context} declares effects {declared_effects:?}, but {} reads \
                 {read_effects:?}: the declaration must name exactly the effects the trajectory \
                 reads",
                match &source {
                    TrajectorySource::State(_) => "its dynamics and initial value",
                    TrajectorySource::Curve { .. } => "its curve",
                }
            )));
        }
        for effect in &trajectory.effects {
            if !subject_effects.contains(effect) {
                return Err(unsupported(format!(
                    "{context}: effect {} is not a subject-level random effect",
                    effect.0
                )));
            }
        }
        if let Some(effect) =
            ids(&response_reads, "random_effect").find(|id| declared_effects.contains(id))
        {
            return Err(unsupported(format!(
                "{context}: the response reads trajectory effect {effect} directly; the response \
                 depends on the trajectory only through its {} (`structural`) or through \
                 the covariance of the effects (`associated_effects`), so a direct read would \
                 count the covariate's effect twice",
                match &source {
                    TrajectorySource::State(_) => "state",
                    TrajectorySource::Curve { .. } => "curve",
                }
            )));
        }
        let (read_word, read_id) = match &source {
            TrajectorySource::State(state) => ("state", state.0.as_str()),
            TrajectorySource::Curve { parameter, .. } => ("individual", parameter.0.as_str()),
        };
        let what = match &source {
            TrajectorySource::State(state) => format!("trajectory state {}", state.0),
            TrajectorySource::Curve { parameter, .. } => {
                format!("trajectory curve {}", parameter.0)
            }
        };
        let reads_trajectory = ids(&response_reads, read_word).any(|s| s == read_id);
        match (trajectory.structural, reads_trajectory) {
            (false, true) => {
                return Err(invalid(format!(
                    "{context}: the response reads {what} but the trajectory declares \
                     `structural: false`; declare the structural dependence"
                )))
            }
            (true, false) => {
                return Err(invalid(format!(
                    "{context} declares `structural: true`, but nothing the response computes \
                     reads {what}"
                )))
            }
            _ => {}
        }
        if trajectory.structural == trajectory.structural_parameters.is_empty() {
            return Err(invalid(format!(
                "{context}: `structural_parameters` names the parameters through which the \
                 response reads the trajectory, so it is required with `structural: true` and \
                 empty without it"
            )));
        }
        for parameter in &trajectory.structural_parameters {
            if !ids(&response_reads, "fixed").any(|id| id == parameter.0) {
                return Err(invalid(format!(
                    "{context} names structural parameter {}, which nothing the response \
                     computes reads",
                    parameter.0
                )));
            }
        }
        // The association is exactly the free cells between a trajectory effect and a response
        // effect.
        let mut free_partners: BTreeSet<&SemanticId> = BTreeSet::new();
        for block in model.random_effects.iter().filter(|b| b.level.is_subject()) {
            let groups = effect_groups(block);
            for (i, a) in block.effects.iter().enumerate() {
                if !trajectory.effects.contains(a) {
                    continue;
                }
                for (j, b) in block.effects.iter().enumerate() {
                    if all_trajectory_effects.contains(b) || groups[i] == usize::MAX {
                        continue;
                    }
                    if groups[i] == groups[j] {
                        free_partners.insert(b);
                    }
                }
            }
        }
        let associated: BTreeSet<&SemanticId> = trajectory.associated_effects.iter().collect();
        if let Some(effect) = associated.difference(&free_partners).next() {
            return Err(invalid(format!(
                "{context} declares an association with {}, but {}",
                effect.0,
                if trajectory.effects.is_empty() {
                    "the trajectory has no random effects to be associated with".to_owned()
                } else {
                    "every Omega cell between it and the trajectory effects is a structural zero"
                        .to_owned()
                }
            )));
        }
        if let Some(effect) = free_partners.difference(&associated).next() {
            return Err(invalid(format!(
                "{context}: Omega has a free cell between response effect {} and a trajectory \
                 effect, but `associated_effects` does not name it; declare the association, or \
                 separate the effects with `block_diagonal`",
                effect.0
            )));
        }
        let eta = |effect: &SemanticId| -> Result<usize> {
            plan.eta_ids
                .iter()
                .position(|id| id == effect)
                .ok_or_else(|| invalid(format!("{context}: effect {} is not compiled", effect.0)))
        };
        compiled.push(CompiledFremTrajectory {
            covariate: trajectory.covariate.clone(),
            source,
            endpoint: endpoint_index,
            endpoint_id: trajectory.endpoint.clone(),
            scale: trajectory.scale,
            domain: trajectory.domain,
            effects: trajectory.effects.iter().map(eta).collect::<Result<_>>()?,
            associated_effects: trajectory
                .associated_effects
                .iter()
                .map(eta)
                .collect::<Result<_>>()?,
            structural: trajectory.structural,
            structural_parameters: trajectory.structural_parameters.clone(),
            parameters,
            window,
            time_origin: trajectory.time_origin,
        });
    }
    Ok(compiled)
}

/// A state trajectory's own rules; returns what its dynamics and initial value read, closed.
#[allow(clippy::too_many_arguments)]
fn compile_state_source(
    context: &str,
    state: &SemanticId,
    endpoint: &crate::Endpoint,
    model: &ScientificModel,
    compartments: &[SemanticId],
    derivatives: &[crate::Expression],
    dosing_reads: &serde_json::Value,
    initial_reads: &dyn Fn(&SemanticId) -> BTreeSet<Read>,
    individuals: &BTreeMap<String, BTreeSet<Read>>,
    measurement_endpoints: &BTreeSet<&SemanticId>,
) -> Result<BTreeSet<Read>> {
    let Some(position) = compartments.iter().position(|c| c == state) else {
        return Err(invalid(format!(
            "{context} names state {}, which is not a compartment of the `generic_ode`",
            state.0
        )));
    };
    let StructuralComponent::GenericOde { initial_state, .. } = &model.components[0] else {
        unreachable!("the caller matched a generic_ode");
    };
    if !initial_state.contains_key(state) {
        return Err(invalid(format!(
            "{context}: state {} declares no `initial_state`; a trajectory's initial \
             condition is declared, never taken as zero",
            state.0
        )));
    }
    if endpoint.prediction != (PredictionSource::Compartment { id: state.clone() }) {
        return Err(invalid(format!(
            "{context}: endpoint {} must predict state {} itself (`compartment`); a \
             measurement observes the trajectory, not a function of it",
            endpoint.id.0, state.0
        )));
    }
    for other in &model.endpoints {
        if !measurement_endpoints.contains(&other.id)
            && other.prediction == (PredictionSource::Compartment { id: state.clone() })
        {
            return Err(invalid(format!(
                "{context}: endpoint {} observes trajectory state {} as a response; only the \
                 trajectory's measurement endpoint observes it",
                other.id.0, state.0
            )));
        }
    }
    // The trajectory's own dynamics: its parameters, read by its derivative and initial value.
    let mut own = reads_of(&derivatives[position])?;
    own.extend(initial_reads(state));
    let own = closed(own, individuals);
    if let Some(other) = ids(&own, "state").find(|s| *s != state.0) {
        return Err(unsupported(format!(
            "{context}: its dynamics read state {other}; the initial longitudinal scope is a \
             one-way covariate-to-response relationship, and response-to-covariate feedback \
             is not handled by a covariance block (issue #212)"
        )));
    }
    let mut dosing_strings = Vec::new();
    collect_strings(dosing_reads, &mut dosing_strings);
    if dosing_strings.iter().any(|s| *s == state.0) {
        return Err(unsupported(format!(
            "{context}: a dose route targets trajectory state {}; a treatment-driven \
             covariate is not handled by a covariance block (issue #212)",
            state.0
        )));
    }
    Ok(own)
}

/// A curve trajectory's own rules (issue #216); returns the output port the measurement endpoint
/// observes and what the curve reads, closed.
fn compile_curve_source<'m>(
    context: &str,
    curve: &SemanticId,
    endpoint: &crate::Endpoint,
    model: &'m ScientificModel,
    output_expression: &dyn Fn(&SemanticId) -> Option<&'m crate::Expression>,
    individuals: &BTreeMap<String, BTreeSet<Read>>,
    measurement_endpoints: &BTreeSet<&SemanticId>,
) -> Result<(SemanticId, BTreeSet<Read>)> {
    if !individuals.contains_key(&curve.0) {
        return Err(invalid(format!(
            "{context} names curve {}, which is not an individual parameter of the model",
            curve.0
        )));
    }
    let is_curve = |expression: &crate::Expression| matches!(expression, crate::Expression::Individual { id } if id == curve);
    let output = match &endpoint.prediction {
        PredictionSource::Output { id } if output_expression(id).is_some_and(is_curve) => {
            id.clone()
        }
        _ => {
            return Err(invalid(format!(
                "{context}: endpoint {} must predict an output port that is exactly curve {} \
                 (`{{\"op\": \"individual\", \"id\": \"{}\"}}`); a measurement observes the \
                 trajectory, not a function of it",
                endpoint.id.0, curve.0, curve.0
            )));
        }
    };
    for other in &model.endpoints {
        if measurement_endpoints.contains(&other.id) {
            continue;
        }
        if let PredictionSource::Output { id } = &other.prediction {
            if *id == output || output_expression(id).is_some_and(is_curve) {
                return Err(invalid(format!(
                    "{context}: endpoint {} observes trajectory curve {} as a response; only \
                     the trajectory's measurement endpoint observes it",
                    other.id.0, curve.0
                )));
            }
        }
    }
    let own = closed(
        BTreeSet::from([("individual".to_owned(), curve.0.clone())]),
        individuals,
    );
    if let Some((op, id)) = own
        .iter()
        .find(|(op, _)| matches!(op.as_str(), "state" | "processed" | "has_processed"))
    {
        return Err(unsupported(format!(
            "{context}: curve {} reads {op} {id}; a curve is an explicit function of time and \
             the trajectory's parameters, and response-to-covariate feedback is not handled by a \
             covariance block (issue #212)",
            curve.0
        )));
    }
    Ok((output, own))
}

fn collect_strings<'a>(value: &'a serde_json::Value, out: &mut Vec<&'a str>) {
    match value {
        serde_json::Value::String(s) => out.push(s),
        serde_json::Value::Array(items) => items.iter().for_each(|v| collect_strings(v, out)),
        serde_json::Value::Object(object) => object.values().for_each(|v| collect_strings(v, out)),
        _ => {}
    }
}

impl ExecutableModelPlan {
    /// The plan's FREM trajectories (issue #212, Stage 2); empty for a plan without any.
    pub fn frem_trajectories(&self) -> &[CompiledFremTrajectory] {
        &self.frem_trajectories
    }

    /// The trajectory of a measured covariate, if the plan declares one.
    pub fn frem_trajectory(&self, covariate: &str) -> Option<&CompiledFremTrajectory> {
        self.frem_trajectories
            .iter()
            .find(|trajectory| trajectory.covariate.0 == covariate)
    }
}
