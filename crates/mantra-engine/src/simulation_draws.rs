//! What a simulation's guards read and which draws a caller supplies (issue #326).
//!
//! A model event rule's guard reads what an endpoint assesses. By default (`prediction`) that is
//! the endpoint's prediction, a function of the parameters alone, so a guard decides the same in
//! simulation, evaluation and fitting. A simulation may instead read it `measured`: the prediction
//! with a residual draw, as a clinic reads a measured value. That draw is
//!
//! - the one a caller supplies at the guard's `(time, endpoint)` ([`SimulationDraws`]), else
//! - the residual draw of the subject's own record of that endpoint at that instant (a template
//!   record's `residual_error/row/<row>` stream, which a measured simulation draws every record
//!   on, or a grid record's `residual_error/grid/<row>`): the guard and the output row read one
//!   draw, else
//! - a draw on the guard's own stream, `model_event_guard/<rule>/<time>/<occurrence>`.
//!
//! Supplied draws (`mantra.simulation-draws/v1alpha1`) name, per subject, the random effects to
//! simulate at in place of a draw, and residual draws at `(time, endpoint)`, each `standardized`
//! (the standard normal of an additive or proportional error, `y = f + sigma z` or
//! `y = f (1 + sigma z)`) or `measured` (the value itself). A supplied residual replaces the draw of
//! the output row at that `(time, endpoint)` too, so a study can reproduce another simulator's
//! draws exactly. Measured reads exist only in simulation.

use std::cell::RefCell;
use std::collections::{BTreeMap, BTreeSet};
use std::rc::Rc;

use mantra_data::SubjectEvents;
use mantra_model::{ExecutableModelPlan, ResidualError};
use mantra_types::{MantraError, Result};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

use crate::rng::KeyedRng;

/// The schema tag of [`SimulationDraws`].
pub const SIMULATION_DRAWS_SCHEMA: &str = "mantra.simulation-draws/v1alpha1";

/// What a simulation's guards read, and the draws a caller supplies.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct DrawsRequest {
    #[serde(default)]
    pub guard_reads: GuardReads,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub supplied: Option<SimulationDraws>,
}

/// What a guard's `assessed` leaf reads in a simulation.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum GuardReads {
    /// The endpoint's prediction.
    #[default]
    Prediction,
    /// The prediction with a residual draw (module docs).
    Measured,
}

/// Draws a caller supplies to a simulation (module docs).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct SimulationDraws {
    pub schema: String,
    pub subjects: Vec<SubjectDraws>,
}

/// One subject's supplied draws.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct SubjectDraws {
    pub subject: String,
    /// The random effects to simulate at, by id: every effect of the model, or none.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub random_effects: BTreeMap<String, f64>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub residuals: Vec<ResidualDraw>,
}

/// A residual draw at `(time, endpoint)`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ResidualDraw {
    pub time: f64,
    pub endpoint: String,
    pub kind: DrawKind,
    pub value: f64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum DrawKind {
    /// The standard normal of an additive or proportional error.
    Standardized,
    /// The measured value itself.
    Measured,
}

impl SimulationDraws {
    /// Checks the draws against `plan`: the schema tag, unique subjects, every random effect or
    /// none, declared endpoints, finite values, and standardized draws on additive or proportional
    /// errors only.
    pub fn validate(&self, plan: &ExecutableModelPlan) -> Result<()> {
        if self.schema != SIMULATION_DRAWS_SCHEMA {
            return Err(MantraError::Validation(format!(
                "supplied draws declare schema `{}`, not `{SIMULATION_DRAWS_SCHEMA}`",
                self.schema
            )));
        }
        let mut seen = BTreeSet::new();
        let effects: BTreeSet<&str> = plan.eta_ids.iter().map(|id| id.0.as_str()).collect();
        for subject in &self.subjects {
            if !seen.insert(subject.subject.as_str()) {
                return Err(MantraError::Validation(format!(
                    "supplied draws name subject {} more than once",
                    subject.subject
                )));
            }
            let named: BTreeSet<&str> = subject.random_effects.keys().map(String::as_str).collect();
            if !named.is_empty() && named != effects {
                return Err(MantraError::Validation(format!(
                    "supplied draws for subject {} name the random effects {named:?}; a subject's \
                     draws name every effect of the model ({effects:?}) or none",
                    subject.subject
                )));
            }
            if let Some((id, value)) = subject
                .random_effects
                .iter()
                .find(|(_, value)| !value.is_finite())
            {
                return Err(MantraError::Validation(format!(
                    "supplied draws for subject {}: random effect {id} is {value}",
                    subject.subject
                )));
            }
            for draw in &subject.residuals {
                let endpoint = endpoint_index(plan, &draw.endpoint).ok_or_else(|| {
                    MantraError::Validation(format!(
                        "supplied draws for subject {} name endpoint {}, which the model does not \
                         declare",
                        subject.subject, draw.endpoint
                    ))
                })?;
                if !(draw.time.is_finite() && draw.value.is_finite()) {
                    return Err(MantraError::Validation(format!(
                        "supplied draws for subject {}: the draw at {} on {} is not finite",
                        subject.subject, draw.time, draw.endpoint
                    )));
                }
                if draw.kind == DrawKind::Standardized
                    && !matches!(
                        plan.endpoint_residual(endpoint),
                        ResidualError::Additive { .. } | ResidualError::Proportional { .. }
                    )
                {
                    return Err(MantraError::Unsupported(format!(
                        "supplied draws for subject {}: a standardized draw on endpoint {}, whose \
                         error is not additive or proportional normal; supply the measured value",
                        subject.subject, draw.endpoint
                    )));
                }
            }
        }
        Ok(())
    }

    pub(crate) fn subject(&self, id: &str) -> Option<&SubjectDraws> {
        self.subjects.iter().find(|subject| subject.subject == id)
    }
}

impl SubjectDraws {
    /// The supplied random effects in `plan`'s order, where the subject names them.
    pub(crate) fn eta(&self, plan: &ExecutableModelPlan) -> Option<Vec<f64>> {
        (!self.random_effects.is_empty()).then(|| {
            plan.eta_ids
                .iter()
                .map(|id| self.random_effects[&id.0])
                .collect()
        })
    }

    /// The measured value of the supplied draw at `(time, endpoint)` for a prediction under
    /// `residual`, where one is supplied.
    pub(crate) fn measured(
        &self,
        plan: &ExecutableModelPlan,
        time: f64,
        endpoint: usize,
        prediction: f64,
        residual: &ResidualError,
    ) -> Option<f64> {
        let id = &plan.model.endpoints[endpoint].id.0;
        let draw = self
            .residuals
            .iter()
            .find(|draw| draw.time == time && draw.endpoint == *id)?;
        Some(match (draw.kind, residual) {
            (DrawKind::Measured, _) => draw.value,
            (DrawKind::Standardized, ResidualError::Additive { sigma_add }) => {
                prediction + sigma_add * draw.value
            }
            (DrawKind::Standardized, ResidualError::Proportional { sigma_prop }) => {
                prediction * (1.0 + sigma_prop * draw.value)
            }
            (DrawKind::Standardized, _) => unreachable!("refused by validate"),
        })
    }
}

fn endpoint_index(plan: &ExecutableModelPlan, id: &str) -> Option<usize> {
    plan.model
        .endpoints
        .iter()
        .position(|endpoint| endpoint.id.0 == id)
}

/// The draws one simulated subject's guards read in measured mode: where its keyed streams are,
/// and what it was supplied.
#[derive(Debug, Clone)]
pub(crate) struct MeasuredReads {
    pub seed: u64,
    pub run_id: Option<String>,
    pub replicate: usize,
    pub subject: String,
    pub eta: Vec<f64>,
    pub grid_rows: BTreeSet<usize>,
    pub supplied: Option<SubjectDraws>,
}

thread_local! {
    static MEASURED: RefCell<Option<Rc<MeasuredReads>>> = const { RefCell::new(None) };
}

/// Runs `body` with this subject's guards reading measured values.
pub(crate) fn with_measured<R>(reads: MeasuredReads, body: impl FnOnce() -> R) -> R {
    let previous = MEASURED.with(|cell| cell.replace(Some(Rc::new(reads))));
    let result = body();
    MEASURED.with(|cell| *cell.borrow_mut() = previous);
    result
}

/// The measured reads in force, if a measured simulation runs on this thread.
pub(crate) fn measured() -> Option<Rc<MeasuredReads>> {
    MEASURED.with(|cell| cell.borrow().clone())
}

impl MeasuredReads {
    /// What endpoint `endpoint` measures at a guard of rule `rule` read at `time` (its
    /// `occurrence` among that rule's firings there), for `prediction` (module docs).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn assess(
        &self,
        plan: &ExecutableModelPlan,
        subject: &SubjectEvents,
        rule: &str,
        time: f64,
        occurrence: u32,
        endpoint: usize,
        prediction: f64,
    ) -> Result<f64> {
        let residual = plan.resolved_endpoint_residual(endpoint, &self.eta, &[])?;
        if !matches!(
            &*residual,
            ResidualError::Additive { .. }
                | ResidualError::Proportional { .. }
                | ResidualError::Combined { .. }
                | ResidualError::Power { .. }
                | ResidualError::CombinedSd { .. }
                | ResidualError::LogNormal { .. }
        ) || plan.uses_observed_lag()
        {
            return Err(MantraError::Unsupported(format!(
                "subject {}: model event rule {rule} reads endpoint {} measured, whose error is \
                 not a built-in normal-family error without an observed lag; read the prediction \
                 (issue #326)",
                self.subject, plan.model.endpoints[endpoint].id.0
            )));
        }
        if let Some(value) = self
            .supplied
            .as_ref()
            .and_then(|draws| draws.measured(plan, time, endpoint, prediction, &residual))
        {
            return Ok(value);
        }
        // The subject's own record of this endpoint at this instant, whose draw it shares.
        let record = subject.events.iter().find(|record| {
            record.time == time
                && crate::ode::is_observation_like(&record.event)
                && record_endpoint(plan, record) == Some(endpoint)
                && (self.grid_rows.contains(&record.source_row)
                    || matches!(
                        record.event,
                        mantra_data::EventKind::Observation { .. }
                            | mantra_data::EventKind::CensoredObservation { .. }
                    ))
        });
        let stream = match record {
            Some(record) if self.grid_rows.contains(&record.source_row) => {
                format!("residual_error/grid/{}", record.source_row)
            }
            Some(record) => format!("residual_error/row/{}", record.source_row),
            None => format!("model_event_guard/{rule}/{}/{occurrence}", time.to_bits()),
        };
        let mut rng = KeyedRng::new(
            self.seed,
            self.run_id.as_deref(),
            self.replicate,
            &self.subject,
            &stream,
        );
        crate::simulate::sample_observation_noise(&residual, prediction, &mut rng)
    }
}

fn record_endpoint(plan: &ExecutableModelPlan, record: &mantra_data::EventRecord) -> Option<usize> {
    match &record.endpoint {
        Some(id) => endpoint_index(plan, &id.0),
        None if plan.model.endpoints.len() == 1 => Some(0),
        None => None,
    }
}
