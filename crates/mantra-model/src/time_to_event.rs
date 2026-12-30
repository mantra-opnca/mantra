//! The event processes a `time_to_event` endpoint declares (issues #387 and #401): when a subject
//! is at risk, whether its events recur and on which clock, how an event is assessed, and which
//! terminal causes compete.
//!
//! The endpoint's prediction is the hazard and compilation adds its integral as a state. A
//! declared window (delayed entry, risk gaps, an assessment's bounds) gates that state's
//! derivative by a step the *data* fix: `h(t)` while the subject is at risk, zero outside. So one
//! state read at one record is the hazard accumulated over the risk window and nothing else:
//! nothing is formed by subtracting two accumulated hazards, no state is reset, and the step is a
//! #303 clock's definedness slot, which every derivative carrier already stops at and holds
//! constant between stops.
//!
//! With `G` the hazard accumulated at risk, the record's score is:
//!
//! | record | score |
//! | --- | --- |
//! | an event | `G - ln h` |
//! | an event of a recurrent process | `-ln h` |
//! | right-censored (the end of a recurrent process's follow-up) | `G` |
//! | left- or interval-censored, `I` the hazard over the window the event fell in | `G - ln(1 - exp(-I))` |
//! | an event of cause `k`, `h` the total | `G - ln h_k` |

use std::collections::BTreeSet;

use mantra_types::{MantraError, Result, SemanticId, Unit};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::clocks::{
    AnchorSelect, AnchorSelectName, AnchorSide, AnchoredClock, RiskWindow, TimeAnchor,
};
use crate::{
    CompiledComponent, ExecutableModelPlan, Expression, LikelihoodFamily, ObservationLikelihood,
    PredictionSource, ResidualError, ScientificModel, SelectComparison, StructuralComponent,
    TIME_TO_EVENT_STATE_PREFIX,
};

/// The suffix of the second state an assessed endpoint has: the hazard over the window an
/// interval- or left-censored event fell in.
const ASSESSED_WINDOW_SUFFIX: &str = "::assessed";

/// Marker series that take a subject out of the risk set and put it back (issue #401). Each
/// `suspend` occurrence opens a gap that the next `resume` closes; a gap left open lasts.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct RiskGaps {
    pub suspend: String,
    pub resume: String,
}

/// Whether a subject has one event or several (issue #401).
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum EventProcess {
    /// One event or one censoring per subject.
    #[default]
    Single,
    /// Exact repeated events, closed by one right-censored record at the end of the subject's
    /// follow-up. Conditional on the random effects and the past, the hazard is the intensity of
    /// the next event.
    Recurrent {
        clock: RecurrenceClock,
        /// Under the `gap` clock with a declared `entry`: the series whose one occurrence per
        /// subject is the last event before entry, from which the first gap runs. It may be the
        /// entry series itself, which states that entry renews the process.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        origin: Option<String>,
    },
}

impl EventProcess {
    pub(crate) fn is_single(&self) -> bool {
        matches!(self, Self::Single)
    }
}

/// Which clock a recurrent process's hazard runs on (issue #401). The hazard is the author's
/// expression; this declaration is what it is held to.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum RecurrenceClock {
    /// Time since the origin: an event does not renew the hazard's time.
    Total,
    /// Time since the last event: the hazard reads `time_since` its endpoint's last `event`.
    Gap,
}

/// Competing terminal causes (issue #401): the endpoint's prediction is the total hazard, and an
/// event record says which cause took the subject.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct CompetingCauses {
    /// The declared record value that carries an event's cause code.
    pub record_value: SemanticId,
    pub causes: Vec<EventCause>,
}

/// One terminal cause.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct EventCause {
    pub id: SemanticId,
    /// The number the record value holds for this cause.
    pub code: i64,
    /// The output port that is this cause's hazard.
    pub hazard: SemanticId,
}

/// A compiled `time_to_event` endpoint. The endpoint's prediction is the hazard;
/// `cumulative_state` is the compartment compilation added, the hazard integrated while the
/// subject is at risk.
#[derive(Debug, Clone, PartialEq)]
pub struct CompiledTimeToEvent {
    /// The compiled compartment's name (`__time_to_event::<endpoint>`).
    pub cumulative_state: SemanticId,
    /// Its index in the `generic_ode` component's state.
    pub cumulative_index: usize,
    /// The covariate naming each subject's end of follow-up, if declared.
    pub end_of_follow_up: Option<SemanticId>,
    /// The marker series that starts risk; the state start when none is declared.
    pub entry: Option<String>,
    pub risk_gaps: Option<RiskGaps>,
    pub process: EventProcess,
    /// The marker series of the assessments an event is observed at, if it is not observed
    /// exactly.
    pub assessments: Option<String>,
    pub causes: Option<CompiledCauses>,
}

impl CompiledTimeToEvent {
    /// Whether the hazard or the risk set reads the endpoint's own records.
    pub fn reads_records(&self) -> bool {
        self.is_recurrent()
            || self.entry.is_some()
            || self.risk_gaps.is_some()
            || self.assessments.is_some()
    }

    pub fn is_recurrent(&self) -> bool {
        !self.process.is_single()
    }

    /// Every marker series that shapes the subject's risk windows, its process's origin or its
    /// assessments.
    pub fn marker_series(&self) -> impl Iterator<Item = &str> {
        let origin = match &self.process {
            EventProcess::Single => None,
            EventProcess::Recurrent { origin, .. } => origin.as_deref(),
        };
        let gaps = self.risk_gaps.as_ref();
        [
            self.entry.as_deref(),
            gaps.map(|g| g.suspend.as_str()),
            gaps.map(|g| g.resume.as_str()),
            origin,
            self.assessments.as_deref(),
        ]
        .into_iter()
        .flatten()
    }
}

/// An endpoint's competing causes against the compiled output ports. A record that names a cause
/// reads that cause's hazard; every other record reads the total.
#[derive(Debug, Clone, PartialEq)]
pub struct CompiledCauses {
    pub record_value: SemanticId,
    /// The output port that is the total hazard.
    pub total: usize,
    pub causes: Vec<CompiledCause>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct CompiledCause {
    pub id: SemanticId,
    pub code: i64,
    pub output: usize,
}

impl CompiledCauses {
    /// The output port a record reads whose cause code is `code` (`None` when it names none).
    pub fn output_of(&self, code: Option<f64>, record: impl std::fmt::Display) -> Result<usize> {
        let Some(code) = code else {
            return Ok(self.total);
        };
        self.causes
            .iter()
            .find(|cause| cause.code as f64 == code)
            .map(|cause| cause.output)
            .ok_or_else(|| {
                MantraError::Validation(format!(
                    "{record} gives cause {code} in `{}`, which the endpoint does not declare; it \
                     declares {} (issue #401)",
                    self.record_value.0,
                    self.causes
                        .iter()
                        .map(|cause| format!("{} ({})", cause.code, cause.id.0))
                        .collect::<Vec<_>>()
                        .join(", ")
                ))
            })
    }
}

fn refuse(endpoint: &SemanticId, what: impl std::fmt::Display) -> MantraError {
    MantraError::Validation(format!(
        "time_to_event endpoint {}: {what} (issue #401)",
        endpoint.0
    ))
}

fn unsupported(endpoint: &SemanticId, what: impl std::fmt::Display) -> MantraError {
    MantraError::Unsupported(format!(
        "time_to_event endpoint {}: {what} (issue #401)",
        endpoint.0
    ))
}

/// The declared fields of one endpoint's `time_to_event` likelihood.
struct Declared<'a> {
    end_of_follow_up: &'a Option<SemanticId>,
    entry: &'a Option<String>,
    risk_gaps: &'a Option<RiskGaps>,
    process: &'a EventProcess,
    assessments: &'a Option<String>,
    causes: &'a Option<CompetingCauses>,
}

impl<'a> Declared<'a> {
    fn of(likelihood: &'a ObservationLikelihood) -> Option<Self> {
        match likelihood {
            ObservationLikelihood::TimeToEvent {
                end_of_follow_up,
                entry,
                risk_gaps,
                process,
                assessments,
                causes,
            } => Some(Self {
                end_of_follow_up,
                entry,
                risk_gaps,
                process,
                assessments,
                causes,
            }),
            _ => None,
        }
    }

    /// Whether risk is anything but the whole of the subject's time from the state start.
    fn is_gated(&self) -> bool {
        self.entry.is_some() || self.risk_gaps.is_some() || self.assessments.is_some()
    }

    /// Checks the declaration alone: no combination whose likelihood is not implemented passes.
    fn check(&self, endpoint: &SemanticId) -> Result<()> {
        let named = [
            ("entry", self.entry.as_ref()),
            ("assessments", self.assessments.as_ref()),
            (
                "risk_gaps.suspend",
                self.risk_gaps.as_ref().map(|gaps| &gaps.suspend),
            ),
            (
                "risk_gaps.resume",
                self.risk_gaps.as_ref().map(|gaps| &gaps.resume),
            ),
        ];
        for (field, series) in named {
            if series.is_some_and(|series| series.trim().is_empty()) {
                return Err(refuse(endpoint, format!("`{field}` names no series")));
            }
        }
        if let Some(gaps) = self.risk_gaps {
            if gaps.suspend == gaps.resume {
                return Err(refuse(
                    endpoint,
                    "`risk_gaps` suspends and resumes on one series; name two",
                ));
            }
        }
        let recurrent = !self.process.is_single();
        if recurrent && self.assessments.is_some() {
            return Err(unsupported(
                endpoint,
                "recurrent events are scored at their exact times; events counted between \
                 assessments of an intensity that depends on the last event need a likelihood of \
                 their own, which is not implemented",
            ));
        }
        if recurrent && self.causes.is_some() {
            return Err(unsupported(
                endpoint,
                "competing causes are terminal; recurrence ended by a competing event is not \
                 implemented",
            ));
        }
        if self.assessments.is_some() && self.causes.is_some() {
            return Err(unsupported(
                endpoint,
                "an event known only to lie between two assessments has no exact cause-specific \
                 hazard to read; interval-censored causes are not implemented",
            ));
        }
        if let EventProcess::Recurrent { clock, origin } = self.process {
            match (clock, origin, self.entry) {
                (RecurrenceClock::Gap, None, Some(_)) => {
                    return Err(refuse(
                        endpoint,
                        "a `gap` clock with a delayed `entry` needs `origin`, the series that \
                         gives the last event before entry (the entry series itself where entry \
                         renews the process)",
                    ))
                }
                (RecurrenceClock::Gap, Some(_), None) => {
                    return Err(refuse(
                        endpoint,
                        "`origin` is the last event before a delayed `entry`, which the endpoint \
                         does not declare; its first gap runs from the state start",
                    ))
                }
                (RecurrenceClock::Total, Some(_), _) => {
                    return Err(refuse(
                        endpoint,
                        "`origin` starts the first gap of a `gap` clock; a `total` clock has none",
                    ))
                }
                (RecurrenceClock::Gap, Some(origin), Some(_)) if origin.trim().is_empty() => {
                    return Err(refuse(endpoint, "`origin` names no series"))
                }
                _ => {}
            }
        }
        if let Some(causes) = self.causes {
            if causes.causes.len() < 2 {
                return Err(refuse(
                    endpoint,
                    "`causes` declares fewer than two causes; one cause is an ordinary event",
                ));
            }
            for (what, distinct) in [
                (
                    "id",
                    causes
                        .causes
                        .iter()
                        .map(|c| c.id.0.clone())
                        .collect::<BTreeSet<_>>(),
                ),
                (
                    "code",
                    causes.causes.iter().map(|c| c.code.to_string()).collect(),
                ),
                (
                    "hazard output",
                    causes.causes.iter().map(|c| c.hazard.0.clone()).collect(),
                ),
            ] {
                if distinct.len() != causes.causes.len() {
                    return Err(refuse(endpoint, format!("two causes share one {what}")));
                }
            }
        }
        Ok(())
    }
}

/// The internal clock that is defined exactly while the subject is in `window`'s risk set.
pub(crate) fn at_risk_clock(endpoint: &SemanticId, window: RiskWindow) -> Expression {
    Expression::TimeSince(Box::new(AnchoredClock {
        anchor: TimeAnchor::AtRisk {
            endpoint: endpoint.clone(),
            window,
        },
        select: AnchorSelect::Named(AnchorSelectName::Last),
        side: AnchorSide::After,
        // Never read: only the clock's definedness is, which has no unit.
        unit: Unit { symbol: "1".into() },
    }))
}

/// `1` while the subject is in `window`'s risk set and `0` outside it.
fn at_risk(endpoint: &SemanticId, window: RiskWindow) -> Expression {
    Expression::HasTimeAnchor {
        clock: Box::new(at_risk_clock(endpoint, window)),
    }
}

/// `hazard` inside the window and zero outside it. The hazard is not evaluated outside, so one
/// that has no value before entry (a power of the time since it) needs no guard of its own.
fn gated(hazard: &Expression, endpoint: &SemanticId, window: RiskWindow) -> Expression {
    Expression::Select {
        cmp: SelectComparison::Gt,
        lhs: Box::new(at_risk(endpoint, window)),
        rhs: Box::new(Expression::Constant { value: 0.0 }),
        then: Box::new(hazard.clone()),
        otherwise: Box::new(Expression::Constant { value: 0.0 }),
        smoothing: None,
    }
}

fn negate(arg: Expression) -> Expression {
    Expression::Negate { arg: Box::new(arg) }
}

fn minus(left: Expression, right: Expression) -> Expression {
    Expression::Subtract {
        left: Box::new(left),
        right: Box::new(right),
    }
}

/// `ln(1 - exp(-x))` for `x > 0`, as `ln(-expm1(-x))`. For a small `x` nothing cancels. For a large
/// one the value is `-exp(-x)` to an absolute rounding of one, which is what a term added to an
/// accumulated hazard needs, and its derivatives, built from `exp(-x) / -expm1(-x)`, keep their
/// relative digits. So one expression serves both tails, with no branch on the state.
pub fn log_one_minus_exp_minus(x: Expression) -> Expression {
    Expression::Log {
        arg: Box::new(negate(Expression::Expm1 {
            arg: Box::new(negate(x)),
        })),
    }
}

/// Every anchored clock in a serialized value whose anchor is of `kind`.
fn anchors_of<'a>(value: &'a Value, kind: &str, out: &mut Vec<(&'a str, &'a Value)>) {
    match value {
        Value::Object(map) => {
            if let (Some(op), Some(anchor)) =
                (map.get("op").and_then(Value::as_str), map.get("anchor"))
            {
                if anchor.get("kind").and_then(Value::as_str) == Some(kind) {
                    // The anchor inside is this clock's own, already counted.
                    out.push((op, value));
                    return;
                }
            } else if map.get("kind").and_then(Value::as_str) == Some(kind)
                && map.contains_key("endpoint")
                && map.len() <= 3
            {
                // An anchor a rule or a processed window names outside a clock.
                out.push(("", value));
            }
            map.values().for_each(|child| anchors_of(child, kind, out));
        }
        Value::Array(items) => items.iter().for_each(|child| anchors_of(child, kind, out)),
        _ => {}
    }
}

fn to_value<T: Serialize>(value: &T) -> Result<Value> {
    serde_json::to_value(value).map_err(|error| MantraError::Serialization(error.to_string()))
}

impl ScientificModel {
    /// Checks every read of an endpoint's own events (the `event` anchor): only the hazard of a
    /// recurrent endpoint reads them, from the left, so an event never changes what precedes it
    /// and never acts on the pharmacology.
    fn check_event_anchors(&self) -> Result<()> {
        let whole = to_value(self)?;
        let mut internal = Vec::new();
        anchors_of(&whole, "at_risk", &mut internal);
        if !internal.is_empty() {
            return Err(MantraError::Validation(
                "the `at_risk` anchor is compilation's own (issue #401); declare the \
                 time_to_event likelihood's `entry`, `risk_gaps` or `assessments` instead"
                    .into(),
            ));
        }
        let mut everywhere = Vec::new();
        anchors_of(&whole, "event", &mut everywhere);
        let mut in_hazards = 0;
        for endpoint in &self.endpoints {
            let Some(declared) = Declared::of(&endpoint.likelihood) else {
                continue;
            };
            let hazard = match &endpoint.prediction {
                PredictionSource::Output { id } => self
                    .interface
                    .iter()
                    .flat_map(|interface| &interface.outputs)
                    .find(|port| port.id == *id)
                    .map(|port| to_value(&port.expression))
                    .transpose()?,
                _ => None,
            };
            let mut own = Vec::new();
            if let Some(hazard) = &hazard {
                anchors_of(hazard, "event", &mut own);
            }
            in_hazards += own.len();
            let mut last = false;
            for (op, clock) in &own {
                let clock_error = |what: &str| Err(refuse(&endpoint.id, what));
                if clock["anchor"]["endpoint"].as_str() != Some(&endpoint.id.0) {
                    return Err(unsupported(
                        &endpoint.id,
                        "its hazard reads another endpoint's events; only its own are read",
                    ));
                }
                if *op != "time_since" {
                    return clock_error(
                        "its hazard reads the time until an event, which has not happened yet",
                    );
                }
                if clock["side"].as_str() != Some("before") {
                    return clock_error(
                        "its hazard reads an `event` clock with `side: after`, which would score \
                         an event by the hazard it renewed; read it with `side: before`",
                    );
                }
                last |= clock["select"].as_str() == Some("last");
            }
            match declared.process {
                EventProcess::Single if !own.is_empty() => {
                    return Err(refuse(
                        &endpoint.id,
                        "its hazard reads its own events, but its process is `single`: there is \
                         no hazard after the event",
                    ))
                }
                EventProcess::Recurrent {
                    clock: RecurrenceClock::Gap,
                    ..
                } if !last => {
                    return Err(refuse(
                        &endpoint.id,
                        "its `gap` clock is declared, but its hazard does not read `time_since` \
                         its `last` `event`",
                    ))
                }
                EventProcess::Recurrent {
                    clock: RecurrenceClock::Total,
                    ..
                } if last => return Err(refuse(
                    &endpoint.id,
                    "its hazard reads `time_since` its `last` `event`, which is a `gap` clock, \
                         but it declares `total`",
                )),
                _ => {}
            }
        }
        if everywhere.len() != in_hazards {
            return Err(MantraError::Unsupported(
                "an `event` anchor is read outside the output port that is its endpoint's hazard; \
                 an event acts on its own hazard only, never on another state, dose, rule or \
                 endpoint (issue #401)"
                    .into(),
            ));
        }
        Ok(())
    }

    /// Expands every `time_to_event` endpoint: the endpoint's prediction is the hazard, so its
    /// expression (the output port's, or the observed state) becomes the derivative of a
    /// compartment appended to the `generic_ode` component, starting at zero and gated by the
    /// declared risk windows, and the likelihood a `custom` one reading that state at the record
    /// (the module's table). A no-op clone when there are none.
    pub(crate) fn desugar_time_to_event_likelihoods(&self) -> Result<ScientificModel> {
        self.check_event_anchors()?;
        if !self
            .endpoints
            .iter()
            .any(|endpoint| Declared::of(&endpoint.likelihood).is_some())
        {
            return Ok(self.clone());
        }
        let mut model = self.clone();
        let output = |id: &SemanticId| {
            self.interface
                .iter()
                .flat_map(|interface| &interface.outputs)
                .find(|port| port.id == *id)
                .map(|port| &port.expression)
        };
        let [StructuralComponent::GenericOde {
            compartments,
            derivatives,
            ..
        }] = model.components.as_mut_slice()
        else {
            return Err(MantraError::Unsupported(
                "a time_to_event endpoint integrates its hazard as a state of the model's one generic_ode component (issue #387); this model has none"
                    .into(),
            ));
        };
        for endpoint in &mut model.endpoints {
            let Some(declared) = Declared::of(&endpoint.likelihood) else {
                continue;
            };
            declared.check(&endpoint.id)?;
            let hazard = match &endpoint.prediction {
                PredictionSource::Output { id } => output(id).cloned().ok_or_else(|| {
                    MantraError::Validation(format!(
                        "time_to_event endpoint {} reads output {}, which the model does not declare",
                        endpoint.id.0, id.0
                    ))
                })?,
                PredictionSource::Compartment { id } => Expression::State { id: id.clone() },
                PredictionSource::CentralConcentration => {
                    return Err(MantraError::Unsupported(format!(
                        "time_to_event endpoint {}: its prediction is its hazard, which must be an output port or a state of the generic_ode (issue #387), not central_concentration",
                        endpoint.id.0
                    )));
                }
            };
            if let Some(causes) = declared.causes {
                check_total_is_the_sum(&endpoint.id, &hazard, causes, &output)?;
            }
            let state = SemanticId(format!("{TIME_TO_EVENT_STATE_PREFIX}{}", endpoint.id.0));
            let mut add = |state: &SemanticId, derivative: Expression| -> Result<Expression> {
                if compartments.contains(state) {
                    return Err(MantraError::Validation(format!(
                        "compartment {} is reserved for time_to_event endpoint {}'s cumulative hazard",
                        state.0, endpoint.id.0
                    )));
                }
                compartments.push(state.clone());
                derivatives.push(derivative);
                Ok(Expression::State { id: state.clone() })
            };
            let cumulative = add(
                &state,
                if declared.is_gated() {
                    gated(&hazard, &endpoint.id, RiskWindow::Survived)
                } else {
                    hazard.clone()
                },
            )?;
            let assessed = declared
                .assessments
                .as_ref()
                .map(|_| -> Result<Expression> {
                    let window = add(
                        &SemanticId(format!("{}{ASSESSED_WINDOW_SUFFIX}", state.0)),
                        gated(&hazard, &endpoint.id, RiskWindow::Assessed),
                    )?;
                    Ok(minus(cumulative.clone(), log_one_minus_exp_minus(window)))
                })
                .transpose()?;
            let log_hazard = Expression::Log {
                arg: Box::new(Expression::Prediction),
            };
            endpoint.likelihood = ObservationLikelihood::Custom {
                support: Default::default(),
                parameters: Vec::new(),
                observed_nll: if declared.process.is_single() {
                    minus(cumulative.clone(), log_hazard)
                } else {
                    negate(log_hazard)
                },
                censored_nll: assessed.clone(),
                right_censored_nll: Some(Box::new(cumulative)),
                interval_censored_nll: assessed.map(Box::new),
                fisher_weight: None,
                expected_observation: None,
            };
        }
        Ok(model)
    }

    /// Marks every compiled endpoint whose authored likelihood is `time_to_event`, resolved
    /// against the restored model as the aggregate marking is: the family tag and the compiled
    /// process, which scoring, simulation and the predictive checks dispatch on.
    pub(crate) fn mark_time_to_event_endpoints(
        &self,
        plan: &mut ExecutableModelPlan,
    ) -> Result<()> {
        for (index, endpoint) in self.endpoints.iter().enumerate() {
            let Some(declared) = Declared::of(&endpoint.likelihood) else {
                continue;
            };
            let state = SemanticId(format!("{TIME_TO_EVENT_STATE_PREFIX}{}", endpoint.id.0));
            let CompiledComponent::GenericOde(ode) = &plan.kernel else {
                return Err(MantraError::Validation(format!(
                    "time_to_event endpoint {} did not compile to a generic_ode",
                    endpoint.id.0
                )));
            };
            let cumulative_index = ode
                .compartments
                .iter()
                .position(|id| *id == state)
                .ok_or_else(|| {
                    MantraError::Validation(format!(
                        "time_to_event endpoint {} has no compiled cumulative-hazard state",
                        endpoint.id.0
                    ))
                })?;
            let port = |id: &SemanticId| {
                plan.outputs
                    .iter()
                    .position(|port| port.id == *id)
                    .ok_or_else(|| {
                        refuse(&endpoint.id, format!("output {} was not compiled", id.0))
                    })
            };
            let causes = declared
                .causes
                .as_ref()
                .map(|causes| -> Result<CompiledCauses> {
                    let PredictionSource::Output { id } = &endpoint.prediction else {
                        return Err(refuse(
                            &endpoint.id,
                            "competing causes need the total hazard as an output port",
                        ));
                    };
                    Ok(CompiledCauses {
                        record_value: causes.record_value.clone(),
                        total: port(id)?,
                        causes: causes
                            .causes
                            .iter()
                            .map(|cause| {
                                Ok(CompiledCause {
                                    id: cause.id.clone(),
                                    code: cause.code,
                                    output: port(&cause.hazard)?,
                                })
                            })
                            .collect::<Result<_>>()?,
                    })
                })
                .transpose()?;
            let compiled = &mut plan.endpoints[index];
            let ResidualError::Custom(custom) = &mut compiled.residual else {
                return Err(MantraError::Validation(format!(
                    "time_to_event endpoint {} did not compile to a custom likelihood",
                    endpoint.id.0
                )));
            };
            custom.family = LikelihoodFamily::TimeToEvent;
            if causes.is_some() {
                // A record decides which hazard it reads, so a reader with no record finds no
                // output here and refuses by name, as for a spatial field's sensor table.
                compiled.output = None;
            }
            compiled.time_to_event = Some(CompiledTimeToEvent {
                cumulative_state: state,
                cumulative_index,
                end_of_follow_up: declared.end_of_follow_up.clone(),
                entry: declared.entry.clone(),
                risk_gaps: declared.risk_gaps.clone(),
                process: declared.process.clone(),
                assessments: declared.assessments.clone(),
                causes,
            });
        }
        Ok(())
    }
}

/// Holds the endpoint's prediction to the sum of its causes' hazards, term by term: a total that
/// left a cause out would score its events against a survival that does not know it.
fn check_total_is_the_sum<'a>(
    endpoint: &SemanticId,
    total: &Expression,
    causes: &CompetingCauses,
    output: &impl Fn(&SemanticId) -> Option<&'a Expression>,
) -> Result<()> {
    let mut hazards = causes
        .causes
        .iter()
        .map(|cause| {
            output(&cause.hazard).ok_or_else(|| {
                refuse(
                    endpoint,
                    format!(
                        "cause {} reads output {}, which the model does not declare",
                        cause.id.0, cause.hazard.0
                    ),
                )
            })
        })
        .collect::<Result<Vec<_>>>()?;
    let mismatch = || {
        refuse(
            endpoint,
            "its prediction is not the sum of its causes' hazards: write it as one `add` whose \
             terms are exactly the causes' output expressions",
        )
    };
    let Expression::Add { args } = total else {
        return Err(mismatch());
    };
    for term in args {
        let position = hazards
            .iter()
            .position(|hazard| *hazard == term)
            .ok_or_else(mismatch)?;
        hazards.swap_remove(position);
    }
    if hazards.is_empty() {
        Ok(())
    } else {
        Err(mismatch())
    }
}

impl ExecutableModelPlan {
    /// The competing causes endpoint `endpoint`'s records are read against, if it declares any.
    pub fn competing_causes(&self, endpoint: usize) -> Option<&CompiledCauses> {
        self.endpoints[endpoint]
            .time_to_event
            .as_ref()
            .and_then(|process| process.causes.as_ref())
    }

    /// Whether a record may decide which output its endpoint reads: a spatial field's sensor
    /// table (issue #22) or a set of competing causes (issue #401).
    pub fn records_select_outputs(&self) -> bool {
        !self.spatial_fields.is_empty()
            || (0..self.endpoints.len()).any(|index| self.competing_causes(index).is_some())
    }

    /// The refusal for a path that reads the prediction of an endpoint with competing causes
    /// without the record that says which.
    pub fn competing_causes_refusal(&self, endpoint: usize, path: &str) -> Option<MantraError> {
        self.competing_causes(endpoint).map(|_| {
            MantraError::Unsupported(format!(
                "endpoint `{}` reads the hazard of the cause its record names, which {path} does \
                 not (issue #401)",
                self.endpoints[endpoint].id.0
            ))
        })
    }
}
