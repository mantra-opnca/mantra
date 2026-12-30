//! Canonical long-form event representation and deterministic compilation.

use mantra_types::steady_state::SteadyStateRegimen;
use mantra_types::unit_definitions::{
    Conversion, ConversionBasis, ResolvedUnitDefinitions, UnitDefinitions,
};
pub use mantra_types::{CensoringDirection, CensoringLimits, DoseAdministration};
use mantra_types::{Diagnostic, MantraError, Result, SemanticId, Status, SubjectId};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::collections::{BTreeMap, BTreeSet};

pub mod adppk;
pub mod calendar;
pub mod dataset_codes;
pub mod declared_values;
pub mod replication;
pub use declared_values::{
    CovariateDeclaration, DeclaredValueType, DoseTagDeclaration, DoseTagValue, EventDeclarations,
    MeasuredCovariateDeclaration, MissingnessDeclaration, RecordValue, RecordValueDeclaration,
    SeriesDeclaration, SeriesValue, SummaryStatisticDeclaration, SummaryStatisticValue,
};

pub const EVENTS_SCHEMA: &str = "mantra.events/v1alpha5";
/// Read-only migration input: identical to v1alpha5 without series declarations, series events,
/// or dose tags, so it upgrades by version rewrite alone.
pub const V1ALPHA4_EVENTS_SCHEMA: &str = "mantra.events/v1alpha4";
pub const PREVIOUS_EVENTS_SCHEMA: &str = "mantra.events/v1alpha3";
pub const OLDER_EVENTS_SCHEMA: &str = "mantra.events/v1alpha2";
pub const LEGACY_EVENTS_SCHEMA: &str = "mantra.events/v1alpha1";
pub const DATA_BINDING_SCHEMA: &str = "mantra.data-binding/v1alpha2";
/// Read-only binding input: v1alpha2 without series or dose-tag column bindings.
pub const PREVIOUS_DATA_BINDING_SCHEMA: &str = "mantra.data-binding/v1alpha1";
pub const DATA_BINDING_REPORT_SCHEMA: &str = "mantra.data-binding-report/v1alpha2";

fn default_dose_administration_iv() -> DoseAdministration {
    DoseAdministration::Iv
}

/// Which side of a coincident dose/reset/infusion boundary an `EventKind::AnalysisProbe` reads
/// (issue #64). `Before` sorts strictly ahead of every real record at the same timestamp under
/// [`execution_order`]; `After` sorts strictly behind it.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum AnalysisProbeSide {
    Before,
    After,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum EventKind {
    Dose {
        administration: DoseAdministration,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        amount: Option<f64>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        rate: Option<f64>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        duration: Option<f64>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        lag: Option<f64>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        bioavailability: Option<f64>,
        /// Declared categorical dose attributes (issue #52), validated against the document's
        /// `dose_tags` declarations.
        #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
        tags: BTreeMap<String, DoseTagValue>,
    },
    /// An occurrence or value change of a declared event series (issues #52/#60). It carries no
    /// state action; occasion rules consume it, and it is never an implicit column read.
    SeriesEvent {
        series: String,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        value: Option<SeriesValue>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        missing: Option<String>,
    },
    /// The value of a declared time-invariant covariate (issue #60, Stage 1): "declared once", as
    /// opposed to a [`Self::SeriesEvent`], which may occur any number of times. Exactly one
    /// `CovariateValue` record per subject per declared covariate id is legal (checked at
    /// [`compile_records`] once records are grouped by subject); a second occurrence is an
    /// explicit error, never a silent overwrite. Carries no state action and never appears in the
    /// lowered execution stream, exactly like `SeriesEvent`.
    CovariateValue {
        covariate: String,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        value: Option<SeriesValue>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        missing: Option<String>,
    },
    /// A state action (issue #105): set the named compartments (empty = every compartment of the
    /// structural component) back to their declared initial amounts, evaluated at the reset time —
    /// zero for a compartment with no declared `initial_state`. It changes compartment amounts
    /// only: active infusions are input processes and continue, while dose-history kernels
    /// (absorption models) drop the history before the reset because that history is their state.
    /// A reset that shares a timestamp with any other state action needs explicit `order` on every
    /// such record, because reset-then-dose and dose-then-reset are different states.
    ///
    /// With `assignment` (issue #329, slice 3) the reset instead sets the states a `generic_ode`
    /// component's declared state assignment of that id names to the assignment's values,
    /// evaluated at the reset time, and leaves every other state as it is; `compartments` is then
    /// empty. Every other rule of a reset holds (order, infusions in force).
    ///
    /// With `steady_state` (issue #495) the reset instead sets the state to the periodic state of
    /// a regimen given for ever before it (see [`mantra_types::steady_state::SteadyStateRegimen`]);
    /// `compartments` and `assignment` are then absent. In its `replace` mode it also cancels what
    /// earlier doses left running or on its way, which no other reset does; an implied infusion
    /// that has not ended continues after it.
    Reset {
        #[serde(default, skip_serializing_if = "Vec::is_empty")]
        compartments: Vec<String>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        assignment: Option<String>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        steady_state: Option<Box<mantra_types::steady_state::SteadyStateRegimen>>,
    },
    /// Where the subject's state begins (issue #303): the declared `initial_state` is applied
    /// here, and parameters, covariates and clocks are evaluated at this signed event time. At
    /// most one per subject; every action and observation of the subject is at or after it. A
    /// subject without one starts at event time zero. It carries no state action of its own, so
    /// it is kept in the lowered execution stream (sorted ahead of every record sharing its time)
    /// only for a kernel to read [`SubjectEvents::state_start`] from.
    ///
    /// With `equilibrate` (issue #329, slice 3) the state begins at the dynamics' equilibrium
    /// from the declared initial state rather than at the declared state itself (see
    /// [`mantra_types::equilibration::StartEquilibration`]).
    StateStart {
        #[serde(default, skip_serializing_if = "Option::is_none")]
        equilibrate: Option<mantra_types::equilibration::StartEquilibration>,
    },
    /// What this record's event time is in civil terms (issue #303, Stage 4): the UTC `instant`
    /// (RFC 3339 with an offset) and the IANA `time_zone` calendar clocks are read in. At most one
    /// per subject; a calendar clock of a subject without one has no value. It carries no state
    /// action and never appears in the lowered execution stream.
    CalendarOrigin {
        instant: String,
        time_zone: String,
    },
    /// Legacy migration input only. Current documents serialize `Dose`.
    #[schemars(skip)]
    BolusDose {
        amount: f64,
    },
    /// First-order absorption from an extravascular depot (oral, subcutaneous, intramuscular,
    /// etc. — the kinetics are identical regardless of the physical route, so this is not
    /// oral-specific). `oral_dose` is accepted as a deserialization alias for documents written
    /// before this was renamed.
    #[serde(alias = "oral_dose")]
    #[schemars(skip)]
    ExtravascularDose {
        amount: f64,
    },
    #[schemars(skip)]
    InfusionStart {
        rate: f64,
        /// Legacy (`v1alpha1`-`v1alpha3`) documents carried these as bare `infusion_start`/
        /// `infusion_stop` records with no route at all; legacy semantics were always IV, so
        /// absence defaults to `Iv` rather than failing to deserialize.
        #[serde(default = "default_dose_administration_iv")]
        administration: DoseAdministration,
    },
    #[schemars(skip)]
    InfusionStop {
        rate: f64,
        #[serde(default = "default_dose_administration_iv")]
        administration: DoseAdministration,
    },
    /// Runtime-only marker inserted by `mantra_engine::occasions::lower_for_execution` at an
    /// occasion boundary (issue #52 Stage 2): carries no state action — state carries over
    /// exactly — and signals that the segment starting here uses occasion group `group`'s kappa.
    /// Unlike `InfusionStart`/`InfusionStop`, this never appears in any serialized document, past
    /// or present: it is not in the deserializer's `kind` allow-list at all, so any document
    /// naming it is rejected with "unknown event kind" rather than accepted as legacy input.
    #[schemars(skip)]
    OccasionSwitch {
        group: usize,
    },
    /// Runtime-only marker requesting the trajectory value at this time (issue #64), inserted only
    /// by `mantra_engine::derived_metrics::probe::lower_probes_for_execution`. Carries no state
    /// action, exactly like `OccasionSwitch`; unlike a `MissingObservation`, it never enters a
    /// likelihood, diagnostics denominator, source-row lineage, or `SimulationReport` — a kernel's
    /// forward loop answers it with an internal `TrajectoryPoint`, not a `Prediction`. `side`
    /// resolves the `event_side` rule when the probe's time coincides with a dose/reset/infusion
    /// boundary. Never in the deserializer's `kind` allow-list — any document naming it is
    /// rejected with "unknown event kind", exactly like `OccasionSwitch`.
    #[schemars(skip)]
    AnalysisProbe {
        side: AnalysisProbeSide,
    },
    Observation {
        value: f64,
    },
    /// A censored observation (issues #47/#82). `direction` states which limit bounds the
    /// unobserved value: `left` (`y < lloq`, the default, so every earlier document reads
    /// unchanged), `right` (`y > uloq`, e.g. an event-free time-to-event record) or `interval`
    /// (`lloq < y < uloq`). Exactly the limits the direction names are present.
    CensoredObservation {
        #[serde(default, skip_serializing_if = "CensoringDirection::is_left")]
        direction: CensoringDirection,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        lloq: Option<f64>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        uloq: Option<f64>,
    },
    /// An aggregate (summary-statistic) observation (issue #206): the record summarizes an
    /// underlying sample rather than being one observation of it, as in meta-analysis of summary
    /// data (MBMA). `value` is the record's own reported summary — the DV, usually a mean or a
    /// median — and `statistics` are the further declared summary values it reports about that
    /// sample: its size `n`, a reported SD or SE, a count below a reporting threshold, the
    /// threshold itself.
    ///
    /// This is a distinct record state, not an `Observation` with extra fields: what an aggregate
    /// record's likelihood scores, what a diagnostic residual means for it, and what simulating it
    /// requires are all different. Censoring *of the underlying sample* (`m` of `n` below a
    /// threshold) is carried here as declared statistics, never by also being a
    /// `CensoredObservation`, which says something else entirely — that this record's own value is
    /// unobserved.
    ///
    /// Whether the reported summary was itself observed is orthogonal to its being a summary, so
    /// this variant carries its own censoring limits rather than forcing a choice between the two
    /// states: `value` present is an observed summary; `value` absent with the limits its
    /// `direction` names is a summary known only to lie beyond a reporting limit (a study
    /// reporting "mean < LLOQ"), or a fully-censored sample (`n_censored == n`) with no retained
    /// observations to summarize. A record with neither a `value` nor any statistic is rejected,
    /// never silently skipped, and an observed summary may not also carry limits.
    AggregateObservation {
        #[serde(default, skip_serializing_if = "Option::is_none")]
        value: Option<f64>,
        #[serde(default, skip_serializing_if = "CensoringDirection::is_left")]
        direction: CensoringDirection,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        lloq: Option<f64>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        uloq: Option<f64>,
        #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
        statistics: BTreeMap<String, SummaryStatisticValue>,
    },
    MissingObservation,
    ExcludedObservation {
        value: Option<f64>,
        reason: String,
    },
    /// A measurement of a declared covariate process (issue #212, Stage 2): one observed value of
    /// a covariate that the model describes by a trajectory measured with error, or an explicit
    /// declared missing state for a scheduled measurement that was not taken. It is distinct from
    /// a [`Self::SeriesEvent`] (a known value change, which the model reads as data) and from a
    /// [`Self::CovariateValue`] (a value declared once): each record is its own observation, so
    /// equal-valued repeats stay separate and nothing is inferred from a change or from time.
    ///
    /// A document carries it; a compiled population never does. [`compile_event_document`] lowers
    /// each one to an observation-class record of the endpoint named by its covariate id — an
    /// `Observation` for a value, a `MissingObservation` for a declared missing state — which the
    /// model's FREM trajectory maps to its measurement endpoint, and the source row keeps the record's
    /// provenance. The record names no endpoint itself.
    CovariateMeasurement {
        covariate: String,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        value: Option<f64>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        missing: Option<String>,
    },
}

impl EventKind {
    /// A left-censored (BLQ) observation: `y < lloq`.
    pub fn left_censored(lloq: f64) -> Self {
        Self::CensoredObservation {
            direction: CensoringDirection::Left,
            lloq: Some(lloq),
            uloq: None,
        }
    }

    /// A right-censored observation: `y > uloq`.
    pub fn right_censored(uloq: f64) -> Self {
        Self::CensoredObservation {
            direction: CensoringDirection::Right,
            lloq: None,
            uloq: Some(uloq),
        }
    }

    /// An interval-censored observation: `lloq < y < uloq`.
    pub fn interval_censored(lloq: f64, uloq: f64) -> Self {
        Self::CensoredObservation {
            direction: CensoringDirection::Interval,
            lloq: Some(lloq),
            uloq: Some(uloq),
        }
    }

    fn validate(&self) -> Result<()> {
        if let Self::CalendarOrigin { instant, time_zone } = self {
            calendar::parse_instant(instant)?;
            calendar::time_zone(time_zone)?;
        }
        match self {
            Self::Dose {
                amount,
                rate,
                duration,
                lag,
                bioavailability,
                tags,
                ..
            } => {
                for key in tags.keys() {
                    if key.trim().is_empty() {
                        return Err(MantraError::Validation(
                            "dose tag keys cannot be empty".into(),
                        ));
                    }
                }
                for (name, value) in [
                    ("amount", *amount),
                    ("rate", *rate),
                    ("duration", *duration),
                ] {
                    if value.is_some_and(|value| !value.is_finite() || value <= 0.0) {
                        return Err(MantraError::Validation(format!(
                            "dose {name} must be positive and finite"
                        )));
                    }
                }
                if lag.is_some_and(|value| !value.is_finite() || value < 0.0) {
                    return Err(MantraError::Validation(
                        "dose lag must be non-negative and finite".into(),
                    ));
                }
                if bioavailability
                    .is_some_and(|value| !value.is_finite() || value <= 0.0 || value > 1.0)
                {
                    return Err(MantraError::Validation(
                        "dose bioavailability must lie in (0, 1]".into(),
                    ));
                }
                let supplied = [amount, rate, duration]
                    .into_iter()
                    .filter(|value| value.is_some())
                    .count();
                if supplied == 1 && amount.is_none() {
                    return Err(MantraError::Validation(
                        "dose may omit model-resolved fields, but an event-supplied rate or duration requires a second amount/rate/duration field".into(),
                    ));
                }
                if supplied == 3 {
                    let amount = amount.expect("counted");
                    let implied = rate.expect("counted") * duration.expect("counted");
                    let tolerance = 1e-9 * amount.abs().max(implied.abs()).max(1.0);
                    if (amount - implied).abs() > tolerance {
                        return Err(MantraError::Validation(
                            "inconsistent dose amount/rate/duration triple".into(),
                        ));
                    }
                }
                Ok(())
            }
            Self::SeriesEvent {
                series,
                value,
                missing,
            } => {
                if series.trim().is_empty() {
                    return Err(MantraError::Validation(
                        "series event requires a nonempty series id".into(),
                    ));
                }
                if value.is_some() && missing.is_some() {
                    return Err(MantraError::Validation(format!(
                        "series '{series}' event cannot carry both a value and a missing state"
                    )));
                }
                Ok(())
            }
            Self::CovariateValue {
                covariate,
                value,
                missing,
            } => {
                if covariate.trim().is_empty() {
                    return Err(MantraError::Validation(
                        "covariate value requires a nonempty covariate id".into(),
                    ));
                }
                if value.is_some() && missing.is_some() {
                    return Err(MantraError::Validation(format!(
                        "covariate '{covariate}' value cannot carry both a value and a missing state"
                    )));
                }
                Ok(())
            }
            Self::StateStart {
                equilibrate: Some(equilibrate),
            } => equilibrate.validate(),
            Self::Reset {
                compartments,
                assignment,
                steady_state,
            } => {
                if let Some(regimen) = steady_state {
                    if assignment.is_some() || !compartments.is_empty() {
                        return Err(MantraError::Validation(
                            "a steady-state reset sets every compartment to the periodic state \
                             and may name neither compartments nor an assignment (issue #495)"
                                .into(),
                        ));
                    }
                    regimen.validate()?;
                }
                if let Some(assignment) = assignment {
                    if assignment.trim().is_empty() {
                        return Err(MantraError::Validation(
                            "a reset's assignment id cannot be empty".into(),
                        ));
                    }
                    if !compartments.is_empty() {
                        return Err(MantraError::Validation(format!(
                            "a reset to assignment '{assignment}' sets the states the assignment \
                             names and may not name compartments too"
                        )));
                    }
                }
                let mut seen = BTreeSet::new();
                for name in compartments {
                    if name.trim().is_empty() {
                        return Err(MantraError::Validation(
                            "reset compartment names cannot be empty".into(),
                        ));
                    }
                    if !seen.insert(name.as_str()) {
                        return Err(MantraError::Validation(format!(
                            "reset names compartment '{name}' more than once"
                        )));
                    }
                }
                Ok(())
            }
            Self::BolusDose { amount } | Self::ExtravascularDose { amount }
                if !amount.is_finite() || *amount <= 0.0 =>
            {
                Err(MantraError::Validation(
                    "dose amount must be positive and finite".into(),
                ))
            }
            Self::InfusionStart { rate, .. } | Self::InfusionStop { rate, .. }
                if !rate.is_finite() || *rate <= 0.0 =>
            {
                Err(MantraError::Validation(
                    "infusion rate must be positive and finite".into(),
                ))
            }
            Self::Observation { value } if !value.is_finite() => {
                Err(MantraError::Validation("observation must be finite".into()))
            }
            Self::CensoredObservation {
                direction,
                lloq,
                uloq,
            } => direction.validate_limits(*lloq, *uloq),
            Self::AggregateObservation {
                value,
                direction,
                lloq,
                uloq,
                statistics,
            } => {
                if value.is_some_and(|value| !value.is_finite()) {
                    return Err(MantraError::Validation(
                        "aggregate observation value must be finite".into(),
                    ));
                }
                if value.is_none() && statistics.is_empty() {
                    return Err(MantraError::Validation(
                        "aggregate observation carries neither a reported value nor any summary \
statistic, so there is nothing for a likelihood to score"
                            .into(),
                    ));
                }
                for key in statistics.keys() {
                    if key.trim().is_empty() {
                        return Err(MantraError::Validation(
                            "summary statistic keys cannot be empty".into(),
                        ));
                    }
                }
                match value {
                    // An observed summary is not censored; carrying limits too would leave which
                    // branch scores it ambiguous.
                    Some(_) if lloq.is_some() || uloq.is_some() => Err(MantraError::Validation(
                        "an aggregate observation with a reported value cannot also carry \
censoring limits"
                            .into(),
                    )),
                    Some(_) => Ok(()),
                    None => direction.validate_limits(*lloq, *uloq),
                }
            }
            Self::CovariateMeasurement {
                covariate,
                value,
                missing,
            } => {
                if covariate.trim().is_empty() {
                    return Err(MantraError::Validation(
                        "a covariate measurement must name its covariate".into(),
                    ));
                }
                match (value, missing) {
                    (Some(value), None) if value.is_finite() => Ok(()),
                    (None, Some(state)) if !state.trim().is_empty() => Ok(()),
                    _ => Err(MantraError::Validation(format!(
                        "a measurement of covariate {covariate} carries exactly one of a finite \
value or a declared missing state; a blank is never read as missing"
                    ))),
                }
            }
            Self::ExcludedObservation { value, reason }
                if value.is_some_and(|value| !value.is_finite()) || reason.trim().is_empty() =>
            {
                Err(MantraError::Validation(
                    "excluded observation requires a nonempty reason and an optional finite value"
                        .into(),
                ))
            }
            _ => Ok(()),
        }
    }

    /// True for the observation-class records: observed, censored, aggregate, missing and
    /// excluded, and a covariate measurement (issue #212), which is an observation of its
    /// covariate's endpoint.
    pub fn is_observation(&self) -> bool {
        matches!(
            self,
            Self::Observation { .. }
                | Self::CensoredObservation { .. }
                | Self::AggregateObservation { .. }
                | Self::MissingObservation
                | Self::ExcludedObservation { .. }
                | Self::CovariateMeasurement { .. }
        )
    }

    fn is_series_event(&self) -> bool {
        matches!(self, Self::SeriesEvent { .. })
    }

    /// A declared covariate's value (issue #60, Stage 1) — mechanically like [`Self::is_series_event`]
    /// (no state action, dropped from the lowered execution stream), but declared once per subject
    /// rather than any number of times.
    fn is_covariate_value(&self) -> bool {
        matches!(self, Self::CovariateValue { .. })
    }

    /// True for a record that carries no state action and is dropped from the lowered execution
    /// stream: a series event or a covariate value.
    fn is_declared_value_only(&self) -> bool {
        self.is_series_event() || self.is_covariate_value() || self.is_calendar_origin()
    }

    /// A subject's declared calendar origin (issue #303), a declared value.
    pub fn is_calendar_origin(&self) -> bool {
        matches!(self, Self::CalendarOrigin { .. })
    }

    /// The subject's declared state start (issue #303), which is neither an action nor an
    /// observation nor a declared value.
    pub fn is_state_start(&self) -> bool {
        matches!(self, Self::StateStart { .. })
    }

    fn is_action(&self) -> bool {
        !self.is_observation() && !self.is_declared_value_only() && !self.is_state_start()
    }

    fn has_declared_values(&self) -> bool {
        match self {
            Self::SeriesEvent { .. }
            | Self::CovariateValue { .. }
            | Self::CovariateMeasurement { .. } => true,
            Self::Dose { tags, .. } => !tags.is_empty(),
            Self::AggregateObservation { statistics, .. } => !statistics.is_empty(),
            _ => false,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, JsonSchema)]
pub struct EventRecord {
    pub subject: SubjectId,
    pub time: f64,
    /// Required when a timestamp contains both a model action and an observation.
    pub order: Option<i32>,
    pub source_row: usize,
    /// The model endpoint an observation-class record belongs to (issue #46). Omitting it is
    /// legal only against a model that declares exactly one endpoint; against several, the
    /// engine rejects the record rather than guessing. Never valid on dose, reset or series
    /// records.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub endpoint: Option<SemanticId>,
    /// The record's declared scheduled (protocol) time, on the same axis and in the same unit as
    /// `time` (issue #303). Only an observation-class or dose record may carry one; it is never
    /// synthesized from the actual time, a visit or a window, and a model reads it only through
    /// `nominal_time`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub nominal_time: Option<f64>,
    /// The declared record values an observation-class record carries (issue #329), by id: each
    /// a number or an explicit declared missing state, validated against the document's
    /// `record_values` declarations. Empty for every other record, and omitted when empty, so a
    /// document without them keeps its bytes and fingerprint.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub record_values: BTreeMap<String, RecordValue>,
    #[serde(flatten)]
    pub event: EventKind,
}

impl EventRecord {
    /// Record-level validation: the event's own invariants plus the endpoint rules (issue #46) —
    /// an endpoint id is nonempty and appears only on observation-class records.
    fn validate(&self) -> Result<()> {
        self.event.validate()?;
        if let Some(nominal) = self.nominal_time {
            if !nominal.is_finite() {
                return Err(MantraError::Validation(format!(
                    "subject {} source row {}: nominal_time must be finite (issue #303)",
                    self.subject.0, self.source_row
                )));
            }
            if !(self.event.is_observation() || matches!(self.event, EventKind::Dose { .. })) {
                return Err(MantraError::Validation(format!(
                    "subject {} source row {}: only an observation or a dose record carries a \
nominal_time (issue #303)",
                    self.subject.0, self.source_row
                )));
            }
        }
        if let Some(endpoint) = &self.endpoint {
            if matches!(self.event, EventKind::CovariateMeasurement { .. }) {
                return Err(MantraError::Validation(format!(
                    "subject {} source row {}: a covariate measurement names its covariate, not an \
endpoint; the model maps the covariate to its measurement endpoint",
                    self.subject.0, self.source_row
                )));
            }
            if !self.event.is_observation() {
                return Err(MantraError::Validation(format!(
                    "subject {} source row {}: only observation records can name an endpoint",
                    self.subject.0, self.source_row
                )));
            }
            if endpoint.0.trim().is_empty() {
                return Err(MantraError::Validation(format!(
                    "subject {} source row {}: endpoint id cannot be empty",
                    self.subject.0, self.source_row
                )));
            }
        }
        if !self.record_values.is_empty()
            && (!self.event.is_observation()
                || matches!(
                    self.event,
                    EventKind::AggregateObservation { .. } | EventKind::CovariateMeasurement { .. }
                ))
        {
            return Err(MantraError::Validation(format!(
                "subject {} source row {}: only an observed, censored, missing or excluded \
observation carries record values (an aggregate record's are its summary statistics; issue #329)",
                self.subject.0, self.source_row
            )));
        }
        Ok(())
    }

    /// Whether the record is one a declared record value applies to: an observed, censored,
    /// missing or excluded observation (issue #329).
    pub fn carries_record_values(&self) -> bool {
        self.event.is_observation()
            && !matches!(
                self.event,
                EventKind::AggregateObservation { .. } | EventKind::CovariateMeasurement { .. }
            )
    }
}

#[derive(Deserialize)]
struct EventRecordUnchecked {
    subject: SubjectId,
    time: f64,
    order: Option<i32>,
    source_row: usize,
    #[serde(default)]
    endpoint: Option<SemanticId>,
    #[serde(default)]
    nominal_time: Option<f64>,
    #[serde(default)]
    record_values: BTreeMap<String, RecordValue>,
    #[serde(flatten)]
    event: EventKind,
}

impl<'de> Deserialize<'de> for EventRecord {
    fn deserialize<D>(deserializer: D) -> std::result::Result<Self, D::Error>
    where
        D: serde::Deserializer<'de>,
    {
        let value = serde_json::Value::deserialize(deserializer)?;
        let object = value
            .as_object()
            .ok_or_else(|| serde::de::Error::custom("event record must be an object"))?;
        let kind = object
            .get("kind")
            .and_then(serde_json::Value::as_str)
            .ok_or_else(|| serde::de::Error::custom("event record requires string kind"))?;
        let payload = match kind {
            "dose" => None,
            "bolus_dose" | "oral_dose" | "extravascular_dose" => Some("amount"),
            "infusion_start" | "infusion_stop" => Some("rate"),
            "observation" => Some("value"),
            "censored_observation" => None,
            "aggregate_observation" => None,
            "missing_observation" => None,
            "excluded_observation" => None,
            "series_event" => None,
            "covariate_value" => None,
            "covariate_measurement" => None,
            "reset" => None,
            "state_start" => None,
            "calendar_origin" => None,
            _ => {
                return Err(serde::de::Error::custom(format!(
                    "unknown event kind {kind}"
                )))
            }
        };
        let observation_kind = matches!(
            kind,
            "observation"
                | "censored_observation"
                | "aggregate_observation"
                | "missing_observation"
                | "excluded_observation"
        );
        for key in object.keys() {
            let permitted = matches!(
                key.as_str(),
                "subject" | "time" | "order" | "source_row" | "kind"
            ) || (key == "endpoint" && observation_kind)
                || (key == "nominal_time" && (observation_kind || kind == "dose"))
                || (key == "record_values" && observation_kind && kind != "aggregate_observation")
                || payload == Some(key.as_str())
                || (kind == "dose"
                    && matches!(
                        key.as_str(),
                        "administration"
                            | "amount"
                            | "rate"
                            | "duration"
                            | "lag"
                            | "bioavailability"
                            | "tags"
                    ))
                || (kind == "series_event"
                    && matches!(key.as_str(), "series" | "value" | "missing"))
                || (matches!(kind, "covariate_value" | "covariate_measurement")
                    && matches!(key.as_str(), "covariate" | "value" | "missing"))
                || (kind == "reset"
                    && matches!(key.as_str(), "compartments" | "assignment" | "steady_state"))
                || (kind == "state_start" && key.as_str() == "equilibrate")
                || (kind == "calendar_origin" && matches!(key.as_str(), "instant" | "time_zone"))
                || (kind == "excluded_observation" && matches!(key.as_str(), "value" | "reason"))
                || (kind == "censored_observation"
                    && matches!(key.as_str(), "direction" | "lloq" | "uloq"))
                || (kind == "aggregate_observation"
                    && matches!(
                        key.as_str(),
                        "value" | "direction" | "lloq" | "uloq" | "statistics"
                    ));
            if !permitted {
                return Err(serde::de::Error::custom(format!(
                    "unknown field {key} in {kind} event record"
                )));
            }
        }
        let unchecked: EventRecordUnchecked =
            serde_json::from_value(value).map_err(serde::de::Error::custom)?;
        Ok(Self {
            subject: unchecked.subject,
            time: unchecked.time,
            order: unchecked.order,
            source_row: unchecked.source_row,
            endpoint: unchecked.endpoint,
            nominal_time: unchecked.nominal_time,
            record_values: unchecked.record_values,
            event: unchecked.event,
        })
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct CanonicalEventDocument {
    pub schema_version: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub units: Option<CanonicalEventUnits>,
    /// Declared event series (issues #52/#60).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub series: Vec<SeriesDeclaration>,
    /// Declared categorical dose tags (issue #52).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub dose_tags: Vec<DoseTagDeclaration>,
    /// Declared summary statistics reported by aggregate observations (issue #206).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub summary_statistics: Vec<SummaryStatisticDeclaration>,
    /// Declared time-invariant covariates (issue #60, Stage 1).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub covariates: Vec<CovariateDeclaration>,
    /// Declared covariates measured with error (issue #212, Stage 2).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub measured_covariates: Vec<MeasuredCovariateDeclaration>,
    /// Declared per-record values of observation-class records (issue #329).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub record_values: Vec<RecordValueDeclaration>,
    /// What event time zero means (issue #303). Without it no record may be at a negative time
    /// and every subject's state begins at zero unless it declares a `state_start`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub timeline: Option<Timeline>,
    /// The unit definitions (issue #240) the document's units are read under: an annotation
    /// naming a declared substance (`nmol{morphine}/L`) is part of the unit. Written by a binding
    /// whose profile names them; a model's own definitions must agree with them where both
    /// declare a substance.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub unit_definitions: Option<UnitDefinitions>,
    /// What the document's `reset` records meant in the data they were bound from (issue #495),
    /// written by a binding whose profile declares it. Absent, the resets were authored and mean
    /// what `reset` means. Read where the events meet a model (`mantra_engine::unit_boundary`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub resets: Option<ResetDeclaration>,
    /// The dose records whose source says the model gives the infusion's rate or duration (issue
    /// #495), written by a binding with `rate_codes`. Read where the events meet a model, which
    /// is refused unless it gives the quantity: it would otherwise take the dose at once.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub model_infusions: Vec<dataset_codes::ModelInfusion>,
    pub records: Vec<EventRecord>,
}

/// What a reset lowered from another tool's data went to (issue #495, decision 2 of
/// `docs/reset-steady-state-conventions.md`). NONMEM's `EVID = 3` sets every amount to zero;
/// rxode2's, and MANTRA's own `reset`, set every compartment to its declared initial amount. The
/// two agree only where the model declares no initial amount, so the difference is stated, never
/// hidden: a binding writes the meaning its source had, and a reader that meets a model refuses
/// `zero` against a model with a declared initial amount by name, because the model has no such
/// reset. A bound reset after a dose the model delays by a lag is refused too: whether that dose
/// had arrived is the model's to say, and no source read says what its reset did with it.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ResetDeclaration {
    pub to: ResetTarget,
}

/// Where a bound reset sets every compartment (issue #495).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum ResetTarget {
    /// To its declared initial amount, evaluated at the reset time; zero where none is declared.
    /// What MANTRA's `reset` does, and rxode2's reading.
    DeclaredInitial,
    /// To zero, NONMEM's reading. The same state as `declared_initial` only for a model that
    /// declares no initial amount; refused by name against one that does.
    Zero,
}

/// The event document's time axis (issue #303): what its zero is. Times before the origin are
/// negative and legal; a subject's state begins at its `state_start` record, wherever that is.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Timeline {
    pub origin: TimelineOrigin,
}

/// The named event that event time zero is (`first_dose`, `randomization`, ...).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct TimelineOrigin {
    /// The nonempty name of the event that time zero is (`first_dose`, `randomization`).
    pub name: String,
    /// A free-text account of the origin. Absent, the name alone states it.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub description: Option<String>,
}

impl Timeline {
    pub fn validate(&self) -> Result<()> {
        if self.origin.name.trim().is_empty() {
            return Err(MantraError::Validation(
                "a timeline origin needs a nonempty name (issue #303)".into(),
            ));
        }
        Ok(())
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct CanonicalEventUnits {
    pub time: String,
    pub amount: String,
    pub concentration: String,
}

impl CanonicalEventDocument {
    /// This document's declarations with `population`'s records, subject by subject: the event
    /// document of a population built from this one (a simulated replicate of its design).
    pub fn with_population_records(&self, population: &SegmentedPopulation) -> Self {
        Self {
            records: population
                .subjects
                .iter()
                .flat_map(|subject| subject.events.iter().cloned())
                .collect(),
            ..self.clone()
        }
    }

    pub fn validate_version(&self) -> Result<()> {
        if self.schema_version != EVENTS_SCHEMA {
            return Err(MantraError::Validation(format!(
                "unsupported events schema version {}",
                self.schema_version
            )));
        }
        if self.units.as_ref().is_some_and(|units| {
            units.time.trim().is_empty()
                || units.amount.trim().is_empty()
                || units.concentration.trim().is_empty()
        }) {
            return Err(MantraError::Validation(
                "canonical event units cannot be empty".into(),
            ));
        }
        // Declared unit definitions (issue #240) are read as declared or refused, and the
        // document's own units must read under them (a substance annotation on a mass or amount).
        let definitions = ResolvedUnitDefinitions::from_optional(self.unit_definitions.as_ref())?;
        if let Some(units) = &self.units {
            if !definitions.is_empty() {
                for (what, symbol) in [
                    ("time", &units.time),
                    ("amount", &units.amount),
                    ("concentration", &units.concentration),
                ] {
                    definitions.read(symbol).map_err(|e| {
                        MantraError::Validation(format!("canonical {what} unit: {e}"))
                    })?;
                }
            }
        }
        if self.records.iter().any(|record| {
            matches!(
                record.event,
                EventKind::BolusDose { .. }
                    | EventKind::ExtravascularDose { .. }
                    | EventKind::InfusionStart { .. }
                    | EventKind::InfusionStop { .. }
            )
        }) {
            return Err(MantraError::Validation(
                "current event documents must use the unified dose event".into(),
            ));
        }
        let declarations = self.declarations();
        declarations.validate()?;
        for record in &self.records {
            record.validate()?;
            validate_declared_values(&declarations, &record.event)?;
            if record.carries_record_values() {
                declarations
                    .validate_record_values(
                        record.endpoint.as_ref().map(|e| e.0.as_str()),
                        &record.record_values,
                    )
                    .map_err(|error| {
                        MantraError::Validation(format!(
                            "subject {} source row {}: {error}",
                            record.subject.0, record.source_row
                        ))
                    })?;
            }
        }
        Ok(())
    }

    pub fn declarations(&self) -> EventDeclarations {
        EventDeclarations {
            series: self.series.clone(),
            dose_tags: self.dose_tags.clone(),
            summary_statistics: self.summary_statistics.clone(),
            covariates: self.covariates.clone(),
            measured_covariates: self.measured_covariates.clone(),
            record_values: self.record_values.clone(),
        }
    }
}

fn validate_declared_values(declarations: &EventDeclarations, event: &EventKind) -> Result<()> {
    match event {
        EventKind::SeriesEvent {
            series,
            value,
            missing,
        } => declarations.validate_series_record(series, value.as_ref(), missing.as_deref()),
        EventKind::CovariateValue {
            covariate,
            value,
            missing,
        } => declarations.validate_covariate_record(covariate, value.as_ref(), missing.as_deref()),
        EventKind::Dose { tags, .. } => declarations.validate_dose_tags(tags),
        EventKind::CovariateMeasurement {
            covariate,
            value,
            missing,
        } => declarations.validate_measurement_record(covariate, *value, missing.as_deref()),
        EventKind::AggregateObservation { statistics, .. } => {
            declarations.validate_summary_statistics(statistics)
        }
        _ => Ok(()),
    }
}

fn migrate_legacy_dose_events(records: Vec<EventRecord>) -> Result<Vec<EventRecord>> {
    let mut migrated = Vec::with_capacity(records.len());
    // Legacy start/stop records described changes in total input rate, so matching only equal
    // rates is incorrect when concurrent infusions stop partially. Consume active starts FIFO;
    // each consumed portion becomes one finite unified dose and no source action is discarded.
    let mut active: BTreeMap<SubjectId, Vec<(EventRecord, f64)>> = BTreeMap::new();
    for mut record in records {
        match record.event {
            EventKind::BolusDose { amount } => {
                record.event = EventKind::Dose {
                    administration: DoseAdministration::Iv,
                    amount: Some(amount),
                    rate: None,
                    duration: None,
                    lag: None,
                    bioavailability: None,
                    tags: BTreeMap::new(),
                };
                migrated.push(record);
            }
            EventKind::ExtravascularDose { amount } => {
                record.event = EventKind::Dose {
                    administration: DoseAdministration::Extravascular,
                    amount: Some(amount),
                    rate: None,
                    duration: None,
                    lag: None,
                    bioavailability: None,
                    tags: BTreeMap::new(),
                };
                migrated.push(record);
            }
            EventKind::InfusionStart { rate, .. } => {
                active
                    .entry(record.subject.clone())
                    .or_default()
                    .push((record, rate));
            }
            EventKind::InfusionStop { rate, .. } => {
                let starts = active.get_mut(&record.subject).ok_or_else(|| {
                    MantraError::Validation(format!(
                        "legacy infusion stop at source row {} exceeds the active rate",
                        record.source_row
                    ))
                })?;
                let mut remaining_stop = rate;
                while remaining_stop > 1e-12 && !starts.is_empty() {
                    let consumed = remaining_stop.min(starts[0].1);
                    let (mut start, _) = starts[0].clone();
                    let duration = record.time - start.time;
                    if !duration.is_finite() || duration <= 0.0 {
                        return Err(MantraError::Validation(format!(
                            "legacy infusion stop at source row {} must follow its start",
                            record.source_row
                        )));
                    }
                    start.event = EventKind::Dose {
                        administration: DoseAdministration::Iv,
                        amount: Some(consumed * duration),
                        rate: Some(consumed),
                        duration: Some(duration),
                        lag: None,
                        bioavailability: None,
                        tags: BTreeMap::new(),
                    };
                    migrated.push(start);
                    starts[0].1 -= consumed;
                    remaining_stop -= consumed;
                    if starts[0].1 <= 1e-12 {
                        starts.remove(0);
                    }
                }
                if remaining_stop > 1e-12 {
                    return Err(MantraError::Validation(format!(
                        "legacy infusion stop at source row {} exceeds the active rate",
                        record.source_row
                    )));
                }
                if starts.is_empty() {
                    active.remove(&record.subject);
                }
            }
            _ => migrated.push(record),
        }
    }
    if let Some((_, starts)) = active.into_iter().next() {
        return Err(MantraError::Validation(format!(
            "legacy infusion start at source row {} has no matching stop",
            starts[0].0.source_row
        )));
    }
    migrated.sort_by(|left, right| {
        left.subject
            .cmp(&right.subject)
            .then_with(|| left.time.total_cmp(&right.time))
            .then_with(|| left.order.unwrap_or(0).cmp(&right.order.unwrap_or(0)))
            .then_with(|| left.source_row.cmp(&right.source_row))
    });
    Ok(migrated)
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EventMigrationProvenance {
    pub source_version: String,
    pub target_version: String,
    pub applied_steps: Vec<String>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct EventLoadResult {
    pub document: CanonicalEventDocument,
    pub migration: EventMigrationProvenance,
}

/// Loads v1alpha5 or deterministically migrates the read-only v1alpha1-v1alpha4 inputs.
pub fn load_event_document(bytes: &[u8]) -> Result<EventLoadResult> {
    let value: serde_json::Value = serde_json::from_slice(bytes)
        .map_err(|error| MantraError::Serialization(error.to_string()))?;
    match value {
        serde_json::Value::Array(_) => {
            let records: Vec<EventRecord> = serde_json::from_value(value)
                .map_err(|error| MantraError::Serialization(error.to_string()))?;
            reject_declared_values_in_legacy_records(&records, LEGACY_EVENTS_SCHEMA)?;
            let document = CanonicalEventDocument {
                record_values: Default::default(),
                unit_definitions: None,
                resets: None,
                model_infusions: Vec::new(),
                timeline: None,
                schema_version: EVENTS_SCHEMA.into(),
                units: None,
                series: Vec::new(),
                dose_tags: Vec::new(),
                summary_statistics: Vec::new(),
                covariates: Vec::new(),
                measured_covariates: Vec::new(),
                records: migrate_legacy_dose_events(records)?,
            };
            document.validate_version()?;
            Ok(EventLoadResult {
                document,
                migration: EventMigrationProvenance {
                    source_version: LEGACY_EVENTS_SCHEMA.into(),
                    target_version: EVENTS_SCHEMA.into(),
                    applied_steps: vec![
                        "wrap_bare_record_array".into(),
                        "unify_legacy_dose_events".into(),
                    ],
                },
            })
        }
        serde_json::Value::Object(ref object) => {
            let version = object
                .get("schema_version")
                .and_then(serde_json::Value::as_str)
                .ok_or_else(|| {
                    MantraError::Validation("event document lacks schema_version".into())
                })?;
            if !matches!(
                version,
                EVENTS_SCHEMA
                    | V1ALPHA4_EVENTS_SCHEMA
                    | PREVIOUS_EVENTS_SCHEMA
                    | OLDER_EVENTS_SCHEMA
            ) {
                return Err(MantraError::Validation(format!(
                    "unsupported events schema version {version}"
                )));
            }
            let source_version = version.to_owned();
            let is_current = version == EVENTS_SCHEMA;
            let is_legacy_dose_form =
                matches!(version, PREVIOUS_EVENTS_SCHEMA | OLDER_EVENTS_SCHEMA);
            let mut migrated = value;
            if !is_current {
                migrated["schema_version"] = serde_json::Value::String(EVENTS_SCHEMA.into());
            }
            let mut document: CanonicalEventDocument = serde_json::from_value(migrated)
                .map_err(|error| MantraError::Serialization(error.to_string()))?;
            if !is_current {
                // Series declarations, series events, and dose tags were introduced in v1alpha5; an
                // older document carrying them is malformed rather than silently upgraded.
                if !document.series.is_empty() || !document.dose_tags.is_empty() {
                    return Err(MantraError::Validation(format!(
                        "{source_version} documents cannot declare series or dose tags"
                    )));
                }
                reject_declared_values_in_legacy_records(&document.records, &source_version)?;
            }
            if is_legacy_dose_form {
                document.records = migrate_legacy_dose_events(document.records)?;
            }
            document.validate_version()?;
            let applied_steps = if is_current {
                Vec::new()
            } else if is_legacy_dose_form {
                vec![
                    "upgrade_document_version".into(),
                    "unify_legacy_dose_events".into(),
                ]
            } else {
                vec!["upgrade_document_version".into()]
            };
            Ok(EventLoadResult {
                migration: EventMigrationProvenance {
                    source_version,
                    target_version: EVENTS_SCHEMA.into(),
                    applied_steps,
                },
                document,
            })
        }
        _ => Err(MantraError::Serialization(
            "event document must be a v1alpha5/v1alpha4/v1alpha3/v1alpha2 object or v1alpha1 array"
                .into(),
        )),
    }
}

fn reject_declared_values_in_legacy_records(records: &[EventRecord], version: &str) -> Result<()> {
    if let Some(record) = records
        .iter()
        .find(|record| record.event.has_declared_values() || !record.record_values.is_empty())
    {
        return Err(MantraError::Validation(format!(
            "{version} documents cannot contain series events, covariate values, dose tags, \
aggregate observations or record values (source row {})",
            record.source_row
        )));
    }
    Ok(())
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct SubjectEvents {
    pub subject: SubjectId,
    pub events: Vec<EventRecord>,
}

impl SubjectEvents {
    /// The signed event time the subject's state begins at (issue #303): its `state_start`
    /// record's time, or zero for a subject that declares none. Every kernel starts its state
    /// here and evaluates the declared `initial_state` at this time.
    pub fn state_start(&self) -> f64 {
        self.events
            .iter()
            .find(|record| record.event.is_state_start())
            .map_or(0.0, |record| record.time)
    }

    /// The declared equilibration of the subject's state start (issue #329, slice 3), if any.
    pub fn start_equilibration(&self) -> Option<&mantra_types::equilibration::StartEquilibration> {
        self.events.iter().find_map(|record| match &record.event {
            EventKind::StateStart { equilibrate } => equilibrate.as_ref(),
            _ => None,
        })
    }

    /// Whether one of the subject's resets sets the periodic state of a regimen (issue #495).
    pub fn has_steady_state_reset(&self) -> bool {
        self.events.iter().any(|record| {
            matches!(
                &record.event,
                EventKind::Reset {
                    steady_state: Some(_),
                    ..
                }
            )
        })
    }

    /// The subject's declared calendar origin (issue #303): `(event time, instant, time zone)`.
    pub fn calendar_origin(&self) -> Option<(f64, &str, &str)> {
        self.events.iter().find_map(|record| match &record.event {
            EventKind::CalendarOrigin { instant, time_zone } => {
                Some((record.time, instant.as_str(), time_zone.as_str()))
            }
            _ => None,
        })
    }
}

/// The total execution order of lowered records: time, then explicit `order`, then source row,
/// with an infusion stop before a simultaneous infusion start. Shared by static lowering and the
/// runtime scheduler that resolves model-sourced doses (issue #99), so both order simultaneous
/// events identically.
pub fn execution_order(left: &EventRecord, right: &EventRecord) -> std::cmp::Ordering {
    left.time
        .total_cmp(&right.time)
        .then_with(|| {
            right
                .event
                .is_state_start()
                .cmp(&left.event.is_state_start())
        })
        .then_with(|| left.order.unwrap_or(0).cmp(&right.order.unwrap_or(0)))
        .then_with(|| left.source_row.cmp(&right.source_row))
        .then_with(|| match (&left.event, &right.event) {
            (EventKind::InfusionStop { .. }, EventKind::InfusionStart { .. }) => {
                std::cmp::Ordering::Less
            }
            (EventKind::InfusionStart { .. }, EventKind::InfusionStop { .. }) => {
                std::cmp::Ordering::Greater
            }
            _ => std::cmp::Ordering::Equal,
        })
}

/// Like [`lower_doses_for_execution`], but leaves every unified `Dose` record in place at its
/// nominal time (issue #99). Used when the model declares `dose_values`: the amount, rate,
/// duration, lag and bioavailability of each dose are then resolved at execution time — from
/// individual parameters and, for event-scoped ones, from the pre-dose compartment amounts — so
/// the dose cannot be lowered to a bolus or infusion boundary before the state is known.
/// Series events and covariate values still carry no state action and are dropped from the
/// execution stream.
pub fn nominal_events_for_execution(subject: &SubjectEvents) -> Result<SubjectEvents> {
    let mut events = Vec::with_capacity(subject.events.len());
    for record in &subject.events {
        match &record.event {
            EventKind::Reset {
                steady_state: Some(regimen),
                ..
            } => push_steady_reset(subject, record, regimen, &mut events)?,
            event if event.is_declared_value_only() => {}
            _ => events.push(record.clone()),
        }
    }
    events.sort_by(stops_first_order);
    Ok(SubjectEvents {
        subject: subject.subject.clone(),
        events,
    })
}

/// Lowers the unified scientific dose record into the boundary actions used by the current
/// numerical executors. This representation is runtime-private: schemas and serialized event
/// documents never expose start/stop actions.
///
/// Series events and covariate values carry no state action, so they do not appear in the
/// lowered stream; they remain in the compiled population, where occasion rules consume series
/// and [`series_event_counts`]/[`covariate_value_counts`] report them.
pub fn lower_doses_for_execution(subject: &SubjectEvents) -> Result<SubjectEvents> {
    lower_doses_where(subject, |_| true)
}

/// Whether [`lower_doses_where`] returns `subject`'s records as they stand: none is a series
/// event or covariate value (which it drops), none is a dose `lower` accepts (which it lowers),
/// and they are already in [`execution_order`] (its sort is stable, so it then moves nothing). A
/// reader of the lowered stream can then read `subject` and make no copy (issue #17).
pub fn is_lowered_where(
    subject: &SubjectEvents,
    lower: impl Fn(DoseAdministration) -> bool,
) -> bool {
    subject.events.iter().all(|record| match record.event {
        EventKind::Dose { administration, .. } => !lower(administration),
        EventKind::Reset {
            steady_state: Some(_),
            ..
        } => false,
        _ => !record.event.is_declared_value_only(),
    }) && subject
        .events
        .is_sorted_by(|left, right| execution_order(left, right).is_le())
}

/// [`execution_order`], with an infusion stop ahead of a steady-state reset at one time, order and
/// row: the infusion the reset cancels ends before the state is replaced (issue #495). The same as
/// [`execution_order`] in a stream with no such reset.
fn stops_first_order(left: &EventRecord, right: &EventRecord) -> std::cmp::Ordering {
    let steady = |record: &EventRecord| {
        matches!(
            record.event,
            EventKind::Reset {
                steady_state: Some(_),
                ..
            }
        )
    };
    let stop = |record: &EventRecord| matches!(record.event, EventKind::InfusionStop { .. });
    execution_order(left, right).then_with(|| {
        if stop(left) && steady(right) {
            std::cmp::Ordering::Less
        } else if steady(left) && stop(right) {
            std::cmp::Ordering::Greater
        } else {
            std::cmp::Ordering::Equal
        }
    })
}

/// The first steady-state reset after `dose` that replaces the state, and so cancels what the dose
/// left running or on its way (issue #495, decision 8). `None` for nearly every dose.
pub fn cancelling_reset<'a>(
    subject: &'a SubjectEvents,
    dose: &EventRecord,
) -> Option<&'a EventRecord> {
    subject
        .events
        .iter()
        .filter(|record| {
            matches!(
                &record.event,
                EventKind::Reset {
                    steady_state: Some(regimen),
                    ..
                } if regimen.mode == mantra_types::steady_state::SteadyStateMode::Replace
            ) && execution_order(dose, record).is_lt()
        })
        .min_by(|left, right| execution_order(left, right))
}

/// Refuses to change the doses of records among which a steady-state reset stands (issue #495): it
/// states the amounts of the doses it implies itself, so the subject would keep the old regimen's
/// periodic state under the new dose. `what` is the change, for the message.
pub fn refuse_dose_change_at_steady_state<'a>(
    records: impl IntoIterator<Item = &'a EventRecord>,
    what: &str,
) -> Result<()> {
    let steady = |record: &&EventRecord| {
        matches!(
            record.event,
            EventKind::Reset {
                steady_state: Some(_),
                ..
            }
        )
    };
    match records.into_iter().find(steady) {
        None => Ok(()),
        Some(record) => Err(MantraError::Unsupported(format!(
            "{what} changes the doses of subject {}, whose steady-state reset on row {} at time {} \
             states a regimen of its own: the periodic state would stay that of the old doses. \
             Give the steady state as doses, or change the events themselves (issue #495)",
            record.subject.0, record.source_row, record.time
        ))),
    }
}

/// The steady-state reset `record`, then each infusion of its implied doses still running after it
/// (issue #495): at one time, order and row the stream's sort keeps this sequence.
fn push_steady_reset(
    subject: &SubjectEvents,
    record: &EventRecord,
    regimen: &SteadyStateRegimen,
    events: &mut Vec<EventRecord>,
) -> Result<()> {
    events.push(record.clone());
    let cancelled = cancelling_reset(subject, record);
    let administration = regimen.administration;
    for (rate, remaining) in regimen.running_at_reset()? {
        events.push(EventRecord {
            event: EventKind::InfusionStart {
                rate,
                administration,
            },
            ..record.clone()
        });
        let stop = EventRecord {
            time: record.time + remaining,
            order: None,
            event: EventKind::InfusionStop {
                rate,
                administration,
            },
            ..record.clone()
        };
        events.push(ended_by(cancelled, stop));
    }
    Ok(())
}

/// The infusion's `stop`, at the reset that ends it early where there is one, just before it.
fn ended_by(cancelled: Option<&EventRecord>, stop: EventRecord) -> EventRecord {
    match cancelled.filter(|reset| stop.time > reset.time) {
        Some(reset) => EventRecord {
            time: reset.time,
            order: reset.order,
            source_row: reset.source_row,
            ..stop
        },
        None => stop,
    }
}

/// [`lower_doses_for_execution`] restricted to the doses of the routes `lower` accepts (issue
/// #259): a kernel that keeps one route's doses as unified `Dose` records — an absorption model
/// consuming extravascular doses as history — still executes the other route's doses as
/// state-changing actions. A dose of a route `lower` rejects stays a unified `Dose` record.
pub fn lower_doses_where(
    subject: &SubjectEvents,
    lower: impl Fn(DoseAdministration) -> bool,
) -> Result<SubjectEvents> {
    let mut events = Vec::with_capacity(subject.events.len());
    for record in &subject.events {
        if let EventKind::Reset {
            steady_state: Some(regimen),
            ..
        } = &record.event
        {
            push_steady_reset(subject, record, regimen, &mut events)?;
            continue;
        }
        let EventKind::Dose {
            administration,
            amount,
            rate,
            duration,
            lag,
            bioavailability,
            ..
        } = record.event
        else {
            if !record.event.is_declared_value_only() {
                events.push(record.clone());
            }
            continue;
        };
        if !lower(administration) {
            events.push(record.clone());
            continue;
        }
        let lag = lag.unwrap_or(0.0);
        let bioavailability = bioavailability.unwrap_or(1.0);
        let time = record.time + lag;
        // A later steady-state reset that replaces the state ends what this dose left (#495).
        let cancelled = cancelling_reset(subject, record);
        if cancelled.is_some_and(|reset| time >= reset.time) {
            continue;
        }
        let finite = rate.is_some() || duration.is_some();
        if !finite {
            let amount = amount.ok_or_else(|| {
                MantraError::Validation("instantaneous dose requires amount".into())
            })? * bioavailability;
            let event = match administration {
                DoseAdministration::Iv => EventKind::BolusDose { amount },
                DoseAdministration::Extravascular => EventKind::ExtravascularDose { amount },
            };
            events.push(EventRecord {
                endpoint: None,
                time,
                event,
                ..record.clone()
            });
            continue;
        }
        let (rate, duration) = match (amount, rate, duration) {
            (_, Some(rate), Some(duration)) => (rate, duration),
            (Some(amount), Some(rate), None) => (rate, amount / rate),
            (Some(amount), None, Some(duration)) => (amount / duration, duration),
            _ => {
                return Err(MantraError::Validation(
                    "finite dose requires at least two of amount/rate/duration".into(),
                ))
            }
        };
        let rate = rate * bioavailability;
        events.push(EventRecord {
            endpoint: None,
            time,
            event: EventKind::InfusionStart {
                rate,
                administration,
            },
            ..record.clone()
        });
        let stop = EventRecord {
            endpoint: None,
            time: time + duration,
            order: None,
            event: EventKind::InfusionStop {
                rate,
                administration,
            },
            ..record.clone()
        };
        events.push(ended_by(cancelled, stop));
    }
    events.sort_by(stops_first_order);
    Ok(SubjectEvents {
        subject: subject.subject.clone(),
        events,
    })
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct SegmentedPopulation {
    pub subjects: Vec<SubjectEvents>,
    pub total_records: usize,
    /// The declarations the records were validated against; empty for populations without series
    /// or dose tags, so existing serialized populations are unchanged.
    #[serde(default, skip_serializing_if = "EventDeclarations::is_empty")]
    pub declarations: EventDeclarations,
}

/// Per-series record counts for one subject, reporting series events that the lowered execution
/// stream does not carry.
pub fn series_event_counts(subject: &SubjectEvents) -> BTreeMap<String, usize> {
    let mut counts = BTreeMap::new();
    for record in &subject.events {
        if let EventKind::SeriesEvent { series, .. } = &record.event {
            *counts.entry(series.clone()).or_insert(0) += 1;
        }
    }
    counts
}

/// Per-covariate record counts for one subject (issue #60, Stage 1), reporting covariate values
/// that the lowered execution stream does not carry. A declared covariate must resolve to exactly
/// one record per subject — see [`EventDeclarations::validate_covariates_resolved_once`], called
/// on this map at [`compile_records`].
pub fn covariate_value_counts(subject: &SubjectEvents) -> BTreeMap<String, usize> {
    let mut counts = BTreeMap::new();
    for record in &subject.events {
        if let EventKind::CovariateValue { covariate, .. } = &record.event {
            *counts.entry(covariate.clone()).or_insert(0) += 1;
        }
    }
    counts
}

impl SegmentedPopulation {
    pub fn filter_subjects<F>(&self, predicate: F) -> Self
    where
        F: Fn(&SubjectEvents) -> bool,
    {
        let subjects: Vec<SubjectEvents> = self
            .subjects
            .iter()
            .filter(|s| predicate(s))
            .cloned()
            .collect();
        let total_records = subjects.iter().map(|s| s.events.len()).sum();
        SegmentedPopulation {
            subjects,
            total_records,
            declarations: self.declarations.clone(),
        }
    }
}

/// Compiles records that carry no declared values. Series events, dose tags and aggregate
/// observations are only valid against their document's declarations; use
/// [`compile_event_document`] for those.
pub fn compile_events(records: &[EventRecord]) -> Result<SegmentedPopulation> {
    if let Some(record) = records
        .iter()
        .find(|record| record.event.has_declared_values())
    {
        return Err(MantraError::Validation(format!(
            "series events, dose tags and aggregate observations require their document declarations (source row {}); compile the event document instead",
            record.source_row
        )));
    }
    compile_records(records, EventDeclarations::default(), None)
}

/// Validates an event document, including its series, dose-tag and summary-statistic
/// declarations, and compiles its records.
pub fn compile_event_document(document: &CanonicalEventDocument) -> Result<SegmentedPopulation> {
    document.validate_version()?;
    let mut population = compile_records(
        &document.records,
        document.declarations(),
        document.timeline.as_ref(),
    )?;
    // Lowered here, not in `compile_records`: CSV binding writes its document from the records
    // `compile_records` returns, and that document keeps each measurement as a measurement.
    for subject in &mut population.subjects {
        let events = std::mem::take(&mut subject.events);
        subject.events =
            lower_covariate_measurements(&subject.subject, events, &population.declarations)?;
    }
    Ok(population)
}

fn compile_records(
    records: &[EventRecord],
    declarations: EventDeclarations,
    timeline: Option<&Timeline>,
) -> Result<SegmentedPopulation> {
    if let Some(timeline) = timeline {
        timeline.validate()?;
    }
    let mut grouped: BTreeMap<SubjectId, Vec<EventRecord>> = BTreeMap::new();
    for record in records {
        if !record.time.is_finite() {
            return Err(MantraError::Validation(format!(
                "subject {} has invalid time at source row {}",
                record.subject.0, record.source_row
            )));
        }
        // A negative time is before the origin, which only a declared timeline says the meaning
        // of (issue #303); without one, time zero is where every subject's state begins.
        if record.time < 0.0 && timeline.is_none() {
            return Err(MantraError::Validation(format!(
                "subject {} has negative time {} at source row {}; a time before the origin needs \
a declared `timeline` saying what time zero is (issue #303)",
                record.subject.0, record.time, record.source_row
            )));
        }
        record.validate()?;
        grouped
            .entry(record.subject.clone())
            .or_default()
            .push(record.clone());
    }

    let mut subjects = Vec::with_capacity(grouped.len());
    for (subject, mut events) in grouped {
        events.sort_by(|a, b| {
            a.time
                .total_cmp(&b.time)
                .then_with(|| b.event.is_state_start().cmp(&a.event.is_state_start()))
                .then_with(|| a.order.unwrap_or(0).cmp(&b.order.unwrap_or(0)))
                .then_with(|| a.source_row.cmp(&b.source_row))
                // A series event lowered from a source row takes that row's order and precedes the
                // row's own record: the value read from a row is in force for that row. A
                // covariate value carries no such "in force" semantics, but sorts the same way for
                // determinism and to share the duplicate-order exemption below.
                .then_with(|| {
                    b.event
                        .is_declared_value_only()
                        .cmp(&a.event.is_declared_value_only())
                })
        });
        let mut start = 0;
        while start < events.len() {
            let time = events[start].time;
            let mut end = start + 1;
            while end < events.len() && events[end].time == time {
                end += 1;
            }
            let slice = &events[start..end];
            let classes = [
                slice.iter().any(|e| e.event.is_action()),
                slice.iter().any(|e| e.event.is_observation()),
                slice.iter().any(|e| e.event.is_series_event()),
            ];
            let mixed = classes.iter().filter(|present| **present).count() > 1;
            // A covariate value or a calendar origin (which a binding places at every subject's time
            // zero) carries no "in force" semantics, so its own missing order never makes an
            // otherwise-unambiguous timestamp ambiguous (issues #60, #428); a state
            // start sorts ahead of everything at its time by kind (issue #303).
            if mixed
                && slice.iter().any(|e| {
                    e.order.is_none()
                        && !e.event.is_covariate_value()
                        && !e.event.is_calendar_origin()
                        && !e.event.is_state_start()
                })
            {
                let message = if classes[2] {
                    "ambiguous series-event ordering relative to actions or observations"
                } else {
                    "ambiguous action/observation ordering"
                };
                return Err(MantraError::Validation(format!(
                    "subject {} has {message} at time {}",
                    subject.0, time
                )));
            }
            if slice
                .iter()
                .any(|e| matches!(e.event, EventKind::Reset { .. }))
                && slice.iter().filter(|e| e.event.is_action()).count() > 1
                && slice
                    .iter()
                    .any(|e| e.event.is_action() && e.order.is_none())
            {
                return Err(MantraError::Validation(format!(
                    "subject {} has a reset sharing time {} with another state action; give \
every such record an explicit order",
                    subject.0, time
                )));
            }
            let mut series_at_time = BTreeSet::new();
            for record in slice {
                if let EventKind::SeriesEvent { series, .. } = &record.event {
                    if !series_at_time.insert(series.as_str()) {
                        return Err(MantraError::Validation(format!(
                            "subject {} has simultaneous events of series '{series}' at time {}",
                            subject.0, time
                        )));
                    }
                }
            }
            for pair in slice.windows(2) {
                // A series event or covariate value lowered from a source row takes that row's
                // order on purpose (it "sorts immediately before the row's own record" per
                // `docs/data-binding.md`), so sharing an order with its own row's action/
                // observation is expected, not a user-authored duplicate.
                let measurement = |record: &EventRecord| {
                    matches!(record.event, EventKind::CovariateMeasurement { .. })
                };
                let same_row_declared_value = pair[0].source_row == pair[1].source_row
                    && (pair[0].event.is_declared_value_only()
                        != pair[1].event.is_declared_value_only()
                        || measurement(&pair[0]) != measurement(&pair[1]));
                if pair[0].order.is_some()
                    && pair[0].order == pair[1].order
                    && !same_row_declared_value
                {
                    return Err(MantraError::Validation(format!(
                        "subject {} has duplicate explicit event order at time {}",
                        subject.0, time
                    )));
                }
            }
            start = end;
        }
        // A declared covariate is "declared once": exactly one `CovariateValue` record per
        // subject per declared id, never zero (absence is never read as missing) and never more
        // than one (that would be a series, not a covariate) — issue #60, Stage 1.
        let mut covariate_counts: BTreeMap<String, usize> = BTreeMap::new();
        for record in &events {
            if let EventKind::CovariateValue { covariate, .. } = &record.event {
                *covariate_counts.entry(covariate.clone()).or_insert(0) += 1;
            }
        }
        declarations.validate_covariates_resolved_once(&subject.0, &covariate_counts)?;
        validate_state_start(&subject, &events)?;
        validate_calendar_origin(&subject, &events)?;
        subjects.push(SubjectEvents { subject, events });
    }
    Ok(SegmentedPopulation {
        subjects,
        total_records: records.len(),
        declarations,
    })
}

/// A subject declares at most one state start, and none of its actions or observations is before
/// it (issue #303): the state does not exist there. A declared value (a series event or a
/// covariate value) may be earlier; it is in force from its own time on.
fn validate_state_start(subject: &SubjectId, events: &[EventRecord]) -> Result<()> {
    let starts: Vec<&EventRecord> = events
        .iter()
        .filter(|record| record.event.is_state_start())
        .collect();
    if let [first, second, ..] = starts.as_slice() {
        return Err(MantraError::Validation(format!(
            "subject {} declares more than one state_start (source rows {} and {}); a subject's \
state begins once (issue #303)",
            subject.0, first.source_row, second.source_row
        )));
    }
    let start = starts.first().map_or(0.0, |record| record.time);
    if let Some(early) = events.iter().find(|record| {
        record.time < start
            && !record.event.is_declared_value_only()
            && !record.event.is_state_start()
    }) {
        let declared = if starts.is_empty() {
            "the default state start, event time 0 (the subject declares no state_start)".to_owned()
        } else {
            format!("its state_start at {start}")
        };
        return Err(MantraError::Validation(format!(
            "subject {} has a record at time {} (source row {}) before {declared}; the state \
does not exist before it begins (issue #303)",
            subject.0, early.time, early.source_row
        )));
    }
    Ok(())
}

/// A subject declares at most one calendar origin (issue #303): its event time has one civil
/// meaning.
fn validate_calendar_origin(subject: &SubjectId, events: &[EventRecord]) -> Result<()> {
    let origins: Vec<&EventRecord> = events
        .iter()
        .filter(|record| record.event.is_calendar_origin())
        .collect();
    if let [first, second, ..] = origins.as_slice() {
        return Err(MantraError::Validation(format!(
            "subject {} declares more than one calendar_origin (source rows {} and {}); its event \
time has one civil meaning (issue #303)",
            subject.0, first.source_row, second.source_row
        )));
    }
    Ok(())
}

/// Lowers each covariate measurement (issue #212, Stage 2) to the observation-class record of
/// the endpoint its covariate id names: a value to an `Observation`, a declared missing state to a
/// `MissingObservation`, which adds no density. Time, order and source row are kept, so equal
/// repeats stay separate records and each keeps its provenance. A response record that names a
/// measured covariate's id as its endpoint is refused: only a measurement observes the covariate.
fn lower_covariate_measurements(
    subject: &SubjectId,
    events: Vec<EventRecord>,
    declarations: &EventDeclarations,
) -> Result<Vec<EventRecord>> {
    if declarations.measured_covariates.is_empty() {
        return Ok(events);
    }
    events
        .into_iter()
        .map(|record| match &record.event {
            EventKind::CovariateMeasurement {
                covariate,
                value,
                missing: _,
            } => {
                let event = match value {
                    Some(value) => EventKind::Observation { value: *value },
                    None => EventKind::MissingObservation,
                };
                Ok(EventRecord {
                    endpoint: Some(SemanticId(covariate.clone())),
                    event,
                    ..record
                })
            }
            _ if record.event.is_observation()
                && record.endpoint.as_ref().is_some_and(|endpoint| {
                    declarations.measured_covariate(&endpoint.0).is_some()
                }) =>
            {
                Err(MantraError::Validation(format!(
                    "subject {} source row {}: an observation names endpoint {}, a measured \
covariate; record a measurement of it as a covariate_measurement",
                    subject.0,
                    record.source_row,
                    record
                        .endpoint
                        .as_ref()
                        .map(|e| e.0.as_str())
                        .unwrap_or_default()
                )))
            }
            _ => Ok(record),
        })
        .collect()
}

/// True when an observation-class record of a compiled population is a covariate measurement
/// (issue #212): its endpoint is a declared measured covariate's id.
pub fn is_covariate_measurement(record: &EventRecord, declarations: &EventDeclarations) -> bool {
    record.event.is_observation()
        && record
            .endpoint
            .as_ref()
            .is_some_and(|endpoint| declarations.measured_covariate(&endpoint.0).is_some())
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct BindingColumns {
    /// The subject identifier column.
    pub id: String,
    /// The event time column, in `units.time`'s source unit (a local reading under `calendar`).
    /// A negative TIME requires a declared `timeline`.
    pub time: String,
    /// The column whose code classes each row, through `event_codes`, as a dose, an observation,
    /// a state start, a reset or a reset followed by a dose.
    pub evid: String,
    /// The dose amount column, in `units.amount`'s source unit; a value must be positive. A blank
    /// cell leaves the amount to the model. Dose rows need it or both `rate` and `dur`.
    #[serde(default)]
    pub amt: Option<String>,
    /// The infusion rate column, in `units.rate`'s source unit; zero or blank is none. With AMT
    /// and DUR the missing one of the three is derived, and a full triple must agree.
    #[serde(default)]
    pub rate: Option<String>,
    /// The infusion duration column, in `units.time`'s source unit; zero or blank is none. RATE
    /// or DUR on a dose row requires an infusion route.
    #[serde(default)]
    pub dur: Option<String>,
    /// The observed value column, converted with `units.concentration`. Required when any EVID
    /// code maps to `observation`.
    #[serde(default)]
    pub dv: Option<String>,
    /// The missing-observation flag column, read through `mdv_mapping`; the two are declared
    /// together. A row it marks missing must leave DV blank.
    #[serde(default)]
    pub mdv: Option<String>,
    /// The censoring flag column, read through `cens_mapping`; the two are declared together.
    #[serde(default)]
    pub cens: Option<String>,
    /// The lower censoring limit column, read for `left` and `interval` censored rows and
    /// converted with `units.concentration`.
    #[serde(default)]
    pub lloq: Option<String>,
    /// Upper censoring limit column (issue #82); read for `right` and `interval` records and
    /// requires `cens_direction`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub uloq: Option<String>,
    /// Censoring-direction column (issue #82); requires `cens_direction_mapping`. Without it every
    /// censored row is left-censored, as before.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cens_direction: Option<String>,
    /// A column whose nonblank cell excludes an observation row with that text as its reason,
    /// keeping its DV if one is present. A dose row may not carry one.
    #[serde(default)]
    pub exclusion_reason: Option<String>,
    /// The dose route column, whose codes map to routes through `route_mappings`.
    #[serde(default)]
    pub route: Option<String>,
    /// The compartment (`CMT`-style) column, whose codes map to dose routes through
    /// `compartment_mappings`.
    #[serde(default)]
    pub compartment: Option<String>,
    /// The explicit order column: a 32-bit integer ordering records at one time, lower first. A
    /// blank cell takes the record kind's `event_priorities` entry.
    #[serde(default)]
    pub order: Option<String>,
    /// Observation endpoint column (`DVID`-style, issue #46); requires `endpoint_mappings`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub endpoint: Option<String>,
    /// Scheduled (nominal) time column (`NOMTIME`-style, issue #303): read like TIME, written as
    /// each observation or dose record's `nominal_time`; a blank cell declares none.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub nominal_time: Option<String>,
    /// Additional-doses column (`ADDL`-style, issue #318): on a dose row, the number of further
    /// identical doses at `II` intervals after it, each bound as its own dose record. Requires
    /// `ii`; a blank cell is zero.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub addl: Option<String>,
    /// Interdose-interval column (`II`-style, issue #318), read in TIME's source unit; required
    /// beside `addl` and `ss`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ii: Option<String>,
    /// The steady-state column (`SS`-style, issue #495), whose codes `steady_state.codes` reads.
    /// Requires `ii`; a blank cell is an ordinary dose.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ss: Option<String>,
    /// The column stating the unit of a row's observed value and censoring limits (`AVALU`-style,
    /// issue #428); requires `observation_units`. Without it every row is in
    /// `units.concentration`'s source unit.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub observation_unit: Option<String>,
}

impl BindingColumns {
    fn names(&self) -> Vec<&str> {
        let mut names = vec![self.id.as_str(), self.time.as_str(), self.evid.as_str()];
        names.extend(
            [
                &self.amt,
                &self.rate,
                &self.dur,
                &self.dv,
                &self.mdv,
                &self.cens,
                &self.lloq,
                &self.uloq,
                &self.cens_direction,
                &self.exclusion_reason,
                &self.route,
                &self.compartment,
                &self.order,
                &self.endpoint,
                &self.nominal_time,
                &self.addl,
                &self.ii,
                &self.ss,
                &self.observation_unit,
            ]
            .into_iter()
            .filter_map(|name| name.as_deref()),
        );
        names
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum BindingRowClass {
    Dose,
    Observation,
    /// The subject's state start (issue #303): the row's TIME is where its state begins.
    StateStart,
    /// A reset of every compartment at the row's TIME (NONMEM's `EVID = 3`, issue #495), to what
    /// the profile's `resets.to` says the source meant. The row carries no dose field and no
    /// value; its order is the row's order cell, else `event_priorities.reset`.
    Reset,
    /// A reset and then a dose from one row (NONMEM's `EVID = 4`, issue #495): two records that
    /// keep the row's lineage, the reset at the row's order (or `event_priorities.reset`, one of
    /// which the row needs) and the dose at the next order, so reset-then-dose is the state. The
    /// dose part is read exactly as a `dose` row, `ADDL` repeats included (they are doses only).
    ResetThenDose,
    /// A row that is no event of its own (NONMEM's `EVID = 2`, issue #495): its series, covariate
    /// and measurement cells are read as any row's are, and nothing else is bound. It carries no
    /// dose field and no value.
    Other,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum BindingRoute {
    Bolus,
    /// First-order absorption from an extravascular depot (oral, subcutaneous, intramuscular,
    /// etc.); `oral` is accepted as a deserialization alias for profiles written before this was
    /// renamed.
    #[serde(alias = "oral")]
    Extravascular,
    Infusion,
    /// A finite-duration (RATE/DUR) dose routed to an extravascular depot (zero-order
    /// absorption), as distinct from `Infusion`'s central/IV route.
    ExtravascularInfusion,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct BooleanStateMapping {
    /// Source codes read as true. Nonempty, and sharing no code with `false_values`.
    pub true_values: Vec<String>,
    /// Source codes read as false. Nonempty.
    pub false_values: Vec<String>,
    /// Whether a blank cell reads as false. Otherwise a blank must be one of the listed codes, or
    /// it is an unknown code and an error.
    #[serde(default)]
    pub blank_is_false: bool,
}

impl BooleanStateMapping {
    fn parse(&self, value: &str, label: &str) -> Result<bool> {
        if value.is_empty() && self.blank_is_false {
            return Ok(false);
        }
        if self.true_values.iter().any(|candidate| candidate == value) {
            return Ok(true);
        }
        if self.false_values.iter().any(|candidate| candidate == value) {
            return Ok(false);
        }
        Err(MantraError::Validation(format!(
            "unknown {label} boolean code '{value}'"
        )))
    }

    fn validate(&self, label: &str) -> Result<()> {
        if self.true_values.is_empty() || self.false_values.is_empty() {
            return Err(MantraError::Validation(format!(
                "{label} boolean mapping requires true_values and false_values"
            )));
        }
        let true_values: BTreeSet<_> = self.true_values.iter().collect();
        if self
            .false_values
            .iter()
            .any(|value| true_values.contains(value))
        {
            return Err(MantraError::Validation(format!(
                "{label} boolean mapping has overlapping true and false codes"
            )));
        }
        Ok(())
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct MultiplicativeUnitConversion {
    /// The UCUM unit the source column records the value in.
    pub source_unit: String,
    /// The UCUM unit the bound events carry the value in.
    pub canonical_unit: String,
    /// The positive, finite multiplier from source to canonical. It must equal the ratio the two
    /// units imply within `1e-9` relative, or the declared unit definitions' constant (issue #240).
    pub factor: f64,
}

impl MultiplicativeUnitConversion {
    fn validate(&self, quantity: &str, definitions: &ResolvedUnitDefinitions) -> Result<()> {
        if self.source_unit.trim().is_empty() || self.canonical_unit.trim().is_empty() {
            return Err(MantraError::Validation(format!(
                "{quantity} conversion units cannot be empty"
            )));
        }
        if !self.factor.is_finite() || self.factor <= 0.0 {
            return Err(MantraError::Validation(format!(
                "{quantity} conversion factor must be positive and finite"
            )));
        }
        // Both codes must be executable UCUM units, commensurable, and the declared factor must
        // agree with the units themselves: a factor the units contradict is a scale error the
        // raw-scalar kernels would otherwise carry silently (issue #71). Under declared unit
        // definitions (issue #240) the implied factor may cross a molar mass or a potency
        // equivalence; it is still the author's declared factor that is applied, checked here.
        let signature = |symbol: &str, role: &str| {
            definitions.signature(symbol).map_err(|e| {
                MantraError::Validation(format!("{quantity} conversion {role} unit: {e}"))
            })
        };
        signature(&self.source_unit, "source")?;
        signature(&self.canonical_unit, "canonical")?;
        let implied = definitions
            .conversion(&self.source_unit, &self.canonical_unit)
            .map_err(|e| {
                MantraError::Validation(format!(
                    "{quantity} conversion `{}` -> `{}`: {e}",
                    self.source_unit, self.canonical_unit
                ))
            })?
            .factor;
        if (self.factor / implied - 1.0).abs() > 1e-9 {
            return Err(MantraError::Validation(format!(
                "{quantity} conversion `{}` -> `{}` declares factor {} but the units imply {implied}",
                self.source_unit, self.canonical_unit, self.factor
            )));
        }
        Ok(())
    }

    /// The declared constants behind this conversion, where it crosses a molar mass or an
    /// equivalence (issue #240); `None` for a conversion the unit codes alone imply.
    fn declared_conversion(&self, definitions: &ResolvedUnitDefinitions) -> Option<Conversion> {
        definitions
            .conversion(&self.source_unit, &self.canonical_unit)
            .ok()
            .filter(|c| c.basis != ConversionBasis::Ucum)
    }

    fn apply(&self, value: f64, quantity: &str) -> Result<f64> {
        let converted = value * self.factor;
        if !converted.is_finite() {
            return Err(MantraError::Validation(format!(
                "{quantity} unit conversion produced a nonfinite value"
            )));
        }
        Ok(converted)
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct BindingUnits {
    /// Converts TIME, DUR, II, the nominal time and anchor columns to the canonical time unit.
    /// Under `calendar` TIME, the nominal time and anchors are local readings it does not convert.
    pub time: MultiplicativeUnitConversion,
    /// Converts AMT to the canonical amount unit.
    pub amount: MultiplicativeUnitConversion,
    /// Converts DV, LLOQ and ULOQ to the canonical concentration unit, which must be the
    /// canonical amount per volume.
    pub concentration: MultiplicativeUnitConversion,
    /// Converts RATE to the canonical rate unit, which must equal the canonical amount over the
    /// canonical time in dimension and scale.
    pub rate: MultiplicativeUnitConversion,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema, Default)]
#[serde(deny_unknown_fields)]
pub struct EventPriorities {
    /// The order given to a `bolus` or `extravascular` dose row's record when its order cell is
    /// blank. Absent, such a record has no order.
    #[serde(default)]
    pub dose: Option<i32>,
    /// The order given to an `infusion` or `extravascular_infusion` dose row's record when its
    /// order cell is blank. Absent, such a record has no order; `dose` never stands in for it.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub infusion: Option<i32>,
    /// The order given to a `reset` row's record, and to the reset of a `reset_then_dose` row
    /// (whose dose takes the next order), when the row's order cell is blank (issue #495).
    /// Absent, such a record has no order, and a `reset_then_dose` row without an order cell is
    /// refused.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reset: Option<i32>,
    // The per-kind priorities of `mantra.data-binding/v1alpha1`. A v1alpha2 profile that carries
    // one is refused by name (issue #406). They are written where they are set, so a profile read
    // and written again, or hashed, keeps the orders it declares.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[schemars(skip)]
    pub bolus_dose: Option<i32>,
    #[serde(default, alias = "oral_dose", skip_serializing_if = "Option::is_none")]
    #[schemars(skip)]
    pub extravascular_dose: Option<i32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[schemars(skip)]
    pub infusion_start: Option<i32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[schemars(skip)]
    pub infusion_stop: Option<i32>,
    /// The order given to an observation row's record (observed, censored, missing or excluded)
    /// when its order cell is blank. Absent, such a record has no order.
    #[serde(default)]
    pub observation: Option<i32>,
}

impl EventPriorities {
    /// The order of an infusion row's dose record (issue #406).
    fn for_infusion(&self) -> Option<i32> {
        self.infusion.or(self.infusion_start)
    }

    /// The v1alpha1 priorities this declares, each with the v1alpha2 field that replaces it.
    fn previous_fields(&self) -> impl Iterator<Item = (&'static str, &'static str)> {
        [
            (self.bolus_dose, "bolus_dose", "`dose`"),
            (self.extravascular_dose, "extravascular_dose", "`dose`"),
            (self.infusion_start, "infusion_start", "`infusion`"),
            (
                self.infusion_stop,
                "infusion_stop",
                "nothing: an infusion row binds one dose record, ordered by `infusion`",
            ),
        ]
        .into_iter()
        .filter_map(|(value, field, replacement)| value.map(|_| (field, replacement)))
    }

    fn for_event(&self, event: &EventKind) -> Option<i32> {
        match event {
            EventKind::Dose { administration, .. } => self.dose.or(match administration {
                DoseAdministration::Iv => self.bolus_dose.or(self.infusion_start),
                DoseAdministration::Extravascular => self.extravascular_dose,
            }),
            EventKind::BolusDose { .. } => self.bolus_dose,
            EventKind::ExtravascularDose { .. } => self.extravascular_dose,
            EventKind::InfusionStart { .. } => self.infusion_start,
            EventKind::InfusionStop { .. } => self.infusion_stop,
            EventKind::Observation { .. }
            | EventKind::CensoredObservation { .. }
            | EventKind::AggregateObservation { .. }
            | EventKind::MissingObservation
            | EventKind::ExcludedObservation { .. }
            | EventKind::CovariateMeasurement { .. } => self.observation,
            // Series events lowered from a row take that row's resolved order.
            EventKind::SeriesEvent { .. } => None,
            // Covariate values lowered from a row carry no order at all (issue #60, Stage 1):
            // ordering has no effect on a subject-constant value.
            EventKind::CovariateValue { .. } => None,
            // A reset bound from a `reset` or `reset_then_dose` EVID row (issue #495).
            EventKind::Reset { .. } => self.reset,
            // A state start sorts ahead of every record at its time by kind, never by order.
            EventKind::StateStart { .. } => None,
            // Written by the binding itself, once per subject, never from a row's EVID.
            EventKind::CalendarOrigin { .. } => None,
            // Never produced by CSV binding: OccasionSwitch is inserted by execution-time
            // lowering, well after any binding-derived event priority would apply.
            EventKind::OccasionSwitch { .. } => None,
            // Never produced by CSV binding: AnalysisProbe is inserted by analysis-time lowering
            // (issue #64), well after any binding-derived event priority would apply.
            EventKind::AnalysisProbe { .. } => None,
        }
    }
}

/// Binds one source column to a declared event series (issue #52). The column is never read as a
/// running per-row value by execution: binding lowers it to `series_event` records at each
/// subject's first row and at every value change (or, for a marker series, at each declared
/// occurrence row). An `OCC` column is bound this way.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct SeriesColumnBinding {
    /// The source column lowered to the series' `series_event` records.
    pub column: String,
    pub declaration: SeriesDeclaration,
    /// Source code to declared level. When empty, a categorical cell must spell a declared level.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub level_codes: BTreeMap<String, String>,
    /// Source code (including the empty cell, `""`) to declared missing state. A blank cell with no
    /// declared missing code is an error, never an inferred missing value.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub missing_codes: BTreeMap<String, String>,
    /// Required for, and only for, a marker series: which codes mark an occurrence.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub occurrence: Option<BooleanStateMapping>,
    /// Required for, and only for, a numeric series; its canonical unit must equal the declared unit.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub unit_conversion: Option<MultiplicativeUnitConversion>,
}

/// Binds one source column to a declared categorical dose tag. Only dose rows read the column.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct DoseTagColumnBinding {
    /// The source column holding the tag, read on dose rows only.
    pub column: String,
    pub declaration: DoseTagDeclaration,
    /// Source code to declared level. When empty, a cell must spell a declared level.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub level_codes: BTreeMap<String, String>,
    /// Source code (including the empty cell, `""`) to declared missing state. A blank cell with no
    /// declared missing code is an error, never an inferred missing value.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub missing_codes: BTreeMap<String, String>,
}

fn validate_code_maps(
    context: &str,
    level_codes: &BTreeMap<String, String>,
    missing_codes: &BTreeMap<String, String>,
    levels: &[String],
    missingness: &MissingnessDeclaration,
) -> Result<()> {
    for (code, level) in level_codes {
        if !levels.contains(level) {
            return Err(MantraError::Validation(format!(
                "{context} maps code '{code}' to undeclared level '{level}'"
            )));
        }
    }
    for (code, state) in missing_codes {
        let admitted = matches!(missingness, MissingnessDeclaration::ExplicitStates { states } if states.contains(state));
        if !admitted {
            return Err(MantraError::Validation(format!(
                "{context} maps code '{code}' to undeclared missing state '{state}'"
            )));
        }
        if level_codes.contains_key(code) {
            return Err(MantraError::Validation(format!(
                "{context} maps code '{code}' to both a level and a missing state"
            )));
        }
    }
    Ok(())
}

fn categorical_cell(
    context: &str,
    raw: &str,
    level_codes: &BTreeMap<String, String>,
    missing_codes: &BTreeMap<String, String>,
    levels: &[String],
) -> Result<std::result::Result<String, String>> {
    if let Some(state) = missing_codes.get(raw) {
        return Ok(Err(state.clone()));
    }
    if raw.is_empty() {
        return Err(MantraError::Validation(format!(
            "{context} cell is blank and no missing code declares its meaning"
        )));
    }
    if level_codes.is_empty() {
        if levels.iter().any(|level| level == raw) {
            Ok(Ok(raw.to_owned()))
        } else {
            Err(MantraError::Validation(format!(
                "{context} has undeclared code '{raw}'"
            )))
        }
    } else {
        level_codes
            .get(raw)
            .cloned()
            .map(Ok)
            .ok_or_else(|| MantraError::Validation(format!("{context} has unmapped code '{raw}'")))
    }
}

impl SeriesColumnBinding {
    fn validate(&self, definitions: &ResolvedUnitDefinitions) -> Result<()> {
        let context = format!("series column '{}'", self.column);
        match &self.declaration.value {
            DeclaredValueType::Marker => {
                if self.occurrence.is_none()
                    || self.unit_conversion.is_some()
                    || !self.level_codes.is_empty()
                    || !self.missing_codes.is_empty()
                {
                    return Err(MantraError::Validation(format!(
                        "{context} binds a marker series and requires only an occurrence mapping"
                    )));
                }
                self.occurrence
                    .as_ref()
                    .expect("checked")
                    .validate(&context)?;
            }
            DeclaredValueType::Categorical { levels } => {
                if self.occurrence.is_some() || self.unit_conversion.is_some() {
                    return Err(MantraError::Validation(format!(
                        "{context} binds a categorical series and cannot declare an occurrence mapping or unit conversion"
                    )));
                }
                validate_code_maps(
                    &context,
                    &self.level_codes,
                    &self.missing_codes,
                    levels,
                    &self.declaration.missingness,
                )?;
            }
            DeclaredValueType::Numeric { unit, .. } => {
                let conversion = self.unit_conversion.as_ref().ok_or_else(|| {
                    MantraError::Validation(format!(
                        "{context} binds a numeric series and requires a unit conversion"
                    ))
                })?;
                conversion.validate(&context, definitions)?;
                if &conversion.canonical_unit != unit {
                    return Err(MantraError::Validation(format!(
                        "{context} conversion canonical unit must equal the declared unit '{unit}'"
                    )));
                }
                if self.occurrence.is_some() || !self.level_codes.is_empty() {
                    return Err(MantraError::Validation(format!(
                        "{context} binds a numeric series and cannot declare an occurrence mapping or level codes"
                    )));
                }
                validate_code_maps(
                    &context,
                    &BTreeMap::new(),
                    &self.missing_codes,
                    &[],
                    &self.declaration.missingness,
                )?;
            }
        }
        Ok(())
    }

    /// Parses one cell: `None` for a marker row that is not an occurrence, otherwise the value or
    /// declared missing state the row carries.
    fn parse(&self, raw: &str) -> Result<Option<(Option<SeriesValue>, Option<String>)>> {
        let raw = raw.trim();
        let context = format!("series column '{}'", self.column);
        match &self.declaration.value {
            DeclaredValueType::Marker => Ok(self
                .occurrence
                .as_ref()
                .expect("validated")
                .parse(raw, &context)?
                .then_some((None, None))),
            DeclaredValueType::Categorical { levels } => Ok(Some(
                match categorical_cell(
                    &context,
                    raw,
                    &self.level_codes,
                    &self.missing_codes,
                    levels,
                )? {
                    Ok(level) => (Some(SeriesValue::Level(level)), None),
                    Err(state) => (None, Some(state)),
                },
            )),
            DeclaredValueType::Numeric { .. } => {
                if let Some(state) = self.missing_codes.get(raw) {
                    return Ok(Some((None, Some(state.clone()))));
                }
                let value = parse_number(raw, &context, true)?.expect("required value");
                let value = self
                    .unit_conversion
                    .as_ref()
                    .expect("validated")
                    .apply(value, &context)?;
                Ok(Some((Some(SeriesValue::Number(value)), None)))
            }
        }
    }
}

impl DoseTagColumnBinding {
    fn validate(&self) -> Result<()> {
        validate_code_maps(
            &format!("dose tag column '{}'", self.column),
            &self.level_codes,
            &self.missing_codes,
            &self.declaration.levels,
            &self.declaration.missingness,
        )
    }

    fn parse(&self, raw: &str) -> Result<DoseTagValue> {
        Ok(
            match categorical_cell(
                &format!("dose tag column '{}'", self.column),
                raw.trim(),
                &self.level_codes,
                &self.missing_codes,
                &self.declaration.levels,
            )? {
                Ok(level) => DoseTagValue::Level(level),
                Err(missing) => DoseTagValue::Missing { missing },
            },
        )
    }
}

/// Binds one source column to a declared time-invariant covariate (issue #60, Stage 1; issue
/// #219 for the categorical branch). Unlike [`SeriesColumnBinding`], this is never read as a
/// per-row change: binding collapses a subject's rows to one declared value, and a genuinely
/// differing value across that subject's rows is a fatal binding error rather than a lowered
/// change — the same source column can be bound either way, and the binding declares which
/// semantics apply. `declaration.value` is [`DeclaredValueType::Numeric`] or
/// [`DeclaredValueType::Categorical`] (`EventDeclarations::validate` rejects `Marker`), mirroring
/// [`SeriesColumnBinding`]'s own two live branches: a numeric declaration requires
/// `unit_conversion` and forbids `level_codes`, a categorical one requires `level_codes` (mapping
/// source codes to declared levels) and forbids `unit_conversion`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct CovariateColumnBinding {
    /// The source column collapsed to each subject's one `covariate_value` record.
    pub column: String,
    pub declaration: CovariateDeclaration,
    /// Source code (including the empty cell, `""`) to declared missing state.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub missing_codes: BTreeMap<String, String>,
    /// Required for, and only for, a numeric covariate; its canonical unit must equal the
    /// declared unit.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub unit_conversion: Option<MultiplicativeUnitConversion>,
    /// Source code to declared level, required for a categorical covariate declaration.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub level_codes: BTreeMap<String, String>,
}

impl CovariateColumnBinding {
    fn validate(&self, definitions: &ResolvedUnitDefinitions) -> Result<()> {
        let context = format!("covariate column '{}'", self.column);
        match &self.declaration.value {
            DeclaredValueType::Numeric { unit, .. } => {
                let conversion = self.unit_conversion.as_ref().ok_or_else(|| {
                    MantraError::Validation(format!(
                        "{context} binds a numeric covariate and requires a unit conversion"
                    ))
                })?;
                conversion.validate(&context, definitions)?;
                if &conversion.canonical_unit != unit {
                    return Err(MantraError::Validation(format!(
                        "{context} conversion canonical unit must equal the declared unit '{unit}'"
                    )));
                }
                if !self.level_codes.is_empty() {
                    return Err(MantraError::Validation(format!(
                        "{context} binds a numeric covariate and cannot declare level codes"
                    )));
                }
                validate_code_maps(
                    &context,
                    &BTreeMap::new(),
                    &self.missing_codes,
                    &[],
                    &self.declaration.missingness,
                )
            }
            DeclaredValueType::Categorical { levels } => {
                if self.unit_conversion.is_some() {
                    return Err(MantraError::Validation(format!(
                        "{context} binds a categorical covariate and cannot declare a unit conversion"
                    )));
                }
                validate_code_maps(
                    &context,
                    &self.level_codes,
                    &self.missing_codes,
                    levels,
                    &self.declaration.missingness,
                )
            }
            DeclaredValueType::Marker => {
                // `EventDeclarations::validate` rejects a `Marker` covariate declaration outright.
                Err(MantraError::Validation(format!(
                    "{context} declares a marker covariate, which has no legal binding"
                )))
            }
        }
    }

    /// Parses one cell: the converted numeric value, a declared level, or an explicit declared
    /// missing state.
    fn parse(&self, raw: &str) -> Result<(Option<SeriesValue>, Option<String>)> {
        let raw = raw.trim();
        let context = format!("covariate column '{}'", self.column);
        match &self.declaration.value {
            DeclaredValueType::Numeric { .. } => {
                if let Some(state) = self.missing_codes.get(raw) {
                    return Ok((None, Some(state.clone())));
                }
                let value = parse_number(raw, &context, true)?.expect("required value");
                let value = self
                    .unit_conversion
                    .as_ref()
                    .expect("validated")
                    .apply(value, &context)?;
                Ok((Some(SeriesValue::Number(value)), None))
            }
            DeclaredValueType::Categorical { levels } => Ok(
                match categorical_cell(
                    &context,
                    raw,
                    &self.level_codes,
                    &self.missing_codes,
                    levels,
                )? {
                    Ok(level) => (Some(SeriesValue::Level(level)), None),
                    Err(state) => (None, Some(state)),
                },
            ),
            DeclaredValueType::Marker => unreachable!("validate rejects a marker covariate"),
        }
    }
}

/// Binds one source column to a declared covariate measured with error (issue #212, Stage 2).
/// Every row that carries a measurement emits one `covariate_measurement` record: there is no
/// change detection, so an equal value on a later row is a second observation, never collapsed.
/// Which rows carry a measurement is either every row whose cell is not blank (a blank is then
/// absence, never a missing measurement) or, with `scheduled`, the rows a schedule column marks,
/// whose cells must each be a number or a declared missing code; a scheduled row's blank is an
/// error unless `""` is a declared missing code, and an unscheduled row's value is an error.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct MeasurementColumnBinding {
    /// The source column holding the measured values.
    pub column: String,
    pub declaration: MeasuredCovariateDeclaration,
    /// Source code (including the empty cell, `""`, with a schedule) to declared missing state.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub missing_codes: BTreeMap<String, String>,
    /// Converts the measured values; its canonical unit must equal the declared numeric unit.
    pub unit_conversion: MultiplicativeUnitConversion,
    /// The rows that carry a scheduled measurement. Absent, every row with a nonblank cell is a
    /// measurement and a blank is the absence of one.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub scheduled: Option<ScheduledMeasurementRows>,
}

/// Binds one source column to a declared record value (issue #416): the number an individual
/// observation carries beside its measurement, such as a known standard deviation. The value goes
/// on the observed, censored, missing or excluded record of the row, where the declaration
/// applies to that record's endpoint, and never on a covariate measurement of the same row. Each
/// such row's cell is a number or a declared missing code; a blank is an error unless `""` is one.
/// On every other row the cell is blank or a declared missing code, and a number there is an
/// error, never dropped.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct RecordValueColumnBinding {
    /// The source column holding the values.
    pub column: String,
    /// The record value the column supplies, written into the bound event document. Naming
    /// `endpoints` requires `columns.endpoint`, and each one named must be mapped.
    pub declaration: RecordValueDeclaration,
    /// Source code (including the empty cell, `""`) to declared missing state.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub missing_codes: BTreeMap<String, String>,
    /// Converts the values; its canonical unit must equal the declared numeric unit.
    pub unit_conversion: MultiplicativeUnitConversion,
}

impl RecordValueColumnBinding {
    fn context(&self) -> String {
        format!("record value column '{}'", self.column)
    }

    fn validate(
        &self,
        endpoints: &BTreeMap<String, SemanticId>,
        definitions: &ResolvedUnitDefinitions,
    ) -> Result<()> {
        let context = self.context();
        let DeclaredValueType::Numeric { unit, .. } = &self.declaration.value else {
            return Err(MantraError::Validation(format!(
                "{context} binds a record value, which must be numeric"
            )));
        };
        self.unit_conversion.validate(&context, definitions)?;
        if &self.unit_conversion.canonical_unit != unit {
            return Err(MantraError::Validation(format!(
                "{context} conversion canonical unit must equal the declared unit '{unit}'"
            )));
        }
        if let Some(unmapped) = self
            .declaration
            .endpoints
            .iter()
            .find(|id| !endpoints.values().any(|mapped| mapped.0 == **id))
        {
            return Err(MantraError::Validation(format!(
                "{context} is declared for endpoint '{unmapped}', which no endpoint_mappings \
code maps to"
            )));
        }
        validate_code_maps(
            &context,
            &BTreeMap::new(),
            &self.missing_codes,
            &[],
            &self.declaration.missingness,
        )
    }

    /// The value one row's record carries, `None` where the row has no record to carry it.
    /// `record` is the row's observation-class record, as its endpoint; `None` on any other row.
    fn parse(&self, raw: &str, record: Option<Option<&str>>) -> Result<Option<RecordValue>> {
        let raw = raw.trim();
        let context = self.context();
        let missing = self.missing_codes.get(raw);
        let applies = record.is_some_and(|endpoint| self.declaration.applies_to(endpoint));
        if !applies {
            if raw.is_empty() || missing.is_some() {
                return Ok(None);
            }
            return Err(MantraError::Validation(match record {
                None => format!("{context} has a value on a row with no observation record"),
                Some(endpoint) => format!(
                    "{context} has a value on a row of endpoint {}, and is declared for \
endpoints {} only",
                    endpoint.unwrap_or("(none named)"),
                    self.declaration.endpoints.join(", ")
                ),
            }));
        }
        if let Some(state) = missing {
            return Ok(Some(RecordValue::Missing {
                missing: state.clone(),
            }));
        }
        if raw.is_empty() {
            return Err(MantraError::Validation(format!(
                "{context} is blank on an observation row with no declared missing code for a \
blank"
            )));
        }
        let value = parse_number(raw, &context, true)?.expect("required value");
        Ok(Some(RecordValue::Number(
            self.unit_conversion.apply(value, &context)?,
        )))
    }
}

/// The rows of a measurement column that carry a scheduled measurement: those whose `column`
/// cell `mapping` reads as true.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ScheduledMeasurementRows {
    /// The source column marking scheduled rows; it may mark the rows of several measurement
    /// columns.
    pub column: String,
    /// The codes of `column` that mark a row scheduled (true) or not (false).
    pub mapping: BooleanStateMapping,
}

/// One parsed measurement cell: a converted value or a declared missing state.
type MeasurementCell = (Option<f64>, Option<String>);

impl MeasurementColumnBinding {
    fn validate(&self, definitions: &ResolvedUnitDefinitions) -> Result<()> {
        let context = format!("measurement column '{}'", self.column);
        let DeclaredValueType::Numeric { unit, .. } = &self.declaration.value else {
            return Err(MantraError::Validation(format!(
                "{context} binds a measured covariate, which must be numeric"
            )));
        };
        self.unit_conversion.validate(&context, definitions)?;
        if &self.unit_conversion.canonical_unit != unit {
            return Err(MantraError::Validation(format!(
                "{context} conversion canonical unit must equal the declared unit '{unit}'"
            )));
        }
        if self.scheduled.is_none() && self.missing_codes.contains_key("") {
            return Err(MantraError::Validation(format!(
                "{context} declares the blank cell a missing state but no schedule: without one, \
a blank is the absence of a measurement, and a missing measurement must be scheduled"
            )));
        }
        if let Some(schedule) = &self.scheduled {
            schedule.mapping.validate("measurement schedule")?;
        }
        validate_code_maps(
            &context,
            &BTreeMap::new(),
            &self.missing_codes,
            &[],
            &self.declaration.missingness,
        )
    }

    /// Parses one row's cell, given whether the row is scheduled (`None` without a schedule):
    /// `None` where the row carries no measurement.
    fn parse(&self, raw: &str, scheduled: Option<bool>) -> Result<Option<MeasurementCell>> {
        let raw = raw.trim();
        let context = format!("measurement column '{}'", self.column);
        match scheduled {
            Some(false) if raw.is_empty() => return Ok(None),
            Some(false) => {
                return Err(MantraError::Validation(format!(
                    "{context} has a value on a row its schedule does not mark"
                )))
            }
            None if raw.is_empty() => return Ok(None),
            _ => {}
        }
        if let Some(state) = self.missing_codes.get(raw) {
            return Ok(Some((None, Some(state.clone()))));
        }
        if raw.is_empty() {
            return Err(MantraError::Validation(format!(
                "{context} is blank on a scheduled row with no declared missing code for a blank"
            )));
        }
        let value = parse_number(raw, &context, true)?.expect("required value");
        Ok(Some((
            Some(self.unit_conversion.apply(value, &context)?),
            None,
        )))
    }
}

/// One series event emitted by binding, with the source rows whose unchanged values it covers.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct SeriesLoweringEntry {
    pub subject: SubjectId,
    pub series: String,
    pub source_row: usize,
    pub time: f64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub value: Option<SeriesValue>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub missing: Option<String>,
    /// `initial`, `change`, or `occurrence`.
    pub reason: String,
    /// Later source rows of this subject carrying the same value, covered by this event.
    pub unchanged_rows: usize,
}

/// One additional dose bound from an `addl` column (issue #318). The record is the data row's
/// dose repeated at `time = row time + addl_index * interval`; it carries `record_row`, a row
/// numbered after the source's last data row, so that every record of a document keeps a row of
/// its own, and `source_row` is the data row it came from.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct DoseExpansionEntry {
    pub subject: SubjectId,
    pub source_row: usize,
    pub record_row: usize,
    /// `1..=ADDL`.
    pub addl_index: usize,
    /// The interdose interval in the canonical time unit.
    pub interval: f64,
    pub time: f64,
}

/// One covariate value emitted by binding (issue #60, Stage 1), with the source rows whose
/// repeated value it covers. Unlike [`SeriesLoweringEntry`], a *differing* value is never lowered
/// here — it is a fatal binding error instead (see [`bind_csv`]).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct CovariateLoweringEntry {
    pub subject: SubjectId,
    pub covariate: String,
    pub source_row: usize,
    pub time: f64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub value: Option<SeriesValue>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub missing: Option<String>,
    /// Later source rows of this subject repeating the same value, covered by this record.
    pub unchanged_rows: usize,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct DataBindingProfile {
    pub schema_version: String,
    /// A nonempty name for the profile. It is not written into the bound events; the binding
    /// report names the profile by the hash of its canonical JSON.
    pub id: String,
    /// The source columns that carry each standard role.
    pub columns: BindingColumns,
    /// Source EVID code to the class of row it marks (`dose`, `observation`, `state_start`,
    /// `reset` or `reset_then_dose`). Nonempty; a row whose code is not mapped fails the binding.
    pub event_codes: BTreeMap<String, BindingRowClass>,
    /// The codes of `columns.mdv` that mark an observation row missing; declared together with
    /// that column. Absent, no row is missing by MDV.
    #[serde(default)]
    pub mdv_mapping: Option<BooleanStateMapping>,
    /// The codes of `columns.cens` that mark an observation row censored; declared together with
    /// that column. Absent, no row is censored.
    #[serde(default)]
    pub cens_mapping: Option<BooleanStateMapping>,
    /// Source censoring-direction code -> direction (issue #82). Applies to rows the CENS mapping
    /// marks censored; an unmapped code is an error rather than a silent left-censor.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub cens_direction_mapping: BTreeMap<String, CensoringDirection>,
    /// Source route code to dose route; nonempty exactly when `columns.route` is bound. An
    /// unmapped code on a dose row fails the binding.
    #[serde(default)]
    pub route_mappings: BTreeMap<String, BindingRoute>,
    /// Source compartment code to dose route; nonempty exactly when `columns.compartment` is
    /// bound. Where a row's route and compartment codes both map, the routes must agree.
    #[serde(default)]
    pub compartment_mappings: BTreeMap<String, BindingRoute>,
    /// Source endpoint code -> model endpoint id (issue #46). Every observation row must carry a
    /// mapped code once an endpoint column is bound.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub endpoint_mappings: BTreeMap<String, SemanticId>,
    /// The route of a dose row whose route and compartment cells are blank or unbound. Absent,
    /// such a dose row fails the binding.
    #[serde(default)]
    pub default_route: Option<BindingRoute>,
    /// The order a record takes when its row's order cell is blank, by record kind, so a dose and
    /// an observation at one time are not ambiguous.
    #[serde(default)]
    pub event_priorities: EventPriorities,
    /// The multiplicative conversions from the source's units to the canonical units the bound
    /// events declare.
    pub units: BindingUnits,
    /// Declared event-series columns (`mantra.data-binding/v1alpha2`).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub series_columns: Vec<SeriesColumnBinding>,
    /// Declared dose-tag columns (`mantra.data-binding/v1alpha2`).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub dose_tag_columns: Vec<DoseTagColumnBinding>,
    /// Declared time-invariant covariate columns (`mantra.data-binding/v1alpha2`, issue #60,
    /// Stage 1): each subject's rows collapse to one declared value; a differing value across a
    /// subject's rows is a fatal binding error, not a lowered change.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub covariate_columns: Vec<CovariateColumnBinding>,
    /// Declared covariate measurement columns (issue #212, Stage 2): one `covariate_measurement`
    /// record per row that carries one.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub measurement_columns: Vec<MeasurementColumnBinding>,
    /// Declared record-value columns (issue #416): each observation row's record carries the
    /// column's value, or a declared missing state, beside its measurement.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub record_value_columns: Vec<RecordValueColumnBinding>,
    /// What TIME zero means (issue #303), written into the bound document. Without it a negative
    /// TIME is refused.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub timeline: Option<Timeline>,
    /// Columns holding a subject's anchor time (issue #303): each names a declared marker series
    /// (birth, enrollment, diagnosis) and holds the event time of its one occurrence, read like
    /// TIME and the same on every row of the subject that fills it.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub anchor_columns: Vec<AnchorColumnBinding>,
    /// Calendar timestamps (issue #303): TIME, the nominal time and every anchor column hold local
    /// readings in `format`, made instants through `time_zone` and the `ambiguous` rule, and TIME
    /// is their elapsed time from each subject's `origin_column` reading, in the canonical time
    /// unit. Each subject gets a `calendar_origin` record at TIME zero.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub calendar: Option<CalendarBinding>,
    /// The unit definitions (issue #240) this profile's conversions are checked against, by
    /// digest: a conversion that crosses a molar mass or a potency equivalence is checked against
    /// the declared constant. The document itself is supplied beside the profile (`mantra
    /// bind-data --unit-definitions`) and written into the bound events.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub unit_definitions: Option<UnitDefinitionsReference>,
    /// Source unit code of `columns.observation_unit` -> the conversion of that row's DV, LLOQ and
    /// ULOQ (issue #428), each into `units.concentration`'s canonical unit. Every observation row
    /// that carries a value or a limit must carry a mapped code; `units.concentration` then converts no
    /// value.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub observation_units: BTreeMap<String, MultiplicativeUnitConversion>,
    /// Where each subject's state begins when no row marks it (issue #428): a declared rule in
    /// place of a `state_start` EVID row. Absent, a subject's state begins at its state-start row,
    /// or at zero.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub state_start: Option<StateStartRule>,
    /// What the source's reset rows meant (issue #495): required with a `reset` or
    /// `reset_then_dose` EVID class, refused without one, and written into the bound document.
    /// `{"to": "zero"}` is NONMEM's reading and `{"to": "declared_initial"}` rxode2's; a reader
    /// that meets a model refuses `zero` against a declared initial amount by name.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub resets: Option<ResetDeclaration>,
    /// What the codes of `columns.ss` mean (issue #495); declared together with that column.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub steady_state: Option<dataset_codes::SteadyStateBinding>,
    /// Codes of `columns.rate` that say the model gives the infusion's rate or duration (issue
    /// #495, NONMEM's `RATE = -1` and `-2`). The row states AMT and no DUR, and the events are
    /// refused against a model that does not give that quantity.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub rate_codes: BTreeMap<String, dataset_codes::ModelInfusionQuantity>,
    /// Cell texts read as a blank cell (issue #495, NONMEM's `.`) in the columns whose blank cell
    /// has a meaning: the dose, observation, order, nominal-time, ADDL, II and SS columns. A
    /// covariate, series, measurement or record-value column declares its own `missing_codes`.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub missing_tokens: Vec<String>,
    /// A named, versioned set of declarations (issue #495), `nonmem-codes/v1`. The binder writes
    /// them out before it reads a row and the binding report shows them. Never a default, and a
    /// declaration of the profile's own that disagrees with the set is refused.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub conventions: Option<String>,
}

/// Where a subject's state begins when the source has no state-start row (issue #428).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(tag = "rule", rename_all = "snake_case", deny_unknown_fields)]
pub enum StateStartRule {
    /// At the subject's earliest dose, observation or measurement where that is before time zero;
    /// a subject with none before zero begins at zero, as without the rule.
    EarliestRecord,
    /// At one time for every subject, in `units.time`'s source unit.
    Fixed {
        /// The time. It may be negative only under a declared `timeline`, and may not follow any
        /// dose or observation of any subject.
        time: f64,
    },
}

/// A unit-definitions document named by its digest (issue #240).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct UnitDefinitionsReference {
    /// The canonical SHA-256 of the `mantra.unit-definitions/v1alpha1` document.
    pub digest: String,
}

/// A column holding one subject's anchor time (issue #303).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct AnchorColumnBinding {
    /// The source column holding the subject's anchor time, read like TIME. A subject that leaves
    /// it blank has no such anchor; two different values for one subject fail the binding.
    pub column: String,
    /// The marker series the anchor is an occurrence of, declared by this binding.
    pub series: String,
}

/// How a binding reads local calendar timestamps (issue #303).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct CalendarBinding {
    /// A `strftime` format for a local reading without an offset (`%Y-%m-%d %H:%M`).
    pub format: String,
    /// The IANA zone the readings are local to, from the bundled tz database.
    pub time_zone: String,
    /// How a reading inside a fall-back fold is resolved; one inside a spring-forward gap is
    /// always refused.
    pub ambiguous: calendar::AmbiguousLocalTime,
    /// The column holding each subject's origin reading, the instant its TIME zero is.
    pub origin_column: String,
}

impl DataBindingProfile {
    /// Dimensional relations between the canonical units: rate is amount per time (same scale,
    /// not merely the same dimension) and concentration is amount per volume. Replaces the
    /// former literal-string comparison, which rejected `mg/min` for `mg` and `min` spelt
    /// differently and accepted nothing about scale (issue #71).
    fn validate_canonical_unit_relations(
        &self,
        definitions: &ResolvedUnitDefinitions,
    ) -> Result<()> {
        let sig = |symbol: &str, what: &str| {
            definitions
                .signature(symbol)
                .map_err(|e| MantraError::Validation(format!("canonical {what} unit: {e}")))
        };
        let time = sig(&self.units.time.canonical_unit, "time")?;
        let amount = sig(&self.units.amount.canonical_unit, "amount")?;
        let concentration = sig(&self.units.concentration.canonical_unit, "concentration")?;
        let rate = sig(&self.units.rate.canonical_unit, "rate")?;
        let expected_rate = amount
            .div(&time)
            .map_err(|e| MantraError::Validation(e.to_string()))?;
        match rate.factor_to(&expected_rate) {
            Ok(f) if (f - 1.0).abs() <= 1e-9 => {}
            _ => {
                return Err(MantraError::Validation(format!(
                    "canonical rate unit `{}` must equal canonical amount/time (`{}`/`{}`) in dimension and scale",
                    self.units.rate.canonical_unit,
                    self.units.amount.canonical_unit,
                    self.units.time.canonical_unit
                )))
            }
        }
        let per_volume = concentration
            .div(&amount)
            .map_err(|e| MantraError::Validation(e.to_string()))?;
        let volume_inverse = sig("L", "volume")?
            .powi(-1)
            .map_err(|e| MantraError::Validation(e.to_string()))?;
        if !per_volume.is_commensurable(&volume_inverse) {
            return Err(MantraError::Validation(format!(
                "canonical concentration unit `{}` must be canonical amount `{}` per volume",
                self.units.concentration.canonical_unit, self.units.amount.canonical_unit
            )));
        }
        Ok(())
    }

    pub fn declarations(&self) -> EventDeclarations {
        EventDeclarations {
            record_values: self
                .record_value_columns
                .iter()
                .map(|binding| binding.declaration.clone())
                .collect(),
            series: self
                .series_columns
                .iter()
                .map(|binding| binding.declaration.clone())
                .chain(self.anchor_columns.iter().map(|binding| SeriesDeclaration {
                    id: binding.series.clone(),
                    value: DeclaredValueType::Marker,
                    missingness: MissingnessDeclaration::Forbidden,
                }))
                .collect(),
            dose_tags: self
                .dose_tag_columns
                .iter()
                .map(|binding| binding.declaration.clone())
                .collect(),
            // CSV binding does not yet produce aggregate observations: a summary-statistic column
            // binding is its own piece of work (issue #206 ships the canonical-document path
            // first), so a bound dataset declares none rather than half-declaring them.
            summary_statistics: Vec::new(),
            covariates: self
                .covariate_columns
                .iter()
                .map(|binding| binding.declaration.clone())
                .collect(),
            measured_covariates: self
                .measurement_columns
                .iter()
                .map(|binding| binding.declaration.clone())
                .collect(),
        }
    }

    /// Validate a profile that references no unit definitions.
    pub fn validate(&self) -> Result<()> {
        self.validate_with(&ResolvedUnitDefinitions::none())
    }

    /// Validate against the unit definitions supplied beside the profile (issue #240): they must
    /// be exactly the document the profile names by digest, or both absent.
    pub fn validate_with(&self, definitions: &ResolvedUnitDefinitions) -> Result<()> {
        if self.conventions.is_some() {
            return dataset_codes::expanded(self)?.0.validate_with(definitions);
        }
        match (&self.unit_definitions, definitions.digest()) {
            (None, None) => {}
            (None, Some(digest)) => {
                return Err(MantraError::Validation(format!(
                    "unit definitions {digest} were supplied but the profile names none; add \
                     `unit_definitions: {{\"digest\": \"{digest}\"}}` to the profile so its hash \
                     pins them (issue #240)"
                )))
            }
            (Some(named), None) => {
                return Err(MantraError::Validation(format!(
                    "the profile checks its conversions against unit definitions {}, which were \
                     not supplied (`mantra bind-data --unit-definitions`, issue #240)",
                    named.digest
                )))
            }
            (Some(named), Some(digest)) if named.digest != digest => {
                return Err(MantraError::Validation(format!(
                    "the profile names unit definitions {} but the supplied document is {digest} \
                     (issue #240)",
                    named.digest
                )))
            }
            (Some(_), Some(_)) => {}
        }
        self.validate_dataset_codes()?;
        match self.schema_version.as_str() {
            DATA_BINDING_SCHEMA => {
                if let Some((field, replacement)) = self.event_priorities.previous_fields().next() {
                    return Err(MantraError::Validation(format!(
                        "event_priorities.{field} is a {PREVIOUS_DATA_BINDING_SCHEMA} field; in \
{DATA_BINDING_SCHEMA} it is replaced by {replacement} (issue #406)"
                    )));
                }
            }
            PREVIOUS_DATA_BINDING_SCHEMA => {
                if self.event_priorities.infusion.is_some() {
                    return Err(MantraError::Validation(format!(
                        "event_priorities.infusion requires {DATA_BINDING_SCHEMA} (issue #406)"
                    )));
                }
                if self.event_priorities.reset.is_some()
                    || self.resets.is_some()
                    || self.event_codes.values().any(|class| {
                        matches!(
                            class,
                            BindingRowClass::Reset | BindingRowClass::ResetThenDose
                        )
                    })
                {
                    return Err(MantraError::Validation(format!(
                        "reset and reset_then_dose EVID classes, `resets` and \
event_priorities.reset require {DATA_BINDING_SCHEMA} (issue #495)"
                    )));
                }
                if self.columns.ss.is_some()
                    || self.steady_state.is_some()
                    || !self.rate_codes.is_empty()
                    || !self.missing_tokens.is_empty()
                    || self
                        .event_codes
                        .values()
                        .any(|class| *class == BindingRowClass::Other)
                {
                    return Err(MantraError::Validation(format!(
                        "a steady-state column, `rate_codes`, `missing_tokens`, `conventions` and \
an `other` EVID class require {DATA_BINDING_SCHEMA} (issue #495)"
                    )));
                }
                if !self.series_columns.is_empty()
                    || !self.dose_tag_columns.is_empty()
                    || !self.covariate_columns.is_empty()
                    || !self.measurement_columns.is_empty()
                    || !self.record_value_columns.is_empty()
                    || self.unit_definitions.is_some()
                {
                    return Err(MantraError::Validation(
                        "series, dose-tag, covariate, measurement and record-value column bindings \
and unit definitions require mantra.data-binding/v1alpha2"
                            .into(),
                    ));
                }
                if self.columns.observation_unit.is_some()
                    || !self.observation_units.is_empty()
                    || self.state_start.is_some()
                {
                    return Err(MantraError::Validation(
                        "observation units and a state-start rule require \
mantra.data-binding/v1alpha2"
                            .into(),
                    ));
                }
            }
            _ => {
                return Err(MantraError::Validation(format!(
                    "unsupported data-binding schema {}",
                    self.schema_version
                )))
            }
        }
        self.declarations().validate()?;
        if let Some(calendar) = &self.calendar {
            calendar::time_zone(&calendar.time_zone)?;
            if calendar.format.trim().is_empty() {
                return Err(MantraError::Validation(
                    "a calendar binding needs a timestamp format (issue #303)".into(),
                ));
            }
        }
        for binding in &self.anchor_columns {
            if binding.column.trim().is_empty() || binding.series.trim().is_empty() {
                return Err(MantraError::Validation(
                    "an anchor column binding names its column and its series (issue #303)".into(),
                ));
            }
        }
        for binding in &self.series_columns {
            binding.validate(definitions)?;
        }
        for binding in &self.dose_tag_columns {
            binding.validate()?;
        }
        for binding in &self.covariate_columns {
            binding.validate(definitions)?;
        }
        for binding in &self.measurement_columns {
            binding.validate(definitions)?;
        }
        for binding in &self.record_value_columns {
            binding.validate(&self.endpoint_mappings, definitions)?;
        }
        if self.id.trim().is_empty() || self.event_codes.is_empty() {
            return Err(MantraError::Validation(
                "binding id and event_codes cannot be empty".into(),
            ));
        }
        let mut names = self.columns.names();
        names.extend(
            self.series_columns
                .iter()
                .map(|binding| binding.column.as_str()),
        );
        names.extend(
            self.dose_tag_columns
                .iter()
                .map(|binding| binding.column.as_str()),
        );
        names.extend(
            self.covariate_columns
                .iter()
                .map(|binding| binding.column.as_str()),
        );
        names.extend(
            self.measurement_columns
                .iter()
                .map(|binding| binding.column.as_str()),
        );
        names.extend(
            self.record_value_columns
                .iter()
                .map(|binding| binding.column.as_str()),
        );
        // A schedule column may mark the rows of several measurement columns, so it is checked
        // against the other roles, not against itself.
        let schedules: BTreeSet<&str> = self
            .measurement_columns
            .iter()
            .filter_map(|binding| binding.scheduled.as_ref().map(|s| s.column.as_str()))
            .collect();
        names.extend(schedules.iter().copied());
        if names.iter().any(|name| name.trim().is_empty()) {
            return Err(MantraError::Validation(
                "column names cannot be empty".into(),
            ));
        }
        let unique: BTreeSet<_> = names.iter().copied().collect();
        if unique.len() != names.len() {
            return Err(MantraError::Validation(
                "a source column cannot be assigned multiple binding roles".into(),
            ));
        }
        match (&self.columns.mdv, &self.mdv_mapping) {
            (Some(_), Some(mapping)) => mapping.validate("MDV")?,
            (None, None) => {}
            _ => {
                return Err(MantraError::Validation(
                    "MDV column and mapping must be declared together".into(),
                ))
            }
        }
        match (&self.columns.cens, &self.cens_mapping) {
            (Some(_), Some(mapping)) => mapping.validate("CENS")?,
            (None, None) => {}
            _ => {
                return Err(MantraError::Validation(
                    "CENS column and mapping must be declared together".into(),
                ))
            }
        }
        match (
            &self.columns.cens_direction,
            self.cens_direction_mapping.is_empty(),
        ) {
            (Some(_), true) => {
                return Err(MantraError::Validation(
                    "censoring-direction column requires nonempty cens_direction_mapping".into(),
                ))
            }
            (None, false) => {
                return Err(MantraError::Validation(
                    "cens_direction_mapping requires a censoring-direction column".into(),
                ))
            }
            _ => {}
        }
        if self.columns.cens_direction.is_some() && self.columns.cens.is_none() {
            return Err(MantraError::Validation(
                "a censoring-direction column requires the CENS column".into(),
            ));
        }
        if self.columns.uloq.is_some() && self.columns.cens_direction.is_none() {
            return Err(MantraError::Validation(
                "a ULOQ column requires a censoring-direction column".into(),
            ));
        }
        for direction in self.cens_direction_mapping.values() {
            let (needs_lloq, needs_uloq) = match direction {
                CensoringDirection::Left => (true, false),
                CensoringDirection::Right => (false, true),
                CensoringDirection::Interval => (true, true),
            };
            if (needs_lloq && self.columns.lloq.is_none())
                || (needs_uloq && self.columns.uloq.is_none())
            {
                return Err(MantraError::Validation(format!(
                    "{} censoring is mapped but its limit column is not bound",
                    direction.as_str()
                )));
            }
        }
        self.units.time.validate("time", definitions)?;
        self.units.amount.validate("amount", definitions)?;
        self.units
            .concentration
            .validate("concentration", definitions)?;
        self.units.rate.validate("rate", definitions)?;
        self.validate_canonical_unit_relations(definitions)?;
        if self.event_codes.keys().any(|code| code.is_empty()) {
            return Err(MantraError::Validation(
                "event code mappings cannot contain an empty code".into(),
            ));
        }
        match (&self.columns.route, self.route_mappings.is_empty()) {
            (Some(_), true) => {
                return Err(MantraError::Validation(
                    "route column requires nonempty route_mappings".into(),
                ))
            }
            (None, false) => {
                return Err(MantraError::Validation(
                    "route_mappings require a route column".into(),
                ))
            }
            _ => {}
        }
        match (
            &self.columns.compartment,
            self.compartment_mappings.is_empty(),
        ) {
            (Some(_), true) => {
                return Err(MantraError::Validation(
                    "compartment column requires nonempty compartment_mappings".into(),
                ))
            }
            (None, false) => {
                return Err(MantraError::Validation(
                    "compartment_mappings require a compartment column".into(),
                ))
            }
            _ => {}
        }
        match (&self.columns.endpoint, self.endpoint_mappings.is_empty()) {
            (Some(_), true) => {
                return Err(MantraError::Validation(
                    "endpoint column requires nonempty endpoint_mappings".into(),
                ))
            }
            (None, false) => {
                return Err(MantraError::Validation(
                    "endpoint_mappings require an endpoint column".into(),
                ))
            }
            _ => {}
        }
        if self
            .endpoint_mappings
            .values()
            .any(|endpoint| endpoint.0.trim().is_empty())
        {
            return Err(MantraError::Validation(
                "endpoint_mappings cannot map to an empty endpoint id".into(),
            ));
        }
        match (
            &self.columns.observation_unit,
            self.observation_units.is_empty(),
        ) {
            (Some(_), true) => {
                return Err(MantraError::Validation(
                    "observation-unit column requires nonempty observation_units".into(),
                ))
            }
            (None, false) => {
                return Err(MantraError::Validation(
                    "observation_units require an observation-unit column".into(),
                ))
            }
            _ => {}
        }
        for (code, conversion) in &self.observation_units {
            if code.trim().is_empty() {
                return Err(MantraError::Validation(
                    "observation_units cannot contain an empty code".into(),
                ));
            }
            conversion.validate(&format!("observation unit '{code}'"), definitions)?;
            if conversion.canonical_unit != self.units.concentration.canonical_unit {
                return Err(MantraError::Validation(format!(
                    "observation unit '{code}' converts to `{}`, not to the canonical \
concentration unit `{}`: a document has one",
                    conversion.canonical_unit, self.units.concentration.canonical_unit
                )));
            }
        }
        if let Some(rule) = &self.state_start {
            if self
                .event_codes
                .values()
                .any(|class| *class == BindingRowClass::StateStart)
            {
                return Err(MantraError::Validation(
                    "a state-start rule and a state_start EVID class both say where a subject's \
state begins; declare one"
                        .into(),
                ));
            }
            match rule {
                StateStartRule::EarliestRecord => {}
                StateStartRule::Fixed { time } if !time.is_finite() => {
                    return Err(MantraError::Validation(
                        "a fixed state-start time must be finite".into(),
                    ))
                }
                StateStartRule::Fixed { time } if *time < 0.0 && self.timeline.is_none() => {
                    return Err(MantraError::Validation(
                        "a negative state-start time needs a declared timeline saying what TIME \
zero is (issue #303)"
                            .into(),
                    ))
                }
                StateStartRule::Fixed { .. } => {}
            }
        }
        let binds_resets = self.event_codes.values().any(|class| {
            matches!(
                class,
                BindingRowClass::Reset | BindingRowClass::ResetThenDose
            )
        });
        match (&self.resets, binds_resets) {
            (None, true) => {
                return Err(MantraError::Validation(
                    "a reset or reset_then_dose EVID class needs `resets.to` to say what the \
source's reset meant: `declared_initial` (every compartment to its declared initial amount, \
rxode2's reading) or `zero` (NONMEM's reading) (issue #495)"
                        .into(),
                ))
            }
            (Some(_), false) => {
                return Err(MantraError::Validation(
                    "`resets` is declared and no EVID class is a reset or reset_then_dose \
(issue #495)"
                        .into(),
                ))
            }
            _ => {}
        }
        if self.event_codes.values().any(|class| {
            matches!(
                class,
                BindingRowClass::Dose | BindingRowClass::ResetThenDose
            )
        }) && self.columns.amt.is_none()
            && (self.columns.rate.is_none() || self.columns.dur.is_none())
        {
            return Err(MantraError::Validation(
                "dose bindings require AMT or both RATE and DUR columns".into(),
            ));
        }
        if self
            .event_codes
            .values()
            .any(|class| *class == BindingRowClass::Observation)
            && self.columns.dv.is_none()
        {
            return Err(MantraError::Validation(
                "observation bindings require a DV column".into(),
            ));
        }
        Ok(())
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum BindingReportStatus {
    Success,
    Failed,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ConversionSummary {
    pub quantity: String,
    pub source_unit: String,
    pub canonical_unit: String,
    pub factor: f64,
    pub values_converted: usize,
    /// The declared molar mass or potency equivalence the factor was checked against (issue
    /// #240); omitted for a conversion the unit codes alone imply.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub declared: Option<Conversion>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct BindingLineage {
    pub source_row: usize,
    pub canonical_indices: Vec<usize>,
    pub derivations: Vec<String>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct DataBindingReport {
    pub schema_version: String,
    pub status: BindingReportStatus,
    pub profile_hash: String,
    pub source_hash: String,
    pub semantic_event_fingerprint: Option<String>,
    pub source_record_count: usize,
    pub canonical_record_count: usize,
    pub state_counts: BTreeMap<String, usize>,
    pub diagnostics: Vec<Diagnostic>,
    pub conversions: Vec<ConversionSummary>,
    pub lineage: Vec<BindingLineage>,
    /// Series events emitted from declared series columns. Reusing an OCC value later in a subject
    /// is a value change back to an earlier level; whether those occasions share a random effect is
    /// the model's `pooled_by_key` versus `independent` occasion rule, not a binding decision.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub series_lowering: Vec<SeriesLoweringEntry>,
    /// Covariate values emitted from declared covariate columns (issue #60, Stage 1).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub covariate_lowering: Vec<CovariateLoweringEntry>,
    /// Every additional dose an `addl` column implied (issue #318), with the row its record
    /// carries and the data row it came from.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub dose_expansion: Vec<DoseExpansionEntry>,
    /// The digest of the unit definitions the conversions were checked against (issue #240).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub unit_definitions: Option<String>,
    /// The declarations the profile's convention set stood for (issue #495).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub conventions: Option<dataset_codes::ConventionExpansion>,
    /// Cells read as blank by a declared missing token, by column (issue #495).
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub missing_tokens_read: BTreeMap<String, usize>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct DataBindingOutcome {
    pub document: Option<CanonicalEventDocument>,
    pub report: DataBindingReport,
}

type CompiledRowEvent = (EventKind, f64, Option<i32>, Option<String>);

fn sha256(bytes: &[u8]) -> String {
    format!("{:x}", Sha256::digest(bytes))
}

fn profile_hash(profile: &DataBindingProfile) -> Result<String> {
    serde_json_canonicalizer::to_vec(profile)
        .map(|bytes| sha256(&bytes))
        .map_err(|error| MantraError::Serialization(error.to_string()))
}

/// A stable fingerprint of a compiled event scenario (issue #64): a canonical-JSON SHA-256 hash of
/// every subject's own record stream plus the document's declarations, mirroring [`profile_hash`]'s
/// own construction. A `DerivedMetricReport` records this alongside the model's own semantic hash
/// so a report states which scenario it evaluated, distinct from and orthogonal to which model.
pub fn scenario_fingerprint(population: &SegmentedPopulation) -> Result<String> {
    canonical_hash(population)
}

/// SHA-256 of any serializable value's canonical JSON (RFC 8785), the construction shared by
/// [`profile_hash`], [`scenario_fingerprint`] and the derived-metric request hash (issue #64).
pub fn canonical_hash<T: Serialize>(value: &T) -> Result<String> {
    serde_json_canonicalizer::to_vec(value)
        .map(|bytes| sha256(&bytes))
        .map_err(|error| MantraError::Serialization(error.to_string()))
}

/// The derivation note a dose row whose infusion fields the model resolves carries.
const MODEL_RESOLVED_DOSE_FIELDS: &str = "missing dose fields are resolved by the scientific model";

/// Decisions 3 and 4 of `docs/reset-steady-state-conventions.md` (issue #495) for the resets a
/// binding lowered: no source read says what another tool's reset does to an infusion in force,
/// to the repeats of an earlier `ADDL` or to a lagged dose, so a reset that falls while one is
/// running is refused with its rows, and the analyst writes the meaning in the data. A row whose
/// time goes back after a reset is refused too: MANTRA has one event time per subject.
fn refuse_unstated_resets(
    records: &[EventRecord],
    repeat_parents: &BTreeMap<usize, usize>,
    derivations: &BTreeMap<usize, Vec<String>>,
) -> Result<()> {
    let mut by_subject: BTreeMap<&SubjectId, Vec<&EventRecord>> = BTreeMap::new();
    for record in records {
        by_subject.entry(&record.subject).or_default().push(record);
    }
    let ordered_before = |record: &EventRecord, reset: &EventRecord| {
        record.time < reset.time
            || (record.time == reset.time
                && matches!((record.order, reset.order), (Some(a), Some(b)) if a < b))
    };
    for (subject, events) in by_subject {
        let resets: Vec<&EventRecord> = events
            .iter()
            .copied()
            .filter(|record| {
                matches!(
                    record.event,
                    EventKind::Reset {
                        steady_state: None,
                        ..
                    }
                )
            })
            .collect();
        if resets.is_empty() {
            continue;
        }
        // Each dose row's own record, for the repeats expanded from it.
        let parents: BTreeMap<usize, &EventRecord> = events
            .iter()
            .copied()
            .filter(|record| {
                matches!(record.event, EventKind::Dose { .. })
                    && !repeat_parents.contains_key(&record.source_row)
            })
            .map(|record| (record.source_row, record))
            .collect();
        for reset in &resets {
            for record in &events {
                if let EventKind::Reset {
                    steady_state: Some(regimen),
                    ..
                } = &record.event
                {
                    let last = regimen
                        .running_at_reset()?
                        .into_iter()
                        .fold(0.0_f64, |last, (_, remaining)| last.max(remaining));
                    if ordered_before(record, reset)
                        && record.time + last > reset.time
                        && !dataset_codes::replaced_between(&events, record, reset)
                    {
                        return Err(MantraError::Validation(format!(
                            "subject {}: the reset on row {} at time {} falls while an infusion \
implied by the steady state of row {} is in force; no source read says what its reset does to one \
(issue #495, decision 3)",
                            subject.0, reset.source_row, reset.time, record.source_row
                        )));
                    }
                    continue;
                }
                let EventKind::Dose { duration, .. } = &record.event else {
                    continue;
                };
                if ordered_before(record, reset)
                    && dataset_codes::replaced_between(&events, record, reset)
                {
                    continue;
                }
                let parent_row = repeat_parents.get(&record.source_row).copied();
                let row = parent_row.unwrap_or(record.source_row);
                if ordered_before(record, reset) {
                    if let Some(duration) = duration {
                        if record.time + duration > reset.time {
                            return Err(MantraError::Validation(format!(
                                "subject {}: the reset on row {} at time {} falls while the \
infusion of row {row} (started at {}, {duration} long) is in force; no source read says what \
its reset does to one, so the meaning is written in the data: an infusion that ended at the \
reset is one of a shorter duration (issue #495, decision 3)",
                                subject.0, reset.source_row, reset.time, record.time
                            )));
                        }
                    } else if derivations.get(&row).is_some_and(|notes| {
                        notes.iter().any(|note| note == MODEL_RESOLVED_DOSE_FIELDS)
                    }) {
                        return Err(MantraError::Validation(format!(
                            "subject {}: the reset on row {} at time {} follows the infusion of \
row {row} whose rate and duration the model gives, so whether it is in force at the reset \
cannot be decided by the data; state RATE or DUR on the row (issue #495, decision 3)",
                            subject.0, reset.source_row, reset.time
                        )));
                    }
                } else if let Some(parent) = parent_row.and_then(|row| parents.get(&row)) {
                    if ordered_before(parent, reset) {
                        return Err(MantraError::Validation(format!(
                            "subject {}: the reset on row {} at time {} falls before the last \
repeat of row {row}'s ADDL (a repeat at time {}); cancelled repeats are not listed, so list the \
doses given after the reset as rows of their own (issue #495, decision 3)",
                            subject.0, reset.source_row, reset.time, record.time
                        )));
                    }
                }
            }
            for record in &events {
                if repeat_parents.contains_key(&record.source_row)
                    || record.event.is_declared_value_only()
                    || matches!(record.event, EventKind::CovariateMeasurement { .. })
                {
                    continue;
                }
                if record.source_row > reset.source_row && record.time < reset.time {
                    return Err(MantraError::Validation(format!(
                        "subject {}: row {} at time {} follows the reset on row {} at time {} and \
goes back in time; MANTRA has one event time per subject, read by its clocks, occasions and \
series. Either a time column that increases, or a separate subject identifier per period where \
the periods share no random effect (issue #495, decision 4)",
                        subject.0, record.source_row, record.time, reset.source_row, reset.time
                    )));
                }
            }
        }
    }
    Ok(())
}

fn failed_outcome(
    profile_hash: String,
    source_hash: String,
    source_record_count: usize,
    error: impl ToString,
) -> DataBindingOutcome {
    DataBindingOutcome {
        document: None,
        report: DataBindingReport {
            unit_definitions: None,
            conventions: None,
            missing_tokens_read: BTreeMap::new(),
            schema_version: DATA_BINDING_REPORT_SCHEMA.into(),
            status: BindingReportStatus::Failed,
            profile_hash,
            source_hash,
            semantic_event_fingerprint: None,
            source_record_count,
            canonical_record_count: 0,
            state_counts: BTreeMap::new(),
            diagnostics: vec![Diagnostic {
                code: "binding_failed".into(),
                status: Status::Failed,
                message: error.to_string(),
                context: BTreeMap::new(),
            }],
            conversions: Vec::new(),
            lineage: Vec::new(),
            series_lowering: Vec::new(),
            covariate_lowering: Vec::new(),
            dose_expansion: Vec::new(),
        },
    }
}

fn parse_number(value: &str, field: &str, required: bool) -> Result<Option<f64>> {
    if value.trim().is_empty() {
        return if required {
            Err(MantraError::Validation(format!("{field} is required")))
        } else {
            Ok(None)
        };
    }
    let parsed: f64 = value
        .trim()
        .parse()
        .map_err(|_| MantraError::Validation(format!("malformed {field} value '{value}'")))?;
    if !parsed.is_finite() {
        return Err(MantraError::Validation(format!("{field} must be finite")));
    }
    Ok(Some(parsed))
}

fn value_at<'a>(
    record: &'a csv::StringRecord,
    indices: &BTreeMap<String, usize>,
    column: &str,
) -> Result<&'a str> {
    record
        .get(*indices.get(column).ok_or_else(|| {
            MantraError::Validation(format!("source is missing configured column '{column}'"))
        })?)
        .ok_or_else(|| MantraError::Validation(format!("row lacks column '{column}'")))
}

fn optional_value<'a>(
    record: &'a csv::StringRecord,
    indices: &BTreeMap<String, usize>,
    column: &Option<String>,
) -> Result<&'a str> {
    match column {
        Some(column) => value_at(record, indices, column),
        None => Ok(""),
    }
}

fn resolve_route(
    profile: &DataBindingProfile,
    record: &csv::StringRecord,
    indices: &BTreeMap<String, usize>,
) -> Result<BindingRoute> {
    let route = match &profile.columns.route {
        Some(column) => {
            let code = value_at(record, indices, column)?.trim();
            if code.is_empty() {
                None
            } else {
                Some(*profile.route_mappings.get(code).ok_or_else(|| {
                    MantraError::Validation(format!("unsupported route code '{code}'"))
                })?)
            }
        }
        None => None,
    };
    let compartment = match &profile.columns.compartment {
        Some(column) => {
            let code = value_at(record, indices, column)?.trim();
            if code.is_empty() {
                None
            } else {
                Some(*profile.compartment_mappings.get(code).ok_or_else(|| {
                    MantraError::Validation(format!("unsupported compartment code '{code}'"))
                })?)
            }
        }
        None => None,
    };
    if route.is_some() && compartment.is_some() && route != compartment {
        return Err(MantraError::Validation(
            "route and compartment mappings disagree".into(),
        ));
    }
    route
        .or(compartment)
        .or(profile.default_route)
        .ok_or_else(|| MantraError::Validation("dose row has no declared route".into()))
}

/// Resolves a row's endpoint through the profile's `endpoint_mappings` (issue #46). `None` when
/// no endpoint column is bound; a bound column with an empty or unmapped code is an error.
fn resolve_endpoint(
    profile: &DataBindingProfile,
    record: &csv::StringRecord,
    indices: &BTreeMap<String, usize>,
) -> Result<Option<SemanticId>> {
    let Some(column) = &profile.columns.endpoint else {
        return Ok(None);
    };
    let code = value_at(record, indices, column)?.trim();
    if code.is_empty() {
        return Err(MantraError::Validation(
            "observation row has an empty endpoint code".into(),
        ));
    }
    profile
        .endpoint_mappings
        .get(code)
        .cloned()
        .map(Some)
        .ok_or_else(|| MantraError::Validation(format!("unsupported endpoint code '{code}'")))
}

/// The word a binding report counts a record's state under (`observed`, `censored`, `missing`,
/// `excluded`, `dose`, ...).
pub fn event_state(event: &EventKind) -> &'static str {
    match event {
        EventKind::Dose { .. } => "dose",
        EventKind::BolusDose { .. } => "bolus_dose",
        EventKind::ExtravascularDose { .. } => "extravascular_dose",
        EventKind::InfusionStart { .. } => "infusion_start",
        EventKind::InfusionStop { .. } => "infusion_stop",
        EventKind::Observation { .. } => "observed",
        EventKind::CensoredObservation { .. } => "censored",
        EventKind::AggregateObservation { .. } => "aggregate",
        EventKind::MissingObservation => "missing",
        EventKind::ExcludedObservation { .. } => "excluded",
        EventKind::SeriesEvent { .. } => "series_event",
        EventKind::CovariateValue { .. } => "covariate_value",
        EventKind::CovariateMeasurement { value: Some(_), .. } => "covariate_measured",
        EventKind::CovariateMeasurement { value: None, .. } => "covariate_measurement_missing",
        EventKind::Reset { .. } => "reset",
        EventKind::StateStart { .. } => "state_start",
        EventKind::CalendarOrigin { .. } => "calendar_origin",
        EventKind::OccasionSwitch { .. } => "occasion_switch",
        EventKind::AnalysisProbe { .. } => "analysis_probe",
    }
}

fn json_value<T: Serialize>(value: &T) -> Result<serde_json::Value> {
    serde_json::to_value(value).map_err(|error| MantraError::Serialization(error.to_string()))
}

pub fn semantic_fingerprint(document: &CanonicalEventDocument) -> Result<String> {
    let mut records: Vec<serde_json::Value> = document
        .records
        .iter()
        .map(|record| {
            let mut value = serde_json::to_value(record)
                .map_err(|error| MantraError::Serialization(error.to_string()))?;
            value
                .as_object_mut()
                .expect("event record serializes as object")
                .remove("source_row");
            Ok(value)
        })
        .collect::<Result<_>>()?;
    // Each record's canonical form is computed once: computed inside the comparator, it cost a
    // 300-subject fit about two serial seconds.
    records.sort_by_cached_key(|record| {
        serde_json_canonicalizer::to_string(record).unwrap_or_default()
    });
    // Each declaration group enters the fingerprint only when it is non-empty, so adding a
    // group leaves every document that does not use it hashing exactly as before.
    let mut semantics = serde_json::Map::new();
    semantics.insert("units".into(), json_value(&document.units)?);
    if !document.series.is_empty() || !document.dose_tags.is_empty() {
        semantics.insert("series".into(), json_value(&document.series)?);
        semantics.insert("dose_tags".into(), json_value(&document.dose_tags)?);
    }
    if !document.summary_statistics.is_empty() {
        semantics.insert(
            "summary_statistics".into(),
            json_value(&document.summary_statistics)?,
        );
    }
    if !document.record_values.is_empty() {
        semantics.insert("record_values".into(), json_value(&document.record_values)?);
    }
    semantics.insert("records".into(), serde_json::Value::Array(records));
    let semantics = serde_json::Value::Object(semantics);
    serde_json_canonicalizer::to_vec(&semantics)
        .map(|bytes| sha256(&bytes))
        .map_err(|error| MantraError::Serialization(error.to_string()))
}

/// Compiles CSV bytes with a pre-validated, standalone binding artifact. All row-level
/// failures are returned as a failed report with no partial event document.
/// What one CSV row says of time beyond its TIME (issue #303): its nominal time, its anchor
/// columns' `(index, time)`, its calendar origin instant and the notes on how readings resolved.
type RowTimes = (
    Option<f64>,
    Vec<(usize, f64)>,
    Option<jiff::Timestamp>,
    Vec<String>,
);

pub fn bind_csv(profile: &DataBindingProfile, source: &[u8]) -> DataBindingOutcome {
    bind_csv_with_definitions(profile, source, None)
}

/// [`bind_csv`] with the unit definitions the profile names (issue #240). The bound document
/// carries them, so a reader of its units reads them under the same definitions.
pub fn bind_csv_with_definitions(
    profile: &DataBindingProfile,
    source: &[u8],
    unit_definitions: Option<&UnitDefinitions>,
) -> DataBindingOutcome {
    let source_hash = sha256(source);
    let profile_hash = match profile_hash(profile) {
        Ok(hash) => hash,
        Err(error) => return failed_outcome(String::new(), source_hash, 0, error),
    };
    let definitions = match ResolvedUnitDefinitions::from_optional(unit_definitions) {
        Ok(definitions) => definitions,
        Err(error) => return failed_outcome(profile_hash, source_hash, 0, error),
    };
    let (expanded, conventions) = match dataset_codes::expanded(profile) {
        Ok(expanded) => expanded,
        Err(error) => return failed_outcome(profile_hash, source_hash, 0, error),
    };
    let profile = &expanded;
    if let Err(error) = profile.validate_with(&definitions) {
        return failed_outcome(profile_hash, source_hash, 0, error);
    }
    let mut reader = csv::ReaderBuilder::new()
        .flexible(false)
        .from_reader(source);
    let headers = match reader.headers() {
        Ok(headers) => headers.clone(),
        Err(error) => {
            return failed_outcome(
                profile_hash,
                source_hash,
                0,
                format!("malformed CSV header: {error}"),
            )
        }
    };
    let mut indices = BTreeMap::new();
    for (index, header) in headers.iter().enumerate() {
        if indices.insert(header.to_owned(), index).is_some() {
            return failed_outcome(
                profile_hash,
                source_hash,
                0,
                format!("duplicate CSV header '{header}'"),
            );
        }
    }
    const UNSUPPORTED_SEMANTIC_COLUMNS: [&str; 7] =
        ["ADDL", "SS", "II", "RESET", "OCC", "DVID", "NOMTIME"];
    if let Some(header) = headers.iter().find(|header| {
        let bound_as_series = profile
            .series_columns
            .iter()
            .any(|binding| binding.column == *header);
        let bound_as_endpoint = profile.columns.endpoint.as_deref() == Some(header);
        let bound_as_nominal = profile.columns.nominal_time.as_deref() == Some(header);
        let bound_as_repeat = [
            &profile.columns.addl,
            &profile.columns.ii,
            &profile.columns.ss,
        ]
        .into_iter()
        .any(|column| column.as_deref() == Some(header));
        !bound_as_series
            && !bound_as_endpoint
            && !bound_as_nominal
            && !bound_as_repeat
            && UNSUPPORTED_SEMANTIC_COLUMNS
                .iter()
                .any(|unsupported| header.eq_ignore_ascii_case(unsupported))
    }) {
        return failed_outcome(
            profile_hash,
            source_hash,
            0,
            format!("unsupported G0 source semantic column '{header}'"),
        );
    }
    let bound_columns = profile
        .columns
        .names()
        .into_iter()
        .chain(
            profile
                .series_columns
                .iter()
                .map(|binding| binding.column.as_str()),
        )
        .chain(
            profile
                .dose_tag_columns
                .iter()
                .map(|binding| binding.column.as_str()),
        )
        .chain(
            profile
                .covariate_columns
                .iter()
                .map(|binding| binding.column.as_str()),
        )
        .chain(profile.measurement_columns.iter().flat_map(|binding| {
            std::iter::once(binding.column.as_str())
                .chain(binding.scheduled.as_ref().map(|s| s.column.as_str()))
        }))
        .chain(
            profile
                .record_value_columns
                .iter()
                .map(|binding| binding.column.as_str()),
        )
        .chain(
            profile
                .anchor_columns
                .iter()
                .map(|binding| binding.column.as_str()),
        )
        .chain(
            profile
                .calendar
                .iter()
                .map(|calendar| calendar.origin_column.as_str()),
        );
    for name in bound_columns {
        if !indices.contains_key(name) {
            return failed_outcome(
                profile_hash,
                source_hash,
                0,
                format!("source is missing configured column '{name}'"),
            );
        }
    }

    let mut records = Vec::new();
    // (subject, time, source_row, series index, parsed cell) for every row of a series column.
    type SeriesCell = (Option<SeriesValue>, Option<String>);
    // (subject, time, source_row, series index, row order, parsed cell).
    type LoweredSeriesCell = (
        SubjectId,
        f64,
        usize,
        usize,
        Option<i32>,
        Option<SeriesCell>,
    );
    let mut series_cells: Vec<LoweredSeriesCell> = Vec::new();
    // (subject, time, source_row, covariate index, parsed cell) for every row of a covariate
    // column — every row parses to a definite value or missing state (unlike a series cell, a
    // covariate column has no marker-typed "not an occurrence" case).
    type LoweredCovariateCell = (SubjectId, f64, usize, usize, SeriesCell);
    let mut covariate_cells: Vec<LoweredCovariateCell> = Vec::new();
    let mut derivations: BTreeMap<usize, Vec<String>> = BTreeMap::new();
    // (record index, source row, ADDL index, interval) of every additional dose (issue #318).
    let mut expanded_doses: Vec<(usize, usize, usize, f64)> = Vec::new();
    // Calendar timestamps (issue #303): the zone, and seconds per canonical time unit.
    let calendar_reader = match profile.calendar.as_ref().map(|calendar| {
        Ok::<_, MantraError>((
            calendar,
            calendar::time_zone(&calendar.time_zone)?,
            mantra_types::units::engine()
                .signature(&profile.units.time.canonical_unit)
                .map_err(|e| MantraError::Validation(format!("canonical time unit: {e}")))?
                .scale(),
        ))
    }) {
        Some(Ok(reader)) => Some(reader),
        Some(Err(error)) => return failed_outcome(profile_hash, source_hash, 0, error),
        None => None,
    };
    // Each subject's calendar origin instant and first row, and its anchor times.
    let mut calendar_origins: BTreeMap<SubjectId, (jiff::Timestamp, usize)> = BTreeMap::new();
    let mut anchor_cells: BTreeMap<(SubjectId, usize), (f64, usize)> = BTreeMap::new();
    let mut source_count = 0usize;
    let mut conversion_counts = [0usize; 4];
    // Values converted under each declared observation unit (issue #428).
    let mut observation_unit_counts: BTreeMap<&str, usize> = BTreeMap::new();
    // Doses whose rate or duration the source leaves to the model, and the blank cells a declared
    // token made (issue #495).
    let mut model_infusions: BTreeMap<usize, dataset_codes::ModelInfusionQuantity> =
        BTreeMap::new();
    let mut missing_tokens_read: BTreeMap<String, usize> = BTreeMap::new();
    for (source_row, result) in reader.records().enumerate() {
        source_count = source_row + 1;
        let record = match result {
            Ok(record) => record,
            Err(error) => {
                return failed_outcome(
                    profile_hash,
                    source_hash,
                    source_count,
                    format!("malformed CSV at data row {source_row}: {error}"),
                )
            }
        };
        let source_record = record;
        let record = dataset_codes::without_missing_tokens(
            profile,
            &source_record,
            &indices,
            &mut missing_tokens_read,
        );
        let mut row_series: Vec<(f64, usize, Option<SeriesCell>)> = Vec::new();
        let mut row_covariates: Vec<(f64, usize, SeriesCell)> = Vec::new();
        let mut row_measurements: Vec<(f64, usize, MeasurementCell)> = Vec::new();
        let mut row_extra: RowTimes = (None, Vec::new(), None, Vec::new());
        // The row's additional doses (issue #318): their count and the converted interval.
        let mut row_repeat: Option<(usize, f64)> = None;
        let compiled = (|| -> Result<Vec<CompiledRowEvent>> {
            let subject = value_at(&record, &indices, &profile.columns.id)?.trim();
            if subject.is_empty() {
                return Err(MantraError::Validation("ID cannot be empty".into()));
            }
            // A time column: a number in TIME's source unit, or under a calendar binding a local
            // reading, made an instant through the declared zone and its elapsed time from the
            // subject's origin reading.
            let mut notes: Vec<String> = Vec::new();
            let mut read_time = |raw: &str, label: &str, required: bool| -> Result<Option<f64>> {
                let Some((calendar, zone, seconds_per_unit)) = &calendar_reader else {
                    return parse_number(raw, label, required)?
                        .map(|value| profile.units.time.apply(value, label))
                        .transpose();
                };
                if raw.trim().is_empty() {
                    if required {
                        return Err(MantraError::Validation(format!("{label} is required")));
                    }
                    return Ok(None);
                }
                let instant = |text: &str,
                               what: &str|
                 -> Result<(jiff::Timestamp, Option<String>)> {
                    let named = |error: MantraError| match error {
                        MantraError::Validation(message) => {
                            MantraError::Validation(format!("{what}: {message}"))
                        }
                        other => other,
                    };
                    let reading = calendar::parse_local(text, &calendar.format).map_err(named)?;
                    calendar::local_instant(reading, zone, calendar.ambiguous).map_err(named)
                };
                let origin_text = value_at(&record, &indices, &calendar.origin_column)?;
                let (origin, origin_note) = instant(origin_text, "the calendar origin")?;
                let (at, note) = instant(raw, label)?;
                notes.extend(
                    origin_note
                        .into_iter()
                        .chain(note)
                        .map(|n| format!("{label}: {n}")),
                );
                Ok(Some(
                    calendar::seconds_between(origin, at) / seconds_per_unit,
                ))
            };
            let time = read_time(
                value_at(&record, &indices, &profile.columns.time)?,
                "TIME",
                true,
            )?
            .expect("required value");
            if time < 0.0 && profile.timeline.is_none() {
                return Err(MantraError::Validation(
                    "TIME cannot be negative without a declared timeline saying what TIME zero is \
(issue #303)"
                        .into(),
                ));
            }
            conversion_counts[0] += 1;
            let nominal_time = match &profile.columns.nominal_time {
                Some(column) => {
                    read_time(value_at(&record, &indices, column)?, "NOMINAL_TIME", false)?
                }
                None => None,
            };
            let mut row_anchors: Vec<(usize, f64)> = Vec::new();
            for (index, binding) in profile.anchor_columns.iter().enumerate() {
                if let Some(anchor) = read_time(
                    value_at(&record, &indices, &binding.column)?,
                    &binding.column,
                    false,
                )? {
                    row_anchors.push((index, anchor));
                }
            }
            let row_origin = match &calendar_reader {
                Some((calendar, zone, _)) => {
                    let text = value_at(&record, &indices, &calendar.origin_column)?;
                    let reading = calendar::parse_local(text, &calendar.format)?;
                    Some(calendar::local_instant(reading, zone, calendar.ambiguous)?.0)
                }
                None => None,
            };
            for (index, binding) in profile.series_columns.iter().enumerate() {
                let cell = binding.parse(value_at(&record, &indices, &binding.column)?)?;
                row_series.push((time, index, cell));
            }
            for (index, binding) in profile.covariate_columns.iter().enumerate() {
                let cell = binding.parse(value_at(&record, &indices, &binding.column)?)?;
                row_covariates.push((time, index, cell));
            }
            for (index, binding) in profile.measurement_columns.iter().enumerate() {
                let scheduled = binding
                    .scheduled
                    .as_ref()
                    .map(|schedule| {
                        schedule.mapping.parse(
                            value_at(&record, &indices, &schedule.column)?.trim(),
                            "measurement schedule",
                        )
                    })
                    .transpose()?;
                let raw = value_at(&record, &indices, &binding.column)?;
                if let Some(cell) = binding.parse(raw, scheduled)? {
                    row_measurements.push((time, index, cell));
                }
            }
            let order = parse_number(
                optional_value(&record, &indices, &profile.columns.order)?,
                "event order",
                false,
            )?
            .map(|value| {
                if value.fract() != 0.0 || value < i32::MIN as f64 || value > i32::MAX as f64 {
                    Err(MantraError::Validation(
                        "event order must be a 32-bit integer".into(),
                    ))
                } else {
                    Ok(value as i32)
                }
            })
            .transpose()?;
            let evid = value_at(&record, &indices, &profile.columns.evid)?.trim();
            let class = profile.event_codes.get(evid).ok_or_else(|| {
                MantraError::Validation(format!("unsupported EVID code '{evid}'"))
            })?;
            let mdv = match &profile.mdv_mapping {
                Some(mapping) => mapping.parse(
                    optional_value(&record, &indices, &profile.columns.mdv)?.trim(),
                    "MDV",
                )?,
                None => false,
            };
            let cens = match &profile.cens_mapping {
                Some(mapping) => mapping.parse(
                    optional_value(&record, &indices, &profile.columns.cens)?.trim(),
                    "CENS",
                )?,
                None => false,
            };
            let reason =
                optional_value(&record, &indices, &profile.columns.exclusion_reason)?.trim();
            let additional = parse_number(
                optional_value(&record, &indices, &profile.columns.addl)?,
                "ADDL",
                false,
            )?
            .map(|value| {
                if value.fract() != 0.0 || value < 0.0 || value > u32::MAX as f64 {
                    Err(MantraError::Validation(format!(
                        "ADDL must be a nonnegative integer, not {value} (issue #318)"
                    )))
                } else {
                    Ok(value as usize)
                }
            })
            .transpose()?
            .unwrap_or(0);
            let interval = parse_number(
                optional_value(&record, &indices, &profile.columns.ii)?,
                "II",
                false,
            )?;
            let steady = match &profile.columns.ss {
                Some(column) => profile.steady_state_of(value_at(&record, &indices, column)?)?,
                None => None,
            };
            if steady.is_some()
                && !matches!(
                    class,
                    BindingRowClass::Dose | BindingRowClass::ResetThenDose
                )
            {
                return Err(MantraError::Validation(
                    "a steady-state code on a row that is not a dose (issue #495)".into(),
                ));
            }
            if additional > 0 {
                if !matches!(
                    class,
                    BindingRowClass::Dose | BindingRowClass::ResetThenDose
                ) {
                    return Err(MantraError::Validation(format!(
                        "ADDL {additional} on a row that is not a dose (issue #318)"
                    )));
                }
                let Some(interval) = interval.filter(|value| *value > 0.0) else {
                    return Err(MantraError::Validation(format!(
                        "ADDL {additional} needs a positive II (issue #318)"
                    )));
                };
                if nominal_time.is_some() {
                    return Err(MantraError::Validation(
                        "an ADDL row with a nominal time: the additional doses' nominal times \
are not declared, and a nominal time is never synthesized (issues #303, #318)"
                            .into(),
                    ));
                }
                let interval = profile.units.time.apply(interval, "II")?;
                conversion_counts[0] += 1;
                row_repeat = Some((additional, interval));
            } else if interval.is_some_and(|value| value < 0.0) {
                return Err(MantraError::Validation(
                    "II cannot be negative (issue #318)".into(),
                ));
            }
            let mut output = Vec::new();
            // A reset row (issue #495): every compartment set back, to what `resets.to` says the
            // source meant. A `reset_then_dose` row's reset takes the row's order and its dose the
            // next one, so the two records from one row are reset-then-dose and nothing else.
            let mut order = order;
            if matches!(
                class,
                BindingRowClass::Reset | BindingRowClass::ResetThenDose
            ) {
                if cens || !reason.is_empty() {
                    return Err(MantraError::Validation(
                        "a reset row cannot be censored or carry an observation exclusion reason \
(issue #495)"
                            .into(),
                    ));
                }
                if !optional_value(&record, &indices, &profile.columns.dv)?
                    .trim()
                    .is_empty()
                {
                    return Err(MantraError::Validation(
                        "a reset row carries DV; a reset and an observation are two rows \
(issue #495)"
                            .into(),
                    ));
                }
                let meaning = match profile.resets.map(|declared| declared.to) {
                    Some(ResetTarget::Zero) => "zero",
                    Some(ResetTarget::DeclaredInitial) | None => "declared_initial",
                };
                let reset_order = match class {
                    BindingRowClass::Reset => order.or(profile.event_priorities.reset),
                    _ => Some(order.or(profile.event_priorities.reset).ok_or_else(|| {
                        MantraError::Validation(
                            "a reset_then_dose row needs an order so its reset comes before its \
dose: fill the row's order cell or declare event_priorities.reset (issue #495)"
                                .into(),
                        )
                    })?),
                };
                if *class == BindingRowClass::Reset {
                    for (column, name) in [
                        (&profile.columns.amt, "AMT"),
                        (&profile.columns.rate, "RATE"),
                        (&profile.columns.dur, "DUR"),
                    ] {
                        if !optional_value(&record, &indices, column)?.trim().is_empty() {
                            return Err(MantraError::Validation(format!(
                                "a reset row carries {name}; a reset that also doses is a \
reset_then_dose row (issue #495)"
                            )));
                        }
                    }
                }
                output.push((
                    EventKind::Reset {
                        compartments: Vec::new(),
                        assignment: None,
                        steady_state: None,
                    },
                    time,
                    reset_order,
                    Some(format!(
                        "EVID {} bound as a reset of every compartment (resets.to = {meaning})",
                        match class {
                            BindingRowClass::Reset => "reset",
                            _ => "reset_then_dose",
                        }
                    )),
                ));
                if let Some(reset_order) = reset_order.filter(|_| *class != BindingRowClass::Reset)
                {
                    order = Some(reset_order.checked_add(1).ok_or_else(|| {
                        MantraError::Validation(
                            "a reset_then_dose row's order leaves no next order for its dose \
(issue #495)"
                                .into(),
                        )
                    })?);
                    derivations.entry(source_row).or_default().push(format!(
                        "reset_then_dose: the reset at order {reset_order}, the dose at order {}",
                        reset_order + 1
                    ));
                }
            }
            match class {
                BindingRowClass::Reset => {}
                BindingRowClass::Other => {
                    if cens || !reason.is_empty() {
                        return Err(MantraError::Validation(
                            "an `other` row cannot be censored or carry an observation exclusion \
reason (issue #495)"
                                .into(),
                        ));
                    }
                    for (column, name) in [
                        (&profile.columns.amt, "AMT"),
                        (&profile.columns.rate, "RATE"),
                        (&profile.columns.dur, "DUR"),
                        (&profile.columns.dv, "DV"),
                    ] {
                        let cell = optional_value(&record, &indices, column)?;
                        // NONMEM's datasets write zero for "none" here.
                        if parse_number(cell, name, false)?.is_some_and(|value| value != 0.0) {
                            return Err(MantraError::Validation(format!(
                                "an `other` row carries {name}, which it would not bind (issue \
#495)"
                            )));
                        }
                    }
                    derivations.entry(source_row).or_default().push(
                        "EVID other: no event of its own; its series, covariate and measurement \
cells are read"
                            .into(),
                    );
                }
                BindingRowClass::StateStart => {
                    output.push((
                        EventKind::StateStart { equilibrate: None },
                        time,
                        order,
                        None,
                    ));
                }
                BindingRowClass::Observation => {
                    let dv = parse_number(
                        optional_value(&record, &indices, &profile.columns.dv)?,
                        "DV",
                        false,
                    )?;
                    if usize::from(mdv) + usize::from(cens) + usize::from(!reason.is_empty()) > 1 {
                        return Err(MantraError::Validation(
                            "contradictory MDV/CENS/exclusion states".into(),
                        ));
                    }
                    if mdv && dv.is_some() {
                        return Err(MantraError::Validation(
                            "MDV marks a missing observation but DV is present".into(),
                        ));
                    }
                    // The row's own unit where a unit column states it (issue #428).
                    let row_unit = match &profile.columns.observation_unit {
                        Some(column) => {
                            let code = value_at(&record, &indices, column)?.trim();
                            if code.is_empty() && !cens && dv.is_none() {
                                None
                            } else {
                                Some(profile.observation_units.get_key_value(code).ok_or_else(
                                    || {
                                        MantraError::Validation(format!(
                                            "unsupported observation unit code '{code}'"
                                        ))
                                    },
                                )?)
                            }
                        }
                        None => None,
                    };
                    let concentration =
                        row_unit.map_or(&profile.units.concentration, |(_, conversion)| conversion);
                    let mut count_converted = || match row_unit {
                        Some((code, _)) => {
                            *observation_unit_counts.entry(code.as_str()).or_insert(0) += 1
                        }
                        None => conversion_counts[2] += 1,
                    };
                    let event = if !reason.is_empty() {
                        let value = dv
                            .map(|value| concentration.apply(value, "DV"))
                            .transpose()?;
                        if value.is_some() {
                            count_converted();
                        }
                        EventKind::ExcludedObservation {
                            value,
                            reason: reason.into(),
                        }
                    } else if cens {
                        let direction = match &profile.columns.cens_direction {
                            Some(column) => {
                                let code = value_at(&record, &indices, column)?.trim();
                                *profile.cens_direction_mapping.get(code).ok_or_else(|| {
                                    MantraError::Validation(format!(
                                        "unknown censoring-direction code '{code}'"
                                    ))
                                })?
                            }
                            None => CensoringDirection::Left,
                        };
                        let mut limit = |column: &Option<String>, label: &str| -> Result<f64> {
                            let value = parse_number(
                                optional_value(&record, &indices, column)?,
                                label,
                                true,
                            )?
                            .expect("required value");
                            count_converted();
                            concentration.apply(value, label)
                        };
                        let lloq = match direction {
                            CensoringDirection::Left | CensoringDirection::Interval => {
                                Some(limit(&profile.columns.lloq, "LLOQ")?)
                            }
                            CensoringDirection::Right => None,
                        };
                        let uloq = match direction {
                            CensoringDirection::Right | CensoringDirection::Interval => {
                                Some(limit(&profile.columns.uloq, "ULOQ")?)
                            }
                            CensoringDirection::Left => None,
                        };
                        EventKind::CensoredObservation {
                            direction,
                            lloq,
                            uloq,
                        }
                    } else if mdv {
                        EventKind::MissingObservation
                    } else {
                        let value = dv.ok_or_else(|| MantraError::Validation("observation row has no DV and is not marked missing, censored, or excluded".into()))?;
                        let value = concentration.apply(value, "DV")?;
                        count_converted();
                        EventKind::Observation { value }
                    };
                    let order = order.or_else(|| profile.event_priorities.for_event(&event));
                    output.push((event, time, order, None));
                }
                BindingRowClass::Dose | BindingRowClass::ResetThenDose => {
                    let tags = profile
                        .dose_tag_columns
                        .iter()
                        .map(|binding| {
                            Ok((
                                binding.declaration.id.clone(),
                                binding.parse(value_at(&record, &indices, &binding.column)?)?,
                            ))
                        })
                        .collect::<Result<BTreeMap<_, _>>>()?;
                    if cens || !reason.is_empty() {
                        return Err(MantraError::Validation(
                            "dose row cannot be censored or carry an observation exclusion reason"
                                .into(),
                        ));
                    }
                    let amount = parse_number(
                        optional_value(&record, &indices, &profile.columns.amt)?,
                        "AMT",
                        false,
                    )?;
                    let rate_cell = optional_value(&record, &indices, &profile.columns.rate)?;
                    let model_gives = profile.rate_codes.get(rate_cell.trim()).copied();
                    let rate = if model_gives.is_some() {
                        None
                    } else {
                        parse_number(rate_cell, "RATE", false)?
                    };
                    // AMT zero or blank, a rate and no interval: the infusion that had run at that
                    // rate for ever, which ends at the row's time (issue #495, decision 9).
                    let constant_infusion = steady.is_some()
                        && amount.is_none_or(|value| value == 0.0)
                        && rate.is_some_and(|value| value > 0.0)
                        && interval.is_none_or(|value| value == 0.0);
                    let amount = amount.filter(|_| !constant_infusion);
                    if amount.is_some_and(|value| value <= 0.0) {
                        return Err(MantraError::Validation("AMT must be positive".into()));
                    }
                    let amount = amount
                        .map(|value| profile.units.amount.apply(value, "AMT"))
                        .transpose()?;
                    conversion_counts[1] += usize::from(amount.is_some());
                    let duration = parse_number(
                        optional_value(&record, &indices, &profile.columns.dur)?,
                        "DUR",
                        false,
                    )?;
                    let rate = rate.filter(|value| *value != 0.0);
                    let duration = duration.filter(|value| *value != 0.0);
                    if rate.is_some_and(|value| value < 0.0)
                        || duration.is_some_and(|value| value < 0.0)
                    {
                        return Err(MantraError::Validation(
                            "RATE and DUR cannot be negative".into(),
                        ));
                    }
                    let route = resolve_route(profile, &record, &indices)?;
                    let is_infusion_route = matches!(
                        route,
                        BindingRoute::Infusion | BindingRoute::ExtravascularInfusion
                    );
                    let administration = if route == BindingRoute::ExtravascularInfusion {
                        DoseAdministration::Extravascular
                    } else {
                        DoseAdministration::Iv
                    };
                    if let Some(gives) = model_gives {
                        let code = rate_cell.trim();
                        if !is_infusion_route {
                            return Err(MantraError::Validation(format!(
                                "RATE {code} says the model gives the infusion, and the row's \
route is not an infusion route (issue #495)"
                            )));
                        }
                        if amount.is_none() || duration.is_some() {
                            return Err(MantraError::Validation(format!(
                                "RATE {code} says the model gives the infusion: the row states \
AMT and no DUR (issue #495)"
                            )));
                        }
                        model_infusions.insert(source_row, gives);
                    }
                    let own_dose = output.len();
                    if constant_infusion {
                        if !is_infusion_route {
                            return Err(MantraError::Validation(
                                "RATE/DUR require an infusion route".into(),
                            ));
                        }
                        if duration.is_some() || additional > 0 {
                            return Err(MantraError::Validation(
                                "a steady-state row with RATE and neither AMT nor II is a constant \
infusion that ends at the row's time: it has no DUR and no ADDL (issue #495)"
                                    .into(),
                            ));
                        }
                        let rate = rate
                            .map(|value| profile.units.rate.apply(value, "RATE"))
                            .transpose()?;
                        conversion_counts[3] += 1;
                        let (code, mode) = steady.clone().expect("a constant infusion's code");
                        output.push((
                            dataset_codes::reset(SteadyStateRegimen {
                                administration,
                                amount: None,
                                rate,
                                duration: None,
                                lag: None,
                                bioavailability: None,
                                interval: None,
                                mode: mode.mode().expect("a steady-state code"),
                                history: profile.steady_history(),
                            }),
                            time,
                            order
                                .or(profile.event_priorities.reset)
                                .or(profile.event_priorities.for_infusion()),
                            Some(format!(
                                "SS {code} without II: the state of a constant infusion at RATE, \
which ends at the row's time"
                            )),
                        ));
                    } else if is_infusion_route && rate.is_none() && duration.is_none() {
                        output.push((
                            EventKind::Dose {
                                administration,
                                amount,
                                rate: None,
                                duration: None,
                                lag: None,
                                bioavailability: None,
                                tags: tags.clone(),
                            },
                            time,
                            order.or(profile.event_priorities.for_infusion()),
                            Some(MODEL_RESOLVED_DOSE_FIELDS.into()),
                        ));
                    } else if is_infusion_route || rate.is_some() || duration.is_some() {
                        if !is_infusion_route {
                            return Err(MantraError::Validation(
                                "RATE/DUR require an infusion route".into(),
                            ));
                        }
                        let converted_rate = rate
                            .map(|value| profile.units.rate.apply(value, "RATE"))
                            .transpose()?;
                        conversion_counts[3] += usize::from(converted_rate.is_some());
                        let converted_duration = duration
                            .map(|value| profile.units.time.apply(value, "DUR"))
                            .transpose()?;
                        conversion_counts[0] += usize::from(converted_duration.is_some());
                        let (rate, duration, derivation): (f64, f64, String) =
                            match (amount, converted_rate, converted_duration) {
                                (Some(amount), Some(rate), Some(duration)) => {
                                    let implied = rate * duration;
                                    let tolerance = 1e-9 * amount.abs().max(implied.abs()).max(1.0);
                                    if (amount - implied).abs() > tolerance {
                                        return Err(MantraError::Validation(
                                            "inconsistent AMT/RATE/DUR infusion triple".into(),
                                        ));
                                    }
                                    (rate, duration, "validated AMT = RATE * DUR".into())
                                }
                                (Some(amount), Some(rate), None) => {
                                    (rate, amount / rate, "derived DUR = AMT / RATE".into())
                                }
                                (Some(amount), None, Some(duration)) => (
                                    amount / duration,
                                    duration,
                                    "derived RATE = AMT / DUR".into(),
                                ),
                                (None, Some(rate), Some(duration)) => {
                                    (rate, duration, "derived AMT = RATE * DUR".into())
                                }
                                _ => {
                                    return Err(MantraError::Validation(
                                        "infusion requires at least two of AMT, RATE, and DUR"
                                            .into(),
                                    ))
                                }
                            };
                        if !rate.is_finite()
                            || !duration.is_finite()
                            || rate <= 0.0
                            || duration <= 0.0
                        {
                            return Err(MantraError::Validation(
                                "derived infusion RATE and DUR must be positive and finite".into(),
                            ));
                        }
                        output.push((
                            EventKind::Dose {
                                administration,
                                amount: Some(rate * duration),
                                rate: Some(rate),
                                duration: Some(duration),
                                lag: None,
                                bioavailability: None,
                                tags: tags.clone(),
                            },
                            time,
                            order.or(profile.event_priorities.for_infusion()),
                            Some(derivation),
                        ));
                    } else {
                        let event = match route {
                            BindingRoute::Bolus => EventKind::Dose {
                                administration: DoseAdministration::Iv,
                                amount,
                                rate: None,
                                duration: None,
                                lag: None,
                                bioavailability: None,
                                tags: tags.clone(),
                            },
                            BindingRoute::Extravascular => EventKind::Dose {
                                administration: DoseAdministration::Extravascular,
                                amount,
                                rate: None,
                                duration: None,
                                lag: None,
                                bioavailability: None,
                                tags: tags.clone(),
                            },
                            BindingRoute::Infusion | BindingRoute::ExtravascularInfusion => {
                                unreachable!()
                            }
                        };
                        output.push((
                            event.clone(),
                            time,
                            order.or_else(|| profile.event_priorities.for_event(&event)),
                            None,
                        ));
                    }
                    if let Some((code, mode)) = steady.filter(|_| !constant_infusion) {
                        let steady = profile.steady_reset_before(
                            &output[own_dose],
                            interval,
                            order.is_some(),
                            &code,
                            mode,
                        )?;
                        conversion_counts[0] += 1;
                        // A reset_then_dose row's reset already holds the order before the dose's.
                        if *class == BindingRowClass::ResetThenDose {
                            let next = |order: Option<i32>| order.and_then(|o| o.checked_add(1));
                            output[own_dose].2 = next(output[own_dose].2);
                            output.insert(own_dose, (steady.0, steady.1, next(steady.2), steady.3));
                        } else {
                            output.insert(own_dose, steady);
                        }
                    }
                }
            }
            for (_, _, _, derivation) in &output {
                if let Some(derivation) = derivation {
                    derivations
                        .entry(source_row)
                        .or_default()
                        .push(derivation.clone());
                }
            }
            row_extra = (nominal_time, row_anchors, row_origin, notes);
            Ok(output)
        })();
        let compiled = match compiled {
            Ok(compiled) => compiled,
            Err(error) => {
                let hint = dataset_codes::suggestion(profile, &source_record, &indices);
                return failed_outcome(
                    profile_hash,
                    source_hash,
                    source_count,
                    format!("data row {source_row}: {error}{hint}"),
                );
            }
        };
        let subject = match value_at(&record, &indices, &profile.columns.id) {
            Ok(subject) => SubjectId(subject.trim().into()),
            Err(error) => return failed_outcome(profile_hash, source_hash, source_count, error),
        };
        let row_endpoint = if compiled
            .iter()
            .any(|(event, _, _, _)| event.is_observation())
        {
            match resolve_endpoint(profile, &record, &indices) {
                Ok(endpoint) => endpoint,
                Err(error) => {
                    return failed_outcome(
                        profile_hash,
                        source_hash,
                        source_count,
                        format!("data row {source_row}: {error}"),
                    )
                }
            }
        } else {
            None
        };
        let carrier = compiled
            .iter()
            .any(|(event, _, _, _)| event.is_observation())
            .then(|| row_endpoint.as_ref().map(|endpoint| endpoint.0.as_str()));
        let row_values = profile
            .record_value_columns
            .iter()
            .filter_map(|binding| {
                value_at(&record, &indices, &binding.column)
                    .and_then(|raw| binding.parse(raw, carrier))
                    .map(|value| value.map(|value| (binding.declaration.id.clone(), value)))
                    .transpose()
            })
            .collect::<Result<BTreeMap<String, RecordValue>>>();
        let row_values = match row_values {
            Ok(values) => values,
            Err(error) => {
                return failed_outcome(
                    profile_hash,
                    source_hash,
                    source_count,
                    format!("data row {source_row}: {error}"),
                )
            }
        };
        let row_order = compiled.first().and_then(|(_, _, order, _)| *order);
        for (time, index, cell) in row_series {
            series_cells.push((subject.clone(), time, source_row, index, row_order, cell));
        }
        for (time, index, cell) in row_covariates {
            covariate_cells.push((subject.clone(), time, source_row, index, cell));
        }
        // A measurement takes its row's order and is pushed before the row's own records, so it
        // sorts before them: a value measured on a dosing row was taken before the dose.
        for (time, index, (value, missing)) in row_measurements {
            let binding = &profile.measurement_columns[index];
            derivations.entry(source_row).or_default().push(format!(
                "covariate '{}' measurement emitted from column '{}'",
                binding.declaration.id, binding.column
            ));
            records.push(EventRecord {
                record_values: Default::default(),
                nominal_time: None,
                endpoint: None,
                subject: subject.clone(),
                time,
                order: row_order,
                source_row,
                event: EventKind::CovariateMeasurement {
                    covariate: binding.declaration.id.clone(),
                    value,
                    missing,
                },
            });
        }
        let (nominal_time, row_anchors, row_origin, notes) = std::mem::take(&mut row_extra);
        derivations.entry(source_row).or_default().extend(notes);
        if let Some(origin) = row_origin {
            match calendar_origins.get(&subject) {
                Some((first, _)) if *first != origin => {
                    return failed_outcome(
                        profile_hash,
                        source_hash,
                        source_count,
                        format!(
                            "data row {source_row}: subject {} has differing calendar origins \
({first} and {origin}); a subject's TIME zero is one instant (issue #303)",
                            subject.0
                        ),
                    )
                }
                Some(_) => {}
                None => {
                    calendar_origins.insert(subject.clone(), (origin, source_row));
                }
            }
        }
        for (index, anchor) in row_anchors {
            match anchor_cells.get(&(subject.clone(), index)) {
                Some((first, _)) if *first != anchor => {
                    return failed_outcome(
                        profile_hash,
                        source_hash,
                        source_count,
                        format!(
                            "data row {source_row}: subject {} has differing values in anchor \
column '{}' ({first} and {anchor}); an anchor occurs once (issue #303)",
                            subject.0, profile.anchor_columns[index].column
                        ),
                    )
                }
                Some(_) => {}
                None => {
                    anchor_cells.insert((subject.clone(), index), (anchor, source_row));
                }
            }
        }
        for (event, time, order, _) in compiled {
            let carries_schedule =
                event.is_observation() || matches!(event, EventKind::Dose { .. });
            let repeats = matches!(event, EventKind::Dose { .. })
                .then_some(row_repeat)
                .flatten();
            records.push(EventRecord {
                record_values: if event.is_observation() {
                    row_values.clone()
                } else {
                    Default::default()
                },
                nominal_time: if carries_schedule { nominal_time } else { None },
                endpoint: if event.is_observation() {
                    row_endpoint.clone()
                } else {
                    None
                },
                subject: subject.clone(),
                time,
                order,
                source_row,
                event,
            });
            // Each additional dose is its own record at `time + k II` (issue #318). Its source
            // row is assigned after the last data row, below, so every record keeps a row of
            // its own; the dose-expansion table maps it back to this row.
            if let Some((additional, interval)) = repeats {
                let parent = records.last().expect("just pushed").clone();
                for index in 1..=additional {
                    let mut repeat = parent.clone();
                    repeat.time = parent.time + index as f64 * interval;
                    expanded_doses.push((records.len(), source_row, index, interval));
                    records.push(repeat);
                }
                derivations.entry(source_row).or_default().push(format!(
                    "ADDL {additional} at II {interval} expanded into {additional} additional \
dose records"
                ));
            }
        }
    }
    // A later steady-state row cancels the additional doses still to come (issue #495).
    let (cancelled, cancelled_by_row) = dataset_codes::cancelled_repeats(&records, &expanded_doses);
    for (source_row, (count, by)) in cancelled_by_row {
        derivations.entry(source_row).or_default().push(format!(
            "{count} additional doses at or after the steady-state row {by} left out: it cancels \
the doses still pending"
        ));
    }
    if !cancelled.is_empty() {
        let mut kept = 0usize;
        let place: Vec<Option<usize>> = (0..records.len())
            .map(|index| {
                (!cancelled.contains(&index)).then(|| {
                    kept += 1;
                    kept - 1
                })
            })
            .collect();
        let mut index = 0usize;
        records.retain(|_| {
            index += 1;
            place[index - 1].is_some()
        });
        expanded_doses.retain_mut(|entry| match place[entry.0] {
            Some(place) => {
                entry.0 = place;
                true
            }
            None => false,
        });
    }
    // Synthetic rows for the additional doses, numbered after the last data row in the order
    // the expansions were made (source row, then dose index).
    let mut dose_expansion = Vec::with_capacity(expanded_doses.len());
    let mut repeat_parents: BTreeMap<usize, usize> = BTreeMap::new();
    for (offset, (record_index, source_row, addl_index, interval)) in
        expanded_doses.iter().enumerate()
    {
        let record_row = source_count + offset;
        let record = &mut records[*record_index];
        record.source_row = record_row;
        repeat_parents.insert(record_row, *source_row);
        dose_expansion.push(DoseExpansionEntry {
            subject: record.subject.clone(),
            source_row: *source_row,
            record_row,
            addl_index: *addl_index,
            interval: *interval,
            time: record.time,
        });
    }

    // Bound resets (issue #495, decisions 3 and 4 of `docs/reset-steady-state-conventions.md`):
    // what is still running at a reset, and a time that goes back after one, are refused by name
    // with their rows, never guessed.
    if profile.resets.is_some() {
        if let Err(error) = refuse_unstated_resets(&records, &repeat_parents, &derivations) {
            return failed_outcome(profile_hash, source_hash, source_count, error);
        }
    }

    // A declared state start (issue #428): one record per subject the rule places, on the row the
    // rule reads.
    if let Some(rule) = &profile.state_start {
        let mut earliest: BTreeMap<&SubjectId, &EventRecord> = BTreeMap::new();
        for record in &records {
            if matches!(record.event, EventKind::Dose { .. })
                || record.event.is_observation()
                || matches!(record.event, EventKind::CovariateMeasurement { .. })
            {
                earliest
                    .entry(&record.subject)
                    .and_modify(|first| {
                        if record.time < first.time {
                            *first = record;
                        }
                    })
                    .or_insert(record);
            }
        }
        let mut starts = Vec::new();
        for (subject, first) in earliest {
            let time = match rule {
                StateStartRule::EarliestRecord if first.time < 0.0 => first.time,
                StateStartRule::EarliestRecord => continue,
                StateStartRule::Fixed { time } => {
                    match profile.units.time.apply(*time, "state-start time") {
                        Ok(time) => time,
                        Err(error) => {
                            return failed_outcome(profile_hash, source_hash, source_count, error)
                        }
                    }
                }
            };
            derivations
                .entry(first.source_row)
                .or_default()
                .push(format!("state start at {time} placed by the declared rule"));
            starts.push(EventRecord {
                record_values: Default::default(),
                nominal_time: None,
                endpoint: None,
                subject: subject.clone(),
                time,
                order: None,
                source_row: first.source_row,
                event: EventKind::StateStart { equilibrate: None },
            });
        }
        records.extend(starts);
    }

    // Lower each series column to events at a subject's first row and each value change, in
    // time then source-row order. Rows repeating the in-force value emit nothing but are counted.
    series_cells.sort_by(|left, right| {
        left.0
            .cmp(&right.0)
            .then_with(|| left.3.cmp(&right.3))
            .then_with(|| left.1.total_cmp(&right.1))
            .then_with(|| left.4.unwrap_or(0).cmp(&right.4.unwrap_or(0)))
            .then_with(|| left.2.cmp(&right.2))
    });
    let mut series_lowering: Vec<SeriesLoweringEntry> = Vec::new();
    let mut previous: Option<(SubjectId, usize, SeriesCell)> = None;
    for (subject, time, source_row, index, row_order, cell) in series_cells {
        let binding = &profile.series_columns[index];
        let Some(cell) = cell else {
            continue;
        };
        let is_marker = matches!(binding.declaration.value, DeclaredValueType::Marker);
        let same_stream = previous
            .as_ref()
            .is_some_and(|(prev_subject, prev_index, _)| {
                *prev_subject == subject && *prev_index == index
            });
        let reason = if is_marker {
            "occurrence"
        } else if !same_stream {
            "initial"
        } else if previous
            .as_ref()
            .is_some_and(|(_, _, prev_cell)| *prev_cell == cell)
        {
            if let Some(entry) = series_lowering.last_mut() {
                entry.unchanged_rows += 1;
            }
            continue;
        } else {
            "change"
        };
        let event = EventKind::SeriesEvent {
            series: binding.declaration.id.clone(),
            value: cell.0.clone(),
            missing: cell.1.clone(),
        };
        derivations.entry(source_row).or_default().push(format!(
            "series '{}' {reason} event emitted from column '{}'",
            binding.declaration.id, binding.column
        ));
        records.push(EventRecord {
            record_values: Default::default(),
            nominal_time: None,
            endpoint: None,
            subject: subject.clone(),
            time,
            order: row_order,
            source_row,
            event,
        });
        series_lowering.push(SeriesLoweringEntry {
            subject: subject.clone(),
            series: binding.declaration.id.clone(),
            source_row,
            time,
            value: cell.0.clone(),
            missing: cell.1.clone(),
            reason: reason.into(),
            unchanged_rows: 0,
        });
        previous = Some((subject, index, cell));
    }

    // Lower each covariate column to exactly one value per subject: the deliberate flip side of a
    // series column. A source column bound this way must be genuinely constant per subject — a
    // differing value across a subject's rows is a fatal binding error, not a lowered change; bind
    // it as a series column instead if it varies. Sorted by source row (not time) so "first row"
    // means the first-bound row deterministically, regardless of whether the source is time-sorted.
    covariate_cells.sort_by(|left, right| {
        left.0
            .cmp(&right.0)
            .then_with(|| left.3.cmp(&right.3))
            .then_with(|| left.2.cmp(&right.2))
    });
    let mut covariate_lowering: Vec<CovariateLoweringEntry> = Vec::new();
    let mut previous: Option<(SubjectId, usize, SeriesCell)> = None;
    for (subject, time, source_row, index, cell) in covariate_cells {
        let binding = &profile.covariate_columns[index];
        let same_stream = previous
            .as_ref()
            .is_some_and(|(prev_subject, prev_index, _)| {
                *prev_subject == subject && *prev_index == index
            });
        if same_stream {
            let prev_cell = &previous.as_ref().expect("checked").2;
            if *prev_cell == cell {
                if let Some(entry) = covariate_lowering.last_mut() {
                    entry.unchanged_rows += 1;
                }
                continue;
            }
            return failed_outcome(
                profile_hash,
                source_hash,
                source_count,
                format!(
                    "subject {} has differing values for covariate '{}' bound as \
time-invariant (column '{}'); bind it as a series column instead if it genuinely varies",
                    subject.0, binding.declaration.id, binding.column
                ),
            );
        }
        let event = EventKind::CovariateValue {
            covariate: binding.declaration.id.clone(),
            value: cell.0.clone(),
            missing: cell.1.clone(),
        };
        derivations.entry(source_row).or_default().push(format!(
            "covariate '{}' value emitted from column '{}'",
            binding.declaration.id, binding.column
        ));
        records.push(EventRecord {
            record_values: Default::default(),
            nominal_time: None,
            endpoint: None,
            subject: subject.clone(),
            time,
            order: None,
            source_row,
            event,
        });
        covariate_lowering.push(CovariateLoweringEntry {
            subject: subject.clone(),
            covariate: binding.declaration.id.clone(),
            source_row,
            time,
            value: cell.0.clone(),
            missing: cell.1.clone(),
            unchanged_rows: 0,
        });
        previous = Some((subject, index, cell));
    }

    for ((subject, index), (time, source_row)) in anchor_cells {
        let binding = &profile.anchor_columns[index];
        derivations.entry(source_row).or_default().push(format!(
            "marker '{}' occurrence emitted from anchor column '{}'",
            binding.series, binding.column
        ));
        records.push(EventRecord {
            record_values: Default::default(),
            nominal_time: None,
            endpoint: None,
            subject,
            time,
            order: None,
            source_row,
            event: EventKind::SeriesEvent {
                series: binding.series.clone(),
                value: None,
                missing: None,
            },
        });
    }
    if let Some(calendar) = &profile.calendar {
        for (subject, (origin, source_row)) in calendar_origins {
            derivations.entry(source_row).or_default().push(format!(
                "calendar origin {origin} in {} emitted from column '{}'",
                calendar.time_zone, calendar.origin_column
            ));
            records.push(EventRecord {
                record_values: Default::default(),
                nominal_time: None,
                endpoint: None,
                subject,
                time: 0.0,
                order: None,
                source_row,
                event: EventKind::CalendarOrigin {
                    instant: origin.to_string(),
                    time_zone: calendar.time_zone.clone(),
                },
            });
        }
    }
    let declarations = profile.declarations();
    for record in &records {
        let checked = validate_declared_values(&declarations, &record.event).and_then(|()| {
            if record.carries_record_values() {
                declarations.validate_record_values(
                    record.endpoint.as_ref().map(|endpoint| endpoint.0.as_str()),
                    &record.record_values,
                )
            } else {
                Ok(())
            }
        });
        if let Err(error) = checked {
            // A covariate's `-99` is a number until its declared bounds are read here.
            let row = csv::Reader::from_reader(source)
                .into_records()
                .nth(record.source_row);
            let hint = row
                .and_then(|row| row.ok())
                .map(|row| dataset_codes::suggestion(profile, &row, &indices))
                .unwrap_or_default();
            return failed_outcome(
                profile_hash,
                source_hash,
                source_count,
                format!("data row {}: {error}{hint}", record.source_row),
            );
        }
    }
    let population = match compile_records(&records, declarations, profile.timeline.as_ref()) {
        Ok(population) => population,
        Err(error) => return failed_outcome(profile_hash, source_hash, source_count, error),
    };
    let population_declarations = population.declarations;
    let records: Vec<_> = population
        .subjects
        .into_iter()
        .flat_map(|subject| subject.events)
        .collect();
    let document = CanonicalEventDocument {
        schema_version: EVENTS_SCHEMA.into(),
        units: Some(CanonicalEventUnits {
            time: profile.units.time.canonical_unit.clone(),
            amount: profile.units.amount.canonical_unit.clone(),
            concentration: profile.units.concentration.canonical_unit.clone(),
        }),
        series: population_declarations.series,
        dose_tags: population_declarations.dose_tags,
        summary_statistics: population_declarations.summary_statistics,
        covariates: population_declarations.covariates,
        measured_covariates: population_declarations.measured_covariates,
        record_values: population_declarations.record_values,
        timeline: profile.timeline.clone(),
        unit_definitions: unit_definitions.cloned(),
        resets: profile.resets,
        model_infusions: records
            .iter()
            .filter(|record| matches!(record.event, EventKind::Dose { .. }))
            .filter_map(|record| {
                let row = repeat_parents
                    .get(&record.source_row)
                    .unwrap_or(&record.source_row);
                model_infusions
                    .get(row)
                    .map(|gives| dataset_codes::ModelInfusion {
                        source_row: record.source_row,
                        gives: *gives,
                    })
            })
            .collect(),
        records,
    };
    let mut state_counts = BTreeMap::new();
    let mut lineage: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
    for (index, record) in document.records.iter().enumerate() {
        *state_counts
            .entry(event_state(&record.event).into())
            .or_insert(0) += 1;
        let row = repeat_parents
            .get(&record.source_row)
            .copied()
            .unwrap_or(record.source_row);
        lineage.entry(row).or_default().push(index);
    }
    let lineage = (0..source_count)
        .map(|source_row| BindingLineage {
            source_row,
            canonical_indices: lineage.remove(&source_row).unwrap_or_default(),
            derivations: derivations.remove(&source_row).unwrap_or_default(),
        })
        .collect();
    let conversions = [
        (
            "time_and_duration",
            &profile.units.time,
            conversion_counts[0],
        ),
        ("amount", &profile.units.amount, conversion_counts[1]),
        (
            "observation_and_lloq",
            &profile.units.concentration,
            conversion_counts[2],
        ),
        ("rate", &profile.units.rate, conversion_counts[3]),
    ]
    .into_iter()
    .map(|(quantity, conversion, count)| (quantity.to_owned(), conversion, count))
    .chain(profile.observation_units.iter().map(|(code, conversion)| {
        (
            format!("observation_and_lloq[{code}]"),
            conversion,
            observation_unit_counts
                .get(code.as_str())
                .copied()
                .unwrap_or(0),
        )
    }))
    .map(
        |(quantity, conversion, values_converted)| ConversionSummary {
            quantity,
            source_unit: conversion.source_unit.clone(),
            canonical_unit: conversion.canonical_unit.clone(),
            factor: conversion.factor,
            values_converted,
            declared: conversion.declared_conversion(&definitions),
        },
    )
    .collect();
    let fingerprint = match semantic_fingerprint(&document) {
        Ok(fingerprint) => fingerprint,
        Err(error) => return failed_outcome(profile_hash, source_hash, source_count, error),
    };
    DataBindingOutcome {
        document: Some(document),
        report: DataBindingReport {
            schema_version: DATA_BINDING_REPORT_SCHEMA.into(),
            status: BindingReportStatus::Success,
            profile_hash,
            source_hash,
            semantic_event_fingerprint: Some(fingerprint),
            source_record_count: source_count,
            canonical_record_count: state_counts.values().sum(),
            state_counts,
            diagnostics: Vec::new(),
            conversions,
            lineage,
            series_lowering,
            covariate_lowering,
            dose_expansion,
            unit_definitions: definitions.digest().map(str::to_owned),
            conventions,
            missing_tokens_read,
        },
    }
}

/// Parses a strict JSON binding artifact and always returns a report, including when the
/// profile itself is malformed.
pub fn bind_csv_profile_bytes(profile: &[u8], source: &[u8]) -> DataBindingOutcome {
    bind_csv_profile_bytes_with_definitions(profile, source, None)
}

/// [`bind_csv_profile_bytes`] with the unit definitions the profile names (issue #240).
pub fn bind_csv_profile_bytes_with_definitions(
    profile: &[u8],
    source: &[u8],
    unit_definitions: Option<&UnitDefinitions>,
) -> DataBindingOutcome {
    match serde_json::from_slice::<DataBindingProfile>(profile) {
        Ok(parsed) => {
            let mut outcome = bind_csv_with_definitions(&parsed, source, unit_definitions);
            outcome.report.profile_hash = sha256(profile);
            outcome
        }
        Err(error) => failed_outcome(
            sha256(profile),
            sha256(source),
            0,
            format!("malformed data-binding profile: {error}"),
        ),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn event(time: f64, order: Option<i32>, source_row: usize, event: EventKind) -> EventRecord {
        EventRecord {
            record_values: Default::default(),
            nominal_time: None,
            endpoint: None,
            subject: SubjectId("s1".into()),
            time,
            order,
            source_row,
            event,
        }
    }

    #[test]
    fn rejects_ambiguous_dose_and_observation() {
        let records = vec![
            event(0.0, None, 0, EventKind::BolusDose { amount: 10.0 }),
            event(0.0, None, 1, EventKind::Observation { value: 1.0 }),
        ];
        assert!(compile_events(&records).is_err());
    }

    #[test]
    fn preserves_explicit_predose_order() {
        let records = vec![
            event(0.0, Some(1), 1, EventKind::BolusDose { amount: 10.0 }),
            event(0.0, Some(0), 0, EventKind::Observation { value: 0.0 }),
        ];
        let compiled = compile_events(&records).unwrap();
        assert!(matches!(
            compiled.subjects[0].events[0].event,
            EventKind::Observation { .. }
        ));
    }

    #[test]
    fn preserves_explicit_predose_and_postdose_order() {
        let records = vec![
            event(0.0, Some(1), 1, EventKind::BolusDose { amount: 10.0 }),
            event(0.0, Some(2), 2, EventKind::Observation { value: 0.5 }),
            event(0.0, Some(0), 0, EventKind::Observation { value: 0.0 }),
        ];
        let compiled = compile_events(&records).unwrap();
        let rows: Vec<_> = compiled.subjects[0]
            .events
            .iter()
            .map(|record| record.source_row)
            .collect();
        assert_eq!(rows, vec![0, 1, 2]);
    }

    #[test]
    fn retains_repeated_simultaneous_doses() {
        let records = vec![
            event(0.0, None, 4, EventKind::BolusDose { amount: 10.0 }),
            event(0.0, None, 3, EventKind::BolusDose { amount: 20.0 }),
        ];
        let compiled = compile_events(&records).unwrap();
        assert_eq!(compiled.total_records, 2);
        assert_eq!(compiled.subjects[0].events.len(), 2);
        assert_eq!(compiled.subjects[0].events[0].source_row, 3);
        assert_eq!(compiled.subjects[0].events[1].source_row, 4);
    }

    #[test]
    fn scenario_fingerprint_is_deterministic_and_content_sensitive() {
        let records = vec![
            event(0.0, None, 0, EventKind::BolusDose { amount: 10.0 }),
            event(1.0, None, 1, EventKind::Observation { value: 0.5 }),
        ];
        let population = compile_events(&records).unwrap();
        let first = scenario_fingerprint(&population).unwrap();
        let second = scenario_fingerprint(&population).unwrap();
        assert_eq!(first, second);

        let changed_records = vec![
            event(0.0, None, 0, EventKind::BolusDose { amount: 20.0 }),
            event(1.0, None, 1, EventKind::Observation { value: 0.5 }),
        ];
        let changed_population = compile_events(&changed_records).unwrap();
        assert_ne!(first, scenario_fingerprint(&changed_population).unwrap());
    }

    #[test]
    fn rejects_duplicate_explicit_order() {
        let records = vec![
            event(0.0, Some(0), 0, EventKind::BolusDose { amount: 10.0 }),
            event(0.0, Some(0), 1, EventKind::Observation { value: 0.5 }),
        ];
        let error = compile_events(&records).unwrap_err().to_string();
        assert!(error.contains("duplicate explicit event order"));
    }

    #[test]
    fn rejects_nonpositive_infusion_rates() {
        for kind in [
            EventKind::InfusionStart {
                rate: 0.0,
                administration: DoseAdministration::Iv,
            },
            EventKind::InfusionStop {
                rate: -1.0,
                administration: DoseAdministration::Iv,
            },
        ] {
            let error = compile_events(&[event(0.0, None, 0, kind)])
                .unwrap_err()
                .to_string();
            assert!(error.contains("infusion rate must be positive and finite"));
        }
    }

    #[test]
    fn lowering_preserves_administration_on_finite_doses() {
        let subject = SubjectEvents {
            subject: SubjectId("s1".into()),
            events: vec![event(
                0.0,
                None,
                0,
                EventKind::Dose {
                    administration: DoseAdministration::Extravascular,
                    amount: Some(20.0),
                    rate: Some(5.0),
                    duration: Some(4.0),
                    lag: None,
                    bioavailability: None,
                    tags: BTreeMap::new(),
                },
            )],
        };
        let lowered = lower_doses_for_execution(&subject).unwrap();
        assert!(matches!(
            lowered.events[0].event,
            EventKind::InfusionStart {
                administration: DoseAdministration::Extravascular,
                ..
            }
        ));
        assert!(matches!(
            lowered.events[1].event,
            EventKind::InfusionStop {
                administration: DoseAdministration::Extravascular,
                ..
            }
        ));
    }

    /// Issue #17: `is_lowered_where` is what lets a reader of a lowered stream read the subject
    /// and make no copy, so it has to hold exactly where lowering returns the records as they
    /// stand, to the bit. Each stream here is lowered three ways (every dose, the intravenous
    /// ones, none) and the answer is held to the lowering itself.
    #[test]
    fn records_are_already_lowered_exactly_where_lowering_returns_them_as_they_stand() {
        let dose = |administration| EventKind::Dose {
            administration,
            amount: Some(10.0),
            rate: None,
            duration: None,
            lag: None,
            bioavailability: None,
            tags: BTreeMap::new(),
        };
        let iv = DoseAdministration::Iv;
        let start = |time| {
            event(
                time,
                None,
                2,
                EventKind::InfusionStart {
                    rate: 2.0,
                    administration: iv,
                },
            )
        };
        let stop = |time| {
            event(
                time,
                None,
                2,
                EventKind::InfusionStop {
                    rate: 2.0,
                    administration: iv,
                },
            )
        };
        let observation =
            |time, row| event(time, None, row, EventKind::Observation { value: time });
        let as_it_stands = vec![
            event(0.0, None, 0, EventKind::ExtravascularDose { amount: 10.0 }),
            event(0.0, Some(1), 1, EventKind::Observation { value: 0.0 }),
            start(1.0),
            stop(2.0),
            observation(2.0, 3),
            // Two records nothing orders stay as they are: the sort is stable.
            observation(4.0, 4),
            observation(4.0, 4),
        ];
        let with = |extra: Vec<EventRecord>| {
            let mut events = as_it_stands.clone();
            events.extend(extra);
            events
        };
        let reversed = as_it_stands.iter().rev().cloned().collect::<Vec<_>>();
        // What each stream is expected to answer under (every dose, intravenous doses, no dose).
        let streams: Vec<(&str, Vec<EventRecord>, [bool; 3])> = vec![
            ("as it stands", as_it_stands.clone(), [true, true, true]),
            (
                "an extravascular dose",
                with(vec![event(
                    5.0,
                    None,
                    5,
                    dose(DoseAdministration::Extravascular),
                )]),
                [false, true, true],
            ),
            (
                "an intravenous dose",
                with(vec![event(5.0, None, 5, dose(iv))]),
                [false, false, true],
            ),
            (
                "a series event",
                with(vec![event(
                    5.0,
                    None,
                    5,
                    EventKind::SeriesEvent {
                        series: "meal".into(),
                        value: None,
                        missing: None,
                    },
                )]),
                [false; 3],
            ),
            (
                "a covariate value",
                with(vec![event(
                    5.0,
                    None,
                    5,
                    EventKind::CovariateValue {
                        covariate: "weight".into(),
                        value: None,
                        missing: None,
                    },
                )]),
                [false; 3],
            ),
            ("out of time order", reversed, [false; 3]),
            (
                "a later source row first",
                vec![observation(1.0, 2), observation(1.0, 1)],
                [false; 3],
            ),
            (
                "a later explicit order first",
                vec![
                    event(1.0, Some(2), 1, EventKind::Observation { value: 1.0 }),
                    event(1.0, Some(1), 2, EventKind::Observation { value: 1.0 }),
                ],
                [false; 3],
            ),
            // The two zeros are equal and are still ordered: negative zero steps first.
            (
                "a negative zero time after a positive one",
                vec![observation(0.0, 1), observation(-0.0, 1)],
                [false; 3],
            ),
            (
                "an infusion's start before its simultaneous stop",
                vec![start(1.0), stop(1.0)],
                [false; 3],
            ),
            (
                "an infusion's stop before its simultaneous start",
                vec![stop(1.0), start(1.0)],
                [true; 3],
            ),
        ];
        let bits = |events: &SubjectEvents| format!("{events:?}");
        for (name, events, expected) in streams {
            let subject = SubjectEvents {
                subject: SubjectId("s1".into()),
                events,
            };
            type Lowers = fn(DoseAdministration) -> bool;
            let lowerings: [(&str, Lowers); 3] = [
                ("every dose", |_| true),
                ("intravenous doses", |administration| {
                    administration == DoseAdministration::Iv
                }),
                ("no dose", |_| false),
            ];
            for ((which, lower), expected) in lowerings.into_iter().zip(expected) {
                let lowered = lower_doses_where(&subject, lower).unwrap();
                assert_eq!(
                    bits(&lowered) == bits(&subject),
                    expected,
                    "{name}, lowering {which}: what the lowering returns"
                );
                assert_eq!(
                    is_lowered_where(&subject, lower),
                    expected,
                    "{name}, lowering {which}"
                );
            }
            // Lowering no dose is the nominal stream.
            assert_eq!(
                bits(&nominal_events_for_execution(&subject).unwrap()),
                bits(&lower_doses_where(&subject, |_| false).unwrap()),
                "{name}"
            );
        }
    }

    #[test]
    fn legacy_infusion_start_and_stop_without_administration_default_to_iv() {
        let start: EventKind =
            serde_json::from_str(r#"{"kind":"infusion_start","rate":10.0}"#).unwrap();
        let stop: EventKind =
            serde_json::from_str(r#"{"kind":"infusion_stop","rate":10.0}"#).unwrap();
        assert!(matches!(
            start,
            EventKind::InfusionStart {
                administration: DoseAdministration::Iv,
                ..
            }
        ));
        assert!(matches!(
            stop,
            EventKind::InfusionStop {
                administration: DoseAdministration::Iv,
                ..
            }
        ));
    }

    #[test]
    fn binds_extravascular_infusion_route_to_extravascular_administration() {
        let mut profile = oral_profile();
        profile.columns.rate = Some("RATE".into());
        profile.columns.dur = Some("DUR".into());
        profile.default_route = Some(BindingRoute::ExtravascularInfusion);
        let source = b"ID,TIME,EVID,AMT,RATE,DUR,DV,MDV,CENS,LLOQ,ORDER\n\
s1,0,1,100,50,2,,0,0,,0\n\
s1,3,1,100,,,,0,0,,0\n";
        let outcome = bind_csv(&profile, source);
        assert_eq!(outcome.report.status, BindingReportStatus::Success);
        let document = outcome.document.unwrap();
        assert!(matches!(
            document.records[0].event,
            EventKind::Dose {
                administration: DoseAdministration::Extravascular,
                rate: Some(rate),
                duration: Some(duration),
                ..
            } if (rate - 50.0).abs() < 1e-9 && (duration - 2.0).abs() < 1e-9
        ));
        assert!(matches!(
            document.records[1].event,
            EventKind::Dose {
                administration: DoseAdministration::Extravascular,
                amount: Some(amount),
                rate: None,
                duration: None,
                ..
            } if (amount - 100.0).abs() < 1e-9
        ));
    }

    #[test]
    fn migrates_v1alpha1_without_dropping_or_reordering_records() {
        let bytes = include_bytes!("../../../fixtures/one_compartment_oral.events.v1alpha1.json");
        let source: Vec<EventRecord> = serde_json::from_slice(bytes).unwrap();
        let loaded = load_event_document(bytes).unwrap();
        assert_eq!(loaded.document.records.len(), source.len());
        assert_eq!(loaded.document.records[0].source_row, source[0].source_row);
        assert!(matches!(
            loaded.document.records[0].event,
            EventKind::Dose {
                administration: DoseAdministration::Extravascular,
                amount: Some(100.0),
                ..
            }
        ));
        assert_eq!(loaded.migration.source_version, LEGACY_EVENTS_SCHEMA);
        assert_eq!(loaded.migration.target_version, EVENTS_SCHEMA);
        assert_eq!(
            loaded.migration.applied_steps,
            ["wrap_bare_record_array", "unify_legacy_dose_events"]
        );
    }

    #[test]
    fn loads_current_document_without_migration() {
        let loaded = load_event_document(include_bytes!(
            "../../../fixtures/one_compartment_oral.events.json"
        ))
        .unwrap();
        assert_eq!(loaded.document.schema_version, EVENTS_SCHEMA);
        assert!(loaded.migration.applied_steps.is_empty());
    }

    #[test]
    fn migrates_v1alpha2_document_without_dropping_or_reordering() {
        let bytes = br#"{"schema_version":"mantra.events/v1alpha2","records":[{"subject":"s1","time":1.0,"order":null,"source_row":7,"kind":"missing_observation"}]}"#;
        let loaded = load_event_document(bytes).unwrap();
        assert_eq!(loaded.document.records.len(), 1);
        assert_eq!(loaded.document.records[0].source_row, 7);
        assert_eq!(loaded.migration.source_version, OLDER_EVENTS_SCHEMA);
        assert_eq!(
            loaded.migration.applied_steps,
            ["upgrade_document_version", "unify_legacy_dose_events"]
        );
    }

    #[test]
    fn rejects_unsupported_version_and_unknown_event_fields() {
        let unsupported = br#"{"schema_version":"mantra.events/v9","records":[]}"#;
        assert!(load_event_document(unsupported)
            .unwrap_err()
            .to_string()
            .contains("unsupported events schema version"));

        let unknown = br#"[{"subject":"s1","time":0.0,"order":null,"source_row":0,"kind":"missing_observation","surprise":true}]"#;
        assert!(load_event_document(unknown).is_err());
    }

    #[test]
    fn migration_does_not_hide_ambiguous_simultaneous_events() {
        let bytes = br#"[
            {"subject":"s1","time":0.0,"order":null,"source_row":0,"kind":"bolus_dose","amount":10.0},
            {"subject":"s1","time":0.0,"order":null,"source_row":1,"kind":"observation","value":1.0}
        ]"#;
        let loaded = load_event_document(bytes).unwrap();
        assert!(compile_events(&loaded.document.records)
            .unwrap_err()
            .to_string()
            .contains("ambiguous action/observation ordering"));
    }

    #[test]
    fn migration_preserves_overlapping_and_partial_legacy_infusions() {
        let bytes = br#"{"schema_version":"mantra.events/v1alpha3","records":[
            {"subject":"s1","time":0.0,"order":0,"source_row":0,"kind":"infusion_start","rate":10.0},
            {"subject":"s1","time":1.0,"order":0,"source_row":1,"kind":"infusion_start","rate":5.0},
            {"subject":"s1","time":2.0,"order":0,"source_row":2,"kind":"infusion_stop","rate":12.0},
            {"subject":"s1","time":3.0,"order":0,"source_row":3,"kind":"infusion_stop","rate":3.0}
        ]}"#;
        let loaded = load_event_document(bytes).unwrap();
        let doses: Vec<_> = loaded
            .document
            .records
            .iter()
            .filter_map(|record| match record.event {
                EventKind::Dose {
                    amount: Some(amount),
                    rate: Some(rate),
                    duration: Some(duration),
                    ..
                } => Some((record.source_row, amount, rate, duration)),
                _ => None,
            })
            .collect();
        assert_eq!(
            doses,
            vec![(0, 20.0, 10.0, 2.0), (1, 2.0, 2.0, 1.0), (1, 6.0, 3.0, 2.0)]
        );
        assert_eq!(doses.iter().map(|dose| dose.1).sum::<f64>(), 28.0);
    }

    #[test]
    fn current_dose_rejects_inconsistent_common_fields_and_legacy_kind() {
        let inconsistent = br#"{"schema_version":"mantra.events/v1alpha5","records":[
            {"subject":"s1","time":0.0,"order":0,"source_row":0,"kind":"dose","administration":"iv","amount":100.0,"rate":40.0,"duration":2.0}
        ]}"#;
        assert!(load_event_document(inconsistent)
            .unwrap_err()
            .to_string()
            .contains("inconsistent dose amount/rate/duration"));
        let legacy_current = br#"{"schema_version":"mantra.events/v1alpha5","records":[
            {"subject":"s1","time":0.0,"order":0,"source_row":0,"kind":"infusion_start","rate":10.0}
        ]}"#;
        assert!(load_event_document(legacy_current)
            .unwrap_err()
            .to_string()
            .contains("unified dose event"));
    }

    fn declared_document(records: &str) -> Vec<u8> {
        format!(
            r#"{{"schema_version":"mantra.events/v1alpha5",
            "series":[
                {{"id":"period","value":{{"type":"categorical","levels":["A","B"]}},"missingness":{{"policy":"explicit_states","states":["not_recorded"]}}}},
                {{"id":"visit","value":{{"type":"marker"}},"missingness":{{"policy":"forbidden"}}}},
                {{"id":"weight","value":{{"type":"numeric","unit":"kg","lower":1.0,"upper":400.0}},"missingness":{{"policy":"forbidden"}}}}
            ],
            "dose_tags":[
                {{"id":"formulation","levels":["tablet","solution"],"missingness":{{"policy":"explicit_states","states":["unknown"]}}}}
            ],
            "summary_statistics":[
                {{"id":"n","value":{{"type":"numeric","unit":"1","lower":1.0}},"missingness":{{"policy":"forbidden"}}}},
                {{"id":"sd","value":{{"type":"numeric","unit":"mg/L","lower":0.0}},"missingness":{{"policy":"explicit_states","states":["not_reported"]}}}}
            ],
            "covariates":[
                {{"id":"wt","value":{{"type":"numeric","unit":"kg","lower":1.0,"upper":400.0}},"missingness":{{"policy":"forbidden"}}}}
            ],
            "records":[{records}]}}"#
        )
        .into_bytes()
    }

    /// An aggregate record carrying both declared statistics, one of them explicitly missing.
    const AGGREGATE_RECORD: &str = r#"{"subject":"s1","time":2.0,"order":null,"source_row":6,"kind":"aggregate_observation","value":12.5,"statistics":{"n":24.0,"sd":{"missing":"not_reported"}}}"#;

    const TAGGED_DOSE: &str = r#"{"subject":"s1","time":0.0,"order":1,"source_row":1,"kind":"dose","administration":"extravascular","amount":100.0,"tags":{"formulation":"tablet"}}"#;

    #[test]
    fn v1alpha4_document_upgrades_by_version_rewrite_only() {
        let previous = load_event_document(include_bytes!(
            "../../../fixtures/one_compartment_oral.events.v1alpha4.json"
        ))
        .unwrap();
        let current = load_event_document(include_bytes!(
            "../../../fixtures/one_compartment_oral.events.json"
        ))
        .unwrap();
        assert_eq!(previous.migration.source_version, V1ALPHA4_EVENTS_SCHEMA);
        assert_eq!(
            previous.migration.applied_steps,
            ["upgrade_document_version"]
        );
        assert_eq!(previous.document, current.document);
    }

    #[test]
    fn declared_series_and_dose_tags_compile_with_their_declarations() {
        let bytes = declared_document(&format!(
            r#"{{"subject":"s1","time":0.0,"order":0,"source_row":0,"kind":"series_event","series":"period","value":"A"}},
            {TAGGED_DOSE},
            {{"subject":"s1","time":1.0,"order":null,"source_row":2,"kind":"observation","value":3.0}},
            {{"subject":"s1","time":12.0,"order":null,"source_row":3,"kind":"series_event","series":"period","missing":"not_recorded"}},
            {{"subject":"s1","time":13.0,"order":null,"source_row":4,"kind":"series_event","series":"visit"}},
            {{"subject":"s1","time":14.0,"order":null,"source_row":5,"kind":"series_event","series":"weight","value":72.5}},
            {{"subject":"s1","time":0.0,"order":null,"source_row":6,"kind":"covariate_value","covariate":"wt","value":70.0}}"#
        ));
        let loaded = load_event_document(&bytes).unwrap();
        let population = compile_event_document(&loaded.document).unwrap();
        assert_eq!(population.declarations.series.len(), 3);
        assert_eq!(population.declarations.covariates.len(), 1);
        assert_eq!(population.total_records, 7);
        let subject = &population.subjects[0];
        assert_eq!(
            series_event_counts(subject),
            BTreeMap::from([
                ("period".to_owned(), 2),
                ("visit".to_owned(), 1),
                ("weight".to_owned(), 1)
            ])
        );
        assert_eq!(
            covariate_value_counts(subject),
            BTreeMap::from([("wt".to_owned(), 1)])
        );
        let lowered = lower_doses_for_execution(subject).unwrap();
        assert_eq!(lowered.events.len(), 2);
        assert!(lowered.events.iter().all(|record| !matches!(
            record.event,
            EventKind::SeriesEvent { .. } | EventKind::CovariateValue { .. }
        )));
        let round_trip = serde_json::to_vec(&loaded.document).unwrap();
        assert_eq!(
            load_event_document(&round_trip).unwrap().document,
            loaded.document
        );
        // Records carrying declared values are never compiled without their declarations.
        assert!(compile_events(&loaded.document.records)
            .unwrap_err()
            .to_string()
            .contains("require their document declarations"));
    }

    #[test]
    fn declared_values_reject_undeclared_or_inferred_states() {
        let cases = [
            (
                r#"{"subject":"s1","time":0.0,"order":null,"source_row":0,"kind":"series_event","series":"arm","value":"A"}"#,
                "undeclared series 'arm'",
            ),
            (
                r#"{"subject":"s1","time":0.0,"order":null,"source_row":0,"kind":"series_event","series":"period","value":"C"}"#,
                "undeclared level 'C'",
            ),
            (
                r#"{"subject":"s1","time":0.0,"order":null,"source_row":0,"kind":"series_event","series":"period"}"#,
                "requires a value or an explicit declared missing state",
            ),
            (
                r#"{"subject":"s1","time":0.0,"order":null,"source_row":0,"kind":"series_event","series":"period","missing":"blank"}"#,
                "undeclared missing state 'blank'",
            ),
            (
                r#"{"subject":"s1","time":0.0,"order":null,"source_row":0,"kind":"series_event","series":"period","value":"A","missing":"not_recorded"}"#,
                "both a value and a missing state",
            ),
            (
                r#"{"subject":"s1","time":0.0,"order":null,"source_row":0,"kind":"series_event","series":"visit","value":"A"}"#,
                "marker and cannot carry",
            ),
            (
                r#"{"subject":"s1","time":0.0,"order":null,"source_row":0,"kind":"series_event","series":"weight","value":900.0}"#,
                "outside its declared bounds",
            ),
            (
                r#"{"subject":"s1","time":0.0,"order":null,"source_row":0,"kind":"series_event","series":"weight","value":"heavy"}"#,
                "numeric and requires a number",
            ),
            (
                r#"{"subject":"s1","time":0.0,"order":null,"source_row":0,"kind":"dose","administration":"iv","amount":1.0}"#,
                "lacks declared tag 'formulation'",
            ),
            (
                r#"{"subject":"s1","time":0.0,"order":null,"source_row":0,"kind":"dose","administration":"iv","amount":1.0,"tags":{"formulation":"capsule"}}"#,
                "undeclared level 'capsule'",
            ),
            (
                r#"{"subject":"s1","time":0.0,"order":null,"source_row":0,"kind":"dose","administration":"iv","amount":1.0,"tags":{"formulation":{"missing":"n/a"}}}"#,
                "undeclared missing state 'n/a'",
            ),
            (
                r#"{"subject":"s1","time":0.0,"order":null,"source_row":0,"kind":"dose","administration":"iv","amount":1.0,"tags":{"formulation":"tablet","site":"arm"}}"#,
                "undeclared tag 'site'",
            ),
            (
                r#"{"subject":"s1","time":0.0,"order":null,"source_row":0,"kind":"covariate_value","covariate":"age","value":40.0}"#,
                "undeclared covariate 'age'",
            ),
            (
                r#"{"subject":"s1","time":0.0,"order":null,"source_row":0,"kind":"covariate_value","covariate":"wt","value":900.0}"#,
                "outside its declared bounds",
            ),
            (
                r#"{"subject":"s1","time":0.0,"order":null,"source_row":0,"kind":"covariate_value","covariate":"wt","value":"heavy"}"#,
                "numeric and requires a number",
            ),
            (
                r#"{"subject":"s1","time":0.0,"order":null,"source_row":0,"kind":"covariate_value","covariate":"wt"}"#,
                "requires a value or an explicit declared missing state",
            ),
            (
                r#"{"subject":"s1","time":0.0,"order":null,"source_row":0,"kind":"covariate_value","covariate":"wt","value":70.0,"missing":"unknown"}"#,
                "both a value and a missing state",
            ),
        ];
        for (record, expected) in cases {
            let error = load_event_document(&declared_document(record))
                .unwrap_err()
                .to_string();
            assert!(error.contains(expected), "{record}: {error}");
        }
    }

    /// Issue #206. An aggregate record is a distinct record state carrying declared summary
    /// statistics, and it survives load, compilation and a serialization round trip unchanged.
    #[test]
    fn aggregate_observations_compile_with_their_declared_statistics() {
        let bytes = declared_document(&format!(
            r#"{TAGGED_DOSE},
            {{"subject":"s1","time":1.0,"order":null,"source_row":2,"kind":"observation","value":3.0}},
            {AGGREGATE_RECORD},
            {{"subject":"s1","time":0.0,"order":null,"source_row":7,"kind":"covariate_value","covariate":"wt","value":70.0}}"#
        ));
        let loaded = load_event_document(&bytes).unwrap();
        let population = compile_event_document(&loaded.document).unwrap();
        assert_eq!(population.declarations.summary_statistics.len(), 2);
        let subject = &population.subjects[0];
        let aggregate = subject
            .events
            .iter()
            .find(|record| matches!(record.event, EventKind::AggregateObservation { .. }))
            .expect("the aggregate record survives compilation");
        let EventKind::AggregateObservation {
            value, statistics, ..
        } = &aggregate.event
        else {
            unreachable!("matched above")
        };
        assert_eq!(*value, Some(12.5));
        // A declared-missing statistic stays an explicit missing state; it never becomes a number
        // and never disappears.
        assert_eq!(statistics["n"].number(), Some(24.0));
        assert_eq!(statistics["sd"].number(), None);
        assert!(aggregate.event.is_observation());

        // A reported summary that is itself below a reporting limit stays an aggregate record:
        // the underlying sample size is known even though its mean is not.
        let censored = load_event_document(&declared_document(
            r#"{"subject":"s1","time":3.0,"order":null,"source_row":0,"kind":"aggregate_observation","statistics":{"n":16.0,"sd":{"missing":"not_reported"}},"lloq":0.1}"#,
        ))
        .unwrap()
        .document;
        let EventKind::AggregateObservation {
            value, lloq, uloq, ..
        } = &censored.records[0].event
        else {
            unreachable!("an aggregate record")
        };
        assert_eq!((*value, *lloq, *uloq), (None, Some(0.1), None));

        // "aggregate" is its own record state, not folded into "observed" (AGENTS.md: record
        // states are distinct).
        assert_eq!(event_state(&aggregate.event), "aggregate");

        let round_trip = serde_json::to_vec(&loaded.document).unwrap();
        assert_eq!(
            load_event_document(&round_trip).unwrap().document,
            loaded.document
        );
        // Statistics are meaningless without the declarations that type them.
        assert!(compile_events(&loaded.document.records)
            .unwrap_err()
            .to_string()
            .contains("require their document declarations"));
    }

    /// Issue #206. Every failure mode of a summary statistic is an explicit error: nothing is
    /// inferred from absence, coding or magnitude.
    #[test]
    fn aggregate_statistics_reject_undeclared_inferred_or_out_of_bounds_values() {
        let cases = [
            (
                r#"{"subject":"s1","time":0.0,"order":null,"source_row":0,"kind":"aggregate_observation","value":1.0,"statistics":{"n":24.0,"sd":1.0,"se":0.2}}"#,
                "undeclared summary statistic 'se'",
            ),
            (
                // Absence is never read as missing, even where missingness is declarable.
                r#"{"subject":"s1","time":0.0,"order":null,"source_row":0,"kind":"aggregate_observation","value":1.0,"statistics":{"n":24.0}}"#,
                "lacks declared summary statistic 'sd'",
            ),
            (
                r#"{"subject":"s1","time":0.0,"order":null,"source_row":0,"kind":"aggregate_observation","value":1.0,"statistics":{"n":24.0,"sd":{"missing":"blank"}}}"#,
                "undeclared missing state 'blank'",
            ),
            (
                // `n` declares `missingness: forbidden`, so no state is admissible for it.
                r#"{"subject":"s1","time":0.0,"order":null,"source_row":0,"kind":"aggregate_observation","value":1.0,"statistics":{"n":{"missing":"not_reported"},"sd":1.0}}"#,
                "undeclared missing state 'not_reported'",
            ),
            (
                // Out of the declared domain: a sample of zero observations, never clamped to 1.
                r#"{"subject":"s1","time":0.0,"order":null,"source_row":0,"kind":"aggregate_observation","value":1.0,"statistics":{"n":0.0,"sd":1.0}}"#,
                "lies outside its declared bounds",
            ),
            (
                r#"{"subject":"s1","time":0.0,"order":null,"source_row":0,"kind":"aggregate_observation","statistics":{}}"#,
                "neither a reported value nor any summary statistic",
            ),
            (
                // Observed and censored are still distinct: a reported summary is not also a
                // limit, however the record is coded.
                r#"{"subject":"s1","time":0.0,"order":null,"source_row":0,"kind":"aggregate_observation","value":1.0,"statistics":{"n":24.0,"sd":1.0},"lloq":0.5}"#,
                "cannot also carry censoring limits",
            ),
            (
                r#"{"subject":"s1","time":0.0,"order":null,"source_row":0,"kind":"aggregate_observation","statistics":{"n":24.0,"sd":1.0},"direction":"right"}"#,
                "right censoring requires uloq",
            ),
            (
                r#"{"subject":"s1","time":0.0,"order":null,"source_row":0,"kind":"aggregate_observation","value":1.0,"statistics":{"n":24.0,"sd":1.0},"n_censored":3}"#,
                "unknown field n_censored in aggregate_observation event record",
            ),
        ];
        for (record, expected) in cases {
            let error = load_event_document(&declared_document(record))
                .unwrap_err()
                .to_string();
            assert!(error.contains(expected), "{record}: {error}");
        }
    }

    /// Issue #206. A summary statistic enters likelihood expressions as a number, so a marker or
    /// categorical declaration is rejected at declaration time rather than left silently unusable.
    #[test]
    fn summary_statistic_declarations_must_be_numeric() {
        for declaration in [
            r#"{"id":"n","value":{"type":"marker"},"missingness":{"policy":"forbidden"}}"#,
            r#"{"id":"n","value":{"type":"categorical","levels":["few","many"]},"missingness":{"policy":"forbidden"}}"#,
        ] {
            let bytes = format!(
                r#"{{"schema_version":"mantra.events/v1alpha5","summary_statistics":[{declaration}],"records":[]}}"#
            );
            let error = load_event_document(bytes.as_bytes())
                .unwrap_err()
                .to_string();
            assert!(error.contains("must be numeric"), "{declaration}: {error}");
        }
    }

    /// Issue #206. The semantic fingerprint covers the declared statistics and their values — two
    /// documents differing only in a reported `n` are different data — while a document that
    /// declares none hashes exactly as it did before summary statistics existed.
    #[test]
    fn summary_statistics_enter_the_semantic_fingerprint_without_disturbing_other_documents() {
        let with = |n: &str| {
            load_event_document(&declared_document(&format!(
                r#"{{"subject":"s1","time":2.0,"order":null,"source_row":0,"kind":"aggregate_observation","value":12.5,"statistics":{{"n":{n},"sd":1.0}}}}"#
            )))
            .unwrap()
            .document
        };
        let base = semantic_fingerprint(&with("24.0")).unwrap();
        assert_ne!(base, semantic_fingerprint(&with("25.0")).unwrap());
        assert_eq!(base, semantic_fingerprint(&with("24.0")).unwrap());

        // A document that declares no summary statistics keeps its historical fingerprint: the
        // group enters the hash only when it is non-empty. Checked against the pre-#206 rule
        // re-derived here by hand — `{"units": ..., "records": [...]}` and nothing else — so an
        // empty `summary_statistics` key silently joining the hash would fail this.
        let plain: CanonicalEventDocument = serde_json::from_slice(
            br#"{"schema_version":"mantra.events/v1alpha5","records":[{"subject":"s1","time":1.0,"order":null,"source_row":0,"kind":"observation","value":3.0}]}"#,
        )
        .unwrap();
        let expected = serde_json_canonicalizer::to_vec(&serde_json::json!({
            "units": serde_json::Value::Null,
            "records": [{"subject":"s1","time":1.0,"order":serde_json::Value::Null,"kind":"observation","value":3.0}],
        }))
        .unwrap();
        assert_eq!(semantic_fingerprint(&plain).unwrap(), sha256(&expected));
    }

    #[test]
    fn invalid_declarations_are_rejected() {
        let cases = [
            (
                r#"[{"id":"visit","value":{"type":"marker"},"missingness":{"policy":"explicit_states","states":["x"]}}]"#,
                "missingness must be forbidden",
            ),
            (
                r#"[{"id":"period","value":{"type":"categorical","levels":["A","A"]},"missingness":{"policy":"forbidden"}}]"#,
                "duplicate label 'A'",
            ),
            (
                r#"[{"id":"period","value":{"type":"categorical","levels":["A","NA"]},"missingness":{"policy":"explicit_states","states":["NA"]}}]"#,
                "collides with a declared level",
            ),
            (
                r#"[{"id":"w","value":{"type":"numeric","unit":"kg","lower":5.0,"upper":1.0},"missingness":{"policy":"forbidden"}}]"#,
                "lower bound must be below",
            ),
            (
                r#"[{"id":"p","value":{"type":"categorical","levels":["A"]}}]"#,
                "missingness",
            ),
        ];
        for (series, expected) in cases {
            let bytes = format!(
                r#"{{"schema_version":"mantra.events/v1alpha5","series":{series},"records":[]}}"#
            );
            let error = load_event_document(bytes.as_bytes())
                .unwrap_err()
                .to_string();
            assert!(error.contains(expected), "{series}: {error}");
        }
    }

    #[test]
    fn older_documents_cannot_carry_declared_values() {
        let series = br#"{"schema_version":"mantra.events/v1alpha4","series":[{"id":"visit","value":{"type":"marker"},"missingness":{"policy":"forbidden"}}],"records":[]}"#;
        assert!(load_event_document(series)
            .unwrap_err()
            .to_string()
            .contains("cannot declare series or dose tags"));
        let record = br#"{"schema_version":"mantra.events/v1alpha4","records":[{"subject":"s1","time":0.0,"order":null,"source_row":3,"kind":"series_event","series":"visit"}]}"#;
        assert!(load_event_document(record).unwrap_err().to_string().contains(
            "cannot contain series events, covariate values, dose tags, aggregate observations or record values (source row 3)"
        ));
        // An aggregate observation carrying statistics is a v1alpha5 construct for the same
        // reason: its values are meaningless without the declarations that type them.
        let aggregate = br#"{"schema_version":"mantra.events/v1alpha4","records":[{"subject":"s1","time":0.0,"order":null,"source_row":3,"kind":"aggregate_observation","value":1.0,"statistics":{"n":12.0}}]}"#;
        assert!(load_event_document(aggregate).unwrap_err().to_string().contains(
            "cannot contain series events, covariate values, dose tags, aggregate observations or record values (source row 3)"
        ));
        // A covariate value (issue #60, Stage 1) is the same case: it is meaningless without the
        // declaration that types it.
        let covariate = br#"{"schema_version":"mantra.events/v1alpha4","records":[{"subject":"s1","time":0.0,"order":null,"source_row":3,"kind":"covariate_value","covariate":"wt"}]}"#;
        assert!(load_event_document(covariate).unwrap_err().to_string().contains(
            "cannot contain series events, covariate values, dose tags, aggregate observations or record values (source row 3)"
        ));
    }

    #[test]
    fn simultaneous_series_events_require_explicit_order_and_are_unique_per_series() {
        let ambiguous = declared_document(
            r#"{"subject":"s1","time":2.0,"order":null,"source_row":0,"kind":"series_event","series":"visit"},
            {"subject":"s1","time":2.0,"order":null,"source_row":1,"kind":"observation","value":1.0}"#,
        );
        let document = load_event_document(&ambiguous).unwrap().document;
        assert!(compile_event_document(&document)
            .unwrap_err()
            .to_string()
            .contains("ambiguous series-event ordering"));
        let ambiguous_with_dose = declared_document(&format!(
            r#"{{"subject":"s1","time":0.0,"order":null,"source_row":0,"kind":"series_event","series":"visit"}},
            {}"#,
            TAGGED_DOSE.replace(r#""order":1"#, r#""order":null"#)
        ));
        let document = load_event_document(&ambiguous_with_dose).unwrap().document;
        assert!(compile_event_document(&document)
            .unwrap_err()
            .to_string()
            .contains("ambiguous series-event ordering"));
        let ordered = declared_document(
            r#"{"subject":"s1","time":2.0,"order":1,"source_row":0,"kind":"series_event","series":"visit"},
            {"subject":"s1","time":2.0,"order":0,"source_row":1,"kind":"observation","value":1.0},
            {"subject":"s1","time":0.0,"order":null,"source_row":2,"kind":"covariate_value","covariate":"wt","value":70.0}"#,
        );
        let document = load_event_document(&ordered).unwrap().document;
        let population = compile_event_document(&document).unwrap();
        let at_time_2: Vec<_> = population.subjects[0]
            .events
            .iter()
            .filter(|record| record.time == 2.0)
            .collect();
        assert!(matches!(at_time_2[0].event, EventKind::Observation { .. }));
        assert!(matches!(at_time_2[1].event, EventKind::SeriesEvent { .. }));
        let duplicate = declared_document(
            r#"{"subject":"s1","time":2.0,"order":0,"source_row":0,"kind":"series_event","series":"period","value":"A"},
            {"subject":"s1","time":2.0,"order":1,"source_row":1,"kind":"series_event","series":"period","value":"B"}"#,
        );
        let document = load_event_document(&duplicate).unwrap().document;
        assert!(compile_event_document(&document)
            .unwrap_err()
            .to_string()
            .contains("simultaneous events of series 'period'"));
    }

    /// Issue #60, Stage 1: a declared covariate must resolve to exactly one record per subject —
    /// never zero (absence is never read as missing) and never more than one (that would be a
    /// series, not a covariate).
    #[test]
    fn covariates_must_resolve_exactly_once_per_subject() {
        let missing = declared_document(
            r#"{"subject":"s1","time":0.0,"order":null,"source_row":0,"kind":"observation","value":1.0}"#,
        );
        let document = load_event_document(&missing).unwrap().document;
        assert!(compile_event_document(&document)
            .unwrap_err()
            .to_string()
            .contains("subject s1 has no value for declared covariate 'wt'"));

        let duplicated = declared_document(
            r#"{"subject":"s1","time":0.0,"order":null,"source_row":0,"kind":"covariate_value","covariate":"wt","value":70.0},
            {"subject":"s1","time":0.0,"order":null,"source_row":1,"kind":"covariate_value","covariate":"wt","value":71.0}"#,
        );
        let document = load_event_document(&duplicated).unwrap().document;
        assert!(compile_event_document(&document)
            .unwrap_err()
            .to_string()
            .contains("subject s1 carries 2 values for declared covariate 'wt'"));

        // Exactly one record — value or an explicit declared missing state — is legal. `wt`
        // declares `Forbidden` missingness, so only a value is legal for it; add a covariate that
        // permits a missing state to check the other branch resolves too.
        let with_missing_state = r#"{"schema_version":"mantra.events/v1alpha5",
            "covariates":[
                {"id":"wt","value":{"type":"numeric","unit":"kg","lower":1.0,"upper":400.0},"missingness":{"policy":"forbidden"}},
                {"id":"egfr","value":{"type":"numeric","unit":"mL/min/{1.73_m2}","lower":0.0},"missingness":{"policy":"explicit_states","states":["not_measured"]}}
            ],
            "records":[
                {"subject":"s1","time":0.0,"order":null,"source_row":0,"kind":"covariate_value","covariate":"wt","value":70.0},
                {"subject":"s1","time":0.0,"order":null,"source_row":1,"kind":"covariate_value","covariate":"egfr","missing":"not_measured"},
                {"subject":"s1","time":1.0,"order":null,"source_row":2,"kind":"observation","value":1.0}
            ]}"#;
        let document = load_event_document(with_missing_state.as_bytes())
            .unwrap()
            .document;
        let population = compile_event_document(&document).unwrap();
        assert_eq!(
            covariate_value_counts(&population.subjects[0]),
            BTreeMap::from([("wt".to_owned(), 1), ("egfr".to_owned(), 1)])
        );
    }

    fn covariate_profile(extra: &str) -> Vec<u8> {
        let mut profile: serde_json::Value = serde_json::from_slice(include_bytes!(
            "../../../fixtures/one_compartment_oral.binding.json"
        ))
        .unwrap();
        profile["columns"].as_object_mut().unwrap().remove("order");
        profile["covariate_columns"] = serde_json::json!([{
            "column": "WT",
            "declaration": {
                "id": "wt",
                "value": {"type": "numeric", "unit": "kg", "lower": 1.0, "upper": 400.0},
                "missingness": {"policy": "forbidden"}
            },
            "unit_conversion": {"source_unit": "kg", "canonical_unit": "kg", "factor": 1.0}
        }]);
        let extra: serde_json::Value = serde_json::from_str(extra).unwrap();
        for (key, value) in extra.as_object().unwrap() {
            profile[key] = value.clone();
        }
        serde_json::to_vec(&profile).unwrap()
    }

    /// Issue #60, Stage 1: a covariate column collapses a subject's rows to one declared value —
    /// the deliberate flip side of a series column. A subject whose rows genuinely repeat the same
    /// value binds cleanly; a subject whose rows disagree is a fatal binding error, not a lowered
    /// change.
    #[test]
    fn covariate_columns_collapse_repeated_rows_and_reject_differing_ones() {
        let csv = "ID,TIME,EVID,AMT,DV,MDV,CENS,LLOQ,WT
s1,0,1,100,,1,0,,70.5
s1,1,0,,2.0,0,0,,70.5
s1,2,0,,1.5,0,0,,70.5
s2,0,1,100,,1,0,,55
s2,1,0,,1.1,0,0,,55
";
        let outcome = bind_csv_profile_bytes(&covariate_profile("{}"), csv.as_bytes());
        assert_eq!(
            outcome.report.status,
            BindingReportStatus::Success,
            "{:?}",
            outcome.report.diagnostics
        );
        let document = outcome.document.unwrap();
        assert_eq!(document.covariates.len(), 1);
        type EmittedCovariate = (String, f64, usize, Option<SeriesValue>);
        let emitted: Vec<EmittedCovariate> = document
            .records
            .iter()
            .filter_map(|record| match &record.event {
                EventKind::CovariateValue { value, .. } => Some((
                    record.subject.0.clone(),
                    record.time,
                    record.source_row,
                    value.clone(),
                )),
                _ => None,
            })
            .collect();
        assert_eq!(
            emitted,
            vec![
                ("s1".into(), 0.0, 0, Some(SeriesValue::Number(70.5))),
                ("s2".into(), 0.0, 3, Some(SeriesValue::Number(55.0))),
            ]
        );
        assert_eq!(outcome.report.covariate_lowering.len(), 2);
        assert_eq!(outcome.report.covariate_lowering[0].unchanged_rows, 2);
        assert_eq!(outcome.report.covariate_lowering[1].unchanged_rows, 1);
        // Every subject's rows carry the same events after compiling, and the covariate value is
        // dropped from the lowered execution stream exactly like a series event.
        let population = compile_event_document(&document).unwrap();
        let lowered = lower_doses_for_execution(&population.subjects[0]).unwrap();
        assert!(lowered
            .events
            .iter()
            .all(|record| !matches!(record.event, EventKind::CovariateValue { .. })));

        let disagreeing = "ID,TIME,EVID,AMT,DV,MDV,CENS,LLOQ,WT
s1,0,1,100,,1,0,,70.5
s1,1,0,,2.0,0,0,,71.0
";
        let outcome = bind_csv_profile_bytes(&covariate_profile("{}"), disagreeing.as_bytes());
        assert_eq!(outcome.report.status, BindingReportStatus::Failed);
        assert!(outcome.report.diagnostics[0]
            .message
            .contains("differing values for covariate 'wt' bound as time-invariant"));
    }

    const MEASURED_DOCUMENT: &str = r#"{"schema_version":"mantra.events/v1alpha5",
        "measured_covariates":[
            {"id":"WT","value":{"type":"numeric","unit":"kg","lower":0.0},"missingness":{"policy":"explicit_states","states":["not_weighed"]}}
        ],
        "records":[
            {"subject":"s1","time":0.0,"order":null,"source_row":0,"kind":"covariate_measurement","covariate":"WT","value":3.2},
            {"subject":"s1","time":0.0,"order":null,"source_row":1,"kind":"covariate_measurement","covariate":"WT","value":3.2},
            {"subject":"s1","time":1.0,"order":null,"source_row":2,"kind":"observation","endpoint":"CP","value":1.0},
            {"subject":"s1","time":7.0,"order":null,"source_row":3,"kind":"covariate_measurement","covariate":"WT","value":3.2},
            {"subject":"s1","time":14.0,"order":null,"source_row":4,"kind":"covariate_measurement","covariate":"WT","missing":"not_weighed"}
        ]}"#;

    /// Issue #212, Stage 2: each covariate measurement is its own observation of the covariate's
    /// endpoint. Equal values at one time or at several stay separate records with their own
    /// source rows, nothing is inferred from a change, and a declared missing state lowers to a
    /// missing observation, never to nothing.
    #[test]
    fn covariate_measurements_lower_to_one_observation_each_and_keep_their_rows() {
        let document = load_event_document(MEASURED_DOCUMENT.as_bytes())
            .unwrap()
            .document;
        // The document itself keeps the measurements as measurements.
        assert_eq!(
            document
                .records
                .iter()
                .filter(|r| matches!(r.event, EventKind::CovariateMeasurement { .. }))
                .count(),
            4
        );
        let population = compile_event_document(&document).unwrap();
        let measured: Vec<(usize, f64, &EventKind)> = population.subjects[0]
            .events
            .iter()
            .filter(|record| is_covariate_measurement(record, &population.declarations))
            .map(|record| (record.source_row, record.time, &record.event))
            .collect();
        assert_eq!(
            measured,
            vec![
                (0, 0.0, &EventKind::Observation { value: 3.2 }),
                (1, 0.0, &EventKind::Observation { value: 3.2 }),
                (3, 7.0, &EventKind::Observation { value: 3.2 }),
                (4, 14.0, &EventKind::MissingObservation),
            ]
        );
        assert!(population.subjects[0]
            .events
            .iter()
            .all(|record| !matches!(record.event, EventKind::CovariateMeasurement { .. })));
        let response = &population.subjects[0].events[2];
        assert_eq!(response.endpoint, Some(SemanticId("CP".into())));
        assert!(!is_covariate_measurement(
            response,
            &population.declarations
        ));
        // Compiled without its declarations, a measurement is refused.
        let records = document.records.clone();
        assert!(compile_events(&records).is_err());
    }

    #[test]
    fn a_covariate_measurement_is_refused_where_its_declaration_does_not_admit_it() {
        let refused = |find: &str, replace: &str, message: &str| {
            let text = MEASURED_DOCUMENT.replacen(find, replace, 1);
            let error = load_event_document(text.as_bytes())
                .map(|loaded| compile_event_document(&loaded.document).map(|_| ()))
                .and_then(|result| result)
                .unwrap_err()
                .to_string();
            assert!(error.contains(message), "{find} -> {replace}: {error}");
        };
        refused(
            r#""covariate":"WT","value":3.2},"#,
            r#""covariate":"HT","value":3.2},"#,
            "undeclared measured covariate 'HT'",
        );
        refused(
            r#""value":3.2},"#,
            r#""value":-1.0},"#,
            "outside its declared bounds",
        );
        refused(
            r#""missing":"not_weighed""#,
            r#""missing":"scale_broken""#,
            "undeclared missing state",
        );
        refused(
            r#""value":3.2},"#,
            r#""value":3.2,"missing":"not_weighed"},"#,
            "exactly one of a finite value",
        );
        refused(
            r#""covariate":"WT","value":3.2},"#,
            r#""covariate":"WT"},"#,
            "exactly one of a finite value",
        );
        refused(
            r#""kind":"covariate_measurement","covariate":"WT","value":3.2},"#,
            r#""kind":"covariate_measurement","endpoint":"WT","covariate":"WT","value":3.2},"#,
            "unknown field endpoint in covariate_measurement",
        );
        refused(
            r#""endpoint":"CP""#,
            r#""endpoint":"WT""#,
            "a measured covariate; record a measurement",
        );
        refused(
            r#""measured_covariates":["#,
            r#""covariates":[{"id":"WT","value":{"type":"numeric","unit":"kg"},"missingness":{"policy":"forbidden"}}],"measured_covariates":["#,
            "one id has one meaning",
        );
        refused(
            r#""type":"numeric","unit":"kg","lower":0.0"#,
            r#""type":"categorical","levels":["a"]"#,
            "must be numeric",
        );
        refused(
            r#""value":3.2},"#,
            r#""value":3.2,"lloq":1.0},"#,
            "unknown field lloq",
        );
    }

    fn measurement_profile(binding: serde_json::Value) -> Vec<u8> {
        let mut profile: serde_json::Value = serde_json::from_slice(include_bytes!(
            "../../../fixtures/one_compartment_oral.binding.json"
        ))
        .unwrap();
        profile["columns"].as_object_mut().unwrap().remove("order");
        profile["measurement_columns"] = serde_json::json!([binding]);
        serde_json::to_vec(&profile).unwrap()
    }

    fn weight_binding(extra: serde_json::Value) -> serde_json::Value {
        let mut binding = serde_json::json!({
            "column": "WT",
            "declaration": {
                "id": "WT",
                "value": {"type": "numeric", "unit": "kg", "lower": 0.0},
                "missingness": {"policy": "explicit_states", "states": ["not_weighed"]}
            },
            "unit_conversion": {"source_unit": "g", "canonical_unit": "kg", "factor": 0.001}
        });
        for (key, value) in extra.as_object().unwrap() {
            binding[key] = value.clone();
        }
        binding
    }

    /// Issue #212, Stage 2: a measurement column emits one record per row that carries a
    /// measurement, converted to the declared unit, with no change detection; a blank without a
    /// schedule is absence, and with one a scheduled blank needs a declared code.
    #[test]
    fn measurement_columns_emit_every_row_and_read_a_blank_only_through_a_schedule() {
        let csv = "ID,TIME,EVID,AMT,DV,MDV,CENS,LLOQ,WT,WEIGHED
s1,0,1,100,,1,0,,,0
s1,1,0,,2.0,0,0,,3200,1
s1,2,0,,1.5,0,0,,3200,1
s1,3,0,,1.4,0,0,,,0
s1,4,0,,1.2,0,0,,NW,1
";
        let unscheduled = serde_json::json!({"missing_codes": {"NW": "not_weighed"}});
        let outcome = bind_csv_profile_bytes(
            &measurement_profile(weight_binding(unscheduled)),
            csv.as_bytes(),
        );
        assert_eq!(
            outcome.report.status,
            BindingReportStatus::Success,
            "{:?}",
            outcome.report.diagnostics
        );
        let document = outcome.document.unwrap();
        assert_eq!(document.measured_covariates.len(), 1);
        let emitted: Vec<(usize, Option<f64>, Option<String>)> = document
            .records
            .iter()
            .filter_map(|record| match &record.event {
                EventKind::CovariateMeasurement { value, missing, .. } => {
                    Some((record.source_row, *value, missing.clone()))
                }
                _ => None,
            })
            .collect();
        assert_eq!(
            emitted,
            vec![
                (1, Some(3.2), None),
                (2, Some(3.2), None),
                (4, None, Some("not_weighed".into()))
            ]
        );
        let population = compile_event_document(&document).unwrap();
        assert_eq!(
            population.subjects[0]
                .events
                .iter()
                .filter(|record| is_covariate_measurement(record, &population.declarations))
                .count(),
            3
        );

        // With a schedule, a scheduled blank is an error unless "" is a declared missing code.
        let schedule = serde_json::json!({
            "scheduled": {"column": "WEIGHED", "mapping": {"true_values": ["1"], "false_values": ["0"]}},
            "missing_codes": {"NW": "not_weighed"}
        });
        let blank_scheduled = csv.replace("s1,4,0,,1.2,0,0,,NW,1", "s1,4,0,,1.2,0,0,,,1");
        let outcome = bind_csv_profile_bytes(
            &measurement_profile(weight_binding(schedule.clone())),
            blank_scheduled.as_bytes(),
        );
        assert_eq!(outcome.report.status, BindingReportStatus::Failed);
        assert!(outcome.report.diagnostics[0]
            .message
            .contains("blank on a scheduled row"));
        let mut coded = schedule.clone();
        coded["missing_codes"] = serde_json::json!({"": "not_weighed"});
        let outcome = bind_csv_profile_bytes(
            &measurement_profile(weight_binding(coded)),
            blank_scheduled.as_bytes(),
        );
        assert_eq!(
            outcome.report.status,
            BindingReportStatus::Success,
            "{:?}",
            outcome.report.diagnostics
        );
        // A value on a row the schedule does not mark is an error.
        let unscheduled_value = csv.replace("s1,3,0,,1.4,0,0,,,0", "s1,3,0,,1.4,0,0,,3300,0");
        let outcome = bind_csv_profile_bytes(
            &measurement_profile(weight_binding(schedule)),
            unscheduled_value.as_bytes(),
        );
        assert_eq!(outcome.report.status, BindingReportStatus::Failed);
        assert!(outcome.report.diagnostics[0]
            .message
            .contains("its schedule does not mark"));
        // A blank declared missing without a schedule is refused when the profile is validated.
        let blank_code = serde_json::json!({"missing_codes": {"": "not_weighed"}});
        let outcome = bind_csv_profile_bytes(
            &measurement_profile(weight_binding(blank_code)),
            csv.as_bytes(),
        );
        assert_eq!(outcome.report.status, BindingReportStatus::Failed);
        assert!(outcome.report.diagnostics[0]
            .message
            .contains("a missing measurement must be scheduled"));
    }

    fn categorical_covariate_profile() -> Vec<u8> {
        let mut profile: serde_json::Value = serde_json::from_slice(include_bytes!(
            "../../../fixtures/one_compartment_oral.binding.json"
        ))
        .unwrap();
        profile["columns"].as_object_mut().unwrap().remove("order");
        profile["covariate_columns"] = serde_json::json!([{
            "column": "SEX",
            "declaration": {
                "id": "sex",
                "value": {"type": "categorical", "levels": ["MALE", "FEMALE"]},
                "missingness": {"policy": "forbidden"}
            },
            "level_codes": {"M": "MALE", "F": "FEMALE"}
        }]);
        serde_json::to_vec(&profile).unwrap()
    }

    /// Issue #187 Stage 3 / issue #219: a categorical covariate column binds a source code to one
    /// of its declared levels, collapsing a subject's repeated rows to one declared value exactly
    /// like a numeric covariate column — the same "differing value is a fatal binding error"
    /// contract applies, and an unmapped source code is rejected by name.
    #[test]
    fn categorical_covariate_column_binds_declared_levels_and_rejects_undeclared_codes() {
        let csv = "ID,TIME,EVID,AMT,DV,MDV,CENS,LLOQ,SEX
s1,0,1,100,,1,0,,M
s1,1,0,,2.0,0,0,,M
s2,0,1,100,,1,0,,F
";
        let outcome = bind_csv_profile_bytes(&categorical_covariate_profile(), csv.as_bytes());
        assert_eq!(
            outcome.report.status,
            BindingReportStatus::Success,
            "{:?}",
            outcome.report.diagnostics
        );
        let document = outcome.document.unwrap();
        type EmittedCovariate = (String, Option<SeriesValue>);
        let emitted: Vec<EmittedCovariate> = document
            .records
            .iter()
            .filter_map(|record| match &record.event {
                EventKind::CovariateValue { value, .. } => {
                    Some((record.subject.0.clone(), value.clone()))
                }
                _ => None,
            })
            .collect();
        assert_eq!(
            emitted,
            vec![
                ("s1".into(), Some(SeriesValue::Level("MALE".into()))),
                ("s2".into(), Some(SeriesValue::Level("FEMALE".into()))),
            ]
        );

        let undeclared_code = "ID,TIME,EVID,AMT,DV,MDV,CENS,LLOQ,SEX
s1,0,1,100,,1,0,,X
";
        let outcome =
            bind_csv_profile_bytes(&categorical_covariate_profile(), undeclared_code.as_bytes());
        assert_eq!(outcome.report.status, BindingReportStatus::Failed);
        assert!(outcome.report.diagnostics[0]
            .message
            .contains("has unmapped code 'X'"));
    }

    fn oral_profile() -> DataBindingProfile {
        serde_json::from_slice(include_bytes!(
            "../../../fixtures/one_compartment_oral.binding.json"
        ))
        .unwrap()
    }

    #[test]
    fn binds_oral_csv_exactly_to_the_canonical_fixture() {
        let outcome = bind_csv(
            &oral_profile(),
            include_bytes!("../../../fixtures/one_compartment_oral.csv"),
        );
        assert_eq!(outcome.report.status, BindingReportStatus::Success);
        assert_eq!(outcome.report.source_record_count, 14);
        assert_eq!(outcome.report.canonical_record_count, 14);
        let expected = load_event_document(include_bytes!(
            "../../../fixtures/one_compartment_oral.events.json"
        ))
        .unwrap()
        .document;
        assert_eq!(outcome.document.unwrap(), expected);
    }

    fn endpoint_profile() -> DataBindingProfile {
        let mut profile = oral_profile();
        profile.columns.endpoint = Some("DVID".into());
        profile.endpoint_mappings = BTreeMap::from([
            ("1".to_string(), SemanticId("PARENT".into())),
            ("2".to_string(), SemanticId("METABOLITE".into())),
        ]);
        profile
    }

    #[test]
    fn binds_a_dvid_column_to_record_endpoints_and_keeps_every_state_distinct() {
        let source = b"ID,TIME,EVID,AMT,DV,MDV,CENS,LLOQ,ORDER,DVID\n\
s1,0,1,100,,0,0,,0,\n\
s1,1,0,,4.0,0,0,,,1\n\
s1,1,0,,0.9,0,0,,,2\n\
s1,2,0,,,1,0,,1,2\n\
s1,3,0,,,0,1,0.5,1,1\n";
        let outcome = bind_csv(&endpoint_profile(), source);
        assert_eq!(
            outcome.report.status,
            BindingReportStatus::Success,
            "{:?}",
            outcome.report.diagnostics
        );
        let records = outcome.document.unwrap().records;
        let endpoints: Vec<_> = records
            .iter()
            .map(|record| record.endpoint.as_ref().map(|id| id.0.as_str()))
            .collect();
        // The dose row carries no endpoint even though DVID is bound; each observation-class row
        // keeps its own.
        assert_eq!(
            endpoints,
            [
                None,
                Some("PARENT"),
                Some("METABOLITE"),
                Some("METABOLITE"),
                Some("PARENT")
            ]
        );
        assert!(matches!(records[3].event, EventKind::MissingObservation));
        assert!(matches!(
            records[4].event,
            EventKind::CensoredObservation { .. }
        ));
        // The bound profile round-trips, and an unbound profile's hash is unchanged by the new
        // (skipped-when-empty) fields.
        let text = serde_json::to_string(&endpoint_profile()).unwrap();
        assert!(text.contains("endpoint_mappings"));
        assert!(!serde_json::to_string(&oral_profile())
            .unwrap()
            .contains("endpoint"));
    }

    #[test]
    fn an_unmapped_or_empty_endpoint_code_fails_the_whole_binding() {
        for source in [
            "ID,TIME,EVID,AMT,DV,MDV,CENS,LLOQ,ORDER,DVID\ns1,1,0,,4.0,0,0,,1,7\n",
            "ID,TIME,EVID,AMT,DV,MDV,CENS,LLOQ,ORDER,DVID\ns1,1,0,,4.0,0,0,,1,\n",
        ] {
            let outcome = bind_csv(&endpoint_profile(), source.as_bytes());
            assert_eq!(outcome.report.status, BindingReportStatus::Failed);
            assert!(outcome.document.is_none());
            assert!(outcome.report.diagnostics[0].message.contains("endpoint"));
        }
        // An unbound DVID column is still an unsupported semantic column, and an endpoint column
        // without mappings (or mappings without a column) is a profile error.
        let unbound = bind_csv(
            &oral_profile(),
            b"ID,TIME,EVID,AMT,DV,MDV,CENS,LLOQ,ORDER,DVID\ns1,1,0,,4.0,0,0,,,1\n",
        );
        assert_eq!(unbound.report.status, BindingReportStatus::Failed);
        let mut columns_only = oral_profile();
        columns_only.columns.endpoint = Some("DVID".into());
        assert!(columns_only.validate().is_err());
        let mut mappings_only = oral_profile();
        mappings_only.endpoint_mappings = endpoint_profile().endpoint_mappings;
        assert!(mappings_only.validate().is_err());
    }

    #[test]
    fn endpoint_ids_round_trip_through_events_and_are_observation_only() {
        let record = |kind: serde_json::Value| {
            let mut value = serde_json::json!({
                "subject": "s1", "time": 1.0, "order": null, "source_row": 0,
                "endpoint": "PARENT"
            });
            value
                .as_object_mut()
                .unwrap()
                .extend(kind.as_object().unwrap().clone());
            value
        };
        let observation: EventRecord = serde_json::from_value(record(
            serde_json::json!({"kind": "observation", "value": 1.5}),
        ))
        .unwrap();
        assert_eq!(observation.endpoint, Some(SemanticId("PARENT".into())));
        let text = serde_json::to_string(&observation).unwrap();
        assert!(text.contains("\"endpoint\":\"PARENT\""));
        // A record without an endpoint serializes exactly as before.
        let plain: EventRecord = serde_json::from_value(serde_json::json!(
            {"subject": "s1", "time": 1.0, "order": null, "source_row": 0,
             "kind": "observation", "value": 1.5}
        ))
        .unwrap();
        assert!(!serde_json::to_string(&plain).unwrap().contains("endpoint"));
        // Dose, reset and series records reject the key at deserialization.
        for kind in [
            serde_json::json!({"kind": "dose", "administration": "iv", "amount": 10.0}),
            serde_json::json!({"kind": "reset"}),
        ] {
            let error = serde_json::from_value::<EventRecord>(record(kind)).unwrap_err();
            assert!(
                error.to_string().contains("unknown field endpoint"),
                "{error}"
            );
        }
        // Programmatic construction is caught at validation.
        let mut dose = plain.clone();
        dose.event = EventKind::Reset {
            compartments: Vec::new(),
            assignment: None,
            steady_state: None,
        };
        dose.endpoint = Some(SemanticId("PARENT".into()));
        assert!(dose.validate().is_err());
        let mut empty = plain;
        empty.endpoint = Some(SemanticId("  ".into()));
        assert!(empty.validate().is_err());
    }

    fn occasion_profile(extra: &str) -> Vec<u8> {
        let mut profile: serde_json::Value = serde_json::from_slice(include_bytes!(
            "../../../fixtures/one_compartment_oral.binding.json"
        ))
        .unwrap();
        profile["columns"].as_object_mut().unwrap().remove("order");
        profile["event_priorities"] = serde_json::json!({"dose": 0, "observation": 1});
        profile["series_columns"] = serde_json::json!([{
            "column": "OCC",
            "declaration": {
                "id": "occasion",
                "value": {"type": "categorical", "levels": ["first", "second"]},
                "missingness": {"policy": "explicit_states", "states": ["unrecorded"]}
            },
            "level_codes": {"1": "first", "2": "second"},
            "missing_codes": {"": "unrecorded"}
        }]);
        profile["dose_tag_columns"] = serde_json::json!([{
            "column": "FORM",
            "declaration": {
                "id": "formulation",
                "levels": ["tablet", "solution"],
                "missingness": {"policy": "forbidden"}
            },
            "level_codes": {"T": "tablet", "S": "solution"}
        }]);
        let extra: serde_json::Value = serde_json::from_str(extra).unwrap();
        for (key, value) in extra.as_object().unwrap() {
            profile[key] = value.clone();
        }
        serde_json::to_vec(&profile).unwrap()
    }

    const OCCASION_CSV: &str = "ID,TIME,EVID,AMT,DV,MDV,CENS,LLOQ,OCC,FORM
s1,0,1,100,,1,0,,1,T
s1,1,0,,2.0,0,0,,1,
s1,2,0,,1.5,0,0,,1,
s1,24,1,100,,1,0,,2,S
s1,25,0,,2.2,0,0,,2,
s1,48,1,100,,1,0,,1,T
s1,49,0,,2.1,0,0,,,
s2,0,1,100,,1,0,,2,S
s2,1,0,,1.8,0,0,,2,
";

    #[test]
    fn occ_column_lowers_to_series_events_at_value_changes_only() {
        let outcome = bind_csv_profile_bytes(&occasion_profile("{}"), OCCASION_CSV.as_bytes());
        assert_eq!(
            outcome.report.status,
            BindingReportStatus::Success,
            "{:?}",
            outcome.report.diagnostics
        );
        let document = outcome.document.unwrap();
        assert_eq!(document.series.len(), 1);
        assert_eq!(document.dose_tags.len(), 1);
        type EmittedSeries = (String, f64, usize, Option<SeriesValue>, Option<String>);
        let series: Vec<EmittedSeries> = document
            .records
            .iter()
            .filter_map(|record| match &record.event {
                EventKind::SeriesEvent { value, missing, .. } => Some((
                    record.subject.0.clone(),
                    record.time,
                    record.source_row,
                    value.clone(),
                    missing.clone(),
                )),
                _ => None,
            })
            .collect();
        let level = |label: &str| Some(SeriesValue::Level(label.into()));
        assert_eq!(
            series,
            vec![
                ("s1".into(), 0.0, 0, level("first"), None),
                ("s1".into(), 24.0, 3, level("second"), None),
                ("s1".into(), 48.0, 5, level("first"), None),
                ("s1".into(), 49.0, 6, None, Some("unrecorded".into())),
                ("s2".into(), 0.0, 7, level("second"), None),
            ]
        );
        // Every emitted event precedes its row's dose/observation at the same timestamp.
        let s1 = &compile_event_document(&document).unwrap().subjects[0];
        assert!(matches!(s1.events[0].event, EventKind::SeriesEvent { .. }));
        assert!(matches!(s1.events[1].event, EventKind::Dose { .. }));
        let tags: Vec<String> = document
            .records
            .iter()
            .filter_map(|record| match &record.event {
                EventKind::Dose { tags, .. } => Some(tags["formulation"].key()),
                _ => None,
            })
            .collect();
        assert_eq!(
            tags,
            [
                "level:tablet",
                "level:solution",
                "level:tablet",
                "level:solution"
            ]
        );
        let unchanged: Vec<usize> = outcome
            .report
            .series_lowering
            .iter()
            .map(|entry| entry.unchanged_rows)
            .collect();
        assert_eq!(unchanged, [2, 1, 0, 0, 1]);
        assert_eq!(outcome.report.series_lowering[1].reason, "change");
        assert!(outcome.report.lineage[3]
            .derivations
            .iter()
            .any(|derivation| derivation.contains("series 'occasion' change")));
        assert_eq!(outcome.report.state_counts["series_event"], 5);
    }

    #[test]
    fn series_value_read_from_a_row_is_in_force_for_that_row_only_onward() {
        // A trough at the dose time is explicitly ordered before the dose. The dose row opens the
        // second OCC level, so the lowered series event must sort after the trough and before the
        // dose, whatever the source-row layout.
        let mut profile: serde_json::Value =
            serde_json::from_slice(&occasion_profile("{}")).unwrap();
        profile["columns"]["order"] = "ORDER".into();
        let header = "ID,TIME,EVID,AMT,DV,MDV,CENS,LLOQ,OCC,FORM,ORDER";
        let rows = [
            "s1,0,1,100,,1,0,,1,T,1",
            "s1,1,0,,2.0,0,0,,1,,",
            "s1,24,1,100,,1,0,,2,S,1",
            "s1,24,0,,0.4,0,0,,1,,0",
            "s1,25,0,,2.2,0,0,,2,,",
        ];
        for layout in [
            rows.to_vec(),
            vec![rows[0], rows[1], rows[3], rows[2], rows[4]],
        ] {
            let csv = format!("{header}\n{}\n", layout.join("\n"));
            let outcome =
                bind_csv_profile_bytes(&serde_json::to_vec(&profile).unwrap(), csv.as_bytes());
            assert_eq!(
                outcome.report.status,
                BindingReportStatus::Success,
                "{:?}",
                outcome.report.diagnostics
            );
            let population = compile_event_document(&outcome.document.unwrap()).unwrap();
            let kinds: Vec<&str> = population.subjects[0]
                .events
                .iter()
                .map(|record| event_state(&record.event))
                .collect();
            assert_eq!(
                kinds,
                [
                    "series_event",
                    "dose",
                    "observed",
                    "observed",
                    "series_event",
                    "dose",
                    "observed"
                ]
            );
            assert_eq!(population.subjects[0].events[3].time, 24.0);
        }
    }

    #[test]
    fn series_and_tag_columns_reject_undeclared_or_inferred_values() {
        let unmapped = OCCASION_CSV.replace("s1,25,0,,2.2,0,0,,2,", "s1,25,0,,2.2,0,0,,3,");
        let outcome = bind_csv_profile_bytes(&occasion_profile("{}"), unmapped.as_bytes());
        assert!(outcome.report.diagnostics[0]
            .message
            .contains("unmapped code '3'"));
        let blank_tag = OCCASION_CSV.replace("s1,24,1,100,,1,0,,2,S", "s1,24,1,100,,1,0,,2,");
        let outcome = bind_csv_profile_bytes(&occasion_profile("{}"), blank_tag.as_bytes());
        assert!(outcome.report.diagnostics[0]
            .message
            .contains("blank and no missing code"));
        assert!(outcome.document.is_none());
        let unordered = occasion_profile(r#"{"event_priorities": {}}"#);
        let outcome = bind_csv_profile_bytes(&unordered, OCCASION_CSV.as_bytes());
        assert!(outcome.report.diagnostics[0]
            .message
            .contains("ambiguous series-event ordering"));
        let mut unmapped_occ: serde_json::Value =
            serde_json::from_slice(&occasion_profile("{}")).unwrap();
        unmapped_occ["series_columns"] = serde_json::json!([]);
        let outcome = bind_csv_profile_bytes(
            &serde_json::to_vec(&unmapped_occ).unwrap(),
            OCCASION_CSV.as_bytes(),
        );
        assert!(outcome.report.diagnostics[0]
            .message
            .contains("unsupported G0 source semantic column 'OCC'"));
        let previous = occasion_profile(r#"{"schema_version": "mantra.data-binding/v1alpha1"}"#);
        let outcome = bind_csv_profile_bytes(&previous, OCCASION_CSV.as_bytes());
        assert!(outcome.report.diagnostics[0]
            .message
            .contains("require mantra.data-binding/v1alpha2"));
    }

    #[test]
    fn previous_binding_profile_is_a_read_only_input() {
        let mut profile: serde_json::Value = serde_json::from_slice(include_bytes!(
            "../../../fixtures/one_compartment_oral.binding.json"
        ))
        .unwrap();
        profile["schema_version"] = PREVIOUS_DATA_BINDING_SCHEMA.into();
        let source = include_bytes!("../../../fixtures/one_compartment_oral.csv");
        let previous = bind_csv_profile_bytes(&serde_json::to_vec(&profile).unwrap(), source);
        let current = bind_csv(&oral_profile(), source);
        assert_eq!(previous.document, current.document);
        assert_eq!(
            previous.report.semantic_event_fingerprint,
            current.report.semantic_event_fingerprint
        );
    }

    #[test]
    fn fingerprint_ignores_source_layout_but_not_semantics() {
        let profile = oral_profile();
        let source = include_bytes!("../../../fixtures/one_compartment_oral.csv");
        let original = bind_csv(&profile, source);
        let text = std::str::from_utf8(source).unwrap();
        let mut lines: Vec<_> = text.lines().collect();
        let header = lines.remove(0);
        lines.reverse();
        let reordered = format!("{header}\n{}\n", lines.join("\n"));
        let rebound = bind_csv(&profile, reordered.as_bytes());
        assert_eq!(
            original.report.semantic_event_fingerprint,
            rebound.report.semantic_event_fingerprint
        );

        let changed = text.replacen("1.86", "1.87", 1);
        let changed = bind_csv(&profile, changed.as_bytes());
        assert_ne!(
            original.report.semantic_event_fingerprint,
            changed.report.semantic_event_fingerprint
        );

        let changed_order =
            text.replacen("subject-1,0,1,100,,1,0,,0", "subject-1,0,1,100,,1,0,,1", 1);
        let changed_order = bind_csv(&profile, changed_order.as_bytes());
        assert_ne!(
            original.report.semantic_event_fingerprint,
            changed_order.report.semantic_event_fingerprint
        );

        let changed_state =
            text.replacen("subject-1,0.5,0,,1.86,0,0,,", "subject-1,0.5,0,,,1,0,,", 1);
        let changed_state = bind_csv(&profile, changed_state.as_bytes());
        assert_ne!(
            original.report.semantic_event_fingerprint,
            changed_state.report.semantic_event_fingerprint
        );

        let mut changed_route_profile = profile.clone();
        changed_route_profile.default_route = Some(BindingRoute::Bolus);
        let changed_route = bind_csv(&changed_route_profile, source);
        assert_ne!(
            original.report.semantic_event_fingerprint,
            changed_route.report.semantic_event_fingerprint
        );

        let mut changed_conversion_profile = profile.clone();
        changed_conversion_profile.units.concentration.factor = 2.0;
        let changed_conversion = bind_csv(&changed_conversion_profile, source);
        assert_ne!(
            original.report.semantic_event_fingerprint,
            changed_conversion.report.semantic_event_fingerprint
        );
    }

    #[test]
    fn binds_all_observation_states_and_converted_infusion_lineage() {
        let mut profile = oral_profile();
        profile.columns.rate = Some("RATE".into());
        profile.columns.dur = Some("DUR".into());
        profile.columns.exclusion_reason = Some("EXCL".into());
        profile.default_route = Some(BindingRoute::Infusion);
        profile.units.time.factor = 0.5;
        profile.units.time.source_unit = "30.min".into();
        profile.units.amount.factor = 1000.0;
        profile.units.amount.source_unit = "g".into();
        profile.units.rate.factor = 2000.0;
        profile.units.rate.source_unit = "g/(30.min)".into();
        profile.event_priorities.observation = Some(2);
        let source = b"ID,TIME,EVID,AMT,RATE,DUR,DV,MDV,CENS,LLOQ,ORDER,EXCL\n\
s1,0,1,0.1,0.05,,,1,0,,0,\n\
s1,1,0,,,,2,0,0,,,\n\
s1,2,0,,,,,0,1,0.1,,\n\
s1,3,0,,,,,1,0,,,\n\
s1,4,0,,,,3,0,0,,,protocol deviation\n";
        let outcome = bind_csv(&profile, source);
        assert_eq!(outcome.report.status, BindingReportStatus::Success);
        assert_eq!(outcome.report.canonical_record_count, 5);
        assert_eq!(outcome.report.state_counts["dose"], 1);
        assert_eq!(outcome.report.state_counts["observed"], 1);
        assert_eq!(outcome.report.state_counts["censored"], 1);
        assert_eq!(outcome.report.state_counts["missing"], 1);
        assert_eq!(outcome.report.state_counts["excluded"], 1);
        assert_eq!(outcome.report.lineage[0].canonical_indices.len(), 1);
        assert!(outcome.report.lineage[0].derivations[0].contains("DUR"));
        let records = &outcome.document.unwrap().records;
        assert!(records.iter().any(|record| matches!(
            record.event,
            EventKind::Dose {
                administration: DoseAdministration::Iv,
                amount: Some(100.0),
                rate: Some(100.0),
                duration: Some(1.0),
                ..
            }
        )));
    }

    #[test]
    fn failed_bindings_never_return_partial_events() {
        let profile = oral_profile();
        for source in [
            "ID,TIME,EVID,AMT,DV,MDV,CENS,LLOQ,ORDER\ns1,0,9,,1,0,0,,\n",
            "ID,TIME,EVID,AMT,DV,MDV,CENS,LLOQ,ORDER\ns1,0,0,,1,1,1,,\n",
            "ID,TIME,EVID,AMT,DV,MDV,CENS,LLOQ,ORDER\ns1,nope,0,,1,0,0,,\n",
            "ID,TIME,EVID,AMT,DV,MDV,CENS,LLOQ,ORDER\ns1,0\n",
        ] {
            let outcome = bind_csv(&profile, source.as_bytes());
            assert_eq!(outcome.report.status, BindingReportStatus::Failed);
            assert!(outcome.document.is_none());
            assert_eq!(outcome.report.canonical_record_count, 0);
            assert!(outcome.report.semantic_event_fingerprint.is_none());
        }
    }

    #[test]
    fn infusion_derives_each_missing_quantity_and_rejects_inconsistent_triples() {
        let mut profile = oral_profile();
        profile.columns.rate = Some("RATE".into());
        profile.columns.dur = Some("DUR".into());
        profile.default_route = Some(BindingRoute::Infusion);
        let source = b"ID,TIME,EVID,AMT,RATE,DUR,DV,MDV,CENS,LLOQ,ORDER\n\
s1,0,1,100,50,2,,0,0,,0\n\
s1,3,1,100,50,,,0,0,,0\n\
s1,6,1,100,,2,,0,0,,0\n\
s1,9,1,,50,2,,0,0,,0\n";
        let outcome = bind_csv(&profile, source);
        assert_eq!(outcome.report.status, BindingReportStatus::Success);
        assert_eq!(outcome.report.canonical_record_count, 4);
        let derivations: Vec<_> = outcome
            .report
            .lineage
            .iter()
            .flat_map(|lineage| lineage.derivations.iter().map(String::as_str))
            .collect();
        assert!(derivations
            .iter()
            .any(|value| value.contains("validated AMT")));
        assert!(derivations
            .iter()
            .any(|value| value.contains("derived DUR")));
        assert!(derivations
            .iter()
            .any(|value| value.contains("derived RATE")));
        assert!(derivations
            .iter()
            .any(|value| value.contains("derived AMT")));

        let inconsistent = b"ID,TIME,EVID,AMT,RATE,DUR,DV,MDV,CENS,LLOQ,ORDER\n\
s1,0,1,100,40,2,,0,0,,0\n";
        let failed = bind_csv(&profile, inconsistent);
        assert_eq!(failed.report.status, BindingReportStatus::Failed);
        assert!(failed.document.is_none());
        assert!(failed.report.diagnostics[0]
            .message
            .contains("inconsistent AMT/RATE/DUR"));
    }

    #[test]
    fn profile_validation_precedes_csv_ingestion() {
        let mut profile = oral_profile();
        profile.units.amount.factor = 0.0;
        let outcome = bind_csv(&profile, b"not,csv\n\"unterminated");
        assert_eq!(outcome.report.source_record_count, 0);
        assert!(outcome.report.diagnostics[0]
            .message
            .contains("factor must be positive"));
    }

    fn opioid_definitions() -> UnitDefinitions {
        serde_json::from_slice(include_bytes!(
            "../../../fixtures/opioids.unit-definitions.json"
        ))
        .unwrap()
    }

    /// The oral profile rebound to molar units of morphine (issue #240): every mass-based
    /// conversion crosses the declared molar mass, 285.34 g/mol.
    fn molar_profile() -> DataBindingProfile {
        let per_mg = 1e6 / 285.34; // 1 mg = 1e-3 g / 285.34 g/mol = 3504.6 nmol
        let mut profile = oral_profile();
        profile.units.amount = MultiplicativeUnitConversion {
            source_unit: "mg{morphine}".into(),
            canonical_unit: "nmol{morphine}".into(),
            factor: per_mg,
        };
        profile.units.concentration = MultiplicativeUnitConversion {
            source_unit: "mg{morphine}/L".into(),
            canonical_unit: "nmol{morphine}/L".into(),
            factor: per_mg,
        };
        profile.units.rate = MultiplicativeUnitConversion {
            source_unit: "mg{morphine}/h".into(),
            canonical_unit: "nmol{morphine}/h".into(),
            factor: per_mg,
        };
        profile.unit_definitions = Some(UnitDefinitionsReference {
            digest: opioid_definitions().digest().unwrap(),
        });
        profile
    }

    #[test]
    fn a_molar_binding_converts_through_the_declared_molar_mass() {
        let source = include_bytes!("../../../fixtures/one_compartment_oral.csv");
        let definitions = opioid_definitions();
        let mass = bind_csv(&oral_profile(), source);
        let molar = bind_csv_with_definitions(&molar_profile(), source, Some(&definitions));
        assert_eq!(
            molar.report.status,
            BindingReportStatus::Success,
            "{:?}",
            molar.report.diagnostics
        );
        assert_eq!(
            molar.report.unit_definitions.as_deref(),
            Some(definitions.digest().unwrap().as_str())
        );
        let amount = &molar.report.conversions[1];
        assert_eq!(amount.quantity, "amount");
        let declared = amount.declared.as_ref().expect("a molar-mass conversion");
        assert_eq!(declared.basis, ConversionBasis::MolarMass);
        // The time conversion is the units' own and records nothing declared.
        assert!(molar.report.conversions[0].declared.is_none());
        let (mass, molar) = (mass.document.unwrap(), molar.document.unwrap());
        assert_eq!(molar.unit_definitions.as_ref(), Some(&definitions));
        let per_mg = 1e6 / 285.34;
        for (a, b) in mass.records.iter().zip(&molar.records) {
            match (&a.event, &b.event) {
                (EventKind::Dose { amount: x, .. }, EventKind::Dose { amount: y, .. }) => {
                    let (x, y) = (x.unwrap(), y.unwrap());
                    assert!((y / (x * per_mg) - 1.0).abs() < 1e-12, "{x} mg vs {y} nmol");
                }
                (EventKind::Observation { value: x }, EventKind::Observation { value: y }) => {
                    assert!((y / (x * per_mg) - 1.0).abs() < 1e-12, "{x} vs {y}");
                }
                _ => assert_eq!(event_state(&a.event), event_state(&b.event)),
            }
        }
        // The bound document reloads with its definitions.
        let bytes = serde_json::to_vec(&molar).unwrap();
        assert_eq!(load_event_document(&bytes).unwrap().document, molar);
    }

    #[test]
    fn a_molar_binding_needs_exactly_the_definitions_it_names() {
        let source = include_bytes!("../../../fixtures/one_compartment_oral.csv");
        let definitions = opioid_definitions();
        let message = |outcome: DataBindingOutcome| {
            assert_eq!(outcome.report.status, BindingReportStatus::Failed);
            outcome.report.diagnostics[0].message.clone()
        };
        assert!(message(bind_csv(&molar_profile(), source)).contains("were not supplied"));
        assert!(message(bind_csv_with_definitions(
            &oral_profile(),
            source,
            Some(&definitions)
        ))
        .contains("the profile names none"));
        let mut other = definitions.clone();
        other.description = Some("another document".into());
        assert!(message(bind_csv_with_definitions(
            &molar_profile(),
            source,
            Some(&other)
        ))
        .contains("but the supplied document is"));
        // A factor the molar mass contradicts (285 g/mol instead of 285.34).
        let mut wrong = molar_profile();
        wrong.units.amount.factor = 1e6 / 285.0;
        assert!(message(bind_csv_with_definitions(
            &wrong,
            source,
            Some(&definitions)
        ))
        .contains("units imply"));
        // Without definitions, mass and amount of substance still never convert.
        let mut undeclared = oral_profile();
        undeclared.units.amount.canonical_unit = "nmol".into();
        assert!(undeclared.validate().is_err());
        // A conversion that adds a substance is refused even with definitions in scope.
        let mut adds = molar_profile();
        adds.units.amount.source_unit = "mg".into();
        assert!(
            message(bind_csv_with_definitions(&adds, source, Some(&definitions)))
                .contains("neither adds nor removes")
        );
    }

    #[test]
    fn binding_units_are_checked_dimensionally_not_by_spelling() {
        // Equivalent spelling of the same canonical rate is accepted (the old check compared
        // `format!("{amount}/{time}")` literally).
        let mut ok = oral_profile();
        ok.units.rate.canonical_unit = "mg/(h)".into();
        ok.units.rate.source_unit = "mg/(h)".into();
        assert!(ok.validate().is_ok(), "{:?}", ok.validate());

        // Same dimension, wrong scale: rate in mg/min while time is hours.
        let mut wrong_scale = oral_profile();
        wrong_scale.units.rate.canonical_unit = "mg/min".into();
        wrong_scale.units.rate.source_unit = "mg/min".into();
        assert!(wrong_scale
            .validate()
            .unwrap_err()
            .to_string()
            .contains("dimension and scale"));

        // A declared factor the units contradict (h -> min is 60, not 1).
        let mut bad_factor = oral_profile();
        bad_factor.units.time.source_unit = "h".into();
        bad_factor.units.time.canonical_unit = "min".into();
        assert!(bad_factor
            .validate()
            .unwrap_err()
            .to_string()
            .contains("units imply"));

        // Incommensurable conversion and unparseable codes.
        let mut mass_vs_volume = oral_profile();
        mass_vs_volume.units.amount.source_unit = "L".into();
        assert!(mass_vs_volume.validate().is_err());
        let mut nonsense = oral_profile();
        nonsense.units.amount.source_unit = "flurble".into();
        assert!(nonsense.validate().is_err());

        // mass amount is not amount of substance.
        let mut molar = oral_profile();
        molar.units.amount.source_unit = "mmol".into();
        assert!(molar.validate().is_err());
    }

    #[test]
    fn rejects_unknown_routes_and_nonfinite_conversions_but_allows_model_resolved_dose() {
        let mut route_profile = oral_profile();
        route_profile.columns.route = Some("ROUTE".into());
        route_profile.default_route = None;
        route_profile
            .route_mappings
            .insert("PO".into(), BindingRoute::Extravascular);
        let unknown_route = b"ID,TIME,EVID,AMT,DV,MDV,CENS,LLOQ,ORDER,ROUTE\n\
s1,0,1,100,,0,0,,,MAGIC\n";
        let outcome = bind_csv(&route_profile, unknown_route);
        assert_eq!(outcome.report.status, BindingReportStatus::Failed);
        assert!(outcome.report.diagnostics[0]
            .message
            .contains("unsupported route code"));

        let mut infusion_profile = oral_profile();
        infusion_profile.columns.rate = Some("RATE".into());
        infusion_profile.columns.dur = Some("DUR".into());
        infusion_profile.default_route = Some(BindingRoute::Infusion);
        let incomplete = b"ID,TIME,EVID,AMT,RATE,DUR,DV,MDV,CENS,LLOQ,ORDER\n\
s1,0,1,100,,,,0,0,,0\n";
        let outcome = bind_csv(&infusion_profile, incomplete);
        assert_eq!(outcome.report.status, BindingReportStatus::Success);
        assert!(matches!(
            outcome.document.unwrap().records[0].event,
            EventKind::Dose {
                amount: Some(100.0),
                rate: None,
                duration: None,
                ..
            }
        ));

        let mut overflowing_profile = oral_profile();
        overflowing_profile.units.amount.source_unit = "kg".into();
        overflowing_profile.units.amount.factor = 1.0e6;
        let overflowing = b"ID,TIME,EVID,AMT,DV,MDV,CENS,LLOQ,ORDER\n\
s1,0,1,1e305,,0,0,,0\n";
        let outcome = bind_csv(&overflowing_profile, overflowing);
        assert_eq!(outcome.report.status, BindingReportStatus::Failed);
        assert!(outcome.report.diagnostics[0]
            .message
            .contains("nonfinite value"));
    }

    fn censored(value: serde_json::Value) -> Result<EventRecord> {
        let mut record = serde_json::json!({
            "subject": "s1", "time": 1.0, "order": null, "source_row": 0,
            "kind": "censored_observation"
        });
        record
            .as_object_mut()
            .unwrap()
            .extend(value.as_object().unwrap().clone());
        let parsed: EventRecord =
            serde_json::from_value(record).map_err(|e| MantraError::Validation(e.to_string()))?;
        parsed.validate()?;
        Ok(parsed)
    }

    #[test]
    fn censoring_direction_round_trips_and_a_plain_left_record_keeps_its_wire_form() {
        let left = censored(serde_json::json!({"lloq": 0.5})).unwrap();
        assert_eq!(left.event, EventKind::left_censored(0.5));
        let text = serde_json::to_string(&left).unwrap();
        // The default direction is not written, so every earlier document (and its semantic
        // fingerprint) is byte-for-byte what it was.
        assert!(
            !text.contains("direction") && !text.contains("uloq"),
            "{text}"
        );

        let right = censored(serde_json::json!({"direction": "right", "uloq": 2.0})).unwrap();
        assert_eq!(right.event, EventKind::right_censored(2.0));
        let text = serde_json::to_string(&right).unwrap();
        assert!(text.contains("\"direction\":\"right\"") && !text.contains("lloq"));
        let reread: EventRecord = serde_json::from_str(&text).unwrap();
        assert_eq!(reread, right);

        let interval =
            censored(serde_json::json!({"direction": "interval", "lloq": 1.0, "uloq": 3.0}))
                .unwrap();
        assert_eq!(interval.event, EventKind::interval_censored(1.0, 3.0));
    }

    #[test]
    fn a_censored_record_carries_exactly_the_limits_its_direction_names() {
        for (record, needle) in [
            (serde_json::json!({}), "left censoring requires lloq"),
            (
                serde_json::json!({"lloq": 1.0, "uloq": 2.0}),
                "left censoring must not carry uloq",
            ),
            (
                serde_json::json!({"direction": "right"}),
                "right censoring requires uloq",
            ),
            (
                serde_json::json!({"direction": "right", "lloq": 1.0, "uloq": 2.0}),
                "right censoring must not carry lloq",
            ),
            (
                serde_json::json!({"direction": "interval", "lloq": 1.0}),
                "interval censoring requires uloq",
            ),
            (
                serde_json::json!({"direction": "interval", "lloq": 2.0, "uloq": 2.0}),
                "lloq < uloq",
            ),
            (
                serde_json::json!({"direction": "right", "uloq": 0.0}),
                "ULOQ must be positive",
            ),
            (serde_json::json!({"lloq": -1.0}), "LLOQ must be positive"),
            (
                serde_json::json!({"direction": "both", "lloq": 1.0}),
                "both",
            ),
        ] {
            let error = censored(record.clone()).unwrap_err().to_string();
            assert!(error.contains(needle), "{record}: {error}");
        }
    }

    fn direction_profile() -> DataBindingProfile {
        let mut profile = oral_profile();
        profile.columns.cens_direction = Some("CDIR".into());
        profile.columns.uloq = Some("ULOQ".into());
        profile.cens_direction_mapping = BTreeMap::from([
            ("L".to_string(), CensoringDirection::Left),
            ("R".to_string(), CensoringDirection::Right),
            ("I".to_string(), CensoringDirection::Interval),
        ]);
        profile
    }

    #[test]
    fn a_direction_column_binds_left_right_and_interval_censored_rows() {
        let source = b"ID,TIME,EVID,AMT,DV,MDV,CENS,LLOQ,ULOQ,ORDER,CDIR\n\
s1,0,1,100,,0,0,,,0,\n\
s1,1,0,,,0,1,0.5,,,L\n\
s1,2,0,,,0,1,,9,,R\n\
s1,3,0,,,0,1,1,4,,I\n";
        let outcome = bind_csv(&direction_profile(), source);
        assert_eq!(
            outcome.report.status,
            BindingReportStatus::Success,
            "{:?}",
            outcome.report.diagnostics
        );
        let records = outcome.document.unwrap().records;
        assert_eq!(records[1].event, EventKind::left_censored(0.5));
        assert_eq!(records[2].event, EventKind::right_censored(9.0));
        assert_eq!(records[3].event, EventKind::interval_censored(1.0, 4.0));

        // An unmapped direction code fails the binding rather than defaulting to a left censor.
        let unmapped = b"ID,TIME,EVID,AMT,DV,MDV,CENS,LLOQ,ULOQ,ORDER,CDIR\n\
s1,1,0,,,0,1,0.5,,1,X\n";
        let outcome = bind_csv(&direction_profile(), unmapped);
        assert_eq!(outcome.report.status, BindingReportStatus::Failed);
        assert!(outcome.report.diagnostics[0].message.contains("direction"));

        // A right-censored row without its ULOQ value is an error, not a silent drop.
        let missing = b"ID,TIME,EVID,AMT,DV,MDV,CENS,LLOQ,ULOQ,ORDER,CDIR\n\
s1,1,0,,,0,1,,,1,R\n";
        assert_eq!(
            bind_csv(&direction_profile(), missing).report.status,
            BindingReportStatus::Failed
        );
    }

    /// The oral profile with a unit column of two codes (issue #428).
    fn observation_unit_profile() -> DataBindingProfile {
        let mut profile = oral_profile();
        profile.columns.observation_unit = Some("DVU".into());
        profile.observation_units = BTreeMap::from([
            ("ng/mL".to_owned(), conversion("ng/mL", "mg/L", 0.001)),
            ("ug/mL".to_owned(), conversion("ug/mL", "mg/L", 1.0)),
        ]);
        profile
    }

    #[test]
    fn a_row_converts_its_value_and_limit_by_its_own_unit() {
        let profile = observation_unit_profile();
        let head = "ID,TIME,EVID,AMT,DV,MDV,CENS,LLOQ,ORDER,DVU";
        let source = format!(
            "{head}\ns1,0,1,100,,0,0,,0,\ns1,1,0,,500,0,0,,,ng/mL\ns1,2,0,,0.5,0,0,,,ug/mL\n\
s1,3,0,,,0,1,50,,ng/mL\ns1,4,0,,,1,0,,,\n"
        );
        let outcome = bind_csv(&profile, source.as_bytes());
        let events: Vec<_> = outcome
            .document
            .unwrap_or_else(|| panic!("{:?}", outcome.report.diagnostics))
            .records
            .into_iter()
            .skip(1)
            .map(|record| record.event)
            .collect();
        assert_eq!(
            events,
            [
                EventKind::Observation { value: 0.5 },
                EventKind::Observation { value: 0.5 },
                EventKind::left_censored(0.05),
                EventKind::MissingObservation,
            ]
        );
        let converted: BTreeMap<_, _> = outcome
            .report
            .conversions
            .iter()
            .map(|c| (c.quantity.as_str(), c.values_converted))
            .collect();
        assert_eq!(converted["observation_and_lloq"], 0);
        assert_eq!(converted["observation_and_lloq[ng/mL]"], 2);
        assert_eq!(converted["observation_and_lloq[ug/mL]"], 1);
        // A value with no unit, or one the profile does not convert, is refused.
        for code in ["", "nmol/L"] {
            let source = format!("{head}\ns1,1,0,,500,0,0,,,{code}\n");
            let refused = bind_csv(&profile, source.as_bytes());
            assert!(refused.document.is_none());
            assert!(refused.report.diagnostics[0]
                .message
                .contains("unsupported observation unit code"));
        }
    }

    #[test]
    fn observation_units_are_declared_with_their_column_and_share_one_canonical_unit() {
        let mut no_column = observation_unit_profile();
        no_column.columns.observation_unit = None;
        assert!(message(no_column.validate()).contains("require an observation-unit column"));
        let mut no_units = observation_unit_profile();
        no_units.observation_units.clear();
        assert!(message(no_units.validate()).contains("requires nonempty observation_units"));
        let mut other = observation_unit_profile();
        other
            .observation_units
            .insert("ng/mL".into(), conversion("ng/mL", "ug/L", 1.0));
        assert!(message(other.validate()).contains("a document has one"));
        let mut wrong = observation_unit_profile();
        wrong
            .observation_units
            .insert("ng/mL".into(), conversion("ng/mL", "mg/L", 1.0));
        assert!(message(wrong.validate()).contains("the units imply"));
    }

    fn state_starts(profile: &DataBindingProfile, source: &str) -> Vec<(String, f64)> {
        let outcome = bind_csv(profile, source.as_bytes());
        outcome
            .document
            .unwrap_or_else(|| panic!("{:?}", outcome.report.diagnostics))
            .records
            .iter()
            .filter(|record| record.event.is_state_start())
            .map(|record| (record.subject.0.clone(), record.time))
            .collect()
    }

    #[test]
    fn a_state_start_rule_places_one_start_per_subject_that_needs_it() {
        let mut profile = oral_profile();
        profile.timeline = Some(Timeline {
            origin: TimelineOrigin {
                name: "first_dose".into(),
                description: None,
            },
        });
        // s1's predose sample is before its dose; s2 starts at its dose, at zero.
        let source = "ID,TIME,EVID,AMT,DV,MDV,CENS,LLOQ,ORDER\ns1,0,1,100,,0,0,,0\n\
s1,-0.5,0,,,0,1,0.1,\ns2,0,1,100,,0,0,,0\n";
        assert!(bind_csv(&profile, source.as_bytes()).document.is_none());
        profile.state_start = Some(StateStartRule::EarliestRecord);
        assert_eq!(state_starts(&profile, source), [("s1".to_owned(), -0.5)]);
        profile.state_start = Some(StateStartRule::Fixed { time: -2.0 });
        assert_eq!(
            state_starts(&profile, source),
            [("s1".to_owned(), -2.0), ("s2".to_owned(), -2.0)]
        );
        // A start after a record would leave it with no state.
        profile.state_start = Some(StateStartRule::Fixed { time: 0.0 });
        assert!(bind_csv(&profile, source.as_bytes()).document.is_none());

        profile.timeline = None;
        profile.state_start = Some(StateStartRule::Fixed { time: -2.0 });
        assert!(message(profile.validate()).contains("needs a declared timeline"));
        profile.state_start = Some(StateStartRule::Fixed { time: f64::NAN });
        assert!(message(profile.validate()).contains("must be finite"));
        profile.state_start = Some(StateStartRule::EarliestRecord);
        profile
            .event_codes
            .insert("9".into(), BindingRowClass::StateStart);
        assert!(message(profile.validate()).contains("declare one"));
    }

    /// A calendar binding places an origin at time zero, where a dose and a series value ordered
    /// by their row stay unambiguous.
    #[test]
    fn a_calendar_origin_beside_an_ordered_dose_and_series_value_is_not_ambiguous() {
        let mut profile: DataBindingProfile =
            serde_json::from_slice(&occasion_profile("{}")).unwrap();
        profile.columns.time = "WHEN".into();
        profile.calendar = Some(CalendarBinding {
            format: "%Y-%m-%d %H:%M".into(),
            time_zone: "UTC".into(),
            ambiguous: calendar::AmbiguousLocalTime::Reject,
            origin_column: "FIRST".into(),
        });
        let source = "ID,WHEN,FIRST,EVID,AMT,DV,MDV,CENS,LLOQ,ORDER,OCC,FORM\n\
s1,2021-01-01 08:00,2021-01-01 08:00,1,100,,0,0,,1,1,T\n\
s1,2021-01-01 09:00,2021-01-01 08:00,0,,1,0,0,,1,1,T\n";
        let outcome = bind_csv(&profile, source.as_bytes());
        assert!(
            outcome.document.is_some(),
            "{:?}",
            outcome.report.diagnostics
        );
    }

    /// The additions leave a profile that does not use them as it was, hash included.
    #[test]
    fn a_profile_without_observation_units_or_a_state_start_rule_keeps_its_bytes() {
        let value = serde_json::to_value(oral_profile()).unwrap();
        for field in ["observation_units", "state_start"] {
            assert!(value.get(field).is_none(), "{field}");
        }
        assert!(value["columns"].get("observation_unit").is_none());
        let mut previous = observation_unit_profile();
        previous.schema_version = PREVIOUS_DATA_BINDING_SCHEMA.into();
        assert!(message(previous.validate()).contains("require mantra.data-binding/v1alpha2"));
    }

    #[test]
    fn direction_profile_fields_are_validated_together_and_skipped_when_unused() {
        assert!(direction_profile().validate().is_ok());
        let mut mapping_only = oral_profile();
        mapping_only.cens_direction_mapping = direction_profile().cens_direction_mapping;
        assert!(mapping_only.validate().is_err());
        let mut column_only = oral_profile();
        column_only.columns.cens_direction = Some("CDIR".into());
        assert!(column_only.validate().is_err());
        let mut uloq_only = oral_profile();
        uloq_only.columns.uloq = Some("ULOQ".into());
        assert!(uloq_only.validate().is_err());
        let mut unbound_limit = direction_profile();
        unbound_limit.columns.uloq = None;
        assert!(unbound_limit.validate().is_err());
        let plain = serde_json::to_string(&oral_profile()).unwrap();
        assert!(
            !plain.contains("uloq") && !plain.contains("cens_direction"),
            "{plain}"
        );
    }

    // ---- the rejection each event rule owns, by message (issue #174) ----------------------------

    fn rejection(kind: EventKind) -> String {
        kind.validate()
            .expect_err("the record must be refused")
            .to_string()
    }

    fn dose(
        amount: Option<f64>,
        rate: Option<f64>,
        duration: Option<f64>,
        lag: Option<f64>,
        bioavailability: Option<f64>,
    ) -> EventKind {
        EventKind::Dose {
            administration: DoseAdministration::Iv,
            amount,
            rate,
            duration,
            lag,
            bioavailability,
            tags: BTreeMap::new(),
        }
    }

    #[test]
    fn a_dose_is_refused_for_each_field_outside_its_range() {
        for (kind, name) in [
            (dose(Some(0.0), None, None, None, None), "amount"),
            (dose(Some(f64::NAN), None, None, None, None), "amount"),
            (dose(Some(10.0), Some(-1.0), None, None, None), "rate"),
            (
                dose(Some(10.0), None, Some(f64::INFINITY), None, None),
                "duration",
            ),
        ] {
            assert!(
                rejection(kind).contains(&format!("dose {name} must be positive and finite")),
                "{name}"
            );
        }
        for lag in [-0.5, f64::NAN] {
            assert!(rejection(dose(Some(10.0), None, None, Some(lag), None))
                .contains("dose lag must be non-negative and finite"));
        }
        // A lag of exactly zero is allowed.
        compile_events(&[event(
            0.0,
            None,
            0,
            dose(Some(10.0), None, None, Some(0.0), None),
        )])
        .unwrap();
        for f in [0.0, -0.1, 1.5, f64::NAN] {
            assert!(rejection(dose(Some(10.0), None, None, None, Some(f)))
                .contains("dose bioavailability must lie in (0, 1]"));
        }
        // 1 is the closed end of the interval.
        compile_events(&[event(
            0.0,
            None,
            0,
            dose(Some(10.0), None, None, None, Some(1.0)),
        )])
        .unwrap();
    }

    #[test]
    fn a_dose_names_its_amount_rate_and_duration_consistently() {
        assert!(rejection(dose(None, Some(2.0), None, None, None))
            .contains("an event-supplied rate or duration requires a second"));
        assert!(rejection(dose(None, None, Some(2.0), None, None))
            .contains("an event-supplied rate or duration requires a second"));
        assert!(
            rejection(dose(Some(10.0), Some(2.0), Some(4.0), None, None))
                .contains("inconsistent dose amount/rate/duration triple")
        );
        // 10 = 2 * 5, and a roundoff-sized disagreement is within the tolerance.
        compile_events(&[event(
            0.0,
            None,
            0,
            dose(Some(10.0), Some(2.0), Some(5.0), None, None),
        )])
        .unwrap();
        compile_events(&[event(
            0.0,
            None,
            0,
            dose(Some(0.03), Some(0.1), Some(0.1 + 0.2), None, None),
        )])
        .unwrap();
        // Two of the three need no third; a dose may also omit all three (model-resolved).
        compile_events(&[event(0.0, None, 0, dose(None, None, None, None, None))]).unwrap();
        compile_events(&[event(
            0.0,
            None,
            0,
            dose(Some(10.0), Some(2.0), None, None, None),
        )])
        .unwrap();
    }

    #[test]
    fn a_dose_tag_key_cannot_be_empty() {
        let mut tags = BTreeMap::new();
        tags.insert(" ".to_string(), DoseTagValue::Level("A".into()));
        let m = rejection(EventKind::Dose {
            administration: DoseAdministration::Iv,
            amount: Some(1.0),
            rate: None,
            duration: None,
            lag: None,
            bioavailability: None,
            tags,
        });
        assert!(m.contains("dose tag keys cannot be empty"), "{m}");
    }

    #[test]
    fn series_covariate_and_reset_records_are_refused_for_each_malformed_payload() {
        let series = |series: &str, value, missing: Option<&str>| EventKind::SeriesEvent {
            series: series.into(),
            value,
            missing: missing.map(str::to_string),
        };
        assert!(rejection(series(" ", None, None))
            .contains("series event requires a nonempty series id"));
        assert!(
            rejection(series("meal", Some(SeriesValue::Number(1.0)), Some("NA")))
                .contains("series 'meal' event cannot carry both a value and a missing state")
        );
        let covariate = |covariate: &str, value, missing: Option<&str>| EventKind::CovariateValue {
            covariate: covariate.into(),
            value,
            missing: missing.map(str::to_string),
        };
        assert!(rejection(covariate("", None, None))
            .contains("covariate value requires a nonempty covariate id"));
        assert!(
            rejection(covariate("wt", Some(SeriesValue::Number(70.0)), Some("NA")))
                .contains("covariate 'wt' value cannot carry both a value and a missing state")
        );
        let reset = |names: &[&str]| EventKind::Reset {
            compartments: names.iter().map(|s| s.to_string()).collect(),
            assignment: None,
            steady_state: None,
        };
        assert!(
            rejection(reset(&["central", ""])).contains("reset compartment names cannot be empty")
        );
        assert!(rejection(reset(&["central", "central"]))
            .contains("reset names compartment 'central' more than once"));
        compile_events(&[event(0.0, None, 0, reset(&["central", "depot"]))]).unwrap();
    }

    #[test]
    fn legacy_dose_amounts_and_observations_are_refused_when_not_finite_or_not_positive() {
        for amount in [0.0, -2.0, f64::NAN] {
            assert!(rejection(EventKind::BolusDose { amount })
                .contains("dose amount must be positive and finite"));
            assert!(rejection(EventKind::ExtravascularDose { amount })
                .contains("dose amount must be positive and finite"));
        }
        assert!(rejection(EventKind::Observation {
            value: f64::INFINITY
        })
        .contains("observation must be finite"));
        assert!(rejection(EventKind::ExcludedObservation {
            value: Some(f64::NAN),
            reason: "hemolysed".into(),
        })
        .contains("excluded observation requires a nonempty reason"));
        assert!(rejection(EventKind::ExcludedObservation {
            value: Some(1.0),
            reason: "  ".into(),
        })
        .contains("excluded observation requires a nonempty reason"));
        // A missing value with a stated reason is the normal case.
        compile_events(&[event(
            0.0,
            None,
            0,
            EventKind::ExcludedObservation {
                value: None,
                reason: "hemolysed".into(),
            },
        )])
        .unwrap();
    }

    #[test]
    fn censored_event_limits_are_checked_when_events_are_compiled() {
        assert!(rejection(EventKind::CensoredObservation {
            direction: CensoringDirection::Left,
            lloq: None,
            uloq: None,
        })
        .contains("left censoring requires lloq"));
        assert!(rejection(EventKind::CensoredObservation {
            direction: CensoringDirection::Right,
            lloq: Some(1.0),
            uloq: Some(2.0),
        })
        .contains("right censoring must not carry lloq"));
        assert!(rejection(EventKind::interval_censored(2.0, 1.0))
            .contains("interval censoring requires lloq < uloq"));
        assert!(
            rejection(EventKind::left_censored(0.0)).contains("LLOQ must be positive and finite")
        );
        compile_events(&[
            event(0.0, None, 0, EventKind::left_censored(0.5)),
            event(1.0, None, 1, EventKind::right_censored(9.0)),
            event(2.0, None, 2, EventKind::interval_censored(0.5, 9.0)),
        ])
        .unwrap();
    }

    fn aggregate(
        value: Option<f64>,
        direction: CensoringDirection,
        lloq: Option<f64>,
        statistics: &[(&str, f64)],
    ) -> EventKind {
        EventKind::AggregateObservation {
            value,
            direction,
            lloq,
            uloq: None,
            statistics: statistics
                .iter()
                .map(|(k, v)| (k.to_string(), SummaryStatisticValue::Number(*v)))
                .collect(),
        }
    }

    #[test]
    fn an_aggregate_record_is_an_observed_summary_or_a_censored_one_but_never_both() {
        use CensoringDirection::Left;
        assert!(
            rejection(aggregate(Some(f64::NAN), Left, None, &[("n", 5.0)]))
                .contains("aggregate observation value must be finite")
        );
        assert!(rejection(aggregate(None, Left, Some(1.0), &[]))
            .contains("carries neither a reported value nor any summary statistic"));
        assert!(rejection(aggregate(Some(3.0), Left, None, &[(" ", 5.0)]))
            .contains("summary statistic keys cannot be empty"));
        assert!(
            rejection(aggregate(Some(3.0), Left, Some(1.0), &[("n", 5.0)])).contains(
                "an aggregate observation with a reported value cannot also carry censoring limits"
            )
        );
        // Without a value the limits are the record's, and they are checked for their direction.
        assert!(rejection(aggregate(None, Left, None, &[("n", 5.0)]))
            .contains("left censoring requires lloq"));
        aggregate(None, Left, Some(1.0), &[("n", 5.0)])
            .validate()
            .unwrap();
        aggregate(Some(3.0), Left, None, &[("n", 5.0)])
            .validate()
            .unwrap();
    }

    fn legacy_infusion(source_row: usize, time: f64, kind: &str, rate: f64) -> String {
        format!(
            r#"{{"subject":"s1","time":{time},"order":0,"source_row":{source_row},"kind":"{kind}","rate":{rate}}}"#
        )
    }

    fn legacy_error(records: &[String]) -> String {
        let bytes = format!("[{}]", records.join(","));
        load_event_document(bytes.as_bytes())
            .expect_err("the legacy stream must be refused")
            .to_string()
    }

    #[test]
    fn legacy_infusions_are_refused_when_a_stop_has_no_start_or_exceeds_it_or_does_not_follow_it() {
        let start = |row, time, rate| legacy_infusion(row, time, "infusion_start", rate);
        let stop = |row, time, rate| legacy_infusion(row, time, "infusion_stop", rate);
        // A stop with nothing running.
        assert!(legacy_error(&[stop(0, 1.0, 5.0)])
            .contains("legacy infusion stop at source row 0 exceeds the active rate"));
        // A stop larger than everything running leaves a remainder.
        assert!(legacy_error(&[start(0, 0.0, 5.0), stop(1, 1.0, 8.0)])
            .contains("legacy infusion stop at source row 1 exceeds the active rate"));
        // A stop at (or before) its start's time has no duration.
        assert!(legacy_error(&[start(0, 2.0, 5.0), stop(1, 2.0, 5.0)])
            .contains("legacy infusion stop at source row 1 must follow its start"));
        // A start nothing stops.
        assert!(legacy_error(&[start(0, 0.0, 5.0)])
            .contains("legacy infusion start at source row 0 has no matching stop"));
        // The same stream, stopped, becomes one finite dose of rate 5 over 2 time units.
        let loaded = load_event_document(
            format!("[{},{}]", start(0, 0.0, 5.0), stop(1, 2.0, 5.0)).as_bytes(),
        )
        .unwrap();
        let [record] = loaded.document.records.as_slice() else {
            panic!("one dose: {:?}", loaded.document.records);
        };
        assert!(matches!(
            record.event,
            EventKind::Dose { amount: Some(a), rate: Some(r), duration: Some(d), .. }
                if (a - 10.0).abs() < 1e-12 && (r - 5.0).abs() < 1e-12 && (d - 2.0).abs() < 1e-12
        ));
    }

    #[test]
    fn an_event_document_must_name_a_known_version_and_be_an_object_or_an_array() {
        let error = |bytes: &str| {
            load_event_document(bytes.as_bytes())
                .expect_err("the document must be refused")
                .to_string()
        };
        assert!(error(r#"{"records":[]}"#).contains("event document lacks schema_version"));
        assert!(
            error(r#"{"schema_version":"mantra.events/v9","records":[]}"#)
                .contains("unsupported events schema version mantra.events/v9")
        );
        assert!(error("3").contains("event document must be a v1alpha5/v1alpha4"));
        assert!(error("not json").to_lowercase().contains("expected"));
        // The version a document claims is the one the wire format reads: validate_version is the
        // second wall for a document built in memory.
        let document = CanonicalEventDocument {
            record_values: Default::default(),
            unit_definitions: None,
            resets: None,
            model_infusions: Vec::new(),
            timeline: None,
            schema_version: "mantra.events/v1alpha4".into(),
            units: None,
            series: vec![],
            dose_tags: vec![],
            summary_statistics: vec![],
            covariates: vec![],
            measured_covariates: vec![],
            records: vec![],
        };
        assert!(document
            .validate_version()
            .unwrap_err()
            .to_string()
            .contains("unsupported events schema version mantra.events/v1alpha4"));
        let mut current = document.clone();
        current.schema_version = EVENTS_SCHEMA.into();
        current.validate_version().unwrap();
        current.units = Some(CanonicalEventUnits {
            time: "h".into(),
            amount: " ".into(),
            concentration: "mg/L".into(),
        });
        assert!(current
            .validate_version()
            .unwrap_err()
            .to_string()
            .contains("canonical event units cannot be empty"));
    }

    #[test]
    fn an_event_record_names_only_the_fields_its_kind_owns() {
        let error = |json: &str| {
            serde_json::from_str::<EventRecord>(json)
                .expect_err("the record must be refused")
                .to_string()
        };
        assert!(
            error(r#"{"subject":"s","time":0.0,"source_row":0,"kind":"teleport"}"#)
                .contains("unknown event kind teleport")
        );
        assert!(
            error(r#"{"subject":"s","time":0.0,"source_row":0,"kind":"observation","value":1.0,"rate":2.0}"#)
                .contains("unknown field rate in observation event record")
        );
        // An endpoint belongs to an observation, not a dose.
        assert!(error(
            r#"{"subject":"s","time":0.0,"source_row":0,"kind":"dose","administration":"iv","amount":1.0,"endpoint":"E"}"#
        )
        .contains("unknown field endpoint in dose event record"));
        let record: EventRecord = serde_json::from_str(
            r#"{"subject":"s","time":0.0,"source_row":0,"kind":"observation","value":1.0,"endpoint":"E"}"#,
        )
        .unwrap();
        assert_eq!(record.endpoint.as_ref().map(|e| e.0.as_str()), Some("E"));
    }

    #[test]
    fn an_endpoint_belongs_to_an_observation_and_is_nonempty() {
        let mut dose_record = event(0.0, None, 0, dose(Some(1.0), None, None, None, None));
        dose_record.endpoint = Some(SemanticId("E".into()));
        let error = compile_events(&[dose_record]).unwrap_err().to_string();
        assert!(
            error
                .contains("subject s1 source row 0: only observation records can name an endpoint"),
            "{error}"
        );
        let mut blank = event(0.0, None, 3, EventKind::Observation { value: 1.0 });
        blank.endpoint = Some(SemanticId(" ".into()));
        let error = compile_events(&[blank]).unwrap_err().to_string();
        assert!(
            error.contains("subject s1 source row 3: endpoint id cannot be empty"),
            "{error}"
        );
    }

    // ---- the binding vocabulary: boolean maps, unit conversions, code maps (issue #174) ---------

    fn strings(values: &[&str]) -> Vec<String> {
        values.iter().map(|s| s.to_string()).collect()
    }

    fn map(entries: &[(&str, &str)]) -> BTreeMap<String, String> {
        entries
            .iter()
            .map(|(k, v)| (k.to_string(), v.to_string()))
            .collect()
    }

    fn message<T: std::fmt::Debug>(result: Result<T>) -> String {
        result.expect_err("must be refused").to_string()
    }

    #[test]
    fn a_boolean_mapping_reads_declared_codes_and_a_blank_only_if_told_to() {
        let mapping = BooleanStateMapping {
            true_values: strings(&["Y", "1"]),
            false_values: strings(&["N", "0"]),
            blank_is_false: false,
        };
        assert!(mapping.parse("Y", "flag").unwrap());
        assert!(!mapping.parse("0", "flag").unwrap());
        assert!(message(mapping.parse("", "flag")).contains("unknown flag boolean code ''"));
        assert!(
            message(mapping.parse("maybe", "flag")).contains("unknown flag boolean code 'maybe'")
        );
        let lenient = BooleanStateMapping {
            blank_is_false: true,
            ..mapping.clone()
        };
        assert!(!lenient.parse("", "flag").unwrap());
        mapping.validate("flag").unwrap();
        for (true_values, false_values) in [
            (strings(&[]), strings(&["N"])),
            (strings(&["Y"]), strings(&[])),
        ] {
            let incomplete = BooleanStateMapping {
                true_values,
                false_values,
                blank_is_false: false,
            };
            assert!(message(incomplete.validate("flag"))
                .contains("flag boolean mapping requires true_values and false_values"));
        }
        let overlapping = BooleanStateMapping {
            true_values: strings(&["Y", "1"]),
            false_values: strings(&["N", "1"]),
            blank_is_false: false,
        };
        assert!(message(overlapping.validate("flag"))
            .contains("flag boolean mapping has overlapping true and false codes"));
    }

    fn conversion(source: &str, canonical: &str, factor: f64) -> MultiplicativeUnitConversion {
        MultiplicativeUnitConversion {
            source_unit: source.into(),
            canonical_unit: canonical.into(),
            factor,
        }
    }

    /// A record that is not an individual observation carries no record values. A document's
    /// deserializer refuses the field first; the record's own check holds for a record built in
    /// code (issue #376).
    #[test]
    fn a_reset_record_built_with_record_values_is_refused() {
        let mut record = event(
            1.0,
            None,
            7,
            EventKind::Reset {
                compartments: Vec::new(),
                assignment: None,
                steady_state: None,
            },
        );
        record.validate().unwrap();
        record
            .record_values
            .insert("sd".into(), RecordValue::Number(0.25));
        assert!(message(record.validate()).contains(
            "source row 7: only an observed, censored, missing or excluded observation carries record values"
        ));
    }

    /// A binding refuses a non-numeric declaration on its own, though `declarations().validate()`
    /// refuses it first on the binding document's path: each binding's contract holds for any
    /// caller (issue #376).
    #[test]
    fn a_measurement_or_record_value_binding_refuses_a_categorical_declaration() {
        let categorical = DeclaredValueType::Categorical {
            levels: strings(&["low", "high"]),
        };
        let measurement = MeasurementColumnBinding {
            column: "CRP".into(),
            declaration: MeasuredCovariateDeclaration {
                id: "crp".into(),
                value: categorical.clone(),
                missingness: MissingnessDeclaration::Forbidden,
            },
            missing_codes: BTreeMap::new(),
            unit_conversion: conversion("mg/L", "mg/L", 1.0),
            scheduled: None,
        };
        assert!(
            message(measurement.validate(&ResolvedUnitDefinitions::none())).contains(
                "measurement column 'CRP' binds a measured covariate, which must be numeric"
            )
        );
        let record_value = RecordValueColumnBinding {
            column: "SD".into(),
            declaration: RecordValueDeclaration {
                id: "sd".into(),
                value: categorical,
                missingness: MissingnessDeclaration::Forbidden,
                endpoints: Vec::new(),
            },
            missing_codes: BTreeMap::new(),
            unit_conversion: conversion("mg/L", "mg/L", 1.0),
        };
        assert!(
            message(record_value.validate(&BTreeMap::new(), &ResolvedUnitDefinitions::none()))
                .contains("record value column 'SD' binds a record value, which must be numeric")
        );
    }

    #[test]
    fn a_unit_conversion_factor_must_be_the_one_its_units_imply() {
        conversion("mg", "ug", 1000.0)
            .validate("amount", &ResolvedUnitDefinitions::none())
            .unwrap();
        conversion("h", "min", 60.0)
            .validate("time", &ResolvedUnitDefinitions::none())
            .unwrap();
        assert!(message(
            conversion(" ", "ug", 1000.0).validate("amount", &ResolvedUnitDefinitions::none())
        )
        .contains("amount conversion units cannot be empty"));
        assert!(message(
            conversion("mg", "", 1000.0).validate("amount", &ResolvedUnitDefinitions::none())
        )
        .contains("amount conversion units cannot be empty"));
        for factor in [0.0, -1.0, f64::NAN, f64::INFINITY] {
            assert!(message(
                conversion("mg", "ug", factor).validate("amount", &ResolvedUnitDefinitions::none())
            )
            .contains("amount conversion factor must be positive and finite"));
        }
        assert!(message(
            conversion("flurble", "ug", 1.0).validate("amount", &ResolvedUnitDefinitions::none())
        )
        .contains("amount conversion source unit"));
        assert!(message(
            conversion("mg", "flurble", 1.0).validate("amount", &ResolvedUnitDefinitions::none())
        )
        .contains("amount conversion canonical unit"));
        // mg and L are not commensurable.
        assert!(message(
            conversion("mg", "L", 1.0).validate("amount", &ResolvedUnitDefinitions::none())
        )
        .contains("amount conversion `mg` -> `L`"));
        // 1 mg is 1000 ug, not 100.
        let wrong = message(
            conversion("mg", "ug", 100.0).validate("amount", &ResolvedUnitDefinitions::none()),
        );
        assert!(
            wrong.contains("declares factor 100 but the units imply 1000"),
            "{wrong}"
        );
    }

    #[test]
    fn applying_a_conversion_multiplies_and_refuses_an_overflow() {
        let c = conversion("mg", "ug", 1000.0);
        assert_eq!(c.apply(2.5, "amount").unwrap(), 2500.0);
        assert!(message(c.apply(f64::MAX, "amount"))
            .contains("amount unit conversion produced a nonfinite value"));
    }

    #[test]
    fn an_event_priority_resolves_by_the_most_specific_declared_order() {
        let priorities = EventPriorities {
            dose: Some(1),
            infusion: None,
            reset: None,
            bolus_dose: Some(2),
            extravascular_dose: Some(3),
            infusion_start: Some(4),
            infusion_stop: Some(5),
            observation: Some(6),
        };
        let unified = |administration| EventKind::Dose {
            administration,
            amount: Some(1.0),
            rate: None,
            duration: None,
            lag: None,
            bioavailability: None,
            tags: BTreeMap::new(),
        };
        // The unified `dose` order wins over the legacy kinds.
        assert_eq!(
            priorities.for_event(&unified(DoseAdministration::Iv)),
            Some(1)
        );
        let legacy_only = EventPriorities {
            dose: None,
            ..priorities.clone()
        };
        // Without it, an intravenous dose takes the bolus order, then the infusion start's;
        // an extravascular one takes the extravascular order.
        assert_eq!(
            legacy_only.for_event(&unified(DoseAdministration::Iv)),
            Some(2)
        );
        assert_eq!(
            legacy_only.for_event(&unified(DoseAdministration::Extravascular)),
            Some(3)
        );
        let infusion_only = EventPriorities {
            bolus_dose: None,
            ..legacy_only.clone()
        };
        assert_eq!(
            infusion_only.for_event(&unified(DoseAdministration::Iv)),
            Some(4)
        );
        assert_eq!(
            priorities.for_event(&EventKind::BolusDose { amount: 1.0 }),
            Some(2)
        );
        assert_eq!(
            priorities.for_event(&EventKind::ExtravascularDose { amount: 1.0 }),
            Some(3)
        );
        assert_eq!(
            priorities.for_event(&EventKind::InfusionStart {
                rate: 1.0,
                administration: DoseAdministration::Iv
            }),
            Some(4)
        );
        assert_eq!(
            priorities.for_event(&EventKind::InfusionStop {
                rate: 1.0,
                administration: DoseAdministration::Iv
            }),
            Some(5)
        );
        for observation in [
            EventKind::Observation { value: 1.0 },
            EventKind::left_censored(1.0),
            EventKind::MissingObservation,
            EventKind::ExcludedObservation {
                value: None,
                reason: "x".into(),
            },
        ] {
            assert_eq!(priorities.for_event(&observation), Some(6));
        }
        // Rows that bind to no model action carry no order of their own.
        for none in [
            EventKind::SeriesEvent {
                series: "s".into(),
                value: None,
                missing: None,
            },
            EventKind::CovariateValue {
                covariate: "c".into(),
                value: None,
                missing: None,
            },
            EventKind::Reset {
                compartments: vec![],
                assignment: None,
                steady_state: None,
            },
            EventKind::OccasionSwitch { group: 0 },
            EventKind::AnalysisProbe {
                side: AnalysisProbeSide::Before,
            },
        ] {
            assert_eq!(priorities.for_event(&none), None);
        }
    }

    #[test]
    fn code_maps_may_name_only_declared_levels_and_missing_states() {
        let levels = strings(&["M", "F"]);
        let missingness = MissingnessDeclaration::ExplicitStates {
            states: strings(&["UNKNOWN"]),
        };
        validate_code_maps(
            "ctx",
            &map(&[("1", "M"), ("2", "F")]),
            &map(&[("", "UNKNOWN")]),
            &levels,
            &missingness,
        )
        .unwrap();
        assert!(message(validate_code_maps(
            "ctx",
            &map(&[("3", "X")]),
            &map(&[]),
            &levels,
            &missingness
        ))
        .contains("ctx maps code '3' to undeclared level 'X'"));
        assert!(message(validate_code_maps(
            "ctx",
            &map(&[]),
            &map(&[("-", "LOST")]),
            &levels,
            &missingness
        ))
        .contains("ctx maps code '-' to undeclared missing state 'LOST'"));
        assert!(message(validate_code_maps(
            "ctx",
            &map(&[]),
            &map(&[("-", "UNKNOWN")]),
            &levels,
            &MissingnessDeclaration::Forbidden
        ))
        .contains("ctx maps code '-' to undeclared missing state 'UNKNOWN'"));
        assert!(message(validate_code_maps(
            "ctx",
            &map(&[("?", "M")]),
            &map(&[("?", "UNKNOWN")]),
            &levels,
            &missingness
        ))
        .contains("ctx maps code '?' to both a level and a missing state"));
    }

    #[test]
    fn a_categorical_cell_is_a_mapped_level_a_declared_missing_state_or_an_error() {
        let levels = strings(&["M", "F"]);
        let cell = |raw: &str,
                    level_codes: &BTreeMap<String, String>,
                    missing: &BTreeMap<String, String>| {
            categorical_cell("ctx", raw, level_codes, missing, &levels)
        };
        let none = map(&[]);
        // With no level codes a cell must spell a declared level.
        assert_eq!(cell("M", &none, &none).unwrap(), Ok("M".to_string()));
        assert!(message(cell("X", &none, &none)).contains("ctx has undeclared code 'X'"));
        assert!(message(cell("", &none, &none))
            .contains("ctx cell is blank and no missing code declares its meaning"));
        // With level codes, the code is translated and an unmapped one is refused.
        let codes = map(&[("1", "M"), ("2", "F")]);
        assert_eq!(cell("2", &codes, &none).unwrap(), Ok("F".to_string()));
        assert!(message(cell("M", &codes, &none)).contains("ctx has unmapped code 'M'"));
        // A missing code is checked first, so the blank cell can declare its meaning.
        let missing = map(&[("", "UNKNOWN")]);
        assert_eq!(
            cell("", &codes, &missing).unwrap(),
            Err("UNKNOWN".to_string())
        );
    }

    fn series_binding(
        value: DeclaredValueType,
        missingness: MissingnessDeclaration,
    ) -> SeriesColumnBinding {
        SeriesColumnBinding {
            column: "COL".into(),
            declaration: SeriesDeclaration {
                id: "s".into(),
                value,
                missingness,
            },
            level_codes: BTreeMap::new(),
            missing_codes: BTreeMap::new(),
            occurrence: None,
            unit_conversion: None,
        }
    }

    fn occurrence() -> BooleanStateMapping {
        BooleanStateMapping {
            true_values: strings(&["1"]),
            false_values: strings(&["0"]),
            blank_is_false: false,
        }
    }

    #[test]
    fn a_marker_series_binding_reads_only_an_occurrence_mapping() {
        let mut marker =
            series_binding(DeclaredValueType::Marker, MissingnessDeclaration::Forbidden);
        assert!(
            message(marker.validate(&ResolvedUnitDefinitions::none())).contains(
                "series column 'COL' binds a marker series and requires only an occurrence mapping"
            )
        );
        marker.occurrence = Some(occurrence());
        marker.validate(&ResolvedUnitDefinitions::none()).unwrap();
        marker.level_codes = map(&[("1", "A")]);
        assert!(message(marker.validate(&ResolvedUnitDefinitions::none()))
            .contains("requires only an occurrence mapping"));
        marker.level_codes = BTreeMap::new();
        // Only an occurrence row is an event.
        assert_eq!(marker.parse(" 1 ").unwrap(), Some((None, None)));
        assert_eq!(marker.parse("0").unwrap(), None);
        assert!(message(marker.parse("2")).contains("unknown series column 'COL' boolean code '2'"));
    }

    #[test]
    fn a_categorical_series_binding_translates_levels_and_declared_missing_codes() {
        let value = DeclaredValueType::Categorical {
            levels: strings(&["FED", "FASTED"]),
        };
        let missingness = MissingnessDeclaration::ExplicitStates {
            states: strings(&["UNKNOWN"]),
        };
        let mut binding = series_binding(value, missingness);
        binding.level_codes = map(&[("1", "FED"), ("0", "FASTED")]);
        binding.missing_codes = map(&[("", "UNKNOWN")]);
        binding.validate(&ResolvedUnitDefinitions::none()).unwrap();
        assert_eq!(
            binding.parse("1").unwrap(),
            Some((Some(SeriesValue::Level("FED".into())), None))
        );
        assert_eq!(
            binding.parse("").unwrap(),
            Some((None, Some("UNKNOWN".to_string())))
        );
        assert!(message(binding.parse("7")).contains("series column 'COL' has unmapped code '7'"));
        let mut with_occurrence = binding.clone();
        with_occurrence.occurrence = Some(occurrence());
        assert!(message(with_occurrence.validate(&ResolvedUnitDefinitions::none()))
            .contains("binds a categorical series and cannot declare an occurrence mapping or unit conversion"));
        let mut with_unit = binding;
        with_unit.unit_conversion = Some(conversion("mg", "ug", 1000.0));
        assert!(
            message(with_unit.validate(&ResolvedUnitDefinitions::none()))
                .contains("cannot declare an occurrence mapping or unit conversion")
        );
    }

    #[test]
    fn a_numeric_series_binding_converts_to_its_declared_unit() {
        let value = DeclaredValueType::Numeric {
            unit: "ug".into(),
            lower: None,
            upper: None,
        };
        let missingness = MissingnessDeclaration::ExplicitStates {
            states: strings(&["NA"]),
        };
        let mut binding = series_binding(value, missingness);
        assert!(message(binding.validate(&ResolvedUnitDefinitions::none()))
            .contains("binds a numeric series and requires a unit conversion"));
        binding.unit_conversion = Some(conversion("mg", "mg", 1.0));
        assert!(message(binding.validate(&ResolvedUnitDefinitions::none()))
            .contains("conversion canonical unit must equal the declared unit 'ug'"));
        binding.unit_conversion = Some(conversion("mg", "ug", 1000.0));
        binding.missing_codes = map(&[("-", "NA")]);
        binding.validate(&ResolvedUnitDefinitions::none()).unwrap();
        assert_eq!(
            binding.parse("2.5").unwrap(),
            Some((Some(SeriesValue::Number(2500.0)), None))
        );
        assert_eq!(
            binding.parse("-").unwrap(),
            Some((None, Some("NA".to_string())))
        );
        assert!(binding.parse("not a number").is_err());
        let mut with_levels = binding.clone();
        with_levels.level_codes = map(&[("1", "A")]);
        assert!(
            message(with_levels.validate(&ResolvedUnitDefinitions::none()))
                .contains("cannot declare an occurrence mapping or level codes")
        );
        let mut with_occurrence = binding;
        with_occurrence.occurrence = Some(occurrence());
        assert!(
            message(with_occurrence.validate(&ResolvedUnitDefinitions::none()))
                .contains("cannot declare an occurrence mapping or level codes")
        );
    }

    #[test]
    fn a_dose_tag_column_reads_a_declared_level_or_missing_state() {
        let binding = DoseTagColumnBinding {
            column: "FORM".into(),
            declaration: DoseTagDeclaration {
                id: "form".into(),
                levels: strings(&["TAB", "SOL"]),
                missingness: MissingnessDeclaration::ExplicitStates {
                    states: strings(&["UNRECORDED"]),
                },
            },
            level_codes: map(&[("T", "TAB"), ("S", "SOL")]),
            missing_codes: map(&[("", "UNRECORDED")]),
        };
        binding.validate().unwrap();
        assert_eq!(
            binding.parse(" T ").unwrap(),
            DoseTagValue::Level("TAB".into())
        );
        assert_eq!(
            binding.parse("").unwrap(),
            DoseTagValue::Missing {
                missing: "UNRECORDED".into()
            }
        );
        assert!(
            message(binding.parse("X")).contains("dose tag column 'FORM' has unmapped code 'X'")
        );
        let mut bad = binding;
        bad.level_codes.insert("P".into(), "PATCH".into());
        assert!(message(bad.validate())
            .contains("dose tag column 'FORM' maps code 'P' to undeclared level 'PATCH'"));
    }

    fn covariate_binding(
        value: DeclaredValueType,
        missingness: MissingnessDeclaration,
    ) -> CovariateColumnBinding {
        CovariateColumnBinding {
            column: "WT".into(),
            declaration: CovariateDeclaration {
                id: "wt".into(),
                value,
                missingness,
            },
            missing_codes: BTreeMap::new(),
            unit_conversion: None,
            level_codes: BTreeMap::new(),
        }
    }

    #[test]
    fn a_numeric_covariate_binding_requires_a_conversion_to_its_declared_unit() {
        let value = DeclaredValueType::Numeric {
            unit: "kg".into(),
            lower: None,
            upper: None,
        };
        let mut binding = covariate_binding(
            value,
            MissingnessDeclaration::ExplicitStates {
                states: strings(&["NA"]),
            },
        );
        assert!(
            message(binding.validate(&ResolvedUnitDefinitions::none())).contains(
                "covariate column 'WT' binds a numeric covariate and requires a unit conversion"
            )
        );
        binding.unit_conversion = Some(conversion("g", "g", 1.0));
        assert!(message(binding.validate(&ResolvedUnitDefinitions::none()))
            .contains("conversion canonical unit must equal the declared unit 'kg'"));
        binding.unit_conversion = Some(conversion("g", "kg", 0.001));
        binding.level_codes = map(&[("1", "A")]);
        assert!(message(binding.validate(&ResolvedUnitDefinitions::none()))
            .contains("binds a numeric covariate and cannot declare level codes"));
        binding.level_codes = BTreeMap::new();
        binding.missing_codes = map(&[("", "NA")]);
        binding.validate(&ResolvedUnitDefinitions::none()).unwrap();
        // 70000 g is 70 kg.
        let (value, missing) = binding.parse("70000").unwrap();
        assert!(matches!(value, Some(SeriesValue::Number(x)) if (x - 70.0).abs() < 1e-12));
        assert_eq!(missing, None);
        assert_eq!(binding.parse("").unwrap(), (None, Some("NA".to_string())));
    }

    #[test]
    fn a_serum_creatinine_column_converts_through_its_molar_mass() {
        // mg/dL to umol/L: 1 mg/dL = 0.01 g/L / 113.12 g/mol = 88.40 umol/L, the clinical constant.
        let value = DeclaredValueType::Numeric {
            unit: "umol{creatinine}/L".into(),
            lower: None,
            upper: None,
        };
        let mut binding = covariate_binding(value, MissingnessDeclaration::Forbidden);
        binding.unit_conversion = Some(conversion(
            "mg{creatinine}/dL",
            "umol{creatinine}/L",
            1e4 / 113.12,
        ));
        let definitions = opioid_definitions().resolve().unwrap();
        binding.validate(&definitions).unwrap();
        let (value, _) = binding.parse("1.2").unwrap();
        assert!(matches!(value, Some(SeriesValue::Number(x)) if (x - 106.08).abs() < 0.01));
        // The same column without the definitions: mass and amount never convert.
        assert!(message(binding.validate(&ResolvedUnitDefinitions::none()))
            .contains("no unit definitions are in scope"));
        // The clinical rounding 88.4 contradicts the declared molar mass at 1e-9.
        binding.unit_conversion = Some(conversion("mg{creatinine}/dL", "umol{creatinine}/L", 88.4));
        assert!(message(binding.validate(&definitions)).contains("units imply"));
    }

    #[test]
    fn a_categorical_covariate_binding_maps_codes_and_forbids_a_unit_conversion() {
        let value = DeclaredValueType::Categorical {
            levels: strings(&["M", "F"]),
        };
        let mut binding = covariate_binding(value, MissingnessDeclaration::Forbidden);
        binding.level_codes = map(&[("1", "M"), ("2", "F")]);
        binding.validate(&ResolvedUnitDefinitions::none()).unwrap();
        assert_eq!(
            binding.parse("2").unwrap(),
            (Some(SeriesValue::Level("F".into())), None)
        );
        assert!(message(binding.parse("3")).contains("covariate column 'WT' has unmapped code '3'"));
        assert!(message(binding.parse("")).contains(
            "covariate column 'WT' cell is blank and no missing code declares its meaning"
        ));
        let mut with_unit = binding;
        with_unit.unit_conversion = Some(conversion("g", "kg", 0.001));
        assert!(
            message(with_unit.validate(&ResolvedUnitDefinitions::none()))
                .contains("binds a categorical covariate and cannot declare a unit conversion")
        );
        let marker =
            covariate_binding(DeclaredValueType::Marker, MissingnessDeclaration::Forbidden);
        assert!(message(marker.validate(&ResolvedUnitDefinitions::none()))
            .contains("declares a marker covariate, which has no legal binding"));
    }

    /// A binding orders a row's record by the kind's declared priority; a kind no row of a binding
    /// writes (a state start, a calendar origin, the runtime markers) takes none.
    #[test]
    fn event_priorities_apply_only_to_the_kinds_a_row_writes() {
        let priorities = EventPriorities {
            dose: None,
            infusion: None,
            reset: None,
            bolus_dose: Some(1),
            extravascular_dose: Some(2),
            infusion_start: Some(3),
            infusion_stop: Some(4),
            observation: Some(5),
        };
        let dose = |administration| EventKind::Dose {
            administration,
            amount: Some(1.0),
            rate: None,
            duration: None,
            lag: None,
            bioavailability: None,
            tags: BTreeMap::new(),
        };
        assert_eq!(priorities.for_event(&dose(DoseAdministration::Iv)), Some(1));
        assert_eq!(
            priorities.for_event(&dose(DoseAdministration::Extravascular)),
            Some(2)
        );
        assert_eq!(
            priorities.for_event(&EventKind::InfusionStop {
                rate: 1.0,
                administration: DoseAdministration::Iv
            }),
            Some(4)
        );
        assert_eq!(
            priorities.for_event(&EventKind::MissingObservation),
            Some(5)
        );
        for event in [
            EventKind::StateStart { equilibrate: None },
            EventKind::CalendarOrigin {
                instant: "2024-01-01T00:00:00Z".into(),
                time_zone: "UTC".into(),
            },
            EventKind::OccasionSwitch { group: 0 },
            EventKind::AnalysisProbe {
                side: AnalysisProbeSide::Before,
            },
            EventKind::Reset {
                compartments: Vec::new(),
                assignment: None,
                steady_state: None,
            },
        ] {
            assert_eq!(priorities.for_event(&event), None, "{event:?}");
        }
        // A declared dose priority overrides the route's legacy one.
        let declared = EventPriorities {
            dose: Some(9),
            ..priorities
        };
        assert_eq!(declared.for_event(&dose(DoseAdministration::Iv)), Some(9));
    }
}
