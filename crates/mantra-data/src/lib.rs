//! Canonical long-form event representation and deterministic compilation.

use mantra_types::{Diagnostic, MantraError, Result, Status, SubjectId};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::collections::{BTreeMap, BTreeSet};

pub const EVENTS_SCHEMA: &str = "mantra.events/v1alpha4";
pub const PREVIOUS_EVENTS_SCHEMA: &str = "mantra.events/v1alpha3";
pub const OLDER_EVENTS_SCHEMA: &str = "mantra.events/v1alpha2";
pub const LEGACY_EVENTS_SCHEMA: &str = "mantra.events/v1alpha1";
pub const DATA_BINDING_SCHEMA: &str = "mantra.data-binding/v1alpha1";
pub const DATA_BINDING_REPORT_SCHEMA: &str = "mantra.data-binding-report/v1alpha1";

/// The scientific administration route of a canonical dose. Whether an IV dose is
/// instantaneous or finite-duration is determined by its common amount/rate/duration
/// fields, not by a different event kind.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum DoseAdministration {
    Iv,
    Extravascular,
}

fn default_dose_administration_iv() -> DoseAdministration {
    DoseAdministration::Iv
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
    Observation {
        value: f64,
    },
    CensoredObservation {
        lloq: f64,
    },
    MissingObservation,
    ExcludedObservation {
        value: Option<f64>,
        reason: String,
    },
}

impl EventKind {
    fn validate(&self) -> Result<()> {
        match self {
            Self::Dose {
                amount,
                rate,
                duration,
                lag,
                bioavailability,
                ..
            } => {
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
            Self::CensoredObservation { lloq } if !lloq.is_finite() || *lloq <= 0.0 => Err(
                MantraError::Validation("LLOQ must be positive and finite".into()),
            ),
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

    fn is_observation(&self) -> bool {
        matches!(
            self,
            Self::Observation { .. }
                | Self::CensoredObservation { .. }
                | Self::MissingObservation
                | Self::ExcludedObservation { .. }
        )
    }

    fn is_action(&self) -> bool {
        !self.is_observation()
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, JsonSchema)]
pub struct EventRecord {
    pub subject: SubjectId,
    pub time: f64,
    /// Required when a timestamp contains both a model action and an observation.
    pub order: Option<i32>,
    pub source_row: usize,
    #[serde(flatten)]
    pub event: EventKind,
}

#[derive(Deserialize)]
struct EventRecordUnchecked {
    subject: SubjectId,
    time: f64,
    order: Option<i32>,
    source_row: usize,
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
            "censored_observation" => Some("lloq"),
            "missing_observation" => None,
            "excluded_observation" => None,
            _ => {
                return Err(serde::de::Error::custom(format!(
                    "unknown event kind {kind}"
                )))
            }
        };
        for key in object.keys() {
            let permitted = matches!(
                key.as_str(),
                "subject" | "time" | "order" | "source_row" | "kind"
            ) || payload == Some(key.as_str())
                || (kind == "dose"
                    && matches!(
                        key.as_str(),
                        "administration"
                            | "amount"
                            | "rate"
                            | "duration"
                            | "lag"
                            | "bioavailability"
                    ))
                || (kind == "excluded_observation" && matches!(key.as_str(), "value" | "reason"));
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
    pub records: Vec<EventRecord>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct CanonicalEventUnits {
    pub time: String,
    pub amount: String,
    pub concentration: String,
}

impl CanonicalEventDocument {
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
        for record in &self.records {
            record.event.validate()?;
        }
        Ok(())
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

/// Loads v1alpha4 or deterministically migrates the read-only v1alpha1-v1alpha3 inputs.
pub fn load_event_document(bytes: &[u8]) -> Result<EventLoadResult> {
    let value: serde_json::Value = serde_json::from_slice(bytes)
        .map_err(|error| MantraError::Serialization(error.to_string()))?;
    match value {
        serde_json::Value::Array(_) => {
            let records: Vec<EventRecord> = serde_json::from_value(value)
                .map_err(|error| MantraError::Serialization(error.to_string()))?;
            let document = CanonicalEventDocument {
                schema_version: EVENTS_SCHEMA.into(),
                units: None,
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
                EVENTS_SCHEMA | PREVIOUS_EVENTS_SCHEMA | OLDER_EVENTS_SCHEMA
            ) {
                return Err(MantraError::Validation(format!(
                    "unsupported events schema version {version}"
                )));
            }
            let source_version = version.to_owned();
            let is_previous = version != EVENTS_SCHEMA;
            let mut migrated = value;
            if is_previous {
                migrated["schema_version"] = serde_json::Value::String(EVENTS_SCHEMA.into());
            }
            let mut document: CanonicalEventDocument = serde_json::from_value(migrated)
                .map_err(|error| MantraError::Serialization(error.to_string()))?;
            if is_previous {
                document.records = migrate_legacy_dose_events(document.records)?;
            }
            document.validate_version()?;
            Ok(EventLoadResult {
                migration: EventMigrationProvenance {
                    source_version,
                    target_version: EVENTS_SCHEMA.into(),
                    applied_steps: if is_previous {
                        vec![
                            "upgrade_document_version".into(),
                            "unify_legacy_dose_events".into(),
                        ]
                    } else {
                        Vec::new()
                    },
                },
                document,
            })
        }
        _ => Err(MantraError::Serialization(
            "event document must be a v1alpha4/v1alpha3/v1alpha2 object or v1alpha1 array".into(),
        )),
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct SubjectEvents {
    pub subject: SubjectId,
    pub events: Vec<EventRecord>,
}

/// Lowers the unified scientific dose record into the boundary actions used by the current
/// numerical executors. This representation is runtime-private: schemas and serialized event
/// documents never expose start/stop actions.
pub fn lower_doses_for_execution(subject: &SubjectEvents) -> Result<SubjectEvents> {
    let mut events = Vec::with_capacity(subject.events.len());
    for record in &subject.events {
        let EventKind::Dose {
            administration,
            amount,
            rate,
            duration,
            lag,
            bioavailability,
        } = record.event
        else {
            events.push(record.clone());
            continue;
        };
        let lag = lag.unwrap_or(0.0);
        let bioavailability = bioavailability.unwrap_or(1.0);
        let time = record.time + lag;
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
            time,
            event: EventKind::InfusionStart {
                rate,
                administration,
            },
            ..record.clone()
        });
        events.push(EventRecord {
            time: time + duration,
            order: None,
            event: EventKind::InfusionStop {
                rate,
                administration,
            },
            ..record.clone()
        });
    }
    events.sort_by(|left, right| {
        left.time
            .total_cmp(&right.time)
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
    });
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
        }
    }
}

pub fn compile_events(records: &[EventRecord]) -> Result<SegmentedPopulation> {
    let mut grouped: BTreeMap<SubjectId, Vec<EventRecord>> = BTreeMap::new();
    for record in records {
        if !record.time.is_finite() || record.time < 0.0 {
            return Err(MantraError::Validation(format!(
                "subject {} has invalid time at source row {}",
                record.subject.0, record.source_row
            )));
        }
        record.event.validate()?;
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
                .then_with(|| a.order.unwrap_or(0).cmp(&b.order.unwrap_or(0)))
                .then_with(|| a.source_row.cmp(&b.source_row))
        });
        let mut start = 0;
        while start < events.len() {
            let time = events[start].time;
            let mut end = start + 1;
            while end < events.len() && events[end].time == time {
                end += 1;
            }
            let slice = &events[start..end];
            let mixed = slice.iter().any(|e| e.event.is_action())
                && slice.iter().any(|e| e.event.is_observation());
            if mixed && slice.iter().any(|e| e.order.is_none()) {
                return Err(MantraError::Validation(format!(
                    "subject {} has ambiguous action/observation ordering at time {}",
                    subject.0, time
                )));
            }
            for pair in slice.windows(2) {
                if pair[0].order.is_some() && pair[0].order == pair[1].order {
                    return Err(MantraError::Validation(format!(
                        "subject {} has duplicate explicit event order at time {}",
                        subject.0, time
                    )));
                }
            }
            start = end;
        }
        subjects.push(SubjectEvents { subject, events });
    }
    Ok(SegmentedPopulation {
        subjects,
        total_records: records.len(),
    })
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct BindingColumns {
    pub id: String,
    pub time: String,
    pub evid: String,
    #[serde(default)]
    pub amt: Option<String>,
    #[serde(default)]
    pub rate: Option<String>,
    #[serde(default)]
    pub dur: Option<String>,
    #[serde(default)]
    pub dv: Option<String>,
    #[serde(default)]
    pub mdv: Option<String>,
    #[serde(default)]
    pub cens: Option<String>,
    #[serde(default)]
    pub lloq: Option<String>,
    #[serde(default)]
    pub exclusion_reason: Option<String>,
    #[serde(default)]
    pub route: Option<String>,
    #[serde(default)]
    pub compartment: Option<String>,
    #[serde(default)]
    pub order: Option<String>,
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
                &self.exclusion_reason,
                &self.route,
                &self.compartment,
                &self.order,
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
    pub true_values: Vec<String>,
    pub false_values: Vec<String>,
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
    pub source_unit: String,
    pub canonical_unit: String,
    pub factor: f64,
}

impl MultiplicativeUnitConversion {
    fn validate(&self, quantity: &str) -> Result<()> {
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
        Ok(())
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
    pub time: MultiplicativeUnitConversion,
    pub amount: MultiplicativeUnitConversion,
    pub concentration: MultiplicativeUnitConversion,
    pub rate: MultiplicativeUnitConversion,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema, Default)]
#[serde(deny_unknown_fields)]
pub struct EventPriorities {
    #[serde(default)]
    pub dose: Option<i32>,
    #[serde(default, skip_serializing)]
    #[schemars(skip)]
    pub bolus_dose: Option<i32>,
    #[serde(default, alias = "oral_dose", skip_serializing)]
    #[schemars(skip)]
    pub extravascular_dose: Option<i32>,
    #[serde(default, skip_serializing)]
    #[schemars(skip)]
    pub infusion_start: Option<i32>,
    #[serde(default, skip_serializing)]
    #[schemars(skip)]
    pub infusion_stop: Option<i32>,
    #[serde(default)]
    pub observation: Option<i32>,
}

impl EventPriorities {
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
            | EventKind::MissingObservation
            | EventKind::ExcludedObservation { .. } => self.observation,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct DataBindingProfile {
    pub schema_version: String,
    pub id: String,
    pub columns: BindingColumns,
    pub event_codes: BTreeMap<String, BindingRowClass>,
    #[serde(default)]
    pub mdv_mapping: Option<BooleanStateMapping>,
    #[serde(default)]
    pub cens_mapping: Option<BooleanStateMapping>,
    #[serde(default)]
    pub route_mappings: BTreeMap<String, BindingRoute>,
    #[serde(default)]
    pub compartment_mappings: BTreeMap<String, BindingRoute>,
    #[serde(default)]
    pub default_route: Option<BindingRoute>,
    #[serde(default)]
    pub event_priorities: EventPriorities,
    pub units: BindingUnits,
}

impl DataBindingProfile {
    pub fn validate(&self) -> Result<()> {
        if self.schema_version != DATA_BINDING_SCHEMA {
            return Err(MantraError::Validation(format!(
                "unsupported data-binding schema {}",
                self.schema_version
            )));
        }
        if self.id.trim().is_empty() || self.event_codes.is_empty() {
            return Err(MantraError::Validation(
                "binding id and event_codes cannot be empty".into(),
            ));
        }
        let names = self.columns.names();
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
        self.units.time.validate("time")?;
        self.units.amount.validate("amount")?;
        self.units.concentration.validate("concentration")?;
        self.units.rate.validate("rate")?;
        if self.units.rate.canonical_unit
            != format!(
                "{}/{}",
                self.units.amount.canonical_unit, self.units.time.canonical_unit
            )
        {
            return Err(MantraError::Validation(
                "canonical rate unit must be canonical amount/time".into(),
            ));
        }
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
        if self
            .event_codes
            .values()
            .any(|class| *class == BindingRowClass::Dose)
            && self.columns.amt.is_none()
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

fn failed_outcome(
    profile_hash: String,
    source_hash: String,
    source_record_count: usize,
    error: impl ToString,
) -> DataBindingOutcome {
    DataBindingOutcome {
        document: None,
        report: DataBindingReport {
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

fn event_state(event: &EventKind) -> &'static str {
    match event {
        EventKind::Dose { .. } => "dose",
        EventKind::BolusDose { .. } => "bolus_dose",
        EventKind::ExtravascularDose { .. } => "extravascular_dose",
        EventKind::InfusionStart { .. } => "infusion_start",
        EventKind::InfusionStop { .. } => "infusion_stop",
        EventKind::Observation { .. } => "observed",
        EventKind::CensoredObservation { .. } => "censored",
        EventKind::MissingObservation => "missing",
        EventKind::ExcludedObservation { .. } => "excluded",
    }
}

fn semantic_fingerprint(document: &CanonicalEventDocument) -> Result<String> {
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
    records.sort_by(|left, right| {
        let left = serde_json_canonicalizer::to_string(left).unwrap_or_default();
        let right = serde_json_canonicalizer::to_string(right).unwrap_or_default();
        left.cmp(&right)
    });
    let semantics = serde_json::json!({"units": document.units, "records": records});
    serde_json_canonicalizer::to_vec(&semantics)
        .map(|bytes| sha256(&bytes))
        .map_err(|error| MantraError::Serialization(error.to_string()))
}

/// Compiles CSV bytes with a pre-validated, standalone binding artifact. All row-level
/// failures are returned as a failed report with no partial event document.
pub fn bind_csv(profile: &DataBindingProfile, source: &[u8]) -> DataBindingOutcome {
    let source_hash = sha256(source);
    let profile_hash = match profile_hash(profile) {
        Ok(hash) => hash,
        Err(error) => return failed_outcome(String::new(), source_hash, 0, error),
    };
    if let Err(error) = profile.validate() {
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
        UNSUPPORTED_SEMANTIC_COLUMNS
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
    for name in profile.columns.names() {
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
    let mut derivations: BTreeMap<usize, Vec<String>> = BTreeMap::new();
    let mut source_count = 0usize;
    let mut conversion_counts = [0usize; 4];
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
        let compiled = (|| -> Result<Vec<CompiledRowEvent>> {
            let subject = value_at(&record, &indices, &profile.columns.id)?.trim();
            if subject.is_empty() {
                return Err(MantraError::Validation("ID cannot be empty".into()));
            }
            let time = parse_number(
                value_at(&record, &indices, &profile.columns.time)?,
                "TIME",
                true,
            )?
            .expect("required value");
            if time < 0.0 {
                return Err(MantraError::Validation("TIME cannot be negative".into()));
            }
            let time = profile.units.time.apply(time, "TIME")?;
            conversion_counts[0] += 1;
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
            let mut output = Vec::new();
            match class {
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
                    let event = if !reason.is_empty() {
                        let value = dv
                            .map(|value| profile.units.concentration.apply(value, "DV"))
                            .transpose()?;
                        conversion_counts[2] += usize::from(value.is_some());
                        EventKind::ExcludedObservation {
                            value,
                            reason: reason.into(),
                        }
                    } else if cens {
                        let lloq = parse_number(
                            optional_value(&record, &indices, &profile.columns.lloq)?,
                            "LLOQ",
                            true,
                        )?
                        .expect("required value");
                        let lloq = profile.units.concentration.apply(lloq, "LLOQ")?;
                        conversion_counts[2] += 1;
                        EventKind::CensoredObservation { lloq }
                    } else if mdv {
                        EventKind::MissingObservation
                    } else {
                        let value = dv.ok_or_else(|| MantraError::Validation("observation row has no DV and is not marked missing, censored, or excluded".into()))?;
                        let value = profile.units.concentration.apply(value, "DV")?;
                        conversion_counts[2] += 1;
                        EventKind::Observation { value }
                    };
                    let order = order.or_else(|| profile.event_priorities.for_event(&event));
                    output.push((event, time, order, None));
                }
                BindingRowClass::Dose => {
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
                    if amount.is_some_and(|value| value <= 0.0) {
                        return Err(MantraError::Validation("AMT must be positive".into()));
                    }
                    let amount = amount
                        .map(|value| profile.units.amount.apply(value, "AMT"))
                        .transpose()?;
                    conversion_counts[1] += usize::from(amount.is_some());
                    let rate = parse_number(
                        optional_value(&record, &indices, &profile.columns.rate)?,
                        "RATE",
                        false,
                    )?;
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
                    if is_infusion_route && rate.is_none() && duration.is_none() {
                        output.push((
                            EventKind::Dose {
                                administration,
                                amount,
                                rate: None,
                                duration: None,
                                lag: None,
                                bioavailability: None,
                            },
                            time,
                            order.or(profile.event_priorities.infusion_start),
                            Some("missing dose fields are resolved by the scientific model".into()),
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
                            },
                            time,
                            order.or(profile.event_priorities.infusion_start),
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
                            },
                            BindingRoute::Extravascular => EventKind::Dose {
                                administration: DoseAdministration::Extravascular,
                                amount,
                                rate: None,
                                duration: None,
                                lag: None,
                                bioavailability: None,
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
            Ok(output)
        })();
        let compiled = match compiled {
            Ok(compiled) => compiled,
            Err(error) => {
                return failed_outcome(
                    profile_hash,
                    source_hash,
                    source_count,
                    format!("data row {source_row}: {error}"),
                )
            }
        };
        let subject = match value_at(&record, &indices, &profile.columns.id) {
            Ok(subject) => SubjectId(subject.trim().into()),
            Err(error) => return failed_outcome(profile_hash, source_hash, source_count, error),
        };
        for (event, time, order, _) in compiled {
            records.push(EventRecord {
                subject: subject.clone(),
                time,
                order,
                source_row,
                event,
            });
        }
    }

    let population = match compile_events(&records) {
        Ok(population) => population,
        Err(error) => return failed_outcome(profile_hash, source_hash, source_count, error),
    };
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
        records,
    };
    let mut state_counts = BTreeMap::new();
    let mut lineage: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
    for (index, record) in document.records.iter().enumerate() {
        *state_counts
            .entry(event_state(&record.event).into())
            .or_insert(0) += 1;
        lineage.entry(record.source_row).or_default().push(index);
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
    .map(
        |(quantity, conversion, values_converted)| ConversionSummary {
            quantity: quantity.into(),
            source_unit: conversion.source_unit.clone(),
            canonical_unit: conversion.canonical_unit.clone(),
            factor: conversion.factor,
            values_converted,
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
        },
    }
}

/// Parses a strict JSON binding artifact and always returns a report, including when the
/// profile itself is malformed.
pub fn bind_csv_profile_bytes(profile: &[u8], source: &[u8]) -> DataBindingOutcome {
    match serde_json::from_slice::<DataBindingProfile>(profile) {
        Ok(parsed) => {
            let mut outcome = bind_csv(&parsed, source);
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
        let inconsistent = br#"{"schema_version":"mantra.events/v1alpha4","records":[
            {"subject":"s1","time":0.0,"order":0,"source_row":0,"kind":"dose","administration":"iv","amount":100.0,"rate":40.0,"duration":2.0}
        ]}"#;
        assert!(load_event_document(inconsistent)
            .unwrap_err()
            .to_string()
            .contains("inconsistent dose amount/rate/duration"));
        let legacy_current = br#"{"schema_version":"mantra.events/v1alpha4","records":[
            {"subject":"s1","time":0.0,"order":0,"source_row":0,"kind":"infusion_start","rate":10.0}
        ]}"#;
        assert!(load_event_document(legacy_current)
            .unwrap_err()
            .to_string()
            .contains("unified dose event"));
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
        profile.units.time.source_unit = "half-hour".into();
        profile.units.amount.factor = 1000.0;
        profile.units.amount.source_unit = "g".into();
        profile.units.rate.factor = 2000.0;
        profile.units.rate.source_unit = "g/half-hour".into();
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
        overflowing_profile.units.amount.factor = f64::MAX;
        let overflowing = b"ID,TIME,EVID,AMT,DV,MDV,CENS,LLOQ,ORDER\n\
s1,0,1,2,,0,0,,0\n";
        let outcome = bind_csv(&overflowing_profile, overflowing);
        assert_eq!(outcome.report.status, BindingReportStatus::Failed);
        assert!(outcome.report.diagnostics[0]
            .message
            .contains("nonfinite value"));
    }
}
