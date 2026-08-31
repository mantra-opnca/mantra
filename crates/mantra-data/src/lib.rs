//! Canonical long-form event representation and deterministic compilation.

use mantra_types::{MantraError, Result, SubjectId};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

pub const EVENTS_SCHEMA: &str = "mantra.events/v1alpha2";
pub const LEGACY_EVENTS_SCHEMA: &str = "mantra.events/v1alpha1";

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum EventKind {
    BolusDose { amount: f64 },
    OralDose { amount: f64 },
    InfusionStart { rate: f64 },
    InfusionStop { rate: f64 },
    Observation { value: f64 },
    CensoredObservation { lloq: f64 },
    MissingObservation,
}

impl EventKind {
    fn validate(&self) -> Result<()> {
        match self {
            Self::BolusDose { amount } | Self::OralDose { amount }
                if !amount.is_finite() || *amount <= 0.0 =>
            {
                Err(MantraError::Validation(
                    "dose amount must be positive and finite".into(),
                ))
            }
            Self::InfusionStart { rate } | Self::InfusionStop { rate }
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
            _ => Ok(()),
        }
    }

    fn is_observation(&self) -> bool {
        matches!(
            self,
            Self::Observation { .. } | Self::CensoredObservation { .. } | Self::MissingObservation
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
            "bolus_dose" | "oral_dose" => Some("amount"),
            "infusion_start" | "infusion_stop" => Some("rate"),
            "observation" => Some("value"),
            "censored_observation" => Some("lloq"),
            "missing_observation" => None,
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
            ) || payload == Some(key.as_str());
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
    pub records: Vec<EventRecord>,
}

impl CanonicalEventDocument {
    pub fn validate_version(&self) -> Result<()> {
        if self.schema_version != EVENTS_SCHEMA {
            return Err(MantraError::Validation(format!(
                "unsupported events schema version {}",
                self.schema_version
            )));
        }
        Ok(())
    }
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

/// Loads the current self-versioned event document or deterministically wraps the
/// legacy v1alpha1 bare-array representation without changing record order.
pub fn load_event_document(bytes: &[u8]) -> Result<EventLoadResult> {
    let value: serde_json::Value = serde_json::from_slice(bytes)
        .map_err(|error| MantraError::Serialization(error.to_string()))?;
    match value {
        serde_json::Value::Array(_) => {
            let records: Vec<EventRecord> = serde_json::from_value(value)
                .map_err(|error| MantraError::Serialization(error.to_string()))?;
            Ok(EventLoadResult {
                document: CanonicalEventDocument {
                    schema_version: EVENTS_SCHEMA.into(),
                    records,
                },
                migration: EventMigrationProvenance {
                    source_version: LEGACY_EVENTS_SCHEMA.into(),
                    target_version: EVENTS_SCHEMA.into(),
                    applied_steps: vec!["wrap_bare_record_array".into()],
                },
            })
        }
        serde_json::Value::Object(_) => {
            let document: CanonicalEventDocument = serde_json::from_value(value)
                .map_err(|error| MantraError::Serialization(error.to_string()))?;
            document.validate_version()?;
            Ok(EventLoadResult {
                migration: EventMigrationProvenance {
                    source_version: EVENTS_SCHEMA.into(),
                    target_version: EVENTS_SCHEMA.into(),
                    applied_steps: Vec::new(),
                },
                document,
            })
        }
        _ => Err(MantraError::Serialization(
            "event document must be a v1alpha2 object or v1alpha1 array".into(),
        )),
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct SubjectEvents {
    pub subject: SubjectId,
    pub events: Vec<EventRecord>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct SegmentedPopulation {
    pub subjects: Vec<SubjectEvents>,
    pub total_records: usize,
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
            EventKind::InfusionStart { rate: 0.0 },
            EventKind::InfusionStop { rate: -1.0 },
        ] {
            let error = compile_events(&[event(0.0, None, 0, kind)])
                .unwrap_err()
                .to_string();
            assert!(error.contains("infusion rate must be positive and finite"));
        }
    }

    #[test]
    fn migrates_v1alpha1_without_dropping_merging_or_reordering() {
        let bytes = include_bytes!("../../../fixtures/one_compartment_oral.events.v1alpha1.json");
        let source: Vec<EventRecord> = serde_json::from_slice(bytes).unwrap();
        let loaded = load_event_document(bytes).unwrap();
        assert_eq!(loaded.document.records, source);
        assert_eq!(loaded.document.records.len(), source.len());
        assert_eq!(loaded.migration.source_version, LEGACY_EVENTS_SCHEMA);
        assert_eq!(loaded.migration.target_version, EVENTS_SCHEMA);
        assert_eq!(loaded.migration.applied_steps, ["wrap_bare_record_array"]);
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
}
