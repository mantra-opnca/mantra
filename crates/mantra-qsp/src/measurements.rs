//! `mantra.qsp-measurements/v1alpha1`: what was measured in a protocol's experiments, one row per
//! record, in one of four record states (issue #329, `docs/qsp.md`).

use crate::protocol::{nonblank, QspProtocol};
use mantra_data::CensoringDirection;
use mantra_types::{MantraError, Result};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

pub const MEASUREMENTS_SCHEMA: &str = "mantra.qsp-measurements/v1alpha1";

/// The replicate label a row with none is given.
pub const DEFAULT_REPLICATE: &str = "1";

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct QspMeasurements {
    pub schema_version: String,
    /// The protocol these rows were measured under, by its id.
    pub protocol: String,
    pub rows: Vec<MeasurementRow>,
}

/// One measured record.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct MeasurementRow {
    pub experiment: String,
    /// The independent replicate of the experiment the record belongs to. Each replicate is its
    /// own system, its own subject; absent, replicate `1`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub replicate: Option<String>,
    pub endpoint: String,
    pub time: f64,
    /// Needed where a record shares its time with a state action.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub order: Option<i32>,
    /// This record's weight under `WeightedResidualCost`, in place of its experiment and
    /// endpoint's. Never read by `DeterministicMechanisticLikelihood`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub weight: Option<f64>,
    pub record: MeasuredRecord,
}

/// A measured record's state. Observed, censored, missing and excluded are distinct and stay so.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum MeasuredRecord {
    Observation {
        value: f64,
    },
    /// Known only to lie beyond a limit.
    CensoredObservation {
        #[serde(default, skip_serializing_if = "CensoringDirection::is_left")]
        direction: CensoringDirection,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        lloq: Option<f64>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        uloq: Option<f64>,
    },
    /// Scheduled and not taken: carried, never scored.
    MissingObservation,
    /// Taken and set aside for a stated reason: carried, never scored.
    ExcludedObservation {
        #[serde(default, skip_serializing_if = "Option::is_none")]
        value: Option<f64>,
        reason: String,
    },
}

impl MeasuredRecord {
    pub fn state(&self) -> &'static str {
        match self {
            Self::Observation { .. } => "observed",
            Self::CensoredObservation { .. } => "censored",
            Self::MissingObservation => "missing",
            Self::ExcludedObservation { .. } => "excluded",
        }
    }
}

impl MeasurementRow {
    pub fn replicate(&self) -> &str {
        self.replicate.as_deref().unwrap_or(DEFAULT_REPLICATE)
    }
}

impl QspMeasurements {
    /// Self-checks against the protocol, needing no model: schema, the protocol's id, known
    /// experiments, labels, finite times and weights.
    pub fn validate(&self, protocol: &QspProtocol) -> Result<()> {
        if self.schema_version != MEASUREMENTS_SCHEMA {
            return Err(MantraError::Validation(format!(
                "unsupported QSP measurements schema {} (expected {MEASUREMENTS_SCHEMA})",
                self.schema_version
            )));
        }
        if self.protocol != protocol.id {
            return Err(MantraError::Validation(format!(
                "the measurements were taken under protocol {}, not {}",
                self.protocol, protocol.id
            )));
        }
        for (index, row) in self.rows.iter().enumerate() {
            let at = format!("measurement row {index}");
            if protocol.experiment(&row.experiment).is_none() {
                return Err(MantraError::Validation(format!(
                    "{at} names experiment {}, which the protocol does not declare",
                    row.experiment
                )));
            }
            if let Some(replicate) = &row.replicate {
                nonblank(replicate, &format!("{at}'s replicate"))?;
                if replicate.contains('#') {
                    return Err(MantraError::Validation(format!(
                        "{at}'s replicate {replicate} contains `#`, which joins an experiment \
                         and a replicate into a subject id"
                    )));
                }
            }
            nonblank(&row.endpoint, &format!("{at}'s endpoint"))?;
            if !row.time.is_finite() {
                return Err(MantraError::Validation(format!(
                    "{at} is at a non-finite time"
                )));
            }
            if row
                .weight
                .is_some_and(|weight| !weight.is_finite() || weight <= 0.0)
            {
                return Err(MantraError::Validation(format!(
                    "{at}'s weight must be positive and finite"
                )));
            }
        }
        Ok(())
    }
}
