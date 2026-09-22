//! Declared, typed per-subject values carried by events (issues #52, #60 and #206).
//!
//! A value that can change over a subject's record is never an implicit "value of some column at
//! event time". It is either a declared event series, whose records mark occurrences or value
//! changes, a declared dose tag attached to dose records, or a declared summary statistic attached
//! to an aggregate observation. Value types, admissible levels, numeric units and bounds, and
//! missingness are all declared once in the event document header; records are validated against
//! those declarations and nothing is inferred from source coding.

use mantra_types::{MantraError, Result};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use std::collections::BTreeSet;

/// The value carried by each record of a declared event series.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(tag = "type", rename_all = "snake_case", deny_unknown_fields)]
pub enum DeclaredValueType {
    /// The record's occurrence is the information; it carries no value.
    Marker,
    /// A value from a declared, finite set of levels.
    Categorical { levels: Vec<String> },
    /// A finite number in a declared canonical unit, optionally restricted to a closed interval.
    /// A value outside the declared bounds is an error, never clamped.
    Numeric {
        unit: String,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        lower: Option<f64>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        upper: Option<f64>,
    },
}

/// How a missing value is represented. There is no default: a declaration must say whether
/// missingness is impossible or which explicit missing states records may carry.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(tag = "policy", rename_all = "snake_case", deny_unknown_fields)]
pub enum MissingnessDeclaration {
    Forbidden,
    ExplicitStates { states: Vec<String> },
}

impl MissingnessDeclaration {
    fn validate(&self, context: &str) -> Result<()> {
        if let Self::ExplicitStates { states } = self {
            validate_labels(states, &format!("{context} missing states"))?;
        }
        Ok(())
    }

    fn admits(&self, state: &str) -> bool {
        match self {
            Self::Forbidden => false,
            Self::ExplicitStates { states } => states.iter().any(|candidate| candidate == state),
        }
    }

    pub fn allows_missing(&self) -> bool {
        matches!(self, Self::ExplicitStates { .. })
    }
}

/// A declared event series. This is the event-series substrate for time-varying per-subject
/// values: in this landing only occasion rules consume series, and model expressions cannot
/// reference series values (issue #60).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct SeriesDeclaration {
    pub id: String,
    pub value: DeclaredValueType,
    pub missingness: MissingnessDeclaration,
}

/// A declared categorical dose attribute such as a formulation. Every dose record must carry
/// every declared tag, either as a declared level or as an explicit declared missing state.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct DoseTagDeclaration {
    pub id: String,
    pub levels: Vec<String>,
    pub missingness: MissingnessDeclaration,
}

/// A declared summary statistic reported by aggregate observations (issue #206): the further
/// numbers an MBMA-style record carries about the underlying sample it summarizes — the sample
/// size `n`, a reported SD or SE, a count of underlying observations below a reporting threshold,
/// that threshold, an IQR bound. The model package may only ever *name* one of these; the value
/// itself is data and lives here, which is what keeps a dataset-bound quantity out of the model
/// artifact.
///
/// `value` must be [`DeclaredValueType::Numeric`]: a summary statistic enters likelihood
/// expressions as a number, so a marker or categorical declaration is rejected rather than
/// silently unusable.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct SummaryStatisticDeclaration {
    pub id: String,
    pub value: DeclaredValueType,
    pub missingness: MissingnessDeclaration,
}

/// A summary statistic's value on an aggregate record: a number, or an explicit declared missing
/// state (a study that reports a mean but no SD says so, rather than omitting the key).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(untagged)]
pub enum SummaryStatisticValue {
    Number(f64),
    Missing { missing: String },
}

impl SummaryStatisticValue {
    /// The number this statistic carries, or `None` when it is an explicit declared missing state.
    pub fn number(&self) -> Option<f64> {
        match self {
            Self::Number(value) => Some(*value),
            Self::Missing { .. } => None,
        }
    }
}

/// The declarations an event document carries alongside its records.
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct EventDeclarations {
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub series: Vec<SeriesDeclaration>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub dose_tags: Vec<DoseTagDeclaration>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub summary_statistics: Vec<SummaryStatisticDeclaration>,
}

/// A series record's value as written on the wire: a level (string) or a number.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(untagged)]
pub enum SeriesValue {
    Number(f64),
    Level(String),
}

/// A dose tag's value: a declared level, or an explicit declared missing state.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(untagged)]
pub enum DoseTagValue {
    Level(String),
    Missing { missing: String },
}

impl DoseTagValue {
    /// The key a grouping rule compares: the level, or the declared missing state marked so it can
    /// never collide with a level of the same spelling.
    pub fn key(&self) -> String {
        match self {
            Self::Level(level) => format!("level:{level}"),
            Self::Missing { missing } => format!("missing:{missing}"),
        }
    }
}

/// The shared checks a [`DeclaredValueType::Numeric`] declaration must pass, wherever it appears:
/// a nonempty canonical unit and finite, correctly ordered bounds.
fn validate_numeric_declaration(
    unit: &str,
    lower: Option<f64>,
    upper: Option<f64>,
    context: &str,
) -> Result<()> {
    if unit.trim().is_empty() {
        return Err(MantraError::Validation(format!(
            "{context} numeric unit cannot be empty"
        )));
    }
    for bound in [lower, upper].into_iter().flatten() {
        if !bound.is_finite() {
            return Err(MantraError::Validation(format!(
                "{context} numeric bounds must be finite"
            )));
        }
    }
    if let (Some(lower), Some(upper)) = (lower, upper) {
        if lower >= upper {
            return Err(MantraError::Validation(format!(
                "{context} numeric lower bound must be below its upper bound"
            )));
        }
    }
    Ok(())
}

fn validate_labels(labels: &[String], context: &str) -> Result<()> {
    if labels.is_empty() {
        return Err(MantraError::Validation(format!(
            "{context} cannot be empty"
        )));
    }
    let mut seen = BTreeSet::new();
    for label in labels {
        if label.trim().is_empty() {
            return Err(MantraError::Validation(format!(
                "{context} cannot contain an empty label"
            )));
        }
        if !seen.insert(label.as_str()) {
            return Err(MantraError::Validation(format!(
                "{context} contain duplicate label '{label}'"
            )));
        }
    }
    Ok(())
}

impl EventDeclarations {
    pub fn is_empty(&self) -> bool {
        self.series.is_empty() && self.dose_tags.is_empty() && self.summary_statistics.is_empty()
    }

    pub fn series(&self, id: &str) -> Option<&SeriesDeclaration> {
        self.series.iter().find(|declaration| declaration.id == id)
    }

    pub fn dose_tag(&self, id: &str) -> Option<&DoseTagDeclaration> {
        self.dose_tags
            .iter()
            .find(|declaration| declaration.id == id)
    }

    pub fn summary_statistic(&self, id: &str) -> Option<&SummaryStatisticDeclaration> {
        self.summary_statistics
            .iter()
            .find(|declaration| declaration.id == id)
    }

    pub fn validate(&self) -> Result<()> {
        let mut ids = BTreeSet::new();
        for declaration in &self.series {
            if declaration.id.trim().is_empty() || !ids.insert(declaration.id.as_str()) {
                return Err(MantraError::Validation(format!(
                    "series id '{}' must be nonempty and unique",
                    declaration.id
                )));
            }
            let context = format!("series '{}'", declaration.id);
            match &declaration.value {
                DeclaredValueType::Marker => {
                    if declaration.missingness != MissingnessDeclaration::Forbidden {
                        return Err(MantraError::Validation(format!(
                            "{context} is a marker series and carries no value, so its missingness must be forbidden"
                        )));
                    }
                }
                DeclaredValueType::Categorical { levels } => {
                    validate_labels(levels, &format!("{context} levels"))?;
                }
                DeclaredValueType::Numeric { unit, lower, upper } => {
                    validate_numeric_declaration(unit, *lower, *upper, &context)?;
                }
            }
            declaration.missingness.validate(&context)?;
            if let (
                DeclaredValueType::Categorical { levels },
                MissingnessDeclaration::ExplicitStates { states },
            ) = (&declaration.value, &declaration.missingness)
            {
                if let Some(state) = states.iter().find(|state| levels.contains(state)) {
                    return Err(MantraError::Validation(format!(
                        "{context} missing state '{state}' collides with a declared level"
                    )));
                }
            }
        }
        let mut tag_ids = BTreeSet::new();
        for declaration in &self.dose_tags {
            if declaration.id.trim().is_empty() || !tag_ids.insert(declaration.id.as_str()) {
                return Err(MantraError::Validation(format!(
                    "dose tag id '{}' must be nonempty and unique",
                    declaration.id
                )));
            }
            let context = format!("dose tag '{}'", declaration.id);
            validate_labels(&declaration.levels, &format!("{context} levels"))?;
            declaration.missingness.validate(&context)?;
            if let MissingnessDeclaration::ExplicitStates { states } = &declaration.missingness {
                if let Some(state) = states
                    .iter()
                    .find(|state| declaration.levels.contains(state))
                {
                    return Err(MantraError::Validation(format!(
                        "{context} missing state '{state}' collides with a declared level"
                    )));
                }
            }
        }
        let mut statistic_ids = BTreeSet::new();
        for declaration in &self.summary_statistics {
            if declaration.id.trim().is_empty() || !statistic_ids.insert(declaration.id.as_str()) {
                return Err(MantraError::Validation(format!(
                    "summary statistic id '{}' must be nonempty and unique",
                    declaration.id
                )));
            }
            let context = format!("summary statistic '{}'", declaration.id);
            match &declaration.value {
                DeclaredValueType::Numeric { unit, lower, upper } => {
                    validate_numeric_declaration(unit, *lower, *upper, &context)?;
                }
                DeclaredValueType::Marker | DeclaredValueType::Categorical { .. } => {
                    return Err(MantraError::Validation(format!(
                        "{context} must be numeric: a summary statistic is read as a number by \
likelihood expressions, so a marker or categorical declaration has no meaning here"
                    )))
                }
            }
            declaration.missingness.validate(&context)?;
        }
        Ok(())
    }

    /// Validates an aggregate observation's statistics: exactly the declared ones, each a number
    /// inside its declared bounds or an explicit declared missing state. Absence is never read as
    /// missing, matching [`Self::validate_dose_tags`].
    pub fn validate_summary_statistics(
        &self,
        statistics: &std::collections::BTreeMap<String, SummaryStatisticValue>,
    ) -> Result<()> {
        for key in statistics.keys() {
            if self.summary_statistic(key).is_none() {
                return Err(MantraError::Validation(format!(
                    "aggregate observation carries undeclared summary statistic '{key}'"
                )));
            }
        }
        for declaration in &self.summary_statistics {
            let context = format!("summary statistic '{}'", declaration.id);
            match statistics.get(&declaration.id) {
                None => {
                    return Err(MantraError::Validation(format!(
                        "aggregate observation lacks declared {context}; absence is never read as \
missing, so supply a value or an explicit missing state"
                    )))
                }
                Some(SummaryStatisticValue::Missing { missing }) => {
                    if !declaration.missingness.admits(missing) {
                        return Err(MantraError::Validation(format!(
                            "{context} has undeclared missing state '{missing}'"
                        )));
                    }
                }
                Some(SummaryStatisticValue::Number(value)) => {
                    let DeclaredValueType::Numeric { lower, upper, .. } = &declaration.value else {
                        // `validate` rejects a non-numeric summary statistic declaration outright.
                        return Err(MantraError::Validation(format!("{context} is not numeric")));
                    };
                    if !value.is_finite() {
                        return Err(MantraError::Validation(format!(
                            "{context} value must be finite"
                        )));
                    }
                    if lower.is_some_and(|lower| *value < lower)
                        || upper.is_some_and(|upper| *value > upper)
                    {
                        return Err(MantraError::Validation(format!(
                            "{context} value {value} lies outside its declared bounds"
                        )));
                    }
                }
            }
        }
        Ok(())
    }

    /// Validates one series record's payload against its declaration.
    pub fn validate_series_record(
        &self,
        series: &str,
        value: Option<&SeriesValue>,
        missing: Option<&str>,
    ) -> Result<()> {
        let declaration = self.series(series).ok_or_else(|| {
            MantraError::Validation(format!(
                "series event references undeclared series '{series}'"
            ))
        })?;
        let context = format!("series '{series}' event");
        match (&declaration.value, value, missing) {
            (_, Some(_), Some(_)) => Err(MantraError::Validation(format!(
                "{context} cannot carry both a value and a missing state"
            ))),
            (DeclaredValueType::Marker, None, None) => Ok(()),
            (DeclaredValueType::Marker, _, _) => Err(MantraError::Validation(format!(
                "{context} is a marker and cannot carry a value or missing state"
            ))),
            (_, None, None) => Err(MantraError::Validation(format!(
                "{context} requires a value or an explicit declared missing state"
            ))),
            (_, None, Some(state)) => {
                if declaration.missingness.admits(state) {
                    Ok(())
                } else {
                    Err(MantraError::Validation(format!(
                        "{context} has undeclared missing state '{state}'"
                    )))
                }
            }
            (DeclaredValueType::Categorical { levels }, Some(SeriesValue::Level(level)), None) => {
                if levels.contains(level) {
                    Ok(())
                } else {
                    Err(MantraError::Validation(format!(
                        "{context} has undeclared level '{level}'"
                    )))
                }
            }
            (
                DeclaredValueType::Numeric { lower, upper, .. },
                Some(SeriesValue::Number(x)),
                None,
            ) => {
                if !x.is_finite() {
                    return Err(MantraError::Validation(format!(
                        "{context} numeric value must be finite"
                    )));
                }
                if lower.is_some_and(|lower| *x < lower) || upper.is_some_and(|upper| *x > upper) {
                    return Err(MantraError::Validation(format!(
                        "{context} value {x} lies outside its declared bounds"
                    )));
                }
                Ok(())
            }
            (DeclaredValueType::Categorical { .. }, Some(SeriesValue::Number(_)), None) => {
                Err(MantraError::Validation(format!(
                    "{context} is categorical and requires a string level"
                )))
            }
            (DeclaredValueType::Numeric { .. }, Some(SeriesValue::Level(_)), None) => Err(
                MantraError::Validation(format!("{context} is numeric and requires a number")),
            ),
        }
    }

    /// Validates a dose record's tags: exactly the declared tags, each a declared level or a
    /// declared missing state.
    pub fn validate_dose_tags(
        &self,
        tags: &std::collections::BTreeMap<String, DoseTagValue>,
    ) -> Result<()> {
        for key in tags.keys() {
            if self.dose_tag(key).is_none() {
                return Err(MantraError::Validation(format!(
                    "dose carries undeclared tag '{key}'"
                )));
            }
        }
        for declaration in &self.dose_tags {
            match tags.get(&declaration.id) {
                None => {
                    return Err(MantraError::Validation(format!(
                        "dose lacks declared tag '{}'; absence is never read as missing, so supply a level or an explicit missing state",
                        declaration.id
                    )))
                }
                Some(DoseTagValue::Level(level)) if !declaration.levels.contains(level) => {
                    return Err(MantraError::Validation(format!(
                        "dose tag '{}' has undeclared level '{level}'",
                        declaration.id
                    )))
                }
                Some(DoseTagValue::Missing { missing })
                    if !declaration.missingness.admits(missing) =>
                {
                    return Err(MantraError::Validation(format!(
                        "dose tag '{}' has undeclared missing state '{missing}'",
                        declaration.id
                    )))
                }
                Some(_) => {}
            }
        }
        Ok(())
    }
}
