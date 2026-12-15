//! Declared, typed per-subject values carried by events (issues #52, #60 and #206).
//!
//! A per-subject value is never an implicit "value of some column at event time". A value that
//! can change over a subject's record is a declared event series, whose records mark occurrences
//! or value changes; a value that cannot change is a declared covariate, resolved by exactly one
//! record per subject (issue #60, Stage 1). A dose tag is attached to dose records, and a summary
//! statistic is attached to an aggregate observation, and a record value to an observation-class
//! record (issue #329). Value types, admissible levels, numeric
//! units and bounds, and missingness are all declared once in the event document header; records
//! are validated against those declarations and nothing is inferred from source coding.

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
    Categorical {
        /// The admissible levels: nonempty, unique, nonblank labels.
        levels: Vec<String>,
    },
    /// A finite number in a declared canonical unit, optionally restricted to a closed interval.
    /// A value outside the declared bounds is an error, never clamped.
    Numeric {
        /// The canonical UCUM unit the values are carried in.
        unit: String,
        /// The inclusive lower bound, finite and below `upper`. Absent, no lower bound.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        lower: Option<f64>,
        /// The inclusive upper bound, finite and above `lower`. Absent, no upper bound.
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
    ExplicitStates {
        /// The missing states a record may carry in place of a value: nonempty, unique, nonblank
        /// labels.
        states: Vec<String>,
    },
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
/// values (issue #52): occasion rules consume series, and — for a genuinely time-invariant value
/// — see [`CovariateDeclaration`] instead. A series backing a `covariate` expression read is
/// resolved between its own declared occurrences per whatever imputation method the *model*
/// declares (`mantra_model::ScientificModel::covariates`, issue #60, Stage 2/3) — never a property
/// of this declaration: how to interpolate a time-varying value is a modeling assumption, not a
/// fact about what was measured, so it lives with the model, not the data (see
/// `docs/model-ir.md`'s covariate section).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct SeriesDeclaration {
    /// The series' id, nonempty and unique among the document's series; an occasion rule, a
    /// clock anchor or a model's covariate read names the series by it.
    pub id: String,
    pub value: DeclaredValueType,
    pub missingness: MissingnessDeclaration,
}

/// A declared categorical dose attribute such as a formulation. Every dose record must carry
/// every declared tag, either as a declared level or as an explicit declared missing state.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct DoseTagDeclaration {
    /// The tag's id, nonempty and unique among the document's dose tags; an occasion rule's
    /// `tag_change` and a dose clock anchor's `tag` name it.
    pub id: String,
    /// The tag's admissible levels: nonempty, unique, nonblank labels.
    pub levels: Vec<String>,
    pub missingness: MissingnessDeclaration,
}

/// A declared time-invariant covariate (issue #60, Stage 1): a per-subject value declared once,
/// never read as "whatever column happens to sit at an event time". Exactly one
/// [`EventKind::CovariateValue`](crate::EventKind::CovariateValue) record per subject supplies
/// it (or an explicit declared missing state, when `missingness` admits one) — never zero,
/// never more than one.
///
/// `value` is [`DeclaredValueType::Numeric`] (read by a `covariate` expression leaf as a number)
/// or [`DeclaredValueType::Categorical`] (read by a `categorical_select`/`categorical_condition`
/// expression, issue #187 Stage 3, resolved by substitution rather than as a runtime leaf).
/// `Marker` is rejected: a time-invariant marker is a contradiction, and meaningful marker
/// semantics reduce to missing-covariate branching, which this project has not built (issue
/// #187's Stage 3 comment) — rejected rather than accepted-but-unusable, matching
/// [`SummaryStatisticDeclaration`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct CovariateDeclaration {
    /// The covariate's id, nonempty and unique among the document's covariates; a model's
    /// `covariate` or categorical leaf names it.
    pub id: String,
    pub value: DeclaredValueType,
    pub missingness: MissingnessDeclaration,
}

/// A declared covariate measured with error (issue #212, Stage 2): a covariate process the model
/// describes by a trajectory, each of whose
/// [`EventKind::CovariateMeasurement`](crate::EventKind::CovariateMeasurement) records is one
/// observation of it (or an explicit declared missing state for a scheduled measurement). It is
/// never read as known data: the same id may not also be a series, a covariate or a summary
/// statistic, and a model that reads it through a `covariate` leaf is refused by name. `value`
/// must be [`DeclaredValueType::Numeric`]: the issue's measurement model is Gaussian on an
/// identity or log scale.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct MeasuredCovariateDeclaration {
    /// The measured covariate's id, nonempty and unique, and never also a series, covariate or
    /// summary-statistic id; a model's FREM `trajectories` entry names it.
    pub id: String,
    pub value: DeclaredValueType,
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
    /// Declared time-invariant covariates (issue #60, Stage 1).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub covariates: Vec<CovariateDeclaration>,
    /// Declared covariates measured with error (issue #212, Stage 2).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub measured_covariates: Vec<MeasuredCovariateDeclaration>,
    /// Declared per-record values of observation-class records (issue #329).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub record_values: Vec<RecordValueDeclaration>,
}

/// A declared value each observation-class record carries beside its observation (issue #329):
/// the known standard deviation of its measurement, a per-record assay scale, anything a
/// likelihood reads of the record that is neither its value nor its censoring limits. The model
/// package only names one (`record_value`, `has_record_value`); the number is data and lives on
/// the record, so a dataset-bound quantity stays out of the model artifact (the rule #206 set for
/// summary statistics).
///
/// It applies to the observed, censored, missing and excluded records of `endpoints` (every
/// endpoint where the list is empty), and every such record carries it, as a number or an
/// explicit declared missing state: absence is never read as missing. An aggregate record's
/// further values are its summary statistics, never record values. `value` must be
/// [`DeclaredValueType::Numeric`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct RecordValueDeclaration {
    /// The value's id, nonempty, unique, and never also a series, covariate, summary-statistic or
    /// measured-covariate id; a model's `record_value` leaf names it.
    pub id: String,
    pub value: DeclaredValueType,
    pub missingness: MissingnessDeclaration,
    /// The endpoints whose records carry it; empty, every observation-class record. A record of
    /// another endpoint may not carry it.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub endpoints: Vec<String>,
}

impl RecordValueDeclaration {
    /// Whether a record of `endpoint` (none where the record names no endpoint) carries it.
    pub fn applies_to(&self, endpoint: Option<&str>) -> bool {
        self.endpoints.is_empty()
            || endpoint.is_some_and(|endpoint| self.endpoints.iter().any(|e| e == endpoint))
    }
}

/// A record value as written on a record: a number, or an explicit declared missing state.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(untagged)]
pub enum RecordValue {
    Number(f64),
    Missing { missing: String },
}

impl RecordValue {
    /// The number the record carries, or `None` for an explicit declared missing state.
    pub fn number(&self) -> Option<f64> {
        match self {
            Self::Number(value) => Some(*value),
            Self::Missing { .. } => None,
        }
    }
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
    // The unit is a UCUM code the unit engine reads, so the model/data boundary can compare it
    // with what a model declares for the value, whatever either spells it.
    mantra_types::units::engine()
        .signature(unit)
        .map_err(|e| MantraError::Validation(format!("{context} numeric unit: {e}")))?;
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
        self.series.is_empty()
            && self.dose_tags.is_empty()
            && self.summary_statistics.is_empty()
            && self.covariates.is_empty()
            && self.measured_covariates.is_empty()
            && self.record_values.is_empty()
    }

    pub fn record_value(&self, id: &str) -> Option<&RecordValueDeclaration> {
        self.record_values
            .iter()
            .find(|declaration| declaration.id == id)
    }

    pub fn measured_covariate(&self, id: &str) -> Option<&MeasuredCovariateDeclaration> {
        self.measured_covariates
            .iter()
            .find(|declaration| declaration.id == id)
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

    pub fn covariate(&self, id: &str) -> Option<&CovariateDeclaration> {
        self.covariates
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
        let mut covariate_ids = BTreeSet::new();
        for declaration in &self.covariates {
            if declaration.id.trim().is_empty() || !covariate_ids.insert(declaration.id.as_str()) {
                return Err(MantraError::Validation(format!(
                    "covariate id '{}' must be nonempty and unique",
                    declaration.id
                )));
            }
            let context = format!("covariate '{}'", declaration.id);
            match &declaration.value {
                DeclaredValueType::Numeric { unit, lower, upper } => {
                    validate_numeric_declaration(unit, *lower, *upper, &context)?;
                }
                DeclaredValueType::Categorical { levels } => {
                    validate_labels(levels, &format!("{context} levels"))?;
                }
                DeclaredValueType::Marker => {
                    return Err(MantraError::Validation(format!(
                        "{context} must be numeric or categorical: a marker covariate carries no \
value, and a time-invariant marker has no legal expression use (issue #187 declined \
missing-covariate branching for this)"
                    )))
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
        let mut measured_ids = BTreeSet::new();
        for declaration in &self.measured_covariates {
            let id = declaration.id.as_str();
            if id.trim().is_empty() || !measured_ids.insert(id) {
                return Err(MantraError::Validation(format!(
                    "measured covariate id '{id}' must be nonempty and unique"
                )));
            }
            let context = format!("measured covariate '{id}'");
            if ids.contains(id) || covariate_ids.contains(id) || statistic_ids.contains(id) {
                return Err(MantraError::Validation(format!(
                    "{context} is also declared as a series, covariate or summary statistic: a \
covariate measured with error is observed, never known data, so one id has one meaning"
                )));
            }
            match &declaration.value {
                DeclaredValueType::Numeric { unit, lower, upper } => {
                    validate_numeric_declaration(unit, *lower, *upper, &context)?;
                }
                DeclaredValueType::Marker | DeclaredValueType::Categorical { .. } => {
                    return Err(MantraError::Validation(format!(
                        "{context} must be numeric: its measurement model is Gaussian on an \
identity or log scale (issue #212)"
                    )))
                }
            }
            declaration.missingness.validate(&context)?;
        }
        let mut record_value_ids = BTreeSet::new();
        for declaration in &self.record_values {
            let id = declaration.id.as_str();
            if id.trim().is_empty() || !record_value_ids.insert(id) {
                return Err(MantraError::Validation(format!(
                    "record value id '{id}' must be nonempty and unique"
                )));
            }
            let context = format!("record value '{id}'");
            if ids.contains(id)
                || covariate_ids.contains(id)
                || statistic_ids.contains(id)
                || measured_ids.contains(id)
            {
                return Err(MantraError::Validation(format!(
                    "{context} is also declared as a series, covariate, summary statistic or \
measured covariate; one id has one meaning"
                )));
            }
            match &declaration.value {
                DeclaredValueType::Numeric { unit, lower, upper } => {
                    validate_numeric_declaration(unit, *lower, *upper, &context)?;
                }
                DeclaredValueType::Marker | DeclaredValueType::Categorical { .. } => {
                    return Err(MantraError::Validation(format!(
                        "{context} must be numeric: a likelihood reads it as a number (issue #329)"
                    )))
                }
            }
            declaration.missingness.validate(&context)?;
            if !declaration.endpoints.is_empty() {
                validate_labels(&declaration.endpoints, &format!("{context} endpoints"))?;
            }
        }
        Ok(())
    }

    /// Validates an observation-class record's values against the declarations: each one it
    /// carries is declared and applies to its endpoint, and each declaration that applies is
    /// present, as a finite number inside its bounds or a declared missing state.
    pub fn validate_record_values(
        &self,
        endpoint: Option<&str>,
        values: &std::collections::BTreeMap<String, RecordValue>,
    ) -> Result<()> {
        for key in values.keys() {
            let Some(declaration) = self.record_value(key) else {
                return Err(MantraError::Validation(format!(
                    "record carries undeclared record value '{key}'"
                )));
            };
            if !declaration.applies_to(endpoint) {
                return Err(MantraError::Validation(format!(
                    "record of endpoint {} carries record value '{key}', which is declared for \
endpoints {} only",
                    endpoint.unwrap_or("(none named)"),
                    declaration.endpoints.join(", ")
                )));
            }
        }
        for declaration in &self.record_values {
            if !declaration.applies_to(endpoint) {
                continue;
            }
            let context = format!("record value '{}'", declaration.id);
            match values.get(&declaration.id) {
                None => {
                    return Err(MantraError::Validation(format!(
                        "record lacks declared {context}; absence is never read as missing, so \
supply a value or an explicit missing state"
                    )))
                }
                Some(RecordValue::Missing { missing }) => {
                    if !declaration.missingness.admits(missing) {
                        return Err(MantraError::Validation(format!(
                            "{context} has undeclared missing state '{missing}'"
                        )));
                    }
                }
                Some(RecordValue::Number(value)) => {
                    let DeclaredValueType::Numeric { lower, upper, .. } = &declaration.value else {
                        unreachable!("validate admits only numeric record values");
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

    /// Validates one covariate measurement against its declaration: a finite number inside its
    /// declared bounds, or an explicit declared missing state.
    pub fn validate_measurement_record(
        &self,
        id: &str,
        value: Option<f64>,
        missing: Option<&str>,
    ) -> Result<()> {
        let declaration = self.measured_covariate(id).ok_or_else(|| {
            MantraError::Validation(format!(
                "covariate measurement references undeclared measured covariate '{id}'"
            ))
        })?;
        let context = format!("measurement of covariate '{id}'");
        match (value, missing) {
            (Some(x), None) => {
                let DeclaredValueType::Numeric { lower, upper, .. } = &declaration.value else {
                    unreachable!("validate admits only numeric measured covariates");
                };
                if !x.is_finite() {
                    return Err(MantraError::Validation(format!("{context} must be finite")));
                }
                if lower.is_some_and(|lower| x < lower) || upper.is_some_and(|upper| x > upper) {
                    return Err(MantraError::Validation(format!(
                        "{context} {x} lies outside its declared bounds"
                    )));
                }
                Ok(())
            }
            (None, Some(state)) if declaration.missingness.admits(state) => Ok(()),
            (None, Some(state)) => Err(MantraError::Validation(format!(
                "{context} has undeclared missing state '{state}'"
            ))),
            _ => Err(MantraError::Validation(format!(
                "{context} carries exactly one of a value or a declared missing state"
            ))),
        }
    }

    /// Validates one covariate record's payload against its declaration: a finite number inside
    /// its declared bounds, a declared level, or an explicit declared missing state. Mirrors
    /// [`Self::validate_series_record`]'s `Numeric`/`Categorical` branches; a covariate
    /// declaration is never `Marker` (`validate` rejects that declared type outright, issue
    /// #187), so there is no marker branch to cover.
    pub fn validate_covariate_record(
        &self,
        id: &str,
        value: Option<&SeriesValue>,
        missing: Option<&str>,
    ) -> Result<()> {
        let declaration = self.covariate(id).ok_or_else(|| {
            MantraError::Validation(format!(
                "covariate value references undeclared covariate '{id}'"
            ))
        })?;
        let context = format!("covariate '{id}' value");
        match (&declaration.value, value, missing) {
            (_, Some(_), Some(_)) => Err(MantraError::Validation(format!(
                "{context} cannot carry both a value and a missing state"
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
            (DeclaredValueType::Marker, Some(_), None) => {
                // `validate` rejects a `Marker` covariate declaration outright.
                Err(MantraError::Validation(format!(
                    "covariate '{id}' is not numeric or categorical"
                )))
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
            (DeclaredValueType::Categorical { .. }, Some(SeriesValue::Number(_)), None) => {
                Err(MantraError::Validation(format!(
                    "{context} is categorical and requires a string level"
                )))
            }
            (DeclaredValueType::Numeric { .. }, Some(SeriesValue::Level(_)), None) => Err(
                MantraError::Validation(format!("{context} is numeric and requires a number")),
            ),
            (
                DeclaredValueType::Numeric { lower, upper, .. },
                Some(SeriesValue::Number(x)),
                None,
            ) => {
                if !x.is_finite() {
                    return Err(MantraError::Validation(format!("{context} must be finite")));
                }
                if lower.is_some_and(|lower| *x < lower) || upper.is_some_and(|upper| *x > upper) {
                    return Err(MantraError::Validation(format!(
                        "{context} {x} lies outside its declared bounds"
                    )));
                }
                Ok(())
            }
        }
    }

    /// Validates that `counts` — each declared covariate id mapped to the number of
    /// `CovariateValue` records a subject carries for it — resolves every declared covariate to
    /// exactly one record for that subject (whether it carries a value or an explicit declared
    /// missing state, checked separately by [`Self::validate_covariate_record`]). Zero or more
    /// than one is always an error: "declared once" is the whole point of a covariate, as opposed
    /// to a series, which tolerates any number of occurrences.
    pub fn validate_covariates_resolved_once(
        &self,
        subject: &str,
        counts: &std::collections::BTreeMap<String, usize>,
    ) -> Result<()> {
        for declaration in &self.covariates {
            match counts.get(&declaration.id).copied().unwrap_or(0) {
                1 => {}
                0 => {
                    return Err(MantraError::Validation(format!(
                        "subject {subject} has no value for declared covariate '{}'; absence is \
never read as missing, so supply a value or an explicit missing state",
                        declaration.id
                    )))
                }
                n => {
                    return Err(MantraError::Validation(format!(
                        "subject {subject} carries {n} values for declared covariate '{}', which \
is declared once per subject, not an event series",
                        declaration.id
                    )))
                }
            }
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

#[cfg(test)]
mod tests {
    use super::*;

    fn categorical_covariate() -> CovariateDeclaration {
        CovariateDeclaration {
            id: "sex".into(),
            value: DeclaredValueType::Categorical {
                levels: vec!["MALE".into(), "FEMALE".into()],
            },
            missingness: MissingnessDeclaration::Forbidden,
        }
    }

    /// Issue #187 Stage 3 / issue #219: a `Categorical` covariate declaration is legal (unlike
    /// `Marker`, still rejected — a time-invariant marker is a contradiction).
    #[test]
    fn categorical_covariate_declaration_validates() {
        let declarations = EventDeclarations {
            covariates: vec![categorical_covariate()],
            ..Default::default()
        };
        assert!(declarations.validate().is_ok());
    }

    #[test]
    fn marker_covariate_declaration_is_rejected() {
        let declarations = EventDeclarations {
            covariates: vec![CovariateDeclaration {
                id: "enrolled".into(),
                value: DeclaredValueType::Marker,
                missingness: MissingnessDeclaration::Forbidden,
            }],
            ..Default::default()
        };
        let error = declarations.validate().unwrap_err().to_string();
        assert!(error.contains("must be numeric or categorical"), "{error}");
    }

    #[test]
    fn validate_covariate_record_accepts_a_declared_level_and_rejects_an_undeclared_one() {
        let declarations = EventDeclarations {
            covariates: vec![categorical_covariate()],
            ..Default::default()
        };
        assert!(declarations
            .validate_covariate_record("sex", Some(&SeriesValue::Level("MALE".into())), None)
            .is_ok());
        let error = declarations
            .validate_covariate_record("sex", Some(&SeriesValue::Level("OTHER".into())), None)
            .unwrap_err()
            .to_string();
        assert!(error.contains("undeclared level 'OTHER'"), "{error}");
        let error = declarations
            .validate_covariate_record("sex", Some(&SeriesValue::Number(1.0)), None)
            .unwrap_err()
            .to_string();
        assert!(error.contains("requires a string level"), "{error}");
    }

    #[test]
    fn a_numeric_unit_is_a_ucum_code_the_unit_engine_reads() {
        let declare = |unit: &str| EventDeclarations {
            covariates: vec![CovariateDeclaration {
                id: "egfr".into(),
                value: DeclaredValueType::Numeric {
                    unit: unit.into(),
                    lower: None,
                    upper: None,
                },
                missingness: MissingnessDeclaration::Forbidden,
            }],
            ..Default::default()
        };
        declare("mL/min/{1.73_m2}").validate().unwrap();
        let error = declare("mL/min/1.73m2").validate().unwrap_err().to_string();
        assert!(
            error.contains("numeric unit") && error.contains("UCUM"),
            "{error}"
        );
    }

    // ---- the rejection each declaration rule owns, by message (issue #174) ----------------------

    fn numeric(unit: &str, lower: Option<f64>, upper: Option<f64>) -> DeclaredValueType {
        DeclaredValueType::Numeric {
            unit: unit.into(),
            lower,
            upper,
        }
    }

    fn explicit(states: &[&str]) -> MissingnessDeclaration {
        MissingnessDeclaration::ExplicitStates {
            states: states.iter().map(|s| s.to_string()).collect(),
        }
    }

    fn series(
        id: &str,
        value: DeclaredValueType,
        missingness: MissingnessDeclaration,
    ) -> SeriesDeclaration {
        SeriesDeclaration {
            id: id.into(),
            value,
            missingness,
        }
    }

    fn rejection(declarations: &EventDeclarations) -> String {
        declarations.validate().unwrap_err().to_string()
    }

    #[test]
    fn missingness_declarations_say_which_states_they_admit() {
        assert!(!MissingnessDeclaration::Forbidden.allows_missing());
        assert!(explicit(&["NA"]).allows_missing());
        assert!(!MissingnessDeclaration::Forbidden.admits("NA"));
        assert!(explicit(&["NA", "REFUSED"]).admits("REFUSED"));
        assert!(!explicit(&["NA"]).admits("na"));
    }

    #[test]
    fn declared_summary_and_dose_tag_values_expose_their_content() {
        assert_eq!(SummaryStatisticValue::Number(2.5).number(), Some(2.5));
        let missing = SummaryStatisticValue::Missing {
            missing: "NR".into(),
        };
        assert_eq!(missing.number(), None);
        // A level and a missing state of the same spelling never collide in a grouping key.
        let level = DoseTagValue::Level("A".into());
        let absent = DoseTagValue::Missing {
            missing: "A".into(),
        };
        assert_eq!(level.key(), "level:A");
        assert_eq!(absent.key(), "missing:A");
        assert_ne!(level.key(), absent.key());
    }

    #[test]
    fn declarations_are_looked_up_by_id_and_report_whether_any_exist() {
        assert!(EventDeclarations::default().is_empty());
        let declarations = EventDeclarations {
            record_values: Default::default(),
            series: vec![series(
                "meal",
                DeclaredValueType::Marker,
                MissingnessDeclaration::Forbidden,
            )],
            dose_tags: vec![DoseTagDeclaration {
                id: "form".into(),
                levels: vec!["TAB".into()],
                missingness: MissingnessDeclaration::Forbidden,
            }],
            summary_statistics: vec![SummaryStatisticDeclaration {
                id: "n".into(),
                value: numeric("1", Some(1.0), None),
                missingness: MissingnessDeclaration::Forbidden,
            }],
            covariates: vec![categorical_covariate()],
            measured_covariates: vec![MeasuredCovariateDeclaration {
                id: "WT".into(),
                value: numeric("kg", Some(0.0), None),
                missingness: MissingnessDeclaration::Forbidden,
            }],
        };
        assert!(!declarations.is_empty());
        assert!(declarations.measured_covariate("WT").is_some());
        assert!(declarations.series("meal").is_some() && declarations.series("form").is_none());
        assert!(declarations.dose_tag("form").is_some() && declarations.dose_tag("meal").is_none());
        assert!(
            declarations.summary_statistic("n").is_some()
                && declarations.summary_statistic("sex").is_none()
        );
        assert!(declarations.covariate("sex").is_some() && declarations.covariate("n").is_none());
        // Each kind alone makes the set non-empty.
        for single in [
            EventDeclarations {
                series: declarations.series.clone(),
                ..Default::default()
            },
            EventDeclarations {
                dose_tags: declarations.dose_tags.clone(),
                ..Default::default()
            },
            EventDeclarations {
                summary_statistics: declarations.summary_statistics.clone(),
                ..Default::default()
            },
            EventDeclarations {
                covariates: declarations.covariates.clone(),
                ..Default::default()
            },
        ] {
            assert!(!single.is_empty());
        }
        declarations.validate().unwrap();
    }

    #[test]
    fn series_declarations_are_rejected_for_each_malformed_shape() {
        let with = |declaration| EventDeclarations {
            series: vec![declaration],
            ..Default::default()
        };
        let m = rejection(&with(series(
            "",
            DeclaredValueType::Marker,
            MissingnessDeclaration::Forbidden,
        )));
        assert!(
            m.contains("series id '' must be nonempty and unique"),
            "{m}"
        );
        let duplicate = EventDeclarations {
            series: vec![
                series(
                    "a",
                    DeclaredValueType::Marker,
                    MissingnessDeclaration::Forbidden,
                ),
                series(
                    "a",
                    DeclaredValueType::Marker,
                    MissingnessDeclaration::Forbidden,
                ),
            ],
            ..Default::default()
        };
        assert!(rejection(&duplicate).contains("series id 'a' must be nonempty and unique"));
        let marker_with_missing = with(series("a", DeclaredValueType::Marker, explicit(&["NA"])));
        assert!(rejection(&marker_with_missing)
            .contains("marker series and carries no value, so its missingness must be forbidden"));
        let no_levels = with(series(
            "a",
            DeclaredValueType::Categorical { levels: vec![] },
            MissingnessDeclaration::Forbidden,
        ));
        assert!(rejection(&no_levels).contains("series 'a' levels cannot be empty"));
        let collision = with(series(
            "a",
            DeclaredValueType::Categorical {
                levels: vec!["X".into(), "Y".into()],
            },
            explicit(&["Y"]),
        ));
        assert!(rejection(&collision).contains("missing state 'Y' collides with a declared level"));
        let bad_states = with(series("a", numeric("mg", None, None), explicit(&[])));
        assert!(rejection(&bad_states).contains("series 'a' missing states cannot be empty"));
    }

    #[test]
    fn numeric_declarations_need_a_unit_finite_bounds_and_an_ordered_interval() {
        let covariate = |value| EventDeclarations {
            covariates: vec![CovariateDeclaration {
                id: "wt".into(),
                value,
                missingness: MissingnessDeclaration::Forbidden,
            }],
            ..Default::default()
        };
        assert!(rejection(&covariate(numeric("  ", None, None)))
            .contains("covariate 'wt' numeric unit cannot be empty"));
        assert!(rejection(&covariate(numeric("kg", Some(f64::NAN), None)))
            .contains("numeric bounds must be finite"));
        assert!(
            rejection(&covariate(numeric("kg", None, Some(f64::INFINITY))))
                .contains("numeric bounds must be finite")
        );
        for (lower, upper) in [(10.0, 10.0), (10.0, 5.0)] {
            assert!(
                rejection(&covariate(numeric("kg", Some(lower), Some(upper))))
                    .contains("numeric lower bound must be below its upper bound")
            );
        }
        covariate(numeric("kg", Some(1.0), Some(300.0)))
            .validate()
            .unwrap();
        covariate(numeric("kg", Some(1.0), None))
            .validate()
            .unwrap();
    }

    #[test]
    fn dose_tag_summary_and_covariate_declarations_are_rejected_for_each_malformed_shape() {
        let tag = |id: &str, levels: &[&str], missingness| DoseTagDeclaration {
            id: id.into(),
            levels: levels.iter().map(|s| s.to_string()).collect(),
            missingness,
        };
        let with_tags = |tags| EventDeclarations {
            dose_tags: tags,
            ..Default::default()
        };
        assert!(rejection(&with_tags(vec![tag(
            " ",
            &["A"],
            MissingnessDeclaration::Forbidden
        )]))
        .contains("dose tag id ' ' must be nonempty and unique"));
        assert!(rejection(&with_tags(vec![
            tag("f", &["A"], MissingnessDeclaration::Forbidden),
            tag("f", &["B"], MissingnessDeclaration::Forbidden),
        ]))
        .contains("dose tag id 'f' must be nonempty and unique"));
        assert!(rejection(&with_tags(vec![tag(
            "f",
            &["A", "A"],
            MissingnessDeclaration::Forbidden
        )]))
        .contains("dose tag 'f' levels contain duplicate label 'A'"));
        assert!(rejection(&with_tags(vec![tag(
            "f",
            &["A", " "],
            MissingnessDeclaration::Forbidden
        )]))
        .contains("dose tag 'f' levels cannot contain an empty label"));
        assert!(
            rejection(&with_tags(vec![tag("f", &["A"], explicit(&["A"]))]))
                .contains("dose tag 'f' missing state 'A' collides with a declared level")
        );

        let statistic = |id: &str, value| SummaryStatisticDeclaration {
            id: id.into(),
            value,
            missingness: MissingnessDeclaration::Forbidden,
        };
        let with_stats = |stats| EventDeclarations {
            summary_statistics: stats,
            ..Default::default()
        };
        assert!(
            rejection(&with_stats(vec![statistic("", numeric("1", None, None))]))
                .contains("summary statistic id '' must be nonempty and unique")
        );
        assert!(rejection(&with_stats(vec![
            statistic("n", numeric("1", None, None)),
            statistic("n", numeric("1", None, None)),
        ]))
        .contains("summary statistic id 'n' must be nonempty and unique"));
        for value in [
            DeclaredValueType::Marker,
            DeclaredValueType::Categorical {
                levels: vec!["A".into()],
            },
        ] {
            assert!(rejection(&with_stats(vec![statistic("n", value)]))
                .contains("summary statistic 'n' must be numeric"));
        }

        let covariate = |id: &str, value, missingness| CovariateDeclaration {
            id: id.into(),
            value,
            missingness,
        };
        let with_covariates = |covariates| EventDeclarations {
            covariates,
            ..Default::default()
        };
        assert!(rejection(&with_covariates(vec![covariate(
            "",
            numeric("kg", None, None),
            MissingnessDeclaration::Forbidden
        )]))
        .contains("covariate id '' must be nonempty and unique"));
        assert!(rejection(&with_covariates(vec![
            covariate(
                "w",
                numeric("kg", None, None),
                MissingnessDeclaration::Forbidden
            ),
            covariate(
                "w",
                numeric("kg", None, None),
                MissingnessDeclaration::Forbidden
            ),
        ]))
        .contains("covariate id 'w' must be nonempty and unique"));
        assert!(rejection(&with_covariates(vec![covariate(
            "sex",
            DeclaredValueType::Categorical { levels: vec![] },
            MissingnessDeclaration::Forbidden
        )]))
        .contains("covariate 'sex' levels cannot be empty"));
        assert!(rejection(&with_covariates(vec![covariate(
            "sex",
            DeclaredValueType::Categorical {
                levels: vec!["M".into(), "F".into()]
            },
            explicit(&["F"])
        )]))
        .contains("covariate 'sex' missing state 'F' collides with a declared level"));
    }

    fn weight_and_sex() -> EventDeclarations {
        EventDeclarations {
            covariates: vec![
                CovariateDeclaration {
                    id: "wt".into(),
                    value: numeric("kg", Some(1.0), Some(300.0)),
                    missingness: explicit(&["UNKNOWN"]),
                },
                CovariateDeclaration {
                    id: "sex".into(),
                    value: DeclaredValueType::Categorical {
                        levels: vec!["M".into(), "F".into()],
                    },
                    missingness: MissingnessDeclaration::Forbidden,
                },
            ],
            ..Default::default()
        }
    }

    /// A record value is a finite number: a NaN, which no JSON document carries but a record
    /// built in code can, is refused by name (issue #376).
    #[test]
    fn a_non_finite_record_value_is_refused() {
        let declarations = EventDeclarations {
            record_values: vec![RecordValueDeclaration {
                id: "sd".into(),
                value: DeclaredValueType::Numeric {
                    unit: "mg/L".into(),
                    lower: None,
                    upper: None,
                },
                missingness: MissingnessDeclaration::Forbidden,
                endpoints: Vec::new(),
            }],
            ..EventDeclarations::default()
        };
        let values =
            |x: f64| std::collections::BTreeMap::from([("sd".to_string(), RecordValue::Number(x))]);
        declarations
            .validate_record_values(None, &values(0.25))
            .unwrap();
        for x in [f64::NAN, f64::INFINITY] {
            let error = declarations
                .validate_record_values(None, &values(x))
                .unwrap_err()
                .to_string();
            assert!(
                error.contains("record value 'sd' value must be finite"),
                "{error}"
            );
        }
    }

    fn covariate_error(
        declarations: &EventDeclarations,
        id: &str,
        value: Option<SeriesValue>,
        missing: Option<&str>,
    ) -> String {
        declarations
            .validate_covariate_record(id, value.as_ref(), missing)
            .unwrap_err()
            .to_string()
    }

    #[test]
    fn covariate_records_are_checked_against_their_declaration() {
        let d = weight_and_sex();
        let number = |x| Some(SeriesValue::Number(x));
        assert!(d
            .validate_covariate_record("wt", number(70.0).as_ref(), None)
            .is_ok());
        assert!(d
            .validate_covariate_record("wt", None, Some("UNKNOWN"))
            .is_ok());
        // Both bounds are inclusive.
        assert!(d
            .validate_covariate_record("wt", number(1.0).as_ref(), None)
            .is_ok());
        assert!(d
            .validate_covariate_record("wt", number(300.0).as_ref(), None)
            .is_ok());
        assert!(covariate_error(&d, "age", number(1.0), None)
            .contains("references undeclared covariate 'age'"));
        assert!(covariate_error(&d, "wt", number(1.0), Some("UNKNOWN"))
            .contains("cannot carry both a value and a missing state"));
        assert!(covariate_error(&d, "wt", None, None)
            .contains("requires a value or an explicit declared missing state"));
        assert!(covariate_error(&d, "wt", None, Some("LOST"))
            .contains("has undeclared missing state 'LOST'"));
        // Missingness is per declaration: sex forbids every missing state.
        assert!(covariate_error(&d, "sex", None, Some("UNKNOWN"))
            .contains("has undeclared missing state 'UNKNOWN'"));
        assert!(
            covariate_error(&d, "wt", Some(SeriesValue::Level("heavy".into())), None)
                .contains("is numeric and requires a number")
        );
        assert!(covariate_error(&d, "wt", number(f64::NAN), None).contains("must be finite"));
        for x in [0.99, 300.5] {
            assert!(covariate_error(&d, "wt", number(x), None)
                .contains("lies outside its declared bounds"));
        }
    }

    #[test]
    fn a_marker_covariate_record_is_refused_even_if_a_declaration_slipped_through() {
        // `validate` rejects the declaration; the record check is the second wall.
        let d = EventDeclarations {
            covariates: vec![CovariateDeclaration {
                id: "flag".into(),
                value: DeclaredValueType::Marker,
                missingness: MissingnessDeclaration::Forbidden,
            }],
            ..Default::default()
        };
        assert!(
            covariate_error(&d, "flag", Some(SeriesValue::Number(1.0)), None)
                .contains("covariate 'flag' is not numeric or categorical")
        );
    }

    #[test]
    fn a_covariate_is_resolved_by_exactly_one_record_per_subject() {
        let d = weight_and_sex();
        let counts = |wt: Option<usize>, sex: Option<usize>| {
            let mut counts = std::collections::BTreeMap::new();
            if let Some(n) = wt {
                counts.insert("wt".to_string(), n);
            }
            if let Some(n) = sex {
                counts.insert("sex".to_string(), n);
            }
            counts
        };
        d.validate_covariates_resolved_once("s1", &counts(Some(1), Some(1)))
            .unwrap();
        let none = d
            .validate_covariates_resolved_once("s1", &counts(None, Some(1)))
            .unwrap_err()
            .to_string();
        assert!(
            none.contains("subject s1 has no value for declared covariate 'wt'")
                && none.contains("absence is never read as missing"),
            "{none}"
        );
        let two = d
            .validate_covariates_resolved_once("s2", &counts(Some(1), Some(2)))
            .unwrap_err()
            .to_string();
        assert!(
            two.contains("subject s2 carries 2 values for declared covariate 'sex'"),
            "{two}"
        );
        // A declared count of zero is the same as an absent key.
        assert!(d
            .validate_covariates_resolved_once("s3", &counts(Some(0), Some(1)))
            .is_err());
    }

    fn summaries() -> EventDeclarations {
        EventDeclarations {
            summary_statistics: vec![
                SummaryStatisticDeclaration {
                    id: "n".into(),
                    value: numeric("1", Some(1.0), None),
                    missingness: MissingnessDeclaration::Forbidden,
                },
                SummaryStatisticDeclaration {
                    id: "sd".into(),
                    value: numeric("mg/L", Some(0.0), Some(100.0)),
                    missingness: explicit(&["NR"]),
                },
            ],
            ..Default::default()
        }
    }

    fn statistics(entries: &[(&str, SummaryStatisticValue)]) -> String {
        let map = entries
            .iter()
            .map(|(k, v)| (k.to_string(), v.clone()))
            .collect();
        summaries()
            .validate_summary_statistics(&map)
            .unwrap_err()
            .to_string()
    }

    #[test]
    fn aggregate_summary_statistics_are_exactly_the_declared_ones() {
        use SummaryStatisticValue::{Missing, Number};
        let ok = [
            ("n", Number(12.0)),
            (
                "sd",
                Missing {
                    missing: "NR".into(),
                },
            ),
        ]
        .into_iter()
        .map(|(k, v)| (k.to_string(), v))
        .collect();
        summaries().validate_summary_statistics(&ok).unwrap();
        assert!(statistics(&[
            ("n", Number(12.0)),
            ("sd", Number(1.0)),
            ("se", Number(1.0))
        ])
        .contains("undeclared summary statistic 'se'"));
        assert!(statistics(&[("n", Number(12.0))])
            .contains("lacks declared summary statistic 'sd'; absence is never read as missing"));
        assert!(statistics(&[
            ("n", Number(12.0)),
            (
                "sd",
                Missing {
                    missing: "LOST".into()
                }
            )
        ])
        .contains("summary statistic 'sd' has undeclared missing state 'LOST'"));
        // The forbidding declaration admits no state at all.
        assert!(statistics(&[
            (
                "n",
                Missing {
                    missing: "NR".into()
                }
            ),
            ("sd", Number(1.0))
        ])
        .contains("summary statistic 'n' has undeclared missing state 'NR'"));
        assert!(
            statistics(&[("n", Number(f64::INFINITY)), ("sd", Number(1.0))])
                .contains("summary statistic 'n' value must be finite")
        );
        for (key, x) in [("n", 0.5), ("sd", 100.5), ("sd", -0.1)] {
            let other = if key == "n" {
                ("sd", Number(1.0))
            } else {
                ("n", Number(5.0))
            };
            let error = statistics(&[(key, Number(x)), other]);
            assert!(
                error.contains(&format!(
                    "summary statistic '{key}' value {x} lies outside its declared bounds"
                )),
                "{error}"
            );
        }
    }

    #[test]
    fn a_non_numeric_summary_declaration_is_refused_at_the_value_check_too() {
        let d = EventDeclarations {
            summary_statistics: vec![SummaryStatisticDeclaration {
                id: "arm".into(),
                value: DeclaredValueType::Marker,
                missingness: MissingnessDeclaration::Forbidden,
            }],
            ..Default::default()
        };
        let map = [("arm".to_string(), SummaryStatisticValue::Number(1.0))]
            .into_iter()
            .collect();
        let error = d.validate_summary_statistics(&map).unwrap_err().to_string();
        assert!(
            error.contains("summary statistic 'arm' is not numeric"),
            "{error}"
        );
    }

    fn series_declarations() -> EventDeclarations {
        EventDeclarations {
            series: vec![
                series(
                    "meal",
                    DeclaredValueType::Marker,
                    MissingnessDeclaration::Forbidden,
                ),
                series(
                    "state",
                    DeclaredValueType::Categorical {
                        levels: vec!["FED".into(), "FASTED".into()],
                    },
                    explicit(&["UNKNOWN"]),
                ),
                series(
                    "glucose",
                    numeric("mmol/L", Some(0.0), Some(40.0)),
                    explicit(&["HEMOLYZED"]),
                ),
            ],
            ..Default::default()
        }
    }

    fn series_error(id: &str, value: Option<SeriesValue>, missing: Option<&str>) -> String {
        series_declarations()
            .validate_series_record(id, value.as_ref(), missing)
            .unwrap_err()
            .to_string()
    }

    #[test]
    fn series_records_are_checked_against_their_declaration() {
        let d = series_declarations();
        let level = |s: &str| Some(SeriesValue::Level(s.into()));
        let number = |x| Some(SeriesValue::Number(x));
        d.validate_series_record("meal", None, None).unwrap();
        d.validate_series_record("state", level("FED").as_ref(), None)
            .unwrap();
        d.validate_series_record("state", None, Some("UNKNOWN"))
            .unwrap();
        d.validate_series_record("glucose", number(5.5).as_ref(), None)
            .unwrap();
        d.validate_series_record("glucose", number(0.0).as_ref(), None)
            .unwrap();
        d.validate_series_record("glucose", number(40.0).as_ref(), None)
            .unwrap();
        assert!(series_error("snack", None, None)
            .contains("series event references undeclared series 'snack'"));
        assert!(series_error("glucose", number(5.0), Some("HEMOLYZED"))
            .contains("cannot carry both a value and a missing state"));
        // A marker carries nothing: neither a value nor a missing state.
        assert!(series_error("meal", number(1.0), None)
            .contains("series 'meal' event is a marker and cannot carry a value or missing state"));
        assert!(series_error("meal", None, Some("UNKNOWN"))
            .contains("is a marker and cannot carry a value or missing state"));
        assert!(series_error("glucose", None, None)
            .contains("requires a value or an explicit declared missing state"));
        assert!(series_error("glucose", None, Some("LOST"))
            .contains("series 'glucose' event has undeclared missing state 'LOST'"));
        assert!(series_error("state", level("SNACKING"), None)
            .contains("has undeclared level 'SNACKING'"));
        assert!(series_error("state", number(1.0), None)
            .contains("is categorical and requires a string level"));
        assert!(series_error("glucose", level("high"), None)
            .contains("is numeric and requires a number"));
        assert!(series_error("glucose", number(f64::NAN), None)
            .contains("numeric value must be finite"));
        for x in [-0.5, 40.5] {
            assert!(series_error("glucose", number(x), None)
                .contains("lies outside its declared bounds"));
        }
    }

    #[test]
    fn dose_tags_are_exactly_the_declared_ones_each_a_level_or_a_declared_missing_state() {
        let d = EventDeclarations {
            dose_tags: vec![
                DoseTagDeclaration {
                    id: "form".into(),
                    levels: vec!["TAB".into(), "SOL".into()],
                    missingness: MissingnessDeclaration::Forbidden,
                },
                DoseTagDeclaration {
                    id: "meal".into(),
                    levels: vec!["FED".into()],
                    missingness: explicit(&["UNRECORDED"]),
                },
            ],
            ..Default::default()
        };
        let tags = |entries: &[(&str, DoseTagValue)]| {
            entries
                .iter()
                .map(|(k, v)| (k.to_string(), v.clone()))
                .collect::<std::collections::BTreeMap<_, _>>()
        };
        let level = |s: &str| DoseTagValue::Level(s.into());
        let missing = |s: &str| DoseTagValue::Missing { missing: s.into() };
        d.validate_dose_tags(&tags(&[
            ("form", level("TAB")),
            ("meal", missing("UNRECORDED")),
        ]))
        .unwrap();
        let error = |entries: &[(&str, DoseTagValue)]| {
            d.validate_dose_tags(&tags(entries))
                .unwrap_err()
                .to_string()
        };
        assert!(error(&[
            ("form", level("TAB")),
            ("meal", level("FED")),
            ("x", level("y"))
        ])
        .contains("dose carries undeclared tag 'x'"));
        assert!(error(&[("form", level("TAB"))])
            .contains("dose lacks declared tag 'meal'; absence is never read as missing"));
        assert!(error(&[("form", level("PATCH")), ("meal", level("FED"))])
            .contains("dose tag 'form' has undeclared level 'PATCH'"));
        assert!(
            error(&[("form", missing("UNRECORDED")), ("meal", level("FED"))])
                .contains("dose tag 'form' has undeclared missing state 'UNRECORDED'")
        );
    }

    /// Every declaration group checks its own numeric unit, bounds and missing states, naming
    /// the group and the id; one refusal per group, against a declaration set that validates.
    #[test]
    fn each_declaration_group_checks_its_values_and_missing_states() {
        let numeric = |unit: &str, lower, upper| DeclaredValueType::Numeric {
            unit: unit.into(),
            lower,
            upper,
        };
        let repeated = || MissingnessDeclaration::ExplicitStates {
            states: vec!["lost".into(), "lost".into()],
        };
        let valid = EventDeclarations {
            dose_tags: vec![DoseTagDeclaration {
                id: "form".into(),
                levels: vec!["tablet".into()],
                missingness: MissingnessDeclaration::Forbidden,
            }],
            summary_statistics: vec![SummaryStatisticDeclaration {
                id: "n".into(),
                value: numeric("1", Some(1.0), None),
                missingness: MissingnessDeclaration::Forbidden,
            }],
            covariates: vec![categorical_covariate()],
            measured_covariates: vec![MeasuredCovariateDeclaration {
                id: "WT".into(),
                value: numeric("kg", Some(0.0), None),
                missingness: MissingnessDeclaration::Forbidden,
            }],
            ..Default::default()
        };
        valid.validate().unwrap();
        let refused = |edit: &dyn Fn(&mut EventDeclarations), expected: &str| {
            let mut declarations = valid.clone();
            edit(&mut declarations);
            let error = declarations.validate().unwrap_err().to_string();
            assert!(error.contains(expected), "`{error}` lacks `{expected}`");
        };
        refused(
            &|d| d.dose_tags[0].missingness = repeated(),
            "dose tag 'form' missing states contain duplicate label 'lost'",
        );
        refused(
            &|d| d.summary_statistics[0].value = numeric("1", Some(5.0), Some(2.0)),
            "summary statistic 'n' numeric",
        );
        refused(
            &|d| d.summary_statistics[0].missingness = repeated(),
            "summary statistic 'n' missing states contain duplicate label 'lost'",
        );
        refused(
            &|d| d.covariates[0].missingness = repeated(),
            "covariate 'sex' missing states contain duplicate label 'lost'",
        );
        refused(
            &|d| {
                d.covariates[0].missingness = MissingnessDeclaration::ExplicitStates {
                    states: vec!["MALE".into()],
                }
            },
            "covariate 'sex' missing state 'MALE' collides with a declared level",
        );
        refused(
            &|d| {
                let again = d.measured_covariates[0].clone();
                d.measured_covariates.push(again);
            },
            "measured covariate id 'WT' must be nonempty and unique",
        );
        refused(
            &|d| d.measured_covariates[0].value = numeric(" ", None, None),
            "measured covariate 'WT' numeric unit cannot be empty",
        );
        refused(
            &|d| d.measured_covariates[0].missingness = repeated(),
            "measured covariate 'WT' missing states contain duplicate label 'lost'",
        );
    }
}
