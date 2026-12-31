//! What a coordinate of a fit's chart is, by the ids a model declares (issues #507 to #511).
//!
//! A fitter moves in unconstrained coordinates: the log of a clearance, a logit, an entry of a
//! covariance's Cholesky factor. Every reader of one needs to know which declared thing it moves
//! and on which scale. This module is the one owner of that: a [`ChartCoordinate`] holds its
//! [`CoordinateTarget`] (a parameter, a random effect's variance, a factor entry, a mixture
//! class) and its [`ChartLaw`], built from the plan and never read back from a label.
//!
//! Two rules hold for every request and every report:
//!
//! - **No meaning is read from how a name is spelled.** A model may call a real parameter
//!   `log_CL` beside a positive one called `CL`, and an effect anything at all.
//! - **No user types a constructed name.** A request names the declared thing and states the
//!   scale of its numbers as a field ([`CoordinateRange`], [`ScaledValue`]). The label a report
//!   prints beside a coordinate (`log_CL`, `omega_log_cholesky_0_0`) is display text.
//!
//! A label in a request is still read ([`CoordinateTarget::Label`]), so that a recorded result
//! holding an old request opens, and is refused where a coordinate is resolved, with the typed
//! form to write instead.

use mantra_types::{math, MantraError, Result, SemanticId};
use schemars::JsonSchema;
use serde::{Deserialize, Deserializer, Serialize, Serializer};

use crate::{ExecutableModelPlan, MixtureWeights, ParameterDomain};

/// How many coordinates a refusal lists before it says how many more there are.
const LISTED: usize = 40;

/// What a chart coordinate moves, by the ids the model declares.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum CoordinateTarget {
    /// A population parameter: structural, residual, or a mean, level shift or threshold of a
    /// FREM covariate.
    Parameter { id: SemanticId },
    /// The variance of a random effect that covaries with no earlier effect of its block: the
    /// one covariance entry that is a function of a single coordinate.
    Variance { effect: SemanticId },
    /// An entry of a random-effect block's lower Cholesky factor, by the two effects it is for.
    /// The same effect twice is a diagonal entry.
    CovarianceFactor { effects: [SemanticId; 2] },
    /// The covariance of two random effects of one block, or the variance of one named twice: the
    /// model's own number, whatever chart a fit moves it on. It is a coordinate where a reader
    /// states its question in the natural parameters, never of a fit's chart.
    Covariance { effects: [SemanticId; 2] },
    /// A mixture class's weight, on the log of its ratio to the last class's.
    MixtureWeight { class: SemanticId },
    /// A coordinate label of an older document. It opens, and is refused where it is resolved.
    Label(String),
}

/// [`CoordinateTarget`] as a document writes it.
#[derive(Serialize, Deserialize, JsonSchema)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
#[schemars(rename = "CoordinateTarget")]
enum WrittenTarget {
    /// A population parameter, by its declared id.
    Parameter { id: SemanticId },
    /// The variance of a random effect that covaries with no earlier effect of its block.
    Variance { effect: SemanticId },
    /// An entry of a random-effect block's lower Cholesky factor, by the two effects it is for;
    /// the same effect twice is a diagonal entry.
    CovarianceFactor { effects: [SemanticId; 2] },
    /// The covariance of two random effects of one block (the same effect twice is its variance):
    /// taken where a request states its question in the natural parameters.
    Covariance { effects: [SemanticId; 2] },
    /// A mixture class's weight, on the log of its ratio to the last class's.
    MixtureWeight { class: SemanticId },
}

impl From<WrittenTarget> for CoordinateTarget {
    fn from(written: WrittenTarget) -> Self {
        match written {
            WrittenTarget::Parameter { id } => Self::Parameter { id },
            WrittenTarget::Variance { effect } => Self::Variance { effect },
            WrittenTarget::CovarianceFactor { effects } => Self::CovarianceFactor { effects },
            WrittenTarget::Covariance { effects } => Self::Covariance { effects },
            WrittenTarget::MixtureWeight { class } => Self::MixtureWeight { class },
        }
    }
}

impl CoordinateTarget {
    pub fn parameter(id: impl Into<String>) -> Self {
        Self::Parameter {
            id: SemanticId(id.into()),
        }
    }

    pub fn variance(effect: impl Into<String>) -> Self {
        Self::Variance {
            effect: SemanticId(effect.into()),
        }
    }

    pub fn covariance_factor(row: impl Into<String>, column: impl Into<String>) -> Self {
        Self::CovarianceFactor {
            effects: [SemanticId(row.into()), SemanticId(column.into())],
        }
    }

    pub fn mixture_weight(class: impl Into<String>) -> Self {
        Self::MixtureWeight {
            class: SemanticId(class.into()),
        }
    }

    /// The target as a request writes it, on one line.
    pub fn as_json(&self) -> String {
        serde_json::to_string(self).unwrap_or_else(|_| self.to_string())
    }
}

/// A target as a command line writes it: a parameter by its id alone, anything else as
/// `variance(ETA_CL)`, `factor(ETA_V, ETA_CL)`, `covariance(ETA_V, ETA_CL)` or `weight(SLOW)`, or a
/// request's own JSON.
impl std::str::FromStr for CoordinateTarget {
    type Err = String;

    fn from_str(text: &str) -> std::result::Result<Self, String> {
        let text = text.trim();
        if text.starts_with('{') {
            return serde_json::from_str(text).map_err(|error| error.to_string());
        }
        let Some((form, rest)) = text.split_once('(') else {
            if text.is_empty() {
                return Err("name a declared parameter or random effect".into());
            }
            return Ok(Self::parameter(text));
        };
        let ids: Vec<&str> = rest
            .strip_suffix(')')
            .ok_or_else(|| format!("{text}: the parenthesis is not closed"))?
            .split(',')
            .map(str::trim)
            .collect();
        let pair = |a: &str, b: &str| [SemanticId(a.into()), SemanticId(b.into())];
        match (form.trim(), ids.as_slice()) {
            ("variance", [effect]) => Ok(Self::variance(*effect)),
            ("factor", [a, b]) => Ok(Self::CovarianceFactor {
                effects: pair(a, b),
            }),
            ("covariance", [a, b]) => Ok(Self::Covariance {
                effects: pair(a, b),
            }),
            ("weight", [class]) => Ok(Self::mixture_weight(*class)),
            _ => Err(format!(
                "{text}: write a parameter's id, variance(EFFECT), factor(EFFECT, EFFECT), \
                 covariance(EFFECT, EFFECT) or weight(CLASS)"
            )),
        }
    }
}

/// The declared thing in words: `CL`, `the variance of ETA_CL`.
impl std::fmt::Display for CoordinateTarget {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Parameter { id } => write!(f, "{}", id.0),
            Self::Variance { effect } => write!(f, "the variance of {}", effect.0),
            Self::CovarianceFactor { effects: [a, b] } if a == b => {
                write!(f, "the diagonal factor entry of {}", a.0)
            }
            Self::CovarianceFactor { effects: [a, b] } => {
                write!(f, "the factor entry of {} and {}", a.0, b.0)
            }
            Self::Covariance { effects: [a, b] } if a == b => {
                write!(f, "the variance of {}", a.0)
            }
            Self::Covariance { effects: [a, b] } => {
                write!(f, "the covariance of {} and {}", a.0, b.0)
            }
            Self::MixtureWeight { class } => write!(f, "the weight of class {}", class.0),
            Self::Label(label) => write!(f, "{label}"),
        }
    }
}

impl Serialize for CoordinateTarget {
    fn serialize<S: Serializer>(&self, serializer: S) -> std::result::Result<S::Ok, S::Error> {
        let written = match self.clone() {
            Self::Label(label) => return serializer.serialize_str(&label),
            Self::Parameter { id } => WrittenTarget::Parameter { id },
            Self::Variance { effect } => WrittenTarget::Variance { effect },
            Self::CovarianceFactor { effects } => WrittenTarget::CovarianceFactor { effects },
            Self::Covariance { effects } => WrittenTarget::Covariance { effects },
            Self::MixtureWeight { class } => WrittenTarget::MixtureWeight { class },
        };
        written.serialize(serializer)
    }
}

impl<'de> Deserialize<'de> for CoordinateTarget {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> std::result::Result<Self, D::Error> {
        match serde_json::Value::deserialize(deserializer)? {
            serde_json::Value::String(label) => Ok(Self::Label(label)),
            value => serde_json::from_value::<WrittenTarget>(value)
                .map(Self::from)
                .map_err(serde::de::Error::custom),
        }
    }
}

impl JsonSchema for CoordinateTarget {
    fn schema_name() -> std::borrow::Cow<'static, str> {
        "CoordinateTarget".into()
    }

    fn json_schema(generator: &mut schemars::SchemaGenerator) -> schemars::Schema {
        WrittenTarget::json_schema(generator)
    }
}

/// The map between a coordinate and the number it stands for.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum ChartLaw {
    /// A parameter on its domain's chart.
    Domain(ParameterDomain),
    /// The log of the standard deviation of an effect that covaries with no earlier one: its
    /// natural value is the variance.
    LogStandardDeviation,
    /// The log of a diagonal entry of a covariance's Cholesky factor whose row has other entries.
    LogFactorDiagonal,
    /// A strict-lower entry of a covariance's Cholesky factor, as it is.
    FactorEntry,
    /// The log of the gap between an ordinal covariate's threshold and the one before it.
    LogGap,
    /// The log of a class weight's ratio to the last class's.
    LogWeightRatio,
}

/// One coordinate of a fit's chart.
#[derive(Debug, Clone, PartialEq)]
pub struct ChartCoordinate {
    pub target: CoordinateTarget,
    pub law: ChartLaw,
    /// The display name reports have always printed. Never read back.
    pub label: String,
}

impl ChartCoordinate {
    /// A coordinate of a caller's own surface, with no model behind it: its name, on the
    /// identity chart.
    pub fn unmodelled(name: impl Into<String>) -> Self {
        let name = name.into();
        Self {
            target: CoordinateTarget::parameter(name.clone()),
            law: ChartLaw::Domain(ParameterDomain::Real),
            label: name,
        }
    }

    /// A parameter on its domain's chart.
    pub fn of_parameter(id: &SemanticId, domain: ParameterDomain) -> Self {
        Self {
            target: CoordinateTarget::Parameter { id: id.clone() },
            label: domain.coordinate_label(&id.0),
            law: ChartLaw::Domain(domain),
        }
    }

    /// The chart's name, in `NaturalParameterDescriptor::chart`'s vocabulary.
    pub fn chart_name(&self) -> &'static str {
        match self.law {
            ChartLaw::Domain(domain) => domain.chart_name(),
            ChartLaw::LogStandardDeviation
            | ChartLaw::LogFactorDiagonal
            | ChartLaw::FactorEntry => "spd_log_cholesky",
            ChartLaw::LogGap => "log_threshold_gap",
            ChartLaw::LogWeightRatio => "simplex_alr",
        }
    }

    /// The scale the coordinate is on, in words.
    pub fn scale_name(&self) -> &'static str {
        match self.law {
            ChartLaw::Domain(ParameterDomain::Real) => "natural scale",
            ChartLaw::Domain(ParameterDomain::Positive) => "log scale",
            ChartLaw::Domain(ParameterDomain::Nonnegative) => "square-root scale",
            ChartLaw::Domain(ParameterDomain::Bounded { .. }) => "logit scale",
            ChartLaw::Domain(ParameterDomain::GreaterThan { .. }) => "log scale above its bound",
            ChartLaw::Domain(ParameterDomain::LessThan { .. }) => "log scale below its bound",
            ChartLaw::LogStandardDeviation => "log standard deviation",
            ChartLaw::LogFactorDiagonal => "log scale",
            ChartLaw::FactorEntry => "natural scale",
            ChartLaw::LogGap => "log of the gap to the threshold before it",
            ChartLaw::LogWeightRatio => "log ratio to the last class",
        }
    }

    /// The coordinate in words, for a person: `CL (log scale)`.
    pub fn describe(&self) -> String {
        format!("{} ({})", self.target, self.scale_name())
    }

    /// Whether a step of the coordinate is a proportional change of its natural value.
    pub fn is_log(&self) -> bool {
        matches!(
            self.law,
            ChartLaw::Domain(ParameterDomain::Positive) | ChartLaw::LogStandardDeviation
        )
    }

    /// Whether the natural value falls as the coordinate rises.
    pub fn is_decreasing(&self) -> bool {
        matches!(self.law, ChartLaw::Domain(ParameterDomain::LessThan { .. }))
    }

    /// The natural value at a coordinate: the parameter, or the variance. `None` where no natural
    /// number is a function of this coordinate alone, or the coordinate has no value there.
    pub fn natural(&self, chart: f64) -> Option<f64> {
        let value = match self.law {
            ChartLaw::Domain(domain) => domain.from_coordinate(chart).ok()?,
            ChartLaw::LogStandardDeviation => math::exp(2.0 * chart),
            ChartLaw::LogFactorDiagonal
            | ChartLaw::FactorEntry
            | ChartLaw::LogGap
            | ChartLaw::LogWeightRatio => return None,
        };
        value.is_finite().then_some(value)
    }

    /// Why the coordinate has no natural value of its own, where it has none.
    pub fn no_natural_value(&self) -> Option<&'static str> {
        match self.law {
            ChartLaw::Domain(_) | ChartLaw::LogStandardDeviation => None,
            ChartLaw::LogFactorDiagonal | ChartLaw::FactorEntry => Some(
                "the effect covaries with another, so its variance and covariances are functions \
                 of several coordinates",
            ),
            ChartLaw::LogGap => Some(
                "the threshold is a sum over the thresholds before it, so of several coordinates",
            ),
            ChartLaw::LogWeightRatio => {
                Some("a class's weight depends on every other class's coordinate")
            }
        }
    }

    /// The coordinate of a natural value.
    pub fn chart_of_natural(&self, natural: f64) -> Result<f64> {
        if let Some(reason) = self.no_natural_value() {
            return Err(MantraError::Validation(format!(
                "{} takes no natural value: {reason}; write the number on the chart ({}) instead",
                self.target,
                self.scale_name()
            )));
        }
        let chart = match self.law {
            ChartLaw::Domain(domain) => domain.to_coordinate(natural),
            _ if natural > 0.0 && natural.is_finite() => Ok(0.5 * math::ln(natural)),
            _ => Err(MantraError::Validation(format!(
                "a variance is positive, not {natural}"
            ))),
        };
        chart.map_err(|error| {
            MantraError::Validation(format!("{}: {}", self.target, message(&error)))
        })
    }

    /// Whether `target` names this coordinate. A factor entry's effects are a pair, in either
    /// order, and the diagonal entry of an effect with a variance coordinate is that coordinate.
    pub fn is_named_by(&self, target: &CoordinateTarget) -> bool {
        match (&self.target, target) {
            (
                CoordinateTarget::CovarianceFactor { effects: [a, b] },
                CoordinateTarget::CovarianceFactor { effects: [c, d] },
            )
            | (
                CoordinateTarget::Covariance { effects: [a, b] },
                CoordinateTarget::Covariance { effects: [c, d] },
            ) => (a, b) == (c, d) || (a, b) == (d, c),
            (
                CoordinateTarget::Variance { effect },
                CoordinateTarget::CovarianceFactor { effects: [a, b] },
            )
            | (
                CoordinateTarget::Variance { effect },
                CoordinateTarget::Covariance { effects: [a, b] },
            )
            | (
                CoordinateTarget::Covariance { effects: [a, b] },
                CoordinateTarget::Variance { effect },
            ) => a == effect && b == effect,
            (_, CoordinateTarget::Label(_)) => false,
            (own, other) => own == other,
        }
    }
}

impl ChartCoordinate {
    /// Whether `target` is this place of the chart on a plan of the same model that holds other
    /// things: a diagonal factor entry is a variance on one and a factor entry on the other,
    /// with the same number at both.
    pub fn is_same_place(&self, target: &CoordinateTarget) -> bool {
        let place = |target: &CoordinateTarget| match target {
            CoordinateTarget::Variance { effect } => CoordinateTarget::CovarianceFactor {
                effects: [effect.clone(), effect.clone()],
            },
            other => other.clone(),
        };
        self.is_named_by(target) || place(&self.target) == place(target)
    }
}

/// A validation error's own sentence, without the prefix its `Display` adds.
fn message(error: &MantraError) -> String {
    match error {
        MantraError::Validation(text) => text.clone(),
        other => other.to_string(),
    }
}

/// The labels of `coordinates`, for a report.
pub fn labels_of(coordinates: &[ChartCoordinate]) -> Vec<String> {
    coordinates
        .iter()
        .map(|coordinate| coordinate.label.clone())
        .collect()
}

/// A number and the scale it is on.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum ScaledValue {
    /// The parameter's own value, or a variance.
    Natural(f64),
    /// The coordinate's value on its chart.
    Chart(f64),
    /// A bare number of an older document, whose scale was the chart's by convention. It opens,
    /// and is refused where it is resolved.
    Unstated(f64),
}

/// [`ScaledValue`] as a document writes it.
#[derive(Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
#[schemars(rename = "ScaledValue")]
enum WrittenValue {
    /// The parameter's own value, or a variance.
    Natural(f64),
    /// The coordinate's value on its chart: a log, a logit, a factor entry.
    Chart(f64),
}

impl ScaledValue {
    /// The number as written.
    pub fn number(self) -> f64 {
        match self {
            Self::Natural(value) | Self::Chart(value) | Self::Unstated(value) => value,
        }
    }

    /// The coordinate's value.
    pub fn resolve(self, coordinate: &ChartCoordinate) -> Result<f64> {
        let chart = match self {
            Self::Natural(value) => coordinate.chart_of_natural(value)?,
            Self::Chart(value) => value,
            Self::Unstated(value) => {
                return Err(MantraError::Validation(format!(
                    "{}: {value} states no scale; write {{\"natural\": ...}} for its own value or \
                     {{\"chart\": {value}}} for its value on the {}",
                    coordinate.target,
                    coordinate.scale_name()
                )))
            }
        };
        if !chart.is_finite() {
            return Err(MantraError::Validation(format!(
                "{}: {} is not a finite coordinate",
                coordinate.target,
                self.number()
            )));
        }
        Ok(chart)
    }
}

impl Serialize for ScaledValue {
    fn serialize<S: Serializer>(&self, serializer: S) -> std::result::Result<S::Ok, S::Error> {
        match *self {
            Self::Natural(value) => WrittenValue::Natural(value).serialize(serializer),
            Self::Chart(value) => WrittenValue::Chart(value).serialize(serializer),
            Self::Unstated(value) => serializer.serialize_f64(value),
        }
    }
}

impl<'de> Deserialize<'de> for ScaledValue {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> std::result::Result<Self, D::Error> {
        let value = serde_json::Value::deserialize(deserializer)?;
        if let Some(number) = value.as_f64() {
            return Ok(Self::Unstated(number));
        }
        match serde_json::from_value::<WrittenValue>(value).map_err(serde::de::Error::custom)? {
            WrittenValue::Natural(value) => Ok(Self::Natural(value)),
            WrittenValue::Chart(value) => Ok(Self::Chart(value)),
        }
    }
}

impl JsonSchema for ScaledValue {
    fn schema_name() -> std::borrow::Cow<'static, str> {
        "ScaledValue".into()
    }

    fn json_schema(generator: &mut schemars::SchemaGenerator) -> schemars::Schema {
        WrittenValue::json_schema(generator)
    }
}

/// Several numbers on one stated scale.
#[derive(Debug, Clone, PartialEq)]
pub enum ScaledValues {
    /// The parameter's own values, or variances.
    Natural(Vec<f64>),
    /// The coordinate's values on its chart.
    Chart(Vec<f64>),
    /// A bare list of an older document: it opens, and is refused where it is resolved.
    Unstated(Vec<f64>),
}

/// [`ScaledValues`] as a document writes it.
#[derive(Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
#[schemars(rename = "ScaledValues")]
enum WrittenValues {
    /// The parameter's own values, or variances.
    Natural(Vec<f64>),
    /// The coordinate's values on its chart: logs, logits, factor entries.
    Chart(Vec<f64>),
}

impl ScaledValues {
    /// The numbers as written.
    pub fn numbers(&self) -> &[f64] {
        match self {
            Self::Natural(values) | Self::Chart(values) | Self::Unstated(values) => values,
        }
    }

    /// The coordinate's values, in order.
    pub fn resolve(&self, coordinate: &ChartCoordinate) -> Result<Vec<f64>> {
        let scaled = |value: f64| match self {
            Self::Natural(_) => ScaledValue::Natural(value),
            Self::Chart(_) => ScaledValue::Chart(value),
            Self::Unstated(_) => ScaledValue::Unstated(value),
        };
        self.numbers()
            .iter()
            .map(|&value| scaled(value).resolve(coordinate))
            .collect()
    }
}

impl Serialize for ScaledValues {
    fn serialize<S: Serializer>(&self, serializer: S) -> std::result::Result<S::Ok, S::Error> {
        match self {
            Self::Natural(values) => WrittenValues::Natural(values.clone()).serialize(serializer),
            Self::Chart(values) => WrittenValues::Chart(values.clone()).serialize(serializer),
            Self::Unstated(values) => values.serialize(serializer),
        }
    }
}

impl<'de> Deserialize<'de> for ScaledValues {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> std::result::Result<Self, D::Error> {
        let value = serde_json::Value::deserialize(deserializer)?;
        let read = if value.is_array() {
            serde_json::from_value(value).map(Self::Unstated)
        } else {
            serde_json::from_value(value).map(|written| match written {
                WrittenValues::Natural(values) => Self::Natural(values),
                WrittenValues::Chart(values) => Self::Chart(values),
            })
        };
        read.map_err(serde::de::Error::custom)
    }
}

impl JsonSchema for ScaledValues {
    fn schema_name() -> std::borrow::Cow<'static, str> {
        "ScaledValues".into()
    }

    fn json_schema(generator: &mut schemars::SchemaGenerator) -> schemars::Schema {
        WrittenValues::json_schema(generator)
    }
}

/// The sides of a coordinate's range and the scale they are on. A side that is `null` is open.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum CoordinateRange {
    /// The parameter's own values, or variances.
    Natural([Option<f64>; 2]),
    /// Natural values less the start's.
    NaturalOffset([Option<f64>; 2]),
    /// Values on the coordinate's chart.
    Chart([Option<f64>; 2]),
    /// Chart values less the start's.
    ChartOffset([Option<f64>; 2]),
}

/// [`CoordinateRange`] as a document writes it.
#[derive(Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
#[schemars(rename = "CoordinateRange")]
enum WrittenRange {
    /// `[low, high]`, the parameter's own values, or variances. A `null` side is open.
    Natural([Option<f64>; 2]),
    /// `[low, high]`, natural values less the start's. A `null` side is open.
    NaturalOffset([Option<f64>; 2]),
    /// `[low, high]` on the coordinate's chart (a log, a logit, a factor entry). A `null` side is
    /// open.
    #[serde(alias = "absolute")]
    Chart([Option<f64>; 2]),
    /// `[low, high]`, chart values less the start's. A `null` side is open.
    #[serde(alias = "offset")]
    ChartOffset([Option<f64>; 2]),
}

/// The range of an exploration axis as documents before v1alpha2 of its request wrote it.
#[derive(Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
enum OldAxisRange {
    ChartOffsetFromAnchor { min: f64, max: f64 },
    ChartAbsolute { min: f64, max: f64 },
}

impl CoordinateRange {
    pub fn natural(low: f64, high: f64) -> Self {
        Self::Natural([Some(low), Some(high)])
    }

    pub fn natural_offset(low: f64, high: f64) -> Self {
        Self::NaturalOffset([Some(low), Some(high)])
    }

    pub fn chart(low: f64, high: f64) -> Self {
        Self::Chart([Some(low), Some(high)])
    }

    pub fn chart_offset(low: f64, high: f64) -> Self {
        Self::ChartOffset([Some(low), Some(high)])
    }

    /// The sides as written.
    pub fn declared(&self) -> [Option<f64>; 2] {
        match *self {
            Self::Natural(sides)
            | Self::NaturalOffset(sides)
            | Self::Chart(sides)
            | Self::ChartOffset(sides) => sides,
        }
    }

    /// Whether the sides are numbers in order, without a chart: what a request checks alone.
    pub fn validate(&self, what: &str) -> Result<()> {
        let sides = self.declared();
        let refuse = |reason: String| Err(MantraError::Validation(format!("{what}: {reason}")));
        if sides.iter().flatten().any(|side| !side.is_finite()) {
            return refuse("a side of a range is a finite number, or null where it is open".into());
        }
        match sides {
            [None, None] => refuse("a range with two open sides states nothing".into()),
            [Some(low), Some(high)] if low >= high => {
                refuse(format!("the range [{low}, {high}] is empty"))
            }
            _ => Ok(()),
        }
    }

    /// The sides on the coordinate's chart, the lower one first, with the coordinate at `start`.
    pub fn sides(&self, coordinate: &ChartCoordinate, start: f64) -> Result<[Option<f64>; 2]> {
        self.validate(&coordinate.target.to_string())?;
        let on_chart = |side: Option<f64>, origin: f64| {
            side.map(|side| coordinate.chart_of_natural(origin + side))
                .transpose()
        };
        let [first, second] = match *self {
            Self::Chart(sides) => return Ok(sides),
            Self::ChartOffset(sides) => return Ok(sides.map(|side| side.map(|side| start + side))),
            Self::Natural([low, high]) => [on_chart(low, 0.0)?, on_chart(high, 0.0)?],
            Self::NaturalOffset([low, high]) => {
                if let Some(reason) = coordinate.no_natural_value() {
                    return Err(MantraError::Validation(format!(
                        "{} takes no natural range: {reason}; write it on the chart instead",
                        coordinate.target
                    )));
                }
                let origin = coordinate.natural(start).ok_or_else(|| {
                    MantraError::Validation(format!(
                        "{} has no natural value at its start",
                        coordinate.target
                    ))
                })?;
                [on_chart(low, origin)?, on_chart(high, origin)?]
            }
        };
        Ok(if coordinate.is_decreasing() {
            [second, first]
        } else {
            [first, second]
        })
    }

    /// [`Self::sides`] for a reader that needs both.
    pub fn both_sides(&self, coordinate: &ChartCoordinate, start: f64) -> Result<[f64; 2]> {
        match self.sides(coordinate, start)? {
            [Some(low), Some(high)] => Ok([low, high]),
            _ => Err(MantraError::Validation(format!(
                "{}: the range needs both sides here",
                coordinate.target
            ))),
        }
    }
}

impl Serialize for CoordinateRange {
    fn serialize<S: Serializer>(&self, serializer: S) -> std::result::Result<S::Ok, S::Error> {
        match *self {
            Self::Natural(sides) => WrittenRange::Natural(sides),
            Self::NaturalOffset(sides) => WrittenRange::NaturalOffset(sides),
            Self::Chart(sides) => WrittenRange::Chart(sides),
            Self::ChartOffset(sides) => WrittenRange::ChartOffset(sides),
        }
        .serialize(serializer)
    }
}

impl<'de> Deserialize<'de> for CoordinateRange {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> std::result::Result<Self, D::Error> {
        let value = serde_json::Value::deserialize(deserializer)?;
        if value.get("kind").is_some() {
            return match serde_json::from_value(value).map_err(serde::de::Error::custom)? {
                OldAxisRange::ChartOffsetFromAnchor { min, max } => {
                    Ok(Self::chart_offset(min, max))
                }
                OldAxisRange::ChartAbsolute { min, max } => Ok(Self::chart(min, max)),
            };
        }
        match serde_json::from_value::<WrittenRange>(value).map_err(serde::de::Error::custom)? {
            WrittenRange::Natural(sides) => Ok(Self::Natural(sides)),
            WrittenRange::NaturalOffset(sides) => Ok(Self::NaturalOffset(sides)),
            WrittenRange::Chart(sides) => Ok(Self::Chart(sides)),
            WrittenRange::ChartOffset(sides) => Ok(Self::ChartOffset(sides)),
        }
    }
}

impl JsonSchema for CoordinateRange {
    fn schema_name() -> std::borrow::Cow<'static, str> {
        "CoordinateRange".into()
    }

    fn json_schema(generator: &mut schemars::SchemaGenerator) -> schemars::Schema {
        WrittenRange::json_schema(generator)
    }
}

/// One block of a chart. A chart is an order of these.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ChartBlock {
    Fixed,
    Omega,
    Frem,
    Pi,
    Rho,
    GroupSigma { tier: usize },
    Residual,
    MixtureWeights,
}

/// The index of the coordinate `target` names. `reader` begins every refusal; `plan`, where the
/// caller has one, lets a refusal say why a declared thing has no coordinate.
pub fn find_coordinate(
    reader: &str,
    coordinates: &[ChartCoordinate],
    plan: Option<&ExecutableModelPlan>,
    target: &CoordinateTarget,
) -> Result<usize> {
    if let Some(index) = coordinates.iter().position(|c| c.is_named_by(target)) {
        return Ok(index);
    }
    let refuse = |reason: String| Err(MantraError::Validation(format!("{reader}: {reason}")));
    if let CoordinateTarget::Label(label) = target {
        let meant: Vec<String> = coordinates
            .iter()
            .filter(|c| c.label == *label || c.target.to_string() == *label)
            .map(|c| c.target.as_json())
            .collect();
        return refuse(match meant.as_slice() {
            [] => format!(
                "\"{label}\" is not how a coordinate is named; name the declared parameter or \
                 random effect. The model's coordinates are {}",
                listing(coordinates)
            ),
            [one] => format!(
                "\"{label}\" is a coordinate label, which a request no longer takes; write \
                 {one}"
            ),
            several => format!(
                "\"{label}\" is a coordinate label, which a request no longer takes, and it fits \
                 {} coordinates; write the one you mean: {}",
                several.len(),
                several.join(" or ")
            ),
        });
    }
    if let CoordinateTarget::Variance { effect } = target {
        let own = CoordinateTarget::CovarianceFactor {
            effects: [effect.clone(), effect.clone()],
        };
        if coordinates.iter().any(|c| c.is_named_by(&own)) {
            return refuse(format!(
                "{} covaries with an earlier effect of its block, so its variance is a function \
                 of several coordinates and none of them; its diagonal factor entry is {}",
                effect.0,
                own.as_json()
            ));
        }
    }
    if let Some(reason) = plan.and_then(|plan| plan.why_no_coordinate(target)) {
        return refuse(reason);
    }
    // An id nothing declares that is a coordinate's label: the label was typed as if it were one.
    if let CoordinateTarget::Parameter { id } = target {
        if let Some(meant) = coordinates.iter().find(|c| c.label == id.0) {
            return refuse(format!(
                "no parameter is called {}; to name {}, write {}",
                id.0,
                meant.describe(),
                meant.target.as_json()
            ));
        }
    }
    refuse(format!(
        "the model has no coordinate for {target}; it has {}",
        listing(coordinates)
    ))
}

/// The coordinates in words, cut where there are many.
fn listing(coordinates: &[ChartCoordinate]) -> String {
    let mut listed: Vec<String> = coordinates
        .iter()
        .take(LISTED)
        .map(ChartCoordinate::describe)
        .collect();
    if coordinates.is_empty() {
        return "none".into();
    }
    if coordinates.len() > LISTED {
        listed.push(format!("{} more", coordinates.len() - LISTED));
    }
    listed.join(", ")
}

/// Pushes the coordinates of one covariance's log-Cholesky chart: `entries` are its free lower
/// entries as positions into `effects`, `covariance` the matrix they factor.
fn push_factor_coordinates(
    out: &mut Vec<ChartCoordinate>,
    effects: &[SemanticId],
    entries: &[(usize, usize)],
    covariance: &[Vec<f64>],
    label: impl Fn(usize, usize) -> String,
) {
    for &(a, b) in entries {
        // A row with no free entry and no held covariance before its diagonal: the diagonal entry
        // is the effect's standard deviation.
        let alone = a == b
            && !entries.iter().any(|&(row, column)| row == a && column < a)
            && covariance
                .get(a)
                .is_none_or(|row| row[..a].iter().all(|&cell| cell == 0.0));
        let (target, law) = if alone {
            (
                CoordinateTarget::Variance {
                    effect: effects[a].clone(),
                },
                ChartLaw::LogStandardDeviation,
            )
        } else {
            (
                CoordinateTarget::CovarianceFactor {
                    effects: [effects[a].clone(), effects[b].clone()],
                },
                if a == b {
                    ChartLaw::LogFactorDiagonal
                } else {
                    ChartLaw::FactorEntry
                },
            )
        };
        out.push(ChartCoordinate {
            target,
            law,
            label: label(a, b),
        });
    }
}

/// The ids at `indices`.
fn selected(ids: &[SemanticId], indices: &[usize]) -> Vec<SemanticId> {
    indices.iter().map(|&index| ids[index].clone()).collect()
}

impl ExecutableModelPlan {
    /// A Laplace closure's theta order: `[fixed; residual; omega; frem; pi; rho; sigma_group per
    /// tier]`. Blocks the plan does not have are empty.
    pub fn theta_blocks(&self) -> Vec<ChartBlock> {
        let mut blocks = vec![
            ChartBlock::Fixed,
            ChartBlock::Residual,
            ChartBlock::Omega,
            ChartBlock::Frem,
            ChartBlock::Pi,
            ChartBlock::Rho,
        ];
        blocks.extend((0..self.group_chain.len()).map(|tier| ChartBlock::GroupSigma { tier }));
        blocks
    }

    /// The coordinates of the chart whose blocks are `blocks`, in that order: what every reader
    /// of a coordinate's name, scale or natural value takes it from.
    pub fn chart_coordinates(&self, blocks: &[ChartBlock]) -> Vec<ChartCoordinate> {
        let mut out = Vec::new();
        for block in blocks {
            match *block {
                ChartBlock::Fixed => {
                    out.extend(self.free_fixed_parameter_ids().iter().map(|id| {
                        ChartCoordinate::of_parameter(id, self.compiled_parameter_domain(id))
                    }));
                }
                ChartBlock::Residual => {
                    out.extend(self.free_residual_parameter_ids().iter().map(|id| {
                        ChartCoordinate::of_parameter(id, self.residual_coordinate_domain(id))
                    }));
                }
                ChartBlock::Omega => push_factor_coordinates(
                    &mut out,
                    &selected(&self.eta_ids, &self.omega_free_indices()),
                    &self.omega_free_coordinate_entries(),
                    &self.free_omega_matrix(),
                    |a, b| format!("omega_log_cholesky_{a}_{b}"),
                ),
                ChartBlock::Frem => self.push_frem_coordinates(&mut out),
                ChartBlock::Pi => {
                    if let Some(occasion) = &self.occasion_block {
                        push_factor_coordinates(
                            &mut out,
                            &selected(&occasion.kappa_ids, &self.pi_free_indices()),
                            &self.pi_free_coordinate_entries(),
                            &self.free_pi_matrix(),
                            |a, b| format!("pi_log_cholesky_{a}_{b}"),
                        );
                    }
                }
                ChartBlock::Rho => {
                    if let Some(period) = &self.period_block {
                        push_factor_coordinates(
                            &mut out,
                            &selected(&period.kappa_ids, &self.rho_free_indices()),
                            &self.rho_free_coordinate_entries(),
                            &self.free_rho_matrix(),
                            |a, b| format!("rho_log_cholesky_{a}_{b}"),
                        );
                    }
                }
                ChartBlock::GroupSigma { tier } => {
                    if let Some(compiled) = self.group_chain.get(tier) {
                        let single = self.group_chain.len() == 1;
                        push_factor_coordinates(
                            &mut out,
                            &selected(&compiled.group_effect_ids, &self.group_free_indices(tier)),
                            &self.group_free_coordinate_entries(tier),
                            &self.free_group_matrix(tier),
                            |a, b| {
                                if single {
                                    format!("sigma_group_log_cholesky_{a}_{b}")
                                } else {
                                    format!("sigma_tier{tier}_log_cholesky_{a}_{b}")
                                }
                            },
                        );
                    }
                }
                ChartBlock::MixtureWeights => self.push_weight_coordinates(&mut out),
            }
        }
        out
    }

    /// A FREM plan's covariate block, in [`crate::frem::CompiledFremBlock::coordinates`]' order.
    fn push_frem_coordinates(&self, out: &mut Vec<ChartCoordinate>) {
        let Some(block) = self.frem() else {
            return;
        };
        let real = |id: &SemanticId, label: String| ChartCoordinate {
            target: CoordinateTarget::Parameter { id: id.clone() },
            law: ChartLaw::Domain(ParameterDomain::Real),
            label,
        };
        for k in block.free_means() {
            let covariate = &block.covariates[k];
            out.push(real(
                &covariate.mean,
                format!("frem_mean_{}", covariate.covariate.0),
            ));
        }
        if let Some(categories) = &block.categories {
            for index in block.free_shifts() {
                let id = &categories.shifts[index].parameter;
                out.push(real(id, format!("frem_shift_{}", id.0)));
            }
        }
        for k in block.free_thresholds() {
            let covariate = &block.covariates[k];
            let name = &covariate.covariate.0;
            let ordinal = covariate.ordinal.as_ref().expect("an ordinal covariate");
            for (index, id) in ordinal.thresholds.iter().enumerate() {
                out.push(if index == 0 {
                    real(id, format!("frem_threshold_{name}_1"))
                } else {
                    ChartCoordinate {
                        target: CoordinateTarget::Parameter { id: id.clone() },
                        law: ChartLaw::LogGap,
                        label: format!("frem_threshold_log_gap_{name}_{}", index + 1),
                    }
                });
            }
        }
        // The joint factor's covariate rows: the response effects, then the covariates'.
        let effects: Vec<SemanticId> = self.eta_ids[..block.response_dimension]
            .iter()
            .cloned()
            .chain(block.covariates.iter().map(|c| c.effect.clone()))
            .collect();
        push_factor_coordinates(out, &effects, &block.factor_entries, &[], |a, b| {
            format!("frem_log_cholesky_{a}_{b}")
        });
    }

    /// A fitted mixture's weights, all but the last class: a declared mixture's by class, a FREM
    /// cell table's by the logit parameter each one is.
    fn push_weight_coordinates(&self, out: &mut Vec<ChartCoordinate>) {
        let Some(mixture) = self
            .population_mixture
            .as_ref()
            .filter(|mixture| matches!(mixture.weights, MixtureWeights::Fit { .. }))
        else {
            return;
        };
        let logits = self
            .frem()
            .and_then(|block| block.categories.as_ref())
            .map(|categories| &categories.logits);
        for a in 0..mixture.classes.len().saturating_sub(1) {
            let label = format!("mixture_weight_phi_{a}");
            out.push(match logits.and_then(|logits| logits.get(a)) {
                Some(logit) => ChartCoordinate {
                    target: CoordinateTarget::Parameter { id: logit.clone() },
                    law: ChartLaw::Domain(ParameterDomain::Real),
                    label,
                },
                None => ChartCoordinate {
                    target: CoordinateTarget::MixtureWeight {
                        class: mixture.classes[a].id.clone(),
                    },
                    law: ChartLaw::LogWeightRatio,
                    label,
                },
            });
        }
    }

    /// Why a declared thing has no coordinate, where the plan can say: it is held, or a
    /// relation determines it, or it repeats another effect.
    pub fn why_no_coordinate(&self, target: &CoordinateTarget) -> Option<String> {
        match target {
            CoordinateTarget::Parameter { id } => {
                if let Some(relation) = self.relation_of(id) {
                    return Some(format!(
                        "{} is the dependent of parameter relation {}, so it is no coordinate; \
                         name the relation's source or auxiliary",
                        id.0, relation.id.0
                    ));
                }
                self.model
                    .parameters
                    .iter()
                    .any(|parameter| parameter.id == *id)
                    .then(|| {
                        format!(
                            "{} is declared but is no coordinate of this fit: it is held, or \
                             nothing the chart moves reads it",
                            id.0
                        )
                    })
            }
            CoordinateTarget::Variance { effect } => self.why_no_effect_coordinate(effect),
            CoordinateTarget::CovarianceFactor { effects } => effects
                .iter()
                .find_map(|effect| self.why_no_effect_coordinate(effect))
                .or_else(|| {
                    // Both effects move and the entry does not: the cell itself is what is held.
                    let [a, b] = effects;
                    let declared = |effect| self.eta_ids.contains(effect);
                    (a != b && declared(a) && declared(b)).then(|| {
                        format!(
                            "the covariance of {} and {} is held, or the model gives them none, \
                             so its factor entry is no coordinate of this fit",
                            a.0, b.0
                        )
                    })
                }),
            CoordinateTarget::Covariance { effects } => {
                let held = effects
                    .iter()
                    .find_map(|effect| self.why_no_effect_coordinate(effect));
                let [a, b] = effects;
                let declared = |effect| self.eta_ids.contains(effect);
                held.or_else(|| {
                    (declared(a) && declared(b)).then(|| {
                        let entry = CoordinateTarget::CovarianceFactor {
                            effects: effects.clone(),
                        };
                        format!(
                            "{target} is a function of several coordinates, or of none, and is \
                             not one itself; the factor entry of the two effects is {}",
                            entry.as_json()
                        )
                    })
                })
            }
            CoordinateTarget::MixtureWeight { .. } | CoordinateTarget::Label(_) => None,
        }
    }

    fn why_no_effect_coordinate(&self, effect: &SemanticId) -> Option<String> {
        let index = self.eta_ids.iter().position(|id| id == effect)?;
        let replica = self.omega_replicas.iter().find_map(|replica| {
            let place = replica.replica_indices.iter().position(|&i| i == index)?;
            replica.source_indices.get(place).copied()
        });
        if let Some(source) = replica {
            return Some(format!(
                "{} takes the variance of {} (`same`), so it is no coordinate of its own; name {}",
                effect.0, self.eta_ids[source].0, self.eta_ids[source].0
            ));
        }
        (!self.omega_free_indices().contains(&index))
            .then(|| format!("{} is held, so it is no coordinate of this fit", effect.0))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_target_is_written_on_a_command_line_by_what_it_is() {
        let read = |text: &str| text.parse::<CoordinateTarget>();
        assert_eq!(read("CL"), Ok(CoordinateTarget::parameter("CL")));
        // A name that looks like a label is a name.
        assert_eq!(read(" log_CL "), Ok(CoordinateTarget::parameter("log_CL")));
        assert_eq!(read("variance(B)"), Ok(CoordinateTarget::variance("B")));
        assert_eq!(
            read("factor(B, A)"),
            Ok(CoordinateTarget::covariance_factor("B", "A"))
        );
        assert_eq!(
            read("covariance(B,A)").unwrap().to_string(),
            "the covariance of B and A"
        );
        assert_eq!(
            read("weight(SLOW)"),
            Ok(CoordinateTarget::mixture_weight("SLOW"))
        );
        let written = CoordinateTarget::covariance_factor("B", "A").as_json();
        assert_eq!(
            read(&written),
            Ok(CoordinateTarget::covariance_factor("B", "A"))
        );
        for bad in ["", "variance(B", "variance(A, B)", "omega(0, 0)", "{}"] {
            assert!(read(bad).is_err(), "{bad}");
        }
    }

    #[test]
    fn a_label_typed_as_an_id_is_refused_with_the_id_it_stands_for() {
        let plan = oral();
        let chart = plan.chart_coordinates(&[ChartBlock::Fixed]);
        let label = chart[0].label.clone();
        let error = find_coordinate(
            "reader",
            &chart,
            Some(&plan),
            &CoordinateTarget::parameter(label.as_str()),
        )
        .unwrap_err()
        .to_string();
        assert!(
            error.contains("no parameter is called") && error.contains(&chart[0].target.as_json()),
            "{error}"
        );
    }

    fn oral() -> ExecutableModelPlan {
        crate::load_model_package(include_bytes!(
            "../../../fixtures/one_compartment_oral.model.json"
        ))
        .unwrap()
        .package
        .scientific_model
        .compile()
        .unwrap()
    }

    fn domain(id: &str, domain: ParameterDomain) -> ChartCoordinate {
        ChartCoordinate::of_parameter(&SemanticId(id.into()), domain)
    }

    const DOMAINS: [(ParameterDomain, f64); 6] = [
        (ParameterDomain::Real, -1.5),
        (ParameterDomain::Positive, 2.5),
        (ParameterDomain::Nonnegative, 2.25),
        (
            ParameterDomain::Bounded {
                lower: 0.0,
                upper: 1.0,
            },
            0.5,
        ),
        (ParameterDomain::GreaterThan { lower: 1.0 }, 3.0),
        (ParameterDomain::LessThan { upper: 4.0 }, 1.0),
    ];

    /// A covariance names a cell of the natural chart and nothing of a fit's, where the refusal
    /// gives the factor entry; a factor entry never names a covariance.
    #[test]
    fn a_covariance_is_not_a_factor_entry() {
        let id = |text: &str| SemanticId(text.into());
        let pair = |a: &str, b: &str| [id(a), id(b)];
        let covariance = |a: &str, b: &str| CoordinateTarget::Covariance {
            effects: pair(a, b),
        };
        let cell = |a: &str, b: &str| ChartCoordinate {
            target: covariance(a, b),
            law: ChartLaw::Domain(ParameterDomain::Real),
            label: String::new(),
        };
        let factor = CoordinateTarget::CovarianceFactor {
            effects: pair("A", "A"),
        };
        assert!(cell("B", "A").is_named_by(&covariance("A", "B")));
        assert!(cell("A", "A").is_named_by(&CoordinateTarget::variance("A")));
        assert!(!cell("A", "A").is_named_by(&factor));
        assert!(!cell("B", "A").is_named_by(&CoordinateTarget::variance("A")));
        assert_eq!(covariance("A", "A").to_string(), "the variance of A");
        let written = covariance("B", "A").as_json();
        assert_eq!(written, r#"{"kind":"covariance","effects":["B","A"]}"#);
        let read: CoordinateTarget = serde_json::from_str(&written).unwrap();
        assert_eq!(read, covariance("B", "A"));
        let plan = oral();
        let effect = plan.eta_ids[0].0.clone();
        let coordinates = plan.chart_coordinates(&plan.theta_blocks());
        // One effect alone: its variance is the coordinate, whichever way it is written.
        let own = covariance(&effect, &effect);
        assert!(find_coordinate("r", &coordinates, Some(&plan), &own).is_ok());
    }

    #[test]
    fn a_label_is_built_by_the_fits_own_order_and_never_differs_from_the_plans() {
        let plan = oral();
        let coordinates =
            plan.chart_coordinates(&[ChartBlock::Fixed, ChartBlock::Residual, ChartBlock::Omega]);
        let mut expected = plan.free_fixed_coordinate_labels();
        expected.extend(plan.free_residual_coordinate_labels());
        expected.extend(
            plan.omega_free_coordinate_entries()
                .iter()
                .map(|(a, b)| format!("omega_log_cholesky_{a}_{b}")),
        );
        assert_eq!(labels_of(&coordinates), expected);
    }

    #[test]
    fn a_natural_value_and_its_coordinate_are_inverses_on_every_domain() {
        for (chart, value) in DOMAINS {
            let coordinate = domain("P", chart);
            let at = coordinate.chart_of_natural(value).unwrap();
            assert!((coordinate.natural(at).unwrap() - value).abs() < 1e-12);
            assert!((at - chart.to_coordinate(value).unwrap()).abs() < 1e-15);
        }
    }

    #[test]
    fn a_natural_range_is_ordered_on_every_chart() {
        for (chart, value) in DOMAINS {
            let coordinate = domain("P", chart);
            let start = coordinate.chart_of_natural(value).unwrap();
            let [low, high] = CoordinateRange::natural_offset(-0.1, 0.2)
                .both_sides(&coordinate, start)
                .unwrap();
            assert!(
                low < start && start < high,
                "{chart:?}: {low} {start} {high}"
            );
            let mut ends = [
                coordinate.natural(low).unwrap() - value,
                coordinate.natural(high).unwrap() - value,
            ];
            ends.sort_by(f64::total_cmp);
            assert!((ends[0] + 0.1).abs() < 1e-12 && (ends[1] - 0.2).abs() < 1e-12);
        }
    }

    #[test]
    fn an_open_side_of_a_decreasing_chart_changes_place() {
        let coordinate = domain("P", ParameterDomain::LessThan { upper: 4.0 });
        // P >= 1 is coordinate <= ln 3.
        let sides = CoordinateRange::Natural([Some(1.0), None])
            .sides(&coordinate, 0.0)
            .unwrap();
        assert_eq!(sides, [None, Some(math::ln(3.0))]);
    }

    #[test]
    fn a_variance_is_natural_only_where_one_coordinate_decides_it() {
        let effects = ["other", "ETA_CL", "x"].map(|id| SemanticId(id.into()));
        let entries = [(0, 0), (1, 0), (1, 1), (2, 2)];
        let covariance = vec![
            vec![0.09, 0.01, 0.0],
            vec![0.01, 0.04, 0.0],
            vec![0.0, 0.0, 0.25],
        ];
        let mut coordinates = Vec::new();
        push_factor_coordinates(&mut coordinates, &effects, &entries, &covariance, |a, b| {
            format!("{a}{b}")
        });
        assert_eq!(coordinates[0].target, CoordinateTarget::variance("other"));
        assert_eq!(
            coordinates[1].target,
            CoordinateTarget::covariance_factor("ETA_CL", "other")
        );
        assert_eq!(
            coordinates[2].target,
            CoordinateTarget::covariance_factor("ETA_CL", "ETA_CL")
        );
        assert_eq!(coordinates[3].target, CoordinateTarget::variance("x"));
        let variance = coordinates[3].natural(math::ln(0.5)).unwrap();
        assert!((variance - 0.25).abs() < 1e-15);
        assert!(coordinates[2].natural(0.0).is_none());

        let find = |target| find_coordinate("fit", &coordinates, None, &target);
        assert_eq!(
            find(CoordinateTarget::covariance_factor("other", "ETA_CL")).unwrap(),
            1
        );
        assert_eq!(
            find(CoordinateTarget::covariance_factor("x", "x")).unwrap(),
            3
        );
        let refusal = find(CoordinateTarget::variance("ETA_CL"))
            .unwrap_err()
            .to_string();
        assert!(refusal.contains("covariance_factor"), "{refusal}");
        let refusal = CoordinateRange::natural(0.01, 1.0)
            .sides(&coordinates[2], 0.0)
            .unwrap_err()
            .to_string();
        assert!(refusal.contains("several coordinates"), "{refusal}");
    }

    /// A held covariance is no free entry, and the row's diagonal is still not its variance.
    #[test]
    fn a_held_covariance_keeps_a_diagonal_entry_from_being_a_variance() {
        let effects = ["a", "b"].map(|id| SemanticId(id.into()));
        let mut coordinates = Vec::new();
        push_factor_coordinates(
            &mut coordinates,
            &effects,
            &[(0, 0), (1, 1)],
            &[vec![0.09, 0.01], vec![0.01, 0.04]],
            |a, b| format!("{a}{b}"),
        );
        assert_eq!(coordinates[1].law, ChartLaw::LogFactorDiagonal);
    }

    #[test]
    fn a_label_is_refused_with_what_to_write_and_never_guessed() {
        let coordinates = [
            domain("log_CL", ParameterDomain::Real),
            domain("CL", ParameterDomain::Positive),
            domain("V", ParameterDomain::Positive),
        ];
        let refusal = |target: CoordinateTarget| {
            find_coordinate("fit", &coordinates, None, &target)
                .unwrap_err()
                .to_string()
        };
        // Two coordinates print as `log_CL`; a first match would take the wrong one.
        let both = refusal(CoordinateTarget::Label("log_CL".into()));
        assert!(
            both.contains(r#"{"kind":"parameter","id":"log_CL"}"#),
            "{both}"
        );
        assert!(both.contains(r#"{"kind":"parameter","id":"CL"}"#), "{both}");
        let one = refusal(CoordinateTarget::Label("log_V".into()));
        assert!(
            one.contains(r#"write {"kind":"parameter","id":"V"}"#),
            "{one}"
        );
        assert!(refusal(CoordinateTarget::Label("nothing".into())).contains("CL (log scale)"));
        // The two are told apart by the declared id.
        let find =
            |id| find_coordinate("fit", &coordinates, None, &CoordinateTarget::parameter(id));
        assert_eq!(find("log_CL").unwrap(), 0);
        assert_eq!(find("CL").unwrap(), 1);
    }

    #[test]
    fn documents_read_and_write_the_typed_forms_and_open_the_old_ones() {
        for text in [
            r#"{"kind":"parameter","id":"CL"}"#,
            r#"{"kind":"variance","effect":"ETA_CL"}"#,
            r#"{"kind":"covariance_factor","effects":["a","b"]}"#,
            r#"{"kind":"mixture_weight","class":"slow"}"#,
            r#""log_CL""#,
        ] {
            let target: CoordinateTarget = serde_json::from_str(text).unwrap();
            assert_eq!(serde_json::to_string(&target).unwrap(), text);
        }
        assert!(serde_json::from_str::<CoordinateTarget>(
            r#"{"kind":"parameter","id":"CL","scale":1}"#
        )
        .is_err());
        for text in [
            r#"{"natural":[1.0,4.5]}"#,
            r#"{"natural_offset":[-1.0,null]}"#,
            r#"{"chart":[null,2.0]}"#,
            r#"{"chart_offset":[-1.0,1.0]}"#,
        ] {
            let range: CoordinateRange = serde_json::from_str(text).unwrap();
            assert_eq!(serde_json::to_string(&range).unwrap(), text);
        }
        for (old, new) in [
            (
                r#"{"absolute":[0.0,1.0]}"#,
                CoordinateRange::chart(0.0, 1.0),
            ),
            (
                r#"{"offset":[-1.0,1.0]}"#,
                CoordinateRange::chart_offset(-1.0, 1.0),
            ),
            (
                r#"{"kind":"chart_offset_from_anchor","min":-1.0,"max":1.0}"#,
                CoordinateRange::chart_offset(-1.0, 1.0),
            ),
            (
                r#"{"kind":"chart_absolute","min":0.0,"max":1.0}"#,
                CoordinateRange::chart(0.0, 1.0),
            ),
        ] {
            assert_eq!(serde_json::from_str::<CoordinateRange>(old).unwrap(), new);
        }
        let stated: ScaledValue = serde_json::from_str(r#"{"natural":2.0}"#).unwrap();
        let cl = domain("CL", ParameterDomain::Positive);
        assert!((stated.resolve(&cl).unwrap() - math::ln(2.0)).abs() < 1e-15);
        let bare: ScaledValue = serde_json::from_str("0.7").unwrap();
        assert!(bare
            .resolve(&cl)
            .unwrap_err()
            .to_string()
            .contains("no scale"));
    }

    #[test]
    fn a_held_parameter_says_it_is_held_rather_than_unknown() {
        let plan = oral();
        let id = plan.free_fixed_parameter_ids()[0].clone();
        let request =
            crate::held::HeldParameterRequest::new(vec![crate::held::HeldTarget::Parameter {
                id: id.clone(),
            }]);
        let resolved = crate::held::resolve_held_parameters(&plan.model, &request).unwrap();
        let held = plan.with_held_parameters(&resolved).unwrap();
        let coordinates = held.chart_coordinates(&[ChartBlock::Fixed]);
        let refusal = find_coordinate(
            "fit",
            &coordinates,
            Some(&held),
            &CoordinateTarget::Parameter { id },
        )
        .unwrap_err()
        .to_string();
        assert!(refusal.contains("held"), "{refusal}");
    }
}
