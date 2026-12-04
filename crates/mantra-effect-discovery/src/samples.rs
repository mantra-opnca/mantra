//! Typed samples of an effect function (`mantra.effect-samples/v1alpha1`): declared inputs paired
//! with a teacher's output on a declared chart, at declared evaluation contexts.
//!
//! A row is a value or a named state. A state (a missing input, a context the teacher has no
//! value at, a value outside a declared bound) is never a number, and such a row takes no part in
//! a regression; it is counted by its reason.

use mantra_types::{math, MantraError, Result};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

pub const SAMPLES_SCHEMA: &str = "mantra.effect-samples/v1alpha1";

/// The chart the target's value is stored on.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum TargetChart {
    Identity,
    /// `ln v`, for a positive target (a multiplicative effect).
    Log,
    /// `ln((v - lower) / (upper - v))`, for a target inside `(lower, upper)` (a bioavailability).
    Logit {
        lower: f64,
        upper: f64,
    },
}

impl TargetChart {
    /// The chart coordinate of a natural value; none outside the chart's domain.
    pub fn coordinate(&self, value: f64) -> Option<f64> {
        match *self {
            TargetChart::Identity => value.is_finite().then_some(value),
            TargetChart::Log => (value > 0.0 && value.is_finite()).then(|| math::ln(value)),
            TargetChart::Logit { lower, upper } => (value > lower && value < upper)
                .then(|| math::ln((value - lower) / (upper - value))),
        }
    }

    /// The natural value of a chart coordinate.
    pub fn value(&self, coordinate: f64) -> f64 {
        match *self {
            TargetChart::Identity => coordinate,
            TargetChart::Log => math::exp(coordinate),
            TargetChart::Logit { lower, upper } => {
                lower + (upper - lower) / (1.0 + math::exp(-coordinate))
            }
        }
    }
}

/// Whether the slot is evaluated once per subject or at each event it belongs to (#99).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum SlotScope {
    Continuous,
    EventScoped,
}

/// What becomes of the library's constant when a proposal is lowered.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum ConstantTreatment {
    /// A parameter of the lowered expression.
    Lowered,
    /// Not lowered: the slot multiplies (or adds to) a typical value the refit estimates, so a
    /// second constant would not be identified.
    Absorbed,
}

/// The slot the function fills and how its value is stored.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Target {
    /// The individual parameter whose expression is the function.
    pub individual_parameter: String,
    pub scope: SlotScope,
    pub chart: TargetChart,
    /// The unit of the natural value.
    pub unit: String,
    pub constant: ConstantTreatment,
}

/// Where an input's values come from.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum InputProvenance {
    BaselineCovariate {
        covariate: String,
    },
    /// A time-varying covariate at the row's event. The engine reads it under the model's own
    /// imputation rule through `read_through`, an individual parameter of the teacher model whose
    /// expression is exactly `covariate(<covariate>)`; a lowered term reads the covariate itself.
    SeriesCovariate {
        covariate: String,
        read_through: String,
    },
    /// An event-scoped individual parameter of the teacher model, evaluated from the state before
    /// the event the row belongs to.
    PreEventState {
        individual_parameter: String,
    },
    /// An endpoint's prediction at the row's record. Samples may carry one; the grammar has no
    /// slot expression that reads it, so a proposal over it cannot be lowered.
    Prediction {
        endpoint: String,
    },
}

/// A numeric input's declared bounds, or a categorical input's levels.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum InputKind {
    Numeric {
        #[serde(default, skip_serializing_if = "Option::is_none")]
        lower: Option<f64>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        upper: Option<f64>,
    },
    Categorical {
        levels: Vec<String>,
    },
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct InputDeclaration {
    pub id: String,
    pub provenance: InputProvenance,
    pub unit: String,
    pub domain: InputKind,
}

/// Why a row has no value.
#[derive(
    Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize, JsonSchema,
)]
#[serde(rename_all = "snake_case")]
pub enum RowState {
    MissingInput,
    UnavailableContext,
    OutOfBounds,
}

impl RowState {
    pub fn word(self) -> &'static str {
        match self {
            RowState::MissingInput => "missing_input",
            RowState::UnavailableContext => "unavailable_context",
            RowState::OutOfBounds => "out_of_bounds",
        }
    }
}

/// One input of one row.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum InputValue {
    Value { value: f64 },
    Level { level: String },
    State { state: RowState, reason: String },
}

/// The teacher's output at a row, on the target chart.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum Output {
    Value { value: f64 },
    State { state: RowState, reason: String },
}

/// The side of an event a row was evaluated on: the state before the record is applied, or after.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum EventSide {
    Before,
    After,
}

/// A resampling unit the teacher could not be evaluated for at all.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct FailedUnit {
    pub unit: String,
    pub reason: String,
}

/// Where a row was evaluated.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum RowContext {
    /// A subject's own baseline inputs.
    SubjectBaseline,
    /// A declared design point, not an observed subject.
    DesignPoint { index: usize },
    /// An event of a subject: its source record, its time on the events' axis, and the side of
    /// the record the row was evaluated on.
    Event {
        record: usize,
        time: f64,
        side: EventSide,
    },
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct SampleRow {
    /// The row's resampling unit (a subject id, or a declared group's).
    pub unit: String,
    pub context: RowContext,
    /// One per declared input, in declaration order.
    pub inputs: Vec<InputValue>,
    pub output: Output,
    /// A declared regression weight.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub weight: Option<f64>,
    /// The cross-fitting fold whose training fit produced the output.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub fold: Option<usize>,
    /// The teacher's standard error at the row on the chart, where one was computed: under
    /// cross-fitting, the delete-a-fold jackknife over the fold teachers.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub teacher_sd: Option<f64>,
}

/// One teacher fit of a cross-fitting fold.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct FoldFit {
    pub fold: usize,
    pub training_subjects: usize,
    pub converged: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub objective: Option<f64>,
    /// Why the fold has no usable teacher.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub failure: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct CrossFitting {
    pub folds: usize,
    pub seed: u64,
    pub fits: Vec<FoldFit>,
}

/// Which random effects the teacher was evaluated at.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum LatentTreatment {
    /// Every random effect at zero.
    Typical,
    /// Each subject's conditional mode.
    ConditionalModes,
}

/// The flexible function that was sampled, by digest.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Teacher {
    /// What the teacher is, in the caller's words (`network`, `restricted_cubic_spline`, ...).
    pub kind: String,
    pub model_hash: String,
    pub fit_digest: String,
    pub events_digest: String,
    pub latent: LatentTreatment,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cross_fitting: Option<CrossFitting>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct EffectSamples {
    pub schema_version: String,
    pub target: Target,
    pub inputs: Vec<InputDeclaration>,
    /// What a row's `unit` names (`subject`, or a group).
    pub resampling_unit: String,
    pub teacher: Teacher,
    pub rows: Vec<SampleRow>,
    /// Units with no row because their evaluation failed; they stay in every count of units.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub failed_units: Vec<FailedUnit>,
}

fn invalid(message: String) -> MantraError {
    MantraError::Validation(message)
}

impl EffectSamples {
    pub fn validate(&self) -> Result<()> {
        if self.schema_version != SAMPLES_SCHEMA {
            return Err(invalid(format!(
                "effect samples declare schema {:?}, not {SAMPLES_SCHEMA:?}",
                self.schema_version
            )));
        }
        if let TargetChart::Logit { lower, upper } = self.target.chart {
            if !(lower.is_finite() && upper.is_finite() && lower < upper) {
                return Err(invalid(format!(
                    "the target's logit chart needs finite bounds with lower < upper, not ({lower}, {upper})"
                )));
            }
        }
        if self.inputs.is_empty() {
            return Err(invalid("effect samples declare no input".into()));
        }
        for (k, input) in self.inputs.iter().enumerate() {
            if self.inputs[..k].iter().any(|other| other.id == input.id) {
                return Err(invalid(format!("input {:?} is declared twice", input.id)));
            }
            if let InputKind::Categorical { levels } = &input.domain {
                if levels.len() < 2 {
                    return Err(invalid(format!(
                        "categorical input {:?} declares fewer than two levels",
                        input.id
                    )));
                }
            }
        }
        for (index, row) in self.rows.iter().enumerate() {
            if row.inputs.len() != self.inputs.len() {
                return Err(invalid(format!(
                    "row {index} carries {} inputs for {} declared",
                    row.inputs.len(),
                    self.inputs.len()
                )));
            }
            for (input, value) in self.inputs.iter().zip(&row.inputs) {
                match (&input.domain, value) {
                    (_, InputValue::State { .. }) => {}
                    (InputKind::Numeric { lower, upper }, InputValue::Value { value }) => {
                        if !value.is_finite() {
                            return Err(invalid(format!(
                                "row {index}: input {:?} is not finite; a missing value is a state, never a number",
                                input.id
                            )));
                        }
                        if lower.is_some_and(|l| *value < l) || upper.is_some_and(|u| *value > u) {
                            return Err(invalid(format!(
                                "row {index}: input {:?} = {value} lies outside its declared bounds; such a row is the state out_of_bounds",
                                input.id
                            )));
                        }
                    }
                    (InputKind::Categorical { levels }, InputValue::Level { level }) => {
                        if !levels.contains(level) {
                            return Err(invalid(format!(
                                "row {index}: input {:?} has undeclared level {level:?}",
                                input.id
                            )));
                        }
                    }
                    (InputKind::Numeric { .. }, InputValue::Level { .. }) => {
                        return Err(invalid(format!(
                            "row {index}: numeric input {:?} carries a level",
                            input.id
                        )))
                    }
                    (InputKind::Categorical { .. }, InputValue::Value { .. }) => {
                        return Err(invalid(format!(
                            "row {index}: categorical input {:?} carries a number",
                            input.id
                        )))
                    }
                }
            }
            if let Output::Value { value } = row.output {
                if !value.is_finite() {
                    return Err(invalid(format!(
                        "row {index}: the output is not finite; a context with no value is a state"
                    )));
                }
            }
            if self.target.scope == SlotScope::EventScoped
                && matches!(
                    row.context,
                    RowContext::Event {
                        side: EventSide::After,
                        ..
                    }
                )
            {
                return Err(invalid(format!(
                    "row {index}: circular_evaluation_context: the target {:?} applies to the event it is evaluated at, so an input read after that event is applied would be defined by the value it defines",
                    self.target.individual_parameter
                )));
            }
            if row.weight.is_some_and(|w| !(w.is_finite() && w > 0.0)) {
                return Err(invalid(format!(
                    "row {index}: a weight must be positive and finite"
                )));
            }
            if row.teacher_sd.is_some_and(|s| !(s.is_finite() && s >= 0.0)) {
                return Err(invalid(format!(
                    "row {index}: a teacher standard deviation must be finite and not negative"
                )));
            }
        }
        Ok(())
    }

    /// The first state among a row's inputs and output, if any.
    pub fn row_state(row: &SampleRow) -> Option<(RowState, &str)> {
        for value in &row.inputs {
            if let InputValue::State { state, reason } = value {
                return Some((*state, reason));
            }
        }
        match &row.output {
            Output::State { state, reason } => Some((*state, reason)),
            Output::Value { .. } => None,
        }
    }

    /// `sha256:<hex>` of the document's canonical JSON.
    pub fn digest(&self) -> String {
        canonical_digest(self)
    }
}

/// `sha256:<hex>` of a value's canonical JSON (RFC 8785).
pub fn canonical_digest<T: Serialize>(value: &T) -> String {
    let bytes = serde_json_canonicalizer::to_vec(value).expect("a report value serializes");
    let hash = Sha256::digest(bytes);
    let hex: String = hash.iter().map(|b| format!("{b:02x}")).collect();
    format!("sha256:{hex}")
}
