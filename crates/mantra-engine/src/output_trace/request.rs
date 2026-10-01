//! The `mantra.output-trace-request/v1alpha1` request contract (issue #100): a detachable,
//! typed ask for model outputs (state amounts, endpoint predictions, parameters, latent values,
//! record log-likelihoods and closed post-processing expressions, plus the opt-in component-,
//! likelihood-internal and cumulative-integral sources) at selected source records and
//! arbitrary times, under an explicit evaluation context. Changing only a request never changes
//! the model hash or the event fingerprint.

use mantra_types::SemanticId;
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

pub const OUTPUT_TRACE_REQUEST_SCHEMA: &str = "mantra.output-trace-request/v1alpha1";

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct OutputTraceRequest {
    pub schema_version: String,
    pub context: TraceContext,
    pub schedule: TraceSchedule,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub row_quantities: Vec<RowQuantity>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub subject_quantities: Vec<SubjectQuantity>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub run_quantities: Vec<RunQuantity>,
}

/// The mandatory latent/evaluation context, echoed in the report's provenance. "Without
/// covariates" is deliberately not a context: a model that reads a covariate needs a separate
/// explicit reference scenario.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum TraceContext {
    /// Every subject/group/occasion/period random effect is exactly zero; declared covariates and
    /// series of each subject still apply.
    TypicalForSubject,
    /// Typed latent values supplied per subject, each with its level and semantic id.
    ExplicitLatents { subjects: Vec<SubjectLatents> },
    /// The conditional modes of a compatible population evaluation (or fit result) supplied
    /// to the run beside the request. Evaluator-owned subject/run quantities may only be
    /// requested under this context.
    ConditionalModes { source: EvaluationSourceKind },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum EvaluationSourceKind {
    PopulationEvaluation,
    FitResult,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct SubjectLatents {
    pub subject: String,
    pub values: Vec<LatentValue>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct LatentValue {
    pub level: LatentLevel,
    pub effect: SemanticId,
    pub value: f64,
    /// Occasion or period index; required for `occasion` and `period` levels.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub index: Option<usize>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum LatentLevel {
    Subject,
    Group,
    Occasion,
    Period,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum Side {
    Before,
    After,
}

/// Closed schedule variants. Repeated events and equal timestamps are never deduplicated.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum TraceSchedule {
    /// One row per matching source record.
    Events {
        #[serde(default)]
        selector: EventSelector,
        /// Relative to the selected record in the total event order.
        record_side: Side,
    },
    /// Explicit finite times, including times between source events. `event_side` is the side
    /// of a coincident boundary taken as a whole.
    Times { values: Vec<f64>, event_side: Side },
    /// Stable concatenation of schedules; every requested row identity is kept.
    Union { schedules: Vec<TraceSchedule> },
}

/// Empty vectors match everything; a populated vector restricts to its members.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct EventSelector {
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub record_classes: Vec<RecordClass>,
    /// Restrict `series_event` records to these declared series ids.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub series: Vec<SemanticId>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub endpoints: Vec<SemanticId>,
}

#[derive(
    Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize, JsonSchema,
)]
#[serde(rename_all = "snake_case")]
pub enum RecordClass {
    Dose,
    InfusionStart,
    InfusionStop,
    Reset,
    SeriesEvent,
    CovariateValue,
    /// Every observation-class state: observed, censored, aggregate, missing and excluded.
    Observation,
    Observed,
    Censored,
    Aggregate,
    Missing,
    Excluded,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct RowQuantity {
    pub id: SemanticId,
    pub source: RowSource,
    /// Declared output unit (UCUM). Checked against the source when the source is unit-bearing.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub unit: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum RowSource {
    /// An addressable readable state amount (`CompiledComponent::state_read_names`).
    State { compartment: SemanticId },
    /// The residual-free prediction of a declared endpoint.
    EndpointPrediction { endpoint: SemanticId },
    /// A declared fixed or residual parameter, in its declared form.
    PopulationParameter { parameter: SemanticId },
    /// An active latent value at the named level.
    RandomEffect {
        effect: SemanticId,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        level: Option<LatentLevel>,
    },
    /// A declared individual-parameter expression at the row's state/covariate context.
    IndividualParameter { parameter: SemanticId },
    /// Log-likelihood of the selected observation-class source record (event rows only).
    RecordLogLikelihood { endpoint: SemanticId },
    /// Closed post-processing over other quantity ids.
    Expression { expression: OutputExpression },
    /// Opt-in, component-internal (issue #100): one flux of the structural component's own
    /// dynamics at the row's state and latents, in amount per time. Computed only when asked for.
    ComponentFlow { flow: ComponentFlow },
    /// Opt-in, likelihood-internal: the endpoint's residual standard deviation or variance at the
    /// row's own residual-free prediction and latents. Built-in normal-family error models only:
    /// a `custom` likelihood has no declared per-record variance, and a hidden-Markov chain has no
    /// record-local factorization. The form is never defaulted.
    ResidualScale {
        endpoint: SemanticId,
        form: ResidualScaleForm,
    },
    /// Opt-in, likelihood-internal: a declared residual parameter in an explicit form (the
    /// `sigma` leaf's contract, `docs/model-ir.md`).
    ResidualParameter {
        parameter: SemanticId,
        form: mantra_model::SigmaForm,
    },
    /// Opt-in: a covariance cell of a declared random-effect block in an explicit form (the
    /// `omega` leaf's contract), at the model's own Omega.
    CovarianceCell {
        block: SemanticId,
        row: SemanticId,
        col: SemanticId,
        form: mantra_model::OmegaForm,
    },
    /// Opt-in cumulative integral of an endpoint's residual-free prediction over `[from, row
    /// time]` (an AUC for a concentration endpoint), by the same adaptive quadrature
    /// `mantra metrics` applies (issue #64), never a second evaluator. `from` defaults to the
    /// subject's first dose. Plain single-level models only.
    CumulativeIntegral {
        endpoint: SemanticId,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        from: Option<f64>,
    },
}

/// A flux of a structural component's own dynamics. Dose and infusion inputs are not fluxes of the
/// component: `net_internal_rate` is what the dynamics alone do to a compartment.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(tag = "flow", rename_all = "snake_case")]
pub enum ComponentFlow {
    /// Amount per time moving from one compartment into another.
    Transfer { from: SemanticId, to: SemanticId },
    /// Amount per time leaving the system from a compartment (the elimination sink).
    Elimination { from: SemanticId },
    /// `d(amount)/dt` of a compartment from the component's dynamics alone.
    NetInternalRate { compartment: SemanticId },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum ResidualScaleForm {
    StandardDeviation,
    Variance,
}

/// A closed output-only expression DAG. No likelihood leaves and no callbacks.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(tag = "op", rename_all = "snake_case")]
pub enum OutputExpression {
    Constant {
        value: f64,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        unit: Option<String>,
    },
    Quantity {
        id: SemanticId,
    },
    Time,
    Add {
        args: Vec<OutputExpression>,
    },
    Subtract {
        args: Vec<OutputExpression>,
    },
    Multiply {
        args: Vec<OutputExpression>,
    },
    Divide {
        args: Vec<OutputExpression>,
    },
    Negate {
        args: Vec<OutputExpression>,
    },
    Abs {
        args: Vec<OutputExpression>,
    },
    Sqrt {
        args: Vec<OutputExpression>,
    },
    Exp {
        args: Vec<OutputExpression>,
    },
    Log {
        args: Vec<OutputExpression>,
    },
    Min {
        args: Vec<OutputExpression>,
    },
    Max {
        args: Vec<OutputExpression>,
    },
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct SubjectQuantity {
    pub id: SemanticId,
    pub source: SubjectSource,
}

/// Evaluator-owned values read from the supplied evaluation; never recomputed.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum SubjectSource {
    ConditionalNll,
    LaplaceNll,
    HessianLogDeterminant,
    ConvergenceStatus,
    IterationCount,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct RunQuantity {
    pub id: SemanticId,
    pub source: RunSource,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum RunSource {
    PopulationObjective,
    PopulationStatus,
    FailedSubjectCount,
}
