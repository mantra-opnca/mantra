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

/// The most times one `grid` schedule expands to (issue #327): a bound, not a resolution.
pub const MAX_GRID_TIMES: usize = 100_000;

impl TraceSchedule {
    /// The times of a `grid` schedule, or why it has none: every bound finite, a positive step,
    /// `end` not before `start`, and at most [`MAX_GRID_TIMES`] times.
    pub fn grid_times(start: f64, end: f64, step: f64) -> std::result::Result<Vec<f64>, String> {
        if !(start.is_finite() && end.is_finite() && step.is_finite()) {
            return Err("a grid schedule's start, end and step must be finite".into());
        }
        if step <= 0.0 {
            return Err(format!(
                "a grid schedule's step must be positive, not {step}"
            ));
        }
        if end < start {
            return Err(format!(
                "a grid schedule ends ({end}) before it starts ({start})"
            ));
        }
        // The last index whose time is at most `end`: a quotient within rounding of an integer
        // is that integer, and its time is `end` itself (0 to 0.3 by 0.1 ends at 0.3, not at
        // 0.30000000000000004 or at 0.2).
        let span = (end - start) / step;
        if span + 1.0 > MAX_GRID_TIMES as f64 {
            return Err(format!(
                "a grid schedule from {start} to {end} by {step} has more than {MAX_GRID_TIMES} \
                 times: use a coarser step or several declared windows"
            ));
        }
        let nearest = span.round();
        let on_end = (span - nearest).abs() <= 1e-9 * nearest.max(1.0);
        let last = if on_end { nearest } else { span.floor() } as usize;
        Ok((0..=last)
            .map(|i| {
                if on_end && i == last {
                    end
                } else {
                    start + i as f64 * step
                }
            })
            .collect())
    }
}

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
    /// A bounded regular grid (issue #327): `start + i * step` for `i = 0, 1, ...` while it is at
    /// most `end` (each time computed from `i`, never accumulated), at most [`MAX_GRID_TIMES`]
    /// of them; read as `times` with the same `event_side`.
    Grid {
        start: f64,
        end: f64,
        step: f64,
        event_side: Side,
    },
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
    /// The flux of one declared reaction of a `generic_ode` component (issue #329), in state
    /// amount per time: its rate with its basis applied, the `v_j` whose `N v` the compiler proved
    /// equal to the derivatives. A component without the reaction refuses it by name.
    Reaction { reaction: SemanticId },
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_grid_ends_at_its_end_within_rounding_and_is_bounded() {
        // 0.3 / 0.1 is 2.9999999999999996: a floor would drop the end, a sum would pass it.
        assert_eq!(
            TraceSchedule::grid_times(0.0, 0.3, 0.1).unwrap(),
            [0.0, 0.1, 0.2, 0.3]
        );
        let times = TraceSchedule::grid_times(0.0, 24.0, 0.25).unwrap();
        assert_eq!(times.len(), 97);
        assert_eq!(times[1], 0.25);
        assert_eq!(*times.last().unwrap(), 24.0);
        // Each time is start + i * step, never an accumulated sum.
        let fine = TraceSchedule::grid_times(1.0, 2.0, 0.01).unwrap();
        assert_eq!(fine.len(), 101);
        assert_eq!(fine[37], 1.0 + 37.0 * 0.01);
        // An end that is not on the grid is not reached.
        assert_eq!(
            TraceSchedule::grid_times(0.0, 1.05, 0.5).unwrap(),
            [0.0, 0.5, 1.0]
        );
        assert_eq!(TraceSchedule::grid_times(2.0, 2.0, 1.0).unwrap(), [2.0]);
        for (start, end, step, words) in [
            (0.0, 1.0, 0.0, "positive"),
            (0.0, 1.0, -1.0, "positive"),
            (1.0, 0.0, 0.1, "before it starts"),
            (0.0, f64::INFINITY, 1.0, "finite"),
            (0.0, 1.0e6, 1.0, "more than"),
        ] {
            let error = TraceSchedule::grid_times(start, end, step).unwrap_err();
            assert!(error.contains(words), "{error}");
        }
        assert_eq!(
            TraceSchedule::grid_times(0.0, (MAX_GRID_TIMES - 1) as f64, 1.0)
                .unwrap()
                .len(),
            MAX_GRID_TIMES
        );
    }
}
