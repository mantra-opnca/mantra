//! Declarative model-output traces (issue #100): a detachable request/report pair that reads
//! compartment amounts, endpoint predictions, parameters, latent values and record
//! log-likelihoods at selected source records and arbitrary times, through the existing kernels
//! and event scheduler rather than a second model evaluator.

mod compute;
mod derived;
pub mod report;
pub mod request;

pub use report::{
    LatentDerivative, OutputTraceFailure, OutputTraceProvenance, OutputTraceReport, QuantityValue,
    RowOrigin, TraceRow, TraceSensitivityReport, TraceSensitivityRow, ValueStatus,
    OUTPUT_TRACE_REPORT_SCHEMA, TRACE_SENSITIVITY_REPORT_SCHEMA,
};
pub use request::{
    ComponentFlow, EvaluationSourceKind, EventSelector, LatentLevel, LatentValue, OutputExpression,
    OutputTraceRequest, RecordClass, ResidualScaleForm, RowQuantity, RowSource, RunQuantity,
    RunSource, Side, SubjectLatents, SubjectQuantity, SubjectSource, TraceContext, TraceSchedule,
    MAX_GRID_TIMES, OUTPUT_TRACE_REQUEST_SCHEMA,
};

pub use compute::{
    compute_output_trace_sensitivities, compute_output_traces, EvaluationArtifact, EvaluationData,
    OutputTraceInputs,
};
