//! Model authoring (issue #59): one typed operation vocabulary with two entry points.
//!
//! `mantra project transform` applies operations to a revision under [`Gate::Compile`] (issue #274:
//! the result is loaded and compiled before anything is registered, and a result that does not
//! compile is refused by name). `mantra model` applies the same operations to a file under
//! [`Gate::Load`]: the result must load against the grammar, and whether it compiles is *reported*,
//! never a refusal, so a model can be built one step at a time from nothing. Neither entry point
//! replays an operation: the revision records them, the file is rewritten.
//!
//! The vocabulary is closed and typed ([`TransformOperation`]). `json_patch` takes any RFC 6902
//! patch and is recorded under its own name: an edit MANTRA applied, not an operation it understood.

mod apply;
pub mod capabilities;
mod covariate_term;
mod diff;
pub mod explain;
pub mod expression_text;
pub mod grammar_text;
pub mod macros;
mod mixture;
pub mod model_map;
mod network;
mod network_edit;
mod operations;
mod patch;
mod rename;
pub mod render;
pub mod review;
pub mod spec_text;
pub mod status;
pub mod templates;
mod trajectory;
mod typed;

pub use apply::{
    apply_operations, attribute, package_document, trace_operations, Gate, TraceStep,
    TransformError, Transformed, NO_OP_MESSAGE_PREFIX,
};
pub use covariate_term::{chart_coordinate, chart_factor, chart_value, term_functions, TermValue};
pub use diff::{diff, ChangeKind, DiffEntry, ModelDiff};
pub use network_edit::{
    CallSite, NetworkAction, NetworkCallSite, NetworkCheck, NetworkEdit, NETWORK_EDIT_SCHEMA,
};
pub use operations::{
    CovariateChart, CovariateForm, CovariateTerm, DoseSlot, EffectEntry, IdClass, MixtureSplit,
    NetworkHiddenLayer, NewParameter, TrajectoryEffect, TrajectoryForm, TrajectoryMeasurement,
    TransformOperation,
};
pub use status::{draft_status, package_status, DraftStatus, Finding};

#[cfg(test)]
mod test_support;
#[cfg(test)]
mod tests;
