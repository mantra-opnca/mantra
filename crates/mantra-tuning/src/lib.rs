//! Tuning sweeps (issue #176, `docs/tuning.md`): a reproducible sweep over declared modeling and
//! analysis choices inside a project. A request (`request`) declares typed axes over a closed set
//! of targets (`targets`); the plan (`plan`) enumerates every tuple in canonical order, resolves
//! each in memory to an exact model and analysis fingerprint, deduplicates by that fingerprint
//! and names every infeasible tuple; freezing records it as the sweep's inventory before any
//! trial runs. Generation and validation are kept apart from execution, scoring and selection.

pub mod plan;
pub mod report;
pub mod request;
pub mod scoring;
pub mod selection;
pub mod targets;

pub use plan::{
    freeze, plan, AnalysisResolver, BaseContext, PlannedCandidate, TuningPlan, TUNING_PLAN_SCHEMA,
};
pub use request::{
    load_frozen, load_request, load_request_bytes, request_hash, LoadedRequest, TuningRequest,
    FOLD_STREAM, TUNING_REQUEST_SCHEMA,
};
