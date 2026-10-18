//! The project contract (issue #274; `docs/project-contract.md`): identities, manifests, the
//! derivation vocabulary, the analysis fingerprint, the project-resident run record and the
//! copyable step directory.
//!
//! Stage 0 settled the contracts and their fixtures; Stage 1 (issue #288) adds the local store
//! (`store`), registration of models, data, analyses, runs and attempts (`register`) and the
//! copyable step directory as built (`steps`).

pub mod archive;
pub mod comparison;
pub mod decision;
pub mod fingerprint;
pub mod fixtures;
pub mod identity;
pub mod layout;
pub mod manifests;
pub mod provenance;
pub mod register;
pub mod run_record;
pub mod run_table;
pub mod step;
pub mod steps;
pub mod store;

pub use archive::{
    export_archive, import_archive, ArchiveManifest, ExportOptions, PayloadDisposition,
    PROJECT_ARCHIVE_SCHEMA,
};
pub use comparison::{compare, Comparison, COMPARISON_SCHEMA};
pub use decision::{decide, Decision, DecisionInput, DECISION_SCHEMA};
pub use fingerprint::{analysis_fingerprint, ResolvedAnalysis, FINGERPRINT_PREFIX};
pub use identity::{content_id, Digest, IdKind};
pub use manifests::*;
pub use provenance::{validate_acyclic, Capture, Derivation, ProvenanceError};
pub use register::{
    arguments_of_flags, ingest_bundle, materialize_run, publish_run, record_analysis,
    record_attempt_from_job, register_data, register_model, register_whole_view, AnalysisInputs,
    Ingested, Recorder, RunPublication, BUNDLE_ADAPTER,
};
pub use run_record::{RunRecord, RUN_RECORD_SCHEMA};
pub use run_table::{run_table, RunTable, RUN_TABLE_SCHEMA};
pub use step::{
    ExternalStep, Resolver, StepDescriptor, StepInputDisposition, StepInputs, StepOrigin,
    StepProject, StepReceipt, STEP_RECEIPT_SCHEMA, STEP_SCHEMA,
};
pub use steps::{
    create_step, prepare_submission, refresh_origin, resolve_step, write_receipt, MissingResolver,
    NewStep, ResolvedStep, StepAnalysis, StepResolveError, Submission, STEP_ANALYSIS_SCHEMA,
};
pub use store::{
    ManifestCheck, ManifestWrite, PayloadCheck, PayloadState, Store, StoreError, StoreVerification,
    WithheldMarker,
};
