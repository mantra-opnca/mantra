//! The project contract (issue #274; `docs/project-contract.md`): identities, manifests, the
//! derivation vocabulary, the analysis fingerprint, the project-resident run record and the
//! copyable step directory.
//!
//! Stage 0 settled the contracts and their fixtures; Stage 1 (issue #288) adds the local store
//! (`store`), registration of models, data, analyses, runs and attempts (`register`) and the
//! copyable step directory as built (`steps`). The worked example's gaps (issue #274's last Stage 2
//! item) add recorded transformations (`transform`, `authoring`), compositions and imports
//! (`authoring`), warm starts by declared transfer (`transfer`), data corrections and the
//! staleness report (`correction`) and the lineage listing (`lineage`); garbage collection by
//! reachability (`gc`) closes the issue.

pub mod archive;
pub mod authoring;
pub mod built;
pub mod comparison;
pub mod correction;
pub mod decision;
pub mod figures;
pub mod find;
pub mod fingerprint;
pub mod fixtures;
pub mod gc;
pub mod identity;
pub mod information_criteria;
pub mod layout;
pub mod lineage;
pub mod manifests;
pub mod provenance;
pub mod register;
pub mod run_record;
pub mod run_table;
pub mod step;
pub mod steps;
pub mod store;
pub mod transfer;
pub mod transform;
pub mod tuning;
pub mod views;

pub use archive::{
    export_archive, import_archive, ArchiveManifest, ExportOptions, IdentifyingField,
    PayloadDisposition, RetainedField, WithheldField, WithheldTreatment, PROJECT_ARCHIVE_SCHEMA,
    WITHHELD_VALUE,
};
pub use authoring::{compose_models, import_model, revision_bytes, transform_model};
pub use built::{
    register_build, BuildDerivation, BuildFiles, BuildOrigin, RecipeStep, RegisteredBuild,
    WrittenModel, BUILD_MANIFEST_SCHEMA, REGISTERED_BUILD_SCHEMA,
};
pub use comparison::{compare, compare_loaded, Comparison, ComparisonBody, COMPARISON_SCHEMA};
pub use correction::{
    record_correction, staleness_report, DataCorrection, StalenessReport, DATA_CORRECTION_SCHEMA,
    STALENESS_REPORT_SCHEMA,
};
pub use decision::{decide, Decision, DecisionInput, DECISION_SCHEMA};
pub use figures::{
    FigureManifest, Lifecycle, Plotset, ThemeRecord, FIGURE_LIST_SCHEMA, FIGURE_SCHEMA,
    PLOTSET_SCHEMA, THEME_RECORD_SCHEMA,
};
pub use find::{find_projects, FoundProject, ProjectFind, PROJECT_FIND_SCHEMA};
pub use fingerprint::{analysis_fingerprint, ResolvedAnalysis, FINGERPRINT_PREFIX};
pub use gc::{collect, plan_collection, GcOptions, GcReport, PROJECT_GC_SCHEMA};
pub use identity::{content_id, Digest, IdKind};
pub use lineage::{lineage, Lineage, LINEAGE_SCHEMA};
pub use manifests::*;
pub use provenance::{validate_acyclic, Capture, Derivation, ProvenanceError};
pub use register::{
    arguments_of_flags, attempt_of_ended_job, ingest_bundle, ingest_bundle_of, jobs_root_kind,
    materialize_run, publish_run, record_analysis, record_attempt_from_job, register_data,
    register_data_file, register_generated_events, register_model, register_whole_view,
    resolve_analysis, AnalysisInputs, AnalysisResolution, Ingested, Recorder,
    ResolvedAnalysisInputs, RunPublication, BUNDLE_ADAPTER, KEPT_BUILD, KEPT_BUILD_FILE,
    KEPT_DOCUMENT,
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
    CollectedMarker, CollectionLock, ManifestCheck, ManifestWrite, PayloadCheck, PayloadState,
    PublicationGuard, Store, StoreError, StoreVerification, WithheldMarker,
};
pub use transfer::{
    fit_estimates_of, fit_standing_of, latent_seed_of, prior_source_of, transfer_parameters,
    AttemptPriorSource, TransferRequest, Unmatched,
};
pub use transform::{apply_operations, ModelDiff, NewParameter, TransformOperation};
