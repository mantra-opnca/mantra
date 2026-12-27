//! Model Master File evidence assembly (issue #328, `docs/mmf.md`, `mantra mmf`): a declared
//! context of use, criteria pinned before the results, a ledger read from verified run bundles or
//! project attempts, and a frozen export that verifies offline.
//!
//! Four contracts, each its own document: the request (`request`), the evidence plan (`plan`), the
//! assessment (`assessment`) and the export manifest (`export`). Nothing here is a field of a
//! model package, and nothing here says that anything is approved, accepted or qualified: it says
//! what a claim rests on and what is missing.

pub mod applicability;
pub mod assess;
pub mod assessment;
pub mod evidence;
pub mod export;
pub mod load;
pub mod plan;
pub mod render;
pub mod request;
pub mod rules;

pub use assess::{assess, completed, Inputs};
pub use assessment::{MmfAssessment, MMF_ASSESSMENT_SCHEMA};
pub use evidence::{FileSet, Payload};
pub use export::{
    build, verify, MmfExportManifest, VerificationReport, MMF_EXPORT_MANIFEST_SCHEMA,
};
pub use load::load;
pub use plan::{MmfEvidencePlan, MMF_EVIDENCE_PLAN_SCHEMA};
pub use request::{MmfRequest, MMF_REQUEST_SCHEMA};
