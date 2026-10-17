//! The project contract (issue #274; `docs/project-contract.md`): identities, manifests, the
//! derivation vocabulary, the analysis fingerprint, the project-resident run record and the
//! copyable step directory.
//!
//! Stage 0 (this crate as it stands) settles the contracts and validates their fixtures. It holds
//! no filesystem store: `layout` names where a store puts things, and the store itself is Stage 1.

pub mod fingerprint;
pub mod fixtures;
pub mod identity;
pub mod layout;
pub mod manifests;
pub mod provenance;
pub mod run_record;
pub mod step;

pub use fingerprint::{analysis_fingerprint, ResolvedAnalysis, FINGERPRINT_PREFIX};
pub use identity::{content_id, Digest, IdKind};
pub use manifests::*;
pub use provenance::{validate_acyclic, Capture, Derivation, ProvenanceError};
pub use run_record::{RunRecord, RUN_RECORD_SCHEMA};
pub use step::{
    Resolver, StepDescriptor, StepInputs, StepOrigin, StepReceipt, STEP_RECEIPT_SCHEMA, STEP_SCHEMA,
};
