//! First-class PBPK workflows (issue #342, `docs/pbpk.md`): typed physiology, compound, model,
//! population, protocol, analysis-request and credibility documents, and a compiler that writes an
//! ordinary `mantra.model-package/v1alpha5` with one `generic_ode` component whose every flow,
//! transfer, clearance and sink is a declared reaction. No algorithm reads the PBPK graph: the
//! compiled plan is the boundary, and every existing analysis runs on it unchanged.
//!
//! Nothing here is a reference human, a validated model or a platform. A system document states
//! where its numbers come from; a compound document states its measurement bases; a credibility
//! report records verification, validation and context of use, and says it is not an endorsement.

pub mod audit;
pub mod compile;
pub mod compound;
pub mod credibility;
pub mod model;
pub mod partition;
pub mod population;
pub mod protocol;
pub mod quantity;
pub mod request;
pub mod system;
pub mod trial;

pub use compile::{compile, Compiled, CompiledPbpk};
pub use compound::{PbpkCompound, COMPOUND_SCHEMA};
pub use credibility::{
    CredibilityPlan, CredibilityReport, CREDIBILITY_PLAN_SCHEMA, CREDIBILITY_REPORT_SCHEMA,
};
pub use model::{PbpkModel, MODEL_SCHEMA};
pub use population::{
    PbpkPopulation, PopulationReport, POPULATION_REPORT_SCHEMA, POPULATION_SCHEMA,
};
pub use protocol::{PbpkProtocol, PROTOCOL_SCHEMA};
pub use quantity::Quantity;
pub use request::{PbpkAnalysisRequest, ANALYSIS_REQUEST_SCHEMA};
pub use system::{PbpkSystem, SYSTEM_SCHEMA};
pub use trial::{TrialReport, TRIAL_REPORT_SCHEMA};

use mantra_types::{MantraError, Result};
use serde::Serialize;
use sha2::{Digest, Sha256};

/// The lowercase hex SHA-256 of some bytes.
pub fn sha256_hex(bytes: &[u8]) -> String {
    format!("{:x}", Sha256::digest(bytes))
}

/// The SHA-256 of a document's canonical JSON (RFC 8785), so two spellings of one document share
/// a digest.
pub fn digest_of<T: Serialize>(value: &T) -> Result<String> {
    let bytes = serde_json_canonicalizer::to_vec(value)
        .map_err(|e| MantraError::Serialization(e.to_string()))?;
    Ok(sha256_hex(&bytes))
}

/// The statement every PBPK report carries verbatim (issue #342): what the evidence is and is
/// not.
pub const NOT_AN_ENDORSEMENT: &str = "This report records verification and applicability \
evidence for a declared context of use. It is not a regulatory endorsement, a qualification, a \
claim of validated status or a claim of parity with any platform.";

pub(crate) fn refuse(message: impl Into<String>) -> MantraError {
    MantraError::Validation(message.into())
}
