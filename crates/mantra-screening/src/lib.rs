//! Population-aware geometric model screening (issue #50): a typed evidence orchestrator over
//! ordinary compiled model packages. A screening request enumerates a bounded compositional model
//! space from a base package through the typed authoring vocabulary (issue #59) and model
//! composition (issue #34), keeps every candidate and failure, evaluates each candidate through
//! named evidence stages, and decides by a versioned policy whose inputs, thresholds and
//! calculations are all in the report. Maturity in v1 is `research_fixture`.

pub mod candidates;
pub mod catalog;
pub mod failure;
pub mod request;

pub use candidates::{
    candidate_id_of_hash, enumerate, AxisArity, CandidateGraph, CandidateNode, ConstraintViolation,
    Derivation, DuplicateClass, GraphCounts, Materialization, ResourceEstimate,
    CANDIDATE_GRAPH_SCHEMA,
};
pub use catalog::{
    Catalog, CatalogAxis, CompatibilityRule, Mechanism, RuleKind, BASE_MECHANISM, CATALOG_V1_ID,
    SCREENING_CATALOG_SCHEMA,
};
pub use failure::{FailureClass, FailureRecord, Stage};
pub use request::{
    Axis, BaseDeclaration, BaselinePolicy, CatalogReference, CompositionPin, Constraint, Construct,
    DataBindingIdentity, DataSupport, EquivalenceClass, FitRequest, HeldOutSpec, LocalGeometrySpec,
    Maturity, MultistartSpec, NpdeSpec, ObjectiveSpec, PolicySpec, PopulationGeometrySpec,
    PopulationPoint, PredictiveProtocol, Proposal, Proposals, ReferenceChoice, ResourceLimits,
    RuntimeReference, ScreeningRequest, SearchPlan, StabilitySpec, ThinningSpec, POLICY_ID,
    POLICY_VERSION, SCREENING_REQUEST_SCHEMA,
};

use mantra_types::Result;

/// Enumerates the canonical candidate graph of `request` over the base package, with its
/// compilation outcomes, duplicate classes and resource estimate, fitting nothing.
pub fn dry_run(base: &[u8], request: &ScreeningRequest) -> Result<CandidateGraph> {
    enumerate(base, request, &Catalog::v1())
}
