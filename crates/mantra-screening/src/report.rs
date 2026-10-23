//! The `mantra.screening-report/v1alpha1` contract (issue #50): the frozen candidate universe,
//! a complete ledger with every stage of every candidate, the project comparison's body over the
//! fitted candidates, the pairwise separations, the stability arms, the decisions of the main
//! policy and its baselines, the denominators and every failure. Nothing is dropped, and no
//! wall-clock, machine or thread-count field enters it: a strict report is byte-identical across
//! thread counts, and the bundle's own runtime-policy file says what the run was given.

use std::collections::BTreeMap;

use mantra_project::comparison::ComparisonBody;
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

use crate::candidates::{CandidateGraph, Derivation, Materialization};
use crate::failure::{FailureClass, FailureRecord};
use crate::policy::Decisions;
use crate::request::{Axis, Maturity};
use crate::separation::{PairSeparation, SeparationDeclaration};
use crate::stages::feasibility::FeasibilityOutput;
use crate::stages::local_geometry::LocalGeometryOutput;
use crate::stages::objective::ObjectiveOutput;
use crate::stages::population_geometry::PopulationGeometryOutput;
use crate::stages::stability::{CandidateStabilityOutput, StabilityArm};
use crate::stages::StageRecord;

pub const SCREENING_REPORT_SCHEMA: &str = "mantra.screening-report/v1alpha1";

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct CandidateStages {
    pub feasibility: StageRecord<FeasibilityOutput>,
    pub local_geometry: StageRecord<LocalGeometryOutput>,
    /// One record per declared evaluation point, in request order.
    pub population_geometry: Vec<StageRecord<PopulationGeometryOutput>>,
    pub objective: StageRecord<ObjectiveOutput>,
    /// The candidate's own refits of the declared perturbations.
    pub stability: StageRecord<CandidateStabilityOutput>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct CandidateRecord {
    pub candidate_id: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub semantic_hash: Option<String>,
    /// Every derivation that reached this candidate, canonical order.
    pub derivations: Vec<Derivation>,
    /// The first derivation's axis tuple and mechanisms, for the reader.
    pub axes: BTreeMap<Axis, String>,
    pub mechanisms: BTreeMap<Axis, String>,
    /// Whether any derivation was wholly prespecified.
    pub prespecified: bool,
    pub materialization: Materialization,
    pub stages: CandidateStages,
    /// The bundle artifacts this candidate wrote.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub artifacts: Vec<String>,
}

impl CandidateRecord {
    pub fn fitted(&self) -> bool {
        self.stages.objective.is_completed()
    }

    pub fn objective(&self) -> Option<f64> {
        self.stages
            .objective
            .output
            .as_ref()
            .map(|o| o.fit.objective)
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct CatalogStamp {
    pub id: String,
    pub version: u32,
    pub sha256: String,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Provenance {
    pub base_model_hash: String,
    pub event_fingerprint: String,
    pub engine_version: String,
    pub numerical_mode: String,
    pub objective_name: String,
    pub optimizer: String,
    /// The reference candidate the comparison and the policy use, where it was fitted.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reference: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Denominators {
    /// Tuples the request enumerates.
    pub planned: u64,
    pub infeasible: u64,
    /// Tuples refused by the authoring layer or changing nothing.
    pub unmaterialized: u64,
    pub does_not_compile: u64,
    /// Distinct compiled candidates.
    pub compiled: u64,
    pub feasible: u64,
    pub unsupported: u64,
    pub beam_pruned: u64,
    pub fitted: u64,
    pub converged: u64,
    pub uncertainty_qualified: u64,
    pub predictive_completed: u64,
    pub failed_by_class: BTreeMap<FailureClass, u64>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ScreeningReport {
    pub schema_version: String,
    pub maturity: Maturity,
    pub request_hash: String,
    pub catalog: CatalogStamp,
    pub provenance: Provenance,
    /// The frozen candidate universe.
    pub universe: CandidateGraph,
    /// Canonical order.
    pub ledger: Vec<CandidateRecord>,
    /// The project comparison's body over the fitted candidates (issue #290), the reference
    /// first; absent where the reference was not fitted, with the reason beside it.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub comparison: Option<ComparisonBody>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub comparison_unavailable: Option<String>,
    pub separation: SeparationDeclaration,
    /// Every pair of fitted candidates, canonical order.
    pub separations: Vec<PairSeparation>,
    /// The declared stability arms, each re-decided by the main policy on its own ledger.
    pub stability: Vec<StabilityArm>,
    /// The main policy's decision (under the stability requirement) and its baselines', with
    /// the ledger they read.
    pub decisions: Decisions,
    pub denominators: Denominators,
    pub failures: Vec<FailureRecord>,
    /// The first-order marginal-law separation: what it is, and one per pair of fitted
    /// candidates. Computed only where the request's policy reads it (its separation law), so a
    /// report of a policy that does not is unchanged.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub population_separation: Option<crate::separation::PopulationSeparationDeclaration>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub population_separations: Vec<PairSeparation>,
    /// The request's declared intended use, each fitted candidate's value of it and each
    /// policy's retained envelope; read by no decision.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub intended_use: Option<crate::intended_use::IntendedUseReport>,
}

impl ScreeningReport {
    pub fn candidate(&self, id: &str) -> Option<&CandidateRecord> {
        self.ledger.iter().find(|c| c.candidate_id == id)
    }
}
