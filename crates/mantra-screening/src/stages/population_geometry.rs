//! Stage 3, population geometry: the request's named population operators at a declared point.
//! At the fitted point the post-fit identifiability assessment of the expected-information
//! operator (the policy's rank gate) and the geometry report with its profile probes (issues #48
//! and #47) run on the fitted package; at the initial point the geometry report runs on the
//! initial package. An observed-Hessian kind in the geometry request keeps its own
//! `InformationKind` name; it is never called expected Fisher geometry. The embedded geometry
//! report's copy of the runtime policy has its thread and lane counts cleared: they never change a
//! result, the bundle's runtime-policy file records them, and the screening report is
//! byte-identical across thread counts.

use mantra_data::SegmentedPopulation;
use mantra_geometry::{GeometryReport, GeometryRequest};
use mantra_identifiability::geometry_probes::analyze_geometry_with_profile_probes;
use mantra_identifiability::{
    assess_post_fit, IdentifiabilityReport, IdentifiabilityRequest, IdentifiabilityState, Lineage,
};
use mantra_model::{ExecutableModelPlan, ModelPackage, RuntimePolicy};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

use super::StageRecord;
use crate::failure::{FailureClass, Stage};
use crate::request::PopulationPoint;

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct PopulationGeometryOutput {
    pub point: PopulationPoint,
    /// The objective the fit minimised, by name.
    pub objective_name: String,
    /// The post-fit assessment of the named expected-information operator; at the initial point
    /// there is no fitted point to assess and this is absent.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub identifiability: Option<IdentifiabilityReport>,
    /// Its state, repeated for the policy.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub identifiability_state: Option<IdentifiabilityState>,
    /// The geometry report with its probes; absent only on an occasion-level plan, whose
    /// operators it does not evaluate (the stage's warning says so).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub geometry: Option<GeometryReport>,
}

pub const OPERATOR: &str = "population_geometry";

/// Why a geometry stage is `indeterminate`: the identifiability assessment of its operator says
/// so, and its output is kept.
pub const INDETERMINATE_REASON: &str = "identifiability_indeterminate";

/// The geometry report with the runtime-only fields of its policy copy cleared.
fn without_thread_counts(mut report: GeometryReport) -> GeometryReport {
    report.runtime_policy.num_threads = None;
    report.runtime_policy.lanes = None;
    report
}

/// The stage at the fitted point: `fitted` is the fitted plan, `start` the initial one.
#[allow(clippy::too_many_arguments)]
pub fn run_fitted(
    candidate: &str,
    fitted_package: &ModelPackage,
    fitted: &ExecutableModelPlan,
    start: &ExecutableModelPlan,
    population: &SegmentedPopulation,
    identifiability: &IdentifiabilityRequest,
    geometry: &GeometryRequest,
    policy: &RuntimePolicy,
    objective_name: &str,
    model_hash: &str,
    fitted_model_hash: &str,
    event_fingerprint: &str,
) -> StageRecord<PopulationGeometryOutput> {
    let lineage = Lineage {
        model_hash: model_hash.into(),
        event_fingerprint: event_fingerprint.into(),
        request_hash: mantra_data::canonical_hash(identifiability).unwrap_or_default(),
        fitted_model_hash: Some(fitted_model_hash.into()),
        engine_version: env!("CARGO_PKG_VERSION").into(),
    };
    let occasion = fitted.occasion_block.is_some();
    let (identifiability, _) = super::local_geometry::operator_for(fitted, identifiability);
    let identifiability = &identifiability;
    let assessment =
        match assess_post_fit(fitted, start, population, identifiability, policy, lineage) {
            Ok(report) => report,
            Err(error) => {
                return StageRecord::failed(
                    candidate,
                    Stage::PopulationGeometry,
                    FailureClass::BoundaryIdentifiability,
                    OPERATOR,
                    "population_identifiability_failed",
                    error.to_string(),
                    None,
                )
                .at(PopulationPoint::Fitted)
            }
        };
    let mut warnings = Vec::new();
    if occasion {
        warnings.push(super::local_geometry::LATENT_ZERO_WARNING.to_string());
    }
    let geometry_report =
        match analyze_geometry_with_profile_probes(fitted_package, population, policy, geometry) {
            Ok(report) => Some(without_thread_counts(report)),
            // The geometry report's operators are subject-level; on an occasion-level plan its
            // absence is stated, and the assessment above, which the policy reads, is kept.
            Err(mantra_types::MantraError::Unsupported(message)) if occasion => {
                warnings.push(format!("geometry_unsupported_for_occasion_plan: {message}"));
                None
            }
            Err(error) => {
                return StageRecord::failed(
                    candidate,
                    Stage::PopulationGeometry,
                    FailureClass::BoundaryIdentifiability,
                    OPERATOR,
                    "geometry_failed",
                    error.to_string(),
                    None,
                )
                .at(PopulationPoint::Fitted)
            }
        };
    let indeterminate = assessment.state == IdentifiabilityState::Indeterminate;
    let mut record = StageRecord::completed_unless(
        PopulationGeometryOutput {
            point: PopulationPoint::Fitted,
            objective_name: objective_name.into(),
            identifiability_state: Some(assessment.state),
            identifiability: Some(assessment),
            geometry: geometry_report,
        },
        indeterminate,
        INDETERMINATE_REASON,
    )
    .at(PopulationPoint::Fitted);
    record.warnings = warnings;
    record
}

/// The stage at the initial point: the geometry report alone.
pub fn run_initial(
    candidate: &str,
    package: &ModelPackage,
    population: &SegmentedPopulation,
    geometry: &GeometryRequest,
    policy: &RuntimePolicy,
    objective_name: &str,
) -> StageRecord<PopulationGeometryOutput> {
    match analyze_geometry_with_profile_probes(package, population, policy, geometry) {
        Ok(report) => StageRecord::completed(PopulationGeometryOutput {
            point: PopulationPoint::Initial,
            objective_name: objective_name.into(),
            identifiability: None,
            identifiability_state: None,
            geometry: Some(without_thread_counts(report)),
        })
        .at(PopulationPoint::Initial),
        Err(error) => StageRecord::failed(
            candidate,
            Stage::PopulationGeometry,
            FailureClass::BoundaryIdentifiability,
            OPERATOR,
            "geometry_failed",
            error.to_string(),
            None,
        )
        .at(PopulationPoint::Initial),
    }
}
