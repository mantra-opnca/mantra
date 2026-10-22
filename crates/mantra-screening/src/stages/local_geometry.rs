//! Stage 2, local geometry: the individual-law expected Fisher information at the zero random
//! effect of the candidate's initial plan, named for what it is, and the pre-fit identifiability
//! assessment of the request's named operator. Local individual information; never called
//! population information.

use mantra_data::SegmentedPopulation;
use mantra_identifiability::{assess, IdentifiabilityReport, IdentifiabilityRequest, Lineage};
use mantra_information::{information_decomposition, InformationKind, InformationMatrix};
use mantra_model::{ExecutableModelPlan, RuntimePolicy};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

use super::StageRecord;
use crate::failure::{FailureClass, Stage};

/// The declaration of an information operator as `InformationMatrix` states it, without its
/// values.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct InformationDeclaration {
    pub kind: InformationKind,
    /// Local individual-law information or population information: stated, never inferred.
    pub level: String,
    pub parameters: Vec<String>,
    pub chart: String,
    pub expectation: String,
    pub random_effect_treatment: String,
    pub observation_model: String,
    pub censoring_treatment: String,
    pub missing_treatment: String,
    pub regularization: f64,
    pub factorization_status: String,
    pub dimension: u64,
    pub failed_subjects: u64,
}

impl InformationDeclaration {
    pub fn of(matrix: &InformationMatrix, level: &str, failed_subjects: usize) -> Self {
        Self {
            kind: matrix.kind,
            level: level.into(),
            parameters: matrix.parameters.clone(),
            chart: matrix.chart.clone(),
            expectation: matrix.expectation.clone(),
            random_effect_treatment: matrix.random_effect_treatment.clone(),
            observation_model: matrix.observation_model.clone(),
            censoring_treatment: matrix.censoring_treatment.clone(),
            missing_treatment: matrix.missing_treatment.clone(),
            regularization: matrix.regularization,
            factorization_status: matrix.factorization_status.clone(),
            dimension: matrix.values.len() as u64,
            failed_subjects: failed_subjects as u64,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct LocalGeometryOutput {
    pub information: InformationDeclaration,
    pub identifiability: IdentifiabilityReport,
}

pub const OPERATOR: &str = "individual_expected_fim_at_eta_zero";

/// The warning a stage carries where it evaluates the fixed-effect information of an
/// occasion-level plan at the zero latent vector in place of the eta-zero operator the request
/// names: the same definition on a plan whose latent vector is `[eta; kappa]`.
pub const LATENT_ZERO_WARNING: &str = "occasion-level plan: the fixed-effect expected information \
     is evaluated at the zero latent vector [eta; kappa] (fixed_effect_expected_fim_at_latent_zero), \
     the eta-zero operator's definition on an occasion-level plan";

/// The request's operator as it applies to `plan`: on an occasion-level plan the eta-zero
/// operator is its latent-zero counterpart; every other operator is the request's own.
pub fn operator_for(
    plan: &ExecutableModelPlan,
    request: &IdentifiabilityRequest,
) -> (IdentifiabilityRequest, bool) {
    if plan.occasion_block.is_some()
        && request.operator == mantra_identifiability::OperatorSpec::EtaZeroExpectedFim
    {
        let mut mapped = request.clone();
        mapped.operator = mantra_identifiability::OperatorSpec::LatentZeroExpectedFim;
        (mapped, true)
    } else {
        (request.clone(), false)
    }
}

#[allow(clippy::too_many_arguments)]
pub fn run(
    candidate: &str,
    plan: &ExecutableModelPlan,
    population: &SegmentedPopulation,
    request: &IdentifiabilityRequest,
    finite_difference_step: f64,
    policy: &RuntimePolicy,
    model_hash: &str,
    event_fingerprint: &str,
) -> StageRecord<LocalGeometryOutput> {
    let occasion = plan.occasion_block.is_some();
    let decomposition = match information_decomposition(
        if occasion {
            InformationKind::FixedEffectExpectedFimAtLatentZero
        } else {
            InformationKind::IndividualExpectedFimAtEtaZero
        },
        plan,
        population,
        policy,
        finite_difference_step,
    ) {
        Ok(d) => d,
        Err(error) => {
            return StageRecord::failed(
                candidate,
                Stage::LocalGeometry,
                FailureClass::BoundaryIdentifiability,
                OPERATOR,
                "local_information_failed",
                error.to_string(),
                None,
            )
        }
    };
    let information = InformationDeclaration::of(
        &decomposition.information,
        "individual",
        decomposition.failed_subjects.len(),
    );
    let lineage = Lineage {
        model_hash: model_hash.into(),
        event_fingerprint: event_fingerprint.into(),
        request_hash: mantra_data::canonical_hash(request).unwrap_or_default(),
        fitted_model_hash: None,
        engine_version: env!("CARGO_PKG_VERSION").into(),
    };
    let (request, _) = operator_for(plan, request);
    let request = &request;
    let warn = |mut record: StageRecord<LocalGeometryOutput>| {
        if occasion {
            record.warnings.push(LATENT_ZERO_WARNING.into());
        }
        record
    };
    match assess(plan, population, request, policy, lineage) {
        Ok(identifiability) => warn({
            let indeterminate = identifiability.state
                == mantra_identifiability::IdentifiabilityState::Indeterminate;
            StageRecord::completed_unless(
                LocalGeometryOutput {
                    information,
                    identifiability,
                },
                indeterminate,
                super::population_geometry::INDETERMINATE_REASON,
            )
        }),
        Err(error) => StageRecord::failed(
            candidate,
            Stage::LocalGeometry,
            FailureClass::BoundaryIdentifiability,
            OPERATOR,
            "local_identifiability_failed",
            error.to_string(),
            None,
        ),
    }
}
