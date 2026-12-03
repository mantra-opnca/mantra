//! Stage 1, feasibility and data support: the candidate's compiled plan against the data. The
//! dose routes are admitted by the compiled route table and the same dose shapes the kernels use;
//! the record states are counted as they are declared; a random-effect level, occasion, group or
//! lumped-IOV declaration v1 does not screen is a named `unsupported` outcome; a proposal's
//! declared data support is checked by name. Nothing here lowers a model silently.

use std::collections::BTreeMap;

use mantra_data::{
    lower_doses_for_execution, CanonicalEventDocument, DoseAdministration, EventKind,
    SegmentedPopulation,
};
use mantra_engine::dose_route::shape_of_event;
use mantra_model::{
    CompilationNotice, DoseShape, ExecutableModelPlan, ModelPackage, RandomEffectLevel,
};
use mantra_project::comparison::event_counts;
use mantra_types::Result;
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

use super::StageRecord;
use crate::failure::{FailureClass, Stage};
use crate::request::{Axis, DataSupport, Proposal};

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct RecordCounts {
    pub observed: u64,
    pub censored: u64,
    pub aggregate: u64,
    pub excluded: u64,
    pub missing: u64,
    pub doses: u64,
    pub subjects: u64,
    pub subjects_with_observations: u64,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct RouteAdmission {
    /// `iv_bolus`, `iv_infusion`, `extravascular_instantaneous` or `extravascular_finite`.
    pub shape: String,
    pub doses: u64,
    pub admitted: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub error: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct DataSupportCheck {
    pub proposal: String,
    pub requirement: DataSupport,
    pub holds: bool,
    pub value: String,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct FeasibilityOutput {
    pub record_counts: RecordCounts,
    pub routes: Vec<RouteAdmission>,
    /// The random-effect levels the model declares, by name.
    pub random_effect_levels: Vec<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub compilation_notices: Vec<CompilationNotice>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub data_support: Vec<DataSupportCheck>,
}

pub const OPERATOR: &str = "feasibility";

/// Compiles a candidate's package the way the CLI does: the plan, then its series-backed
/// covariates bound against the data's declarations.
pub fn compile_against(
    package: &ModelPackage,
    population: &SegmentedPopulation,
) -> Result<ExecutableModelPlan> {
    let plan = package.compile()?;
    mantra_engine::covariates::bind_series_backed_covariates(plan, &population.declarations)
}

fn level_word(level: &RandomEffectLevel) -> String {
    match level {
        RandomEffectLevel::Subject => "subject".into(),
        RandomEffectLevel::Occasion(_) => "occasion".into(),
        RandomEffectLevel::InferredOccasion(_) => "inferred_occasion".into(),
        RandomEffectLevel::Period(_) => "period".into(),
        RandomEffectLevel::Group { covariate, .. } => format!("group[{}]", covariate.0),
    }
}

/// Runs the stage. `proposals` are the candidate's chosen proposals (every derivation's), for
/// their declared data support.
#[allow(clippy::too_many_arguments)]
pub fn run(
    candidate: &str,
    plan: &ExecutableModelPlan,
    package: &ModelPackage,
    events: &CanonicalEventDocument,
    population: &SegmentedPopulation,
    proposals: &[(Axis, Proposal)],
    catalog_version: u32,
    occasion_fitter_declared: bool,
) -> StageRecord<FeasibilityOutput> {
    let counts = event_counts(events);
    let doses = events
        .records
        .iter()
        .filter(|r| matches!(r.event, EventKind::Dose { .. }))
        .count() as u64;
    let record_counts = RecordCounts {
        observed: counts.observed,
        censored: counts.censored,
        aggregate: counts.aggregate,
        excluded: counts.excluded,
        missing: counts.missing,
        doses,
        subjects: counts.subjects.len() as u64,
        subjects_with_observations: counts.with_observations.len() as u64,
    };
    let random_effect_levels: Vec<String> = package
        .scientific_model
        .random_effects
        .iter()
        .map(|b| level_word(&b.level))
        .collect();

    // Unsupported declarations, by name, before anything is evaluated.
    let unsupported = |code: &str, message: String| {
        StageRecord::unsupported(candidate, Stage::Feasibility, OPERATOR, code, message)
    };
    let supported_iov: &[&str] = match (catalog_version >= 2, occasion_fitter_declared) {
        (true, true) => &["base", "none", "iov_lumped_kappa", "occasion_kappa"],
        (true, false) => &["base", "none", "iov_lumped_kappa"],
        _ => &[],
    };
    if catalog_version >= 2 && !occasion_fitter_declared {
        if let Some((_, proposal)) = proposals
            .iter()
            .find(|(axis, p)| *axis == Axis::Iov && p.mechanism == "occasion_kappa")
        {
            return unsupported(
                "occasion_fitter_not_declared",
                format!(
                    "the occasion-level proposal {} needs the request to declare how an \
                     occasion-aware candidate is fitted (objective.occasion)",
                    proposal.id
                ),
            );
        }
    }
    if let Some((_, proposal)) = proposals
        .iter()
        .find(|(axis, p)| *axis == Axis::Iov && !supported_iov.contains(&p.mechanism.as_str()))
    {
        return if catalog_version >= 2 {
            unsupported(
                "iov_proposal_unsupported",
                format!(
                    "the inter-occasion proposal {} ({}) is not a subset the screening supports",
                    proposal.id, proposal.mechanism
                ),
            )
        } else {
            unsupported(
                "iov_proposal_unsupported_in_v1",
                "an inter-occasion variability proposal is not screened in v1 (issue #81 tracks \
                 the occasion/group information it needs; catalog v2 screens lumped IOV)"
                    .into(),
            )
        };
    }
    if !plan.group_chain.is_empty() {
        return unsupported(
            "unsupported_random_effect_level",
            "the model declares a group-level random-effect block; v1 screens subject-level \
             random effects only"
                .into(),
        );
    }
    if plan.period_block.is_some() {
        return unsupported(
            "unsupported_random_effect_level",
            "the model declares a period-level random-effect block; the screening fits subject- \
             and occasion-level blocks only"
                .into(),
        );
    }
    if plan.occasion_block.is_some() {
        if catalog_version < 2 {
            return unsupported(
                "unsupported_random_effect_level",
                "the model declares an occasion-level random-effect block; v1 screens \
                 subject-level random effects only (catalog v2 screens one occasion block)"
                    .into(),
            );
        }
        if !occasion_fitter_declared {
            return unsupported(
                "occasion_fitter_not_declared",
                "the model declares an occasion-level random-effect block and the request \
                 declares no occasion-aware fitter (objective.occasion)"
                    .into(),
            );
        }
        if !plan.iov_lumped.is_empty() {
            return unsupported(
                "unsupported_random_effect_level",
                "the model declares both an occasion-level block and lumped occasion etas; the \
                 screening fits one of the two"
                    .into(),
            );
        }
    }
    if !plan.iov_lumped.is_empty() {
        if catalog_version < 2 {
            return unsupported(
                "unsupported_random_effect_level",
                "the model declares lumped inter-occasion effects; v1 screens subject-level \
                 random effects only (catalog v2 screens lumped IOV)"
                    .into(),
            );
        }
        let kind = serde_json::to_value(&package.scientific_model.components)
            .ok()
            .and_then(|v| v[0]["kind"].as_str().map(str::to_string))
            .unwrap_or_default();
        if kind == "generic_ode" {
            return unsupported(
                "iov_lumped_kernel_unsupported",
                "lumped inter-occasion effects on a generic_ode component are not executed (the \
                 masked per-segment execution covers the analytical, mammillary, \
                 matrix-exponential and transit kernels)"
                    .into(),
            );
        }
    }
    let occasion_screened = catalog_version >= 2 && occasion_fitter_declared;
    if let Some(level) = random_effect_levels
        .iter()
        .find(|level| level.as_str() != "subject" && !(occasion_screened && *level == "occasion"))
    {
        return unsupported(
            "unsupported_random_effect_level",
            format!("the model declares a {level}-level random-effect block"),
        );
    }
    if plan.population_mixture.is_some() {
        return unsupported(
            "population_mixture_unsupported_in_v1",
            "the model declares a population mixture; v1 screens single-class models".into(),
        );
    }
    if !plan.residual_effect_bindings.is_empty() {
        return unsupported(
            "residual_effect_bindings_unsupported_in_v1",
            "the model binds random effects into its residual error; v1 does not screen it".into(),
        );
    }

    // Route admission by the compiled table, over the lowered dose records: a segmented
    // population still holds the canonical `dose` records, which name no execution shape until
    // they are lowered, as every executor lowers them.
    let table = plan.kernel.route_table();
    let mut shapes: BTreeMap<String, (DoseShape, u64)> = BTreeMap::new();
    for subject in &population.subjects {
        let lowered = match lower_doses_for_execution(subject) {
            Ok(lowered) => lowered,
            Err(error) => {
                return StageRecord::failed(
                    candidate,
                    Stage::Feasibility,
                    FailureClass::DataGeneration,
                    OPERATOR,
                    "dose_lowering_failed",
                    format!("subject {}: {error}", subject.subject.0),
                    None,
                );
            }
        };
        for record in &lowered.events {
            if let Some(shape) = shape_of_event(&record.event) {
                shapes.entry(format!("{shape:?}")).or_insert((shape, 0)).1 += 1;
            }
        }
    }
    let routes: Vec<RouteAdmission> = shapes
        .into_values()
        .map(|(shape, doses)| match table.admit(shape) {
            Ok(()) => RouteAdmission {
                shape: shape_word(shape).into(),
                doses,
                admitted: true,
                error: None,
            },
            Err(error) => RouteAdmission {
                shape: shape_word(shape).into(),
                doses,
                admitted: false,
                error: Some(error.to_string()),
            },
        })
        .collect();

    // Declared data support.
    let mut data_support = Vec::new();
    let observed_per_subject: BTreeMap<&str, u64> = {
        let mut map = BTreeMap::new();
        for record in &events.records {
            if matches!(record.event, EventKind::Observation { .. }) {
                *map.entry(record.subject.0.as_str()).or_insert(0) += 1;
            }
        }
        map
    };
    for (_, proposal) in proposals {
        for requirement in &proposal.required_data_support {
            let (holds, value) = match requirement {
                DataSupport::Route { administration } => {
                    let n = events
                        .records
                        .iter()
                        .filter(|r| {
                            matches!(&r.event, EventKind::Dose { administration: a, .. } if a == administration)
                        })
                        .count();
                    (n > 0, format!("{n} {} doses", word(*administration)))
                }
                DataSupport::MinSubjects { n } => {
                    let subjects = counts.subjects.len() as u64;
                    (subjects >= *n, format!("{subjects} subjects"))
                }
                DataSupport::MinObservedPerSubject { n } => {
                    let least = counts
                        .subjects
                        .iter()
                        .map(|s| observed_per_subject.get(s.as_str()).copied().unwrap_or(0))
                        .min()
                        .unwrap_or(0);
                    (
                        least >= *n,
                        format!("fewest observed records per subject {least}"),
                    )
                }
                DataSupport::Endpoint { id } => {
                    let declared = package
                        .scientific_model
                        .endpoints
                        .iter()
                        .any(|e| e.id.0 == *id);
                    let observed = events.records.iter().any(|r| {
                        r.endpoint.as_ref().is_some_and(|e| e.0 == *id)
                            && matches!(r.event, EventKind::Observation { .. })
                    });
                    (
                        declared && (observed || package.scientific_model.endpoints.len() == 1),
                        format!("endpoint {id}: declared {declared}, observed records name it {observed}"),
                    )
                }
                DataSupport::Covariate { id } => {
                    let n = events
                        .records
                        .iter()
                        .filter(|r| matches!(&r.event, EventKind::CovariateValue { covariate, .. } if covariate == id))
                        .count();
                    (n > 0, format!("{n} covariate records of {id}"))
                }
                DataSupport::NoCensoredRecords => (
                    counts.censored == 0,
                    format!("{} censored records", counts.censored),
                ),
            };
            data_support.push(DataSupportCheck {
                proposal: proposal.id.clone(),
                requirement: requirement.clone(),
                holds,
                value,
            });
        }
    }

    let output = FeasibilityOutput {
        record_counts,
        routes,
        random_effect_levels,
        compilation_notices: plan.compilation_notices(),
        data_support,
    };
    if let Some(route) = output.routes.iter().find(|r| !r.admitted) {
        return StageRecord::failed(
            candidate,
            Stage::Feasibility,
            FailureClass::CompileRejection,
            OPERATOR,
            "route_not_admitted",
            route.error.clone().unwrap_or_default(),
            Some(output),
        );
    }
    if let Some(check) = output.data_support.iter().find(|c| !c.holds) {
        return StageRecord::failed(
            candidate,
            Stage::Feasibility,
            FailureClass::DataGeneration,
            OPERATOR,
            "data_support_unmet",
            format!(
                "proposal {} requires {:?}; the data give {}",
                check.proposal, check.requirement, check.value
            ),
            Some(output),
        );
    }
    if output.record_counts.subjects_with_observations == 0 {
        return StageRecord::failed(
            candidate,
            Stage::Feasibility,
            FailureClass::DataGeneration,
            OPERATOR,
            "no_observed_records",
            "no subject carries an observed, censored or aggregate record",
            Some(output),
        );
    }
    StageRecord::completed(output)
}

fn shape_word(shape: DoseShape) -> &'static str {
    match shape {
        DoseShape::IvBolus => "iv_bolus",
        DoseShape::IvInfusion => "iv_infusion",
        DoseShape::ExtravascularInstantaneous => "extravascular_instantaneous",
        DoseShape::ExtravascularFinite => "extravascular_finite",
    }
}

fn word(administration: DoseAdministration) -> &'static str {
    match administration {
        DoseAdministration::Iv => "intravenous",
        DoseAdministration::Extravascular => "extravascular",
    }
}
