//! The MIE design evaluation (issue #237): every candidate's study under every truth, analysed
//! under every arm by the same frozen analysis, then the operating characteristics, the gates
//! and each arm's selection.

use std::collections::BTreeMap;

use mantra_data::CanonicalEventDocument;
use mantra_model::{ModelPackage, RuntimePolicy};
use mantra_types::{MantraError, Result};

use crate::mie_be::evaluate::{
    evaluate_setting, LoopInputs, OutcomeStore, StudySetting, StudySink,
};
use crate::mie_be::report::{
    assess, characteristic, select, CandidateScreen, DesignInputs, MieBeDesignReport,
    DESIGN_NON_CLAIMS, MIE_BE_DESIGN_REPORT_SCHEMA,
};
use crate::mie_be::request::{IdentifiabilityScreen, MieBeDesignRequest, TruthSpec};
use crate::mie_be::study::materialize;

/// What a design evaluation reads.
pub struct DesignRun<'a> {
    /// The prespecified analysis package.
    pub analysis: &'a ModelPackage,
    pub design_template: &'a CanonicalEventDocument,
    pub scenario: &'a CanonicalEventDocument,
    /// Each truth of the request with its package, in the request's order.
    pub truths: &'a [(TruthSpec, ModelPackage)],
    pub request: &'a MieBeDesignRequest,
    pub policy: &'a RuntimePolicy,
    pub store: &'a dyn OutcomeStore,
    /// Where each simulated study is written, if anywhere.
    pub studies: Option<&'a dyn StudySink>,
}

const COUPLING: &str = "every simulated study is keyed by (seed, mie-be-design-v1, replicate, \
subject, purpose): the same subject (seq<k>/<index>) draws the same random effects in every \
candidate, under every truth and for every arm, and a smaller candidate's subjects are the first of \
a larger one's; residual errors are per subject in record order, shared only where schedules share \
their first samples; the arms analyse the same simulated study and the same fit";

fn screen(
    run: &DesignRun<'_>,
    spec: &IdentifiabilityScreen,
    candidate: &str,
    truth: &TruthSpec,
    plan: &mantra_model::ExecutableModelPlan,
    population: &mantra_data::SegmentedPopulation,
    truth_hash: &str,
) -> CandidateScreen {
    use mantra_identifiability::*;
    let request = IdentifiabilityRequest {
        schema_version: IDENTIFIABILITY_REQUEST_SCHEMA.into(),
        mode: AssessmentMode::PreFitDesign,
        operator: match spec.operator {
            crate::mie_be::request::ScreenOperator::LaplaceExpectedScoreInformation => {
                OperatorSpec::LaplaceExpectedScoreInformation {
                    virtual_subjects: spec.virtual_subjects,
                    seed: spec.seed,
                    interval_half_width_se: 2.0,
                    conditional_hessian_flag_below: 0.0,
                }
            }
            crate::mie_be::request::ScreenOperator::LatentZeroExpectedFim => {
                OperatorSpec::LatentZeroExpectedFim
            }
        },
        thresholds: ThresholdSpec::default(),
        evaluation_points: Vec::new(),
        censoring: CensoringTreatment::default(),
        loading_display_threshold: 0.05,
        time_windows: Vec::new(),
        robustness: RobustnessSpec::default(),
        deficient_membership_threshold: 0.5,
        post_fit: PostFitSpec::default(),
        ambiguity_probe: None,
        marginal_approximation: mantra_model::MarginalApproximation::default(),
    };
    let lineage = Lineage {
        model_hash: truth_hash.into(),
        event_fingerprint: mantra_data::scenario_fingerprint(population).unwrap_or_default(),
        request_hash: mantra_data::canonical_hash(&request).unwrap_or_default(),
        fitted_model_hash: None,
        engine_version: env!("CARGO_PKG_VERSION").into(),
    };
    let mut policy = run.policy.clone();
    policy.capture_subject_failures = true;
    let unavailable = |state: String| CandidateScreen {
        candidate: candidate.into(),
        truth: truth.id.clone(),
        state,
        operator: format!("{:?}", spec.operator),
        reason: None,
        numerical_rank: None,
        null_dimension: None,
        weak_dimension: None,
        smallest_eigenvalue: None,
        weak_or_null_directions: Vec::new(),
        screened_out: false,
    };
    let report = match assess(plan, population, &request, &policy, lineage) {
        Ok(report) => report,
        Err(error) => return unavailable(format!("unavailable: {error}")),
    };
    let point = report.points.first();
    let spectrum = point.and_then(|point| point.spectrum.as_ref());
    let state = format!("{:?}", report.state);
    let null = matches!(
        report.state,
        IdentifiabilityState::LocallyUnidentifiableUnderDesign
    );
    CandidateScreen {
        candidate: candidate.into(),
        truth: truth.id.clone(),
        state,
        operator: format!("{:?}", report.operator.kind),
        reason: point
            .and_then(|point| point.error.clone())
            .or_else(|| report.diagnostics.first().map(|d| d.message.clone())),
        numerical_rank: spectrum.map(|s| s.numerical_rank),
        null_dimension: spectrum.map(|s| s.null_dimension),
        weak_dimension: spectrum.map(|s| s.weak_dimension),
        smallest_eigenvalue: spectrum.map(|s| s.smallest_eigenvalue),
        weak_or_null_directions: point
            .map(|point| {
                point
                    .null_combinations
                    .iter()
                    .map(|combination| {
                        combination
                            .terms
                            .iter()
                            .map(|term| term.parameter.clone())
                            .collect()
                    })
                    .collect()
            })
            .unwrap_or_default(),
        screened_out: null && spec.prune_null,
    }
}

/// The design evaluation.
pub fn evaluate_design(run: &DesignRun<'_>) -> Result<MieBeDesignReport> {
    let request = run.request;
    request.validate()?;
    run.policy.validate()?;
    let analysis_model_hash = run.analysis.semantic_hash()?;
    if let Some(declared) = &request.analysis.model_hash {
        if &analysis_model_hash != declared {
            return Err(MantraError::Validation(format!(
                "the analysis package's semantic hash is {analysis_model_hash}, not the \
                 template's {declared}: the analysis is frozen"
            )));
        }
    }
    if run.truths.len() != request.truths.len() {
        return Err(MantraError::Validation(
            "every truth of the request needs its package".into(),
        ));
    }
    let scenario_population = mantra_data::compile_event_document(run.scenario)?;
    let mut truth_model_hashes = BTreeMap::new();
    for (truth, package) in run.truths {
        truth_model_hashes.insert(truth.id.clone(), package.semantic_hash()?);
    }
    let inputs = LoopInputs {
        analysis: run.analysis,
        scenario: run.scenario,
        request,
        policy: run.policy,
        studies: run.studies,
    };
    let mut identifiability = Vec::new();
    let mut outcomes = Vec::new();
    let mut screened: BTreeMap<String, bool> = BTreeMap::new();
    for candidate in &request.candidates {
        let document = materialize(run.design_template, candidate, &request.analysis.mie)?;
        let population = mantra_data::compile_event_document(&document)?;
        for (truth, package) in run.truths {
            let plan = mantra_fit::compile_with_held(package, None, &population)?;
            let truth_hash = &truth_model_hashes[&truth.id];
            if let Some(spec) = &request.identifiability {
                let record = screen(
                    run,
                    spec,
                    &candidate.id,
                    truth,
                    &plan,
                    &population,
                    truth_hash,
                );
                if record.screened_out {
                    screened.insert(candidate.id.clone(), true);
                }
                identifiability.push(record);
            }
            if screened.get(&candidate.id).copied().unwrap_or(false) {
                continue;
            }
            outcomes.extend(evaluate_setting(
                &inputs,
                &StudySetting {
                    candidate: &candidate.id,
                    truth: &truth.id,
                    truth_plan: &plan,
                    truth_hash,
                    document: &document,
                    population: &population,
                },
                run.store,
            )?);
        }
    }
    let mut characteristics = Vec::new();
    for arm in &request.arms {
        for candidate in &request.candidates {
            for (truth, _) in run.truths {
                let rows: Vec<_> = outcomes
                    .iter()
                    .filter(|o| {
                        o.arm == arm.id && o.candidate == candidate.id && o.truth == truth.id
                    })
                    .collect();
                if rows.is_empty() {
                    continue;
                }
                characteristics.push(characteristic(
                    request,
                    &arm.id,
                    &candidate.id,
                    truth,
                    &rows,
                ));
            }
        }
    }
    let mut assessments = Vec::new();
    for arm in &request.arms {
        for candidate in &request.candidates {
            let rows: Vec<_> = characteristics
                .iter()
                .filter(|c| c.arm == arm.id && c.candidate == candidate.id)
                .collect();
            assessments.push(assess(
                request,
                &arm.id,
                candidate,
                &rows,
                screened.get(&candidate.id).copied().unwrap_or(false),
            ));
        }
    }
    let selections = request
        .arms
        .iter()
        .map(|arm| {
            let rows: Vec<_> = assessments.iter().filter(|a| a.arm == arm.id).collect();
            select(request, &arm.id, &rows, &characteristics)
        })
        .collect();
    let template = serde_json::json!({
        "analysis": request.analysis,
        "design_template": request.design_template,
    });
    Ok(MieBeDesignReport {
        schema_version: MIE_BE_DESIGN_REPORT_SCHEMA.into(),
        non_claims: DESIGN_NON_CLAIMS.into(),
        request: request.clone(),
        inputs: DesignInputs {
            analysis_model_hash,
            analysis_fingerprint: mantra_data::canonical_hash(&template)?,
            truth_model_hashes,
            design_template_fingerprint: mantra_data::semantic_fingerprint(run.design_template)?,
            scenario_fingerprint: mantra_data::scenario_fingerprint(&scenario_population)?,
            engine_version: env!("CARGO_PKG_VERSION").into(),
        },
        coupling: COUPLING.into(),
        identifiability,
        characteristics,
        assessments,
        selections,
        outcomes,
    })
}
