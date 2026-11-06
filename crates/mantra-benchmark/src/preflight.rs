//! The local identifiability check at the generating truth (issue #86).
//!
//! Before any timing, a synthetic cohort is checked for local numerical estimability of every
//! free fitted coordinate at the generating truth, in its declared chart, with an explicitly named
//! unridged information operator: the Laplace expected score information
//! (`LaplaceExpectedScoreInformation`, every free coordinate, scaled to unit diagonal, Monte Carlo
//! over virtual subjects with a declared seed). It is a local information check at the truth. It
//! is not a guarantee of global or practical identifiability or of successful recovery.

use crate::request::IdentifiabilitySpec;
use mantra_data::SegmentedPopulation;
use mantra_identifiability::{
    assess, AssessmentMode, CensoringTreatment, IdentifiabilityRequest, IdentifiabilityState,
    Lineage, OperatorSpec, PostFitSpec, RobustnessSpec, SpectrumAssessment, ThresholdSpec,
    IDENTIFIABILITY_REQUEST_SCHEMA,
};
use mantra_model::{ExecutableModelPlan, RuntimePolicy};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use std::time::Instant;

/// What the check does and does not say, in the words the report always carries.
pub const PREFLIGHT_STATEMENT: &str =
    "A local numerical-estimability check of the free fitted coordinates at the generating \
truth, in their declared chart, by the named unridged information operator. It is not a \
guarantee of global or practical identifiability or of successful recovery.";

/// The check's verdict. Only the first two let the cohort be called locally full rank.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum PreflightVerdict {
    /// Full numerical rank at the null cutoff.
    LocallyFullRank,
    /// Full numerical rank, with directions below the weak cutoff.
    LocallyFullRankWithWeakDirections,
    /// At least one direction is null: the design cannot inform every free coordinate.
    RankDeficient,
    /// The Monte Carlo operator could not settle a direction or a draw failed.
    Indeterminate,
    /// No supported operator exists for this objective or plan, or the check failed.
    Unsupported,
}

impl PreflightVerdict {
    /// Whether the cohort may be labelled locally identified.
    pub fn labelled_identifiable(self) -> bool {
        matches!(
            self,
            Self::LocallyFullRank | Self::LocallyFullRankWithWeakDirections
        )
    }
}

/// The record of one check.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct PreflightRecord {
    pub verdict: PreflightVerdict,
    /// True only for a full-rank verdict.
    pub labelled_identifiable: bool,
    pub statement: String,
    /// The named operator, or the operator that would have been named.
    pub operator: String,
    /// The objective the fit minimizes, by name.
    pub objective: String,
    /// The request the operator was evaluated under, as run.
    #[schemars(with = "Option<serde_json::Value>")]
    pub request: Option<IdentifiabilityRequest>,
    /// The operator's own declaration: expectation, random-effect treatment, chart, censoring and
    /// missing treatment, regularization (none), Monte Carlo draws and seed.
    #[schemars(with = "Option<serde_json::Value>")]
    pub declaration: Option<mantra_identifiability::OperatorDeclaration>,
    /// Every free coordinate the operator covers, in the operator's order.
    pub free_coordinates: Vec<String>,
    /// The held-parameter request, listed and excluded from the rank test.
    #[schemars(with = "Option<serde_json::Value>")]
    pub held: Option<mantra_model::held::HeldParameterRequest>,
    pub virtual_subjects: usize,
    pub seed: u64,
    /// The null cutoff as a fraction of the largest eigenvalue.
    pub rank_cutoff_relative: f64,
    #[schemars(with = "Option<serde_json::Value>")]
    pub spectrum: Option<SpectrumAssessment>,
    /// Draws or virtual subjects that failed, and every other note that capped the verdict.
    pub failed_draws: Vec<String>,
    pub diagnostics: Vec<String>,
    /// Why no spectrum exists, where none does.
    pub unavailable_reason: Option<String>,
    pub seconds: f64,
}

impl PreflightRecord {
    fn unavailable(
        objective: &str,
        spec: &IdentifiabilitySpec,
        reason: String,
        plan: &ExecutableModelPlan,
        seconds: f64,
    ) -> Self {
        Self {
            verdict: PreflightVerdict::Unsupported,
            labelled_identifiable: false,
            statement: PREFLIGHT_STATEMENT.into(),
            operator: "laplace_expected_score_information".into(),
            objective: objective.into(),
            request: None,
            declaration: None,
            free_coordinates: Vec::new(),
            held: plan.held_parameter_request(),
            virtual_subjects: spec.virtual_subjects,
            seed: spec.seed,
            rank_cutoff_relative: ThresholdSpec::default().null.relative,
            spectrum: None,
            failed_draws: Vec::new(),
            diagnostics: Vec::new(),
            unavailable_reason: Some(reason),
            seconds,
        }
    }
}

/// The identifiability request a preflight runs: the Laplace expected score information at the
/// plan's own values (the generating truth), thresholds at their documented defaults.
pub fn preflight_request(spec: &IdentifiabilitySpec) -> IdentifiabilityRequest {
    IdentifiabilityRequest {
        schema_version: IDENTIFIABILITY_REQUEST_SCHEMA.into(),
        mode: AssessmentMode::PreFitDesign,
        operator: OperatorSpec::LaplaceExpectedScoreInformation {
            virtual_subjects: spec.virtual_subjects,
            seed: spec.seed,
            interval_half_width_se: 2.0,
            conditional_hessian_flag_below: 0.0,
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
    }
}

/// Checks the generating truth `truth_plan` (held parameters applied) on the cohort.
pub fn preflight(
    truth_plan: &ExecutableModelPlan,
    population: &SegmentedPopulation,
    spec: &IdentifiabilitySpec,
    objective: &str,
    supported_objective: bool,
    policy: &RuntimePolicy,
    lineage: Lineage,
) -> PreflightRecord {
    let start = Instant::now();
    if !supported_objective {
        return PreflightRecord::unavailable(
            objective,
            spec,
            format!(
                "no unridged information operator is defined here for the objective {objective}: \
                 the Laplace expected score information is that of LaplaceContinuous"
            ),
            truth_plan,
            start.elapsed().as_secs_f64(),
        );
    }
    let request = preflight_request(spec);
    let mut run_policy = policy.clone();
    run_policy.capture_subject_failures = true;
    let report = match assess(truth_plan, population, &request, &run_policy, lineage) {
        Ok(report) => report,
        Err(error) => {
            return PreflightRecord::unavailable(
                objective,
                spec,
                format!("the check could not run: {error}"),
                truth_plan,
                start.elapsed().as_secs_f64(),
            );
        }
    };
    let point = report.points.first();
    let verdict = match (report.state, point.and_then(|p| p.spectrum.as_ref())) {
        (_, None) => PreflightVerdict::Unsupported,
        (IdentifiabilityState::LocallyIdentifiedAtTestedPoints, _) => {
            PreflightVerdict::LocallyFullRank
        }
        (IdentifiabilityState::WeaklyInformedUnderDesign, Some(spectrum))
            if spectrum.null_dimension == 0 && spectrum.indeterminate_dimension == 0 =>
        {
            PreflightVerdict::LocallyFullRankWithWeakDirections
        }
        (IdentifiabilityState::LocallyUnidentifiableUnderDesign, _) => {
            PreflightVerdict::RankDeficient
        }
        _ => PreflightVerdict::Indeterminate,
    };
    let mut notes: Vec<String> = report
        .diagnostics
        .iter()
        .map(|d| d.message.clone())
        .collect();
    if let Some(point) = point {
        notes.extend(point.diagnostics.iter().map(|d| d.message.clone()));
    }
    let failed_draws = notes
        .iter()
        .filter(|note| note.contains("failed evaluation"))
        .cloned()
        .collect();
    let unavailable_reason = match (point, verdict) {
        (Some(point), PreflightVerdict::Unsupported) => point
            .error
            .clone()
            .or_else(|| Some("the operator produced no spectrum".into())),
        (None, _) => Some("the report holds no evaluated point".into()),
        _ => None,
    };
    PreflightRecord {
        verdict,
        labelled_identifiable: verdict.labelled_identifiable(),
        statement: PREFLIGHT_STATEMENT.into(),
        operator: "laplace_expected_score_information".into(),
        objective: objective.into(),
        declaration: Some(report.operator.clone()),
        // The operator's own parameter list: every free coordinate it covers, in its order. (A
        // point's display labels list the fixed effects only.)
        free_coordinates: report.operator.parameters.clone(),
        held: truth_plan.held_parameter_request(),
        virtual_subjects: spec.virtual_subjects,
        seed: spec.seed,
        rank_cutoff_relative: request.thresholds.null.relative,
        spectrum: point.and_then(|p| p.spectrum.clone()),
        request: Some(request),
        failed_draws,
        diagnostics: notes,
        unavailable_reason,
        seconds: start.elapsed().as_secs_f64(),
    }
}
