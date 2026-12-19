//! Calibrated discrimination of one prespecified pair of rival models (issue #238, research,
//! `docs/model-discrimination.md`): a statistic of the two models' fits to one dataset, a rule
//! that returns `prefer_a`, `prefer_b` or `indeterminate`, and the rule's operating
//! characteristics under declared generators and designs by repeated simulation and refitting.
//!
//! The result never says a model is true or superior: it says what the declared procedure
//! returned under a named statistic, threshold, design and data-generating scenario.

pub mod dataset;
pub mod decision;
pub mod geometry;
pub mod mapped;
pub mod parametric;
pub mod report;
pub mod request;
pub mod statistic;
pub mod study;

pub use dataset::{analyse_dataset, DatasetAnalysis, DatasetStatus, FitSummary, Pair};
pub use decision::{IndeterminateReason, Judgement, ResolvedRule, ResolvedThreshold};
pub use report::{DiscriminationReport, ObservedDataset, MODEL_DISCRIMINATION_REPORT_SCHEMA};
pub use request::{
    Decision, DiscriminationRequest, Side, StatisticSpec, MODEL_DISCRIMINATION_REQUEST_SCHEMA,
};
pub use statistic::{PairContext, StatisticValue};
pub use study::{
    run_study, CheckpointFile, NoStore, OutcomeStore, Phase, ReplicateOutcome, StudyInputs,
};

use mantra_data::{compile_event_document, CanonicalEventDocument};
use mantra_model::{ModelPackage, RuntimePolicy};
use mantra_types::{MantraError, Result};

/// Refuses, by name, an accelerator over a pair whose fits are under population priors (issue
/// #383): `what` reads the likelihood terms or a noncentral law of refitted likelihoods, and a
/// posterior mode has neither; `mantra discriminate study` calibrates `map_objective_difference`.
pub(crate) fn refuse_population_priors(request: &DiscriminationRequest, what: &str) -> Result<()> {
    for side in [Side::A, Side::B] {
        if request.models.of(side).fit.population_prior.is_some() {
            return Err(MantraError::Validation(format!(
                "{what} is not defined for fits under a population prior (model {} declares \
                 one): it reads likelihood terms, and a posterior mode is not a likelihood; \
                 calibrate map_objective_difference by `mantra discriminate study`",
                side.word()
            )));
        }
    }
    Ok(())
}

/// The observed dataset `events` judged by the request's rule. An empirical threshold is read
/// from `calibrated`, one design of a study report of the same request; without it an empirical
/// threshold has no value and the dataset no decision.
pub fn apply(
    a: &ModelPackage,
    b: &ModelPackage,
    events: &CanonicalEventDocument,
    request: &DiscriminationRequest,
    policy: &RuntimePolicy,
    calibrated: Option<(&DiscriminationReport, &str)>,
) -> Result<DiscriminationReport> {
    request.validate()?;
    let pair = Pair::new(a, b, request, policy)?;
    let mut report = study::report_head(&pair, request)?;
    let thresholds = study::thresholds_with(&pair, request, &report, calibrated)?;
    let rule = study::rule_of(request, thresholds.clone());
    let kept = dataset::without_endpoints(events, &request.leave_out_endpoints);
    let events = &kept;
    let data = compile_event_document(events)?;
    let analysis = analyse_dataset(&pair, events, &data);
    study::left_out_note(&pair, &mut report);
    let boundary = [&analysis.a, &analysis.b]
        .into_iter()
        .flatten()
        .any(|fit| fit.boundary > 0);
    let judged = analysis
        .status
        .statistic()
        .map(|statistic| rule.decide(statistic, boundary));
    let (decision, indeterminate_reason, decision_failure) = match &judged {
        Some(Ok(judgement)) => (
            Some(judgement.decision),
            judgement.indeterminate.as_ref().map(|reason| reason.word()),
            None,
        ),
        Some(Err(reason)) => (None, None, Some(reason.clone())),
        None => (None, None, None),
    };
    let statement =
        match decision {
            Some(Decision::PreferA) | Some(Decision::PreferB) => format!(
            "the declared procedure preferred model {} ({}) on this dataset under the statistic \
             `{}` and the thresholds listed; it does not say the model is true",
            if decision == Some(Decision::PreferA) { "a" } else { "b" },
            if decision == Some(Decision::PreferA) {
                &request.models.a.label
            } else {
                &request.models.b.label
            },
            request.statistic.word()
        ),
            Some(Decision::Indeterminate) => {
                "the declared procedure preferred neither model on this dataset".into()
            }
            None => "the declared procedure returned no decision on this dataset".into(),
        };
    report.observed = Some(ObservedDataset {
        event_fingerprint: mantra_project::identity::canonical_sha256(events)
            .map_err(MantraError::Validation)?,
        // The function each fit minimized: `map(<objective>)` under a population prior.
        objective_name: analysis.fits.as_ref().map(|fits| {
            fits[0]
                .result
                .population_prior()
                .map(|prior| prior.objective.clone())
                .unwrap_or_else(|| fits[0].result.objective_name())
        }),
        endpoint_conflict: analysis
            .status
            .statistic()
            .filter(|statistic| !statistic.endpoints.is_empty())
            .map(|statistic| statistic.endpoint_conflict(0.0)),
        status: analysis.status,
        a: analysis.a,
        b: analysis.b,
        thresholds,
        decision,
        indeterminate_reason,
        decision_failure,
        statement,
    });
    Ok(report)
}
