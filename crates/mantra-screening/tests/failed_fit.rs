//! A candidate whose fit fails (issue #50): the objective stage is `failed` with a named class and
//! code, every stage that needs the fit is `not_run` by `fit_failed`, the failure is in the
//! report's `failures` and its class in the denominators, and the candidate stays in the ledger,
//! the comparison's counts and the policy's classification.

mod support;

use mantra_authoring::TransformOperation;
use mantra_data::load_event_document;
use mantra_model::RuntimePolicy;
use mantra_screening::{screen, FailureClass, Runtime, Stage, StageStatus};
use support::*;

#[test]
fn a_failed_fit_is_recorded_and_everything_after_it_is_not_run() {
    let mut request = small_request();
    request.proposals.residual.truncate(1);
    request.proposals.iiv.truncate(1);
    // An absorption rate of 1e300 at the start: every subject's conditional-mode search fails
    // at the first evaluation, so the fit returns an error, not a result.
    request.proposals.disposition[1] = operations_proposal(
        "unreachable_start",
        "two_compartment",
        "a start no conditional-mode search survives",
        vec![
            TransformOperation::AddPeripheral {
                individuals: None,
                clearance: param("Q", 2.0, "L/h"),
                volume: param("VP", 40.0, "L"),
            },
            TransformOperation::SetInitial {
                parameter: "Ka".into(),
                value: 1e300,
            },
        ],
    );
    request.objective.fit.max_iterations = 10;
    request.predictive.in_sample_npde.replicates = 5;
    request.stability.multistart = None;
    let bytes = std::fs::read(root().join(BASE_EVENTS)).unwrap();
    let events = load_event_document(&bytes).unwrap().document;
    let (_, population) = base_events();
    let report = screen(
        &base_model_bytes(),
        &events,
        &population,
        &request,
        &RuntimePolicy::default(),
        &Runtime::default(),
    )
    .unwrap()
    .report;
    assert_eq!(report.ledger.len(), 2);
    let failed = report
        .ledger
        .iter()
        .find(|r| r.stages.objective.status == StageStatus::Failed)
        .expect("the unreachable start fails its fit");
    let failure = failed.stages.objective.failure.as_ref().unwrap();
    assert_eq!(failure.code, "fit_error");
    assert_eq!(failure.stage, Stage::Objective);
    assert_eq!(
        failure.class,
        FailureClass::ConditionalModeOrObjectiveEvaluation,
        "{}",
        failure.message
    );
    assert!(
        failure.message.contains("ConditionalModeSearch"),
        "{}",
        failure.message
    );
    assert!(failed.stages.objective.output.is_none());
    // The stages that read the fit are not run, by name; the ones that do not still ran.
    assert_eq!(failed.stages.feasibility.status, StageStatus::Completed);
    assert_ne!(failed.stages.local_geometry.status, StageStatus::NotRun);
    for g in &failed.stages.population_geometry {
        assert_eq!(g.status, StageStatus::NotRun);
        assert_eq!(g.reason.as_deref(), Some("fit_failed"));
    }
    assert_eq!(failed.stages.stability.status, StageStatus::NotRun);
    assert_eq!(
        failed.stages.stability.reason.as_deref(),
        Some("fit_failed")
    );
    assert!(!failed.fitted());
    // In the failures and the denominators, and still classified by the policy.
    assert!(report.failures.contains(failure));
    assert_eq!(report.denominators.fitted, 1);
    assert_eq!(
        report.denominators.failed_by_class[&FailureClass::ConditionalModeOrObjectiveEvaluation],
        1
    );
    assert!(report
        .decisions
        .main
        .classification
        .contains_key(&failed.candidate_id));
    let comparison = report.comparison.as_ref().unwrap();
    assert_eq!(comparison.candidates.len(), 2);
    assert_eq!(comparison.counts.compared, 1);
    // No separation is computed for a candidate that has no fit.
    assert!(report
        .separations
        .iter()
        .all(|s| s.a != failed.candidate_id && s.b != failed.candidate_id));
}

/// A geometry stage whose operator's assessment is `indeterminate` (here the local information
/// at a clearance of 1e300, where the subjects' contributions fail) is `indeterminate` by
/// `identifiability_indeterminate`, keeps its output, and its state is the assessment's.
#[test]
fn an_indeterminate_assessment_makes_an_indeterminate_stage_that_keeps_its_output() {
    let mut request = small_request();
    request.proposals.residual.truncate(1);
    request.proposals.iiv.truncate(1);
    request.proposals.disposition[1] = operations_proposal(
        "unreachable_clearance",
        "two_compartment",
        "a clearance no evaluation survives",
        vec![
            TransformOperation::AddPeripheral {
                individuals: None,
                clearance: param("Q", 2.0, "L/h"),
                volume: param("VP", 40.0, "L"),
            },
            TransformOperation::SetInitial {
                parameter: "CL".into(),
                value: 1e300,
            },
        ],
    );
    request.objective.fit.max_iterations = 5;
    request.predictive.in_sample_npde.replicates = 5;
    request.stability.multistart = None;
    let bytes = std::fs::read(root().join(BASE_EVENTS)).unwrap();
    let events = load_event_document(&bytes).unwrap().document;
    let (_, population) = base_events();
    let report = screen(
        &base_model_bytes(),
        &events,
        &population,
        &request,
        &RuntimePolicy::default(),
        &Runtime::default(),
    )
    .unwrap()
    .report;
    let record = report
        .ledger
        .iter()
        .find(|r| r.stages.local_geometry.status == StageStatus::Indeterminate)
        .expect("the local assessment at CL = 1e300 is indeterminate");
    let stage = &record.stages.local_geometry;
    assert_eq!(
        stage.reason.as_deref(),
        Some("identifiability_indeterminate")
    );
    assert!(stage.failure.is_none());
    let output = stage.output.as_ref().expect("the output is kept");
    assert_eq!(
        output.identifiability.state,
        mantra_identifiability::IdentifiabilityState::Indeterminate
    );
}

/// Why a screening's own candidates are always ranked within one likelihood-treatment class
/// (issue #50): the typed operations a screening may use cannot leave the built-in normal
/// family, so a log-normal error is refused by name before it is a candidate (and a JSON patch,
/// the only way to write one, is not a screening operation; `contract.rs`). The candidate is
/// kept in the ledger as `transform_refused`, in the denominators, and every ranking-gated check
/// of the comparison holds over the candidates that did compile. The gate's mapping of a check
/// that does not hold to `no_commensurate_pair` is `policy.rs`'s.
#[test]
fn a_likelihood_outside_the_normal_family_is_refused_before_it_is_a_candidate() {
    let mut request = small_request();
    request.proposals.iiv.truncate(1);
    request.proposals.residual[1] = operations_proposal(
        "log_normal_error",
        "proportional_normal",
        "an error on the log scale: a declaration class of its own",
        vec![TransformOperation::SetResidualError {
            endpoint: "DV".into(),
            likelihood: serde_json::json!({"kind": "log_normal", "sigma_log": "SIGMA_PROP"}),
            new_parameters: vec![],
        }],
    );
    request.objective.fit.max_iterations = 10;
    request.predictive.in_sample_npde.replicates = 5;
    request.stability.multistart = None;
    let bytes = std::fs::read(root().join(BASE_EVENTS)).unwrap();
    let events = load_event_document(&bytes).unwrap().document;
    let (_, population) = base_events();
    let report = screen(
        &base_model_bytes(),
        &events,
        &population,
        &request,
        &RuntimePolicy::default(),
        &Runtime::default(),
    )
    .unwrap()
    .report;
    assert_eq!(report.ledger.len(), 4);
    let refused: Vec<_> = report
        .ledger
        .iter()
        .filter(|r| r.axes.values().any(|p| p == "log_normal_error"))
        .collect();
    assert_eq!(refused.len(), 2);
    let refused = refused[0];
    match &refused.materialization {
        mantra_screening::Materialization::TransformRefused { message, .. } => {
            assert!(
                message.contains("not one of the built-in normal kinds"),
                "{message}"
            )
        }
        other => panic!("{other:?}"),
    }
    assert_eq!(refused.stages.objective.status, StageStatus::NotRun);
    assert_eq!(report.denominators.unmaterialized, 2);
    let comparison = report
        .comparison
        .as_ref()
        .unwrap_or_else(|| panic!("{:?}", report.comparison_unavailable));
    assert!(
        comparison.checks.iter().all(|c| c.holds),
        "{:?}",
        comparison.checks
    );
    for record in report.ledger.iter().filter(|r| r.fitted()) {
        let objective = record.stages.objective.output.as_ref().unwrap();
        assert!(objective.ranking_mismatches.is_empty());
    }
}
