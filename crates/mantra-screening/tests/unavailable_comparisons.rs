//! Two refusals that leave no number behind:
//!
//! - a screen whose policy names a reference tuple that is not a candidate has no comparison, and
//!   says why, while the candidates that were enumerated are still screened;
//! - a covariate score screen refuses a null that is a maximum a posteriori fit under a population
//!   prior (issue #202), naming the prior's digest, before it evaluates anything.

mod support;

use std::collections::BTreeMap;

use mantra_data::{compile_event_document, load_event_document};
use mantra_model::{load_model_package, MarginalApproximation, RuntimePolicy};
use mantra_screening::covariate_score::{
    default_information, screen_covariates, CandidateSpec, CovariateScreeningRequest, Evaluation,
    FormSpec, GateRule, GateStatistic, Multiplicity, NullFit, COVARIATE_SCREENING_REQUEST_SCHEMA,
};
use mantra_screening::request::ReferenceChoice;
use mantra_screening::{screen, Runtime, StageStatus};
use support::*;

#[test]
fn a_reference_that_is_not_a_candidate_leaves_the_comparison_unavailable_by_name() {
    let mut request = small_request();
    request.proposals.residual.truncate(1);
    request.proposals.iiv.truncate(1);
    // The disposition axis holds the two-compartment proposal only, so every tuple has a non-base
    // disposition, and a reference that leaves every axis at its base mechanism matches none.
    request.proposals.disposition.remove(0);
    request.policy.reference = ReferenceChoice::Candidate {
        axes: BTreeMap::new(),
    };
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
    assert!(report.comparison.is_none());
    assert_eq!(
        report.comparison_unavailable.as_deref(),
        Some("reference_not_enumerated: the policy's reference is not a candidate")
    );
    // The one enumerated candidate is still screened as usual.
    assert_eq!(report.ledger.len(), 1);
    let fitted: Vec<_> = report
        .ledger
        .iter()
        .filter(|r| r.stages.objective.status == StageStatus::Completed)
        .collect();
    assert_eq!(fitted.len(), 1, "{:?}", report.ledger.len());
}

#[test]
fn a_maximum_a_posteriori_null_is_refused_by_its_prior_digest() {
    let root = |path: &str| format!("{}/../../{path}", env!("CARGO_MANIFEST_DIR"));
    let package = load_model_package(
        &std::fs::read(root(
            "validation/covariates/fixtures/initial_naive.model.json",
        ))
        .unwrap(),
    )
    .unwrap()
    .package;
    let loaded = load_event_document(
        &std::fs::read(root(
            "validation/covariates/fixtures/population.events.json",
        ))
        .unwrap(),
    )
    .unwrap();
    let population = compile_event_document(&loaded.document).unwrap();
    let request = CovariateScreeningRequest {
        schema_version: COVARIATE_SCREENING_REQUEST_SCHEMA.into(),
        information: default_information(),
        evaluation: Evaluation::PerCandidate,
        gate: GateRule {
            statistic: GateStatistic::Information,
            alpha: 0.05,
            multiplicity: Multiplicity::Holm,
            reference: Default::default(),
        },
        candidates: vec![CandidateSpec {
            individual_parameter: "CL_i".into(),
            covariate: "WT".into(),
            entry: mantra_authoring::EffectEntry::Multiplicative,
            chart: None,
            forms: vec![FormSpec::Linear {
                reference: Some(70.0),
            }],
        }],
        confirm: None,
    };
    let null = |population_prior: Option<String>| NullFit {
        model: package.scientific_model.clone(),
        objective: 0.0,
        converged: true,
        optimizer: "none".into(),
        held: None,
        conditional_hessian_audit: None,
        approximation: MarginalApproximation::LaplaceContinuous,
        population_prior,
        penalized: None,
        execution: None,
    };
    // A penalized fit is no null either (issue #368).
    let Err(error) = screen_covariates(
        &package,
        &NullFit {
            penalized: Some("lasso(LaplaceContinuous)".into()),
            ..null(None)
        },
        &population,
        &RuntimePolicy::default(),
        &request,
    ) else {
        panic!("a penalized null was screened");
    };
    assert!(
        error.to_string().contains("lasso(LaplaceContinuous)")
            && error.to_string().contains("penalized estimate"),
        "{error}"
    );
    let Err(error) = screen_covariates(
        &package,
        &null(Some("abc123".into())),
        &population,
        &RuntimePolicy::default(),
        &request,
    ) else {
        panic!("a posterior mode is refused");
    };
    let error = error.to_string();
    assert!(
        error.contains("maximum a posteriori fit under the population prior sha256:abc123"),
        "{error}"
    );
    assert!(error.contains("not offered at a posterior mode"), "{error}");
}
