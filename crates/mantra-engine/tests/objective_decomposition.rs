//! Issue #225: the objective decomposed into each endpoint's conditional data term at the joint
//! mode and the shared terms, checked against terms derived by hand here.
//!
//! The system is #46's parent -> metabolite chain (`matrix_exponential`, an IV bolus into the
//! parent) with its closed form `A(t) = D e^{-a t}`, `a = K12 + KE e^eta`, and
//! `M(t) = D K12 / (a - KM) (e^{-KM t} - e^{-a t})`. The parent is additive-normal, the metabolite
//! proportional-normal, and a third endpoint (a second parent assay) has no records at all. A
//! decomposition that scores every record, attributes every record to the first endpoint, scores
//! excluded or missing rows, divides the prior among endpoints or omits a zero-record endpoint
//! fails here.

use mantra_data::{
    compile_event_document, compile_events, load_event_document, DoseAdministration, EventKind,
    EventRecord, SegmentedPopulation, SubjectEvents,
};
use mantra_engine::objective_decomposition::{
    DecompositionStatus, EndpointAttribution, PopulationObjectiveDecomposition, SharedTermKind,
    SubjectObjectiveDecomposition, TermLevel,
};
use mantra_engine::{evaluate_population, evaluate_subject, SubjectEvaluation};
use mantra_model::{load_model_package, ExecutableModelPlan, MarginalApproximation, RuntimePolicy};
use mantra_reference::likelihood::reference_normal_cdf;
use mantra_types::{math, ExecutionPolicy, NumericalMode, ReductionOrder, SemanticId, SubjectId};
use serde_json::{json, Value};
use std::f64::consts::PI;

const K12: f64 = 0.35;
const KE: f64 = 0.25;
const KM: f64 = 0.12;
const DOSE: f64 = 100.0;
const SIGMA_ADD: f64 = 0.6;
const SIGMA_PROP: f64 = 0.15;
const SIGMA_B: f64 = 1.1;
const OMEGA: f64 = 0.09;

fn parameter(id: &str, value: f64, role: &str, domain: &str) -> Value {
    let unit = if id == "SIGMA_PROP" { "1" } else { "1/h" };
    json!({"id": id, "value": value, "unit": {"symbol": unit}, "domain": domain, "role": role})
}

fn endpoint(id: &str, compartment: &str, likelihood: Value) -> Value {
    json!({"id": id, "component": "PK",
           "prediction": {"compartment": {"id": compartment}}, "likelihood": likelihood})
}

fn parent() -> Value {
    endpoint(
        "PARENT",
        "Parent",
        json!({"kind": "additive_normal", "sigma_add": "SIGMA_ADD"}),
    )
}

fn metabolite() -> Value {
    endpoint(
        "METABOLITE",
        "Metabolite",
        json!({"kind": "proportional_normal", "sigma_prop": "SIGMA_PROP"}),
    )
}

fn parent_second_assay() -> Value {
    endpoint(
        "PARENT_B",
        "Parent",
        json!({"kind": "additive_normal", "sigma_add": "SIGMA_B"}),
    )
}

fn plan(endpoints: Vec<Value>) -> ExecutableModelPlan {
    let document = json!({
        "schema_version": "mantra.model-package/v1alpha5",
        "scientific_model": {
            "id": "parent-metabolite-chain",
            "parameters": [
                parameter("K12", K12, "structural", "positive"),
                parameter("KE", KE, "structural", "positive"),
                parameter("KM", KM, "structural", "positive"),
                parameter("SIGMA_ADD", SIGMA_ADD, "residual", "nonnegative"),
                parameter("SIGMA_PROP", SIGMA_PROP, "residual", "nonnegative"),
                parameter("SIGMA_B", SIGMA_B, "residual", "nonnegative"),
            ],
            "random_effects": [
                {"id": "IIV", "effects": ["ETA_KE"], "covariance": [[OMEGA]]}
            ],
            "individual_parameters": [
                {"id": "k12", "unit": {"symbol": "1/h"}, "expression": {"op": "fixed", "id": "K12"}},
                {"id": "ke", "unit": {"symbol": "1/h"}, "expression": {"op": "multiply", "args": [
                    {"op": "fixed", "id": "KE"},
                    {"op": "exp", "arg": {"op": "random_effect", "id": "ETA_KE"}}]}},
                {"id": "km", "unit": {"symbol": "1/h"}, "expression": {"op": "fixed", "id": "KM"}}
            ],
            "components": [{
                "kind": "matrix_exponential",
                "id": "PK",
                "compartments": ["Parent", "Metabolite"],
                "transfers": [{"from": "Parent", "to": "Metabolite", "rate": "k12"}],
                "eliminations": [
                    {"compartment": "Parent", "rate": "ke"},
                    {"compartment": "Metabolite", "rate": "km"}
                ],
                "dose_compartment": "Parent"
            }],
            "endpoints": endpoints
        },
        "data_bindings": [],
        "capability_requirements": [],
        "extensions": {}
    });
    let mut plan = load_model_package(&serde_json::to_vec(&document).unwrap())
        .unwrap()
        .package
        .compile()
        .unwrap();
    // `SIGMA_B` is only read by the third endpoint; a plan without it carries it as an unused
    // residual parameter, which is fine for evaluation.
    plan.binding = Default::default();
    plan
}

fn three_endpoint_plan() -> ExecutableModelPlan {
    plan(vec![parent(), metabolite(), parent_second_assay()])
}

fn record(
    subject: &str,
    row: usize,
    time: f64,
    endpoint: Option<&str>,
    event: EventKind,
) -> EventRecord {
    EventRecord {
        record_values: Default::default(),
        nominal_time: None,
        endpoint: endpoint.map(|id| SemanticId(id.into())),
        subject: SubjectId(subject.into()),
        time,
        order: None,
        source_row: row,
        event,
    }
}

fn dose(subject: &str) -> EventRecord {
    record(
        subject,
        0,
        0.0,
        None,
        EventKind::Dose {
            administration: DoseAdministration::Iv,
            amount: Some(DOSE),
            rate: None,
            duration: None,
            lag: None,
            bioavailability: None,
            tags: Default::default(),
        },
    )
}

fn observed(subject: &str, row: usize, time: f64, endpoint: &str, value: f64) -> EventRecord {
    record(
        subject,
        row,
        time,
        Some(endpoint),
        EventKind::Observation { value },
    )
}

/// Both endpoints interleaved, with a censored parent row, a missing metabolite row and an
/// excluded parent row. `scale` moves the observations so subjects differ.
fn records(subject: &str, scale: f64) -> Vec<EventRecord> {
    vec![
        dose(subject),
        observed(subject, 1, 0.5, "PARENT", 78.0 * scale),
        observed(subject, 2, 0.5, "METABOLITE", 9.5 * scale),
        observed(subject, 3, 2.0, "PARENT", 47.0 * scale),
        observed(subject, 4, 2.0, "METABOLITE", 22.0 * scale),
        record(
            subject,
            5,
            4.0,
            Some("PARENT"),
            EventKind::left_censored(30.0),
        ),
        observed(subject, 6, 4.0, "METABOLITE", 25.5 * scale),
        record(
            subject,
            7,
            8.0,
            Some("METABOLITE"),
            EventKind::MissingObservation,
        ),
        observed(subject, 8, 8.0, "PARENT", 12.5 * scale),
        record(
            subject,
            9,
            12.0,
            Some("PARENT"),
            EventKind::ExcludedObservation {
                value: Some(99.0),
                reason: "sample mix-up".into(),
            },
        ),
        observed(subject, 10, 12.0, "METABOLITE", 15.0 * scale),
    ]
}

fn subject_events(records: &[EventRecord]) -> SubjectEvents {
    compile_events(records).unwrap().subjects.remove(0)
}

fn population(subjects: &[(&str, f64)]) -> SegmentedPopulation {
    let all: Vec<EventRecord> = subjects
        .iter()
        .flat_map(|(id, scale)| records(id, *scale))
        .collect();
    compile_events(&all).unwrap()
}

fn parent_amount(t: f64, eta: f64) -> f64 {
    DOSE * math::exp(-(K12 + KE * math::exp(eta)) * t)
}

fn metabolite_amount(t: f64, eta: f64) -> f64 {
    let a = K12 + KE * math::exp(eta);
    DOSE * K12 / (a - KM) * (math::exp(-KM * t) - math::exp(-a * t))
}

fn normal_nll(residual: f64, variance: f64) -> f64 {
    0.5 * (math::ln(2.0 * PI * variance) + residual * residual / variance)
}

/// The parent's data term by hand: three observed rows and the censored one (`-ln Phi`, the
/// reference's own CDF), the excluded row not scored.
fn parent_data_nll(eta: f64, scale: f64) -> f64 {
    let variance = SIGMA_ADD * SIGMA_ADD;
    [(0.5, 78.0), (2.0, 47.0), (8.0, 12.5)]
        .iter()
        .map(|&(t, y)| normal_nll(y * scale - parent_amount(t, eta), variance))
        .sum::<f64>()
        - math::ln(reference_normal_cdf(
            (30.0 - parent_amount(4.0, eta)) / SIGMA_ADD,
        ))
}

/// The metabolite's data term by hand: four observed rows, the missing row not scored.
fn metabolite_data_nll(eta: f64, scale: f64) -> f64 {
    [(0.5, 9.5), (2.0, 22.0), (4.0, 25.5), (12.0, 15.0)]
        .iter()
        .map(|&(t, y)| {
            let m = metabolite_amount(t, eta);
            normal_nll(y * scale - m, (SIGMA_PROP * m).powi(2))
        })
        .sum()
}

fn prior_nll(eta: f64) -> f64 {
    0.5 * eta * eta / OMEGA + 0.5 * math::ln(2.0 * PI * OMEGA)
}

fn conditional(eta: f64, scale: f64) -> f64 {
    parent_data_nll(eta, scale) + metabolite_data_nll(eta, scale) + prior_nll(eta)
}

fn decomposition(evaluation: &SubjectEvaluation) -> &SubjectObjectiveDecomposition {
    evaluation
        .objective_decomposition
        .as_deref()
        .expect("every new subject evaluation carries a decomposition")
}

fn population_decomposition(
    evaluation: &mantra_engine::PopulationEvaluation,
) -> &PopulationObjectiveDecomposition {
    evaluation
        .objective_decomposition
        .as_deref()
        .expect("every new population evaluation carries a decomposition")
}

fn shared(d: &SubjectObjectiveDecomposition, kind: SharedTermKind) -> f64 {
    d.shared
        .iter()
        .filter(|t| t.term == kind)
        .map(|t| t.nll)
        .sum()
}

#[test]
fn subject_terms_are_the_hand_derived_terms_at_the_joint_mode() {
    let plan = three_endpoint_plan();
    let subject = subject_events(&records("s1", 1.0));
    let evaluation = evaluate_subject(&plan, &subject, &RuntimePolicy::default()).unwrap();
    let d = decomposition(&evaluation);
    let eta = evaluation.eta[0];
    assert_eq!(d.status, DecompositionStatus::Available);

    // Every declared endpoint, in declaration order, the record-free one included.
    let ids: Vec<&str> = d.endpoints.iter().map(|e| e.endpoint.0.as_str()).collect();
    assert_eq!(ids, ["PARENT", "METABOLITE", "PARENT_B"]);
    let likelihoods: Vec<&str> = d.endpoints.iter().map(|e| e.likelihood.as_str()).collect();
    assert_eq!(
        likelihoods,
        ["additive_normal", "proportional_normal", "additive_normal"]
    );

    // Record states stay distinct; only observed and censored records are scored.
    let [p, m, b] = [&d.endpoints[0], &d.endpoints[1], &d.endpoints[2]];
    assert_eq!(
        (
            p.records.observed,
            p.records.censored,
            p.records.excluded,
            p.records.missing,
            p.records.scored
        ),
        (3, 1, 1, 0, 4)
    );
    assert_eq!(
        (
            m.records.observed,
            m.records.censored,
            m.records.excluded,
            m.records.missing,
            m.records.scored
        ),
        (4, 0, 0, 1, 4)
    );
    assert_eq!(b.records, Default::default());
    assert_eq!(b.data_nll, 0.0);
    assert!(d
        .endpoints
        .iter()
        .all(|e| e.attribution == EndpointAttribution::PerRecord));

    // Each endpoint's term is its own records' at the joint mode.
    let expected_parent = parent_data_nll(eta, 1.0);
    let expected_metabolite = metabolite_data_nll(eta, 1.0);
    assert!(
        (p.data_nll - expected_parent).abs() < 1e-10 * (1.0 + expected_parent.abs()),
        "{} vs {expected_parent}",
        p.data_nll
    );
    assert!(
        (m.data_nll - expected_metabolite).abs() < 1e-10 * (1.0 + expected_metabolite.abs()),
        "{} vs {expected_metabolite}",
        m.data_nll
    );
    assert_eq!(p.data_ofv, 2.0 * p.data_nll);

    // One prior, at subject level, fully normalized, never divided among endpoints.
    let prior: Vec<_> = d
        .shared
        .iter()
        .filter(|t| t.term == SharedTermKind::RandomEffectPrior)
        .collect();
    assert_eq!(prior.len(), 1);
    assert_eq!(prior[0].level, TermLevel::Subject);
    assert!((prior[0].nll - prior_nll(eta)).abs() < 1e-12);

    // The Laplace correction from a finite-difference curvature of the hand-derived objective.
    let h = 1e-4;
    let curvature = (conditional(eta + h, 1.0) - 2.0 * conditional(eta, 1.0)
        + conditional(eta - h, 1.0))
        / (h * h);
    let expected_correction = 0.5 * math::ln(curvature) - 0.5 * math::ln(2.0 * PI);
    let correction = shared(d, SharedTermKind::LaplaceCorrection);
    assert!(
        (correction - expected_correction).abs() < 1e-5,
        "{correction} vs {expected_correction}"
    );

    // The parts reconcile to the subject's objective, which is reported bit for bit.
    assert_eq!(d.objective_nll.to_bits(), evaluation.laplace_nll.to_bits());
    assert_eq!(
        d.conditional_nll.to_bits(),
        evaluation.conditional_nll.to_bits()
    );
    let reconciliation = d.reconciliation.as_ref().unwrap();
    assert!(reconciliation.within_tolerance, "{reconciliation:?}");
    assert!(reconciliation.tolerance < 1e-10);
    let sum = p.data_nll + m.data_nll + b.data_nll + d.shared.iter().map(|t| t.nll).sum::<f64>();
    assert!((sum - evaluation.laplace_nll).abs() <= reconciliation.tolerance);
}

/// With a shared random effect, the parent's term at the joint mode is not the parent's term at
/// the mode the parent alone would give: the report is the former, and is labelled so.
#[test]
fn an_endpoint_term_is_at_the_joint_mode_not_the_endpoint_only_mode() {
    let joint = three_endpoint_plan();
    let parent_only = plan(vec![parent()]);
    let parent_records: Vec<EventRecord> = records("s1", 1.0)
        .into_iter()
        .filter(|r| r.endpoint.as_ref().is_none_or(|e| e.0 == "PARENT"))
        .collect();
    let joint_eval = evaluate_subject(
        &joint,
        &subject_events(&records("s1", 1.0)),
        &RuntimePolicy::default(),
    )
    .unwrap();
    let alone = evaluate_subject(
        &parent_only,
        &subject_events(&parent_records),
        &RuntimePolicy::default(),
    )
    .unwrap();
    let (joint_eta, alone_eta) = (joint_eval.eta[0], alone.eta[0]);
    assert!(
        (joint_eta - alone_eta).abs() > 1e-3,
        "the fixture must separate the modes: {joint_eta} vs {alone_eta}"
    );
    let reported = decomposition(&joint_eval).endpoints[0].data_nll;
    assert!((reported - parent_data_nll(joint_eta, 1.0)).abs() < 1e-10 * (1.0 + reported.abs()));
    assert!((reported - parent_data_nll(alone_eta, 1.0)).abs() > 1e-6);
    // The endpoint-only fit's own data term is a different quantity again, never the one reported.
    let alone_parent = decomposition(&alone).endpoints[0].data_nll;
    assert!((reported - alone_parent).abs() > 1e-6);
}

fn policy(threads: usize, mode: NumericalMode) -> RuntimePolicy {
    RuntimePolicy {
        num_threads: Some(threads),
        execution: ExecutionPolicy {
            numerical_mode: mode,
            ..ExecutionPolicy::default()
        },
        ..RuntimePolicy::default()
    }
}

#[test]
fn the_population_decomposition_sums_its_subjects_in_order_at_any_thread_count() {
    let plan = three_endpoint_plan();
    let population = population(&[("a", 1.0), ("b", 0.9), ("c", 1.15), ("d", 1.05), ("e", 0.8)]);
    let serial =
        evaluate_population(&plan, &population, &policy(1, NumericalMode::Strict)).unwrap();
    let d = population_decomposition(&serial);
    assert_eq!(d.status, DecompositionStatus::Available);
    assert_eq!(d.reduction, ReductionOrder::OrderedLeftFold);
    assert_eq!(d.objective_name, "LaplaceContinuous");
    assert_eq!(
        d.total_nll.unwrap().to_bits(),
        serial.objective.unwrap().to_bits()
    );
    assert_eq!(d.total_ofv, Some(2.0 * serial.objective.unwrap()));
    assert_eq!(d.units_in_terms, 5);

    // Strict: a left fold over the subjects in canonical order, bit for bit.
    for (e, contribution) in d.endpoints.iter().enumerate() {
        let fold = serial
            .subjects
            .iter()
            .fold(0.0, |sum, s| sum + decomposition(s).endpoints[e].data_nll);
        assert_eq!(contribution.data_nll.to_bits(), fold.to_bits());
    }
    let prior = d
        .shared
        .iter()
        .find(|t| t.term == SharedTermKind::RandomEffectPrior)
        .unwrap();
    assert_eq!(prior.blocks, 5);
    let records: usize = d.endpoints[0].records.scored;
    assert_eq!(records, 20);
    assert!(d.reconciliation.as_ref().unwrap().within_tolerance);

    // Identical at every thread count.
    let reference = serde_json::to_string(d).unwrap();
    for threads in [2, 3, 5] {
        let threaded =
            evaluate_population(&plan, &population, &policy(threads, NumericalMode::Strict))
                .unwrap();
        assert_eq!(
            serde_json::to_string(population_decomposition(&threaded)).unwrap(),
            reference,
            "{threads} threads"
        );
    }

    // Relaxed: the objective's own pairwise tree, named.
    let relaxed =
        evaluate_population(&plan, &population, &policy(3, NumericalMode::Relaxed)).unwrap();
    let r = population_decomposition(&relaxed);
    assert_eq!(r.reduction, ReductionOrder::PairwiseTree);
    assert_eq!(
        r.total_nll.unwrap().to_bits(),
        relaxed.objective.unwrap().to_bits()
    );
    assert!(r.reconciliation.as_ref().unwrap().within_tolerance);
}

/// A metabolite observation before the first dose has a zero proportional variance and is refused
/// by name (issue #312), so its subject fails. Its records: one parent and one metabolite
/// observation.
fn failing_subject(id: &str) -> Vec<EventRecord> {
    let mut dose = dose(id);
    dose.time = 1.0;
    vec![
        observed(id, 1, 0.5, "METABOLITE", 0.1),
        dose,
        observed(id, 2, 2.0, "PARENT", 60.0),
    ]
}

#[test]
fn failed_subjects_stay_in_the_counts_and_an_undefined_objective_has_no_totals() {
    let plan = three_endpoint_plan();
    let capture = RuntimePolicy {
        capture_subject_failures: true,
        ..RuntimePolicy::default()
    };
    let mut rows = records("a", 1.0);
    rows.extend(failing_subject("b"));
    let partial = evaluate_population(&plan, &compile_events(&rows).unwrap(), &capture).unwrap();
    assert_eq!(partial.failures.len(), 1, "{:?}", partial.failures);
    let d = population_decomposition(&partial);
    assert_eq!(d.units_in_terms, 1);
    assert_eq!(d.total_subjects, 2);
    assert_eq!(d.failed_subjects, 1);
    let failed = d.endpoints[1].failed_subject_records.unwrap();
    assert_eq!((failed.observed, failed.missing, failed.scored), (1, 0, 0));
    assert_eq!(d.endpoints[0].failed_subject_records.unwrap().observed, 1);
    assert_eq!(d.endpoints[0].records.observed, 3);
    assert!(d.total_nll.is_some());

    let all_fail = compile_events(&failing_subject("b")).unwrap();
    let failed = evaluate_population(&plan, &all_fail, &capture).unwrap();
    assert!(failed.objective.is_none());
    let d = population_decomposition(&failed);
    assert!(d.total_nll.is_none() && d.total_ofv.is_none() && d.reconciliation.is_none());
    assert_eq!(d.failed_subjects, 1);
    assert_eq!(d.endpoints[1].failed_subject_records.unwrap().observed, 1);
}

#[test]
fn a_quadrature_or_expected_curvature_objective_replaces_the_laplace_correction() {
    let plan = three_endpoint_plan();
    // The expected curvature is declared for observed records only: no censored row here.
    let rows: Vec<EventRecord> = [("a", 1.0), ("b", 0.9)]
        .iter()
        .flat_map(|(id, scale)| records(id, *scale))
        .filter(|r| !matches!(r.event, EventKind::CensoredObservation { .. }))
        .collect();
    let population = compile_events(&rows).unwrap();
    let laplace = evaluate_population(&plan, &population, &RuntimePolicy::default()).unwrap();
    for (approximation, kind) in [
        (
            MarginalApproximation::AdaptiveGaussHermiteContinuous {
                nodes_per_dimension: std::num::NonZeroUsize::new(5).unwrap(),
                grid_factor: Default::default(),
                anchor: mantra_model::GridAnchor::default(),
            },
            SharedTermKind::QuadratureCorrection,
        ),
        (
            MarginalApproximation::LaplaceExpectedCurvatureContinuous,
            SharedTermKind::ExpectedCurvatureCorrection,
        ),
    ] {
        let evaluation = mantra_engine::evaluate_population_with_approximation(
            &plan,
            &population,
            &RuntimePolicy::default(),
            approximation,
            None,
            None,
        )
        .unwrap();
        for (subject, at_laplace) in evaluation.subjects.iter().zip(&laplace.subjects) {
            let d = decomposition(subject);
            assert_eq!(d.objective_nll.to_bits(), subject.laplace_nll.to_bits());
            assert_eq!(shared(d, SharedTermKind::LaplaceCorrection), 0.0);
            assert!(d.shared.iter().any(|t| t.term == kind), "{kind:?}");
            assert!(d.reconciliation.as_ref().unwrap().within_tolerance);
            // The same endpoint terms and prior: the mode is the Laplace search's.
            let l = decomposition(at_laplace);
            for (a, b) in d.endpoints.iter().zip(&l.endpoints) {
                assert_eq!(a.data_nll.to_bits(), b.data_nll.to_bits());
            }
        }
        let p = population_decomposition(&evaluation);
        assert_eq!(p.objective_name, evaluation.objective_name);
        assert_eq!(
            p.total_nll.unwrap().to_bits(),
            evaluation.objective.unwrap().to_bits()
        );
        assert!(p.reconciliation.as_ref().unwrap().within_tolerance);
    }
}

#[test]
fn a_hidden_markov_endpoint_is_one_forward_marginal_term() {
    let directory = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../validation/hidden_markov_likelihoods/fixtures");
    let plan =
        load_model_package(&std::fs::read(directory.join("seizure_chain.model.json")).unwrap())
            .unwrap()
            .package
            .compile()
            .unwrap();
    let events =
        load_event_document(&std::fs::read(directory.join("seizure_chain.events.json")).unwrap())
            .unwrap();
    let population = compile_event_document(&events.document).unwrap();
    let evaluation = evaluate_population(&plan, &population, &RuntimePolicy::default()).unwrap();
    for subject in &evaluation.subjects {
        let d = decomposition(subject);
        assert_eq!(d.status, DecompositionStatus::Available);
        let e = &d.endpoints[0];
        assert_eq!(e.attribution, EndpointAttribution::ForwardMarginal);
        assert_eq!(e.likelihood, "hidden_markov_likelihood");
        assert_eq!(e.records.scored, e.records.observed + e.records.censored);
        assert!(e.records.scored > 0);
        // The endpoint's term is the conditional objective less the prior: nothing else is in it.
        let prior = shared(d, SharedTermKind::RandomEffectPrior);
        assert!((e.data_nll + prior - subject.conditional_nll).abs() < 1e-9);
        assert!(d.reconciliation.as_ref().unwrap().within_tolerance);
    }
}
