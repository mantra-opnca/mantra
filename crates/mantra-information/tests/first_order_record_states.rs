//! Issue #305: record states the first-order Gaussian law meets.
//!
//! - A log-normal record whose observation is not positive fails its subject by name, with the
//!   row (the conditional law at its mode search), and leaves every other subject evaluated.
//! - A subject with nothing observed has a law of no records: value and score zero, the
//!   population's total unchanged.
//! - The declaration names the observation scale of an endpoint it has no law for
//!   (`unsupported`), rather than calling it natural.

use mantra_data::{compile_event_document, load_event_document, EventKind, SegmentedPopulation};
use mantra_information::linearization::LinearizationPoint;
use mantra_information::{
    first_order_gaussian_declaration, first_order_gaussian_evaluation,
    FirstOrderInformationVariant, FirstOrderSubjectFailureCode, FirstOrderWant,
};
use mantra_model::{load_model_package, ExecutableModelPlan, RuntimePolicy};

fn plan_of(bytes: &[u8]) -> ExecutableModelPlan {
    load_model_package(bytes)
        .unwrap()
        .package
        .compile()
        .unwrap()
}

const EVENTS: &[u8] =
    include_bytes!("../../../validation/first_order_gaussian/fixtures/oral.events.json");

fn population_of(events: &serde_json::Value) -> SegmentedPopulation {
    let loaded = load_event_document(&serde_json::to_vec(events).unwrap()).unwrap();
    compile_event_document(&loaded.document).unwrap()
}

fn evaluate(
    plan: &ExecutableModelPlan,
    population: &SegmentedPopulation,
    point: LinearizationPoint,
) -> mantra_information::FirstOrderEvaluation {
    first_order_gaussian_evaluation(
        plan,
        population,
        point,
        FirstOrderInformationVariant::Full,
        FirstOrderWant::ValueScoreFisher,
        &RuntimePolicy::default(),
    )
    .unwrap()
}

#[test]
fn a_nonpositive_log_normal_observation_fails_its_subject_with_the_row() {
    let plan = plan_of(include_bytes!(
        "../../../validation/first_order_gaussian/fixtures/oral_lognormal.model.json"
    ));
    let base: serde_json::Value = serde_json::from_slice(EVENTS).unwrap();
    let records = base["records"].as_array().unwrap();
    let row = records
        .iter()
        .position(|r| r["kind"] == "observation")
        .unwrap();
    let subject = records[row]["subject"].as_str().unwrap().to_string();
    let source_row = records[row]["source_row"].as_u64().unwrap() as usize;
    for observed in [0.0, -1.5] {
        let mut events = base.clone();
        events["records"][row]["value"] = serde_json::json!(observed);
        let population = population_of(&events);
        for point in [
            LinearizationPoint::Zero,
            LinearizationPoint::ConditionalMode,
        ] {
            let evaluation = evaluate(&plan, &population, point);
            assert!(!evaluation.is_complete(), "{observed} {point:?}");
            assert_eq!(evaluation.failures.len(), 1, "{observed} {point:?}");
            let failed = &evaluation.failures[0];
            assert_eq!(failed.subject.0, subject);
            match point {
                // The law at eta = 0 reaches the record and names it.
                LinearizationPoint::Zero => {
                    assert_eq!(
                        failed.code,
                        FirstOrderSubjectFailureCode::NonpositiveLogNormalObservation
                    );
                    assert_eq!(failed.source_rows, vec![source_row]);
                    assert!(
                        failed
                            .message
                            .contains("which a log-normal law cannot take"),
                        "{}",
                        failed.message
                    );
                }
                // The conditional law fails earlier, at its mode search, which scores the record.
                LinearizationPoint::ConditionalMode => {
                    assert_eq!(failed.code, FirstOrderSubjectFailureCode::SubjectEvaluation);
                    assert!(
                        failed
                            .message
                            .contains("lognormal observations and predictions must be positive"),
                        "{}",
                        failed.message
                    );
                }
            }
            assert_eq!(evaluation.subjects.len(), population.subjects.len() - 1);
        }
    }
    // The fixture's own positive observation is scored.
    let population = population_of(&serde_json::from_slice(EVENTS).unwrap());
    assert!(evaluate(&plan, &population, LinearizationPoint::Zero).is_complete());
}

#[test]
fn a_subject_with_nothing_observed_has_a_law_of_no_records() {
    let plan = plan_of(include_bytes!(
        "../../../validation/first_order_gaussian/fixtures/oral_combined.model.json"
    ));
    let population = population_of(&serde_json::from_slice(EVENTS).unwrap());
    let mut with_empty = population.clone();
    let mut empty = population.subjects[0].clone();
    empty.subject.0 = "NOTHING_OBSERVED".into();
    let next_row = population
        .subjects
        .iter()
        .flat_map(|s| &s.events)
        .map(|r| r.source_row + 1)
        .max()
        .unwrap();
    for (offset, record) in empty.events.iter_mut().enumerate() {
        record.subject = empty.subject.clone();
        record.source_row = next_row + offset;
        if record.event.is_observation() {
            record.event = EventKind::MissingObservation;
        }
    }
    with_empty.total_records += empty.events.len();
    with_empty.subjects.push(empty);
    for point in [
        LinearizationPoint::Zero,
        LinearizationPoint::ConditionalMode,
    ] {
        let base = evaluate(&plan, &population, point);
        let more = evaluate(&plan, &with_empty, point);
        assert!(more.is_complete(), "{point:?}: {:?}", more.failures);
        let contribution = more
            .subjects
            .iter()
            .find(|s| s.subject.0 == "NOTHING_OBSERVED")
            .unwrap();
        assert_eq!(contribution.value, 0.0);
        assert_eq!(contribution.log_scale_value, 0.0);
        assert_eq!(contribution.score, vec![0.0; base.layout.parameters.len()]);
        assert_eq!(base.value, more.value, "{point:?}");
        assert_eq!(base.score, more.score, "{point:?}");
        assert_eq!(
            base.fisher.unwrap().values,
            more.fisher.unwrap().values,
            "{point:?}"
        );
    }
}

#[test]
fn the_declaration_names_an_endpoint_without_a_law_unsupported() {
    let custom = plan_of(include_bytes!(
        "../../../validation/tbs_likelihoods/fixtures/one_compartment_tbs_box_cox.model.json"
    ));
    let declaration = first_order_gaussian_declaration(
        &custom,
        LinearizationPoint::Zero,
        FirstOrderInformationVariant::Full,
        &RuntimePolicy::default(),
    );
    assert_eq!(declaration.observation_scales.len(), 1);
    assert_eq!(declaration.observation_scales[0].scale, "unsupported");
    let lognormal = plan_of(include_bytes!(
        "../../../validation/first_order_gaussian/fixtures/oral_lognormal.model.json"
    ));
    let declaration = first_order_gaussian_declaration(
        &lognormal,
        LinearizationPoint::Zero,
        FirstOrderInformationVariant::Full,
        &RuntimePolicy::default(),
    );
    assert_eq!(declaration.observation_scales[0].scale, "log");
}
