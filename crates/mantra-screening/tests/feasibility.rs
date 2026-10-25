//! The feasibility stage's refusals by name (issue #50): every random-effect level, mixture and
//! residual binding v1 does not screen is `unsupported` with its own code before anything is
//! evaluated, a proposal's data-support requirement is checked against the data, and the record
//! states (observed, censored, missing, excluded, dose) are counted apart.

mod support;

use mantra_data::{compile_event_document, load_event_document};
use mantra_model::load_model_package;
use mantra_screening::stages::feasibility::{compile_against, run};
use mantra_screening::{Axis, DataSupport, StageStatus};
use support::*;

fn feasibility_of(
    model: serde_json::Value,
    events: &str,
    proposals: &[(Axis, mantra_screening::Proposal)],
) -> mantra_screening::stages::StageRecord<mantra_screening::stages::feasibility::FeasibilityOutput>
{
    feasibility_under(model, events, proposals, 1)
}

fn feasibility_under(
    model: serde_json::Value,
    events: &str,
    proposals: &[(Axis, mantra_screening::Proposal)],
    catalog_version: u32,
) -> mantra_screening::stages::StageRecord<mantra_screening::stages::feasibility::FeasibilityOutput>
{
    let bytes = serde_json::to_vec(&model).unwrap();
    let package = load_model_package(&bytes).unwrap().package;
    let document = load_event_document(&std::fs::read(root().join(events)).unwrap())
        .unwrap()
        .document;
    let population = compile_event_document(&document).unwrap();
    let plan = compile_against(&package, &population).unwrap();
    run(
        "cand:test",
        &plan,
        &package,
        &document,
        &population,
        proposals,
        catalog_version,
        false,
    )
}

fn model_at(path: &str) -> serde_json::Value {
    serde_json::from_slice(&std::fs::read(root().join(path)).unwrap()).unwrap()
}

fn assert_unsupported(
    record: &mantra_screening::stages::StageRecord<
        mantra_screening::stages::feasibility::FeasibilityOutput,
    >,
    code: &str,
) {
    assert_eq!(record.status, StageStatus::Unsupported, "{record:?}");
    assert_eq!(record.reason.as_deref(), Some(code));
    let failure = record.failure.as_ref().unwrap();
    assert_eq!(failure.code, code);
    assert_eq!(failure.operator_or_objective, "feasibility");
}

#[test]
fn every_level_v1_does_not_screen_is_refused_by_its_own_code() {
    for (model, events) in [
        (
            "fixtures/one_compartment_oral_iov_formulation.model.json",
            "fixtures/one_compartment_oral_iov.events.json",
        ),
        (
            "fixtures/one_compartment_iv_bolus_group_iov.model.json",
            "fixtures/one_compartment_iv_bolus_group_iov.events.json",
        ),
        (
            "fixtures/one_compartment_oral_iov_lumped.model.json",
            "fixtures/one_compartment_oral_iov_lumped.events.json",
        ),
        (
            "validation/nested_random_effects/fixtures/one_compartment_period_recovery.model.json",
            "validation/nested_random_effects/fixtures/one_compartment_period_recovery.events.json",
        ),
    ] {
        let record = feasibility_of(model_at(model), events, &[]);
        assert_unsupported(&record, "unsupported_random_effect_level");
        assert!(
            record.failure.as_ref().unwrap().message.contains("level")
                || record.failure.as_ref().unwrap().message.contains("lumped"),
            "{model}: {:?}",
            record.failure
        );
    }
}

#[test]
fn a_mixture_a_residual_binding_and_an_iov_proposal_are_refused_by_name() {
    let record = feasibility_of(
        model_at("validation/population_mixture/fixtures/two_class_recovery.model.json"),
        BASE_EVENTS,
        &[],
    );
    assert_unsupported(&record, "population_mixture_unsupported_in_v1");

    let mut bound = model_at(BASE_MODEL);
    bound["scientific_model"]["residual_effects"] = serde_json::json!([
        {"id": "ROG_SIGMA", "scale": "SIGMA_PROP", "effect": "ETA_CL"}
    ]);
    let record = feasibility_of(bound, BASE_EVENTS, &[]);
    assert_unsupported(&record, "residual_effect_bindings_unsupported_in_v1");

    let record = feasibility_of(
        model_at(BASE_MODEL),
        BASE_EVENTS,
        &[(Axis::Iov, base_proposal("iov", "an occasion effect"))],
    );
    assert_unsupported(&record, "iov_proposal_unsupported_in_v1");
}

#[test]
fn record_states_are_counted_apart_and_a_data_requirement_is_checked() {
    // fixtures/one_compartment_oral.events.json carries censored and missing records.
    let mut proposal = base_proposal("needs_uncensored", "requires uncensored data");
    proposal.required_data_support = vec![DataSupport::NoCensoredRecords];
    let record = feasibility_of(
        model_at("fixtures/one_compartment_oral.model.json"),
        "fixtures/one_compartment_oral.events.json",
        &[(Axis::Disposition, proposal)],
    );
    assert_eq!(record.status, StageStatus::Failed, "{record:?}");
    let failure = record.failure.as_ref().unwrap();
    assert_eq!(failure.code, "data_support_unmet");
    let counts = &record.output.as_ref().unwrap().record_counts;
    let document = load_event_document(
        &std::fs::read(root().join("fixtures/one_compartment_oral.events.json")).unwrap(),
    )
    .unwrap()
    .document;
    let mut expected = std::collections::BTreeMap::<&str, u64>::new();
    for r in &document.records {
        *expected
            .entry(match &r.event {
                mantra_data::EventKind::Observation { .. } => "observed",
                mantra_data::EventKind::CensoredObservation { .. } => "censored",
                mantra_data::EventKind::MissingObservation => "missing",
                mantra_data::EventKind::ExcludedObservation { .. } => "excluded",
                mantra_data::EventKind::Dose { .. } => "dose",
                _ => "other",
            })
            .or_default() += 1;
    }
    assert!(expected["censored"] > 0 && expected["missing"] > 0);
    assert_eq!(counts.observed, expected["observed"]);
    assert_eq!(counts.censored, expected["censored"]);
    assert_eq!(counts.missing, expected["missing"]);
    assert_eq!(
        counts.excluded,
        expected.get("excluded").copied().unwrap_or(0)
    );
    assert_eq!(counts.doses, expected["dose"]);
    assert!(failure
        .message
        .contains(&format!("{} censored records", counts.censored)));
}

/// Under catalog v2 a lumped-IOV plan and a lumped-IOV proposal are feasible; every other
/// inter-occasion proposal and every occasion, period or group block stays unsupported by name.
#[test]
fn catalog_v2_admits_lumped_iov_and_nothing_wider() {
    let record = feasibility_under(
        model_at("fixtures/one_compartment_oral_iov_lumped.model.json"),
        "fixtures/one_compartment_oral_iov_lumped.events.json",
        &[],
        2,
    );
    assert_eq!(record.status, StageStatus::Completed, "{record:?}");
    let mut lumped = base_proposal("cl_iov", "lumped occasion etas on CL");
    lumped.mechanism = "iov_lumped_kappa".into();
    let record = feasibility_under(model_at(BASE_MODEL), BASE_EVENTS, &[(Axis::Iov, lumped)], 2);
    assert_eq!(record.status, StageStatus::Completed, "{record:?}");
    let mut occasion = base_proposal("cl_kappa", "an occasion block on CL");
    occasion.mechanism = "some_other_subset".into();
    let record = feasibility_under(
        model_at(BASE_MODEL),
        BASE_EVENTS,
        &[(Axis::Iov, occasion)],
        2,
    );
    assert_unsupported(&record, "iov_proposal_unsupported");
    for (model, events) in [
        (
            "fixtures/one_compartment_iv_bolus_group_iov.model.json",
            "fixtures/one_compartment_iv_bolus_group_iov.events.json",
        ),
        (
            "validation/nested_random_effects/fixtures/one_compartment_period_recovery.model.json",
            "validation/nested_random_effects/fixtures/one_compartment_period_recovery.events.json",
        ),
    ] {
        let record = feasibility_under(model_at(model), events, &[], 2);
        assert_unsupported(&record, "unsupported_random_effect_level");
    }
}

/// An endpoint requirement is met by a declared endpoint whose observations name it, and fails
/// for one the model does not declare.
#[test]
fn an_endpoint_requirement_reads_the_records_that_name_it() {
    let model =
        model_at("validation/multi_endpoint/fixtures/parent_metabolite_two_endpoint.model.json");
    let events =
        "validation/multi_endpoint/fixtures/parent_metabolite_two_endpoint.population.events.json";
    let mut proposal = base_proposal("needs_metabolite", "reads the metabolite");
    proposal.required_data_support = vec![
        DataSupport::Endpoint {
            id: "DV_Metabolite".into(),
        },
        DataSupport::Endpoint {
            id: "DV_Glucuronide".into(),
        },
    ];
    let record = feasibility_of(model, events, &[(Axis::Disposition, proposal)]);
    let checks = &record.output.as_ref().unwrap().data_support;
    let values: Vec<(&str, bool)> = checks.iter().map(|c| (c.value.as_str(), c.holds)).collect();
    assert_eq!(
        values,
        vec![
            (
                "endpoint DV_Metabolite: declared true, observed records name it true",
                true
            ),
            (
                "endpoint DV_Glucuronide: declared false, observed records name it false",
                false
            ),
        ]
    );
    assert_eq!(record.status, StageStatus::Failed, "{record:?}");
    assert_eq!(record.failure.as_ref().unwrap().code, "data_support_unmet");
}
