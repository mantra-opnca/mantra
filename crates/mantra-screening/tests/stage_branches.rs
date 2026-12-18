//! The stages' own refusals and failure branches by name (issue #50), each reached directly with
//! the input that produces it: the feasibility stage's occasion and lumped-IOV refusals, its
//! declared data-support checks and route admission; the two separations' unsupported, failed
//! and skipped-record branches; the geometry stages' named failures; and the objective stage's
//! uncertainty, held-out and occasion-fitter failures.

#![allow(clippy::needless_range_loop)]

mod support;

use std::collections::BTreeMap;

use mantra_data::{
    compile_event_document, load_event_document, lower_doses_for_execution, CanonicalEventDocument,
    DoseAdministration, SegmentedPopulation,
};
use mantra_model::{
    load_model_package, ExecutableModelPlan, GenericOdeSolverPolicy, ModelPackage, RuntimePolicy,
};
use mantra_screening::separation::{population_separation, separation};
use mantra_screening::stages::feasibility::{
    compile_against, run as feasibility, FeasibilityOutput,
};
use mantra_screening::stages::StageRecord;
use mantra_screening::{Axis, DataSupport, FailureClass, PopulationPoint, StageStatus};
use serde_json::{json, Value};
use support::*;

// ---------------------------------------------------------------------------------------------
// Inputs
// ---------------------------------------------------------------------------------------------

fn json_at(path: &str) -> Value {
    serde_json::from_slice(&std::fs::read(root().join(path)).unwrap()).unwrap()
}

fn package_of(model: &Value) -> ModelPackage {
    load_model_package(&serde_json::to_vec(model).unwrap())
        .unwrap()
        .package
}

fn document_of(events: &Value) -> CanonicalEventDocument {
    load_event_document(&serde_json::to_vec(events).unwrap())
        .unwrap()
        .document
}

fn base_model_json() -> Value {
    json_at(BASE_MODEL)
}

fn base_events_json() -> Value {
    json_at(BASE_EVENTS)
}

/// The base events with every dose given intravenously.
fn iv_events_json() -> Value {
    let mut events = base_events_json();
    for r in events["records"].as_array_mut().unwrap() {
        if r["kind"] == "dose" {
            r["administration"] = json!("iv");
        }
    }
    events
}

/// The base model with its component declaring the route set `routes`.
fn base_model_with_routes(routes: Value) -> Value {
    let mut model = base_model_json();
    model["scientific_model"]["components"] = json!([{
        "kind": "one_compartment_linear", "id": "PK", "clearance": "CL_i", "volume": "V_i",
        "routes": routes
    }]);
    model
}

fn extravascular_only() -> Value {
    base_model_with_routes(json!({"extravascular": {"absorption_rate": "Ka_i"}}))
}

fn both_routes() -> Value {
    base_model_with_routes(json!({"iv": {}, "extravascular": {"absorption_rate": "Ka_i"}}))
}

/// The population the kernels execute: every dose lowered to the state action it is.
fn lowered(population: &SegmentedPopulation) -> SegmentedPopulation {
    let mut lowered = population.clone();
    lowered.subjects = population
        .subjects
        .iter()
        .map(|s| lower_doses_for_execution(s).unwrap())
        .collect();
    lowered
}

fn solver() -> GenericOdeSolverPolicy {
    RuntimePolicy::default().generic_ode_solver
}

fn plan_of(model: &Value, population: &SegmentedPopulation) -> ExecutableModelPlan {
    compile_against(&package_of(model), population).unwrap()
}

// ---------------------------------------------------------------------------------------------
// Feasibility
// ---------------------------------------------------------------------------------------------

fn feasibility_with(
    model: &Value,
    events: &Value,
    proposals: &[(Axis, mantra_screening::Proposal)],
    catalog_version: u32,
    occasion_fitter_declared: bool,
    lower: bool,
) -> StageRecord<FeasibilityOutput> {
    let package = package_of(model);
    let document = document_of(events);
    let population = compile_event_document(&document).unwrap();
    let plan = compile_against(&package, &population).unwrap();
    let population = if lower {
        lowered(&population)
    } else {
        population
    };
    feasibility(
        "cand:test",
        &plan,
        &package,
        &document,
        &population,
        proposals,
        catalog_version,
        occasion_fitter_declared,
    )
}

fn assert_unsupported(record: &StageRecord<FeasibilityOutput>, code: &str, words: &str) {
    assert_eq!(record.status, StageStatus::Unsupported, "{record:?}");
    assert_eq!(record.reason.as_deref(), Some(code));
    let failure = record.failure.as_ref().unwrap();
    assert_eq!(failure.code, code);
    assert_eq!(failure.class, FailureClass::CompileRejection);
    assert!(
        failure.message.contains(words),
        "{code}: {:?} does not say {words:?}",
        failure.message
    );
    assert!(record.output.is_none());
}

#[test]
fn an_occasion_block_without_a_declared_occasion_fitter_is_refused_under_catalog_v2() {
    let model = json_at("fixtures/one_compartment_oral_iov_formulation.model.json");
    let events = json_at("fixtures/one_compartment_oral_iov.events.json");
    let record = feasibility_with(&model, &events, &[], 2, false, false);
    assert_unsupported(
        &record,
        "occasion_fitter_not_declared",
        "declares no occasion-aware fitter",
    );
    // Declared, the same block is screened.
    let record = feasibility_with(&model, &events, &[], 2, true, false);
    assert_eq!(record.status, StageStatus::Completed, "{record:?}");
    assert_eq!(
        record.output.as_ref().unwrap().random_effect_levels,
        vec!["subject".to_string(), "occasion".to_string()]
    );
}

/// The lumped-IOV fixture with its one-compartment component written as the `generic_ode` it
/// solves.
fn lumped_iov_on_generic_ode() -> Value {
    let mut model = json_at("fixtures/one_compartment_oral_iov_lumped.model.json");
    let ind = |id: &str| json!({"op": "individual", "id": id});
    let state = |id: &str| json!({"op": "state", "id": id});
    let product = |a: Value, b: Value| json!({"op": "multiply", "args": [a, b]});
    model["scientific_model"]["components"] = json!([{
        "kind": "generic_ode",
        "id": "PK",
        "compartments": ["Depot", "Central"],
        "derivatives": [
            {"op": "negate", "arg": product(ind("Ka_i"), state("Depot"))},
            {"op": "subtract",
             "left": product(ind("Ka_i"), state("Depot")),
             "right": product(
                 json!({"op": "divide", "numerator": ind("CL_i"), "denominator": ind("V_i")}),
                 state("Central"))}
        ],
        "dosing": {"mode": "routes", "extravascular": {"kind": "direct", "compartment": "Depot"}}
    }]);
    model["scientific_model"]["endpoints"][0]["prediction"] =
        json!({"compartment": {"id": "Central"}});
    model
}

#[test]
fn lumped_occasion_etas_on_a_generic_ode_are_refused_by_their_own_code() {
    let events = json_at("fixtures/one_compartment_oral_iov_lumped.events.json");
    let record = feasibility_with(&lumped_iov_on_generic_ode(), &events, &[], 2, false, false);
    assert_unsupported(&record, "iov_lumped_kernel_unsupported", "generic_ode");
    // The analytical kernel with the same declaration is screened under v2.
    let analytical = json_at("fixtures/one_compartment_oral_iov_lumped.model.json");
    let record = feasibility_with(&analytical, &events, &[], 2, false, false);
    assert_eq!(record.status, StageStatus::Completed, "{record:?}");
}

#[test]
fn every_declared_data_requirement_is_checked_and_reported_with_its_value() {
    let mut proposal = base_proposal("needs", "declares every kind of data support");
    proposal.required_data_support = vec![
        DataSupport::Route {
            administration: DoseAdministration::Extravascular,
        },
        DataSupport::MinSubjects { n: 8 },
        DataSupport::MinObservedPerSubject { n: 8 },
        DataSupport::Endpoint { id: "DV".into() },
        DataSupport::NoCensoredRecords,
    ];
    let record = feasibility_with(
        &base_model_json(),
        &base_events_json(),
        &[(Axis::Disposition, proposal.clone())],
        1,
        false,
        false,
    );
    assert_eq!(record.status, StageStatus::Completed, "{record:?}");
    let checks = &record.output.as_ref().unwrap().data_support;
    let values: Vec<(&str, bool)> = checks.iter().map(|c| (c.value.as_str(), c.holds)).collect();
    assert_eq!(
        values,
        vec![
            ("8 extravascular doses", true),
            ("8 subjects", true),
            ("fewest observed records per subject 8", true),
            (
                "endpoint DV: declared true, observed records name it false",
                true
            ),
            ("0 censored records", true),
        ]
    );
    assert!(checks.iter().all(|c| c.proposal == "needs"));

    // One more of each than the data give, an absent route, endpoint and covariate: each fails.
    proposal.required_data_support = vec![
        DataSupport::Route {
            administration: DoseAdministration::Iv,
        },
        DataSupport::MinSubjects { n: 9 },
        DataSupport::MinObservedPerSubject { n: 9 },
        DataSupport::Endpoint { id: "PD".into() },
        DataSupport::Covariate { id: "WT".into() },
    ];
    let record = feasibility_with(
        &base_model_json(),
        &base_events_json(),
        &[(Axis::Disposition, proposal)],
        1,
        false,
        false,
    );
    assert_eq!(record.status, StageStatus::Failed, "{record:?}");
    let failure = record.failure.as_ref().unwrap();
    assert_eq!(failure.code, "data_support_unmet");
    assert_eq!(failure.class, FailureClass::DataGeneration);
    assert!(failure.partial_usable);
    // The first unmet requirement is the one named.
    assert!(
        failure.message.contains("proposal needs requires Route")
            && failure
                .message
                .contains("the data give 0 intravenous doses"),
        "{}",
        failure.message
    );
    let checks = &record.output.as_ref().unwrap().data_support;
    let values: Vec<(&str, bool)> = checks.iter().map(|c| (c.value.as_str(), c.holds)).collect();
    assert_eq!(
        values,
        vec![
            ("0 intravenous doses", false),
            ("8 subjects", false),
            ("fewest observed records per subject 8", false),
            (
                "endpoint PD: declared false, observed records name it false",
                false
            ),
            ("0 covariate records of WT", false),
        ]
    );
}

#[test]
fn a_dose_the_route_table_does_not_admit_fails_feasibility_with_the_tables_error() {
    // The routes are admitted over the lowered dose records (the state actions the kernels
    // execute), by shape. The stage lowers them itself: handed the population as `screen()`
    // hands it, its canonical `dose` records unlowered, it still finds the route refused.
    let record = feasibility_with(
        &extravascular_only(),
        &iv_events_json(),
        &[],
        1,
        false,
        false,
    );
    assert_eq!(record.status, StageStatus::Failed, "{record:?}");
    let failure = record.failure.as_ref().unwrap();
    assert_eq!(failure.code, "route_not_admitted");
    assert_eq!(failure.class, FailureClass::CompileRejection);
    let routes = &record.output.as_ref().unwrap().routes;
    assert_eq!(routes.len(), 1, "{routes:?}");
    assert_eq!(routes[0].shape, "iv_bolus");
    assert_eq!(routes[0].doses, 8);
    assert!(!routes[0].admitted);
    assert_eq!(failure.message, routes[0].error.clone().unwrap());
    assert!(!failure.message.is_empty());

    // A component that declares both routes admits the same doses, and the oral data's.
    let record = feasibility_with(&both_routes(), &iv_events_json(), &[], 1, false, true);
    assert_eq!(record.status, StageStatus::Completed, "{record:?}");
    let routes = &record.output.as_ref().unwrap().routes;
    assert_eq!(routes.len(), 1);
    assert_eq!(routes[0].shape, "iv_bolus");
    assert!(routes[0].admitted && routes[0].error.is_none());
    let record = feasibility_with(&both_routes(), &base_events_json(), &[], 1, false, true);
    let routes = &record.output.as_ref().unwrap().routes;
    assert_eq!(routes[0].shape, "extravascular_instantaneous");
    assert_eq!(routes[0].doses, 8);
    assert!(routes[0].admitted);
}

#[test]
fn an_intravenous_infusion_is_admitted_and_a_finite_extravascular_dose_is_refused_by_shape() {
    // Half the doses an infusion, half a finite-duration extravascular dose: the analytical
    // kernel has no zero-order absorption kernel, and its route table says so.
    let mut events = base_events_json();
    let records = events["records"].as_array_mut().unwrap();
    let mut iv = false;
    for r in records.iter_mut() {
        if r["kind"] == "dose" {
            r["duration"] = json!(0.5);
            if iv {
                r["administration"] = json!("iv");
            }
            iv = !iv;
        }
    }
    let record = feasibility_with(&both_routes(), &events, &[], 1, false, true);
    assert_eq!(record.status, StageStatus::Failed, "{record:?}");
    let routes = &record.output.as_ref().unwrap().routes;
    let shapes: Vec<(&str, u64, bool)> = routes
        .iter()
        .map(|r| (r.shape.as_str(), r.doses, r.admitted))
        .collect();
    assert_eq!(
        shapes,
        vec![("extravascular_finite", 4, false), ("iv_infusion", 4, true)]
    );
    let failure = record.failure.as_ref().unwrap();
    assert_eq!(failure.code, "route_not_admitted");
    assert!(
        failure
            .message
            .contains("extravascular finite-duration dose"),
        "{}",
        failure.message
    );
    assert!(routes[1].error.is_none());
}

#[test]
fn data_with_no_observed_record_fail_feasibility_by_name() {
    let mut events = base_events_json();
    events["records"]
        .as_array_mut()
        .unwrap()
        .retain(|r| r["kind"] == "dose");
    let record = feasibility_with(&base_model_json(), &events, &[], 1, false, false);
    assert_eq!(record.status, StageStatus::Failed, "{record:?}");
    let failure = record.failure.as_ref().unwrap();
    assert_eq!(failure.code, "no_observed_records");
    assert_eq!(failure.class, FailureClass::DataGeneration);
    let counts = &record.output.as_ref().unwrap().record_counts;
    assert_eq!((counts.subjects, counts.doses, counts.observed), (8, 8, 0));
    assert_eq!(counts.subjects_with_observations, 0);
}

// ---------------------------------------------------------------------------------------------
// The separations
// ---------------------------------------------------------------------------------------------

fn population_of(events: &Value) -> SegmentedPopulation {
    compile_event_document(&document_of(events)).unwrap()
}

#[test]
fn a_subject_one_law_cannot_simulate_fails_both_separations_naming_the_candidate() {
    let population = population_of(&iv_events_json());
    let oral = plan_of(&extravascular_only(), &population);
    let both = plan_of(&both_routes(), &population);
    for (a, b, plan_a, plan_b, failing) in [
        ("oral", "both", &oral, &both, "oral"),
        ("both", "oral", &both, &oral, "oral"),
    ] {
        let pair = separation(a, b, plan_a, plan_b, &population, solver());
        assert_eq!(pair.status, StageStatus::Failed, "{pair:?}");
        let reason = pair.reason.as_deref().unwrap();
        assert!(
            reason.starts_with(&format!(
                "subject_simulation_failed: {failing} on simple-01"
            )),
            "{reason}"
        );
        assert!(pair.minimum.is_none());

        let pair = population_separation(a, b, plan_a, plan_b, &population, solver());
        assert_eq!(pair.status, StageStatus::Failed, "{pair:?}");
        let reason = pair.reason.as_deref().unwrap();
        assert!(
            reason.starts_with("subject_simulation_failed: ")
                && reason.ends_with(&format!("({failing})")),
            "{reason}"
        );
        assert!(pair.minimum.is_none());
    }
}

/// The base model with two endpoints, `DV` and `DV2`, each with its own additive error.
fn two_endpoints() -> Value {
    let mut model = base_model_json();
    let sm = &mut model["scientific_model"];
    sm["parameters"].as_array_mut().unwrap().push(json!({
        "id": "SIGMA_ADD2", "value": 0.1, "unit": {"symbol": "mg/L"},
        "domain": "nonnegative", "role": "residual"
    }));
    sm["endpoints"].as_array_mut().unwrap().push(json!({
        "id": "DV2", "component": "PK", "prediction": "central_concentration",
        "likelihood": {"kind": "additive_normal", "sigma_add": "SIGMA_ADD2"}
    }));
    model
}

#[test]
fn two_laws_that_predict_a_record_on_different_endpoints_are_a_record_mismatch() {
    // Every observation names DV2: the second endpoint of one plan, the only one of the other.
    let mut events = base_events_json();
    for r in events["records"].as_array_mut().unwrap() {
        if r["kind"] == "observation" {
            r["endpoint"] = json!("DV2");
        }
    }
    let population = population_of(&events);
    let mut single = base_model_json();
    single["scientific_model"]["endpoints"][0]["id"] = json!("DV2");
    let single = plan_of(&single, &population);
    let double = plan_of(&two_endpoints(), &population);

    let pair = separation("two", "one", &double, &single, &population, solver());
    assert_eq!(pair.status, StageStatus::Failed, "{pair:?}");
    let reason = pair.reason.as_deref().unwrap();
    assert!(
        reason
            .starts_with("record_mismatch: row 1 of simple-01 is predicted by two and not by one"),
        "{reason}"
    );

    let pair = population_separation("two", "one", &double, &single, &population, solver());
    assert_eq!(pair.status, StageStatus::Failed, "{pair:?}");
    assert_eq!(
        pair.reason.as_deref(),
        Some("record_mismatch: the two candidates observe different records of simple-01")
    );
}

/// The base model with no additive floor (`SIGMA_ADD` at zero), and the base events with an
/// observation at the dose time, where the oral prediction is zero and so is the combined
/// variance.
fn zero_variance_inputs() -> (Value, Value) {
    let mut model = base_model_json();
    for p in model["scientific_model"]["parameters"]
        .as_array_mut()
        .unwrap()
    {
        if p["id"] == "SIGMA_ADD" {
            p["value"] = json!(0.0);
        }
    }
    let mut events = base_events_json();
    let records = events["records"].as_array_mut().unwrap();
    let next_row = records.len();
    records.push(json!({
        "subject": "simple-03", "time": 0.0, "order": 1, "source_row": next_row,
        "kind": "observation", "value": 0.0
    }));
    (model, events)
}

#[test]
fn a_record_whose_law_has_zero_variance_fails_both_separations_by_row() {
    let (model, events) = zero_variance_inputs();
    let population = population_of(&events);
    let floorless = plan_of(&model, &population);
    let combined = plan_of(&base_model_json(), &population);
    let row = population.total_records - 1;

    // The combined law has information at the dose-time record; the floorless one has none, and
    // the pair fails at that row, under either order.
    for (a, b, plan_a, plan_b) in [
        ("comb", "bare", &combined, &floorless),
        ("bare", "comb", &floorless, &combined),
    ] {
        let pair = separation(a, b, plan_a, plan_b, &population, solver());
        assert_eq!(pair.status, StageStatus::Failed, "{pair:?}");
        assert_eq!(
            pair.reason.as_deref(),
            Some(format!("zero_or_nonfinite_variance: row {row} of simple-03").as_str())
        );
        assert!(pair.minimum.is_none());
        let pair = population_separation(a, b, plan_a, plan_b, &population, solver());
        assert_eq!(pair.status, StageStatus::Failed, "{pair:?}");
        assert_eq!(
            pair.reason.as_deref(),
            Some(format!("zero_or_nonfinite_variance: row {row} of simple-03 (bare)").as_str())
        );
    }
    // The combined law alone keeps its additive floor there and completes, the record summed.
    let pair = population_separation("comb", "comb", &combined, &combined, &population, solver());
    assert_eq!(pair.status, StageStatus::Completed, "{pair:?}");
    assert_eq!(pair.minimum, Some(0.0));
    assert_eq!(pair.records_summed, 65);
}

#[test]
fn the_first_order_separation_counts_every_unobserved_record_once_and_skips_a_subject_with_none() {
    let model = json_at("fixtures/one_compartment_oral.model.json");
    let mut events = json_at("fixtures/one_compartment_oral.events.json");
    let records = events["records"].as_array_mut().unwrap();
    let n = records.len();
    records.push(json!({
        "subject": "subject-1", "time": 12.0, "source_row": n,
        "kind": "excluded_observation", "value": 0.4, "reason": "sample mishandled"
    }));
    // A subject with a dose and a missing sample: no observed record, no law to compare.
    records.push(json!({
        "subject": "subject-3", "time": 0.0, "order": 0, "source_row": n + 1,
        "kind": "dose", "administration": "extravascular", "amount": 100.0
    }));
    records.push(json!({
        "subject": "subject-3", "time": 2.0, "source_row": n + 2, "kind": "missing_observation"
    }));
    let population = population_of(&events);
    let a = plan_of(&model, &population);
    let mut slower = model.clone();
    slower["scientific_model"]["parameters"][0]["value"] = json!(2.0);
    let b = plan_of(&slower, &population);

    let pair = population_separation("a", "b", &a, &b, &population, solver());
    assert_eq!(pair.status, StageStatus::Completed, "{pair:?}");
    // Counted under one law, not twice.
    assert_eq!(pair.records_skipped.censored, 1);
    assert_eq!(pair.records_skipped.missing, 2);
    assert_eq!(pair.records_skipped.excluded, 1);
    assert_eq!(pair.records_skipped.aggregate, 0);
    assert_eq!(pair.records_summed, 10);
    assert!(pair.minimum.unwrap() > 0.0);

    // The eta-zero separation counts the same records the same way.
    let pair = separation("a", "b", &a, &b, &population, solver());
    assert_eq!(pair.status, StageStatus::Completed, "{pair:?}");
    assert_eq!(
        (
            pair.records_skipped.censored,
            pair.records_skipped.missing,
            pair.records_skipped.excluded
        ),
        (1, 2, 1)
    );
    assert_eq!(pair.records_summed, 10);
}

#[test]
fn the_first_order_separation_refuses_a_law_outside_the_normal_family_and_an_unscreened_level() {
    let (_, population) = base_events();
    let base = plan_of(&base_model_json(), &population);
    let mut log_normal = base_model_json();
    log_normal["scientific_model"]["endpoints"][0]["likelihood"] =
        json!({"kind": "log_normal", "sigma_log": "SIGMA_PROP"});
    log_normal["scientific_model"]["parameters"]
        .as_array_mut()
        .unwrap()
        .retain(|p| p["id"] != "SIGMA_ADD");
    let log_normal = plan_of(&log_normal, &population);
    let pair = population_separation("a", "ln", &base, &log_normal, &population, solver());
    assert_eq!(pair.status, StageStatus::Unsupported);
    assert_eq!(
        pair.reason.as_deref(),
        Some("observation_law_not_normal_family")
    );
    assert!(pair.minimum.is_none() && pair.records_summed == 0);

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
        let population = population_of(&json_at(events));
        let plan = plan_of(&json_at(model), &population);
        let pair = population_separation("x", "y", &plan, &plan, &population, solver());
        assert_eq!(pair.status, StageStatus::Unsupported, "{model}: {pair:?}");
        assert_eq!(
            pair.reason.as_deref(),
            Some("first_order_marginal_law_not_defined_for_this_level"),
            "{model}"
        );
    }
}

#[test]
fn a_first_order_marginal_covariance_with_no_cholesky_factor_fails_the_pair_undamped() {
    let (_, population) = base_events();
    let base = plan_of(&base_model_json(), &population);
    // A prior covariance that is no covariance: J P J^T swamps the residual variance with a
    // negative diagonal, and the pair fails rather than taking a damped factor.
    let mut broken = base.clone();
    for i in 0..broken.omega.len() {
        for j in 0..broken.omega.len() {
            broken.omega[i][j] = if i == j { -1.0e6 } else { 0.0 };
        }
    }
    let pair = population_separation("a", "broken", &base, &broken, &population, solver());
    assert_eq!(pair.status, StageStatus::Failed, "{pair:?}");
    assert_eq!(
        pair.reason.as_deref(),
        Some("first_order_marginal_covariance_not_positive_definite: broken on simple-01")
    );
    assert!(pair.minimum.is_none());
}

// ---------------------------------------------------------------------------------------------
// Local and population geometry
// ---------------------------------------------------------------------------------------------

const MODEL_HASH: &str = "model-hash";
const FITTED_HASH: &str = "fitted-hash";

fn local_geometry_of(
    plan: &ExecutableModelPlan,
    population: &SegmentedPopulation,
    request: &mantra_identifiability::IdentifiabilityRequest,
) -> StageRecord<mantra_screening::stages::local_geometry::LocalGeometryOutput> {
    let (fingerprint, _) = base_events();
    mantra_screening::stages::local_geometry::run(
        "cand:test",
        plan,
        population,
        request,
        1e-5,
        &RuntimePolicy::default(),
        MODEL_HASH,
        &fingerprint,
    )
}

#[test]
fn local_geometry_names_an_information_operator_that_refuses_the_plan() {
    // The eta-zero information has no population-mixture closure: the operator refuses the plan
    // and the stage fails by its own code, with the operator's words.
    let (_, population) = base_events();
    let mixture = plan_of(
        &json_at("validation/population_mixture/fixtures/two_class_recovery.model.json"),
        &population,
    );
    let record = local_geometry_of(&mixture, &population, &pre_fit_identifiability());
    assert_eq!(record.status, StageStatus::Failed, "{record:?}");
    assert_eq!(record.reason.as_deref(), Some("local_information_failed"));
    let failure = record.failure.as_ref().unwrap();
    assert_eq!(failure.class, FailureClass::BoundaryIdentifiability);
    assert_eq!(
        failure.operator_or_objective,
        "individual_expected_fim_at_eta_zero"
    );
    assert!(failure.message.contains("mixture"), "{}", failure.message);
    assert!(!failure.partial_usable && record.output.is_none());
}

#[test]
fn local_geometry_refuses_a_post_fit_assessment_where_there_is_no_fitted_point() {
    let (_, population) = base_events();
    let plan = plan_of(&base_model_json(), &population);
    let record = local_geometry_of(&plan, &population, &post_fit_identifiability());
    assert_eq!(record.status, StageStatus::Failed, "{record:?}");
    assert_eq!(
        record.reason.as_deref(),
        Some("local_identifiability_failed")
    );
    let failure = record.failure.as_ref().unwrap();
    assert_eq!(failure.class, FailureClass::BoundaryIdentifiability);
    assert!(
        failure
            .message
            .contains("mode post_fit needs a fitted point"),
        "{}",
        failure.message
    );
    // The pre-fit request on the same plan completes: the refusal is the mode's, not the plan's.
    let record = local_geometry_of(&plan, &population, &pre_fit_identifiability());
    assert!(
        matches!(
            record.status,
            StageStatus::Completed | StageStatus::Indeterminate
        ),
        "{record:?}"
    );
}

fn population_geometry_at_fitted(
    identifiability: &mantra_identifiability::IdentifiabilityRequest,
    geometry: &mantra_geometry::GeometryRequest,
) -> StageRecord<mantra_screening::stages::population_geometry::PopulationGeometryOutput> {
    let (fingerprint, population) = base_events();
    let package = package_of(&base_model_json());
    let plan = compile_against(&package, &population).unwrap();
    mantra_screening::stages::population_geometry::run_fitted(
        "cand:test",
        &package,
        &plan,
        &plan,
        &population,
        identifiability,
        geometry,
        &RuntimePolicy::default(),
        "LaplaceContinuous",
        MODEL_HASH,
        FITTED_HASH,
        &fingerprint,
    )
}

fn invalid_geometry_request() -> mantra_geometry::GeometryRequest {
    mantra_geometry::GeometryRequest {
        schema_version: "mantra.geometry-request/v0".into(),
        ..Default::default()
    }
}

#[test]
fn population_geometry_at_the_fitted_point_names_the_operator_that_failed() {
    // A pre-fit request given a fitted point: the assessment refuses it.
    let record = population_geometry_at_fitted(
        &pre_fit_identifiability(),
        &mantra_geometry::GeometryRequest::default(),
    );
    assert_eq!(record.status, StageStatus::Failed, "{record:?}");
    assert_eq!(
        record.reason.as_deref(),
        Some("population_identifiability_failed")
    );
    assert_eq!(record.evaluation_point, Some(PopulationPoint::Fitted));
    let failure = record.failure.as_ref().unwrap();
    assert_eq!(failure.class, FailureClass::BoundaryIdentifiability);
    assert_eq!(failure.operator_or_objective, "population_geometry");
    assert!(
        failure.message.contains("request is mode pre_fit_design"),
        "{}",
        failure.message
    );

    // The assessment runs; the geometry request is refused: the stage fails at the fitted point
    // by the geometry's code, not the assessment's.
    let record =
        population_geometry_at_fitted(&post_fit_identifiability(), &invalid_geometry_request());
    assert_eq!(record.status, StageStatus::Failed, "{record:?}");
    assert_eq!(record.reason.as_deref(), Some("geometry_failed"));
    assert_eq!(record.evaluation_point, Some(PopulationPoint::Fitted));
    let message = &record.failure.as_ref().unwrap().message;
    assert!(
        message.contains("unsupported geometry request schema mantra.geometry-request/v0"),
        "{message}"
    );
}

#[test]
fn population_geometry_at_the_initial_point_is_the_geometry_report_alone() {
    let (_, population) = base_events();
    let package = package_of(&base_model_json());
    let policy = RuntimePolicy {
        num_threads: Some(2),
        ..RuntimePolicy::default()
    };
    let record = mantra_screening::stages::population_geometry::run_initial(
        "cand:test",
        &package,
        &population,
        &mantra_geometry::GeometryRequest::default(),
        &policy,
        "LaplaceContinuous",
    );
    assert_eq!(record.status, StageStatus::Completed, "{record:?}");
    assert_eq!(record.evaluation_point, Some(PopulationPoint::Initial));
    let output = record.output.as_ref().unwrap();
    assert_eq!(output.point, PopulationPoint::Initial);
    assert_eq!(output.objective_name, "LaplaceContinuous");
    // No fitted point, so no assessment of one.
    assert!(output.identifiability.is_none() && output.identifiability_state.is_none());
    // The embedded policy copy keeps no thread count.
    let geometry = output.geometry.as_ref().unwrap();
    assert_eq!(geometry.runtime_policy.num_threads, None);
    assert_eq!(geometry.runtime_policy.lanes, None);

    let record = mantra_screening::stages::population_geometry::run_initial(
        "cand:test",
        &package,
        &population,
        &invalid_geometry_request(),
        &policy,
        "LaplaceContinuous",
    );
    assert_eq!(record.status, StageStatus::Failed, "{record:?}");
    assert_eq!(record.reason.as_deref(), Some("geometry_failed"));
    assert_eq!(record.evaluation_point, Some(PopulationPoint::Initial));
    assert!(record.output.is_none());
}

// ---------------------------------------------------------------------------------------------
// Objective
// ---------------------------------------------------------------------------------------------

use mantra_screening::stages::objective::{fit_candidate, run as objective, FitSettings};
use mantra_screening::{HeldOutSpec, NpdeSpec};

struct Settings {
    config: mantra_fit::FitConfig,
    approximation: mantra_model::MarginalApproximation,
    uncertainty: mantra_fit::ParameterUncertaintyRequest,
    held_out: HeldOutSpec,
    npde: NpdeSpec,
}

impl Settings {
    fn new(max_iterations: usize) -> Self {
        let mut request = small_request();
        request.objective.fit.max_iterations = max_iterations;
        Self {
            config: request
                .objective
                .fit
                .config(request.objective.marginal_approximation),
            approximation: request.objective.marginal_approximation,
            uncertainty: request.objective.uncertainty.clone(),
            held_out: HeldOutSpec { folds: 2, seed: 11 },
            npde: NpdeSpec {
                replicates: 5,
                seed: 12,
            },
        }
    }

    fn fit_settings(&self) -> FitSettings<'_> {
        FitSettings {
            optimizer: mantra_fit::OptimizerKind::Rtr,
            config: &self.config,
            approximation: self.approximation,
            uncertainty: &self.uncertainty,
            held_out: &self.held_out,
            npde: &self.npde,
            occasion: None,
            occasion_uncertainty: None,
            record_parameter_intervals: false,
        }
    }
}

#[test]
fn an_occasion_level_plan_is_not_fitted_without_the_requests_occasion_fitter() {
    let population = population_of(&json_at("fixtures/one_compartment_oral_iov.events.json"));
    let plan = plan_of(
        &json_at("fixtures/one_compartment_oral_iov_formulation.model.json"),
        &population,
    );
    let settings = Settings::new(5);
    let error = fit_candidate(
        &plan,
        &population,
        &RuntimePolicy::default(),
        &settings.fit_settings(),
    )
    .expect_err("an occasion-level plan with no occasion fitter is refused");
    assert!(
        error
            .to_string()
            .contains("an occasion-level candidate needs the request's objective.occasion"),
        "{error}"
    );
}

#[test]
fn a_refused_uncertainty_request_and_folds_with_no_subjects_are_failures_beside_a_usable_fit() {
    let (fingerprint, population) = base_events();
    let document = document_of(&base_events_json());
    let package = package_of(&base_model_json());
    let plan = compile_against(&package, &population).unwrap();
    let mut settings = Settings::new(3);
    settings.uncertainty.schema_version = "mantra.parameter-uncertainty-request/v0".into();
    // No subject is assigned a fold: each fold holds out nobody.
    let assignment = BTreeMap::new();
    let (record, fitted) = objective(
        "cand:test",
        &package,
        &plan,
        &document,
        &population,
        &RuntimePolicy::default(),
        &settings.fit_settings(),
        &assignment,
        &fingerprint,
    );
    assert_eq!(record.status, StageStatus::Completed, "{record:?}");
    assert!(fitted.is_some());
    let output = record.output.as_ref().unwrap();
    // Three iterations is short of convergence: the budget is named as the stop.
    assert!(!output.fit.converged);
    assert_eq!(output.fit.iterations, 3);
    assert_eq!(
        output.fit.unconverged_stop.as_deref(),
        Some("iteration_budget")
    );

    let uncertainty = &output.uncertainty;
    assert_eq!(uncertainty.status, StageStatus::Failed);
    assert_eq!(uncertainty.reason.as_deref(), Some("uncertainty_error"));
    let failure = uncertainty.failure.as_ref().unwrap();
    assert_eq!(failure.class, FailureClass::UncertaintyEstimation);
    assert_eq!(failure.operator_or_objective, "parameter_uncertainty");
    // The kept fit names the same error, so it is not read as qualified (issue #323).
    let kept = fitted.as_ref().unwrap();
    assert_eq!(
        kept.result.uncertainty_unavailable(),
        Some(failure.message.as_str())
    );
    assert!(!kept.result.uncertainty_qualified());
    assert!(
        failure
            .message
            .contains("mantra.parameter-uncertainty-request/v0"),
        "{}",
        failure.message
    );

    let held = &output.predictive.held_out_leave_subjects_out;
    assert_eq!(held.status, StageStatus::Failed);
    assert_eq!(held.reason.as_deref(), Some("held_out_fold_failed"));
    assert_eq!(
        held.failure.as_ref().unwrap().message,
        "the fold holds out no subject, or leaves none to train on"
    );
    let folds = &held.output.as_ref().unwrap().folds;
    assert_eq!(folds.len(), 2);
    for (k, fold) in folds.iter().enumerate() {
        let failure = fold.failure.as_ref().unwrap();
        assert_eq!(failure.code, "fold_empty");
        assert_eq!(
            failure.operator_or_objective,
            format!("held_out_leave_subjects_out fold {k}")
        );
        assert!(fold.held_out_subjects.is_empty());
        assert_eq!(fold.training_subjects, 8);
        assert!(fold.training_fit_converged.is_none() && fold.held_out_objective.is_none());
    }
    let summary = held.output.as_ref().unwrap();
    assert_eq!(summary.folds_completed, 0);
    assert!(summary.summed_held_out_objective.is_none());
    // The in-sample NPDE is not held-out evidence and still runs.
    assert_eq!(
        output.predictive.in_sample_npde.status,
        StageStatus::Completed
    );
}

#[test]
fn a_held_out_evaluation_its_objective_refuses_is_a_named_fold_failure() {
    // The training fits use the Laplace objective; the held-out subjects are evaluated under an
    // adaptive Gauss-Hermite rule whose grid exceeds the policy's per-subject point budget, so
    // every fold's evaluation is refused and named.
    let (fingerprint, population) = base_events();
    let document = document_of(&base_events_json());
    let package = package_of(&base_model_json());
    let plan = compile_against(&package, &population).unwrap();
    let mut settings = Settings::new(3);
    settings.approximation = mantra_model::MarginalApproximation::AdaptiveGaussHermiteContinuous {
        nodes_per_dimension: std::num::NonZeroUsize::new(2000).unwrap(),
        grid_factor: Default::default(),
        anchor: mantra_model::GridAnchor::default(),
    };
    // Four folds: six training subjects, at least the six free Omega coordinates.
    settings.held_out.folds = 4;
    let assignment = mantra_screening::stages::objective::fold_assignment(
        &population,
        4,
        settings.held_out.seed,
        &fingerprint,
    );
    let (record, _) = objective(
        "cand:test",
        &package,
        &plan,
        &document,
        &population,
        &RuntimePolicy::default(),
        &settings.fit_settings(),
        &assignment,
        &fingerprint,
    );
    let output = record.output.as_ref().unwrap();
    let held = &output.predictive.held_out_leave_subjects_out;
    assert_eq!(held.status, StageStatus::Failed, "{held:?}");
    assert_eq!(held.reason.as_deref(), Some("held_out_fold_failed"));
    let folds = &held.output.as_ref().unwrap().folds;
    assert_eq!(folds.len(), 4);
    for fold in folds {
        // The training fit ran and is reported; only the evaluation failed.
        assert!(fold.training_objective.is_some(), "{fold:?}");
        assert_eq!(fold.held_out_subjects.len(), 2);
        assert!(fold.held_out_objective.is_none());
        let failure = fold.failure.as_ref().unwrap();
        assert_eq!(failure.code, "held_out_evaluation_error");
        assert_eq!(failure.class, FailureClass::PredictiveSimulation);
        assert!(
            failure.message.contains("quadrature"),
            "{}",
            failure.message
        );
    }
    assert_eq!(
        held.failure.as_ref().unwrap().message,
        folds[0].failure.as_ref().unwrap().message
    );
}

// ---------------------------------------------------------------------------------------------
// The orchestrator's own refusals and its unevaluated paths
// ---------------------------------------------------------------------------------------------

use mantra_screening::{screen, ReferenceChoice, ResourceLimits, Runtime, RuntimeReference};

fn screen_base(
    request: &mantra_screening::ScreeningRequest,
) -> mantra_types::Result<mantra_screening::Screened> {
    let document = document_of(&base_events_json());
    let (_, population) = base_events();
    screen(
        &base_model_bytes(),
        &document,
        &population,
        request,
        &RuntimePolicy {
            num_threads: Some(2),
            ..RuntimePolicy::default()
        },
        &Runtime::default(),
    )
}

#[test]
fn a_screening_of_other_data_than_the_request_pins_is_refused_before_anything_runs() {
    let mut request = small_request();
    let pinned = "0".repeat(64);
    request.base.data_binding.event_fingerprint = pinned.clone();
    let error = screen_base(&request).err().expect("refused");
    let (actual, _) = base_events();
    assert_eq!(
        error.to_string(),
        format!("validation error: the events fingerprint is {actual}; the request pins {pinned}")
    );
}

#[test]
fn a_screening_that_would_fit_more_candidates_than_its_limit_is_refused_by_name() {
    let mut request = small_request();
    request.runtime = Some(RuntimeReference {
        runtime_policy: None,
        limits: ResourceLimits {
            max_fitted_candidates: Some(3),
        },
    });
    let error = screen_base(&request).err().expect("refused");
    assert!(
        error
            .to_string()
            .contains("8 candidates compile; the request's limit on fitted candidates is 3"),
        "{error}"
    );
}

#[test]
fn a_screening_with_no_feasible_candidate_records_every_one_and_compares_none() {
    // Every IIV proposal requires more subjects than the data have: every candidate fails
    // feasibility, nothing is fitted, and the reference the policy names has no fit.
    let mut request = small_request();
    for proposal in request.proposals.iiv.iter_mut() {
        proposal.required_data_support = vec![DataSupport::MinSubjects { n: 1000 }];
    }
    request.policy.reference = ReferenceChoice::Candidate {
        axes: tuple(&[(Axis::Disposition, "two_compartment")]),
    };
    request.population_geometry.evaluation_points =
        vec![PopulationPoint::Initial, PopulationPoint::Fitted];
    let report = screen_base(&request).unwrap().report;
    assert_eq!(report.ledger.len(), 8);
    for record in &report.ledger {
        assert_eq!(record.stages.feasibility.status, StageStatus::Failed);
        assert_eq!(
            record.stages.feasibility.reason.as_deref(),
            Some("data_support_unmet")
        );
        for stage in [
            &record.stages.objective.reason,
            &record.stages.local_geometry.reason,
            &record.stages.stability.reason,
        ] {
            assert_eq!(stage.as_deref(), Some("feasibility_failed"));
        }
        let points: Vec<_> = record
            .stages
            .population_geometry
            .iter()
            .map(|g| (g.status, g.evaluation_point))
            .collect();
        assert_eq!(
            points,
            vec![
                (StageStatus::NotRun, Some(PopulationPoint::Initial)),
                (StageStatus::NotRun, Some(PopulationPoint::Fitted)),
            ]
        );
        assert!(!record.fitted());
    }
    // No fit names its objective: the request's declared one is reported.
    assert_eq!(report.provenance.objective_name, "LaplaceContinuous");
    assert!(report.comparison.is_none());
    assert!(report.provenance.reference.is_none());
    let reference = report
        .ledger
        .iter()
        .find(|r| r.axes.get(&Axis::Disposition).map(String::as_str) == Some("two_compartment"))
        .map(|r| r.candidate_id.clone());
    let unavailable = report.comparison_unavailable.as_deref().unwrap();
    assert!(
        unavailable.starts_with("reference_not_fitted: the reference cand:"),
        "{unavailable}"
    );
    assert!(
        report
            .ledger
            .iter()
            .any(|r| unavailable.contains(&r.candidate_id)),
        "{unavailable} names no ledger candidate ({reference:?})"
    );
    assert!(report.separations.is_empty());
    assert_eq!(report.denominators.fitted, 0);
    assert_eq!(report.denominators.feasible, 0);
    assert_eq!(report.failures.len(), 8);
    assert!(report
        .failures
        .iter()
        .all(|f| f.code == "data_support_unmet"));
}

#[test]
fn a_screening_at_the_initial_point_and_with_an_empty_fold_reports_both() {
    // The base alone, its geometry at the initial and the fitted point, and nine folds over eight
    // subjects: the ninth holds nobody out and is a named fold failure in the report.
    let mut request = small_request();
    request.proposals.disposition.truncate(1);
    request.proposals.residual.truncate(1);
    request.proposals.iiv.truncate(1);
    request.objective.fit.max_iterations = 10;
    request.predictive.held_out.folds = 9;
    request.predictive.in_sample_npde.replicates = 10;
    request.stability.multistart = None;
    request.stability.subject_folds = false;
    request.stability.residual_marginalization = false;
    request.stability.leave_one_proposal_out = false;
    request.population_geometry.evaluation_points =
        vec![PopulationPoint::Initial, PopulationPoint::Fitted];
    let report = screen_base(&request).unwrap().report;
    assert_eq!(report.ledger.len(), 1);
    let record = &report.ledger[0];
    assert!(record.fitted());
    let initial = &record.stages.population_geometry[0];
    assert_eq!(initial.evaluation_point, Some(PopulationPoint::Initial));
    assert_eq!(initial.status, StageStatus::Completed, "{initial:?}");
    let output = initial.output.as_ref().unwrap();
    assert_eq!(output.point, PopulationPoint::Initial);
    assert!(output.geometry.is_some() && output.identifiability.is_none());
    assert_eq!(
        record.stages.population_geometry[1].evaluation_point,
        Some(PopulationPoint::Fitted)
    );

    let held = &record
        .stages
        .objective
        .output
        .as_ref()
        .unwrap()
        .predictive
        .held_out_leave_subjects_out;
    assert_eq!(held.status, StageStatus::Failed);
    let folds = &held.output.as_ref().unwrap().folds;
    assert_eq!(folds.len(), 9);
    let empty: Vec<u64> = folds
        .iter()
        .filter(|f| f.failure.as_ref().is_some_and(|x| x.code == "fold_empty"))
        .map(|f| f.fold)
        .collect();
    assert_eq!(empty, vec![8]);
    // The fold's failure reaches the report's failures, beside the stage's own.
    let codes: Vec<(&str, &str)> = report
        .failures
        .iter()
        .map(|f| (f.code.as_str(), f.operator_or_objective.as_str()))
        .collect();
    assert!(
        codes.contains(&("fold_empty", "held_out_leave_subjects_out fold 8")),
        "{codes:?}"
    );
    assert!(
        codes.contains(&("held_out_fold_failed", "held_out_leave_subjects_out")),
        "{codes:?}"
    );
}

#[test]
fn an_occasion_level_fit_with_a_refused_uncertainty_request_keeps_its_fit_and_names_no_npde() {
    let document = document_of(&json_at("fixtures/one_compartment_oral_iov.events.json"));
    let population = compile_event_document(&document).unwrap();
    let fingerprint = mantra_data::semantic_fingerprint(&document).unwrap();
    let package = package_of(&json_at(
        "fixtures/one_compartment_oral_iov_formulation.model.json",
    ));
    let plan = compile_against(&package, &population).unwrap();
    let settings = Settings::new(2);
    let occasion = mantra_fit::occasion_fit::OccasionFitConfig {
        fit: settings.config.clone(),
        inner: mantra_fit::occasion_fit::OccasionInnerTreatment::WarmStartWithPredictor,
        logdet_gradient:
            mantra_information::LogdetGradientCandidate::LinearizedModeCentralFiniteDifference {
                step: 1e-4,
            },
        metric_density: Default::default(),
    };
    let uncertainty = mantra_fit::occasion_uncertainty::OccasionParameterUncertaintyRequest {
        schema_version: "mantra.occasion-parameter-uncertainty-request/v0".into(),
        ..Default::default()
    };
    let fit_settings = FitSettings {
        occasion: Some(&occasion),
        occasion_uncertainty: Some(&uncertainty),
        record_parameter_intervals: false,
        ..settings.fit_settings()
    };
    let (record, fitted) = objective(
        "cand:occasion",
        &package,
        &plan,
        &document,
        &population,
        &RuntimePolicy::default(),
        &fit_settings,
        &BTreeMap::new(),
        &fingerprint,
    );
    assert_eq!(record.status, StageStatus::Completed, "{record:?}");
    let fitted = fitted.unwrap();
    assert!(matches!(
        fitted.result,
        mantra_fit::AnyFitResult::Occasion(_)
    ));
    let output = record.output.as_ref().unwrap();
    assert_eq!(output.uncertainty.status, StageStatus::Failed);
    assert_eq!(
        output.uncertainty.reason.as_deref(),
        Some("uncertainty_error")
    );
    assert!(
        output
            .uncertainty
            .failure
            .as_ref()
            .unwrap()
            .message
            .contains("mantra.occasion-parameter-uncertainty-request/v0"),
        "{:?}",
        output.uncertainty.failure
    );
    assert_eq!(
        fitted.result.uncertainty_unavailable(),
        Some(
            output
                .uncertainty
                .failure
                .as_ref()
                .unwrap()
                .message
                .as_str()
        )
    );
    let npde = &output.predictive.in_sample_npde;
    assert_eq!(npde.status, StageStatus::Unsupported);
    assert_eq!(
        npde.reason.as_deref(),
        Some("npde_not_defined_for_occasion_plans")
    );
    assert!(fitted.diagnostics.is_none());
    assert_eq!(output.fit.artifact, "candidates/cand_occasion.fit.json");
}

#[test]
fn a_mixture_fit_keeps_its_fit_and_names_the_npde_it_has_none_of() {
    let (fingerprint, population) = base_events();
    let document = document_of(&base_events_json());
    let package = package_of(&json_at(
        "validation/population_mixture/fixtures/two_class_recovery.model.json",
    ));
    let plan = compile_against(&package, &population).unwrap();
    let settings = Settings::new(2);
    let (record, fitted) = objective(
        "cand:mixture",
        &package,
        &plan,
        &document,
        &population,
        &RuntimePolicy::default(),
        &settings.fit_settings(),
        &BTreeMap::new(),
        &fingerprint,
    );
    assert_eq!(record.status, StageStatus::Completed, "{record:?}");
    let fitted = fitted.unwrap();
    assert!(fitted.diagnostics.is_none());
    let output = record.output.as_ref().unwrap();
    assert_eq!(output.fit.iterations, 2);
    let npde = &output.predictive.in_sample_npde;
    assert_eq!(npde.status, StageStatus::Failed);
    assert_eq!(npde.reason.as_deref(), Some("npde_failed"));
    let failure = npde.failure.as_ref().unwrap();
    assert_eq!(failure.class, FailureClass::PredictiveSimulation);
    assert_eq!(failure.operator_or_objective, "in_sample_npde");
    assert!(
        failure
            .message
            .contains("does not support a population_mixture model"),
        "{}",
        failure.message
    );
    assert!(npde.output.is_none());
}
