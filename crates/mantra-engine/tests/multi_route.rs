//! A `one_compartment_linear` component that declares a dose-route set (issue #259, stage 1).
//!
//! The route of a dose is a property of the *event*, not of the model: one model with
//! `routes: {iv, extravascular}` must give, for an intravenous-only design, exactly what the
//! single-route intravenous declaration gives, for an oral-only design exactly what the oral
//! declaration gives, and for a crossover subject the superposition of the two. A route the
//! component does not declare stays an explicit error. Each assertion is chosen to fail under the
//! plausible wrong implementation named beside it.

use mantra_data::{compile_events, DoseAdministration, EventKind, EventRecord, SubjectEvents};
use mantra_engine::{
    simulate_subject, simulate_subject_with_second_order_sensitivities,
    simulate_subject_with_sensitivities,
};
use mantra_model::{load_model_package, ExecutableModelPlan, GenericOdeSolverPolicy};
use mantra_types::{MantraError, SubjectId};
use serde_json::{json, Value};

fn fixture(name: &str) -> Value {
    let path = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../fixtures")
        .join(name);
    serde_json::from_slice(&std::fs::read(path).unwrap()).unwrap()
}

fn plan_of(document: &Value) -> ExecutableModelPlan {
    load_model_package(&serde_json::to_vec(document).unwrap())
        .unwrap()
        .package
        .compile()
        .unwrap()
}

/// The multi-route fixture with its routes replaced.
fn with_routes(routes: Value) -> Value {
    let mut document = fixture("one_compartment_multi_route.model.json");
    document["scientific_model"]["components"][0]["routes"] = routes;
    document
}

/// The legacy intravenous-bolus declaration of the same disposition: no Ka parameter at all.
fn legacy_iv() -> Value {
    let mut document = fixture("one_compartment_oral.model.json");
    let model = &mut document["scientific_model"];
    let component = &mut model["components"][0];
    component["administration"] = json!("iv_bolus");
    component["absorption_rate"] = Value::Null;
    model["parameters"]
        .as_array_mut()
        .unwrap()
        .retain(|p| p["id"] != "Ka");
    model["individual_parameters"]
        .as_array_mut()
        .unwrap()
        .retain(|p| p["id"] != "Ka_i");
    let block = &mut model["random_effects"][0];
    block["effects"].as_array_mut().unwrap().pop();
    let covariance = block["covariance"].as_array_mut().unwrap();
    covariance.pop();
    for row in covariance {
        row.as_array_mut().unwrap().pop();
    }
    document
}

fn record(row: usize, time: f64, event: EventKind) -> EventRecord {
    EventRecord {
        endpoint: None,
        subject: SubjectId("s1".into()),
        time,
        order: None,
        source_row: row,
        event,
    }
}

fn dose(
    row: usize,
    time: f64,
    administration: DoseAdministration,
    rate: Option<f64>,
) -> EventRecord {
    record(
        row,
        time,
        EventKind::Dose {
            administration,
            amount: Some(100.0),
            rate,
            duration: None,
            lag: None,
            bioavailability: None,
            tags: Default::default(),
        },
    )
}

fn observations(first_row: usize, times: &[f64]) -> Vec<EventRecord> {
    times
        .iter()
        .enumerate()
        .map(|(i, time)| record(first_row + i, *time, EventKind::Observation { value: 1.0 }))
        .collect()
}

fn subject(records: Vec<EventRecord>) -> SubjectEvents {
    compile_events(&records).unwrap().subjects.remove(0)
}

const TIMES: [f64; 5] = [0.5, 2.0, 6.0, 12.0, 30.0];
const ETA: [f64; 3] = [0.13, -0.07, 0.21];

fn solver() -> GenericOdeSolverPolicy {
    GenericOdeSolverPolicy::default()
}

fn iv_only() -> SubjectEvents {
    let mut records = vec![dose(0, 0.0, DoseAdministration::Iv, None)];
    records.extend(observations(1, &TIMES));
    subject(records)
}

fn oral_only() -> SubjectEvents {
    let mut records = vec![dose(0, 0.0, DoseAdministration::Extravascular, None)];
    records.extend(observations(1, &TIMES));
    subject(records)
}

#[test]
fn an_iv_only_design_equals_the_legacy_iv_declaration_and_leaves_ka_exactly_uninformed() {
    // Wrong implementation caught: the IV dose lands in the depot, or the depot leaks into the
    // central compartment through Ka.
    let multi = plan_of(&fixture("one_compartment_multi_route.model.json"));
    let legacy = plan_of(&legacy_iv());
    let subject = iv_only();
    let eta_legacy = [ETA[0], ETA[1]];
    let want =
        simulate_subject_with_sensitivities(&legacy, &subject, &eta_legacy, solver()).unwrap();
    let got = simulate_subject_with_sensitivities(&multi, &subject, &ETA, solver()).unwrap();
    assert_eq!(want.len(), got.len());
    for (want, got) in want.iter().zip(&got) {
        assert_eq!(want.prediction.prediction, got.prediction.prediction);
        assert_eq!(want.eta_derivatives[..2], got.eta_derivatives[..2]);
        // The Ka coordinate of an intravenous-only design is exactly uninformed.
        assert_eq!(got.eta_derivatives[2], 0.0);
        // Fixed-effect log-derivatives: CL and V agree; Ka (index 2) is exactly zero.
        assert_eq!(
            want.fixed_log_derivatives[..2],
            got.fixed_log_derivatives[..2]
        );
        assert_eq!(got.fixed_log_derivatives[2], 0.0);
    }
}

#[test]
fn an_oral_only_design_equals_the_legacy_oral_declaration() {
    // Wrong implementation caught: the oral dose lands in central, or Ka is read from the wrong
    // parameter.
    let multi = plan_of(&fixture("one_compartment_multi_route.model.json"));
    let legacy = plan_of(&fixture("one_compartment_oral.model.json"));
    let subject = oral_only();
    let want = simulate_subject_with_second_order_sensitivities(&legacy, &subject, &ETA, solver())
        .unwrap();
    let got =
        simulate_subject_with_second_order_sensitivities(&multi, &subject, &ETA, solver()).unwrap();
    for (want, got) in want.iter().zip(&got) {
        assert_eq!(want.prediction.prediction, got.prediction.prediction);
        assert_eq!(want.eta_gradient, got.eta_gradient);
        assert_eq!(want.eta_hessian, got.eta_hessian);
    }
}

#[test]
fn a_crossover_subject_is_the_superposition_of_its_two_single_route_predictions() {
    // Wrong implementation caught: a dose of one route changing the state the other route reads
    // (for example resetting the depot on an IV dose), or the second dose replacing the first.
    let multi = plan_of(&fixture("one_compartment_multi_route.model.json"));
    let mut records = vec![dose(0, 0.0, DoseAdministration::Iv, None)];
    records.push(dose(1, 8.0, DoseAdministration::Extravascular, None));
    records.push(dose(2, 16.0, DoseAdministration::Iv, Some(25.0)));
    // The finite IV dose is `amount 100 at rate 25`: it runs from t = 16 to t = 20.
    records.extend(observations(3, &[1.0, 7.9, 9.0, 12.0, 17.0, 22.0, 30.0]));
    let mixed = subject(records);
    let alone = |keep: &dyn Fn(usize) -> bool| {
        let mut records = vec![
            dose(0, 0.0, DoseAdministration::Iv, None),
            dose(1, 8.0, DoseAdministration::Extravascular, None),
            dose(2, 16.0, DoseAdministration::Iv, Some(25.0)),
        ];
        let mut index = 0;
        records.retain(|_| {
            index += 1;
            keep(index - 1)
        });
        records.extend(observations(3, &[1.0, 7.9, 9.0, 12.0, 17.0, 22.0, 30.0]));
        simulate_subject(&multi, &subject(records), &ETA, solver()).unwrap()
    };
    let all = simulate_subject(&multi, &mixed, &ETA, solver()).unwrap();
    let iv_part = alone(&|i| i != 1);
    let oral_part = alone(&|i| i == 1);
    assert_eq!(all.len(), 7);
    for ((all, iv), oral) in all.iter().zip(&iv_part).zip(&oral_part) {
        let sum = iv.prediction + oral.prediction;
        assert!(
            (all.prediction - sum).abs() < 1e-12,
            "t = {}: {} vs {}",
            all.time,
            all.prediction,
            sum
        );
    }
    // The oral dose at t = 8 must matter (a model that dropped it would pass the sum check only
    // if oral_part were also zero).
    assert!(oral_part.iter().any(|p| p.prediction > 0.1));
}

fn run(routes: Value, subject: &SubjectEvents) -> Result<(), MantraError> {
    let plan = plan_of(&with_routes(routes));
    simulate_subject(&plan, subject, &ETA, solver()).map(|_| ())
}

#[test]
fn a_route_the_component_does_not_declare_is_an_explicit_error_never_a_coercion() {
    // Wrong implementation caught: a dose of an undeclared route silently applied to the nearest
    // declared one.
    let iv_declared = json!({"iv": {}, "extravascular": {"absorption_rate": "Ka_i"}});
    let iv_only_routes = json!({"iv": {}});
    let oral_only_routes = json!({"extravascular": {"absorption_rate": "Ka_i"}});
    // Declared routes accept their own doses.
    run(iv_declared.clone(), &iv_only()).unwrap();
    run(iv_declared.clone(), &oral_only()).unwrap();
    run(iv_only_routes.clone(), &iv_only()).unwrap();
    run(oral_only_routes.clone(), &oral_only()).unwrap();
    // Undeclared routes are rejected, naming what is accepted.
    let error = run(iv_only_routes, &oral_only()).unwrap_err().to_string();
    assert!(
        error.contains("extravascular instantaneous dose event"),
        "{error}"
    );
    assert!(error.contains("accepts: intravenous bolus, intravenous finite-duration"));
    let error = run(oral_only_routes, &iv_only()).unwrap_err().to_string();
    assert!(error.contains("intravenous bolus dose event"), "{error}");
    assert!(error.contains("accepts: extravascular instantaneous"));
    // A finite-duration extravascular dose has no kernel and stays an error even when declared.
    let finite = {
        let mut records = vec![dose(0, 0.0, DoseAdministration::Extravascular, Some(50.0))];
        records.extend(observations(1, &[3.0]));
        subject(records)
    };
    let error = run(iv_declared, &finite).unwrap_err().to_string();
    assert!(
        error.contains("extravascular finite-duration dose event"),
        "{error}"
    );
    assert!(error.contains("zero-order absorption kernel"), "{error}");
}

#[test]
fn a_declared_iv_route_accepts_a_finite_duration_dose_the_legacy_bolus_declaration_rejects() {
    // The declared `iv` route is the event-axis route: bolus and finite-duration IV doses.
    let records = |administration| {
        let mut records = vec![dose(0, 0.0, administration, Some(50.0))];
        records.extend(observations(1, &[1.0, 3.0]));
        subject(records)
    };
    let routed = plan_of(&with_routes(json!({"iv": {}})));
    assert!(simulate_subject(&routed, &records(DoseAdministration::Iv), &ETA, solver()).is_ok());
    let legacy = plan_of(&legacy_iv());
    let error = simulate_subject(
        &legacy,
        &records(DoseAdministration::Iv),
        &[ETA[0], ETA[1]],
        solver(),
    )
    .unwrap_err()
    .to_string();
    assert!(
        error.contains("intravenous finite-duration dose event"),
        "{error}"
    );
}

fn compile_error(mutate: impl FnOnce(&mut Value)) -> String {
    let mut document = fixture("one_compartment_multi_route.model.json");
    mutate(&mut document["scientific_model"]["components"][0]);
    load_model_package(&serde_json::to_vec(&document).unwrap())
        .and_then(|loaded| loaded.package.compile())
        .unwrap_err()
        .to_string()
}

#[test]
fn the_single_route_fields_and_the_route_set_are_mutually_exclusive() {
    let error = compile_error(|c| c["administration"] = json!("iv_bolus"));
    assert!(
        error.contains("declares both `administration` and `routes`"),
        "{error}"
    );
    let error = compile_error(|c| {
        c.as_object_mut().unwrap().remove("routes");
    });
    assert!(
        error.contains("must declare `administration` or `routes`"),
        "{error}"
    );
    let error = compile_error(|c| c["routes"] = json!({}));
    assert!(error.contains("must declare at least one route"), "{error}");
    let error = compile_error(|c| c["absorption_rate"] = json!("Ka_i"));
    assert!(
        error.contains("remove the top-level `absorption_rate`"),
        "{error}"
    );
    // An unresolved absorption-rate parameter inside the route is still caught.
    let error = compile_error(|c| {
        c["routes"] = json!({"extravascular": {"absorption_rate": "missing_i"}});
    });
    assert!(
        error.contains("unresolved individual parameter missing_i"),
        "{error}"
    );
}

#[test]
fn the_depot_compartment_exists_exactly_when_an_extravascular_route_is_declared() {
    let names = |routes: Value| plan_of(&with_routes(routes)).kernel.compartment_names();
    assert_eq!(
        names(json!({"iv": {}, "extravascular": {"absorption_rate": "Ka_i"}})),
        ["central", "depot"]
    );
    assert_eq!(
        names(json!({"extravascular": {"absorption_rate": "Ka_i"}})),
        ["central", "depot"]
    );
    assert_eq!(names(json!({"iv": {}})), ["central"]);
}

#[test]
fn a_single_route_document_still_serializes_without_a_routes_key() {
    // Hash stability: an omitted-when-empty `routes` leaves the canonical form of every legacy
    // document untouched (the committed semantic-hash golden pins the hashes themselves).
    let loaded = load_model_package(
        &std::fs::read(
            std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"))
                .join("../../fixtures/one_compartment_oral.model.json"),
        )
        .unwrap(),
    )
    .unwrap();
    let text = serde_json::to_string(&loaded.package).unwrap();
    assert!(!text.contains("routes"), "{text}");
}

#[test]
fn an_older_schema_version_cannot_carry_a_route_set() {
    let mut document = fixture("one_compartment_multi_route.model.json");
    document["schema_version"] = json!("mantra.model-package/v1alpha4");
    let error = load_model_package(&serde_json::to_vec(&document).unwrap())
        .map(|_| ())
        .unwrap_err()
        .to_string();
    assert!(error.contains("cannot declare a dose-route set"), "{error}");
}
