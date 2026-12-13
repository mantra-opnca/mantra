//! A `mammillary_linear` component with `dosing: {mode: "routes"}` (issue #259, stage 3).
//!
//! One model must give, for an intravenous-only design, exactly what central-direct dosing gives,
//! for an extravascular-only design exactly what the legacy `depot`/`absorption` mode gives, and
//! for a crossover subject the superposition of the two. The legacy modes are the oracle: they
//! share no code path with the route set beyond the kernel arithmetic. A route that is not
//! declared stays an explicit error.

use mantra_data::{compile_events, DoseAdministration, EventKind, EventRecord, SubjectEvents};
use mantra_engine::{simulate_subject, simulate_subject_with_sensitivities};
use mantra_model::{load_model_package, ExecutableModelPlan, GenericOdeSolverPolicy};
use mantra_types::SubjectId;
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

fn solver() -> GenericOdeSolverPolicy {
    GenericOdeSolverPolicy::default()
}

fn record(row: usize, time: f64, event: EventKind) -> EventRecord {
    EventRecord {
        record_values: Default::default(),
        nominal_time: None,
        endpoint: None,
        subject: SubjectId("s1".into()),
        time,
        order: matches!(event, EventKind::Dose { .. }).then_some(0),
        source_row: row,
        event,
    }
}

fn dose(
    row: usize,
    time: f64,
    administration: DoseAdministration,
    rate: Option<f64>,
    bioavailability: Option<f64>,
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
            bioavailability,
            tags: Default::default(),
        },
    )
}

const TIMES: [f64; 6] = [0.5, 2.0, 7.0, 9.0, 14.0, 30.0];

fn observations(first_row: usize) -> Vec<EventRecord> {
    TIMES
        .iter()
        .enumerate()
        .map(|(i, t)| record(first_row + i, *t, EventKind::Observation { value: 1.0 }))
        .collect()
}

/// The doses of a design, each `(row, time, route, finite rate)`, followed by the observations.
fn design(doses: &[(usize, f64, DoseAdministration, Option<f64>)]) -> SubjectEvents {
    let mut records: Vec<EventRecord> = doses
        .iter()
        .map(|&(row, time, route, rate)| dose(row, time, route, rate, None))
        .collect();
    records.extend(observations(doses.len() + 10));
    compile_events(&records).unwrap().subjects.remove(0)
}

use DoseAdministration::{Extravascular as Ev, Iv};

fn predictions(plan: &ExecutableModelPlan, subject: &SubjectEvents, eta: &[f64]) -> Vec<f64> {
    simulate_subject(plan, subject, eta, solver())
        .unwrap()
        .iter()
        .map(|p| p.prediction)
        .collect()
}

/// The two-compartment disposition with a legacy `Direct` intravenous-bolus declaration.
fn legacy_direct(route: &str) -> Value {
    let mut document = fixture("mammillary_multi_route_absorption.model.json");
    let model = &mut document["scientific_model"];
    model["components"][0]["dosing"] = json!({"mode": "direct", "route": route});
    model["parameters"]
        .as_array_mut()
        .unwrap()
        .retain(|p| p["id"] != "Ka");
    model["individual_parameters"]
        .as_array_mut()
        .unwrap()
        .retain(|p| p["id"] != "Ka_i");
    document
}

/// The same disposition with the legacy `absorption` mode.
fn legacy_absorption() -> Value {
    let mut document = fixture("mammillary_multi_route_absorption.model.json");
    let model = &mut document["scientific_model"]["components"][0]["dosing"];
    let handler = model["extravascular"]["model"].clone();
    *model = json!({"mode": "absorption", "model": handler});
    document
}

#[test]
fn absorption_route_with_iv_matches_the_legacy_modes_and_superposes() {
    // Wrong implementation caught: an IV dose absorbed through the absorption history (it would
    // inherit lag and bioavailability), or an IV dose that disturbs the history of the oral dose.
    let routed = plan_of(&fixture("mammillary_multi_route_absorption.model.json"));
    let direct = plan_of(&legacy_direct("iv_bolus"));
    let absorption = plan_of(&legacy_absorption());
    let eta = [0.1];
    let iv_only = design(&[(0, 0.0, Iv, None)]);
    let oral_only = design(&[(0, 8.0, Ev, None)]);
    let mixed = design(&[(0, 0.0, Iv, None), (1, 8.0, Ev, None)]);
    assert_eq!(
        predictions(&routed, &iv_only, &eta),
        predictions(&direct, &iv_only, &eta)
    );
    assert_eq!(
        predictions(&routed, &oral_only, &eta),
        predictions(&absorption, &oral_only, &eta)
    );
    let sum: Vec<f64> = predictions(&direct, &iv_only, &eta)
        .iter()
        .zip(predictions(&absorption, &oral_only, &eta))
        .map(|(a, b)| a + b)
        .collect();
    for (got, want) in predictions(&routed, &mixed, &eta).iter().zip(sum) {
        assert!((got - want).abs() < 1e-12, "{got} vs {want}");
    }
    // The IV leg and the oral leg are both visible, and neither is the other.
    assert!(predictions(&absorption, &oral_only, &eta)
        .iter()
        .any(|v| *v > 0.1));
    // The first-order eta sensitivities of the routed model equal the legacy ones.
    let want = simulate_subject_with_sensitivities(&direct, &iv_only, &eta, solver()).unwrap();
    let got = simulate_subject_with_sensitivities(&routed, &iv_only, &eta, solver()).unwrap();
    for (want, got) in want.iter().zip(&got) {
        assert_eq!(want.eta_derivatives, got.eta_derivatives);
    }
}

#[test]
fn absorption_route_takes_a_finite_iv_dose_into_central_as_an_infusion() {
    // A finite-duration IV dose on the route set equals the legacy `direct` infusion mode.
    let routed = plan_of(&fixture("mammillary_multi_route_absorption.model.json"));
    let direct = plan_of(&legacy_direct("infusion"));
    let infusion = design(&[(0, 0.0, Iv, Some(25.0))]);
    assert_eq!(
        predictions(&routed, &infusion, &[0.1]),
        predictions(&direct, &infusion, &[0.1])
    );
}

/// The four-compartment depot fixture with its depot route replaced by the legacy `depot` mode
/// (the oracle for extravascular doses) and by `direct` (the oracle for IV doses).
fn depot_legacy() -> Value {
    let mut document = fixture("mammillary_multi_route_depot.model.json");
    let routes = document["scientific_model"]["components"][0]["dosing"].clone();
    document["scientific_model"]["components"][0]["dosing"] = json!({
        "mode": "depot", "depots": routes["extravascular"]["depots"].clone()});
    document
}

fn depot_direct() -> Value {
    let mut document = fixture("mammillary_multi_route_depot.model.json");
    let model = &mut document["scientific_model"];
    model["components"][0]["dosing"] = json!({"mode": "direct", "route": "iv_bolus"});
    model["parameters"]
        .as_array_mut()
        .unwrap()
        .retain(|p| p["id"] != "Ka");
    model["individual_parameters"]
        .as_array_mut()
        .unwrap()
        .retain(|p| p["id"] != "Ka_i");
    document
}

#[test]
fn depot_route_with_iv_matches_the_legacy_modes_and_superposes() {
    // Wrong implementation caught: an IV bolus rejected because the model declares depots (the
    // legacy behaviour), an IV bolus placed into the depot, or a depot that swallows central.
    let routed = plan_of(&fixture("mammillary_multi_route_depot.model.json"));
    let depot = plan_of(&depot_legacy());
    let direct = plan_of(&depot_direct());
    let eta = [0.08];
    let iv_only = design(&[(0, 0.0, Iv, None)]);
    let oral_only = design(&[(0, 8.0, Ev, None)]);
    let mixed = design(&[(0, 0.0, Iv, None), (1, 8.0, Ev, None)]);
    assert_eq!(
        predictions(&routed, &iv_only, &eta),
        predictions(&direct, &iv_only, &eta)
    );
    assert_eq!(
        predictions(&routed, &oral_only, &eta),
        predictions(&depot, &oral_only, &eta)
    );
    let sum: Vec<f64> = predictions(&direct, &iv_only, &eta)
        .iter()
        .zip(predictions(&depot, &oral_only, &eta))
        .map(|(a, b)| a + b)
        .collect();
    for (got, want) in predictions(&routed, &mixed, &eta).iter().zip(sum) {
        assert!((got - want).abs() < 1e-12, "{got} vs {want}");
    }
    // Finite IV dose: zero-order central input, as the legacy infusion mode.
    let direct_infusion = {
        let mut document = depot_direct();
        document["scientific_model"]["components"][0]["dosing"] =
            json!({"mode": "direct", "route": "infusion"});
        plan_of(&document)
    };
    let infusion = design(&[(0, 0.0, Iv, Some(25.0))]);
    assert_eq!(
        predictions(&routed, &infusion, &eta),
        predictions(&direct_infusion, &infusion, &eta)
    );
}

#[test]
fn an_undeclared_route_or_shape_is_an_explicit_error() {
    let with = |dosing: Value| {
        let mut document = fixture("mammillary_multi_route_depot.model.json");
        document["scientific_model"]["components"][0]["dosing"] = dosing;
        plan_of(&document)
    };
    let depots = json!([{"rate_constant": "Ka_i", "dosing": "bolus", "dose_fraction": null}]);
    let oral_only = with(json!({"mode": "routes",
        "extravascular": {"kind": "depot", "depots": depots.clone()}}));
    let error = simulate_subject(&oral_only, &design(&[(0, 0.0, Iv, None)]), &[0.0], solver())
        .unwrap_err()
        .to_string();
    assert!(error.contains("intravenous bolus dose event"), "{error}");
    assert!(
        error.contains("accepts: extravascular instantaneous"),
        "{error}"
    );
    // A bolus-only depot declares no finite extravascular shape, even next to an iv route.
    let both = with(json!({"mode": "routes", "iv": {},
        "extravascular": {"kind": "depot", "depots": depots}}));
    let error = simulate_subject(
        &both,
        &design(&[(0, 0.0, Ev, Some(10.0))]),
        &[0.0],
        solver(),
    )
    .unwrap_err()
    .to_string();
    assert!(
        error.contains("extravascular finite-duration dose event"),
        "{error}"
    );
    // An iv-only route set rejects an extravascular dose.
    let iv_only = with(json!({"mode": "routes", "iv": {}}));
    let error = simulate_subject(&iv_only, &design(&[(0, 0.0, Ev, None)]), &[0.0], solver())
        .unwrap_err()
        .to_string();
    assert!(
        error.contains("extravascular instantaneous dose event"),
        "{error}"
    );
}

#[test]
fn route_set_compile_errors_and_layout() {
    let compile = |dosing: Value| {
        let mut document = fixture("mammillary_multi_route_depot.model.json");
        document["scientific_model"]["components"][0]["dosing"] = dosing;
        load_model_package(&serde_json::to_vec(&document).unwrap())
            .and_then(|loaded| loaded.package.compile())
    };
    let error = compile(json!({"mode": "routes"}))
        .map(|_| ())
        .unwrap_err()
        .to_string();
    assert!(error.contains("must declare at least one route"), "{error}");
    let error = compile(json!({"mode": "routes", "extravascular":
        {"kind": "depot", "depots": []}}))
    .map(|_| ())
    .unwrap_err()
    .to_string();
    assert!(error.contains("at least one depot"), "{error}");
    // Compartment layout agrees between the declaration and the compiled kernel.
    let plan = compile(json!({"mode": "routes", "iv": {}, "extravascular":
        {"kind": "depot", "depots": [
            {"rate_constant": "Ka_i", "dosing": "bolus", "dose_fraction": null}]}}))
    .unwrap();
    let declared = load_model_package(
        &serde_json::to_vec(&fixture("mammillary_multi_route_depot.model.json")).unwrap(),
    )
    .unwrap()
    .package
    .scientific_model
    .components[0]
        .declared_compartment_names();
    assert_eq!(plan.kernel.compartment_names(), declared);
    assert!(declared.contains(&"depot_1".to_string()), "{declared:?}");
    // Older schema versions cannot carry a route set.
    let mut document = fixture("mammillary_multi_route_depot.model.json");
    document["schema_version"] = json!("mantra.model-package/v1alpha4");
    let error = load_model_package(&serde_json::to_vec(&document).unwrap())
        .map(|_| ())
        .unwrap_err()
        .to_string();
    assert!(error.contains("cannot declare a dose-route set"), "{error}");
}

#[test]
fn route_scoped_bioavailability_on_the_depot_route_scales_only_extravascular_doses() {
    // Wrong implementation caught: the route's source applied to the IV dose too.
    let mut document = fixture("mammillary_multi_route_depot.model.json");
    document["scientific_model"]["components"][0]["dosing"]["extravascular"]["dose_values"] =
        json!({"bioavailability": {"source": "literal", "value": 0.6}});
    let scaled = plan_of(&document);
    let plain = plan_of(&fixture("mammillary_multi_route_depot.model.json"));
    let eta = [0.08];
    let iv_only = design(&[(0, 0.0, Iv, None)]);
    let oral_only = design(&[(0, 8.0, Ev, None)]);
    assert_eq!(
        predictions(&scaled, &iv_only, &eta),
        predictions(&plain, &iv_only, &eta)
    );
    for (got, plain) in predictions(&scaled, &oral_only, &eta)
        .iter()
        .zip(predictions(&plain, &oral_only, &eta))
    {
        assert!(
            (got - 0.6 * plain).abs() < 1e-12,
            "{got} vs {}",
            0.6 * plain
        );
    }
    // An absorption submodel owns its slots for extravascular doses, but an IV route may still
    // source its own.
    let mut document = fixture("mammillary_multi_route_absorption.model.json");
    document["scientific_model"]["components"][0]["dosing"]["iv"] =
        json!({"dose_values": {"bioavailability": {"source": "literal", "value": 0.5}}});
    let iv_scaled = plan_of(&document);
    let absorption = plan_of(&fixture("mammillary_multi_route_absorption.model.json"));
    let iv_leg = design(&[(0, 0.0, Iv, None)]);
    for (got, plain) in predictions(&iv_scaled, &iv_leg, &[0.1])
        .iter()
        .zip(predictions(&absorption, &iv_leg, &[0.1]))
    {
        assert!(
            (got - 0.5 * plain).abs() < 1e-12,
            "{got} vs {}",
            0.5 * plain
        );
    }
}
