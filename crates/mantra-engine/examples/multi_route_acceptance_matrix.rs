//! Issue #259 evidence: which dose shapes every kernel accepts, for every legacy single-route
//! declaration and every route-set declaration, measured by running a one-dose subject through
//! `simulate_subject`. Writes `validation/multi_route/reports/acceptance_matrix.json`; the table
//! and figure are regenerated from it by `validation/scripts/plot_multi_route.py`.

use mantra_data::{compile_events, DoseAdministration, EventKind, EventRecord, SubjectEvents};
use mantra_engine::simulate_subject;
use mantra_model::{load_model_package, GenericOdeSolverPolicy};
use mantra_types::SubjectId;
use serde_json::{json, Value};

fn fixture(name: &str) -> Value {
    serde_json::from_slice(&std::fs::read(format!("fixtures/{name}.model.json")).unwrap()).unwrap()
}

fn record(row: usize, time: f64, event: EventKind) -> EventRecord {
    EventRecord {
        record_values: Default::default(),
        nominal_time: None,
        endpoint: None,
        subject: SubjectId("s".into()),
        time,
        order: None,
        source_row: row,
        event,
    }
}

fn subject(route: DoseAdministration, finite: bool) -> SubjectEvents {
    compile_events(&[
        record(
            0,
            0.0,
            EventKind::Dose {
                administration: route,
                amount: Some(100.0),
                rate: None,
                duration: finite.then_some(2.0),
                lag: None,
                bioavailability: None,
                tags: Default::default(),
            },
        ),
        record(1, 3.7, EventKind::Observation { value: 1.0 }),
    ])
    .unwrap()
    .subjects
    .remove(0)
}

fn with_component(name: &str, edit: impl Fn(&mut Value)) -> Value {
    let mut document = fixture(name);
    edit(&mut document["scientific_model"]["components"][0]);
    document
}

fn one_compartment(administration: &str) -> Value {
    with_component("one_compartment_oral", |c| {
        c["administration"] = json!(administration);
        c["absorption_rate"] = Value::Null;
    })
}

fn main() {
    // `(kernel, declaration, document)`.
    let mut cases: Vec<(&str, &str, Value)> = vec![
        (
            "one_compartment_linear",
            "administration: extravascular_first_order",
            fixture("one_compartment_oral"),
        ),
        (
            "one_compartment_linear",
            "administration: iv_bolus",
            one_compartment("iv_bolus"),
        ),
        (
            "one_compartment_linear",
            "administration: infusion",
            one_compartment("infusion"),
        ),
        (
            "one_compartment_linear",
            "routes: {iv, extravascular}",
            fixture("one_compartment_multi_route"),
        ),
        (
            "one_compartment_linear",
            "routes: {iv}",
            with_component("one_compartment_multi_route", |c| {
                c["routes"] = json!({"iv": {}});
            }),
        ),
        (
            "one_compartment_linear",
            "routes: {extravascular}",
            with_component("one_compartment_multi_route", |c| {
                c["routes"] = json!({"extravascular": {"absorption_rate": "Ka_i"}});
            }),
        ),
        (
            "mammillary_linear",
            "dosing: direct iv_bolus",
            fixture("mammillary_two_compartment"),
        ),
        (
            "mammillary_linear",
            "dosing: direct infusion",
            fixture("mammillary_three_compartment"),
        ),
        (
            "mammillary_linear",
            "dosing: depot (bolus)",
            fixture("mammillary_four_compartment_extravascular"),
        ),
        (
            "mammillary_linear",
            "dosing: depot (zero-order + bolus)",
            fixture("mammillary_dual_absorption"),
        ),
        (
            "mammillary_linear",
            "dosing: absorption (k0ka)",
            fixture("mammillary_k0ka"),
        ),
        (
            "mammillary_linear",
            "dosing: routes {iv, depot}",
            fixture("mammillary_multi_route_depot"),
        ),
        (
            "mammillary_linear",
            "dosing: routes {iv, absorption}",
            fixture("mammillary_multi_route_absorption"),
        ),
        (
            "mammillary_linear",
            "dosing: complex (transit + released depot)",
            fixture("mammillary_complex_transit_late_depot"),
        ),
        (
            "mammillary_linear",
            "dosing: routes {iv, complex}",
            fixture("mammillary_complex_routes_iv"),
        ),
        (
            "transit_absorption_linear",
            "legacy (no routes)",
            fixture("one_compartment_transit_fixed_n"),
        ),
        (
            "transit_absorption_linear",
            "routes: {iv}",
            fixture("one_compartment_transit_multi_route"),
        ),
        (
            "transit_absorption_linear",
            "routes: {}",
            with_component("one_compartment_transit_multi_route", |c| {
                c["routes"] = json!({});
            }),
        ),
        (
            "generic_ode",
            "dosing: direct",
            fixture("two_compartment_iv_bolus"),
        ),
        (
            "generic_ode",
            "dosing: transit",
            fixture("generic_ode_transit_fixed_n"),
        ),
        (
            "generic_ode",
            "dosing: routes {iv, direct}",
            fixture("generic_ode_multi_route"),
        ),
        (
            "generic_ode",
            "dosing: routes {iv, transit}",
            fixture("generic_ode_multi_route_transit"),
        ),
        (
            "matrix_exponential",
            "dose_compartment",
            fixture("two_compartment_matrix_exponential"),
        ),
        (
            "matrix_exponential",
            "routes: {iv, extravascular}",
            fixture("parent_metabolite_multi_route"),
        ),
        (
            "one_compartment_michaelis_menten",
            "(bolus-only kernel)",
            fixture("one_compartment_michaelis_menten_multi_dose"),
        ),
        (
            "one_compartment_zero_order_elimination",
            "(bolus-only kernel)",
            fixture("one_compartment_zero_order_elimination_multi_dose"),
        ),
    ];
    let shapes = [
        ("iv_bolus", DoseAdministration::Iv, false),
        ("iv_finite", DoseAdministration::Iv, true),
        (
            "extravascular_instantaneous",
            DoseAdministration::Extravascular,
            false,
        ),
        (
            "extravascular_finite",
            DoseAdministration::Extravascular,
            true,
        ),
    ];
    let mut rows = Vec::new();
    for (kernel, declaration, document) in cases.drain(..) {
        let plan = load_model_package(&serde_json::to_vec(&document).unwrap())
            .unwrap()
            .package
            .compile()
            .unwrap();
        let eta = vec![0.0; plan.eta_dimension()];
        let mut outcome = serde_json::Map::new();
        for (name, route, finite) in &shapes {
            let result = simulate_subject(
                &plan,
                &subject(*route, *finite),
                &eta,
                GenericOdeSolverPolicy::default(),
            );
            outcome.insert((*name).into(), json!(result.is_ok()));
        }
        rows.push(json!({"kernel": kernel, "declaration": declaration,
                         "route_set": declaration.starts_with("routes") || declaration.contains("routes {"),
                         "accepts": outcome}));
    }
    let report = json!({"issue": 259, "shapes": shapes.iter().map(|s| s.0).collect::<Vec<_>>(),
                        "rows": rows});
    let path = "validation/multi_route/reports/acceptance_matrix.json";
    std::fs::create_dir_all("validation/multi_route/reports").unwrap();
    std::fs::write(path, serde_json::to_string_pretty(&report).unwrap() + "\n").unwrap();
    println!("wrote {path}");
}
