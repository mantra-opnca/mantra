//! Complex administration on `mammillary_linear` (issue #171): depots and a closed-form
//! absorption submodel sharing each dose, a depot's zero-order `release`, and the Savic transit
//! submodel executed by the mammillary kernel.
//!
//! The oracles here are other declarations the engine already validates: a transit submodel must
//! give what `transit_absorption_linear` gives, a release what a zero-order depot fed by the
//! equivalent lagged finite dose gives, and a complex dose the superposition of its shares run
//! one mechanism at a time. Derivatives are held to central differences at first and second
//! order. The independent closed-form/ODE oracle lives in `validation/mammillary/`.

use mantra_data::{compile_events, DoseAdministration, EventKind, EventRecord, SubjectEvents};
use mantra_engine::{
    simulate_subject, simulate_subject_with_second_order_sensitivities,
    simulate_subject_with_sensitivities,
};
use mantra_model::{
    load_model_package, CompiledMammillaryBackend, ExecutableModelPlan, GenericOdeSolverPolicy,
};
use mantra_types::SubjectId;
use serde_json::{json, Value};

fn fixture(name: &str) -> Value {
    let path = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../fixtures")
        .join(name);
    serde_json::from_slice(&std::fs::read(path).unwrap()).unwrap()
}

fn compile(document: &Value) -> mantra_types::Result<ExecutableModelPlan> {
    load_model_package(&serde_json::to_vec(document).unwrap())?
        .package
        .compile()
}

fn plan_of(document: &Value) -> ExecutableModelPlan {
    compile(document).unwrap()
}

fn complex() -> Value {
    fixture("mammillary_complex_transit_late_depot.model.json")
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

#[derive(Clone, Copy)]
struct Dose {
    time: f64,
    route: DoseAdministration,
    amount: f64,
    lag: Option<f64>,
    duration: Option<f64>,
}

fn oral(time: f64, amount: f64) -> Dose {
    Dose {
        time,
        route: DoseAdministration::Extravascular,
        amount,
        lag: None,
        duration: None,
    }
}

/// Observation times before, inside and after the late depot's release windows ([4, 7] after a
/// dose at 0 and [16, 19] after one at 12), and across doses.
const TIMES: [f64; 14] = [
    0.3, 1.0, 2.0, 3.5, 4.0, 5.2, 7.0, 8.5, 11.9, 13.0, 16.5, 18.0, 21.0, 30.0,
];

fn design(doses: &[Dose]) -> SubjectEvents {
    let mut records: Vec<EventRecord> = doses
        .iter()
        .enumerate()
        .map(|(row, dose)| {
            record(
                row,
                dose.time,
                EventKind::Dose {
                    administration: dose.route,
                    amount: Some(dose.amount),
                    rate: None,
                    duration: dose.duration,
                    lag: dose.lag,
                    bioavailability: None,
                    tags: Default::default(),
                },
            )
        })
        .collect();
    records.extend(
        TIMES
            .iter()
            .enumerate()
            .map(|(i, t)| record(100 + i, *t, EventKind::Observation { value: 1.0 })),
    );
    compile_events(&records).unwrap().subjects.remove(0)
}

fn predictions(plan: &ExecutableModelPlan, subject: &SubjectEvents, eta: &[f64]) -> Vec<f64> {
    simulate_subject(plan, subject, eta, solver())
        .unwrap()
        .iter()
        .map(|p| p.prediction)
        .collect()
}

fn assert_close(got: &[f64], want: &[f64], tolerance: f64, what: &str) {
    assert_eq!(got.len(), want.len(), "{what}: record count");
    for (index, (g, w)) in got.iter().zip(want).enumerate() {
        assert!(
            (g - w).abs() <= tolerance * (1.0 + w.abs()),
            "{what}, record {index}: {g} vs {w}"
        );
    }
}

fn dosing_of(document: &mut Value) -> &mut Value {
    &mut document["scientific_model"]["components"][0]["dosing"]
}

fn individual(document: &mut Value, id: &str, value: f64) {
    let parameters = document["scientific_model"]["individual_parameters"]
        .as_array_mut()
        .unwrap();
    let parameter = parameters.iter_mut().find(|p| p["id"] == id).unwrap();
    parameter["expression"] = json!({"op": "constant", "value": value});
}

fn error_of(document: &Value) -> String {
    match compile(document) {
        Ok(_) => panic!("expected a compile error"),
        Err(error) => error.to_string(),
    }
}

/// The complex fixture's transit submodel alone, as `mode: absorption`.
fn transit_only() -> Value {
    let mut document = complex();
    let model = dosing_of(&mut document)["absorption"]["model"].clone();
    *dosing_of(&mut document) = json!({"mode": "absorption", "model": model});
    document
}

/// The complex fixture's late depot alone, as `mode: depot` with its release.
fn depot_only() -> Value {
    let mut document = complex();
    let mut depot = dosing_of(&mut document)["depots"][0].clone();
    depot["dose_fraction"] = Value::Null;
    *dosing_of(&mut document) = json!({"mode": "depot", "depots": [depot]});
    document
}

/// The same disposition and transit input as `transit_absorption_linear`.
fn transit_linear() -> Value {
    let mut document = complex();
    let component = &mut document["scientific_model"]["components"][0];
    *component = json!({
        "kind": "transit_absorption_linear",
        "id": "PK",
        "central_clearance": "CL_i",
        "central_volume": "V_i",
        "peripherals": [{"clearance": "Q_i", "volume": "VP_i"}],
        "absorption": {"model": "transit", "rate": "KTR_i", "n": "NTR_i"}
    });
    document
}

#[test]
fn a_transit_submodel_gives_what_transit_absorption_linear_gives_at_every_order() {
    // Wrong implementation caught: a transit input convolved with the wrong projector row or with
    // the eigenvalue's sign flipped, a lag or bioavailability dropped, a derivative lost through
    // the shape `n` (fitted here through NTR_i) or through the mode convolution.
    let mammillary = plan_of(&transit_only());
    let linear = plan_of(&transit_linear());
    let subject = design(&[
        oral(0.0, 100.0),
        Dose {
            lag: Some(0.7),
            ..oral(12.0, 60.0)
        },
    ]);
    let eta = [0.1, -0.05, 0.2];
    assert_close(
        &predictions(&mammillary, &subject, &eta),
        &predictions(&linear, &subject, &eta),
        1e-12,
        "predictions",
    );
    let got =
        simulate_subject_with_second_order_sensitivities(&mammillary, &subject, &eta, solver())
            .unwrap();
    let want = simulate_subject_with_second_order_sensitivities(&linear, &subject, &eta, solver())
        .unwrap();
    for (record, (g, w)) in got.iter().zip(&want).enumerate() {
        assert_close(
            &g.eta_gradient,
            &w.eta_gradient,
            1e-11,
            &format!("gradient {record}"),
        );
        for (row, (g, w)) in g.eta_hessian.iter().zip(&w.eta_hessian).enumerate() {
            assert_close(g, w, 1e-10, &format!("hessian {record} row {row}"));
        }
    }
}

#[test]
fn a_fixed_integer_transit_shape_matches_too() {
    // Wrong implementation caught: a fixed shape read as a parameter (or a parameter slot
    // consumed for it), which would shift every later value of the layout.
    let mut mammillary = transit_only();
    dosing_of(&mut mammillary)["model"]["n"] = json!(3.0);
    let mut linear = transit_linear();
    linear["scientific_model"]["components"][0]["absorption"]["n"] = json!(3.0);
    let subject = design(&[oral(0.0, 100.0)]);
    let eta = [0.1, -0.05, 0.2];
    assert_close(
        &predictions(&plan_of(&mammillary), &subject, &eta),
        &predictions(&plan_of(&linear), &subject, &eta),
        1e-12,
        "integer shape",
    );
}

#[test]
fn a_release_equals_a_zero_order_depot_fed_by_the_equivalent_lagged_finite_dose() {
    // Wrong implementation caught: a release that opens at the dose instead of after its lag,
    // closes at the wrong edge, enters at the wrong rate, or bypasses the depot (straight into
    // central). The oracle is the legacy zero-order depot, fed by a finite-duration record with
    // the same lag and duration.
    let mut released = depot_only();
    let depot = &mut dosing_of(&mut released)["depots"][0];
    depot["release"] = json!({
        "duration": {"source": "literal", "value": 3.0},
        "lag": {"source": "literal", "value": 4.0}
    });
    let mut zero_order = depot_only();
    let depot = &mut dosing_of(&mut zero_order)["depots"][0];
    depot["dosing"] = json!("zero_order");
    depot.as_object_mut().unwrap().remove("release");
    let eta = [0.1, -0.05, 0.0];
    let instantaneous = design(&[oral(0.0, 100.0), oral(12.0, 50.0)]);
    let finite = design(&[
        Dose {
            lag: Some(4.0),
            duration: Some(3.0),
            ..oral(0.0, 100.0)
        },
        Dose {
            lag: Some(4.0),
            duration: Some(3.0),
            ..oral(12.0, 50.0)
        },
    ]);
    assert_close(
        &predictions(&plan_of(&released), &instantaneous, &eta),
        &predictions(&plan_of(&zero_order), &finite, &eta),
        1e-13,
        "release vs zero-order depot",
    );
}

#[test]
fn a_complex_dose_is_the_superposition_of_its_shares() {
    // Wrong implementation caught: a share given the whole dose (no split), the submodel's share
    // given the depot's fraction, a split applied twice, or an interaction between the two
    // mechanisms (they meet only in the disposition, which is linear).
    let plan = plan_of(&complex());
    let late = 0.3;
    let doses = |scale: f64| [oral(0.0, 100.0 * scale), oral(12.0, 80.0 * scale)];
    let eta = [0.1, -0.05, 0.2];
    let whole = predictions(&plan, &design(&doses(1.0)), &eta);
    let transit = predictions(&plan_of(&transit_only()), &design(&doses(1.0 - late)), &eta);
    let depot = predictions(&plan_of(&depot_only()), &design(&doses(late)), &eta);
    let sum: Vec<f64> = transit.iter().zip(&depot).map(|(a, b)| a + b).collect();
    assert_close(&whole, &sum, 1e-13, "superposition");
    // Both shares are visible: neither mechanism alone reproduces the whole.
    assert!(whole
        .iter()
        .zip(&transit)
        .any(|(w, t)| (w - t).abs() > 1e-3));
    assert!(whole.iter().zip(&depot).any(|(w, d)| (w - d).abs() > 1e-3));
}

/// The complex fixture with a random effect on every individual parameter, so the eta
/// derivatives reach every kinetic and timing quantity (transit rate and shape, late-depot rate,
/// fraction, release duration and lag, and the disposition).
fn every_parameter_random() -> (Value, Vec<f64>) {
    let mut document = complex();
    let model = &mut document["scientific_model"];
    let ids = [
        "CL", "V", "Q", "VP", "KTR", "NTR", "KA_LATE", "F_LATE", "D_LATE", "LAG_LATE",
    ];
    let effects: Vec<String> = ids.iter().map(|id| format!("ETA_{id}")).collect();
    let size = ids.len();
    let covariance: Vec<Vec<f64>> = (0..size)
        .map(|i| (0..size).map(|j| if i == j { 0.04 } else { 0.0 }).collect())
        .collect();
    model["random_effects"] = json!([{"id": "IIV", "effects": effects, "covariance": covariance}]);
    for parameter in model["individual_parameters"].as_array_mut().unwrap() {
        let id = parameter["id"]
            .as_str()
            .unwrap()
            .trim_end_matches("_i")
            .to_string();
        let lognormal = |id: &str| {
            json!({"op": "multiply", "args": [
                {"op": "fixed", "id": id},
                {"op": "exp", "arg": {"op": "random_effect", "id": format!("ETA_{id}")}}
            ]})
        };
        parameter["expression"] = match id.as_str() {
            "F_TRANSIT" => json!({"op": "subtract", "left": {"op": "constant", "value": 1.0},
                                  "right": lognormal("F_LATE")}),
            other => lognormal(other),
        };
    }
    let eta = vec![
        0.05, -0.04, 0.03, 0.02, -0.06, 0.04, 0.05, -0.03, 0.06, -0.02,
    ];
    (document, eta)
}

#[test]
fn complex_derivatives_match_central_differences_at_first_and_second_order() {
    // Wrong implementation caught: a release edge time carried as data (its lag and duration lose
    // their derivative), a release rate whose duration derivative is dropped, a fraction's
    // derivative lost through the split, or a transit share whose shape derivative is lost.
    let (document, eta) = every_parameter_random();
    let plan = plan_of(&document);
    let subject = design(&[oral(0.0, 100.0), oral(12.0, 80.0)]);
    let first = simulate_subject_with_sensitivities(&plan, &subject, &eta, solver()).unwrap();
    let second =
        simulate_subject_with_second_order_sensitivities(&plan, &subject, &eta, solver()).unwrap();
    let step = 1e-5;
    let shifted = |coordinate: usize, sign: f64| {
        let mut e = eta.clone();
        e[coordinate] += sign * step;
        e
    };
    for coordinate in 0..eta.len() {
        let plus = predictions(&plan, &subject, &shifted(coordinate, 1.0));
        let minus = predictions(&plan, &subject, &shifted(coordinate, -1.0));
        let gradient = |sign: f64| {
            simulate_subject_with_second_order_sensitivities(
                &plan,
                &subject,
                &shifted(coordinate, sign),
                solver(),
            )
            .unwrap()
        };
        let (plus_gradient, minus_gradient) = (gradient(1.0), gradient(-1.0));
        for record in 0..plus.len() {
            let numeric = (plus[record] - minus[record]) / (2.0 * step);
            let analytic = first[record].eta_derivatives[coordinate];
            assert!(
                (numeric - analytic).abs() <= 1e-7 * (1.0 + analytic.abs()),
                "first order, eta {coordinate}, record {record}: {analytic} vs {numeric}"
            );
            assert!(
                (second[record].eta_gradient[coordinate] - analytic).abs()
                    <= 1e-12 * (1.0 + analytic.abs()),
                "second-order pass gradient, eta {coordinate}, record {record}"
            );
            for other in 0..eta.len() {
                let numeric = (plus_gradient[record].eta_gradient[other]
                    - minus_gradient[record].eta_gradient[other])
                    / (2.0 * step);
                let analytic = second[record].eta_hessian[other][coordinate];
                assert!(
                    (numeric - analytic).abs() <= 1e-6 * (1.0 + analytic.abs()),
                    "hessian [{other}][{coordinate}], record {record}: {analytic} vs {numeric}"
                );
            }
        }
    }
    // The release lag and duration move the response: their derivatives are not zero.
    for coordinate in [8, 9] {
        assert!(first
            .iter()
            .any(|p| p.eta_derivatives[coordinate].abs() > 1e-4));
    }
}

#[test]
fn fractions_that_do_not_sum_to_one_are_refused_at_the_dose() {
    // Wrong implementation caught: shares that silently scale the dose (a sum above one creates
    // drug, below one is an undeclared bioavailability).
    let mut document = complex();
    individual(&mut document, "F_TRANSIT_i", 0.8);
    let plan = plan_of(&document);
    let error = simulate_subject(&plan, &design(&[oral(0.0, 100.0)]), &[0.0; 3], solver())
        .unwrap_err()
        .to_string();
    assert!(
        error.contains("complex administration fractions sum to 1.1")
            && error.contains("source row 0"),
        "{error}"
    );
}

#[test]
fn a_finite_dose_and_an_undeclared_route_are_explicit_errors() {
    let plan = plan_of(&complex());
    let finite = design(&[Dose {
        duration: Some(2.0),
        ..oral(0.0, 100.0)
    }]);
    let error = simulate_subject(&plan, &finite, &[0.0; 3], solver())
        .unwrap_err()
        .to_string();
    assert!(
        error.contains("extravascular finite-duration") && error.contains("release"),
        "{error}"
    );
    let iv = design(&[Dose {
        route: DoseAdministration::Iv,
        ..oral(0.0, 100.0)
    }]);
    let error = simulate_subject(&plan, &iv, &[0.0; 3], solver())
        .unwrap_err()
        .to_string();
    assert!(error.contains("intravenous bolus"), "{error}");
}

#[test]
fn the_route_form_carries_iv_doses_and_scopes_its_bioavailability_to_the_complex_route() {
    // Wrong implementation caught: the route-scoped bioavailability applied to IV doses too, or
    // not applied to the complex shares, or an IV dose sent through the split.
    let routed = plan_of(&fixture("mammillary_complex_routes_iv.model.json"));
    let mode = plan_of(&complex());
    let eta = [0.1, -0.05, 0.2];
    // Oral: the route form with F = 0.7 is the mode form given 70% of the amount.
    assert_close(
        &predictions(&routed, &design(&[oral(0.0, 100.0)]), &eta),
        &predictions(&mode, &design(&[oral(0.0, 70.0)]), &eta),
        1e-13,
        "oral share",
    );
    // IV: straight into central, the closed-form two-compartment bolus response.
    let mut direct = complex();
    *dosing_of(&mut direct) = json!({"mode": "direct", "route": "iv_bolus"});
    let iv = |time: f64| Dose {
        route: DoseAdministration::Iv,
        ..oral(time, 100.0)
    };
    assert_close(
        &predictions(&routed, &design(&[iv(0.0)]), &eta),
        &predictions(&plan_of(&direct), &design(&[iv(0.0)]), &eta),
        1e-13,
        "iv dose",
    );
    // A crossover subject superposes the two.
    let both = predictions(&routed, &design(&[iv(0.0), oral(12.0, 100.0)]), &eta);
    let iv_part = predictions(&routed, &design(&[iv(0.0)]), &eta);
    let oral_part = predictions(&routed, &design(&[oral(12.0, 100.0)]), &eta);
    let sum: Vec<f64> = iv_part.iter().zip(&oral_part).map(|(a, b)| a + b).collect();
    assert_close(&both, &sum, 1e-13, "crossover");
}

#[test]
fn a_reset_during_a_release_window_is_refused() {
    let plan = plan_of(&complex());
    let mut records = vec![record(
        0,
        0.0,
        EventKind::Dose {
            administration: DoseAdministration::Extravascular,
            amount: Some(100.0),
            rate: None,
            duration: None,
            lag: None,
            bioavailability: None,
            tags: Default::default(),
        },
    )];
    records.push(record(
        1,
        5.0,
        EventKind::Reset {
            compartments: vec![],
            assignment: None,
            steady_state: None,
        },
    ));
    records.push(record(2, 6.0, EventKind::Observation { value: 1.0 }));
    let subject = compile_events(&records).unwrap().subjects.remove(0);
    let error = simulate_subject(&plan, &subject, &[0.0; 3], solver())
        .unwrap_err()
        .to_string();
    assert!(
        error.contains("reset at source row 1") && error.contains("depot_1's release window"),
        "{error}"
    );
}

/// A three-peripheral-plus-one (four-peripheral) disposition on the complex fixture.
fn with_four_peripherals(mut document: Value) -> Value {
    let component = &mut document["scientific_model"]["components"][0];
    component["peripherals"] = json!([
        {"clearance": "Q_i", "volume": "VP_i"},
        {"clearance": "Q_i", "volume": "V_i"},
        {"clearance": "CL_i", "volume": "VP_i"},
        {"clearance": "CL_i", "volume": "V_i"}
    ]);
    document
}

/// The complex fixture with a first-order submodel in place of the transit one.
fn first_order_submodel() -> Value {
    let mut document = complex();
    dosing_of(&mut document)["absorption"]["model"] = json!({
        "model": "first_order",
        "amount": {"source": "event"},
        "rate": {"source": "individual", "id": "KTR_i"},
        "lag": {"source": "literal", "value": 0.25},
        "bioavailability": {"source": "event"}
    });
    document
}

#[test]
fn transit_refuses_the_matrix_exponential_backend_and_complex_without_transit_runs_on_it() {
    // Wrong implementation caught: a transit input silently evaluated by some other kernel on the
    // exponential backend, or a complex administration that only runs on the spectral one.
    let error = error_of(&with_four_peripherals(complex()));
    assert!(
        error.contains("analytical spectral backend only") && error.contains("4 peripherals"),
        "{error}"
    );
    let forced =
        plan_of(&complex()).with_mammillary_backend(CompiledMammillaryBackend::MatrixExponential);
    assert!(forced
        .err()
        .unwrap()
        .to_string()
        .contains("analytical spectral backend only"));
    // Without transit, the exponential backend gives what the spectral one gives.
    let spectral = plan_of(&first_order_submodel());
    let exponential = spectral
        .with_mammillary_backend(CompiledMammillaryBackend::MatrixExponential)
        .unwrap();
    let subject = design(&[oral(0.0, 100.0), oral(12.0, 80.0)]);
    let eta = [0.1, -0.05, 0.2];
    assert_close(
        &predictions(&exponential, &subject, &eta),
        &predictions(&spectral, &subject, &eta),
        1e-10,
        "exponential vs spectral",
    );
    let wide = plan_of(&with_four_peripherals(first_order_submodel()));
    assert!(predictions(&wide, &subject, &eta)
        .iter()
        .all(|p| p.is_finite() && *p > 0.0));
}

/// An edit of a model document.
type Mutation = Box<dyn Fn(&mut Value)>;

#[test]
fn every_complex_and_release_declaration_error_is_named() {
    let cases: Vec<(Mutation, &str)> = vec![
        (
            Box::new(|d| dosing_of(d)["depots"] = json!([])),
            "declares at least one depot",
        ),
        (
            Box::new(|d| dosing_of(d)["depots"][0]["dose_fraction"] = Value::Null),
            "needs a dose_fraction",
        ),
        (
            Box::new(|d| dosing_of(d)["depots"][0]["dosing"] = json!("both")),
            "declares dosing other than `bolus`",
        ),
        (
            Box::new(|d| {
                dosing_of(d)["depots"][0]["release"]["duration"] = json!({"source": "event"})
            }),
            "release.duration cannot be event-supplied",
        ),
        (
            Box::new(|d| {
                dosing_of(d)["depots"][0]["release"]["lag"] =
                    json!({"source": "literal", "value": -1.0})
            }),
            "release.lag literal -1 is outside its domain",
        ),
        (
            Box::new(|d| {
                dosing_of(d)["absorption"]["model"]["bioavailability"] = json!("F_LATE_i")
            }),
            "transit submodel of a complex administration declares a bioavailability",
        ),
        (
            Box::new(|d| {
                dosing_of(d)["absorption"]["model"] = json!({
                    "model": "first_order",
                    "amount": {"source": "literal", "value": 10.0},
                    "rate": {"source": "individual", "id": "KTR_i"},
                    "lag": {"source": "event"},
                    "bioavailability": {"source": "event"}
                })
            }),
            "absorption.model.amount must be `event`",
        ),
        (
            Box::new(|d| {
                dosing_of(d)["absorption"]["model"] = json!({
                    "model": "first_order",
                    "amount": {"source": "event"},
                    "rate": {"source": "event"},
                    "lag": {"source": "event"},
                    "bioavailability": {"source": "event"}
                })
            }),
            "absorption.model.rate needs a literal or individual source",
        ),
        (
            Box::new(|d| {
                d["scientific_model"]["dose_values"] =
                    json!({"duration": {"source": "literal", "value": 2.0}})
            }),
            "dose_values.duration cannot be combined with a complex administration",
        ),
    ];
    for (mutate, needle) in cases {
        let mut document = complex();
        mutate(&mut document);
        let error = error_of(&document);
        assert!(error.contains(needle), "wanted {needle:?}, got {error}");
    }
    // A release on a depot that is not `bolus`, in plain depot mode.
    let mut document = depot_only();
    dosing_of(&mut document)["depots"][0]["dosing"] = json!("zero_order");
    assert!(error_of(&document).contains("declares a release with dosing other than `bolus`"));
}

#[test]
fn older_schema_versions_cannot_declare_the_new_dosing() {
    for document in [complex(), transit_only(), depot_only()] {
        let mut older = document;
        older["schema_version"] = json!("mantra.model-package/v1alpha4");
        let error = match load_model_package(&serde_json::to_vec(&older).unwrap()) {
            Ok(_) => panic!("an older schema version loaded the issue #171 dosing"),
            Err(error) => error.to_string(),
        };
        assert!(error.contains("(issue #171)"), "{error}");
    }
}

#[test]
fn complex_compartments_and_state_reads_are_named() {
    let plan = plan_of(&complex());
    assert_eq!(
        plan.kernel.compartment_names(),
        ["central", "peripheral_1", "depot_1"]
    );
    assert_eq!(
        plan.kernel.state_read_names(),
        ["central", "peripheral_1", "depot_1", "unabsorbed"]
    );
    let mut integer = complex();
    dosing_of(&mut integer)["absorption"]["model"]["n"] = json!(2.0);
    assert_eq!(
        plan_of(&integer).kernel.state_read_names(),
        [
            "central",
            "peripheral_1",
            "depot_1",
            "transit_1",
            "transit_2",
            "unabsorbed"
        ]
    );
}

fn with_occasion_kappa_on_clearance(mut document: Value) -> Value {
    let model = &mut document["scientific_model"];
    model["random_effects"].as_array_mut().unwrap().push(json!({
        "id": "IOV", "effects": ["KAPPA_CL"], "covariance": [[0.04]],
        "level": {"occasion": {"trigger": {"kind": "dose"},
            "sharing": {"mode": "independent"}, "before_first_boundary": "own_occasion"}}
    }));
    for parameter in model["individual_parameters"].as_array_mut().unwrap() {
        if parameter["id"] == "CL_i" {
            parameter["expression"] = json!({"op": "multiply", "args": [
                {"op": "fixed", "id": "CL"},
                {"op": "exp", "arg": {"op": "add", "args": [
                    {"op": "random_effect", "id": "ETA_CL"},
                    {"op": "random_effect", "id": "KAPPA_CL"}]}}]});
        }
    }
    document
}

fn with_literal_release(mut document: Value) -> Value {
    dosing_of(&mut document)["depots"][0]["release"] = json!({
        "duration": {"source": "literal", "value": 3.0},
        "lag": {"source": "literal", "value": 4.0}
    });
    document
}

#[test]
fn under_occasions_a_transit_history_is_refused_and_the_rest_carries() {
    // Wrong implementation caught: a transit history carried by a form it has none of, and, for
    // what does run, a boundary that folds the submodel's history into the state twice (or not at
    // all) or drops a depot's amount or its open release window. A release whose window reads an
    // individual parameter runs under occasions since issue #197 (its edges move exactly).
    let error = error_of(&with_occasion_kappa_on_clearance(complex()));
    assert!(
        error.contains("transit absorption in mammillary_linear does not execute under occasion"),
        "{error}"
    );
    let individual = first_order_submodel();
    let individual_occasion = plan_of(&with_occasion_kappa_on_clearance(individual.clone()));
    let individual_subject = design(&[oral(0.0, 100.0), oral(12.0, 80.0), oral(24.0, 60.0)]);
    let individual_schedule = mantra_engine::occasions::build_subject_schedule(
        individual_occasion
            .occasion_block
            .as_ref()
            .unwrap()
            .observed_rule("test")
            .unwrap(),
        &individual_subject,
    )
    .unwrap();
    let at_zero_kappa: Vec<f64> =
        mantra_engine::occasion_execution::simulate_subject_occasion_aware(
            &individual_occasion,
            &individual_subject,
            &individual_schedule,
            &[0.1, -0.05, 0.2, 0.0, 0.0, 0.0],
            solver(),
        )
        .unwrap()
        .into_iter()
        .map(|p| p.prediction)
        .collect();
    assert_close(
        &at_zero_kappa,
        &predictions(
            &plan_of(&individual),
            &individual_subject,
            &[0.1, -0.05, 0.2],
        ),
        1e-12,
        "individual release, zero kappa",
    );
    let plain = with_literal_release(first_order_submodel());
    let occasion = plan_of(&with_occasion_kappa_on_clearance(plain.clone()));
    // Doses at 0, 12 and 24 open three occasions; the release windows [4, 7], [16, 19], [28, 31]
    // and the absorbing submodel shares are all in flight across boundaries.
    let subject = design(&[oral(0.0, 100.0), oral(12.0, 80.0), oral(24.0, 60.0)]);
    let schedule = mantra_engine::occasions::build_subject_schedule(
        occasion
            .occasion_block
            .as_ref()
            .unwrap()
            .observed_rule("test")
            .unwrap(),
        &subject,
    )
    .unwrap();
    let occasion_values = |kappa: [f64; 3]| -> Vec<f64> {
        let latent = [0.1, -0.05, 0.2, kappa[0], kappa[1], kappa[2]];
        mantra_engine::occasion_execution::simulate_subject_occasion_aware(
            &occasion,
            &subject,
            &schedule,
            &latent,
            solver(),
        )
        .unwrap()
        .into_iter()
        .map(|p| p.prediction)
        .collect()
    };
    assert_close(
        &occasion_values([0.0; 3]),
        &predictions(&plan_of(&plain), &subject, &[0.1, -0.05, 0.2]),
        1e-12,
        "zero kappa",
    );
    // A kappa in the last occasion changes only what is read after its boundary.
    let moved = occasion_values([0.0, 0.0, 0.3]);
    let still = occasion_values([0.0; 3]);
    for ((time, m), s) in TIMES.iter().zip(&moved).zip(&still) {
        if *time < 24.0 {
            assert_eq!(m, s, "a later occasion moved a read at {time}");
        }
    }
    assert!(moved.iter().zip(&still).any(|(m, s)| (m - s).abs() > 1e-4));
}

/// The complex fixture's disposition with clearance scaled by a time-varying weight, and a dosing
/// declaration.
fn weight_scaled(dosing: Value) -> Value {
    let mut document = complex();
    *dosing_of(&mut document) = dosing;
    for parameter in document["scientific_model"]["individual_parameters"]
        .as_array_mut()
        .unwrap()
    {
        if parameter["id"] == "CL_i" {
            parameter["expression"] = json!({"op": "multiply", "args": [
                {"op": "fixed", "id": "CL"},
                {"op": "divide", "numerator": {"op": "covariate", "id": "WT"},
                 "denominator": {"op": "constant", "value": 70.0}},
                {"op": "exp", "arg": {"op": "random_effect", "id": "ETA_CL"}}]});
        }
    }
    document
}

#[test]
fn an_absorption_history_crosses_a_series_covariate_breakpoint_like_depot_state() {
    // Wrong implementation caught (found under issue #171): a breakpoint that replaces the
    // disposition without folding the absorption history into the state, so a dose given before
    // it is read back through the new disposition from its own dose time. A first-order
    // absorption submodel and a single bolus depot at the same rate are the same kinetics, and
    // the depot is state, which the breakpoint propagates correctly: it is the oracle.
    let absorption = weight_scaled(json!({"mode": "absorption", "model": {
        "model": "first_order",
        "amount": {"source": "event"},
        "rate": {"source": "individual", "id": "KA_LATE_i"},
        "lag": {"source": "literal", "value": 0.0},
        "bioavailability": {"source": "literal", "value": 1.0}
    }}));
    let depot = weight_scaled(json!({"mode": "depot", "depots": [
        {"rate_constant": "KA_LATE_i", "dosing": "bolus", "dose_fraction": null}
    ]}));
    let events = json!({
        "schema_version": "mantra.events/v1alpha5",
        "units": {"time": "h", "amount": "mg", "concentration": "mg/L"},
        "series": [{"id": "WT", "value": {"type": "numeric", "unit": "kg", "lower": 1.0,
                    "upper": 400.0}, "missingness": {"policy": "forbidden"}}],
        "records": [
            {"subject": "s1", "time": 0.0, "order": 0, "source_row": 0, "kind": "dose",
             "administration": "extravascular", "amount": 100.0},
            {"subject": "s1", "time": 0.0, "order": 1, "source_row": 1, "kind": "series_event",
             "series": "WT", "value": 70.0},
            {"subject": "s1", "time": 1.0, "order": null, "source_row": 2,
             "kind": "observation", "value": 1.0},
            {"subject": "s1", "time": 3.0, "order": 1, "source_row": 3, "kind": "series_event",
             "series": "WT", "value": 120.0},
            {"subject": "s1", "time": 4.0, "order": null, "source_row": 4,
             "kind": "observation", "value": 1.0},
            {"subject": "s1", "time": 9.0, "order": null, "source_row": 5,
             "kind": "observation", "value": 1.0},
            {"subject": "s1", "time": 12.0, "order": 0, "source_row": 6, "kind": "dose",
             "administration": "extravascular", "amount": 100.0},
            {"subject": "s1", "time": 14.0, "order": 1, "source_row": 7, "kind": "series_event",
             "series": "WT", "value": 50.0},
            {"subject": "s1", "time": 15.0, "order": null, "source_row": 8,
             "kind": "observation", "value": 1.0},
            {"subject": "s1", "time": 24.0, "order": null, "source_row": 9,
             "kind": "observation", "value": 1.0}
        ]
    });
    let document = mantra_data::load_event_document(&serde_json::to_vec(&events).unwrap()).unwrap();
    let population = mantra_data::compile_event_document(&document.document).unwrap();
    let bind = |model: &Value| {
        mantra_engine::covariates::bind_series_backed_covariates(
            plan_of(model),
            &population.declarations,
        )
        .unwrap()
    };
    let subject = &population.subjects[0];
    let eta = [0.1, -0.05, 0.2];
    assert_close(
        &predictions(&bind(&absorption), subject, &eta),
        &predictions(&bind(&depot), subject, &eta),
        1e-12,
        "first-order submodel vs bolus depot across breakpoints",
    );
    // A transit input has no carried form: a breakpoint while one is in flight is refused.
    let transit =
        weight_scaled(transit_only()["scientific_model"]["components"][0]["dosing"].clone());
    let error = simulate_subject(&bind(&transit), subject, &eta, solver())
        .unwrap_err()
        .to_string();
    assert!(error.contains("series-covariate breakpoint"), "{error}");
}

#[test]
fn a_zero_order_depot_infusion_stops_what_it_started_across_an_occasion_switch() {
    // Wrong implementation caught: an infusion stop that subtracts the rate times the fraction in
    // force at the *stop* rather than the one its start added, which would leave a forcing rate
    // behind (or refuse the stop) when an occasion-level effect on the fraction switches
    // mid-infusion. A dose's fraction belongs to the occasion it was given in (the stop runs under
    // its dose's occasion), so an effect on the fraction in a later occasion with no later dose
    // moves nothing.
    let mut document = complex();
    *dosing_of(&mut document) = json!({"mode": "depot", "depots": [
        {"rate_constant": "KA_LATE_i", "dosing": "zero_order", "dose_fraction": "F_LATE_i"}
    ]});
    let model = &mut document["scientific_model"];
    model["random_effects"].as_array_mut().unwrap().push(json!({
        "id": "IOV", "effects": ["KAPPA_F"], "covariance": [[0.04]],
        "level": {"occasion": {"trigger": {"kind": "series_occurrence", "series": "VISIT"},
            "sharing": {"mode": "independent"}, "before_first_boundary": "own_occasion"}}
    }));
    for parameter in model["individual_parameters"].as_array_mut().unwrap() {
        if parameter["id"] == "F_LATE_i" {
            parameter["expression"] = json!({"op": "multiply", "args": [
                {"op": "fixed", "id": "F_LATE"},
                {"op": "exp", "arg": {"op": "random_effect", "id": "KAPPA_F"}}]});
        }
    }
    let plan = plan_of(&document);
    let events = json!({
        "schema_version": "mantra.events/v1alpha5",
        "units": {"time": "h", "amount": "mg", "concentration": "mg/L"},
        "series": [{"id": "VISIT", "value": {"type": "numeric", "unit": "1", "lower": 0.0,
                    "upper": 10.0}, "missingness": {"policy": "forbidden"}}],
        "records": [
            {"subject": "s1", "time": 0.0, "order": 0, "source_row": 0, "kind": "dose",
             "administration": "extravascular", "amount": 100.0, "duration": 4.0},
            {"subject": "s1", "time": 1.0, "order": null, "source_row": 1,
             "kind": "observation", "value": 1.0},
            {"subject": "s1", "time": 2.0, "order": 1, "source_row": 2, "kind": "series_event",
             "series": "VISIT", "value": 1.0},
            {"subject": "s1", "time": 3.0, "order": null, "source_row": 3,
             "kind": "observation", "value": 1.0},
            {"subject": "s1", "time": 6.0, "order": null, "source_row": 4,
             "kind": "observation", "value": 1.0},
            {"subject": "s1", "time": 20.0, "order": null, "source_row": 5,
             "kind": "observation", "value": 1.0}
        ]
    });
    let document = mantra_data::load_event_document(&serde_json::to_vec(&events).unwrap()).unwrap();
    let population = mantra_data::compile_event_document(&document.document).unwrap();
    let subject = &population.subjects[0];
    let schedule = mantra_engine::occasions::build_subject_schedule(
        plan.occasion_block
            .as_ref()
            .unwrap()
            .observed_rule("test")
            .unwrap(),
        subject,
    )
    .unwrap();
    let run = |kappa: [f64; 2]| -> Vec<f64> {
        let latent = [0.1, -0.05, 0.0, kappa[0], kappa[1]];
        mantra_engine::occasion_execution::simulate_subject_occasion_aware(
            &plan,
            subject,
            &schedule,
            &latent,
            solver(),
        )
        .unwrap()
        .into_iter()
        .map(|p| p.prediction)
        .collect()
    };
    assert_close(
        &run([0.2, -0.3]),
        &run([0.2, 0.2]),
        1e-13,
        "later-occasion fraction",
    );
}

#[test]
fn overlapping_zero_order_depot_infusions_keep_their_fraction_derivative() {
    // Wrong implementation caught: a static extravascular infusion stop that rebuilds the forcing
    // left by another, still running infusion as a constant, dropping its derivative through the
    // depot's dose fraction.
    let (mut document, eta) = every_parameter_random();
    *dosing_of(&mut document) = json!({"mode": "depot", "depots": [
        {"rate_constant": "KA_LATE_i", "dosing": "zero_order", "dose_fraction": "F_LATE_i"}
    ]});
    let plan = plan_of(&document);
    let finite = |time: f64| Dose {
        duration: Some(4.0),
        ..oral(time, 100.0)
    };
    let subject = design(&[finite(0.0), finite(2.5)]);
    let first = simulate_subject_with_sensitivities(&plan, &subject, &eta, solver()).unwrap();
    let step = 1e-5;
    let coordinate = 7; // ETA_F_LATE
    let shifted = |sign: f64| {
        let mut e = eta.clone();
        e[coordinate] += sign * step;
        e
    };
    let plus = predictions(&plan, &subject, &shifted(1.0));
    let minus = predictions(&plan, &subject, &shifted(-1.0));
    for record in 0..plus.len() {
        let numeric = (plus[record] - minus[record]) / (2.0 * step);
        let analytic = first[record].eta_derivatives[coordinate];
        assert!(
            (numeric - analytic).abs() <= 1e-7 * (1.0 + analytic.abs()),
            "record {record} at {}: {analytic} vs {numeric}",
            TIMES[record]
        );
    }
}
