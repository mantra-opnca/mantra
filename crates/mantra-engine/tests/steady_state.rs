//! Steady-state resets (issue #495, `docs/reset-steady-state-conventions.md`, decisions 6 to 12).
//!
//! Two references that share no algorithm with the periodic solve. The amounts worked out by hand
//! in the decision record (one compartment, a half-life of 12 h, 100 mg every 12 h), and the same
//! regimen written out as a long run of explicit doses, whose value and derivatives to fourth
//! order the kernels already carry. A lag, bioavailability, overlap or mode read wrongly moves a
//! hand value, and a periodic state seeded without its implicit derivatives leaves the first-order
//! tensors of the explicit run.

use mantra_data::{compile_event_document, CanonicalEventDocument, SubjectEvents};
use mantra_engine::iov_lumped::simulate_subject_with_iov_lumped_second_order_sensitivities;
use mantra_engine::occasion_execution::simulate_subject_occasion_aware_with_second_order_sensitivities;
use mantra_engine::occasions::build_subject_schedule;
use mantra_engine::{
    simulate_subject, simulate_subject_with_joint_higher_order_sensitivities,
    simulate_subject_with_joint_second_order_sensitivities,
    simulate_subject_with_second_order_sensitivities, simulate_subject_with_sensitivities,
    PredictionSecondOrderSensitivity,
};
use mantra_model::{
    load_model_package, ExecutableModelPlan, GenericOdeBackendChoice, GenericOdeSolverPolicy,
    GradingPolicy, RuntimePolicy,
};
use mantra_reference::jet::Jet3;
use mantra_reference::steady_state::{michaelis_menten_trough, oral_cycle};
use serde_json::{json, Value};

const VOLUME: f64 = 20.0;

fn fixture(name: &str) -> Value {
    let path = format!("{}/../../fixtures/{name}", env!("CARGO_MANIFEST_DIR"));
    serde_json::from_slice(&std::fs::read(path).unwrap()).unwrap()
}

fn compile(package: &Value) -> ExecutableModelPlan {
    load_model_package(&serde_json::to_vec(package).unwrap())
        .unwrap()
        .package
        .compile()
        .unwrap()
}

fn set(package: &mut Value, id: &str, value: f64) {
    package["scientific_model"]["parameters"]
        .as_array_mut()
        .unwrap()
        .iter_mut()
        .find(|parameter| parameter["id"] == id)
        .unwrap()["value"] = json!(value);
}

/// One compartment, `CL / V = ln 2 / 12`, no initial amount, on the kernel that takes a bolus and
/// an infusion. The kernel asks for a peripheral or a depot; the depot stays empty.
fn by_hand() -> ExecutableModelPlan {
    let mut package = fixture("one_compartment_iv_initial_state.model.json");
    set(&mut package, "CL", VOLUME * std::f64::consts::LN_2 / 12.0);
    package["scientific_model"]["components"][0] = json!({
        "kind": "mammillary_linear", "id": "PK", "central_clearance": "CL_i",
        "central_volume": "V_i", "peripherals": [],
        "dosing": {"mode": "routes", "iv": {}, "extravascular": {"kind": "depot", "depots": [
            {"rate_constant": "Ka_i", "dosing": "bolus", "dose_fraction": null}]}}
    });
    package["scientific_model"]["individual_parameters"]
        .as_array_mut()
        .unwrap()
        .push(json!({
            "id": "Ka_i", "unit": {"symbol": "1/h"}, "expression": {"op": "constant", "value": 1.0}
        }));
    compile(&package)
}

/// `(time, order, event)` records of one subject, their rows in order.
fn subject(records: &[(f64, i32, Value)]) -> SubjectEvents {
    let document = document(records);
    compile_event_document(&document)
        .unwrap()
        .subjects
        .remove(0)
}

fn document(records: &[(f64, i32, Value)]) -> CanonicalEventDocument {
    let records: Vec<Value> = records
        .iter()
        .enumerate()
        .map(|(row, (time, order, event))| {
            let mut record = event.clone();
            record["subject"] = json!("s1");
            record["time"] = json!(time);
            record["order"] = json!(order);
            record["source_row"] = json!(row);
            record
        })
        .collect();
    serde_json::from_value(json!({
        "schema_version": "mantra.events/v1alpha5",
        "units": {"time": "h", "amount": "mg", "concentration": "mg/L"},
        "records": records,
    }))
    .unwrap()
}

fn observe() -> Value {
    json!({"kind": "observation", "value": 1.0})
}

fn reset(regimen: Value) -> Value {
    json!({"kind": "reset", "steady_state": regimen})
}

/// A dose record of `regimen`: its quantities, without what belongs to the reset.
fn dose(regimen: &Value) -> Value {
    let mut dose = regimen.clone();
    let fields = dose.as_object_mut().unwrap();
    for name in ["interval", "mode", "history"] {
        fields.remove(name);
    }
    fields.insert("kind".into(), json!("dose"));
    dose
}

fn amounts(plan: &ExecutableModelPlan, records: &[(f64, i32, Value)]) -> Vec<f64> {
    predictions(plan, &subject(records), GenericOdeSolverPolicy::default())
        .unwrap()
        .into_iter()
        .map(|value| value * VOLUME)
        .collect()
}

fn predictions(
    plan: &ExecutableModelPlan,
    subject: &SubjectEvents,
    solver: GenericOdeSolverPolicy,
) -> Result<Vec<f64>, String> {
    simulate_subject(plan, subject, &vec![0.0; plan.eta_ids.len()], solver)
        .map(|rows| rows.iter().map(|row| row.prediction).collect())
        .map_err(|error| error.to_string())
}

#[track_caller]
fn close(found: &[f64], expected: &[f64], tolerance: f64) {
    assert_eq!(found.len(), expected.len(), "{found:?}");
    let scale = expected.iter().fold(0.0_f64, |m, v| m.max(v.abs()));
    for (found, expected) in found.iter().zip(expected) {
        assert!(
            (found - expected).abs() <= tolerance * scale,
            "{found} against {expected}"
        );
    }
}

/// Every row of the decision record's table that a steady-state reset decides.
#[test]
fn the_reference_table_is_met() {
    let plan = by_hand();
    let k = std::f64::consts::LN_2 / 12.0;
    let bolus =
        json!({"administration": "iv", "amount": 100.0, "interval": 12.0, "mode": "replace"});
    // SS = 1: 100 just before the record's own dose, 200 after it, 100 an interval later. The 77 mg
    // of an earlier dose are gone.
    close(
        &amounts(
            &plan,
            &[
                (
                    0.0,
                    0,
                    json!({"kind": "dose", "administration": "iv", "amount": 77.0}),
                ),
                (5.0, 1, reset(bolus.clone())),
                (5.0, 2, observe()),
                (5.0, 3, dose(&bolus)),
                (5.0, 4, observe()),
                (17.0, 0, observe()),
            ],
        ),
        &[100.0, 200.0, 100.0],
        1e-12,
    );
    // SS = 2 where 40 mg would have remained: 80 mg one half-life earlier.
    let mut add = bolus.clone();
    add["mode"] = json!("add");
    close(
        &amounts(
            &plan,
            &[
                (
                    0.0,
                    0,
                    json!({"kind": "dose", "administration": "iv", "amount": 80.0}),
                ),
                (12.0, 1, reset(add.clone())),
                (12.0, 2, dose(&add)),
                (12.0, 3, observe()),
            ],
        ),
        &[240.0],
        1e-12,
    );
    // A lag of 3 h: at the record, then just after the dose arrives.
    let mut late = bolus;
    late["lag"] = json!(3.0);
    close(
        &amounts(
            &plan,
            &[
                (0.0, 1, reset(late.clone())),
                (0.0, 2, dose(&late)),
                (0.0, 3, observe()),
                (3.0, 9, observe()),
            ],
        ),
        &[200.0 * mantra_types::math::powf(2.0, -0.75), 200.0],
        1e-12,
    );
    // 25 mg/h for 4 h every 12 h: at the start of the record's infusion, and at its end.
    let infusion = json!({
        "administration": "iv", "amount": 100.0, "rate": 25.0, "interval": 12.0, "mode": "replace"
    });
    let end = 25.0 / k * (1.0 - mantra_types::math::powf(2.0, -1.0 / 3.0)) / 0.5;
    close(
        &amounts(
            &plan,
            &[
                (0.0, 1, reset(infusion.clone())),
                (0.0, 2, observe()),
                (0.0, 3, dose(&infusion)),
                (4.0, 9, observe()),
            ],
        ),
        &[end * mantra_types::math::powf(2.0, -2.0 / 3.0), end],
        1e-12,
    );
    // A constant infusion of 25 mg/h ends at the record.
    close(
        &amounts(
            &plan,
            &[
                (
                    0.0,
                    1,
                    reset(json!({"administration": "iv", "rate": 25.0, "mode": "replace"})),
                ),
                (0.0, 2, observe()),
                (12.0, 0, observe()),
            ],
        ),
        &[25.0 / k, 12.5 / k],
        1e-12,
    );
}

/// The regimen as a steady-state reset, and as `DOSES` explicit doses before the same time.
struct Pair {
    steady: SubjectEvents,
    explicit: SubjectEvents,
}

fn pair(regimen: &Value, doses: usize, samples: &[f64], extra: &[(f64, i32, Value)]) -> Pair {
    let interval = regimen["interval"].as_f64().unwrap();
    let at = interval * doses as f64;
    let after = |first: i32| {
        let mut records = vec![(at, first, dose(regimen))];
        records.extend(samples.iter().map(|sample| (at + sample, 9, observe())));
        records
    };
    let mut steady = extra.to_vec();
    steady.push((at, 1, reset(regimen.clone())));
    steady.extend(after(2));
    let mut explicit = extra.to_vec();
    explicit.extend((0..doses).map(|index| (index as f64 * interval, 0, dose(regimen))));
    explicit.extend(after(2));
    Pair {
        steady: subject(&steady),
        explicit: subject(&explicit),
    }
}

/// The largest difference of two rows of numbers against the largest entry of the second.
fn apart(found: &[f64], expected: &[f64]) -> f64 {
    assert_eq!(found.len(), expected.len());
    let scale = expected.iter().fold(1e-300_f64, |m, v| m.max(v.abs()));
    found
        .iter()
        .zip(expected)
        .map(|(a, b)| (a - b).abs() / scale)
        .fold(0.0, f64::max)
}

/// The prediction, then its derivatives of orders one to four in the joint coordinate, each order
/// in a row of its own, for every record.
fn jets(
    plan: &ExecutableModelPlan,
    subject: &SubjectEvents,
    eta: &[f64],
    solver: GenericOdeSolverPolicy,
) -> Vec<Vec<f64>> {
    let rows = simulate_subject_with_joint_higher_order_sensitivities(
        plan,
        subject,
        eta,
        GradingPolicy::Dense,
        solver,
    )
    .unwrap();
    let n = rows[0].dual.d1.len();
    let mut orders = vec![Vec::new(); 5];
    for row in &rows {
        let dual = &row.dual;
        orders[0].push(dual.value);
        orders[1].extend(dual.d1.iter().copied());
        for i in 0..n {
            for j in 0..=i {
                orders[2].push(dual.d2.get(i, j));
                for k in 0..=j {
                    orders[3].push(dual.d3[[i, j, k]]);
                    for l in 0..=k {
                        orders[4].push(dual.d4[[i, j, k, l]]);
                    }
                }
            }
        }
    }
    orders
}

/// Holds the steady reset to the explicit history in value and in every derivative order.
#[track_caller]
fn agree(
    name: &str,
    plan: &ExecutableModelPlan,
    pair: &Pair,
    solver: GenericOdeSolverPolicy,
    tolerance: f64,
) {
    let eta: Vec<f64> = (0..plan.eta_ids.len())
        .map(|index| 0.15 - 0.1 * index as f64)
        .collect();
    let found = jets(plan, &pair.steady, &eta, solver);
    let expected = jets(plan, &pair.explicit, &eta, solver);
    for (order, (found, expected)) in found.iter().zip(&expected).enumerate() {
        let difference = apart(found, expected);
        assert!(
            difference <= tolerance * 10.0_f64.powi(order as i32),
            "{name}: order {order} differs by {difference:e}"
        );
    }
    // The lower-order passes are the same function.
    let first = simulate_subject_with_sensitivities(plan, &pair.steady, &eta, solver).unwrap();
    let second =
        simulate_subject_with_joint_second_order_sensitivities(plan, &pair.steady, &eta, solver)
            .unwrap();
    let values = simulate_subject(plan, &pair.steady, &eta, solver).unwrap();
    for (((first, second), value), jet) in first.iter().zip(&second).zip(&values).zip(&found[0]) {
        for other in [
            first.prediction.prediction,
            second.prediction.prediction,
            value.prediction,
        ] {
            assert!(
                (other - jet).abs() <= tolerance * jet.abs().max(1e-3),
                "{name}: {other} against {jet}"
            );
        }
    }
}

fn integrator() -> GenericOdeSolverPolicy {
    let mut policy = GenericOdeSolverPolicy {
        backend: GenericOdeBackendChoice::Integrator,
        ..GenericOdeSolverPolicy::default()
    };
    policy.tolerances.rtol = 1e-10;
    policy.tolerances.atol = 1e-12;
    policy
}

fn regimens(administration: &str, instantaneous: bool, infusion: bool) -> Vec<Value> {
    let mut regimens = Vec::new();
    if instantaneous {
        regimens.extend([
        json!({"administration": administration, "amount": 100.0, "interval": 12.0, "mode": "replace"}),
        json!({
            "administration": administration, "amount": 100.0, "interval": 12.0, "mode": "replace",
            "lag": 2.5, "bioavailability": 0.7
        }),
        ]);
    }
    if infusion {
        regimens.push(json!({
            "administration": administration, "amount": 100.0, "duration": 3.0, "interval": 12.0,
            "mode": "replace"
        }));
        // 30 h of infusion every 12 h, late by 5 h: two or three run at once.
        regimens.push(json!({
            "administration": administration, "amount": 100.0, "rate": 100.0 / 30.0,
            "interval": 12.0, "lag": 5.0, "mode": "replace"
        }));
    }
    regimens
}

const SAMPLES: [f64; 4] = [0.5, 4.0, 11.0, 40.0];

/// The kernel, the route, whether it takes instantaneous doses and infusions by it, and the length
/// of the explicit history (long enough that what it leaves out is under rounding).
#[test]
fn linear_kernels_agree_with_a_long_explicit_history_to_fourth_order() {
    let cases = [
        (
            "one_compartment_oral.model.json",
            "extravascular",
            true,
            false,
            30,
        ),
        ("two_compartment_iv_bolus.model.json", "iv", true, true, 60),
        (
            "mammillary_three_compartment.model.json",
            "iv",
            false,
            true,
            160,
        ),
        (
            "mammillary_multi_depot_absorption.model.json",
            "extravascular",
            true,
            false,
            40,
        ),
        (
            "mammillary_multi_route_depot.model.json",
            "extravascular",
            true,
            false,
            320,
        ),
        (
            "two_compartment_matrix_exponential.model.json",
            "iv",
            true,
            true,
            60,
        ),
        (
            "generic_ode_multi_route.model.json",
            "extravascular",
            true,
            true,
            60,
        ),
    ];
    std::thread::scope(|scope| {
        for (name, administration, instantaneous, infusion, doses) in cases {
            scope.spawn(move || {
                let plan = compile(&fixture(name));
                for regimen in regimens(administration, instantaneous, infusion) {
                    let pair = pair(&regimen, doses, &SAMPLES, &[]);
                    agree(
                        &format!("{name} {regimen}"),
                        &plan,
                        &pair,
                        GenericOdeSolverPolicy::default(),
                        1e-9,
                    );
                }
            });
        }
    });
}

/// `SS = 2`: earlier doses, an infusion of theirs still running included, continue under the
/// added regimen. A reset that replaced, or that cancelled what was running, misses.
#[test]
fn add_is_superposition_over_what_earlier_doses_left() {
    let plan = compile(&fixture("two_compartment_iv_bolus.model.json"));
    let regimen = json!({
        "administration": "iv", "amount": 80.0, "duration": 2.0, "interval": 12.0, "mode": "add"
    });
    let earlier = vec![(
        715.0,
        0,
        json!({"kind": "dose", "administration": "iv", "amount": 500.0, "duration": 10.0}),
    )];
    let pair = pair(&regimen, 60, &SAMPLES, &earlier);
    agree("add", &plan, &pair, GenericOdeSolverPolicy::default(), 1e-9);
}

/// Both backends of a system proved affine, and a Michaelis-Menten system no backend has in
/// closed form, by the certified Newton solve.
#[test]
fn a_generic_ode_on_the_integrator_agrees_and_a_nonlinear_one_does() {
    let affine = compile(&fixture("generic_ode_multi_route.model.json"));
    let bolus = &regimens("iv", true, true)[..3];
    for regimen in bolus {
        let pair = pair(regimen, 40, &SAMPLES, &[]);
        agree(
            "affine on the integrator",
            &affine,
            &pair,
            integrator(),
            1e-5,
        );
    }
    let mut package = fixture("generic_ode_michaelis_menten_linear_algebra.model.json");
    set(&mut package, "VMAX", 25.0);
    let nonlinear = compile(&package);
    let mut rows = regimens("iv", true, true);
    // Two infusions at a time on a saturable elimination: superposition would miss.
    rows.push(json!({
        "administration": "iv", "amount": 150.0, "duration": 15.0, "interval": 12.0,
        "mode": "replace"
    }));
    for regimen in rows {
        let pair = pair(&regimen, 40, &SAMPLES, &[]);
        agree(
            &format!("nonlinear {regimen}"),
            &nonlinear,
            &pair,
            integrator(),
            1e-5,
        );
    }
}

/// The constant infusion of a nonlinear system settles where elimination equals the rate.
#[test]
fn a_constant_infusion_settles_where_elimination_equals_it() {
    let plan = compile(&fixture(
        "generic_ode_michaelis_menten_linear_algebra.model.json",
    ));
    let rate = 25.0;
    let records = [
        (
            0.0,
            1,
            reset(json!({"administration": "iv", "rate": rate, "mode": "replace"})),
        ),
        (0.0, 2, observe()),
    ];
    let found = jets(&plan, &subject(&records), &[0.0], integrator());
    // `VMAX x / (KM + x) = r`: `x = r KM / (VMAX - r)`, and `dx/dlog VMAX = -x VMAX / (VMAX - r)`.
    let x = rate * 80.0 / (40.0 - rate);
    close(&found[0], &[x], 1e-9);
    let slope = -x * 40.0 / (40.0 - rate);
    close(&found[1], &[slope, x, slope], 1e-9);
}

#[track_caller]
fn refusal(plan: &ExecutableModelPlan, records: &[(f64, i32, Value)]) -> String {
    match predictions(plan, &subject(records), integrator()) {
        Err(message) => message,
        Ok(values) => panic!("not refused, and gave {values:?}: {records:?}"),
    }
}

#[test]
fn what_has_no_periodic_state_or_no_solver_is_refused_by_name() {
    let mut package = fixture("generic_ode_michaelis_menten_linear_algebra.model.json");
    set(&mut package, "VMAX", 5.0);
    let slow = compile(&package);
    let regimen = |amount: f64, mode: &str| {
        reset(json!({"administration": "iv", "amount": amount, "interval": 12.0, "mode": mode}))
    };
    // 100 mg every 12 h where at most 60 mg can leave.
    let message = refusal(
        &slow,
        &[(0.0, 1, regimen(100.0, "replace")), (0.0, 2, observe())],
    );
    assert!(message.contains("no periodic state"), "{message}");
    let message = refusal(
        &slow,
        &[(0.0, 1, regimen(10.0, "add")), (0.0, 2, observe())],
    );
    assert!(message.contains("superposition"), "{message}");
    for (name, administration, what) in [
        (
            "one_compartment_michaelis_menten_multi_dose.model.json",
            "iv",
            "Michaelis-Menten",
        ),
        (
            "one_compartment_transit_fixed_n.model.json",
            "extravascular",
            "transit absorption",
        ),
        (
            "generic_ode_transit_fixed_n.model.json",
            "extravascular",
            "transit",
        ),
    ] {
        let plan = compile(&fixture(name));
        let mut event = regimen(100.0, "replace");
        event["steady_state"]["administration"] = json!(administration);
        let message = refusal(&plan, &[(0.0, 1, event), (1.0, 2, observe())]);
        assert!(message.contains(what), "{name}: {message}");
        assert!(message.contains("#495"), "{name}: {message}");
    }
}

/// Value and derivatives to third order of an oracle, laid out as [`jets`] lays out a prediction's.
fn laid_out(oracle: &Jet3) -> Vec<Vec<f64>> {
    let mut orders = vec![vec![oracle.v], oracle.g.clone(), Vec::new(), Vec::new()];
    for i in 0..oracle.m {
        for j in 0..=i {
            orders[2].push(oracle.h_at(i, j));
            for k in 0..=j {
                orders[3].push(oracle.t_at(i, j, k));
            }
        }
    }
    orders
}

/// `value exp(log-coordinate at + effect at)`, the fixtures' individual parameters.
fn individual(m: usize, value: f64, at: usize, effect: Option<(usize, f64)>) -> Jet3 {
    let mut log = Jet3::variable(m, at, mantra_types::math::ln(value));
    if let Some((at, value)) = effect {
        log = log.add(&Jet3::variable(m, at, value));
    }
    log.exp()
}

/// The two closed forms of `mantra-reference`, to third order: an oral regimen with a lag and a
/// bioavailability, and the trough of a saturable elimination. The second is where a periodic
/// state with the derivatives of its iterations, or of a linearization, is wrong.
#[test]
fn the_closed_form_oracles_agree_to_third_order() {
    let eta = [0.2, -0.1, 0.15];
    let plan = compile(&fixture("one_compartment_oral.model.json"));
    let regimen = json!({
        "administration": "extravascular", "amount": 100.0, "interval": 12.0, "lag": 1.5,
        "bioavailability": 0.8, "mode": "replace"
    });
    let records = [
        (0.0, 1, reset(regimen.clone())),
        (0.0, 2, dose(&regimen)),
        (0.0, 3, observe()),
        (4.0, 0, observe()),
    ];
    let found = jets(
        &plan,
        &subject(&records),
        &eta,
        GenericOdeSolverPolicy::default(),
    );
    let value = |id: &str| {
        let parameters = &plan.model.parameters;
        parameters.iter().find(|p| p.id.0 == id).unwrap().value
    };
    let of = |id: &str, at: usize| individual(6, value(id), at, Some((3 + at, eta[at])));
    let (cl, v, ka) = (of("CL", 0), of("V", 1), of("Ka", 2));
    let k = cl.div(&v);
    // At the record the last implied dose arrived 10.5 h ago; at 4 h the record's own did, 2.5 h ago.
    let rows: Vec<Vec<Vec<f64>>> = [10.5, 2.5]
        .map(|since| laid_out(&oral_cycle(&ka, &k, 80.0, 12.0, since).div(&v)))
        .into();
    for order in 0..=3 {
        let expected: Vec<f64> = rows.iter().flat_map(|row| row[order].clone()).collect();
        let difference = apart(&found[order], &expected);
        assert!(difference < 1e-10, "oral, order {order}: {difference:e}");
    }

    let plan = compile(&fixture(
        "generic_ode_michaelis_menten_linear_algebra.model.json",
    ));
    let regimen =
        json!({"administration": "iv", "amount": 150.0, "interval": 12.0, "mode": "replace"});
    let records = [(0.0, 1, reset(regimen)), (0.0, 2, observe())];
    let found = jets(&plan, &subject(&records), &[0.2], integrator());
    let trough = michaelis_menten_trough(
        &individual(3, 40.0, 0, Some((2, 0.2))),
        &individual(3, 80.0, 1, None),
        150.0,
        12.0,
    );
    for (order, expected) in laid_out(&trough).iter().enumerate() {
        let difference = apart(&found[order], expected);
        assert!(
            difference < 1e-7 * 10.0_f64.powi(order as i32),
            "Michaelis-Menten, order {order}: {difference:e}"
        );
    }
}

/// The fixture with `dose_values.lag` an individual parameter, on a closed-form kernel or on the
/// integrator's.
fn with_a_model_lag(name: &str, hours: f64) -> ExecutableModelPlan {
    let mut package = fixture(name);
    let model = &mut package["scientific_model"];
    model["parameters"].as_array_mut().unwrap().push(json!({
        "id": "TLAG", "value": hours, "unit": {"symbol": "h"}, "domain": "positive",
        "role": "structural"
    }));
    model["individual_parameters"]
        .as_array_mut()
        .unwrap()
        .push(json!({
            "id": "TLAG_i", "unit": {"symbol": "h"}, "expression": {"op": "fixed", "id": "TLAG"}
        }));
    model["dose_values"] = json!({"lag": {"source": "individual", "id": "TLAG_i"}});
    compile(&package)
}

/// A replacing reset cancels what is still on its way or running: a dose whose lag the model
/// gives, and the infusions an earlier steady state left. The derivatives with respect to the
/// lag say so too. An integrated `generic_ode` does not cancel a moving dose and says that.
#[test]
fn a_replacing_reset_cancels_what_is_on_its_way() {
    let regimen =
        json!({"administration": "iv", "amount": 60.0, "interval": 12.0, "mode": "replace"});
    let earlier = (
        0.0,
        0,
        json!({"kind": "dose", "administration": "iv", "amount": 500.0}),
    );
    let own = [
        (1.0, 1, reset(regimen.clone())),
        (1.0, 2, dose(&regimen)),
        (6.0, 0, observe()),
        (13.0, 0, observe()),
    ];
    let with: Vec<_> = std::iter::once(earlier).chain(own.clone()).collect();
    let name = "two_compartment_iv_bolus.model.json";
    let plan = with_a_model_lag(name, 3.0);
    let policy = GenericOdeSolverPolicy::default();
    let found = jets(&plan, &subject(&with), &[0.1], policy);
    let expected = jets(&plan, &subject(&own), &[0.1], policy);
    for (found, expected) in found.iter().zip(&expected) {
        assert!(apart(found, expected) < 1e-12);
    }
    let message = refusal(&plan, &with);
    assert!(
        message.contains("would cancel an earlier dose"),
        "{message}"
    );
    // With the earlier dose long arrived there is nothing to cancel, on either backend.
    let late: Vec<_> = with
        .iter()
        .map(|(time, order, event)| {
            let shift = if *time > 0.0 { 200.0 } else { 0.0 };
            (time + shift, *order, event.clone())
        })
        .collect();
    let on_integrator = jets(&plan, &subject(&late), &[0.1], integrator());
    for (order, (found, expected)) in on_integrator.iter().zip(&expected).enumerate() {
        let difference = apart(found, expected);
        assert!(difference < 1e-6, "order {order}: {difference:e}");
    }

    // Two steady states whose implied infusions overlap: the second ends the first's.
    let plan = compile(&fixture(name));
    let overlapping = |amount: f64| {
        json!({"administration": "iv", "amount": amount, "duration": 30.0, "interval": 12.0,
            "mode": "replace"})
    };
    let second = [
        (5.0, 1, reset(overlapping(90.0))),
        (5.0, 2, dose(&overlapping(90.0))),
        (9.0, 0, observe()),
        (40.0, 0, observe()),
    ];
    let first = [
        (0.0, 1, reset(overlapping(400.0))),
        (0.0, 2, dose(&overlapping(400.0))),
    ];
    let both: Vec<_> = first.into_iter().chain(second.clone()).collect();
    for solver in [policy, integrator()] {
        let found = jets(&plan, &subject(&both), &[0.1], solver);
        let expected = jets(&plan, &subject(&second), &[0.1], solver);
        for (order, (found, expected)) in found.iter().zip(&expected).enumerate() {
            let difference = apart(found, expected);
            assert!(difference < 1e-6, "order {order}: {difference:e}");
        }
    }
}

/// `CL_i` with an occasion effect beside its own, a new occasion at every dose.
fn with_occasions(name: &str) -> ExecutableModelPlan {
    let mut package = fixture(name);
    let model = &mut package["scientific_model"];
    model["random_effects"].as_array_mut().unwrap().push(json!({
        "id": "IOV", "effects": ["KAPPA_CL"], "covariance": [[0.04]],
        "level": {"occasion": {"trigger": {"kind": "dose"}, "sharing": {"mode": "independent"},
            "before_first_boundary": "own_occasion"}}
    }));
    for parameter in model["individual_parameters"].as_array_mut().unwrap() {
        if parameter["id"] == "CL_i" {
            parameter["expression"]["args"][1]["arg"] = json!({"op": "add", "args": [
                {"op": "random_effect", "id": "ETA_CL"},
                {"op": "random_effect", "id": "KAPPA_CL"}]});
        }
    }
    compile(&package)
}

/// Two steady states 48 h apart, each with its own dose and observations.
fn two_visits(administration: &str, history: Option<&str>) -> Vec<(f64, i32, Value)> {
    let mut regimen = json!({
        "administration": administration, "amount": 100.0, "interval": 12.0, "mode": "replace"
    });
    if let Some(history) = history {
        regimen["history"] = json!(history);
    }
    let visit = |at: f64| {
        [
            (at, 1, reset(regimen.clone())),
            (at, 2, dose(&regimen)),
            (at + 3.0, 0, observe()),
            (at + 11.0, 0, observe()),
        ]
    };
    visit(0.0).into_iter().chain(visit(48.0)).collect()
}

/// Holds visit by visit against the plan without occasions at that visit's own clearance effect.
/// `columns` gives, for each visit, the latent coordinates that move its clearance.
#[track_caller]
fn by_visit(
    name: &str,
    found: &[PredictionSecondOrderSensitivity],
    plain: impl Fn(usize) -> Vec<PredictionSecondOrderSensitivity>,
    clearance: usize,
    columns: [&[usize]; 2],
    tolerance: f64,
) {
    assert_eq!(found.len(), 4, "{name}");
    for (index, row) in found.iter().enumerate() {
        let visit = index / 2;
        let reference = &plain(visit)[index % 2];
        let near = |found: f64, expected: f64, what: &str| {
            assert!(
                (found - expected).abs() <= tolerance * expected.abs().max(1e-2),
                "{name}, observation {index}, {what}: {found} against {expected}"
            );
        };
        near(
            row.prediction.prediction,
            reference.prediction.prediction,
            "value",
        );
        let (slope, bend) = (
            reference.eta_gradient[clearance],
            reference.eta_hessian[clearance][clearance],
        );
        for (other, own) in columns.iter().enumerate() {
            for &column in own
                .iter()
                .filter(|column| !columns[1 - other].contains(column))
            {
                let expected = if other == visit { slope } else { 0.0 };
                near(row.eta_gradient[column], expected, "slope");
                let expected = if other == visit { bend } else { 0.0 };
                near(row.eta_hessian[column][column], expected, "bend");
            }
        }
    }
}

/// A steady-state row takes the occasion its own dose opens, on every kernel with an occasion
/// loop and under lumped effects, and only where the events declare that the effect held for the
/// implied doses. A reset left in the occasion before it would hold the first visit's clearance
/// at the second, and open an occasion of its own before the first.
#[test]
fn a_steady_state_row_takes_its_own_doses_occasion() {
    let kappa = [0.3, -0.35];
    for (name, administration, solver, tolerance) in [
        (
            "one_compartment_oral.model.json",
            "extravascular",
            GenericOdeSolverPolicy::default(),
            1e-10,
        ),
        (
            "mammillary_two_compartment.model.json",
            "iv",
            GenericOdeSolverPolicy::default(),
            1e-10,
        ),
        (
            "two_compartment_matrix_exponential.model.json",
            "iv",
            GenericOdeSolverPolicy::default(),
            1e-10,
        ),
        (
            "two_compartment_iv_bolus.model.json",
            "iv",
            integrator(),
            1e-5,
        ),
    ] {
        let plan = with_occasions(name);
        let rule = &plan.occasion_block.as_ref().unwrap();
        let rule = rule.observed_rule("the test").unwrap();
        let events = subject(&two_visits(administration, Some("held_at_record")));
        let schedule = build_subject_schedule(rule, &events).unwrap();
        assert_eq!(schedule.group_count(), 2, "{name}");
        let effects = plan.eta_ids.len();
        let mut latent = vec![0.0; effects];
        latent[0] = 0.1;
        latent.extend(kappa);
        let found = simulate_subject_occasion_aware_with_second_order_sensitivities(
            &plan, &events, &schedule, &latent, solver,
        )
        .unwrap();
        let without = compile(&fixture(name));
        let one = subject(&two_visits(administration, None)[..4]);
        let plain = |visit: usize| {
            let mut eta = vec![0.0; effects];
            eta[0] = 0.1 + kappa[visit];
            simulate_subject_with_second_order_sensitivities(&without, &one, &eta, solver).unwrap()
        };
        by_visit(
            name,
            &found,
            plain,
            0,
            [&[effects], &[effects + 1]],
            tolerance,
        );

        let undeclared = subject(&two_visits(administration, None));
        let refused = simulate_subject_occasion_aware_with_second_order_sensitivities(
            &plan,
            &undeclared,
            &schedule,
            &latent,
            solver,
        )
        .unwrap_err()
        .to_string();
        assert!(refused.contains("held_at_record"), "{name}: {refused}");
    }

    let plan = compile(&fixture("one_compartment_oral_iov_lumped.model.json"));
    let events = subject(&two_visits("extravascular", Some("held_at_record")));
    let eta = [0.0, 0.0, kappa[0], kappa[1], 0.0];
    let found =
        simulate_subject_with_iov_lumped_second_order_sensitivities(&plan, &events, &eta).unwrap();
    // The same model with every occasion's effect at one value has no boundary to misplace.
    let one = subject(&two_visits("extravascular", Some("held_at_record"))[..4]);
    let plain = |visit: usize| {
        let value = kappa[visit];
        let eta = [0.0, 0.0, value, value, value];
        simulate_subject_with_iov_lumped_second_order_sensitivities(&plan, &one, &eta).unwrap()
    };
    by_visit("lumped", &found, plain, 2, [&[2], &[3]], 1e-10);
    assert!(found.iter().all(|row| row.eta_gradient[4] == 0.0));
}

/// The population objective over steady-state subjects at one, two and eight threads, to the bit.
#[test]
fn a_population_at_steady_state_is_thread_invariant() {
    for (name, administration) in [
        ("one_compartment_oral.model.json", "extravascular"),
        (
            "generic_ode_michaelis_menten_linear_algebra.model.json",
            "iv",
        ),
    ] {
        let plan = compile(&fixture(name));
        let mut row = 0;
        let mut records = Vec::new();
        for index in 0..8 {
            let regimen = json!({
                "administration": administration, "amount": 60.0 + 10.0 * index as f64,
                "interval": 12.0, "mode": "replace"
            });
            let own = [
                (0.0, 1, reset(regimen.clone())),
                (0.0, 2, dose(&regimen)),
                (2.0, 0, observe()),
                (11.0, 0, observe()),
            ];
            let own = subject(&own);
            let at = predictions(&plan, &own, GenericOdeSolverPolicy::default()).unwrap();
            let mut seen = at.iter();
            for (time, order, mut event) in [
                (0.0, 1, reset(regimen.clone())),
                (0.0, 2, dose(&regimen)),
                (2.0, 0, observe()),
                (11.0, 0, observe()),
            ] {
                if event["kind"] == "observation" {
                    let sign = if index % 2 == 0 { 1.1 } else { 0.92 };
                    event["value"] = json!(seen.next().unwrap() * sign);
                }
                event["subject"] = json!(format!("s{index}"));
                event["time"] = json!(time);
                event["order"] = json!(order);
                event["source_row"] = json!(row);
                row += 1;
                records.push(event);
            }
        }
        let document: CanonicalEventDocument = serde_json::from_value(json!({
            "schema_version": "mantra.events/v1alpha5",
            "units": {"time": "h", "amount": "mg", "concentration": "mg/L"},
            "records": records,
        }))
        .unwrap();
        let population = compile_event_document(&document).unwrap();
        let run = |threads: usize| {
            let policy = RuntimePolicy {
                num_threads: Some(threads),
                ..RuntimePolicy::default()
            };
            let result = mantra_engine::evaluate_population(&plan, &population, &policy).unwrap();
            assert_eq!(result.failed_subjects, 0, "{name}");
            serde_json::to_string(&result).unwrap()
        };
        let one = run(1);
        for threads in [2, 8] {
            assert_eq!(one, run(threads), "{name} at {threads} threads");
        }
    }
}
