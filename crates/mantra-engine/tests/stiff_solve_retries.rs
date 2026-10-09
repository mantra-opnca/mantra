//! The default `generic_ode` steppers on a stiff model (issue #270): target-mediated disposition
//! with binding from 4,000 to 80 million times faster than elimination.
//!
//! Four things stopped these solves, each reported as if the model had diverged:
//!
//! - diffsol counts Newton convergence failures over the whole life of a solver and stopped a
//!   solve past fifty of them (`ode::tests::a_solve_may_retry_newton_as_often_as_it_may_step`).
//! - The third- and fourth-order solves were handed a block-diagonal Newton matrix where the true
//!   one is block lower triangular. On a stiff model the iteration then fails at every step size
//!   the error test would allow, and the retries set the step count until it passes the budget.
//!   A solve whose iteration has failed is now solved on the exact matrix.
//! - diffsol's smallest step is `1e-13` in the model's time unit, and a first-order solve whose
//!   states leave zero at `1e7` per unit time needs smaller first steps.
//! - diffsol stops a step that fails its error test forty times in a row, and a step grown to the
//!   slow time scale needs more shrinks than that when the receptor comes free.

use mantra_data::{compile_events, DoseAdministration, EventKind, EventRecord, SubjectEvents};
use mantra_engine::{
    simulate_subject_with_joint_higher_order_sensitivities, simulate_subject_with_sensitivities,
    telemetry,
};
use mantra_model::{
    load_model_package, ExecutableModelPlan, GenericOdeSolverMethod, GenericOdeSolverPolicy,
    GradingPolicy,
};
use mantra_types::{SemanticId, SubjectId};
use serde_json::{json, Value};

/// Target-mediated disposition: the ligand binds its receptor at `20 * speed` per unit of
/// ligand and time, is released at `2 * speed`, and is eliminated at 0.05.
fn plan(speed: f64) -> ExecutableModelPlan {
    let fixed = |id: &str| json!({"op": "fixed", "id": id});
    let ind = |id: &str| json!({"op": "individual", "id": id});
    let state = |id: &str| json!({"op": "state", "id": id});
    let mul = |args: Vec<Value>| json!({"op": "multiply", "args": args});
    let sub = |left: Value, right: Value| json!({"op": "subtract", "left": left, "right": right});
    let add = |args: Vec<Value>| json!({"op": "add", "args": args});
    let with_effect = |name: &str, typical: &str, effect: &str| {
        json!({"id": name, "unit": {"symbol": "1"}, "expression": mul(vec![fixed(typical),
            json!({"op": "exp", "arg": {"op": "random_effect", "id": effect}})])})
    };
    let plain = |name: &str, typical: &str| json!({"id": name, "unit": {"symbol": "1"}, "expression": fixed(typical)});
    let parameter = |id: &str, value: f64, role: &str| {
        json!({"id": id, "value": value, "unit": {"symbol": "1"},
               "domain": if role == "residual" { "nonnegative" } else { "positive" }, "role": role})
    };
    let binding = mul(vec![ind("kon"), state("Ligand"), state("Receptor")]);
    let release = mul(vec![ind("koff"), state("Complex")]);
    let package = json!({
        "schema_version": "mantra.model-package/v1alpha5",
        "scientific_model": {
            "id": "stiff-binding",
            "parameters": [
                parameter("KEL", 0.05, "structural"), parameter("R0", 10.0, "structural"),
                parameter("KON", 20.0 * speed, "structural"),
                parameter("KOFF", 2.0 * speed, "structural"),
                parameter("KINT", 0.1, "structural"), parameter("KDEG", 0.2, "structural"),
                parameter("SIG_PROP", 0.15, "residual")
            ],
            "random_effects": [{"id": "IIV", "effects": ["ETA_KEL", "ETA_R0"],
                                "covariance": [[0.09, 0.0], [0.0, 0.09]]}],
            "individual_parameters": [
                with_effect("kel", "KEL", "ETA_KEL"), with_effect("r0", "R0", "ETA_R0"),
                plain("kon", "KON"), plain("koff", "KOFF"), plain("kint", "KINT"), plain("kdeg", "KDEG")
            ],
            "components": [{
                "kind": "generic_ode", "id": "PK", "compartments": ["Ligand", "Receptor", "Complex"],
                "derivatives": [
                    add(vec![sub(release.clone(), binding.clone()),
                             json!({"op": "negate", "arg": mul(vec![ind("kel"), state("Ligand")])})]),
                    add(vec![sub(release.clone(), binding.clone()),
                             mul(vec![ind("kdeg"), sub(ind("r0"), state("Receptor"))])]),
                    sub(binding, mul(vec![add(vec![ind("koff"), ind("kint")]), state("Complex")]))
                ],
                "dosing": {"mode": "direct", "dose_compartment": "Ligand"},
                "initial_state": {"Receptor": {"source": "individual", "id": "r0"}}
            }],
            "endpoints": [{"id": "LIGAND", "component": "PK", "prediction": {"compartment": {"id": "Ligand"}},
                           "likelihood": {"kind": "proportional_normal", "sigma_prop": "SIG_PROP"}}]
        },
        "data_bindings": [], "capability_requirements": [], "extensions": {}
    });
    load_model_package(&serde_json::to_vec(&package).unwrap())
        .unwrap()
        .package
        .compile()
        .unwrap()
}

/// One dose and its samples.
fn subject(dose: f64, times: &[f64]) -> SubjectEvents {
    let record = |time: f64, row: usize, event: EventKind| EventRecord {
        endpoint: matches!(event, EventKind::Observation { .. })
            .then(|| SemanticId("LIGAND".into())),
        subject: SubjectId("one".into()),
        time,
        order: None,
        source_row: row,
        event,
    };
    let mut records = vec![record(
        0.0,
        0,
        EventKind::Dose {
            administration: DoseAdministration::Iv,
            amount: Some(dose),
            rate: None,
            duration: None,
            lag: None,
            bioavailability: None,
            tags: Default::default(),
        },
    )];
    for (row, &time) in times.iter().enumerate() {
        records.push(record(time, row + 1, EventKind::Observation { value: 1.0 }));
    }
    compile_events(&records).unwrap().subjects.remove(0)
}

/// A dose at the receptor's capacity times ten, sampled after binding has equilibrated and late
/// into the slow tail: the subject of the issue.
fn late_sampled() -> SubjectEvents {
    subject(100.0, &[0.13, 0.4, 1.0, 1.5, 4.7, 12.9, 22.1, 68.0])
}

/// A dose three hundred times the receptor's capacity, sampled from the binding phase on, twelve
/// times evenly on a log scale.
fn high_dose(speed: f64) -> SubjectEvents {
    let first = 0.002 / speed;
    let times: Vec<f64> = (0..12)
        .map(|k| first * (56.0 / first).powf((k as f64 + 0.5) / 12.0))
        .collect();
    subject(3000.0, &times)
}

const ETA: [f64; 2] = [0.18, 0.29];

/// The fourth-order pass's numbers by derivative order, per record.
fn fourth_order(
    plan: &ExecutableModelPlan,
    subject: &SubjectEvents,
    solver: GenericOdeSolverPolicy,
) -> mantra_types::Result<Vec<Vec<Vec<f64>>>> {
    Ok(simulate_subject_with_joint_higher_order_sensitivities(
        plan,
        subject,
        &ETA,
        GradingPolicy::Hessian,
        solver,
    )?
    .into_iter()
    .map(|row| {
        vec![
            vec![row.dual.value],
            row.dual.d1.clone(),
            row.dual.d2.as_flat_slice().to_vec(),
            row.dual.d3.as_packed_slice().to_vec(),
            row.dual.d4.as_packed_slice().to_vec(),
        ]
    })
    .collect())
}

/// The first-order pass's numbers by derivative order, per record.
fn first_order(
    plan: &ExecutableModelPlan,
    subject: &SubjectEvents,
    solver: GenericOdeSolverPolicy,
) -> mantra_types::Result<Vec<Vec<Vec<f64>>>> {
    first_order_at(plan, subject, &ETA, solver)
}

fn first_order_at(
    plan: &ExecutableModelPlan,
    subject: &SubjectEvents,
    eta: &[f64],
    solver: GenericOdeSolverPolicy,
) -> mantra_types::Result<Vec<Vec<Vec<f64>>>> {
    Ok(
        simulate_subject_with_sensitivities(plan, subject, eta, solver)?
            .into_iter()
            .map(|row| {
                vec![
                    vec![row.prediction.prediction],
                    row.fixed_log_derivatives
                        .iter()
                        .chain(&row.eta_derivatives)
                        .copied()
                        .collect(),
                ]
            })
            .collect(),
    )
}

/// The largest difference of two passes at each derivative order, over the largest magnitude of
/// that order over the records.
fn apart(pass: &[Vec<Vec<f64>>], other: &[Vec<Vec<f64>>]) -> Vec<f64> {
    assert_eq!(pass.len(), other.len());
    (0..pass[0].len())
        .map(|order| {
            let (mut apart, mut size) = (0.0_f64, 0.0_f64);
            for (row, wanted) in pass.iter().zip(other) {
                assert_eq!(row[order].len(), wanted[order].len());
                for (a, b) in row[order].iter().zip(&wanted[order]) {
                    apart = apart.max((a - b).abs());
                    size = size.max(b.abs());
                }
            }
            apart / size
        })
        .collect()
}

/// The Rosenbrock stepper at every order above the value: no Newton iteration, an exact jet
/// linear solve, and its own step control.
fn rosenbrock() -> GenericOdeSolverPolicy {
    GenericOdeSolverPolicy {
        first_order: GenericOdeSolverMethod::Rodas4Jet,
        higher_order: GenericOdeSolverMethod::Rodas4Jet,
        ..GenericOdeSolverPolicy::default()
    }
}

/// Runs `pass` and returns it with the steps and the Newton convergence failures it took.
fn counted<R>(pass: impl FnOnce() -> R) -> (R, u64, u64) {
    telemetry::enable();
    telemetry::reset();
    let result = pass();
    let snapshot = telemetry::snapshot();
    telemetry::disable();
    (
        result,
        snapshot.by_order.iter().map(|order| order.steps).sum(),
        snapshot
            .by_order
            .iter()
            .map(|order| order.newton_failures)
            .sum(),
    )
}

/// Telemetry is one process-wide switch.
static TELEMETRY: std::sync::Mutex<()> = std::sync::Mutex::new(());

#[test]
fn a_fourth_order_solve_whose_newton_iteration_fails_is_solved_on_the_exact_matrix() {
    let _held = TELEMETRY
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    // The subject of the issue. On the block-diagonal matrix alone its pass takes 84 retries in
    // 2,812 steps: one every thirty-three steps, each followed by a step 0.3 times as long.
    let (plan, subject) = (plan(1.0), late_sampled());
    let (default, steps, retries) =
        counted(|| fourth_order(&plan, &subject, GenericOdeSolverPolicy::default()).unwrap());
    assert!(retries >= 1, "the pass no longer meets a Newton failure");
    assert!(
        retries * 40 < steps,
        "{retries} retries in {steps} steps: the exact matrix did not take over"
    );
    for (order, apart) in apart(
        &default,
        &fourth_order(&plan, &subject, rosenbrock()).unwrap(),
    )
    .into_iter()
    .enumerate()
    {
        assert!(apart < 1e-6, "order {order}: {apart:.3e}");
    }
}

#[test]
fn a_fourth_order_solve_stays_inside_its_step_budget_as_binding_gets_faster() {
    let _held = TELEMETRY
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    // On the block-diagonal matrix this subject's pass exceeds its 5,000 steps at every one of
    // these speeds. The step count must not grow with the speed.
    let mut taken = Vec::new();
    for speed in [1.0, 8.0, 64.0] {
        let (plan, subject) = (plan(speed), high_dose(speed));
        let (default, steps, _) =
            counted(|| fourth_order(&plan, &subject, GenericOdeSolverPolicy::default()));
        let default = default.unwrap_or_else(|error| panic!("speed {speed}: {error}"));
        for (order, apart) in apart(
            &default,
            &fourth_order(&plan, &subject, rosenbrock()).unwrap(),
        )
        .into_iter()
        .enumerate()
        {
            assert!(apart < 1e-6, "speed {speed}, order {order}: {apart:.3e}");
        }
        taken.push(steps);
    }
    assert!(
        taken[2] < 2 * taken[0],
        "steps at 1x, 8x and 64x: {taken:?}"
    );
}

#[test]
fn a_first_order_solve_starts_where_binding_needs_steps_below_diffsols_floor() {
    // At 64x the complex leaves zero at 38 million per unit time, and holding it to the absolute
    // tolerance takes first steps under diffsol's floor of 1e-13: the solve stopped at time zero.
    let (plan, subject) = (plan(64.0), high_dose(64.0));
    let default = first_order(&plan, &subject, GenericOdeSolverPolicy::default()).unwrap();
    for (order, apart) in apart(
        &default,
        &first_order(&plan, &subject, rosenbrock()).unwrap(),
    )
    .into_iter()
    .enumerate()
    {
        assert!(apart < 1e-6, "order {order}: {apart:.3e}");
    }
}

#[test]
fn a_first_order_solve_shrinks_its_step_as_often_as_a_transition_needs() {
    // One subject of a simulated data set of the 64x fixture, at its conditional mode. Its samples
    // leave a gap from 4.2 to 11.9, the step grows across it, and at 9.4 the ligand is used up
    // and the receptor comes free at the binding rate. diffsol stopped the step after forty
    // failed error tests in a row, and the fit of that data set did not start.
    let times = [
        8.348313023590205e-05,
        0.00017425057998848745,
        0.0006237693559021124,
        0.00311251492128287,
        0.006083278480940737,
        0.023144478560564473,
        0.0954792836873811,
        0.4514312181898078,
        0.6955515884956256,
        4.154967346314658,
        11.864454101392738,
        36.18190497007385,
    ];
    let (plan, subject) = (plan(64.0), subject(3000.0, &times));
    let eta = [0.39623040292943085, 0.007753176393084141];
    let default = first_order_at(&plan, &subject, &eta, GenericOdeSolverPolicy::default()).unwrap();
    for (order, apart) in apart(
        &default,
        &first_order_at(&plan, &subject, &eta, rosenbrock()).unwrap(),
    )
    .into_iter()
    .enumerate()
    {
        assert!(apart < 1e-6, "order {order}: {apart:.3e}");
    }
}

#[test]
fn a_directional_solve_needs_no_exact_matrix_as_binding_gets_faster() {
    let _held = TELEMETRY
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    // The directional solves run Newton on the block-diagonal matrix alone. What it leaves out
    // there is one level deep, and the iteration absorbs it: the late-sampled subject meets
    // Newton failures at every speed and its step count does not grow with them.
    let mut late_steps = Vec::new();
    for speed in [1.0, 8.0, 64.0] {
        let plan = plan(speed);
        for (late, subject) in [(true, late_sampled()), (false, high_dose(speed))] {
            let reference = first_order(&plan, &subject, rosenbrock()).unwrap();
            let width = reference[0][1].len();
            let directions: Vec<Vec<f64>> = (0..width)
                .map(|k| (0..width).map(|j| if j == k { 1.0 } else { 0.3 }).collect())
                .collect();
            let (rows, steps, retries) = counted(|| {
                mantra_engine::simulate_subject_with_directional_sensitivities(
                    &plan,
                    &subject,
                    &ETA,
                    &directions,
                    GenericOdeSolverPolicy::default(),
                )
            });
            let rows = rows.unwrap_or_else(|error| panic!("speed {speed}: {error}"));
            let (mut apart, mut size) = (0.0_f64, 0.0_f64);
            for (row, wanted) in rows.iter().zip(&reference) {
                for (derivative, direction) in row.directional_derivatives.iter().zip(&directions) {
                    let exact: f64 = wanted[1].iter().zip(direction).map(|(g, d)| g * d).sum();
                    apart = apart.max((derivative - exact).abs());
                    size = size.max(exact.abs());
                }
            }
            assert!(apart / size < 1e-6, "speed {speed}: {:.3e}", apart / size);
            if late {
                assert!(
                    retries >= 1,
                    "speed {speed}: the solve met no Newton failure"
                );
                late_steps.push(steps);
            }
        }
    }
    assert!(
        late_steps[2] < 2 * late_steps[0],
        "steps at 1x, 8x and 64x: {late_steps:?}"
    );
}
