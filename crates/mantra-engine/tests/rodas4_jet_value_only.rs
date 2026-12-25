//! `rodas4_jet` at value-only (issue #425): the jet stepper on a jet of no derivative. Its values
//! are the first-order solve's to the bit, a tight `bdf`'s to the tolerance on stiff models, and a
//! closed form's across doses, an infusion and a reset.
use mantra_data::{compile_event_document, load_event_document, SegmentedPopulation};
use mantra_engine::{
    evaluate_population, simulate_subject, simulate_subject_with_joint_higher_order_sensitivities,
    simulate_subject_with_second_order_sensitivities, simulate_subject_with_sensitivities,
    telemetry,
};
use mantra_exec::Axis;
use mantra_model::{
    load_model_package, ExecutableModelPlan, GenericOdeBackendChoice, GenericOdeSolverMethod,
    GenericOdeSolverPolicy, GenericOdeTolerances, GradingPolicy, RuntimePolicy,
};
use mantra_types::math;
use serde_json::{json, Value};

const STIFF: &str = "validation/execution/fixtures/stiff_binding";

fn read(path: &str) -> Vec<u8> {
    let root = concat!(env!("CARGO_MANIFEST_DIR"), "/../../");
    std::fs::read(format!("{root}{path}")).unwrap()
}

fn plan_of(bytes: &[u8]) -> ExecutableModelPlan {
    let package = load_model_package(bytes).unwrap().package;
    package.compile().unwrap()
}

fn population_of(bytes: &[u8]) -> SegmentedPopulation {
    compile_event_document(&load_event_document(bytes).unwrap().document).unwrap()
}

/// A repository case by the common stem of its model and events.
fn case(stem: &str) -> (ExecutableModelPlan, SegmentedPopulation) {
    (
        plan_of(&read(&format!("{stem}.model.json"))),
        population_of(&read(&format!("{stem}.events.json"))),
    )
}

/// `method` at every order, by the integrator, at relative tolerance `rtol`.
fn policy(method: GenericOdeSolverMethod, rtol: f64) -> GenericOdeSolverPolicy {
    GenericOdeSolverPolicy {
        value_only: method,
        first_order: method,
        second_order: method,
        higher_order: method,
        backend: GenericOdeBackendChoice::Integrator,
        tolerances: GenericOdeTolerances {
            rtol,
            atol: rtol * 1e-3,
            step_budget: 200_000,
            ..GenericOdeTolerances::default()
        },
        ..GenericOdeSolverPolicy::default()
    }
}

fn bits(values: impl IntoIterator<Item = f64>) -> Vec<u64> {
    values.into_iter().map(f64::to_bits).collect()
}

/// The accepted steps, factorizations and right-hand-side evaluations a pass took.
fn work<R>(pass: impl FnOnce() -> R) -> (R, [u64; 3]) {
    let (result, recorder) = telemetry::record(pass);
    let mut total = [0; 3];
    for order in &recorder.snapshot().by_order {
        total[0] += order.steps;
        total[1] += order.linear_solver_setups;
        total[2] += order.rhs_evaluations;
    }
    (result, total)
}

/// The value-only solve takes the first-order solve's steps and gives its values to the bit, and
/// the fourth-order solve's: below eight states the dense stage matrix, above it the one over the
/// Jacobian's pattern. `rodas4`, the solve the value-only order was once taken to be, does not
/// give them, so an alias of it fails here. The second-order solve is not held: from four states
/// it factors by another formulation (`rodas4_jet_primal`).
#[test]
fn the_value_solve_is_the_first_order_solves_values_to_the_bit() {
    let mut rodas4_differs = false;
    let chain = (
        plan_of(&serde_json::to_vec(&saturable_chain(12)).unwrap()),
        population_of(&serde_json::to_vec(&chain_events()).unwrap()),
    );
    let cases = [
        case("fixtures/one_compartment_iv_bolus_michaelis_menten"),
        case(STIFF),
        case(&format!("{STIFF}_64x")),
        chain,
    ];
    for (index, (plan, population)) in cases.iter().enumerate() {
        let eta = vec![0.15; plan.eta_dimension()];
        for subject in population.subjects.iter().take(3) {
            let solver = policy(GenericOdeSolverMethod::Rodas4Jet, 1e-7);
            let values = |solver| {
                bits(
                    simulate_subject(plan, subject, &eta, solver)
                        .unwrap()
                        .iter()
                        .map(|row| row.prediction),
                )
            };
            let (value, value_work) = work(|| values(solver));
            let (first, first_work) = work(|| {
                bits(
                    simulate_subject_with_sensitivities(plan, subject, &eta, solver)
                        .unwrap()
                        .iter()
                        .map(|row| row.prediction.prediction),
                )
            });
            assert!(!value.is_empty());
            assert_eq!(value, first, "case {index}");
            assert_eq!(value_work, first_work, "case {index}");
            let fourth = simulate_subject_with_joint_higher_order_sensitivities(
                plan,
                subject,
                &eta,
                GradingPolicy::Dense,
                solver,
            )
            .unwrap();
            let fourth = bits(fourth.iter().map(|row| row.dual.value));
            assert_eq!(value, fourth, "case {index}");
            rodas4_differs |= value != values(policy(GenericOdeSolverMethod::Rodas4, 1e-7));
        }
    }
    assert!(
        rodas4_differs,
        "rodas4 gives the same bits: no control left"
    );
}

/// A one-way chain of saturable steps, each cell reading itself and the one before it.
fn saturable_chain(states: usize) -> Value {
    let fixed = |id: &str| json!({"op": "fixed", "id": id});
    let state = |i: usize| json!({"op": "state", "id": format!("C{i}")});
    let flow = |i: usize| {
        json!({"op": "divide",
            "numerator": {"op": "multiply", "args": [fixed("VMAX"), state(i)]},
            "denominator": {"op": "add", "args": [fixed("KM"), state(i)]}})
    };
    let derivatives: Vec<Value> = (0..states)
        .map(|i| {
            let out = json!({"op": "negate", "arg": flow(i)});
            if i == 0 {
                out
            } else {
                json!({"op": "add", "args": [flow(i - 1), out]})
            }
        })
        .collect();
    let parameter = |id: &str, value: f64, role: &str| json!({"id": id, "value": value, "unit": {"symbol": "1"}, "domain": "positive", "role": role});
    json!({
        "schema_version": "mantra.model-package/v1alpha5",
        "scientific_model": {
            "id": "saturable-chain",
            "parameters": [parameter("VMAX", 40.0, "structural"), parameter("KM", 2.0, "structural"),
                           parameter("SIG", 0.1, "residual")],
            "random_effects": [], "individual_parameters": [],
            "components": [{
                "kind": "generic_ode", "id": "PK",
                "compartments": (0..states).map(|i| format!("C{i}")).collect::<Vec<_>>(),
                "derivatives": derivatives,
                "dosing": {"mode": "direct", "dose_compartment": "C0"}
            }],
            "endpoints": [{"id": "DV", "component": "PK",
                "prediction": {"compartment": {"id": format!("C{}", states - 1)}},
                "likelihood": {"kind": "additive_normal", "sigma_add": "SIG"}}]
        },
        "data_bindings": [], "capability_requirements": [], "extensions": {}
    })
}

fn chain_events() -> Value {
    let mut records = vec![
        json!({"subject": "1", "time": 0.0, "order": 0, "source_row": 0,
        "kind": "dose", "administration": "iv", "amount": 100.0}),
    ];
    for (row, time) in [0.3, 1.0, 2.5, 6.0].iter().enumerate() {
        records.push(
            json!({"subject": "1", "time": time, "order": null, "source_row": row + 1,
            "endpoint": "DV", "kind": "observation", "value": 1.0}),
        );
    }
    json!({"schema_version": "mantra.events/v1alpha5", "records": records})
}

/// The largest difference of two solves over the records, each relative to the largest value.
fn apart(a: &[f64], b: &[f64]) -> f64 {
    let scale = b.iter().fold(0.0f64, |m, v| m.max(v.abs()));
    a.iter()
        .zip(b)
        .fold(0.0f64, |m, (a, b)| m.max((a - b).abs()))
        / scale
}

/// Binding 1, 8 and 64 times as fast, against `bdf` at a tolerance a thousand times tighter: the
/// error is at the tolerance's size, falls with it, and the step count does not grow with the
/// speed, which an explicit or a wrongly factored step's would.
#[test]
fn stiff_binding_is_a_tight_bdfs_values() {
    let mut taken = Vec::new();
    for speed in ["", "_8x", "_64x"] {
        let (plan, population) = case(&format!("{STIFF}{speed}"));
        let eta = vec![0.1; plan.eta_dimension()];
        for subject in population.subjects.iter().take(2) {
            let solve = |method, rtol| -> Vec<f64> {
                simulate_subject(&plan, subject, &eta, policy(method, rtol))
                    .unwrap()
                    .iter()
                    .map(|row| row.prediction)
                    .collect()
            };
            let reference = solve(GenericOdeSolverMethod::Bdf, 1e-11);
            let loose = apart(&solve(GenericOdeSolverMethod::Rodas4Jet, 1e-5), &reference);
            let (tight, [steps, ..]) = work(|| solve(GenericOdeSolverMethod::Rodas4Jet, 1e-8));
            let tight = apart(&tight, &reference);
            eprintln!(
                "stiff_binding{speed}: {loose:.2e} at 1e-5, {tight:.2e} at 1e-8, {steps} steps"
            );
            assert!(tight < 1e-6, "{speed}: {tight:e}");
            assert!(tight < 0.1 * loose, "{speed}: {loose:e} to {tight:e}");
            taken.push(steps);
        }
    }
    let (least, most) = (taken.iter().min().unwrap(), taken.iter().max().unwrap());
    assert!(*most < 3 * least, "steps: {taken:?}");
}

/// One compartment by the integrator, `A' = -k A`: a bolus, a finite infusion, a reset that empties
/// the compartment and a second bolus, with records at a dose's own time and inside the infusion.
/// A step across a boundary, an inflow left on or off, or a reset not applied moves a value far
/// past the bound.
#[test]
fn doses_an_infusion_and_a_reset_are_the_closed_form() {
    const K: f64 = 0.4;
    let model = json!({
        "schema_version": "mantra.model-package/v1alpha5",
        "scientific_model": {
            "id": "one-compartment",
            "parameters": [
                {"id": "K", "value": K, "unit": {"symbol": "1"}, "domain": "positive", "role": "structural"},
                {"id": "SIG", "value": 0.1, "unit": {"symbol": "1"}, "domain": "positive", "role": "residual"}],
            "random_effects": [], "individual_parameters": [],
            "components": [{"kind": "generic_ode", "id": "PK", "compartments": ["A"],
                "derivatives": [{"op": "negate", "arg": {"op": "multiply",
                    "args": [{"op": "fixed", "id": "K"}, {"op": "state", "id": "A"}]}}],
                "dosing": {"mode": "direct", "dose_compartment": "A"}}],
            "endpoints": [{"id": "DV", "component": "PK", "prediction": {"compartment": {"id": "A"}},
                "likelihood": {"kind": "additive_normal", "sigma_add": "SIG"}}]
        },
        "data_bindings": [], "capability_requirements": [], "extensions": {}
    });
    let plan = plan_of(&serde_json::to_vec(&model).unwrap());
    let mut records = Vec::new();
    let mut add = |time: f64, mut record: Value| {
        record["subject"] = json!("1");
        record["time"] = json!(time);
        record["order"] = json!(records.len());
        record["source_row"] = json!(records.len());
        records.push(record);
    };
    let dose = |amount: f64| json!({"kind": "dose", "administration": "iv", "amount": amount});
    let seen = || json!({"kind": "observation", "endpoint": "DV", "value": 1.0});
    add(0.0, dose(100.0));
    add(0.0, seen());
    add(1.0, seen());
    let mut infusion = dose(60.0);
    infusion["duration"] = json!(2.0);
    add(1.5, infusion);
    add(2.5, seen());
    add(5.0, seen());
    add(6.0, json!({"kind": "reset"}));
    add(6.0, seen());
    add(7.0, dose(50.0));
    add(7.0, seen());
    add(9.0, seen());
    let events = json!({"schema_version": "mantra.events/v1alpha5", "records": records});
    let population = population_of(&serde_json::to_vec(&events).unwrap());

    let decay = |dt: f64| math::exp(-K * dt);
    let during = |dt: f64| 30.0 / K * (1.0 - decay(dt));
    let exact = [
        100.0,
        100.0 * decay(1.0),
        100.0 * decay(2.5) + during(1.0),
        100.0 * decay(5.0) + during(2.0) * decay(1.5),
        0.0,
        50.0,
        50.0 * decay(2.0),
    ];
    let solver = policy(GenericOdeSolverMethod::Rodas4Jet, 1e-9);
    let (rows, [steps, ..]) =
        work(|| simulate_subject(&plan, &population.subjects[0], &[], solver).unwrap());
    assert!(steps > 10, "the integrator did not run: {steps} steps");
    assert_eq!(rows.len(), exact.len());
    for (row, exact) in rows.iter().zip(exact) {
        assert!(
            (row.prediction - exact).abs() < 1e-6,
            "t = {}: {} against {exact}",
            row.time,
            row.prediction
        );
    }
}

/// A stiff population's objective is the same bits at 1, 2 and 8 threads, with the value-only
/// solves of every subject by `rodas4_jet`.
#[test]
fn a_stiff_population_is_the_same_bits_at_any_thread_count() {
    let (plan, mut population) = case(STIFF);
    population.subjects.truncate(12);
    let runtime = RuntimePolicy {
        generic_ode_solver: policy(GenericOdeSolverMethod::Rodas4Jet, 1e-7),
        ..RuntimePolicy::default()
    };
    let eta = vec![0.1; plan.eta_dimension()];
    let at = |threads: usize| {
        mantra_exec::scope(Some(threads), || {
            let evaluation = evaluate_population(&plan, &population, &runtime).unwrap();
            let values = mantra_exec::map(Axis::Subject, &population.subjects, |subject| {
                bits(
                    simulate_subject(&plan, subject, &eta, runtime.generic_ode_solver)
                        .unwrap()
                        .iter()
                        .map(|row| row.prediction),
                )
            });
            (serde_json::to_string(&evaluation).unwrap(), values)
        })
        .unwrap()
    };
    let one = at(1);
    for threads in [2, 8] {
        assert_eq!(one, at(threads), "{threads} threads");
    }
}

/// The jet right-hand side carries no transit input: a value-only solve refuses it by name, as the
/// derivative orders do.
#[test]
fn transit_dosing_is_refused_by_name() {
    let plan = plan_of(&read("fixtures/generic_ode_transit_fixed_n.model.json"));
    let population = population_of(&read("fixtures/generic_ode_transit_nonlinear.events.json"));
    let eta = vec![0.1; plan.eta_dimension()];
    let solver = policy(GenericOdeSolverMethod::Rodas4Jet, 1e-7);
    let error = simulate_subject(&plan, &population.subjects[0], &eta, solver)
        .unwrap_err()
        .to_string();
    assert!(
        error.contains("Rodas4Jet") && error.contains("transit"),
        "{error}"
    );
}

/// The second-order solve, which factors otherwise from four states, still gives the value-only
/// solve's values at three.
#[test]
fn a_three_state_second_order_solve_gives_the_value_solves_values() {
    let (plan, population) = case(STIFF);
    let eta = vec![0.1; plan.eta_dimension()];
    let solver = policy(GenericOdeSolverMethod::Rodas4Jet, 1e-7);
    let subject = &population.subjects[0];
    let value = simulate_subject(&plan, subject, &eta, solver).unwrap();
    let second =
        simulate_subject_with_second_order_sensitivities(&plan, subject, &eta, solver).unwrap();
    assert_eq!(
        bits(value.iter().map(|row| row.prediction)),
        bits(second.iter().map(|row| row.prediction.prediction))
    );
}
