//! Issue #34: an endpoint that observes a declared output port reads a function of the state, with
//! its derivatives the chain rule through the state's own sensitivities at every order.
//!
//! The oracle is the closed-form kernel: `one_compartment_linear`'s `central_concentration` is
//! `central / V` computed by an algorithm that shares nothing with the ODE solve. A `generic_ode`
//! carrying the same system whose endpoint observes the output `Central / V_i` must reproduce it,
//! and its conditional negative log-likelihood with its joint gradient and Hessian. An output read
//! with the state's value but none of its sensitivities, or read from the wrong record, fails here.

use mantra_data::{compile_event_document, load_event_document, SegmentedPopulation};
use mantra_engine::{
    conditional_nll_joint_gradient_hessian, conditional_nll_joint_higher_order_derivatives,
    simulate_subject_predictions, simulate_subject_with_sensitivities,
};
use mantra_model::{
    load_model_package, ExecutableModelPlan, GenericOdeSolverPolicy, GenericOdeTolerances,
    GradingPolicy, ModelPackage,
};
use mantra_types::math;
use serde_json::{json, Value};

fn tight() -> GenericOdeSolverPolicy {
    GenericOdeSolverPolicy {
        tolerances: GenericOdeTolerances {
            rtol: 1e-11,
            atol: 1e-13,
            ..GenericOdeTolerances::default()
        },
        ..GenericOdeSolverPolicy::default()
    }
}

fn fixture() -> Value {
    serde_json::from_slice(include_bytes!(
        "../../../fixtures/one_compartment_oral.model.json"
    ))
    .unwrap()
}

fn population() -> SegmentedPopulation {
    let document = load_event_document(include_bytes!(
        "../../../fixtures/one_compartment_oral.events.json"
    ))
    .unwrap()
    .document;
    compile_event_document(&document).unwrap()
}

fn individual(id: &str) -> Value {
    json!({"op": "individual", "id": id})
}

fn state(id: &str) -> Value {
    json!({"op": "state", "id": id})
}

/// The fixture's oral one-compartment system as a `generic_ode`, observed through `prediction`,
/// with output ports `CONC = Central / V_i` and `EFFECT = EMAX CONC / (EC50 + CONC)`.
fn ode(prediction: Value) -> ModelPackage {
    let mut package = fixture();
    let model = &mut package["scientific_model"];
    model["components"] = json!([{
        "kind": "generic_ode",
        "id": "PK",
        "compartments": ["Depot", "Central"],
        "derivatives": [
            {"op": "negate", "arg": {"op": "multiply", "args": [individual("Ka_i"), state("Depot")]}},
            {"op": "subtract",
             "left": {"op": "multiply", "args": [individual("Ka_i"), state("Depot")]},
             "right": {"op": "multiply", "args": [
                 {"op": "divide", "numerator": individual("CL_i"), "denominator": individual("V_i")},
                 state("Central")]}}
        ],
        "dosing": {"mode": "routes", "extravascular": {"kind": "direct", "compartment": "Depot"}}
    }]);
    let concentration =
        json!({"op": "divide", "numerator": state("Central"), "denominator": individual("V_i")});
    model["parameters"].as_array_mut().unwrap().extend([
        json!({"id": "EMAX", "value": 2.5, "unit": {"symbol": "1"}, "domain": "positive", "role": "structural"}),
        json!({"id": "EC50", "value": 1.5, "unit": {"symbol": "mg/L"}, "domain": "positive", "role": "structural"}),
    ]);
    model["interface"] = json!({"outputs": [
        {"id": "CONC", "unit": {"symbol": "mg/L"}, "expression": concentration},
        {"id": "EFFECT", "unit": {"symbol": "1"}, "expression": {
            "op": "divide",
            "numerator": {"op": "multiply", "args": [{"op": "fixed", "id": "EMAX"}, concentration]},
            "denominator": {"op": "add", "args": [{"op": "fixed", "id": "EC50"}, concentration]}}}
    ]});
    model["endpoints"][0]["prediction"] = prediction;
    serde_json::from_value(package).unwrap()
}

fn plan(package: &ModelPackage) -> ExecutableModelPlan {
    package.compile().unwrap()
}

fn analytical() -> ExecutableModelPlan {
    load_model_package(&serde_json::to_vec(&fixture()).unwrap())
        .unwrap()
        .package
        .compile()
        .unwrap()
}

fn close(a: f64, b: f64, tolerance: f64, what: &str) {
    assert!(
        (a - b).abs() <= tolerance * (1.0 + a.abs().max(b.abs())),
        "{what}: {a} vs {b}"
    );
}

const ETA: [f64; 3] = [0.12, -0.2, 0.3];

#[test]
fn an_output_concentration_reproduces_the_closed_form_kernel_through_second_order() {
    let ode_plan = plan(&ode(json!({"output": {"id": "CONC"}})));
    let reference = analytical();
    // `EMAX`/`EC50` are two more fixed effects of the ODE plan that nothing observed reads; the
    // closed form has none, so its coordinates are the ODE's with those two left out.
    let emax = ode_plan
        .fixed_parameter_ids
        .iter()
        .position(|id| id.0 == "EMAX")
        .unwrap();
    assert_eq!(
        ode_plan.fixed_parameter_ids.len(),
        reference.fixed_parameter_ids.len() + 2
    );
    let keep: Vec<usize> = (0..ode_plan.fixed_parameter_ids.len() + ETA.len())
        .filter(|&k| k != emax && k != emax + 1)
        .collect();
    for subject in &population().subjects {
        let (value, gradient, hessian) =
            conditional_nll_joint_gradient_hessian(&ode_plan, subject, &ETA, tight()).unwrap();
        let (oracle, oracle_gradient, oracle_hessian) =
            conditional_nll_joint_gradient_hessian(&reference, subject, &ETA, tight()).unwrap();
        close(value, oracle, 1e-8, "conditional NLL");
        for (a, &k) in keep.iter().enumerate() {
            close(
                gradient[k],
                oracle_gradient[a],
                1e-7,
                &format!("gradient[{a}]"),
            );
            for (b, &l) in keep.iter().enumerate() {
                close(
                    hessian[k][l],
                    oracle_hessian[a][b],
                    1e-6,
                    &format!("hessian[{a}][{b}]"),
                );
            }
        }
        for &k in &[emax, emax + 1] {
            assert_eq!(
                gradient[k], 0.0,
                "an output nothing observes has no gradient"
            );
        }
    }
}

#[test]
fn the_output_reads_the_record_it_is_observed_at_at_every_order() {
    let ode_plan = plan(&ode(json!({"output": {"id": "CONC"}})));
    let amount_plan = plan(&ode(json!({"compartment": {"id": "Central"}})));
    let reference = analytical();
    let subject = &population().subjects[0];
    let concentrations = simulate_subject_predictions(&ode_plan, subject, &ETA, tight()).unwrap();
    let amounts = simulate_subject_predictions(&amount_plan, subject, &ETA, tight()).unwrap();
    let oracle = simulate_subject_predictions(&reference, subject, &ETA, tight()).unwrap();
    let volume = 20.0 * math::exp(ETA[1]);
    for ((c, a), o) in concentrations.iter().zip(&amounts).zip(&oracle) {
        assert_eq!(c.time, o.time);
        close(c.prediction, o.prediction, 1e-8, "prediction");
        // The control: the same state observed as an amount is not the concentration, and is the
        // concentration at the same record times V, so the output read this record's state.
        if o.prediction > 1e-3 {
            assert!(a.prediction > 5.0 * o.prediction);
            close(
                a.prediction / c.prediction,
                volume,
                1e-8,
                "amount / concentration",
            );
        }
    }
    // The higher-order path against the closed form's own higher-order path (the two entry points
    // differ from the second-order one by the same terms whichever kernel is evaluated).
    let higher = conditional_nll_joint_higher_order_derivatives(
        &ode_plan,
        subject,
        &ETA,
        GradingPolicy::Dense,
        tight(),
    )
    .unwrap();
    let oracle_higher = conditional_nll_joint_higher_order_derivatives(
        &reference,
        subject,
        &ETA,
        GradingPolicy::Dense,
        tight(),
    )
    .unwrap();
    close(
        higher.value,
        oracle_higher.value,
        1e-8,
        "higher-order value",
    );
    let emax = ode_plan
        .fixed_parameter_ids
        .iter()
        .position(|id| id.0 == "EMAX")
        .unwrap();
    let keep = (0..higher.d1.len()).filter(|&k| k != emax && k != emax + 1);
    for (a, k) in keep.enumerate() {
        close(
            higher.d1[k],
            oracle_higher.d1[a],
            1e-6,
            &format!("higher-order d1[{a}]"),
        );
    }
}

#[test]
fn a_nonlinear_output_has_the_chain_rule_derivative_through_the_state() {
    let effect_plan = plan(&ode(json!({"output": {"id": "EFFECT"}})));
    let subject = &population().subjects[0];
    let sensitivities =
        simulate_subject_with_sensitivities(&effect_plan, subject, &ETA, tight()).unwrap();
    let h = 1e-6;
    for k in 0..ETA.len() {
        let shifted = |by: f64| {
            let mut eta = ETA;
            eta[k] += by;
            simulate_subject_predictions(&effect_plan, subject, &eta, tight()).unwrap()
        };
        let (plus, minus) = (shifted(h), shifted(-h));
        for (index, row) in sensitivities.iter().enumerate() {
            let difference = (plus[index].prediction - minus[index].prediction) / (2.0 * h);
            close(
                row.eta_derivatives[k],
                difference,
                1e-5,
                &format!("d(effect)/d(eta_{k})"),
            );
        }
    }
}
