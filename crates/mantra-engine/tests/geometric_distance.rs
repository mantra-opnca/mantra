//! The `geometric_distance` likelihood (issue #501) through the production objective: its value
//! against a brute-force evaluation that shares no code, every derivative order against finite
//! differences of the order below, the refusals, and the draws against the law.

#![allow(clippy::needless_range_loop)]

use mantra_data::{compile_event_document, load_event_document, SegmentedPopulation};
use mantra_engine::geometric::{is_knot, with_curve_knots};
use mantra_engine::{
    conditional_nll, conditional_nll_joint_gradient_hessian,
    conditional_nll_joint_hessian_vector_jet, conditional_nll_joint_higher_order_derivatives,
};
use mantra_model::{
    load_model_package, ExecutableModelPlan, GenericOdeSolverPolicy, GradingPolicy, ScientificModel,
};
use mantra_types::math;
use serde_json::{json, Value};

const TIMES: [f64; 5] = [0.4, 1.1, 2.5, 6.0, 11.0];
const RESPONSES: [f64; 5] = [2.4, 3.3, 3.5, 1.6, 0.9];
const ETA: [f64; 3] = [0.12, -0.08, 0.2];
const TIME_SCALE: f64 = 0.8;
const RESPONSE_SCALE: f64 = 0.5;
const END: f64 = 12.0;

fn model_json() -> Value {
    let path = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../fixtures/one_compartment_oral.model.json"
    );
    let mut package: Value = serde_json::from_slice(&std::fs::read(path).unwrap()).unwrap();
    let model = &mut package["scientific_model"];
    model["parameters"].as_array_mut().unwrap().truncate(3);
    model["parameters"].as_array_mut().unwrap().push(json!(
        {"id": "S", "value": 0.4, "unit": {"symbol": "1"}, "domain": "positive", "role": "residual"}
    ));
    model["endpoints"][0]["unit"] = json!({"symbol": "mg/L"});
    model["endpoints"][0]["likelihood"] = json!({
        "kind": "geometric_distance",
        "time_scale": {"value": TIME_SCALE, "unit": {"symbol": "h"}},
        "response_scale": {"value": RESPONSE_SCALE, "unit": {"symbol": "mg/L"}},
        "interval": {"start": 0.0, "end": END, "unit": {"symbol": "h"}},
        "dispersion": "S",
    });
    package
}

fn model_of(package: &Value) -> mantra_types::Result<ScientificModel> {
    Ok(load_model_package(&serde_json::to_vec(package).unwrap())?
        .package
        .scientific_model)
}

fn plan_of(package: &Value) -> mantra_types::Result<ExecutableModelPlan> {
    model_of(package)?.compile()
}

fn events(extra: &[Value]) -> SegmentedPopulation {
    let mut records = vec![
        json!({"subject": "1", "time": 0.0, "order": 0, "source_row": 0,
        "kind": "dose", "administration": "extravascular", "amount": 100.0}),
    ];
    for (i, (t, y)) in TIMES.iter().zip(RESPONSES).enumerate() {
        records.push(
            json!({"subject": "1", "time": t, "order": null, "source_row": i + 1,
            "kind": "observation", "value": y}),
        );
    }
    records.extend(extra.iter().cloned());
    let document = json!({
        "schema_version": "mantra.events/v1alpha5",
        "units": {"time": "h", "amount": "mg", "concentration": "mg/L"},
        "records": records,
    });
    let document = load_event_document(&serde_json::to_vec(&document).unwrap())
        .unwrap()
        .document;
    compile_event_document(&document).unwrap()
}

fn with_knots(package: &Value) -> SegmentedPopulation {
    with_curve_knots(&model_of(package).unwrap(), &events(&[]))
        .unwrap()
        .into_owned()
}

/// `conditional_nll` less its prior, by a dense grid of the closed form and a trapezoid rule.
fn brute_force(s: f64) -> f64 {
    let (cl, v, ka) = (
        4.0 * math::exp(ETA[0]),
        20.0 * math::exp(ETA[1]),
        1.2 * math::exp(ETA[2]),
    );
    let ke = cl / v;
    let curve = |t: f64| 100.0 * ka / (v * (ka - ke)) * (math::exp(-ke * t) - math::exp(-ka * t));
    let grid: Vec<(f64, f64)> = (0..=60_000)
        .map(|i| END * f64::from(i) / 60_000.0)
        .map(|t| (t, curve(t)))
        .collect();
    let squared = |t: f64, y: f64| {
        grid.iter()
            .map(|(u, f)| ((t - u) / TIME_SCALE).powi(2) + ((y - f) / RESPONSE_SCALE).powi(2))
            .fold(f64::INFINITY, f64::min)
    };
    let kernel = |t: f64, y: f64| math::exp(-0.5 * squared(t, y) / (s * s));
    TIMES
        .iter()
        .zip(RESPONSES)
        .map(|(&t, y)| {
            let (low, high, n) = (-3.0, 10.0, 1300);
            let h = (high - low) / f64::from(n);
            let z: f64 = (0..=n)
                .map(|i| kernel(t, low + h * f64::from(i)))
                .sum::<f64>()
                * h;
            math::ln(z) - math::ln(kernel(t, y))
        })
        .sum()
}

fn solver() -> GenericOdeSolverPolicy {
    GenericOdeSolverPolicy::default()
}

#[test]
fn the_objective_is_the_law_a_brute_force_evaluation_gives() {
    let package = model_json();
    let plan = plan_of(&package).unwrap();
    let population = with_knots(&package);
    let subject = &population.subjects[0];
    let total = conditional_nll(&plan, subject, &ETA, solver()).unwrap();
    let unscored = {
        let mut package = package.clone();
        package["scientific_model"]["endpoints"][0]["likelihood"] =
            json!({"kind": "additive_normal", "sigma_add": "S"});
        package["scientific_model"]["parameters"][3]["unit"] = json!({"symbol": "mg/L"});
        let plan = plan_of(&package).unwrap();
        let mut subject = subject.clone();
        subject
            .events
            .retain(|r| r.source_row == 0 || is_knot(r.source_row));
        conditional_nll(&plan, &subject, &ETA, solver()).unwrap()
    };
    let expected = brute_force(0.4);
    assert!(
        (total - unscored - expected).abs() < 1e-5,
        "{} against {expected}",
        total - unscored
    );
}

/// The plan at `x = [fixed_log; residual_log; eta]`, and its eta.
fn at(plan: &ExecutableModelPlan, x: &[f64]) -> (ExecutableModelPlan, Vec<f64>) {
    let moved = plan
        .with_fixed_log_coordinates(&x[..3])
        .unwrap()
        .with_residual_log_coordinates(&x[3..4])
        .unwrap();
    (moved, x[4..].to_vec())
}

fn base_point() -> Vec<f64> {
    let mut x: Vec<f64> = [4.0, 20.0, 1.2, 0.4].map(math::ln).to_vec();
    x.extend(ETA);
    x
}

#[test]
fn every_derivative_order_is_that_of_the_order_below() {
    let package = model_json();
    let plan = plan_of(&package).unwrap();
    let population = with_knots(&package);
    let subject = &population.subjects[0];
    let x = base_point();
    let n = x.len();
    let value = |y: &[f64]| {
        let (plan, eta) = at(&plan, y);
        conditional_nll(&plan, subject, &eta, solver()).unwrap()
    };
    let joint = |y: &[f64]| {
        let (plan, eta) = at(&plan, y);
        conditional_nll_joint_gradient_hessian(&plan, subject, &eta, solver()).unwrap()
    };
    let higher = |y: &[f64]| {
        let (plan, eta) = at(&plan, y);
        conditional_nll_joint_higher_order_derivatives(
            &plan,
            subject,
            &eta,
            GradingPolicy::Dense,
            solver(),
        )
        .unwrap()
    };
    let moved = |l: usize, h: f64| {
        let mut y = x.clone();
        y[l] += h;
        y
    };
    let (nll, gradient, hessian) = joint(&x);
    let base = higher(&x);
    assert!((nll - value(&x)).abs() < 1e-10);
    for l in 0..n {
        let h = 1e-4;
        let fd = (value(&moved(l, h)) - value(&moved(l, -h))) / (2.0 * h);
        assert!(
            (fd - gradient[l]).abs() < 1e-6 * (1.0 + fd.abs()),
            "gradient[{l}] {fd} against {}",
            gradient[l]
        );
        let (up, down) = (joint(&moved(l, h)).1, joint(&moved(l, -h)).1);
        let (up3, down3) = (higher(&moved(l, h)), higher(&moved(l, -h)));
        for i in 0..n {
            let fd = (up[i] - down[i]) / (2.0 * h);
            assert!(
                (fd - hessian[i][l]).abs() < 1e-5 * (1.0 + fd.abs()),
                "hessian[{i}][{l}] {fd} against {}",
                hessian[i][l]
            );
            for j in 0..n {
                let fd = (up3.d2[i][j] - down3.d2[i][j]) / (2.0 * h);
                assert!(
                    (fd - base.d3[[i, j, l]]).abs() < 1e-4 * (1.0 + fd.abs()),
                    "d3[{i},{j},{l}] {fd} against {}",
                    base.d3[[i, j, l]]
                );
                for k in 0..n {
                    let fd = (up3.d3[[i, j, k]] - down3.d3[[i, j, k]]) / (2.0 * h);
                    assert!(
                        (fd - base.d4[[i, j, k, l]]).abs() < 1e-3 * (1.0 + fd.abs()),
                        "d4[{i},{j},{k},{l}] {fd} against {}",
                        base.d4[[i, j, k, l]]
                    );
                }
            }
        }
    }
    let direction = [0.3, -0.2, 0.5, 0.7];
    let (here, eta) = at(&plan, &x);
    let jet = conditional_nll_joint_hessian_vector_jet(&here, subject, &eta, &direction, solver())
        .unwrap();
    for i in 0..3 {
        let contracted: f64 = (0..4).map(|a| direction[a] * hessian[4 + i][a]).sum();
        assert!((jet.d2[4 + i][n] - contracted).abs() < 1e-8 * (1.0 + contracted.abs()));
    }
}

fn refusal<T>(result: mantra_types::Result<T>) -> String {
    result.err().expect("a refusal").to_string()
}

#[test]
fn a_record_or_an_event_the_law_has_no_meaning_beside_is_refused() {
    let package = model_json();
    let model = model_of(&package).unwrap();
    let row = |time: f64, event: Value| {
        let mut record = json!({"subject": "1", "time": time, "order": null, "source_row": 90});
        record
            .as_object_mut()
            .unwrap()
            .extend(event.as_object().unwrap().clone());
        record
    };
    let dose = |time: f64| {
        row(
            time,
            json!({"kind": "dose", "administration": "extravascular", "amount": 100.0}),
        )
    };
    for (extra, words) in [
        (dose(8.0), "a dose at 8 is inside the curve's interval"),
        (dose(END), "a dose at 12 is inside"),
        (row(8.0, json!({"kind": "reset"})), "a reset at 8 is inside"),
        (
            row(14.0, json!({"kind": "observation", "value": 0.4})),
            "outside the curve's interval",
        ),
        (
            row(11.5, json!({"kind": "censored_observation", "lloq": 0.4})),
            "a censored record",
        ),
    ] {
        let refused = refusal(with_curve_knots(&model, &events(&[extra])));
        assert!(refused.contains(words), "{words}: {refused}");
    }
    // A dose after the interval is another matter, and so is a model without the likelihood.
    assert!(with_curve_knots(&model, &events(&[dose(12.5)])).is_ok());
    let plan = plan_of(&package).unwrap();
    let refused = refusal(conditional_nll(
        &plan,
        &events(&[]).subjects[0],
        &ETA,
        solver(),
    ));
    assert!(refused.contains("0 of its 97 knots"), "{refused}");
}

#[test]
fn a_law_that_is_not_declared_whole_is_refused() {
    let base = model_json();
    let refused = |edit: &dyn Fn(&mut Value)| {
        let mut package = base.clone();
        edit(&mut package["scientific_model"]["endpoints"][0]);
        refusal(plan_of(&package))
    };
    type Edit<'a> = &'a dyn Fn(&mut Value);
    let cases: [(Edit, &str); 5] = [
        (
            &|e| e["likelihood"]["time_scale"]["value"] = json!(0.0),
            "the time scale 0 is not a positive number",
        ),
        (
            &|e| e["likelihood"]["interval"]["end"] = json!(-1.0),
            "is not finite and increasing",
        ),
        (
            &|e| e["likelihood"]["response_scale"]["unit"]["symbol"] = json!("ug/L"),
            "no conversion is inserted",
        ),
        (
            &|e| e["likelihood"]["interval"]["unit"]["symbol"] = json!("d"),
            "written in one unit",
        ),
        (
            &|e| {
                e.as_object_mut().unwrap().remove("unit");
            },
            "the endpoint declares its unit",
        ),
    ];
    for (edit, words) in cases {
        let message = refused(edit);
        assert!(message.contains(words), "{words}: {message}");
    }
}

/// The Laplace term moves with the mode by the law's third derivatives, so its mode is searched past
/// the runtime policy's looser default, and a normal law's is not.
#[test]
fn a_mode_is_searched_to_its_own_tolerance() {
    let policy = mantra_model::RuntimePolicy::default();
    assert!(policy.eta_tolerance > 1e-6);
    let package = model_json();
    let plan = plan_of(&package).unwrap();
    let population = with_knots(&package);
    let own = mantra_engine::evaluate_subject(&plan, &population.subjects[0], &policy).unwrap();
    assert!(own.converged);
    assert!(own.gradient_norm <= 1e-8, "{:e}", own.gradient_norm);

    let exact = mantra_model::RuntimePolicy {
        eta_tolerance: 1e-11,
        ..policy
    };
    let nearer = mantra_engine::evaluate_subject(&plan, &population.subjects[0], &exact).unwrap();
    assert!((own.laplace_nll - nearer.laplace_nll).abs() < 1e-9);
}
