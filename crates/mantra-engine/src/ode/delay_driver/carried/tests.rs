//! Evidence for the delayed driver at second order and above (issue #22, DDE slice 2): every
//! derivative through the fourth of `y' = a y(t - tau)` with unit history against the closed form
//! differentiated analytically in `a` and `tau`, on both sides of each propagated discontinuity;
//! the same derivatives with the moving breakpoints' corrections withheld (they fail); the
//! second-order pass of the slice's fixture against central differences of the validated
//! first-order gradient; and the named refusals.

use std::collections::BTreeMap;

use mantra_data::{compile_events, EventKind, EventRecord, SubjectEvents};
use mantra_model::{
    load_model_package, DualNumber as _, ExecutableModelPlan, ForwardValue, GenericOdeSolverMethod,
    GenericOdeSolverPolicy, HigherOrderDual, SecondOrderDual,
};
use mantra_types::{SemanticId, SubjectId};
use serde_json::json;

use super::{simulate_with, WITHOUT_CORRECTION};
use crate::ode::delay_driver::{simulate_subject_delayed_with, PRODUCTION_PIECES};

const METHODS: [GenericOdeSolverMethod; 2] =
    [GenericOdeSolverMethod::Tsit45, GenericOdeSolverMethod::Bdf];

/// `Y' = A Y(t - TAU)`, history 1, `Y(0) = 1`: the start is a kink (`y'` jumps from 0 to `a`),
/// so `y''` jumps at `tau`, `y'''` at `2 tau`, and so on, each instant moving with `TAU`.
fn closed_form_plan(a: f64, tau: f64) -> ExecutableModelPlan {
    let document = json!({
        "schema_version": "mantra.model-package/v1alpha5",
        "scientific_model": {
            "id": "dde-slice-2",
            "parameters": [
                {"id": "A", "value": a, "unit": {"symbol": "1/h"}, "domain": "real", "role": "structural"},
                {"id": "TAU", "value": tau, "unit": {"symbol": "h"}, "domain": "positive", "role": "structural"},
                {"id": "SIGMA", "value": 0.1, "unit": {"symbol": "mg"}, "domain": "positive", "role": "residual"}
            ],
            "random_effects": [],
            "individual_parameters": [],
            "components": [{
                "kind": "generic_ode",
                "id": "PK",
                "compartments": ["Y"],
                "derivatives": [{"op": "multiply", "args": [
                    {"op": "fixed", "id": "A"},
                    {"op": "delayed", "state": "Y", "lag": {"source": "fixed", "id": "TAU"}, "unit": {"symbol": "h"}}
                ]}],
                "initial_state": {"Y": {"source": "literal", "value": 1.0}},
                "history": {"Y": {"kind": "value", "value": {"source": "literal", "value": 1.0}}},
                "dosing": {"mode": "direct", "dose_compartment": "Y"}
            }],
            "endpoints": [{
                "id": "DV",
                "component": "PK",
                "prediction": {"compartment": {"id": "Y"}},
                "likelihood": {"kind": "additive_normal", "sigma_add": "SIGMA"}
            }]
        },
        "capability_requirements": ["pk.generic_ode", "route.iv_bolus"],
        "extensions": {}
    });
    load_model_package(document.to_string().as_bytes())
        .unwrap()
        .package
        .compile()
        .unwrap()
}

/// `d^(i+j) y / da^i dtau^j` of the closed form `y(t) = sum_k a^k (t - (k-1) tau)^k / k!` over
/// the terms with `t >= (k-1) tau` (each term vanishes to order `k` where it enters).
fn closed_form(a: f64, tau: f64, t: f64, i: usize, j: usize) -> f64 {
    let falling = |k: usize, m: usize| -> f64 { (0..m).map(|r| (k - r) as f64).product() };
    let factorial = |k: usize| -> f64 { (1..=k).map(|r| r as f64).product() };
    let mut total = 0.0;
    for k in 0.. {
        let u = t - (k as f64 - 1.0) * tau;
        if u < 0.0 {
            break;
        }
        if i > k || j > k {
            continue;
        }
        total += falling(k, i)
            * a.powi((k - i) as i32)
            * falling(k, j)
            * u.powi((k - j) as i32)
            * (-(k as f64 - 1.0)).powi(j as i32)
            / factorial(k);
    }
    total
}

fn observations(outputs: &[f64]) -> SubjectEvents {
    let records: Vec<EventRecord> = outputs
        .iter()
        .enumerate()
        .map(|(row, &time)| EventRecord {
            record_values: Default::default(),
            nominal_time: None,
            endpoint: None,
            subject: SubjectId("s1".into()),
            time,
            order: Some(row as i32),
            source_row: row,
            event: EventKind::Observation { value: 0.0 },
        })
        .collect();
    compile_events(&records).unwrap().subjects.remove(0)
}

fn policy(method: GenericOdeSolverMethod, rtol: f64) -> GenericOdeSolverPolicy {
    let mut policy = GenericOdeSolverPolicy {
        value_only: method,
        first_order: method,
        second_order: method,
        higher_order: method,
        ..GenericOdeSolverPolicy::default()
    };
    policy.tolerances.rtol = rtol;
    policy.tolerances.atol = rtol;
    // bdf at these tolerances, every carried derivative in its error test, takes more steps than
    // the production budget.
    policy.tolerances.step_budget = 1_000_000;
    policy
}

/// Second-order carriers of `values`, seeded on `seeded` (one direction each, in that order).
fn second_seeds(values: &[(&str, f64)], seeded: &[&str]) -> BTreeMap<SemanticId, SecondOrderDual> {
    values
        .iter()
        .map(|(id, value)| {
            let mut gradient = vec![0.0; seeded.len()];
            if let Some(k) = seeded.iter().position(|s| s == id) {
                gradient[k] = 1.0;
            }
            let mut dual = SecondOrderDual::constant(*value, seeded.len());
            dual.gradient = gradient;
            (SemanticId((*id).into()), dual)
        })
        .collect()
}

/// Fourth-order (dense) carriers of `values`, seeded on `seeded`.
fn higher_seeds(values: &[(&str, f64)], seeded: &[&str]) -> BTreeMap<SemanticId, HigherOrderDual> {
    values
        .iter()
        .map(|(id, value)| {
            let mut dual = HigherOrderDual::constant_through_order(*value, seeded.len(), 4);
            if let Some(k) = seeded.iter().position(|s| s == id) {
                dual.d1[k] = 1.0;
            }
            (SemanticId((*id).into()), dual)
        })
        .collect()
}

fn first_seeds(values: &[(&str, f64)], seeded: &[&str]) -> BTreeMap<SemanticId, ForwardValue> {
    values
        .iter()
        .map(|(id, value)| {
            let mut derivatives = vec![0.0; seeded.len()];
            if let Some(k) = seeded.iter().position(|s| s == id) {
                derivatives[k] = 1.0;
            }
            (
                SemanticId((*id).into()),
                ForwardValue {
                    value: *value,
                    derivatives,
                },
            )
        })
        .collect()
}

const A: f64 = -0.8;
const TAU: f64 = 1.0;

/// Outputs in every interval to `4 tau`, a millitau either side of each breakpoint among them.
fn closed_form_outputs() -> Vec<f64> {
    vec![
        0.3, 0.7, 0.999, 1.001, 1.4, 1.999, 2.001, 2.6, 2.999, 3.001, 3.5, 3.9,
    ]
}

fn second_order_errors(method: GenericOdeSolverMethod) -> [f64; 3] {
    let plan = closed_form_plan(A, TAU);
    let outputs = closed_form_outputs();
    let subject = observations(&outputs);
    let values = [("A", A), ("TAU", TAU), ("SIGMA", 0.1)];
    let fixed = second_seeds(&values, &["A", "TAU"]);
    let predictions = simulate_with(
        &plan,
        &subject,
        &fixed,
        &BTreeMap::new(),
        policy(method, 1e-11),
        method,
        None,
        PRODUCTION_PIECES,
    )
    .unwrap();
    assert_eq!(predictions.len(), outputs.len());
    // [value, gradient, Hessian] worst errors, each relative to max(1, |exact|).
    let mut worst = [0.0_f64; 3];
    for ((_, dual), &t) in predictions.iter().zip(&outputs) {
        let relative = |got: f64, exact: f64| (got - exact).abs() / exact.abs().max(1.0);
        worst[0] = worst[0].max(relative(dual.value, closed_form(A, TAU, t, 0, 0)));
        for (d, (i, j)) in [(1, 0), (0, 1)].into_iter().enumerate() {
            worst[1] = worst[1].max(relative(dual.gradient[d], closed_form(A, TAU, t, i, j)));
        }
        let hessian = dual.hessian.as_flat();
        for p in 0..2 {
            for q in 0..2 {
                let (i, j) = (usize::from(p == 0) + usize::from(q == 0), p + q);
                let exact = closed_form(A, TAU, t, i, j);
                worst[2] = worst[2].max(relative(hessian[p * 2 + q], exact));
            }
        }
    }
    worst
}

/// The second-order pass against the closed form's derivatives in `a` and `tau`. `d^2 y / dtau^2`
/// gains `a^2` at `tau` (the second-order term the kink at the start contributes once its
/// propagated instant moves), so the moving breakpoint's correction is what carries it.
#[test]
fn second_order_matches_the_closed_form_on_both_sides_of_each_breakpoint() {
    for method in METHODS {
        let [value, gradient, hessian] = second_order_errors(method);
        eprintln!(
            "second order {method:?}: value {value:.2e}, gradient {gradient:.2e}, Hessian \
{hessian:.2e}"
        );
        assert!(value < 1e-8, "{method:?}: value {value:e}");
        assert!(gradient < 1e-7, "{method:?}: gradient {gradient:e}");
        assert!(hessian < 1e-6, "{method:?}: Hessian {hessian:e}");
    }
}

/// Without the moving breakpoints' corrections the second derivative in the lag misses the `a^2`
/// the kink contributes: the same comparison fails, visibly.
#[test]
fn without_the_correction_the_second_derivative_in_the_lag_fails() {
    WITHOUT_CORRECTION.with(|flag| flag.set(true));
    let result = std::panic::catch_unwind(|| second_order_errors(GenericOdeSolverMethod::Tsit45));
    WITHOUT_CORRECTION.with(|flag| flag.set(false));
    let [value, gradient, hessian] = result.unwrap();
    eprintln!(
        "without the correction: value {value:.2e}, gradient {gradient:.2e}, Hessian {hessian:.2e}"
    );
    assert!(
        value < 1e-8 && gradient < 1e-7,
        "values and first order are unaffected"
    );
    assert!(
        hessian > 0.1 * A * A,
        "the second derivative in the lag missed nothing: {hessian:e}"
    );
}

/// The fourth-order pass (dense) against every derivative of the closed form through the fourth,
/// at rtol 1e-6 to 1e-10. A derivative of order `m` in the lag needs the corrections at
/// `tau .. (m-1) tau` and the time jets `y'' .. y^(m)` at the delayed instant.
#[test]
fn fourth_order_matches_the_closed_form() {
    let plan = closed_form_plan(A, TAU);
    let outputs = closed_form_outputs();
    let subject = observations(&outputs);
    let values = [("A", A), ("TAU", TAU), ("SIGMA", 0.1)];
    let fixed = higher_seeds(&values, &["A", "TAU"]);
    for (method, rtol) in METHODS
        .into_iter()
        .flat_map(|m| [(m, 1e-6), (m, 1e-8), (m, 1e-10)])
    {
        let predictions = simulate_with(
            &plan,
            &subject,
            &fixed,
            &BTreeMap::new(),
            policy(method, rtol),
            method,
            None,
            PRODUCTION_PIECES,
        )
        .unwrap();
        let (_, pushed) = crate::ode::delay_driver::store_peak();
        let mut worst = [0.0_f64; 5];
        for ((_, dual), &t) in predictions.iter().zip(&outputs) {
            let relative = |got: f64, exact: f64| (got - exact).abs() / exact.abs().max(1.0);
            let lag_count = |index: &[usize]| index.iter().filter(|&&c| c == 1).count();
            let exact = |index: &[usize]| {
                let j = lag_count(index);
                closed_form(A, TAU, t, index.len() - j, j)
            };
            worst[0] = worst[0].max(relative(dual.value, exact(&[])));
            for p in 0..2 {
                worst[1] = worst[1].max(relative(dual.d1[p], exact(&[p])));
                for q in 0..2 {
                    worst[2] = worst[2].max(relative(dual.d2.get(p, q), exact(&[p, q])));
                    for r in 0..2 {
                        worst[3] = worst[3].max(relative(dual.d3[[p, q, r]], exact(&[p, q, r])));
                        for s in 0..2 {
                            worst[4] =
                                worst[4].max(relative(dual.d4[[p, q, r, s]], exact(&[p, q, r, s])));
                        }
                    }
                }
            }
        }
        eprintln!(
            "fourth order {method:?} rtol {rtol:e} ({pushed} nodes): worst by order {worst:?}"
        );
        // tsit45 integrates the piecewise polynomial exactly; bdf follows its tolerance at every
        // order (the time jets are never differentiated, so no order loses a power of the step).
        let bound = match method {
            GenericOdeSolverMethod::Tsit45 => 1e-12,
            _ => 1e3 * rtol,
        };
        assert!(
            worst.iter().all(|&w| w < bound),
            "{method:?} at {rtol:e}: {worst:?} against {bound:e}"
        );
    }
}

/// The production shapes: the lag a fixed effect (theta-typed) and `A` a random effect, under the
/// Laplace gradient's grading (third order, at most one theta index) and the exact Hessian's
/// (fourth order, at most two). The movement's cube (Hessian) or square (ThetaLinear) is dropped
/// by the shape, so the Taylor series and the jets stop below `K`; every slot the shape keeps
/// equals the dense pass's.
#[test]
fn graded_shapes_stop_the_jets_early_and_keep_every_slot_exact() {
    use mantra_model::GradingPolicy;
    let plan = closed_form_plan(A, TAU);
    let outputs = closed_form_outputs();
    let subject = observations(&outputs);
    let values = [("TAU", TAU), ("A", A), ("SIGMA", 0.1)];
    let graded = |policy: GradingPolicy, max_order: u8| -> BTreeMap<SemanticId, HigherOrderDual> {
        values
            .iter()
            .map(|(id, value)| {
                let mut dual =
                    HigherOrderDual::constant_through_order_graded(*value, 2, max_order, 1, policy);
                match *id {
                    "TAU" => dual.d1[0] = 1.0,
                    "A" => dual.d1[1] = 1.0,
                    _ => {}
                }
                (SemanticId((*id).into()), dual)
            })
            .collect()
    };
    for method in METHODS {
        let solve = |fixed: &BTreeMap<SemanticId, HigherOrderDual>| {
            simulate_with(
                &plan,
                &subject,
                fixed,
                &BTreeMap::new(),
                policy(method, 1e-10),
                method,
                None,
                PRODUCTION_PIECES,
            )
            .unwrap()
        };
        let dense = solve(&higher_seeds(&values, &["TAU", "A"]));
        for (policy, max_order) in [
            (GradingPolicy::Hessian, 4),
            (GradingPolicy::Gradient, 3),
            (GradingPolicy::ThetaLinear, 3),
        ] {
            let shaped = solve(&graded(policy, max_order));
            let mut worst: f64 = 0.0;
            let mut compared = 0;
            for ((_, got), (_, full)) in shaped.iter().zip(&dense) {
                let mut check = |a: f64, b: f64| {
                    worst = worst.max((a - b).abs() / b.abs().max(1.0));
                    compared += 1;
                };
                check(got.value, full.value);
                for p in 0..2 {
                    check(got.d1[p], full.d1[p]);
                    for q in p..2 {
                        if got.d2.retains(p, q) {
                            check(got.d2.get(p, q), full.d2.get(p, q));
                        }
                        for r in q..2 {
                            if got.d3.retains([p, q, r]) {
                                check(got.d3[[p, q, r]], full.d3[[p, q, r]]);
                            }
                            for s in r..2 {
                                if max_order >= 4 && got.d4.retains([p, q, r, s]) {
                                    check(got.d4[[p, q, r, s]], full.d4[[p, q, r, s]]);
                                }
                            }
                        }
                    }
                }
            }
            eprintln!("{method:?} {policy:?}: {compared} slots, worst {worst:.2e} from dense");
            // tsit45 is exact on this piecewise polynomial, so a slot the truncation reached would
            // show; bdf's steps differ with the carried shape (its error test sees other slots),
            // so the two solves agree to its tolerance.
            let bound = match method {
                GenericOdeSolverMethod::Tsit45 => 1e-13,
                _ => 1e-7,
            };
            assert!(worst < bound, "{method:?} {policy:?}: {worst:e}");
        }
    }
}

const FIXTURE: &str = concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/../../validation/differential_classes/fixtures/dde/delayed_inhibition.model.json"
);

const STRUCTURAL: [(&str, f64); 5] = [
    ("K", 0.3),
    ("KOUT", 0.5),
    ("IC50", 2.0),
    ("R0", 10.0),
    ("TAU", 2.0),
];

/// The slice's fixture, one subject dosed 10 mg, both states observed clear of the breakpoints.
fn fixture_case() -> (ExecutableModelPlan, SubjectEvents) {
    let document = std::fs::read(FIXTURE).unwrap();
    let plan = load_model_package(&document)
        .unwrap()
        .package
        .compile()
        .unwrap();
    let mut records = vec![EventRecord {
        record_values: Default::default(),
        nominal_time: None,
        endpoint: None,
        subject: SubjectId("s1".into()),
        time: 0.0,
        order: Some(0),
        source_row: 0,
        event: EventKind::BolusDose { amount: 10.0 },
    }];
    for time in [0.5, 1.5, 3.2, 4.4, 5.7, 7.1, 9.3, 12.6] {
        for endpoint in ["CP", "RESP"] {
            let row = records.len();
            records.push(EventRecord {
                record_values: Default::default(),
                nominal_time: None,
                endpoint: Some(SemanticId(endpoint.into())),
                subject: SubjectId("s1".into()),
                time,
                order: Some(row as i32),
                source_row: row,
                event: EventKind::Observation { value: 0.0 },
            });
        }
    }
    (plan, compile_events(&records).unwrap().subjects.remove(0))
}

fn with_residuals(structural: &[(&'static str, f64)]) -> Vec<(&'static str, f64)> {
    let mut values = structural.to_vec();
    values.extend([("SIGMA_A", 0.05), ("SIGMA_R", 0.2)]);
    values
}

/// The second-order pass of the slice's fixture against central differences of the validated
/// first-order pass, in every structural parameter, the lag included: the Hessian's rows are the
/// first-order gradient's own derivatives.
#[test]
fn second_order_matches_central_differences_of_the_first_order_gradient() {
    let (plan, subject) = fixture_case();
    let seeded: Vec<&str> = STRUCTURAL.iter().map(|(id, _)| *id).collect();
    for method in METHODS {
        let values = with_residuals(&STRUCTURAL);
        let second = simulate_with(
            &plan,
            &subject,
            &second_seeds(&values, &seeded),
            &BTreeMap::new(),
            policy(method, 1e-11),
            method,
            None,
            PRODUCTION_PIECES,
        )
        .unwrap();
        let first_at = |values: &[(&str, f64)]| {
            simulate_subject_delayed_with(
                &plan,
                &subject,
                &first_seeds(values, &seeded),
                &BTreeMap::new(),
                false,
                policy(method, 1e-12),
                None,
                PRODUCTION_PIECES,
            )
            .unwrap()
        };
        let first = first_at(&values);
        let mut worst_gradient: f64 = 0.0;
        for ((_, dual), (_, value)) in second.iter().zip(&first) {
            for (d, g) in value.derivatives.iter().enumerate() {
                worst_gradient =
                    worst_gradient.max((dual.gradient[d] - g).abs() / g.abs().max(1.0));
            }
        }
        let mut worst: f64 = 0.0;
        let mut worst_tau: f64 = 0.0;
        let p = seeded.len();
        for (i, id) in seeded.iter().enumerate() {
            let step = 1e-4 * STRUCTURAL[i].1;
            let moved = |by: f64| {
                let structural: Vec<(&'static str, f64)> = STRUCTURAL
                    .iter()
                    .map(|(k, v)| (*k, if k == id { v + by } else { *v }))
                    .collect();
                first_at(&with_residuals(&structural))
            };
            let (up, down) = (moved(step), moved(-step));
            for (r, (_, dual)) in second.iter().enumerate() {
                for j in 0..p {
                    let difference =
                        (up[r].1.derivatives[j] - down[r].1.derivatives[j]) / (2.0 * step);
                    let error = (dual.hessian.as_flat()[i * p + j] - difference).abs()
                        / difference.abs().max(1.0);
                    worst = worst.max(error);
                    if *id == "TAU" || seeded[j] == "TAU" {
                        worst_tau = worst_tau.max(error);
                    }
                }
            }
        }
        eprintln!(
            "fixture {method:?}: gradient against first order {worst_gradient:.2e}, Hessian \
against differences {worst:.2e}, in TAU {worst_tau:.2e}"
        );
        assert!(worst_gradient < 1e-6, "{method:?}: {worst_gradient:e}");
        assert!(worst < 1e-4, "{method:?}: {worst:e}");
    }
}

/// A record on a breakpoint whose instant the lag moves, where the second derivative jumps (the
/// kink at the start, propagated to `tau`), is refused at second order; first order carries it.
#[test]
fn a_record_on_a_moving_kink_is_refused_at_second_order() {
    let plan = closed_form_plan(A, TAU);
    let subject = observations(&[0.5, TAU + 1e-11, 1.7]);
    let values = [("A", A), ("TAU", TAU), ("SIGMA", 0.1)];
    let method = GenericOdeSolverMethod::Tsit45;
    let error = simulate_with(
        &plan,
        &subject,
        &second_seeds(&values, &["TAU"]),
        &BTreeMap::new(),
        policy(method, 1e-8),
        method,
        None,
        PRODUCTION_PIECES,
    )
    .unwrap_err()
    .to_string();
    assert!(
        error.contains("derivative of order 2 jumps there"),
        "{error}"
    );
    assert!(simulate_subject_delayed_with(
        &plan,
        &subject,
        &first_seeds(&values, &["TAU"]),
        &BTreeMap::new(),
        false,
        policy(method, 1e-8),
        None,
        PRODUCTION_PIECES,
    )
    .is_ok());
}

/// The passes the driver carries refuse every other stepper by name, and the higher-order pass
/// under an occasion drive is refused by name.
#[test]
fn other_steppers_are_refused_by_name_at_second_and_higher_order() {
    let plan = closed_form_plan(A, TAU);
    let subject = observations(&[0.5, 1.7]);
    let values = [("A", A), ("TAU", TAU), ("SIGMA", 0.1)];
    for method in [
        GenericOdeSolverMethod::Rodas4,
        GenericOdeSolverMethod::Esdirk34,
        GenericOdeSolverMethod::Rodas4Jet,
        GenericOdeSolverMethod::Tsit45Jet,
        GenericOdeSolverMethod::Vern7Jet,
        GenericOdeSolverMethod::Rodas4StaticBdf,
    ] {
        let second = crate::ode::simulate_subject_ode_forward_second_order_probing(
            &plan,
            &subject,
            &second_seeds(&values, &["A"]),
            &BTreeMap::new(),
            policy(method, 1e-8),
            crate::telemetry::SolveOrder::Second,
            None,
        )
        .unwrap_err()
        .to_string();
        assert!(second.contains("on bdf, tsit45 or auto only"), "{second}");
        let higher = crate::ode::simulate_subject_ode_forward_higher_order(
            &plan,
            &subject,
            &higher_seeds(&values, &["A"]),
            &BTreeMap::new(),
            policy(method, 1e-8),
        )
        .unwrap_err()
        .to_string();
        assert!(higher.contains("on bdf, tsit45 or auto only"), "{higher}");
    }
    // `auto` and the defaults reach the driver.
    let second = crate::ode::simulate_subject_ode_forward_second_order_probing(
        &plan,
        &subject,
        &second_seeds(&values, &["A"]),
        &BTreeMap::new(),
        GenericOdeSolverPolicy::default(),
        crate::telemetry::SolveOrder::Second,
        None,
    )
    .unwrap();
    assert_eq!(second.len(), 2);
    let higher = crate::ode::simulate_subject_ode_forward_higher_order(
        &plan,
        &subject,
        &higher_seeds(&values, &["A"]),
        &BTreeMap::new(),
        GenericOdeSolverPolicy::default(),
    )
    .unwrap();
    assert_eq!(higher.len(), 2);
    assert!((second[1].1.value - higher[1].1.value).abs() < 1e-7);
}
