//! Issue #194: a `generic_ode` whose model rule emits a dose at a model-computed time.
//!
//! The fixture is `dA/dt = -k A`, a dose of 10 at 0 and a rescue dose of 5 at `TRES_i = TRES
//! exp(ETA_T)` after the state start, so `A(t) = 10 exp(-k t) + H(t - tau) 5 exp(-k (t - tau))`
//! with `k = K exp(ETA_K)`. The derivatives in `ETA_T` are `5 k tau exp(-k (t - tau))` after the
//! dose (the timing derivative `dA/dtau = k * 5 exp(-k (t - tau))`, `dtau/dETA_T = tau`), exact at
//! every order by the moving-instant jump, and zero before it. A solver that treats the generated
//! instant as data returns zero for every derivative in `ETA_T`.

use mantra_data::{compile_event_document, CanonicalEventDocument, SubjectEvents};
use mantra_engine::{
    simulate_subject, simulate_subject_with_second_order_sensitivities,
    simulate_subject_with_sensitivities,
};
use mantra_model::{load_model_package, ExecutableModelPlan, GenericOdeSolverPolicy};
use mantra_types::math;

const MODEL: &[u8] = include_bytes!("../../../validation/model_events/fixtures/rescue.model.json");
const EVENTS: &[u8] =
    include_bytes!("../../../validation/model_events/fixtures/rescue.events.json");
const ETA: [f64; 2] = [0.1, 0.1];

fn compile(bytes: &[u8]) -> ExecutableModelPlan {
    load_model_package(bytes)
        .unwrap()
        .package
        .compile()
        .unwrap()
}

fn subject() -> SubjectEvents {
    let document: CanonicalEventDocument = serde_json::from_slice(EVENTS).unwrap();
    compile_event_document(&document)
        .unwrap()
        .subjects
        .remove(0)
}

fn rates(eta: [f64; 2]) -> (f64, f64) {
    (0.3 * math::exp(eta[0]), 6.0 * math::exp(eta[1]))
}

fn amount(t: f64, eta: [f64; 2]) -> f64 {
    let (k, tau) = rates(eta);
    let mut a = 10.0 * math::exp(-k * t);
    if t >= tau {
        a += 5.0 * math::exp(-k * (t - tau));
    }
    a
}

fn shifted(eta: [f64; 2], index: usize, h: f64) -> [f64; 2] {
    let mut out = eta;
    out[index] += h;
    out
}

#[test]
fn a_generated_dose_is_applied_at_the_model_computed_time() {
    let plan = compile(MODEL);
    let predictions =
        simulate_subject(&plan, &subject(), &ETA, GenericOdeSolverPolicy::default()).unwrap();
    assert_eq!(predictions.len(), 7);
    for prediction in predictions {
        let exact = amount(prediction.time, ETA);
        assert!(
            (prediction.prediction - exact).abs() <= 2e-6 * exact,
            "A({}) = {} against {exact}",
            prediction.time,
            prediction.prediction
        );
    }
}

#[test]
fn the_timing_derivative_is_exact_and_zero_before_the_dose() {
    let plan = compile(MODEL);
    let rows = simulate_subject_with_sensitivities(
        &plan,
        &subject(),
        &ETA,
        GenericOdeSolverPolicy::default(),
    )
    .unwrap();
    let (k, tau) = rates(ETA);
    for row in rows {
        let t = row.prediction.time;
        let h = 1e-5;
        for index in 0..2 {
            let fd = (amount(t, shifted(ETA, index, h)) - amount(t, shifted(ETA, index, -h)))
                / (2.0 * h);
            let got = row.eta_derivatives[index];
            assert!(
                (got - fd).abs() <= 2e-5 * (1.0 + fd.abs()),
                "dA/dETA[{index}] at {t}: {got} against {fd}"
            );
        }
        if t >= tau {
            let exact = 5.0 * k * tau * math::exp(-k * (t - tau));
            assert!((row.eta_derivatives[1] - exact).abs() <= 2e-5 * exact);
        } else {
            assert_eq!(row.eta_derivatives[1], 0.0, "no timing effect before {tau}");
        }
    }
}

#[test]
fn the_second_order_timing_derivative_is_exact() {
    let plan = compile(MODEL);
    let rows = simulate_subject_with_second_order_sensitivities(
        &plan,
        &subject(),
        &ETA,
        GenericOdeSolverPolicy::default(),
    )
    .unwrap();
    for row in rows {
        let t = row.prediction.time;
        let h = 1e-3;
        let fd = (amount(t, shifted(ETA, 1, h)) - 2.0 * amount(t, ETA)
            + amount(t, shifted(ETA, 1, -h)))
            / (h * h);
        let got = row.eta_hessian[1][1];
        assert!(
            (got - fd).abs() <= 2e-4 * (1.0 + fd.abs()),
            "d2A/dETA_T2 at {t}: {got} against {fd}"
        );
    }
}
