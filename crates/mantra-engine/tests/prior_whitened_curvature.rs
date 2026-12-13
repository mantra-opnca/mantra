//! Issue #271: the prior-whitened curvature of a subject's conditional Hessian, against closed
//! forms the engine does not compute.
//!
//! The model is a `generic_ode` ramp, `Central(t) = D + R exp(eta_1) t`, with an additive-normal
//! residual, so one observation `y` at time `t` has
//!
//! ```text
//! g = R exp(eta_1) t,   J = (g^2 - (y - f) g) / sigma^2,   H = Omega^-1 + J e_1 e_1^T
//! ```
//!
//! and the whitened spectrum is `{1 + J Omega_11}` at `q = 1` and `{1, 1 + J Omega_11}` at
//! `q = 2` whatever the correlation. A positive residual above `g` makes the data term
//! non-concave, which is the case the audit exists for.

use mantra_data::{
    compile_event_document, compile_events, load_event_document, DoseAdministration, EventKind,
    EventRecord, SegmentedPopulation,
};
use mantra_engine::prior_whitened_curvature::subject_mode_curvature;
use mantra_engine::{
    evaluate_population, evaluate_subject_detailed, evaluate_subject_detailed_seeded,
};
use mantra_model::held::{resolve_held_parameters, HeldParameterRequest, HeldTarget};
use mantra_model::{
    load_model_package, ExecutableModelPlan, RuntimePolicy, UnidentifiableEtaPolicy,
};
use mantra_types::math;
use mantra_types::{SemanticId, SubjectId};
use serde_json::{json, Value};
use std::path::PathBuf;

const DOSE: f64 = 10.0;
const SIGMA: f64 = 2.0;

fn compile(document: &Value) -> ExecutableModelPlan {
    load_model_package(&serde_json::to_vec(document).unwrap())
        .unwrap()
        .package
        .compile()
        .unwrap()
}

/// `Central' = R exp(ETA1)`, `Periph' = ETA2` (never observed), one endpoint on `Central`.
fn ramp_plan(rate: f64, omega: [[f64; 2]; 2]) -> ExecutableModelPlan {
    compile(&json!({
        "schema_version": "mantra.model-package/v1alpha5",
        "scientific_model": {
            "id": "prior-whitened-curvature-ramp",
            "parameters": [
                {"id": "R", "value": rate, "unit": {"symbol": "1"}, "domain": "positive", "role": "structural"},
                {"id": "SIG", "value": SIGMA, "unit": {"symbol": "1"}, "domain": "nonnegative", "role": "residual"}
            ],
            "random_effects": [
                {"id": "IIV", "effects": ["ETA1", "ETA2"],
                 "covariance": [[omega[0][0], omega[0][1]], [omega[1][0], omega[1][1]]]}
            ],
            "individual_parameters": [
                {"id": "r_i", "unit": {"symbol": "1"}, "expression": {"op": "multiply", "args": [
                    {"op": "fixed", "id": "R"},
                    {"op": "exp", "arg": {"op": "random_effect", "id": "ETA1"}}]}},
                {"id": "p_i", "unit": {"symbol": "1"}, "expression": {"op": "random_effect", "id": "ETA2"}}
            ],
            "components": [{
                "kind": "generic_ode", "id": "PK", "compartments": ["Central", "Periph"],
                "derivatives": [{"op": "individual", "id": "r_i"}, {"op": "individual", "id": "p_i"}],
                "dosing": {"mode": "direct", "dose_compartment": "Central"}
            }],
            "endpoints": [
                {"id": "DV", "component": "PK", "prediction": {"compartment": {"id": "Central"}},
                 "likelihood": {"kind": "additive_normal", "sigma_add": "SIG"}}
            ]
        },
        "data_bindings": [], "capability_requirements": [], "extensions": {}
    }))
}

fn record(row: usize, time: f64, event: EventKind) -> EventRecord {
    EventRecord {
        record_values: Default::default(),
        nominal_time: None,
        endpoint: None,
        subject: SubjectId("s1".into()),
        time,
        order: None,
        source_row: row,
        event,
    }
}

fn subject(observations: &[(f64, f64)]) -> SegmentedPopulation {
    let mut records = vec![record(
        0,
        0.0,
        EventKind::Dose {
            administration: DoseAdministration::Iv,
            amount: Some(DOSE),
            rate: None,
            duration: None,
            lag: None,
            bioavailability: None,
            tags: Default::default(),
        },
    )];
    for (row, (time, value)) in observations.iter().enumerate() {
        records.push(record(
            row + 1,
            *time,
            EventKind::Observation { value: *value },
        ));
    }
    compile_events(&records).unwrap()
}

fn policy() -> RuntimePolicy {
    RuntimePolicy {
        eta_tolerance: 1e-11,
        eta_max_iterations: 400,
        ..RuntimePolicy::default()
    }
}

/// The data term's second derivative in `eta_1`, in closed form.
fn data_curvature(rate: f64, eta_1: f64, observations: &[(f64, f64)]) -> f64 {
    observations
        .iter()
        .map(|(time, value)| {
            let g = rate * math::exp(eta_1) * time;
            (g * g - (value - DOSE - g) * g) / (SIGMA * SIGMA)
        })
        .sum()
}

/// A subject built so that `eta* = 1` is its mode and the whitened eigenvalue there is 0.2: the
/// Laplace Gaussian is five times wider than the prior in variance. The un-whitened Hessian is
/// 0.8 here, so a statistic that forgets the prior reads this subject as nearly unremarkable.
#[test]
fn constructed_subject_has_the_closed_form_eigenvalue_at_its_mode() {
    let (omega, eta_star, target) = (0.25, 1.0_f64, 0.2);
    // 1 + J omega = 1 - eta* + omega g^2 / sigma^2 at a stationary point.
    let g = ((target - 1.0 + eta_star) * SIGMA * SIGMA / omega).sqrt();
    let rate = g / math::exp(eta_star);
    let value = DOSE + g + eta_star * SIGMA * SIGMA / (omega * g);
    let observations = [(1.0, value)];
    // ETA2 is given its own unit variance and no data, so it adds the eigenvalue 1.
    let plan = ramp_plan(rate, [[omega, 0.0], [0.0, 1.0]]);
    let population = subject(&observations);
    let subject = &population.subjects[0];

    let at_mode = subject_mode_curvature(&plan, subject, &[eta_star, 0.0], &policy())
        .unwrap()
        .unwrap();
    assert!(
        (at_mode.curvature.eigenvalues[0] - target).abs() < 1e-8,
        "{:?}",
        at_mode.curvature.eigenvalues
    );
    assert!((at_mode.curvature.eigenvalues[1] - 1.0).abs() < 1e-8);
    assert_eq!(at_mode.coordinates, vec![0, 1]);
    // The widest direction is one prior standard deviation of ETA1.
    assert!((at_mode.curvature.widest_direction[0] - omega.sqrt()).abs() < 1e-8);
    assert!(at_mode.curvature.widest_direction[1].abs() < 1e-8);

    // The search finds that mode from a cold start, and the audit at the evaluation's own eta
    // reads the matrix behind the evaluation's log-determinant.
    for evaluation in [
        evaluate_subject_detailed(&plan, subject, &policy()).unwrap(),
        evaluate_subject_detailed_seeded(&plan, subject, &policy(), Some(&[eta_star, 0.0]))
            .unwrap(),
    ] {
        assert!(
            (evaluation.eta[0] - eta_star).abs() < 1e-6,
            "{:?}",
            evaluation.eta
        );
        let audited = subject_mode_curvature(&plan, subject, &evaluation.eta, &policy())
            .unwrap()
            .unwrap();
        assert!((audited.curvature.smallest() - target).abs() < 1e-5);
        assert_eq!(
            audited.hessian_log_determinant.unwrap(),
            evaluation.hessian_log_determinant
        );
        // ln|H| = ln|W| - ln|Omega|.
        let whitened = audited.curvature.log_determinant().unwrap();
        assert!((whitened - math::ln(omega) - evaluation.hessian_log_determinant).abs() < 1e-9);
    }
}

/// Away from any mode, with a correlated prior: `{1, 1 + J Omega_11}` on either side of one.
#[test]
fn correlated_prior_with_data_on_one_effect() {
    let omega = [[0.5, 0.36], [0.36, 0.4]];
    let rate = 0.7;
    let plan = ramp_plan(rate, omega);
    for (observations, eta) in [
        (vec![(1.0, 14.0), (2.0, 19.5)], [0.3, -0.2]),
        (vec![(1.0, 10.9), (2.0, 11.6)], [-0.4, 0.5]),
    ] {
        let population = subject(&observations);
        let expected = 1.0 + data_curvature(rate, eta[0], &observations) * omega[0][0];
        let measured = subject_mode_curvature(&plan, &population.subjects[0], &eta, &policy())
            .unwrap()
            .unwrap()
            .curvature
            .eigenvalues;
        let (low, high) = (expected.min(1.0), expected.max(1.0));
        assert!(
            (measured[0] - low).abs() < 1e-8,
            "{measured:?} vs {low}, {high}"
        );
        assert!(
            (measured[1] - high).abs() < 1e-8,
            "{measured:?} vs {low}, {high}"
        );
    }
}

/// `CL_i = CL exp(ETA_CL)`, `V_i = V exp(ETA_V)`, intravenous bolus, additive-normal residual:
/// the kernel held-zero random effects are supported on (issue #199).
fn one_compartment_plan(clearance: f64, volume: f64, omega: [f64; 2]) -> ExecutableModelPlan {
    compile(&json!({
        "schema_version": "mantra.model-package/v1alpha5",
        "scientific_model": {
            "id": "prior-whitened-curvature-one-compartment",
            "parameters": [
                {"id": "CL", "value": clearance, "unit": {"symbol": "L/h"}, "domain": "positive", "role": "structural"},
                {"id": "V", "value": volume, "unit": {"symbol": "L"}, "domain": "positive", "role": "structural"},
                {"id": "SIG", "value": SIGMA, "unit": {"symbol": "mg/L"}, "domain": "nonnegative", "role": "residual"}
            ],
            "random_effects": [
                {"id": "IIV", "effects": ["ETA_CL", "ETA_V"],
                 "covariance": [[omega[0], 0.0], [0.0, omega[1]]]}
            ],
            "individual_parameters": [
                {"id": "CL_i", "unit": {"symbol": "L/h"}, "expression": {"op": "multiply", "args": [
                    {"op": "fixed", "id": "CL"},
                    {"op": "exp", "arg": {"op": "random_effect", "id": "ETA_CL"}}]}},
                {"id": "V_i", "unit": {"symbol": "L"}, "expression": {"op": "multiply", "args": [
                    {"op": "fixed", "id": "V"},
                    {"op": "exp", "arg": {"op": "random_effect", "id": "ETA_V"}}]}}
            ],
            "components": [{
                "kind": "one_compartment_linear", "id": "PK", "administration": "iv_bolus",
                "clearance": "CL_i", "volume": "V_i"
            }],
            "endpoints": [
                {"id": "DV", "component": "PK", "prediction": "central_concentration",
                 "likelihood": {"kind": "additive_normal", "sigma_add": "SIG"}}
            ]
        },
        "data_bindings": [], "capability_requirements": [], "extensions": {}
    }))
}

fn hold(plan: ExecutableModelPlan, effects: &[&str]) -> ExecutableModelPlan {
    let request = HeldParameterRequest::new(vec![HeldTarget::RandomEffectGroup {
        block: SemanticId("IIV".into()),
        effects: effects.iter().map(|id| SemanticId((*id).into())).collect(),
    }]);
    let held = resolve_held_parameters(&plan.model, &request).unwrap();
    plan.with_held_parameters(&held).unwrap()
}

/// A held-zero effect is a point mass, not a direction of the Laplace Gaussian: its row and
/// column leave the audited matrix exactly as they leave the log-determinant. Kept in, its zero
/// prior variance would whiten the direction to an eigenvalue of zero and flag every subject.
///
/// With `u = (CL/V) exp(eta) t` the prediction `f = (D/V) exp(-u)` has `f' = -u f` and
/// `f'' = u (u - 1) f` in `eta`, so `J = sum (f'^2 - (y - f) f'') / sigma^2`.
#[test]
fn held_zero_effects_are_left_out_of_the_audited_matrix() {
    let (clearance, volume, omega) = (2.0, 5.0, 0.25);
    let plan = hold(
        one_compartment_plan(clearance, volume, [omega, 0.0]),
        &["ETA_V"],
    );
    let observations = [(1.0, 0.4), (3.0, 1.9), (6.0, 0.1)];
    let population = subject(&observations);
    let subject = &population.subjects[0];
    let evaluation = evaluate_subject_detailed(&plan, subject, &policy()).unwrap();
    let audited = subject_mode_curvature(&plan, subject, &evaluation.eta, &policy())
        .unwrap()
        .unwrap();
    assert_eq!(audited.coordinates, vec![0]);
    let data: f64 = observations
        .iter()
        .map(|(time, value)| {
            let u = clearance / volume * math::exp(evaluation.eta[0]) * time;
            let f = DOSE / volume * math::exp(-u);
            ((u * f).powi(2) - (value - f) * u * (u - 1.0) * f) / (SIGMA * SIGMA)
        })
        .sum();
    assert_eq!(audited.curvature.eigenvalues.len(), 1);
    assert!(
        (audited.curvature.eigenvalues[0] - (1.0 + data * omega)).abs() < 1e-10,
        "{:?} vs {}",
        audited.curvature.eigenvalues,
        1.0 + data * omega
    );
    assert_eq!(
        audited.hessian_log_determinant.unwrap(),
        evaluation.hessian_log_determinant
    );
}

/// With every effect held at zero there is no Laplace term, and nothing to audit.
#[test]
fn no_free_effect_is_nothing_to_audit() {
    let plan = hold(
        one_compartment_plan(2.0, 5.0, [0.0, 0.0]),
        &["ETA_CL", "ETA_V"],
    );
    let population = subject(&[(1.0, 1.4)]);
    assert!(
        subject_mode_curvature(&plan, &population.subjects[0], &[0.0, 0.0], &policy())
            .unwrap()
            .is_none()
    );
}

fn fixture(model: &str, events: &str) -> (ExecutableModelPlan, SegmentedPopulation) {
    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..");
    let plan = load_model_package(&std::fs::read(root.join(model)).unwrap())
        .unwrap()
        .package
        .compile()
        .unwrap();
    let loaded = load_event_document(&std::fs::read(root.join(events)).unwrap()).unwrap();
    (plan, compile_event_document(&loaded.document).unwrap())
}

/// The audit recomputes the Hessian at the reported mode. That is the audited matrix only if it
/// is the matrix the reported log-determinant was taken from, on every exit of the subject
/// evaluation: the full search, a covariate-bound plan, and the shrink-to-prior-mean subspace
/// search (whose Hessian is taken at a lifted point).
#[test]
fn recomputed_hessian_is_the_one_behind_the_reported_log_determinant() {
    let default = RuntimePolicy::default();
    let shrink = RuntimePolicy {
        unidentifiable_eta_policy: UnidentifiableEtaPolicy::ShrinkToPriorMean,
        ..RuntimePolicy::default()
    };
    let cases = [
        (
            "fixtures/one_compartment_oral.model.json",
            "fixtures/one_compartment_oral.events.json",
            &default,
        ),
        (
            "validation/basic/fixtures/simple_initial.model.json",
            "validation/basic/fixtures/simple_population.events.json",
            &default,
        ),
        (
            "validation/basic/fixtures/simple_covariate.model.json",
            "validation/basic/fixtures/simple_covariate.events.json",
            &default,
        ),
        (
            "fixtures/one_compartment_oral.model.json",
            "fixtures/one_compartment_oral.events.json",
            &shrink,
        ),
        (
            "validation/basic/fixtures/simple_initial.model.json",
            "validation/basic/fixtures/simple_population.events.json",
            &shrink,
        ),
    ];
    let mut compared = 0;
    for (model, events, policy) in cases {
        let (plan, population) = fixture(model, events);
        let evaluation = evaluate_population(&plan, &population, policy).unwrap();
        assert!(evaluation.failures.is_empty(), "{model}");
        for subject_evaluation in &evaluation.subjects {
            let subject = population
                .subjects
                .iter()
                .find(|subject| subject.subject == subject_evaluation.subject)
                .unwrap();
            let audited = subject_mode_curvature(&plan, subject, &subject_evaluation.eta, policy)
                .unwrap()
                .unwrap();
            let reported = subject_evaluation.hessian_log_determinant;
            let recomputed = audited.hessian_log_determinant.unwrap();
            assert!(
                (recomputed - reported).abs() <= 1e-12 * reported.abs().max(1.0),
                "{model} {}: {recomputed} vs {reported}",
                subject.subject.0
            );
            // ln|W| = ln|H| + ln|Omega|, from the eigenvalues on one side and two Cholesky
            // factors on the other.
            let omega_lower = mantra_model::cholesky(&plan.omega).unwrap();
            let omega_logdet: f64 = (0..omega_lower.len())
                .map(|i| 2.0 * math::ln(omega_lower[i][i]))
                .sum();
            assert!(
                (audited.curvature.log_determinant().unwrap() - reported - omega_logdet).abs()
                    < 1e-8
            );
            compared += 1;
        }
    }
    assert!(compared >= 20, "{compared}");
}
