//! Issue #82, stage 3: the `distribution` kind reproduces the convenience count likelihoods.
//!
//! `poisson` and `negative_binomial` predate the library; the library's `poisson(lambda)` and
//! `neg_binomial_2(mu, phi)` describe the same distributions. On the same data the two must give the
//! same conditional objective, derivatives and simulated draws — a check of the library against the
//! separately written built-ins, through the whole production stack (compile, evaluation, exact AD,
//! residual charts, simulation).

use mantra_data::{compile_event_document, load_event_document, SubjectEvents};
use mantra_engine::{
    conditional_nll, conditional_nll_joint_gradient_hessian, simulate_subject_stochastic,
    SimulationConfig,
};
use mantra_model::{load_model_package, ExecutableModelPlan, GenericOdeSolverPolicy};
use serde_json::{json, Value};

const MODEL: &[u8] = include_bytes!(
    "../../../validation/custom_likelihood/fixtures/one_compartment_negative_binomial.model.json"
);
const EVENTS: &[u8] = include_bytes!(
    "../../../validation/custom_likelihood/fixtures/one_compartment_poisson.events.json"
);

fn plan_with(likelihood: Value, residual_value: Option<f64>) -> ExecutableModelPlan {
    let mut document: Value = serde_json::from_slice(MODEL).unwrap();
    let science = &mut document["scientific_model"];
    science["endpoints"][0]["likelihood"] = likelihood;
    let parameters = science["parameters"].as_array_mut().unwrap();
    // The fixture's residual parameter is ALPHA; rename/retarget it for the run.
    parameters.retain(|p| p["role"] != "residual");
    if let Some(value) = residual_value {
        parameters.push(
            json!({"id": "DISP", "value": value, "unit": {"symbol": "1"},
                               "domain": "positive", "role": "residual"}),
        );
    }
    load_model_package(&serde_json::to_vec(&document).unwrap())
        .unwrap()
        .package
        .compile()
        .unwrap()
}

fn subjects() -> Vec<SubjectEvents> {
    let document = load_event_document(EVENTS).unwrap().document;
    let subjects = compile_event_document(&document).unwrap().subjects;
    assert!(!subjects.is_empty(), "the fixture must contain subjects");
    subjects
}

fn solver() -> GenericOdeSolverPolicy {
    GenericOdeSolverPolicy::default()
}

fn close(a: f64, b: f64) -> bool {
    (a - b).abs() <= 1e-12 * a.abs().max(b.abs()).max(1.0)
}

#[test]
fn library_poisson_equals_the_builtin_poisson_kind() {
    let builtin = plan_with(json!({"kind": "poisson"}), None);
    let library = plan_with(
        json!({"kind": "distribution", "family": "poisson",
               "parameters": {"lambda": {"prediction": {}}}}),
        None,
    );
    for subject in subjects() {
        let eta = vec![0.05; builtin.eta_dimension()];
        let a = conditional_nll(&builtin, &subject, &eta, solver()).unwrap();
        let b = conditional_nll(&library, &subject, &eta, solver()).unwrap();
        assert!(close(a, b), "objective {a} vs {b}");
        let (_, ga, ha) =
            conditional_nll_joint_gradient_hessian(&builtin, &subject, &eta, solver()).unwrap();
        let (_, gb, hb) =
            conditional_nll_joint_gradient_hessian(&library, &subject, &eta, solver()).unwrap();
        for i in 0..ga.len() {
            assert!(close(ga[i], gb[i]), "gradient[{i}] {} vs {}", ga[i], gb[i]);
            for j in 0..ga.len() {
                assert!(close(ha[i][j], hb[i][j]), "hessian[{i}][{j}]");
            }
        }
        let config = SimulationConfig {
            frem_experiment: None,
            follow_up_ends_at: None,
            grid_rows: Default::default(),
            seed: 5,
            replicates: 1,
            with_random_effects: true,
            with_residual_noise: true,
            run_id: None,
            capture_failures: false,
            generic_ode_solver: solver(),
        };
        let sa = simulate_subject_stochastic(&builtin, &subject, 0, &config).unwrap();
        let sb = simulate_subject_stochastic(&library, &subject, 0, &config).unwrap();
        let draws = |records: &[mantra_engine::SimulatedRecord]| -> Vec<f64> {
            records
                .iter()
                .filter_map(|r| r.simulated_observation)
                .collect()
        };
        assert!(!draws(&sa).is_empty(), "the subject must have observations");
        assert_eq!(draws(&sa), draws(&sb), "same seed, same exact sampler");
    }
}

#[test]
fn library_neg_binomial_2_equals_the_builtin_kind_under_phi_equals_one_over_alpha() {
    let alpha = 0.5;
    let builtin = plan_with(
        json!({"kind": "negative_binomial", "alpha": "DISP"}),
        Some(alpha),
    );
    let library = plan_with(
        json!({"kind": "distribution", "family": "neg_binomial_2",
               "parameters": {"mu": {"prediction": {}}, "phi": {"residual": {"id": "DISP"}}}}),
        Some(1.0 / alpha),
    );
    let p = builtin.fixed_parameter_ids.len();
    for subject in subjects() {
        let eta = vec![0.05; builtin.eta_dimension()];
        let a = conditional_nll(&builtin, &subject, &eta, solver()).unwrap();
        let b = conditional_nll(&library, &subject, &eta, solver()).unwrap();
        assert!(close(a, b), "objective {a} vs {b}");
        let (_, ga, ha) =
            conditional_nll_joint_gradient_hessian(&builtin, &subject, &eta, solver()).unwrap();
        let (_, gb, hb) =
            conditional_nll_joint_gradient_hessian(&library, &subject, &eta, solver()).unwrap();
        // The residual coordinate is log(alpha) for the built-in and log(phi) = -log(alpha) for the
        // library: its derivatives change sign at odd order and are otherwise identical.
        let n = ga.len();
        let sign = |i: usize| if i == p { -1.0 } else { 1.0 };
        for i in 0..n {
            assert!(
                close(ga[i] * sign(i), gb[i]),
                "gradient[{i}] {} vs {}",
                ga[i],
                gb[i]
            );
            for j in 0..n {
                assert!(
                    close(ha[i][j] * sign(i) * sign(j), hb[i][j]),
                    "hessian[{i}][{j}] {} vs {}",
                    ha[i][j],
                    hb[i][j]
                );
            }
        }
        let config = SimulationConfig {
            frem_experiment: None,
            follow_up_ends_at: None,
            grid_rows: Default::default(),
            seed: 9,
            replicates: 1,
            with_random_effects: true,
            with_residual_noise: true,
            run_id: None,
            capture_failures: false,
            generic_ode_solver: solver(),
        };
        let draws = |plan: &ExecutableModelPlan| -> Vec<f64> {
            simulate_subject_stochastic(plan, &subject, 0, &config)
                .unwrap()
                .iter()
                .filter_map(|r| r.simulated_observation)
                .collect()
        };
        assert!(!draws(&builtin).is_empty());
        assert_eq!(draws(&builtin), draws(&library));
    }
}
