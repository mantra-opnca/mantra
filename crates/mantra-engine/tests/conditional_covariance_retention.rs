//! The whitened conditional covariance an EM E-step reads (issue #307): kept from the factor the
//! Laplace term already formed, only when the policy asks, and equal to the latent-basis posterior
//! covariance that `eta_posterior_covariance` computes afresh (a new observation Hessian and a new
//! factorization, so the two share no step).

use mantra_data::{compile_events, load_event_document};
use mantra_engine::{eta_posterior_covariance, evaluate_population};
use mantra_model::{load_model_package, RuntimePolicy};

const MODEL: &[u8] = include_bytes!("../../../fixtures/one_compartment_oral.model.json");
const EVENTS: &[u8] = include_bytes!("../../../fixtures/one_compartment_oral.events.json");

#[test]
fn the_retained_covariance_is_the_posterior_covariance_and_changes_nothing_else() {
    let plan = load_model_package(MODEL)
        .unwrap()
        .package
        .compile()
        .unwrap();
    let events = load_event_document(EVENTS).unwrap().document;
    let population = compile_events(&events.records).unwrap();
    let plain = evaluate_population(&plan, &population, &RuntimePolicy::default()).unwrap();
    let policy = RuntimePolicy {
        retain_conditional_covariance: true,
        ..RuntimePolicy::default()
    };
    let retained = evaluate_population(&plan, &population, &policy).unwrap();
    // Nothing reported moves.
    assert_eq!(
        serde_json::to_string(&plain).unwrap(),
        serde_json::to_string(&retained).unwrap()
    );
    let lower = plan.omega_lower().unwrap().to_vec();
    let q = lower.len();
    for (subject, evaluation) in population.subjects.iter().zip(&retained.subjects) {
        assert_eq!(subject.subject, evaluation.subject);
        assert!(plain
            .subjects
            .iter()
            .all(|s| s.conditional_covariance_whitened.is_none()));
        let whitened = evaluation.conditional_covariance_whitened.as_ref().unwrap();
        // L W^-1 L^T against the fresh latent-basis inverse.
        let mut latent = vec![vec![0.0; q]; q];
        for i in 0..q {
            for j in 0..q {
                latent[i][j] = (0..q)
                    .flat_map(|a| (0..q).map(move |b| (a, b)))
                    .map(|(a, b)| lower[i][a] * whitened[a][b] * lower[j][b])
                    .sum();
            }
        }
        let fresh =
            eta_posterior_covariance(&plan, subject, &evaluation.eta, policy.generic_ode_solver)
                .unwrap();
        for i in 0..q {
            for j in 0..q {
                let scale = (fresh[i][i] * fresh[j][j]).sqrt();
                assert!(
                    (latent[i][j] - fresh[i][j]).abs() <= 1e-9 * scale,
                    "{}: [{i}][{j}] {} vs {}",
                    evaluation.subject.0,
                    latent[i][j],
                    fresh[i][j]
                );
            }
        }
    }
}
