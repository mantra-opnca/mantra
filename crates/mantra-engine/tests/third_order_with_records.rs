//! Issue #222: `conditional_nll_joint_third_order_with_records` composes the conditional
//! objective's third-order jet from the per-record jets of one kernel pass, which the
//! expected-curvature closure then also reads. It must be exactly the two passes it replaces: the
//! jet `conditional_nll_joint_derivatives` gives at order 3 under the `Hessian` grading, and the
//! records `simulate_subject_with_joint_third_order_sensitivities` gives under the same grading.

use mantra_data::{compile_event_document, load_event_document};
use mantra_engine::{
    conditional_nll_joint_derivatives, conditional_nll_joint_third_order_with_records,
    simulate_subject_with_joint_third_order_sensitivities,
};
use mantra_model::{load_model_package, GradingPolicy, RuntimePolicy};

const MODEL: &str = concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/../../fixtures/one_compartment_oral.model.json"
);
const EVENTS: &str = concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/../../fixtures/one_compartment_oral.events.json"
);

#[test]
fn one_pass_is_the_two_passes_it_replaces_bit_for_bit() {
    let plan = load_model_package(&std::fs::read(MODEL).unwrap())
        .unwrap()
        .package
        .compile()
        .unwrap();
    let loaded = load_event_document(&std::fs::read(EVENTS).unwrap()).unwrap();
    let population = compile_event_document(&loaded.document).unwrap();
    let solver = RuntimePolicy::default().generic_ode_solver;
    let eta: Vec<f64> = (0..plan.eta_dimension())
        .map(|i| 0.1 - 0.07 * i as f64)
        .collect();
    for subject in &population.subjects {
        let (jet, records) =
            conditional_nll_joint_third_order_with_records(&plan, subject, &eta, solver)
                .unwrap()
                .expect("the plan's pass is the model's own");
        let expected = conditional_nll_joint_derivatives(
            &plan,
            subject,
            &eta,
            3,
            GradingPolicy::Hessian,
            solver,
        )
        .unwrap();
        assert_eq!(format!("{jet:?}"), format!("{expected:?}"));
        let expected_records = simulate_subject_with_joint_third_order_sensitivities(
            &plan,
            subject,
            &eta,
            GradingPolicy::Hessian,
            solver,
        )
        .unwrap();
        assert_eq!(format!("{records:?}"), format!("{expected_records:?}"));
    }
}
