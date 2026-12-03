//! Issue #293: the occasion joint-Laplace mode search from an indefinite cold start. At the
//! prior mean this subject's conditional Hessian has a negative eigenvalue (the start's clearance
//! is far from what its data say), so the damped Newton step is `-(H + d I)^-1 g` with `d` just
//! past it, billions of search units long. Unbounded, the search cycled between the prior mean and
//! a point 57 units out until its budget ran out, and the subject had no Laplace term; bounded to
//! the search's own radius where the Hessian has no factor, it converges in a few iterations.

use mantra_engine::occasion_execution::evaluate_subject_occasion_aware_laplace_detailed_and_period;
use mantra_engine::occasions::{build_subject_schedule, SubjectOccasionSchedule};
use mantra_model::{load_model_package, GenericOdeSolverPolicy, RuntimePolicy};
use serde_json::json;

/// `(time, dose amount, observation)`: one subject simulated by
/// `validation/scripts/segmented_iov_calibration.py` (replicate 1, `s000`).
const RECORDS: &[(f64, Option<f64>, f64)] = &[
    (0.0, Some(100.0), 0.0),
    (1.0, None, 4.92811247),
    (6.0, None, 3.43634888),
    (20.0, None, 1.76385511),
    (24.0, Some(100.0), 0.0),
    (25.0, None, 6.22174943),
    (30.0, None, 4.18338765),
    (44.0, None, 2.44510262),
    (48.0, Some(100.0), 0.0),
    (49.0, None, 6.34493424),
    (54.0, None, 4.24123144),
    (68.0, None, 2.16657791),
    (72.0, Some(100.0), 0.0),
    (73.0, None, 6.4579912),
    (78.0, None, 4.97962415),
    (92.0, None, 2.05423301),
];

fn plan(level: serde_json::Value) -> mantra_model::ExecutableModelPlan {
    let package = json!({
        "schema_version": "mantra.model-package/v1alpha5",
        "scientific_model": {
            "id": "indefinite-cold-start",
            "parameters": [
                {"id": "CL", "value": 3.0, "unit": {"symbol": "L/h"}, "domain": "positive", "role": "structural"},
                {"id": "V", "value": 25.0, "unit": {"symbol": "L"}, "domain": "positive", "role": "structural"},
                {"id": "SIGMA_ADD", "value": 0.3, "unit": {"symbol": "mg/L"}, "domain": "nonnegative", "role": "residual"}
            ],
            "random_effects": [
                {"id": "IIV", "effects": ["ETA_CL"], "covariance": [[0.05]]},
                {"id": "IOV", "effects": ["KAPPA_CL"], "covariance": [[0.05]], "level": level}
            ],
            "individual_parameters": [
                {"id": "CL_i", "unit": {"symbol": "L/h"}, "expression": {"op": "multiply", "args": [
                    {"op": "fixed", "id": "CL"},
                    {"op": "exp", "arg": {"op": "add", "args": [
                        {"op": "random_effect", "id": "ETA_CL"},
                        {"op": "random_effect", "id": "KAPPA_CL"}
                    ]}}
                ]}},
                {"id": "V_i", "unit": {"symbol": "L"}, "expression": {"op": "fixed", "id": "V"}}
            ],
            "components": [{"kind": "one_compartment_linear", "id": "PK", "administration": "iv_bolus",
                            "clearance": "CL_i", "volume": "V_i"}],
            "endpoints": [{"id": "DV", "component": "PK", "prediction": "central_concentration",
                           "likelihood": {"kind": "additive_normal", "sigma_add": "SIGMA_ADD"}}]
        },
        "data_bindings": [],
        "capability_requirements": [],
        "extensions": {}
    });
    load_model_package(&serde_json::to_vec(&package).unwrap())
        .unwrap()
        .package
        .compile()
        .unwrap()
}

#[test]
fn an_indefinite_cold_start_reaches_the_mode() {
    let records: Vec<serde_json::Value> = RECORDS
        .iter()
        .enumerate()
        .map(|(row, &(time, dose, value))| match dose {
            Some(amount) => json!({"subject": "s000", "time": time, "order": 0, "source_row": row,
                                   "kind": "dose", "administration": "iv", "amount": amount}),
            None => json!({"subject": "s000", "time": time, "order": 1, "source_row": row,
                           "kind": "observation", "value": value}),
        })
        .collect();
    let document = json!({"schema_version": "mantra.events/v1alpha5",
        "units": {"time": "h", "amount": "mg", "concentration": "mg/L"}, "records": records});
    let population = mantra_data::compile_event_document(
        &mantra_data::load_event_document(&serde_json::to_vec(&document).unwrap())
            .unwrap()
            .document,
    )
    .unwrap();
    let subject = &population.subjects[0];
    let observed = plan(
        json!({"occasion": {"trigger": {"kind": "dose", "every_nth": 100},
        "sharing": {"mode": "independent"}, "before_first_boundary": "join_first"}}),
    );
    let rule = observed
        .occasion_block
        .as_ref()
        .unwrap()
        .observed_rule("test")
        .unwrap();
    let policy = RuntimePolicy::default();
    let evaluate = |schedule: &SubjectOccasionSchedule| {
        evaluate_subject_occasion_aware_laplace_detailed_and_period(
            &observed,
            subject,
            schedule,
            None,
            policy.eta_tolerance,
            policy.eta_max_iterations,
            GenericOdeSolverPolicy::default(),
            None,
        )
        .unwrap()
        .result
    };
    let result = evaluate(&build_subject_schedule(rule, subject).unwrap());
    assert!(result.converged);
    assert!(result.iterations < 20, "{}", result.iterations);
    // The mode is where `eta + kappa` minimizes the conditional objective, about -0.53: the
    // cycle visited 0 and -57.
    assert!((result.mode[0] + 0.5266).abs() < 1e-3, "{:?}", result.mode);
    assert_eq!(result.mode[0].to_bits(), result.mode[1].to_bits());
    // The schedule built from no cuts is the same schedule.
    let from_cuts = evaluate(&SubjectOccasionSchedule::from_cuts(subject, &[]).unwrap());
    assert_eq!(
        from_cuts.laplace_nll.to_bits(),
        result.laplace_nll.to_bits()
    );
}
