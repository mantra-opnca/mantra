//! A `generic_ode` solve refuses what it cannot integrate by name, on every stepper and at every
//! order (issue #432): a non-finite parameter is a numerical refusal before any step is taken,
//! never a run of NaN predictions, and a stepper that has no pass at an order says so.

use std::fs;
use std::path::Path;

use mantra_data::{compile_event_document, load_event_document, SubjectEvents};
use mantra_engine::{
    simulate_subject, simulate_subject_with_directional_sensitivities,
    simulate_subject_with_joint_second_order_sensitivities, simulate_subject_with_sensitivities,
};
use mantra_model::{
    load_model_package, ExecutableModelPlan, GenericOdeSolverMethod, GenericOdeSolverPolicy,
};
use mantra_types::MantraError;

fn fixture() -> (ExecutableModelPlan, SubjectEvents) {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../fixtures");
    let plan = load_model_package(
        &fs::read(root.join("one_compartment_iv_bolus_michaelis_menten.model.json")).unwrap(),
    )
    .unwrap()
    .package
    .compile()
    .unwrap();
    let document = load_event_document(
        &fs::read(root.join("one_compartment_iv_bolus_michaelis_menten.events.json")).unwrap(),
    )
    .unwrap()
    .document;
    let subject = compile_event_document(&document)
        .unwrap()
        .subjects
        .remove(0);
    (plan, subject)
}

const DIFFSOL: [GenericOdeSolverMethod; 3] = [
    GenericOdeSolverMethod::Bdf,
    GenericOdeSolverMethod::Esdirk34,
    GenericOdeSolverMethod::Tsit45,
];

/// A random effect with no value: the solver's inputs are checked before any step.
const NO_VALUE: f64 = f64::NAN;

#[test]
fn a_non_finite_parameter_is_refused_by_every_stepper_at_every_order() {
    let (plan, subject) = fixture();
    for method in DIFFSOL {
        let policy = GenericOdeSolverPolicy {
            value_only: method,
            first_order: method,
            second_order: method,
            higher_order: method,
            ..GenericOdeSolverPolicy::default()
        };
        // The same subject at a finite effect solves, so the refusal is the parameter's.
        assert!(simulate_subject(&plan, &subject, &[0.1], policy).is_ok());
        let value = simulate_subject(&plan, &subject, &[NO_VALUE], policy);
        let first =
            simulate_subject_with_sensitivities(&plan, &subject, &[NO_VALUE], policy)
                .map(|_| ());
        let joint = plan.fixed_parameter_ids.len() + plan.eta_ids.len();
        let along_eta = {
            let mut d = vec![0.0; joint];
            d[joint - 1] = 1.0;
            d
        };
        let directional = simulate_subject_with_directional_sensitivities(
            &plan,
            &subject,
            &[NO_VALUE],
            &[along_eta],
            policy,
        )
        .map(|_| ());
        let second = simulate_subject_with_joint_second_order_sensitivities(
            &plan,
            &subject,
            &[NO_VALUE],
            policy,
        )
        .map(|_| ());
        for (order, result) in [
            ("value", value.map(|_| ())),
            ("first", first),
            ("directional", directional),
            ("second", second),
        ] {
            match result {
                Err(MantraError::Numerical(message)) => assert!(
                    message.contains("non-finite parameter passed to the generic_ode solver"),
                    "{method:?} {order}: {message}"
                ),
                other => panic!("{method:?} {order}: {other:?}"),
            }
        }
    }
}

/// A direction is a tangent of the joint `[fixed; eta]` coordinate; one of another length, or a
/// random-effect vector of another length, is refused by name rather than indexed past its end.
#[test]
fn a_direction_of_the_wrong_length_is_refused_by_name() {
    let (plan, subject) = fixture();
    let joint = plan.fixed_parameter_ids.len() + plan.eta_ids.len();
    let refused = simulate_subject_with_directional_sensitivities(
        &plan,
        &subject,
        &[0.1],
        &[vec![1.0]],
        GenericOdeSolverPolicy::default(),
    )
    .unwrap_err();
    assert!(
        matches!(&refused, MantraError::Validation(m) if m.contains("direction 0 has 1 entries")
            && m.contains(&format!("{joint} entries"))),
        "{refused:?}"
    );
    let refused = simulate_subject_with_directional_sensitivities(
        &plan,
        &subject,
        &[0.1, 0.2],
        &[vec![0.0; joint]],
        GenericOdeSolverPolicy::default(),
    )
    .unwrap_err();
    assert!(matches!(refused, MantraError::Validation(_)), "{refused:?}");
    // The right length solves, and the derivative along a zero direction is zero.
    let rows = simulate_subject_with_directional_sensitivities(
        &plan,
        &subject,
        &[0.1],
        &[vec![0.0; joint]],
        GenericOdeSolverPolicy::default(),
    )
    .unwrap();
    assert!(rows.iter().all(|r| r.directional_derivatives == [0.0]));
}
