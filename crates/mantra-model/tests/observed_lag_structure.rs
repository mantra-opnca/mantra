//! Issue #82, stage 6: the structural rules of an `observed_lag_likelihood` and what its expected
//! information is evaluated as, held by the message or the compiled expectation they produce.

use mantra_model::distributions::observed_lag::{build, LagBranch, LagTransition};
use mantra_model::{ExpectedInformationSupport, MixedExpectation};
use serde_json::{json, Value};

fn branch(family: &str, parameters: Value) -> LagBranch {
    serde_json::from_value(
        json!({"kind": "distribution", "family": family, "parameters": parameters}),
    )
    .unwrap()
}

fn constant(value: f64) -> Value {
    json!({"constant": {"value": value}})
}

fn one_transition(
    initial: LagBranch,
    to: LagBranch,
) -> mantra_types::Result<mantra_model::distributions::observed_lag::BuiltObservedLag> {
    build(&initial, &[LagTransition { from: 1.0, to }], None)
}

#[test]
fn a_transition_starts_from_a_finite_value() {
    let poisson = || {
        branch(
            "poisson",
            json!({"lambda": {"prediction": {"link": "log"}}}),
        )
    };
    for from in [f64::NAN, f64::INFINITY] {
        let result = build(
            &poisson(),
            &[LagTransition {
                from,
                to: poisson(),
            }],
            None,
        );
        let Err(error) = result else {
            panic!("a non-finite `from` is refused");
        };
        let error = error.to_string();
        assert!(
            error.contains("a transition's `from` value must be finite"),
            "{error}"
        );
    }
}

#[test]
fn counts_without_a_closed_form_are_enumerated_from_the_lowest_declared_support() {
    // A discrete uniform on [-2, 4] has no weight in the prediction, so the expectation is
    // summed, and it must start at its declared lower bound or it would miss -2 and -1.
    let uniform = || {
        branch(
            "discrete_uniform",
            json!({"lower": constant(-2.0), "upper": constant(4.0)}),
        )
    };
    let built = one_transition(uniform(), uniform()).unwrap();
    assert_eq!(
        built.expected_information(),
        ExpectedInformationSupport::Enumerated
    );
    assert_eq!(
        built.compiled.expectation,
        Some(MixedExpectation::Enumerate { start: -2 })
    );
}

#[test]
fn continuous_branches_are_integrated_on_the_positive_line_or_declared_unsupported() {
    let gamma = || {
        branch(
            "gamma",
            json!({"alpha": {"prediction": {"link": "log"}}, "beta": constant(2.0)}),
        )
    };
    let built = one_transition(gamma(), gamma()).unwrap();
    assert_eq!(
        built.expected_information(),
        ExpectedInformationSupport::Enumerated
    );
    assert_eq!(
        built.compiled.expectation,
        Some(MixedExpectation::PositiveLine)
    );

    let skew = || {
        branch(
            "skew_normal",
            json!({"xi": {"prediction": {}}, "omega": constant(2.0), "alpha": constant(1.0)}),
        )
    };
    let built = one_transition(skew(), skew()).unwrap();
    let ExpectedInformationSupport::Unsupported(reason) = built.expected_information() else {
        panic!("a skew normal has neither a closed form nor a domain to integrate on");
    };
    assert!(
        reason.contains(
            "evaluated only when every branch lives on (0, 1) or on the positive half line"
        ),
        "{reason}"
    );
    assert_eq!(built.compiled.expectation, None);
    // A mixed set is no better than its worst branch.
    let mixed = one_transition(gamma(), skew()).unwrap();
    assert!(matches!(
        mixed.expected_information(),
        ExpectedInformationSupport::Unsupported(_)
    ));
}
