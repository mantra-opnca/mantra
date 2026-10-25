//! `add_covariate_term`'s refusals of a malformed term, each by what is wrong with it; the term
//! functions on the charts and powers no other test evaluates (the identity chart's value map, a
//! repeated zero power); `set_component` with an id another declaration holds; `remove_endpoint`
//! of an endpoint the model does not have.

use mantra_authoring::{
    apply_operations, chart_coordinate, chart_value, term_functions, CovariateChart, CovariateTerm,
    EffectEntry, Gate, NewParameter, TermValue, TransformOperation,
};
use serde_json::json;

fn oral() -> Vec<u8> {
    let path = format!(
        "{}/../../fixtures/one_compartment_oral.model.json",
        env!("CARGO_MANIFEST_DIR")
    );
    std::fs::read(&path).unwrap()
}

fn coefficient(id: &str) -> NewParameter {
    NewParameter {
        id: id.into(),
        value: 0.0,
        unit: "1".into(),
        domain: "real".into(),
    }
}

fn term_refusal(individual: &str, term: CovariateTerm, coefficients: usize) -> String {
    let coefficients = (0..coefficients)
        .map(|k| coefficient(&format!("THETA_{k}")))
        .collect();
    let error = apply_operations(
        &oral(),
        &[TransformOperation::AddCovariateTerm {
            individual_parameter: individual.into(),
            covariate: "WT".into(),
            term,
            entry: EffectEntry::Multiplicative,
            coefficients,
        }],
        Gate::Load,
    )
    .expect_err("the term is refused");
    assert_eq!(error.operation, Some(0));
    error.message
}

#[test]
fn a_malformed_covariate_term_is_refused_by_what_is_wrong_with_it() {
    let cases = [
        (
            CovariateTerm::Linear {
                chart: CovariateChart::Logit {
                    lower: 10.0,
                    upper: 5.0,
                },
                reference: 7.0,
            },
            1,
            "a logit chart needs finite bounds with lower < upper, got (10, 5)",
        ),
        (
            CovariateTerm::FractionalPolynomial {
                powers: vec![1.0, f64::NAN],
                reference: 70.0,
            },
            2,
            "a fractional polynomial needs finite powers",
        ),
        (
            CovariateTerm::FractionalPolynomial {
                powers: vec![],
                reference: 70.0,
            },
            0,
            "a fractional polynomial needs finite powers",
        ),
        (
            CovariateTerm::RestrictedCubicSpline {
                chart: CovariateChart::Log,
                knots: vec![3.5, 4.5],
                reference: 70.0,
            },
            1,
            "a restricted cubic spline needs at least three knots, got 2",
        ),
        (
            CovariateTerm::TreatmentContrasts {
                levels: vec!["A".into(), "A".into()],
                reference_level: "A".into(),
            },
            0,
            "treatment contrasts need at least two distinct levels, got [\"A\", \"A\"]",
        ),
        (
            CovariateTerm::TreatmentContrasts {
                levels: vec!["A".into()],
                reference_level: "A".into(),
            },
            0,
            "treatment contrasts need at least two distinct levels",
        ),
    ];
    for (term, count, expected) in cases {
        let message = term_refusal("CL_i", term.clone(), count);
        assert!(message.contains(expected), "{term:?}: {message}");
    }
    // A well-formed term on an individual parameter the model does not declare.
    let message = term_refusal(
        "NOPE_i",
        CovariateTerm::Linear {
            chart: CovariateChart::Log,
            reference: 70.0,
        },
        1,
    );
    assert!(message.contains("NOPE_i"), "{message}");
}

#[test]
fn term_functions_on_the_identity_chart_and_a_repeated_zero_power() {
    // The identity chart's coordinate is the value itself, and back.
    assert_eq!(chart_value(&CovariateChart::Identity, 3.5), Some(3.5));
    assert_eq!(chart_coordinate(&CovariateChart::Identity, 3.5), Some(3.5));
    assert_eq!(chart_coordinate(&CovariateChart::Identity, f64::NAN), None);
    assert_eq!(chart_coordinate(&CovariateChart::Log, f64::INFINITY), None);

    // Powers (0, 0): ln x, then ln x once more, ln(x)^2.
    let term = CovariateTerm::FractionalPolynomial {
        powers: vec![0.0, 0.0],
        reference: 70.0,
    };
    let values = term_functions(&term, &TermValue::Numeric(140.0)).unwrap();
    let lx = mantra_types::math::ln(2.0);
    assert!((values[0] - lx).abs() < 1e-15, "{values:?}");
    assert!((values[1] - lx * lx).abs() < 1e-15, "{values:?}");
    // Zero at the reference.
    assert_eq!(
        term_functions(&term, &TermValue::Numeric(70.0)).unwrap(),
        [0.0, 0.0]
    );

    // A level for a numeric term, or a number for a categorical one, has no value.
    assert_eq!(term_functions(&term, &TermValue::Level("A".into())), None);
    let contrasts = CovariateTerm::TreatmentContrasts {
        levels: vec!["A".into(), "B".into()],
        reference_level: "A".into(),
    };
    assert_eq!(term_functions(&contrasts, &TermValue::Numeric(1.0)), None);
}

#[test]
fn a_component_may_not_take_an_id_another_declaration_holds() {
    let package: serde_json::Value = serde_json::from_slice(&oral()).unwrap();
    let mut component = package["scientific_model"]["components"][0].clone();
    component["id"] = json!("CL");
    let error = apply_operations(
        &oral(),
        &[TransformOperation::SetComponent {
            component: serde_json::from_value(component).unwrap(),
        }],
        Gate::Load,
    )
    .expect_err("the id is taken");
    assert!(
        error
            .message
            .contains("`CL` is already declared in the model"),
        "{}",
        error.message
    );
}

#[test]
fn removing_an_endpoint_the_model_does_not_have_is_refused_by_name() {
    let error = apply_operations(
        &oral(),
        &[TransformOperation::RemoveEndpoint { id: "PD".into() }],
        Gate::Load,
    )
    .expect_err("there is no endpoint PD");
    assert!(
        error.message.contains("the model has no endpoint `PD`"),
        "{}",
        error.message
    );
}
