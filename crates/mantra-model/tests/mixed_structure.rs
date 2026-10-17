//! Issue #82, stage 5: the structural rules of a `mixed_likelihood` and what its expected
//! information is evaluated as, each held by the message or value the rule produces. The mixture's
//! numerical behaviour at a record is `mantra-engine`'s; these are the grammar's walls and the
//! exact expectation against a hand computation.

use mantra_model::distributions::mixed::{
    build, expected_score_squared, validate_residual_bindings, MixedComponent, MixedWeight,
};
use mantra_model::{
    resolve_likelihood, CompiledBinding, CompiledLagCoefficient, CompiledMixedSource,
    CompiledMixedWeight, ExpectedInformationSupport, ObservationLikelihood, ParameterDomain,
    ParameterRole, PopulationParameter, ResidualError,
};
use mantra_types::{SemanticId, Unit};
use serde_json::{json, Value};
use std::collections::BTreeMap;

fn components(value: Value) -> Vec<MixedComponent> {
    serde_json::from_value(value).expect("the components document is valid")
}

fn constant(value: f64) -> Value {
    json!({"constant": {"value": value}})
}

fn poisson_on_prediction() -> Value {
    json!({"kind": "distribution", "family": "poisson",
           "parameters": {"lambda": {"prediction": {}}}})
}

fn point_mass(value: f64, weight: Value) -> Value {
    json!({"kind": "point_mass", "value": value, "weight": weight})
}

fn message(components: &[MixedComponent]) -> String {
    match build(components) {
        Err(error) => error.to_string(),
        Ok(_) => panic!("the mixture must be refused"),
    }
}

fn parameter(id: &str, domain: ParameterDomain, role: ParameterRole) -> PopulationParameter {
    PopulationParameter {
        id: SemanticId(id.into()),
        value: 0.0,
        unit: Unit { symbol: "1".into() },
        domain,
        role,
    }
}

#[test]
fn a_weight_parameter_must_be_declared_residual_and_real() {
    let mixture = components(json!([
        poisson_on_prediction(),
        point_mass(0.0, json!({"residual": {"id": "LZ"}})),
    ]));
    let refused = |parameters: &[PopulationParameter]| {
        validate_residual_bindings(&mixture, parameters)
            .expect_err("the weight binding must be refused")
            .to_string()
    };
    assert!(refused(&[]).contains("mixture weight references undeclared parameter LZ"));
    assert!(refused(&[parameter(
        "LZ",
        ParameterDomain::Real,
        ParameterRole::Structural
    )])
    .contains("mixture weight parameter LZ must have role 'residual'"));
    let message = refused(&[parameter(
        "LZ",
        ParameterDomain::Positive,
        ParameterRole::Residual,
    )]);
    assert!(
        message.contains("mixture weight parameter LZ is a relative logit on the whole real line")
            && message.contains("must declare domain 'real'"),
        "{message}"
    );
    validate_residual_bindings(
        &mixture,
        &[parameter(
            "LZ",
            ParameterDomain::Real,
            ParameterRole::Residual,
        )],
    )
    .unwrap();
}

#[test]
fn both_coefficients_of_a_prediction_dependent_weight_are_checked() {
    let mixture = components(json!([
        poisson_on_prediction(),
        point_mass(
            0.0,
            json!({"linear_in_prediction": {"intercept": "A", "slope": "B"}})
        ),
    ]));
    let a = parameter("A", ParameterDomain::Real, ParameterRole::Residual);
    let error = validate_residual_bindings(&mixture, std::slice::from_ref(&a))
        .unwrap_err()
        .to_string();
    assert!(
        error.contains("mixture weight references undeclared parameter B"),
        "{error}"
    );
    let b = parameter("B", ParameterDomain::Real, ParameterRole::Residual);
    validate_residual_bindings(&mixture, &[a, b]).unwrap();
}

#[test]
fn non_finite_atoms_weights_and_exclusions_are_refused() {
    let nan_weight = vec![
        components(json!([poisson_on_prediction()])).remove(0),
        MixedComponent::PointMass {
            value: 0.0,
            weight: Some(MixedWeight::Constant { value: f64::NAN }),
        },
    ];
    assert!(message(&nan_weight).contains("a constant weight must be finite"));

    let infinite_atom = vec![
        components(json!([poisson_on_prediction()])).remove(0),
        MixedComponent::PointMass {
            value: f64::INFINITY,
            weight: Some(MixedWeight::Constant { value: 0.0 }),
        },
    ];
    assert!(message(&infinite_atom).contains("a point mass value must be finite"));

    // A fractional or repeated exclusion is not a set of distinct integers.
    for exclude in [json!([0.5]), json!([1.0, 1.0])] {
        let mixture = components(json!([
            {"kind": "distribution", "family": "poisson",
             "parameters": {"lambda": {"prediction": {}}}, "exclude": exclude},
            point_mass(0.0, constant(0.0)),
        ]));
        assert!(
            message(&mixture).contains("`exclude` values must be distinct finite integers"),
            "{exclude}"
        );
    }
}

#[test]
fn a_constant_weight_and_a_constant_shift_are_carried_by_value() {
    let mixture = components(json!([
        {"kind": "distribution", "family": "poisson",
         "parameters": {"lambda": {"shifted": {"link": "log", "shift": constant(0.5)}}}},
        point_mass(0.0, constant(-0.4)),
    ]));
    let built = build(&mixture).unwrap();
    let compiled = &built.compiled.components;
    assert_eq!(compiled[0].weight, CompiledMixedWeight::Reference);
    assert_eq!(compiled[1].weight, CompiledMixedWeight::Constant(-0.4));
    let CompiledMixedSource::Distribution { bindings, .. } = &compiled[0].source else {
        panic!("the first component is a distribution");
    };
    assert!(matches!(
        bindings.as_slice(),
        [CompiledBinding::Shifted {
            shift: CompiledLagCoefficient::Constant(shift),
            ..
        }] if *shift == 0.5
    ));
    assert!(built.built.residual_ids.is_empty());
}

#[test]
fn a_point_mass_with_no_quadrature_domain_makes_the_expected_information_unsupported() {
    let unit_interval = components(json!([
        {"kind": "distribution", "family": "beta",
         "parameters": {"alpha": constant(2.0), "beta": constant(3.0)}},
        point_mass(0.5, constant(0.0)),
    ]));
    assert_eq!(
        build(&unit_interval).unwrap().expected_information(),
        ExpectedInformationSupport::Unsupported(
            "a point mass inside (0, 1) beside continuous components has no quadrature domain"
        )
    );
    let positive_line = components(json!([
        {"kind": "distribution", "family": "gamma",
         "parameters": {"alpha": constant(2.0), "beta": constant(1.0)}},
        point_mass(2.0, constant(0.0)),
    ]));
    assert_eq!(
        build(&positive_line).unwrap().expected_information(),
        ExpectedInformationSupport::Unsupported(
            "a point mass above zero beside positive continuous components has no quadrature domain"
        )
    );
    // The same atoms at the ends of the support are fine.
    for (family, atom) in [("beta", 0.0), ("gamma", 0.0)] {
        let parameters = if family == "beta" {
            json!({"alpha": constant(2.0), "beta": constant(3.0)})
        } else {
            json!({"alpha": constant(2.0), "beta": constant(1.0)})
        };
        let mixture = components(json!([
            {"kind": "distribution", "family": family, "parameters": parameters},
            point_mass(atom, constant(0.0)),
        ]));
        assert_eq!(
            build(&mixture).unwrap().expected_information(),
            ExpectedInformationSupport::Enumerated,
            "{family}"
        );
    }
}

fn compiled_custom(
    mixture: &[MixedComponent],
    residuals: &[(&str, f64)],
) -> Box<mantra_model::CompiledCustomLikelihood> {
    let values: BTreeMap<SemanticId, f64> = residuals
        .iter()
        .map(|(id, value)| (SemanticId((*id).into()), *value))
        .collect();
    let ResidualError::Custom(custom) = resolve_likelihood(
        &ObservationLikelihood::MixedLikelihood {
            components: mixture.to_vec(),
        },
        &values,
    )
    .unwrap() else {
        panic!("a mixture compiles to a custom likelihood");
    };
    custom
}

#[test]
fn the_expected_score_squared_of_a_mixture_with_an_off_lattice_atom_is_half_the_count_information()
{
    // Poisson(lambda = prediction) beside an atom at 0.5, equal weights. The atom is off the count
    // lattice, so no count has its mass and its score in the prediction is zero; each count k has
    // mass pmf(k) / 2 and score 1 - k / lambda. The expectation is therefore
    //   sum_k pmf(k)/2 * (1 - k/lambda)^2 = 1/(2 lambda),
    // and the enumeration closes only if the atom's mass is counted in the total.
    let mixture = components(json!([
        poisson_on_prediction(),
        point_mass(0.5, constant(0.0))
    ]));
    let custom = compiled_custom(&mixture, &[]);
    let lambda = 4.0;
    let information = expected_score_squared(&custom, lambda, None).unwrap();
    assert!(
        (information - 0.5 / lambda).abs() < 1e-9,
        "{information} vs {}",
        0.5 / lambda
    );
}

#[test]
fn an_expectation_is_refused_for_a_likelihood_that_has_none_to_evaluate() {
    let plain = resolve_likelihood(
        &ObservationLikelihood::Distribution {
            family: serde_json::from_value(json!("poisson")).unwrap(),
            parameters: serde_json::from_value(json!({"lambda": {"prediction": {}}})).unwrap(),
        },
        &BTreeMap::new(),
    )
    .unwrap();
    let ResidualError::Custom(plain) = plain else {
        panic!("a library distribution compiles to a custom likelihood");
    };
    let error = expected_score_squared(&plain, 4.0, None)
        .unwrap_err()
        .to_string();
    assert!(
        error.contains(
            "a likelihood compiled without a mixture or a lag has no enumerated expectation"
        ),
        "{error}"
    );

    // A normal beside an atom lives on neither (0, 1) nor the positive half line: the grammar
    // accepts it, and its expected information is not evaluated.
    let mixture = components(json!([
        {"kind": "distribution", "family": "normal",
         "parameters": {"mu": {"prediction": {}}, "sigma": constant(1.0)}},
        point_mass(0.0, constant(0.0)),
    ]));
    let built = build(&mixture).unwrap();
    assert!(matches!(
        built.expected_information(),
        ExpectedInformationSupport::Unsupported(reason) if reason.contains("every component lives on (0, 1)")
    ));
    let custom = compiled_custom(&mixture, &[]);
    let error = expected_score_squared(&custom, 1.0, None)
        .unwrap_err()
        .to_string();
    assert!(
        error.contains("expected information is not evaluated for this likelihood"),
        "{error}"
    );
}
