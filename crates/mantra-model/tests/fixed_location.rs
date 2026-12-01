//! `mu_reference::fixed_location` (issue #318): an individual parameter that reads no random effect
//! is its population parameter on a chart only in the forms `theta`, `theta * F` (a `positive`
//! domain, log chart) and `theta + F` (a `real` domain, identity chart) with `F` data-only, and only
//! where that population parameter is structural, no relation's dependent and read nowhere else.
//! Every other case is refused, naming the parameter and the rule it broke.

use std::collections::BTreeSet;

use mantra_model::mu_reference::{fixed_location, FixedLocation, MuChart};
use mantra_model::{
    load_model_package, Expression, ParameterDomain, ParameterRole, ScientificModel, SemanticId,
};
use serde_json::{json, Value};

fn id(s: &str) -> SemanticId {
    SemanticId(s.into())
}

/// The desugared model of the oral one-compartment fixture: `CL_i`, `V_i`, `Ka_i`, each
/// `theta * exp(eta)`.
fn base() -> ScientificModel {
    let path = format!(
        "{}/../../fixtures/one_compartment_oral.model.json",
        env!("CARGO_MANIFEST_DIR")
    );
    load_model_package(&std::fs::read(path).unwrap())
        .unwrap()
        .package
        .compile()
        .unwrap()
        .model
        .clone()
}

/// Declares one more population parameter, a copy of `CL` under another id, domain and role.
fn declare(model: &mut ScientificModel, name: &str, domain: ParameterDomain, role: ParameterRole) {
    let mut parameter = model
        .parameters
        .iter()
        .find(|p| p.id == id("CL"))
        .unwrap()
        .clone();
    parameter.id = id(name);
    parameter.domain = domain;
    parameter.role = role;
    model.parameters.push(parameter);
}

/// Adds one more individual parameter with the expression `expression`.
fn individual(model: &mut ScientificModel, name: &str, expression: Value) {
    let mut parameter = model.individual_parameters[0].clone();
    parameter.id = id(name);
    parameter.expression = serde_json::from_value::<Expression>(expression).unwrap();
    model.individual_parameters.push(parameter);
}

fn fixed(name: &str) -> Value {
    json!({"op": "fixed", "id": name})
}

/// A data-only factor: `WT / 70`.
fn weight_ratio() -> Value {
    json!({"op": "divide", "numerator": {"op": "covariate", "id": "WT"},
        "denominator": {"op": "constant", "value": 70.0}})
}

fn structural(model: &mut ScientificModel, name: &str, domain: ParameterDomain) {
    declare(model, name, domain, ParameterRole::Structural);
}

fn prove(model: &ScientificModel, parameter: &str) -> Result<FixedLocation, String> {
    fixed_location(model, &id(parameter), &BTreeSet::new())
}

#[test]
fn the_three_forms_are_proved_on_the_chart_of_their_domain() {
    let mut model = base();
    structural(&mut model, "TR", ParameterDomain::Real);
    structural(&mut model, "TP", ParameterDomain::Positive);
    structural(&mut model, "MP", ParameterDomain::Positive);
    structural(&mut model, "AR", ParameterDomain::Real);
    individual(&mut model, "tr_i", fixed("TR"));
    individual(&mut model, "tp_i", fixed("TP"));
    // The bare theta need not come first among the factors or summands.
    individual(
        &mut model,
        "mp_i",
        json!({"op": "multiply", "args": [weight_ratio(), fixed("MP")]}),
    );
    individual(
        &mut model,
        "ar_i",
        json!({"op": "add", "args": [fixed("AR"), weight_ratio(),
            {"op": "constant", "value": 1.0}]}),
    );
    for (parameter, population, chart) in [
        ("tr_i", "TR", MuChart::Identity),
        ("tp_i", "TP", MuChart::Log),
        ("mp_i", "MP", MuChart::Log),
        ("ar_i", "AR", MuChart::Identity),
    ] {
        assert_eq!(
            prove(&model, parameter),
            Ok(FixedLocation {
                parameter: id(parameter),
                population: id(population),
                chart,
            }),
            "{parameter}"
        );
    }
}

#[test]
fn a_name_that_is_no_individual_parameter_or_one_reading_an_effect_is_refused() {
    let model = base();
    // A population parameter's id is not an individual parameter's.
    assert_eq!(
        prove(&model, "CL").unwrap_err(),
        "`CL` is not an individual parameter"
    );
    assert_eq!(
        prove(&model, "absent_i").unwrap_err(),
        "`absent_i` is not an individual parameter"
    );
    assert_eq!(
        prove(&model, "CL_i").unwrap_err(),
        "`CL_i` reads a random effect (a mu-referenced axis, not a fixed location)"
    );
}

#[test]
fn a_sum_or_product_needs_exactly_one_bare_theta() {
    let mut model = base();
    structural(&mut model, "A", ParameterDomain::Positive);
    structural(&mut model, "B", ParameterDomain::Positive);
    structural(&mut model, "C", ParameterDomain::Real);
    structural(&mut model, "D", ParameterDomain::Real);
    individual(
        &mut model,
        "two_factors_i",
        json!({"op": "multiply", "args": [fixed("A"), fixed("B")]}),
    );
    individual(
        &mut model,
        "two_summands_i",
        json!({"op": "add", "args": [fixed("C"), fixed("D")]}),
    );
    individual(
        &mut model,
        "no_theta_product_i",
        json!({"op": "multiply", "args": [weight_ratio(), {"op": "constant", "value": 2.0}]}),
    );
    individual(
        &mut model,
        "no_theta_sum_i",
        json!({"op": "add", "args": [weight_ratio(), {"op": "constant", "value": 2.0}]}),
    );
    for parameter in [
        "two_factors_i",
        "two_summands_i",
        "no_theta_product_i",
        "no_theta_sum_i",
    ] {
        assert_eq!(
            prove(&model, parameter).unwrap_err(),
            format!("`{parameter}` is not theta, theta * F or theta + F with F data-only")
        );
    }
}

#[test]
fn a_factor_or_summand_beside_the_theta_must_be_data_only() {
    let mut model = base();
    structural(&mut model, "A", ParameterDomain::Positive);
    structural(&mut model, "B", ParameterDomain::Positive);
    structural(&mut model, "C", ParameterDomain::Real);
    // One bare theta, but the other factor reads a parameter inside a function.
    individual(
        &mut model,
        "product_i",
        json!({"op": "multiply", "args": [fixed("A"), {"op": "exp", "arg": fixed("B")}]}),
    );
    // The other summand reads another individual parameter.
    individual(
        &mut model,
        "sum_i",
        json!({"op": "add", "args": [fixed("C"), {"op": "individual", "id": "V_i"}]}),
    );
    assert_eq!(
        prove(&model, "product_i").unwrap_err(),
        "`product_i`: a factor or summand beside `A` is not data-only"
    );
    assert_eq!(
        prove(&model, "sum_i").unwrap_err(),
        "`sum_i`: a factor or summand beside `C` is not data-only"
    );
}

#[test]
fn an_expression_of_another_shape_is_refused() {
    let mut model = base();
    structural(&mut model, "A", ParameterDomain::Positive);
    structural(&mut model, "B", ParameterDomain::Real);
    individual(&mut model, "exp_i", json!({"op": "exp", "arg": fixed("B")}));
    individual(
        &mut model,
        "ratio_i",
        json!({"op": "divide", "numerator": fixed("A"), "denominator": weight_ratio()}),
    );
    individual(
        &mut model,
        "constant_i",
        json!({"op": "constant", "value": 1.0}),
    );
    for parameter in ["exp_i", "ratio_i", "constant_i"] {
        assert_eq!(
            prove(&model, parameter).unwrap_err(),
            format!("`{parameter}` is not theta, theta * F or theta + F with F data-only")
        );
    }
}

#[test]
fn the_population_parameter_must_be_declared_and_structural() {
    let mut model = base();
    individual(&mut model, "undeclared_i", fixed("NOWHERE"));
    individual(
        &mut model,
        "undeclared_product_i",
        json!({"op": "multiply", "args": [fixed("NOWHERE_TOO"), weight_ratio()]}),
    );
    declare(
        &mut model,
        "RES",
        ParameterDomain::Positive,
        ParameterRole::Residual,
    );
    declare(
        &mut model,
        "MEAN",
        ParameterDomain::Real,
        ParameterRole::CovariateMean,
    );
    individual(&mut model, "residual_i", fixed("RES"));
    individual(&mut model, "mean_i", fixed("MEAN"));
    assert_eq!(
        prove(&model, "undeclared_i").unwrap_err(),
        "`NOWHERE` is not a declared parameter"
    );
    assert_eq!(
        prove(&model, "undeclared_product_i").unwrap_err(),
        "`NOWHERE_TOO` is not a declared parameter"
    );
    assert_eq!(
        prove(&model, "residual_i").unwrap_err(),
        "`RES` is not a structural parameter"
    );
    assert_eq!(
        prove(&model, "mean_i").unwrap_err(),
        "`MEAN` is not a structural parameter"
    );
    // The same expressions over structural parameters are fixed locations: the role alone refused.
    for parameter in model.parameters.iter_mut() {
        if parameter.id == id("RES") || parameter.id == id("MEAN") {
            parameter.role = ParameterRole::Structural;
        }
    }
    assert_eq!(prove(&model, "residual_i").unwrap().chart, MuChart::Log);
    assert_eq!(prove(&model, "mean_i").unwrap().chart, MuChart::Identity);
}

#[test]
fn a_relation_dependent_is_refused_and_only_the_named_one() {
    let mut model = base();
    structural(&mut model, "A", ParameterDomain::Positive);
    structural(&mut model, "B", ParameterDomain::Positive);
    individual(&mut model, "a_i", fixed("A"));
    individual(&mut model, "b_i", fixed("B"));
    let dependents: BTreeSet<SemanticId> = [id("A")].into_iter().collect();
    assert_eq!(
        fixed_location(&model, &id("a_i"), &dependents).unwrap_err(),
        "`A` is a parameter relation's dependent"
    );
    assert_eq!(
        fixed_location(&model, &id("b_i"), &dependents)
            .unwrap()
            .population,
        id("B")
    );
    // The individual parameter's own id among the dependents refuses nothing: the rule reads the
    // population parameter.
    let unrelated: BTreeSet<SemanticId> = [id("a_i")].into_iter().collect();
    assert_eq!(
        fixed_location(&model, &id("a_i"), &unrelated)
            .unwrap()
            .population,
        id("A")
    );
}

#[test]
fn the_form_must_match_the_domain() {
    let mut model = base();
    structural(&mut model, "SP", ParameterDomain::Positive);
    structural(&mut model, "PR", ParameterDomain::Real);
    structural(&mut model, "NN", ParameterDomain::Nonnegative);
    structural(
        &mut model,
        "BD",
        ParameterDomain::Bounded {
            lower: 0.0,
            upper: 1.0,
        },
    );
    structural(
        &mut model,
        "GT",
        ParameterDomain::GreaterThan { lower: 1.0 },
    );
    // theta + F on a positive domain, theta * F on a real one.
    individual(
        &mut model,
        "sum_on_positive_i",
        json!({"op": "add", "args": [fixed("SP"), weight_ratio()]}),
    );
    individual(
        &mut model,
        "product_on_real_i",
        json!({"op": "multiply", "args": [fixed("PR"), weight_ratio()]}),
    );
    // A bare theta of a domain with neither chart.
    individual(&mut model, "nonnegative_i", fixed("NN"));
    individual(&mut model, "bounded_i", fixed("BD"));
    individual(
        &mut model,
        "greater_than_i",
        json!({"op": "multiply", "args": [fixed("GT"), weight_ratio()]}),
    );
    for (parameter, population) in [
        ("sum_on_positive_i", "SP"),
        ("product_on_real_i", "PR"),
        ("nonnegative_i", "NN"),
        ("bounded_i", "BD"),
        ("greater_than_i", "GT"),
    ] {
        assert_eq!(
            prove(&model, parameter).unwrap_err(),
            format!(
                "`{population}`'s domain does not match its form (theta + F on a real domain, \
                 theta * F on a positive one)"
            ),
            "{parameter}"
        );
    }
}

#[test]
fn a_population_parameter_read_anywhere_else_is_refused() {
    let mut model = base();
    structural(&mut model, "A", ParameterDomain::Positive);
    individual(&mut model, "a_i", fixed("A"));
    assert_eq!(prove(&model, "a_i").unwrap().population, id("A"));
    // A second individual parameter reading `A` makes neither a fixed location.
    let mut shared = model.clone();
    individual(
        &mut shared,
        "other_i",
        json!({"op": "multiply", "args": [fixed("A"), weight_ratio()]}),
    );
    assert_eq!(
        prove(&shared, "a_i").unwrap_err(),
        "`A` is read outside `a_i`"
    );
    assert_eq!(
        prove(&shared, "other_i").unwrap_err(),
        "`A` is read outside `other_i`"
    );
    // `CL` is read by `CL_i` (with its effect): a new parameter that is `CL` alone is refused for
    // that other read, and `CL_i` for its effect.
    let mut clearance = model.clone();
    individual(&mut clearance, "bare_i", fixed("CL"));
    assert_eq!(
        prove(&clearance, "bare_i").unwrap_err(),
        "`CL` is read outside `bare_i`"
    );
    // A read outside the individual parameters counts too: the residual parameter the endpoint's
    // likelihood names, made structural so that the role does not refuse it first.
    let mut residual = base();
    let likelihood = serde_json::to_value(&residual.endpoints[0].likelihood).unwrap();
    let sigma = likelihood
        .as_object()
        .unwrap()
        .iter()
        .find_map(|(key, value)| key.starts_with("sigma").then(|| value.as_str().unwrap()))
        .unwrap()
        .to_string();
    for parameter in residual.parameters.iter_mut() {
        if parameter.id == id(&sigma) {
            parameter.role = ParameterRole::Structural;
            parameter.domain = ParameterDomain::Positive;
        }
    }
    individual(&mut residual, "sigma_i", fixed(&sigma));
    assert_eq!(
        prove(&residual, "sigma_i").unwrap_err(),
        format!("`{sigma}` is read outside `sigma_i`")
    );
}
