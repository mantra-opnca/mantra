//! Issue #82, stage 7 and 8f: the structural rules of a `hidden_markov_likelihood` that the
//! compiler enforces, each held by the message it refuses with. The chain's numerical behaviour is
//! `mantra-engine`'s; these are the grammar's walls, for the continuous-time generator in
//! particular.

use mantra_model::{load_model_package, CompiledHmmLogit, ExecutableModelPlan, ResidualError};
use serde_json::{json, Value};

fn parameter(id: &str, value: f64, domain: Value, role: &str) -> Value {
    json!({"id": id, "value": value, "unit": {"symbol": "1"}, "domain": domain, "role": role})
}

fn real(id: &str, value: f64) -> Value {
    parameter(id, value, json!("real"), "residual")
}

fn positive(id: &str, value: f64) -> Value {
    parameter(id, value, json!("positive"), "residual")
}

fn base(residuals: Vec<Value>, likelihood: Value) -> Value {
    let mut document: Value = serde_json::from_slice(include_bytes!(
        "../../../validation/custom_likelihood/fixtures/one_compartment_negative_binomial.model.json"
    ))
    .unwrap();
    let science = &mut document["scientific_model"];
    let parameters = science["parameters"].as_array_mut().unwrap();
    parameters.retain(|p| p["role"] != "residual");
    parameters.extend(residuals);
    science["endpoints"][0]["likelihood"] = likelihood;
    document
}

fn compile(document: &Value) -> Result<ExecutableModelPlan, String> {
    load_model_package(&serde_json::to_vec(document).unwrap())
        .map_err(|e| e.to_string())?
        .package
        .compile()
        .map_err(|e| e.to_string())
}

fn rejects(document: &Value, fragment: &str) {
    let error = compile(document).expect_err("must be rejected");
    assert!(
        error.contains(fragment),
        "expected an error mentioning {fragment:?}, got: {error}"
    );
}

fn poisson_state(id: &str, shift: Value) -> Value {
    json!({"id": id, "emission": {"kind": "distribution", "family": "poisson",
        "parameters": {"lambda": {"shifted": {"link": "log", "shift": shift}}}}})
}

fn residual(id: &str) -> Value {
    json!({"residual": {"id": id}})
}

fn constant(value: f64) -> Value {
    json!({"constant": {"value": value}})
}

fn states() -> Value {
    json!([
        poisson_state("quiet", constant(0.0)),
        poisson_state("active", residual("DELTA"))
    ])
}

fn initial() -> Value {
    json!([{"state": "quiet"}, {"state": "active", "logit": residual("PI_ACTIVE")}])
}

/// A valid continuous-time chain: `quiet -> active` at rate `K_QA`, `active -> quiet` at `K_AQ`.
fn continuous() -> Value {
    json!({
        "kind": "hidden_markov_likelihood",
        "states": states(),
        "initial": initial(),
        "transition_rates": [
            {"from": "quiet", "to": [{"state": "active", "rate": residual("K_QA")}]},
            {"from": "active", "to": [{"state": "quiet", "rate": residual("K_AQ")}]}
        ]
    })
}

fn rate_parameters() -> Vec<Value> {
    vec![
        real("DELTA", 1.0),
        real("PI_ACTIVE", -0.5),
        positive("K_QA", 0.4),
        positive("K_AQ", 0.7),
    ]
}

fn with_likelihood(likelihood: Value) -> Value {
    base(rate_parameters(), likelihood)
}

fn edit(f: impl FnOnce(&mut Value)) -> Value {
    let mut likelihood = continuous();
    f(&mut likelihood);
    with_likelihood(likelihood)
}

#[test]
fn a_continuous_time_chain_compiles_its_rates_in_declared_state_order() {
    let plan = compile(&with_likelihood(continuous())).unwrap();
    let ResidualError::Custom(custom) = plan.endpoint_residual(0) else {
        panic!("a hidden-Markov likelihood compiles to a custom likelihood");
    };
    let hmm = custom.hidden_markov.as_ref().expect("compiled chain");
    assert!(hmm.transition.iter().all(|row| row.is_empty()));
    let ids: Vec<&str> = custom
        .parameter_ids
        .iter()
        .map(|id| id.0.as_str())
        .collect();
    assert_eq!(ids, ["DELTA", "PI_ACTIVE", "K_QA", "K_AQ"]);
    // No diagonal is declared: a full-width row of zeros plus the one declared rate.
    assert_eq!(
        hmm.transition_rates,
        vec![
            vec![
                CompiledHmmLogit::Constant(0.0),
                CompiledHmmLogit::Residual(2)
            ],
            vec![
                CompiledHmmLogit::Residual(3),
                CompiledHmmLogit::Constant(0.0)
            ],
        ]
    );
}

#[test]
fn a_constant_rate_and_an_absorbing_state_compile() {
    let likelihood = edit_chain(|chain| {
        chain["transition_rates"] = json!([
            {"from": "quiet", "to": [{"state": "active", "rate": constant(0.25)}]}
        ]);
    });
    let plan = compile(&base(
        vec![real("DELTA", 1.0), real("PI_ACTIVE", -0.5)],
        likelihood,
    ))
    .unwrap();
    let ResidualError::Custom(custom) = plan.endpoint_residual(0) else {
        panic!("custom");
    };
    let hmm = custom.hidden_markov.as_ref().unwrap();
    // `active` has no generator row, so it never leaves: its row is all zeros, not empty.
    assert_eq!(
        hmm.transition_rates,
        vec![
            vec![
                CompiledHmmLogit::Constant(0.0),
                CompiledHmmLogit::Constant(0.25)
            ],
            vec![
                CompiledHmmLogit::Constant(0.0),
                CompiledHmmLogit::Constant(0.0)
            ],
        ]
    );
}

fn edit_chain(f: impl FnOnce(&mut Value)) -> Value {
    let mut likelihood = continuous();
    f(&mut likelihood);
    likelihood
}

#[test]
fn a_rate_parameter_may_sit_on_a_greater_than_domain_with_a_nonnegative_lower_bound() {
    let mut parameters = rate_parameters();
    parameters[2] = parameter(
        "K_QA",
        0.4,
        json!({"greater_than": {"lower": 0.0}}),
        "residual",
    );
    compile(&base(parameters, continuous())).unwrap();
    let mut parameters = rate_parameters();
    parameters[2] = parameter(
        "K_QA",
        0.4,
        json!({"greater_than": {"lower": -1.0}}),
        "residual",
    );
    rejects(
        &base(parameters, continuous()),
        "rate parameter K_QA must declare a domain that admits only non-negative values",
    );
}

#[test]
fn a_generator_row_and_its_targets_name_declared_states_once() {
    rejects(
        &edit(|c| c["transition_rates"][0]["from"] = json!("ghost")),
        "transition_rates names undeclared state ghost",
    );
    rejects(
        &edit(|c| c["transition_rates"][1]["from"] = json!("quiet")),
        "state quiet has two generator rows",
    );
    rejects(
        &edit(|c| c["transition_rates"][0]["to"][0]["state"] = json!("ghost")),
        "the generator row from quiet names undeclared state ghost",
    );
    rejects(
        &edit(|c| {
            let target = c["transition_rates"][0]["to"][0].clone();
            c["transition_rates"][0]["to"]
                .as_array_mut()
                .unwrap()
                .push(target);
        }),
        "the generator row from quiet names state active twice",
    );
}

#[test]
fn a_rate_is_its_own_residual_coordinate_with_a_nonnegative_domain() {
    // An emission parameter cannot also be a rate.
    rejects(
        &edit(|c| c["transition_rates"][0]["to"][0]["rate"] = residual("DELTA")),
        "parameter DELTA is both an emission parameter and a generator rate",
    );
    // One rate coordinate is not shared by two targets.
    rejects(
        &edit(|c| c["transition_rates"][1]["to"][0]["rate"] = residual("K_QA")),
        "rate parameter K_QA is used by more than one generator target",
    );
    rejects(
        &edit(|c| c["transition_rates"][0]["to"][0]["rate"] = residual("K_GHOST")),
        "rate references undeclared parameter K_GHOST",
    );
    let mut parameters = rate_parameters();
    parameters[2] = parameter("K_QA", 0.4, json!("positive"), "structural");
    rejects(
        &base(parameters, continuous()),
        "rate parameter K_QA must have role 'residual'",
    );
    let mut parameters = rate_parameters();
    parameters[2] = real("K_QA", 0.4);
    rejects(
        &base(parameters, continuous()),
        "rate parameter K_QA must declare a domain that admits only non-negative values",
    );
}

#[test]
fn an_initial_distribution_names_each_state_once() {
    let mut chain = continuous();
    chain["initial"] =
        json!([{"state": "quiet"}, {"state": "quiet", "logit": residual("PI_ACTIVE")}]);
    rejects(
        &with_likelihood(chain),
        "the initial distribution names state quiet twice",
    );
}

#[test]
fn a_discrete_transition_row_names_a_declared_state() {
    let chain = json!({
        "kind": "hidden_markov_likelihood",
        "states": states(),
        "initial": initial(),
        "transitions": [
            {"from": "ghost", "to": [{"state": "quiet"}, {"state": "active", "logit": residual("T_QA")}]},
            {"from": "active", "to": [{"state": "quiet", "logit": residual("T_AQ")}, {"state": "active"}]}
        ]
    });
    let parameters = vec![
        real("DELTA", 1.0),
        real("PI_ACTIVE", -0.5),
        real("T_QA", -1.5),
        real("T_AQ", -0.8),
    ];
    rejects(
        &base(parameters, chain),
        "transitions name undeclared state ghost",
    );
}

#[test]
fn a_gap_coefficient_may_be_a_declared_constant() {
    let chain = json!({
        "kind": "hidden_markov_likelihood",
        "states": states(),
        "initial": initial(),
        "transitions": [
            {"from": "quiet", "to": [{"state": "quiet"}, {"state": "active", "logit": residual("T_QA"),
                "gap_terms": [{"transform": "log1p", "coefficient": constant(0.3)}]}]},
            {"from": "active", "to": [{"state": "quiet", "logit": residual("T_AQ")}, {"state": "active"}]}
        ]
    });
    let parameters = vec![
        real("DELTA", 1.0),
        real("PI_ACTIVE", -0.5),
        real("T_QA", -1.5),
        real("T_AQ", -0.8),
    ];
    let plan = compile(&base(parameters, chain)).unwrap();
    let ResidualError::Custom(custom) = plan.endpoint_residual(0) else {
        panic!("custom");
    };
    let hmm = custom.hidden_markov.as_ref().unwrap();
    // The constant is carried by value, not by a residual coordinate.
    let terms = &hmm.transition_gap[0][1];
    assert_eq!(terms.len(), 1);
    assert_eq!(
        terms[0].coefficient,
        mantra_model::CompiledLagCoefficient::Constant(0.3)
    );
    assert!(hmm.transition_gap[0][0].is_empty());
}
