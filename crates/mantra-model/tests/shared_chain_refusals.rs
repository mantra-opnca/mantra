//! A shared hidden chain's declarations the compiler refuses by name (issue #386): a member's
//! emission for a state the chain lacks, and every malformed `correlations` entry (not two members,
//! one member twice, a pair related twice, an undeclared or repeated state, a constant outside
//! (-1, 1), and a `rho` parameter that is undeclared, not residual-role, or used twice).

use serde_json::{json, Value};

fn bivariate() -> Value {
    let path = format!(
        "{}/../../fixtures/hidden_markov_shared_chain_bivariate.model.json",
        env!("CARGO_MANIFEST_DIR")
    );
    serde_json::from_slice(&std::fs::read(path).unwrap()).unwrap()
}

fn refusal(document: &Value) -> String {
    let bytes = serde_json::to_vec(document).unwrap();
    let outcome =
        mantra_model::load_model_package(&bytes).and_then(|loaded| loaded.package.compile());
    match outcome {
        Ok(_) => panic!("the package compiles"),
        Err(error) => error.to_string(),
    }
}

fn with_correlations(correlations: Value) -> Value {
    let mut document = bivariate();
    document["scientific_model"]["hidden_markov_chains"][0]["correlations"] = correlations;
    document
}

fn rho(state: &str, value: Value) -> Value {
    json!({"state": state, "rho": value})
}

fn residual(id: &str) -> Value {
    json!({"residual": {"id": id}})
}

#[test]
fn the_fixture_compiles() {
    let bytes = serde_json::to_vec(&bivariate()).unwrap();
    mantra_model::load_model_package(&bytes)
        .and_then(|loaded| loaded.package.compile())
        .unwrap();
}

#[test]
fn a_malformed_correlation_is_refused_by_name() {
    let cases = [
        (
            json!([{"members": ["FEV1"], "states": []}]),
            "a correlation names 1 members; it relates exactly two",
        ),
        (
            json!([{"members": ["FEV1", "FEV1"], "states": []}]),
            "a correlation names member FEV1 twice",
        ),
        (
            json!([{"members": ["FEV1", "PRO"], "states": []},
                   {"members": ["PRO", "FEV1"], "states": []}]),
            "members PRO and FEV1 have two correlations",
        ),
        (
            json!([{"members": ["FEV1", "PRO"], "states": [rho("relapse", json!({"constant": {"value": 0.1}}))]}]),
            "a correlation names undeclared state relapse",
        ),
        (
            json!([{"members": ["FEV1", "PRO"],
                    "states": [rho("remission", residual("RHO_R")), rho("remission", residual("RHO_E"))]}]),
            "a correlation names state remission twice",
        ),
        (
            json!([{"members": ["FEV1", "PRO"], "states": [rho("remission", json!({"constant": {"value": 1.0}}))]}]),
            "the correlation in state remission is 1; it must lie strictly between -1 and 1",
        ),
        (
            json!([{"members": ["FEV1", "PRO"],
                    "states": [rho("remission", residual("RHO_R")), rho("exacerbation", residual("RHO_R"))]}]),
            "correlation parameter RHO_R is used twice; each correlation is its own coordinate",
        ),
        (
            json!([{"members": ["FEV1", "PRO"], "states": [rho("remission", residual("PI_E"))]}]),
            "correlation parameter PI_E is used twice; each correlation is its own coordinate",
        ),
        (
            json!([{"members": ["FEV1", "PRO"], "states": [rho("remission", residual("NOPE"))]}]),
            "correlation references undeclared parameter NOPE",
        ),
    ];
    for (correlations, needle) in cases {
        let message = refusal(&with_correlations(correlations.clone()));
        assert!(
            message.contains(&format!("hidden_markov_chains copd: {needle}")),
            "{correlations}: {message}"
        );
    }
}

#[test]
fn a_correlation_parameter_must_be_residual_role() {
    let mut document = bivariate();
    let parameters = document["scientific_model"]["parameters"]
        .as_array_mut()
        .unwrap();
    let rho = parameters.iter_mut().find(|p| p["id"] == "RHO_R").unwrap();
    rho["role"] = json!("structural");
    let message = refusal(&document);
    assert!(
        message.contains(
            "hidden_markov_chains copd: correlation parameter RHO_R must have role 'residual'"
        ),
        "{message}"
    );
}

#[test]
fn a_member_emission_for_a_state_the_chain_lacks_is_refused() {
    let mut document = bivariate();
    document["scientific_model"]["endpoints"][0]["likelihood"]["emissions"][1]["state"] =
        json!("relapse");
    let message = refusal(&document);
    assert!(
        message.contains(
            "hidden_markov_chains copd: member endpoint FEV1 gives an emission for state relapse, \
             which the chain does not declare"
        ),
        "{message}"
    );
}
