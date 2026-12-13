//! Issue #82, stage 7b: the `hidden_markov_likelihood` grammar compiles to the documented tables,
//! rejects every malformed structure with a specific error, and round-trips through the wire format.

#![allow(clippy::needless_range_loop)]

use mantra_model::{
    load_model_package, CompiledBinding, CompiledHmmLogit, ExecutableModelPlan,
    ExpectedInformationSupport, LikelihoodFamily, ResidualError,
};
use mantra_types::math;
use serde_json::{json, Value};

fn real(id: &str, value: f64) -> Value {
    json!({"id": id, "value": value, "unit": {"symbol": "1"}, "domain": "real", "role": "residual"})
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

/// A valid two-state chain: `quiet` (reference) and `active` (shifted up by `DELTA`).
fn two_state() -> Value {
    json!({
    "kind": "hidden_markov_likelihood",
    "states": [poisson_state("quiet", constant(0.0)), poisson_state("active", residual("DELTA"))],
    "initial": [{"state": "quiet"}, {"state": "active", "logit": residual("PI_ACTIVE")}],
    "transitions": [
        {"from": "quiet", "to": [{"state": "quiet"}, {"state": "active", "logit": residual("T_QA")}]},
        {"from": "active", "to": [{"state": "quiet", "logit": residual("T_AQ")}, {"state": "active"}]}
    ]})
}

fn residuals() -> Vec<Value> {
    vec![
        real("DELTA", 1.0),
        real("PI_ACTIVE", -0.5),
        real("T_QA", -1.5),
        real("T_AQ", -0.8),
    ]
}

fn valid() -> Value {
    base(residuals(), two_state())
}

fn rejects(document: &Value, fragment: &str) {
    let error = compile(document).expect_err("must be rejected");
    assert!(
        error.contains(fragment),
        "expected an error mentioning {fragment:?}, got: {error}"
    );
}

fn edit(mut likelihood: Value, f: impl FnOnce(&mut Value)) -> Value {
    f(&mut likelihood);
    base(residuals(), likelihood)
}

#[test]
fn a_valid_chain_compiles_to_the_documented_tables() {
    let plan = compile(&valid()).unwrap();
    let ResidualError::Custom(custom) = plan.endpoint_residual(0) else {
        panic!("a hidden-Markov likelihood compiles to a custom likelihood");
    };
    assert_eq!(custom.family, LikelihoodFamily::HiddenMarkovLikelihood);
    assert_eq!(
        custom.expected_information,
        ExpectedInformationSupport::MonteCarloScore
    );
    // Emission coordinates first (the shift), then the initial logit, then each transition row.
    let ids: Vec<&str> = custom
        .parameter_ids
        .iter()
        .map(|id| id.0.as_str())
        .collect();
    assert_eq!(ids, ["DELTA", "PI_ACTIVE", "T_QA", "T_AQ"]);
    assert_eq!(custom.parameter_values, [1.0, -0.5, -1.5, -0.8]);
    let hmm = custom.hidden_markov.as_ref().expect("compiled chain");
    assert_eq!(hmm.states.len(), 2);
    assert_eq!(hmm.states[0].id.0, "quiet");
    assert_eq!(hmm.initial[0], CompiledHmmLogit::Constant(0.0));
    assert_eq!(hmm.initial[1], CompiledHmmLogit::Residual(1));
    assert_eq!(
        hmm.transition[0],
        [
            CompiledHmmLogit::Constant(0.0),
            CompiledHmmLogit::Residual(2)
        ]
    );
    assert_eq!(
        hmm.transition[1],
        [
            CompiledHmmLogit::Residual(3),
            CompiledHmmLogit::Constant(0.0)
        ]
    );
    // Each state keeps its own stand-alone likelihood (local ids, values and bindings).
    let active = &hmm.states[1].emission;
    assert_eq!(active.parameter_ids[0].0, "DELTA");
    assert!(matches!(
        active.bindings.as_deref(),
        Some([CompiledBinding::Shifted { .. }])
    ));
    // The per-record slot is a sentinel, never a usable single-record score.
    assert!(custom.censored_nll.is_none() && custom.fisher_weight.is_none());
}

#[test]
fn the_wire_format_round_trips() {
    let document = valid();
    let bytes = serde_json::to_vec(&document).unwrap();
    let loaded = load_model_package(&bytes).unwrap();
    let again = serde_json::to_value(&loaded.package).unwrap();
    assert_eq!(
        again["scientific_model"]["endpoints"][0]["likelihood"],
        document["scientific_model"]["endpoints"][0]["likelihood"]
    );
}

#[test]
fn a_state_order_on_the_wire_does_not_change_the_declared_order_of_the_tables() {
    let mut likelihood = two_state();
    likelihood["initial"].as_array_mut().unwrap().reverse();
    likelihood["transitions"].as_array_mut().unwrap().reverse();
    for row in likelihood["transitions"].as_array_mut().unwrap() {
        row["to"].as_array_mut().unwrap().reverse();
    }
    let plan = compile(&base(residuals(), likelihood)).unwrap();
    let ResidualError::Custom(custom) = plan.endpoint_residual(0) else {
        unreachable!()
    };
    let hmm = custom.hidden_markov.as_ref().unwrap();
    // Coordinates follow the wire order of the logits, but each table cell still names the right
    // parameter: the declared state order, not the wire order, indexes the tables.
    let name_of = |logit: &CompiledHmmLogit| match logit {
        CompiledHmmLogit::Residual(index) => custom.parameter_ids[*index].0.clone(),
        CompiledHmmLogit::Constant(value) => format!("const {value}"),
        CompiledHmmLogit::State(index) => hmm.logit_states[*index].0.clone(),
    };
    assert_eq!(hmm.states[0].id.0, "quiet");
    assert_eq!(name_of(&hmm.initial[0]), "const 0");
    assert_eq!(name_of(&hmm.initial[1]), "PI_ACTIVE");
    assert_eq!(name_of(&hmm.transition[0][0]), "const 0");
    assert_eq!(name_of(&hmm.transition[0][1]), "T_QA");
    assert_eq!(name_of(&hmm.transition[1][0]), "T_AQ");
    assert_eq!(name_of(&hmm.transition[1][1]), "const 0");
}

#[test]
fn a_mixed_likelihood_emission_compiles() {
    let mut likelihood = two_state();
    likelihood["states"][1]["emission"] = json!({
        "kind": "mixed_likelihood",
        "components": [
            {"kind": "point_mass", "value": 0.0},
            {"kind": "distribution", "family": "poisson",
             "parameters": {"lambda": {"shifted": {"link": "log", "shift": residual("DELTA")}}},
             "weight": {"residual": {"id": "Z"}}}]});
    let mut residuals = residuals();
    residuals.push(real("Z", -1.0));
    let plan = compile(&base(residuals, likelihood)).unwrap();
    let ResidualError::Custom(custom) = plan.endpoint_residual(0) else {
        unreachable!()
    };
    let ids: Vec<&str> = custom
        .parameter_ids
        .iter()
        .map(|id| id.0.as_str())
        .collect();
    assert_eq!(ids, ["DELTA", "Z", "PI_ACTIVE", "T_QA", "T_AQ"]);
}

#[test]
fn a_common_emission_parameter_is_one_coordinate() {
    let mut likelihood = two_state();
    for state in likelihood["states"].as_array_mut().unwrap() {
        state["emission"] = json!({"kind": "distribution", "family": "neg_binomial_2",
            "parameters": {"mu": {"shifted": {"link": "log", "shift": constant(0.0)}},
                           "phi": residual("PHI")}});
    }
    let mut residuals = residuals();
    residuals.remove(0);
    residuals.push(json!({"id": "PHI", "value": 3.0, "unit": {"symbol": "1"},
                          "domain": "positive", "role": "residual"}));
    let plan = compile(&base(residuals, likelihood)).unwrap();
    let ResidualError::Custom(custom) = plan.endpoint_residual(0) else {
        unreachable!()
    };
    let ids: Vec<&str> = custom
        .parameter_ids
        .iter()
        .map(|id| id.0.as_str())
        .collect();
    assert_eq!(ids, ["PHI", "PI_ACTIVE", "T_QA", "T_AQ"]);
}

#[test]
fn malformed_structures_are_rejected_with_specific_errors() {
    rejects(
        &edit(two_state(), |l| {
            l["states"].as_array_mut().unwrap().truncate(1);
        }),
        "at least two states",
    );
    rejects(
        &edit(two_state(), |l| l["states"][1]["id"] = json!("quiet")),
        "declared twice",
    );
    rejects(
        &edit(two_state(), |l| l["initial"][0]["state"] = json!("ghost")),
        "undeclared state ghost",
    );
    rejects(
        &edit(two_state(), |l| {
            l["initial"][1]["logit"] = Value::Null;
            l["initial"][1].as_object_mut().unwrap().remove("logit");
        }),
        "exactly one target without a `logit`",
    );
    rejects(
        &edit(two_state(), |l| l["initial"][0]["logit"] = constant(0.3)),
        "exactly one target without a `logit`",
    );
    rejects(
        &edit(two_state(), |l| {
            l["transitions"].as_array_mut().unwrap().truncate(1);
        }),
        "every state needs exactly one transition row",
    );
    rejects(
        &edit(two_state(), |l| {
            l["transitions"][1]["from"] = json!("quiet");
        }),
        "two transition rows",
    );
    rejects(
        &edit(two_state(), |l| {
            l["transitions"][0]["to"].as_array_mut().unwrap().pop();
        }),
        "every state exactly once",
    );
    // A state logit has no prediction-linked form (issue #385 made it `HiddenLogit`, whose
    // grammar has none); an expression logit reading the prediction is refused by name in
    // `hidden_markov_expression_logits.rs`.
    rejects(
        &edit(two_state(), |l| {
            l["initial"][1]["logit"] = json!({"linear_in_prediction":
                {"intercept": "PI_ACTIVE", "slope": "T_QA"}});
        }),
        "unknown variant `linear_in_prediction`",
    );
    rejects(
        &edit(two_state(), |l| {
            l["transitions"][0]["to"][1]["logit"] = residual("PI_ACTIVE");
        }),
        "more than one initial or transition target",
    );
    rejects(
        &edit(two_state(), |l| {
            l["states"][1]["emission"]["parameters"]["lambda"]["shifted"]["shift"] =
                residual("T_QA");
        }),
        "both an emission parameter and a state logit",
    );
}

#[test]
fn a_logit_must_be_a_real_residual() {
    let mut positive = residuals();
    positive[1] = json!({"id": "PI_ACTIVE", "value": 0.5, "unit": {"symbol": "1"},
                         "domain": "positive", "role": "residual"});
    rejects(&base(positive, two_state()), "must declare domain 'real'");
    let mut structural = residuals();
    structural[1] = json!({"id": "PI_ACTIVE", "value": 0.5, "unit": {"symbol": "1"},
                           "domain": "real", "role": "structural"});
    rejects(&base(structural, two_state()), "role 'residual'");
    rejects(
        &edit(two_state(), |l| {
            l["initial"][1]["logit"] = residual("UNDECLARED")
        }),
        "undeclared parameter UNDECLARED",
    );
}

#[test]
fn emissions_must_be_one_kind_and_reach_the_prediction() {
    rejects(
        &edit(two_state(), |l| {
            l["states"][1]["emission"] = json!({"kind": "distribution", "family": "normal",
                "parameters": {"mu": {"prediction": {"link": "identity"}},
                               "sigma": {"constant": {"value": 1.0}}}});
        }),
        "discrete and continuous",
    );
    rejects(
        &edit(two_state(), |l| {
            for state in l["states"].as_array_mut().unwrap() {
                state["emission"]["parameters"] = json!({"lambda": {"constant": {"value": 2.0}}});
            }
        }),
        "never enter the likelihood",
    );
    rejects(
        &edit(two_state(), |l| {
            l["states"][0]["emission"]["parameters"] = json!({"lambda": {"lagged": {
                "link": "log", "terms": [{"source": "lag", "coefficient": {"constant": {"value": 1.0}}}]}}});
        }),
        "`lagged` binding is legal only",
    );
}

#[test]
fn an_undeclared_or_wrongly_domained_shift_is_rejected() {
    rejects(
        &edit(two_state(), |l| {
            l["states"][1]["emission"]["parameters"]["lambda"]["shifted"]["shift"] =
                residual("NOPE");
        }),
        "undeclared parameter NOPE",
    );
    // A positive shift is legal (a shift that must stay above zero); only the role is checked.
    let mut positive = residuals();
    positive[0] = json!({"id": "DELTA", "value": 1.0, "unit": {"symbol": "1"},
                         "domain": "positive", "role": "residual"});
    compile(&base(positive, two_state())).expect("a positive shift compiles");
    let mut structural = residuals();
    structural[0] = json!({"id": "DELTA", "value": 1.0, "unit": {"symbol": "1"},
                           "domain": "real", "role": "structural"});
    rejects(&base(structural, two_state()), "role 'residual'");
}

#[test]
fn a_shifted_binding_is_the_link_of_prediction_plus_shift() {
    use mantra_engine::custom_likelihood::evaluate_custom_nll_derivatives;
    use mantra_engine::{Prediction, PredictionRecordState};
    use mantra_model::DistributionFamily as F;
    use mantra_reference::distributions::reference_log_density;
    use mantra_types::SubjectId;
    let document = base(
        vec![real("SHIFT", 0.7)],
        json!({"kind": "distribution", "family": "poisson",
            "parameters": {"lambda": {"shifted": {"link": "log", "shift": residual("SHIFT")}}}}),
    );
    let plan = compile(&document).unwrap();
    let ResidualError::Custom(custom) = plan.endpoint_residual(0) else {
        unreachable!()
    };
    let row = |prediction: f64, y: f64| Prediction {
        record_values: Default::default(),
        clocks: None,
        state: None,
        subject: SubjectId("s".into()),
        time: 1.0,
        source_row: 1,
        endpoint: 0,
        prediction,
        record_state: PredictionRecordState::Observed,
        observation: Some(y),
        lloq: None,
        uloq: None,
        exclusion_reason: None,
        lag: None,
        summary: None,
    };
    for (prediction, y) in [(0.3, 2.0), (1.1, 0.0), (-0.4, 5.0)] {
        let lambda = math::exp(prediction + 0.7_f64);
        let oracle = -reference_log_density(F::Poisson, y, &[lambda]).unwrap();
        let (nll, d1, d2) = evaluate_custom_nll_derivatives(&row(prediction, y), custom).unwrap();
        assert!((nll - oracle).abs() < 1e-12, "nll {nll} vs {oracle}");
        // d nll / d pred = lambda - y and d2 = lambda, since lambda = exp(pred + shift).
        assert!((d1 - (lambda - y)).abs() < 1e-11);
        assert!((d2 - lambda).abs() < 1e-11);
        assert!((plan.endpoint_residual(0).fisher_weight(prediction, None) - lambda).abs() < 1e-11);
    }
    // The numeric binding a sampler evaluates agrees with the expression the objective scores.
    let sampled = custom
        .distribution_parameters(0.3)
        .expect("compiled bindings")[0];
    assert!((sampled - math::exp(0.3_f64 + 0.7)).abs() < 1e-14);
}

#[test]
fn scoring_one_record_of_a_hidden_chain_independently_is_an_error_not_a_number() {
    use mantra_engine::custom_likelihood::evaluate_custom_nll;
    use mantra_engine::{Prediction, PredictionRecordState};
    use mantra_types::SubjectId;
    let plan = compile(&valid()).unwrap();
    let ResidualError::Custom(custom) = plan.endpoint_residual(0) else {
        unreachable!()
    };
    let record = Prediction {
        record_values: Default::default(),
        clocks: None,
        state: None,
        subject: SubjectId("s".into()),
        time: 1.0,
        source_row: 1,
        endpoint: 0,
        prediction: 0.5,
        record_state: PredictionRecordState::Observed,
        observation: Some(2.0),
        lloq: None,
        uloq: None,
        exclusion_reason: None,
        lag: None,
        summary: None,
    };
    assert!(evaluate_custom_nll(&record, custom).is_err());
}

#[test]
fn gap_terms_compile_to_a_table_and_are_rejected_where_they_make_no_sense() {
    let term = |id: &str| json!([{"transform": "log1p", "coefficient": {"residual": {"id": id}}}]);
    let mut residuals = residuals();
    residuals.push(real("G_QA", 0.5));
    // Legal on a non-reference transition target: the coefficient lands right after that logit.
    let mut likelihood = two_state();
    likelihood["transitions"][0]["to"][1]["gap_terms"] = term("G_QA");
    let plan = compile(&base(residuals.clone(), likelihood.clone())).unwrap();
    let ResidualError::Custom(custom) = plan.endpoint_residual(0) else {
        unreachable!()
    };
    let ids: Vec<&str> = custom
        .parameter_ids
        .iter()
        .map(|id| id.0.as_str())
        .collect();
    assert_eq!(ids, ["DELTA", "PI_ACTIVE", "T_QA", "G_QA", "T_AQ"]);
    let hmm = custom.hidden_markov.as_ref().unwrap();
    assert!(hmm.has_gap_terms());
    assert_eq!(hmm.transition_gap[0][1].len(), 1);
    assert!(hmm.transition_gap[0][0].is_empty() && hmm.transition_gap[1][0].is_empty());

    // Not on the reference target (its logit is the fixed zero the others are relative to).
    let mut reference = two_state();
    reference["transitions"][0]["to"][0]["gap_terms"] = term("G_QA");
    rejects(&base(residuals.clone(), reference), "reference");
    // Not on the initial distribution (there is no gap before the first record).
    let mut initial = two_state();
    initial["initial"][1]["gap_terms"] = term("G_QA");
    rejects(&base(residuals.clone(), initial), "no gap to depend on");
    // A coefficient is its own coordinate, and a real residual.
    let mut shared = likelihood.clone();
    shared["transitions"][1]["to"][0]["gap_terms"] = term("G_QA");
    rejects(
        &base(residuals.clone(), shared),
        "more than one initial or transition target",
    );
    let mut positive = residuals.clone();
    *positive.last_mut().unwrap() = json!({"id": "G_QA", "value": 0.5, "unit": {"symbol": "1"},
        "domain": "positive", "role": "residual"});
    rejects(&base(positive, likelihood), "must declare domain 'real'");
}
