//! Refusals of single operations by what they name that the model does not have (a parameter, an
//! individual parameter, an endpoint's residual parameter another endpoint owns, a second
//! structural component, a JSON patch path); covariate terms with a bad reference, knots or
//! reference level; and the expression text's lexer and printer on what they refuse or pass
//! through.

use mantra_authoring::expression_text::{parse_value, print_value, Declarations};
use mantra_authoring::{apply_operations, Gate, TransformOperation};
use serde_json::{json, Value};

fn oral() -> Value {
    let path = format!(
        "{}/../../fixtures/one_compartment_oral.model.json",
        env!("CARGO_MANIFEST_DIR")
    );
    serde_json::from_slice(&std::fs::read(path).unwrap()).unwrap()
}

fn refusal(source: &Value, operation: Value) -> String {
    let operation: TransformOperation = serde_json::from_value(operation).unwrap();
    let error = apply_operations(
        &serde_json::to_vec(source).unwrap(),
        &[operation],
        Gate::Load,
    )
    .expect_err("the operation is refused");
    assert_eq!(error.operation, Some(0), "{error}");
    error.message
}

fn assert_refused(source: &Value, operation: Value, needle: &str) {
    let message = refusal(source, operation);
    assert!(message.contains(needle), "expected `{needle}` in {message}");
}

#[test]
fn an_operation_naming_what_the_model_lacks_is_refused_by_that_name() {
    assert_refused(
        &oral(),
        json!({"kind": "set_parameter", "id": "NOPE", "value": 1.0}),
        "the model has no population parameter `NOPE`",
    );
    assert_refused(
        &oral(),
        json!({"kind": "set_expression", "individual": "NOPE_i",
               "expression": {"op": "fixed", "id": "CL"}}),
        "the model has no individual parameter `NOPE_i`",
    );
    assert_refused(
        &oral(),
        json!({"kind": "remove_relation", "id": "R"}),
        "the model has no parameter relation `R`",
    );
}

#[test]
fn a_new_endpoint_may_not_share_another_endpoint_s_residual_parameter() {
    let endpoint = json!({"id": "DV2", "component": "PK", "prediction": "central_concentration",
                          "likelihood": {"kind": "additive_normal", "sigma_add": "SIGMA_ADD"}});
    assert_refused(
        &oral(),
        json!({"kind": "add_endpoint", "endpoint": endpoint}),
        "residual parameter `SIGMA_ADD` is owned by endpoint `DV`",
    );
}

#[test]
fn a_component_is_replaced_only_where_the_model_has_exactly_one() {
    let mut two = oral();
    let mut second = two["scientific_model"]["components"][0].clone();
    second["id"] = json!("PK2");
    two["scientific_model"]["components"]
        .as_array_mut()
        .unwrap()
        .push(second.clone());
    assert_refused(
        &two,
        json!({"kind": "set_component", "component": second}),
        "the model declares 2 structural components",
    );
}

#[test]
fn a_patch_path_through_a_missing_member_or_a_non_index_is_refused() {
    assert_refused(
        &oral(),
        json!({"kind": "json_patch", "patch": [
            {"op": "replace", "path": "/scientific_model/nope/0", "value": 1.0}
        ]}),
        "no member `nope`",
    );
    assert_refused(
        &oral(),
        json!({"kind": "json_patch", "patch": [
            {"op": "replace", "path": "/scientific_model/parameters/first/value", "value": 1.0}
        ]}),
        "`first` is not an index",
    );
}

fn term(term: Value, coefficients: usize) -> Value {
    let coefficients: Vec<Value> = (0..coefficients)
        .map(|k| json!({"id": format!("THETA_{k}"), "value": 0.0, "unit": "1", "domain": "real"}))
        .collect();
    json!({"kind": "add_covariate_term", "individual_parameter": "CL_i", "covariate": "WT",
           "term": term, "entry": "multiplicative", "coefficients": coefficients})
}

#[test]
fn a_covariate_term_with_a_bad_reference_knots_or_level_is_refused() {
    for reference in [0.0, -70.0] {
        assert_refused(
            &oral(),
            term(
                json!({"kind": "fractional_polynomial", "powers": [1.0], "reference": reference}),
                1,
            ),
            "a fractional polynomial divides by its reference",
        );
    }
    assert_refused(
        &oral(),
        term(
            json!({"kind": "restricted_cubic_spline", "chart": {"kind": "log"},
                   "knots": [3.5, 4.5, 4.0], "reference": 70.0}),
            2,
        ),
        "a restricted cubic spline's knots must be finite and increasing",
    );
    assert_refused(
        &oral(),
        term(
            json!({"kind": "treatment_contrasts", "levels": ["A", "B"], "reference_level": "C"}),
            1,
        ),
        "the reference level `C` is not one of [\"A\", \"B\"]",
    );
}

#[test]
fn the_lexer_refuses_a_malformed_number_and_an_unterminated_escape() {
    let d = Declarations::of_value(&json!({}));
    let error = parse_value("1.2.3 + 1", &d).unwrap_err();
    assert_eq!(error.column, 1);
    assert!(error.message.contains("`1.2.3` is not a number"), "{error}");
    let error = parse_value("categorical_covariate_equals(SEX, \"M\\", &d).unwrap_err();
    assert!(error.message.contains("unterminated escape"), "{error}");
    // An escaped quote is the quote itself.
    let value = parse_value("categorical_covariate_equals(SEX, \"M\\\"\")", &d).unwrap();
    assert_eq!(value["value"], "M\"", "{value}");
}

#[test]
fn a_name_declared_as_a_covariate_and_a_state_is_ambiguous() {
    let model = json!({
        "covariates": [{"id": "X"}],
        "components": [{"kind": "generic_ode", "compartments": ["X"]}]
    });
    let d = Declarations::of_value(&model);
    let error = parse_value("X + 1", &d).unwrap_err();
    assert!(
        error.message.contains(
            "`X` is declared as a covariate and a state; write `covariate(X)` or `state(X)`"
        ),
        "{error}"
    );
}

#[test]
fn a_scalar_field_takes_a_negative_number_and_refuses_a_parenthesis() {
    let d = Declarations::of_value(&json!({}));
    let select = |smoothing: &str| {
        parse_value(
            &format!(
                "select(cmp=ge, lhs=time(h), rhs=2.0, then=1.0, otherwise=0.0, smoothing={smoothing})"
            ),
            &d,
        )
    };
    assert_eq!(
        select("window(width=-0.5, unit=h)").unwrap()["smoothing"]["width"],
        json!(-0.5)
    );
    let error = select("window(width=(1), unit=h)").unwrap_err();
    assert!(
        error
            .message
            .contains("expected a number, a word, a string or a list, found `(`"),
        "{error}"
    );
}

#[test]
fn the_printer_passes_an_unknown_node_through_and_skips_a_null_field() {
    let d = Declarations::of_value(&json!({}));
    let unknown = json!({"op": "no_such_node", "x": 1});
    assert_eq!(print_value(&unknown, &d), unknown.to_string());
    // A null optional field is not written.
    let select = json!({"op": "select", "cmp": "ge", "lhs": {"op": "constant", "value": 1.0},
                        "rhs": {"op": "constant", "value": 2.0},
                        "then": {"op": "constant", "value": 3.0},
                        "otherwise": {"op": "constant", "value": 4.0}, "smoothing": null});
    let text = print_value(&select, &d);
    assert!(!text.contains("smoothing"), "{text}");
    let back = parse_value(&text, &d).unwrap();
    assert_eq!(back["then"], json!({"op": "constant", "value": 3.0}));
}
