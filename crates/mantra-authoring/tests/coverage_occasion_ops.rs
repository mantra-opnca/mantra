//! Refusals of the occasion operations and the other operations' less travelled branches, the
//! expression text's lexer, parser and printer edges, and the diff of a reordered string list,
//! all through the crate's public surface.

use mantra_authoring::expression_text::{parse, parse_value, print_value, Declarations};
use mantra_authoring::{
    apply_operations, diff, ChangeKind, CovariateForm, Gate, IdClass, NewParameter, TransformError,
    TransformOperation,
};
use serde_json::{json, Value};

fn fixture(path: &str) -> Vec<u8> {
    let full = format!("{}/../../{path}", env!("CARGO_MANIFEST_DIR"));
    std::fs::read(&full).unwrap_or_else(|e| panic!("{full}: {e}"))
}

fn oral() -> Vec<u8> {
    fixture("fixtures/one_compartment_oral.model.json")
}

fn per_dose_rule() -> mantra_model::OccasionRule {
    serde_json::from_value(json!({
        "trigger": {"kind": "dose"},
        "sharing": {"mode": "independent"},
        "before_first_boundary": "own_occasion"
    }))
    .unwrap()
}

fn param(id: &str, value: f64, unit: &str) -> NewParameter {
    NewParameter {
        id: id.into(),
        value,
        unit: unit.into(),
        domain: "positive".into(),
    }
}

fn refused(source: &[u8], operations: &[TransformOperation]) -> TransformError {
    apply_operations(source, operations, Gate::Load).expect_err("the operations are refused")
}

fn occasion_effect(effect: &str, block: &str, individual: &str) -> TransformOperation {
    TransformOperation::AddOccasionEffect {
        effect: effect.into(),
        block: block.into(),
        individual_parameter: individual.into(),
        rule: per_dose_rule(),
        variance: 0.04,
    }
}

fn iov_lumped(id: &str, individual: &str, block: &str) -> TransformOperation {
    TransformOperation::AddIovLumped {
        effects: None,
        id: id.into(),
        individual_parameter: individual.into(),
        block: block.into(),
        rule: per_dose_rule(),
        max_groups: 2,
        variance: 0.03,
    }
}

fn patch(operations: Value) -> TransformOperation {
    TransformOperation::JsonPatch {
        patch: operations.as_array().unwrap().clone(),
    }
}

fn expression(value: Value) -> mantra_model::Expression {
    serde_json::from_value(value).unwrap()
}

fn individual_expression(bytes: &[u8], id: &str) -> Value {
    let doc: Value = serde_json::from_slice(bytes).unwrap();
    doc["scientific_model"]["individual_parameters"]
        .as_array()
        .unwrap()
        .iter()
        .find(|p| p["id"] == id)
        .unwrap()["expression"]
        .clone()
}

// ---- the occasion operations -------------------------------------------------------------------

#[test]
fn a_second_occasion_level_block_is_refused_and_the_existing_one_is_named() {
    let error = refused(
        &oral(),
        &[
            occasion_effect("KAPPA_CL", "IOV", "CL_i"),
            occasion_effect("KAPPA_V", "IOV2", "V_i"),
        ],
    );
    assert_eq!(error.operation, Some(1));
    assert!(
        error
            .message
            .contains("already declares the occasion-level block `IOV`; add `KAPPA_V` to it"),
        "{error}"
    );
}

#[test]
fn an_occasion_effect_on_an_undeclared_individual_parameter_is_refused_by_name() {
    let error = refused(&oral(), &[occasion_effect("KAPPA_X", "IOV", "X_i")]);
    assert_eq!(error.operation, Some(0));
    assert!(
        error.message.contains("has no individual parameter `X_i`"),
        "{error}"
    );
}

#[test]
fn an_occasion_effect_on_a_plain_expression_wraps_it_in_a_product() {
    let out = apply_operations(
        &oral(),
        &[
            TransformOperation::SetExpression {
                individual: "Ka_i".into(),
                expression: expression(json!({"op": "fixed", "id": "Ka"})),
            },
            occasion_effect("KAPPA_KA", "IOV", "Ka_i"),
        ],
        Gate::Load,
    )
    .unwrap();
    assert_eq!(
        individual_expression(&out.bytes, "Ka_i"),
        json!({"op": "multiply", "args": [
            {"op": "fixed", "id": "Ka"},
            {"op": "exp", "arg": {"op": "random_effect", "id": "KAPPA_KA"}}
        ]})
    );
}

#[test]
fn lumped_occasion_etas_in_an_occasion_level_block_are_refused() {
    let error = refused(
        &oral(),
        &[
            occasion_effect("KAPPA_CL", "IOV", "CL_i"),
            iov_lumped("V_IOV", "V_i", "IOV"),
        ],
    );
    assert_eq!(error.operation, Some(1));
    assert!(
        error.message.contains(
            "block `IOV` is not subject-level; lumped occasion etas live in a subject block"
        ),
        "{error}"
    );
}

#[test]
fn a_second_iov_lumped_declaration_of_one_id_is_refused_even_with_fresh_etas() {
    let rename = |from: &str, to: &str| TransformOperation::Rename {
        class: IdClass::RandomEffect,
        from: from.into(),
        to: to.into(),
    };
    let error = refused(
        &oral(),
        &[
            iov_lumped("CL_IOV", "CL_i", "IIV"),
            rename("CL_IOV_OCC1", "G1"),
            rename("CL_IOV_OCC2", "G2"),
            iov_lumped("CL_IOV", "V_i", "IIV"),
        ],
    );
    assert_eq!(error.operation, Some(3));
    assert!(
        error
            .message
            .contains("`CL_IOV` is already an iov_lumped declaration"),
        "{error}"
    );
}

#[test]
fn lumped_etas_on_an_undeclared_individual_parameter_are_refused_by_name() {
    let error = refused(&oral(), &[iov_lumped("X_IOV", "X_i", "IIV")]);
    assert!(
        error.message.contains("has no individual parameter `X_i`"),
        "{error}"
    );
}

// ---- the other operations' branches ------------------------------------------------------------

#[test]
fn a_covariate_effect_on_a_plain_expression_wraps_it_in_a_product() {
    let out = apply_operations(
        &oral(),
        &[
            TransformOperation::SetExpression {
                individual: "CL_i".into(),
                expression: expression(json!({"op": "fixed", "id": "CL"})),
            },
            TransformOperation::AddCovariateEffect {
                individual_parameter: "CL_i".into(),
                covariate: "WT".into(),
                form: CovariateForm::Exponential,
                reference: 70.0,
                coefficient: NewParameter {
                    id: "THETA_WT".into(),
                    value: 0.01,
                    unit: "1".into(),
                    domain: "real".into(),
                },
            },
        ],
        Gate::Load,
    )
    .unwrap();
    let expression = individual_expression(&out.bytes, "CL_i");
    assert_eq!(expression["op"], "multiply");
    let args = expression["args"].as_array().unwrap();
    assert_eq!(args.len(), 2);
    assert_eq!(args[0], json!({"op": "fixed", "id": "CL"}));
    assert_eq!(args[1]["op"], "exp");
}

#[test]
fn a_peripheral_whose_individual_parameter_name_is_taken_is_refused() {
    let error = refused(
        &oral(),
        &[
            TransformOperation::AddIndividual {
                id: "Q_i".into(),
                unit: "L/h".into(),
                expression: expression(json!({"op": "constant", "value": 1.0})),
            },
            TransformOperation::AddPeripheral {
                individuals: None,
                clearance: param("Q", 2.0, "L/h"),
                volume: param("VP", 40.0, "L"),
            },
        ],
    );
    assert_eq!(error.operation, Some(1));
    assert!(
        error
            .message
            .contains("`Q_i` is already declared in the model"),
        "{error}"
    );
}

#[test]
fn a_peripheral_is_refused_on_a_component_without_a_single_known_administration() {
    let add = || TransformOperation::AddPeripheral {
        individuals: None,
        clearance: param("Q", 2.0, "L/h"),
        volume: param("VP", 40.0, "L"),
    };
    let component = "/scientific_model/components/0";
    let no_route = refused(
        &oral(),
        &[
            patch(json!([{"op": "remove", "path": format!("{component}/administration")}])),
            add(),
        ],
    );
    assert_eq!(no_route.operation, Some(1));
    assert!(
        no_route
            .message
            .contains("carries only the single-route `administration` form"),
        "{no_route}"
    );
    let no_rate = refused(
        &oral(),
        &[
            patch(json!([{"op": "remove", "path": format!("{component}/absorption_rate")}])),
            add(),
        ],
    );
    assert!(
        no_rate
            .message
            .contains("an extravascular_first_order component names its absorption_rate"),
        "{no_rate}"
    );
    let unknown = refused(
        &oral(),
        &[
            patch(json!([{
                "op": "replace",
                "path": format!("{component}/administration"),
                "value": "inhaled"
            }])),
            add(),
        ],
    );
    assert!(
        unknown
            .message
            .contains("administration `inhaled` is not known here"),
        "{unknown}"
    );
}

#[test]
fn a_covariance_cell_of_a_block_without_a_covariance_matrix_is_refused() {
    // A loaded package always writes `covariance` (empty beside a factor), so the block reaches
    // the operation without one only through a patch.
    let error = refused(
        &oral(),
        &[
            patch(
                json!([{"op": "remove", "path": "/scientific_model/random_effects/0/covariance"}]),
            ),
            TransformOperation::SetCovariance {
                row: "ETA_CL".into(),
                column: "ETA_V".into(),
                value: 0.01,
            },
        ],
    );
    assert!(
        error.message.contains(
            "block `IIV` is not declared by `covariance`; set its factor with json_patch"
        ),
        "{error}"
    );
}

#[test]
fn a_residual_error_whose_new_parameter_is_already_declared_is_refused() {
    let error = refused(
        &oral(),
        &[TransformOperation::SetResidualError {
            endpoint: "DV".into(),
            likelihood: json!({"kind": "additive_normal", "sigma": "CL"}),
            new_parameters: vec![param("CL", 0.1, "mg/L")],
        }],
    );
    assert_eq!(error.operation, Some(0));
    assert!(
        error
            .message
            .contains("`CL` is already declared in the model"),
        "{error}"
    );
}

#[test]
fn a_residual_error_with_a_field_the_grammar_lacks_is_refused_when_the_result_loads() {
    let error = refused(
        &oral(),
        &[TransformOperation::SetResidualError {
            endpoint: "DV".into(),
            likelihood: json!({
                "kind": "additive_normal",
                "sigma": "SIGMA_ADD",
                "extra": [1, true]
            }),
            new_parameters: Vec::new(),
        }],
    );
    // The operation writes the declaration; the loader is what refuses it, for the whole list.
    assert_eq!(error.operation, None);
    assert!(
        error
            .message
            .starts_with("the transformed package does not load"),
        "{error}"
    );
    assert!(error.message.contains("extra"), "{error}");
}

#[test]
fn a_patch_whose_target_is_the_document_root_is_refused() {
    let error = refused(
        &oral(),
        &[patch(json!([{"op": "replace", "path": "", "value": {}}]))],
    );
    assert!(
        error
            .message
            .contains("the document root cannot be the target"),
        "{error}"
    );
}

#[test]
fn an_individual_parameter_list_patched_into_an_object_is_read_as_an_empty_list() {
    let error = refused(
        &oral(),
        &[
            patch(json!([{
                "op": "replace",
                "path": "/scientific_model/individual_parameters",
                "value": {}
            }])),
            TransformOperation::AddCovariateEffect {
                individual_parameter: "CL_i".into(),
                covariate: "WT".into(),
                form: CovariateForm::Power,
                reference: 70.0,
                coefficient: NewParameter {
                    id: "THETA_WT".into(),
                    value: 0.75,
                    unit: "1".into(),
                    domain: "real".into(),
                },
            },
        ],
    );
    assert_eq!(error.operation, Some(1));
    assert!(
        error.message.contains("has no individual parameter `CL_i`"),
        "{error}"
    );
}

// ---- the diff ----------------------------------------------------------------------------------

#[test]
fn a_reordered_list_of_strings_is_one_change_of_the_whole_list() {
    let before = json!({"capability_requirements": ["a", "b"]});
    let after = json!({"capability_requirements": ["b", "a"]});
    let changes = diff(&before, &after).changes;
    assert_eq!(changes.len(), 1, "{changes:?}");
    assert_eq!(changes[0].path, "capability_requirements");
    assert_eq!(changes[0].change, ChangeKind::Changed);
    assert_eq!(changes[0].before, Some(json!(["a", "b"])));
    assert_eq!(changes[0].after, Some(json!(["b", "a"])));
}

// ---- the expression text -----------------------------------------------------------------------

fn decls() -> Declarations {
    let mut d = Declarations::default();
    d.parameters.insert("CL".into());
    d.random_effects.insert("X".into());
    d.covariates.insert("X".into());
    d.states.insert("X".into());
    d.covariates.insert("SEX".into());
    d
}

#[test]
fn the_declarations_of_a_model_name_its_parameters_effects_and_individuals() {
    let package = mantra_model::load_model_package(&oral()).unwrap().package;
    let d = Declarations::of_model(&package.scientific_model);
    assert!(d.parameters.contains("CL") && d.parameters.contains("SIGMA_ADD"));
    assert!(d.random_effects.contains("ETA_KA"));
    assert!(d.individuals.contains("V_i"));
    assert!(!d.parameters.contains("CL_i"));
}

#[test]
fn a_name_declared_in_three_classes_names_each_and_its_call() {
    let error = parse_value("X", &decls()).unwrap_err();
    assert_eq!(
        error.message,
        "`X` is declared as a random effect and a covariate and a state; write \
         `random_effect(X)` or `covariate(X)` or `state(X)`"
    );
}

#[test]
fn a_word_of_digits_with_two_points_is_not_a_number() {
    let error = parse_value("CL * 1.2.3", &decls()).unwrap_err();
    assert_eq!(error.column, 6);
    assert_eq!(error.message, "`1.2.3` is not a number");
}

#[test]
fn a_trailing_number_or_string_is_described_by_its_text() {
    assert_eq!(
        parse_value("CL 2", &decls()).unwrap_err().message,
        "unexpected `2`"
    );
    assert_eq!(
        parse_value("CL \"x\"", &decls()).unwrap_err().message,
        "unexpected \"x\""
    );
}

#[test]
fn a_field_given_to_a_node_with_none_lists_none() {
    let error = parse_value("prediction(x = 1)", &decls()).unwrap_err();
    assert_eq!(
        error.message,
        "`prediction` has no field `x`; its fields are none"
    );
    // With no arguments the call is the node itself.
    assert_eq!(
        parse_value("prediction()", &decls()).unwrap(),
        json!({"op": "prediction"})
    );
}

#[test]
fn scalar_fields_take_negative_numbers_lists_and_escaped_strings() {
    let d = decls();
    assert_eq!(
        parse_value("constant(-2)", &d).unwrap(),
        json!({"op": "constant", "value": -2})
    );
    assert_eq!(
        parse_value("categorical_covariate_equals(SEX, [1, \"a b\", []])", &d).unwrap(),
        json!({"op": "categorical_covariate_equals", "id": "SEX", "value": [1, "a b", []]})
    );
    assert_eq!(
        parse_value(r#"categorical_covariate_equals(SEX, "a\"b")"#, &d).unwrap(),
        json!({"op": "categorical_covariate_equals", "id": "SEX", "value": "a\"b"})
    );
    assert_eq!(
        parse_value("add(args = [])", &d).unwrap(),
        json!({"op": "add", "args": []})
    );
}

#[test]
fn a_text_the_grammar_does_not_type_is_refused_after_it_parses() {
    let error = parse("constant(value = [1, 2])", &decls()).unwrap_err();
    assert_eq!(error.column, 1);
    assert!(
        error
            .message
            .starts_with("not an expression the grammar accepts: "),
        "{error}"
    );
}

#[test]
fn the_printer_writes_quoted_lists_and_keyed_fields_after_a_missing_positional_one() {
    let d = decls();
    let quoted = json!({"op": "categorical_covariate_equals", "id": "SEX", "value": "a\"b"});
    let text = print_value(&quoted, &d);
    assert_eq!(text, r#"categorical_covariate_equals(SEX, "a\"b")"#);
    assert_eq!(parse_value(&text, &d).unwrap(), quoted);

    let list = json!({"op": "categorical_covariate_equals", "id": "SEX", "value": [1, "a", true]});
    assert_eq!(
        print_value(&list, &d),
        "categorical_covariate_equals(SEX, [1, a, true])"
    );

    let keyed = json!({"op": "omega", "row": "E1", "col": "E2", "form": null});
    assert_eq!(print_value(&keyed, &d), "omega(row=E1, col=E2)");

    let text_constant = json!({"op": "constant", "value": "x"});
    assert_eq!(print_value(&text_constant, &d), "\"x\"");
}

#[test]
fn a_covariance_cell_of_a_block_declared_by_its_factor_is_refused_by_the_factor() {
    // Loaded and written back, a factor-declared block carries an empty `covariance` beside its
    // `covariance_cholesky`; the refusal names the factor, not a missing cell.
    let error = refused(
        &fixture("validation/positive_definiteness/fixtures/near_singular_omega.factor.model.json"),
        &[TransformOperation::SetCovariance {
            row: "ETA_CL".into(),
            column: "ETA_V".into(),
            value: 0.01,
        }],
    );
    assert!(
        error
            .message
            .contains("is not declared by `covariance`; set its factor with json_patch"),
        "{error}"
    );
}
