//! Authoring paths the in-file tests leave out: `relate_parameters`'s refusals (a doubled id, a
//! missing or unwanted auxiliary) and its nonnegative auxiliary; `remove_relation` keeping an
//! auxiliary the model still reads; the text rendering of parameter relations; `rename` through a
//! relation's members, auxiliary and block; `add_population_mixture`'s refusals and
//! `remove_population_mixture` over `mixture_condition`, `mixture_class_equals` and a class that
//! overrides a covariance; the expression text's unit, selection, smoothing and anchor fields;
//! and the clock capability words.

use mantra_authoring::expression_text::{parse_value, Declarations};
use mantra_authoring::render::render;
use mantra_authoring::{apply_operations, Gate, TransformError, TransformOperation, Transformed};
use serde_json::{json, Value};

fn oral() -> Value {
    let path = format!(
        "{}/../../fixtures/one_compartment_oral.model.json",
        env!("CARGO_MANIFEST_DIR")
    );
    serde_json::from_slice(&std::fs::read(path).unwrap()).unwrap()
}

fn ops(operations: Vec<Value>) -> Vec<TransformOperation> {
    operations
        .into_iter()
        .map(|op| serde_json::from_value(op).unwrap())
        .collect()
}

fn run(source: &Value, operations: Vec<Value>) -> Result<Transformed, TransformError> {
    apply_operations(
        &serde_json::to_vec(source).unwrap(),
        &ops(operations),
        Gate::Load,
    )
}

fn document(transformed: &Transformed) -> Value {
    serde_json::from_slice(&transformed.bytes).unwrap()
}

fn refusal(source: &Value, operations: Vec<Value>) -> String {
    run(source, operations)
        .expect_err("the edit is refused")
        .to_string()
}

fn parameter<'a>(document: &'a Value, id: &str) -> Option<&'a Value> {
    document["scientific_model"]["parameters"]
        .as_array()
        .unwrap()
        .iter()
        .find(|p| p["id"] == id)
}

fn add_reference() -> Value {
    json!({"kind": "add_parameter", "id": "KA_REF", "value": 0.8, "unit": "1/h",
           "domain": "positive", "role": "structural"})
}

fn relate(kind: &str, auxiliary: Option<&str>, form: Option<&str>) -> Value {
    let mut op = json!({"kind": "relate_parameters", "id": "R", "relation": kind,
                        "dependent": ["Ka"], "source": ["KA_REF"]});
    if let Some(auxiliary) = auxiliary {
        op["auxiliary"] = json!(auxiliary);
    }
    if let Some(form) = form {
        op["form"] = json!(form);
    }
    op
}

/// The oral model with `KA_REF` and `R: Ka gt KA_REF by D (ratio)`.
fn related() -> Value {
    document(
        &run(
            &oral(),
            vec![add_reference(), relate("gt", Some("D"), Some("ratio"))],
        )
        .unwrap(),
    )
}

#[test]
fn a_relation_needs_a_fresh_id_and_exactly_the_auxiliary_its_kind_takes() {
    let message = refusal(&related(), vec![relate("ge", Some("D2"), Some("ratio"))]);
    assert!(
        message.contains("the model already declares parameter relation `R`"),
        "{message}"
    );
    let message = refusal(&oral(), vec![add_reference(), relate("factor", None, None)]);
    assert!(
        message.contains("a factor relation adds a coordinate: name its `auxiliary`"),
        "{message}"
    );
    let message = refusal(
        &oral(),
        vec![add_reference(), relate("same", Some("D"), None)],
    );
    assert!(
        message.contains("a same relation takes no auxiliary (got `D`)"),
        "{message}"
    );
    // `same` without one holds when the dependent equals its source, and is refused otherwise.
    let message = refusal(&oral(), vec![add_reference(), relate("same", None, None)]);
    assert!(
        message.contains("the transferred Ka = 1.2 is not what its transferred source KA_REF"),
        "{message}"
    );
    let mut equal = add_reference();
    equal["value"] = json!(1.2);
    let same = document(&run(&oral(), vec![equal, relate("same", None, None)]).unwrap());
    assert_eq!(parameter(&same, "Ka").unwrap()["value"], json!(1.2));
    assert_eq!(
        same["scientific_model"]["parameter_relations"][0]["kind"],
        "same"
    );
}

#[test]
fn a_non_strict_ordering_on_the_difference_form_derives_a_nonnegative_auxiliary() {
    let le = document(
        &run(
            &oral(),
            vec![add_reference(), relate("ge", Some("D"), Some("difference"))],
        )
        .unwrap(),
    );
    let d = parameter(&le, "D").unwrap();
    assert_eq!(d["domain"], "nonnegative", "{d}");
    // Ka = KA_REF + D: 1.2 = 0.8 + D.
    assert!((d["value"].as_f64().unwrap() - 0.4).abs() < 1e-12, "{d}");
}

#[test]
fn removing_a_relation_keeps_an_auxiliary_the_model_still_reads() {
    // V_i reads D as well: removing R keeps D.
    let mut source = related();
    let individuals = source["scientific_model"]["individual_parameters"]
        .as_array_mut()
        .unwrap();
    let v = individuals.iter_mut().find(|p| p["id"] == "V_i").unwrap();
    let expression = v["expression"].clone();
    v["expression"] = json!({"op": "multiply", "args": [expression, {"op": "fixed", "id": "D"}]});
    let removed =
        document(&run(&source, vec![json!({"kind": "remove_relation", "id": "R"})]).unwrap());
    assert!(parameter(&removed, "D").is_some());
    assert!(removed["scientific_model"]
        .get("parameter_relations")
        .is_none());
    // Without that read it goes with the relation.
    let removed = document(
        &run(
            &related(),
            vec![json!({"kind": "remove_relation", "id": "R"})],
        )
        .unwrap(),
    );
    assert!(parameter(&removed, "D").is_none());
}

#[test]
fn the_text_view_lists_each_relation_with_its_block_auxiliary_and_form() {
    let package: mantra_model::ModelPackage = serde_json::from_value(related()).unwrap();
    let text = render(&package);
    assert!(text.contains("\nparameter relations\n"), "{text}");
    assert!(
        text.contains("  R: [Ka] gt [KA_REF] by D (ratio)\n"),
        "{text}"
    );
    // A relation between a block's effects names its block.
    let mut model = related();
    model["scientific_model"]["parameter_relations"] = json!([
        {"id": "S", "kind": "same", "dependent": ["ETA_V"], "source": ["ETA_CL"], "block": "IIV"}
    ]);
    let package: mantra_model::ModelPackage = serde_json::from_value(model).unwrap();
    let text = render(&package);
    assert!(
        text.contains("  S: [ETA_V] same [ETA_CL] in block IIV\n"),
        "{text}"
    );
    assert!(!text.contains(" by "), "{text}");
}

#[test]
fn a_rename_reaches_a_relation_s_members_auxiliary_and_block() {
    let rename = |class: &str, from: &str, to: &str| json!({"kind": "rename", "class": class, "from": from, "to": to});
    let renamed = document(
        &run(
            &related(),
            vec![
                rename("parameter", "Ka", "KA"),
                rename("parameter", "KA_REF", "KA0"),
                rename("parameter", "D", "DELTA"),
            ],
        )
        .unwrap(),
    );
    let relation = &renamed["scientific_model"]["parameter_relations"][0];
    assert_eq!(relation["dependent"], json!(["KA"]));
    assert_eq!(relation["source"], json!(["KA0"]));
    assert_eq!(relation["auxiliary"], "DELTA");

    // A relation between a block's effects: its members are effects, its block a block.
    let mut model = oral();
    model["scientific_model"]["random_effects"][0]["covariance"] =
        json!([[0.09, 0.0, 0.0], [0.0, 0.09, 0.0], [0.0, 0.0, 0.16]]);
    model["scientific_model"]["parameter_relations"] = json!([
        {"id": "S", "kind": "same", "dependent": ["ETA_V"], "source": ["ETA_CL"], "block": "IIV"}
    ]);
    let renamed = document(
        &run(
            &model,
            vec![
                rename("random_effect", "ETA_V", "ETA_VC"),
                rename("random_effect", "ETA_CL", "ETA_C"),
                rename("block", "IIV", "OMEGA"),
            ],
        )
        .unwrap(),
    );
    let relation = &renamed["scientific_model"]["parameter_relations"][0];
    assert_eq!(relation["dependent"], json!(["ETA_VC"]));
    assert_eq!(relation["source"], json!(["ETA_C"]));
    assert_eq!(relation["block"], "OMEGA");
}

fn mixture(classes: &[&str], weights: &[f64], split: Value) -> Value {
    json!({"kind": "add_population_mixture", "id": "COHORT", "classes": classes,
           "weights": {"kind": "fit", "initial": weights}, "split": split})
}

#[test]
fn a_mixture_is_refused_by_what_is_wrong_with_it() {
    let split_cl = json!([{"parameter": "CL", "values": [2.0, 8.0]}]);
    let cases = [
        (
            mixture(&["SLOW", "FAST"], &[0.2, 0.3, 0.5], split_cl.clone()),
            "3 weights for 2 classes",
        ),
        (
            mixture(&["SLOW", "FAST"], &[0.5, 0.5], json!([])),
            "a mixture splits at least one parameter",
        ),
        (
            json!({"kind": "add_population_mixture", "id": "CL_i", "classes": ["SLOW", "FAST"],
                   "weights": {"kind": "fit", "initial": [0.5, 0.5]}, "split": split_cl}),
            "`CL_i` is already declared in the model",
        ),
        (
            mixture(&["i", "FAST"], &[0.5, 0.5], split_cl.clone()),
            "`CL_i` is already declared in the model",
        ),
    ];
    for (op, needle) in cases {
        let message = refusal(&oral(), vec![op]);
        assert!(message.contains(needle), "expected `{needle}` in {message}");
    }
    // A parameter no expression reads, and one a relation names.
    let message = refusal(
        &oral(),
        vec![
            add_reference(),
            mixture(
                &["SLOW", "FAST"],
                &[0.5, 0.5],
                json!([{"parameter": "KA_REF", "values": [1.0, 2.0]}]),
            ),
        ],
    );
    assert!(
        message.contains("`KA_REF` is read by no expression: splitting it would change nothing"),
        "{message}"
    );
    let message = refusal(
        &related(),
        vec![mixture(
            &["SLOW", "FAST"],
            &[0.5, 0.5],
            json!([{"parameter": "Ka", "values": [1.0, 2.0]}]),
        )],
    );
    assert!(
        message.contains("`Ka` is named by a parameter relation; remove the relation first"),
        "{message}"
    );
}

/// The oral model with CL split over `SLOW`/`FAST`.
fn mixed() -> Value {
    let split = json!([{"parameter": "CL", "values": [2.0, 8.0]}]);
    document(
        &run(
            &oral(),
            vec![mixture(&["SLOW", "FAST"], &[0.4, 0.6], split)],
        )
        .unwrap(),
    )
}

fn set_individual(model: &mut Value, id: &str, expression: Value) {
    let individuals = model["scientific_model"]["individual_parameters"]
        .as_array_mut()
        .unwrap();
    individuals.iter_mut().find(|p| p["id"] == id).unwrap()["expression"] = expression;
}

fn individual(model: &Value, id: &str) -> Value {
    model["scientific_model"]["individual_parameters"]
        .as_array()
        .unwrap()
        .iter()
        .find(|p| p["id"] == id)
        .unwrap()["expression"]
        .clone()
}

fn remove_keeping(keep: &str) -> Value {
    json!({"kind": "remove_population_mixture", "keep": keep})
}

#[test]
fn removing_a_mixture_resolves_conditions_and_leaves_class_indicators_for_the_compiler() {
    let mut model = mixed();
    let condition = |field: &str| {
        json!({"op": "mixture_condition", "mixture": "COHORT", field: "SLOW",
               "then": {"op": "fixed", "id": "V"}, "otherwise": {"op": "constant", "value": 7.0}})
    };
    set_individual(&mut model, "V_i", condition("not_equal_to"));
    let indicator = json!({"op": "mixture_class_equals", "mixture": "COHORT", "class": "FAST"});
    set_individual(&mut model, "Ka_i", indicator.clone());
    // Keeping SLOW: `not_equal_to SLOW` takes its otherwise branch; keeping FAST, its then.
    let slow = document(&run(&model, vec![remove_keeping("SLOW")]).unwrap());
    assert_eq!(
        individual(&slow, "V_i"),
        json!({"op": "constant", "value": 7.0})
    );
    assert_eq!(individual(&slow, "Ka_i"), indicator);
    let fast = document(&run(&model, vec![remove_keeping("FAST")]).unwrap());
    assert_eq!(individual(&fast, "V_i"), json!({"op": "fixed", "id": "V"}));

    // A condition naming both, or neither, is refused.
    let mut both = condition("equal_to");
    both["not_equal_to"] = json!("FAST");
    let mut neither = condition("equal_to");
    neither.as_object_mut().unwrap().remove("equal_to");
    for bad in [both, neither] {
        let mut model = mixed();
        set_individual(&mut model, "V_i", bad);
        let message = refusal(&model, vec![remove_keeping("SLOW")]);
        assert!(
            message.contains("a mixture_condition names exactly one of equal_to, not_equal_to"),
            "{message}"
        );
    }
}

#[test]
fn removing_a_mixture_refuses_a_covariance_override_and_a_related_dropped_class() {
    let mut model = mixed();
    model["scientific_model"]["population_mixture"]["classes"][0]
        ["random_effect_covariance_overrides"] = json!({
        "IIV": [[0.04, 0.0, 0.0], [0.0, 0.09, 0.0], [0.0, 0.0, 0.16]]
    });
    let message = refusal(&model, vec![remove_keeping("SLOW")]);
    assert!(
        message.contains("class `SLOW` overrides a block's covariance"),
        "{message}"
    );

    // CL_FAST, read only by the class dropped, is named by a relation.
    let message = refusal(
        &mixed(),
        vec![
            json!({"kind": "relate_parameters", "id": "R", "relation": "gt",
                   "dependent": ["CL_FAST"], "source": ["CL_SLOW"], "auxiliary": "D",
                   "form": "ratio"}),
            remove_keeping("SLOW"),
        ],
    );
    assert!(
        message
            .contains("`CL_FAST` is read only by another class and named by a parameter relation"),
        "{message}"
    );
}

fn text(source: &str) -> Result<Value, String> {
    parse_value(source, &Declarations::of_value(&json!({}))).map_err(|e| e.to_string())
}

#[test]
fn a_unit_or_a_selection_is_a_word_or_a_number_never_a_list() {
    assert_eq!(
        text("time(1)").unwrap(),
        json!({"op": "time", "unit": {"symbol": "1"}})
    );
    let error = text("time([h])").unwrap_err();
    assert!(
        error.contains("expected a unit symbol, such as h or \"1/h\""),
        "{error}"
    );
    let error = text("time_since(dose(basis=record), select=[1], side=after, unit=h)").unwrap_err();
    assert!(
        error.contains("expected a selection: last, first, next"),
        "{error}"
    );
}

#[test]
fn a_smoothing_window_is_keyed_and_its_unit_may_be_a_number() {
    let select = |smoothing: &str| {
        text(&format!(
            "select(cmp=ge, lhs=time(h), rhs=2.0, then=1.0, otherwise=0.0, smoothing={smoothing})"
        ))
    };
    assert_eq!(
        select("window(width=0.5, unit=1)").unwrap()["smoothing"],
        json!({"width": 0.5, "unit": {"symbol": "1"}})
    );
    let error = select("box(width=0.5, unit=h)").unwrap_err();
    assert!(
        error.contains("expected a smoothing window such as window(width=2, unit=h), found `box`"),
        "{error}"
    );
    let error = select("window(0.5)").unwrap_err();
    assert!(
        error.contains("a smoothing window's fields are keyed (`width=2`), found `0.5`"),
        "{error}"
    );
}

#[test]
fn an_anchor_is_a_word_with_keyed_fields_or_empty_parentheses() {
    let clock = |anchor: &str| {
        text(&format!(
            "time_since({anchor}, select=last, side=after, unit=h)"
        ))
    };
    assert_eq!(
        clock("state_start()").unwrap()["anchor"],
        json!({"kind": "state_start"})
    );
    let error = clock("2").unwrap_err();
    assert!(
        error.contains("expected an anchor such as dose(basis=record), found `2`"),
        "{error}"
    );
    let error = clock("dose(2)").unwrap_err();
    assert!(
        error.contains("an anchor's fields are keyed (`basis=record`), found `2`"),
        "{error}"
    );
}

#[test]
fn each_clock_a_model_reads_is_a_capability_word() {
    let h = json!({"symbol": "h"});
    let clocks = [
        (
            json!({"op": "nominal_time", "unit": h}),
            "clock.nominal_time",
        ),
        (
            json!({"op": "regimen_cycle_time", "series": "MAINT", "unit": h}),
            "clock.regimen_cycle",
        ),
        (
            json!({"op": "calendar", "projection": "time_of_day", "unit": h}),
            "clock.calendar",
        ),
        (
            json!({"op": "phase", "clock": {"op": "time", "unit": h}, "period": 24.0,
                   "origin": 6.5, "range": "radians"}),
            "clock.phase",
        ),
    ];
    for (clock, word) in clocks {
        let mut model = oral();
        let cl = individual(&model, "CL_i");
        set_individual(
            &mut model,
            "CL_i",
            json!({"op": "add", "args": [cl, clock]}),
        );
        let package: mantra_model::ModelPackage = serde_json::from_value(model).unwrap();
        let words = mantra_authoring::capabilities::derived_capability_requirements(&package);
        assert!(words.iter().any(|w| w == word), "{word} not in {words:?}");
        let others = [
            "clock.nominal_time",
            "clock.regimen_cycle",
            "clock.calendar",
            "clock.phase",
        ];
        for other in others.iter().filter(|o| **o != word) {
            assert!(!words.iter().any(|w| w == other), "{other} in {words:?}");
        }
    }
}

#[test]
fn an_effect_added_to_an_empty_block_is_its_whole_covariance() {
    let mut model = oral();
    model["scientific_model"]["random_effects"]
        .as_array_mut()
        .unwrap()
        .push(json!({"id": "EMPTY", "effects": [], "covariance": []}));
    let added = document(
        &run(
            &model,
            vec![
                json!({"kind": "add_random_effect", "effect": "ETA_X", "block": "EMPTY",
                        "variance": 0.25}),
            ],
        )
        .unwrap(),
    );
    let block = &added["scientific_model"]["random_effects"][1];
    assert_eq!(block["effects"], json!(["ETA_X"]));
    assert_eq!(block["covariance"], json!([[0.25]]));
}

#[test]
fn a_replica_of_a_same_group_is_not_removed_alone() {
    let mut model = oral();
    let block = &mut model["scientific_model"]["random_effects"][0];
    block["covariance"] = json!([[0.09, 0.0, 0.0], [0.0, 0.09, 0.0], [0.0, 0.0, 0.16]]);
    block["same"] = json!([{"source": ["ETA_CL"], "replicas": [["ETA_V"]]}]);
    let message = refusal(
        &model,
        vec![json!({"kind": "remove_random_effect", "effect": "ETA_V"})],
    );
    assert!(
        message.contains("`ETA_V` is in a `same` group of block `IIV`"),
        "{message}"
    );
    // An effect outside the group goes.
    let removed = document(
        &run(
            &model,
            vec![json!({"kind": "remove_random_effect", "effect": "ETA_KA"})],
        )
        .unwrap(),
    );
    assert_eq!(
        removed["scientific_model"]["random_effects"][0]["effects"],
        json!(["ETA_CL", "ETA_V"])
    );
}

#[test]
fn a_rename_of_a_block_reaches_a_mixture_class_s_covariance_override() {
    let mut model = mixed();
    model["scientific_model"]["population_mixture"]["classes"][1]
        ["random_effect_covariance_overrides"] = json!({
        "IIV": [[0.04, 0.0, 0.0], [0.0, 0.09, 0.0], [0.0, 0.0, 0.16]]
    });
    let renamed = document(
        &run(
            &model,
            vec![json!({"kind": "rename", "class": "block", "from": "IIV", "to": "OMEGA"})],
        )
        .unwrap(),
    );
    let class = &renamed["scientific_model"]["population_mixture"]["classes"][1];
    assert!(
        class["random_effect_covariance_overrides"]["OMEGA"].is_array(),
        "{class}"
    );
    assert!(class["random_effect_covariance_overrides"]
        .get("IIV")
        .is_none());
}

#[test]
fn under_the_compile_gate_a_result_that_does_not_compile_is_refused() {
    let error = apply_operations(
        &serde_json::to_vec(&oral()).unwrap(),
        &ops(vec![
            json!({"kind": "add_random_effect", "effect": "ETA_X", "block": "IIV2",
                         "variance": 0.25}),
        ]),
        Gate::Compile,
    )
    .unwrap_err();
    assert_eq!(error.operation, None);
    assert!(
        error
            .message
            .starts_with("the transformed package does not "),
        "{error}"
    );
    eprintln!("{error}");
}

#[test]
fn each_route_a_component_accepts_is_a_capability_word() {
    let path = format!(
        "{}/../../fixtures/one_compartment_multi_route.model.json",
        env!("CARGO_MANIFEST_DIR")
    );
    let package = mantra_model::load_model_package(&std::fs::read(path).unwrap())
        .unwrap()
        .package;
    let words = mantra_authoring::capabilities::derived_capability_requirements(&package);
    for word in ["pk.one_compartment", "route.iv", "route.extravascular"] {
        assert!(words.iter().any(|w| w == word), "{word} not in {words:?}");
    }
    // The single-route fixture declares one route by its `administration`, not this map.
    let package: mantra_model::ModelPackage = serde_json::from_value(oral()).unwrap();
    let words = mantra_authoring::capabilities::derived_capability_requirements(&package);
    assert!(!words.iter().any(|w| w == "route.iv"), "{words:?}");
}
