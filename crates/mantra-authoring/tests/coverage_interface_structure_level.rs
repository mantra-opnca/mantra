//! The declarations issue #396 gave typed operations: output and input ports, a block's
//! covariance structure, a covariate's imputation and a block's level, with the `output` and
//! `model` rename classes. Each operation writes the grammar's own declaration, refuses by name
//! what the grammar or the model would not hold, and leaves a package it adds to and removes from
//! as it was. The spec text the leaves take reads back what it prints.

use mantra_authoring::spec_text::{
    parse_imputation, parse_level, parse_rule, parse_sharing, parse_structure, parse_trigger,
    print_imputation, print_level, print_sharing, print_structure, print_trigger, structure_flags,
    LevelSpec,
};
use mantra_authoring::{apply_operations, Gate, TransformError, TransformOperation, Transformed};
use mantra_model::{RandomEffectLevel, SeriesImputation, SmoothCurve};
use serde_json::{json, Value};

fn oral() -> Value {
    let path = format!(
        "{}/../../fixtures/one_compartment_oral.model.json",
        env!("CARGO_MANIFEST_DIR")
    );
    serde_json::from_slice(&std::fs::read(path).unwrap()).unwrap()
}

fn run(source: &Value, operations: Vec<Value>) -> Result<Transformed, TransformError> {
    let operations: Vec<TransformOperation> = operations
        .into_iter()
        .map(|op| serde_json::from_value(op).unwrap())
        .collect();
    apply_operations(
        &serde_json::to_vec(source).unwrap(),
        &operations,
        Gate::Load,
    )
}

fn applied(source: &Value, operations: Vec<Value>) -> Value {
    let out = run(source, operations).unwrap_or_else(|e| panic!("{e}"));
    serde_json::from_slice(&out.bytes).unwrap()
}

fn refusal(source: &Value, operations: Vec<Value>) -> String {
    run(source, operations)
        .expect_err("the edit is refused")
        .to_string()
}

/// Whether the document compiles, with the compiler's message where it does not.
fn compiles(document: &Value) -> Result<(), String> {
    mantra_model::load_model_package(&serde_json::to_vec(document).unwrap())
        .map_err(|e| e.to_string())?
        .package
        .compile()
        .map(|_| ())
        .map_err(|e| e.to_string())
}

fn conc() -> Value {
    json!({"kind": "add_output", "id": "CONC", "unit": "mg/L",
           "expression": {"op": "divide",
                          "numerator": {"op": "state", "id": "central"},
                          "denominator": {"op": "individual", "id": "V_i"}}})
}

#[test]
fn an_output_is_declared_observed_and_removed_and_its_refusals_name_the_port() {
    let source = oral();
    let with = applied(&source, vec![conc()]);
    let port = &with["scientific_model"]["interface"]["outputs"][0];
    assert_eq!(port["id"], "CONC");
    assert_eq!(port["unit"], json!({"symbol": "mg/L"}));
    // Added and removed, the package is what it was: no empty interface is left behind.
    let back = applied(&with, vec![json!({"kind": "remove_output", "id": "CONC"})]);
    assert_eq!(back, source);
    assert!(refusal(&with, vec![conc()]).contains("already has a port `CONC`"));
    assert!(refusal(
        &source,
        vec![json!({"kind": "remove_output", "id": "CONC"})]
    )
    .contains("declares no output `CONC`"));
    let mut observed = with.clone();
    observed["scientific_model"]["endpoints"][0]["prediction"] = json!({"output": {"id": "CONC"}});
    compiles(&observed).unwrap();
    assert!(refusal(
        &observed,
        vec![json!({"kind": "remove_output", "id": "CONC"})]
    )
    .contains("endpoint `DV` observes the output `CONC`"));
    // An output and an input share the interface's ids.
    assert!(refusal(
        &with,
        vec![json!({"kind": "add_input", "id": "CONC", "covariate": "WT", "unit": "kg"})]
    )
    .contains("already has a port `CONC`"));
}

#[test]
fn an_input_names_one_covariate_and_is_removed_by_id() {
    let source = oral();
    let input = |id: &str, covariate: &str| json!({"kind": "add_input", "id": id, "covariate": covariate, "unit": "kg"});
    let with = applied(&source, vec![input("WT_IN", "WT")]);
    assert_eq!(
        with["scientific_model"]["interface"]["inputs"][0],
        json!({"id": "WT_IN", "covariate": "WT", "unit": {"symbol": "kg"}})
    );
    assert!(refusal(&with, vec![input("WT_IN", "AGE")]).contains("already has a port `WT_IN`"));
    assert!(refusal(&with, vec![input("WT2", "WT")])
        .contains("the input port `WT_IN` already names the covariate `WT`"));
    let back = applied(&with, vec![json!({"kind": "remove_input", "id": "WT_IN"})]);
    assert_eq!(back, source);
    assert!(refusal(
        &source,
        vec![json!({"kind": "remove_input", "id": "WT_IN"})]
    )
    .contains("declares no input `WT_IN`"));
    // An output left behind keeps the interface.
    let both = applied(&source, vec![conc(), input("WT_IN", "WT")]);
    let kept = applied(&both, vec![json!({"kind": "remove_input", "id": "WT_IN"})]);
    assert_eq!(
        kept["scientific_model"]["interface"]["outputs"][0]["id"],
        "CONC"
    );
    assert!(kept["scientific_model"]["interface"]["inputs"].is_null());
}

fn structure(block: &str, groups: Value) -> Value {
    json!({"kind": "set_block_structure", "block": block,
           "structure": {"kind": "block_diagonal", "blocks": groups}})
}

#[test]
fn a_structure_partitions_the_block_and_a_nonzero_cell_between_groups_is_refused_by_name() {
    let source = oral();
    let with = applied(
        &source,
        vec![structure("IIV", json!([["ETA_CL", "ETA_V"], ["ETA_KA"]]))],
    );
    assert_eq!(
        with["scientific_model"]["random_effects"][0]["structure"],
        json!({"kind": "block_diagonal", "blocks": [["ETA_CL", "ETA_V"], ["ETA_KA"]]})
    );
    compiles(&with).unwrap();
    // `--dense` removes it, leaving the package as it was.
    let dense = applied(
        &with,
        vec![json!({"kind": "set_block_structure", "block": "IIV"})],
    );
    assert_eq!(dense, source);
    for (groups, expected) in [
        (
            json!([["ETA_CL"], ["ETA_V", "ETA_KA"]]),
            "declares covariance between ETA_V and ETA_CL in different block-diagonal groups",
        ),
        (
            json!([["ETA_CL", "ETA_V"]]),
            "do not name its effect ETA_KA",
        ),
        (
            json!([["ETA_CL", "ETA_V"], ["ETA_KA", "ETA_CL"]]),
            "name ETA_CL more than once",
        ),
        (
            json!([["ETA_CL", "ETA_V", "ETA_KA"], []]),
            "declares an empty block-diagonal group",
        ),
        (
            json!([["ETA_CL", "ETA_V", "ETA_KA", "ETA_Q"]]),
            "names ETA_Q, which is not one of its effects",
        ),
    ] {
        let message = refusal(&source, vec![structure("IIV", groups.clone())]);
        assert!(message.contains(expected), "{groups}: {message}");
    }
    assert!(
        refusal(&source, vec![structure("IOV", json!([["ETA_CL"]]))])
            .contains("declares no random-effect block `IOV`")
    );
}

fn rule() -> Value {
    json!({"trigger": {"kind": "dose"}, "sharing": {"mode": "independent"},
           "before_first_boundary": "reject"})
}

fn level(block: &str, level: Value) -> Value {
    json!({"kind": "set_block_level", "block": block, "level": level})
}

#[test]
fn a_level_is_set_and_a_second_occasion_block_or_a_subject_only_declaration_is_refused() {
    let source = oral();
    let add = |effect: &str, block: &str| json!({"kind": "add_random_effect", "effect": effect, "block": block, "variance": 0.04});
    let with = applied(
        &source,
        vec![
            add("KAPPA_CL", "IOV"),
            level("IOV", json!({"occasion": rule()})),
        ],
    );
    assert_eq!(
        with["scientific_model"]["random_effects"][1]["level"],
        json!({"occasion": rule()})
    );
    // Back to subject level, the level is omitted again.
    let subject = applied(&with, vec![level("IOV", json!("subject"))]);
    assert!(subject["scientific_model"]["random_effects"][1]["level"].is_null());
    let two = applied(&with, vec![add("KAPPA_V", "IOV2")]);
    assert!(
        refusal(&two, vec![level("IOV2", json!({"occasion": rule()}))])
            .contains("already declares the occasion-level block `IOV`")
    );
    // The same block may be set again.
    applied(&with, vec![level("IOV", json!({"period": rule()}))]);
    let structured = applied(
        &source,
        vec![structure("IIV", json!([["ETA_CL", "ETA_V"], ["ETA_KA"]]))],
    );
    assert!(refusal(
        &structured,
        vec![level("IIV", json!({"group": {"covariate": "SITE"}}))]
    )
    .contains("declares a covariance structure, which is subject level only"));
    let grouped = applied(
        &with,
        vec![level(
            "IOV",
            json!({"group": {"covariate": "SITE", "parent": "STUDY"}}),
        )],
    );
    assert_eq!(
        grouped["scientific_model"]["random_effects"][1]["level"],
        json!({"group": {"covariate": "SITE", "parent": "STUDY"}})
    );
    assert!(
        refusal(&grouped, vec![structure("IOV", json!([["KAPPA_CL"]]))])
            .contains("is not subject level")
    );
    let mut same = source.clone();
    same["scientific_model"]["random_effects"][0]["same"] =
        json!([{"source": ["ETA_CL"], "replicas": [["ETA_V"]]}]);
    assert!(
        refusal(&same, vec![level("IIV", json!({"occasion": rule()}))])
            .contains("declares `same` groups, which are subject level only")
    );
    assert!(refusal(&source, vec![level("NONE", json!("subject"))])
        .contains("declares no random-effect block `NONE`"));
}

#[test]
fn an_imputation_is_declared_or_replaced_and_step_forward_is_written() {
    let source = oral();
    let imputation = |covariate: &str, value: Value| json!({"kind": "set_covariate_imputation", "covariate": covariate, "imputation": value});
    let with = applied(&source, vec![imputation("WT", json!("step_forward"))]);
    assert_eq!(
        with["scientific_model"]["covariates"],
        json!([{"id": "WT", "imputation": "step_forward"}])
    );
    let replaced = applied(
        &with,
        vec![
            imputation("WT", json!({"smooth": {"curve": "log"}})),
            imputation("CRCL", json!("step_backward")),
        ],
    );
    assert_eq!(
        replaced["scientific_model"]["covariates"],
        json!([{"id": "WT", "imputation": {"smooth": {"curve": "log"}}},
               {"id": "CRCL", "imputation": "step_backward"}])
    );
}

#[test]
fn an_output_and_the_model_are_renamed_where_they_are_read() {
    let mut observed = applied(&oral(), vec![conc()]);
    observed["scientific_model"]["endpoints"][0]["prediction"] = json!({"output": {"id": "CONC"}});
    let rename = |class: &str, from: &str, to: &str| json!({"kind": "rename", "class": class, "from": from, "to": to});
    let renamed = applied(&observed, vec![rename("output", "CONC", "CP")]);
    assert_eq!(
        renamed["scientific_model"]["interface"]["outputs"][0]["id"],
        "CP"
    );
    assert_eq!(
        renamed["scientific_model"]["endpoints"][0]["prediction"],
        json!({"output": {"id": "CP"}})
    );
    compiles(&renamed).unwrap();
    // An output port is a namespace of its own: a parameter's id is free for it, another
    // port's is not.
    let cl = applied(&observed, vec![rename("output", "CONC", "CL")]);
    assert_eq!(
        cl["scientific_model"]["interface"]["outputs"][0]["id"],
        "CL"
    );
    let mut second = observed.clone();
    second["scientific_model"]["interface"]["outputs"]
        .as_array_mut()
        .unwrap()
        .push(json!({"id": "CP", "expression": {"op": "state", "id": "central"}}));
    assert!(refusal(&second, vec![rename("output", "CONC", "CP")])
        .contains("`CP` is already an output port of the model"));
    let model = applied(
        &observed,
        vec![rename("model", "oral-one-compartment", "CL")],
    );
    assert_eq!(model["scientific_model"]["id"], "CL");
    assert!(refusal(&observed, vec![rename("model", "other", "x")])
        .contains("declares no model `other`"));
}

#[test]
fn the_spec_text_reads_back_what_it_prints_and_refuses_by_name() {
    for text in [
        "step_forward",
        "step_backward",
        "smooth:linear",
        "smooth:log",
    ] {
        let imputation = parse_imputation(text).unwrap();
        assert_eq!(print_imputation(&imputation), text);
    }
    assert_eq!(
        parse_imputation("smooth").unwrap(),
        SeriesImputation::Smooth {
            curve: SmoothCurve::Linear
        }
    );
    assert!(parse_imputation("linear")
        .unwrap_err()
        .contains("is no imputation"));
    assert!(parse_imputation("smooth:cubic")
        .unwrap_err()
        .contains("`cubic` is no smooth curve; one of linear, log"));

    for text in [
        "dose",
        "dose:every_nth=2",
        "dose:administration_change",
        "dose:tag_change=FORM",
        "series_occurrence:VISIT",
        "series_change:FORM",
    ] {
        assert_eq!(print_trigger(&parse_trigger(text).unwrap()), text);
    }
    for text in ["dose:every_nth=x", "dose:hourly", "series_change:", "visit"] {
        assert!(parse_trigger(text).is_err(), "{text}");
    }
    for text in [
        "independent",
        "pooled_by_key:series_value=FORM",
        "pooled_by_key:dose_tag=FORM",
        "pooled_by_key:administration",
    ] {
        assert_eq!(print_sharing(&parse_sharing(text).unwrap()), text);
    }
    assert!(parse_sharing("pooled_by_key:route")
        .unwrap_err()
        .contains("is no occasion sharing"));
    assert!(parse_rule(Some("dose"), Some("independent"), None, None)
        .unwrap_err()
        .contains("needs `--before-first-boundary`; nothing is assumed"));
    assert!(
        parse_rule(Some("dose"), Some("independent"), Some("first"), None)
            .unwrap_err()
            .contains("one of reject, own_occasion, join_first")
    );
    let missing = parse_rule(
        Some("series_change:FORM"),
        Some("independent"),
        Some("own_occasion"),
        Some("as_level"),
    )
    .unwrap();
    assert!(missing.missing_value.is_some());

    let groups = vec!["ETA_CL,ETA_V".to_string(), "ETA_KA".to_string()];
    let parsed = parse_structure(&groups).unwrap().unwrap();
    assert_eq!(print_structure(&parsed), groups);
    assert_eq!(
        structure_flags(Some(&parsed)),
        "--group ETA_CL,ETA_V --group ETA_KA"
    );
    assert_eq!(structure_flags(None), "--dense");
    assert!(parse_structure(&[]).unwrap().is_none());
    assert!(parse_structure(&[",".to_string()])
        .unwrap_err()
        .contains("names no effect"));

    let spec = |level: &str| LevelSpec {
        level: level.into(),
        ..LevelSpec::default()
    };
    for level in ["subject", "group:SITE", "group:SITE:STUDY"] {
        let parsed = parse_level(&spec(level)).unwrap();
        assert_eq!(print_level(&parsed).line(), level);
    }
    let occasion = LevelSpec {
        trigger: Some("dose".into()),
        sharing: Some("independent".into()),
        before_first_boundary: Some("reject".into()),
        ..spec("occasion")
    };
    let parsed = parse_level(&occasion).unwrap();
    assert!(matches!(parsed, RandomEffectLevel::Occasion(_)));
    assert_eq!(print_level(&parsed), occasion);
    assert_eq!(
        occasion.line(),
        "occasion --trigger dose --sharing independent --before-first-boundary reject"
    );
    let process = json!({"max_breakpoints": 1,
                         "count_law": {"kind": "fixed", "probabilities": [0.5, 0.5]},
                         "location_law": {"kind": "uniform_over_admissible_cut_sets"},
                         "inadmissible_count": "error"});
    let inferred = LevelSpec {
        process: Some(process.to_string()),
        ..spec("inferred_occasion")
    };
    match parse_level(&inferred) {
        Ok(parsed) => assert_eq!(parse_level(&print_level(&parsed)).unwrap(), parsed),
        Err(e) => panic!("{e}"),
    }
    for (bad, expected) in [
        (spec("inferred_occasion"), "needs `--process`"),
        (
            LevelSpec {
                trigger: Some("dose".into()),
                ..spec("subject")
            },
            "takes no occasion rule",
        ),
        (
            LevelSpec {
                process: Some("{}".into()),
                ..spec("occasion")
            },
            "takes no `--process`",
        ),
        (spec("occasion"), "needs `--trigger`"),
        (spec("group"), "is no level"),
        (spec("site"), "is no level"),
        (
            LevelSpec {
                process: Some("{}".into()),
                ..spec("inferred_occasion")
            },
            "is no inferred occasion process",
        ),
    ] {
        let message = parse_level(&bad).unwrap_err();
        assert!(message.contains(expected), "{bad:?}: {message}");
    }
}

#[test]
fn an_endpoint_observing_an_undeclared_output_is_missing_with_the_leaf_that_declares_it() {
    let mut observed = oral();
    observed["scientific_model"]["endpoints"][0]["prediction"] = json!({"output": {"id": "CONC"}});
    let package: mantra_model::ModelPackage = serde_json::from_value(observed.clone()).unwrap();
    let status = mantra_authoring::package_status(&package);
    assert!(!status.compiles);
    let finding = status
        .missing
        .iter()
        .find(|f| f.code == "undeclared_output")
        .unwrap_or_else(|| panic!("{:?}", status.missing));
    assert_eq!(finding.found, Some(json!("CONC")));
    assert_eq!(
        finding.repair.as_deref(),
        Some("mantra model add-output MODEL CONC --expression EXPRESSION --unit UNIT")
    );
    // Declared, nothing is missing and the model is ready.
    let declared = applied(&observed, vec![conc()]);
    let package: mantra_model::ModelPackage = serde_json::from_value(declared).unwrap();
    let status = mantra_authoring::package_status(&package);
    assert!(status.missing.is_empty(), "{:?}", status.missing);
    assert!(status.ready, "{:?}", status.compile_error);
    // `show` prints the prediction in the form `add-endpoint --prediction` takes.
    let text = mantra_authoring::render::render(&package);
    assert!(text.contains("  DV: PK output=CONC — "), "{text}");
}
