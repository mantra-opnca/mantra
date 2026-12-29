//! Issue #317: a composition's `processed` node is one summary metric of a child's output over a
//! declared finite window, flattened into a processed value of the composite model. These hold
//! the grammar's versions, what flattening writes and records, nested flattening, and the
//! refusals that need no subject.

use std::collections::BTreeMap;

use mantra_model::composition::document::ModelComposition;
use mantra_model::composition::flatten::flatten;
use mantra_model::{load_model_package, Expression, ModelPackage};
use serde_json::{json, Value};

fn root(path: &str) -> String {
    format!("{}/../../{path}", env!("CARGO_MANIFEST_DIR"))
}

fn read(path: &str) -> Value {
    serde_json::from_slice(&std::fs::read(root(path)).unwrap()).unwrap()
}

fn package(value: &Value) -> ModelPackage {
    load_model_package(&serde_json::to_vec(value).unwrap())
        .unwrap()
        .package
}

fn children() -> BTreeMap<String, Value> {
    BTreeMap::from([
        (
            "pk".to_string(),
            read("validation/model_composition/fixtures/pk_oral_concentration.model.json"),
        ),
        (
            "tox".to_string(),
            read("validation/model_composition/fixtures/cumulative_exposure.model.json"),
        ),
    ])
}

fn auc_first_24(before: Value) -> Value {
    json!({
        "kind": "processed",
        "id": "AUC24",
        "from": {"child": "pk", "port": "CP"},
        "metric": {"kind": "integral"},
        "window": {
            "kind": "anchored",
            "anchor": {"kind": "dose", "basis": "administration"},
            "select": "first",
            "start_offset": 0.0,
            "end_offset": 24.0,
            "start_side": "after",
            "end_side": "before"
        },
        "availability": {"kind": "after_window", "before": before},
        "unit": {"symbol": "mg.h/L"}
    })
}

fn document(children: &BTreeMap<String, Value>, node: Value) -> Value {
    let pinned = |namespace: &str| {
        json!({
            "namespace": namespace,
            "semantic_hash": package(&children[namespace]).semantic_hash().unwrap()
        })
    };
    json!({
        "schema_version": "mantra.model-composition/v1alpha2",
        "id": "auc-window",
        "children": [pinned("pk"), pinned("tox")],
        "processing": [node],
        "links": [{"from": {"child": "processing", "port": "AUC24"},
                   "to": {"child": "tox", "port": "AUC_IN"}}],
        "dosing": {"child": "pk"}
    })
}

fn run(
    document: &Value,
    children: &BTreeMap<String, Value>,
) -> mantra_types::Result<mantra_model::composition::flatten::FlattenedComposition> {
    let document: ModelComposition = serde_json::from_value(document.clone())
        .map_err(|e| mantra_types::MantraError::Validation(e.to_string()))?;
    let packages = children
        .iter()
        .map(|(namespace, value)| (namespace.clone(), package(value)))
        .collect();
    flatten(&document, &packages)
}

fn error(document: &Value, children: &BTreeMap<String, Value>) -> String {
    run(document, children).err().unwrap().to_string()
}

#[test]
fn a_processed_node_flattens_to_a_processed_value_the_consumer_reads() {
    let children = children();
    let flattened = run(
        &document(
            &children,
            auc_first_24(json!({"kind": "value", "value": 0.0})),
        ),
        &children,
    )
    .unwrap();
    let model = &flattened.package.scientific_model;
    assert_eq!(model.processed_values.len(), 1);
    let value = &model.processed_values[0];
    assert_eq!(value.id.0, "processing.AUC24");
    assert_eq!(value.source.label.as_deref(), Some("pk.CP"));
    assert_eq!(value.source.unit.symbol, "mg/L");
    // No state was added: a processed value is not the cumulative integral.
    let mantra_model::StructuralComponent::GenericOde { compartments, .. } = &model.components[0]
    else {
        panic!("a composite is a generic_ode");
    };
    assert!(compartments.iter().all(|c| !c.0.starts_with("processing")));
    // The consumer reads it behind its availability, the declared constant before.
    let json = serde_json::to_string(model).unwrap();
    assert!(json.contains(r#""op":"has_processed""#), "{json}");
    let record = &flattened.record.processing[0];
    assert_eq!(record.kind, "processed");
    assert_eq!(record.consumers[0].child, "tox");
    assert!(record.meaning.contains("integral of pk.CP over its window"));
    assert!(flattened.record.disconnected.is_empty());
    // The flattened package compiles with the value in its plan.
    let plan = flattened.package.compile().unwrap();
    assert_eq!(plan.processed.len(), 1);
    assert!(plan.processed[0].implied_time.is_some());
}

#[test]
fn a_refused_pre_window_read_in_the_consumer_dynamics_does_not_compile() {
    // The toxicity child reads its input in its right-hand side from the state start, where an
    // AUC over the first 24 h has no value: without a declared value before, that is refused.
    let children = children();
    let message = error(
        &document(&children, auc_first_24(json!({"kind": "refused"}))),
        &children,
    );
    assert!(message.contains("does not compile"), "{message}");
    assert!(
        message.contains(
            "processed value processing.AUC24 is read inside generic_ode dynamics without a guard"
        ),
        "{message}"
    );
}

#[test]
fn versions_keep_their_own_processing_kinds() {
    let children = children();
    let mut legacy = document(
        &children,
        auc_first_24(json!({"kind": "value", "value": 0.0})),
    );
    legacy["schema_version"] = json!("mantra.model-composition/v1alpha1");
    assert!(error(&legacy, &children)
        .contains("`processed`, which mantra.model-composition/v1alpha1 does not have"));
    let integral = json!({"kind": "integral", "id": "AUC24",
                          "from": {"child": "pk", "port": "CP"}, "unit": {"symbol": "mg.h/L"}});
    let current = document(&children, integral);
    let message = error(&current, &children);
    assert!(message.contains("cumulative `integral`"), "{message}");
    assert!(message.contains("declare a `processed` node"), "{message}");
}

#[test]
fn the_v1alpha1_auc_composition_flattens_to_its_committed_package() {
    let document = read("validation/model_composition/fixtures/auc_driven.composition.json");
    let children: BTreeMap<String, Value> = document["children"]
        .as_array()
        .unwrap()
        .iter()
        .map(|c| {
            (
                c["namespace"].as_str().unwrap().to_string(),
                read(c["source"].as_str().unwrap()),
            )
        })
        .collect();
    let flattened = run(&document, &children).unwrap();
    let committed = package(&read(
        "validation/model_composition/flattened/auc_driven.model.json",
    ));
    assert_eq!(
        flattened.package.semantic_hash().unwrap(),
        committed.semantic_hash().unwrap()
    );
}

#[test]
fn declarations_are_refused_by_name() {
    let children = children();
    type Mutation = Box<dyn Fn(&mut Value)>;
    let cases: Vec<(Mutation, &str)> = vec![
        (
            Box::new(|n| n["unit"] = json!({"symbol": "mg/L"})),
            "the source's unit times a time",
        ),
        (
            Box::new(|n| n["window"]["end_offset"] = json!(-1.0)),
            "empty or reversed",
        ),
        (
            Box::new(|n| n["window"]["select"] = json!("next")),
            "`next` reads a later anchor",
        ),
        (
            Box::new(|n| n["window"]["anchor"] = json!({"kind": "previous_record"})),
            "has a value only at a record",
        ),
        (
            Box::new(|n| n["window"]["anchor"] = json!({"kind": "event", "endpoint": "DV"})),
            "only a time_to_event endpoint's own hazard reads its events",
        ),
        (
            Box::new(|n| {
                n["metric"] = json!({"kind": "condition_at_time",
            "condition": {"comparison": "greater_than", "threshold": 1.0}, "time": 1.0})
            }),
            "an indicator",
        ),
        (
            Box::new(|n| {
                n["metric"] = json!({"kind": "probability_of_condition",
            "condition": {"comparison": "greater_than", "threshold": 1.0}, "time": 1.0})
            }),
            "observation distribution",
        ),
        (
            Box::new(|n| n["source"] = json!("observed_outcome")),
            "different estimand",
        ),
        (
            Box::new(|n| n["metric"] = json!({"kind": "maximum"})),
            "in the source's unit",
        ),
    ];
    for (mutate, expected) in cases {
        let mut node = auc_first_24(json!({"kind": "value", "value": 0.0}));
        mutate(&mut node);
        let message = error(&document(&children, node), &children);
        assert!(message.contains(expected), "{expected}: {message}");
    }
    let mut twice = document(
        &children,
        auc_first_24(json!({"kind": "value", "value": 0.0})),
    );
    let node = twice["processing"][0].clone();
    twice["processing"].as_array_mut().unwrap().push(node);
    assert!(error(&twice, &children).contains("processing node AUC24 more than once"));
}

#[test]
fn a_reference_value_whose_source_depends_on_a_processed_value_is_a_cycle() {
    // Autoinduction: clearance follows the enzyme. A reference Cmax of the concentration drives
    // the enzyme; the reference is solved before the subject's trajectory, but its own source
    // depends on the enzyme, which reads the reference: a cycle.
    let children = BTreeMap::from([
        (
            "pk".to_string(),
            read("validation/model_composition/fixtures/pk_autoinduction.model.json"),
        ),
        (
            "enz".to_string(),
            read("validation/model_composition/fixtures/enzyme_turnover.model.json"),
        ),
    ]);
    let pinned = |namespace: &str| {
        json!({"namespace": namespace,
               "semantic_hash": package(&children[namespace]).semantic_hash().unwrap()})
    };
    let node = json!({
        "kind": "processed", "id": "CMAX", "from": {"child": "pk", "port": "CP"},
        "metric": {"kind": "maximum"},
        "window": {"kind": "literal", "start": 0.0, "end": 24.0,
                   "start_side": "after", "end_side": "before"},
        "availability": {"kind": "reference", "regimen": {
            "cycle": [{"kind": "declared", "offset": 0.0, "administration": "iv", "amount": 100.0}],
            "period": 24.0, "burn_in": {"kind": "fixed_cycles", "count": 1}}},
        "unit": {"symbol": "mg/L"}
    });
    let mut doc = json!({
        "schema_version": "mantra.model-composition/v1alpha2", "id": "cycle",
        "children": [pinned("pk"), pinned("enz")],
        "processing": [node],
        "links": [{"from": {"child": "processing", "port": "CMAX"}, "to": {"child": "enz", "port": "CP_IN"}}],
        "dosing": {"child": "pk"}
    });
    // Without the feedback link the reference is well founded.
    let flattened = run(&doc, &children).unwrap();
    assert_eq!(flattened.package.compile().unwrap().processed.len(), 1);
    doc["links"].as_array_mut().unwrap().push(json!(
        {"from": {"child": "enz", "port": "ENZYME"}, "to": {"child": "pk", "port": "ENZ_IN"}}));
    let message = error(&doc, &children);
    assert!(message.contains("dependency cycle"), "{message}");
    assert!(message.contains("processing.CMAX"), "{message}");
}

#[test]
fn a_flattened_package_with_a_processed_value_composes_again_under_its_namespace() {
    let children = children();
    let inner = run(
        &document(
            &children,
            auc_first_24(json!({"kind": "value", "value": 0.0})),
        ),
        &children,
    )
    .unwrap()
    .package;
    let inner_value = serde_json::to_value(&inner).unwrap();
    let outer = json!({
        "schema_version": "mantra.model-composition/v1alpha2",
        "id": "outer",
        "children": [{"namespace": "inner", "semantic_hash": inner.semantic_hash().unwrap()}],
    });
    let outer_children = BTreeMap::from([("inner".to_string(), inner_value)]);
    let flattened = run(&outer, &outer_children).unwrap();
    let model = &flattened.package.scientific_model;
    assert_eq!(model.processed_values.len(), 1);
    let value = &model.processed_values[0];
    assert_eq!(value.id.0, "inner.processing.AUC24");
    assert_eq!(value.source.label.as_deref(), Some("inner.pk.CP"));
    let json = serde_json::to_string(&value.source.expression).unwrap();
    assert!(json.contains("inner.pk.central"), "{json}");
    // Every read was renamed with it.
    let reads = serde_json::to_string(&model.components).unwrap();
    assert!(
        reads.contains(r#""id":"inner.processing.AUC24""#),
        "{reads}"
    );
    assert!(!reads.contains(r#""id":"processing.AUC24""#));
    assert!(matches!(
        model
            .interface
            .as_ref()
            .unwrap()
            .outputs
            .iter()
            .find(|o| o.id.0 == "inner.processing.AUC24")
            .map(|o| &o.expression),
        Some(Expression::Processed { .. })
    ));
    flattened.package.compile().unwrap();
}
