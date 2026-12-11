//! A contract the builder has never seen (issue #384): a test-only type, registered in a catalog of
//! its own with its schema, its deserializer and one rule of its owner. With no new command and no
//! code of the builder's written for it, it is listed, explained, built by typed operations and
//! checked layer by layer; its owner's rule runs as the standalone layer.

use mantra_document::catalog::{Catalog, Context, Entry, IdentifiedBy, Role, Typed};
use mantra_document::check::{check_value, sha256_hex, CheckReport, LayerName, LayerState};
use mantra_document::draft::{Draft, Literal, Operation};
use mantra_document::status::status;
use mantra_document::view::{schema_view, ViewOptions};
use mantra_document::{Diagnostic, Layer};
use schemars::JsonSchema;
use serde::Deserialize;
use serde_json::{json, Number, Value};
use std::collections::BTreeMap;

const ID: &str = "test.dosing/v1";

/// A dosing plan: a test-only contract.
#[derive(Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
#[allow(dead_code)]
struct Dosing {
    schema_version: String,
    /// What the plan is called.
    label: String,
    /// Each dose's amount, in mg.
    doses: Vec<f64>,
    /// Hours between doses.
    interval_h: f64,
    /// How each dose is given.
    route: Route,
}

/// How a dose is given.
#[derive(Deserialize, JsonSchema)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
#[allow(dead_code)]
enum Route {
    /// By mouth.
    Oral {
        /// The fraction absorbed.
        bioavailability: f64,
    },
    /// A constant-rate infusion.
    Infusion {
        /// Hours each infusion runs.
        duration_h: f64,
    },
}

fn entry() -> Entry {
    let mut schema = serde_json::to_value(schemars::schema_for!(Dosing)).unwrap();
    schema["$id"] = json!(ID);
    schema["title"] = json!("Test dosing plan");
    schema["properties"]["schema_version"] = json!({"const": ID});
    let mut entry = Entry::new("test-dosing", Role::Input, "Dosing", schema);
    entry.deserialize = Some(Box::new(|value: &Value| {
        serde_json::from_value::<Dosing>(value.clone())
            .map(|_| Typed::default())
            .map_err(|e| e.to_string())
    }));
    // The owner's rule: an infusion ends before the next dose starts.
    entry.owner.standalone = Some(Box::new(|value: &Value| {
        let interval = value["interval_h"].as_f64().unwrap_or(f64::INFINITY);
        match value["route"]["duration_h"].as_f64() {
            Some(duration) if duration >= interval => vec![Diagnostic::error(
                "infusion_overlaps",
                Layer::Standalone,
                "/route/duration_h",
                format!(
                    "an infusion of {duration} h does not end before the next dose, {interval} h on"
                ),
            )],
            _ => Vec::new(),
        }
    }));
    entry
}

fn set(path: &str, value: Literal) -> Operation {
    Operation::Set {
        path: path.into(),
        value,
    }
}

fn state(report: &CheckReport, name: LayerName) -> LayerState {
    report.layer(name).state
}

#[test]
fn a_registered_type_is_listed_explained_built_and_checked_with_no_new_code() {
    let catalog = Catalog::new(vec![entry()]).unwrap();
    let entry = catalog.require("test-dosing").unwrap();
    let graph = entry.graph();

    // Listed, with its owner's layers and every field described (a fixed version describes
    // itself; the doc comments are the rest).
    let listing = catalog.listing(|_| true);
    let listed = &listing.entries[0];
    assert_eq!(listed.key, "test-dosing");
    assert!(listed.layers.typed && listed.layers.standalone && !listed.layers.context);
    assert_eq!(listed.described_fields, listed.fields);

    // Explained: the union is shown by its tag's values.
    let choices = BTreeMap::new();
    let view = schema_view(
        entry,
        &ViewOptions {
            at: "/route",
            depth: 1,
            choices: &choices,
        },
    )
    .unwrap();
    let shown = serde_json::to_value(&view).unwrap();
    let labels: Vec<&str> = shown["node"]["alternatives"]["options"]
        .as_array()
        .unwrap()
        .iter()
        .map(|o| o["label"].as_str().unwrap())
        .collect();
    assert_eq!(labels, ["oral", "infusion"]);

    // Built by typed operations.
    let (mut draft, _) = Draft::new(&entry.key, &entry.schema_id, graph);
    let apply = |draft: &mut Draft, operation| draft.apply(graph, operation).unwrap();
    apply(&mut draft, set("/label", Literal::String("q12h".into())));
    for amount in [100.0, 50.0] {
        apply(
            &mut draft,
            Operation::Insert {
                path: "/doses/-".into(),
                value: Literal::Number(amount),
            },
        );
    }
    apply(
        &mut draft,
        set("/interval_h", Literal::Integer(Number::from(2))),
    );
    apply(
        &mut draft,
        Operation::Choose {
            path: "/route".into(),
            alternative: "infusion".into(),
            discarded: Vec::new(),
        },
    );
    apply(&mut draft, set("/route/duration_h", Literal::Number(2.0)));
    assert_eq!(
        draft.instance,
        json!({"schema_version": ID, "label": "q12h", "doses": [100.0, 50.0], "interval_h": 2.0,
               "route": {"kind": "infusion", "duration_h": 2.0}})
    );

    // Checked: schema-valid and typed, but the owner's rule fails, so it is not complete.
    let check = |value: &Value| {
        check_value(
            entry,
            value,
            IdentifiedBy::Requested,
            sha256_hex(value.to_string().as_bytes()),
            Vec::new(),
            &Context::default(),
        )
    };
    let report = check(&draft.instance);
    assert_eq!(state(&report, LayerName::ParseSchema), LayerState::Passed);
    assert_eq!(state(&report, LayerName::TypedVersion), LayerState::Passed);
    assert_eq!(state(&report, LayerName::Standalone), LayerState::Failed);
    assert_eq!(report.errors()[0].instance_pointer, "/route/duration_h");
    assert!(!report.gate());
    assert!(!status(entry, &draft, &Context::default(), "DRAFT").complete);

    apply(
        &mut draft,
        set("/interval_h", Literal::Integer(Number::from(12))),
    );
    let report = check(&draft.instance);
    assert_eq!(state(&report, LayerName::Standalone), LayerState::Passed);
    assert!(report.gate());
    assert!(status(entry, &draft, &Context::default(), "DRAFT").complete);

    // A wrong kind is refused at its pointer, and the draft is unchanged.
    let before = draft.instance.clone();
    let refused = draft
        .apply(graph, set("/interval_h", Literal::String("12".into())))
        .unwrap_err();
    assert_eq!(refused[0].instance_pointer, "/interval_h");
    assert_eq!(draft.instance, before);
}
