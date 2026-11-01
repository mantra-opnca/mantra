//! Issue #34: the composition document's own checks, made before any child is read. Each rule
//! is held by the message it refuses with, so a rule that moved or went missing fails here.

use mantra_model::composition::document::{ModelComposition, PROCESSING_NAMESPACE};
use serde_json::{json, Value};

fn base() -> Value {
    json!({
        "schema_version": "mantra.model-composition/v1alpha1",
        "id": "combined",
        "children": [
            {"namespace": "pk", "semantic_hash": "aa"},
            {"namespace": "pd", "semantic_hash": "bb", "source": "pd.model.json"}
        ],
        "links": [
            {"from": {"child": "pk", "port": "CP"}, "to": {"child": "pd", "port": "CP_IN"}}
        ],
        "shared_parameters": [
            {"id": "K", "value": 0.4, "members": [
                {"child": "pk", "parameter": "KA"}, {"child": "pd", "parameter": "KE0"}]}
        ],
        "joint_blocks": [{"children": ["pk", "pd"]}],
        "dosing": {"child": "pk"},
        "processing": [
            {"kind": "integral", "id": "AUC", "from": {"child": "pk", "port": "CP"},
             "unit": {"symbol": "h.mg/L"}}
        ]
    })
}

fn parse(value: &Value) -> ModelComposition {
    serde_json::from_value(value.clone()).expect("the document shape is valid")
}

fn rejection(value: &Value) -> String {
    parse(value)
        .validate()
        .expect_err("the document must be refused")
        .to_string()
}

#[test]
fn a_well_formed_composition_validates() {
    parse(&base()).validate().unwrap();
}

#[test]
fn another_schema_version_is_refused_by_name() {
    let mut document = base();
    document["schema_version"] = json!("mantra.model-composition/v0");
    let message = rejection(&document);
    assert!(
        message.contains("unsupported model-composition schema mantra.model-composition/v0")
            && message.contains("expected mantra.model-composition/v1alpha2")
            && message.contains("mantra.model-composition/v1alpha1, read with its own meaning"),
        "{message}"
    );
}

#[test]
fn a_composition_needs_a_child() {
    let mut document = base();
    document["children"] = json!([]);
    assert!(rejection(&document).contains("a composition needs at least one child"));
}

#[test]
fn a_namespace_is_a_nonempty_run_of_letters_digits_underscore_and_hyphen() {
    for bad in ["", "a.b", "a b", "pk/1"] {
        let mut document = base();
        document["children"][0]["namespace"] = json!(bad);
        let message = rejection(&document);
        assert!(
            message.contains(&format!(
                "child namespace `{bad}` must be a non-empty run of letters"
            )),
            "{bad}: {message}"
        );
    }
    let mut document = base();
    document["children"][0]["namespace"] = json!("pk_1-b");
    document["links"] = json!([]);
    document["shared_parameters"] = json!([]);
    document["joint_blocks"] = json!([]);
    document["dosing"] = json!(null);
    document["processing"] = json!([]);
    // The renamed child leaves `pk` undeclared only for the references removed above.
    parse(&document).validate().unwrap();
}

#[test]
fn the_processing_namespace_is_reserved_and_a_namespace_is_named_once() {
    let mut document = base();
    document["children"][0]["namespace"] = json!(PROCESSING_NAMESPACE);
    let message = rejection(&document);
    assert!(
        message.contains("child namespace `processing` is reserved for processing nodes"),
        "{message}"
    );
    let mut document = base();
    document["children"][1]["namespace"] = json!("pk");
    let message = rejection(&document);
    assert!(
        message.contains("the composition names child namespace `pk` more than once"),
        "{message}"
    );
}

#[test]
fn a_link_names_declared_children_or_declared_processing_nodes() {
    let mut document = base();
    document["links"][0]["from"]["child"] = json!("ghost");
    assert!(rejection(&document)
        .contains("a link names child `ghost`, which the composition does not declare"));

    let mut document = base();
    document["links"][0]["to"]["child"] = json!("ghost");
    assert!(rejection(&document)
        .contains("a link names child `ghost`, which the composition does not declare"));

    // A processing node is read through the reserved namespace, and only if it is declared.
    let mut document = base();
    document["links"][0]["from"] = json!({"child": "processing", "port": "AUC"});
    parse(&document).validate().unwrap();
    document["links"][0]["from"]["port"] = json!("AUC9");
    assert!(rejection(&document)
        .contains("a link reads processing node AUC9, which the composition does not declare"));
}

#[test]
fn a_link_scale_is_a_finite_nonzero_factor() {
    for (value, shown) in [(0.0, "0"), (f64::INFINITY, "inf")] {
        // JSON has no infinity, so the scale is built directly.
        let mut composition = parse(&base());
        composition.links[0].scale = Some(mantra_model::composition::document::LinkScale {
            value,
            unit: mantra_types::Unit {
                symbol: "ug/mg".into(),
            },
        });
        let message = composition.validate().unwrap_err().to_string();
        assert!(
            message.contains("the link into pd.CP_IN has a scale of")
                && message.contains(shown)
                && message.contains("a scale is a finite nonzero factor"),
            "{message}"
        );
    }
    let mut composition = parse(&base());
    composition.links[0].scale = Some(mantra_model::composition::document::LinkScale {
        value: -1000.0,
        unit: mantra_types::Unit {
            symbol: "ug/mg".into(),
        },
    });
    // A negative factor is a legitimate sign change; only zero and non-finite are refused here.
    composition.validate().unwrap();
}

#[test]
fn a_shared_parameter_names_at_least_two_declared_members() {
    let mut document = base();
    document["shared_parameters"][0]["members"] = json!([{"child": "pk", "parameter": "KA"}]);
    assert!(rejection(&document).contains("shared parameter K names fewer than two members"));

    let mut document = base();
    document["shared_parameters"][0]["members"][1]["child"] = json!("ghost");
    assert!(rejection(&document).contains(
        "a shared parameter names child `ghost`, which the composition does not declare"
    ));
}

#[test]
fn a_joint_block_names_at_least_two_declared_children() {
    let mut document = base();
    document["joint_blocks"][0]["children"] = json!(["pk"]);
    assert!(rejection(&document).contains("a joint block names fewer than two children"));

    let mut document = base();
    document["joint_blocks"][0]["children"] = json!(["pk", "ghost"]);
    assert!(rejection(&document)
        .contains("a joint block names child `ghost`, which the composition does not declare"));
}

#[test]
fn dose_ownership_and_processing_sources_name_declared_children() {
    let mut document = base();
    document["dosing"]["child"] = json!("ghost");
    assert!(rejection(&document).contains(
        "the dose ownership names child `ghost`, which the composition does not declare"
    ));

    let mut document = base();
    document["processing"][0]["from"]["child"] = json!("ghost");
    assert!(rejection(&document)
        .contains("a processing node names child `ghost`, which the composition does not declare"));
}

#[test]
fn the_identity_is_content_addressed_and_ignores_only_where_a_child_was_found() {
    let composition = parse(&base());
    let hash = composition.semantic_hash().unwrap();
    assert_eq!(hash.len(), 64, "a hex SHA-256: {hash}");
    assert!(hash.chars().all(|c| c.is_ascii_hexdigit()));
    assert_eq!(hash, parse(&base()).semantic_hash().unwrap());

    let mut moved = composition.clone();
    moved.children[1].source = Some("elsewhere.json".into());
    moved.children[0].source = Some("pk.json".into());
    assert_eq!(moved.semantic_hash().unwrap(), hash);

    // Every other field is part of the identity.
    let mut renamed = composition.clone();
    renamed.id = mantra_types::SemanticId("other".into());
    assert_ne!(renamed.semantic_hash().unwrap(), hash);
    let mut repinned = composition.clone();
    repinned.children[0].semantic_hash = "cc".into();
    assert_ne!(repinned.semantic_hash().unwrap(), hash);
    let mut unlinked = composition;
    unlinked.links.clear();
    assert_ne!(unlinked.semantic_hash().unwrap(), hash);
}
