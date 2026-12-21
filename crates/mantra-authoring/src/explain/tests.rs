use serde_json::{json, Value};
use std::collections::BTreeSet;

use super::*;
use crate::templates::{empty_document, template};
use crate::{apply_operations, Gate};

fn set(items: Vec<String>) -> BTreeSet<String> {
    items.into_iter().collect()
}

/// The maintained notes cover exactly the kinds the grammar has: a kind added to the grammar
/// without an example, or an example left behind by a kind that was removed, fails here.
#[test]
fn the_notes_cover_every_component_and_likelihood_kind_and_no_other() {
    let grammar = Grammar::new();
    let notes = notes();
    assert_eq!(
        set(grammar.kinds(Topic::Component)),
        notes.component.keys().cloned().collect()
    );
    assert_eq!(
        set(grammar.kinds(Topic::Likelihood)),
        notes.likelihood.keys().cloned().collect()
    );
    assert_eq!(grammar.kinds(Topic::Component).len(), 7);
    assert_eq!(grammar.kinds(Topic::Likelihood).len(), 22);
}

/// Every example is a model: its operations apply to its base and the result compiles and
/// holds the kind it is the example of.
#[test]
fn every_example_applies_to_its_base_and_compiles_as_its_kind() {
    let notes = notes();
    let cases = notes
        .component
        .iter()
        .map(|(k, n)| ("components", "kind", k, n))
        .chain(
            notes
                .likelihood
                .iter()
                .map(|(k, n)| ("endpoints", "likelihood", k, n)),
        );
    for (list, field, kind, kind_notes) in cases {
        let example = &kind_notes.example;
        let base = if example.base == "empty" {
            serde_json::to_vec(&empty_document("example")).unwrap()
        } else {
            template(&example.base)
                .unwrap_or_else(|| panic!("{kind}: no template `{}`", example.base))
                .bytes
                .as_bytes()
                .to_vec()
        };
        let out = apply_operations(&base, &example.operations, Gate::Load)
            .unwrap_or_else(|e| panic!("{kind}: {e}"));
        assert!(out.compiles, "{kind}: {:?}", out.compile_error);
        assert!(out.status.ready);
        let document: Value = serde_json::from_slice(&out.bytes).unwrap();
        let entry = &document["scientific_model"][list][0];
        let found = if field == "kind" {
            &entry["kind"]
        } else {
            &entry["likelihood"]["kind"]
        };
        assert_eq!(found, &json!(kind), "{kind}");
    }
}

/// The spatial field's example (issue #22) is built by its typed operation and compiles, with its
/// mesh kind; removing the field its endpoint observes is refused by name.
#[test]
fn the_spatial_field_example_applies_and_compiles() {
    let notes = notes();
    assert_eq!(
        notes.spatial_field.keys().cloned().collect::<Vec<_>>(),
        vec!["uniform_cell_centred".to_string()]
    );
    let example = &notes.spatial_field["uniform_cell_centred"].example;
    let base = serde_json::to_vec(&empty_document("example")).unwrap();
    let out = apply_operations(&base, &example.operations, Gate::Load).unwrap();
    assert!(out.compiles, "{:?}", out.compile_error);
    let document: Value = serde_json::from_slice(&out.bytes).unwrap();
    let field = &document["scientific_model"]["spatial_fields"][0];
    assert_eq!(field["mesh"]["kind"], json!("uniform_cell_centred"));
    let removal =
        vec![
            serde_json::from_value(json!({"kind": "remove_spatial_field", "id": "TISSUE"}))
                .unwrap(),
        ];
    let error = format!(
        "{:?}",
        apply_operations(&out.bytes, &removal, Gate::Load)
            .map(|_| ())
            .expect_err("removing an observed field is refused")
    );
    assert!(
        error.contains("endpoints C observe the spatial field"),
        "{error}"
    );
}

/// A scale or a unit role is said of a field the kind has.
#[test]
fn every_noted_field_is_a_field_of_its_kind() {
    let grammar = Grammar::new();
    let notes = notes();
    for (topic, kinds) in [
        (Topic::Component, &notes.component),
        (Topic::Likelihood, &notes.likelihood),
    ] {
        for (kind, kind_notes) in kinds {
            let explanation = grammar.explain(topic, kind).unwrap();
            for name in kind_notes.fields.keys() {
                assert!(
                    explanation.fields.iter().any(|f| &f.name == name),
                    "{kind} has no field `{name}`"
                );
            }
        }
    }
}

fn field<'a>(fields: &'a [Field], name: &str) -> &'a Field {
    fields
        .iter()
        .find(|f| f.name == name)
        .unwrap_or_else(|| panic!("no field `{name}`"))
}

/// What `kinds` discarded: the type, the finite alternatives, the declaration a slot names.
#[test]
fn a_component_kind_is_explained_with_types_choices_and_references() {
    let grammar = Grammar::new();
    let e = grammar
        .explain(Topic::Component, "one_compartment_linear")
        .unwrap();
    let clearance = field(&e.fields, "clearance");
    assert!(clearance.required);
    assert_eq!(clearance.kind, "string");
    assert_eq!(
        clearance.references.as_deref(),
        Some("individual_parameter")
    );
    let administration = field(&e.fields, "administration");
    assert!(!administration.required);
    assert_eq!(
        administration.choices,
        ["iv_bolus", "infusion", "extravascular_first_order"]
    );
    assert!(e.fields.iter().all(|f| f.name != "id" && f.name != "kind"));
    assert_eq!(e.route.operations, ["set_component"]);
    let example = e.example.unwrap();
    assert_eq!(example.base, "empty");
    assert!(example.commands[0].starts_with("mantra model add-structural MODEL CL "));

    // A nested definition is listed with its alternatives, and a dose value read from an
    // individual parameter names one through its `id`.
    let e = grammar
        .explain(Topic::Component, "mammillary_linear")
        .unwrap();
    assert_eq!(
        field(&e.fields, "dosing").definition.as_deref(),
        Some("MammillaryDosing")
    );
    let modes: Vec<&str> = e.definitions["MammillaryDosing"]
        .iter()
        .map(|v| v.tag.as_ref().unwrap().1.as_str())
        .collect();
    assert_eq!(
        modes,
        ["direct", "depot", "absorption", "routes", "complex"]
    );
    let depot = &e.definitions["DepotCompartment"][0];
    assert_eq!(
        field(&depot.fields, "dosing").choices,
        ["bolus", "zero_order", "both"]
    );
    assert_eq!(
        field(&depot.fields, "rate_constant").references.as_deref(),
        Some("individual_parameter")
    );
    let individual = e.definitions["DoseValueSource"]
        .iter()
        .find(|v| v.tag == Some(("source".into(), "individual".into())))
        .unwrap();
    assert_eq!(
        field(&individual.fields, "id").references.as_deref(),
        Some("individual_parameter")
    );
    assert!(!e.definitions.contains_key("Expression") && !e.definitions.contains_key("Unit"));
}

/// The two combined errors differ only in what adds, and `explain` says which is which and
/// that every `sigma` is a standard deviation.
#[test]
fn a_residual_parameter_is_explained_with_its_scale() {
    let grammar = Grammar::new();
    let combined = grammar
        .explain(Topic::Likelihood, "combined_normal")
        .unwrap();
    let sigma_add = field(&combined.fields, "sigma_add");
    assert_eq!(
        sigma_add.references.as_deref(),
        Some("population_parameter")
    );
    assert_eq!(sigma_add.scale.as_deref(), Some("sd"));
    assert_eq!(sigma_add.unit_role.as_deref(), Some("endpoint"));
    assert_eq!(
        field(&combined.fields, "sigma_prop").unit_role.as_deref(),
        Some("dimensionless")
    );
    assert!(combined
        .definition
        .as_deref()
        .unwrap()
        .contains("variances add"));
    let sd = grammar
        .explain(Topic::Likelihood, "combined_sd_normal")
        .unwrap();
    assert!(sd
        .definition
        .as_deref()
        .unwrap()
        .contains("standard deviations add"));
    let text = render(&combined);
    assert!(
        text.contains(
            "sigma_add: string, names a declared population parameter, scale: sd, unit: endpoint"
        ),
        "{text}"
    );
    assert!(text.contains(
        "mantra model set-residual-error MODEL ENDPOINT --likelihood \
         'combined_normal(FIELD = VALUE, ...)'"
    ));
}

#[test]
fn expression_nodes_and_operations_are_explained_from_their_own_tables() {
    let grammar = Grammar::new();
    assert_eq!(grammar.kinds(Topic::Expression).len(), NODES.len());
    let exp = grammar.explain(Topic::Expression, "exp").unwrap();
    assert_eq!(exp.syntax.as_deref(), Some("exp(arg)"));
    assert_eq!(
        grammar
            .explain(Topic::Expression, "prediction")
            .unwrap()
            .syntax
            .as_deref(),
        Some("prediction")
    );
    // Every operation the vocabulary has is a kind, by its serde tag.
    let operations = set(grammar.kinds(Topic::Operation));
    for word in [
        "add_parameter",
        "add_random_effect",
        "set_component",
        "json_patch",
        "add_network",
    ] {
        assert!(operations.contains(word), "{word}");
    }
    let effect = grammar
        .explain(Topic::Operation, "add_random_effect")
        .unwrap();
    let names: Vec<&str> = effect.fields.iter().map(|f| f.name.as_str()).collect();
    assert_eq!(names, ["block", "effect", "variance"]);
    assert_eq!(field(&effect.fields, "variance").kind, "number");
    assert!(effect.description.contains("variance"));
    assert!(grammar.explain(Topic::Likelihood, "lognormal").is_none());
    let listing = listing(&grammar, Topic::Likelihood);
    assert_eq!(listing["kinds"].as_array().unwrap().len(), 22);
    for topic in Topic::ALL {
        assert_eq!(Topic::parse(topic.word()), Some(topic));
    }
}

/// A refusal names the field, what was found, what is allowed and where to read more.
#[test]
fn a_construction_is_diagnosed_field_by_field() {
    let grammar = Grammar::new();
    let at = "scientific_model.components[id=PK]";
    let missing = grammar.diagnose(
        Topic::Component,
        &json!({"kind": "one_compartment_linear", "id": "PK", "clearance": "CL_i"}),
        at,
    );
    assert_eq!(missing.len(), 1);
    assert_eq!(missing[0].code, "missing_field");
    assert_eq!(missing[0].path, format!("{at}.volume"));
    assert!(missing[0]
        .message
        .contains("the id of a declared individual_parameter"));
    assert_eq!(
        missing[0].repair.as_deref(),
        Some("mantra model explain component one_compartment_linear")
    );

    let invalid = grammar.diagnose(
        Topic::Component,
        &json!({"kind": "one_compartment_linear", "id": "PK", "clearance": "CL_i",
                "volume": "V_i", "administration": "oral"}),
        at,
    );
    assert_eq!(invalid.len(), 1);
    assert_eq!(invalid[0].code, "invalid_choice");
    assert_eq!(invalid[0].path, format!("{at}.administration"));
    assert_eq!(invalid[0].found, Some(json!("oral")));
    assert_eq!(
        invalid[0].allowed,
        ["iv_bolus", "infusion", "extravascular_first_order"]
    );
    let line = refusal(&invalid);
    assert!(
        line.contains("found \"oral\"; allowed: iv_bolus, infusion, extravascular_first_order; see `mantra model explain component one_compartment_linear`"),
        "{line}"
    );

    let unknown = grammar.diagnose(
        Topic::Likelihood,
        &json!({"kind": "additive_normal", "sigma_add": "S", "sigma_prop": "P"}),
        "likelihood",
    );
    assert_eq!(unknown[0].code, "unknown_field");
    assert_eq!(unknown[0].allowed, ["sigma_add"]);

    let kind = grammar.diagnose(Topic::Likelihood, &json!({"kind": "normal"}), "likelihood");
    assert_eq!(kind[0].code, "invalid_choice");
    assert_eq!(kind[0].allowed.len(), 22);
    let none = grammar.diagnose(Topic::Likelihood, &json!({}), "likelihood");
    assert_eq!(none[0].code, "missing_field");
    // A construction the grammar accepts has no finding.
    assert!(grammar
        .diagnose(
            Topic::Likelihood,
            &json!({"kind": "combined_normal", "sigma_add": "A", "sigma_prop": "P"}),
            "likelihood"
        )
        .is_empty());
}

#[test]
fn the_component_listing_is_what_kinds_prints() {
    let fields = component_fields(&Grammar::new());
    let (kind, required, optional) = &fields[0];
    assert_eq!(kind, "one_compartment_linear");
    assert_eq!(required, &["clearance", "volume"]);
    assert_eq!(
        optional,
        &[
            "absorption_rate",
            "administration",
            "initial_state",
            "routes"
        ]
    );
}

/// The text view leaves nothing of an explanation out: every field, every finite choice, every
/// nested definition with its alternatives and every command of the example is on the page,
/// for every kind of every topic.
#[test]
fn the_text_view_states_every_field_choice_and_alternative_of_every_kind() {
    let grammar = Grammar::default();
    let mut explained = 0;
    for topic in Topic::ALL {
        let kinds = grammar.kinds(topic);
        let listed = listing(&grammar, topic);
        assert_eq!(listed["kinds"].as_array().unwrap().len(), kinds.len());
        for kind in kinds {
            let e = grammar
                .explain(topic, &kind)
                .unwrap_or_else(|| panic!("{} {kind} is listed and not explained", topic.word()));
            let text = render(&e);
            assert!(
                text.starts_with(&format!("{} {kind}\n", topic.word())),
                "{text}"
            );
            let stated = |f: &Field| {
                assert!(
                    text.contains(&format!(
                        "{}{}: {}",
                        f.name,
                        if f.required { "" } else { " (optional)" },
                        f.kind
                    )),
                    "{kind}.{}: {text}",
                    f.name
                );
                if !f.choices.is_empty() {
                    assert!(
                        text.contains(&format!("[{}]", f.choices.join(" | "))),
                        "{kind}.{}",
                        f.name
                    );
                }
                if let Some(scale) = &f.scale {
                    assert!(
                        text.contains(&format!("scale: {scale}")),
                        "{kind}.{}",
                        f.name
                    );
                }
            };
            e.fields.iter().for_each(&stated);
            for (name, variants) in &e.definitions {
                assert!(text.contains(&format!("  {name}:\n")), "{kind}: {name}");
                for v in variants {
                    if let Some((field, word)) = &v.tag {
                        assert!(
                            text.contains(&format!("{field} = {word}")),
                            "{kind}: {name}"
                        );
                    }
                    v.fields.iter().for_each(&stated);
                }
            }
            if let Some(syntax) = &e.syntax {
                assert!(text.contains(&format!("syntax: {syntax}")));
            }
            for command in &e.route.commands {
                assert!(text.contains(command.as_str()), "{kind}: {command}");
            }
            if let Some(example) = &e.example {
                assert!(text.contains(&format!("example (from `{}`)", example.base)));
                if example.commands.is_empty() {
                    assert!(text.contains("mantra model apply MODEL --op '["), "{text}");
                }
            }
            explained += 1;
        }
    }
    assert!(explained > 100, "{explained}");
}

/// The `generic_ode` example declares an algebraic variable (issue #22): the review prints its
/// constraint, the map names it as not drawn, every string of it is classified, and a rename
/// reaches its declaration and every read, there and back.
#[test]
fn an_algebraic_variable_is_reviewed_mapped_classified_and_renamed() {
    let notes = notes();
    let example = &notes.component["generic_ode"].example;
    let base = serde_json::to_vec(&empty_document("example")).unwrap();
    let out = apply_operations(&base, &example.operations, Gate::Load).unwrap();
    assert!(out.compiles, "{:?}", out.compile_error);
    let package: mantra_model::ModelPackage = serde_json::from_slice(&out.bytes).unwrap();
    let text = crate::review::render(&crate::review::review(&package));
    assert!(text.contains("0 (solved for C) = 4.0 * C - A"), "{text}");
    let map = crate::model_map::project(&package).unwrap();
    assert!(
        map.omissions.iter().any(|o| o.code == "algebraic_variables"
            && o.reason.contains("C: 0 = ")
            && o.reason.contains("C - A")),
        "{:?}",
        map.omissions
    );
    let document: Value = serde_json::from_slice(&out.bytes).unwrap();
    assert!(crate::rename::unclassified_positions(&document).is_empty());
    assert!(crate::rename::declared_in(&document, crate::IdClass::State).contains(&"C".into()));
    let rename = |bytes: &[u8], from: &str, to: &str| {
        apply_operations(
            bytes,
            &[crate::TransformOperation::Rename {
                class: crate::IdClass::State,
                from: from.into(),
                to: to.into(),
            }],
            Gate::Load,
        )
        .unwrap()
    };
    let there = rename(&out.bytes, "C", "FREE");
    assert!(there.compiles, "{:?}", there.compile_error);
    let renamed = String::from_utf8(there.bytes.clone()).unwrap();
    assert!(!renamed.contains(r#""C""#), "{renamed}");
    assert_eq!(renamed.matches(r#""FREE""#).count(), 3, "{renamed}");
    let back = rename(&there.bytes, "FREE", "C");
    assert_eq!(
        serde_json::from_slice::<Value>(&back.bytes).unwrap(),
        document
    );
}
