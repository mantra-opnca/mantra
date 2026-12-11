//! The service over hand-written contracts (issue #384): every constraint keyword, annotation,
//! union kind, map, free region and recursive definition a view explains, in JSON and as text;
//! the check of a schema that does not compile and of a stream; the lossless parse's refusals;
//! and the pointer, catalog and diagnostic primitives the commands build on.

use mantra_document::catalog::{
    unsupported_reason, Authoring, Catalog, Consumer, Context, ContextRole, Declared, Entry,
    IdentifiedBy, Role,
};
use mantra_document::check::{
    check_bytes, check_stream, check_value, sha256_hex, CheckReport, LayerName, LayerState,
};
use mantra_document::hints::{FieldHint, Hints};
use mantra_document::status::kind_of;
use mantra_document::view::{
    file_view, page, render_text, schema_view, Node, Presence, View, ViewOptions,
};
use mantra_document::{lossless, pointer, Diagnostic, Layer, Refusal};
use serde_json::{json, Value};
use std::collections::BTreeMap;

const ID: &str = "test.shapes/v1";

fn schema() -> Value {
    json!({
        "$id": ID,
        "title": "Test shapes",
        "type": "object",
        "additionalProperties": false,
        "required": ["schema_version", "name"],
        "properties": {
            "schema_version": {"const": ID},
            "name": {
                "type": "string", "minLength": 1, "maxLength": 8, "pattern": "^[a-z]+$",
                "description": "A name.\nSecond line.", "examples": ["abc"]
            },
            "count": {"type": "integer", "format": "uint8", "minimum": 0, "default": 3},
            "ratio": {
                "type": ["number", "null"], "exclusiveMinimum": 0, "exclusiveMaximum": 1,
                "maximum": 1, "multipleOf": 0.5
            },
            "tags": {
                "type": "array", "items": {"type": "string"},
                "minItems": 1, "maxItems": 3, "uniqueItems": true
            },
            "mode": {"enum": ["a", "b"]},
            "weights": {"type": "object", "additionalProperties": {"type": "number"}},
            "payload": {"type": "object"},
            "shape": {"anyOf": [
                {"type": "object", "description": "A circle.", "additionalProperties": false,
                 "required": ["kind"],
                 "properties": {"kind": {"const": "circle"}, "r": {"type": "number"}}},
                {"type": "object", "description": "A square.", "additionalProperties": false,
                 "required": ["kind"],
                 "properties": {"kind": {"const": "square"}, "side": {"type": "number"}}}
            ]},
            "tree": {"$ref": "#/$defs/Tree"}
        },
        "$defs": {
            "Tree": {
                "description": "A tree.",
                "type": "object",
                "additionalProperties": false,
                "properties": {"children": {"type": "array", "items": {"$ref": "#/$defs/Tree"}}}
            }
        }
    })
}

fn entry() -> Entry {
    let mut entry = Entry::new("test-shapes", Role::Input, "Shapes", schema());
    entry.consumers = vec![
        Consumer::new("draw", "shapes"),
        Consumer::new("*", "shape_file"),
    ];
    entry.context = vec![ContextRole::new("canvas", "the canvas drawn on")];
    entry.hints = Hints::default().field(FieldHint {
        at: "/name".into(),
        label: Some("Name".into()),
        explanation: Some("lower-case letters only".into()),
        ..FieldHint::default()
    });
    entry
}

fn document() -> Value {
    json!({
        "schema_version": ID, "name": "abc", "ratio": null, "tags": [],
        "weights": {"w1": 1.5}, "payload": {"any": [1]},
        "shape": {"kind": "square", "side": 2},
        "tree": {"children": [{"children": []}]}
    })
}

fn check_of(entry: &Entry, value: &Value) -> CheckReport {
    check_value(
        entry,
        value,
        IdentifiedBy::Requested,
        sha256_hex(value.to_string().as_bytes()),
        Vec::new(),
        &Context::default(),
    )
}

fn shown(entry: &Entry, value: &Value, at: &str, depth: usize, choices: &[(&str, &str)]) -> View {
    let choices: BTreeMap<String, String> = choices
        .iter()
        .map(|(p, l)| (p.to_string(), l.to_string()))
        .collect();
    file_view(
        entry,
        value,
        &ViewOptions {
            at,
            depth,
            choices: &choices,
        },
        "digest".into(),
        check_of(entry, value),
    )
    .unwrap()
}

fn field<'v>(node: &'v Node, name: &str) -> &'v Node {
    node.fields
        .iter()
        .find(|f| f.name.as_deref() == Some(name))
        .unwrap_or_else(|| panic!("no field {name}"))
}

fn has(lines: &[String], wanted: &str) -> bool {
    lines.iter().any(|l| l.trim_end() == wanted)
}

#[test]
fn a_schema_view_states_every_constraint_annotation_and_union_in_words() {
    let entry = entry();
    let choices = BTreeMap::new();
    let view = schema_view(
        &entry,
        &ViewOptions {
            at: "",
            depth: 4,
            choices: &choices,
        },
    )
    .unwrap();
    let node = &view.node;
    assert_eq!(
        field(node, "name").constraints,
        ["length >= 1", "length <= 8", "matches ^[a-z]+$"]
    );
    // A minimum the format already states is not repeated.
    assert_eq!(
        field(node, "count").constraints,
        ["uint8: an integer from 0 to 255"]
    );
    assert_eq!(
        field(node, "ratio").constraints,
        ["<= 1", "> 0", "< 1", "a multiple of 0.5"]
    );
    assert!(field(node, "ratio").nullable);
    assert_eq!(field(node, "ratio").kind, "number");
    assert_eq!(
        field(node, "tags").constraints,
        [
            "at least 1 element(s)",
            "at most 3 element(s)",
            "elements distinct"
        ]
    );
    assert_eq!(field(node, "tags").element.as_ref().unwrap().kind, "string");
    assert_eq!(
        field(node, "weights").element.as_ref().unwrap().pointer,
        "/weights/*"
    );
    let shape = field(node, "shape").alternatives.as_ref().unwrap();
    assert_eq!(shape.combinator, "anyOf");
    assert_eq!(shape.tag.as_deref(), Some("kind"));

    let lines = render_text(&view);
    assert_eq!(
        lines[0],
        "test-shapes (test.shapes/v1) — Test shapes; role input; built with mantra document"
    );
    assert_eq!(
        lines[1],
        "read by: mantra draw --shapes, mantra * --shape-file"
    );
    assert_eq!(
        lines[2],
        "checked against: --context canvas=PATH (the canvas drawn on)"
    );
    assert_eq!(lines[3], "at /");
    assert_eq!(lines[4], "(document)  (object; no other fields)");
    for wanted in [
        "  name [Name]  (required; string; length >= 1; length <= 8; matches ^[a-z]+$)",
        "      A name.",
        "      Second line.",
        "      hint: lower-case letters only",
        "      example: \"abc\"",
        "      default when absent (schema): 3",
        "  mode  (optional; any; one of: a, b)",
        "  ratio  (optional; number; or null; <= 1; > 0; < 1; a multiple of 0.5)",
        "      one or more of circle | square (by kind)",
        "      - circle:",
        "    each element or entry:",
    ] {
        assert!(
            has(&lines, wanted),
            "{wanted:?} not in:\n{}",
            lines.join("\n")
        );
    }
    // A definition that contains itself is shown once, then named.
    assert!(
        lines
            .iter()
            .any(|l| l.trim_start().starts_with("… recursive: /$defs/Tree")),
        "{}",
        lines.join("\n")
    );

    // At depth 0 the children are named, not shown; a union's alternatives are listed by name.
    let shallow = schema_view(
        &entry,
        &ViewOptions {
            at: "/shape",
            depth: 0,
            choices: &choices,
        },
    )
    .unwrap();
    assert_eq!(
        shallow.node.truncated.as_deref(),
        Some("depth: show it with --at or a larger --depth")
    );
    let alternatives = shallow.node.alternatives.as_ref().unwrap();
    let options: Vec<&str> = alternatives
        .options
        .iter()
        .map(|o| o.label.as_str())
        .collect();
    assert_eq!(options, ["circle", "square"]);
    assert!(alternatives.options[0].node.is_none());
}

#[test]
fn a_file_view_shows_values_presence_maps_free_regions_and_the_alternative_selected() {
    let entry = entry();
    let doc = document();
    let view = shown(&entry, &doc, "", usize::MAX / 2, &[]);
    let node = &view.node;
    assert_eq!(field(node, "count").presence, Some(Presence::Absent));
    assert_eq!(field(node, "ratio").presence, Some(Presence::Null));
    // An empty array is shown as its value; a non-empty one by its entries.
    assert_eq!(field(node, "tags").value, Some(json!([])));
    let tree = field(node, "tree");
    assert_eq!(tree.fields[0].entries[0].pointer, "/tree/children/0");
    // A map's entries are keyed; a free region shows its value whole.
    let weights = field(node, "weights");
    assert_eq!(weights.entries[0].name.as_deref(), Some("w1"));
    assert_eq!(weights.entries[0].value, Some(json!(1.5)));
    let payload = field(node, "payload");
    assert_eq!(payload.entries[0].kind, "any");
    assert_eq!(payload.entries[0].value, Some(json!([1])));
    // The union's alternative, decided by the value.
    let shape = field(node, "shape");
    assert_eq!(shape.kind, "object (square)");
    let alternatives = shape.alternatives.as_ref().unwrap();
    assert_eq!(alternatives.selected.as_deref(), Some("square"));
    // The check rides along: an empty `tags` breaks `minItems`.
    let check = view.check.as_ref().unwrap();
    assert_eq!(
        check.layer(LayerName::ParseSchema).state,
        LayerState::Failed
    );
    assert_eq!(check.errors()[0].instance_pointer, "/tags");

    let lines = render_text(&view);
    for wanted in [
        "checks: parse_schema: failed, typed_version: not_run, standalone: not_run, context: not_run, execution: not_run",
        "  ! schema_min_items at /tags: value has less than 1 item",
        "  count  (optional; integer; uint8: an integer from 0 to 255) — absent",
        "  ratio  (optional; number; or null; <= 1; > 0; < 1; a multiple of 0.5) = null",
        "  tags  (optional; array; at least 1 element(s); at most 3 element(s); elements distinct) = []",
        "    any  (any) = [1]",
        "      one or more of circle | square (by kind); selected: square (by the value)",
        "      - circle: A circle.",
        "    side  (optional; number) = 2",
        "    w1  (number) = 1.5",
    ] {
        assert!(
            has(&lines, wanted),
            "{wanted:?} not in:\n{}",
            lines.join("\n")
        );
    }

    // A choice the author declares is shown as chosen.
    let chosen = shown(&entry, &doc, "/shape", 1, &[("/shape", "square")]);
    let lines = render_text(&chosen);
    assert!(
        has(
            &lines,
            "    one or more of circle | square (by kind); selected: square (chosen)"
        ),
        "{}",
        lines.join("\n")
    );

    // Depth 0 names what it does not show.
    let shallow = shown(&entry, &doc, "", 0, &[]);
    assert!(shallow.node.fields.is_empty());
    assert_eq!(
        shallow.node.truncated.as_deref(),
        Some("depth: show it with --at or a larger --depth")
    );
    assert_eq!(
        render_text(&shallow).last().unwrap(),
        "    … depth: show it with --at or a larger --depth"
    );

    // `--at` inside a free region: the value, with nothing declared about it.
    let free = shown(&entry, &doc, "/payload/any", 4, &[]);
    assert_eq!(free.node.kind, "any");
    assert_eq!(free.node.presence, Some(Presence::Present));
    assert_eq!(free.node.schema_pointer, None);
}

#[test]
fn a_file_view_names_what_it_cannot_place() {
    let entry = entry();
    let mut doc = document();
    doc["shape"] = json!({"kind": "triangle"});
    doc["colour"] = json!({"r": 1});
    doc.as_object_mut().unwrap().remove("name");
    let view = shown(&entry, &doc, "", usize::MAX / 2, &[]);
    assert_eq!(view.node.missing_required, ["name"]);
    let shape = field(&view.node, "shape");
    assert_eq!(shape.kind, "choice");
    let alternatives = shape.alternatives.as_ref().unwrap();
    assert_eq!(
        alternatives.unresolved.as_deref(),
        Some("the value fits several alternatives, or none")
    );
    let labels: Vec<&str> = alternatives
        .options
        .iter()
        .map(|o| o.label.as_str())
        .collect();
    assert_eq!(labels, ["circle", "square"]);
    // A key the contract does not declare is shown as not allowed, its value kept whole.
    let colour = view
        .node
        .entries
        .iter()
        .find(|e| e.name.as_deref() == Some("colour"))
        .unwrap();
    assert_eq!(colour.kind, "not allowed");
    assert_eq!(colour.value, Some(json!({"r": 1})));
    assert!(colour
        .description
        .as_deref()
        .unwrap()
        .contains("not a field here"));
    let lines = render_text(&view);
    assert!(
        has(&lines, "    missing required: name"),
        "{}",
        lines.join("\n")
    );

    // At the union itself: its candidates, unresolved.
    let at = shown(&entry, &doc, "/shape", 2, &[]);
    assert_eq!(at.node.kind, "choice");
    assert_eq!(
        at.node.alternatives.as_ref().unwrap().unresolved.as_deref(),
        Some("the value fits several alternatives or none")
    );

    // A malformed pointer is refused by name.
    let choices = BTreeMap::new();
    let error = file_view(
        &entry,
        &doc,
        &ViewOptions {
            at: "shape",
            depth: 1,
            choices: &choices,
        },
        String::new(),
        check_of(&entry, &doc),
    )
    .unwrap_err();
    assert!(
        error
            .diagnostic(Layer::Operation)
            .message
            .contains("pointer_syntax"),
        "{error:?}"
    );
}

#[test]
fn paging_names_the_lines_it_leaves_out() {
    let lines: Vec<String> = (1..=10).map(|i| format!("line {i}")).collect();
    let shown = page(lines.clone(), 2, Some(3));
    assert_eq!(
        shown,
        [
            "line 3",
            "line 4",
            "line 5",
            "… lines 3-5 of 10 shown; page with --offset and --limit"
        ]
    );
    // Everything shown: no closing line.
    assert_eq!(page(lines.clone(), 0, None), lines);
    // An offset past the end shows nothing but says so.
    assert_eq!(
        page(lines, 12, Some(3)),
        ["… lines 11-10 of 10 shown; page with --offset and --limit"]
    );
}

#[test]
fn each_authoring_route_is_named_in_the_view_and_an_unguidable_schema_is_refused() {
    let mut unguidable = schema();
    for keyword in [
        "if",
        "then",
        "else",
        "not",
        "propertyNames",
        "contains",
        "dependentRequired",
    ] {
        unguidable[keyword] = json!({});
    }
    let refused = Entry::new("test-refused", Role::Input, "Shapes", unguidable);
    let reason = match refused.authoring() {
        Authoring::Refused { reason } => reason,
        other => panic!("expected refused, got {other:?}"),
    };
    // Five are named, the rest counted.
    assert_eq!(
        reason,
        "the schema uses what the builder cannot guide: contains at #, dependentRequired at #, \
         else at #, if at #, not at # and 2 more"
    );
    assert_eq!(
        unsupported_reason(&[]),
        "the schema uses what the builder cannot guide: "
    );

    let choices = BTreeMap::new();
    let options = ViewOptions {
        at: "/name",
        depth: 0,
        choices: &choices,
    };
    let head = |entry: &Entry| render_text(&schema_view(entry, &options).unwrap())[0].clone();
    assert!(
        head(&refused).ends_with(&format!("; not buildable here: {reason}")),
        "{}",
        head(&refused)
    );
    let mut specialized = entry();
    specialized.declared = Declared::Specialized("mantra shapes");
    assert!(head(&specialized).ends_with("; built with mantra shapes"));
    for (role, word, how) in [
        (Role::Output, "output", "read-only: a command writes it"),
        (
            Role::StreamRow,
            "stream_row",
            "read-only: a line of a stream a command writes",
        ),
        (
            Role::StreamHeader,
            "stream_header",
            "read-only: a line of a stream a command writes",
        ),
        (
            Role::Legacy,
            "legacy",
            "read-only: a read-only migration input",
        ),
        (Role::Record, "record", "read-only: a command keeps it"),
        (Role::Both, "both", "built with mantra document"),
    ] {
        let entry = Entry::new("test-role", role, "Shapes", schema());
        assert!(
            head(&entry).ends_with(&format!("; role {word}; {how}")),
            "{}",
            head(&entry)
        );
    }
}

#[test]
fn a_schema_that_does_not_compile_fails_its_layer_by_name() {
    let mut entry = Entry::new(
        "test-broken",
        Role::Input,
        "Broken",
        json!({"$id": "test.broken/v1", "type": "object", "properties": {"n": {"type": 5}}}),
    );
    entry.legacy_versions.push("test.broken/v0".into());
    let report = check_of(&entry, &json!({"n": 1}));
    let layer = report.layer(LayerName::ParseSchema);
    assert_eq!(layer.state, LayerState::Failed);
    assert_eq!(layer.diagnostics[0].code, "schema_unusable");
    assert!(layer.diagnostics[0]
        .message
        .starts_with("the registered schema does not compile: "));
    assert!(!report.passed);
    assert_eq!(entry.versions(), ["test.broken/v1", "test.broken/v0"]);
    assert_eq!(format!("{entry:?}"), "Entry { key: \"test-broken\" }");
}

#[test]
fn check_bytes_names_the_key_it_was_asked_for_even_when_nothing_parses() {
    let mut entry = entry();
    entry.consumers.clear();
    let catalog = Catalog::new(vec![entry]).unwrap();
    let report = check_bytes(
        &catalog,
        b"{\"name\": ",
        Some("test-shapes"),
        &Context::default(),
    )
    .unwrap();
    assert_eq!(report.key, "test-shapes");
    assert_eq!(report.identified_by, IdentifiedBy::Requested);
    let parse = report.layer(LayerName::ParseSchema);
    assert_eq!(parse.state, LayerState::Failed);
    assert_eq!(parse.diagnostics[0].code, "json_syntax");
    for later in [
        LayerName::TypedVersion,
        LayerName::Standalone,
        LayerName::Context,
    ] {
        assert_eq!(report.layer(later).state, LayerState::NotRun);
        assert_eq!(
            report.layer(later).reason.as_deref(),
            Some("the document does not parse")
        );
    }
    // With no consumer, execution says who performs it in general terms.
    assert_eq!(
        report.layer(LayerName::Execution).reason.as_deref(),
        Some(
            "performed only by the command that consumes the document; a passed check is not a run"
        )
    );
    assert!(!report.passed);
    // With no key, what does not parse is refused with its first finding.
    let error = check_bytes(&catalog, b"[1, 2", None, &Context::default()).unwrap_err();
    assert_eq!(error.code, "json_syntax");
    // An unknown key is refused before anything is read, with the near keys.
    let error = check_bytes(&catalog, b"{}", Some("shapes"), &Context::default()).unwrap_err();
    assert_eq!(error.code, "unknown_schema");
    assert!(
        error.message.ends_with("; did you mean: test-shapes"),
        "{}",
        error.message
    );
    assert_eq!(error.repair.as_deref(), Some("mantra document schemas"));
    let error = check_bytes(&catalog, b"{}", Some("zzz"), &Context::default()).unwrap_err();
    assert_eq!(error.message, "no registered contract has the key \"zzz\"");
}

#[test]
fn a_stream_with_no_typed_reader_reports_its_typed_layer_not_run() {
    let entry = Entry::new("test-row", Role::StreamRow, "Shapes", schema());
    let report = check_stream(
        &entry,
        format!("{{\"schema_version\": \"{ID}\", \"name\": \"ok\"}}\n{{\"name\": 7}}\n").as_bytes(),
    );
    let parse = report.layer(LayerName::ParseSchema);
    assert_eq!(parse.state, LayerState::Failed);
    // Every finding is placed under its line's index; the first line is clean.
    assert!(!parse.diagnostics.is_empty());
    assert!(parse
        .diagnostics
        .iter()
        .all(|d| d.instance_pointer.starts_with("/1")));
    assert_eq!(
        report.layer(LayerName::TypedVersion).reason.as_deref(),
        Some("no typed reader is registered for this contract")
    );
    assert!(!report.passed);
}

#[test]
fn the_catalog_finds_consumers_by_exact_command_and_argument() {
    let catalog = Catalog::new(vec![entry()]).unwrap();
    assert_eq!(catalog.consumed_by("draw", "shapes").len(), 1);
    assert!(catalog.consumed_by("draw", "other").is_empty());
    // `*` is a wildcard for matching, never a command a lookup names.
    assert!(catalog.consumed_by("paint", "shape_file").is_empty());
    let consumer = Consumer::new("*", "shape_file");
    assert!(consumer.reads_command("paint") && consumer.matches("paint", "shape_file"));
    assert!(!Consumer::new("draw", "shapes").reads_command("paint"));
}

#[test]
fn the_lossless_parse_refuses_malformed_bytes_by_name() {
    let refusal = |bytes: &[u8]| {
        let found = lossless::parse(bytes).unwrap_err();
        (found[0].code.clone(), found[0].message.clone())
    };
    let (code, message) = refusal(b"\xff{}");
    assert_eq!(code, "not_utf8");
    assert!(
        message.starts_with("the document is not UTF-8: "),
        "{message}"
    );
    for bad in [
        "{} x",
        "[",
        "@",
        "tru",
        "{1: 2}",
        "{\"a\" 1}",
        "{\"a\": 1 \"b\": 2}",
        "[1 2]",
        "\"open",
        "[\"\\x\"]",
        "[1.2.3]",
        "[01]",
    ] {
        let (code, message) = refusal(bad.as_bytes());
        assert_eq!(code, "json_syntax", "{bad}");
        assert!(message.starts_with("not JSON: "), "{bad}: {message}");
    }
    // A negative decimal that says more than a double holds is noticed, at its pointer; negative
    // zero and an exponent with a sign are exact.
    let (_, notices) =
        lossless::parse(b"{\"x\": [-0.10000000000000000001, -0.0, 2.5E+2]}").unwrap();
    let found: Vec<(&str, &str)> = notices
        .iter()
        .map(|d| (d.code.as_str(), d.instance_pointer.as_str()))
        .collect();
    assert_eq!(found, [("number_not_exact", "/x/0")]);
    assert!(
        notices[0].message.contains("-0.1"),
        "{}",
        notices[0].message
    );
    // Below the 64-bit range, an integer is refused.
    let found = lossless::parse(b"[-9223372036854775809]").unwrap_err();
    assert_eq!(found[0].code, "integer_out_of_range");
    assert_eq!(found[0].instance_pointer, "/0");
    assert_eq!(
        found[0].repair.as_deref(),
        Some("write it as a string where the contract allows one, or use a smaller value")
    );
    // Every duplicate and out-of-range number is reported together.
    let found = lossless::parse(b"{\"a\": 1, \"a\": 1e999}").unwrap_err();
    let codes: Vec<&str> = found.iter().map(|d| d.code.as_str()).collect();
    assert_eq!(codes, ["duplicate_key", "number_out_of_range"]);
}

#[test]
fn pointers_split_address_mutably_and_refuse_by_name() {
    assert_eq!(
        pointer::split_last("/a~1b/c").unwrap(),
        Some(("/a~1b".to_string(), "c".to_string()))
    );
    assert_eq!(pointer::split_last("").unwrap(), None);
    let error = pointer::split_last("a").unwrap_err();
    assert_eq!(error.code, "pointer_syntax");
    assert_eq!(
        error.to_string(),
        "pointer_syntax: \"a\" is not a JSON Pointer: it must be empty or start with '/'"
    );
    let error = pointer::array_index("99999999999999999999999", 2, false).unwrap_err();
    assert_eq!(
        error.message,
        "\"99999999999999999999999\" is too large to be an index"
    );

    let mut value = json!({"a": [1, {"b": 2}], "s": "x"});
    *pointer::get_mut(&mut value, &pointer::parse("/a/1/b").unwrap()).unwrap() = json!(3);
    assert_eq!(value["a"][1]["b"], json!(3));
    assert!(pointer::get_mut(&mut value, &pointer::parse("/a/2").unwrap()).is_none());
    assert!(pointer::get_mut(&mut value, &pointer::parse("/a/-").unwrap()).is_none());
    assert!(pointer::get_mut(&mut value, &pointer::parse("/s/0").unwrap()).is_none());
    assert!(pointer::get_mut(&mut value, &pointer::parse("/nope").unwrap()).is_none());
    assert!(pointer::get(&value, &pointer::parse("/s/0").unwrap()).is_none());
}

#[test]
fn a_refusal_prints_each_diagnostic_on_one_line() {
    let refusal = Refusal::from(
        Diagnostic::error("bad", Layer::Operation, "/a", "is bad").with_repair("fix it"),
    );
    assert_eq!(refusal.to_string(), "bad at /a: is bad (fix it)");
    let two = Refusal(vec![
        Diagnostic::error("one", Layer::Operation, "", "first"),
        Diagnostic::notice("two", Layer::Context, "/b", "second"),
    ]);
    assert_eq!(
        two.to_string(),
        "one at (document): first; two at /b: second"
    );
    let as_error: &dyn std::error::Error = &two;
    assert!(as_error.source().is_none());
    for (value, kind) in [
        (json!(null), "null"),
        (json!(true), "boolean"),
        (json!(1), "integer"),
        (json!(1.5), "number"),
        (json!("s"), "string"),
        (json!([]), "array"),
        (json!({}), "object"),
    ] {
        assert_eq!(kind_of(&value), kind);
    }
}
