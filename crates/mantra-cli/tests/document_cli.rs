//! `mantra document` (issue #384): the catalog, the layered check, the draft operations and
//! guided entry, held to what each refuses. Every test works in its own scratch directory and
//! checks that a refusal wrote nothing.

use serde_json::{json, Value};
use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, Output, Stdio};

const VPC_BINLESS: &str = "validation/vpc/fixtures/requests/binless_kernel.json";

fn root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..")
}

fn scratch(label: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("mantra-document-{label}-{}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();
    dir
}

fn mantra(args: &[&str]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_mantra"))
        .current_dir(root())
        .args(args)
        .stdin(Stdio::null())
        .output()
        .unwrap()
}

fn ok(args: &[&str]) -> Value {
    let output = mantra(args);
    assert!(
        output.status.success(),
        "mantra {}: {}",
        args.join(" "),
        String::from_utf8_lossy(&output.stderr)
    );
    serde_json::from_slice(&output.stdout).unwrap_or(Value::Null)
}

/// A refusal: exit 1 and the stderr text.
fn refused(args: &[&str]) -> String {
    let output = mantra(args);
    assert!(
        !output.status.success(),
        "mantra {} should be refused",
        args.join(" ")
    );
    String::from_utf8_lossy(&output.stderr).into_owned()
}

fn s(path: &Path) -> &str {
    path.to_str().unwrap()
}

fn listing(dir: &Path) -> Vec<String> {
    let mut names: Vec<String> = fs::read_dir(dir)
        .unwrap()
        .map(|e| e.unwrap().file_name().to_string_lossy().into_owned())
        .collect();
    names.sort();
    names
}

fn new_draft(dir: &Path, key: &str) -> PathBuf {
    let draft = dir.join(format!("{key}.draft.json"));
    ok(&["document", "new", "--schema", key, "--draft", s(&draft)]);
    draft
}

fn instance(draft: &Path) -> Value {
    let value: Value = serde_json::from_slice(&fs::read(draft).unwrap()).unwrap();
    value["instance"].clone()
}

#[test]
fn the_catalog_lists_every_generated_schema_once() {
    let listing = ok(&["document", "schemas", "--format", "json"]);
    let entries = listing["entries"].as_array().unwrap();
    let mut keys: Vec<&str> = entries.iter().map(|e| e["key"].as_str().unwrap()).collect();
    let mut files: Vec<String> = fs::read_dir(root().join("schemas"))
        .unwrap()
        .filter_map(|e| {
            let name = e.unwrap().file_name().to_string_lossy().into_owned();
            name.strip_suffix(".schema.json").map(String::from)
        })
        .collect();
    keys.sort();
    files.sort();
    assert_eq!(keys, files.iter().map(String::as_str).collect::<Vec<_>>());
    // The pair that shares a version is named, never one of them picked.
    let shared = &listing["shared_versions"];
    assert!(shared.to_string().contains("composition-stage-record"));
    // Every keyword the contracts use is listed with its support state, and every entry counts
    // its described fields.
    let vocabulary = listing["vocabulary"].as_array().unwrap();
    let used = |k: &str| vocabulary.iter().find(|v| v["keyword"] == k).cloned();
    assert_eq!(used("$ref").unwrap()["supported"], true);
    assert_eq!(used("oneOf").unwrap()["supported"], true);
    for entry in entries {
        assert!(
            entry["described_fields"].as_u64() <= entry["fields"].as_u64(),
            "{entry}"
        );
    }
    let vpc = entries.iter().find(|e| e["key"] == "vpc-request").unwrap();
    assert_eq!(vpc["described_fields"], vpc["fields"]);
}

#[test]
fn a_union_is_shown_as_its_alternatives() {
    // The union at `--at` itself needs no choice; a field below it does.
    let view = ok(&[
        "document",
        "show",
        "--schema",
        "vpc-request",
        "--at",
        "/binning",
        "--format",
        "json",
    ]);
    let labels: Vec<&str> = view["node"]["alternatives"]["options"]
        .as_array()
        .unwrap()
        .iter()
        .map(|o| o["label"].as_str().unwrap())
        .collect();
    assert_eq!(labels, ["edges", "equal_count", "distinct_x", "binless"]);
    let below = refused(&[
        "document",
        "show",
        "--schema",
        "vpc-request",
        "--at",
        "/binning/kind",
    ]);
    assert!(below.contains("choice_unresolved"), "{below}");
}

#[test]
fn identification_never_guesses() {
    let dir = scratch("identify");
    let stage = dir.join("stage.json");
    fs::write(
        &stage,
        r#"{"schema_version": "mantra.composition-stage/v1alpha1"}"#,
    )
    .unwrap();
    let error = refused(&["document", "check", "--file", s(&stage)]);
    assert!(error.contains("ambiguous_identification"), "{error}");
    assert!(error.contains("composition-stage-record"), "{error}");
    let bare = dir.join("bare.json");
    fs::write(&bare, r#"{"title": "x"}"#).unwrap();
    let error = refused(&["document", "check", "--file", s(&bare)]);
    assert!(error.contains("unidentified"), "{error}");
    let other = dir.join("other.json");
    fs::write(&other, r#"{"schema_version": "mantra.nothing/v9"}"#).unwrap();
    let error = refused(&["document", "check", "--file", s(&other)]);
    assert!(error.contains("mantra.nothing/v9"), "{error}");
}

#[test]
fn check_reports_each_layer_and_never_runs_the_consumer() {
    let report = ok(&["document", "check", "--file", VPC_BINLESS]);
    let layer = |report: &Value, name: &str| {
        report["layers"]
            .as_array()
            .unwrap()
            .iter()
            .find(|l| l["layer"] == name)
            .unwrap()
            .clone()
    };
    assert_eq!(layer(&report, "parse_schema")["state"], "passed");
    assert_eq!(layer(&report, "standalone")["state"], "passed");
    assert_eq!(layer(&report, "context")["state"], "not_run");
    assert_eq!(layer(&report, "execution")["state"], "not_run");

    // Schema-valid, refused by its owner: a quantile outside (0, 1).
    let dir = scratch("check");
    let mut value: Value =
        serde_json::from_slice(&fs::read(root().join(VPC_BINLESS)).unwrap()).unwrap();
    value["quantiles"] = json!([0.05, 1.5]);
    let bad = dir.join("bad.json");
    fs::write(&bad, serde_json::to_vec(&value).unwrap()).unwrap();
    let output = mantra(&["document", "check", "--file", s(&bad)]);
    assert!(!output.status.success());
    let report: Value = serde_json::from_slice(&output.stdout).unwrap();
    assert_eq!(layer(&report, "parse_schema")["state"], "passed");
    assert_eq!(layer(&report, "standalone")["state"], "failed");

    // A duplicate key and an integer beyond 64 bits are named by the lossless parse.
    let dup = dir.join("dup.json");
    fs::write(
        &dup,
        r#"{"schema_version": "mantra.vpc-request/v1alpha1", "interval": 0.9, "interval": 0.8}"#,
    )
    .unwrap();
    // Refused before the document is identified: a reader would keep either value.
    let error = refused(&["document", "check", "--file", s(&dup)]);
    assert!(error.contains("duplicate_key"), "{error}");
    let big = dir.join("big.json");
    fs::write(
        &big,
        r#"{"schema_version": "mantra.vpc-request/v1alpha1", "minimum_records": 123456789012345678901234567890}"#,
    )
    .unwrap();
    let error = refused(&["document", "check", "--file", s(&big)]);
    assert!(error.contains("integer_out_of_range"), "{error}");
    assert_eq!(listing(&dir), ["bad.json", "big.json", "dup.json"]);
}

#[test]
fn a_context_layer_runs_the_owners_design_check() {
    let model = "validation/vpc/fixtures/counts_misspecified.model.json";
    let events = "validation/vpc/fixtures/counts.events.json";
    let output = mantra(&[
        "document",
        "check",
        "--file",
        VPC_BINLESS,
        "--context",
        &format!("model={model}"),
        "--context",
        &format!("events={events}"),
    ]);
    assert!(!output.status.success());
    assert!(String::from_utf8_lossy(&output.stdout).contains("design_incompatible"));
}

#[test]
fn kinds_are_what_the_author_says() {
    let dir = scratch("kinds");
    let draft = new_draft(&dir, "vpc-request");
    let d = s(&draft);
    // A numeric-looking string stays a string; a string is never converted to a number.
    ok(&[
        "document",
        "set",
        d,
        "/design_assumptions",
        "--string",
        "007",
    ]);
    assert_eq!(instance(&draft)["design_assumptions"], json!("007"));
    let error = refused(&["document", "set", d, "/minimum_records", "--string", "5"]);
    assert!(error.contains("--number 5"), "{error}");
    // Numbers are JSON numbers: no leading zero, nothing beyond f64, integers exact to 64 bits.
    for bad in ["007", "+1", ".5", "NaN", "1e400"] {
        refused(&["document", "set", d, "/interval", "--number", bad]);
    }
    ok(&["document", "set", d, "/minimum_records", "--number", "5"]);
    assert_eq!(instance(&draft)["minimum_records"], json!(5));
    refused(&["document", "set", d, "/minimum_records", "--number", "5.5"]);
    refused(&[
        "document",
        "set",
        d,
        "/minimum_records",
        "--integer",
        "18446744073709551616",
    ]);
    // Null, zero and absent stay distinct.
    ok(&["document", "set", d, "/simulated_lloq", "--null"]);
    assert_eq!(instance(&draft)["simulated_lloq"], Value::Null);
    ok(&["document", "set", d, "/simulated_lloq", "--number", "0"]);
    // A field that holds a double reads `0` as `0.0`, as its owner writes it.
    assert_eq!(instance(&draft)["simulated_lloq"], json!(0.0));
    ok(&["document", "unset", d, "/simulated_lloq"]);
    assert!(instance(&draft).get("simulated_lloq").is_none());
    // An enum takes only its listed values.
    let error = refused(&["document", "set", d, "/quantile_type", "--string", "type10"]);
    assert!(error.contains("type7"), "{error}");
    // An unknown field is refused: every contract denies them.
    refused(&["document", "set", d, "/colour", "--string", "red"]);
}

#[test]
fn arrays_insert_remove_and_move() {
    let dir = scratch("arrays");
    let draft = new_draft(&dir, "vpc-request");
    let d = s(&draft);
    for x in ["0.5", "0.05", "0.95"] {
        ok(&["document", "insert", d, "/quantiles/-", "--number", x]);
    }
    ok(&["document", "move", d, "/quantiles/1", "/quantiles/0"]);
    assert_eq!(instance(&draft)["quantiles"], json!([0.05, 0.5, 0.95]));
    ok(&["document", "insert", d, "/quantiles/1", "--number", "0.25"]);
    ok(&["document", "remove", d, "/quantiles/1"]);
    assert_eq!(instance(&draft)["quantiles"], json!([0.05, 0.5, 0.95]));
    refused(&["document", "remove", d, "/quantiles/3"]);
    // A non-empty array is never overwritten by a set.
    let error = refused(&["document", "set", d, "/quantiles", "--array"]);
    assert!(error.contains("would_overwrite"), "{error}");
}

#[test]
fn a_choice_never_prunes_silently() {
    let dir = scratch("choice");
    let draft = new_draft(&dir, "vpc-request");
    let d = s(&draft);
    ok(&["document", "choose", d, "/binning", "binless"]);
    ok(&[
        "document",
        "set",
        d,
        "/binning/grid_points",
        "--integer",
        "49",
    ]);
    let before = fs::read(&draft).unwrap();
    let error = refused(&["document", "choose", d, "/binning", "equal_count"]);
    assert!(error.contains("choice_discards"), "{error}");
    assert!(error.contains("/binning/grid_points"), "{error}");
    assert_eq!(
        fs::read(&draft).unwrap(),
        before,
        "a refusal changed the draft"
    );
    let report = ok(&[
        "document",
        "choose",
        d,
        "/binning",
        "equal_count",
        "--discard",
    ]);
    assert!(report["applied"]["discarded"]
        .to_string()
        .contains("/binning/grid_points"));
    assert_eq!(instance(&draft)["binning"]["kind"], "equal_count");
    // An unknown alternative names the real ones.
    let error = refused(&["document", "choose", d, "/x", "clock"]);
    assert!(error.contains("time_after_dose"), "{error}");
}

#[test]
fn a_stale_digest_writes_nothing() {
    let dir = scratch("digest");
    let draft = new_draft(&dir, "vpc-request");
    let d = s(&draft);
    let preview = ok(&[
        "document",
        "set",
        d,
        "/interval",
        "--number",
        "0.9",
        "--preview",
    ]);
    assert_eq!(preview["written"], false);
    assert!(instance(&draft).get("interval").is_none());
    let digest = preview["result_digest"].as_str().unwrap().to_string();
    let before = fs::read(&draft).unwrap();
    let error = refused(&[
        "document",
        "set",
        d,
        "/interval",
        "--number",
        "0.8",
        "--expect-digest",
        &digest,
    ]);
    assert!(error.contains("nothing was written"), "{error}");
    assert_eq!(fs::read(&draft).unwrap(), before);
    ok(&[
        "document",
        "set",
        d,
        "/interval",
        "--number",
        "0.9",
        "--expect-digest",
        &digest,
    ]);
    assert_eq!(instance(&draft)["interval"], json!(0.9));
}

#[test]
fn export_is_gated_atomic_and_keeps_an_unchanged_source() {
    let dir = scratch("export");
    // An incomplete draft is refused by the gate; nothing is written.
    let draft = new_draft(&dir, "vpc-request");
    let out = dir.join("out.json");
    let output = mantra(&["document", "export", s(&draft), "--output", s(&out)]);
    assert!(!output.status.success());
    assert!(!out.exists());

    // An unchanged opened document exports its own bytes, whatever their key order.
    let opened = dir.join("opened.draft.json");
    ok(&[
        "document",
        "open",
        "--file",
        VPC_BINLESS,
        "--draft",
        s(&opened),
    ]);
    let report = ok(&["document", "export", s(&opened), "--output", s(&out)]);
    assert_eq!(report["bytes"], "source");
    assert_eq!(
        fs::read(&out).unwrap(),
        fs::read(root().join(VPC_BINLESS)).unwrap()
    );

    // An existing output is replaced only with --force; a preview writes nothing.
    ok(&[
        "document",
        "set",
        s(&opened),
        "/interval",
        "--number",
        "0.8",
    ]);
    let before = fs::read(&out).unwrap();
    let error = refused(&["document", "export", s(&opened), "--output", s(&out)]);
    assert!(error.contains("--force"), "{error}");
    let preview = ok(&[
        "document",
        "export",
        s(&opened),
        "--output",
        s(&out),
        "--preview",
    ]);
    assert_eq!(preview["written"], false);
    assert_eq!(preview["bytes"], "serialized");
    assert!(preview["replaces"].to_string().contains("/interval"));
    assert_eq!(fs::read(&out).unwrap(), before);
    ok(&[
        "document",
        "export",
        s(&opened),
        "--output",
        s(&out),
        "--force",
    ]);
    let written: Value = serde_json::from_slice(&fs::read(&out).unwrap()).unwrap();
    assert_eq!(written["interval"], json!(0.8));
    assert_eq!(
        listing(&dir),
        ["opened.draft.json", "out.json", "vpc-request.draft.json"]
    );
}

#[test]
fn show_writes_nothing() {
    let dir = scratch("show");
    let copy = dir.join("request.json");
    fs::copy(root().join(VPC_BINLESS), &copy).unwrap();
    let before = (
        fs::read(&copy).unwrap(),
        fs::metadata(&copy).unwrap().modified().unwrap(),
    );
    ok(&["document", "show", "--file", s(&copy), "--format", "json"]);
    ok(&["document", "show", "--file", s(&copy), "--at", "/binning"]);
    let after = (
        fs::read(&copy).unwrap(),
        fs::metadata(&copy).unwrap().modified().unwrap(),
    );
    assert_eq!(before, after);
    assert_eq!(listing(&dir), ["request.json"]);
}

#[test]
fn a_specialized_or_read_only_contract_is_not_built_here() {
    let dir = scratch("routes");
    let error = refused(&[
        "document",
        "new",
        "--schema",
        "model-package",
        "--draft",
        s(&dir.join("m.json")),
    ]);
    assert!(error.contains("mantra model"), "{error}");
    let error = refused(&[
        "document",
        "new",
        "--schema",
        "vpc-summary",
        "--draft",
        s(&dir.join("v.json")),
    ]);
    assert!(error.contains("not built by hand"), "{error}");
    assert!(listing(&dir).is_empty());
}

#[test]
fn a_legacy_document_is_migrated_only_where_its_owner_migrates() {
    let dir = scratch("legacy");
    let legacy = "validation/project/fixtures/plot_spec_event_timeline.v1alpha1.json";
    let error = refused(&[
        "document",
        "open",
        "--file",
        legacy,
        "--draft",
        s(&dir.join("d.json")),
    ]);
    assert!(error.contains("document migrate"), "{error}");
    let out = dir.join("current.json");
    let report = ok(&["document", "migrate", "--file", legacy, "--output", s(&out)]);
    assert_eq!(report["written"], true);
    let written: Value = serde_json::from_slice(&fs::read(&out).unwrap()).unwrap();
    assert_eq!(written["schema_version"], "mantra.plot-spec/v1alpha2");
    let error = refused(&[
        "document",
        "migrate",
        "--file",
        VPC_BINLESS,
        "--output",
        s(&dir.join("x.json")),
    ]);
    assert!(error.contains("nothing to migrate"), "{error}");
}

#[test]
fn guided_entry_reproduces_a_committed_request_from_plain_answers() {
    let dir = scratch("guided");
    let draft = new_draft(&dir, "vpc-request");
    let d = s(&draft);
    let answers = [
        "1",
        "binless",
        "kernel_quantile",
        "silverman",
        "49",
        "0.05",
        "0.5",
        "0.95",
        ":done",
        "type7",
        "0.9",
        "none",
        "5",
        "dosing and sampling as recorded; no dropout; no adaptive dosing",
        "keep_in_denominator",
        ":include /simulated_lloq",
        "0.05",
    ];
    for answer in answers {
        let step = ok(&["document", "prompt", d, "--answer", answer]);
        assert_ne!(step["reply"]["outcome"], "retry", "{answer}: {step}");
    }
    let step = ok(&["document", "prompt", d]);
    assert_eq!(step["state"], "complete");
    let expected: Value =
        serde_json::from_slice(&fs::read(root().join(VPC_BINLESS)).unwrap()).unwrap();
    assert_eq!(instance(&draft), expected);

    // A refused answer leaves the draft as it was.
    let fresh = new_draft(&dir, "plot-theme");
    let before = fs::read(&fresh).unwrap();
    let step = ok(&["document", "prompt", s(&fresh), "--answer", ":frobnicate"]);
    assert_eq!(step["reply"]["outcome"], "retry");
    assert_eq!(fs::read(&fresh).unwrap(), before);
    // :quit writes nothing.
    ok(&["document", "prompt", s(&fresh), "--answer", ":quit"]);
    assert_eq!(fs::read(&fresh).unwrap(), before);
}

#[test]
fn interactive_build_is_refused_off_a_terminal() {
    let dir = scratch("tty");
    let out = dir.join("theme.json");
    let error = refused(&[
        "document",
        "build",
        "--schema",
        "plot-theme",
        "--interactive",
        "--output",
        s(&out),
    ]);
    assert!(error.contains("terminal"), "{error}");
    assert!(error.contains("document prompt"), "{error}");
    let error = refused(&[
        "document",
        "build",
        "--schema",
        "plot-theme",
        "--output",
        s(&out),
    ]);
    assert!(error.contains("--interactive"), "{error}");
    assert!(listing(&dir).is_empty());
}

#[test]
fn apply_replays_a_drafts_operations_all_or_none() {
    let dir = scratch("apply");
    let built = dir.join("built.draft.json");
    ok(&[
        "document",
        "new",
        "--schema",
        "vpc-request",
        "--draft",
        s(&built),
    ]);
    ok(&["document", "choose", s(&built), "/x", "time"]);
    ok(&["document", "set", s(&built), "/interval", "--number", "0.9"]);
    let operations =
        serde_json::from_slice::<Value>(&fs::read(&built).unwrap()).unwrap()["operations"].clone();
    let ops = dir.join("ops.json");
    fs::write(&ops, serde_json::to_vec(&operations).unwrap()).unwrap();
    let replay = new_draft(&dir, "vpc-request");
    ok(&["document", "apply", s(&replay), "--ops", s(&ops)]);
    assert_eq!(instance(&replay), instance(&built));

    // One refused operation refuses the list: nothing is written.
    let mut bad = operations.as_array().unwrap().clone();
    bad.push(
        json!({"op": "set", "path": "/interval", "value": {"type": "string", "value": "wide"}}),
    );
    fs::write(&ops, serde_json::to_vec(&bad).unwrap()).unwrap();
    let fresh = new_draft(&dir, "plot-spec");
    let before = fs::read(&fresh).unwrap();
    refused(&["document", "apply", s(&fresh), "--ops", s(&ops)]);
    assert_eq!(fs::read(&fresh).unwrap(), before);
}
