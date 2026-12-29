//! `mantra document` (issue #384) over the real catalog: NDJSON streams, legacy versions, a
//! document checked as another contract, context roles by name, what does not parse, file views
//! through unions and what they cannot place, text views with paging, status repairs, and the
//! catalog's filters. Every test works in its own scratch directory and checks that a refusal or a
//! read wrote nothing.

use serde_json::{json, Value};
use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, Output, Stdio};

const VPC_BINLESS: &str = "validation/vpc/fixtures/requests/binless_kernel.json";
const VPC_MODEL: &str = "validation/vpc/fixtures/counts_misspecified.model.json";
const VPC_EVENTS: &str = "validation/vpc/fixtures/counts.events.json";
const BINDING: &str = "fixtures/one_compartment_oral.binding.json";
const BINDING_CSV: &str = "fixtures/one_compartment_oral.csv";

fn root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..")
}

fn scratch(label: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!(
        "mantra-document-surface-{label}-{}",
        std::process::id()
    ));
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

/// The text lines of a command that succeeds.
fn ok_text(args: &[&str]) -> Vec<String> {
    let output = mantra(args);
    assert!(
        output.status.success(),
        "mantra {}: {}",
        args.join(" "),
        String::from_utf8_lossy(&output.stderr)
    );
    String::from_utf8_lossy(&output.stdout)
        .lines()
        .map(String::from)
        .collect()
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

/// A command that exits 1 with its report on stdout (a check or status that did not pass).
fn failed_report(args: &[&str]) -> Value {
    let output = mantra(args);
    assert_eq!(
        output.status.code(),
        Some(1),
        "mantra {}: {}",
        args.join(" "),
        String::from_utf8_lossy(&output.stderr)
    );
    serde_json::from_slice(&output.stdout).unwrap()
}

fn s(path: &Path) -> &str {
    path.to_str().unwrap()
}

/// A draft's path as a repair names it: bare where every character is shell-safe, else quoted
/// (a Windows path, by its backslashes; issue #369).
fn word(path: &Path) -> String {
    let text = s(path);
    if text
        .chars()
        .all(|c| c.is_ascii_alphanumeric() || "/._-".contains(c))
    {
        text.to_string()
    } else {
        format!("'{}'", text.replace('\'', "'\\''"))
    }
}

fn listing(dir: &Path) -> Vec<String> {
    let mut names: Vec<String> = fs::read_dir(dir)
        .unwrap()
        .map(|e| e.unwrap().file_name().to_string_lossy().into_owned())
        .collect();
    names.sort();
    names
}

fn layer(report: &Value, name: &str) -> Value {
    report["layers"]
        .as_array()
        .unwrap()
        .iter()
        .find(|l| l["layer"] == name)
        .unwrap_or_else(|| panic!("no layer {name} in {report}"))
        .clone()
}

/// `(code, instance pointer)` of every diagnostic of a layer.
fn found(report: &Value, name: &str) -> Vec<(String, String)> {
    layer(report, name)["diagnostics"]
        .as_array()
        .map(|all| {
            all.iter()
                .map(|d| {
                    (
                        d["code"].as_str().unwrap().to_string(),
                        d["instance_pointer"].as_str().unwrap().to_string(),
                    )
                })
                .collect()
        })
        .unwrap_or_default()
}

fn pairs(expected: &[(&str, &str)]) -> Vec<(String, String)> {
    expected
        .iter()
        .map(|(c, p)| (c.to_string(), p.to_string()))
        .collect()
}

fn diagnostic(report: &Value, name: &str, code: &str) -> Value {
    layer(report, name)["diagnostics"]
        .as_array()
        .unwrap()
        .iter()
        .find(|d| d["code"] == code)
        .unwrap_or_else(|| panic!("no {code} in {name}: {report}"))
        .clone()
}

fn vpc_with(dir: &Path, name: &str, edit: impl FnOnce(&mut Value)) -> PathBuf {
    let mut value: Value =
        serde_json::from_slice(&fs::read(root().join(VPC_BINLESS)).unwrap()).unwrap();
    edit(&mut value);
    let path = dir.join(name);
    fs::write(&path, serde_json::to_vec(&value).unwrap()).unwrap();
    path
}

fn progress_line(sequence: u64, level: &str) -> String {
    json!({
        "schema_version": "mantra.progress-event/v1alpha1",
        "sequence": sequence,
        "elapsed_ms": 0,
        "level": level,
        "event": "run_started",
        "command": "fit",
        "status": "running"
    })
    .to_string()
}

#[test]
fn a_stream_is_checked_line_by_line_with_each_finding_under_its_line() {
    let dir = scratch("stream");
    let good = dir.join("good.ndjson");
    fs::write(
        &good,
        format!(
            "{}\n{}\n",
            progress_line(0, "normal"),
            progress_line(1, "quiet")
        ),
    )
    .unwrap();
    let report = ok(&[
        "document",
        "check",
        "--file",
        s(&good),
        "--schema",
        "progress-event",
    ]);
    assert_eq!(report["passed"], true);
    assert_eq!(report["identified_by"], "requested");
    assert_eq!(layer(&report, "parse_schema")["state"], "passed");
    assert_eq!(layer(&report, "typed_version")["state"], "passed");

    // Line 1 is blank and skipped; its index still counts.
    let bad = dir.join("bad.ndjson");
    fs::write(
        &bad,
        [
            progress_line(0, "normal"),
            String::new(),
            progress_line(1, "loud"),
            r#"{"schema_version": "mantra.progress-event/v1alpha1", "sequence": 2, "sequence": 3}"#
                .into(),
            progress_line(3, "normal")
                .replace("\"elapsed_ms\":0", "\"elapsed_ms\":0.10000000000000000001"),
        ]
        .join("\n"),
    )
    .unwrap();
    let report = failed_report(&[
        "document",
        "check",
        "--file",
        s(&bad),
        "--schema",
        "progress-event",
    ]);
    assert_eq!(report["passed"], false);
    assert_eq!(
        found(&report, "parse_schema"),
        pairs(&[
            ("schema_enum", "/2/level"),
            ("duplicate_key", "/3/sequence"),
            ("schema_type", "/4/elapsed_ms"),
        ])
    );
    assert_eq!(
        found(&report, "typed_version"),
        pairs(&[("typed_reader", "/2"), ("typed_reader", "/4")])
    );
    assert_eq!(report["notices"][0]["code"], "number_not_exact", "{report}");
    assert_eq!(report["notices"][0]["instance_pointer"], "/4/elapsed_ms");
    assert_eq!(
        layer(&report, "standalone")["reason"],
        "a stream line has no rule beyond its type"
    );
    assert_eq!(
        layer(&report, "context")["reason"],
        "a stream line is checked alone"
    );
    assert_eq!(layer(&report, "execution")["state"], "not_run");

    // A stream is checked, never shown as one document.
    let error = refused(&[
        "document",
        "show",
        "--file",
        s(&good),
        "--schema",
        "progress-event",
    ]);
    assert!(
        error.contains("progress-event is a stream; show one line with --at /LINE"),
        "{error}"
    );
    assert_eq!(listing(&dir), ["bad.ndjson", "good.ndjson"]);
}

#[test]
fn a_legacy_document_is_read_by_its_owner_and_named_legacy() {
    let events = "fixtures/one_compartment_oral.events.v1alpha4.json";
    // The current schema does not describe the old version: the owner's reader alone reads it,
    // and the check does not pass because the schema layer did not (as `check --help` states).
    let report = failed_report(&["document", "check", "--file", events]);
    assert_eq!(report["key"], "events");
    assert_eq!(report["identified_by"], "legacy_version");
    assert_eq!(report["legacy"], true);
    assert_eq!(report["document_version"], "mantra.events/v1alpha4");
    assert_eq!(report["passed"], false);
    let schema = layer(&report, "parse_schema");
    assert_eq!(schema["state"], "not_run");
    assert_eq!(
        schema["reason"],
        "the registered schema describes mantra.events/v1alpha5; mantra.events/v1alpha4 is a read-only migration input its owner's reader reads"
    );
    assert_eq!(layer(&report, "typed_version")["state"], "passed");
    assert_eq!(layer(&report, "standalone")["state"], "passed");
    assert_eq!(report["notices"][0]["code"], "owner_notice");
    assert_eq!(
        report["notices"][0]["message"],
        "read as mantra.events/v1alpha5 by migrating mantra.events/v1alpha4 in memory"
    );

    let model = "fixtures/one_compartment_oral.model.v1alpha1.json";
    let output = mantra(&["document", "check", "--file", model, "--format", "text"]);
    assert_eq!(output.status.code(), Some(1));
    let text = String::from_utf8_lossy(&output.stdout);
    let lines: Vec<&str> = text.lines().collect();
    assert_eq!(
        lines[0],
        "model-package (mantra.model-package/v1alpha5), legacy version: not passed"
    );
    assert!(lines.contains(&"  standalone: not_run (the owner declares no rule beyond its type)"));
    assert!(
        lines.iter().any(|l| l.starts_with(
            "  notice: owner_notice at (document): read as mantra.model-package/v1alpha5 by migrating mantra.model-package/v1alpha1 in memory ("
        )),
        "{text}"
    );

    // A legacy version the registered schema still admits is checked by the schema too.
    let report = ok(&[
        "document",
        "check",
        "--file",
        "validation/derived_metrics/fixtures/pd_concentration.derived-metric-request.json",
    ]);
    assert_eq!(report["legacy"], true);
    assert_eq!(report["identified_by"], "legacy_version");
    assert_eq!(layer(&report, "parse_schema")["state"], "passed");
    assert_eq!(report["passed"], true);
}

#[test]
fn a_document_checked_as_another_contract_names_the_version_it_states() {
    let report = failed_report(&[
        "document",
        "check",
        "--file",
        VPC_BINLESS,
        "--schema",
        "plot-theme",
    ]);
    assert_eq!(report["key"], "plot-theme");
    assert_eq!(report["identified_by"], "requested");
    let wrong = diagnostic(&report, "typed_version", "wrong_version");
    assert_eq!(wrong["instance_pointer"], "/schema_version");
    assert_eq!(
        wrong["message"],
        "plot-theme reads mantra.plot-theme/v1alpha1; the document states \"mantra.vpc-request/v1alpha1\""
    );
    assert_eq!(
        wrong["repair"],
        "mantra document set DRAFT /schema_version --string mantra.plot-theme/v1alpha1, or migrate it with mantra document migrate"
    );
    diagnostic(&report, "typed_version", "typed_reader");
    assert_eq!(layer(&report, "parse_schema")["state"], "failed");
    let standalone = layer(&report, "standalone");
    assert_eq!(standalone["state"], "not_run");
    assert_eq!(
        standalone["reason"],
        "the typed reader did not accept the document"
    );

    // Context supplied but the typed reader refused: the owner's design check does not run.
    let report = failed_report(&[
        "document",
        "check",
        "--file",
        VPC_BINLESS,
        "--schema",
        "categorical-vpc-request",
        "--context",
        &format!("model={VPC_MODEL}"),
        "--context",
        &format!("events={VPC_EVENTS}"),
    ]);
    let context = layer(&report, "context");
    assert_eq!(context["state"], "not_run");
    assert_eq!(
        context["reason"],
        "the typed reader did not accept the document"
    );
}

#[test]
fn context_roles_are_checked_by_name() {
    let dir = scratch("context");
    // An unknown role is refused beside the owner's own finding that the pair is incomplete.
    let report = failed_report(&[
        "document",
        "check",
        "--file",
        VPC_BINLESS,
        "--context",
        "frob=x",
        "--context",
        &format!("model={VPC_MODEL}"),
    ]);
    assert_eq!(layer(&report, "context")["state"], "failed");
    assert_eq!(
        found(&report, "context"),
        pairs(&[("context_incomplete", ""), ("unknown_context", "")])
    );
    assert_eq!(
        diagnostic(&report, "context", "unknown_context")["message"],
        "vpc-request takes no context named frob; it takes: model, events"
    );
    // The layers before it still passed: one failure hides no other layer.
    assert_eq!(layer(&report, "standalone")["state"], "passed");

    // A contract that takes no context says so.
    let report = failed_report(&[
        "document",
        "check",
        "--file",
        "validation/plotting/fixtures/theme_light.json",
        "--context",
        "x=y",
    ]);
    assert_eq!(layer(&report, "context")["state"], "failed");
    assert_eq!(
        diagnostic(&report, "context", "unknown_context")["message"],
        "plot-theme takes no context named x; it takes: none"
    );
    // A failed layer ran: it carries no reason for not running.
    assert!(layer(&report, "context").get("reason").is_none());

    // Without context the layer names what it could be checked against.
    let report = ok(&["document", "check", "--file", BINDING]);
    let reason = layer(&report, "context")["reason"]
        .as_str()
        .unwrap()
        .to_string();
    assert!(
        reason.starts_with("no context supplied; it can be checked against: --context data=PATH ("),
        "{reason}"
    );
    assert!(
        reason.contains(", --context unit_definitions=PATH ("),
        "{reason}"
    );

    // An artifact that cannot be read fails the layer by name; nothing is written.
    let missing = dir.join("missing.csv");
    let report = failed_report(&[
        "document",
        "check",
        "--file",
        BINDING,
        "--context",
        &format!("data={}", s(&missing)),
    ]);
    assert_eq!(
        found(&report, "context"),
        pairs(&[("context_unreadable", "")])
    );
    assert!(!missing.exists());

    // The owner binds the CSV in memory: a renamed column fails, the right file passes.
    let renamed = dir.join("renamed.csv");
    let csv = fs::read_to_string(root().join(BINDING_CSV)).unwrap();
    fs::write(&renamed, csv.replacen("ID,", "SUBJ,", 1)).unwrap();
    let report = failed_report(&[
        "document",
        "check",
        "--file",
        BINDING,
        "--context",
        &format!("data={}", s(&renamed)),
    ]);
    assert_eq!(layer(&report, "context")["state"], "failed");
    assert!(
        layer(&report, "context")["diagnostics"]
            .to_string()
            .contains("missing configured column 'ID'"),
        "{report}"
    );
    let report = ok(&[
        "document",
        "check",
        "--file",
        BINDING,
        "--context",
        &format!("data={BINDING_CSV}"),
    ]);
    assert_eq!(layer(&report, "context")["state"], "passed");
    assert_eq!(report["passed"], true);
    assert_eq!(listing(&dir), ["renamed.csv"]);
}

#[test]
fn what_does_not_parse_is_reported_under_a_named_key_and_refused_without_one() {
    let dir = scratch("unparsed");
    let truncated = dir.join("truncated.json");
    fs::write(
        &truncated,
        r#"{"schema_version": "mantra.vpc-request/v1alpha1","#,
    )
    .unwrap();
    let report = failed_report(&[
        "document",
        "check",
        "--file",
        s(&truncated),
        "--schema",
        "vpc-request",
    ]);
    assert_eq!(report["key"], "vpc-request");
    assert_eq!(report["passed"], false);
    assert_eq!(
        found(&report, "parse_schema"),
        pairs(&[("json_syntax", "")])
    );
    for later in ["typed_version", "standalone", "context"] {
        assert_eq!(layer(&report, later)["state"], "not_run");
        assert_eq!(
            layer(&report, later)["reason"],
            "the document does not parse"
        );
    }
    assert_eq!(
        layer(&report, "execution")["reason"],
        "performed only by the consuming command (mantra vpc --request, mantra project starter-plotset --vpc-request); a passed check is not a run"
    );
    // As text, every layer is a line.
    let output = mantra(&[
        "document",
        "check",
        "--file",
        s(&truncated),
        "--schema",
        "vpc-request",
        "--format",
        "text",
    ]);
    assert_eq!(output.status.code(), Some(1));
    let text = String::from_utf8_lossy(&output.stdout);
    assert!(
        text.starts_with(
            "vpc-request (mantra.vpc-request/v1alpha1): not passed\n  parse_schema: failed\n    - json_syntax at (document): not JSON: "
        ),
        "{text}"
    );
    assert!(text.contains("\n  typed_version: not_run (the document does not parse)\n"));

    // With no key nothing can be identified: refused with the first finding.
    let error = refused(&["document", "check", "--file", s(&truncated)]);
    assert!(
        error.contains("json_syntax at (document): not JSON: "),
        "{error}"
    );
    let binary = dir.join("binary.json");
    fs::write(&binary, b"\xff\xfe{}").unwrap();
    let error = refused(&["document", "check", "--file", s(&binary)]);
    assert!(
        error.contains("not_utf8 at (document): the document is not UTF-8"),
        "{error}"
    );
    // An unknown key is refused with the keys it nearly names.
    let error = refused(&[
        "document",
        "check",
        "--file",
        VPC_BINLESS,
        "--schema",
        "vpc",
    ]);
    assert!(
        error.contains(
            "unknown_schema at (document): no registered contract has the key \"vpc\"; did you mean: vpc-request, vpc-summary"
        ),
        "{error}"
    );
    assert!(error.contains("(mantra document schemas)"), "{error}");
    assert_eq!(listing(&dir), ["binary.json", "truncated.json"]);
}

#[test]
fn a_file_view_names_absent_choices_unknown_fields_and_missing_required() {
    let dir = scratch("view");
    let partial = dir.join("partial.json");
    fs::write(
        &partial,
        r#"{"schema_version":"mantra.vpc-request/v1alpha1","quantiles":[],"simulated_lloq":null,"colour":"red","x":{"kind":"time"}}"#,
    )
    .unwrap();
    let before = fs::read(&partial).unwrap();
    let view = ok(&[
        "document",
        "show",
        "--file",
        s(&partial),
        "--format",
        "json",
    ]);
    assert_eq!(view["mode"], "file");
    assert_eq!(view["check"]["passed"], false);
    let node = &view["node"];
    assert_eq!(
        node["missing_required"],
        json!([
            "binning",
            "quantile_type",
            "interval",
            "correction",
            "minimum_records",
            "design_assumptions",
            "failure_policy"
        ])
    );
    let field = |name: &str| {
        node["fields"]
            .as_array()
            .unwrap()
            .iter()
            .find(|f| f["name"] == name)
            .unwrap_or_else(|| panic!("no {name}"))
            .clone()
    };
    // An absent union: no alternative chosen, its candidates named.
    let binning = field("binning");
    assert_eq!(binning["type"], "choice");
    assert_eq!(binning["presence"], "absent");
    assert_eq!(
        binning["alternatives"]["unresolved"],
        "no alternative chosen yet"
    );
    // `binning` is a `oneOf`, named as one wherever it is shown.
    assert_eq!(binning["alternatives"]["combinator"], "oneOf");
    let labels: Vec<&str> = binning["alternatives"]["options"]
        .as_array()
        .unwrap()
        .iter()
        .map(|o| o["label"].as_str().unwrap())
        .collect();
    assert_eq!(labels, ["edges", "equal_count", "distinct_x", "binless"]);
    // Null and empty are values, distinct from absent.
    assert_eq!(field("simulated_lloq")["presence"], "null");
    assert_eq!(field("quantiles")["value"], json!([]));
    assert_eq!(field("x")["type"], "object (time)");
    assert_eq!(field("x")["alternatives"]["selected_by"], "value");
    let colour = node["entries"]
        .as_array()
        .unwrap()
        .iter()
        .find(|e| e["name"] == "colour")
        .unwrap()
        .clone();
    assert_eq!(colour["type"], "not allowed");
    assert_eq!(colour["value"], "red");

    let lines = ok_text(&["document", "show", "--file", s(&partial)]);
    for wanted in [
        "checks: parse_schema: failed, typed_version: failed, standalone: not_run, context: not_run, execution: not_run",
        "  ! schema_unknown_field at (document): Additional properties are not allowed ('colour' was unexpected)",
        "    missing required: binning, quantile_type, interval, correction, minimum_records, design_assumptions, failure_policy",
        "  binning  (required; choice) — absent",
        "  quantiles  (required; array) = []",
        "  simulated_lloq  (optional; number; or null; format double) = null",
        "  colour  (not allowed) = \"red\"",
        "  endpoint  (optional; string; or null) — absent",
    ] {
        assert!(
            lines.iter().any(|l| l == wanted),
            "{wanted:?} not in:\n{}",
            lines.join("\n")
        );
    }
    assert!(lines
        .iter()
        .any(|l| l.ends_with("unresolved: no alternative chosen yet")));
    assert!(lines.iter().any(|l| l.contains(
        "exactly one of time | time_after_dose (by kind); selected: time (by the value)"
    )));

    // A union whose value fits no alternative, addressed itself.
    let bogus = vpc_with(&dir, "bogus.json", |v| {
        v["binning"] = json!({"kind": "bogus"})
    });
    let view = ok(&[
        "document",
        "show",
        "--file",
        s(&bogus),
        "--at",
        "/binning",
        "--format",
        "json",
    ]);
    assert_eq!(view["at"], "/binning");
    assert_eq!(view["node"]["type"], "choice");
    assert_eq!(view["node"]["presence"], "present");
    assert_eq!(
        view["node"]["alternatives"]["unresolved"],
        "the value fits several alternatives or none"
    );
    // A declared union, never described as a region the schema leaves free.
    assert_eq!(view["node"]["alternatives"]["combinator"], "oneOf");
    assert!(!view["node"]["description"]
        .as_str()
        .unwrap_or("")
        .contains("declares nothing"));
    assert_eq!(
        view["node"]["alternatives"]["options"]
            .as_array()
            .unwrap()
            .len(),
        4
    );

    // A malformed pointer or choice is refused by name.
    let error = refused(&["document", "show", "--file", s(&partial), "--at", "binning"]);
    assert!(
        error.contains("pointer_syntax: \"binning\" is not a JSON Pointer"),
        "{error}"
    );
    let error = refused(&[
        "document",
        "show",
        "--schema",
        "vpc-request",
        "--choose",
        "noequals",
    ]);
    assert!(
        error.contains("--choose \"noequals\" is not POINTER=ALTERNATIVE"),
        "{error}"
    );
    let error = refused(&[
        "document",
        "show",
        "--schema",
        "vpc-request",
        "--choose",
        "binning=binless",
    ]);
    assert!(
        error.contains(
            "pointer_syntax: \"binning\" is not a JSON Pointer: it must be empty or start with '/'"
        ),
        "{error}"
    );
    // Showing reads only.
    assert_eq!(fs::read(&partial).unwrap(), before);
    assert_eq!(listing(&dir), ["bogus.json", "partial.json"]);
}

#[test]
fn a_text_view_pages_with_a_visible_truncation_line_and_writes_only_its_output() {
    let dir = scratch("paging");
    let full = ok_text(&["document", "show", "--file", VPC_BINLESS]);
    let total = full.len();
    assert!(total > 10, "{total}");
    let paged = ok_text(&[
        "document",
        "show",
        "--file",
        VPC_BINLESS,
        "--offset",
        "3",
        "--limit",
        "4",
    ]);
    assert_eq!(paged.len(), 5);
    assert_eq!(paged[..4], full[3..7]);
    assert_eq!(
        paged[4],
        format!("… lines 4-7 of {total} shown; page with --offset and --limit")
    );
    // An offset alone shows the rest and still names what was left out before it.
    let tail = ok_text(&[
        "document",
        "show",
        "--file",
        VPC_BINLESS,
        "--offset",
        &(total - 2).to_string(),
    ]);
    assert_eq!(
        tail,
        [
            full[total - 2].clone(),
            full[total - 1].clone(),
            format!(
                "… lines {}-{total} of {total} shown; page with --offset and --limit",
                total - 1
            )
        ]
    );
    // Depth 0: the document's fields are named as left out.
    let shallow = ok_text(&["document", "show", "--file", VPC_BINLESS, "--depth", "0"]);
    assert_eq!(
        shallow.last().unwrap(),
        "    … depth: show it with --at or a larger --depth"
    );
    assert!(!shallow.iter().any(|l| l.starts_with("  binning")));

    // `--output` writes the text there and nothing to stdout.
    let out = dir.join("view.txt");
    let output = mantra(&[
        "document",
        "show",
        "--file",
        VPC_BINLESS,
        "--limit",
        "2",
        "--output",
        s(&out),
    ]);
    assert!(output.status.success());
    assert!(output.stdout.is_empty());
    assert_eq!(
        fs::read_to_string(&out).unwrap(),
        format!(
            "{}\n{}\n… lines 1-2 of {total} shown; page with --offset and --limit\n",
            full[0], full[1]
        )
    );
    assert_eq!(listing(&dir), ["view.txt"]);
}

#[test]
fn a_schema_view_names_how_each_contract_is_built_and_honours_a_choice() {
    let head = |key: &str| {
        ok_text(&[
            "document", "show", "--schema", key, "--depth", "0", "--format", "text",
        ])
    };
    let model = head("model-package");
    assert_eq!(
        model[0],
        "model-package (mantra.model-package/v1alpha5) — MANTRA model package; role both; built with mantra model"
    );
    assert!(
        model[1].starts_with("read by: mantra * --model, "),
        "{}",
        model[1]
    );
    let summary = head("vpc-summary");
    assert!(
        summary[0].ends_with("; role output; read-only: a command writes it"),
        "{}",
        summary[0]
    );
    let binding = head("data-binding");
    assert!(
        binding
            .iter()
            .any(|l| l.starts_with("checked against: --context data=PATH (")),
        "{}",
        binding.join("\n")
    );

    // A field every alternative of a union holds needs the union chosen; `--choose` settles it.
    let error = refused(&[
        "document",
        "show",
        "--schema",
        "vpc-request",
        "--at",
        "/binning/kind",
    ]);
    assert!(error.contains("choice_unresolved"), "{error}");
    let lines = ok_text(&[
        "document",
        "show",
        "--schema",
        "vpc-request",
        "--choose",
        "/binning=binless",
        "--at",
        "/binning/kind",
    ]);
    assert!(lines.contains(&"at /binning/kind".to_string()));
    assert!(
        lines.contains(&"kind  (const \"binless\"; = \"binless\")".to_string()),
        "{}",
        lines.join("\n")
    );
    // A field only one alternative holds settles the union by the path alone.
    let lines = ok_text(&[
        "document",
        "show",
        "--schema",
        "vpc-request",
        "--at",
        "/binning/grid_points",
    ]);
    assert!(
        lines.contains(
            &"grid_points  (integer; uint: an integer from 0 to 18446744073709551615)".to_string()
        ),
        "{}",
        lines.join("\n")
    );
}

#[test]
fn status_names_unresolved_choices_and_the_owners_repairs() {
    let dir = scratch("status");
    // A union whose value fits no alternative is listed to be chosen.
    let bogus = vpc_with(&dir, "bogus.json", |v| {
        v["binning"] = json!({"kind": "bogus"})
    });
    let draft = dir.join("bogus.draft.json");
    ok(&[
        "document",
        "open",
        "--file",
        s(&bogus),
        "--draft",
        s(&draft),
    ]);
    let output = mantra(&["document", "status", s(&draft), "--format", "text"]);
    assert_eq!(output.status.code(), Some(1));
    let text = String::from_utf8_lossy(&output.stdout);
    let lines: Vec<&str> = text.lines().collect();
    assert_eq!(
        lines[0],
        "vpc-request (mantra.vpc-request/v1alpha1): incomplete"
    );
    assert_eq!(
        lines[1],
        "  choose at /binning: one of edges, equal_count, distinct_x, binless"
    );
    assert_eq!(
        lines[2],
        "vpc-request (mantra.vpc-request/v1alpha1): not passed"
    );
    let next = lines.iter().position(|l| *l == "next:").unwrap();
    assert_eq!(
        lines[next + 1],
        format!("  mantra document choose {} '/binning' edges", word(&draft)),
        "{text}"
    );

    // Complete in shape, refused by the owner: the owner's finding is the next step.
    let quantile = vpc_with(&dir, "quantile.json", |v| {
        v["quantiles"] = json!([0.05, 1.5])
    });
    let draft = dir.join("quantile.draft.json");
    ok(&[
        "document",
        "open",
        "--file",
        s(&quantile),
        "--draft",
        s(&draft),
    ]);
    let status = failed_report(&["document", "status", s(&draft)]);
    assert_eq!(status["complete"], false);
    assert_eq!(status["missing"], json!([]));
    assert_eq!(status["unresolved"], json!([]));
    let next: Vec<&str> = status["next"]
        .as_array()
        .unwrap()
        .iter()
        .map(|n| n.as_str().unwrap())
        .collect();
    assert_eq!(next.len(), 1, "{next:?}");
    assert!(next[0].starts_with("fix /quantiles: "), "{next:?}");
    // A partial context is the owner's refusal too, at the document.
    let status = failed_report(&[
        "document",
        "status",
        s(&draft),
        "--context",
        &format!("model={VPC_MODEL}"),
    ]);
    assert_eq!(
        found(&status["check"], "context"),
        pairs(&[("context_incomplete", "")])
    );
    assert!(status["next"][1].as_str().unwrap().starts_with(
        "fix (document): a VPC request is checked against its model and its events together"
    ));

    // A draft whose document states another version: the repair names the draft.
    let draft = dir.join("version.draft.json");
    ok(&[
        "document",
        "open",
        "--file",
        VPC_BINLESS,
        "--draft",
        s(&draft),
    ]);
    let mut sidecar: Value = serde_json::from_slice(&fs::read(&draft).unwrap()).unwrap();
    sidecar["instance"]["schema_version"] = json!("mantra.vpc-request/v0");
    fs::write(&draft, serde_json::to_vec(&sidecar).unwrap()).unwrap();
    let before = fs::read(&draft).unwrap();
    let status = failed_report(&["document", "status", s(&draft)]);
    let next: Vec<&str> = status["next"]
        .as_array()
        .unwrap()
        .iter()
        .map(|n| n.as_str().unwrap())
        .collect();
    assert!(
        next.iter().any(|n| n.starts_with("mantra document set ")
            && n.ends_with(&format!(
                "{} /schema_version --string mantra.vpc-request/v1alpha1, or migrate it with mantra document migrate",
                word(&draft)
            ))),
        "{next:?}"
    );
    assert!(!next.iter().any(|n| n.contains("DRAFT")), "{next:?}");
    // Status reads only.
    assert_eq!(fs::read(&draft).unwrap(), before);
    assert_eq!(
        listing(&dir),
        [
            "bogus.draft.json",
            "bogus.json",
            "quantile.draft.json",
            "quantile.json",
            "version.draft.json"
        ]
    );
}

#[test]
fn the_catalog_filters_by_role_and_by_consumer() {
    let keys = |listing: &Value| -> Vec<String> {
        listing["entries"]
            .as_array()
            .unwrap()
            .iter()
            .map(|e| e["key"].as_str().unwrap().to_string())
            .collect()
    };
    let streams = ok(&[
        "document", "schemas", "--role", "stream", "--format", "json",
    ]);
    assert_eq!(
        keys(&streams),
        [
            "progress-event",
            "qsp-cohort-ledger",
            "qsp-cohort-ledger-row",
            "surface-exploration-point",
            "surface-exploration-stream",
            "global-search-candidate",
            "global-search-stream"
        ]
    );
    let authorable = ok(&[
        "document",
        "schemas",
        "--role",
        "authorable",
        "--format",
        "json",
    ]);
    let entries = authorable["entries"].as_array().unwrap();
    assert!(entries
        .iter()
        .all(|e| e["authoring"]["kind"] != "read_only"));
    assert!(entries
        .iter()
        .any(|e| e["authoring"]["kind"] == "specialized" && e["key"] == "model-package"));

    // A command alone: every argument of it, `*` consumers included.
    let vpc = ok(&[
        "document",
        "schemas",
        "--consumer",
        "vpc",
        "--format",
        "json",
    ]);
    let vpc_keys = keys(&vpc);
    for key in [
        "vpc-request",
        "categorical-vpc-request",
        "model-package",
        "events",
    ] {
        assert!(vpc_keys.iter().any(|k| k == key), "{key}: {vpc_keys:?}");
    }
    assert!(!vpc_keys.iter().any(|k| k == "plot-theme"), "{vpc_keys:?}");
    // A command and argument: exactly the contracts it reads, as text.
    let lines = ok_text(&["document", "schemas", "--consumer", "vpc:request"]);
    let listed: Vec<&str> = lines
        .iter()
        .filter(|l| !l.starts_with("shared version"))
        .map(|l| l.split_whitespace().next().unwrap())
        .collect();
    assert_eq!(
        listed,
        [
            "vpc-request",
            "categorical-vpc-request",
            "state-occupancy-vpc-request",
            "survival-vpc-request",
            "event-process-vpc-request",
            "derived-metric-vpc-request"
        ]
    );
    assert!(lines[0].ends_with("<- vpc --request, project starter-plotset --vpc-request"));
    assert!(lines.contains(
        &"shared version mantra.composition-stage/v1alpha1: composition-stage, composition-stage-record (name one with --schema)".to_string()
    ));
    // A word that is no command is refused, even though `*` consumers read every command.
    for consumer in ["frobnicate", "frobnicate:x"] {
        let error = refused(&["document", "schemas", "--consumer", consumer]);
        assert!(
            error.contains("`frobnicate` is not a mantra command"),
            "{error}"
        );
    }
    // A filter that keeps nothing is refused by name.
    let error = refused(&["document", "schemas", "--consumer", "vpc:frob"]);
    assert!(
        error.contains("no registered contract is read by `vpc:frob`"),
        "{error}"
    );
    let error = refused(&[
        "document",
        "schemas",
        "--role",
        "legacy",
        "--consumer",
        "vpc",
    ]);
    assert!(
        error.contains("no registered contract is read by `vpc`"),
        "{error}"
    );
}

#[test]
fn a_deep_view_of_a_recursive_grammar_is_cut_off_by_size_and_says_so() {
    // The model package's expression unions double at every level: an unbounded --depth 12 would
    // write gigabytes. The view stops at its field budget and names the cut.
    let view = ok(&[
        "document",
        "show",
        "--schema",
        "model-package",
        "--depth",
        "12",
        "--format",
        "json",
    ]);
    let text = view.to_string();
    assert!(text.len() < 64 << 20, "{} bytes", text.len());
    assert!(text.contains("size: the view holds 2000 fields; show this part with --at"));
    // A request contract is far below the budget at any depth.
    let view = ok(&[
        "document",
        "show",
        "--schema",
        "vpc-request",
        "--depth",
        "30",
        "--format",
        "json",
    ]);
    assert!(!view.to_string().contains("size: the view holds"));
}

/// Issue #468: the operations `project transform --op` applies are a contract of their own: the
/// kinds and each one's fields are shown, and a list is checked before a project sees it.
#[test]
fn transform_operations_are_shown_by_kind_and_checked_against_a_model() {
    const MODEL: &str = "fixtures/one_compartment_oral.model.json";
    let dir = scratch("transform-operations");
    // Every kind the vocabulary has is an alternative of an item, found by its tag.
    let item = ok(&[
        "document",
        "show",
        "--schema",
        "transform-operations",
        "--at",
        "/0",
        "--format",
        "json",
    ]);
    assert_eq!(
        item["authoring"]["kind"], "generic",
        "{}",
        item["authoring"]
    );
    assert_eq!(item["node"]["alternatives"]["tag"], "kind");
    let labels: Vec<&str> = item["node"]["alternatives"]["options"]
        .as_array()
        .unwrap()
        .iter()
        .map(|o| o["label"].as_str().unwrap())
        .collect();
    for kind in [
        "set_initial",
        "set_covariance",
        "add_covariate_effect",
        "json_patch",
    ] {
        assert!(labels.contains(&kind), "{kind} not in {labels:?}");
    }
    // The reader is named by the flag a command line takes, which is not the argument's id.
    let lines = ok_text(&["document", "show", "--schema", "transform-operations"]);
    assert_eq!(
        lines[1],
        "read by: mantra project transform --op, mantra model apply --op"
    );
    // One kind chosen shows its own fields.
    let chosen = ok(&[
        "document",
        "show",
        "--schema",
        "transform-operations",
        "--at",
        "/0",
        "--choose",
        "/0=set_initial",
        "--format",
        "json",
    ]);
    let text = chosen["node"].to_string();
    assert!(
        text.contains("/0/parameter") && text.contains("/0/value"),
        "{text}"
    );

    let check = |name: &str, operations: &Value| {
        let path = dir.join(name);
        fs::write(&path, operations.to_string()).unwrap();
        mantra(&[
            "document",
            "check",
            "--file",
            s(&path),
            "--schema",
            "transform-operations",
            "--context",
            &format!("model={MODEL}"),
        ])
    };
    let report = |output: &Output| -> Value { serde_json::from_slice(&output.stdout).unwrap() };
    let before = fs::read(root().join(MODEL)).unwrap();
    let raise = json!({"kind": "set_initial", "parameter": "CL", "value": 7.5});
    let good = check("good.json", &json!([raise]));
    assert!(good.status.success(), "{}", report(&good));

    // The model refuses the second operation, and it is named by its place.
    let refused = check(
        "refused.json",
        &json!([raise, {"kind": "set_initial", "parameter": "NOPE", "value": 1.0}]),
    );
    assert!(!refused.status.success());
    let refused = report(&refused);
    assert_eq!(
        found(&refused, "context"),
        pairs(&[("operation_refused", "/1")]),
        "{refused}"
    );
    // A list that changes nothing is what `project transform` refuses too.
    let model: Value = serde_json::from_slice(&before).unwrap();
    let cl = model["scientific_model"]["parameters"]
        .as_array()
        .unwrap()
        .iter()
        .find(|p| p["id"] == "CL")
        .unwrap()["value"]
        .clone();
    let same = check(
        "same.json",
        &json!([{"kind": "set_initial", "parameter": "CL", "value": cl}]),
    );
    assert!(!same.status.success(), "{}", report(&same));
    // An empty list is refused with no model at hand, and once.
    let empty = report(&check("empty.json", &json!([])));
    assert_eq!(
        found(&empty, "standalone"),
        pairs(&[("operations_empty", "")]),
        "{empty}"
    );
    assert!(found(&empty, "context").is_empty(), "{empty}");
    // A field the operation does not have is a structural finding.
    let typo = check(
        "typo.json",
        &json!([{"kind": "set_initial", "parameter": "CL", "valeu": 7.5}]),
    );
    assert!(!typo.status.success());
    // Nothing is written to the model checked against.
    assert_eq!(fs::read(root().join(MODEL)).unwrap(), before);

    // The command that reads the list is found from the contract, and the contract from it.
    let listed = ok(&[
        "document",
        "schemas",
        "--consumer",
        "project transform:operations",
        "--format",
        "json",
    ]);
    assert_eq!(listed["entries"].as_array().unwrap().len(), 1);
    assert_eq!(listed["entries"][0]["key"], "transform-operations");
    let _ = fs::remove_dir_all(&dir);
}
