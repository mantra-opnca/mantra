//! `mantra document`'s leaves past the paths `document_cli.rs` walks (issue #384, coverage under
//! #376): the catalog by role, values given by flag, an imported subtree, the text forms of status
//! and check, and the refusals of a repeated context, an older version and a stale digest.

use serde_json::Value;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, Output, Stdio};

const VPC_BINLESS: &str = "validation/vpc/fixtures/requests/binless_kernel.json";

fn root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..")
}

fn scratch(label: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!(
        "mantra-document-leaves-{label}-{}",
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

fn stdout(args: &[&str]) -> String {
    let output = mantra(args);
    assert!(
        output.status.success(),
        "mantra {}: {}",
        args.join(" "),
        String::from_utf8_lossy(&output.stderr)
    );
    String::from_utf8(output.stdout).unwrap()
}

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

fn instance(draft: &Path) -> Value {
    let value: Value = serde_json::from_slice(&fs::read(draft).unwrap()).unwrap();
    value["instance"].clone()
}

#[test]
fn the_catalog_lists_each_role_alone() {
    let all: Value =
        serde_json::from_str(&stdout(&["document", "schemas", "--format", "json"])).unwrap();
    let all = all["entries"].as_array().unwrap().clone();
    let mut seen = 0;
    for (filter, roles) in [
        ("input", &["input"][..]),
        ("output", &["output"]),
        ("both", &["both"]),
        ("record", &["record"]),
        ("stream", &["stream_row", "stream_header"]),
        ("legacy", &["legacy"]),
    ] {
        let listing: Value = serde_json::from_str(&stdout(&[
            "document", "schemas", "--role", filter, "--format", "json",
        ]))
        .unwrap();
        let entries = listing["entries"].as_array().unwrap();
        assert!(!entries.is_empty(), "{filter}");
        assert!(
            entries
                .iter()
                .all(|e| roles.contains(&e["role"].as_str().unwrap())),
            "{filter}: {listing}"
        );
        let expected = all
            .iter()
            .filter(|e| roles.contains(&e["role"].as_str().unwrap()))
            .count();
        assert_eq!(entries.len(), expected, "{filter}");
        seen += entries.len();
    }
    assert_eq!(seen, all.len(), "every entry has one of the filtered roles");
    // The text listing says how each is built.
    let text = stdout(&["document", "schemas"]);
    assert!(text.contains("build with mantra model"), "{text}");
    assert!(text.contains("read-only"), "{text}");
}

#[test]
fn values_by_flag_are_written_as_given_or_refused_by_name() {
    let dir = scratch("values");
    let draft = dir.join("request.draft.json");
    stdout(&[
        "document",
        "new",
        "--schema",
        "vpc-request",
        "--draft",
        s(&draft),
    ]);
    let d = s(&draft);
    // The largest unsigned 64-bit integer is written exactly, as an integer.
    stdout(&[
        "document",
        "set",
        d,
        "/minimum_records",
        "--number=18446744073709551615",
    ]);
    assert_eq!(instance(&draft)["minimum_records"], 18446744073709551615u64);
    stdout(&["document", "set", d, "/minimum_records", "--integer=7"]);
    assert_eq!(instance(&draft)["minimum_records"], 7);
    let error = refused(&["document", "set", d, "/minimum_records", "--integer=-5"]);
    assert!(error.contains("format uint holds 0 to"), "{error}");
    let error = refused(&[
        "document",
        "set",
        d,
        "/minimum_records",
        "--integer=99999999999999999999",
    ]);
    assert!(error.contains("not an integer within 64 bits"), "{error}");
    let error = refused(&["document", "set", d, "/minimum_records", "--boolean=true"]);
    assert!(error.contains("a boolean cannot go here"), "{error}");
    let error = refused(&["document", "set", d, "/minimum_records", "--object"]);
    assert!(error.contains("a object cannot go here"), "{error}");

    // A subtree imported from a file, as its JSON.
    let quantiles = dir.join("quantiles.json");
    fs::write(&quantiles, b"[0.1, 0.5, 0.9]").unwrap();
    let report: Value = serde_json::from_str(&stdout(&[
        "document",
        "import",
        d,
        "/quantiles",
        "--json",
        s(&quantiles),
    ]))
    .unwrap();
    assert_eq!(report["operations"][0]["op"], "import");
    assert_eq!(
        instance(&draft)["quantiles"],
        serde_json::json!([0.1, 0.5, 0.9])
    );

    // The text status names what is missing, with the alternatives of a choice.
    // An incomplete draft's status is a failed exit.
    let output = mantra(&["document", "status", d, "--format", "text"]);
    assert!(!output.status.success());
    let text = String::from_utf8(output.stdout).unwrap();
    assert!(
        text.starts_with("vpc-request (mantra.vpc-request/v1alpha1): incomplete"),
        "{text}"
    );
    assert!(
        text.contains("missing /binning (choice): one of edges, equal_count, distinct_x, binless"),
        "{text}"
    );
    assert!(text.contains("missing /interval (number)"), "{text}");
}

#[test]
fn check_reads_as_text_and_refuses_a_repeated_context() {
    let text = stdout(&[
        "document",
        "check",
        "--file",
        VPC_BINLESS,
        "--format",
        "text",
    ]);
    assert!(
        text.starts_with("vpc-request (mantra.vpc-request/v1alpha1): passed"),
        "{text}"
    );
    assert!(
        text.contains("context: not_run (no context supplied"),
        "{text}"
    );
    let error = refused(&[
        "document",
        "check",
        "--file",
        VPC_BINLESS,
        "--context",
        "model=a.json",
        "--context",
        "model=b.json",
    ]);
    assert!(error.contains("--context model is given twice"), "{error}");
}

#[test]
fn an_older_version_is_not_opened_and_a_stale_digest_writes_nothing() {
    let dir = scratch("refusals");
    let error = refused(&[
        "document",
        "open",
        "--file",
        "fixtures/transit_multi_dose.events.json",
        "--draft",
        s(&dir.join("events.draft.json")),
    ]);
    assert!(error.contains("an older version"), "{error}");
    assert!(error.contains("mantra document migrate"), "{error}");

    let draft = dir.join("request.draft.json");
    stdout(&[
        "document",
        "open",
        "--file",
        VPC_BINLESS,
        "--draft",
        s(&draft),
    ]);
    let out = dir.join("request.json");
    let error = refused(&[
        "document",
        "export",
        s(&draft),
        "--output",
        s(&out),
        "--expect-digest",
        "0000",
    ]);
    assert!(error.contains("0000"), "{error}");
    assert!(!out.exists());
    let mut names: Vec<String> = fs::read_dir(&dir)
        .unwrap()
        .map(|e| e.unwrap().file_name().to_string_lossy().into_owned())
        .collect();
    names.sort();
    assert_eq!(names, ["request.draft.json"]);
}
