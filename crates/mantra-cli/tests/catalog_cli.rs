//! Commands that print a catalog or answer a declared question with no fit, through the binary:
//! `mantra commands` (issue #430), `mantra references` in each format (issue #427) and `mantra
//! structural-identifiability` (issue #329, slice 5, `docs/structural-identifiability.md`).

use std::path::PathBuf;
use std::process::{Command, Output};

const BINDING: &str = "fixtures/reactions/binding.model.json";
const STRUCTURAL: &str = "validation/r_cli_parity/fixtures/qsp/structural.request.json";

fn root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..")
}

fn mantra(args: &[&str]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_mantra"))
        .current_dir(root())
        .args(args)
        .output()
        .unwrap()
}

fn stdout(args: &[&str]) -> String {
    let output = mantra(args);
    assert!(
        output.status.success(),
        "{args:?}: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    String::from_utf8(output.stdout).unwrap()
}

fn scratch(name: &str) -> PathBuf {
    let dir =
        std::env::temp_dir().join(format!("mantra-catalog-cli-{}-{name}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

/// `mantra commands` prints the parser's own catalog, the one the library returns.
#[test]
fn commands_prints_the_parsers_catalog() {
    let printed: serde_json::Value = serde_json::from_str(&stdout(&["commands"])).unwrap();
    let spec = serde_json::to_value(mantra_cli::command_spec()).unwrap();
    assert_eq!(printed, spec);
    let names: Vec<&str> = printed["commands"]
        .as_array()
        .unwrap()
        .iter()
        .filter_map(|c| c["name"].as_str())
        .collect();
    assert!(names.contains(&"references") && names.contains(&"structural-identifiability"));
}

/// `mantra --version --verbose` says which build the binary is (issue #465), as `mantra commands`
/// does, and `--version` alone prints the one line it always has.
#[test]
fn the_verbose_version_is_the_catalogs_build() {
    let spec = mantra_cli::command_spec();
    let build = &spec["build"];
    let version = spec["version"].as_str().unwrap();
    assert_eq!(stdout(&["--version"]), format!("mantra {version}\n"));
    let on: Vec<&str> = [
        ("device-cuda", cfg!(feature = "device-cuda")),
        ("kernel-jit", cfg!(feature = "kernel-jit")),
        ("model-text", cfg!(feature = "model-text")),
    ]
    .iter()
    .filter_map(|(name, on)| on.then_some(*name))
    .collect();
    let features = if on.is_empty() {
        "none".to_string()
    } else {
        on.join(", ")
    };
    let expected = format!(
        "mantra {version}\ncommit: {}\ntree: {}\nfeatures: {}\nsurface: {}\n",
        build["commit"].as_str().unwrap(),
        build["tree"].as_str().unwrap(),
        features,
        spec["surface"].as_str().unwrap()
    );
    for args in [["--version", "--verbose"], ["-v", "-V"]] {
        assert_eq!(stdout(&args), expected);
    }
    // Known in a repository, `unknown` out of one, and never anything else.
    let commit = build["commit"].as_str().unwrap();
    let hash = commit.len() >= 40 && commit.chars().all(|c| c.is_ascii_hexdigit());
    assert!(hash || (commit == "unknown" && build["tree"] == "unknown"));
}

/// `mantra references` renders the method credits as text, JSON, BibTeX or the references
/// README; the README takes no query, and refuses one by name.
#[test]
fn references_render_in_every_format() {
    let json: serde_json::Value =
        serde_json::from_str(&stdout(&["references", "--format", "json"])).unwrap();
    assert_eq!(json["schema_version"], "mantra.references/v1alpha1");
    assert!(json["query"].is_null());
    assert!(json["methods"]
        .as_array()
        .unwrap()
        .iter()
        .any(|m| m["name"] == "LaplaceContinuous"));
    let one: serde_json::Value =
        serde_json::from_str(&stdout(&["references", "saem", "--format", "json"])).unwrap();
    assert_eq!(one["query"], "saem");
    assert_eq!(one["methods"].as_array().unwrap().len(), 1);
    assert_eq!(one["methods"][0]["name"], "StochasticApproximationEm");

    let text = stdout(&["references", "saem"]);
    assert!(
        text.starts_with("saem: Stochastic approximation EM"),
        "{text}"
    );
    assert!(text.contains("mantra fit --optimizer saem"), "{text}");

    let bibtex = stdout(&["references", "--format", "bibtex"]);
    assert!(
        bibtex.starts_with('@') && bibtex.contains("author = {"),
        "{bibtex}"
    );

    let markdown = stdout(&["references", "--format", "markdown"]);
    let readme = std::fs::read_to_string(root().join("docs/references/README.md")).unwrap();
    assert_eq!(markdown.trim_end(), readme.trim_end());
    let output = mantra(&["references", "saem", "--format", "markdown"]);
    assert!(!output.status.success());
    assert!(String::from_utf8_lossy(&output.stderr)
        .contains("`--format markdown` renders every method's credits"));
}

/// `mantra structural-identifiability` answers the noise-free question for the declared
/// parameters, written to `--output`; a held parameter is known and leaves the question, and a
/// request naming it is refused by name.
#[test]
fn structural_identifiability_reads_its_request_and_the_held_parameters() {
    let report: serde_json::Value = serde_json::from_str(&stdout(&[
        "structural-identifiability",
        BINDING,
        "--request",
        STRUCTURAL,
    ]))
    .unwrap();
    assert_eq!(
        report["schema_version"],
        "mantra.structural-identifiability-report/v1alpha1"
    );
    assert_eq!(report["rank"], 2);
    assert_eq!(report["all_locally_identifiable"], true);

    let dir = scratch("structural");
    let held = dir.join("held.json");
    std::fs::write(
        &held,
        br#"{"schema_version": "mantra.held-parameter-request/v1alpha1",
             "held": [{"kind": "parameter", "id": "KOFF"}]}"#,
    )
    .unwrap();
    let mut request: serde_json::Value =
        serde_json::from_slice(&std::fs::read(root().join(STRUCTURAL)).unwrap()).unwrap();
    request["parameters"] = serde_json::json!(["KON"]);
    let only_kon = dir.join("kon.json");
    std::fs::write(&only_kon, serde_json::to_vec(&request).unwrap()).unwrap();
    let out = dir.join("report.json");
    stdout(&[
        "structural-identifiability",
        BINDING,
        "--request",
        only_kon.to_str().unwrap(),
        "--held-request",
        held.to_str().unwrap(),
        "--output",
        out.to_str().unwrap(),
    ]);
    let report: serde_json::Value = serde_json::from_slice(&std::fs::read(&out).unwrap()).unwrap();
    assert_eq!(report["rank"], 1);
    assert_eq!(report["unknowns"].as_array().unwrap().len(), 1);
    assert_eq!(report["unknowns"][0]["id"], "KON");

    let output = mantra(&[
        "structural-identifiability",
        BINDING,
        "--request",
        STRUCTURAL,
        "--held-request",
        held.to_str().unwrap(),
    ]);
    assert!(!output.status.success());
    assert!(String::from_utf8_lossy(&output.stderr)
        .contains("`KOFF` is not a structural parameter of the model"));
}
