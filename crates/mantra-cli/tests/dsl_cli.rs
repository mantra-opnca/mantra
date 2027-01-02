//! Issue #503: `mantra dsl` through the binary. What a command prints, what it writes, and that a
//! document with an error writes nothing.
#![cfg(feature = "model-text")]

use serde_json::Value;
use std::fs;
use std::io::{BufRead, BufReader, Write};
use std::path::{Path, PathBuf};
use std::process::{Command, Output, Stdio};

const MODEL: &str = "examples/models/one-compartment-iv-bolus/model.json";

fn root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..")
}

fn dsl(args: &[&str]) -> Command {
    let mut command = Command::new(env!("CARGO_BIN_EXE_mantra"));
    command.current_dir(root()).arg("dsl").args(args);
    command
}

fn run(args: &[&str]) -> Output {
    dsl(args).output().unwrap()
}

/// `args` with `text` on standard input.
fn piped(args: &[&str], text: &str) -> Output {
    let mut child = dsl(args)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    child
        .stdin
        .take()
        .unwrap()
        .write_all(text.as_bytes())
        .unwrap();
    child.wait_with_output().unwrap()
}

fn out(output: &Output) -> String {
    String::from_utf8(output.stdout.clone()).unwrap()
}

fn err(output: &Output) -> String {
    String::from_utf8_lossy(&output.stderr).into_owned()
}

/// The standard output of a command that must succeed.
fn good(args: &[&str]) -> String {
    let output = run(args);
    assert!(output.status.success(), "{args:?}: {}", err(&output));
    out(&output)
}

/// A directory of one test, removed with it.
struct Dir(PathBuf);

impl Dir {
    fn new(name: &str) -> Self {
        let path = std::env::temp_dir().join(format!("mantra-dsl-{}-{name}", std::process::id()));
        let _ = fs::remove_dir_all(&path);
        fs::create_dir_all(&path).unwrap();
        Self(path)
    }

    fn path(&self, name: &str) -> String {
        self.0.join(name).display().to_string()
    }

    fn write(&self, name: &str, text: &str) -> String {
        fs::write(self.0.join(name), text).unwrap();
        self.path(name)
    }

    fn names(&self) -> Vec<String> {
        names_in(&self.0)
    }
}

/// The names in a directory, in order.
fn names_in(directory: &Path) -> Vec<String> {
    let mut names: Vec<String> = fs::read_dir(directory)
        .unwrap()
        .map(|e| e.unwrap().file_name().into_string().unwrap())
        .collect();
    names.sort();
    names
}

impl Drop for Dir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn digest(package: &[u8]) -> String {
    mantra_api::model::load_model_package(package)
        .unwrap()
        .package
        .canonical_digest()
        .unwrap()
}

/// The example's document with a name nothing declares, after a line that is not ASCII.
fn broken() -> (String, usize) {
    let text = good(&["export", MODEL]);
    let clearance = text.find("Clearance = CL_i").expect("the example's row");
    let text = format!(
        "# d\u{e9}bit\n{}Clearance = CL_j{}",
        &text[..clearance],
        &text[clearance + "Clearance = CL_i".len()..]
    );
    let at = text.find("CL_j").unwrap();
    (text, at)
}

#[test]
fn a_package_goes_to_a_document_and_back() {
    let dir = Dir::new("round");
    let document = dir.path("one.mantra");
    good(&["export", MODEL, "--output", &document]);
    assert_eq!(
        fs::read_to_string(&document).unwrap(),
        good(&["export", MODEL])
    );
    let package = dir.path("one.json");
    good(&["build", &document, "-o", &package]);
    let original = fs::read(root().join(MODEL)).unwrap();
    assert_eq!(digest(&fs::read(&package).unwrap()), digest(&original));
    // Standard input and standard output say the same.
    let text = fs::read_to_string(&document).unwrap();
    let streamed = piped(&["build", "-"], &text);
    assert_eq!(streamed.stdout, fs::read(&package).unwrap());
    let exported = piped(&["export", "-"], &fs::read_to_string(&package).unwrap());
    assert_eq!(out(&exported), text);
    // The outcome names the hash the binary gives the package itself.
    let checked = good(&["check", &document]);
    let hash = mantra_api::model::load_model_package(&original)
        .unwrap()
        .package
        .semantic_hash()
        .unwrap();
    assert!(
        checked.contains(&format!("compiles, semantic hash {hash}")),
        "{checked}"
    );
}

#[test]
fn a_document_with_an_error_writes_nothing_and_says_where() {
    let dir = Dir::new("error");
    let (text, at) = broken();
    let document = dir.write("bad.mantra", &text);
    let built = run(&["build", &document, "-o", &dir.path("bad.json")]);
    assert_eq!(built.status.code(), Some(1));
    assert!(built.stdout.is_empty());
    assert!(err(&built).contains("[undeclared_name]"), "{}", err(&built));
    assert_eq!(dir.names(), ["bad.mantra"]);
    // An error replaces no file either.
    let kept = dir.write("kept.json", "kept");
    let over = run(&["build", &document, "-o", &kept, "--overwrite"]);
    assert_eq!(over.status.code(), Some(1));
    assert_eq!(fs::read_to_string(&kept).unwrap(), "kept");

    let checked = run(&["check", &document, "--format", "json"]);
    assert_eq!(checked.status.code(), Some(1));
    let report: Value = serde_json::from_slice(&checked.stdout).unwrap();
    assert_eq!(report["schema_version"], "mantra.model-text-check/v1alpha1");
    assert_eq!(report["status"], "has_errors");
    assert_eq!(report["source"], document.as_str());
    assert!(report["semantic_hash"].is_null());
    let finding = &report["diagnostics"][0];
    assert_eq!(finding["code"], "undeclared_name");
    assert_eq!(finding["severity"], "error");
    assert_eq!(finding["place"]["bytes"]["start"], at);
    assert_eq!(finding["place"]["bytes"]["end"], at + 4);
    let line = text[..at].matches('\n').count() + 1;
    let column = text[..at].lines().last().unwrap().chars().count() + 1;
    assert_eq!(finding["place"]["start"]["line"], line);
    assert_eq!(finding["place"]["start"]["column"], column);
    assert_eq!(finding["place"]["end"]["column"], column + 4);
    assert_eq!(finding["suggestions"][0]["replacement"], "CL_i");
}

#[test]
fn a_second_declaration_is_reported_with_the_place_of_the_first() {
    let twice = "Model twice\n\nStructural parameters\n    CL = 5 [L/h] positive\n    CL = 6 [L/h] positive\n";
    let checked = piped(&["check", "-", "--format", "json"], twice);
    let report: Value = serde_json::from_slice(&checked.stdout).unwrap();
    assert_eq!(report["source"], "<stdin>");
    let finding = report["diagnostics"]
        .as_array()
        .unwrap()
        .iter()
        .find(|d| d["code"] == "duplicate_declaration")
        .expect("the second declaration is reported");
    assert_eq!(finding["place"]["start"]["line"], 5);
    assert_eq!(finding["related"][0]["place"]["start"]["line"], 4);
    let human = piped(&["check", "-"], twice);
    assert_eq!(human.status.code(), Some(1));
    assert!(out(&human).contains("<stdin>:5:"), "{}", out(&human));
    assert!(
        out(&human).contains("<stdin>: no model, "),
        "{}",
        out(&human)
    );
}

#[test]
fn an_output_is_never_the_input_and_replaces_a_file_only_when_told() {
    let dir = Dir::new("overwrite");
    let document = dir.write("one.mantra", &good(&["export", MODEL]));
    let same = run(&["build", &document, "-o", &document, "--overwrite"]);
    assert!(!same.status.success());
    assert!(err(&same).contains("is the file being read"));
    assert_eq!(
        fs::read_to_string(&document).unwrap(),
        good(&["export", MODEL])
    );
    let package = dir.write("one.json", "old");
    let refused = run(&["build", &document, "-o", &package]);
    assert!(err(&refused).contains("pass --overwrite to replace it"));
    assert_eq!(fs::read_to_string(&package).unwrap(), "old");
    good(&["build", &document, "-o", &package, "--overwrite"]);
    digest(&fs::read(&package).unwrap());
}

#[test]
fn fmt_shows_checks_and_writes_the_layout() {
    let dir = Dir::new("fmt");
    let laid_out = good(&["export", MODEL]);
    let row = laid_out
        .lines()
        .find(|line| line.trim_start().starts_with("Clearance = "))
        .unwrap();
    let squeezed = laid_out.replace(row, &row.trim_start().replace(" = ", "="));
    let document = dir.write("one.mantra", &squeezed);
    assert_eq!(good(&["fmt", &document]), laid_out);
    let check = run(&["fmt", &document, "--check"]);
    assert_eq!(check.status.code(), Some(1));
    assert_eq!(out(&check), format!("{document}: would change\n"));
    let diff = good(&["fmt", &document, "--diff"]);
    assert!(diff.contains(&format!("\n+{row}\n")), "{diff}");
    assert!(diff.contains(&format!("\n-{}\n", row.trim_start().replace(" = ", "="))));
    assert_eq!(fs::read_to_string(&document).unwrap(), squeezed);

    // A link stays a link: its file is what is rewritten.
    #[cfg(unix)]
    let named = {
        let link = dir.path("link.mantra");
        std::os::unix::fs::symlink(&document, &link).unwrap();
        link
    };
    #[cfg(not(unix))]
    let named = document.clone();
    good(&["fmt", &named, "--write"]);
    assert_eq!(fs::read_to_string(&document).unwrap(), laid_out);
    #[cfg(unix)]
    assert!(fs::symlink_metadata(&named)
        .unwrap()
        .file_type()
        .is_symlink());
    assert!(run(&["fmt", &document, "--check"]).status.success());
    assert!(good(&["fmt", &document, "--diff"]).is_empty());

    // A row that cannot be read is said to be left as it is.
    let kept = piped(
        &["fmt", "-"],
        "Model one\n\nStructural parameters\n    CL = (5 [L/h\n",
    );
    assert!(
        err(&kept).contains("<stdin>: left as written: line 4"),
        "{}",
        err(&kept)
    );
    let streamed = piped(&["fmt", "-", "--write"], "");
    assert!(err(&streamed).contains("`--write` rewrites a file"));
}

#[test]
fn the_reference_page_is_the_committed_one() {
    assert_eq!(
        good(&["reference"]),
        fs::read_to_string(root().join("docs/model-text-reference.md")).unwrap()
    );
}

/// The process of a watch, stopped with the test.
struct Watching(std::process::Child);

impl Drop for Watching {
    fn drop(&mut self) {
        let _ = self.0.kill();
        let _ = self.0.wait();
    }
}

#[test]
fn a_watch_prints_the_batch_report_of_each_new_text() {
    let dir = Dir::new("watch");
    let (bad, _) = broken();
    let document = dir.write("one.mantra", &good(&["export", MODEL]));
    let mut child = dsl(&["check", &document, "--format", "json", "--watch"])
        .stdout(Stdio::piped())
        .spawn()
        .unwrap();
    let lines = BufReader::new(child.stdout.take().unwrap());
    let _watching = Watching(child);
    let (send, seen) = std::sync::mpsc::channel();
    std::thread::spawn(move || {
        for line in lines.lines().map_while(Result::ok) {
            if send.send(line).is_err() {
                return;
            }
        }
    });
    let next = |revision: u64| -> Value {
        let line = seen
            .recv_timeout(std::time::Duration::from_secs(60))
            .expect("a report");
        let live: Value = serde_json::from_str(&line).unwrap();
        // The live report is the batch one, but for which text it is.
        let mut batch: Value =
            serde_json::from_slice(&run(&["check", &document, "--format", "json"]).stdout).unwrap();
        batch["revision"] = revision.into();
        assert_eq!(live, batch);
        live
    };
    assert_eq!(next(1)["status"], "compiles");
    // A rename puts the new text there whole, as an editor's save does.
    let replace = |text: &str| {
        let new = dir.write("new", text);
        fs::rename(new, Path::new(&document)).unwrap();
    };
    replace(&bad);
    let report = next(2);
    assert_eq!(report["status"], "has_errors");
    assert!(report["semantic_hash"].is_null());
    replace(&good(&["export", MODEL]));
    assert_eq!(next(3)["status"], "compiles");

    let stream = piped(&["check", "-", "--watch"], "");
    assert!(err(&stream).contains("standard input is read once"));
}

const SIMPLE: &str = "validation/basic/fixtures/simple_initial.model.json";
const SIMPLE_EVENTS: &str = "validation/basic/fixtures/simple_population.events.json";

const REQUESTS: &str = "
Held parameters fixed_ka
    Parameter = Ka

Population prior volume
    Parameter = V
    Measure = natural
    Distribution = normal
    Mean = 20
    SD = 2
    Support = truncate to parameter domain

Build plain
    Held parameters = none

Build steady
    Held parameters = fixed_ka
    Population prior = volume
";

/// The simple population's document with `rest` after it.
fn simple(dir: &Dir, rest: &str) -> String {
    dir.write(
        "simple.mantra",
        &format!("{}{rest}", good(&["export", SIMPLE])),
    )
}

fn json(path: &str) -> Value {
    serde_json::from_slice(&fs::read(path).unwrap_or_else(|e| panic!("{path}: {e}"))).unwrap()
}

fn sha256(path: &str) -> String {
    mantra_api::bundle::compute_sha256(&fs::read(path).unwrap())
}

#[test]
fn a_build_goes_to_a_directory_that_says_how_to_fit_it() {
    let dir = Dir::new("out-dir");
    let document = simple(&dir, REQUESTS);
    let target = dir.path("my run");
    let output = run(&[
        "build",
        &document,
        "--build",
        "steady",
        "--out-dir",
        &target,
        "--events",
        SIMPLE_EVENTS,
    ]);
    assert!(output.status.success(), "{}", err(&output));
    assert!(err(&output).contains("built `steady`, named by --build: Held parameters fixed_ka"));
    let file = |name: &str| format!("{target}/{name}");
    let manifest = json(&file("manifest.json"));
    assert_eq!(
        manifest["schema_version"],
        "mantra.model-text-build/v1alpha1"
    );
    assert_eq!(manifest["document"]["sha256"], sha256(&document));
    assert_eq!(manifest["build"]["name"], "steady");
    assert_eq!(manifest["build"]["chosen_by"], "name");
    // No recipe read the events, so they are what the fit takes and nothing the build did.
    assert_eq!(manifest["build_inputs"], serde_json::json!([]));
    let artifacts = manifest["artifacts"].as_array().unwrap();
    let roles: Vec<&Value> = artifacts.iter().map(|a| &a["role"]).collect();
    assert_eq!(roles, ["model", "held_parameters", "population_prior"]);
    for artifact in artifacts {
        let path = file(artifact["path"].as_str().unwrap());
        assert_eq!(artifact["sha256"], sha256(&path));
    }
    // The package is the document's own; the requests are no part of it.
    assert_eq!(
        digest(&fs::read(file("model.json")).unwrap()),
        digest(&fs::read(root().join(SIMPLE)).unwrap())
    );
    let printed = out(&output);
    assert_eq!(
        printed.trim(),
        format!(
            "mantra fit '{target}/model.json' {SIMPLE_EVENTS} --held-request '{target}/held.json' \
             --population-prior '{target}/prior.json'"
        )
    );
    // The command runs as it is given.
    let words: Vec<&str> = manifest["fit_command"]
        .as_array()
        .unwrap()
        .iter()
        .map(|w| w.as_str().unwrap())
        .collect();
    let fitted = Command::new(env!("CARGO_BIN_EXE_mantra"))
        .current_dir(root())
        .args(&words[1..])
        .args(["--max-iterations", "2"])
        .output()
        .unwrap();
    let fit: Value =
        serde_json::from_slice(&fitted.stdout).unwrap_or_else(|e| panic!("{e}: {}", err(&fitted)));
    let text = fit.to_string();
    assert!(text.contains("map(LaplaceContinuous)"), "the prior is read");
    let ka = fit["model"]["parameters"][2].clone();
    assert_eq!(
        (ka["id"].as_str(), ka["value"].as_f64()),
        (Some("Ka"), Some(1.1))
    );
}

#[test]
fn a_directory_is_replaced_only_where_this_command_wrote_all_of_it() {
    let dir = Dir::new("replace");
    let document = simple(&dir, REQUESTS);
    let target = dir.path("run");
    let steady = [
        "build",
        &document,
        "--build",
        "steady",
        "--out-dir",
        &target,
    ];
    good(&steady);
    let again = run(&steady);
    assert!(
        err(&again).contains("pass --overwrite to replace it"),
        "{}",
        err(&again)
    );
    // A build with fewer files leaves none of the last one's behind.
    let plain = [
        "build",
        &document,
        "--build",
        "plain",
        "--out-dir",
        &target,
        "--overwrite",
    ];
    good(&plain);
    assert_eq!(
        names_in(Path::new(&target)),
        ["manifest.json", "model.json"]
    );
    fs::write(format!("{target}/notes.txt"), "mine").unwrap();
    let refused = run(&plain);
    assert!(
        err(&refused).contains("also has notes.txt"),
        "{}",
        err(&refused)
    );
    let other = dir.path("other");
    fs::create_dir(&other).unwrap();
    // An empty directory is taken as it is.
    good(&["build", &document, "--out-dir", &other]);
    fs::write(format!("{other}/manifest.json"), "{}").unwrap();
    let refused = run(&["build", &document, "--out-dir", &other, "--overwrite"]);
    assert!(err(&refused).contains("is not a directory `mantra dsl build` wrote"));
    let refused = run(&["build", &document, "--out-dir", &document, "--overwrite"]);
    assert!(
        err(&refused).contains("names a directory"),
        "{}",
        err(&refused)
    );
    // An error leaves the directory, and nothing beside it.
    let broken = dir.write(
        "broken.mantra",
        &fs::read_to_string(&document)
            .unwrap()
            .replace("Mean = 20", "Mean = -20 kg"),
    );
    let failed = run(&[
        "build",
        &broken,
        "--build",
        "steady",
        "--out-dir",
        &dir.path("never"),
    ]);
    assert_eq!(failed.status.code(), Some(1));
    assert!(err(&failed).contains("nothing was built"));
    assert_eq!(
        dir.names(),
        ["broken.mantra", "other", "run", "simple.mantra"]
    );
}

#[test]
fn a_model_alone_says_what_it_leaves_behind_and_a_missing_build_is_named() {
    let dir = Dir::new("alone");
    let document = simple(&dir, REQUESTS);
    let alone = run(&["build", &document, "--build", "steady"]);
    assert!(alone.status.success());
    digest(&alone.stdout);
    assert!(
        err(&alone).contains("leaves out held parameters and a population prior of `steady`"),
        "{}",
        err(&alone)
    );
    let base = run(&["build", &document]);
    assert!(err(&base).contains("built `base`, the model as written"));
    assert!(!err(&base).contains("warning"), "{}", err(&base));
    let unknown = run(&["build", &document, "--build", "stedy"]);
    assert!(!unknown.status.success());
    assert!(
        err(&unknown).contains("there is base, plain, steady"),
        "{}",
        err(&unknown)
    );

    let table = good(&["builds", &document]);
    let lines: Vec<&str> = table.lines().collect();
    assert_eq!(
        lines[3],
        "steady  simple-population-initial  held (Ka), prior (volume)  \u{2014}"
    );
    let listed: Value =
        serde_json::from_str(&good(&["builds", &document, "--format", "json"])).unwrap();
    assert_eq!(listed["builds"][0]["default"], true);
    // The owner of priors refuses one here, and the check places it.
    let text = fs::read_to_string(&document).unwrap();
    let bad = piped(&["check", "-"], &text.replace("SD = 2", "SD = -2"));
    assert_eq!(bad.status.code(), Some(1));
    assert!(out(&bad).contains("error [prior]"), "{}", out(&bad));
    assert!(out(&bad).contains("the model compiles"), "{}", out(&bad));
    let bad = piped(
        &["builds", "-"],
        &text.replace("SD = 2", "SD = 2\n    Colour = red"),
    );
    assert!(out(&bad).contains("steady (has an error)"), "{}", out(&bad));
    assert!(err(&bad).contains("`mantra dsl check` says where"));
}

#[test]
fn a_frem_build_is_what_frem_construct_makes() {
    const BASE: &str = "examples/models/one-compartment-oral/model.json";
    const EVENTS: &str = "fixtures/frem/one_compartment_oral_frem.events.json";
    let dir = Dir::new("frem");
    let recipe = "
Construct FREM size
    Covariate WT = log, reference 70
    Covariate AGE = identity, reference 40, effect age, mean mean_age
    Targets = ETA_CL, ETA_V
    Hold response covariance = yes

Build frem
    Construct FREM = size
";
    let document = dir.write(
        "frem.mantra",
        &format!("{}{recipe}", good(&["export", BASE])),
    );
    let target = dir.path("run");
    let without = run(&["build", &document, "--build", "frem", "--out-dir", &target]);
    assert!(
        err(&without).contains("add --events EVENTS.json"),
        "{}",
        err(&without)
    );
    let made = run(&[
        "build",
        &document,
        "--build",
        "frem",
        "--out-dir",
        &target,
        "--events",
        EVENTS,
    ]);
    assert!(made.status.success(), "{}", err(&made));
    assert!(
        err(&made).contains("`age`: the Gaussian coordinate of AGE"),
        "{}",
        err(&made)
    );

    let request = serde_json::json!({
        "schema_version": "mantra.frem-construction-request/v1alpha1",
        "covariates": [
            {"covariate": "WT", "transform": {"kind": "log", "reference": 70.0}},
            {"covariate": "AGE", "transform": {"kind": "identity", "reference": 40.0},
             "effect": "age", "mean": "mean_age"},
        ],
        "targets": ["ETA_CL", "ETA_V"],
        "hold_response_covariance": true,
    });
    let request = dir.write("request.json", &request.to_string());
    let (package, held) = (dir.path("direct.json"), dir.path("direct-held.json"));
    let direct = Command::new(env!("CARGO_BIN_EXE_mantra"))
        .current_dir(root())
        .args(["frem", "construct", BASE, EVENTS, "--request", &request])
        .args(["--package", &package, "--held-output", &held])
        .output()
        .unwrap();
    assert!(direct.status.success(), "{}", err(&direct));
    assert_eq!(
        digest(&fs::read(format!("{target}/model.json")).unwrap()),
        digest(&fs::read(&package).unwrap())
    );
    assert_eq!(json(&format!("{target}/held.json")), json(&held));
    let manifest = json(&format!("{target}/manifest.json"));
    assert_eq!(manifest["build_inputs"][0]["role"], "events");
    let artifacts = manifest["artifacts"].as_array().unwrap();
    let report = artifacts.iter().find(|a| a["role"] == "frem_construction");
    let report = report.unwrap();
    // The construction's report is no input of a fit.
    assert_eq!(report["used_by"], serde_json::json!([]));
    assert!(!out(&made).contains("report"), "{}", out(&made));
}

#[test]
fn an_expansion_build_is_what_model_expand_makes() {
    let dir = Dir::new("expand");
    let fixtures = root().join("validation/model_macros/fixtures");
    fs::create_dir(dir.0.join("modules")).unwrap();
    for name in [
        "base.model.json",
        "mixed_absorption.source.json",
        "modules/k0ka.lua",
        "modules/peripheral.lua",
    ] {
        fs::copy(fixtures.join(name), dir.0.join(name)).unwrap();
    }
    // A source and the document that says the model it pins.
    let example = "examples/models/allometry-maturation/model.json";
    fs::copy(root().join(example), dir.0.join("pinned.json")).unwrap();
    let source = serde_json::json!({
        "schema_version": "mantra.model-source/v1alpha1",
        "base": {"path": "pinned.json", "sha256": sha256(&dir.path("pinned.json"))},
        "modules": [{
            "id": "peripheral", "version": "2.1.0", "path": "modules/peripheral.lua",
            "sha256": sha256(&dir.path("modules/peripheral.lua")),
        }],
        "calls": [{
            "namespace": "P2", "module": "peripheral", "changes": ["PK"],
            "arguments": {
                "clearance": {"value": 0.9, "unit": "L/h"}, "volume": {"value": 20.0, "unit": "L"},
            },
        }],
    });
    let source = dir.write("own.source.json", &source.to_string());
    let direct = dir.path("direct.json");
    let expanded = Command::new(env!("CARGO_BIN_EXE_mantra"))
        .current_dir(root())
        .args(["model", "expand", &source, "--output", &direct])
        .output()
        .unwrap();
    assert!(expanded.status.success(), "{}", err(&expanded));
    let own = "Expand model more\n    Source = \"own.source.json\"\n\n\
               Build more\n    Expand model = more\n";
    let document = dir.write(
        "whole.mantra",
        &format!("{}\n{own}", good(&["export", example])),
    );
    // The source is found beside the document, wherever the command runs.
    let made = good(&["build", &document, "--build", "more"]);
    assert_eq!(digest(made.as_bytes()), digest(&fs::read(&direct).unwrap()));

    let recipe = "Expand model mixed\n    Source = \"mixed_absorption.source.json\"\n\n\
                  Build mixed\n    Expand model = mixed\n";
    let expected = fs::read(fixtures.join("hand_written.model.json")).unwrap();
    let hash = |bytes: &[u8]| {
        let loaded = mantra_api::model::load_model_package(bytes).unwrap();
        loaded.package.semantic_hash().unwrap()
    };
    // A document with no model has the source's, here one that compiles only when expanded.
    let document = dir.write("only.mantra", recipe);
    let made = good(&["build", &document]);
    assert_eq!(hash(made.as_bytes()), hash(&expected));
    let target = dir.path("run");
    good(&["build", &dir.path("only.mantra"), "--out-dir", &target]);
    let manifest = json(&format!("{target}/manifest.json"));
    assert_eq!(manifest["build"]["chosen_by"], "only");
    let source = &manifest["build_inputs"][0];
    assert_eq!(source["role"], "model_source");
    assert_eq!(
        source["sha256"],
        sha256(&dir.path("mixed_absorption.source.json"))
    );
    let checked = good(&["check", &dir.path("only.mantra")]);
    assert!(
        checked.contains("no model of its own, 1 build"),
        "{checked}"
    );
    let over = run(&[
        "build",
        &dir.path("only.mantra"),
        "-o",
        &dir.path("mixed_absorption.source.json"),
        "--overwrite",
    ]);
    assert!(
        err(&over).contains("is the file being read"),
        "{}",
        err(&over)
    );
}

/// How the tests' study is fitted, and the events it names beside the document.
const STUDY: &str = "
Data
    Events = \"data/events.json\"

Fit settings
    Max iterations = 2
    Uncertainty = none

Fit settings longer
    Max iterations = 3
";

/// A study of its own directory: the document and the events it names.
fn study(dir: &Dir) -> String {
    fs::create_dir_all(dir.path("data")).unwrap();
    fs::copy(root().join(SIMPLE_EVENTS), dir.path("data/events.json")).unwrap();
    simple(dir, &format!("{REQUESTS}{STUDY}"))
}

fn mantra_in(directory: &Path, args: &[&str]) -> Output {
    let mut command = Command::new(env!("CARGO_BIN_EXE_mantra"));
    command.current_dir(directory).args(args).output().unwrap()
}

#[test]
fn a_fit_of_a_document_is_the_fit_its_build_prints() {
    let dir = Dir::new("fit");
    study(&dir);
    // From the document's own directory, with no path to anything but the document.
    let bundle = dir.path("bundle");
    let fitted = mantra_in(
        &dir.0,
        &[
            "dsl",
            "fit",
            "simple.mantra",
            "--build",
            "steady",
            "--settings",
            "longer",
            "--threads",
            "2",
            "--bundle",
            &bundle,
        ],
    );
    assert!(fitted.status.success(), "{}", err(&fitted));
    let said = err(&fitted);
    assert!(
        said.contains("fit settings `longer`, named by --settings"),
        "{said}"
    );
    let row = said
        .lines()
        .find(|l| l.starts_with("Max iterations"))
        .unwrap();
    assert!(row.contains('3') && row.contains("over"), "{row}");

    // The two steps by hand, from another directory.
    let target = dir.path("by-hand");
    let made = run(&[
        "build",
        &dir.path("simple.mantra"),
        "--build",
        "steady",
        "--settings",
        "longer",
        "--out-dir",
        &target,
    ]);
    assert!(made.status.success(), "{}", err(&made));
    let words = json(&format!("{target}/manifest.json"))["fit_command"].clone();
    let words: Vec<String> = serde_json::from_value(words).unwrap();
    let mut words: Vec<&str> = words[1..].iter().map(String::as_str).collect();
    let by_hand = dir.path("by-hand-bundle");
    words.extend(["--threads", "2", "--bundle", by_hand.as_str()]);
    let second = mantra_in(&root(), &words);
    assert!(second.status.success(), "{}", err(&second));

    for name in ["model.json", "held.json", "prior.json"] {
        let of = |at: &str| fs::read(format!("{at}/{name}")).unwrap();
        assert_eq!(of(&dir.path("builds/steady")), of(&target), "{name}");
    }
    // The record of a run names its own command and time; what it found is the same bytes.
    for name in [
        "configuration.json",
        "estimates.json",
        "subject-results.json",
        "held-request.json",
        "population-prior.json",
        "runtime-policy.json",
        "events.json",
    ] {
        let of = |bundle: &str| fs::read(format!("{bundle}/{name}")).unwrap();
        assert!(of(&bundle) == of(&by_hand), "{name} differs");
    }
    // The run is recorded as the ordinary fit it was.
    let manifest = json(&format!("{bundle}/manifest.json")).to_string();
    assert!(
        manifest.contains("\"cli_args\":[\"mantra\",\"fit\","),
        "{manifest}"
    );
    assert!(!manifest.contains("\"dsl\""), "{manifest}");
}

#[test]
fn a_dry_run_prints_the_fit_and_writes_nothing() {
    let dir = Dir::new("dry-run");
    let document = study(&dir);
    let before = dir.names();
    let fit = ["fit", document.as_str(), "--dry-run"];
    let printed = good(&[&fit[..], &["--build", "steady"]].concat());
    assert!(printed.starts_with("mantra fit "), "{printed}");
    assert!(
        printed.contains("--max-iterations 2 --no-uncertainty"),
        "{printed}"
    );
    assert!(printed.contains("data/events.json"), "{printed}");
    // What is typed stands over the document, the events included.
    let typed = [
        &fit[..1],
        &[
            document.as_str(),
            SIMPLE_EVENTS,
            "--dry-run",
            "--max-iterations",
            "9",
        ],
    ];
    let typed = good(&typed.concat());
    assert!(
        typed.contains(SIMPLE_EVENTS) && typed.contains("--max-iterations 9"),
        "{typed}"
    );
    assert!(!typed.contains("data/events.json"), "{typed}");
    assert_eq!(dir.names(), before);
}

#[test]
fn a_fit_is_refused_before_anything_is_written() {
    let dir = Dir::new("refused");
    let document = study(&dir);
    let refused = |args: &[&str], said: &str| {
        let output = run(args);
        assert!(!output.status.success(), "{args:?}");
        assert!(err(&output).contains(said), "{args:?}: {}", err(&output));
        assert!(!dir.names().contains(&"builds".to_string()), "{args:?}");
    };
    refused(&["fit", &document, "--settings", "nowhere"], "nowhere");
    refused(
        &["fit", &document, "--held-request", "held.json"],
        "`Held parameters`",
    );
    let bare = simple(&dir, REQUESTS);
    refused(&["fit", &bare], "nothing says which events to fit");

    // A build's directory is replaced by the same build and by no other.
    let document = study(&dir);
    let target = dir.path("runs");
    good(&[
        "build",
        &document,
        "--build",
        "steady",
        "--out-dir",
        &target,
    ]);
    let manifest = fs::read(format!("{target}/manifest.json")).unwrap();
    refused(
        &["fit", &document, "--build", "plain", "--out-dir", &target],
        "holds the build `steady`",
    );
    assert_eq!(
        fs::read(format!("{target}/manifest.json")).unwrap(),
        manifest
    );
}

const COMPOSITION: &str = "examples/models/pkpd-composition";

/// The example composition as documents in `dir`: its own, and one for each child.
fn composed(dir: &Dir) -> String {
    let study = dir.path("study.mantra");
    let source = |name: &str| format!("{COMPOSITION}/{name}");
    good(&[
        "export",
        &source("pkpd.composition.json"),
        "--child",
        &format!("pk={}", source("pk.model.json")),
        "--child",
        &format!("pd={}", source("pd.model.json")),
        "-o",
        &study,
    ]);
    study
}

#[test]
fn a_composition_goes_to_documents_and_builds_what_compose_makes() {
    let dir = Dir::new("composition");
    let study = composed(&dir);
    assert_eq!(dir.names(), ["pd.mantra", "pk.mantra", "study.mantra"]);
    let compose = |composition: &str, children: [String; 2], to: &str, record: &str| {
        let [pk, pd] = children;
        let output = mantra_in(
            &root(),
            &[
                "compose",
                composition,
                "--child",
                &pk,
                "--child",
                &pd,
                "--output",
                to,
                "--record",
                record,
            ],
        );
        assert!(output.status.success(), "{}", err(&output));
    };
    let (theirs, their_record) = (dir.path("theirs.json"), dir.path("their-record.json"));
    compose(
        &format!("{COMPOSITION}/pkpd.composition.json"),
        [
            format!("pk={COMPOSITION}/pk.model.json"),
            format!("pd={COMPOSITION}/pd.model.json"),
        ],
        &theirs,
        &their_record,
    );
    let (ours, our_record) = (dir.path("ours.json"), dir.path("our-record.json"));
    good(&["build", &study, "-o", &ours, "--record", &our_record]);
    assert_eq!(json(&ours), json(&theirs));
    assert_eq!(json(&our_record), json(&their_record));
    // The directory of a build has what makes the same model again without the documents.
    let built = dir.path("built");
    good(&["build", &study, "--out-dir", &built]);
    let inside = |name: &str| format!("{built}/{name}");
    let (again, again_record) = (dir.path("again.json"), dir.path("again-record.json"));
    compose(
        &inside("composition.json"),
        [
            format!("pk={}", inside("child-pk.json")),
            format!("pd={}", inside("child-pd.json")),
        ],
        &again,
        &again_record,
    );
    assert_eq!(json(&again), json(&theirs));
    let manifest = json(&inside("manifest.json"));
    let inputs = manifest["build_inputs"].as_array().unwrap();
    let children: Vec<&Value> = inputs
        .iter()
        .filter(|i| i["role"] == "child_model")
        .collect();
    assert_eq!(children.len(), 2, "{manifest:#}");
    assert_eq!(children[0]["path"], "pk.mantra");
    assert_eq!(children[0]["sha256"], sha256(&dir.path("pk.mantra")));
}

#[test]
fn a_record_is_written_with_its_package_or_not_at_all() {
    let dir = Dir::new("composition-record");
    let study = composed(&dir);
    let (model, record) = (dir.write("model.json", "mine"), dir.path("record.json"));
    let output = run(&["build", &study, "-o", &model, "--record", &record]);
    assert!(!output.status.success());
    assert!(!Path::new(&record).exists());
    let output = run(&["build", &study, "-o", &record, "--record", &record]);
    assert!(!output.status.success());
    assert!(!Path::new(&record).exists());
}

#[test]
fn a_child_that_changed_stops_the_build_and_writes_nothing() {
    let dir = Dir::new("composition-stale");
    let study = composed(&dir);
    let pk = dir.path("pk.mantra");
    let text = fs::read_to_string(&pk).unwrap();
    let row = text.lines().find(|l| l.contains(" positive")).unwrap();
    let value = row.split('=').nth(1).unwrap().split_whitespace().next();
    let changed = row.replacen(value.unwrap(), "7.25", 1);
    fs::write(&pk, text.replacen(row, &changed, 1)).unwrap();
    let to = dir.path("model.json");
    let output = run(&["build", &study, "-o", &to]);
    assert!(!output.status.success());
    assert!(err(&output).contains("stale_child"), "{}", err(&output));
    assert!(!Path::new(&to).exists());
}

#[test]
fn files_that_name_each_other_are_refused_and_a_child_is_never_an_output() {
    let dir = Dir::new("composition-cycle");
    let study = composed(&dir);
    let refused = run(&["build", &study, "-o", &dir.path("pk.mantra"), "--overwrite"]);
    assert!(!refused.status.success());
    assert!(!fs::read_to_string(dir.path("pk.mantra"))
        .unwrap()
        .starts_with('{'));
    for (file, other) in [("a.mantra", "b.mantra"), ("b.mantra", "a.mantra")] {
        let text = format!("Composition c\n    Model x = \"{other}\"\n    Dose into x\n");
        fs::write(dir.path(file), text).unwrap();
    }
    let output = run(&["check", &dir.path("a.mantra")]);
    assert!(!output.status.success());
    let said = format!("{}{}", out(&output), err(&output));
    assert!(said.contains("a.mantra -> b.mantra -> a.mantra"), "{said}");
}

#[test]
fn an_export_of_a_composition_needs_the_models_it_pins() {
    let dir = Dir::new("composition-children");
    let composition = format!("{COMPOSITION}/pkpd.composition.json");
    let pk = format!("pk={COMPOSITION}/pk.model.json");
    let study = dir.path("study.mantra");
    let output = run(&["export", &composition, "--child", &pk, "-o", &study]);
    assert!(!output.status.success());
    assert!(err(&output).contains("--child pd="), "{}", err(&output));
    let wrong = format!("pd={COMPOSITION}/pk.model.json");
    let output = run(&[
        "export",
        &composition,
        "--child",
        &pk,
        "--child",
        &wrong,
        "-o",
        &study,
    ]);
    assert!(
        err(&output).contains("is not the model"),
        "{}",
        err(&output)
    );
    for (child, why) in [
        ("pd", "takes NAME=MODEL.json"),
        ("px=x.json", "no child `px`"),
        (&pk, "more than once"),
    ] {
        let given = ["--child", &pk, "--child", child, "-o", &study];
        let output = run(&[&["export", &composition][..], &given].concat());
        assert!(err(&output).contains(why), "{child}: {}", err(&output));
    }
    // A document named as one of its children would be written over.
    let right = format!("pd={COMPOSITION}/pd.model.json");
    let output = run(&[
        "export",
        &composition,
        "--child",
        &pk,
        "--child",
        &right,
        "-o",
        &dir.path("pk.mantra"),
    ]);
    assert!(err(&output).contains("written twice"), "{}", err(&output));
    assert!(dir.names().is_empty());
}

/// The factors of a prior's rows, as a build over the model of `package` checks and writes them.
fn prior_of(dir: &Dir, package: &str, rows: &str) -> Value {
    let text = good(&["export", package]);
    let document = dir.path("prior.mantra");
    fs::write(&document, format!("{text}\nPopulation prior\n{rows}")).unwrap();
    let target = dir.path("prior-build");
    let _ = fs::remove_dir_all(&target);
    good(&["build", &document, "--out-dir", &target]);
    json(&format!("{target}/prior.json"))["factors"].clone()
}

#[test]
fn a_shrinkage_prior_is_the_one_postre_exports() {
    let dir = Dir::new("shrinkage");
    let rows = "    Group \"CL_i~WT\" = SCR1_1\n    Group \"V_i~WT\" = SCR2_1\n    Group \"Ka_i~WT\" = SCR3_1\n    \
                Distribution = Bayesian group LASSO\n    Rate squared = gamma, shape 1, rate 0.001\n    \
                Parameters = CL, V, Ka, SIGMA_ADD, SIGMA_PROP\n    Measure = chart\n    \
                Distribution = flat\n    Effects = ETA_CL, ETA_V, ETA_KA\n    Measure = natural\n    \
                Distribution = flat\n";
    let made = prior_of(&dir, "fixtures/postre/export.model.json", rows);
    let theirs = root().join("fixtures/postre/export.prior.json");
    assert_eq!(made, json(&theirs.display().to_string())["factors"]);
}

#[test]
fn each_law_with_rows_of_its_own_is_read_by_the_fit_it_is_for() {
    let dir = Dir::new("laws");
    for (package, rows, factors) in [
        (
            "examples/models/population-mixture/model.json",
            "    Concentration = EM 2, PM 3\n    Distribution = Dirichlet\n",
            serde_json::json!([{"kind": "dirichlet", "concentration": {"EM": 2.0, "PM": 3.0}}]),
        ),
        (
            "examples/models/neural-covariate-effect/model.json",
            "    Network = EFF\n    Output = EFFECT\n    Distribution = network roughness\n    \
             Line = WT from 50 to 100, 11 points, at AGE 30\n    Tau = 0.5\n    Weight SD = 2\n",
            serde_json::json!([{
                "kind": "network_roughness", "network": "EFF", "output": "EFFECT",
                "lines": [{"input": "WT", "from": 50.0, "to": 100.0, "points": 11, "at": {"AGE": 30.0}}],
                "tau": 0.5, "weight_sd": 2.0,
            }]),
        ),
        (
            "fixtures/frem/linear_ordinal.model.json",
            "    Parameters = TAU_SEV1, TAU_SEV2\n    Distribution = ordered normal\n    \
             Mean = 0, 1\n    SD = 2, 2\n    Effects = L_SEV, L_GRADE\n    \
             Distribution = latent loadings\n    SD = 1.5\n",
            serde_json::json!([
                {"kind": "ordered_normal", "parameters": ["TAU_SEV1", "TAU_SEV2"],
                 "mean": [0.0, 1.0], "sd": [2.0, 2.0]},
                {"kind": "latent_loadings", "effects": ["L_SEV", "L_GRADE"], "sd": 1.5},
            ]),
        ),
        (
            "examples/models/voriconazole-autoinhibition/model.json",
            "    Group clearance = B_CL_IM, B_CL_PM\n    Distribution = regularized horseshoe\n    \
             Global = half Cauchy, scale 0.1\n    Local = half normal, scale 1\n    Slab = fixed 2\n",
            serde_json::json!([{
                "kind": "regularized_horseshoe",
                "groups": [{"id": "clearance", "parameters": ["B_CL_IM", "B_CL_PM"]}],
                "global": {"kind": "half_cauchy", "scale": 0.1},
                "local": {"kind": "half_normal", "scale": 1.0},
                "slab": {"kind": "fixed", "scale": 2.0},
            }]),
        ),
    ] {
        assert_eq!(prior_of(&dir, package, rows), factors, "{package}");
    }
}
