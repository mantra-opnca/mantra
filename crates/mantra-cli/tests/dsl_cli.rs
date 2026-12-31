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
        let mut names: Vec<String> = fs::read_dir(&self.0)
            .unwrap()
            .map(|e| e.unwrap().file_name().into_string().unwrap())
            .collect();
        names.sort();
        names
    }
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
