//! Issue #503: from a run bundle back to a document, and from a document into a run's bundle. What is
//! exported fits as the run did, what is restored is the document byte for byte, and what a bundle
//! does not have is refused by what it is.
#![cfg(feature = "model-text")]

use serde_json::Value;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, Output};

const SIMPLE: &str = "validation/basic/fixtures/simple_initial.model.json";
const EVENTS: &str = "validation/basic/fixtures/simple_population.events.json";

fn root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..")
}

fn mantra_in(directory: &Path, args: &[&str]) -> Output {
    let mut command = Command::new(env!("CARGO_BIN_EXE_mantra"));
    command.current_dir(directory).args(args).output().unwrap()
}

fn err(output: &Output) -> String {
    String::from_utf8_lossy(&output.stderr).into_owned()
}

fn good(args: &[&str]) -> String {
    let output = mantra_in(&root(), args);
    assert!(output.status.success(), "{args:?}: {}", err(&output));
    String::from_utf8(output.stdout).unwrap()
}

fn refused(args: &[&str], why: &str) {
    let output = mantra_in(&root(), args);
    assert!(!output.status.success(), "{args:?}");
    assert!(err(&output).contains(why), "{args:?}: {}", err(&output));
}

struct Dir(PathBuf);

impl Dir {
    fn new(name: &str) -> Self {
        let id = std::process::id();
        let path = std::env::temp_dir().join(format!("mantra-dsl-bundle-{id}-{name}"));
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
        let entries = fs::read_dir(&self.0).unwrap();
        let mut names: Vec<String> = entries
            .map(|e| e.unwrap().file_name().to_string_lossy().into_owned())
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

fn json(path: &str) -> Value {
    serde_json::from_slice(&fs::read(path).unwrap_or_else(|e| panic!("{path}: {e}"))).unwrap()
}

fn digest(bytes: &[u8]) -> String {
    let loaded = mantra_api::model::load_model_package(bytes).unwrap();
    loaded.package.canonical_digest().unwrap()
}

/// A prior and a held request as `mantra` itself takes them. The prior says more than its factors.
fn requests(dir: &Dir) -> [String; 2] {
    let held = dir.write(
        "given.held.json",
        r#"{"schema_version": "mantra.held-parameter-request/v1alpha1", "held": [
            {"kind": "parameter", "id": "Ka"},
            {"kind": "random_effect_group", "block": "IIV", "effects": ["ETA_KA"]}]}"#,
    );
    let prior = dir.write(
        "given.prior.json",
        r#"{"schema_version": "mantra.population-prior/v1alpha1",
            "description": "From \"the\" earlier trial",
            "factors": [
              {"kind": "scalar", "parameter": "V", "measure": "natural",
               "family": {"kind": "normal", "mean": 20.0, "dispersion": {"sd": 2.0}},
               "support": "truncate_to_parameter_domain"},
              {"kind": "scalar", "parameter": "CL", "measure": "chart", "chart": "log_positive",
               "family": {"kind": "normal", "mean": 1.4,
                          "dispersion": {"interval": {"lower": 1.0, "upper": 1.8, "probability": 0.9}}}}]}"#,
    );
    [held, prior]
}

/// What a fit found and how, which a second fit of the same analysis must give byte for byte.
const SAME: &[&str] = &[
    "configuration.json",
    "estimates.json",
    "subject-results.json",
    "runtime-policy.json",
];

fn same_run(first: &str, second: &str, names: &[&str]) {
    for name in names {
        let of = |bundle: &str| fs::read(format!("{bundle}/{name}")).unwrap();
        assert!(of(first) == of(second), "{name} differs");
    }
}

#[test]
fn the_document_of_a_run_fits_as_the_run_did() {
    let dir = Dir::new("whole");
    let [held, prior] = requests(&dir);
    let trace = "validation/observation_profiles/fixtures/sparse_typical.request.json";
    let first = dir.path("first");
    let uncertainty = dir.write(
        "given.uncertainty.json",
        r#"{"schema_version": "mantra.parameter-uncertainty-request/v1alpha1"}"#,
    );
    good(&[
        "fit",
        SIMPLE,
        EVENTS,
        "--held-request",
        &held,
        "--population-prior",
        &prior,
        "--max-iterations",
        "2",
        "--optimizer",
        "bfgs",
        "--armijo-c1",
        "1e-3",
        "--uncertainty-request",
        &uncertainty,
        "--output-trace-request",
        trace,
        "--threads",
        "2",
        "--bundle",
        &first,
    ]);
    // Somewhere else, with the files the run was given gone.
    fs::remove_file(&held).unwrap();
    fs::remove_file(&prior).unwrap();
    let document = dir.path("again/analysis.mantra");
    good(&["dsl", "export", "--bundle", &first, "-o", &document]);
    let text = fs::read_to_string(&document).unwrap();
    for row in [
        "Parameter = Ka",
        "Variance = ETA_KA",
        "Description = \"From \\\"the\\\" earlier trial\"",
        "Events = \"analysis.inputs/events.json\"",
        "Optimizer = bfgs",
        "\"analysis.inputs/output-trace-request.json\"",
        "Threads = 2",
    ] {
        let squeezed: Vec<&str> = text.split_whitespace().collect();
        let wanted: Vec<&str> = row.split_whitespace().collect();
        let found = squeezed.windows(wanted.len()).any(|w| w == wanted);
        assert!(found, "no `{row}` in\n{text}");
    }
    assert!(!text.contains(&dir.path("")), "{text}");
    assert_eq!(good(&["dsl", "fmt", "--check", &document]), "");
    // Nothing of the making is left beside it.
    let beside = fs::read_dir(dir.path("again")).unwrap();
    assert_eq!(beside.count(), 2);

    let second = dir.path("second");
    good(&["dsl", "fit", &document, "--bundle", &second]);
    same_run(&first, &second, SAME);
    let theirs = ["events.json", "held-request.json", "output-traces.json"];
    same_run(&first, &second, &theirs);
    let priors = [&first, &second].map(|b| json(&format!("{b}/population-prior.json")));
    assert_eq!(priors[0], priors[1]);

    // It is written again only where it is asked to, over its own files alone.
    let again = ["dsl", "export", "--bundle", &first, "-o", &document];
    refused(&again, "pass --overwrite");
    let again = [&again[..], &["--overwrite"]].concat();
    good(&again);
    dir.write("again/analysis.inputs/notes.txt", "mine");
    refused(&again, "notes.txt");
    assert_eq!(fs::read_to_string(&document).unwrap(), text);
}

#[test]
fn the_golden_bundles_have_their_documents() {
    let dir = Dir::new("golden");
    for name in ["golden_bundle", "golden_bundle_b", "golden_bundle_c"] {
        let bundle = format!("validation/run-bundle/{name}");
        let document = dir.path(&format!("{name}.mantra"));
        good(&["dsl", "export", "--bundle", &bundle, "-o", &document]);
        let model = json(
            &root()
                .join(&bundle)
                .join("manifest.json")
                .display()
                .to_string(),
        );
        let model = model["model"]["path"].as_str().unwrap().to_string();
        let theirs = fs::read(root().join(&bundle).join(model)).unwrap();
        let made = good(&["dsl", "build", &document]);
        assert_eq!(digest(made.as_bytes()), digest(&theirs));
        // The model alone is the same model.
        let alone = good(&["dsl", "export", "--bundle", &bundle, "--model-only"]);
        assert!(!alone.contains("Fit settings") && !alone.contains("Data"));
        let alone = dir.write("alone.mantra", &alone);
        assert_eq!(
            digest(good(&["dsl", "build", &alone]).as_bytes()),
            digest(&theirs)
        );
    }
    let bundle = "validation/run-bundle/golden_bundle";
    refused(&["dsl", "export", "--bundle", bundle], "say where with -o");
}

fn copy(from: &Path, to: &Path) {
    fs::create_dir_all(to).unwrap();
    for entry in fs::read_dir(from).unwrap() {
        let entry = entry.unwrap();
        let target = to.join(entry.file_name());
        match entry.path().is_dir() {
            true => copy(&entry.path(), &target),
            false => drop(fs::copy(entry.path(), &target).unwrap()),
        }
    }
}

/// A bundle with `change` made to its manifest, the digests left as they are.
fn copied(dir: &Dir, name: &str, bundle: &str, change: impl Fn(&mut Value)) -> String {
    let target = dir.path(name);
    copy(Path::new(bundle), Path::new(&target));
    let mut manifest = json(&format!("{target}/manifest.json"));
    change(&mut manifest);
    fs::write(format!("{target}/manifest.json"), manifest.to_string()).unwrap();
    target
}

#[test]
fn what_a_bundle_does_not_have_is_refused_by_what_it_is() {
    let dir = Dir::new("missing");
    let golden = root().join("validation/run-bundle/golden_bundle");
    let golden = golden.display().to_string();
    let output = dir.path("out.mantra");
    let given = |name: &str, more: &[&str]| {
        copied(&dir, name, &golden, |m| {
            let words = m["environment"]["cli_args"].as_array_mut().unwrap();
            words.extend(more.iter().map(|w| Value::from(*w)));
        })
    };
    for (name, more, why) in [
        ("held", &["--held-request", "h.json"][..], "--held-request"),
        (
            "prior",
            &["--population-prior", "p.json"],
            "--population-prior",
        ),
        ("saem", &["--saem-request", "s.json"], "--saem-request"),
        ("stage", &["--stage-request", "s.json"], "--stage-request"),
        (
            "seed",
            &["--latent-seed", "s.json"],
            "another run's conditional",
        ),
        ("resume", &["--resume", "there"], "another run's checkpoint"),
        // A flag this MANTRA does not have, and a run that was not as its command says.
        ("flag", &["--no-such-flag"], "does not read the command"),
        (
            "other",
            &["--plateau-objective", "absolute"],
            "the configuration differs at `stopping`",
        ),
        (
            "policy",
            &["--generic-ode-rtol", "1e-6"],
            "the runtime policy differs",
        ),
    ] {
        let bundle = given(name, more);
        refused(&["dsl", "export", "--bundle", &bundle, "-o", &output], why);
        assert!(!dir
            .names()
            .iter()
            .any(|n| n.starts_with("out") || n.starts_with('.')));
    }
    let simulated = copied(&dir, "simulated", &golden, |m| {
        m["command"] = "simulate".into()
    });
    let export = ["dsl", "export", "--bundle", &simulated, "-o", &output];
    refused(&export, "the bundle of `mantra simulate`");
    let broken = copied(&dir, "broken", &golden, |_| ());
    fs::write(format!("{broken}/events.json"), "{}").unwrap();
    refused(
        &["dsl", "export", "--bundle", &broken, "-o", &output],
        "not a whole run bundle",
    );
    refused(
        &[
            "dsl",
            "export",
            "--bundle",
            &golden,
            "-o",
            &format!("{golden}/x.mantra"),
        ],
        "inside the bundle",
    );
    refused(&["dsl", "restore", "--bundle", &golden], "--keep-source");
}

#[test]
fn a_stage_request_is_in_the_bundle_of_its_fit() {
    let dir = Dir::new("stage");
    let stage = r#"{"schema_version": "mantra.fit-stage-request/v1alpha1", "stage_id": "first",
        "optimizer": "bfgs", "config": {"max_iterations": 1}}"#;
    let stage = dir.write("stage.json", stage);
    let first = dir.path("first");
    good(&[
        "fit",
        SIMPLE,
        EVENTS,
        "--stage-request",
        &stage,
        "--bundle",
        &first,
    ]);
    fs::remove_file(&stage).unwrap();
    let document = dir.path("stage.mantra");
    good(&["dsl", "export", "--bundle", &first, "-o", &document]);
    let second = dir.path("second");
    good(&["dsl", "fit", &document, "--bundle", &second]);
    same_run(
        &first,
        &second,
        &["configuration.json", "runtime-policy.json"],
    );
}

#[test]
fn requests_given_beside_a_package_are_written_beside_it() {
    let dir = Dir::new("beside");
    let [held, prior] = requests(&dir);
    let text = good(&[
        "dsl",
        "export",
        SIMPLE,
        "--held-request",
        &held,
        "--population-prior",
        &prior,
    ]);
    let document = dir.write("beside.mantra", &text);
    let out = dir.path("built");
    good(&["dsl", "build", &document, "--out-dir", &out]);
    let holds = |path: &str| json(path)["held"].clone();
    assert_eq!(holds(&format!("{out}/held.json")), holds(&held));
    let [made, given] = [&format!("{out}/prior.json"), &prior].map(|p| json(p));
    assert_eq!(made["description"], given["description"]);
    assert_eq!(made["factors"].as_array().unwrap().len(), 2);
    // A hold on what the model does not have is refused, and nothing is written.
    let wrong = fs::read_to_string(&held)
        .unwrap()
        .replace("\"Ka\"", "\"Kb\"");
    let wrong = dir.write("wrong.json", &wrong);
    refused(&["dsl", "export", SIMPLE, "--held-request", &wrong], "Kb");
}

/// A study whose model is in another file, so that the document does not stand alone.
fn study(dir: &Dir) -> String {
    fs::create_dir_all(dir.path("data")).unwrap();
    fs::copy(root().join(EVENTS), dir.path("data/events.json")).unwrap();
    let text = good(&["dsl", "export", SIMPLE]);
    let rest =
        "\n# Why this trial was fitted twice.\n\nData\n    Events = \"data/events.json\"\n\n\
                Fit settings\n    Max iterations = 1\n    Uncertainty = none\n\n\
                Held parameters fixed_ka\n    Parameter = Ka\n\n\
                Build steady\n    Held parameters = fixed_ka\n";
    dir.write("study.mantra", &format!("{text}{rest}"))
}

#[test]
fn a_run_says_which_build_it_is_of_and_gives_its_document_back() {
    let dir = Dir::new("restore");
    let document = study(&dir);
    let text = fs::read(&document).unwrap();
    let fitted = mantra_in(
        &dir.0,
        &[
            "dsl",
            "fit",
            "study.mantra",
            "--build",
            "steady",
            "--keep-source",
            "--threads",
            "1",
            "--bundle",
            "run",
        ],
    );
    assert!(fitted.status.success(), "{}", err(&fitted));
    let bundle = dir.path("run");
    let said = json(&format!("{bundle}/authoring/model-text-association.json"));
    assert_eq!(said["build"], "steady");
    assert_eq!(said["source_kept"], true);
    // `--threads` was typed to `dsl fit`, which builds with it, so nothing differs from the build.
    assert_eq!(said["overrides"], Value::Array(Vec::new()));
    let kept = fs::read(format!("{bundle}/authoring/model-text-build/manifest.json")).unwrap();
    assert!(kept == fs::read(dir.path("builds/steady/manifest.json")).unwrap());
    good(&["verify-bundle", &bundle]);

    // The document is changed after the run, and the bundle has the one it was.
    dir.write("study.mantra", "gone");
    assert!(good(&["dsl", "restore", "--bundle", &bundle]).as_bytes() == text);
    let back = dir.path("back/original.mantra");
    good(&["dsl", "restore", "--bundle", &bundle, "-o", &back]);
    assert!(fs::read(&back).unwrap() == text);
    let restore = ["dsl", "restore", "--bundle", &bundle, "-o", &back];
    refused(&restore, "pass --overwrite");
    // A new document of the run says the same analysis without the author's words.
    let anew = dir.path("anew.mantra");
    good(&["dsl", "export", "--bundle", &bundle, "-o", &anew]);
    assert!(!fs::read_to_string(&anew).unwrap().contains("fitted twice"));
}

#[test]
fn a_build_record_is_of_the_files_the_run_reads() {
    let dir = Dir::new("record");
    let document = study(&dir);
    let out = dir.path("built");
    good(&[
        "dsl",
        "build",
        &document,
        "--build",
        "steady",
        "--out-dir",
        &out,
    ]);
    let [model, held, record] =
        ["model.json", "held.json", "manifest.json"].map(|name| format!("{out}/{name}"));
    let bundle = dir.path("run");
    let fit = |model: &str, more: &[&str]| -> Vec<String> {
        let words = ["fit", model, EVENTS, "--build-record", &record];
        words.iter().chain(more).map(|w| w.to_string()).collect()
    };
    let refuse = |model: &str, more: &[&str], why: &str| {
        let words = fit(model, more);
        refused(&words.iter().map(String::as_str).collect::<Vec<_>>(), why);
    };
    let into = ["--bundle", bundle.as_str()];
    refuse(&model, &["--held-request", &held], "add `--bundle DIR`");
    refuse(
        "examples/models/one-compartment-iv-bolus/model.json",
        &into,
        "is not the file the build wrote for MODEL",
    );
    refuse(&model, &into, "the build has one for --held-request");
    let prior = ["--held-request", &held, "--population-prior", &held];
    refuse(
        &model,
        &[&prior[..], &into].concat(),
        "the build has none for --population-prior",
    );
    assert!(!Path::new(&bundle).exists());
    refused(
        &["fit", SIMPLE, EVENTS, "--keep-source", "--bundle", &bundle],
        "--build-record",
    );
    refused(
        &["dsl", "fit", &document, "--build-record", &record],
        "given by this command itself",
    );
    // What is typed otherwise is said, with both values.
    let words = fit(
        &model,
        &[
            &["--held-request", &held, "--max-iterations", "0"],
            &into[..],
        ]
        .concat(),
    );
    good(&words.iter().map(String::as_str).collect::<Vec<_>>());
    let said = json(&format!("{bundle}/authoring/model-text-association.json"));
    let changed = said["overrides"].as_array().unwrap();
    let of = |flag: &str| changed.iter().find(|c| c["flag"] == flag).unwrap();
    assert_eq!(of("--max-iterations")["build"][0], "1");
    assert_eq!(of("--max-iterations")["run"][0], "0");
    assert!(of("--no-uncertainty")["run"].is_null());
    assert_eq!(changed.len(), 2);
    refused(&["dsl", "restore", "--bundle", &bundle], "--keep-source");
}

#[test]
fn the_models_of_a_composition_are_kept_with_it() {
    let dir = Dir::new("parts");
    let example = "examples/models/pkpd-composition";
    let composition = json(
        &root()
            .join(example)
            .join("pkpd.composition.json")
            .display()
            .to_string(),
    );
    let children: Vec<String> = composition["children"]
        .as_array()
        .unwrap()
        .iter()
        .map(|c| {
            let word = |key: &str| c[key].as_str().unwrap();
            format!("{}={}", word("namespace"), word("source"))
        })
        .collect();
    let document = dir.path("work/study.mantra");
    fs::create_dir_all(dir.path("work")).unwrap();
    let source = format!("{example}/pkpd.composition.json");
    let mut export = vec!["dsl", "export", &source, "-o", &document];
    for child in &children {
        export.extend(["--child", child]);
    }
    good(&export);
    let settings = "\nFit settings\n    Max iterations = 0\n    Uncertainty = none\n";
    let text = fs::read_to_string(&document).unwrap() + settings;
    fs::write(&document, &text).unwrap();
    let model = good(&["dsl", "build", &document]);
    let bundle = dir.path("run");
    let events = format!("{example}/events.json");
    good(&[
        "dsl",
        "fit",
        &document,
        &events,
        "--keep-source",
        "--bundle",
        &bundle,
    ]);
    fs::remove_dir_all(dir.path("work")).unwrap();

    let back = dir.path("back/study.mantra");
    let restore = ["dsl", "restore", "--bundle", &bundle, "-o", &back];
    let output = mantra_in(&root(), &restore);
    assert!(
        err(&output).contains("--with-dependencies"),
        "{}",
        err(&output)
    );
    assert_eq!(fs::read_dir(dir.path("back")).unwrap().count(), 1);
    good(&[&restore[..], &["--with-dependencies", "--overwrite"]].concat());
    assert_eq!(fs::read_to_string(&back).unwrap(), text);
    assert_eq!(good(&["dsl", "build", &back]), model);
}
