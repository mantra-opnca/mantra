//! Issue #503: what a project records of a `.mantra` document. A build gives the revisions on its own
//! way to its model and no others, labels are no identity, data a recipe read is apart from data a
//! fit read, and descent is recorded only where it was made here or the caller says it.
#![cfg(feature = "model-text")]

use serde_json::Value;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

const ORAL: &str = "examples/models/one-compartment-oral/model.json";
const FREM_EVENTS: &str = "fixtures/frem/one_compartment_oral_frem.events.json";
const SIMPLE: &str = "validation/basic/fixtures/simple_initial.model.json";
const EVENTS: &str = "validation/basic/fixtures/simple_population.events.json";

/// One model with two recipes, each of a build of its own.
const RECIPES: &str = "
Data
    Events = \"events.json\"

Add lumped occasion variability clearance
    Parameter = CL_i
    Block = IIV
    Variance = 0.05
    Max occasions = 2
    Occasion effects = first_visit, second_visit
    Starts at = each dose
    Before first = reject
    Sharing = independent

Construct FREM size
    Covariate WT = log, reference 70
    Targets = ETA_CL, ETA_V

Build occasions
    Add lumped occasion variability = clearance

Build covariates
    Construct FREM = size
";

fn root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..")
}

fn mantra(args: &[&str]) -> Result<String, String> {
    let mut command = Command::new(env!("CARGO_BIN_EXE_mantra"));
    let output = command.current_dir(root()).args(args).output().unwrap();
    let text = |bytes: &[u8]| String::from_utf8_lossy(bytes).into_owned();
    match output.status.success() {
        true => Ok(text(&output.stdout)),
        false => Err(text(&output.stderr)),
    }
}

fn good(args: &[&str]) -> String {
    mantra(args).unwrap_or_else(|e| panic!("{args:?}: {e}"))
}

fn said(args: &[&str]) -> Value {
    serde_json::from_str(&good(args)).unwrap()
}

/// A project in a directory of one test, removed with it.
struct Study {
    dir: PathBuf,
    project: String,
}

impl Study {
    fn new(name: &str) -> Self {
        let id = std::process::id();
        let dir = std::env::temp_dir().join(format!("mantra-dsl-project-{id}-{name}"));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        let project = dir.join("project").display().to_string();
        good(&["project", "init", &project, "--name", "study"]);
        Self { dir, project }
    }

    fn path(&self, name: &str) -> String {
        self.dir.join(name).display().to_string()
    }

    fn write(&self, name: &str, text: &str) -> String {
        fs::write(self.dir.join(name), text).unwrap();
        self.path(name)
    }

    fn project(&self, command: &str, args: &[&str]) -> Value {
        let at = ["project", command, "--project", &self.project];
        said(&[&at[..], args].concat())
    }

    /// The revision of a build of `document`, and everything registering it says.
    fn add(&self, document: &str, build: &str, more: &[&str]) -> (String, Value) {
        let out = self.path(&format!("out-{build}"));
        let _ = fs::remove_dir_all(&out);
        good(&[
            "dsl",
            "build",
            document,
            "--build",
            build,
            "--out-dir",
            &out,
        ]);
        let added = self.project("add-build", &[&[out.as_str()], more].concat());
        (added["revision_id"].as_str().unwrap().into(), added)
    }

    fn revision(&self, id: &str) -> Value {
        self.project("show", &[id])["manifest"].clone()
    }

    fn revisions(&self) -> usize {
        let at = Path::new(&self.project).join("manifests/revisions");
        fs::read_dir(at).unwrap().count()
    }
}

impl Drop for Study {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.dir);
    }
}

fn known(added: &Value) -> Vec<bool> {
    let all = added["revisions"].as_array().unwrap();
    all.iter().map(|r| r["known"].as_bool().unwrap()).collect()
}

fn oral(study: &Study) -> String {
    fs::copy(root().join(FREM_EVENTS), study.path("events.json")).unwrap();
    good(&["dsl", "export", ORAL]) + RECIPES
}

#[test]
fn a_build_gives_the_revisions_on_its_way_and_no_others() {
    let study = Study::new("branches");
    let text = oral(&study);
    let document = study.write("oral.mantra", &text);
    let (frem, added) = study.add(&document, "covariates", &["--name", "frem"]);
    assert_eq!(known(&added), [false, false]);
    assert_eq!(study.revisions(), 2);
    let base = added["revisions"][0]["revision_id"].as_str().unwrap();
    let written = study.revision(base);
    assert_eq!(written["derivation"]["kind"], "created");
    assert!(written["built"]["recipe"].is_null());
    let made = study.revision("frem");
    assert_eq!(made["revision_id"], frem.as_str());
    assert_eq!(made["derivation"]["kind"], "transformed_from");
    assert_eq!(made["derivation"]["source"], base);
    assert_eq!(made["capture"], "recorded");
    assert_eq!(made["built"]["recipe"], "Construct FREM size");
    let events = fs::read(study.path("events.json")).unwrap();
    assert_eq!(
        made["built"]["construction_data"],
        mantra_api::bundle::compute_sha256(&events)
    );

    // The other branch is of the same base, by operations the revision names.
    let (occasions, added) = study.add(&document, "occasions", &[]);
    assert_eq!(known(&added), [true, false]);
    let lumped = study.revision(&occasions);
    assert_eq!(lumped["derivation"]["source"], base);
    let operations = lumped["derivation"]["operations"].as_array().unwrap();
    assert_eq!(operations[0]["kind"], "add_iov_lumped");
    assert!(lumped["built"]["construction_data"].is_null());

    // Other words for the same things give the same revisions.
    let renamed = text
        .replace("Build covariates", "Build full_model")
        .replace("FREM size", "FREM body_size")
        .replace("FREM = size", "FREM = body_size");
    let renamed = study.write("renamed.mantra", &format!("# Renamed.\n{renamed}"));
    let (same, added) = study.add(&renamed, "full_model", &[]);
    assert_eq!(same, frem);
    assert_eq!(known(&added), [true, true]);
    assert_eq!(study.revisions(), 3);
    let lineage = study.project("lineage", &[base]);
    assert_eq!(lineage["descendants"].as_array().unwrap().len(), 2);
    assert_eq!(study.project("verify", &[])["valid"], true);
}

#[test]
fn an_edit_of_the_base_descends_from_it_only_where_that_is_said() {
    let study = Study::new("edit");
    let text = oral(&study);
    let (first, _) = study.add(
        &study.write("oral.mantra", &text),
        "base",
        &["--name", "first"],
    );
    let (frem, _) = study.add(&study.path("oral.mantra"), "covariates", &[]);
    let line = text
        .lines()
        .find(|l| l.trim_start().starts_with("CL "))
        .unwrap();
    let edited = line.replacen("= ", "= 1", 1);
    let edited = study.write("oral.mantra", &text.replacen(line, &edited, 1));

    let (second, added) = study.add(&edited, "covariates", &["--revises", "first"]);
    let base = added["revisions"][0]["revision_id"].as_str().unwrap();
    let revised = study.revision(base);
    assert_eq!(revised["derivation"]["source"], first.as_str());
    assert_eq!(revised["capture"], "asserted");
    assert_eq!(
        revised["derivation"]["diff"]["changes"]
            .as_array()
            .unwrap()
            .len(),
        1
    );
    assert_eq!(study.revision(&second)["derivation"]["source"], base);
    // What was made of the first base stays its own.
    assert_eq!(
        study.revision(&frem)["derivation"]["source"],
        first.as_str()
    );
    // The edited document is known now, and needs no second word about it.
    let (again, added) = study.add(&edited, "covariates", &[]);
    assert_eq!((again, known(&added)), (second, vec![true, true]));

    let apart = Study::new("edit-apart");
    oral(&apart);
    apart.add(&apart.write("oral.mantra", &text), "base", &[]);
    fs::copy(&edited, apart.path("oral.mantra")).unwrap();
    let (root, _) = apart.add(&apart.path("oral.mantra"), "base", &[]);
    assert_eq!(apart.revision(&root)["derivation"]["kind"], "created");
    let out = apart.path("out-base");
    let wrong = ["project", "add-build", "--project", &apart.project, &out];
    let other = study.path("out-covariates");
    fs::remove_file(Path::new(&other).join("before-1.model.json")).unwrap();
    let why = mantra(&[&wrong[..4], &[other.as_str()]].concat()).unwrap_err();
    assert!(why.contains("before-1.model.json"), "{why}");
    fs::write(Path::new(&out).join("model.json"), "{}").unwrap();
    let before = apart.revisions();
    let why = mantra(&wrong).unwrap_err();
    assert!(why.contains("not the one its manifest lists"), "{why}");
    assert_eq!(apart.revisions(), before);
}

#[test]
fn a_model_made_from_corrected_data_is_listed_and_kept() {
    let study = Study::new("correction");
    let document = study.write("oral.mantra", &oral(&study));
    let first = study.project("add-data", &[&study.path("events.json")]);
    let (frem, _) = study.add(&document, "covariates", &[]);
    assert!(study.project("stale", &[])["builds"].is_null());

    // One weight was wrong.
    let text = fs::read_to_string(study.path("events.json")).unwrap();
    let mut events: Value = serde_json::from_str(&text).unwrap();
    assert_eq!(events["records"][0]["covariate"], "WT");
    events["records"][0]["value"] = 83.0.into();
    study.write("events.json", &events.to_string());
    let view = first["view"]["view_id"]
        .as_str()
        .or(first["view_id"].as_str());
    let view = view.unwrap_or_else(|| panic!("{first}"));
    let reason = ["--corrects", view, "--reason", "a weight was wrong"];
    study.project(
        "add-data",
        &[&[study.path("events.json").as_str()][..], &reason].concat(),
    );
    let stale = study.project("stale", &[]);
    let listed = &stale["builds"][0];
    assert_eq!(listed["revision_id"], frem.as_str());
    assert_eq!(listed["recipe"], "Construct FREM size");
    assert_eq!(listed["rebuilt"], Value::Array(Vec::new()));
    assert_eq!(stale["counts"]["builds"], 1);

    let (rebuilt, added) = study.add(&document, "covariates", &[]);
    assert_eq!(known(&added), [true, false]);
    assert_ne!(rebuilt, frem);
    let stale = study.project("stale", &[]);
    assert_eq!(stale["builds"][0]["rebuilt"][0], rebuilt.as_str());
}

/// A study of two sets of settings, a hold and a prior.
fn fitted(study: &Study, settings: &str) -> String {
    fs::copy(root().join(EVENTS), study.path("events.json")).unwrap();
    let rest = format!(
        "
Data
    Events = \"events.json\"

Fit settings
    Max iterations = 1
    Uncertainty = none

Fit settings {settings}
    ODE relative tolerance = 1e-9

Held parameters fixed_ka
    Parameter = Ka

Population prior volume
    Parameter = V
    Measure = natural
    Distribution = normal
    Mean = 20
    SD = 2
    Support = truncate to parameter domain

Build steady
    Held parameters = fixed_ka
    Population prior = volume
"
    );
    study.write("study.mantra", &(good(&["dsl", "export", SIMPLE]) + &rest))
}

#[test]
fn a_run_of_a_build_is_an_analysis_of_its_revision() {
    let study = Study::new("runs");
    let document = fitted(&study, "fine");
    // The same model with a history of its own, which the run is not of.
    let out = study.path("first");
    good(&[
        "dsl",
        "build",
        &document,
        "--build",
        "steady",
        "--out-dir",
        &out,
    ]);
    let model = format!("{out}/model.json");
    let unknown = ["--imported-from", SIMPLE, "--adapter", "by-hand"];
    let other = study.project("add-model", &[&[model.as_str()][..], &unknown].concat());

    let mut n = 0;
    let mut attempt = |more: &[&str]| {
        n += 1;
        let bundle = study.path(&format!("run-{n}"));
        let fit = [
            "dsl", "fit", &document, "--build", "steady", "--bundle", &bundle,
        ];
        good(&[&fit[..], more].concat());
        let attempt = study.project("record-attempt", &["--bundle", &bundle]);
        let analysis = attempt["analysis_id"].as_str().unwrap().to_string();
        study.revision(&analysis)
    };
    let analysis = attempt(&[]);
    let revision = study.revision(analysis["model"].as_str().unwrap());
    assert_eq!(revision["derivation"]["kind"], "created");
    assert_ne!(revision["revision_id"], other["revision_id"]);
    for role in ["held_request", "population_prior", "configuration"] {
        assert!(analysis["requests"][role].is_object(), "{role}: {analysis}");
    }
    let arguments = analysis["arguments"].as_object().unwrap();
    let names: Vec<&str> = arguments.keys().map(String::as_str).collect();
    assert_eq!(names, ["max_iterations", "no_uncertainty"]);

    // Again, elsewhere and with other threads, which are no part of what an analysis is.
    let again = attempt(&["--threads", "2"]);
    assert_eq!(again["fingerprint"], analysis["fingerprint"]);
    assert_eq!(again["model"], analysis["model"]);
    fitted(&study, "renamed");
    let renamed = attempt(&[]);
    assert_eq!(renamed["analysis_id"], analysis["analysis_id"]);
    let finer = attempt(&["--settings", "renamed"]);
    assert_ne!(finer["fingerprint"], analysis["fingerprint"]);
    assert_eq!(finer["model"], analysis["model"]);

    // The caller's own word stands over what the bundle keeps, and is held to the bytes.
    let other = other["revision_id"].as_str().unwrap();
    let bundle = study.path("named");
    good(&[
        "dsl", "fit", &document, "--build", "steady", "--bundle", &bundle,
    ]);
    let record = ["--bundle", &bundle, "--revision"];
    let named = study.project("record-attempt", &[&record[..], &[other]].concat());
    let named = study.revision(named["analysis_id"].as_str().unwrap());
    assert_eq!(named["model"], other);
    let wrong = study.project("add-model", &[ORAL]);
    let wrong = wrong["revision_id"].as_str().unwrap();
    let args = ["project", "record-attempt", "--project", &study.project];
    let why = mantra(&[&args[..], &record, &[wrong]].concat()).unwrap_err();
    assert!(why.contains("the bundle's model is not the one"), "{why}");
}

#[test]
fn a_composed_build_descends_from_its_models() {
    let study = Study::new("composed");
    let example = "examples/models/pkpd-composition";
    let [pk, pd] = ["pk", "pd"].map(|c| format!("{c}={example}/{c}.model.json"));
    let document = study.path("study.mantra");
    let composition = format!("{example}/pkpd.composition.json");
    let export = [
        "dsl",
        "export",
        &composition,
        "--child",
        &pk,
        "--child",
        &pd,
    ];
    good(&[&export[..], &["-o", &document]].concat());
    let (id, added) = study.add(&document, "base", &[]);
    assert_eq!(known(&added), [false; 3]);
    let revision = study.revision(&id);
    assert_eq!(revision["derivation"]["kind"], "composed_from");
    let sources = revision["derivation"]["sources"].as_array().unwrap();
    assert_eq!(sources.len(), 2);
    for source in sources {
        let child = study.revision(source["source"].as_str().unwrap());
        assert_eq!(child["capture"], "unknown");
        assert!(!source["mappings"].as_object().unwrap().is_empty());
    }
    let (again, added) = study.add(&document, "base", &[]);
    assert_eq!((again, known(&added)), (id, vec![true; 3]));
    assert_eq!(study.project("verify", &[])["valid"], true);
}
