//! Issue #516: `.mantra` documents that are figures, by the commands that take them. What is built
//! is one figure with every value in it, a fit is read from its verified bundle as its reports have
//! it, and a command or a flag of a model is refused by the one to use instead.
#![cfg(feature = "model-text")]

use serde_json::{json, Value};
use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, Output};

const SHRINKAGE: &str = r#"Plot "Shrinkage by random effect"
    Input run = fit bundle
    X axis = discrete(label = "Random effect", levels = from table)
    Y axis = continuous(label = "SD shrinkage", unit = "%")

Table effects
    Rows = diagnostics(run).eta_shrinkage
    Column name                 = text
    Column sd_shrinkage_percent = number

Layer estimates from effects
    Geometry = point
    X = name
    Y = sd_shrinkage_percent
    Role = estimate
    Name = "SD shrinkage"
"#;

const COHORT: &str = r#"Plot "P01 and the cohort"
    Analysis = "Oral study"
    X axis = continuous(label = "Time after dose", unit = "h")
    Y axis = continuous(label = "Concentration", unit = "mg/L")

Table visits
    CSV = "profile.csv"
    Column hour   = number
    Column p10    = number
    Column median = number
    Column p90    = number
    Column P01    = number

Layer range from visits
    Geometry = ribbon
    X = hour
    Ymin = p10
    Ymax = p90
    Role = distribution
    Name = "10th to 90th percentile"
    Opacity = 0.23
    Interval = "Central 80% of observed concentrations by visit"
    Source = "Empirical percentiles"
    Level = 0.8
    Scale = natural
    Qualification = not stated

Layer center from visits
    Geometry = line
    X = hour
    Y = median
    Role = observed statistic
    Name = "Visit median"

Layer individual from visits
    Geometry = point
    X = hour
    Y = P01
    Role = observed
    Name = "P01"
"#;

const PROFILE: &str = "hour,p10,median,p90,P01
0.5,1.8533405,1.9244695,2.0040724,1.959672
1,2.5769597,2.6438025,2.7649595,2.72297
2,2.6147115,2.839466,2.9828996,2.946301
4,1.7837833,2.019775,2.4079607,2.289186
8,0.6505337,0.8899885,1.2690409,1.071835
12,0.1454465,0.3858995,0.6940046,0.532042
";

fn golden() -> String {
    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..");
    let bundle = root.join("validation/run-bundle/golden_bundle");
    bundle.canonicalize().unwrap().display().to_string()
}

struct Dir(PathBuf);

impl Dir {
    fn new(name: &str) -> Self {
        let id = std::process::id();
        let path = std::env::temp_dir().join(format!("mantra-dsl-plots-{id}-{name}"));
        let _ = fs::remove_dir_all(&path);
        fs::create_dir_all(&path).unwrap();
        Self(path)
    }

    fn write(&self, name: &str, text: &str) -> &Self {
        fs::write(self.0.join(name), text).unwrap();
        self
    }

    fn run(&self, args: &[&str]) -> Output {
        let mut command = Command::new(env!("CARGO_BIN_EXE_mantra"));
        command.current_dir(&self.0).args(args).output().unwrap()
    }

    fn good(&self, args: &[&str]) -> String {
        let output = self.run(args);
        assert!(output.status.success(), "{args:?}: {}", err(&output));
        String::from_utf8(output.stdout).unwrap()
    }

    fn refused(&self, args: &[&str], why: &str) {
        let output = self.run(args);
        assert!(!output.status.success(), "{args:?}");
        let said = format!(
            "{}{}",
            String::from_utf8_lossy(&output.stdout),
            err(&output)
        );
        assert!(said.contains(why), "{args:?}: {said}");
    }

    fn json(&self, name: &str) -> Value {
        serde_json::from_slice(&fs::read(self.0.join(name)).unwrap()).unwrap()
    }
}

impl Drop for Dir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn err(output: &Output) -> String {
    String::from_utf8_lossy(&output.stderr).into_owned()
}

#[test]
fn a_figure_of_a_file_is_built_whole_and_drawn_without_it() {
    let dir = Dir::new("cohort");
    dir.write("cohort.mantra", COHORT)
        .write("profile.csv", PROFILE);
    let said = dir.good(&["dsl", "check", "cohort.mantra"]);
    assert!(said.contains("figure"), "{said}");
    dir.good(&["dsl", "build", "cohort.mantra", "--output", "cohort.json"]);
    fs::remove_file(dir.0.join("profile.csv")).unwrap();
    dir.good(&["plot", "validate", "cohort.json"]);
    let draw = ["plot", "render", "cohort.json", "--format", "svg"];
    dir.good(&[&draw[..], &["--output", "cohort.svg"]].concat());
    let figure = dir.json("cohort.json");
    let layers = figure["layers"].as_array().unwrap();
    let ids: Vec<&str> = layers.iter().map(|l| l["id"].as_str().unwrap()).collect();
    assert_eq!(ids, ["range", "center", "individual"]);
    let columns = figure["tables"][0]["columns"].as_array().unwrap();
    let at_8_h: Vec<Value> = columns
        .iter()
        .map(|c| c["values"]["data"][4].clone())
        .collect();
    let expected = [8.0, 0.6505337, 0.8899885, 1.2690409, 1.071835];
    assert_eq!(at_8_h, expected.map(|v| json!(v)));
}

#[test]
fn a_figure_that_is_wrong_leaves_what_was_written_before() {
    let dir = Dir::new("kept");
    let wrong = COHORT.replace("    Ymax = p90\n", "");
    dir.write("cohort.mantra", &wrong)
        .write("profile.csv", PROFILE)
        .write("cohort.json", "what was here");
    let to = |output| {
        let build = ["dsl", "build", "cohort.mantra", "--overwrite", "--output"];
        [&build[..], &[output]].concat()
    };
    dir.refused(&to("cohort.json"), "Ymax");
    let read = |name: &str| fs::read_to_string(dir.0.join(name)).unwrap();
    assert_eq!(read("cohort.json"), "what was here");
    dir.write("cohort.mantra", COHORT);
    dir.refused(&to("profile.csv"), "profile.csv");
    assert_eq!(read("profile.csv"), PROFILE);
}

#[test]
fn what_is_a_models_is_refused_for_a_figure_and_the_other_way_round() {
    let dir = Dir::new("refused");
    dir.write("cohort.mantra", COHORT)
        .write("profile.csv", PROFILE)
        .write("events.json", "{}");
    let model = "Model one\n\nStructural parameters\n    CL = 5 [L/h] positive\n";
    dir.write("one.mantra", model);
    for flag in [
        ["--build", "a"],
        ["--settings", "a"],
        ["--events", "events.json"],
        ["--out-dir", "a"],
    ] {
        let build = ["dsl", "build", "cohort.mantra"];
        dir.refused(&[&build[..], &flag].concat(), flag[0]);
    }
    for command in ["fit", "builds", "expand"] {
        dir.refused(&["dsl", command, "cohort.mantra"], "mantra plot render");
    }
    let given = |document, input, why| {
        dir.refused(&["dsl", "check", document, "--input", input], why);
    };
    given("one.mantra", "run=x", "says a model");
    given("cohort.mantra", "run=x", "reads no fit");
    given("cohort.mantra", "run", "NAME=RUN");
}

#[test]
fn a_figure_of_a_fit_has_the_values_its_report_has() {
    let dir = Dir::new("shrinkage");
    dir.write("shrinkage.mantra", SHRINKAGE);
    // Without the fit its columns are still checked, and nothing can be built.
    dir.good(&["dsl", "check", "shrinkage.mantra"]);
    dir.refused(&["dsl", "build", "shrinkage.mantra"], "--input run=RUN");
    let run = format!("run={}", golden());
    dir.good(&["dsl", "check", "shrinkage.mantra", "--input", &run]);
    let build = ["dsl", "build", "shrinkage.mantra", "--input", &run];
    dir.good(&[&build[..], &["--output", "shrinkage.json"]].concat());
    let figure = dir.json("shrinkage.json");
    let of_run = |name: &str| -> Value {
        let bytes = fs::read(Path::new(&golden()).join(name)).unwrap();
        serde_json::from_slice(&bytes).unwrap()
    };
    let report = of_run("diagnostics.json");
    let rows = report["eta_shrinkage"].as_array().unwrap();
    let of = |key: &str| rows.iter().map(|r| r[key].clone()).collect::<Vec<_>>();
    let columns = &figure["tables"][0]["columns"];
    assert_eq!(columns[0]["values"]["data"], json!(of("name")));
    let shrinkage = of("sd_shrinkage_percent");
    assert_eq!(columns[1]["values"]["data"], json!(shrinkage));
    assert_eq!(figure["x"]["levels"], json!(of("name")));
    // The reported SD shrinkage is negative here, and is neither clipped nor computed again.
    assert!(shrinkage.iter().all(|v| v.as_f64().unwrap() < 0.0));
    let manifest = of_run("manifest.json");
    let provenance = &figure["provenance"];
    assert_eq!(provenance["bundle_id"], manifest["bundle_id"]);
    let hash = &manifest["model"]["semantic_hash"];
    assert_eq!(&provenance["model_semantic_hash"], hash);
}

#[test]
fn what_is_no_verified_fit_is_refused() {
    let dir = Dir::new("unverified");
    dir.write("shrinkage.mantra", SHRINKAGE)
        .write("run.json", "{}");
    let check = |run: &str, why: &str| {
        dir.refused(&["dsl", "check", "shrinkage.mantra", "--input", run], why)
    };
    check("run=run.json", "not a run bundle");
    check("other=run.json", "no input `other`");
    let copy = dir.0.join("altered");
    copied(Path::new(&golden()), &copy);
    let report = copy.join("diagnostics.json");
    let text = fs::read_to_string(&report).unwrap();
    fs::write(&report, text + "\n").unwrap();
    check("run=altered", "diagnostics.json");
}

fn copied(from: &Path, to: &Path) {
    fs::create_dir_all(to).unwrap();
    for entry in fs::read_dir(from).unwrap() {
        let entry = entry.unwrap();
        let there = to.join(entry.file_name());
        if entry.file_type().unwrap().is_dir() {
            copied(&entry.path(), &there);
        } else {
            fs::copy(entry.path(), there).unwrap();
        }
    }
}

#[test]
fn a_figure_is_written_the_same_way_twice() {
    let dir = Dir::new("fmt");
    let row = "    Column hour   = number\n";
    let loose = COHORT.replace(row, "    # the visit\n  Column hour=number\n");
    dir.write("cohort.mantra", &loose);
    dir.good(&["dsl", "fmt", "cohort.mantra", "--write"]);
    let once = fs::read_to_string(dir.0.join("cohort.mantra")).unwrap();
    assert!(once.contains(&format!("    # the visit\n{row}")), "{once}");
    dir.good(&["dsl", "fmt", "cohort.mantra", "--check"]);
}

const RESIDUALS: &str = r#"Plot "Residuals over time"
    Input run = fit bundle
    X axis = continuous(label = "Time", unit = "h")
    Y axis = continuous(label = "CWRES", unit = "1")

Table records
    Rows = diagnostics(run).residuals
    Column subject = text
    Column time    = number
    Column cwres   = number

Layer points from records
    Geometry = point
    X = time
    Y = cwres
    Role = observed
    Name = "CWRES"
"#;

const ESTIMATES: &str = r#"Plot "Estimates"
    Input run = fit bundle
    X axis = discrete(label = "Parameter", levels = from table)
    Y axis = continuous(label = "Estimate", unit = "1")

Table parameters
    Rows = estimates(run).parameters
    Column id       = text
    Column unit     = text
    Column estimate = number

Layer points from parameters
    Geometry = point
    X = id
    Y = estimate
    Role = estimate
    Name = "Estimate"
"#;

fn cells(figure: &Value, column: usize) -> &Value {
    &figure["tables"][0]["columns"][column]["values"]["data"]
}

#[test]
fn residuals_and_estimates_are_the_runs_own_in_its_order() {
    let dir = Dir::new("tables");
    let run = format!("run={}", golden());
    dir.write("residuals.mantra", RESIDUALS)
        .write("estimates.mantra", ESTIMATES);
    for name in ["residuals", "estimates"] {
        let (from, to) = (format!("{name}.mantra"), format!("{name}.json"));
        dir.good(&["dsl", "build", &from, "--input", &run, "--output", &to]);
    }
    let of_run = |name: &str| -> Value {
        let bytes = fs::read(Path::new(&golden()).join(name)).unwrap();
        serde_json::from_slice(&bytes).unwrap()
    };
    let column = |rows: &Value, key: &str| -> Value {
        let rows = rows.as_array().unwrap().iter();
        rows.map(|r| r[key].clone()).collect()
    };
    let figure = dir.json("residuals.json");
    let report = of_run("diagnostics.json");
    for (i, key) in ["subject", "time", "cwres"].into_iter().enumerate() {
        assert_eq!(
            cells(&figure, i),
            &column(&report["residuals"], key),
            "{key}"
        );
    }
    // The estimates are the fitted model's, and not those the fit began at.
    let figure = dir.json("estimates.json");
    let fitted = of_run("estimates.json");
    let parameters = &fitted["model"]["parameters"];
    for (i, key) in ["id", "unit", "value"].into_iter().enumerate() {
        let mut reported = column(parameters, key);
        if key == "unit" {
            reported = column(&reported, "symbol");
        }
        assert_eq!(cells(&figure, i), &reported, "{key}");
    }
    let began = of_run("model/package.json");
    let began = column(&began["scientific_model"]["parameters"], "value");
    assert_ne!(cells(&figure, 2), &began);
}

/// What a report says it cannot give is said on the figure, or is why there is none.
#[test]
fn what_a_report_does_not_define_is_said_and_never_a_number() {
    let dir = Dir::new("undefined");
    dir.write("residuals.mantra", RESIDUALS)
        .write("shrinkage.mantra", SHRINKAGE);
    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../examples/models");
    let fit = |model: &str| {
        let file = |name: &str| root.join(model).join(name).display().to_string();
        let files = [file("model.json"), file("events.json")];
        let fit = ["fit", &files[0], &files[1], "--max-iterations", "1"];
        dir.good(&[&fit[..], &["--no-uncertainty", "--bundle", model]].concat());
        format!("run={model}")
    };
    let chain = fit("hmm-fev1");
    let build = ["dsl", "build", "residuals.mantra", "--output", "chain.json"];
    dir.good(&[&build[..], &["--input", &chain]].concat());
    let figure = dir.json("chain.json");
    let drawn = cells(&figure, 2).as_array().unwrap();
    assert!(!drawn.is_empty() && drawn.iter().all(Value::is_null));
    let notes = figure["notes"].to_string();
    assert!(notes.contains("did not converge"), "{notes}");
    assert!(notes.contains("scored by a hidden chain"), "{notes}");
    let survival = fit("weibull-tte-exposure");
    dir.refused(
        &["dsl", "build", "shrinkage.mantra", "--input", &survival],
        "the model declares no random effect",
    );
}

#[test]
fn an_input_is_given_once() {
    let dir = Dir::new("inputs");
    dir.write("shrinkage.mantra", SHRINKAGE);
    let run = format!("run={}", golden());
    let twice = ["--input", &run, "--input", &run];
    dir.refused(
        &[&["dsl", "check", "shrinkage.mantra"][..], &twice].concat(),
        "given twice",
    );
}
