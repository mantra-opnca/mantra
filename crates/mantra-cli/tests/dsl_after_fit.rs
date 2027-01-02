//! Issue #516: the figures that accompany a fit. They change nothing of the fit, only the fitted
//! build's are drawn, a figure of a project is bound to this run and to no later one, and what
//! cannot be drawn is reported beside what can.
#![cfg(feature = "model-text")]

use serde_json::{json, Value};
use std::fs;
use std::path::PathBuf;
use std::process::{Command, Output};

const SIMPLE: &str = "validation/basic/fixtures/simple_initial.model.json";
const EVENTS: &str = "validation/basic/fixtures/simple_population.events.json";

/// Two iterations do not converge, which the figures have to say.
const BUILDS: &str = r#"
Data
    Events = "events.json"

Fit settings
    Max iterations = 2
    Uncertainty = none

Build plain

Build volume
    After fit plot agreement = builder("goodness-of-fit", source = this fit, against = ipred)

Build fixed
    After fit plot effects = file("plots/shrinkage.mantra", run = this fit)
    After fit plot absent = builder("forest", sources = this fit)
    After fit plot profile = file("plots/profile.mantra")

Build reported
    After fit plotset diagnostics = project("review", bind = {candidate = this fit})
    After fit plot one = project("review", plot = "compared", bind = {candidate = this fit})
"#;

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

const PROFILE: &str = r#"Plot "A profile"
    X axis = continuous(label = "Time", unit = "h")
    Y axis = continuous(label = "Concentration", unit = "mg/L")

Table visits
    Column hour = number(1, 2)
    Column DV   = number(2.7, 2.9)

Layer paths from visits
    Geometry = line
    X = hour
    Y = DV
    Role = observed
    Name = "P01"
"#;

fn root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..")
}

fn err(output: &Output) -> String {
    String::from_utf8_lossy(&output.stderr).into_owned()
}

struct Study(PathBuf);

impl Study {
    fn new(name: &str) -> Self {
        let id = std::process::id();
        let dir = std::env::temp_dir().join(format!("mantra-dsl-after-fit-{id}-{name}"));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(dir.join("plots")).unwrap();
        let study = Self(dir);
        fs::copy(root().join(EVENTS), study.0.join("events.json")).unwrap();
        let simple = root().join(SIMPLE).display().to_string();
        let model = study.good(&["dsl", "export", &simple]);
        study.write("simple.mantra", &format!("{model}{BUILDS}"));
        study.write("plots/shrinkage.mantra", SHRINKAGE);
        study.write("plots/profile.mantra", PROFILE);
        study
    }

    fn write(&self, name: &str, text: &str) {
        fs::write(self.0.join(name), text).unwrap();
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

    fn fit(&self, build: &str, more: &[&str]) -> Output {
        let fit = ["dsl", "fit", "simple.mantra", "--build", build];
        self.run(&[&fit[..], more].concat())
    }

    fn json(&self, name: &str) -> Value {
        let bytes = fs::read(self.0.join(name));
        let bytes = bytes.unwrap_or_else(|e| panic!("{name}: {e}"));
        serde_json::from_slice(&bytes).unwrap()
    }

    fn has(&self, name: &str) -> bool {
        self.0.join(name).exists()
    }

    fn project(&self, command: &str, args: &[&str]) -> Value {
        let at = ["project", command, "--project", "trial"];
        serde_json::from_str(&self.good(&[&at[..], args].concat())).unwrap()
    }
}

impl Drop for Study {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

/// Each figure's name with what came of it.
fn outcomes(report: &Value) -> Vec<(&str, &str)> {
    let figures = report["figures"].as_array().unwrap().iter();
    let word = |v: &'_ Value| -> &'static str {
        ["written", "unchanged", "failed", "skipped"]
            .into_iter()
            .find(|w| v == w)
            .unwrap()
    };
    figures
        .map(|f| (f["name"].as_str().unwrap(), word(&f["outcome"])))
        .collect()
}

#[test]
fn a_fit_is_the_same_with_figures_after_it_and_only_its_builds_are_drawn() {
    let study = Study::new("same");
    let plain = study.fit("plain", &["--bundle", "runs/plain"]);
    assert!(plain.status.success(), "{}", err(&plain));
    assert!(!study.has("runs/plain-figures"));
    let volume = study.fit("volume", &["--bundle", "runs/volume"]);
    assert!(volume.status.success(), "{}", err(&volume));
    // What a fit with a bundle prints is the manifest, and it is that alone.
    let printed: Value = serde_json::from_slice(&volume.stdout).unwrap();
    assert_eq!(printed, study.json("runs/volume/manifest.json"));
    let printed: Value = serde_json::from_slice(&plain.stdout).unwrap();
    assert_eq!(printed, study.json("runs/plain/manifest.json"));
    for name in [
        "model/package.json",
        "estimates.json",
        "subject-results.json",
    ] {
        let of = |run: &str| fs::read(study.0.join(run).join(name)).unwrap();
        assert!(of("runs/plain") == of("runs/volume"), "{name} differs");
    }
    study.good(&["verify-bundle", "runs/volume"]);
    let report = study.json("runs/volume-figures/post-fit-figures.json");
    assert_eq!(outcomes(&report), [("agreement", "written")]);
    assert_eq!(report["fit"]["converged"], false);
    let manifest = study.json("runs/volume/manifest.json");
    assert_eq!(report["fit"]["bundle_id"], manifest["bundle_id"]);
    // The figure is the builder's own, with what became of the fit said on it.
    let gof = ["plot", "goodness-of-fit", "runs/volume"];
    let own = study.good(&[&gof[..], &["--against", "ipred"]].concat());
    let own: Value = serde_json::from_str(&own).unwrap();
    let mut drawn = study.json("runs/volume-figures/agreement.json");
    let notes = drawn["notes"].as_array_mut().unwrap();
    let note = notes.pop().unwrap();
    assert!(note.as_str().unwrap().contains("did not converge"));
    let (notes, layers) = (notes.clone(), drawn["layers"].clone());
    let before = own["notes"].as_array().cloned().unwrap_or_default();
    assert_eq!((&before, &own["layers"]), (&notes, &layers));
    assert!(study.has("runs/volume-figures/agreement.svg"));

    // The same run again: nothing is fitted and nothing moves.
    let again = ["dsl", "figures", "simple.mantra", "--bundle", "runs/volume"];
    let other = study.run(&[&again[..], &["--build", "fixed"]].concat());
    assert!(err(&other).contains("--build volume"), "{}", err(&other));
    study.good(&[&again[..], &["--build", "volume"]].concat());
    let report = study.json("runs/volume-figures/post-fit-figures.json");
    assert_eq!(outcomes(&report), [("agreement", "unchanged")]);
    assert_eq!(study.json("runs/volume/manifest.json"), manifest);
}

#[test]
fn a_run_is_kept_where_a_figure_needs_one_and_a_failure_stops_no_other_figure() {
    let study = Study::new("managed");
    let plain = study.fit("plain", &[]);
    let planned = study.fit("fixed", &["--dry-run"]);
    assert!(planned.status.success(), "{}", err(&planned));
    assert!(err(&planned).contains("runs/fixed-1"), "{}", err(&planned));
    assert!(!study.has("runs"));
    let fixed = study.fit("fixed", &[]);
    assert!(!fixed.status.success());
    // What the fit prints is as without the figures.
    assert_eq!(plain.stdout, fixed.stdout);
    study.good(&["verify-bundle", "runs/fixed-1"]);
    let report = study.json("runs/fixed-1-figures/post-fit-figures.json");
    let expected = [
        ("effects", "written"),
        // `Uncertainty = none`: there are no intervals to draw.
        ("absent", "failed"),
        ("profile", "written"),
    ];
    assert_eq!(outcomes(&report), expected);
    let run = report["fit"]["bundle_id"].as_str().unwrap();
    let reason = report["figures"][1]["reason"].as_str().unwrap();
    assert!(reason.contains(run), "{reason}");
    let effects = study.json("runs/fixed-1-figures/effects.json");
    let diagnostics = study.json("runs/fixed-1/diagnostics.json");
    let rows = diagnostics["eta_shrinkage"].as_array().unwrap();
    let reported: Vec<&Value> = rows.iter().map(|r| &r["sd_shrinkage_percent"]).collect();
    let drawn = &effects["tables"][0]["columns"][1]["values"]["data"];
    assert_eq!(drawn, &json!(reported));
    assert!(!study.has("runs/fixed-1-figures/absent.json"));
    assert!(!study.has("runs/fixed-1-figures/.fit.json"));
    // Another fit has a run of its own.
    study.fit("fixed", &[]);
    assert!(study.has("runs/fixed-2/manifest.json"));
}

#[test]
fn what_cannot_be_drawn_is_said_before_the_fit() {
    let study = Study::new("early");
    let text = fs::read_to_string(study.0.join("simple.mantra")).unwrap();
    let refused = |row: &str, why: &str| {
        study.write(
            "simple.mantra",
            &format!("{text}\nBuild x\n    After fit {row}\n"),
        );
        let fitted = study.fit("x", &[]);
        assert!(!fitted.status.success(), "{row}");
        assert!(err(&fitted).contains(why), "{row}: {}", err(&fitted));
        assert!(!study.has("runs"), "{row}");
        assert!(!study.has("builds"), "{row}");
    };
    refused(r#"plot a = builder("nothing")"#, "no builder `nothing`");
    refused(r#"plot a = builder("render", spec = "x")"#, "no builder");
    let given =
        |more: &str| format!(r#"plot a = builder("goodness-of-fit", source = this fit{more})"#);
    refused(&given(", agaisnt = ipred"), "takes no `agaisnt`");
    refused(&given(", layout = nothing"), "nothing");
    refused(&given(", output = x"), "`output`");
    refused(&given(", log = 3"), "`yes` or `no`");
    refused(r#"plot a = file("gone.mantra")"#, "gone.mantra");
    refused(r#"plot a = file("simple.mantra")"#, "is no figure");
    refused(
        r#"plot a = file("plots/shrinkage.mantra")"#,
        "`run = this fit`",
    );
    refused(
        r#"plot a = file("plots/profile.mantra", run = this fit)"#,
        "no input `run`",
    );
    refused(r#"plotset a = project("review")"#, "--project");
    refused(
        r#"plot "a/b" = file("plots/profile.mantra")"#,
        "no name for a file",
    );
    refused(&given(", against = [ipred, pred]"), "is given once");
    let wrong = PROFILE.replace("Y = DV", "Y = CONC");
    study.write("plots/wrong.mantra", &wrong);
    refused(r#"plot a = file("plots/wrong.mantra")"#, "line 12: ");
    // A directory with files of someone else is not written into.
    study.write("plots/mine.txt", "mine");
    let given = study.fit("fixed", &["--figures-dir", "plots"]);
    assert!(err(&given).contains("no fit drew"), "{}", err(&given));
    study.write("simple.mantra", &text);
    let idle = study.fit("plain", &["--figures-dir", "there", "--dry-run"]);
    assert!(err(&idle).contains("has none"), "{}", err(&idle));
    // A check says the same at the row, where no project is asked for.
    study.write(
        "simple.mantra",
        &format!("{text}\nBuild x\n    After fit plot a = builder(\"nothing\")\n"),
    );
    let checked = study.run(&["dsl", "check", "simple.mantra"]);
    let said = String::from_utf8_lossy(&checked.stdout).into_owned();
    assert!(said.contains("no builder `nothing`"), "{said}");
    // A build says nothing of figures and is not stopped by them.
    study.good(&["dsl", "build", "simple.mantra", "--build", "x"]);
    let listed = study.good(&["dsl", "builds", "simple.mantra"]);
    assert!(
        listed.contains("agreement: mantra plot goodness-of-fit"),
        "{listed}"
    );
}

#[test]
fn a_fit_that_fails_skips_what_reads_it_and_leaves_an_earlier_run_and_its_figures() {
    let study = Study::new("failed");
    let at = ["--bundle", "runs/one"];
    study.fit("fixed", &at);
    let files = |name: &str| -> Vec<(String, Vec<u8>)> {
        let all = fs::read_dir(study.0.join(name)).unwrap();
        let all = all.map(|f| f.unwrap().path()).filter(|p| p.is_file());
        let named = |p: PathBuf| (p.display().to_string(), fs::read(&p).unwrap());
        let mut all: Vec<_> = all.map(named).collect();
        all.sort();
        all
    };
    let before = (files("runs/one"), files("runs/one-figures"));
    assert!(before
        .1
        .iter()
        .any(|(name, _)| name.ends_with("effects.svg")));
    // Refused before the fit, which would refuse it once it had fitted.
    let second = study.fit("fixed", &at);
    assert!(
        err(&second).contains("is there already"),
        "{}",
        err(&second)
    );
    // A dose by a route the model has not fails the fit that was to replace the run.
    let events = fs::read_to_string(study.0.join("events.json")).unwrap();
    study.write("events.json", &events.replace("extravascular", "iv"));
    let third = study.fit("fixed", &[&at[..], &["--overwrite"]].concat());
    assert!(!third.status.success());
    assert!(err(&third).contains("earlier run"), "{}", err(&third));
    assert_eq!((files("runs/one"), files("runs/one-figures")), before);

    // With no run at all, what reads none is still drawn.
    let fourth = study.fit("fixed", &["--bundle", "runs/two"]);
    assert!(!fourth.status.success());
    let report = study.json("runs/two-figures/post-fit-figures.json");
    let expected = [
        ("effects", "skipped"),
        ("absent", "skipped"),
        ("profile", "written"),
    ];
    assert_eq!(outcomes(&report), expected);
    assert!(report["fit"]["failure"].is_string(), "{report}");
    assert!(report["fit"].get("bundle_id").is_none());
}

#[test]
fn a_projects_plotset_is_bound_to_this_run_and_its_other_sources_stay() {
    let study = Study::new("project");
    study.good(&["project", "init", "trial", "--name", "trial"]);
    study.fit("plain", &["--bundle", "runs/reference"]);
    let reference = ["--bundle", "runs/reference", "--name", "reference"];
    let pinned = study.project("record-attempt", &reference);
    let plotset = json!({
        "schema_version": "mantra.plotset/v1alpha1",
        "name": "review",
        "theme": {"base": "light"},
        "size": {"width": 640.0, "height": 400.0, "dpi": 96.0},
        "formats": ["svg"],
        "destination": "figures/review",
        "sources": {
            "candidate": {"kind": "ref", "name": "reference"},
            "fixed": {"kind": "ref", "name": "reference"}
        },
        "plots": [
            {"name": "compared", "builder": "trace", "arguments": [{"source": "candidate"}]},
            {"name": "kept", "builder": "shrinkage", "arguments": [{"source": "fixed"}]}
        ]
    });
    study.write("review.json", &plotset.to_string());
    study.project("add-plotset", &["review.json", "--name", "review"]);
    let text = fs::read_to_string(study.0.join("simple.mantra")).unwrap();
    for (from, to, why) in [
        (
            "plot = \"compared\"",
            "plot = \"compard\"",
            "it has compared, kept",
        ),
        (
            "{candidate = this fit}",
            "{rival = this fit}",
            "no source `rival`",
        ),
        (
            "project(\"review\", bind",
            "project(\"other\", bind",
            "other",
        ),
    ] {
        assert!(text.contains(from), "{from}");
        study.write("simple.mantra", &text.replace(from, to));
        let refused = study.fit("reported", &["--project", "trial"]);
        assert!(!refused.status.success(), "{to}");
        assert!(err(&refused).contains(why), "{to}: {}", err(&refused));
        assert!(!study.has("runs/reported-1"), "{to}");
    }
    study.write("simple.mantra", &text);
    let fitted = study.fit("reported", &["--project", "trial"]);
    assert!(fitted.status.success(), "{}", err(&fitted));
    let report = study.json("runs/reported-1-figures/post-fit-figures.json");
    let attempt = report["attempt_id"].as_str().unwrap();
    let sources = |plot: &Value| -> Vec<(String, String)> {
        let all = plot["sources"].as_array().unwrap().iter();
        let of = |s: &Value, key: &str| s[key].as_str().unwrap().to_string();
        all.map(|s| (of(s, "name"), of(s, "attempt_id"))).collect()
    };
    let plots = report["figures"][0]["plots"].as_array().unwrap();
    assert_eq!(sources(&plots[0]), [("candidate".into(), attempt.into())]);
    let [(name, kept)] = sources(&plots[1]).try_into().unwrap();
    assert_eq!(name, "fixed");
    assert_ne!(kept, attempt);
    assert!(pinned.to_string().contains(&kept), "{pinned}");
    // One plot of the same plotset bound alike is the figure on record, and no other is drawn.
    assert_eq!(
        outcomes(&report),
        [("diagnostics", "written"), ("one", "unchanged")]
    );
    assert_eq!(report["figures"][1]["plots"].as_array().unwrap().len(), 1);
    assert!(study.has("runs/reported-1-figures/diagnostics/compared.svg"));
    assert!(study.has("runs/reported-1-figures/one/compared.svg"));
    assert!(!study.has("trial/figures/review"));

    // Another run of the project comes later; the figures of the first stay its own.
    study.fit("reported", &["--project", "trial"]);
    let figures = ["dsl", "figures", "simple.mantra", "--build", "reported"];
    let run = ["--bundle", "runs/reported-1", "--project", "trial"];
    study.good(&[&figures[..], &run].concat());
    let again = study.json("runs/reported-1-figures/post-fit-figures.json");
    assert_eq!(again["attempt_id"], attempt);
    assert_eq!(
        outcomes(&again),
        [("diagnostics", "unchanged"), ("one", "unchanged")]
    );
}

#[test]
fn figures_of_a_run_are_of_the_document_it_was_fitted_from() {
    let study = Study::new("later");
    study.fit("volume", &["--bundle", "runs/one"]);
    let figures = |more: &[&str]| {
        let again = ["dsl", "figures", "simple.mantra", "--bundle", "runs/one"];
        study.run(&[&again[..], more].concat())
    };
    let none = figures(&["--build", "plain"]);
    assert!(!none.status.success());
    let text = fs::read_to_string(study.0.join("simple.mantra")).unwrap();
    study.write("simple.mantra", &format!("# looked at again\n{text}"));
    let moved = figures(&["--build", "volume"]);
    assert!(moved.status.success(), "{}", err(&moved));
    assert!(err(&moved).contains("has changed since"), "{}", err(&moved));
    // A build that cannot be made draws nothing, and a figure's document has no builds.
    study.write("simple.mantra", &text.replace("= ipred)", "= ipred"));
    let broken = figures(&["--build", "volume"]);
    assert!(!broken.status.success());
    let own = [
        "dsl",
        "figures",
        "plots/profile.mantra",
        "--bundle",
        "runs/one",
    ];
    let refused = study.run(&own);
    assert!(err(&refused).contains("no builds"), "{}", err(&refused));
    // A run no build is recorded in is drawn as the build that is named, and it is said so.
    let (model, events) = (root().join(SIMPLE), "events.json");
    let model = model.display().to_string();
    let plain = [
        "fit",
        &model,
        events,
        "--max-iterations",
        "1",
        "--no-uncertainty",
    ];
    study.good(&[&plain[..], &["--bundle", "runs/typed"]].concat());
    study.write("simple.mantra", &text);
    let typed = ["dsl", "figures", "simple.mantra", "--bundle", "runs/typed"];
    let typed = study.run(&[&typed[..], &["--build", "volume"]].concat());
    assert!(typed.status.success(), "{}", err(&typed));
    assert!(
        err(&typed).contains("does not say which build"),
        "{}",
        err(&typed)
    );
}

/// A row's words reach the builder as the command takes them: the parts of the run, a file from
/// the document's directory, and a switch.
#[test]
fn a_row_says_what_the_command_line_would() {
    let study = Study::new("words");
    let text = fs::read_to_string(study.0.join("simple.mantra")).unwrap();
    let rows = r#"
Build words
    After fit plot records = builder("timeline", events = events of this fit)
    After fit plot linear = builder("goodness-of-fit", source = this fit, log = no)
    After fit plot logs = builder("goodness-of-fit", source = this fit, log = yes)
    After fit plot epred = builder("goodness-of-fit", source = this fit, against = epred,
        simulation = "sims/gone.json")
"#;
    study.write("simple.mantra", &format!("{text}{rows}"));
    let fitted = study.fit("words", &[]);
    assert!(!fitted.status.success());
    let report = study.json("runs/words-1-figures/post-fit-figures.json");
    let expected = [
        ("records", "written"),
        ("linear", "written"),
        ("logs", "written"),
        ("epred", "failed"),
    ];
    assert_eq!(outcomes(&report), expected);
    let reason = report["figures"][3]["reason"].as_str().unwrap();
    assert!(reason.contains("sims/gone.json"), "{reason}");
    let figure = |name: &str| study.json(&format!("runs/words-1-figures/{name}.json"));
    let own = |more: &[&str]| -> Value {
        let gof = ["plot", "goodness-of-fit", "runs/words-1"];
        serde_json::from_str(&study.good(&[&gof[..], more].concat())).unwrap()
    };
    let (linear, logs) = (own(&[]), own(&["--log"]));
    assert_ne!(linear["y"], logs["y"]);
    assert_eq!(figure("linear")["y"], linear["y"]);
    assert_eq!(figure("logs")["y"], logs["y"]);
}

/// Fits of one build that start together have a run each, and none writes another's.
#[test]
fn fits_that_start_together_have_a_run_each() {
    let study = Study::new("together");
    let fits: Vec<_> = (0..3)
        .map(|_| {
            let mut command = Command::new(env!("CARGO_BIN_EXE_mantra"));
            let fit = ["dsl", "fit", "simple.mantra", "--build", "fixed"];
            command.current_dir(&study.0).args(fit);
            std::thread::spawn(move || command.output().unwrap())
        })
        .collect();
    for fit in fits {
        // `absent` has no intervals to draw, which is all that is wrong.
        let said = err(&fit.join().unwrap());
        assert!(said.contains("absent"), "{said}");
    }
    let mut ids = std::collections::BTreeSet::new();
    for n in 1..=3 {
        let manifest = study.json(&format!("runs/fixed-{n}/manifest.json"));
        let report = study.json(&format!("runs/fixed-{n}-figures/post-fit-figures.json"));
        assert_eq!(report["fit"]["bundle_id"], manifest["bundle_id"], "{n}");
        ids.insert(manifest["bundle_id"].to_string());
    }
    assert_eq!(ids.len(), 3);
}
