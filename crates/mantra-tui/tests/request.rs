//! An analysis request from the workspace (issue #189, the 11 November workflow comment,
//! section 4): the request is previewed by the CLI's own dry run with every setting marked
//! default or set; a setting changes the request and nothing else; a refused request submits
//! nothing; a request is submitted once, `submit again` being a new attempt with its own
//! result; unsaved draft edits are not submitted; a failed acknowledgement is resolved from the
//! jobs root, never by submitting again; and the job the workspace submits gives the result the
//! same command gives from the CLI.
//!
//! The submission and the supervisor are the `mantra` executable of this build
//! (`target/debug/mantra`, which `just check` builds with the workspace), set on the workspace.

use mantra_tui::action::Action;
use mantra_tui::theme::{ColorDepth, Theme};
use mantra_tui::{App, Focus, MainView};
use std::fs;
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

fn root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../..")
}

fn mantra_executable() -> PathBuf {
    let exe = root().join(format!(
        "target/debug/mantra{}",
        std::env::consts::EXE_SUFFIX
    ));
    assert!(
        exe.is_file(),
        "{} is not built: `cargo build -p mantra-cli` (just check builds it with the workspace)",
        exe.display()
    );
    exe
}

fn scratch(label: &str) -> PathBuf {
    let dir =
        std::env::temp_dir().join(format!("mantra-tui-request-{label}-{}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();
    dir
}

const MODEL: &str = "validation/basic/fixtures/simple_initial.model.json";
const EVENTS: &str = "validation/basic/fixtures/simple_population.events.json";

/// A workspace over a copy of the model and its events, its jobs under `dir/jobs`.
fn workspace(dir: &Path) -> App {
    let model = dir.join("model.json");
    let events = dir.join("events.json");
    fs::copy(root().join(MODEL), &model).unwrap();
    fs::copy(root().join(EVENTS), &events).unwrap();
    let mut app = App::open(
        vec![model, events],
        Theme {
            depth: ColorDepth::None,
            glyphs: false,
        },
    );
    app.jobs_root = Some(dir.join("jobs"));
    app.mantra = Ok(mantra_executable());
    app
}

fn page(app: &App) -> String {
    app.request.as_ref().unwrap().text(false)
}

fn jobs_in(dir: &Path) -> Vec<String> {
    match fs::read_dir(dir.join("jobs")) {
        Ok(entries) => entries
            .flatten()
            .map(|e| e.file_name().to_string_lossy().into_owned())
            .collect(),
        Err(_) => Vec::new(),
    }
}

fn wait_for_end(app: &mut App) -> String {
    let start = Instant::now();
    loop {
        app.handle(Action::Tick);
        let state = app.selected_entry().unwrap().status_word();
        if !matches!(state.as_str(), "submitted" | "running") {
            return state;
        }
        assert!(
            start.elapsed() < Duration::from_secs(120),
            "the job did not end"
        );
        std::thread::sleep(Duration::from_millis(100));
    }
}

#[test]
fn a_request_is_previewed_set_and_refused_before_anything_is_submitted() {
    let dir = scratch("preview");
    let mut app = workspace(&dir);
    for command in ["set", "unset", "submit"] {
        assert!(!app.dispatch(command, "--x", "palette"));
        assert!(app.status.contains("no request"), "{}", app.status);
    }
    assert!(!app.dispatch("request", "", "palette"));
    assert!(
        app.status.contains("none is being prepared"),
        "{}",
        app.status
    );
    assert!(
        app.dispatch("fit", "--max-iterations 3", "palette"),
        "{}",
        app.status
    );
    assert_eq!(app.view, MainView::Request);
    assert_eq!(app.focus, Focus::Plot);
    assert!(app.status.contains("ready"), "{}", app.status);
    let text = page(&app);
    for line in [
        "objective        LaplaceContinuous (default)",
        "optimizer        rtr (default)",
        "max iterations   3 (changed here; default 30)",
        "a budget, not a measure of progress",
        "CHANGED FROM THE DEFAULTS",
        "  --max-iterations 3   (default 30)",
        "chosen by the workspace",
        "numerical  strict (default)",
    ] {
        assert!(text.contains(line), "{line}\n{text}");
    }
    let defaults = text.split("AT THEIR DEFAULTS").nth(1).unwrap();
    assert!(defaults.contains("--optimizer"), "{defaults}");
    assert!(!defaults.contains("--max-iterations"), "{defaults}");
    // A setting is the request's: the model file is untouched.
    let model_before = fs::read(dir.join("model.json")).unwrap();
    assert!(app.dispatch("set", "--optimizer gage", "palette"));
    assert!(app.status.contains("would be refused"), "{}", app.status);
    assert!(
        app.status.contains("needs a search request"),
        "{}",
        app.status
    );
    assert!(page(&app).contains("REFUSED"));
    assert!(!app.dispatch("submit", "", "palette"));
    assert!(
        app.status.contains("refused, nothing was submitted"),
        "{}",
        app.status
    );
    assert!(jobs_in(&dir).is_empty(), "a refused request creates no job");
    assert!(app.dispatch("unset", "optimizer", "palette"));
    assert!(app.status.contains("ready"), "{}", app.status);
    assert!(!app.dispatch("unset", "--optimizer", "palette"));
    assert!(app.status.contains("is not set"), "{}", app.status);
    assert!(!app.dispatch("set", "--progress-file x", "palette"));
    assert!(app.status.contains("supervisor's"), "{}", app.status);
    assert_eq!(fs::read(dir.join("model.json")).unwrap(), model_before);
    // A request needs a model with its events.
    assert!(!app.dispatch("fit", "positional", "palette"));
    assert!(app.status.contains("is not an option"), "{}", app.status);
    let mut lone = App::open(vec![root().join(MODEL)], Theme::plain());
    assert!(!lone.dispatch("fit", "", "palette"));
    assert!(lone.status.contains("has no events"), "{}", lone.status);
}

#[test]
fn a_submitted_request_runs_once_as_the_cli_runs_it_and_again_only_when_asked() {
    let dir = scratch("submit");
    let mut app = workspace(&dir);
    let result = dir.join("ui-fit");
    assert!(app.dispatch(
        "fit",
        &format!("--max-iterations 3 --bundle {}", result.display()),
        "palette"
    ));
    assert!(app.status.contains("ready"), "{}", app.status);
    assert!(app.dispatch("submit", "", "palette"), "{}", app.status);
    assert!(app.status.starts_with("submitted fit-"), "{}", app.status);
    assert_eq!(app.view, MainView::Monitor);
    assert_eq!(app.selected_entry().unwrap().kind_word(), "job");
    let first = app.request.as_ref().unwrap().submitted[0].job_id.clone();
    assert_eq!(jobs_in(&dir), vec![first.clone()]);
    assert_eq!(wait_for_end(&mut app), "completed");
    // The CLI's own run of the same command gives the same result.
    let cli = dir.join("cli-fit");
    let output = std::process::Command::new(mantra_executable())
        .args([
            "fit",
            dir.join("model.json").to_str().unwrap(),
            dir.join("events.json").to_str().unwrap(),
            "--max-iterations",
            "3",
            "--bundle",
            cli.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(output.status.success());
    for file in [
        "estimates.json",
        "configuration.json",
        "runtime-policy.json",
    ] {
        assert_eq!(
            fs::read(result.join(file)).unwrap(),
            fs::read(cli.join(file)).unwrap(),
            "{file}"
        );
    }
    // Once only: the same request again is refused by name.
    assert!(!app.dispatch("submit", "", "palette"));
    assert!(
        app.status
            .contains(&format!("was submitted as {first}; `submit again`")),
        "{}",
        app.status
    );
    // `submit again` over a result path the user set is refused: it is the first attempt's.
    assert!(!app.dispatch("submit", "again", "palette"));
    assert!(app.status.contains("earlier attempt's"), "{}", app.status);
    assert_eq!(jobs_in(&dir).len(), 1);
    // With the workspace's own destination, `submit again` is a new attempt with its own.
    assert!(app.dispatch("fit", "--max-iterations 2", "palette"));
    assert!(app.dispatch("submit", "", "palette"), "{}", app.status);
    let destination = app.request.as_ref().unwrap().destination.path.clone();
    assert!(!app.dispatch("submit", "", "palette"));
    assert!(app.dispatch("submit", "again", "palette"), "{}", app.status);
    assert!(
        app.status.contains("this attempt's result goes to"),
        "{}",
        app.status
    );
    let request = app.request.as_ref().unwrap();
    assert_eq!(request.submitted.len(), 2);
    assert_ne!(request.submitted[0].job_id, request.submitted[1].job_id);
    assert_ne!(request.destination.path, destination);
    assert_eq!(jobs_in(&dir).len(), 3);
    assert_eq!(wait_for_end(&mut app), "completed");
    // `request` returns to the page, which lists what was submitted from it.
    assert!(app.dispatch("request", "", "palette"));
    assert_eq!(app.view, MainView::Request);
    assert!(page(&app).contains("SUBMITTED FROM THIS REQUEST"));
}

#[test]
fn unsaved_draft_edits_are_not_submitted() {
    let dir = scratch("draft");
    let mut app = workspace(&dir);
    assert!(
        app.dispatch("model", "set-parameter CL --value 5", "palette"),
        "{}",
        app.status
    );
    assert!(app.dispatch("fit", "--max-iterations 2", "palette"));
    assert!(!app.dispatch("submit", "", "palette"));
    assert!(
        app.status.contains("1 unsaved draft edit(s)"),
        "{}",
        app.status
    );
    assert!(jobs_in(&dir).is_empty());
}

#[test]
#[cfg(unix)]
fn a_failed_acknowledgement_is_resolved_from_the_jobs_root_and_never_resubmitted() {
    let dir = scratch("acknowledgement");
    let mut app = workspace(&dir);
    assert!(app.dispatch("fit", "--max-iterations 2", "palette"));
    // `job submit` writes the request and starts the job, then its acknowledgement is lost:
    // the executable that ran it printed nothing and failed.
    let lossy = dir.join("lossy-mantra");
    fs::write(
        &lossy,
        format!(
            "#!/bin/sh\n\"{}\" \"$@\" > /dev/null\nexit 3\n",
            mantra_executable().display()
        ),
    )
    .unwrap();
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        fs::set_permissions(&lossy, fs::Permissions::from_mode(0o755)).unwrap();
    }
    app.mantra = Ok(lossy);
    let ran = app.dispatch("submit", "", "palette");
    assert!(ran, "{}", app.status);
    assert!(
        app.status.contains("the acknowledgement failed")
            && app.status.contains("nothing was submitted again"),
        "{}",
        app.status
    );
    let jobs = jobs_in(&dir);
    assert_eq!(jobs.len(), 1, "{jobs:?}");
    let request = app.request.as_ref().unwrap();
    assert_eq!(request.submitted[0].job_id, jobs[0]);
    // It is the one attempt: submitting again needs `again`.
    assert!(!app.dispatch("submit", "", "palette"));
    assert!(app.status.contains("was submitted as"), "{}", app.status);
}

/// A request is made for any command the catalog lists as reading a model and its events and
/// writing `--bundle` or `--output`: what it requires is the catalog's, the preview the CLI's
/// dry run, and the job the same command.
#[test]
fn any_catalog_analysis_is_requested_with_what_it_needs_named_and_its_result_where_it_writes() {
    let dir = scratch("catalog");
    let mut app = workspace(&dir);

    // A command with an `--output` and nothing more to give: ready, the result a file.
    assert!(
        app.dispatch("request", "information", "palette"),
        "{}",
        app.status
    );
    assert_eq!(app.view, MainView::Request);
    let request = app.request.as_ref().unwrap();
    assert_eq!(request.destination.flag, "--output");
    assert!(
        request
            .destination
            .path
            .ends_with("results/information-model-1.json"),
        "{}",
        request.destination.path.display()
    );
    assert!(request.missing().is_empty());
    let text = page(&app);
    assert!(text.contains("status       ready"), "{text}");
    assert!(
        !text.contains("FIT, AS IT RESOLVED"),
        "a fit's rows are a fit's:\n{text}"
    );
    // An option the command does not have fails in the CLI's own dry run, and is taken back.
    assert!(app.dispatch("set", "--optimizer lbfgs", "palette"));
    assert!(app.status.contains("the preview failed"), "{}", app.status);
    assert!(
        app.dispatch("unset", "--optimizer", "palette"),
        "{}",
        app.status
    );
    // Submitted, it is the job of that command, and its result is the file.
    assert!(app.dispatch("submit", "", "palette"), "{}", app.status);
    assert_eq!(wait_for_end(&mut app), "completed", "{}", app.status);
    let output = dir.join("results/information-model-1.json");
    let written: serde_json::Value =
        serde_json::from_str(&fs::read_to_string(&output).unwrap()).unwrap();
    assert_eq!(
        written["kind"], "individual_expected_fim_at_eta_zero",
        "{written}"
    );
    let job = jobs_in(&dir);
    assert_eq!(job.len(), 1, "{job:?}");

    // A command that requires more says what, by the catalog's names, and submits nothing.
    app.dispatch("select", "1", "palette");
    assert!(app.dispatch("request", "vpc", "palette"), "{}", app.status);
    assert_eq!(
        app.status,
        "vpc: previewed; `mantra vpc` still needs --simulation, --request"
    );
    let text = page(&app);
    assert!(text.contains("`mantra vpc` NEEDS"), "{text}");
    assert!(
        text.contains("--simulation PATH: `set --simulation PATH`"),
        "{text}"
    );
    assert!(
        text.contains("a vpc-request or categorical-vpc-request"),
        "{text}"
    );
    assert!(!app.dispatch("submit", "", "palette"));
    assert_eq!(jobs_in(&dir).len(), 1, "nothing more was submitted");
    let vpc_request = root().join("validation/covariate_plotset/fixtures/vpc-request.json");
    assert!(app.dispatch(
        "set",
        &format!("--request {}", vpc_request.display()),
        "palette"
    ));
    assert!(
        app.status
            .ends_with("`mantra vpc` still needs --simulation"),
        "{}",
        app.status
    );

    // A required positional is given after the command; more than it declares is refused.
    assert!(
        app.dispatch("request", "fit-pipeline", "palette"),
        "{}",
        app.status
    );
    assert!(
        app.status
            .ends_with("`mantra fit-pipeline` still needs <REQUEST>"),
        "{}",
        app.status
    );
    assert!(
        page(&app).contains("`request fit-pipeline PATH` again with it"),
        "{}",
        page(&app)
    );
    assert!(!app.dispatch("request", "fit-pipeline /no/such.json", "palette"));
    assert_eq!(app.status, "fit-pipeline: /no/such.json is not a file");
    assert!(!app.dispatch(
        "request",
        &format!("information {}", vpc_request.display()),
        "palette"
    ));
    assert!(app.status.contains("is not an option"), "{}", app.status);
    assert!(app.dispatch(
        "request",
        &format!("fit-pipeline {}", vpc_request.display()),
        "palette"
    ));
    // The dry run reads the arguments; the document's kind is the command's to refuse.
    assert_eq!(app.request.as_ref().unwrap().inputs.len(), 3);
    assert!(!app.dispatch(
        "request",
        &format!("fit-pipeline {0} {0}", vpc_request.display()),
        "palette"
    ));
    assert!(
        app.status.contains("is one path too many"),
        "{}",
        app.status
    );

    // Commands that are not analyses are refused by name.
    assert!(!app.dispatch("request", "inspect-model", "palette"));
    assert!(
        app.status.contains("`mantra inspect-model` is not one"),
        "{}",
        app.status
    );
    assert!(!app.dispatch("request", "frobnicate", "palette"));
    assert!(
        app.status.contains("`frobnicate` is not a mantra command"),
        "{}",
        app.status
    );

    // A command that reads a fit result reads the selected bundle's, shown as set and required.
    let mut bundle = App::open(
        vec![root().join("validation/run-bundle/golden_bundle")],
        Theme {
            depth: ColorDepth::None,
            glyphs: false,
        },
    );
    bundle.jobs_root = Some(dir.join("jobs"));
    assert!(
        bundle.dispatch("request", "sir", "palette"),
        "{}",
        bundle.status
    );
    assert!(
        bundle.status.starts_with(
            "sir: previewed with the selected artifact's fit result; the request is ready"
        ),
        "{}",
        bundle.status
    );
    let request = bundle.request.as_ref().unwrap();
    assert_eq!(request.destination.flag, "--bundle");
    let (flag, values) = &request.options[0];
    assert_eq!(flag, "--fit-result");
    assert!(
        values[0].ends_with("golden_bundle/estimates.json"),
        "{values:?}"
    );
    let text = request.text(false);
    assert!(text.contains("(required by the command)"), "{text}");
    // Without a fit result to read, the same command says it needs one.
    assert!(app.dispatch("request", "sir", "palette"), "{}", app.status);
    assert!(
        app.status
            .ends_with("`mantra sir` still needs --fit-result"),
        "{}",
        app.status
    );
    let _ = fs::remove_dir_all(&dir);
}
