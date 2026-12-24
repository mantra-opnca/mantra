//! What a command says when what it was typed with, or what it reads or runs, is not usable: an
//! open quote, a project that is not one, a revision nobody recorded, an executable that does not
//! start or answers something else, a directory it may not write or read. Each refusal names the
//! command and the thing refused, and nothing is submitted.

use mantra_tui::action::Action;
use mantra_tui::app::FigureState;
use mantra_tui::draft::Draft;
use mantra_tui::request::Request;
use mantra_tui::theme::{ColorDepth, Theme};
use mantra_tui::{App, Opened};
use std::fs;
use std::path::{Path, PathBuf};

const BASE: &str = "rev:7f64507299a324c502397aa57f6331c72c17f0629b20df0505107c3e8cc56762";
const TRIAL: &str = "view:e137ca067fda69f9dfe6906e32c8309e32bd0cc7d9dc6c2bb1ea667fc453de08";

fn root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../..")
}

fn golden() -> PathBuf {
    root().join("validation/run-bundle/golden_bundle")
}

/// The committed project store, only read here.
fn store() -> PathBuf {
    root().join("validation/project/fixtures/store")
}

fn scratch(label: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!(
        "mantra-tui-refusals-{label}-{}",
        std::process::id()
    ));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();
    dir
}

fn open(paths: Vec<PathBuf>) -> App {
    App::open(
        paths,
        Theme {
            depth: ColorDepth::None,
            glyphs: false,
        },
    )
}

fn refused(app: &mut App, command: &str, argument: &str) -> String {
    match app.run_command(command, argument) {
        Err(reason) => reason,
        Ok(said) => panic!("{command} {argument} was accepted: {said}"),
    }
}

#[test]
fn an_open_quote_is_refused_under_the_commands_own_name() {
    let dir = scratch("quote");
    let mut app = open(vec![golden()]);
    app.jobs_root = Some(dir.join("jobs"));
    for command in ["open", "project", "select", "bind", "fit", "model"] {
        let reason = refused(&mut app, command, "\"half a word");
        assert!(reason.starts_with(&format!("{command}: ")), "{reason}");
    }
    assert!(app.request.is_none());
    app.run_command("fit", "--max-iterations 2").unwrap();
    let before = app.request.as_ref().unwrap().argv();
    for command in ["set", "submit"] {
        let reason = refused(&mut app, command, "\"--max-iterations");
        assert!(reason.starts_with(&format!("{command}: ")), "{reason}");
    }
    let request = app.request.as_ref().unwrap();
    assert_eq!(request.argv(), before);
    assert!(request.submitted.is_empty());
}

#[test]
fn a_status_flag_is_the_supervisors_wherever_it_is_typed() {
    let dir = scratch("option");
    let mut app = open(vec![golden()]);
    app.jobs_root = Some(dir.join("jobs"));
    for argument in ["--progress-file p.ndjson --max-iterations 2", "--progress"] {
        let reason = refused(&mut app, "fit", argument);
        assert!(
            reason.starts_with("fit: set --progress") && reason.contains("the supervisor's"),
            "{reason}"
        );
        assert!(app.request.is_none(), "no request is made of it");
    }
}

#[test]
fn a_project_request_needs_a_project_and_a_revision_and_view_it_recorded() {
    let dir = scratch("project-request");
    let mut app = open(vec![golden()]);
    assert_eq!(
        refused(&mut app, "fit", "revision base trial"),
        "fit revision: no project is open"
    );
    app.project = Some(dir.clone());
    let reason = refused(&mut app, "fit", "revision base trial");
    assert!(reason.starts_with("fit revision: "), "{reason}");

    let request =
        |project: &Path, revision, view| Request::for_project("fit", project, revision, view);
    assert!(request(&dir, BASE, TRIAL).is_err());
    let unknown = BASE.replace("7f6", "000");
    let reason = request(&store(), &unknown, TRIAL).unwrap_err();
    assert!(
        reason.starts_with(&format!("revision {unknown}: ")),
        "{reason}"
    );
    let unknown = TRIAL.replace("e13", "000");
    let reason = request(&store(), BASE, &unknown).unwrap_err();
    assert!(reason.starts_with(&format!("view {unknown}: ")), "{reason}");
}

#[test]
fn a_request_with_no_file_and_no_parent_directory_still_names_its_result() {
    let request = Request::new("fit", Vec::new(), PathBuf::from("/"), "nothing".into()).unwrap();
    assert_eq!(request.command_line(), "fit");
    let argv = request.argv().join(" ");
    assert!(argv.contains("/results") && argv.contains("run"), "{argv}");
}

#[test]
fn a_figure_is_refused_where_its_project_or_its_record_is_not_there() {
    let dir = scratch("figure");
    let mut app = open(vec![golden()]);
    let state = |project: PathBuf| FigureState {
        project,
        plotset: Some("review".into()),
        entries: vec![("fit".into(), Some(format!("fig:{}", "0".repeat(64))))],
        index: 0,
        figure: None,
    };
    for project in [dir.clone(), store()] {
        app.figures = Some(state(project));
        let reason = refused(&mut app, "figure", "next");
        assert!(reason.starts_with("figure: "), "{reason}");
    }
    app.figures = None;
    app.project = Some(store());
    // A name nobody recorded, and one that names something else.
    for name in ["nobody", "golden"] {
        let reason = refused(&mut app, "plotset", name);
        assert!(reason.starts_with("plotset: "), "{reason}");
    }
}

#[test]
fn a_draft_whose_files_are_gone_says_which_it_could_not_read_or_write() {
    let dir = scratch("draft");
    let source = golden().join("model/package.json");
    let model = dir.join("m.model.json");
    let reason = Draft::start(&model).unwrap_err();
    assert!(
        reason.starts_with(&format!("read {}: ", model.display())),
        "{reason}"
    );

    fs::copy(&source, &model).unwrap();
    let mut draft = Draft::start(&model).unwrap();
    fs::write(dir.join("file"), "").unwrap();
    let under_a_file = dir.join("file/copy.model.json");
    let reason = draft.save(Some(&under_a_file)).unwrap_err();
    assert!(
        reason.contains(&under_a_file.display().to_string()),
        "{reason}"
    );

    // A revision's draft lives in its own working directory; without it no edit runs.
    let bytes = fs::read(&source).unwrap();
    let mut draft = Draft::from_revision(&dir, BASE, &bytes).unwrap();
    fs::remove_dir_all(draft.path.parent().unwrap()).unwrap();
    let edit = ["set-parameter", "CL", "--value", "5"].map(String::from);
    let reason = draft
        .apply(&edit, "set-parameter CL --value 5")
        .unwrap_err();
    assert!(reason.starts_with("write "), "{reason}");
    assert!(draft.read("status", &[]).unwrap_err().starts_with("write "));
    assert!(draft.steps.is_empty() && draft.current == bytes);
}

#[test]
fn a_model_file_that_went_away_is_refused_by_the_leaf_that_reads_it() {
    let dir = scratch("model-gone");
    let model = dir.join("m.model.json");
    fs::copy(golden().join("model/package.json"), &model).unwrap();
    let mut app = open(vec![model.clone()]);
    let reason = refused(&mut app, "model", "explain nonsense");
    assert!(reason.starts_with("model explain: "), "{reason}");
    fs::remove_file(&model).unwrap();
    for leaf in ["status", "check", "set-parameter CL --value 5"] {
        let name = leaf.split(' ').next().unwrap();
        let reason = refused(&mut app, "model", leaf);
        assert!(reason.starts_with(&format!("model {name}: ")), "{reason}");
    }
    assert!(!model.exists(), "no refusal writes the file back");
}

#[test]
fn the_diagnostic_record_scrolls_to_its_end_and_back() {
    let mut app = open(vec![golden()]);
    app.run_command("report", "").unwrap();
    app.handle(Action::End);
    assert_eq!(app.report.as_ref().unwrap().2, u16::MAX);
    app.handle(Action::Home);
    assert_eq!(app.report.as_ref().unwrap().2, 0);
}

// Unix only: file permissions and a stand-in executable that is a shell script.
#[cfg(unix)]
mod unix {
    use super::*;
    use serde_json::json;
    use std::os::unix::fs::PermissionsExt;

    fn set_mode(path: &Path, mode: u32) {
        fs::set_permissions(path, fs::Permissions::from_mode(mode)).unwrap();
    }

    fn copy_dir(from: &Path, to: &Path) {
        fs::create_dir_all(to).unwrap();
        for entry in fs::read_dir(from).unwrap().flatten() {
            let target = to.join(entry.file_name());
            if entry.path().is_dir() {
                copy_dir(&entry.path(), &target);
            } else {
                fs::copy(entry.path(), &target).unwrap();
            }
        }
    }

    #[test]
    fn a_bundle_with_a_directory_that_cannot_be_read_is_not_verified() {
        let bundle = scratch("locked").join("bundle");
        copy_dir(&golden(), &bundle);
        let locked = bundle.join("locked");
        fs::create_dir(&locked).unwrap();
        set_mode(&locked, 0o000);
        let app = open(vec![bundle]);
        set_mode(&locked, 0o755);
        let Opened::Bundle(entry) = &app.opened[0] else {
            panic!("a bundle: {}", app.opened[0].name());
        };
        assert!(!entry.verification.valid);
        assert_eq!(entry.verification.errors.len(), 1);
        assert_eq!(entry.verification.bundle_id, entry.manifest.bundle_id);
    }

    /// An executable that answers every command with a line that is no report.
    fn answers_nothing_useful(dir: &Path) -> PathBuf {
        let path = dir.join("stand-in");
        fs::write(&path, "#!/bin/sh\necho not a report\n").unwrap();
        set_mode(&path, 0o755);
        path
    }

    #[test]
    fn a_submission_is_not_acknowledged_by_an_executable_that_does_not_answer() {
        let dir = scratch("submit");
        let absent = dir.join("absent");
        for (mantra, expect) in [
            (
                absent.clone(),
                format!("{} did not start", absent.display()),
            ),
            (
                answers_nothing_useful(&dir),
                "the job status did not read".to_string(),
            ),
        ] {
            let mut app = open(vec![golden()]);
            app.jobs_root = Some(dir.join("jobs"));
            app.mantra = Ok(mantra);
            app.run_command("fit", "--max-iterations 2").unwrap();
            let reason = refused(&mut app, "submit", "");
            assert!(reason.contains(&expect), "{reason}");
            assert!(app.request.as_ref().unwrap().submitted.is_empty());
        }
    }

    #[test]
    fn a_remote_job_is_left_as_it_was_where_the_answer_does_not_read() {
        let dir = scratch("remote");
        let id = "fit-20261116-140000-0001";
        let job = dir.join(id);
        fs::create_dir_all(&job).unwrap();
        let write = |name: &str, value: serde_json::Value| {
            fs::write(job.join(name), serde_json::to_vec(&value).unwrap()).unwrap();
        };
        write(
            "request.json",
            json!({
                "schema_version": "mantra.job-request/v1alpha1",
                "job_id": id,
                "created_at": "2026-11-16T14:00:00Z",
                "argv": ["mantra", "fit", "m.json", "e.json"],
                "cwd": dir.display().to_string(),
                "result": {"kind": "output", "path": job.join("o.json").display().to_string()},
                "submitted_by": {"frontend": "mantra-ui", "pid": 1, "hostname": "here"}
            }),
        );
        write(
            "remote.json",
            json!({
                "schema_version": "mantra.job-remote/v1alpha1",
                "profile": "site",
                "profile_path": dir.join("site.profile.json").display().to_string(),
                "profile_sha256": "0".repeat(64),
                "adapter": "mantra-sites/0",
                "site": "nowhere",
                "remote_dir": "/remote/jobs/x",
                "manager": "direct",
                "submission": "not_accepted",
                "submitted_at": "2026-11-16T14:00:01Z"
            }),
        );
        let mut app = open(vec![job.clone()]);
        assert!(app.selected_remote_job().is_some());
        let state = app.selected_entry().unwrap().status_word().to_string();
        app.mantra = Ok(answers_nothing_useful(&dir));
        for command in ["sync", "retrieve"] {
            let reason = refused(&mut app, command, "");
            assert!(
                reason.starts_with(&format!("{command}: the report did not read: ")),
                "{reason}"
            );
        }
        let absent = dir.join("absent");
        app.mantra = Ok(absent.clone());
        let reason = refused(&mut app, "sync", "");
        assert!(
            reason.contains(&format!("{} did not start", absent.display())),
            "{reason}"
        );
        assert_eq!(app.selected_entry().unwrap().status_word(), state);
    }
}
