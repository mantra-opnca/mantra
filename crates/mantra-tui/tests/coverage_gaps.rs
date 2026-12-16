//! The workspace's remaining refusals and less-travelled drawing paths (issue #324): every
//! shortcut on an empty workspace refused by the command's own reason, the help popup's keys,
//! the palette's fuzzy ghost, a model's compilation notice, the time window clamped at the end
//! of the data, every progress record kind in the monitor's table, a hand-written fit result's
//! warnings and subjects, the committed project store's runs marked across two projects, and a
//! damaged store's runs listed with what failed to read.

use mantra_api::jobs::progress_event::ProgressEvent;
use mantra_tui::action::Action;
use mantra_tui::open::{FitSummary, IterationSummary};
use mantra_tui::theme::{ColorDepth, StateKind, Theme};
use mantra_tui::{screen_lines, App, Focus, MainView, Opened};
use ratatui::backend::TestBackend;
use ratatui::Terminal;
use serde_json::json;
use std::fs;
use std::path::{Path, PathBuf};

fn root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../..")
}

/// The project run that `validation/run-bundle/golden_bundle_b` became in the committed store: `just
/// validation` rewrites the bundle, and its id with it, whenever its study moves.
fn golden_bundle_b_run_id() -> String {
    let manifest: serde_json::Value = serde_json::from_slice(
        &std::fs::read(root().join("validation/run-bundle/golden_bundle_b/manifest.json")).unwrap(),
    )
    .unwrap();
    format!("run-{}", manifest["bundle_id"].as_str().unwrap())
}

/// The committed project store (`validation/project/fixtures/store`): only read by the
/// validation scripts, never rewritten.
fn committed_store() -> PathBuf {
    root().join("validation/project/fixtures/store")
}

fn scratch(label: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("mantra-tui-gaps-{label}-{}", std::process::id()));
    remove(&dir);
    fs::create_dir_all(&dir).unwrap();
    dir
}

/// Removes a tree whose files the store made read-only.
fn remove(dir: &Path) {
    if dir.exists() {
        make_writable(dir);
        let _ = fs::remove_dir_all(dir);
    }
}

fn make_writable(path: &Path) {
    if let Ok(meta) = fs::symlink_metadata(path) {
        let mut permissions = meta.permissions();
        #[allow(clippy::permissions_set_readonly_false)]
        permissions.set_readonly(false);
        let _ = fs::set_permissions(path, permissions);
        if meta.is_dir() {
            for entry in fs::read_dir(path).unwrap().flatten() {
                make_writable(&entry.path());
            }
        }
    }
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

fn plain() -> Theme {
    Theme {
        depth: ColorDepth::None,
        glyphs: false,
    }
}

fn terminal(width: u16, height: u16) -> Terminal<TestBackend> {
    Terminal::new(TestBackend::new(width, height)).unwrap()
}

fn draw(app: &mut App, terminal: &mut Terminal<TestBackend>) -> String {
    terminal.draw(|frame| app.render(frame)).unwrap();
    screen_lines(terminal.backend().buffer()).join("\n")
}

fn inspector(app: &App) -> String {
    mantra_tui::views::details::lines(app)
        .iter()
        .map(|line| line.to_string())
        .collect::<Vec<_>>()
        .join("\n")
}

fn progress_line(sequence: u64, event: &str, status: &str, extra: &str) -> String {
    format!(
        "{{\"schema_version\":\"mantra.progress-event/v1alpha1\",\"sequence\":{sequence},\"elapsed_ms\":{},\"level\":\"normal\",\"event\":\"{event}\",\"command\":\"fit\",\"status\":\"{status}\"{extra}}}",
        sequence * 250
    )
}

#[test]
fn every_shortcut_on_an_empty_workspace_is_refused_by_the_commands_own_reason() {
    let mut app = App::open(Vec::new(), plain());
    let mut screen = terminal(120, 40);
    app.focus = Focus::Runs;
    for (key, expected) in [
        ('o', "plot: nothing is opened"),
        ('x', "residual: nothing is opened"),
        ('a', "residual: nothing is opened"),
        ('N', "replicate: nothing is opened"),
        ('P', "replicate: nothing is opened"),
        ('r', "refresh: nothing is opened"),
        ('c', "cancel: nothing is opened"),
        ('d', "detach: nothing is opened"),
        ('m', "mark: nothing is opened"),
        ('C', "compare: mark two project runs first (m)"),
        ('b', "compare: mark two project runs first (m)"),
        ('B', "compare: mark two project runs first (m)"),
    ] {
        app.set_status("", StateKind::Neutral);
        app.handle(Action::Char(key));
        assert_eq!(app.status, expected, "key {key}");
        assert_eq!(app.status_kind, StateKind::Fail, "key {key}");
        draw(&mut app, &mut screen);
    }
    // The run list, the event table and the plot have nothing to move over.
    app.handle(Action::Down);
    assert_eq!(app.selected, 0);
    app.focus = Focus::Events;
    app.handle(Action::Down);
    app.handle(Action::Backspace);
    assert_eq!(app.events_cursor, 0);
    app.focus = Focus::Plot;
    app.handle(Action::Right);
    assert_eq!(app.plot_cursor, 0);
    app.handle(Action::Char('<'));
    assert_eq!(app.status, "the window applies to a plot against time");
    assert_eq!(app.status_kind, StateKind::Fail);
    app.handle(Action::Char('0'));
    assert_eq!(app.status, "window: nothing is opened");
    app.handle(Action::Backspace);
    assert_eq!(
        app.status, "window: nothing is opened",
        "an unbound key is ignored"
    );
    assert_eq!(app.x_window, None);

    // Commands that refuse before they reach a project.
    for (id, argument, expected) in [
        (
            "plotset",
            "panels bogus",
            "plotset: `bogus` is not `render`",
        ),
        ("figure", "prev", "figure next: open a plotset first"),
        ("figure", "", "figure: give a figure ref, id or short id"),
        ("export", "out.svg", "export: show a project figure first"),
        ("fly", "", "`fly` is not a command"),
    ] {
        let message = app.run_command(id, argument).unwrap_err();
        assert!(message.contains(expected), "{id} {argument}: {message}");
    }
    assert!(app.replicates().is_empty());
    assert_eq!(MainView::Figure.word(), "figure");
    assert!(mantra_tui::views::compare::rows(&app).2.is_empty());
    assert!(mantra_tui::views::compare::inspector_lines(&app).is_empty());
    assert!(mantra_tui::views::monitor::inspector_lines(&app).is_empty());

    // An empty status leaves the footer to the key hints.
    app.status = String::new();
    let text = draw(&mut app, &mut screen);
    assert!(text.contains("q quit | ? help"), "{text}");

    // The help popup: its keys scroll it, an unbound one is ignored, Esc closes it.
    app.focus = Focus::Runs;
    app.handle(Action::Char('?'));
    assert!(app.help);
    let text = draw(&mut app, &mut terminal(120, 20));
    assert!(
        text.contains("help - lines 1") && text.contains("Home End - Esc closes"),
        "{text}"
    );
    app.handle(Action::Down);
    app.handle(Action::Char('j'));
    assert_eq!(app.help_scroll, 2);
    app.handle(Action::Up);
    assert_eq!(app.help_scroll, 1);
    app.handle(Action::Char('k'));
    assert_eq!(app.help_scroll, 0);
    app.handle(Action::PageDown);
    let page = app.help_scroll;
    assert!(page > 1, "a page is more than a line: {page}");
    app.handle(Action::Down);
    app.handle(Action::PageUp);
    assert_eq!(app.help_scroll, 1);
    app.handle(Action::Backspace);
    assert_eq!(app.help_scroll, 1);
    app.handle(Action::Home);
    assert_eq!(app.help_scroll, 0);
    app.handle(Action::Escape);
    assert!(!app.help);

    // The palette: an unbound key is ignored, a fuzzy word shows its command as a ghost, a
    // completed command whose argument is optional waits for it or the default.
    app.handle(Action::FocusPalette);
    app.handle(Action::PageUp);
    assert!(app.palette.input.is_empty());
    for c in "hlp".chars() {
        app.handle(Action::Char(c));
    }
    let text = draw(&mut app, &mut screen);
    assert!(text.contains("-> help"), "{text}");
    app.handle(Action::Escape);
    assert!(app.palette.input.is_empty());
    for c in "subj".chars() {
        app.handle(Action::Char(c));
    }
    app.handle(Action::Enter);
    assert_eq!(app.palette.input.trim(), "subject");
    assert!(
        app.status.contains("or Enter for the default"),
        "{}",
        app.status
    );
    draw(&mut app, &mut screen);

    // `q` in a panel quits.
    app.focus = Focus::Runs;
    app.handle(Action::Char('q'));
    assert!(app.quit);
}

#[test]
fn a_five_compartment_model_shows_its_backend_notice_and_the_window_stops_at_the_data() {
    let model = root().join("fixtures/mammillary_five_compartment.model.json");
    let events = root().join("fixtures/mammillary_five_compartment.events.json");
    let mut app = App::open(vec![model, events], plain());
    assert_eq!(app.opened.len(), 1, "{:?}", app.opened[0].name());
    let Opened::ModelEvents(entry) = &app.opened[0] else {
        panic!("not a model and events pair: {}", app.opened[0].kind_word());
    };
    assert_eq!(entry.compilation_notices.len(), 1);
    let text = inspector(&app);
    assert!(
        text.contains(
            "  notice: 4 reversible peripheral compartments exceed the analytical kernel's limit"
        ),
        "{text}"
    );

    let (data_lo, data_hi) = app.plot_spec().unwrap().bounds().unwrap().0;
    assert!(data_hi > data_lo);
    app.focus = Focus::Plot;
    app.handle(Action::Char('+'));
    let (lo, hi) = app.x_window.expect("zoomed in");
    assert!((hi - lo - (data_hi - data_lo) / 2.0).abs() < 1e-9 * (data_hi - data_lo));
    // Pan right past the end: the window keeps its width and stops at the data's end.
    for _ in 0..6 {
        app.handle(Action::Char('>'));
    }
    let (lo, hi) = app.x_window.expect("still zoomed");
    assert_eq!(hi, data_hi);
    assert!((hi - lo - (data_hi - data_lo) / 2.0).abs() < 1e-9 * (data_hi - data_lo));
    assert!(app.status.starts_with("window "), "{}", app.status);
    // `0` drops the window.
    app.handle(Action::Char('0'));
    assert_eq!(app.x_window, None);
    draw(&mut app, &mut terminal(140, 45));
}

#[test]
fn the_monitor_table_names_every_progress_record_kind_and_a_remote_supervisor() {
    let dir = scratch("monitor");
    let job = dir.join("jobs/fit-20261018-110000-0001");
    fs::create_dir_all(&job).unwrap();
    for name in ["request.json", "supervisor.json"] {
        fs::copy(
            root().join("validation/project/fixtures/jobs").join(name),
            job.join(name),
        )
        .unwrap();
    }
    let feed = [
        progress_line(0, "run_started", "running", ",\"started_unix_ms\":1000"),
        progress_line(
            1,
            "fit_iteration",
            "running",
            ",\"completed\":1,\"unit\":\"outer_iteration\",\"metrics\":{\"objective\":4.0}",
        ),
    ]
    .join("\n")
        + "\n";
    fs::write(job.join("progress.jsonl"), feed).unwrap();
    let mut app = App::open(vec![job.clone()], plain());
    assert_eq!(app.opened.len(), 1);
    assert!(app.opened[0].job().is_some());
    let text = inspector(&app);
    assert!(text.contains("argv           mantra fit "), "{text}");
    let text = mantra_tui::views::monitor::inspector_lines(&app)
        .iter()
        .map(|l| l.to_string())
        .collect::<Vec<_>>()
        .join("\n");
    assert!(
        text.contains("pid 4243 on node07 (not on this host)"),
        "{text}"
    );

    let kinds = [
        (
            "run_started",
            "running",
            ",\"message\":\"begun\"",
            "run started",
            "begun",
        ),
        (
            "phase_started",
            "running",
            ",\"phase\":\"load\"",
            "phase started",
            "load",
        ),
        (
            "phase_completed",
            "running",
            ",\"phase\":\"estimate\"",
            "phase completed",
            "estimate",
        ),
        (
            "progress",
            "running",
            ",\"completed\":3,\"total\":10,\"unit\":\"subject\"",
            "progress",
            "3 subject of 10",
        ),
        (
            "warning_summary",
            "running",
            ",\"counts\":{\"notice\":2},\"message\":\"two notices\"",
            "warnings",
            "two notices",
        ),
        (
            "artifact_written",
            "running",
            ",\"path\":\"estimates.json\"",
            "artifact",
            "estimates.json",
        ),
        (
            "run_completed",
            "completed",
            ",\"message\":\"all done\"",
            "run completed",
            "all done",
        ),
        (
            "run_partial",
            "partial",
            ",\"message\":\"some failed\"",
            "run partial",
            "some failed",
        ),
        (
            "run_failed",
            "failed",
            ",\"message\":\"stopped\"",
            "run failed",
            "stopped",
        ),
        // A population search's events and a library stage (issue #417), each in its own words
        // (the details column is cut at the table's width).
        (
            "search_generation",
            "running",
            ",\"search\":{\"restart\":1,\"generation\":7,\"best\":12.5,\"finite\":30,\"failed\":2}",
            "generation",
            "run 2 generation 7 best 12.5000",
        ),
        (
            "search_stopped",
            "running",
            ",\"search\":{\"restart\":0},\"message\":\"no improvement\"",
            "search stopped",
            "run 1 stopped: no improvement",
        ),
        (
            "polish_started",
            "running",
            ",\"search\":{\"polish\":2,\"polishes\":3}",
            "polish started",
            "polish 2 of 3",
        ),
        (
            "stage_started",
            "running",
            ",\"stage\":\"uncertainty\"",
            "stage",
            "uncertainty",
        ),
    ];
    // The table shows the last six rows of what it holds: two batches.
    for batch in kinds.chunks(5) {
        let events: Vec<ProgressEvent> = batch
            .iter()
            .enumerate()
            .map(|(i, (event, status, extra, _, _))| {
                serde_json::from_str(&progress_line(10 + i as u64, event, status, extra)).unwrap()
            })
            .collect();
        app.opened[0].progress_mut().unwrap().tail.iterations = events.into_iter().collect();
        app.view = MainView::Monitor;
        let text = draw(&mut app, &mut terminal(150, 45));
        for (_, _, _, word, details) in batch {
            assert!(
                text.lines()
                    .any(|l| l.contains(word) && l.contains(details)),
                "no `{word}` row with `{details}`:\n{text}"
            );
        }
    }

    // The inspector names the latest stage and the latest search event, in the table's words.
    let tail = &mut app.opened[0].progress_mut().unwrap().tail;
    tail.latest_stage = Some("multistart".into());
    tail.latest_search = Some(
        serde_json::from_str(&progress_line(
            30,
            "polish_started",
            "running",
            ",\"search\":{\"polish\":1,\"polishes\":4}",
        ))
        .unwrap(),
    );
    let text = mantra_tui::views::monitor::inspector_lines(&app)
        .iter()
        .map(|l| l.to_string())
        .collect::<Vec<_>>()
        .join("\n");
    assert!(
        text.contains("stage") && text.contains("multistart"),
        "{text}"
    );
    assert!(
        text.lines()
            .any(|l| l.contains("search") && l.contains("polish 1 of 4")),
        "{text}"
    );
    remove(&dir);
}

#[test]
fn a_hand_written_fit_result_lists_its_warnings_subjects_and_rejections() {
    let dir = scratch("fit");
    let path = dir.join("fit.json");
    let fit = json!({
        "optimizer": "rtr",
        "objective": 12.5,
        "converged": true,
        "stopped_at_noise_floor": true,
        "iterations": [
            {"iteration": 1, "objective": 13.0, "gradient_norm": 0.5,
             "rejection_reason": {"kind": "radius"}},
            {"iteration": 2, "objective": 12.5, "gradient_norm": 0.1,
             "rejection_reason": "trust_region_shrunk"},
            {"iteration": 3, "objective": 12.5, "gradient_norm": 0.01,
             "rejection_reason": null}
        ],
        "model": {"id": "hand-model", "parameters": [{"id": "CL", "value": 2.0}]},
        "boundary_diagnostics": ["CL is near its bound"],
        "conditional_hessian_audit": {"flagged": [{"block": "s1"}], "not_audited": []},
        "execution": {"threads": 1},
        "population_evaluation": {
            "objective_name": "LaplaceContinuous",
            "total_subjects": 2, "evaluated_subjects": 2, "failed_subjects": 0,
            "subjects": [
                {"subject": "s1", "converged": false, "predictions": []},
                {"subject": "s2", "predictions": []}
            ]
        }
    });
    fs::write(&path, serde_json::to_vec(&fit).unwrap()).unwrap();

    let summary: FitSummary = serde_json::from_value(fit.clone()).unwrap();
    assert_eq!(summary.model_id(), Some("hand-model"));
    assert_eq!(
        summary.audit_message().as_deref(),
        Some("1 flagged, 0 not audited")
    );
    assert_eq!(summary.convergence_word(), "converged at the noise floor");
    assert_eq!(summary.rejected_iterations(), 2);
    let rejections: Vec<Option<String>> =
        summary.iterations.iter().map(|i| i.rejection()).collect();
    assert_eq!(
        rejections,
        vec![
            Some("{\"kind\":\"radius\"}".to_string()),
            Some("trust_region_shrunk".to_string()),
            None
        ]
    );
    assert!(!IterationSummary::default().rejected());
    // An audit that flags nothing has no message; one with its own message keeps it.
    let mut quiet = fit.clone();
    quiet["conditional_hessian_audit"] = json!({"flagged": [], "not_audited": []});
    let quiet: FitSummary = serde_json::from_value(quiet).unwrap();
    assert_eq!(quiet.audit_message(), None);
    let mut worded = fit.clone();
    worded["conditional_hessian_audit"]["message"] = json!("1 of 2 blocks nearly singular");
    let worded: FitSummary = serde_json::from_value(worded).unwrap();
    assert_eq!(
        worded.audit_message().as_deref(),
        Some("1 of 2 blocks nearly singular")
    );

    let mut app = App::open(vec![path.clone()], plain());
    assert!(matches!(app.opened[0], Opened::FitOutput(_)));
    let text = inspector(&app);
    assert!(text.contains("WARNINGS (2)"), "{text}");
    assert!(text.contains("CL is near its bound"), "{text}");
    assert!(text.contains("1 flagged, 0 not audited"), "{text}");
    assert!(text.contains("{\"threads\":1}"), "{text}");
    // The selected subject's mode search, by what the result says of it.
    for (subject, word) in [("s1", "not converged"), ("s2", "n/a")] {
        app.run_command("subject", subject).unwrap();
        let text = inspector(&app);
        let line = text
            .lines()
            .find(|l| l.contains("mode search"))
            .unwrap_or_else(|| panic!("no mode search line:\n{text}"));
        assert!(line.trim_end().ends_with(word), "{subject}: {line}");
    }
    draw(&mut app, &mut terminal(140, 45));
    remove(&dir);
}

fn select_attempt(app: &mut App, project: &Path, attempt: &str) {
    app.selected = app
        .opened
        .iter()
        .position(|e| e.project_run() == Some((project, attempt)))
        .unwrap_or_else(|| panic!("{attempt} is not opened from {}", project.display()));
}

#[test]
fn marks_in_two_projects_do_not_compare_and_a_comparison_without_a_candidate_says_so() {
    let dir = scratch("marks");
    let first = dir.join("first");
    let second = dir.join("second");
    copy_dir(&committed_store(), &first);
    copy_dir(&committed_store(), &second);
    let mut app = App::open(vec![first.clone(), second.clone()], plain());
    let mut screen = terminal(160, 50);
    assert_eq!(app.opened.len(), 8, "four runs from each project");
    // A surface exploration's `report` is not a simulation report: it is left alone.
    let exploration = app
        .opened
        .iter()
        .find(|e| e.project_run() == Some((first.as_path(), "import-20261017-120000-0003")))
        .unwrap();
    let Opened::Bundle(bundle) = exploration else {
        panic!("a project run opens as a bundle");
    };
    assert!(bundle.simulation.is_none());
    assert!(bundle.problems.is_empty(), "{:?}", bundle.problems);
    assert!(bundle.verification.valid);

    select_attempt(&mut app, &first, "import-20261017-120000-0001");
    assert!(app.run_command("mark", "").unwrap().contains("as A"));
    select_attempt(&mut app, &second, "import-20261017-120000-0002");
    assert!(app.run_command("mark", "").unwrap().contains("as B"));
    assert_eq!(
        app.run_command("compare", "").unwrap_err(),
        "compare: the marked runs are in different projects"
    );

    // Two runs of one project compare; with the marks then cleared, `compare` asks for them.
    app.run_command("mark", "clear").unwrap();
    select_attempt(&mut app, &first, "import-20261017-120000-0001");
    app.run_command("mark", "").unwrap();
    select_attempt(&mut app, &first, "import-20261017-120000-0002");
    app.run_command("mark", "").unwrap();
    let status = app.run_command("compare", "").unwrap();
    assert!(
        status.starts_with("compared import-20261017-120000-0002 with import-20261017-120000-0001"),
        "{status}"
    );
    draw(&mut app, &mut screen);
    app.marks.clear();
    assert_eq!(
        app.run_command("compare", "").unwrap_err(),
        "compare: mark two project runs first (m, or `mark`)"
    );
    select_attempt(&mut app, &first, "import-20261017-120000-0001");
    app.run_command("mark", "").unwrap();
    assert_eq!(
        app.run_command("compare", "marked").unwrap_err(),
        "compare: one run is marked; mark a candidate too"
    );

    // A view other than the comparison's has no comparison rows.
    app.view = MainView::Observations;
    assert!(mantra_tui::views::compare::rows(&app).2.is_empty());
    // With no compared candidate, the inspector and every view say so.
    app.comparison.as_mut().unwrap().candidate = 99;
    let text = mantra_tui::views::compare::inspector_lines(&app)
        .iter()
        .map(|l| l.to_string())
        .collect::<Vec<_>>()
        .join("\n");
    assert!(text.contains("none compared"), "{text}");
    for view in ["subjects", "estimates"] {
        app.run_command("compare", view).unwrap();
        let text = draw(&mut app, &mut screen);
        if view == "subjects" {
            assert!(mantra_tui::views::compare::rows(&app).2.is_empty());
            assert!(
                text.contains("no compared candidate: every candidate is failed or indeterminate"),
                "{text}"
            );
        }
    }
    remove(&dir);
}

#[test]
fn a_damaged_store_lists_each_run_with_what_did_not_read() {
    let dir = scratch("damaged");
    let project_dir = dir.join("project");
    copy_dir(&committed_store(), &project_dir);
    make_writable(&project_dir);
    // The exploration's report object is gone, and one run record does not parse.
    let report_hex = "944232e829962c339b98174621123fc968fe8bc8175005a977417e53dad23021";
    fs::remove_file(
        project_dir
            .join("objects/sha256")
            .join(&report_hex[..2])
            .join(report_hex),
    )
    .unwrap();
    let broken = project_dir.join(format!("manifests/runs/{}.json", golden_bundle_b_run_id()));
    fs::write(&broken, "{ not a run record").unwrap();

    let app = App::open(vec![project_dir.clone()], plain());
    assert_eq!(app.opened.len(), 4);
    let invalid: Vec<(&Path, &str)> = app
        .opened
        .iter()
        .filter_map(|e| match e {
            Opened::Invalid { path, reason } => Some((path.as_path(), reason.as_str())),
            _ => None,
        })
        .collect();
    assert_eq!(invalid.len(), 1, "{invalid:?}");
    assert_eq!(invalid[0].0, broken.as_path());
    assert!(!invalid[0].1.is_empty());

    let exploration = app
        .opened
        .iter()
        .find(|e| e.project_run().map(|(_, a)| a) == Some("import-20261017-120000-0003"))
        .unwrap();
    let Opened::Bundle(bundle) = exploration else {
        panic!("a project run opens as a bundle");
    };
    assert!(!bundle.verification.valid);
    assert_eq!(bundle.verification.errors.len(), 1);
    assert!(
        bundle.verification.errors[0].starts_with("report.json: "),
        "{:?}",
        bundle.verification.errors
    );
    assert!(bundle.verification.errors[0].contains(report_hex));
    assert_eq!(exploration.status_word(), "invalid");

    // A project whose run directory is not a directory is listed invalid with the reason.
    let unlisted = dir.join("unlisted");
    fs::create_dir_all(unlisted.join("manifests")).unwrap();
    fs::copy(
        committed_store().join("project.json"),
        unlisted.join("project.json"),
    )
    .unwrap();
    fs::write(unlisted.join("manifests/runs"), "not a directory").unwrap();
    let app = App::open(vec![unlisted.clone()], plain());
    assert_eq!(app.opened.len(), 1);
    let Opened::Invalid { path, reason } = &app.opened[0] else {
        panic!("{}", app.opened[0].kind_word());
    };
    assert_eq!(path, &unlisted);
    assert!(reason.contains("runs"), "{reason}");
    remove(&dir);
}
