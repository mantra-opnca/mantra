//! Understanding the data before a fit, and finding things (issue #189, the 11 November
//! workflow comment, sections 1 and 2): a source CSV bound by its declared profile is previewed
//! with what `mantra bind-data` would write and nothing is written until `bind save`; an
//! invalid declaration is a named refusal with no events; a display filter changes no analysis
//! data; the palette finds opened artifacts and paths, and choosing one never runs anything
//! else; an artifact whose file changed on disk says so until it is re-read.

use mantra_tui::action::Action;
use mantra_tui::command::SuggestionKind;
use mantra_tui::theme::{ColorDepth, StateKind, Theme};
use mantra_tui::{screen_lines, App, Focus};
use ratatui::backend::TestBackend;
use ratatui::Terminal;
use std::fs;
use std::path::{Path, PathBuf};

fn root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../..")
}

fn fixture(name: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures")
        .join(name)
}

fn scratch(label: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!(
        "mantra-tui-data-preview-{label}-{}",
        std::process::id()
    ));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();
    dir
}

fn ascii() -> Theme {
    Theme {
        depth: ColorDepth::None,
        glyphs: false,
    }
}

fn draw(app: &mut App, terminal: &mut Terminal<TestBackend>) -> String {
    terminal.draw(|frame| app.render(frame)).unwrap();
    screen_lines(terminal.backend().buffer()).join("\n")
}

fn harness(paths: Vec<PathBuf>) -> (App, Terminal<TestBackend>) {
    let app = App::open(paths, ascii());
    let terminal = Terminal::new(TestBackend::new(150, 48)).unwrap();
    (app, terminal)
}

fn type_text(app: &mut App, text: &str) {
    for c in text.chars() {
        app.handle(Action::Char(c));
    }
}

fn inspector_text(app: &App) -> String {
    mantra_tui::views::details::lines(app)
        .iter()
        .map(|line| line.to_string())
        .collect::<Vec<_>>()
        .join("\n")
}

fn cli(words: &[&str]) -> Result<String, String> {
    mantra_tui::draft::run_cli(&words.iter().map(|w| w.to_string()).collect::<Vec<_>>())
}

fn bind_argument(source: &Path, profile: &Path) -> String {
    format!("{} {}", source.display(), profile.display())
}

#[test]
fn a_binding_preview_shows_what_bind_data_writes_and_writes_nothing_until_saved() {
    let dir = scratch("preview");
    let source = dir.join("all_states.csv");
    let profile = dir.join("all_states.binding.json");
    fs::copy(fixture("all_states.csv"), &source).unwrap();
    fs::copy(fixture("all_states.binding.json"), &profile).unwrap();
    let (mut app, mut terminal) = harness(Vec::new());
    assert!(
        app.dispatch("bind", &bind_argument(&source, &profile), "palette"),
        "{}",
        app.status
    );
    // The CLI's own binding of the same two files.
    let events_cli = dir.join("cli.events.json");
    let report_cli = dir.join("cli.report.json");
    cli(&[
        "bind-data",
        source.to_str().unwrap(),
        "--binding",
        profile.to_str().unwrap(),
        "--output",
        events_cli.to_str().unwrap(),
        "--report-output",
        report_cli.to_str().unwrap(),
    ])
    .unwrap();
    let report: serde_json::Value =
        serde_json::from_slice(&fs::read(&report_cli).unwrap()).unwrap();
    let binding = app.selected_entry().unwrap().binding().unwrap();
    assert_eq!(
        serde_json::to_value(&binding.report).unwrap(),
        report,
        "the preview's report is the one bind-data writes"
    );
    // Every record state is counted under its own word, none merged.
    let text = inspector_text(&app);
    for (state, count) in report["state_counts"].as_object().unwrap() {
        assert!(
            text.lines()
                .any(|l| l.trim_start().starts_with(state.as_str())
                    && l.trim_end().ends_with(&count.to_string())),
            "{state} {count} in:\n{text}"
        );
    }
    for state in ["observed", "censored", "missing", "excluded", "dose"] {
        assert!(report["state_counts"].get(state).is_some(), "{state}");
    }
    assert!(app
        .status
        .contains("11 source rows became 17 canonical records"));
    assert!(app.status.contains("a preview"), "{}", app.status);
    // The table shows both endpoints and the declared values as they are written.
    app.focus = Focus::Events;
    let screen = draw(&mut app, &mut terminal);
    assert!(
        screen.contains("parent") && screen.contains("metaboli"),
        "{screen}"
    );
    assert!(screen.contains("period = 2"), "{screen}");
    assert!(!screen.contains("Level("), "no debug text: {screen}");
    // Selecting the censored record reveals its source row and the rule that made a second
    // record from it.
    let censored = app
        .filtered_records()
        .iter()
        .position(|r| r.source_row == 4 && mantra_api::data::event_state(&r.event) == "censored")
        .expect("the censored record");
    app.events_cursor = censored;
    assert_eq!(app.strip_record(), Some(("s1".to_string(), 4)));
    let text = inspector_text(&app);
    assert!(
        text.contains("data row 4 (counted from 0 after the header), line 6 of the file"),
        "{text}"
    );
    assert!(text.contains("s1,2,0,,,0,1,0.1,0,,1,70,2"), "{text}");
    assert!(text.contains("2 canonical record(s)"), "{text}");
    assert!(
        text.contains("series 'period' change event emitted from column 'PERIOD'"),
        "{text}"
    );
    // Nothing was written by the preview.
    let written: Vec<_> = fs::read_dir(&dir)
        .unwrap()
        .flatten()
        .map(|e| e.file_name().to_string_lossy().into_owned())
        .collect();
    assert_eq!(written.len(), 4, "{written:?}");
    // A display filter is not a data cut: the fingerprint of what would be written stays.
    let before = binding_fingerprint(&app);
    assert!(app.dispatch("subject", "s1", "palette"));
    assert!(app.dispatch("window", "0 2", "palette"), "{}", app.status);
    assert!(app.status.contains("display only"), "{}", app.status);
    assert_eq!(binding_fingerprint(&app), before);
    // `bind save` writes exactly the CLI's bytes, and never over a file.
    let events_ui = dir.join("ui.events.json");
    let report_ui = dir.join("ui.report.json");
    assert!(
        app.dispatch(
            "bind",
            &format!("save {} {}", events_ui.display(), report_ui.display()),
            "palette"
        ),
        "{}",
        app.status
    );
    assert_eq!(
        fs::read(&events_ui).unwrap(),
        fs::read(&events_cli).unwrap()
    );
    assert_eq!(
        fs::read(&report_ui).unwrap(),
        fs::read(&report_cli).unwrap()
    );
    assert!(!app.dispatch("bind", &format!("save {}", events_ui.display()), "palette"));
    assert!(app.status.contains("is not overwritten"), "{}", app.status);
}

fn binding_fingerprint(app: &App) -> Option<String> {
    app.opened
        .iter()
        .find_map(|e| e.binding())
        .and_then(|b| b.report.semantic_event_fingerprint.clone())
}

/// One invalid declaration: the edit of the fixture, and what the refusal must name.
struct Invalid {
    label: &'static str,
    csv: fn(&str) -> String,
    profile: fn(&mut serde_json::Value),
    names: &'static str,
}

#[test]
fn each_invalid_declaration_is_a_named_refusal_with_no_events() {
    let csv = fs::read_to_string(fixture("all_states.csv")).unwrap();
    let profile: serde_json::Value =
        serde_json::from_slice(&fs::read(fixture("all_states.binding.json")).unwrap()).unwrap();
    let same = |text: &str| text.to_string();
    let cases = [
        Invalid {
            label: "tie",
            // The dose and the observation at time 0 with no declared order.
            csv: |t| {
                t.replace("s1,0,1,100,,1,0,,0,,,70,1", "s1,0,1,100,,1,0,,,,,70,1")
                    .replace("s1,0,0,,0.05,0,0,,1,,1,70,1", "s1,0,0,,0.05,0,0,,,,1,70,1")
            },
            profile: |_| {},
            names: "ordering relative to actions or observations at time 0",
        },
        Invalid {
            label: "endpoint",
            csv: |t| t.replace("s1,1.5,0,,0.4,0,0,,,,2,70,1", "s1,1.5,0,,0.4,0,0,,,,3,70,1"),
            profile: |_| {},
            names: "unsupported endpoint code '3'",
        },
        Invalid {
            label: "evid",
            csv: |t| t.replace("s1,1,0,,2.0,0,0,,,,1,70,1", "s1,1,7,,2.0,0,0,,,,1,70,1"),
            profile: |_| {},
            names: "EVID",
        },
        Invalid {
            label: "bound",
            // A censored record with no limit.
            csv: |t| t.replace("s1,2,0,,,0,1,0.1,0,,1,70,2", "s1,2,0,,,0,1,,0,,1,70,2"),
            profile: |_| {},
            names: "LLOQ",
        },
        Invalid {
            label: "covariate",
            // A time-invariant covariate that differs within a subject: never carried forward.
            csv: |t| t.replace("s1,3,0,,,1,0,,,,1,70,2", "s1,3,0,,,1,0,,,,1,71,2"),
            profile: |_| {},
            names: "differing values for covariate 'wt'",
        },
        Invalid {
            label: "state",
            // The censoring code is no longer declared.
            csv: same,
            profile: |p| p["cens_mapping"]["true_values"] = serde_json::json!(["9"]),
            names: "unknown CENS boolean code '1'",
        },
        Invalid {
            label: "series",
            // A series level the declaration does not have.
            csv: |t| t.replace("s2,2,0,,0.6,0,0,,0,,2,82,2", "s2,2,0,,0.6,0,0,,0,,2,82,5"),
            profile: |_| {},
            names: "PERIOD",
        },
    ];
    for case in cases {
        let dir = scratch(case.label);
        let source = dir.join("source.csv");
        let profile_path = dir.join("profile.json");
        let text = (case.csv)(&csv);
        let mut edited = profile.clone();
        (case.profile)(&mut edited);
        assert!(
            text != csv || edited != profile,
            "{}: the case edits nothing",
            case.label
        );
        fs::write(&source, &text).unwrap();
        fs::write(&profile_path, serde_json::to_vec_pretty(&edited).unwrap()).unwrap();
        let (mut app, mut terminal) = harness(Vec::new());
        let ran = app.dispatch("bind", &bind_argument(&source, &profile_path), "palette");
        assert!(!ran, "{}: {}", case.label, app.status);
        assert!(
            app.status.contains("refused, no events") && app.status.contains(case.names),
            "{}: {}",
            case.label,
            app.status
        );
        assert_eq!(app.status_kind, StateKind::Fail);
        // The refused binding stays listed with its reason, and holds no events at all.
        let entry = app.selected_entry().expect("listed");
        let binding = entry.binding().expect("a binding entry");
        assert!(binding.events.is_none(), "{}", case.label);
        assert_eq!(binding.report.canonical_record_count, 0);
        assert_eq!(entry.status_word(), "failed");
        assert!(app.filtered_records().is_empty());
        let screen = draw(&mut app, &mut terminal);
        assert!(screen.contains("no events were bound"), "{screen}");
        assert!(inspector_text(&app).contains(case.names), "{}", case.label);
        // And nothing can be saved from it.
        let out = dir.join("events.json");
        assert!(!app.dispatch("bind", &format!("save {}", out.display()), "palette"));
        assert!(app.status.contains("no events to write"), "{}", app.status);
        assert!(!out.exists());
        // Fixing the source and re-reading binds it.
        fs::write(&source, &csv).unwrap();
        fs::write(&profile_path, serde_json::to_vec_pretty(&profile).unwrap()).unwrap();
        assert!(app.dispatch("refresh", "", "key"), "{}", app.status);
        assert!(app.selected_entry().unwrap().binding().unwrap().bound());
    }
}

#[test]
fn a_bare_csv_is_never_read_as_events_and_bind_names_what_it_needs() {
    let (mut app, _) = harness(vec![fixture("all_states.csv")]);
    let entry = app.selected_entry().unwrap();
    assert_eq!(entry.status_word(), "invalid");
    assert!(
        inspector_text(&app).contains("binding profile"),
        "{}",
        inspector_text(&app)
    );
    assert!(app.selected_entry().unwrap().events().is_none());
    // A CSV followed by its profile on the command line is the preview.
    let (opened, _) = harness(vec![
        fixture("all_states.csv"),
        fixture("all_states.binding.json"),
    ]);
    assert_eq!(opened.opened.len(), 1);
    assert!(opened.opened[0].binding().is_some_and(|b| b.bound()));
    // The refusals of the command itself.
    let model = root().join("fixtures/one_compartment_oral.model.json");
    for (argument, names) in [
        (
            fixture("all_states.csv").display().to_string(),
            "its binding profile are needed",
        ),
        (
            format!(
                "{} {}",
                model.display(),
                fixture("all_states.binding.json").display()
            ),
            "is not a .csv source",
        ),
        (
            format!(
                "{} {}",
                fixture("all_states.csv").display(),
                model.display()
            ),
            "is not a mantra.data-binding profile",
        ),
        (
            format!(
                "{} {} {}",
                fixture("all_states.csv").display(),
                fixture("all_states.binding.json").display(),
                model.display()
            ),
            "is not a mantra.unit-definitions document",
        ),
        (
            "/nowhere/x.csv /nowhere/p.json".to_string(),
            "does not exist",
        ),
        ("save".to_string(), "not a data binding"),
    ] {
        let before = app.opened.len();
        assert!(!app.dispatch("bind", &argument, "palette"), "{argument}");
        assert!(app.status.contains(names), "{argument}: {}", app.status);
        assert_eq!(app.opened.len(), before, "a refused bind opens nothing");
    }
}

#[test]
fn the_palette_finds_an_opened_artifact_and_choosing_it_only_selects_it() {
    let golden = root().join("validation/run-bundle/golden_bundle");
    let (mut app, mut terminal) = harness(vec![
        golden,
        root().join("fixtures/one_compartment_oral.model.json"),
        root().join("fixtures/one_compartment_oral.events.json"),
        root().join("fixtures/parent_metabolite_enterohepatic.model.json"),
    ]);
    assert_eq!(app.opened.len(), 3);
    app.handle(Action::FocusPalette);
    type_text(&mut app, "enteroh");
    // No command has that word: the rows are artifacts, each under `select`.
    assert_eq!(app.palette.suggestions.len(), 1);
    assert_eq!(app.palette.suggestions[0].kind, SuggestionKind::Artifact);
    let screen = draw(&mut app, &mut terminal);
    assert!(
        screen.contains("select")
            && screen.contains("003 parent_metabolite_enterohepatic.model.json"),
        "{screen}"
    );
    let journal = app.journal.len();
    app.handle(Action::Enter);
    assert_eq!(app.selected, 2);
    assert!(app.status.contains("nothing was run"), "{}", app.status);
    assert_eq!(app.journal.len(), journal + 1, "one command: the selection");
    assert_eq!(app.journal.back().unwrap().command, "select");
    // By number, by a part of the name, and the refusals.
    assert!(app.dispatch("select", "1", "palette"));
    assert_eq!(app.selected, 0);
    assert!(app.dispatch("select", "enterohepatic", "palette"));
    assert_eq!(app.selected, 2);
    assert!(!app.dispatch("select", "model", "palette"));
    assert!(app.status.contains("names 2 artifacts"), "{}", app.status);
    assert_eq!(app.selected, 2, "an ambiguous name selects nothing");
    assert!(!app.dispatch("select", "9", "palette"));
    assert!(
        app.status.contains("there is no artifact 9"),
        "{}",
        app.status
    );
    assert!(!app.dispatch("select", "nothing-like-this", "palette"));
    assert!(!app.dispatch("select", "", "palette"));
    // A filter that hides the artifact is dropped rather than hiding the selection.
    assert!(app.dispatch("search", "bundle", "palette"));
    assert!(app.dispatch("select", "3", "palette"));
    assert!(app.runs_filter.is_empty());
    // `select ` with nothing typed lists every artifact.
    app.handle(Action::FocusPalette);
    type_text(&mut app, "select ");
    let artifacts = app
        .palette
        .suggestions
        .iter()
        .filter(|s| s.kind == SuggestionKind::Artifact)
        .count();
    assert_eq!(artifacts, 3);
}

#[test]
fn a_path_is_picked_from_the_list_and_filled_never_run() {
    let dir = scratch("picker");
    for name in ["alpha.model.json", "alpha.events.json", "beta.json"] {
        fs::write(dir.join(name), "{}").unwrap();
    }
    fs::create_dir_all(dir.join("alpha-runs")).unwrap();
    let (mut app, mut terminal) = harness(Vec::new());
    app.handle(Action::FocusPalette);
    type_text(&mut app, &format!("open {}/alpha", dir.display()));
    let paths: Vec<String> = app
        .palette
        .suggestions
        .iter()
        .filter(|s| s.kind == SuggestionKind::Path)
        .filter_map(|s| s.detail.clone())
        .collect();
    assert_eq!(paths.len(), 3, "{paths:?}");
    assert!(paths[0].ends_with("alpha-runs/  directory"), "{paths:?}");
    assert!(paths[2].ends_with("alpha.model.json  file"), "{paths:?}");
    // The first row is the command as typed; the arrows reach the paths.
    assert_eq!(app.palette.suggestions[0].kind, SuggestionKind::Command);
    app.handle(Action::Down);
    app.handle(Action::Down);
    app.handle(Action::Down);
    app.handle(Action::Enter);
    assert_eq!(
        app.palette.input,
        format!("open {}/alpha.model.json", dir.display())
    );
    assert!(
        app.opened.is_empty(),
        "a picked path opens nothing by itself"
    );
    assert!(app.status.contains("Enter runs it"), "{}", app.status);
    assert_eq!(app.palette.selected, 0);
    // Tab on a highlighted path fills it too.
    app.palette.set(&format!("open {}/be", dir.display()));
    app.refresh_palette();
    app.handle(Action::Down);
    app.handle(Action::FocusNext);
    assert_eq!(
        app.palette.input,
        format!("open {}/beta.json", dir.display())
    );
    assert_eq!(app.focus, Focus::Palette);
    // Other commands' path arguments complete the same way; an option is not a path.
    app.palette.set(&format!("model save {}/al", dir.display()));
    app.refresh_palette();
    assert!(app
        .palette
        .suggestions
        .iter()
        .any(|s| s.kind == SuggestionKind::Path));
    app.handle(Action::FocusNext);
    assert_eq!(
        app.palette.input,
        format!("model save {}/alpha", dir.display())
    );
    for input in ["report --full", "model set-parameter CL", "plot fit"] {
        app.palette.set(input);
        app.refresh_palette();
        assert!(
            app.palette
                .suggestions
                .iter()
                .all(|s| s.kind != SuggestionKind::Path),
            "{input}"
        );
    }
    // The list follows the highlighted row past the sixth.
    app.palette.clear();
    app.refresh_palette();
    for _ in 0..8 {
        app.handle(Action::Down);
    }
    let ninth = app.palette.suggestions[8].spec.id;
    let screen = draw(&mut app, &mut terminal);
    assert!(
        screen
            .lines()
            .any(|l| l.contains("> 9 ") && l.contains(ninth)),
        "row 9 ({ninth}) is on screen:\n{screen}"
    );
}

#[test]
fn an_artifact_whose_file_changed_on_disk_says_so_until_it_is_re_read() {
    let dir = scratch("changed");
    let model = dir.join("model.json");
    let events = dir.join("events.json");
    fs::copy(
        root().join("fixtures/one_compartment_oral.model.json"),
        &model,
    )
    .unwrap();
    fs::copy(
        root().join("fixtures/one_compartment_oral.events.json"),
        &events,
    )
    .unwrap();
    let (mut app, mut terminal) = harness(vec![model.clone(), events.clone()]);
    assert!(!app.check_disk(), "nothing changed yet");
    assert!(!app.entry_changed_on_disk(0));
    // Rewritten with the same bytes: what is shown is still what is there.
    let bytes = fs::read(&events).unwrap();
    fs::write(&events, &bytes).unwrap();
    assert!(!app.check_disk());
    // A different document under the same name.
    let text = String::from_utf8(bytes.clone()).unwrap();
    let edited = text.replacen("1.86", "1.99", 1);
    assert_ne!(edited, text);
    fs::write(&events, &edited).unwrap();
    // The ticks find it without a command.
    for _ in 0..mantra_tui::app::DISK_CHECK_TICKS {
        app.handle(Action::Tick);
    }
    assert!(app.entry_changed_on_disk(0));
    assert_eq!(app.status_kind, StateKind::Warn);
    assert!(
        app.status.contains("events.json changed on disk") && app.status.contains("`refresh`"),
        "{}",
        app.status
    );
    let screen = draw(&mut app, &mut terminal);
    assert!(screen.contains("changed on disk (r re-reads)"), "{screen}");
    assert!(
        screen
            .lines()
            .any(|l| l.contains("001") && l.contains("opened  changed")),
        "{screen}"
    );
    // What is shown is still what was read.
    assert!(app
        .filtered_records()
        .iter()
        .any(|r| format!("{:?}", r.event).contains("1.86")));
    // It is said once, not at every look.
    app.set_status("something else", StateKind::Ok);
    assert!(!app.check_disk());
    assert_eq!(app.status, "something else");
    assert!(app.dispatch("refresh", "", "key"));
    assert!(!app.entry_changed_on_disk(0));
    assert!(app
        .filtered_records()
        .iter()
        .any(|r| format!("{:?}", r.event).contains("1.99")));
    // A file that is gone is a change too.
    fs::remove_file(&model).unwrap();
    assert!(app.check_disk());
    assert!(
        app.status.contains("model.json changed on disk"),
        "{}",
        app.status
    );
}

#[test]
fn a_project_run_names_its_data_cut_and_a_display_filter_is_said_to_be_one() {
    let store = root().join("validation/project/fixtures/store");
    let (mut app, _) = harness(vec![store]);
    let index = app
        .opened
        .iter()
        .position(|e| e.project_run().is_some() && e.events().is_some())
        .expect("a project run with events");
    assert!(app.dispatch("select", &(index + 1).to_string(), "palette"));
    let text = inspector_text(&app);
    assert!(
        text.contains("ANALYSIS DATA") || text.contains("Analysis data"),
        "{text}"
    );
    assert!(text.contains("view:"), "{text}");
    assert!(
        text.contains("records,") && text.contains("subjects"),
        "{text}"
    );
    assert!(!text.contains("filter the display only"), "{text}");
    assert!(app.dispatch("subject", "next", "key"), "{}", app.status);
    assert!(inspector_text(&app).contains("filter the display only"));
}
