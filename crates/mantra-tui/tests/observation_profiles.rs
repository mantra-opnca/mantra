//! The observations view over a fit's output traces (issue #327): `curves trace` draws, for the
//! selected subject, the figure `mantra plot observations --curve-source trace` writes, with the
//! same layers and tables, and says why where it cannot.

use mantra_api::bundle::BundleEnvironment;
use mantra_tui::theme::{ColorDepth, Theme};
use mantra_tui::{screen_lines, App, MainView};
use ratatui::backend::TestBackend;
use ratatui::Terminal;
use std::cell::RefCell;
use std::fs;
use std::path::{Path, PathBuf};

fn root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../..")
}

struct Capture {
    stdout: RefCell<Vec<String>>,
}

impl mantra_cli::Frontend for Capture {
    fn stdout(&self, text: &str) {
        self.stdout.borrow_mut().push(text.to_string());
    }
    fn warning(&self, _: &str) {}
    fn environment(&self) -> BundleEnvironment {
        BundleEnvironment::capture(vec!["test".into()])
    }
}

fn cli(args: &[&str]) {
    let capture = Capture {
        stdout: RefCell::new(Vec::new()),
    };
    let mut argv = vec!["mantra"];
    argv.extend(args);
    mantra_cli::run_args(argv, &capture).unwrap_or_else(|e| panic!("{args:?}: {e:#}"));
}

fn at(path: &str) -> String {
    root().join(path).display().to_string()
}

#[test]
fn the_observations_view_draws_a_fit_s_traces_as_the_command_does() {
    let dir = std::env::temp_dir().join(format!("mantra-tui-profiles-{}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();
    let bundle = dir.join("fit");
    let b = bundle.display().to_string();
    let events = at("validation/observation_profiles/fixtures/sparse.events.json");
    cli(&[
        "fit",
        &at("validation/basic/fixtures/simple_initial.model.json"),
        &events,
        "--max-iterations",
        "40",
        "--no-uncertainty",
        "--output-trace-request",
        &at("validation/observation_profiles/fixtures/sparse_individual.request.json"),
        "--output-trace-request",
        &at("validation/observation_profiles/fixtures/sparse_typical.request.json"),
        "--bundle",
        &b,
    ]);
    let written = dir.join("profile.json");
    cli(&[
        "plot",
        "observations",
        &b,
        "--diagnostics",
        &b,
        "--curve-source",
        "trace",
        "--trace",
        &b,
        "--subject",
        "simple-02",
        "--output",
        &written.display().to_string(),
    ]);
    let command: mantra_api::plot::Figure =
        serde_json::from_slice(&fs::read(&written).unwrap()).unwrap();

    let mut app = App::open(
        vec![bundle.clone()],
        Theme {
            depth: ColorDepth::None,
            glyphs: false,
        },
    );
    // Without a subject the view draws the observations and says what it needs.
    app.run_command("curves", "trace").unwrap();
    assert_eq!(app.view, MainView::Observations);
    let figure = app.plot_figure().unwrap();
    assert!(
        figure
            .notes
            .iter()
            .any(|n| n == "trace curves: select a subject to draw its curves"),
        "{:?}",
        figure.notes
    );
    app.run_command("subject", "simple-02").unwrap();
    let figure = app.plot_figure().unwrap();
    assert_eq!(figure.layers, command.layers, "the same layers");
    assert_eq!(
        figure.tables, command.tables,
        "the same tables, row for row"
    );
    assert_eq!(
        figure.provenance.model_semantic_hash,
        command.provenance.model_semantic_hash
    );
    assert_eq!(figure.provenance.objective, command.provenance.objective);
    let mut terminal = Terminal::new(TestBackend::new(160, 50)).unwrap();
    terminal.draw(|frame| app.render(frame)).unwrap();
    let shown = screen_lines(terminal.backend().buffer()).join("\n");
    assert!(shown.contains("individual curve"), "{shown}");
    assert!(shown.contains("typical curve"), "{shown}");

    // `curves record` goes back to the predictions at the records.
    app.run_command("curves", "record").unwrap();
    let figure = app.plot_figure().unwrap();
    assert!(figure.layers.iter().all(|l| !l.name.contains("trace)")));
    assert!(app
        .run_command("curves", "sideways")
        .unwrap_err()
        .contains("not record or trace"));
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn a_run_without_traces_has_no_trace_curves() {
    let golden = root().join("validation/plotting/fixtures/golden_bundle");
    let mut app = App::open(
        vec![golden],
        Theme {
            depth: ColorDepth::None,
            glyphs: false,
        },
    );
    let refused = app.run_command("curves", "trace").unwrap_err();
    assert!(refused.contains("holds no output trace"), "{refused}");
    assert!(!app.trace_curves);
}
